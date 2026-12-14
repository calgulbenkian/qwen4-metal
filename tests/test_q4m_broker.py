import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from q4m_broker import VerifyCommand, WorkspaceBroker


class TestBroker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.b = WorkspaceBroker(tmp.name, max_read_bytes=32, max_output_bytes=256)
        self.addCleanup(self.b.close)

    def test_sandbox_fails_closed(self):
        self.assertFalse(self.b.sandbox)
        for target, value in (("sys.platform", "linux"), ("os.path.isfile", False), ("os.access", False)):
            with patch(target, value if target == "sys.platform" else lambda *_: False), self.assertRaises(ValueError):
                WorkspaceBroker(self.root, sandbox=True)
        import q4m_broker
        for char in ("\0", "\n", "\r", "\x1f", "\x7f"):
            for index in range(3):
                paths = [str(self.root)] * 3
                paths[index] += char
                with self.assertRaises(ValueError):
                    q4m_broker._sandbox_profile(*paths)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Seatbelt")
    def test_sandbox_commands(self):
        work = self.root / 'a "quoted" \\ folder'
        work.mkdir()
        (work / "test_local.py").write_text(
            "import os, pathlib, unittest\n"
            "class TestLocal(unittest.TestCase):\n"
            "    def test_write(self):\n"
            "        pathlib.Path('ok').write_text('ok')\n"
            "        pathlib.Path(os.environ['TMPDIR'], 'temp').write_text('ok')\n")
        outside = self.root / "outside"
        home = self.root / "fixture"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh/example").write_text("fixture")
        with patch("q4m_broker._sandbox_home", return_value=str(home)), \
                WorkspaceBroker(work, sandbox=True, allow_unsafe_shell=True) as b:
            result = b.run_verify("unittest")
            self.assertTrue(result["passed"], result)
            self.assertEqual((work / "ok").read_text(), "ok")
            self.assertTrue(b.run_cmd("echo ok > shell")["passed"])
            self.assertFalse(b.run_cmd("echo denied > ../outside")["passed"])
            for name, code in [
                    ("write", "open('../outside', 'w')"),
                    ("read", "open('../fixture/.ssh/example')"),
                    ("loopback", "import socket; socket.create_connection(('127.0.0.1', 1), .5)"),
                    ("outbound", "import socket; socket.create_connection(('192.0.2.1', 80), .5)")]:
                b.register(VerifyCommand(name, [sys.executable, "-c", code]))
                result = b.run_verify(name)
                self.assertFalse(result["passed"], result)
                self.assertIn("PermissionError", result["output"])
            self.assertFalse(outside.exists())
        # Even if the workspace is the real home directory, credential dirs stay non-writable.
        with patch("q4m_broker._sandbox_home", return_value=str(home)), \
                WorkspaceBroker(home, sandbox=True) as hb:
            hb.register(VerifyCommand("ssh_write", [sys.executable, "-c", "open('.ssh/pwn', 'w')"]))
            r = hb.run_verify("ssh_write")
            self.assertFalse(r["passed"], r)
            self.assertIn("PermissionError", r["output"])
            self.assertFalse((home / ".ssh/pwn").exists())

    def test_confined_descriptors(self):
        (self.root / "dir").mkdir()
        (self.root / "dir/file").write_text("text")
        (self.root / "alias").symlink_to("dir")
        (self.root / "link").symlink_to("dir/file")
        os.link(self.root / "dir/file", self.root / "hard")
        os.mkfifo(self.root / "fifo")
        start = time.monotonic()
        for path in ("../bad", "/etc/passwd", "dir/.GiT/x", ".git", "a//b", "a\0b",
                     "link", "alias/file", "hard", "dir/file", "fifo"):
            for action in (self.b.read_file, lambda p: self.b.write_file(p, "new"),
                           lambda p: self.b.edit_file(p, "text", "new")):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    action(path)
        self.assertFalse(self.b.list_files()["files"])
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual((self.root / "dir/file").read_text(), "text")

    def test_streaming_range_and_cache(self):
        p = self.root / "data"
        p.write_bytes(b"ab\0c")
        with self.assertRaises(ValueError):
            self.b.read_file("data")
        p.write_bytes(b"first\nsecond\nthird")
        r = self.b.read_file("data", 2, 2)
        self.assertEqual(r["content"], "second\n")
        self.assertEqual(r["revision"], "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()[:16])
        self.assertTrue(self.b.read_file("data", 2, 2)["unchanged"])
        with p.open("wb") as f:
            f.truncate(1 << 30)
            f.seek(0)
            f.write(b"x" * 64)
        # A second chunk suffices to detect truncation. Reading further hits NUL.
        r = self.b.read_file("data")
        self.assertEqual(r["content"], "x" * 32)
        self.assertTrue(r["truncated"])
        self.assertIsNone(r["revision"])
        self.assertIn("error", self.b.edit_file("data", "x", "y"))

    def test_atomic_mode_and_noop(self):
        p = self.root / "file"
        self.b.write_file("file", "hello")
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        p.chmod(0o755)
        with p.open() as original:
            r = self.b.write_file("file", "world")
            self.assertEqual(original.read(), "hello")
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o755)
        self.assertEqual((r["lines_added"], r["lines_removed"]), (1, 1))
        same = self.b.write_file("file", "world")
        self.assertTrue(same["unchanged"])
        self.assertEqual(same["workspace_revision"], r["workspace_revision"])
        with patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
            self.b.write_file("file", "lost")
        self.assertEqual(os.listdir(self.root), ["file"])
        self.assertEqual(p.read_text(), "world")

    def test_stale_and_ambiguous(self):
        self.b.write_file("file", "ababa")
        rev = self.b.read_file("file")["revision"]
        self.assertIn("error", self.b.edit_file("file", "aba", "x"))
        self.assertIn("error", self.b.edit_file("file", "ababa", "ababa"))
        (self.root / "file").write_text("xyz")
        for expected in (rev, None):
            r = self.b.edit_file("file", "xyz", "x", expected)
            self.assertEqual(r["error"], "stale_revision")
            self.assertNotEqual(r["revision"], rev)
        current = self.b.read_file("file")["revision"]
        self.assertTrue(self.b.edit_file("file", "xyz", "x", current)["ok"])

    def test_fixed_argv_environment_and_evidence(self):
        self.b.register(VerifyCommand("check", [sys.executable, "-c",
            "import os,sys,json;print(json.dumps([sorted(os.environ),sys.stdin.read(),sys.argv[1]]))",
            "$(touch injected)"]))
        with patch.dict(os.environ, Q4M_SECRET_TEST="secret", SSH_AUTH_SOCK="socket"):
            with patch("subprocess.Popen", wraps=subprocess.Popen) as popen:
                r = self.b.run_verify("check")
            opts = popen.call_args.kwargs
            self.assertFalse(opts["shell"])
            self.assertEqual(set(opts["env"]), {"PATH", "HOME", "LANG", "TMPDIR", "LC_ALL", "PYTHONUNBUFFERED"})
        keys, stdin, arg = json.loads(r["output"])
        # Apple Python may add __CF_USER_TEXT_ENCODING during startup.
        self.assertTrue(set(keys) <= set(opts["env"]) | {"__CF_USER_TEXT_ENCODING"})
        self.assertEqual((stdin, arg), ("", "$(touch injected)"))
        self.assertFalse((self.root / "injected").exists())
        self.assertEqual(r["tested_revision"], self.b.workspace_revision)
        self.assertTrue(self.b.verified("check"))
        self.b.write_file("file", "x")
        self.assertFalse(self.b.verified("check"))
        self.b.run_verify("check")
        self.b.write_file("file", "x")
        self.assertTrue(self.b.verified("check"))
        with self.assertRaises(ValueError):
            self.b.run_cmd("echo no")
        with self.assertRaises(ValueError):
            self.b.run_verify("echo no")

    def test_bounded_output_and_signature(self):
        self.b.register(VerifyCommand("loud", [sys.executable, "-c",
            "import os;print(os.getpid(), 'A'*2000000);exit(7)"]))
        r = self.b.run_verify("loud")
        self.assertTrue(r["truncated"])
        self.assertEqual(len(r["output"]), 256)
        self.assertEqual(r["exit_code"], 7)
        self.assertEqual(r["failure_signature"], self.b.run_verify("loud")["failure_signature"])

    def test_group_timeout_and_cancel(self):
        for cancel in (False, True):
            child = ("import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                     "open('ready','w').close();time.sleep(.8);open('escaped','w').close()")
            # Fork the grandchild directly so the 500 ms timeout does not
            # also have to cover a second Python interpreter startup.
            script = "import os,sys\nif os.fork(): os.wait()\nelse: exec(sys.argv[1])"
            name = "cancel" if cancel else "timeout"
            self.b.register(VerifyCommand(name, [sys.executable, "-S", "-c", script, child],
                                          timeout_s=5 if cancel else .5))
            ready = self.root / "ready"
            self.b.cancelled = lambda: cancel and ready.exists()
            r = self.b.run_verify(name)
            self.assertEqual(r["exit_code"], 130 if cancel else 124)
            self.assertTrue(ready.exists())
            ready.unlink()
            time.sleep(.85)
            self.assertFalse((self.root / "escaped").exists())

    def test_kill_group_exited_unreaped_leader(self):
        import subprocess
        from q4m_broker import _kill_group
        proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        time.sleep(.15)  # exited zombie, still unreaped
        self.assertIsNone(proc.returncode)
        _kill_group(proc)
        self.assertEqual(proc.returncode, 0)
