"""Descriptor-relative text tools and trusted local verification profiles.

The file API is confined. Commands (including project tests) execute local code
with the user's privileges unless the optional macOS sandbox is enabled.
"""
from __future__ import annotations

import codecs
import contextlib
import hashlib
import math
import os
import re
import secrets
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

_DIR = os.O_DIRECTORY | os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
_READ = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
_SKIP = {"__pycache__", ".pytest_cache", "build", "models", "node_modules", ".venv", "venv"}


_SANDBOX = "/usr/bin/sandbox-exec"


def _canonical(path):
    path = os.fsdecode(path)
    if re.search(r"[\x00-\x1f\x7f]", path):
        raise ValueError("control character in sandbox path")
    real = os.path.realpath(path)
    if re.search(r"[\x00-\x1f\x7f]", real):
        raise ValueError("control character in resolved sandbox path")
    return real


def _sandbox_home():
    # The environment's HOME may have been overridden by the caller.
    import pwd
    return _canonical(pwd.getpwuid(os.getuid()).pw_dir)


def _sandbox_profile(workspace, tmp, home):
    def subpath(path):
        escaped = _canonical(path).replace("\\", "\\\\").replace('"', '\\"')
        return f'(subpath "{escaped}")'

    denied = " ".join(subpath(os.path.join(home, name)) for name in
                      (".ssh", ".aws", ".gnupg", ".config/gh", ".netrc", "Library/Keychains"))
    return (f"(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n"
            f"(allow file-write* {subpath(workspace)} {subpath(tmp)} "
            '(literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper"))\n'
            f"(deny file-read* {denied})\n"
            f"(deny file-write* {denied})")


def path_parts(path):
    if not isinstance(path, str) or not path.strip() or "\0" in path:
        raise ValueError("invalid workspace path")
    parts = path.split("/")
    if any(p.casefold() in ("", ".", "..", ".git") for p in parts):
        raise ValueError("protected or invalid workspace path")
    return parts


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode


def _revision(digest):
    return "sha256:" + digest.hexdigest()[:16]


def _regular(st):
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("expected regular file with a single link")


@contextlib.contextmanager
def _reader(parent, leaf):
    try:
        fd = os.open(leaf, _READ, dir_fd=parent)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError("unsafe or inaccessible file") from exc
    try:
        st = os.fstat(fd)
        _regular(st)
        with os.fdopen(fd, "rb", buffering=0, closefd=False) as f:
            yield f, st
    finally:
        os.close(fd)


@dataclass(frozen=True)
class VerifyCommand:
    id: str
    argv: Sequence[str]
    description: str = ""
    timeout_s: float = 60

    def __post_init__(self):
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.id)
                or not isinstance(self.argv, (tuple, list)) or not self.argv
                or any(not isinstance(s, str) or "\0" in s for s in self.argv)
                or not self.argv[0] or not math.isfinite(self.timeout_s) or self.timeout_s <= 0):
            raise ValueError("invalid verification profile")
        object.__setattr__(self, "argv", tuple(self.argv))


class StaleRevision(RuntimeError):
    pass


class WorkspaceBroker:
    def __init__(self, root, *, max_read_bytes=65536, max_file_bytes=4 << 20,
                 max_output_bytes=65536, cmd_timeout=60, allow_unsafe_shell=False,
                 sandbox: bool = False, verify_commands=(), cancelled: Callable[[], bool] = lambda: False):
        if min(max_read_bytes, max_file_bytes, max_output_bytes, cmd_timeout) <= 0:
            raise ValueError("limits must be positive")
        self.sandbox = sandbox
        if sandbox:
            if (sys.platform != "darwin" or not os.path.isfile(_SANDBOX)
                    or not os.access(_SANDBOX, os.X_OK)):
                raise ValueError("sandbox requires executable /usr/bin/sandbox-exec on macOS")
            self._home = _sandbox_home()
        self.root = _canonical(root) if sandbox else os.path.realpath(root)
        self.max_read_bytes = max_read_bytes
        self.max_file_bytes = max_file_bytes
        self.max_output_bytes = max_output_bytes
        self.cmd_timeout = cmd_timeout
        self.cancelled = cancelled
        self.allow_unsafe_shell = allow_unsafe_shell
        self.commands = {}
        for name, argv in [
            ("pytest", [sys.executable, "-m", "pytest", "-q"]),
            ("unittest", [sys.executable, "-m", "unittest", "discover", "-v"]),
            ("python_compile", [sys.executable, "-m", "compileall", "-q", "."]),
            ("make_test", ["make", "test"]),
        ]:
            self.register(VerifyCommand(name, argv, name, cmd_timeout))
        for cmd in verify_commands:
            self.register(cmd)
        self.workspace_revision = 0
        self.revisions = {}
        self._bound = None
        self._observed = {}
        self._cache = OrderedDict()
        self.evidence = {}
        self.root_fd = os.open(self.root, _DIR)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.root_fd >= 0:
            os.close(self.root_fd)
            self.root_fd = -1

    @contextlib.contextmanager
    def _directory(self, parts, create=False):
        fd = os.dup(self.root_fd)
        try:
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                try:
                    child = os.open(part, _DIR, dir_fd=fd)
                except FileNotFoundError:
                    raise
                except OSError as exc:
                    raise ValueError("unsafe directory component") from exc
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    def _walk(self, fd, prefix, survey):
        for name in sorted(os.listdir(fd)):
            if name.casefold() == ".git" or (survey and name in _SKIP):
                continue
            path = prefix + name
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(st.st_mode):
                child = os.open(name, _DIR, dir_fd=fd)
                try:
                    yield from self._walk(child, path + "/", survey)
                finally:
                    os.close(child)
            elif not survey or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
                yield path, _stamp(st)

    def list_files(self, path=".", limit=200):
        parts = [] if path == "." else path_parts(path)
        files = []
        with self._directory(parts) as fd:
            for name, _ in self._walk(fd, path + "/" if parts else "", True):
                if len(files) >= limit:
                    return {"files": files, "truncated": True}
                files.append(name)
        return {"files": files, "truncated": False}

    def _observe(self, path, stamp):
        if path in self._observed and self._observed[path] != stamp:
            if self._bound is not None:
                raise StaleRevision
            self.workspace_revision += 1
        self._observed[path] = stamp

    def exists(self, path):
        parts = path_parts(path)
        try:
            with self._directory(parts[:-1]) as fd:
                st = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
                _regular(st)
                self._observe(path, _stamp(st))
                return True
        except (ValueError, OSError):
            self._observe(path, None)
            return False

    def refresh(self):
        # Only files observed by this session. No workspace walk on writes.
        for path in list(self._observed):
            self.exists(path)

    def read_file(self, path, start_line=1, end_line=200):
        parts = path_parts(path)
        if start_line < 1 or end_line < start_line:
            return {"error": "invalid line range"}
        end_line = min(end_line, start_line + 249)
        with self._directory(parts[:-1]) as parent, _reader(parent, parts[-1]) as (f, st):
            stamp = _stamp(st)
            self._observe(path, stamp)
            key = (path, start_line, end_line, self.revisions.get(path))
            cached = self._cache.get(key)
            if cached and cached[0] == stamp:
                return dict(cached[1], unchanged=True, workspace_revision=self.workspace_revision)
            # Never allocate a whole line. Hash small files incrementally even
            # when only a short range is requested. Large files have no token.
            digest = hashlib.sha256() if st.st_size <= self.max_file_bytes else None
            data = bytearray()
            line = 1
            truncated = False
            remaining = st.st_size
            while remaining:
                chunk = f.read(min(8192, remaining, self.max_read_bytes))
                if not chunk:
                    raise ValueError("file changed during read")
                remaining -= len(chunk)
                if b"\0" in chunk:
                    raise ValueError("binary file")
                if digest:
                    digest.update(chunk)
                if line <= end_line and not truncated:
                    for piece in chunk.splitlines(keepends=True):
                        if line > end_line:
                            break
                        if line >= start_line:
                            space = self.max_read_bytes - len(data)
                            data.extend(piece[:space])
                            if len(piece) > space:
                                truncated = True
                                break
                        line += int(piece.endswith(b"\n"))
                if not digest and (line > end_line or truncated):
                    break
            if _stamp(os.fstat(f.fileno())) != stamp:
                raise ValueError("file changed during read")
            text = codecs.getincrementaldecoder("utf-8")().decode(data, final=not truncated)
            rev = _revision(digest) if digest else None
            self.revisions[path] = rev
            result = dict(path=path, content=text, revision=rev, truncated=truncated,
                          workspace_revision=self.workspace_revision, unchanged=False)
            self._cache[path, start_line, end_line, rev] = stamp, result.copy()
            if len(self._cache) > 32:
                self._cache.popitem(last=False)
            return result

    def bind_revisions(self, revisions):
        for path, expected in revisions.items():
            parts = path_parts(path)
            try:
                with self._directory(parts[:-1]) as fd, _reader(fd, parts[-1]) as (f, st):
                    if st.st_size > self.max_file_bytes:
                        raise StaleRevision
                    digest = hashlib.sha256(f.read(self.max_file_bytes + 1)).hexdigest()
                    self._observe(path, _stamp(st))
            except FileNotFoundError:
                self._observe(path, None)
                digest = "missing"
            if digest != expected:
                raise StaleRevision
        self._bound = dict(revisions)

    def write_file(self, path, content):
        return self._change(path, content)

    def edit_file(self, path, old_text, new_text, expected_revision=None):
        if not isinstance(old_text, str) or not old_text or old_text == new_text:
            return {"error": "old_text must be nonempty and different from new_text"}
        return self._change(path, new_text, old_text, expected_revision)

    def _change(self, path, content, old_text=None, expected=None):
        parts = path_parts(path)
        if not isinstance(content, str) or "\0" in content or len(content.encode()) > self.max_file_bytes:
            return {"error": "expected bounded UTF-8 text"}
        try:
            with self._directory(parts[:-1], create=old_text is None) as fd:
                return self._update(fd, parts, path, content, old_text, expected)
        except FileNotFoundError:
            return {"error": "file not found"}
        except UnicodeDecodeError:
            return {"error": "invalid UTF-8"}

    def _update(self, fd, parts, path, content, old_text, expected):
        leaf = parts[-1]
        st = None
        before = b""
        try:
            with _reader(fd, leaf) as (f, st):
                if st.st_size > self.max_file_bytes:
                    return {"error": "file too large"}
                before = f.read(self.max_file_bytes + 1)
                if len(before) != st.st_size or b"\0" in before:
                    return {"error": "binary or changed file"}
        except FileNotFoundError:
            if old_text is not None:
                raise
        stamp = _stamp(st) if st else None
        self._observe(path, stamp)
        if self._bound is not None:
            digest = hashlib.sha256(before).hexdigest() if st else "missing"
            if self._bound.get(path) != digest:
                raise StaleRevision
        rev = _revision(hashlib.sha256(before)) if st else None
        if old_text is not None:
            if (expected is not None and expected != rev) or self.revisions.get(path, rev) != rev:
                return dict(error="stale_revision", revision=rev, workspace_revision=self.workspace_revision)
            text = before.decode()
            pos = text.find(old_text)
            if pos < 0:
                return {"error": "old_text not found"}
            if text.find(old_text, pos + 1) >= 0:
                return {"error": "old_text matched 2 places or more; supply unique context"}
            content = text[:pos] + content + text[pos + len(old_text):]
        after = content.encode()
        if len(after) > self.max_file_bytes:
            return {"error": "file too large"}
        unchanged = st is not None and after == before
        added = removed = 0
        if not unchanged:
            # Count the replaced span after trimming equal leading/trailing lines.
            a, b = before.splitlines(), after.splitlines()
            while a and b and a[-1] == b[-1]:
                a.pop()
                b.pop()
            i = 0
            while i < min(len(a), len(b)) and a[i] == b[i]:
                i += 1
            added, removed = len(b) - i, len(a) - i
            self._replace(fd, parts, stamp, after, stat.S_IMODE(st.st_mode) if st else 0o600)
            self.workspace_revision += 1
            self._observed[path] = _stamp(os.stat(leaf, dir_fd=fd, follow_symlinks=False))
            rev = _revision(hashlib.sha256(after))
            if self._bound is not None:
                self._bound[path] = hashlib.sha256(after).hexdigest()
        self.revisions[path] = rev
        return dict(ok=True, path=path, lines=len(after.splitlines()), bytes=len(after),
                    lines_added=added, lines_removed=removed, unchanged=unchanged,
                    revision=rev, workspace_revision=self.workspace_revision)

    def _replace(self, parent, parts, stamp, data, mode):
        tmp = ".q4m-" + secrets.token_hex(16)
        flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY | os.O_CLOEXEC
        fd = os.open(tmp, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fchmod(fd, mode)
                os.fsync(fd)
                with self._directory(parts[:-1]) as check:
                    if not os.path.samestat(os.fstat(parent), os.fstat(check)):
                        raise ValueError("workspace parent changed")
                    if not os.path.samestat(os.fstat(fd), os.stat(tmp, dir_fd=parent, follow_symlinks=False)):
                        raise ValueError("temporary file changed")
                    try:
                        current = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                        _regular(current)
                        now = _stamp(current)
                    except FileNotFoundError:
                        now = None
                    if stamp != now:
                        raise ValueError("stale_revision")
                    os.replace(tmp, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=parent)
            raise

    def register(self, cmd):
        if cmd.id in self.commands:
            raise ValueError("duplicate verification profile")
        self.commands[cmd.id] = cmd

    def verified(self, verify_id):
        result = self.evidence.get(verify_id)
        return bool(result and result["passed"] and result["tested_revision"] == self.workspace_revision)

    def run_verify(self, verify_id, *, timeout_s=None):
        if verify_id not in self.commands:
            raise ValueError("unknown verification profile")
        cmd = self.commands[verify_id]
        self.refresh()
        revision = self.workspace_revision
        result = self._run(cmd.argv, False, min(cmd.timeout_s, timeout_s or cmd.timeout_s))
        self.refresh()
        result.update(verify_id=verify_id, tested_revision=revision, workspace_revision=self.workspace_revision)
        self.evidence[verify_id] = {k: v for k, v in result.items() if k != "output"}
        return result

    def run_cmd(self, cmd, *, timeout_s=None):
        if not self.allow_unsafe_shell:
            raise ValueError("arbitrary shell disabled")
        before = dict(self._walk(self.root_fd, "", False))
        try:
            return self._run(cmd, True, min(self.cmd_timeout, timeout_s or self.cmd_timeout))
        finally:
            if before != dict(self._walk(self.root_fd, "", False)):
                self.workspace_revision += 1
                self.refresh()

    def _run(self, argv, shell, timeout):
        start = time.monotonic()
        if not os.path.samestat(os.fstat(self.root_fd), os.stat(self.root, follow_symlinks=False)):
            raise ValueError("workspace root changed")
        with tempfile.TemporaryDirectory(prefix="q4m-") as tmp:
            path = os.path.dirname(sys.executable) + ":/usr/bin:/bin:/usr/sbin:/sbin"
            if shell:
                # Legacy bare python calls on hosts with only python3.
                os.symlink(sys.executable, os.path.join(tmp, "python"))
                path += ":" + tmp
            env = dict(PATH=path, HOME=tmp, TMPDIR=tmp, LANG="C", LC_ALL="C", PYTHONUNBUFFERED="1")
            if self.sandbox:
                profile = _sandbox_profile(self.root, tmp, self._home)
                command = ["/bin/sh", "-c", argv] if shell else argv
                argv = [_SANDBOX, "-p", profile, *command]
                shell = False
            try:
                proc = subprocess.Popen(argv, shell=shell, cwd=self.root, env=env,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            except OSError:
                code, output, truncated = 127, "executable unavailable", False
            else:
                with proc:
                    try:
                        code, output, truncated = self._capture(proc, start + timeout)
                    except BaseException:
                        _kill_group(proc)
                        raise
        normalized = re.sub(r"0x[\da-fA-F]+|\d+(?:\.\d+)?", "#", " ".join(output.split()))
        signature = hashlib.sha256(f"{code}:{normalized}".encode()).hexdigest()[:16] if code else None
        return dict(exit_code=code, passed=code == 0, output=output, truncated=truncated,
                    failure_signature=signature, duration_ms=int((time.monotonic() - start) * 1000))

    def _capture(self, proc, deadline):
        data = bytearray()
        truncated = False
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            while sel.get_map() or proc.poll() is None:
                remaining = deadline - time.monotonic()
                cancelled = self.cancelled()
                if cancelled or remaining <= 0:
                    _kill_group(proc)
                    return (130, "cancelled", False) if cancelled else (124, "timed out", False)
                if not sel.get_map():
                    time.sleep(min(.02, remaining))
                    continue
                for key, _ in sel.select(min(.05, remaining)):
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        sel.unregister(key.fd)
                        continue
                    room = self.max_output_bytes - len(data)
                    data.extend(chunk[:room])
                    truncated |= len(chunk) > room
        # Replacement characters can expand invalid UTF-8 beyond the byte cap.
        encoded = data.decode("utf-8", "replace").encode()
        return (proc.returncode, encoded[:self.max_output_bytes].decode("utf-8", "ignore"),
                truncated or len(encoded) > self.max_output_bytes)


def _kill_group(proc):
    # Never poll/reap proc until after SIGKILL so the kernel keeps proc.pid
    # pinned (zombie if exited) and cannot recycle it between signals.
    if proc.returncode is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
        if sig == signal.SIGTERM:
            time.sleep(.1)
    proc.wait()
