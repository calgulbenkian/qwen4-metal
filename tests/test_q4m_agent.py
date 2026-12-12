#!/usr/bin/env python3
"""Unit tests for tools/q4m_agent.py (stdlib unittest, zero external deps)."""

from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import q4m_agent as qa  # noqa: E402


class TestSandboxAndURL(unittest.TestCase):
    def test_loopback_enforced_by_default(self) -> None:
        self.assertEqual(qa.validate_base_url("http://127.0.0.1:8484/"), "http://127.0.0.1:8484")
        self.assertEqual(qa.validate_base_url("http://localhost:8485"), "http://localhost:8485")
        with self.assertRaises(ValueError):
            qa.validate_base_url("http://192.168.1.10:8484")
        with self.assertRaises(ValueError):
            qa.validate_base_url("https://api.example.com")
        self.assertEqual(qa.validate_base_url("https://api.example.com/", allow_remote=True), "https://api.example.com")

    def test_workspace_sandbox_blocks_traversal_symlinks_and_git(self) -> None:
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as ws:
            secret = os.path.join(outer, "secret.txt")
            with open(secret, "w", encoding="utf-8") as f:
                f.write("top-secret")
            os.symlink(secret, os.path.join(ws, "escape.txt"))
            os.makedirs(os.path.join(ws, ".git"), exist_ok=True)
            sb = qa.WorkspaceSandbox(ws)

            with self.assertRaises(ValueError):
                sb.resolve_path("../secret.txt")
            with self.assertRaises(ValueError):
                sb.resolve_path("/etc/passwd")
            with self.assertRaises(ValueError):
                sb.resolve_path("escape.txt")
            with self.assertRaises(ValueError):
                sb.write_file(".git/config", "bad")
            with self.assertRaises(ValueError):
                sb.read_file(".git/config")
            with self.assertRaises(ValueError):
                sb.list_files(".git")
            # Case-insensitive APFS protection: .GIT and .Git must also be blocked.
            with self.assertRaises(ValueError):
                sb.write_file(".GIT/config", "bad")
            with self.assertRaises(ValueError):
                sb.read_file(".Git/config")
            with self.assertRaises(ValueError):
                sb.list_files(".GIT")
            with self.assertRaises(ValueError):
                sb.write_file(".", "bad")

            # Legitimate nested write + bounded read + list
            w = sb.write_file("sub/hello.py", "line1\nline2\nline3\n")
            self.assertTrue(w["ok"])
            self.assertEqual(w["lines"], 3)
            r = sb.read_file("sub/hello.py", start_line=2, end_line=3)
            self.assertEqual(r["content"], "line2\nline3\n")
            lf = sb.list_files(".")
            self.assertIn(os.path.join("sub", "hello.py"), lf["files"])
            self.assertNotIn("escape.txt", lf["files"])

    def test_extract_plan_tasks_strips_think_and_parses_json(self) -> None:
        raw = (
            "<think>Let me split this carefully.</think>\n"
            "```json\n"
            '{"tasks": [{"id": "T1", "title": "Build checker", "files": ["a.py"], '
            '"verify_cmd": "python3 a.py", "acceptance": "exits 0"}]}\n'
            "```"
        )
        tasks = qa.extract_plan_tasks(raw, "fallback goal")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["id"], "T1")
        self.assertEqual(tasks[0]["files"], ["a.py"])
        self.assertEqual(tasks[0]["verify_cmd"], "python3 a.py")

        # Fallback when prose has no JSON
        fb = qa.extract_plan_tasks("just prose without json", "my goal")
        self.assertEqual(len(fb), 1)
        self.assertEqual(fb[0]["id"], "T1")

    def test_extract_fallback_tool_calls_recovers_unclosed_tag(self) -> None:
        raw = '<tool_call>{"name":"read_file","arguments":{"path":"a"}}'
        calls = qa.extract_fallback_tool_calls(raw, step=3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        for name in ("write_file", "edit_file", "run_cmd", "finish_task"):
            self.assertEqual(qa.extract_fallback_tool_calls(raw.replace("read_file", name), 1), [])

    def test_zero_mutation_matrix(self) -> None:
        from unittest.mock import Mock

        def call(name, args, cid="b"):
            return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

        write = call("write_file", {"path": "victim", "content": "lost"}, "a")
        delete = call("edit_file", {"path": "victim", "old_text": "orig", "new_text": ""})
        invalid = [
            call("list_files", {}, cid) for cid in ("a", "", "  ", None, 12)
        ] + [
            {}, {"function": write["function"]}, dict(delete, extra=1),
            dict(delete, function=dict(delete["function"], extra=True)),
            call("other", {}), call("list_files", {"path": 1}), call("list_files", {"bad": True}),
            call("write_file", {"path": "victim"}), call("write_file", {"path": "", "content": "x"}),
            call("write_file", {"path": "victim", "content": None}),
            call("edit_file", {"path": "victim", "old_text": "orig"}),
            call("edit_file", {"path": "victim", "old_text": "", "new_text": "x"}),
            call("edit_file", {"path": "victim", "old_text": "orig", "new_text": 0}),
            call("read_file", {}), call("read_file", {"path": "a", "start_line": True}),
            call("read_file", {"path": "a", "end_line": 2.5}), call("read_file", []),
            call("run_cmd", {"cmd": ""}), call("finish_task", {}), call("finish_task", {"summary": 2}),
            dict(delete, function={"name": "list_files", "arguments": "{"}),
        ]
        read_tag = '<tool_call>{"name":"list_files","arguments":{}}'
        cases = [("tool_calls", [write, bad], None) for bad in invalid]
        for reason in ("length", "cancelled", "disconnected", None, "unexpected"):
            cases.extend([(reason, [write], read_tag), (reason, [], read_tag)])
        for tool in (write, delete, call("run_cmd", {"cmd": "touch unsafe"}), call("finish_task", {"summary": "ok"})):
            cases.append(("stop", [], "<tool_call>" + json.dumps(tool["function"])))
        cases.extend([("tool_calls", [], read_tag), ("stop", [write], "<tool_call>{")])
        for reason, calls, content in cases + [("stop", [], read_tag), ("tool_calls", [delete], None)]:
            with self.subTest(reason=reason, calls=calls, content=content), tempfile.TemporaryDirectory() as ws:
                client = Mock()
                client.chat_completions.return_value = {"choices": [{"finish_reason": reason,
                    "message": {"tool_calls": calls, "content": content}}]}
                sb = qa.WorkspaceSandbox(ws)
                sb.write_file("victim", "orig")
                agent = qa.Q4MAgent(client, sb, verbose=False)
                task = {"id": "T", "title": "test", "files": [], "verify_cmd": "touch unsafe"}
                agent.execute_task("test", [task], task, {}, max_steps_override=1)
                self.assertEqual(os.listdir(ws), ["victim"])
                with open(os.path.join(ws, "victim"), encoding="utf-8") as f:
                    self.assertEqual(f.read(), "" if calls == [delete] else "orig")
                self.assertEqual(agent.tel.total_tool_calls, int(calls == [delete] or
                                 (reason == "stop" and content == read_tag)))
        # Malformed or plain prose yields nothing
        self.assertEqual(qa.extract_fallback_tool_calls("no tool calls here", step=1), [])
        self.assertEqual(qa.extract_fallback_tool_calls("<tool_call>\n{broken", step=1), [])


class _MockServerState:
    def __init__(self, script: list, max_ctx: int = 1000) -> None:
        self.script = list(script)
        self.max_ctx = max_ctx
        self.requests: list = []


def _start_mock_server(state: _MockServerState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"ok": True, "loaded": True, "max_ctx": state.max_ctx}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(n).decode("utf-8"))
            state.requests.append(req_body)
            resp = state.script.pop(0)
            body = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


class TestAgentEndToEndMock(unittest.TestCase):
    def test_plan_verify_repair_and_auto_compact_loop(self) -> None:
        # Scripted server responses:
        # 1. Phase 1 Plan (think=True) -> 1 task with verify_cmd `python3 test_mod.py`
        # 2. Task 1 step 1 -> write broken mod.py + call finish_task (rejected by verify_cmd!)
        #    also report total_tokens=800 / max_ctx=1000 -> triggers 75% auto-compaction!
        # 3. Auto-compaction handoff spec response
        # 4. Task 1 step 2 -> write fixed mod.py + test_mod.py
        # 5. Task 1 step 3 -> call finish_task -> passes verify_cmd!
        script = [
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            '```json\n{"tasks":[{"id":"T1","title":"Create mod & test",'
                            '"files":["mod.py","test_mod.py"],"verify_cmd":"python3 test_mod.py",'
                            '"acceptance":"passes"}]}\n```'
                        ),
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
                          "prompt_tokens_details": {"cached_tokens": 0}},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function",
                             "function": {"name": "write_file", "arguments": json.dumps({"path": "mod.py", "content": "def add(a, b): return a - b\n"})}},
                            {"id": "c2", "type": "function",
                             "function": {"name": "write_file", "arguments": json.dumps({"path": "test_mod.py", "content": "from mod import add\nassert add(2, 3) == 5\n"})}},
                            {"id": "c3", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "wrote mod"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 600, "completion_tokens": 200, "total_tokens": 800,
                          "prompt_tokens_details": {"cached_tokens": 250}},
            },
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "1) Wrote mod.py and test_mod.py. 2) Fix add(a,b) to return a + b."},
                }],
                "usage": {"prompt_tokens": 820, "completion_tokens": 30, "total_tokens": 850,
                          "prompt_tokens_details": {"cached_tokens": 600}},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c4", "type": "function",
                             "function": {"name": "write_file", "arguments": json.dumps({"path": "mod.py", "content": "def add(a, b): return a + b\n"})}},
                            {"id": "c5", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "fixed add() and verified"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 300, "completion_tokens": 60, "total_tokens": 360,
                          "prompt_tokens_details": {"cached_tokens": 250}},
            },
        ]
        state = _MockServerState(script, max_ctx=1000)
        srv, port = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as ws:
                client = qa.LocalLLMClient(f"http://127.0.0.1:{port}")
                sb = qa.WorkspaceSandbox(ws)
                agent = qa.Q4MAgent(client, sb, compact_ratio=0.75, verbose=False)
                tel = agent.run("Create add(a, b) and test it", final_verify="python3 test_mod.py")
                self.assertEqual(tel.tasks_total, 1)
                self.assertEqual(tel.tasks_completed, 1)
                self.assertTrue(tel.final_verify_ok)
                self.assertEqual(tel.compactions, 1)
                self.assertGreater(tel.total_cached_tokens, 0)
                # Verify Phase 1 used think=True and Phase 2 build turns used think=False
                self.assertTrue(state.requests[0]["think"])
                self.assertFalse(state.requests[1]["think"])
                self.assertFalse(state.requests[3]["think"])
                # Verify PLAN.md marked [x]
                with open(os.path.join(ws, "PLAN.md"), encoding="utf-8") as f:
                    plan_text = f.read()
                self.assertIn("- [x] **T1", plan_text)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_auto_continue_on_length_and_cmd_timeout(self) -> None:
        script = [
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"tasks":[{"id":"T1","title":"Create out.txt","files":["out.txt"],"verify_cmd":"test -f out.txt","acceptance":"exists"}]}',
                    },
                }],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            },
            {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "Working on out.txt..."},
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 50, "total_tokens": 170},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function",
                             "function": {"name": "write_file", "arguments": json.dumps({"path": "out.txt", "content": "ok\n"})}},
                            {"id": "c2", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "wrote out.txt"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 190, "completion_tokens": 30, "total_tokens": 220,
                          "prompt_tokens_details": {"cached_tokens": 160}},
            },
        ]
        state = _MockServerState(script, max_ctx=4096)
        srv, port = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as ws:
                sb = qa.WorkspaceSandbox(ws, cmd_timeout=1)
                t_res = sb.run_cmd("python3 -c 'import time; time.sleep(3)'")
                self.assertEqual(t_res["exit_code"], 124)
                self.assertIn("timed out", t_res["output"])
                trunc = qa.truncate_output("A" * 3000 + "B" * 3000, max_chars=200)
                self.assertIn("truncated", trunc)
                self.assertTrue(trunc.startswith("A"))
                self.assertTrue(trunc.endswith("B"))
                self.assertEqual(len(qa.truncate_output("X" * 200, max_chars=40)), 40)

                client = qa.LocalLLMClient(f"http://127.0.0.1:{port}")
                agent = qa.Q4MAgent(client, sb, verbose=False)
                tel = agent.run("Create out.txt")
                self.assertEqual(tel.continuations, 1)
                self.assertEqual(tel.tasks_completed, 1)
                self.assertTrue(tel.final_verify_ok)
                with open(os.path.join(ws, "out.txt"), encoding="utf-8") as f:
                    self.assertEqual(f.read(), "ok\n")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_edit_file_sandbox_and_uniqueness(self) -> None:
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as ws:
            secret = os.path.join(outer, "secret.txt")
            with open(secret, "w", encoding="utf-8") as f:
                f.write("secret-line\n")
            os.symlink(secret, os.path.join(ws, "link.txt"))
            hard = os.path.join(ws, "hard.txt")
            os.link(secret, hard)
            os.makedirs(os.path.join(ws, ".git"), exist_ok=True)
            with open(os.path.join(ws, ".git", "config"), "w", encoding="utf-8") as f:
                f.write("core\n")
            with open(os.path.join(ws, "bad_utf8.bin"), "wb") as f:
                f.write(b"\xff\xfehello\n")
            fifo_path = os.path.join(ws, "pipe.fifo")
            os.mkfifo(fifo_path)

            sb = qa.WorkspaceSandbox(ws)
            sb.write_file("app.py", "def f():\n    x = 1\n    x = 1\n    return x\n")

            # Missing file, empty old_text, non-string new_text, invalid UTF-8, missing match, and non-unique fail closed.
            self.assertIn("error", sb.write_file("should_not_create_dir/x.py", None))  # type: ignore[arg-type]
            self.assertFalse(os.path.exists(os.path.join(ws, "should_not_create_dir")))
            self.assertIn("error", sb.edit_file("nope.py", "a", "b"))
            self.assertIn("error", sb.edit_file("app.py", "", "b"))
            self.assertIn("error", sb.edit_file("app.py", "return x", None))  # type: ignore[arg-type]
            self.assertIn("error", sb.edit_file("app.py", "return x", 123))   # type: ignore[arg-type]
            self.assertIn("error", sb.edit_file("bad_utf8.bin", "hello", "world"))
            self.assertIn("error", sb.edit_file("app.py", "does_not_exist", "b"))
            ambig = sb.edit_file("app.py", "x = 1", "x = 2")
            self.assertIn("matched 2 places", ambig["error"])

            # Sandbox rejects traversal, symlink escape, hard-link escape, FIFOs, and case-insensitive .git edits.
            with self.assertRaises(ValueError):
                sb.edit_file("../secret.txt", "secret", "hacked")
            with self.assertRaises(ValueError):
                sb.edit_file("link.txt", "secret", "hacked")
            with self.assertRaises(ValueError):
                sb.edit_file("hard.txt", "secret", "hacked")
            with self.assertRaises(ValueError):
                sb.write_file("hard.txt", "hacked")
            with self.assertRaises(ValueError):
                sb.edit_file("pipe.fifo", "a", "b")
            with self.assertRaises(ValueError):
                sb.edit_file(".GIT/config", "core", "bad")
            # Outside file must remain untouched.
            with open(secret, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "secret-line\n")

            # Unique edit succeeds and preserves rest of file.
            ok = sb.edit_file("app.py", "    return x\n", "    return x + 1\n")
            self.assertTrue(ok["ok"])
            with open(os.path.join(ws, "app.py"), encoding="utf-8") as f:
                self.assertIn("return x + 1", f.read())

    def test_shell_shim_and_string_files_plan(self) -> None:
        # 1. Planner string `"files": "a.py"` must become ["a.py"], never ["a",".","p","y"].
        tasks = qa.extract_plan_tasks('{"tasks":[{"id":"T1","title":"t","files":"a.py","verify_cmd":"python -c \'pass\'"}]}', "g")
        self.assertEqual(tasks[0]["files"], ["a.py"])
        # Command string must NEVER be mutated (quotes/heredocs stay verbatim).
        self.assertEqual(tasks[0]["verify_cmd"], "python -c 'pass'")

        # 2. Fallback PATH shim handles bare `python`, `VAR=1 python`, `python&&python`,
        #    and leaves quoted strings & heredocs verbatim while never shadowing existing PATH.
        with tempfile.TemporaryDirectory() as ws:
            sb = qa.WorkspaceSandbox(ws)
            r1 = sb.run_cmd("python -c 'print(1+1)'")
            self.assertEqual(r1["exit_code"], 0)
            self.assertEqual(r1["output"].strip(), "2")

            r2 = sb.run_cmd("FOO=bar python -c 'import os; print(os.environ[\"FOO\"])'")
            self.assertEqual(r2["exit_code"], 0)
            self.assertEqual(r2["output"].strip(), "bar")

            r3 = sb.run_cmd('echo "foo && python bar; pytest -q"')
            self.assertEqual(r3["exit_code"], 0)
            self.assertEqual(r3["output"].strip(), "foo && python bar; pytest -q")

            r4 = sb.run_cmd("python3 - <<'PY'\nprint('import a; pytest -q')\nPY")
            self.assertEqual(r4["exit_code"], 0)
            self.assertEqual(r4["output"].strip(), "import a; pytest -q")

    def test_duplicate_loop_breaker_missing_files_and_final_repair(self) -> None:
        # Script:
        # 1. Plan -> T1 requires a.py (verify_cmd: python -c "import a")
        # 2. T1 step 1 -> prematurely calls finish_task (rejected: missing a.py!)
        # 3. T1 step 2 -> runs run_cmd("echo hi")
        # 4. T1 step 3 -> repeats exact same run_cmd("echo hi") -> BLOCKED by loop breaker, bumps temp!
        # 5. T1 step 4 -> runs shell command modifying workspace (`echo "VAL = 1" > a.py`) -> clears dup block!
        # 6. T1 step 5 -> re-runs run_cmd("echo hi") -> ALLOWED (not blocked!) + finish_task -> passes T1!
        # 7. final_verify checks `python -c "import a; assert a.VAL == 2"` -> FAILS -> triggers REPAIR!
        # 8. REPAIR step 1 -> edit_file("a.py", "VAL = 1", "VAL = 2") + finish_task -> passes!
        script = [
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"tasks":[{"id":"T1","title":"Create a.py","files":["a.py"],"verify_cmd":"python -c \'import a\'","acceptance":"a.py exists"}]}',
                    },
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "done early"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c2", "type": "function",
                             "function": {"name": "run_cmd", "arguments": json.dumps({"cmd": "echo hi"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 130, "completion_tokens": 15, "total_tokens": 145},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c3", "type": "function",
                             "function": {"name": "run_cmd", "arguments": json.dumps({"cmd": "echo hi"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 160, "completion_tokens": 15, "total_tokens": 175},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c4", "type": "function",
                             "function": {"name": "run_cmd", "arguments": json.dumps({"cmd": "printf 'VAL = 1\\n' > a.py"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 190, "completion_tokens": 20, "total_tokens": 210},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c5", "type": "function",
                             "function": {"name": "run_cmd", "arguments": json.dumps({"cmd": "echo hi"})}},
                            {"id": "c6", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "created a.py"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 210, "completion_tokens": 30, "total_tokens": 240},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c7", "type": "function",
                             "function": {"name": "edit_file", "arguments": json.dumps({"path": "a.py", "old_text": "VAL = 1", "new_text": "VAL = 2"})}},
                            {"id": "c8", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "fixed VAL"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 180, "completion_tokens": 25, "total_tokens": 205},
            },
        ]
        state = _MockServerState(script, max_ctx=4096)
        srv, port = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as ws:
                rc = qa.main([
                    "--workspace", ws,
                    "--goal", "Create a.py with VAL = 2",
                    "--base-url", f"http://127.0.0.1:{port}",
                    "--final-verify", "python -c 'import a; assert a.VAL == 2'",
                    "--repair-steps", "3",
                    "--temp", "0.1",
                    "--report-json", os.path.join(ws, "rep.json"),
                    "--quiet",
                ])
                self.assertEqual(rc, 0)
                with open(os.path.join(ws, "rep.json"), encoding="utf-8") as f:
                    rep = json.load(f)
                self.assertEqual(rep["tasks_total"], 1)
                self.assertEqual(rep["tasks_completed"], 1)
                self.assertTrue(rep["final_verify_ok"])
                self.assertEqual(rep["loop_breaks"], 1)
                self.assertEqual(rep["edits"], 1)
                self.assertEqual(rep["repair_attempts"], 1)
                # Request index 4 (immediately after blocked duplicate c3) bumped temp >= 0.3
                self.assertGreaterEqual(state.requests[4]["temperature"], 0.3)
                # Tool message for c3 must report duplicate_call
                c3_msgs = [m for m in state.requests[4]["messages"] if m.get("tool_call_id") == "c3"]
                self.assertEqual(len(c3_msgs), 1)
                self.assertIn("duplicate_call", c3_msgs[0]["content"])
                # Tool message for c1 must report missing required target file a.py
                c1_msgs = [m for m in state.requests[2]["messages"] if m.get("tool_call_id") == "c1"]
                self.assertIn("missing required target file(s): a.py", c1_msgs[0]["content"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_repair_steps_zero_skips_repair_and_returns_nonzero(self) -> None:
        script = [
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"tasks":[{"id":"T1","title":"Create b.py","files":["b.py"],"verify_cmd":"python -c \'import b\'"}]}'},
                }],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            },
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function",
                             "function": {"name": "write_file", "arguments": json.dumps({"path": "b.py", "content": "X = 1\n"})}},
                            {"id": "c2", "type": "function",
                             "function": {"name": "finish_task", "arguments": json.dumps({"summary": "wrote b.py"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            },
        ]
        state = _MockServerState(script, max_ctx=4096)
        srv, port = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as ws:
                rc = qa.main([
                    "--workspace", ws,
                    "--goal", "Create b.py",
                    "--base-url", f"http://127.0.0.1:{port}",
                    "--final-verify", "python -c 'import b; assert b.X == 99'",
                    "--repair-steps", "0",
                    "--quiet",
                ])
                self.assertEqual(rc, 1)
                self.assertEqual(len(state.requests), 2)  # no REPAIR request issued
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
