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
        raw = '<tool_call>\n{"name": "finish_task", "arguments": {"summary": "all green"}}\n</parameter></function>'
        calls = qa.extract_fallback_tool_calls(raw, step=3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "finish_task")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["summary"], "all green")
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


if __name__ == "__main__":
    unittest.main()
