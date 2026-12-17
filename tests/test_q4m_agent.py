#!/usr/bin/env python3
"""Unit tests for tools/q4m_agent.py (stdlib unittest, zero external deps)."""

from __future__ import annotations

import http.server
import io
import json
import os
import sys
import subprocess
import time
from pathlib import Path
from unittest.mock import Mock
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import q4m_agent as qa  # noqa: E402


class TestSandboxAndURL(unittest.TestCase):
    def test_loopback_enforced_by_default(self) -> None:
        self.assertEqual(qa.validate_base_url("http://127.0.0.1:8484/"), "http://127.0.0.1:8484")
        self.assertEqual(qa.validate_base_url("http://localhost:8485"), "http://127.0.0.1:8485")
        with self.assertRaises(ValueError):
            qa.validate_base_url("http://192.168.1.10:8484")
        with self.assertRaises(ValueError):
            qa.validate_base_url("https://api.example.com")
        with self.assertRaises(ValueError):
            qa.validate_base_url("http://127.0.0.1@elsewhere")

    def test_workspace_sandbox_blocks_traversal_symlinks_and_git(self) -> None:
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as ws:
            secret = os.path.join(outer, "secret.txt")
            with open(secret, "w", encoding="utf-8") as f:
                f.write("top-secret")
            os.symlink(secret, os.path.join(ws, "escape.txt"))
            os.makedirs(os.path.join(ws, ".git"), exist_ok=True)
            sb = qa.WorkspaceBroker(ws)
            self.addCleanup(sb.close)

            with self.assertRaises(ValueError):
                sb.read_file("../secret.txt")
            with self.assertRaises(ValueError):
                sb.read_file("/etc/passwd")
            with self.assertRaises(ValueError):
                sb.read_file("escape.txt")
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
            '"verify_id": "check", "acceptance": "exits 0"}]}\n'
            "```"
        )
        tasks = qa.extract_plan_tasks(raw, "fallback goal")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["id"], "T1")
        self.assertEqual(tasks[0]["files"], ["a.py"])
        self.assertEqual(tasks[0]["verify_id"], "check")

        with self.assertRaises(ValueError):
            qa.extract_plan_tasks("just prose without json", "my goal")

    def test_extract_fallback_tool_calls_recovers_unclosed_tag(self) -> None:
        raw = '<tool_call>{"name":"read_file","arguments":{"path":"a"}}'
        calls = qa.extract_fallback_tool_calls(raw, step=3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        for name in ("write_file", "edit_file", "run_cmd", "finish_task"):
            self.assertEqual(qa.extract_fallback_tool_calls(raw.replace("read_file", name), 1), [])

    def test_xml_fallback(self):
        raw = ("<tool_call>\n<function=read_file>\n<parameter=path>\ncafé.py\n</parameter>\n"
               "<parameter=start>\n3\n</parameter>\n</function>\n</tool_call>")
        for block in (raw, raw.replace("\n", "\r\n")):
            call, = qa.extract_fallback_tool_calls(block, 1)
            self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "café.py", "start": 3})
        for invalid in (raw[:-1], raw.replace("read_file", "write_file"), raw.replace("start", "path")):
            self.assertEqual(qa.extract_fallback_tool_calls(invalid, 1), [])

    def test_zero_mutation_matrix(self) -> None:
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
                client.tokenize.return_value = {"tokens": 400}
                client.chat_completions.return_value = {"choices": [{"finish_reason": reason,
                    "message": {"tool_calls": calls, "content": content}}]}
                sb = qa.WorkspaceBroker(ws)
                sb.write_file("victim", "orig")
                agent = qa.Q4MAgent(client, sb, verbose=False)
                task = {"id": "T", "title": "test", "files": ["victim"], "verify_id": "unittest"}
                if reason == "cancelled":
                    with self.assertRaises(qa.Cancelled):
                        agent.execute_task(task, 1)
                else:
                    agent.execute_task(task, 1)
                sb.close()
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
        self.auth = []
        self.counts = []
        self.pressure = False


def _start_mock_server(state: _MockServerState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            state.auth.append(self.headers.get("Authorization"))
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
            state.auth.append(self.headers.get("Authorization"))
            if self.path == "/api/tokenize":
                state.counts.append(req_body)
                n = 500 + sum(len(m.get("content") or "") // 3 for m in req_body["messages"])
                cap = state.pressure and len(req_body["messages"]) > 2
                resp = dict(tokens=n, max_ctx=state.max_ctx, turn_snap_eligible=not cap,
                            turn_snap_estimated_bytes=200 if cap else 50, turn_snap_max_host_bytes=100)
            else:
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

            sb = qa.WorkspaceBroker(ws)
            self.addCleanup(sb.close)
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
        with self.assertRaises(ValueError):
            qa.validate_plan_tasks([dict(id="t", files="a.py", verify_id="pytest")], {"pytest"})

        # 2. Fallback PATH shim handles bare `python`, `VAR=1 python`, `python&&python`,
        #    and leaves quoted strings & heredocs verbatim while never shadowing existing PATH.
        with tempfile.TemporaryDirectory() as ws:
            sb = qa.WorkspaceBroker(ws, allow_unsafe_shell=True, cmd_timeout=1)
            self.addCleanup(sb.close)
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

            timeout = sb.run_cmd("python3 -c 'import time; time.sleep(3)'")
            self.assertEqual(timeout["exit_code"], 124)
            self.assertIn("timed out", timeout["output"])
            text = qa.truncate_output("A" * 3000 + "B" * 3000, 200)
            self.assertIn("truncated", text)
            self.assertTrue(text.startswith("A") and text.endswith("B"))
            self.assertEqual(len(qa.truncate_output("X" * 200, 40)), 40)


def reply(*calls, content=None, reason=None, skip=None):
    tools = [{"id": str(i), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
             for i, (name, args) in enumerate(calls)]
    return {"choices": [{"finish_reason": reason or ("tool_calls" if calls else "stop"),
                         "message": {"content": content, "tool_calls": tools}}],
            "usage": {"prompt_tokens": 600, "completion_tokens": 50, "prompt_tokens_details":
                      {"cached_tokens": 250, "turn_snap_skip_reason": skip}}}


def plan(*tasks):
    return reply(content=json.dumps(dict(tasks=tasks)))


def write(content, path="a.py"):
    return "write_file", dict(path=path, content=content)


def verify(vid="check"):
    return "run_verify", dict(verify_id=vid)


def result(request, name):
    return json.loads(next(m["content"] for m in reversed(request["messages"]) if m.get("name") == name))


FINISH = ("finish_task", dict(summary="private response"))
TASK = dict(id="T1", title="Create a.py", files=["a.py"], verify_id="check")
SHELL = ("run_cmd", {"cmd": "echo hi"})


class TestController(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Path(tmp.name)
        self.state = _MockServerState([], 4096)
        srv, port = _start_mock_server(self.state)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.url = f"http://127.0.0.1:{port}"
        self.client = qa.LocalLLMClient(self.url)
        self.b = qa.WorkspaceBroker(self.ws)
        self.addCleanup(self.b.close)
        self.b.register(qa.VerifyCommand("check", [sys.executable, "-B", "a.py"]))

    def agent(self, *script, **opts):
        self.state.script = list(script)
        return qa.Q4MAgent(self.client, self.b, verbose=False, **opts)

    def test_reasoning_effort_and_replay(self):
        turn = reply(write("pass"))
        turn["choices"][0]["message"]["reasoning_content"] = "plan"
        agent = self.agent(plan(TASK), turn, reply(verify(), FINISH), reasoning_effort="low")
        self.assertEqual(agent.run("create").tasks_completed, 1)
        for req in self.state.counts + self.state.requests:
            self.assertEqual(req["reasoning_effort"], "low")
            self.assertNotIn("think", req)
        history = self.state.requests[-1]["messages"]
        self.assertEqual(next(m for m in history if m["role"] == "assistant")["reasoning_content"], "plan")
        with self.assertRaises(ValueError):
            self.client.tokenize([], [], think=False, reasoning_effort="high")

    def test_plan_validation(self):
        for tasks in ([], [TASK] * 9, [TASK, TASK], [dict(TASK, id=" ")], [dict(TASK, depends_on=["x"])],
                      [dict(TASK, depends_on=["b"]), dict(TASK, id="b", depends_on=["T1"])],
                      [dict(TASK, files=[])], [dict(TASK, files=["../x"])], [dict(TASK, verify_id="bad")],
                      [dict(TASK, verify_cmd="touch bad")], [dict(id="a", files=["a"])]):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                qa.validate_plan_tasks(tasks, self.b.commands)
        tasks = qa.validate_plan_tasks([dict(TASK, depends_on=["b"]), dict(id="b", scope="workspace")],
                                       self.b.commands, "check")
        self.assertEqual([t["id"] for t in tasks], ["b", "T1"])
        self.assertEqual(tasks[0]["verify_id"], "check")

    def test_default_denies_shell_scope_and_stale_pass(self):
        agent = self.agent(plan(TASK), reply(write("bad"), SHELL), reply(write("bad", "outside")),
                           reply(write("x=1"), verify(), FINISH, write("x=2")), reply(content="all done"),
                           reply(verify(), FINISH))
        tel = agent.run("create")
        self.assertEqual(tel.tasks_completed, 1)
        self.assertFalse((self.ws / "outside").exists())
        self.assertNotIn("run_cmd", [t["function"]["name"] for t in self.state.requests[1]["tools"]])
        self.assertIn("workspace revision", result(self.state.requests[4], "finish_task")["error"])
        self.assertEqual(len(self.state.requests), 6)
        self.assertTrue(self.state.requests[0]["think"])
        self.assertTrue(all(not r["think"] for r in self.state.requests[1:]))
        self.assertIn("- [x] **T1", (self.ws / "PLAN.md").read_text())

    def test_length_then_failed_verification_and_fix(self):
        agent = self.agent(plan(TASK), reply(write("lost"), reason="length"),
                           reply(write("assert False"), verify(), FINISH),
                           reply(write("assert True"), verify(), FINISH))
        tel = agent.run("fix", final_verify="python3 -B a.py")
        self.assertEqual(tel.continuations, 1)
        self.assertEqual(tel.tasks_completed, 1)
        self.assertTrue(tel.final_verify_ok)
        self.assertGreater(tel.total_cached_tokens, 0)
        self.assertFalse(result(self.state.requests[3], "run_verify")["passed"])

    def test_dependency_gating_and_prose(self):
        agent = self.agent(plan(TASK, dict(TASK, id="T2", depends_on=["T1"])),
                           reply(write("pass"), verify()), reply(content="done"), max_steps_per_task=2)
        tel = agent.run("create")
        self.assertEqual([r["status"] for r in tel.task_results], ["failed", "skipped"])
        self.assertEqual(len(self.state.requests), 3)

    def test_predictive_compaction_preserves_state_and_history(self):
        (self.ws / "huge").write_text("Z" * 20000)
        read = ("read_file", {"path": "huge"})
        # After compaction truncates the huge unconsumed read, a bounded excerpt
        # is retained in latest_tool_results, identical calls stay blocked across
        # compaction (narrower ranges have distinct signatures).
        agent = self.agent(plan(TASK), reply(write("pass"), verify(), read),
                           reply(read), reply(FINISH))
        tel = agent.run("private goal")
        self.assertEqual((tel.compactions, tel.loop_breaks, tel.tasks_completed), (1, 1, 1))
        self.assertEqual(len(self.state.counts), 4)
        self.assertIn("Z" * 1000, json.dumps(self.state.counts[1]))
        for req, count in zip(self.state.requests[1:], [self.state.counts[i] for i in (0, 2, 3)]):
            self.assertEqual(count, {k: req[k] for k in ("messages", "think", "tools")})
            self.assertEqual(req["messages"][0]["content"], qa.BUILDER_SYSTEM_PROMPT)
            self.assertEqual(req["tools"], qa.AGENT_TOOLS)
            self.assertNotIn("Z" * 1000, json.dumps(req))
        facts = json.loads(self.state.requests[2]["messages"][1]["content"])
        self.assertEqual(facts["goal"], "private goal")
        self.assertEqual(facts["modified_files"]["a.py"], self.b.revisions["a.py"])
        self.assertTrue(facts["verification"]["check"]["passed"])
        obs = facts.get("latest_tool_results") or []
        read_obs = [o for o in obs if o["tool"] == "read_file"]
        self.assertEqual(len(read_obs), 1)
        self.assertTrue(read_obs[0]["truncated"])
        self.assertIn("ZZZ", read_obs[0]["excerpt"])
        self.assertEqual(result(self.state.requests[3], "read_file")["blocked"], "duplicate_call")

    def test_snapshot_pressure_and_health_fallback(self):
        self.state.pressure = True
        self.client.health = Mock(side_effect=OSError())
        agent = self.agent(plan(TASK), reply(write("pass")), reply(verify(), FINISH))
        tel = agent.run("create")
        self.assertEqual((tel.max_ctx, tel.compactions), (4096, 1))
        self.assertEqual(len(self.state.requests[2]["messages"]), 2)

    def test_duplicate_loop_breaker_missing_files_and_final_repair(self):
        self.b.allow_unsafe_shell = True
        agent = self.agent(plan(TASK), reply(FINISH), reply(SHELL), reply(SHELL),
                           reply(("run_cmd", {"cmd": "echo 'VAL = 1' > a.py"})),
                           reply(SHELL, verify(), FINISH),
                           reply(("edit_file", dict(path="a.py", old_text="1", new_text="2")),
                                 verify("final"), FINISH))
        tel = agent.run("create", final_verify="python3 -B -c 'import a; assert a.VAL == 2'")
        self.assertEqual((tel.repair_attempts, tel.loop_breaks, tel.edits), (1, 1, 1))
        self.assertEqual(tel.tasks_completed, 1)
        self.assertTrue(tel.final_verify_ok)
        req = self.state.requests[4]
        self.assertEqual(req["temperature"], .1)
        self.assertEqual(result(req, "run_cmd")["blocked"], "duplicate_call")
        self.assertIn("missing required target file(s): a.py", result(req, "finish_task")["error"])

    def test_failed_task_reconciled_only_after_repair(self):
        agent = self.agent(plan(TASK), reply(write("assert False"), verify(), FINISH),
                           reply(write("pass"), verify("final"), FINISH), max_steps_per_task=1)
        tel = agent.run("fix", final_verify="python3 -B a.py")
        self.assertTrue(tel.final_verify_ok)
        self.assertEqual(tel.tasks_completed, 1)
        self.assertTrue(tel.task_results[0]["ok"])

    def test_later_edit_invalidates_earlier_task(self):
        self.b.register(qa.VerifyCommand("second", [sys.executable, "-B", "-c", "pass"]))
        agent = self.agent(plan(TASK, dict(TASK, id="T2", verify_id="second", depends_on=["T1"])),
                           reply(write("pass"), verify(), FINISH),
                           reply(write("assert False"), verify("second"), FINISH),
                           no_disk_artifacts=True)
        tel = agent.run("create")
        self.assertFalse(tel.final_verify_ok)
        self.assertEqual([r["status"] for r in tel.task_results], ["failed", "verified"])

    def test_repeated_failure_stops_repair(self):
        agent = self.agent(plan(TASK), reply(write("pass"), verify(), FINISH),
                           reply(write("x=1"), verify("final")), reply(write("x=2")),
                           repair_steps=5)
        tel = agent.run("create", final_verify="python3 -B -c 'exit(2)'")
        self.assertFalse(tel.final_verify_ok)
        self.assertEqual(tel.repair_attempts, 1)
        self.assertEqual(len(self.state.script), 1)
        self.assertEqual((self.ws / "a.py").read_text(), "x=1")

    def test_repair_caps_and_repeat(self):
        for opts in [dict(repair_steps=0), dict(repair_timeout_s=0), dict(repair_max_cmds=0),
                     dict(repair_steps=1)]:
            with self.subTest(opts=opts):
                self.b = qa.WorkspaceBroker(self.ws, verify_commands=[self.b.commands["check"]])
                self.addCleanup(self.b.close)
                agent = self.agent(plan(TASK), reply(write("pass"), verify(), FINISH),
                                   reply(verify("final"), FINISH), **opts)
                tel = agent.run("create", final_verify="python3 -B -c 'exit(1)'")
                self.assertFalse(tel.final_verify_ok)
                self.assertEqual(tel.repair_attempts, int(opts.get("repair_steps") != 0))
                self.assertEqual(len(self.state.script), int(0 in opts.values()))

    def cli(self, *opts, cmd=None, goal="private goal"):
        ar, aw = os.pipe()
        cr, cw = os.pipe()
        os.write(aw, b"test-credential\r\n")
        os.close(aw)
        args = [sys.executable, qa.__file__, "--workspace", str(self.ws), "--goal-stdin",
                "--base-url", self.url, "--events-jsonl", "--auth-token-fd", str(ar),
                "--control-fd", str(cr), "--no-disk-artifacts", "--report-json", str(self.ws / "report"),
                "--verify-cmd", "check=" + json.dumps(cmd or [sys.executable, "-B", "a.py"]), *opts]
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, pass_fds=(ar, cr))
        os.close(ar)
        os.close(cr)
        def close_cw(fd=cw):
            try:
                os.close(fd)
            except OSError:
                pass
        self.addCleanup(close_cw)
        proc.stdin.write(goal)
        proc.stdin.close()
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.stderr.close)
        self.addCleanup(proc.wait, 5)
        self.addCleanup(proc.kill)
        return proc, cw

    def check_events(self, lines, status):
        events = [json.loads(line) for line in lines]
        self.assertTrue(all(e["v"] == 1 for e in events))
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events)+1)))
        self.assertEqual(len({e["run_id"] for e in events}), 1)
        self.assertTrue(all(len(line.encode()) <= 1025 for line in lines))
        self.assertEqual(events[-1]["data"]["status"], status)
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[0], "run.started")
        self.assertEqual(kinds[-1], "run.finished")
        self.assertEqual(kinds.count("run.finished"), 1)
        for secret in ("private", "test-credential", str(self.ws), "/host/path"):
            self.assertNotIn(secret, "".join(lines))
        return set(kinds)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Seatbelt")
    def test_sandbox_events_and_report(self):
        for enabled in (False, True):
            self.state.script = [plan(TASK), reply(write("pass"), verify(), FINISH)]
            proc, _ = self.cli(*(["--sandbox"] if enabled else []))
            lines = proc.stdout.readlines()
            self.check_events(lines, "verified")
            for line in (lines[0], lines[-1]):
                self.assertIs(json.loads(line)["data"]["sandbox"], enabled)
            with qa.WorkspaceBroker(self.ws, sandbox=enabled) as broker:
                agent = qa.Q4MAgent(self.client, broker, verbose=False)
                self.assertIs(agent.tel.to_dict()["sandbox"], enabled)

    def test_workbench_reviewed_plan(self):
        goal = json.dumps(dict(goal="private goal", revisions={"a.py": "missing"}, commands=1, seconds=10))
        self.state.script = [reply(write("pass"), verify(), FINISH)]
        proc, fd = self.cli("--workbench-brief", "--require-approval", goal=goal,
                            cmd=[sys.executable, "-I", "-B", "-S", "-c", "import sys; assert sys.argv[1:] == ['a.py']"])
        lines = []
        for line in proc.stdout:
            lines.append(line)
            e = json.loads(line)
            if e["type"] == "approval.required":
                if e["data"]["tool"] == "write_file":
                    self.assertEqual(e["data"]["file_index"], 0)
                os.write(fd, (json.dumps(dict(cmd="approve", id=e["data"]["id"])) + "\n").encode())
        self.check_events(lines, "verified")
        self.assertEqual(os.listdir(self.ws), ["a.py"])
        self.assertEqual((self.ws / "a.py").read_text(), "pass")
        proc, _ = self.cli("--workbench-brief", goal=goal)
        self.check_events(proc.stdout.readlines(), "stale_revision")

    def test_workbench_scope_and_concurrent_change(self):
        agent = self.agent()
        agent.reviewed_files = {"allowed": "missing"}
        self.b.bind_revisions(agent.reviewed_files)
        self.assertEqual(agent._tool("list_files", {}, {}), {"files": ["allowed"]})
        for name in ("write_file", "edit_file", "read_file"):
            self.assertEqual(agent._tool(name, {"path": "other"}, {})["error"], "outside reviewed scope")
        self.b.write_file("allowed", "first")
        (self.ws / "allowed").write_text("external change")
        with self.assertRaises(qa.StaleRevision):
            self.b.write_file("allowed", "second")
        self.assertEqual((self.ws / "allowed").read_text(), "external change")

    def test_private_cli_events_and_approval(self):
        self.state.script = [plan(dict(TASK, id="/host/path", title="private title")),
                             reply(write("print('private output')"), verify(), FINISH)]
        proc, fd = self.cli("--require-approval")
        lines = []
        for line in proc.stdout:
            lines.append(line)
            e = json.loads(line)
            if e["type"] == "approval.required":
                os.write(fd, (json.dumps(dict(cmd="approve", id=e["data"]["id"])) + "\n").encode())
        self.assertEqual(proc.wait(timeout=5), 0, proc.stderr.read())
        kinds = self.check_events(lines, "verified")
        self.assertTrue({"plan.ready", "task.started", "tool.started", "tool.finished", "model.finished",
                         "verification.finished", "change.applied", "approval.required"} <= kinds)
        self.assertEqual(os.listdir(self.ws), ["a.py"])
        self.assertTrue(self.state.auth and all(x == "Bearer test-credential" for x in self.state.auth))
        self.assertIn("private goal", json.dumps(self.state.requests[0]))

    def test_decline(self):
        self.state.script = [plan(TASK), reply(write("private"), FINISH)]
        proc, fd = self.cli("--require-approval", "--max-steps-per-task", "1")
        lines = []
        for line in proc.stdout:
            lines.append(line)
            e = json.loads(line)
            if e["type"] == "approval.required":
                os.write(fd, (json.dumps(dict(cmd="decline", id=e["data"]["id"])) + "\n").encode())
        self.check_events(lines, "failed")
        self.assertEqual(os.listdir(self.ws), [])

    def test_cooperative_cancel_during_command(self):
        self.state.script = [plan(TASK), reply(write("private"), verify(), FINISH)]
        proc, fd = self.cli(cmd=[sys.executable, "-c", "open('ready','w').close();import time;time.sleep(20)"])
        deadline = time.monotonic() + 6
        while not (self.ws / "ready").exists() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue((self.ws / "ready").exists())
        os.write(fd, b'{"cmd":"can')
        os.write(fd, b'cel"}\n')
        self.assertNotEqual(proc.wait(timeout=3), 0)
        self.check_events(proc.stdout.readlines(), "cancelled")

    def test_control_fd_eof_cancels_running_command(self):
        self.state.script = [plan(TASK), reply(write("private"), verify(), FINISH)]
        proc, fd = self.cli(cmd=[sys.executable, "-c", "open('ready2','w').close();import time;time.sleep(20)"])
        deadline = time.monotonic() + 6
        while not (self.ws / "ready2").exists() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue((self.ws / "ready2").exists())
        os.close(fd)
        self.assertNotEqual(proc.wait(timeout=3), 0)
        self.check_events(proc.stdout.readlines(), "cancelled")

    def test_tokenize_legacy_only_and_cap_feedback(self):
        from urllib.error import HTTPError
        for code in (404, 401, 503):
            client = qa.LocalLLMClient(self.url)
            client._request = Mock(side_effect=HTTPError(self.url, code, "err", {}, io.BytesIO()))
            if code == 404:
                self.assertGreater(client.tokenize([], qa.AGENT_TOOLS)["tokens"], 100)
            else:
                with self.assertRaises(HTTPError):
                    client.tokenize([], qa.AGENT_TOOLS)
        agent = self.agent(plan(TASK), reply(write("pass"), skip="cap"), reply(verify(), FINISH))
        self.assertEqual(agent.run("create").compactions, 1)

    def test_no_fallback_recovery_disables_text_tool_recovery(self):
        raw_choice = {
            "finish_reason": "stop",
            "message": {"content": '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>'},
        }
        a_on = self.agent()
        calls_on, err_on = a_on._turn_calls(raw_choice, 1)
        self.assertEqual(err_on, None)
        self.assertEqual(len(calls_on), 1)
        a_off = self.agent()
        a_off.fallback_recovery = False
        calls_off, err_off = a_off._turn_calls(raw_choice, 1)
        self.assertEqual(calls_off, [])
        self.assertEqual(err_off, "No complete structured call")


if __name__ == "__main__":
    unittest.main()
