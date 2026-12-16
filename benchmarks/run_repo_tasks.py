#!/usr/bin/env python3
"""Controlled real multi-turn autonomous repository coding benchmark:
qwen4-metal (turn_snap + adaptive N-gram + NVFP4 KV) vs upstream llama.cpp
(llama-server with --cache-reuse prompt caching enabled).

Runs 3 identical multi-file Python repository tasks through the exact same
`tools/q4m_agent.py` + Seatbelt-sandboxed descriptor-relative broker on the
same GGUF checkpoint, measuring:
  - Independent unittest verification pass/fail
  - Tasks completed / total
  - Wall-clock seconds (per task and total, excluding model load; load time reported separately)
  - Turns, tool calls, total prompt tokens, cached prompt tokens, fresh prompt tokens
  - Server peak physical memory footprint and max RSS (via `/usr/bin/time -l`)

Outputs numeric JSON telemetry only (no prompt or completion text saved).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from q4m_broker import VerifyCommand, WorkspaceBroker  # noqa: E402
from run_agent_ablation import (  # noqa: E402
    FIXED_TOOLS,
    FROZEN_GOAL,
    FROZEN_PLAN,
    SEED_PARSER_PY,
    SEED_TEST_PY,
    build_fixed_transcript,
)
from run_llamacpp_compare import _check_studio_ollama_guard  # noqa: E402
from run_suite import get_host_info  # noqa: E402

_RE_PEAK_FOOTPRINT = re.compile(r"(\d+)\s+peak memory footprint")
_RE_MAX_RSS = re.compile(r"(\d+)\s+maximum resident set size")


# ---------------------------------------------------------------------------
# Frozen 3-task multi-file repository benchmark cohort
# ---------------------------------------------------------------------------
INTERVALS_PY = '''"""Half-open integer interval utilities."""

from __future__ import annotations

from typing import List, Tuple


def merge_intervals(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent [start, end) intervals in sorted order."""
    if not spans:
        return []
    ordered = sorted(spans)
    merged: List[Tuple[int, int]] = []
    for start, end in ordered:
        # BUG: allows inverted intervals (end < start) and only merges strictly overlapping (<) not touching (<=)
        if not merged or start >= merged[-1][1]:
            merged.append((start, end))
        else:
            prev_s, prev_e = merged[-1]
            merged[-1] = (prev_s, max(prev_e, end))
    return merged
'''

TEST_INTERVALS_PY = '''import unittest
from intervals import merge_intervals


class TestIntervals(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(merge_intervals([(5, 8), (1, 3)]), [(1, 3), (5, 8)])

    def test_overlap_and_touching(self):
        self.assertEqual(merge_intervals([(1, 4), (4, 6), (5, 9)]), [(1, 9)])

    def test_inverted_raises(self):
        with self.assertRaises(ValueError):
            merge_intervals([(5, 2)])


if __name__ == "__main__":
    unittest.main()
'''

TASK2_GOAL = (
    "Fix intervals.py so merge_intervals rejects inverted intervals (end < start) with ValueError, "
    "merges touching intervals (start <= prev_end), and ignores zero-length empty intervals (start == end). "
    "Add a helper total_covered(spans) returning the total covered integer length after merging. "
    "Add tests for empty intervals and total_covered in test_intervals.py and verify python3 -m unittest test_intervals.py passes."
)

TASK2_PLAN = {
    "tasks": [
        {
            "id": "T1",
            "title": "Fix merge_intervals validation/touching merge and add total_covered in intervals.py",
            "files": ["intervals.py"],
            "scope": "files",
            "depends_on": [],
            "verify_id": "unit",
            "acceptance": "merge_intervals rejects end < start, skips start == end, merges touching spans, and total_covered sums merged lengths",
            "constraints": "Keep stdlib-only Python and preserve existing signature.",
        },
        {
            "id": "T2",
            "title": "Add unit tests for empty intervals and total_covered in test_intervals.py",
            "files": ["test_intervals.py"],
            "scope": "files",
            "depends_on": ["T1"],
            "verify_id": "unit",
            "acceptance": "test_intervals.py covers empty spans and total_covered and passes unittest",
            "constraints": "Do not weaken existing tests.",
        },
    ]
}

SCHEMA_PY = '''"""Minimal configuration schema validation helpers."""

from __future__ import annotations

from typing import Any, Dict


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate migrated config has version == 2, non-empty host, and port in 1..65535."""
    if cfg.get("version") != 2:
        raise ValueError("expected version 2")
    host = cfg.get("host")
    if not isinstance(host, str) or not host.strip():
        raise ValueError("invalid host")
    port = cfg.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or port < 1 or port > 65535:
        raise ValueError("invalid port")
'''

MIGRATOR_PY = '''"""Upgrade v1 service configs to v2 without mutating inputs."""

from __future__ import annotations

from typing import Any, Dict
from schema import validate_config


def migrate_v1_to_v2(cfg: Dict[str, Any], overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Return a new v2 config dict with shallow+nested limits merged and validated."""
    # BUG: mutates caller dict and nested limits dict in place, and forgets to set version=2.
    out = cfg
    if overrides:
        for k, v in overrides.items():
            if k == "limits" and isinstance(v, dict) and isinstance(out.get("limits"), dict):
                out["limits"].update(v)
            else:
                out[k] = v
    validate_config(out)
    return out
'''

TEST_MIGRATOR_PY = '''import unittest
from migrator import migrate_v1_to_v2


class TestMigrator(unittest.TestCase):
    def test_upgrades_and_does_not_mutate_input(self):
        src = {"version": 1, "host": "127.0.0.1", "port": 8484, "limits": {"max_ctx": 4096}}
        res = migrate_v1_to_v2(src, {"limits": {"max_gpu_gb": 24}})
        self.assertEqual(res["version"], 2)
        self.assertEqual(res["limits"], {"max_ctx": 4096, "max_gpu_gb": 24})
        self.assertEqual(src["version"], 1)
        self.assertEqual(src["limits"], {"max_ctx": 4096})

    def test_invalid_port_rejected(self):
        src = {"version": 1, "host": "127.0.0.1", "port": 70000}
        with self.assertRaises(ValueError):
            migrate_v1_to_v2(src)


if __name__ == "__main__":
    unittest.main()
'''

TASK3_GOAL = (
    "Fix migrator.py so migrate_v1_to_v2 returns a fresh copy without mutating cfg or nested limits, "
    "sets version to 2, merges nested limits dicts cleanly, and validates via validate_config. "
    "Also extend schema.py to reject negative limits values if limits is present, and add a unit test "
    "for negative limits in test_migrator.py so python3 -m unittest test_migrator.py passes."
)

TASK3_PLAN = {
    "tasks": [
        {
            "id": "T1",
            "title": "Validate non-negative limits in schema.py and fix non-mutating v2 migration in migrator.py",
            "files": ["schema.py", "migrator.py"],
            "scope": "files",
            "depends_on": [],
            "verify_id": "unit",
            "acceptance": "migrate_v1_to_v2 does not mutate inputs, sets version=2, merges limits, and schema.py rejects negative limits values",
            "constraints": "Keep stdlib-only Python.",
        },
        {
            "id": "T2",
            "title": "Add negative-limit test in test_migrator.py and verify unittest passes",
            "files": ["test_migrator.py"],
            "scope": "files",
            "depends_on": ["T1"],
            "verify_id": "unit",
            "acceptance": "test_migrator.py tests negative limits rejection and full suite passes",
            "constraints": "Do not weaken existing tests.",
        },
    ]
}

REF_TEST_KV_PARSER_PY = '''import unittest
from kv_parser import parse_entries, top_keys


class RefTestParser(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(parse_entries("a=1\\nb=2\\n"), {"a": 1, "b": 2})

    def test_comments_and_blanks(self):
        self.assertEqual(parse_entries("# hdr\\n\\n x = 3 \\n"), {"x": 3})

    def test_duplicate_keys_sum(self):
        self.assertEqual(parse_entries("a=2\\na=5\\nb=1\\n"), {"a": 7, "b": 1})

    def test_empty_key_raises(self):
        with self.assertRaises(ValueError):
            parse_entries(" = 4\\n")

    def test_top_keys_ordering_and_ties(self):
        self.assertEqual(
            top_keys({"b": 3, "a": 3, "c": 5, "d": 1}, 3),
            [("c", 5), ("a", 3), ("b", 3)],
        )


if __name__ == "__main__":
    unittest.main()
'''

REF_TEST_INTERVALS_PY = '''import unittest
from intervals import merge_intervals, total_covered


class RefTestIntervals(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(merge_intervals([(5, 8), (1, 3)]), [(1, 3), (5, 8)])

    def test_overlap_and_touching(self):
        self.assertEqual(merge_intervals([(1, 4), (4, 6), (5, 9)]), [(1, 9)])

    def test_inverted_raises(self):
        with self.assertRaises(ValueError):
            merge_intervals([(5, 2)])

    def test_empty_intervals_ignored(self):
        self.assertEqual(merge_intervals([(2, 2), (1, 3), (3, 3)]), [(1, 3)])
        self.assertEqual(merge_intervals([(4, 4)]), [])

    def test_total_covered(self):
        self.assertEqual(total_covered([(1, 4), (4, 6), (10, 10), (8, 12)]), 9)


if __name__ == "__main__":
    unittest.main()
'''

REF_TEST_MIGRATOR_PY = '''import unittest
from migrator import migrate_v1_to_v2
from schema import validate_config


class RefTestMigrator(unittest.TestCase):
    def test_upgrades_and_does_not_mutate_input(self):
        src = {"version": 1, "host": "127.0.0.1", "port": 8484, "limits": {"max_ctx": 4096}}
        res = migrate_v1_to_v2(src, {"limits": {"max_gpu_gb": 24}})
        self.assertEqual(res["version"], 2)
        self.assertEqual(res["limits"], {"max_ctx": 4096, "max_gpu_gb": 24})
        self.assertEqual(src["version"], 1)
        self.assertEqual(src["limits"], {"max_ctx": 4096})

    def test_invalid_port_rejected(self):
        src = {"version": 1, "host": "127.0.0.1", "port": 70000}
        with self.assertRaises(ValueError):
            migrate_v1_to_v2(src)

    def test_negative_limits_rejected(self):
        with self.assertRaises(ValueError):
            validate_config({"version": 2, "host": "127.0.0.1", "port": 8484, "limits": {"max_ctx": -1}})
        with self.assertRaises(ValueError):
            migrate_v1_to_v2({"version": 1, "host": "127.0.0.1", "port": 8484}, {"limits": {"max_gpu_gb": -2}})


if __name__ == "__main__":
    unittest.main()
'''

REPO_TASKS = [
    {
        "id": "kv_parser",
        "files": {"kv_parser.py": SEED_PARSER_PY, "test_kv_parser.py": SEED_TEST_PY},
        "goal": FROZEN_GOAL,
        "plan": FROZEN_PLAN,
        "test_file": "test_kv_parser.py",
        "reference_test": REF_TEST_KV_PARSER_PY,
    },
    {
        "id": "interval_ledger",
        "files": {"intervals.py": INTERVALS_PY, "test_intervals.py": TEST_INTERVALS_PY},
        "goal": TASK2_GOAL,
        "plan": TASK2_PLAN,
        "test_file": "test_intervals.py",
        "reference_test": REF_TEST_INTERVALS_PY,
    },
    {
        "id": "config_migrator",
        "files": {"schema.py": SCHEMA_PY, "migrator.py": MIGRATOR_PY, "test_migrator.py": TEST_MIGRATOR_PY},
        "goal": TASK3_GOAL,
        "plan": TASK3_PLAN,
        "test_file": "test_migrator.py",
        "reference_test": REF_TEST_MIGRATOR_PY,
    },
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(port: int, method: str, path: str, timeout: int = 10) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _start_timed_server(cmd: List[str], port: int, kind: str) -> Tuple[subprocess.Popen, float, Path]:
    fd, err_str = tempfile.mkstemp(prefix=f"q4m_task_srv_{kind}_", suffix=".stderr")
    os.close(fd)
    err_path = Path(err_str)
    with open(err_path, "wb") as err_f:
        t0 = time.monotonic()
        proc = subprocess.Popen(
            ["/usr/bin/time", "-l", *cmd],
            stdout=subprocess.DEVNULL,
            stderr=err_f,
            start_new_session=True,
        )
    deadline = time.monotonic() + 240.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            txt = err_path.read_text(encoding="utf-8", errors="replace")
            err_path.unlink(missing_ok=True)
            raise RuntimeError(f"{kind} server exited early (rc={proc.returncode}): {txt[-500:]}")
        try:
            h = _http_json(port, "GET", "/health", timeout=3)
            if (kind == "qwen4-metal" and h.get("loaded")) or (kind == "llama.cpp" and h.get("status") == "ok"):
                return proc, time.monotonic() - t0, err_path
        except Exception:
            pass
        time.sleep(0.4)
    _stop_timed_server(proc, err_path)
    raise RuntimeError(f"{kind} server timed out waiting for readiness")


def _stop_timed_server(proc: subprocess.Popen, err_path: Path) -> Dict[str, Any]:
    try:
        # Send SIGTERM to the child process group so /usr/bin/time catches child exit and prints peak memory stats
        # Wait: /usr/bin/time itself handles SIGTERM poorly if sent directly to time; find child server PID first!
        children = subprocess.check_output(["pgrep", "-P", str(proc.pid)], text=True).split()
        for cp in children:
            os.kill(int(cp), signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
    txt = err_path.read_text(encoding="utf-8", errors="replace") if err_path.exists() else ""
    err_path.unlink(missing_ok=True)
    res: Dict[str, Any] = {}
    mf = _RE_PEAK_FOOTPRINT.search(txt)
    mr = _RE_MAX_RSS.search(txt)
    if mf:
        res["peak_footprint_mb"] = round(int(mf.group(1)) / 1048576.0, 1)
    if mr:
        res["max_rss_mb"] = round(int(mr.group(1)) / 1048576.0, 1)
    return res


def _http_post_json(port: int, path: str, body: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _LlamaAgentAdapter:
    """Thin loopback shim exposing q4m_agent's /health max_ctx and /api/tokenize
    metadata endpoints for upstream llama-server while forwarding /v1/chat/completions
    verbatim. Prevents q4m_agent from defaulting llama-server to max_ctx=4096 and
    triggering spurious per-turn compaction."""

    def __init__(self, backend_port: int, max_ctx: int) -> None:
        self.backend_port = backend_port
        self.max_ctx = max_ctx
        adapter = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                try:
                    data = _http_json(adapter.backend_port, "GET", self.path, timeout=15)
                    if self.path == "/health" and isinstance(data, dict):
                        data["max_ctx"] = adapter.max_ctx
                    raw = json.dumps(data).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except urllib.error.HTTPError as exc:
                    raw = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    if self.path == "/api/tokenize":
                        # Render chat messages via llama-server's /apply-template when available
                        # (falling back to JSON serialization) before counting via /tokenize.
                        req_obj = json.loads(body.decode("utf-8"))
                        msgs = req_obj.get("messages", [])
                        try:
                            tpl = _http_post_json(
                                adapter.backend_port,
                                "/apply-template",
                                {"messages": msgs},
                                timeout=30,
                            )
                            text = str(tpl.get("prompt", ""))
                        except Exception:
                            text = json.dumps(msgs, ensure_ascii=False)
                        if req_obj.get("tools"):
                            text += "\n" + json.dumps(req_obj.get("tools"), ensure_ascii=False)
                        tok_resp = _http_post_json(
                            adapter.backend_port,
                            "/tokenize",
                            {"content": text, "add_special": False},
                            timeout=30,
                        )
                        n_tok = len(tok_resp.get("tokens") or [])
                        out = json.dumps({"tokens": n_tok, "max_ctx": adapter.max_ctx}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                        return
                    url = f"http://127.0.0.1:{adapter.backend_port}{self.path}"
                    req = urllib.request.Request(
                        url,
                        data=body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(req, timeout=300) as resp:
                        raw = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                except urllib.error.HTTPError as exc:
                    raw = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._srv.server_address[1])
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "_LlamaAgentAdapter":
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._srv.shutdown()
        self._thread.join(timeout=5)
        self._srv.server_close()


def _run_fixed_transcript_on_port(
    kind: str,
    config_name: str,
    port: int,
    num_turns: int = 10,
    max_tokens: int = 32,
) -> Dict[str, Any]:
    prefixes = build_fixed_transcript(num_turns)
    turns: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    for idx, msgs in enumerate(prefixes):
        t0 = time.monotonic()
        payload: Dict[str, Any] = {
            "model": "qwen4",
            "messages": msgs,
            "tools": FIXED_TOOLS,
            "tool_choice": "auto",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        if kind == "qwen4-metal":
            payload["think"] = False
        resp = _http_post_json(port, "/v1/chat/completions", payload, timeout=300)
        dt = time.monotonic() - t0
        usage = resp.get("usage", {})
        details = usage.get("prompt_tokens_details") or {}
        timings = resp.get("timings") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(details.get("cached_tokens", timings.get("cache_n", 0)) or 0)
        comp = int(usage.get("completion_tokens", 0))
        turns.append(
            {
                "turn": idx + 1,
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "fresh_prompt_tokens": max(0, pt - ct),
                "completion_tokens": comp,
                "wall_s": round(dt, 3),
            }
        )
        print(
            f"  [{config_name}/fixed] turn {idx+1}/{len(prefixes)}: "
            f"pt={pt} cached={ct} fresh={max(0, pt-ct)} comp={comp} wall={dt:.2f}s",
            flush=True,
        )
    wall_total = time.monotonic() - t_start
    tot_pt = sum(t["prompt_tokens"] for t in turns)
    tot_ct = sum(t["cached_tokens"] for t in turns)
    tot_fresh = sum(t["fresh_prompt_tokens"] for t in turns)
    return {
        "num_turns": len(turns),
        "wall_s": round(wall_total, 3),
        "turn10_wall_s": turns[-1]["wall_s"] if turns else 0.0,
        "total_prompt_tokens": tot_pt,
        "total_cached_tokens": tot_ct,
        "fresh_prompt_tokens": tot_fresh,
        "cache_hit_ratio": round(tot_ct / tot_pt, 4) if tot_pt else 0.0,
        "turns": turns,
    }


def _run_engine_cohort(
    kind: str,
    config_name: str,
    server_cmd: List[str],
    port: int,
    agent_script: Path,
    profile: str,
    model_name: str,
    max_ctx: int = 32768,
    use_sandbox: bool = True,
) -> Dict[str, Any]:
    _check_studio_ollama_guard(profile)
    print(f"[repo_tasks] starting {config_name} on port {port}...", flush=True)
    proc, load_s, err_path = _start_timed_server(server_cmd, port, kind)
    task_results: List[Dict[str, Any]] = []
    fixed_res: Dict[str, Any] = {}
    q4m_health_final: Dict[str, Any] = {}
    adapter: Optional[_LlamaAgentAdapter] = None
    try:
        fixed_res = _run_fixed_transcript_on_port(kind, config_name, port, num_turns=10, max_tokens=32)
        agent_port = port
        if kind == "llama.cpp":
            adapter = _LlamaAgentAdapter(port, max_ctx=max_ctx)
            adapter.__enter__()
            agent_port = adapter.port
        for tspec in REPO_TASKS:
            with tempfile.TemporaryDirectory(prefix=f"q4m_repotask_{tspec['id']}_") as tmp:
                ws = Path(tmp) / "ws"
                ws.mkdir()
                for fname, fcontent in tspec["files"].items():
                    (ws / fname).write_text(fcontent, encoding="utf-8")
                plan_path = Path(tmp) / "plan.json"
                plan_path.write_text(json.dumps(tspec["plan"]), encoding="utf-8")
                test_file = tspec["test_file"]

                cmd = [
                    sys.executable,
                    str(agent_script),
                    "--workspace", str(ws),
                    "--goal", tspec["goal"],
                    "--base-url", f"http://127.0.0.1:{agent_port}",
                    "--plan-json", str(plan_path),
                    "--verify-cmd", f'unit={json.dumps([sys.executable, "-m", "unittest", test_file])}',
                    "--final-verify", f"{shlex.quote(sys.executable)} -m unittest {test_file}",
                    "--no-disk-artifacts",
                    "--max-steps-per-task", "16",
                    "--repair-steps", "2",
                    "--max-tokens", "2048",
                    "--temp", "0.0",
                    "--no-plan-think",
                    "--quiet",
                ]
                if use_sandbox:
                    cmd.append("--sandbox")

                print(f"  [{config_name}] task={tspec['id']}...", flush=True)
                t0 = time.monotonic()
                run_r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600, text=True)
                wall_s = time.monotonic() - t0

                # Sandboxed post-run verification:
                # 1. Run workspace test_file inside WorkspaceBroker (preserving Seatbelt isolation).
                # 2. Inject the harness-owned immutable reference test suite after agent exit and
                #    execute it inside the same sandboxed broker so agent edits to test_file cannot
                #    weaken or spoof verification.
                ref_name = f"_q4m_ref_{tspec['id']}.py"
                (ws / ref_name).write_text(tspec["reference_test"], encoding="utf-8")
                with WorkspaceBroker(
                    ws,
                    sandbox=use_sandbox,
                    cmd_timeout=30,
                    verify_commands=[
                        VerifyCommand("ws_unit", [sys.executable, "-m", "unittest", test_file], timeout_s=30),
                        VerifyCommand("ref_unit", [sys.executable, "-m", "unittest", ref_name], timeout_s=30),
                    ],
                ) as post_broker:
                    ws_res = post_broker.run_verify("ws_unit")
                    ref_res = post_broker.run_verify("ref_unit")
                ws_ok = bool(ws_res.get("passed"))
                ref_ok = bool(ref_res.get("passed"))
                tel: Dict[str, Any] = {}
                try:
                    tel = json.loads(run_r.stdout)
                except Exception:
                    tel = {"parse_error": True}

                tot_pt = int(tel.get("total_prompt_tokens", 0))
                tot_ct = int(tel.get("total_cached_tokens", 0))
                rec = {
                    "task_id": tspec["id"],
                    "rc": run_r.returncode,
                    "status": "verified" if (run_r.returncode == 0 and ws_ok and ref_ok) else "failed",
                    "workspace_unittest_ok": ws_ok,
                    "reference_unittest_ok": ref_ok,
                    "independent_unittest_ok": ref_ok,
                    "post_verify_sandboxed": use_sandbox,
                    "wall_s": round(wall_s, 3),
                    "tasks_completed": int(tel.get("tasks_completed", 0)),
                    "tasks_total": int(tel.get("tasks_total", 0)),
                    "total_turns": int(tel.get("total_turns", 0)),
                    "total_tool_calls": int(tel.get("total_tool_calls", 0)),
                    "total_prompt_tokens": tot_pt,
                    "total_cached_tokens": tot_ct,
                    "fresh_prompt_tokens": max(0, tot_pt - tot_ct),
                    "cache_hit_ratio": round(tot_ct / tot_pt, 4) if tot_pt else 0.0,
                    "total_completion_tokens": int(tel.get("total_completion_tokens", 0)),
                    "edits": int(tel.get("edits", 0)),
                    "compactions": int(tel.get("compactions", 0)),
                    "loop_breaks": int(tel.get("loop_breaks", 0)),
                    "repair_attempts": int(tel.get("repair_attempts", 0)),
                    "task_statuses": [
                        {
                            "id": tr.get("id"),
                            "status": tr.get("status"),
                            "ok": tr.get("ok"),
                        }
                        for tr in (tel.get("task_results") or [])
                        if isinstance(tr, dict)
                    ],
                }
                task_results.append(rec)
                print(
                    f"    status={rec['status']} tasks={rec['tasks_completed']}/{rec['tasks_total']} "
                    f"final_ok={tel.get('final_verify_ok')} ws_test={ws_ok} ref_test={ref_ok} "
                    f"turns={rec['total_turns']} cmp={rec['compactions']} wall={rec['wall_s']}s "
                    f"pt={tot_pt} cached={tot_ct} fresh={rec['fresh_prompt_tokens']} "
                    f"hit={rec['cache_hit_ratio']*100:.1f}%",
                    flush=True,
                )
        if kind == "qwen4-metal":
            try:
                q4m_health_final = _http_json(port, "GET", "/health", timeout=10)
            except Exception:
                pass
    finally:
        if adapter is not None:
            adapter.__exit__(None, None, None)
        mem = _stop_timed_server(proc, err_path)

    passed = sum(1 for r in task_results if r["status"] == "verified")
    tot_wall = round(sum(r["wall_s"] for r in task_results), 3)
    tot_pt = sum(r["total_prompt_tokens"] for r in task_results)
    tot_ct = sum(r["total_cached_tokens"] for r in task_results)
    tot_fresh = sum(r["fresh_prompt_tokens"] for r in task_results)
    tot_turns = sum(r["total_turns"] for r in task_results)
    summary = {
        "engine": kind,
        "config": config_name,
        "model": model_name,
        "load_s": round(load_s, 3),
        "tasks_passed": passed,
        "tasks_total": len(task_results),
        "total_wall_s": tot_wall,
        "total_turns": tot_turns,
        "total_prompt_tokens": tot_pt,
        "total_cached_tokens": tot_ct,
        "fresh_prompt_tokens": tot_fresh,
        "cache_hit_ratio": round(tot_ct / tot_pt, 4) if tot_pt else 0.0,
        "peak_footprint_mb": mem.get("peak_footprint_mb"),
        "max_rss_mb": mem.get("max_rss_mb"),
        "turn_snap_hits": int(q4m_health_final.get("turn_snap_hits", 0)) if q4m_health_final else None,
        "turn_snap_mb_used": round(int(q4m_health_final.get("turn_snap_bytes", 0)) / 1048576.0, 2) if q4m_health_final else None,
        "gpu_mb": round(int(q4m_health_final.get("gpu_resident_bytes", 0)) / 1048576.0, 1) if q4m_health_final else None,
        "fixed_transcript_10turn": fixed_res,
        "tasks": task_results,
    }
    print(
        f"[repo_tasks] {config_name} SUMMARY: passed={passed}/{len(task_results)} "
        f"wall={tot_wall}s load={load_s:.2f}s fresh={tot_fresh} hit={summary['cache_hit_ratio']*100:.1f}% "
        f"peak={mem.get('peak_footprint_mb')}MB rss={mem.get('max_rss_mb')}MB",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Real multi-turn repository coding benchmark: qwen4-metal vs llama.cpp")
    ap.add_argument("--q4m-bin", default="./build/qwen4-metal")
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--llama-chat-template", required=True, help="Path to Qwen4-35B-A3B.jinja for fair tool calling")
    ap.add_argument("--llama-git-sha", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True, choices=["studio", "macbook", "m1-32gb"])
    ap.add_argument("--host-label", default="")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    agent_script = repo_root / "tools" / "q4m_agent.py"
    host = get_host_info(args.host_label, binary=args.q4m_bin, runner_path=Path(__file__))
    host["llama_git_sha"] = args.llama_git_sha
    model_name = os.path.basename(args.model)
    host["model"] = model_name

    results: List[Dict[str, Any]] = []

    # 1. qwen4-metal: nvfp4 + turn_snap 512 MB + adaptive spec-ngram 6
    p1 = _free_port()
    q4m_cmd = [
        args.q4m_bin,
        "--model", args.model,
        "--profile", args.profile,
        "--serve",
        "--port", str(p1),
        "--max-ctx", str(args.max_ctx),
        "--kv-cache", "nvfp4",
        "--turn-snap-mb", "512",
        "--spec-ngram", "6",
        "--no-think",
        "--temp", "0",
    ]
    results.append(
        _run_engine_cohort("qwen4-metal", "q4m_nvfp4_turnsnap_ng6", q4m_cmd, p1, agent_script, args.profile, model_name, max_ctx=args.max_ctx)
    )

    # 2. llama.cpp llama-server (matched single-slot -np 1, matched 512 MiB host
    #    prompt cache -cram 512, --cache-reuse 256, official Qwen4-35B-A3B.jinja,
    #    --reasoning-budget 0) across both FP16 KV and quantized Q4_0 KV.
    for kv_tag in ("f16", "q4_0"):
        p_l = _free_port()
        llama_cmd = [
            args.llama_server,
            "-m", args.model,
            "-ngl", "99",
            "-fa", "auto",
            "-np", "1",
            "-cram", "512",
            "-ctk", kv_tag,
            "-ctv", kv_tag,
            "-c", str(args.max_ctx),
            "--cache-reuse", "256",
            "--reasoning-budget", "0",
            "--jinja",
            "--chat-template-file", args.llama_chat_template,
            "--host", "127.0.0.1",
            "--port", str(p_l),
        ]
        results.append(
            _run_engine_cohort(
                "llama.cpp",
                f"llamacpp_server_{kv_tag}_c512",
                llama_cmd,
                p_l,
                agent_script,
                args.profile,
                model_name,
                max_ctx=args.max_ctx,
            )
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"host": host, "engines": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
