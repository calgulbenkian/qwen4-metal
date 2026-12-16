#!/usr/bin/env python3
"""Controlled agent & turn-snapshot ablation harness for qwen4-metal (stdlib only).

Runs two unconfounded hardware experiments against live `qwen4-metal --serve`:

  1. fixed_transcript:
     Replays an identical 10-turn coding/tool-call transcript (~1K -> ~9K tokens)
     under --turn-snap-mb 0 (OFF) vs --turn-snap-mb 512 (ON) with greedy decoding
     (temperature=0.0, max_tokens=32). Measures fresh prompt tokens, cache hit
     ratio, wall time, turn_snap host bytes, and per-turn SHA-256 output parity.

  2. live_2x2:
     Runs tools/q4m_agent.py + tools/q4m_broker.py on a frozen 2-task Python
     coding cohort (stdlib unittest verification, --temp 0.0, frozen --plan-json,
     --no-disk-artifacts) across the 2x2 matrix:
       Axis A: --turn-snap-mb 0 vs --turn-snap-mb 512
       Axis B: --no-fallback-recovery vs fallback recovery enabled

Outputs numeric JSON telemetry only (no prompt or completion text saved).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Import proven helpers from run_suite.py in the same directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import _http_json, _start_ready_server, get_host_info  # noqa: E402


FIXED_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file with line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a unique substring in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "expected_revision": {"type": "integer"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "expected_revision", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_verify",
            "description": "Run a registered verification command.",
            "parameters": {
                "type": "object",
                "properties": {"verify_id": {"type": "string"}},
                "required": ["verify_id"],
                "additionalProperties": False,
            },
        },
    },
]

FIXED_SYSTEM_PROMPT = (
    "You are a concise, deterministic coding assistant operating inside a local "
    "revision-tracked repository broker. Inspect only what is required, explain "
    "each diagnostic step briefly in one sentence, and verify every edit with "
    "unit tests before concluding. Never invent file contents or test output."
)


def _synthetic_module_chunk(idx: int) -> str:
    """Deterministic realistic Python source snippet (~650 tokens per chunk)."""
    lines = [
        f"# module_{idx}.py (revision {idx})",
        "from __future__ import annotations",
        "from dataclasses import dataclass",
        "from typing import Dict, List, Optional, Tuple",
        "",
        "@dataclass(frozen=True)",
        f"class RecordV{idx}:",
        "    key: str",
        "    seq: int",
        "    weight: float",
        "    tags: Tuple[str, ...]",
        "",
    ]
    for fn in range(10):
        lines.extend(
            [
                f"def validate_stage_{idx}_{fn}(records: List[RecordV{idx}], limit: int = {64 + fn * 8}) -> Dict[str, float]:",
                f'    """Aggregate positive weights for stage {idx}.{fn} while preserving deterministic order."""',
                "    totals: Dict[str, float] = {}",
                "    for rec in records:",
                "        if rec.seq < 0 or rec.weight < 0.0:",
                f'            raise ValueError(f"invalid record at stage {idx}.{fn}: {{rec.key}}")',
                "        if len(totals) >= limit and rec.key not in totals:",
                "            continue",
                "        totals[rec.key] = round(totals.get(rec.key, 0.0) + rec.weight, 6)",
                "    return totals",
                "",
            ]
        )
    return "\n".join(lines)


def build_fixed_transcript(num_turns: int = 10) -> List[List[Dict[str, Any]]]:
    """Builds `num_turns` cumulative OpenAI message prefixes with re-serialized assistant tool_calls."""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": FIXED_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Audit the validation modules in this repository step by step. "
                "After each file read, state in one concise sentence the function count and any overflow risk."
            ),
        },
    ]
    prefixes: List[List[Dict[str, Any]]] = []
    for t in range(num_turns):
        # Record the exact message prefix sent on turn t.
        prefixes.append([dict(m) for m in messages])
        # Append a re-serialized assistant tool_call (breaks exact live_ids raw-byte
        # equality with the model's generated reply, testing turn_snap recovery!)
        # followed by a realistic ~650-token tool output.
        cid = f"call_read_{t}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": f"src/module_{t}.py", "start_line": 1, "end_line": 160}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": "read_file",
                "content": json.dumps(
                    {
                        "ok": True,
                        "path": f"src/module_{t}.py",
                        "revision": t + 1,
                        "content": _synthetic_module_chunk(t),
                    }
                ),
            }
        )
    return prefixes


def _wait_health_loaded(srv: subprocess.Popen, port: int, timeout_s: float = 180.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if srv.poll() is not None:
            raise RuntimeError(f"server exited early with code {srv.returncode}")
        try:
            h = _http_json(port, "GET", "/health", timeout=5)
            if h.get("loaded"):
                return h
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("timed out waiting for server /health loaded=true")


def run_fixed_transcript_cell(
    binary: str,
    model: str,
    profile: str,
    turn_snap_mb: int,
    prefixes: List[List[Dict[str, Any]]],
    max_tokens: int = 32,
    ubatch: int = 0,
) -> Dict[str, Any]:
    base_args = [
        "--model", model,
        "--profile", profile,
        "--max-ctx", "16384",
        "--kv-cache", "nvfp4",
        "--turn-snap-mb", str(turn_snap_mb),
        "--no-think",
        "--temp", "0",
    ]
    if ubatch > 0:
        base_args.extend(["--ubatch", str(ubatch)])
    srv, ready, _stderr = _start_ready_server(binary, base_args)
    try:
        port = int(ready["port"])
        _wait_health_loaded(srv, port)
        turns: List[Dict[str, Any]] = []
        shas: List[str] = []
        t_start = time.monotonic()
        peak_turn_snap_bytes = 0
        for idx, msgs in enumerate(prefixes):
            t0 = time.monotonic()
            resp = _http_json(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4-metal",
                    "messages": msgs,
                    "tools": FIXED_TOOLS,
                    "tool_choice": "auto",
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "think": False,
                    "stream": False,
                },
                timeout=300,
            )
            dt = time.monotonic() - t0
            h = _http_json(port, "GET", "/health", timeout=10)
            peak_turn_snap_bytes = max(peak_turn_snap_bytes, int(h.get("turn_snap_bytes", 0)))
            usage = resp.get("usage", {})
            details = usage.get("prompt_tokens_details", {})
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message", {})
            canonical_reply = json.dumps(
                {
                    "finish_reason": choice.get("finish_reason"),
                    "content": msg.get("content"),
                    "tool_calls": msg.get("tool_calls"),
                },
                sort_keys=True,
            ).encode("utf-8")
            sha = hashlib.sha256(canonical_reply).hexdigest()
            shas.append(sha)
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(details.get("cached_tokens", 0))
            comp = int(usage.get("completion_tokens", 0))
            turns.append(
                {
                    "turn": idx + 1,
                    "prompt_tokens": pt,
                    "cached_tokens": ct,
                    "fresh_prompt_tokens": max(0, pt - ct),
                    "completion_tokens": comp,
                    "snapshot_status": details.get("snapshot_status", ""),
                    "turn_snap_saved": bool(details.get("turn_snap_saved", False)),
                    "turn_snap_skip_reason": details.get("turn_snap_skip_reason", ""),
                    "wall_s": round(dt, 3),
                    "reply_sha256": sha[:16],
                }
            )
            print(
                f"  [fixed ts={turn_snap_mb}MB] turn {idx+1}/{len(prefixes)}: "
                f"pt={pt} cached={ct} fresh={max(0, pt-ct)} comp={comp} "
                f"status={details.get('snapshot_status')} wall={dt:.2f}s",
                flush=True,
            )
        wall_total = time.monotonic() - t_start
        h_final = _http_json(port, "GET", "/health", timeout=10)
        tot_pt = sum(t["prompt_tokens"] for t in turns)
        tot_ct = sum(t["cached_tokens"] for t in turns)
        tot_fresh = sum(t["fresh_prompt_tokens"] for t in turns)
        tot_comp = sum(t["completion_tokens"] for t in turns)
        return {
            "turn_snap_mb": turn_snap_mb,
            "num_turns": len(turns),
            "wall_s": round(wall_total, 3),
            "total_prompt_tokens": tot_pt,
            "total_cached_tokens": tot_ct,
            "fresh_prompt_tokens": tot_fresh,
            "cache_hit_ratio": round(tot_ct / tot_pt, 4) if tot_pt else 0.0,
            "total_completion_tokens": tot_comp,
            "turn_snap_hits": int(h_final.get("turn_snap_hits", 0)),
            "prefix_snap_hits": int(h_final.get("prefix_snap_hits", 0)),
            "peak_turn_snap_bytes": peak_turn_snap_bytes,
            "peak_turn_snap_mb": round(peak_turn_snap_bytes / 1048576.0, 2),
            "gpu_resident_bytes": int(h_final.get("gpu_resident_bytes", 0)),
            "gpu_mb": round(int(h_final.get("gpu_resident_bytes", 0)) / 1048576.0, 1),
            "reply_shas": shas,
            "turns": turns,
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


SEED_PARSER_PY = '''"""Tiny deterministic CSV key-value aggregator for ablation benchmark."""

from __future__ import annotations


def parse_entries(text: str) -> dict[str, int]:
    """Parse 'key=int' lines, ignoring blank lines and '#' comments, summing duplicate keys."""
    totals: dict[str, int] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"malformed line: {line}")
        key, val_str = line.split("=", 1)
        key = key.strip()
        # BUG: overwrites duplicate keys instead of summing them, and allows empty keys.
        totals[key] = int(val_str.strip())
    return totals
'''

SEED_TEST_PY = '''import unittest
from kv_parser import parse_entries


class TestParser(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(parse_entries("a=1\\nb=2\\n"), {"a": 1, "b": 2})

    def test_comments_and_blanks(self):
        self.assertEqual(parse_entries("# hdr\\n\\n x = 3 \\n"), {"x": 3})

    def test_duplicate_keys_sum(self):
        self.assertEqual(parse_entries("a=2\\na=5\\nb=1\\n"), {"a": 7, "b": 1})

    def test_empty_key_raises(self):
        with self.assertRaises(ValueError):
            parse_entries(" = 4\\n")


if __name__ == "__main__":
    unittest.main()
'''

FROZEN_GOAL = (
    "Fix kv_parser.py so duplicate keys are summed instead of overwritten, empty keys raise ValueError, "
    "and add a helper top_keys(totals, n) returning the top n (key, value) tuples sorted by (-value, key). "
    "Add unit tests for top_keys in test_kv_parser.py and ensure python3 -m unittest test_kv_parser.py passes."
)

FROZEN_PLAN = {
    "tasks": [
        {
            "id": "T1",
            "title": "Fix parse_entries duplicate-key summation and empty-key validation, and add top_keys in kv_parser.py",
            "files": ["kv_parser.py"],
            "scope": "files",
            "depends_on": [],
            "verify_id": "unit",
            "acceptance": "parse_entries sums duplicate keys, rejects empty keys with ValueError, and top_keys sorts by (-value, key)",
            "constraints": "Keep stdlib-only Python and preserve existing function signature.",
        },
        {
            "id": "T2",
            "title": "Add unit tests for top_keys in test_kv_parser.py and verify full suite passes",
            "files": ["test_kv_parser.py"],
            "scope": "files",
            "depends_on": ["T1"],
            "verify_id": "unit",
            "acceptance": "test_kv_parser.py tests top_keys ordering and ties and python3 -m unittest test_kv_parser.py exits 0",
            "constraints": "Do not weaken existing tests.",
        },
    ]
}


def run_live_cell(
    binary: str,
    model: str,
    profile: str,
    agent_script: Path,
    turn_snap_mb: int,
    fallback_recovery: bool,
    ubatch: int = 0,
) -> Dict[str, Any]:
    label = f"ts{turn_snap_mb}_{'recovery' if fallback_recovery else 'strict'}"
    base_args = [
        "--model", model,
        "--profile", profile,
        "--max-ctx", "16384",
        "--kv-cache", "nvfp4",
        "--turn-snap-mb", str(turn_snap_mb),
        "--no-think",
        "--temp", "0",
    ]
    if ubatch > 0:
        base_args.extend(["--ubatch", str(ubatch)])
    srv, ready, _stderr = _start_ready_server(binary, base_args)
    try:
        port = int(ready["port"])
        _wait_health_loaded(srv, port)
        with tempfile.TemporaryDirectory(prefix=f"q4m_ablation_{label}_") as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            (ws / "kv_parser.py").write_text(SEED_PARSER_PY, encoding="utf-8")
            (ws / "test_kv_parser.py").write_text(SEED_TEST_PY, encoding="utf-8")
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(json.dumps(FROZEN_PLAN), encoding="utf-8")

            cmd = [
                sys.executable,
                str(agent_script),
                "--workspace", str(ws),
                "--goal", FROZEN_GOAL,
                "--base-url", f"http://127.0.0.1:{port}",
                "--plan-json", str(plan_path),
                "--verify-cmd", f'unit={json.dumps([sys.executable, "-m", "unittest", "test_kv_parser.py"])}',
                "--final-verify", f"{shlex.quote(sys.executable)} -m unittest test_kv_parser.py",
                "--no-disk-artifacts",
                "--max-steps-per-task", "12",
                "--repair-steps", "2",
                "--max-tokens", "2048",
                "--temp", "0.0",
                "--no-plan-think",
                "--quiet",
            ]
            if not fallback_recovery:
                cmd.append("--no-fallback-recovery")

            print(f"[live_2x2] running {label}...", flush=True)
            t0 = time.monotonic()
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600, text=True)
            wall_s = time.monotonic() - t0
            h_after = _http_json(port, "GET", "/health", timeout=10)

            tel: Dict[str, Any] = {}
            try:
                tel = json.loads(proc.stdout)
            except Exception:
                tel = {"parse_error": True, "rc": proc.returncode}

            tot_pt = int(tel.get("total_prompt_tokens", 0))
            tot_ct = int(tel.get("total_cached_tokens", 0))
            res = {
                "cell": label,
                "turn_snap_mb": turn_snap_mb,
                "fallback_recovery": fallback_recovery,
                "rc": proc.returncode,
                "status": "verified" if proc.returncode == 0 else "failed",
                "wall_s": round(wall_s, 3),
                "tasks_total": int(tel.get("tasks_total", 0)),
                "tasks_completed": int(tel.get("tasks_completed", 0)),
                "final_verify_ok": bool(tel.get("final_verify_ok", False)),
                "total_turns": int(tel.get("total_turns", 0)),
                "total_tool_calls": int(tel.get("total_tool_calls", 0)),
                "total_prompt_tokens": tot_pt,
                "total_cached_tokens": tot_ct,
                "fresh_prompt_tokens": max(0, tot_pt - tot_ct),
                "cache_hit_ratio": round(tot_ct / tot_pt, 4) if tot_pt else 0.0,
                "total_completion_tokens": int(tel.get("total_completion_tokens", 0)),
                "compactions": int(tel.get("compactions", 0)),
                "continuations": int(tel.get("continuations", 0)),
                "edits": int(tel.get("edits", 0)),
                "loop_breaks": int(tel.get("loop_breaks", 0)),
                "repair_attempts": int(tel.get("repair_attempts", 0)),
                "turn_snap_hits": int(h_after.get("turn_snap_hits", 0)),
                "prefix_snap_hits": int(h_after.get("prefix_snap_hits", 0)),
                "turn_snap_bytes": int(h_after.get("turn_snap_bytes", 0)),
                "turn_snap_mb_used": round(int(h_after.get("turn_snap_bytes", 0)) / 1048576.0, 2),
                "gpu_resident_bytes": int(h_after.get("gpu_resident_bytes", 0)),
                "gpu_mb": round(int(h_after.get("gpu_resident_bytes", 0)) / 1048576.0, 1),
            }
            print(
                f"          status={res['status']} tasks={res['tasks_completed']}/{res['tasks_total']} "
                f"turns={res['total_turns']} fresh={res['fresh_prompt_tokens']} "
                f"hit={res['cache_hit_ratio']*100:.1f}% wall={res['wall_s']}s "
                f"ts_hits={res['turn_snap_hits']} ts_mb={res['turn_snap_mb_used']}",
                flush=True,
            )
            return res
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled fixed-transcript + live 2x2 agent ablation")
    ap.add_argument("--binary", default="./build/qwen4-metal")
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True, choices=["studio", "macbook", "m1-32gb"])
    ap.add_argument("--host-label", default="")
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--ubatch", type=int, default=0, help="Optional explicit --ubatch override (0 = profile default)")
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    agent_script = repo_root / "tools" / "q4m_agent.py"
    host = get_host_info(args.host_label, binary=args.binary, runner_path=Path(__file__))
    if args.ubatch > 0:
        host["ubatch_override"] = args.ubatch

    prefixes = build_fixed_transcript(args.turns)
    print(f"[fixed_transcript] running {args.turns}-turn controlled cache isolation...", flush=True)
    off = run_fixed_transcript_cell(args.binary, args.model, args.profile, 0, prefixes, ubatch=args.ubatch)
    on = run_fixed_transcript_cell(args.binary, args.model, args.profile, 512, prefixes, ubatch=args.ubatch)
    exact_match = off["reply_shas"] == on["reply_shas"]
    fixed_summary = {
        "turn_snap_off": {k: v for k, v in off.items() if k != "reply_shas"},
        "turn_snap_on": {k: v for k, v in on.items() if k != "reply_shas"},
        "all_turn_outputs_identical_sha": exact_match,
        "wall_speedup": round(off["wall_s"] / on["wall_s"], 3) if on["wall_s"] > 0 else 0.0,
        "fresh_prompt_reduction": round(off["fresh_prompt_tokens"] / on["fresh_prompt_tokens"], 3)
        if on["fresh_prompt_tokens"] > 0
        else 0.0,
    }
    print(
        f"[fixed_transcript] DONE: wall_speedup={fixed_summary['wall_speedup']}x "
        f"fresh_reduction={fixed_summary['fresh_prompt_reduction']}x exact_sha={exact_match}",
        flush=True,
    )

    live_cells: List[Dict[str, Any]] = []
    if not args.skip_live:
        for ts_mb in (0, 512):
            for rec in (False, True):
                live_cells.append(
                    run_live_cell(args.binary, args.model, args.profile, agent_script, ts_mb, rec, ubatch=args.ubatch)
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "host": host,
        "model": os.path.basename(args.model),
        "profile": args.profile,
        "ubatch": args.ubatch if args.ubatch > 0 else "profile_default",
        "fixed_transcript": fixed_summary,
        "live_2x2": live_cells,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
