#!/usr/bin/env python3
"""Controlled head-to-head comparison: qwen4-metal vs upstream llama.cpp (Metal).

Runs identical prompts and GGUF checkpoints through both engines on the same host,
capturing prefill/decode throughput, load time, max RSS, peak memory footprint,
macOS file-backed page-cache growth, available RAM delta, and swapouts.

Zero runtime dependency inside qwen4-metal: llama-completion is supplied only via
--llama-bin from an external scratch build.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import (  # noqa: E402
    build_context_prompt,
    get_host_info,
    read_vm_stats,
    run_q4m,
)

_RE_LLAMA_LOAD = re.compile(r"load time\s*=\s*([0-9.]+)\s*ms")
_RE_LLAMA_PROMPT = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)
_RE_LLAMA_EVAL = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)
_RE_PEAK_FOOTPRINT = re.compile(r"(\d+)\s+peak memory footprint")
_RE_MAX_RSS = re.compile(r"(\d+)\s+maximum resident set size")
_RE_LLAMA_KV_BUF = re.compile(r"MTL0 KV buffer size\s*=\s*([0-9.]+)\s*MiB")


def _check_studio_ollama_guard(profile: str) -> None:
    if profile != "studio":
        return
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("models"), list):
                raise SystemExit("Refusing Studio benchmark: unexpected /api/ps JSON from Ollama.")
            res_bytes = sum(int(m.get("size_vram") or m.get("size") or 0) for m in data["models"] if isinstance(m, dict))
            if res_bytes >= 2 * (1024 ** 3):
                names = ", ".join(str(m.get("name", "?")) for m in data["models"] if isinstance(m, dict))
                raise SystemExit(
                    f"Refusing Studio benchmark while Ollama holds >= 2 GiB ({res_bytes / (1024**3):.2f} GiB: {names})."
                )
    except SystemExit:
        raise
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, ConnectionRefusedError) or getattr(reason, "errno", None) == errno.ECONNREFUSED:
            pass  # Ollama service is not running on loopback
        else:
            raise SystemExit(f"Refusing Studio benchmark: Ollama guard probe failed ({exc}).") from exc
    except Exception as exc:
        raise SystemExit(f"Refusing Studio benchmark: Ollama guard probe failed ({exc}).") from exc
    avail_gib = 0.0
    for _ in range(5):
        vm = read_vm_stats()
        avail_gib = vm["avail_bytes"] / (1024 ** 3)
        if avail_gib >= 32.0:
            return
        time.sleep(1.0)
    raise SystemExit(f"Refusing Studio comparison run: host available RAM {avail_gib:.1f} GiB < 32.0 GiB")


def _run_llamacpp(
    llama_bin: str,
    model: str,
    prompt_file: str,
    max_ctx: int,
    n_predict: int,
    no_mmap: bool,
    kv_mode: str = "f16",
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    cmd = [
        "/usr/bin/time", "-l",
        llama_bin,
        "-m", model,
        "-ngl", "99",
        "-fa", "auto",
        "-ctk", kv_mode,
        "-ctv", kv_mode,
        "-c", str(max_ctx),
        "-n", str(n_predict),
        "--temp", "0",
        "--ignore-eos",
        "-no-cnv",
        "--no-display-prompt",
        "-f", prompt_file,
    ]
    if no_mmap:
        cmd.extend(["-lm", "none"])

    vm0 = read_vm_stats()
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.communicate(timeout=3)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                proc.communicate(timeout=3)
            except Exception:
                pass
        return {"rc": 124, "status": "timeout", "wall_s": round(time.monotonic() - t0, 3)}
    wall_s = time.monotonic() - t0
    vm1 = read_vm_stats()
    stderr_txt = stderr_b.decode("utf-8", errors="replace")

    rec: Dict[str, Any] = {
        "rc": proc.returncode,
        "status": "ok" if proc.returncode == 0 else "failed",
        "wall_s": round(wall_s, 3),
        "stdout_bytes": len(stdout_b),
    }

    mf = _RE_PEAK_FOOTPRINT.search(stderr_txt)
    mr = _RE_MAX_RSS.search(stderr_txt)
    if mf:
        rec["peak_footprint_mb"] = round(int(mf.group(1)) / 1048576.0, 1)
    if mr:
        rec["max_rss_mb"] = round(int(mr.group(1)) / 1048576.0, 1)
    rec["host_avail_before_mb"] = round(vm0["avail_bytes"] / 1048576.0, 1)
    rec["host_avail_after_mb"] = round(vm1["avail_bytes"] / 1048576.0, 1)
    rec["file_backed_before_mb"] = round(vm0["file_backed_bytes"] / 1048576.0, 1)
    rec["file_backed_after_mb"] = round(vm1["file_backed_bytes"] / 1048576.0, 1)
    rec["file_backed_delta_mb"] = round((vm1["file_backed_bytes"] - vm0["file_backed_bytes"]) / 1048576.0, 1)
    rec["compressor_delta_mb"] = round((vm1["compressor_bytes"] - vm0["compressor_bytes"]) / 1048576.0, 1)
    rec["swapouts_delta"] = max(0, vm1["swapouts"] - vm0["swapouts"])

    ml = _RE_LLAMA_LOAD.search(stderr_txt)
    mp = _RE_LLAMA_PROMPT.search(stderr_txt)
    me = _RE_LLAMA_EVAL.search(stderr_txt)
    if ml:
        rec["load_s"] = round(float(ml.group(1)) / 1000.0, 3)
    if mp:
        rec["prefill_s"] = round(float(mp.group(1)) / 1000.0, 3)
        rec["prefill_tokens"] = int(mp.group(2))
        rec["prefill_tps"] = round(float(mp.group(3)), 2)
    if me:
        rec["decode_s"] = round(float(me.group(1)) / 1000.0, 3)
        rec["decode_tokens"] = int(me.group(2))
        rec["decode_tps"] = round(float(me.group(3)), 2)

    kv_mibs = [float(x) for x in _RE_LLAMA_KV_BUF.findall(stderr_txt)]
    if kv_mibs:
        rec["kv_and_idx_mb"] = round(sum(kv_mibs), 2)

    if proc.returncode != 0:
        pre_time = re.split(
            r"^\s*[0-9.]+\s+real\s+[0-9.]+\s+user\s+[0-9.]+\s+sys\b",
            stderr_txt,
            maxsplit=1,
            flags=re.MULTILINE,
        )[0]
        err_lines = [ln.strip() for ln in pre_time.splitlines() if ln.strip()]
        rec["error"] = err_lines[-1] if err_lines else f"exit {proc.returncode}"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled qwen4-metal vs llama.cpp comparison")
    ap.add_argument("--q4m-bin", default="./build/qwen4-metal")
    ap.add_argument("--llama-bin", required=True)
    ap.add_argument("--llama-git-sha", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True, choices=["studio", "macbook", "m1-32gb"])
    ap.add_argument("--host-label", default="")
    ap.add_argument("--points", default="short,30k,128k")
    ap.add_argument("--include-no-mmap", action="store_true")
    ap.add_argument("--llama-kv-modes", default="f16,q8_0,q4_0")
    ap.add_argument("--allow-llama-kv-unsupported", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    host = get_host_info(args.host_label, binary=args.q4m_bin, runner_path=Path(__file__))
    host["llama_git_sha"] = args.llama_git_sha
    host["model"] = os.path.basename(args.model)

    point_specs = {
        "short": (512, 4096, 128),
        "30k": (29500, 32768, 128),
        "128k": (124000, 131072, 32),
    }
    wanted = [p.strip() for p in args.points.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in point_specs]
    if not wanted or unknown:
        raise SystemExit(f"Invalid --points {args.points!r}; choose from {', '.join(point_specs)}")
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="q4m-cmp-") as tmpdir:
        for label in wanted:
            target_tok, max_ctx, n_gen = point_specs[label]
            prompt_text = build_context_prompt(target_tok)
            pfile = os.path.join(tmpdir, f"prompt_{label}.txt")
            Path(pfile).write_text(prompt_text, encoding="utf-8")

            # 1. qwen4-metal (nvfp4 and f16)
            for kv in ("nvfp4", "f16"):
                _check_studio_ollama_guard(args.profile)
                vm0 = read_vm_stats()
                cmd = [
                    "--model", args.model,
                    "--profile", args.profile,
                    "--max-ctx", str(max_ctx),
                    "--kv-cache", kv,
                    "--raw",
                    "--temp", "0",
                    "--max-tokens", str(n_gen),
                    "--prompt", prompt_text,
                ]
                print(f"[compare] qwen4-metal ({kv}) {label} (ctx={max_ctx})...", flush=True)
                r = run_q4m(args.q4m_bin, cmd, measure_mem=True, timeout_s=3600)
                vm1 = read_vm_stats()
                r["file_backed_before_mb"] = round(vm0["file_backed_bytes"] / 1048576.0, 1)
                r["file_backed_after_mb"] = round(vm1["file_backed_bytes"] / 1048576.0, 1)
                r["file_backed_delta_mb"] = round((vm1["file_backed_bytes"] - vm0["file_backed_bytes"]) / 1048576.0, 1)
                r["engine"] = "qwen4-metal"
                r["config"] = f"q4m_{kv}_fnocache"
                r["kv_mode"] = kv
                r["bucket"] = label
                r["requested_max_ctx"] = max_ctx
                r["model"] = os.path.basename(args.model)
                rows.append(r)
                print(
                    f"          status={r['status']} pre={r.get('prefill_tokens','?')}@{r.get('prefill_tps','?')} "
                    f"dec={r.get('decode_tokens','?')}@{r.get('decode_tps','?')} "
                    f"rss={r.get('max_rss_mb','?')}MB peak={r.get('peak_footprint_mb','?')}MB "
                    f"fb_delta={r.get('file_backed_delta_mb','?')}MB swap={r.get('swapouts_delta','?')}",
                    flush=True,
                )

            # 2. llama.cpp across requested KV modes (mmap default, plus optional -lm none for f16)
            llama_kvs = [k.strip() for k in args.llama_kv_modes.split(",") if k.strip()]
            llama_modes: List[tuple[str, bool, str]] = []
            for lkv in llama_kvs:
                llama_modes.append((f"llamacpp_mmap_{lkv}", False, lkv))
                if args.include_no_mmap and lkv == "f16":
                    llama_modes.append(("llamacpp_nommap_f16", True, "f16"))
            for cfg, no_mmap, lkv in llama_modes:
                _check_studio_ollama_guard(args.profile)
                print(f"[compare] {cfg} {label} (ctx={max_ctx})...", flush=True)
                r = _run_llamacpp(
                    args.llama_bin, args.model, pfile, max_ctx, n_gen,
                    no_mmap=no_mmap, kv_mode=lkv, timeout_s=3600,
                )
                if r.get("status") == "failed" and lkv != "f16" and args.allow_llama_kv_unsupported:
                    err_low = str(r.get("error", "")).lower()
                    if any(tok in err_low for tok in ("quant", "flash", "not support", "unsupported", "invalid", "assert", "kv")):
                        r["status"] = "unsupported"
                r["engine"] = "llama.cpp"
                r["config"] = cfg
                r["kv_mode"] = lkv
                r["bucket"] = label
                r["requested_max_ctx"] = max_ctx
                r["model"] = os.path.basename(args.model)
                rows.append(r)
                print(
                    f"          status={r['status']} pre={r.get('prefill_tokens','?')}@{r.get('prefill_tps','?')} "
                    f"dec={r.get('decode_tokens','?')}@{r.get('decode_tps','?')} "
                    f"rss={r.get('max_rss_mb','?')}MB peak={r.get('peak_footprint_mb','?')}MB "
                    f"fb_delta={r.get('file_backed_delta_mb','?')}MB swap={r.get('swapouts_delta','?')} "
                    f"err={r.get('error','')}",
                    flush=True,
                )

            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"host": host, "rows": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {args.out} ({len(rows)} rows)", flush=True)
    bad = [r for r in rows if r.get("status") not in ("ok", "guardrail_refused", "unsupported")]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
