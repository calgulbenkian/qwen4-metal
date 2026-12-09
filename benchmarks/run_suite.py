#!/usr/bin/env python3
"""Reproducible hardware benchmark suite for qwen4-metal (stdlib-only Python 3.9+).

Runs controlled, deterministic measurements on a single Apple Silicon host and
writes machine-readable JSON + CSV artifacts (numeric telemetry only; never
logs prompt or completion text):

  --exp ctx    : Context-length prefill & decode tok/s scaling (short..32K)
  --exp kvram  : GPU resident RAM scaling curve across f32/f16/nvfp4 (4K..128K)
  --exp ssd    : IOBlockStorageDriver hardware SSD read/write wear telemetry
  --exp ppl    : Deterministic WikiText-2 FP64 perplexity (--ppl) ablations
  --exp spec   : Lossless speculative decoding (N-gram / MTP / Hybrid) + SHA-256
                 greedy parity verification on code-refactor & prose workloads

All commands respect the caller-selected --profile guardrail (e.g. --profile
studio keeps a 16 GiB free-RAM floor so production Ollama is never disturbed).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Fixed reproducible prompt corpora (deterministic, zero external downloads)
# ---------------------------------------------------------------------------
CODE_REFACTOR_PROMPT = """Refactor the following Python function to add explicit type annotations and keep all edge cases identical:

def parse_records(lines):
    out = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) != 3:
            raise ValueError(f"bad record: {line}")
        name, count, price = parts[0].strip(), int(parts[1]), float(parts[2])
        out.append({"name": name, "count": count, "price": price})
    return out

Return only the refactored Python function."""

PROSE_SYSTEMS_PROMPT = (
    "Explain in clear technical prose why single-token autoregressive decoding of a "
    "mixture-of-experts transformer on unified-memory Apple Silicon is memory-bandwidth "
    "bound, how hybrid linear-recurrent and sparse-attention layers change the memory "
    "footprint at long context, and why speculative verification amortizes weight reads "
    "without altering the output distribution."
)

# Deterministic varied filler paragraph for context-scaling prompts (not trivial
# single-word repeats, so Engram n-grams exercise realistic distinct table rows).
_CTX_SNIPPETS = [
    "Section {i}: Unified memory architecture couples CPU and GPU caches over a single high-bandwidth fabric, eliminating PCIe staging copies while requiring disciplined working-set caps when coexisting with resident desktop services.",
    "Module {i}: Gated DeltaNet updates a fixed-size recurrent matrix per value head using sigmoid-gated normalization and an exponential decay factor, keeping state memory constant regardless of sequence depth.",
    "Block {i}: Qwen Sparse Attention pools every four consecutive key vectors into a single block descriptor before rotating at the block origin and selecting the top-2048 causal token positions.",
    "Storage {i}: Direct NVMe reads with F_NOCACHE bypass the macOS unified buffer cache so streaming a 20.5B per-layer embedding table never evicts resident GPU weights or inflates inactive page queues.",
    "Verification {i}: Capturing post-step recurrent snapshots during a batched speculative forward pass enables constant-time rollback to any accepted prefix length without replaying earlier tokens.",
]


def build_context_prompt(target_tokens: int) -> str:
    """Builds a deterministic prompt close to target_tokens (approx 4 chars/tok)."""
    if target_tokens <= 96:
        return (
            "Summarize in three concise bullet points how F_NOCACHE direct NVMe "
            "streaming avoids macOS page-cache bloat during local LLM inference."
        )
    parts = ["Read the technical notes below and reply with one concise sentence summarizing the key theme.\n\n"]
    # Roughly 42-48 tokens per snippet.
    n_snips = max(1, (target_tokens - 40) // 42)
    for i in range(n_snips):
        parts.append(_CTX_SNIPPETS[i % len(_CTX_SNIPPETS)].format(i=i + 1))
        parts.append("\n")
    parts.append("\nProvide a one-sentence summary of the architecture themes above.")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Hardware & macOS IORegistry telemetry helpers
# ---------------------------------------------------------------------------
def get_host_info(host_label: str = "") -> Dict[str, Any]:
    def sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    os_ver = "unknown"
    try:
        os_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except Exception:
        pass

    gpu_cores = 0
    try:
        sp = subprocess.check_output(["system_profiler", "SPDisplaysDataType"], text=True)
        m = re.search(r"Total Number of Cores:\s*(\d+)", sp)
        if m:
            gpu_cores = int(m.group(1))
    except Exception:
        pass

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    chip = sysctl("machdep.cpu.brand_string")
    if not host_label:
        slug = re.sub(r"[^a-z0-9]+", "-", chip.lower().replace("apple ", "")).strip("-")
        host_label = slug or "apple-silicon"

    mem_bytes = int(sysctl("hw.memsize") or "0")
    return {
        "host_label": host_label,
        "git_sha": git_sha,
        "chip": chip,
        "gpu_cores": gpu_cores,
        "ram_gib": round(mem_bytes / (1024 ** 3), 1),
        "macos_version": os_ver,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def read_io_block_stats() -> Dict[str, int]:
    """Reads aggregate IOBlockStorageDriver Bytes (Read) / Bytes (Write) / Operations."""
    out = subprocess.check_output(["ioreg", "-r", "-c", "IOBlockStorageDriver", "-w", "0"], text=True)
    bytes_read = 0
    bytes_write = 0
    ops_read = 0
    ops_write = 0
    for line in out.splitlines():
        if '"Statistics"' not in line:
            continue
        mr = re.search(r'"Bytes \(Read\)"=(\d+)', line)
        mw = re.search(r'"Bytes \(Write\)"=(\d+)', line)
        opr = re.search(r'"Operations \(Read\)"=(\d+)', line)
        opw = re.search(r'"Operations \(Write\)"=(\d+)', line)
        if mr:
            bytes_read += int(mr.group(1))
        if mw:
            bytes_write += int(mw.group(1))
        if opr:
            ops_read += int(opr.group(1))
        if opw:
            ops_write += int(opw.group(1))
    return {
        "bytes_read": bytes_read,
        "bytes_write": bytes_write,
        "ops_read": ops_read,
        "ops_write": ops_write,
    }


# ---------------------------------------------------------------------------
# qwen4-metal invocation & stderr parser
# ---------------------------------------------------------------------------
_RE_LOAD = re.compile(
    r"load:\s+.*?\s+in\s+([0-9.]+)\s+s\s+\((.*?),\s*gpu resident\s+([0-9.]+)\s+MB,\s*engram=([^,]+),\s*kv_cache\s+(\S+)\)"
)
_RE_STATS = re.compile(
    r"stats:\s+prefill\s+(\d+)\s+tok\s+in\s+([0-9.]+)\s+s\s+\(([0-9.]+)\s+tok/s\)\s*\|\s*"
    r"decode\s+(\d+)\s+tok\s+in\s+([0-9.]+)\s+s\s+\(([0-9.]+)\s+tok/s\)\s*\|\s*"
    r"gpu resident\s+([0-9.]+)\s+MB\s*\|\s*"
    r"engram nvme rows\s+(\d+)\s+bytes\s+(\d+)\s*\|\s*"
    r"ctx\s+(\d+)/(\d+)"
)
_RE_SPEC = re.compile(r"spec drafted=(\d+)\s+accepted=(\d+)\s+rate=([0-9.]+)%")
_RE_PPL = re.compile(
    r"ppl:\s+tokens=(\d+)\s+scored=(\d+)\s+nll=([0-9.]+)\s+ppl=([0-9.]+)\s+"
    r"prefill_tok_s=([0-9.]+)\s+kv=(\S+)\s+engram=(\S+)\s+elapsed_s=([0-9.]+)"
)


def run_q4m(
    binary: str,
    args: List[str],
    measure_ssd: bool = False,
    timeout_s: int = 900,
) -> Dict[str, Any]:
    ssd0 = read_io_block_stats() if measure_ssd else None
    t0 = time.monotonic()
    proc = subprocess.run(
        [binary] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
    )
    wall_s = time.monotonic() - t0
    ssd1 = read_io_block_stats() if measure_ssd else None
    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    stdout_sha = hashlib.sha256(proc.stdout).hexdigest()
    rec: Dict[str, Any] = {
        "rc": proc.returncode,
        "wall_s": round(wall_s, 3),
        "stdout_bytes": len(proc.stdout),
        "stdout_sha256": stdout_sha,
    }
    if proc.returncode != 0:
        rec["error"] = stderr_txt.strip().splitlines()[-1] if stderr_txt.strip() else f"exit {proc.returncode}"
        return rec

    ml = _RE_LOAD.search(stderr_txt)
    if ml:
        rec["load_s"] = float(ml.group(1))
        rec["load_gpu_mb"] = float(ml.group(3))
        rec["engram_type"] = ml.group(4).strip()
        rec["kv_cache"] = ml.group(5).strip()

    ms = _RE_STATS.search(stderr_txt)
    if ms:
        rec["prefill_tokens"] = int(ms.group(1))
        rec["prefill_s"] = float(ms.group(2))
        rec["prefill_tps"] = float(ms.group(3))
        rec["decode_tokens"] = int(ms.group(4))
        rec["decode_s"] = float(ms.group(5))
        rec["decode_tps"] = float(ms.group(6))
        rec["gpu_mb"] = float(ms.group(7))
        rec["engram_rows"] = int(ms.group(8))
        rec["engram_bytes"] = int(ms.group(9))
        rec["ctx_used"] = int(ms.group(10))
        rec["max_ctx"] = int(ms.group(11))

    msp = _RE_SPEC.search(stderr_txt)
    if msp:
        rec["spec_drafted"] = int(msp.group(1))
        rec["spec_accepted"] = int(msp.group(2))
        rec["spec_accept_rate"] = float(msp.group(3))

    mp = _RE_PPL.search(stderr_txt) or _RE_PPL.search(proc.stdout.decode("utf-8", errors="replace"))
    if mp:
        rec["ppl_tokens"] = int(mp.group(1))
        rec["ppl_scored"] = int(mp.group(2))
        rec["nll"] = float(mp.group(3))
        rec["ppl"] = float(mp.group(4))
        rec["prefill_tps"] = float(mp.group(5))
        rec["kv_cache"] = mp.group(6)
        rec["engram_type"] = mp.group(7)
        rec["elapsed_s"] = float(mp.group(8))

    if ssd0 and ssd1:
        rec["ssd_read_bytes"] = max(0, ssd1["bytes_read"] - ssd0["bytes_read"])
        rec["ssd_write_bytes"] = max(0, ssd1["bytes_write"] - ssd0["bytes_write"])
        rec["ssd_read_ops"] = max(0, ssd1["ops_read"] - ssd0["ops_read"])
        rec["ssd_write_ops"] = max(0, ssd1["ops_write"] - ssd0["ops_write"])

    return rec


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def exp_ctx(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    buckets = [(64, "short"), (1024, "1k"), (4096, "4k"), (16384, "16k"), (29500, "30k")]
    if args.ctx_buckets:
        wanted = set(args.ctx_buckets.split(","))
        buckets = [b for b in buckets if b[1] in wanted]

    kv_modes = args.ctx_kv_modes.split(",")
    for kv in kv_modes:
        for target_tok, label in buckets:
            prompt_text = build_context_prompt(target_tok)
            cmd = [
                "--model", args.model,
                "--profile", args.profile,
                "--max-ctx", str(args.max_ctx),
                "--kv-cache", kv,
                "--no-think",
                "--temp", "0",
                "--max-tokens", str(args.decode_tokens),
                "--prompt", prompt_text,
            ]
            print(f"[ctx] kv={kv} bucket={label}...", flush=True)
            r = run_q4m(args.binary, cmd)
            r["experiment"] = "ctx"
            r["kv_mode"] = kv
            r["bucket"] = label
            r["model"] = os.path.basename(args.model)
            r["profile"] = args.profile
            rows.append(r)
            print(
                f"      rc={r['rc']} prefill={r.get('prefill_tokens','?')}@{r.get('prefill_tps','?')} tok/s "
                f"decode={r.get('decode_tokens','?')}@{r.get('decode_tps','?')} tok/s "
                f"gpu={r.get('gpu_mb','?')} MB",
                flush=True,
            )
    return rows


def exp_kvram(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ctxs = [int(x) for x in args.kvram_ctxs.split(",")]
    kvs = ["f32", "f16", "nvfp4"]
    for kv in kvs:
        for c in ctxs:
            cmd = [
                "--model", args.model,
                "--profile", args.profile,
                "--max-ctx", str(c),
                "--kv-cache", kv,
                "--no-think",
                "--temp", "0",
                "--max-tokens", "1",
                "--prompt", "Hello",
            ]
            print(f"[kvram] kv={kv} max_ctx={c}...", flush=True)
            r = run_q4m(args.binary, cmd)
            r["experiment"] = "kvram"
            r["kv_mode"] = kv
            r["requested_max_ctx"] = c
            r["model"] = os.path.basename(args.model)
            r["profile"] = args.profile
            rows.append(r)
            print(
                f"        rc={r['rc']} gpu={r.get('gpu_mb', r.get('load_gpu_mb', 'FAIL'))} MB "
                f"err={r.get('error', '')}",
                flush=True,
            )
    return rows


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(port: int, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: int = 300) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def exp_ssd(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Measures pure inference-time SSD read/write wear against a warm --serve instance.

    Isolates F_NOCACHE Engram streaming I/O from initial model weight upload.
    """
    rows: List[Dict[str, Any]] = []
    configs: List[Tuple[str, List[str]]] = [
        ("zero_ram_native", ["--engram-cache-mb", "0"]),
        ("lru_64mb_native", ["--engram-cache-mb", "64"]),
    ]
    if args.ple_gguf and os.path.exists(args.ple_gguf):
        configs.append(("zero_ram_ext_q8_0", ["--engram-cache-mb", "0", "--ple-gguf", args.ple_gguf]))
        configs.append(("lru_64mb_ext_q8_0", ["--engram-cache-mb", "64", "--ple-gguf", args.ple_gguf]))

    p4k = build_context_prompt(4096)
    workloads = [
        ("short_128dec", PROSE_SYSTEMS_PROMPT, 128),
        ("4k_64dec", p4k, 64),
    ]

    for label, extra in configs:
        port = _free_loopback_port()
        cmd = [
            args.binary,
            "--model", args.model,
            "--profile", args.profile,
            "--max-ctx", "8192",
            "--kv-cache", "nvfp4",
            "--no-think",
            "--temp", "0",
            "--serve",
            "--port", str(port),
        ] + extra
        srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            # Wait for eager load to complete.
            deadline = time.monotonic() + 180.0
            health0: Optional[Dict[str, Any]] = None
            while time.monotonic() < deadline:
                if srv.poll() is not None:
                    break
                try:
                    h = _http_json(port, "GET", "/health", timeout=5)
                    if h.get("loaded"):
                        health0 = h
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if not health0:
                err_txt = srv.stderr.read().decode("utf-8", errors="replace") if srv.stderr else ""
                rows.append({"experiment": "ssd", "config": label, "rc": 1, "error": err_txt[-200:]})
                continue

            # Let OS background I/O settle after model load.
            time.sleep(1.5)
            for wname, prompt_txt, max_tok in workloads:
                print(f"[ssd] {label} / {wname} (warm server)...", flush=True)
                h_before = _http_json(port, "GET", "/health", timeout=10)
                ssd0 = read_io_block_stats()
                t0 = time.monotonic()
                resp = _http_json(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-metal",
                        "messages": [{"role": "user", "content": prompt_txt}],
                        "max_tokens": max_tok,
                        "temperature": 0.0,
                        "think": False,
                    },
                    timeout=300,
                )
                wall_s = time.monotonic() - t0
                ssd1 = read_io_block_stats()
                h_after = _http_json(port, "GET", "/health", timeout=10)
                usage = resp.get("usage", {})
                r: Dict[str, Any] = {
                    "experiment": "ssd",
                    "config": label,
                    "workload": wname,
                    "model": os.path.basename(args.model),
                    "rc": 0,
                    "wall_s": round(wall_s, 3),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "prefill_tps": h_after.get("last_prefill_tps", 0.0),
                    "decode_tps": h_after.get("last_decode_tps", 0.0),
                    "gpu_mb": h_after.get("gpu_resident_mb", 0.0),
                    "engram_type": h_after.get("engram_type", ""),
                    "engram_cache_hits": max(0, h_after.get("engram_cache_hits", 0) - h_before.get("engram_cache_hits", 0)),
                    "engram_cache_misses": max(0, h_after.get("engram_cache_misses", 0) - h_before.get("engram_cache_misses", 0)),
                    "engram_cache_bytes": h_after.get("engram_cache_bytes", 0),
                    "ssd_read_bytes": max(0, ssd1["bytes_read"] - ssd0["bytes_read"]),
                    "ssd_write_bytes": max(0, ssd1["bytes_write"] - ssd0["bytes_write"]),
                    "ssd_read_ops": max(0, ssd1["ops_read"] - ssd0["ops_read"]),
                    "ssd_write_ops": max(0, ssd1["ops_write"] - ssd0["ops_write"]),
                }
                rows.append(r)
                print(
                    f"      rc=0 prefill={r['prefill_tps']} dec={r['decode_tps']} "
                    f"hits={r['engram_cache_hits']} misses={r['engram_cache_misses']} "
                    f"ssd_rd_MB={round(r['ssd_read_bytes']/1e6, 2)} "
                    f"ssd_wr_MB={round(r['ssd_write_bytes']/1e6, 3)}",
                    flush=True,
                )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()
    return rows


def exp_ppl(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if not args.ppl_file or not os.path.exists(args.ppl_file):
        raise SystemExit(f"--ppl-file not found: {args.ppl_file}")
    rows: List[Dict[str, Any]] = []
    configs: List[Tuple[str, str, List[str]]] = [
        ("native_f32", args.model, ["--kv-cache", "f32"]),
        ("native_f16", args.model, ["--kv-cache", "f16"]),
        ("native_nvfp4", args.model, ["--kv-cache", "nvfp4"]),
    ]
    if args.ple_gguf and os.path.exists(args.ple_gguf):
        configs.append(("ext_q8_0_f32", args.model, ["--kv-cache", "f32", "--ple-gguf", args.ple_gguf]))
        configs.append(("ext_q8_0_nvfp4", args.model, ["--kv-cache", "nvfp4", "--ple-gguf", args.ple_gguf]))
    if args.mtp_model and os.path.exists(args.mtp_model):
        configs.append(("mtp_q4km_f32", args.mtp_model, ["--kv-cache", "f32"]))
        configs.append(("mtp_q4km_nvfp4", args.mtp_model, ["--kv-cache", "nvfp4"]))

    for label, model_path, extra in configs:
        cmd = [
            "--model", model_path,
            "--profile", args.profile,
            "--max-ctx", str(args.max_ctx),
            "--ppl", args.ppl_file,
            "--ppl-ctx", str(args.ppl_ctx),
            "--ppl-max-tokens", str(args.ppl_max_tokens),
        ] + extra
        print(f"[ppl] {label} ({os.path.basename(model_path)})...", flush=True)
        r = run_q4m(args.binary, cmd)
        r["experiment"] = "ppl"
        r["config"] = label
        r["model"] = os.path.basename(model_path)
        rows.append(r)
        print(
            f"      rc={r['rc']} ppl={r.get('ppl','?')} nll={r.get('nll','?')} "
            f"gpu={r.get('load_gpu_mb','?')} MB engram={r.get('engram_type','?')}",
            flush=True,
        )
    return rows


def exp_spec(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    workloads = [
        ("code_refactor", CODE_REFACTOR_PROMPT),
        ("tech_prose", PROSE_SYSTEMS_PROMPT),
    ]
    # Primary model: N-gram sweep
    primary_modes: List[Tuple[str, List[str]]] = [
        ("baseline", []),
        ("ngram_4", ["--spec-ngram", "4"]),
        ("ngram_6", ["--spec-ngram", "6"]),
        ("ngram_8", ["--spec-ngram", "8"]),
    ]
    models_to_run: List[Tuple[str, str, List[Tuple[str, List[str]]]]] = [
        ("primary", args.model, primary_modes),
    ]
    if args.mtp_model and os.path.exists(args.mtp_model):
        mtp_modes: List[Tuple[str, List[str]]] = [
            ("baseline", []),
            ("ngram_6", ["--spec-ngram", "6"]),
            ("mtp_1", ["--spec-mtp", "1"]),
            ("mtp_2", ["--spec-mtp", "2"]),
            ("mtp_3", ["--spec-mtp", "3"]),
            ("hybrid_ng6_mtp2", ["--spec-ngram", "6", "--spec-mtp", "2"]),
        ]
        models_to_run.append(("mtp", args.mtp_model, mtp_modes))

    for mtag, model_path, modes in models_to_run:
        for wname, prompt in workloads:
            base_sha: Optional[str] = None
            base_tps: Optional[float] = None
            for mlabel, extra in modes:
                # Run twice for steady warm-cache timing, keep median/second run
                # (first run warms GGUF pages if switching models).
                reps = 2 if args.repeats >= 2 else 1
                best_r: Optional[Dict[str, Any]] = None
                for rep in range(reps):
                    cmd = [
                        "--model", model_path,
                        "--profile", args.profile,
                        "--max-ctx", "8192",
                        "--kv-cache", "nvfp4",
                        "--no-think",
                        "--temp", "0",
                        "--max-tokens", str(args.spec_tokens),
                        "--prompt", prompt,
                    ] + extra
                    r = run_q4m(args.binary, cmd)
                    best_r = r
                assert best_r is not None
                r = best_r
                if mlabel == "baseline":
                    base_sha = r.get("stdout_sha256")
                    base_tps = r.get("decode_tps")
                r["experiment"] = "spec"
                r["model_tag"] = mtag
                r["model"] = os.path.basename(model_path)
                r["workload"] = wname
                r["mode"] = mlabel
                r["greedy_exact_match"] = (r.get("stdout_sha256") == base_sha) if base_sha else False
                if base_tps and r.get("decode_tps"):
                    r["speedup_vs_base"] = round(r["decode_tps"] / base_tps, 3)
                rows.append(r)
                print(
                    f"[spec] {mtag}/{wname}/{mlabel}: rc={r['rc']} dec={r.get('decode_tps','?')} tok/s "
                    f"({r.get('speedup_vs_base','?')}x) acc={r.get('spec_accept_rate',0)}% "
                    f"exact={r['greedy_exact_match']}",
                    flush=True,
                )
    return rows


def write_outputs(out_prefix: Path, host: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    payload = {"host": host, "rows": rows}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Collect union of keys in stable order for CSV
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["host_label", "git_sha", "chip"] + keys)
        w.writeheader()
        for r in rows:
            flat = {"host_label": host["host_label"], "git_sha": host.get("git_sha", "unknown"), "chip": host["chip"]}
            flat.update(r)
            w.writerow(flat)
    print(f"Wrote {json_path} and {csv_path} ({len(rows)} rows)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible qwen4-metal benchmark runner")
    ap.add_argument("--binary", default="./build/qwen4-metal")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp-model", default="")
    ap.add_argument("--ple-gguf", default="")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--exp", required=True, help="Comma list from: ctx,kvram,ssd,ppl,spec")
    ap.add_argument("--ctx-buckets", default="")
    ap.add_argument("--ctx-kv-modes", default="nvfp4")
    ap.add_argument("--kvram-ctxs", default="4096,16384,32768,65536,131072")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--spec-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--ppl-file", default=os.path.expanduser("~/qwen4-benchmarks/wikitext2_test.txt"))
    ap.add_argument("--ppl-ctx", type=int, default=2048)
    ap.add_argument("--ppl-max-tokens", type=int, default=4096)
    ap.add_argument("--host-label", default="", help="Neutral host label for output artifacts (default: chip slug)")
    ap.add_argument("--out", required=True, help="Output path prefix (writes .json and .csv)")
    args = ap.parse_args()

    host = get_host_info(args.host_label)
    print(f"Host: {host['chip']} ({host['gpu_cores']} GPU cores, {host['ram_gib']} GiB, macOS {host['macos_version']})", flush=True)

    all_rows: List[Dict[str, Any]] = []
    exps = [e.strip() for e in args.exp.split(",") if e.strip()]
    dispatch = {
        "ctx": exp_ctx,
        "kvram": exp_kvram,
        "ssd": exp_ssd,
        "ppl": exp_ppl,
        "spec": exp_spec,
    }
    for e in exps:
        if e not in dispatch:
            raise SystemExit(f"Unknown experiment: {e}")
        all_rows.extend(dispatch[e](args))
        # Checkpoint after every experiment so partial progress is durable.
        write_outputs(Path(args.out), host, all_rows)

    return 0


if __name__ == "__main__":
    sys.exit(main())
