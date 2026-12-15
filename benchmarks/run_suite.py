#!/usr/bin/env python3
"""Reproducible hardware benchmark suite for qwen4-metal (stdlib-only Python 3.9+).

Runs controlled, deterministic measurements on an Apple Silicon host and writes
machine-readable JSON + CSV artifacts (numeric telemetry only; never logs prompt
or completion text):

  --exp ctx      : Context-length prefill & decode tok/s scaling (short..30K)
  --exp kvram    : GPU resident RAM scaling curve across f32/f16/nvfp4 (4K..128K)
  --exp longctx  : Genuinely populated long-context runs (32K..124K) with real
                   decoded tokens, peak RSS, host RAM headroom, and swap deltas
  --exp ssd      : IOBlockStorageDriver hardware SSD read/write wear telemetry +
                   exact server gpu_resident_bytes and Engram row/byte deltas
  --exp ppl      : Deterministic WikiText-2 FP64 perplexity (--ppl) ablations
  --exp longppl  : Long-window streaming PPL (>2048 tokens) exercising active
                   QSA sparse block selection across f32/f16/nvfp4
  --exp spec     : Lossless speculative decoding (N-gram adaptive vs fixed /
                   MTP / Hybrid) with multi-trial medians and strict SHA-256
                   greedy parity verification (never hashes failed/empty runs)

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
import select
import statistics
import subprocess
import sys
import threading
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

CODE_CPP_BOUNDS_PROMPT = """Add overflow-safe bounds checks to the following C++20 buffer slice helper while keeping the exact signature and behavior for valid ranges:

struct SliceView {
    const uint8_t* data;
    size_t size;
};

SliceView take_slice(SliceView view, size_t offset, size_t length) {
    if (offset + length > view.size) {
        return {nullptr, 0};
    }
    return {view.data + offset, length};
}

Return only the updated C++20 struct and function."""

CODE_SWIFT_CONFIG_PROMPT = """Extend the following Swift struct to support an optional maxTokens limit (clamped to 64...32768) and emit --max-tokens in arguments while preserving existing flag order:

struct LaunchConfig: Equatable {
    var modelPath: String
    var kvCache: String = "nvfp4"
    var specNgram: Int = 6

    var arguments: [String] {
        var args = ["--model", modelPath, "--kv-cache", kvCache]
        if specNgram > 0 { args += ["--spec-ngram", String(specNgram)] }
        return args
    }
}

Return only the updated Swift struct."""

CODE_JSON_SCHEMA_PROMPT = """Update the following Python configuration validator to reject negative retry counts and normalize timeout_ms to an integer while keeping all other checks identical:

def validate_service_config(cfg: dict) -> dict:
    name = str(cfg.get("name", "")).strip()
    if not name:
        raise ValueError("missing name")
    port = int(cfg.get("port", 8080))
    if port < 1 or port > 65535:
        raise ValueError("invalid port")
    retries = int(cfg.get("retries", 0))
    timeout_ms = cfg.get("timeout_ms", 5000)
    return {"name": name, "port": port, "retries": retries, "timeout_ms": timeout_ms}

Return only the updated Python function."""

PROSE_SYSTEMS_PROMPT = (
    "Explain in clear technical prose why single-token autoregressive decoding of a "
    "mixture-of-experts transformer on unified-memory Apple Silicon is memory-bandwidth "
    "bound, how hybrid linear-recurrent and sparse-attention layers change the memory "
    "footprint at long context, and why speculative verification amortizes weight reads "
    "without altering the output distribution."
)

_CTX_SNIPPETS = [
    "Section {i}: Unified memory architecture couples CPU and GPU caches over a single high-bandwidth fabric, eliminating PCIe staging copies while requiring disciplined working-set caps when coexisting with resident desktop services.",
    "Module {i}: Gated DeltaNet updates a fixed-size recurrent matrix per value head using sigmoid-gated normalization and an exponential decay factor, keeping state memory constant regardless of sequence depth.",
    "Block {i}: Qwen Sparse Attention pools every four consecutive key vectors into a single block descriptor before rotating at the block origin and selecting the top-2048 causal token positions.",
    "Storage {i}: Direct NVMe reads with F_NOCACHE bypass the macOS unified buffer cache so streaming a 20.5B per-layer embedding table never evicts resident GPU weights or inflates inactive page queues.",
    "Verification {i}: Capturing post-step recurrent snapshots during a batched speculative forward pass enables constant-time rollback to any accepted prefix length without replaying earlier tokens.",
]


def build_context_prompt(target_tokens: int) -> str:
    """Builds a deterministic prompt close to target_tokens (approx 42 tok/snippet)."""
    if target_tokens <= 96:
        return (
            "Summarize in three concise bullet points how F_NOCACHE direct NVMe "
            "streaming avoids macOS page-cache bloat during local LLM inference."
        )
    parts = ["Read the technical notes below and reply with one concise sentence summarizing the key theme.\n\n"]
    n_snips = max(1, (target_tokens - 40) // 42)
    for i in range(n_snips):
        parts.append(_CTX_SNIPPETS[i % len(_CTX_SNIPPETS)].format(i=i + 1))
        parts.append("\n")
    parts.append("\nProvide a one-sentence summary of the architecture themes above.")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Provenance & macOS telemetry helpers
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_host_info(host_label: str = "", binary: str = "", runner_path: Optional[Path] = None) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent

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

    clang_ver = "unknown"
    try:
        clang_ver = subprocess.check_output(["/usr/bin/clang++", "--version"], text=True).splitlines()[0].strip()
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
    dirty = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        st = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(st)
    except Exception:
        pass

    chip = sysctl("machdep.cpu.brand_string")
    if not host_label:
        slug = re.sub(r"[^a-z0-9]+", "-", chip.lower().replace("apple ", "")).strip("-")
        host_label = slug or "apple-silicon"

    mem_bytes = int(sysctl("hw.memsize") or "0")
    info: Dict[str, Any] = {
        "host_label": host_label,
        "git_sha": git_sha,
        "git_dirty": dirty,
        "runner_sha256": sha256_file(str((runner_path or Path(__file__)).resolve()))[:16],
        "binary_sha256": sha256_file(binary)[:16] if binary and os.path.isfile(binary) else "unknown",
        "clang_version": clang_ver,
        "chip": chip,
        "gpu_cores": gpu_cores,
        "ram_gib": round(mem_bytes / (1024 ** 3), 1),
        "macos_version": os_ver,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    return info


def read_vm_stats() -> Dict[str, int]:
    """Reads non-overlapping host available RAM (free + speculative + inactive), compressor, and swapouts."""
    out = subprocess.check_output(["vm_stat"], text=True)
    m_page = re.search(r"page size of (\d+) bytes", out)
    page = int(m_page.group(1)) if m_page else 16384

    def get_pages(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", out)
        return int(m.group(1)) if m else 0

    # Note: vm_stat prints (free_count - speculative_count) as "Pages free",
    # so free + speculative + inactive == XNU (free_count + inactive_count).
    free_p = get_pages("Pages free")
    spec_p = get_pages("Pages speculative")
    inact_p = get_pages("Pages inactive")
    comp_p = get_pages("Pages occupied by compressor")
    file_p = get_pages("File-backed pages")
    swapouts = get_pages("Swapouts")
    avail_bytes = (free_p + spec_p + inact_p) * page
    return {
        "page_bytes": page,
        "avail_bytes": avail_bytes,
        "compressor_bytes": comp_p * page,
        "file_backed_bytes": file_p * page,
        "swapouts": swapouts,
    }


def read_io_block_stats() -> Dict[str, int]:
    """Reads aggregate IOBlockStorageDriver Bytes (Read) / Bytes (Write) / Operations."""
    out = subprocess.check_output(["ioreg", "-r", "-c", "IOBlockStorageDriver", "-w", "0"], text=True)
    bytes_read = bytes_write = ops_read = ops_write = 0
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
_RE_PEAK_FOOTPRINT = re.compile(r"(\d+)\s+peak memory footprint")
_RE_MAX_RSS = re.compile(r"(\d+)\s+maximum resident set size")


def _classify_error(err_msg: str) -> str:
    low = err_msg.lower()
    if any(k in low for k in ("max_gpu_bytes", "min_free_ram_bytes", "resident_gpu_bytes", "refusing")):
        return "guardrail_refused"
    return "failed"


def run_q4m(
    binary: str,
    args: List[str],
    measure_ssd: bool = False,
    measure_mem: bool = False,
    timeout_s: int = 1800,
    capture_stdout: bool = False,
) -> Dict[str, Any]:
    ssd0 = read_io_block_stats() if measure_ssd else None
    vm0 = read_vm_stats() if measure_mem else None
    cmd = (["/usr/bin/time", "-l", binary] + args) if measure_mem else ([binary] + args)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s)
    wall_s = time.monotonic() - t0
    ssd1 = read_io_block_stats() if measure_ssd else None
    vm1 = read_vm_stats() if measure_mem else None
    stderr_txt = proc.stderr.decode("utf-8", errors="replace")

    rec: Dict[str, Any] = {
        "rc": proc.returncode,
        "status": "ok" if proc.returncode == 0 else "failed",
        "wall_s": round(wall_s, 3),
        "stdout_bytes": len(proc.stdout),
    }

    if measure_mem:
        mf = _RE_PEAK_FOOTPRINT.search(stderr_txt)
        mr = _RE_MAX_RSS.search(stderr_txt)
        if mf:
            rec["peak_footprint_mb"] = round(int(mf.group(1)) / 1048576.0, 1)
        if mr:
            rec["max_rss_mb"] = round(int(mr.group(1)) / 1048576.0, 1)
        if vm0 and vm1:
            rec["host_avail_before_mb"] = round(vm0["avail_bytes"] / 1048576.0, 1)
            rec["host_avail_after_mb"] = round(vm1["avail_bytes"] / 1048576.0, 1)
            rec["compressor_delta_mb"] = round((vm1["compressor_bytes"] - vm0["compressor_bytes"]) / 1048576.0, 1)
            rec["swapouts_delta"] = max(0, vm1["swapouts"] - vm0["swapouts"])

    if proc.returncode != 0:
        pre_time = re.split(
            r"^\s*[0-9.]+\s+real\s+[0-9.]+\s+user\s+[0-9.]+\s+sys\b",
            stderr_txt,
            maxsplit=1,
            flags=re.MULTILINE,
        )[0]
        err_lines = [ln.strip() for ln in pre_time.splitlines() if ln.strip()]
        err_msg = err_lines[-1] if err_lines else f"exit {proc.returncode}"
        rec["error"] = err_msg
        rec["status"] = _classify_error(pre_time if pre_time.strip() else err_msg)
        rec["stdout_sha256"] = None
        return rec

    # Only hash non-empty successful stdout so failed/empty runs can never compare equal.
    rec["stdout_sha256"] = hashlib.sha256(proc.stdout).hexdigest() if len(proc.stdout) > 0 else None
    if capture_stdout:
        rec["_stdout_text"] = proc.stdout.decode("utf-8", errors="replace")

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


def _start_ready_server(
    binary: str, base_args: List[str], timeout_s: float = 240.0
) -> Tuple[subprocess.Popen, Dict[str, Any], List[str]]:
    """Launches --serve with --port 0 --ready-fd and drains stderr continuously."""
    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)
    stderr_lines: List[str] = []

    cmd = [binary] + base_args + ["--serve", "--port", "0", "--ready-fd", str(w_fd)]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(w_fd,)
    )
    os.close(w_fd)

    def _drain() -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip())
            if len(stderr_lines) > 200:
                del stderr_lines[:-200]

    th = threading.Thread(target=_drain, daemon=True)
    th.start()

    buf = b""
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            rem = max(0.05, min(0.5, deadline - time.monotonic()))
            rlist, _, _ = select.select([r_fd], [], [], rem)
            if rlist:
                chunk = os.read(r_fd, 4096)
                if not chunk:
                    break
                buf += chunk
                if b"\n" in buf:
                    break
            elif proc.poll() is not None:
                break
    finally:
        os.close(r_fd)

    def _kill_child() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        th.join(timeout=2)

    if b"\n" not in buf:
        _kill_child()
        raise RuntimeError("server failed readiness: " + " | ".join(stderr_lines[-5:]))

    try:
        ready = json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
        port = int(ready["port"])
        if port <= 0 or port > 65535:
            raise ValueError(f"invalid port: {port}")
    except Exception as exc:
        _kill_child()
        raise RuntimeError(f"malformed readiness line ({exc}): " + " | ".join(stderr_lines[-5:])) from exc
    return proc, ready, stderr_lines


def _http_json(
    port: int, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: int = 300
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
            r = run_q4m(args.binary, cmd, measure_mem=True)
            r["experiment"] = "ctx"
            r["kv_mode"] = kv
            r["bucket"] = label
            r["model"] = os.path.basename(args.model)
            r["profile"] = args.profile
            rows.append(r)
            print(
                f"      status={r['status']} prefill={r.get('prefill_tokens','?')}@{r.get('prefill_tps','?')} tok/s "
                f"decode={r.get('decode_tokens','?')}@{r.get('decode_tps','?')} tok/s "
                f"gpu={r.get('gpu_mb','?')} MB peak={r.get('peak_footprint_mb','?')} MB",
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
            r = run_q4m(args.binary, cmd, measure_mem=True)
            r["experiment"] = "kvram"
            r["kv_mode"] = kv
            r["requested_max_ctx"] = c
            r["model"] = os.path.basename(args.model)
            r["profile"] = args.profile
            rows.append(r)
            print(
                f"        status={r['status']} gpu={r.get('gpu_mb', r.get('load_gpu_mb', 'FAIL'))} MB "
                f"err={r.get('error', '')}",
                flush=True,
            )
    return rows


def exp_longctx(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Genuinely populated long-context capacity & decode runs (32K..124K)."""
    rows: List[Dict[str, Any]] = []
    kv_modes = args.longctx_kv_modes.split(",")
    # (target_prompt_tokens, configured_max_ctx, label)
    default_points = [
        (31000, 32768, "32k"),
        (63000, 65536, "64k"),
        (95000, 98304, "96k"),
        (124000, 131072, "128k"),
    ]
    if args.longctx_points:
        wanted = set(args.longctx_points.split(","))
        points = [p for p in default_points if p[2] in wanted]
    else:
        points = default_points

    for kv in kv_modes:
        for target_tok, max_ctx, label in points:
            prompt_text = build_context_prompt(target_tok)
            cmd = [
                "--model", args.model,
                "--profile", args.profile,
                "--max-ctx", str(max_ctx),
                "--kv-cache", kv,
                "--no-think",
                "--temp", "0",
                "--max-tokens", str(args.longctx_decode_tokens),
                "--prompt", prompt_text,
            ]
            print(f"[longctx] kv={kv} target={label} (max_ctx={max_ctx})...", flush=True)
            r = run_q4m(args.binary, cmd, measure_mem=True, timeout_s=3600)
            r["experiment"] = "longctx"
            r["kv_mode"] = kv
            r["bucket"] = label
            r["requested_max_ctx"] = max_ctx
            r["model"] = os.path.basename(args.model)
            r["profile"] = args.profile
            rows.append(r)
            print(
                f"          status={r['status']} prefill={r.get('prefill_tokens','?')}@{r.get('prefill_tps','?')} tok/s "
                f"decode={r.get('decode_tokens','?')}@{r.get('decode_tps','?')} tok/s "
                f"gpu={r.get('gpu_mb','?')} MB peak={r.get('peak_footprint_mb','?')} MB "
                f"swapouts={r.get('swapouts_delta','?')} err={r.get('error','')}",
                flush=True,
            )
    return rows


_NIAH_TOPICS = [
    "storage controller telemetry: NVMe queue depth, thermal throttling margin, and F_NOCACHE page bypass ratios",
    "Metal shader register allocation: SIMD-group occupancy, shared memory bank strides, and FP32 accumulation bounds",
    "linear attention stability: Gated DeltaNet decay eigenvalues, depthwise conv tap alignment, and L2 norm epsilon",
    "sparse attention routing: Block-4 pooled indexer key norms, radix top-k tie ordering, and causal tail masking",
    "unified memory admission: XNU free/inactive page accounting, GPU working-set ceilings, and swapout prevention",
    "quantization block layout: Q4_K super-block min/scale unpacking, Q6_K high-bit masks, and IQ4_XS codebook lookup",
    "multi-turn server caching: pre-assistant snapshot boundaries, system-prefix reuse, and generation-scoped cancel",
    "speculative decoding verification: per-step recurrent rollback slots, N-gram suffix rings, and MTP draft alignment",
    "workspace broker confinement: O_NOFOLLOW descriptor walks, atomic file replacement, and Seatbelt network denial",
    "compiler build hygiene: zero-dependency clang++ C++20 flags, static symbol audits, and deterministic unit fixtures",
]


def build_niah_prompt(target_tokens: int, depth_pct: int, passkey: str) -> str:
    """Builds a varied, non-repetitive technical haystack with one exact passkey needle at depth_pct."""
    # Calibrated on Qwen4 BPE (~74.3 tokens per entry with unique hex tags/ids).
    n_blocks = max(20, int(target_tokens / 75))
    needle_idx = max(1, min(n_blocks - 1, int(round(n_blocks * (depth_pct / 100.0)))))
    parts: List[str] = [
        "You are reading a numbered systems engineering archive. One specific entry contains the unique "
        "verification passkey for project Orion-7. Read carefully and answer the final question accurately.\n\n"
    ]
    for i in range(n_blocks):
        if i == needle_idx:
            parts.append(
                f"[Archive Entry #{i:05d} | PRIORITY RECORD] "
                f"The unique verification passkey for project Orion-7 is {passkey}. "
                f"Record this exact passkey string ({passkey}) for audit confirmation.\n"
            )
        topic = _NIAH_TOPICS[i % len(_NIAH_TOPICS)]
        tag = hashlib.sha256(f"orion-haystack-{i}-{target_tokens}".encode()).hexdigest()[:10]
        parts.append(
            f"[Archive Entry #{i:05d} | ref={tag}] Notes on {topic}; "
            f"batch_id={i * 17 + 3}, shard={(i * 13) % 97}, checksum={tag[:6]}, status=nominal.\n"
        )
    parts.append(
        "\nQuestion: What is the exact verification passkey for project Orion-7 stated in the archive above? "
        "Reply with ONLY the exact passkey string and nothing else."
    )
    return "".join(parts)


def exp_niah(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Needle-in-a-Haystack exact passkey retrieval across 16K..128K contexts and depths."""
    rows: List[Dict[str, Any]] = []
    kv_modes = [k.strip() for k in args.niah_kv_modes.split(",") if k.strip()]
    depths = [int(d.strip()) for d in args.niah_depths.split(",") if d.strip()]
    point_map = {
        "16k": (14500, 16384),
        "32k": (29500, 32768),
        "64k": (61000, 65536),
        "128k": (122000, 131072),
    }
    wanted_pts = [p.strip() for p in args.niah_points.split(",") if p.strip()]
    words = ["ALPHA", "BRAVO", "CEDAR", "DELTA", "EMBER", "FJORD", "GROVE", "HAVEN", "INDEX", "KELP", "LOTUS", "METAL"]
    idx = 0
    for kv in kv_modes:
        for label in wanted_pts:
            if label not in point_map:
                raise SystemExit(f"Unknown NIAH point: {label}")
            target_tok, max_ctx = point_map[label]
            for depth in depths:
                w1 = words[idx % len(words)]
                w2 = words[(idx * 5 + 3) % len(words)]
                code = 1000 + ((idx * 7919 + max_ctx + depth * 31) % 8999)
                passkey = f"{w1}-{code}-{w2}"
                idx += 1
                prompt_text = build_niah_prompt(target_tok, depth, passkey)
                cmd = [
                    "--model", args.model,
                    "--profile", args.profile,
                    "--max-ctx", str(max_ctx),
                    "--kv-cache", kv,
                    "--no-think",
                    "--temp", "0",
                    "--max-tokens", "32",
                    "--prompt", prompt_text,
                ]
                print(f"[niah] kv={kv} ctx={label} depth={depth}%...", flush=True)
                r = run_q4m(args.binary, cmd, measure_mem=True, timeout_s=3600, capture_stdout=True)
                out_txt = r.pop("_stdout_text", "")
                matched = bool(r["status"] == "ok" and out_txt.strip() == passkey)
                r["experiment"] = "niah"
                r["kv_mode"] = kv
                r["bucket"] = label
                r["requested_max_ctx"] = max_ctx
                r["depth_pct"] = depth
                r["passkey_expected"] = passkey
                r["exact_match"] = matched
                r["model"] = os.path.basename(args.model)
                r["profile"] = args.profile
                rows.append(r)
                print(
                    f"       status={r['status']} match={matched} prefill={r.get('prefill_tokens','?')}@{r.get('prefill_tps','?')} tok/s "
                    f"dec={r.get('decode_tps','?')} tok/s gpu={r.get('gpu_mb','?')} MB peak={r.get('peak_footprint_mb','?')} MB",
                    flush=True,
                )
    return rows


def exp_ssd(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Measures warm-server SSD I/O telemetry with exact gpu_resident_bytes and Engram deltas."""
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
        base_args = [
            "--model", args.model,
            "--profile", args.profile,
            "--max-ctx", "8192",
            "--kv-cache", "nvfp4",
            "--no-think",
            "--temp", "0",
        ] + extra
        try:
            srv, ready, _stderr = _start_ready_server(args.binary, base_args)
        except Exception as exc:
            rows.append({"experiment": "ssd", "config": label, "rc": 1, "status": "failed", "error": str(exc)})
            continue
        try:
            port = int(ready["port"])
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
                rows.append({"experiment": "ssd", "config": label, "rc": 1, "status": "failed", "error": "health not loaded"})
                continue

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
                gpu_bytes = h_after.get("gpu_resident_bytes")
                if not isinstance(gpu_bytes, int) or gpu_bytes <= 0:
                    raise RuntimeError(f"missing or invalid gpu_resident_bytes in /health: {gpu_bytes}")
                usage = resp.get("usage", {})
                r: Dict[str, Any] = {
                    "experiment": "ssd",
                    "config": label,
                    "workload": wname,
                    "model": os.path.basename(args.model),
                    "rc": 0,
                    "status": "ok",
                    "wall_s": round(wall_s, 3),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "prefill_tps": h_after.get("last_prefill_tps", 0.0),
                    "decode_tps": h_after.get("last_decode_tps", 0.0),
                    "gpu_resident_bytes": gpu_bytes,
                    "gpu_mb": round(gpu_bytes / 1048576.0, 1),
                    "engram_type": h_after.get("engram_type", ""),
                    "engram_rows_delta": max(0, h_after.get("engram_rows_read", 0) - h_before.get("engram_rows_read", 0)),
                    "engram_bytes_delta": max(0, h_after.get("engram_bytes_read", 0) - h_before.get("engram_bytes_read", 0)),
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
                    f"      rc=0 gpu={r['gpu_mb']} MB prefill={r['prefill_tps']} dec={r['decode_tps']} "
                    f"engram_rows={r['engram_rows_delta']} hits={r['engram_cache_hits']} misses={r['engram_cache_misses']} "
                    f"ssd_rd_MB={round(r['ssd_read_bytes']/1e6, 2)} ssd_wr_MB={round(r['ssd_write_bytes']/1e6, 3)}",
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


def exp_ppl(args: argparse.Namespace, long_mode: bool = False) -> List[Dict[str, Any]]:
    if not args.ppl_file or not os.path.exists(args.ppl_file):
        raise SystemExit(f"--ppl-file not found: {args.ppl_file}")
    rows: List[Dict[str, Any]] = []
    if long_mode:
        # Streaming long-window PPL past 2,048 tokens so QSA top-2048 sparse selection is active.
        windows = [int(x) for x in args.longppl_ctxs.split(",")]
        kv_list = ["f32", "f16", "nvfp4"]
        for w in windows:
            for kv in kv_list:
                label = f"long_{w}_{kv}"
                cmd = [
                    "--model", args.model,
                    "--profile", args.profile,
                    "--max-ctx", str(max(args.max_ctx, w)),
                    "--kv-cache", kv,
                    "--ppl", args.ppl_file,
                    "--ppl-ctx", str(w),
                    "--ppl-max-tokens", str(args.longppl_max_tokens),
                ]
                print(f"[longppl] {label}...", flush=True)
                r = run_q4m(args.binary, cmd, measure_mem=True, timeout_s=3600)
                r["experiment"] = "longppl"
                r["config"] = label
                r["kv_mode"] = kv
                r["ppl_window"] = w
                r["model"] = os.path.basename(args.model)
                rows.append(r)
                print(
                    f"          status={r['status']} ppl={r.get('ppl','?')} nll={r.get('nll','?')} "
                    f"scored={r.get('ppl_scored','?')} peak={r.get('peak_footprint_mb','?')} MB",
                    flush=True,
                )
        return rows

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
        r = run_q4m(args.binary, cmd, measure_mem=True)
        r["experiment"] = "ppl"
        r["config"] = label
        r["ppl_window"] = args.ppl_ctx
        r["model"] = os.path.basename(model_path)
        rows.append(r)
        print(
            f"      status={r['status']} ppl={r.get('ppl','?')} nll={r.get('nll','?')} "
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
    if args.spec_extra_code:
        workloads.extend([
            ("code_cpp_bounds", CODE_CPP_BOUNDS_PROMPT),
            ("code_swift_config", CODE_SWIFT_CONFIG_PROMPT),
            ("code_json_schema", CODE_JSON_SCHEMA_PROMPT),
        ])
    primary_modes: List[Tuple[str, List[str]]] = [
        ("baseline", []),
        ("ngram_4", ["--spec-ngram", "4"]),
        ("ngram_6", ["--spec-ngram", "6"]),
        ("ngram_8", ["--spec-ngram", "8"]),
        ("ngram_6_fixed", ["--spec-ngram", "6", "--no-adaptive-ngram"]),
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

    reps = max(1, int(args.repeats))
    for mtag, model_path, modes in models_to_run:
        for wname, prompt in workloads:
            base_sha: Optional[str] = None
            base_tps: Optional[float] = None
            for mlabel, extra in modes:
                trials: List[Dict[str, Any]] = []
                for _ in range(reps):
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
                    trials.append(run_q4m(args.binary, cmd))

                ok_trials = [t for t in trials if t["rc"] == 0 and t.get("stdout_sha256") and t.get("decode_tokens", 0) > 0]
                bad_trials = [t for t in trials if not (t["rc"] == 0 and t.get("stdout_sha256") and t.get("decode_tokens", 0) > 0)]
                if len(ok_trials) != len(trials):
                    first_bad = bad_trials[0]
                    r = dict(first_bad)
                    r["status"] = first_bad.get("status") if first_bad.get("status") in ("failed", "guardrail_refused") else "failed"
                    if r["rc"] == 0:
                        r["rc"] = 1
                    r["error"] = first_bad.get("error") or f"incomplete trial set ({len(ok_trials)}/{len(trials)} succeeded)"
                    r["trials_count"] = len(trials)
                    r["trials_ok"] = len(ok_trials)
                    r["trials_failed"] = len(bad_trials)
                    r["trial_decode_tps"] = [t.get("decode_tps", 0.0) for t in ok_trials]
                    r["failed_trial_errors"] = [t.get("error") or f"rc={t.get('rc')} stdout_bytes={t.get('stdout_bytes', 0)}" for t in bad_trials]
                    r["all_trials_identical_sha"] = False
                    r["greedy_exact_match"] = False
                else:
                    # Pick median decode_tps trial while preserving all trial numbers.
                    ok_sorted = sorted(ok_trials, key=lambda t: t.get("decode_tps", 0.0))
                    med_idx = len(ok_sorted) // 2
                    r = dict(ok_sorted[med_idx])
                    r["trials_count"] = len(trials)
                    r["trials_ok"] = len(ok_trials)
                    r["trials_failed"] = 0
                    r["trial_decode_tps"] = [t.get("decode_tps", 0.0) for t in ok_trials]
                    r["trial_prefill_tps"] = [t.get("prefill_tps", 0.0) for t in ok_trials]
                    r["decode_tps_median"] = round(statistics.median(r["trial_decode_tps"]), 2)
                    r["decode_tps_min"] = round(min(r["trial_decode_tps"]), 2)
                    r["decode_tps_max"] = round(max(r["trial_decode_tps"]), 2)
                    r["all_trials_identical_sha"] = len({t["stdout_sha256"] for t in ok_trials}) == 1

                if mlabel == "baseline":
                    if r["status"] == "ok" and r["rc"] == 0 and r.get("stdout_sha256"):
                        base_sha = r["stdout_sha256"]
                        base_tps = r.get("decode_tps_median", r.get("decode_tps"))
                r["experiment"] = "spec"
                r["model_tag"] = mtag
                r["model"] = os.path.basename(model_path)
                r["workload"] = wname
                r["mode"] = mlabel
                r["greedy_exact_match"] = bool(
                    r["status"] == "ok"
                    and r["rc"] == 0
                    and r.get("trials_failed", 0) == 0
                    and r.get("trials_ok", 0) == len(trials)
                    and r.get("stdout_bytes", 0) > 0
                    and r.get("stdout_sha256") is not None
                    and base_sha is not None
                    and r["stdout_sha256"] == base_sha
                    and r.get("all_trials_identical_sha") is True
                )
                med_tps = r.get("decode_tps_median", r.get("decode_tps"))
                if base_tps and med_tps:
                    r["speedup_vs_base"] = round(med_tps / base_tps, 3)
                rows.append(r)
                print(
                    f"[spec] {mtag}/{wname}/{mlabel} (n={reps}): status={r['status']} "
                    f"dec={r.get('decode_tps','?')} tok/s ({r.get('speedup_vs_base','?')}x) "
                    f"acc={r.get('spec_accept_rate',0)}% exact={r['greedy_exact_match']}",
                    flush=True,
                )
    return rows


def write_outputs(out_prefix: Path, host: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    payload = {"host": host, "rows": rows}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            flat = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()}
            w.writerow(flat)
    print(f"Wrote {json_path} and {csv_path} ({len(rows)} rows)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="qwen4-metal reproducible hardware benchmark suite")
    ap.add_argument("--binary", default="./build/qwen4-metal")
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True, choices=["studio", "macbook", "m1-32gb"])
    ap.add_argument("--host-label", default="")
    ap.add_argument("--ple-gguf", default="")
    ap.add_argument("--mtp-model", default="")
    ap.add_argument("--ppl-file", default="")
    ap.add_argument("--exp", default="ctx,kvram,ssd,spec",
                    help="Comma-separated experiments: ctx,kvram,longctx,ssd,ppl,longppl,spec,niah")
    ap.add_argument("--niah-points", default="32k,64k,128k")
    ap.add_argument("--niah-depths", default="10,50,90")
    ap.add_argument("--niah-kv-modes", default="nvfp4")
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--ctx-buckets", default="")
    ap.add_argument("--ctx-kv-modes", default="nvfp4")
    ap.add_argument("--kvram-ctxs", default="4096,16384,32768,65536,131072")
    ap.add_argument("--longctx-kv-modes", default="nvfp4")
    ap.add_argument("--longctx-points", default="32k,64k,96k,128k")
    ap.add_argument("--longctx-decode-tokens", type=int, default=32)
    ap.add_argument("--ppl-ctx", type=int, default=2048)
    ap.add_argument("--ppl-max-tokens", type=int, default=4096)
    ap.add_argument("--longppl-ctxs", default="4096,8192")
    ap.add_argument("--longppl-max-tokens", type=int, default=8192)
    ap.add_argument("--spec-tokens", type=int, default=128)
    ap.add_argument("--spec-extra-code", action="store_true",
                    help="Include 3 additional code-edit workloads (C++, Swift, Python schema) in spec")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--allow-failures", action="store_true")
    ap.add_argument("--out", required=True, help="Output path prefix (writes .json and .csv)")
    args = ap.parse_args()

    host = get_host_info(args.host_label, binary=args.binary)
    exps = [e.strip() for e in args.exp.split(",") if e.strip()]
    rows: List[Dict[str, Any]] = []
    out_prefix = Path(args.out)

    for e in exps:
        if e == "ctx":
            rows.extend(exp_ctx(args))
        elif e == "kvram":
            rows.extend(exp_kvram(args))
        elif e == "longctx":
            rows.extend(exp_longctx(args))
        elif e == "ssd":
            rows.extend(exp_ssd(args))
        elif e == "ppl":
            rows.extend(exp_ppl(args, long_mode=False))
        elif e == "longppl":
            rows.extend(exp_ppl(args, long_mode=True))
        elif e == "spec":
            rows.extend(exp_spec(args))
        elif e == "niah":
            rows.extend(exp_niah(args))
        else:
            raise SystemExit(f"Unknown experiment: {e}")
        write_outputs(out_prefix, host, rows)

    unexpected_failures = [r for r in rows if r.get("status") == "failed"]
    if unexpected_failures and not args.allow_failures:
        print(f"ERROR: {len(unexpected_failures)} unexpected benchmark failures", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
