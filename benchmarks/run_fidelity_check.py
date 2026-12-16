#!/usr/bin/env python3
"""Independent full-model numerical fidelity check: qwen4-metal vs upstream llama.cpp.

Compares both engines on the exact same GGUF checkpoint across:
  1. Deterministic next-token probability / logit distributions over 5 diverse
     prompts (`qwen4-metal --dump-next-logits 64 --max-tokens 0` vs
     `llama-server /completion` with `n_predict=1, n_probs=64, temperature=0`).
  2. Greedy 64-token continuation prefix agreement on the same 5 prompts.
  3. Independent WikiText-2 perplexity side-by-side (`qwen4-metal --ppl` vs
     `llama-perplexity` over the same text file and 2048-token window).

Outputs numeric JSON telemetry only (no prompt or completion text saved).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_llamacpp_compare import _check_studio_ollama_guard  # noqa: E402
from run_suite import get_host_info  # noqa: E402


FIDELITY_PROMPTS: List[Tuple[str, str]] = [
    (
        "code_python",
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n",
    ),
    (
        "code_cpp",
        "#include <cstdint>\n#include <cstddef>\n\n"
        "size_t align_up(size_t n, size_t align) {\n"
        "    return (n + align - 1) & ~(align - 1);\n"
        "}\n\n"
        "// Next function checks whether x is a power of two:\n"
        "bool is_pow2(size_t x) {\n    return ",
    ),
    (
        "math_reasoning",
        "Let a = 17 and b = 29. Compute (a * b) + (b - a) step by step.\n"
        "First, 17 * 29 = 493. Second, 29 - 17 = 12. Therefore the sum is ",
    ),
    (
        "factual_systems",
        "On Apple Silicon unified memory, the CPU and GPU share the same physical "
        "DRAM pool. Using F_NOCACHE with pread avoids inserting file pages into the ",
    ),
    (
        "prose_technical",
        "In a hybrid transformer combining Gated DeltaNet recurrent layers with sparse "
        "attention layers, the recurrent state size remains constant with sequence length "
        "while the sparse attention key-value cache grows linearly unless compressed to ",
    ),
]

_RE_LLAMA_PPL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
_RE_LLAMA_STRIDED = re.compile(r"\[(\d+)\]([0-9.]+)")
_RE_Q4M_PPL = re.compile(r"ppl:\s+tokens=(\d+)\s+scored=(\d+)\s+nll=([0-9.]+)\s+ppl=([0-9.]+)")


def _free_port() -> int:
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


def _start_llama_server(llama_server: str, model: str, max_ctx: int = 4096) -> Tuple[subprocess.Popen, int, Path]:
    port = _free_port()
    cmd = [
        llama_server,
        "-m", model,
        "-ngl", "99",
        "-fa", "auto",
        "-ctk", "f16",
        "-ctv", "f16",
        "-c", str(max_ctx),
        "-lm", "none",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    fd, err_str = tempfile.mkstemp(prefix="q4m_fid_llama_", suffix=".stderr")
    os.close(fd)
    err_path = Path(err_str)
    with open(err_path, "wb") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=err_f,
            start_new_session=True,
        )
    deadline = time.monotonic() + 240.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = err_path.read_text(encoding="utf-8", errors="replace") if err_path.exists() else ""
            err_path.unlink(missing_ok=True)
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}): {err[-400:]}")
        try:
            h = _http_json(port, "GET", "/health", timeout=3)
            if h.get("status") == "ok":
                return proc, port, err_path
        except Exception:
            pass
        time.sleep(0.4)
    _stop_proc(proc, err_path)
    raise RuntimeError("llama-server timed out waiting for /health ok")


def _stop_proc(proc: subprocess.Popen, err_path: Optional[Path] = None) -> None:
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
    if err_path is not None:
        err_path.unlink(missing_ok=True)


def _q4m_next_logits(q4m_bin: str, model: str, profile: str, kv_mode: str, prompt: str, top_k: int = 64) -> Dict[str, Any]:
    cmd = [
        q4m_bin,
        "--model", model,
        "--profile", profile,
        "--max-ctx", "4096",
        "--kv-cache", kv_mode,
        "--raw",
        "--prompt", prompt,
        "--max-tokens", "0",
        "--dump-next-logits", str(top_k),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"q4m --dump-next-logits failed (rc={r.returncode}): {r.stderr[-300:]}")
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def _q4m_greedy(q4m_bin: str, model: str, profile: str, kv_mode: str, prompt: str, max_tokens: int = 64) -> str:
    cmd = [
        q4m_bin,
        "--model", model,
        "--profile", profile,
        "--max-ctx", "4096",
        "--kv-cache", kv_mode,
        "--raw",
        "--temp", "0",
        "--max-tokens", str(max_tokens),
        "--prompt", prompt,
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"q4m greedy failed (rc={r.returncode}): {r.stderr[-300:]}")
    # src/main.mm unconditionally emits one trailing '\n' after prompt generation;
    # strip only that single CLI newline so model-generated whitespace is preserved.
    return r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout


def _llama_next_probs(port: int, prompt: str, top_k: int = 64) -> List[Dict[str, Any]]:
    resp = _http_json(
        port,
        "POST",
        "/completion",
        {
            "prompt": prompt,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": top_k,
            "cache_prompt": False,
        },
        timeout=300,
    )
    probs_list = resp.get("completion_probabilities") or []
    if not probs_list:
        raise RuntimeError(f"llama-server returned no completion_probabilities: {list(resp.keys())}")
    first = probs_list[0]
    top = first.get("top_logprobs") or first.get("top_probs") or first.get("probs") or []
    out: List[Dict[str, Any]] = []
    for entry in top:
        tid = entry.get("id")
        if tid is None:
            continue
        if "logprob" in entry and entry["logprob"] is not None:
            lp = float(entry["logprob"])
            p = math.exp(lp)
        else:
            p = float(entry.get("prob", 0.0))
            lp = math.log(max(p, 1e-30))
        out.append({"id": int(tid), "prob": p, "logprob": lp})
    if not out:
        raise RuntimeError(f"llama-server returned empty top_logprobs: {first}")
    out.sort(key=lambda e: (-e["prob"], e["id"]))
    return out


def _llama_greedy(port: int, prompt: str, max_tokens: int = 64) -> str:
    resp = _http_json(
        port,
        "POST",
        "/completion",
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "ignore_eos": False,
            "cache_prompt": False,
        },
        timeout=300,
    )
    return str(resp.get("content", ""))


def _compare_distributions(
    q_top: List[Dict[str, Any]],
    l_top: List[Dict[str, Any]],
    q_lse: Optional[float] = None,
    expected_top_k: int = 64,
) -> Dict[str, Any]:
    if len(q_top) < expected_top_k or len(l_top) < expected_top_k:
        raise RuntimeError(
            f"expected at least {expected_top_k} top-k entries per engine, got q4m={len(q_top)} llama={len(l_top)}"
        )
    q_top = q_top[:expected_top_k]
    l_top = l_top[:expected_top_k]
    q_ids = [int(x["id"]) for x in q_top]
    l_ids = [int(x["id"]) for x in l_top]
    q_map = {int(x["id"]): float(x["prob"]) for x in q_top}
    l_map = {int(x["id"]): float(x["prob"]) for x in l_top}
    q_lp = {
        int(x["id"]): (float(x["logit"]) - q_lse if (q_lse is not None and "logit" in x) else math.log(max(float(x["prob"]), 1e-30)))
        for x in q_top
    }
    l_lp = {int(x["id"]): float(x["logprob"]) for x in l_top}
    union = sorted(set(q_map) | set(l_map))
    dot = sum(q_map.get(i, 0.0) * l_map.get(i, 0.0) for i in union)
    nq = math.sqrt(sum(q_map.get(i, 0.0) ** 2 for i in union))
    nl = math.sqrt(sum(l_map.get(i, 0.0) ** 2 for i in union))
    cos = dot / (nq * nl) if (nq > 0 and nl > 0) else 0.0
    max_pdiff = max((abs(q_map.get(i, 0.0) - l_map.get(i, 0.0)) for i in union), default=0.0)

    shared = sorted(set(q_map) & set(l_map))
    lp_diffs = [abs(q_lp[i] - l_lp[i]) for i in shared]
    max_lp_diff = max(lp_diffs, default=0.0)
    rmse_lp = math.sqrt(sum(d * d for d in lp_diffs) / len(lp_diffs)) if lp_diffs else 0.0
    top1_lp_diff = abs(q_lp[q_ids[0]] - l_lp[l_ids[0]]) if (q_ids and l_ids and q_ids[0] == l_ids[0]) else max_lp_diff

    # Renormalized top-K KL divergence (eps=1e-12 floor for llama top-K IDs absent from q4m top-K).
    eps = 1e-12
    lsum = sum(l_map[i] for i in l_map) or 1.0
    qsum = sum(q_map[i] for i in q_map) or 1.0
    kl = 0.0
    for i in l_map:
        pl = max(l_map[i] / lsum, eps)
        pq = max(q_map.get(i, eps) / qsum, eps)
        kl += pl * math.log(pl / pq)

    top1_match = bool(q_ids and l_ids and q_ids[0] == l_ids[0])
    top5_overlap = len(set(q_ids[:5]) & set(l_ids[:5]))
    top10_overlap = len(set(q_ids[:10]) & set(l_ids[:10]))
    return {
        "top_k": expected_top_k,
        "kl_eps": eps,
        "q4m_top1_id": q_ids[0] if q_ids else -1,
        "llama_top1_id": l_ids[0] if l_ids else -1,
        "q4m_top1_prob": round(q_top[0]["prob"], 6) if q_top else 0.0,
        "llama_top1_prob": round(l_top[0]["prob"], 6) if l_top else 0.0,
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "top10_overlap": top10_overlap,
        "shared_top64_count": len(shared),
        "prob_cosine": round(cos, 6),
        "max_prob_abs_diff": round(max_pdiff, 6),
        "top1_logprob_abs_diff": round(top1_lp_diff, 6),
        "shared_logprob_rmse": round(rmse_lp, 6),
        "shared_logprob_max_diff": round(max_lp_diff, 6),
        "kl_llama_to_q4m": round(max(0.0, kl), 6),
    }


def _common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _run_ppl_pair(
    q4m_bin: str,
    llama_ppl_bin: str,
    model: str,
    profile: str,
    ppl_file: str,
    ppl_ctx: int,
    ppl_chunks: int,
) -> Dict[str, Any]:
    stride = ppl_ctx // 2
    max_tok = ppl_ctx * ppl_chunks
    # Exact matched strided protocol over targets [stride .. max_tok-1]:
    # - llama-perplexity --ppl-stride S adjusts effective n_ctx by +S/2, so passing
    #   -c (ppl_ctx - S/2) --ppl-stride S --chunks ((max_tok - ppl_ctx)//S + 1) runs
    #   exact ppl_ctx sliding windows scoring targets [stride .. max_tok-1].
    # - qwen4-metal --ppl scores [1 .. max_tok-1] on max_tok and [1 .. stride-1] on
    #   stride (both exact multiples of ubatch=512 and ubatch=128); subtracting the
    #   cold prefix NLL yields the exact same scored target set [stride .. max_tok-1].
    strided_chunks = (max_tok - ppl_ctx) // stride + 1
    expected_scored = strided_chunks * stride
    out: Dict[str, Any] = {
        "ppl_ctx": ppl_ctx,
        "ppl_stride": stride,
        "ppl_chunks": ppl_chunks,
        "strided_chunks": strided_chunks,
        "max_tokens": max_tok,
        "matched_scored_tokens": expected_scored,
    }
    for kv in ("f16", "nvfp4"):
        _check_studio_ollama_guard(profile)
        cmd_full = [
            q4m_bin,
            "--model", model,
            "--profile", profile,
            "--max-ctx", str(max(4096, ppl_ctx)),
            "--kv-cache", kv,
            "--ppl", ppl_file,
            "--ppl-ctx", str(ppl_ctx),
            "--ppl-stride", str(stride),
            "--ppl-max-tokens", str(max_tok),
        ]
        rf = subprocess.run(cmd_full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1800)
        mf = _RE_Q4M_PPL.search(rf.stderr + "\n" + rf.stdout)
        if rf.returncode != 0 or not mf:
            raise RuntimeError(f"q4m --ppl full ({kv}) failed (rc={rf.returncode}): {rf.stderr[-300:]}")
        full_scored = int(mf.group(2))
        full_nll = float(mf.group(3))
        full_ppl = float(mf.group(4))

        _check_studio_ollama_guard(profile)
        cmd_pfx = [
            q4m_bin,
            "--model", model,
            "--profile", profile,
            "--max-ctx", str(max(4096, ppl_ctx)),
            "--kv-cache", kv,
            "--ppl", ppl_file,
            "--ppl-ctx", str(ppl_ctx),
            "--ppl-stride", str(stride),
            "--ppl-max-tokens", str(stride),
        ]
        rp = subprocess.run(cmd_pfx, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
        mp = _RE_Q4M_PPL.search(rp.stderr + "\n" + rp.stdout)
        if rp.returncode != 0 or not mp:
            raise RuntimeError(f"q4m --ppl prefix ({kv}) failed (rc={rp.returncode}): {rp.stderr[-300:]}")
        pfx_scored = int(mp.group(2))
        pfx_nll = float(mp.group(3))
        pfx_ppl = float(mp.group(4))

        matched_scored = full_scored - pfx_scored
        if matched_scored != expected_scored:
            raise RuntimeError(f"q4m matched_scored={matched_scored} != expected {expected_scored}")
        matched_nll = (full_scored * full_nll - pfx_scored * pfx_nll) / matched_scored
        matched_ppl = math.exp(matched_nll)
        out[f"q4m_{kv}"] = {
            "tokens": int(mf.group(1)),
            "scored_tokens": matched_scored,
            "mean_nll": round(matched_nll, 6),
            "ppl": round(matched_ppl, 4),
            "full_scored_tokens": full_scored,
            "full_mean_nll": full_nll,
            "full_ppl": full_ppl,
            "prefix_scored_tokens": pfx_scored,
            "prefix_mean_nll": pfx_nll,
            "prefix_ppl": pfx_ppl,
        }
        print(
            f"[fidelity/ppl] q4m {kv}: matched_ppl={matched_ppl:.4f} (scored={matched_scored}) "
            f"[full={full_ppl:.4f}/{full_scored}, prefix={pfx_ppl:.4f}/{pfx_scored}]",
            flush=True,
        )

    # 1. Exact matched strided llama-perplexity over targets [stride .. max_tok-1]
    _check_studio_ollama_guard(profile)
    llama_c_arg = ppl_ctx - (stride // 2)
    lcmd_strided = [
        llama_ppl_bin,
        "-m", model,
        "-ngl", "99",
        "-fa", "auto",
        "-ctk", "f16",
        "-ctv", "f16",
        "-c", str(llama_c_arg),
        "--ppl-stride", str(stride),
        "--chunks", str(strided_chunks),
        "-f", ppl_file,
    ]
    lsr = subprocess.run(lcmd_strided, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1800)
    combined_s = lsr.stderr + "\n" + lsr.stdout
    matches_s = _RE_LLAMA_STRIDED.findall(combined_s)
    if lsr.returncode != 0 or not matches_s or int(matches_s[-1][0]) != strided_chunks:
        raise RuntimeError(f"llama-perplexity strided failed (rc={lsr.returncode}): {combined_s[-400:]}")
    lppl = float(matches_s[-1][1])
    out["llama_f16"] = {
        "ppl": lppl,
        "scored_tokens": expected_scored,
        "n_ctx": ppl_ctx,
        "ppl_stride": stride,
        "chunks": strided_chunks,
    }

    # 2. Auxiliary classic non-overlapping llama-perplexity (-c ppl_ctx --chunks ppl_chunks,
    #    scoring only the second half of each chunk: ppl_chunks * (ppl_ctx/2 - 1) tokens) with SE.
    _check_studio_ollama_guard(profile)
    lcmd_classic = [
        llama_ppl_bin,
        "-m", model,
        "-ngl", "99",
        "-fa", "auto",
        "-ctk", "f16",
        "-ctv", "f16",
        "-c", str(ppl_ctx),
        "--chunks", str(ppl_chunks),
        "-f", ppl_file,
    ]
    lcr = subprocess.run(lcmd_classic, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1800)
    lm = _RE_LLAMA_PPL.search(lcr.stderr + "\n" + lcr.stdout)
    if lcr.returncode != 0 or not lm:
        raise RuntimeError(f"llama-perplexity classic failed (rc={lcr.returncode}): {(lcr.stderr + lcr.stdout)[-400:]}")
    out["llama_f16_classic"] = {
        "ppl": float(lm.group(1)),
        "stderr": float(lm.group(2)),
        "scored_tokens": ppl_chunks * (ppl_ctx // 2 - 1),
        "chunks": ppl_chunks,
    }

    out["delta_f16_vs_llama_pct"] = round(100.0 * (out["q4m_f16"]["ppl"] - lppl) / lppl, 4)
    out["delta_nvfp4_vs_llama_pct"] = round(100.0 * (out["q4m_nvfp4"]["ppl"] - lppl) / lppl, 4)
    print(
        f"[fidelity/ppl] llama strided ({expected_scored} tok): ppl={lppl:.4f} | "
        f"q4m_f16 delta={out['delta_f16_vs_llama_pct']:+.4f}% "
        f"q4m_nvfp4 delta={out['delta_nvfp4_vs_llama_pct']:+.4f}% | "
        f"classic ({out['llama_f16_classic']['scored_tokens']} tok): "
        f"{out['llama_f16_classic']['ppl']:.4f} +/- {out['llama_f16_classic']['stderr']:.4f}",
        flush=True,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent full-model fidelity check vs llama.cpp")
    ap.add_argument("--q4m-bin", default="./build/qwen4-metal")
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--llama-perplexity", default="")
    ap.add_argument("--llama-git-sha", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True, choices=["studio", "macbook", "m1-32gb"])
    ap.add_argument("--host-label", default="")
    ap.add_argument("--ppl-file", default="")
    ap.add_argument("--ppl-ctx", type=int, default=2048)
    ap.add_argument("--ppl-chunks", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--greedy-tokens", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    host = get_host_info(args.host_label, binary=args.q4m_bin, runner_path=Path(__file__))
    host["llama_git_sha"] = args.llama_git_sha
    host["model"] = os.path.basename(args.model)

    # Phase 1: Collect llama.cpp distributions + greedy continuations, then stop llama-server
    # so both 20+ GiB runtimes are never resident in unified memory simultaneously (essential
    # for 32 GiB M1 Max and Studio's 16 GiB Ollama floor).
    _check_studio_ollama_guard(args.profile)
    llama_cache: Dict[str, Tuple[List[Dict[str, Any]], str]] = {}
    srv, port, srv_err = _start_llama_server(args.llama_server, args.model, max_ctx=4096)
    try:
        for pname, ptxt in FIDELITY_PROMPTS:
            print(f"[fidelity/llama] prompt={pname}...", flush=True)
            l_top = _llama_next_probs(port, ptxt, top_k=args.top_k)
            l_gen = _llama_greedy(port, ptxt, max_tokens=args.greedy_tokens)
            llama_cache[pname] = (l_top, l_gen)
    finally:
        _stop_proc(srv, srv_err)
    time.sleep(1.0)

    # Phase 2: Collect qwen4-metal distributions + greedy continuations and compare
    prompt_rows: List[Dict[str, Any]] = []
    for pname, ptxt in FIDELITY_PROMPTS:
        print(f"[fidelity/q4m] prompt={pname}...", flush=True)
        l_top, l_gen = llama_cache[pname]
        rec: Dict[str, Any] = {"prompt": pname, "llama_greedy_chars": len(l_gen)}
        for kv in ("f16", "nvfp4"):
            _check_studio_ollama_guard(args.profile)
            q_dump = _q4m_next_logits(args.q4m_bin, args.model, args.profile, kv, ptxt, top_k=args.top_k)
            q_gen = _q4m_greedy(args.q4m_bin, args.model, args.profile, kv, ptxt, max_tokens=args.greedy_tokens)
            cmp = _compare_distributions(q_dump["top_k"], l_top, q_dump.get("logsumexp"), expected_top_k=args.top_k)
            pfx = _common_prefix_chars(q_gen, l_gen)
            cmp["q4m_n_prompt"] = int(q_dump["n_prompt"])
            cmp["q4m_greedy_chars"] = len(q_gen)
            cmp["greedy_exact_match"] = q_gen == l_gen
            cmp["greedy_common_prefix_chars"] = pfx
            cmp["greedy_common_prefix_ratio"] = round(pfx / max(1, min(len(q_gen), len(l_gen))), 4)
            rec[kv] = cmp
            print(
                f"           {kv:5s}: top1={cmp['top1_match']} top5={cmp['top5_overlap']}/5 "
                f"cos={cmp['prob_cosine']:.6f} kl={cmp['kl_llama_to_q4m']:.6f} "
                f"max_dp={cmp['max_prob_abs_diff']:.5f} greedy_exact={cmp['greedy_exact_match']} "
                f"(pfx={cmp['greedy_common_prefix_chars']}ch)",
                flush=True,
            )
        prompt_rows.append(rec)

    ppl_res: Optional[Dict[str, Any]] = None
    if args.ppl_file and args.llama_perplexity and os.path.exists(args.ppl_file):
        ppl_res = _run_ppl_pair(
            args.q4m_bin, args.llama_perplexity, args.model, args.profile,
            args.ppl_file, args.ppl_ctx, args.ppl_chunks,
        )

    summary: Dict[str, Any] = {}
    for kv in ("f16", "nvfp4"):
        vals = [r[kv] for r in prompt_rows]
        summary[kv] = {
            "prompts": len(vals),
            "top1_matches": sum(1 for v in vals if v["top1_match"]),
            "mean_top5_overlap": round(sum(v["top5_overlap"] for v in vals) / len(vals), 3),
            "min_prob_cosine": round(min(v["prob_cosine"] for v in vals), 6),
            "mean_prob_cosine": round(sum(v["prob_cosine"] for v in vals) / len(vals), 6),
            "max_kl_llama_to_q4m": round(max(v["kl_llama_to_q4m"] for v in vals), 6),
            "mean_kl_llama_to_q4m": round(sum(v["kl_llama_to_q4m"] for v in vals) / len(vals), 6),
            "greedy_exact_matches": sum(1 for v in vals if v["greedy_exact_match"]),
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "host": host,
        "summary": summary,
        "prompts": prompt_rows,
        "perplexity": ppl_res,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
