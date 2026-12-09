#!/usr/bin/env python3
"""Generate publication-grade vector PDF (and PNG preview) figures for the
qwen4-metal arXiv paper directly from benchmarks/results/*.json artifacts.

Run via:
  uv run --no-project --with matplotlib --with numpy python3 paper/generate_figures.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography and muted colorblind-safe palette (Okabe-Ito inspired)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1f5a96"
C_ORANGE = "#d95f02"
C_TEAL = "#1b9e77"
C_PURPLE = "#7570b3"
C_RED = "#c0392b"
C_GRAY = "#5a626a"
C_LIGHT = "#f4f6f8"


def load_json(name: str) -> Dict[str, Any]:
    p = RES_DIR / name
    return json.loads(p.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')} + .png")


# ---------------------------------------------------------------------------
# Figure 1: Co-Designed System Architecture Diagram
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#ffffff", ec=C_BLUE, lw=1.25, title_c=C_BLUE):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.5,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 4.7, body, ha="center", va="top",
                fontsize=6.4, color="#222222", linespacing=1.32)

    def arrow(x1, y1, x2, y2, label="", color="#333333", lx=0.0, ly=0.0):
        arr = patches.FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5.0,head_width=2.8",
            color=color, linewidth=1.15,
        )
        ax.add_patch(arr)
        if label:
            mx = (x1 + x2) / 2 + lx
            my = (y1 + y2) / 2 + ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=5.6, fontweight="bold",
                    color=color, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))

    # Left Column (x=1..27)
    box(1.0, 32.0, 26.0, 22.0,
        "NVMe Storage Tier",
        "20.48B Engram Table (blk.1)\n"
        "F_NOCACHE + pread() (zero mmap)\n"
        "0 MiB RAM default (opt-in LRU)\n"
        "8-thread parallel prefill gather\n"
        "Split-precision --ple-gguf Q8_0\n"
        "Async Layer-0 GPU overlap",
        fc="#eef5fc", ec=C_BLUE, title_c=C_BLUE)

    box(1.0, 2.0, 26.0, 22.5,
        "Hardware Guardrails",
        "Calibrated per-host profiles:\n"
        "- studio: 16 GiB free RAM floor\n"
        "  (isolates resident Ollama)\n"
        "- macbook: 32K ctx default\n"
        "- m1-32gb: 19.5 GiB GPU cap\n"
        "Fail-closed RAM / Safe Metal math",
        fc="#fdf2f2", ec=C_RED, title_c=C_RED)

    # Center Column (x=34..78)
    box(34.0, 29.0, 44.0, 25.0,
        "qwen4-metal Unified GPU Engine (C++20 / MSL)",
        "40-Layer qwen4exp Core (~18.2-20.7 GiB, zero deps)\n"
        "- 30x Gated DeltaNet: O(1) [32x128x128] FP32 state\n"
        "- 10x QSA Sparse Attn: 4-slot O(1) indexer ring (20 KiB)\n"
        "  + FP4 (E2M1/FP16-scale, 6.0-6.73x) / FP16 (2.0-2.24x) KV\n"
        "- 4-stream Hyper-Connections + 256-expert Top-8 MoE\n"
        "- Roofline: Narrow-K, Split-8, simdgroup_float8x8 MMA,\n"
        "  SmallMmGuard (2<=T<=17 Split-K) + scratch arena",
        fc="#f7fbf9", ec=C_TEAL, title_c=C_TEAL)

    box(34.0, 2.0, 44.0, 20.0,
        "Hybrid Speculative Decoding & Rollback",
        "Zero-RAM N-Gram Suffix Index (0.03-0.14 us @ 16K, 2.3 MiB)\n"
        "+ Optional blk.40 MTP Head (QSA+MoE, shared head)\n"
        "Single-pass forward_verify() + VerifyStepCache (per-step\n"
        "GDN/PLE register snaps + QSA idx_chunk) -> O(1) rollback\n"
        "Greedy argmax / Leviathan MC TV < 0.015 (obs. 0.0071)",
        fc="#fff8f0", ec=C_ORANGE, title_c=C_ORANGE)

    # Right Column (x=85..111)
    box(85.0, 29.0, 26.0, 25.0,
        "127.0.0.1 OpenAI Server",
        "Zero logging / loopback only\n"
        "POST /v1/chat/completions\n"
        "Qwen4 XML tool_calls parser\n"
        "Exact Prefix Snapshot Reuse\n"
        "+ Pre-Assistant turn_snap\n"
        "(host-RAM checkpoint,\n"
        " up to 97.7% intra-task)",
        fc="#f5f3fa", ec=C_PURPLE, title_c=C_PURPLE)

    box(85.0, 2.0, 26.0, 20.0,
        "q4m-agent Harness",
        "Stdlib Python 3.9+ CLI\n"
        "Phase 1: Plan (think=on)\n"
        "Phase 2..N: 1-task loop\n"
        "  (think=off + sandbox)\n"
        "Independent verify_cmd\n"
        "Auto-compact @ 75% ctx",
        fc="#f9f9fb", ec=C_GRAY, title_c="#333333")

    # Arrows cleanly inside the 7-unit gutters
    arrow(27.5, 43.0, 33.5, 43.0, "pread\nblk.1", C_BLUE, ly=3.6)
    arrow(14.0, 25.0, 14.0, 31.5, "", C_RED)
    arrow(27.5, 13.0, 33.5, 13.0, "caps", C_RED, ly=2.2)
    arrow(48.0, 22.5, 48.0, 28.5, "verify (K+1)", C_ORANGE, lx=-7.0)
    arrow(64.0, 28.5, 64.0, 22.5, "snaps & logits", C_TEAL, lx=7.6)
    arrow(78.5, 41.5, 84.5, 41.5, "state &\nturn_snap", C_PURPLE, ly=4.5)
    arrow(98.0, 22.5, 98.0, 28.5, "JSON\ntools", C_GRAY, lx=4.8)

    save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: GPU Resident Memory Scaling (4K -> 128K, F32 vs F16 vs NVFP4)
# ---------------------------------------------------------------------------
def make_fig2_kv_memory() -> None:
    st = load_json("studio_m3ultra.json")["rows"]
    m1 = load_json("macbook_m1max.json")["rows"]

    def extract_kv(rows: List[Dict[str, Any]], kv: str):
        xs, ys, fail_xs = [], [], []
        for r in rows:
            if r.get("experiment") == "kvram" and r.get("kv_mode") == kv:
                ctx_k = r["requested_max_ctx"] / 1024.0
                if r.get("rc") == 0:
                    xs.append(ctx_k)
                    ys.append(r.get("gpu_mb", r.get("load_gpu_mb")) / 1024.0)
                else:
                    fail_xs.append(ctx_k)
        return xs, ys, fail_xs

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=False)
    styles = [
        ("f32", "FP32 KV + Ring", C_RED, "o", "-"),
        ("f16", "FP16 KV + Ring", C_ORANGE, "s", "--"),
        ("nvfp4", "NVFP4 (E2M1) KV + Ring", C_TEAL, "^", "-"),
    ]

    for kv, lbl, col, mk, ls in styles:
        xs, ys, _ = extract_kv(st, kv)
        ax1.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5)
        if xs:
            ax1.annotate(f"{ys[-1]:.2f} GiB", (xs[-1], ys[-1]), textcoords="offset points",
                         xytext=(-32, 6 if kv != "f16" else -15), fontsize=7.0, color=col, fontweight="bold")
    ax1.set_title("(a) M3 Ultra / M4 Pro (i1-Q4_K_M)")
    ax1.set_xlabel("Configured Context Length (K tokens)")
    ax1.set_ylabel("GPU Resident Memory (GiB)")
    ax1.set_xticks([4, 16, 32, 64, 128])
    ax1.set_xticklabels(["4K", "16K", "32K", "64K", "128K"])
    ax1.set_ylim(20.0, 26.8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    for kv, lbl, col, mk, ls in styles:
        xs, ys, fxs = extract_kv(m1, kv)
        if xs:
            ax2.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5)
        if fxs:
            # Show fail-closed cap refusal markers at the 19.5 GiB ceiling
            ax2.scatter(fxs, [19.52] * len(fxs), marker="x", s=45, color=col, linewidths=1.5, zorder=5)
            if kv == "f32":
                ax2.annotate("F32 fails closed\n>= 32K (>19.5 GiB)", (32, 19.52),
                             textcoords="offset points", xytext=(8, 7), fontsize=6.8, color=C_RED,
                             arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
        if kv == "nvfp4" and xs:
            ax2.annotate(f"NVFP4 @ 128K:\n{ys[-1]:.2f} GiB (fits!)", (xs[-1], ys[-1]),
                         textcoords="offset points", xytext=(-76, -28), fontsize=7.0, color=C_TEAL, fontweight="bold",
                         arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax2.axhline(19.5, color=C_GRAY, linestyle=":", linewidth=1.3, label="m1-32gb Cap (19.5 GiB)")
    ax2.set_title("(b) M1 Max 32 GiB (i1-IQ4_XS)")
    ax2.set_xlabel("Configured Context Length (K tokens)")
    ax2.set_ylabel("GPU Resident Memory (GiB)")
    ax2.set_xticks([4, 16, 32, 64, 128])
    ax2.set_xticklabels(["4K", "16K", "32K", "64K", "128K"])
    ax2.set_ylim(18.0, 20.95)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6)

    fig.tight_layout()
    save_fig(fig, "fig2_kv_memory_scaling")


# ---------------------------------------------------------------------------
# Figure 3: 3-Mac Prefill & Decode Throughput Scaling Across Context Depth
# ---------------------------------------------------------------------------
def make_fig3_ctx_scaling() -> None:
    hosts = [
        ("M3 Ultra 96GiB (Q4_K_M)", "studio_m3ultra.json", C_BLUE, "o"),
        ("M4 Pro 48GiB (Q4_K_M)", "macbook_m4pro.json", C_ORANGE, "s"),
        ("M1 Max 32GiB (IQ4_XS)", "macbook_m1max.json", C_TEAL, "^"),
    ]
    bucket_order = ["short", "1k", "4k", "16k", "30k"]
    bucket_labels = ["41", "952", "3.9K", "15.9K", "28.7K"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.85))

    for label, fname, col, mk in hosts:
        rows = [r for r in load_json(fname)["rows"]
                if r.get("experiment") == "ctx" and r.get("kv_mode") == "nvfp4" and r.get("rc") == 0]
        by_b = {r["bucket"]: r for r in rows}
        xs = [i for i, b in enumerate(bucket_order) if b in by_b]
        dec = [by_b[bucket_order[i]]["decode_tps"] for i in xs]
        pre = [by_b[bucket_order[i]]["prefill_tps"] for i in xs]
        ax1.plot(xs, dec, label=label, color=col, marker=mk, linewidth=1.7, markersize=5.5)
        ax2.plot(xs, pre, label=label, color=col, marker=mk, linewidth=1.7, markersize=5.5)
        is_m1 = "M1 Max" in label
        for i, y in zip(xs, dec):
            if i in (0, xs[-1]):
                dy = -12 if is_m1 else 6
                ax1.annotate(f"{y:.1f}", (i, y), textcoords="offset points",
                             xytext=(0, dy), ha="center", fontsize=6.8, color=col, fontweight="bold")
        for i, y in zip(xs, pre):
            if i in (1, xs[-1]):
                dy = -12 if is_m1 else 6
                ax2.annotate(f"{y:.0f}", (i, y), textcoords="offset points",
                             xytext=(0, dy), ha="center", fontsize=6.8, color=col, fontweight="bold")

    ax1.set_title("(a) Decode Throughput (NVFP4 KV)")
    ax1.set_xlabel("Prompt Context Depth (tokens)")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_xticks(range(len(bucket_order)))
    ax1.set_xticklabels(bucket_labels)
    ax1.set_ylim(0, 62)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.8)

    ax2.set_title("(b) Prefill Throughput (MMA + 8-Thd Engram)")
    ax2.set_xlabel("Prompt Context Depth (tokens)")
    ax2.set_ylabel("Prefill Throughput (tok/s)")
    ax2.set_xticks(range(len(bucket_order)))
    ax2.set_xticklabels(bucket_labels)
    ax2.set_ylim(0, 415)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_ctx_scaling_3macs")


# ---------------------------------------------------------------------------
# Figure 4: Speculative Decoding Speedup & Acceptance Rates
# ---------------------------------------------------------------------------
def make_fig4_speculative() -> None:
    st_rows = [r for r in load_json("studio_m3ultra.json")["rows"] if r.get("experiment") == "spec" and r.get("rc") == 0]
    m4_rows = [r for r in load_json("macbook_m4pro.json")["rows"] if r.get("experiment") == "spec" and r.get("rc") == 0]
    m1_rows = [r for r in load_json("macbook_m1max.json")["rows"] if r.get("experiment") == "spec" and r.get("rc") == 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.05))

    # Panel (a): M3 Ultra MTP-Q4_K_M across modes (Code Refactor vs Tech Prose)
    modes = ["baseline", "ngram_6", "mtp_1", "mtp_2", "mtp_3", "hybrid_ng6_mtp2"]
    mlbls = ["Base", "N-gr 6", "MTP 1", "MTP 2", "MTP 3", "Hybrid\n(6+2)"]
    mtp_code = {r["mode"]: r for r in st_rows if r.get("model_tag") == "mtp" and r.get("workload") == "code_refactor"}
    mtp_prose = {r["mode"]: r for r in st_rows if r.get("model_tag") == "mtp" and r.get("workload") == "tech_prose"}

    x = np.arange(len(modes))
    w = 0.37
    y_code = [mtp_code[m]["decode_tps"] if m in mtp_code else 0 for m in modes]
    y_prose = [mtp_prose[m]["decode_tps"] if m in mtp_prose else 0 for m in modes]

    b1 = ax1.bar(x - w / 2, y_code, width=w, label="Code Refactor", color=C_BLUE, edgecolor="white")
    b2 = ax1.bar(x + w / 2, y_prose, width=w, label="Technical Prose", color=C_ORANGE, edgecolor="white")
    for rect, m in zip(b1, modes):
        h = rect.get_height()
        if h > 0:
            acc = mtp_code[m].get("spec_accept_rate", 0)
            txt = f"{h:.0f}" + (f"\n({acc:.0f}%)" if m != "baseline" else "")
            ax1.text(rect.get_x() + rect.get_width() / 2 - 0.03, h + 1.8, txt, ha="center", va="bottom", fontsize=5.8, color=C_BLUE, fontweight="bold")
    for rect, m in zip(b2, modes):
        h = rect.get_height()
        if h > 0:
            acc = mtp_prose[m].get("spec_accept_rate", 0)
            txt = f"{h:.0f}" + (f"\n({acc:.0f}%)" if m != "baseline" else "")
            ax1.text(rect.get_x() + rect.get_width() / 2 + 0.05, h + 1.8, txt, ha="center", va="bottom", fontsize=5.6, color=C_ORANGE)

    ax1.set_title("(a) M3 Ultra MTP-Q4_K_M (0-Diff Observed)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, max(max(y_code), max(y_prose)) * 1.26)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel (b): 3-Mac Zero-RAM N-gram Speedup on Code Refactoring (primary unmodified GGUFs)
    macs = [
        ("M3 Ultra\n(i1-Q4_K_M)", st_rows),
        ("M4 Pro\n(i1-Q4_K_M)", m4_rows),
        ("M1 Max\n(i1-IQ4_XS)", m1_rows),
    ]
    nmodes = [("baseline", "Base", C_GRAY), ("ngram_4", "N-gram 4", C_TEAL), ("ngram_6", "N-gram 6", C_BLUE), ("ngram_8", "N-gram 8", C_PURPLE)]
    xm = np.arange(len(macs)) * 1.28
    wb = 0.25
    for idx, (mkey, mlbl, col) in enumerate(nmodes):
        vals = []
        speedups = []
        for _, rlist in macs:
            base_hit = [r for r in rlist if r.get("model_tag") == "primary" and r.get("workload") == "code_refactor" and r.get("mode") == "baseline"]
            hit = [r for r in rlist if r.get("model_tag") == "primary" and r.get("workload") == "code_refactor" and r.get("mode") == mkey]
            val = hit[0]["decode_tps"] if hit else 0
            bval = base_hit[0]["decode_tps"] if base_hit else 0
            vals.append(val)
            speedups.append((val / bval) if (val and bval) else 1.0)
        bars = ax2.bar(xm + (idx - 1.5) * wb, vals, width=wb, label=mlbl, color=col, edgecolor="white")
        for rect, v, sp in zip(bars, vals, speedups):
            if v > 0:
                lbl_t = f"{v:.0f}" if mkey == "baseline" else f"{v:.0f}\n{sp:.2f}x"
                dy = 6.5 if mkey == "ngram_6" else 1.2
                ax2.text(rect.get_x() + rect.get_width() / 2, v + dy, lbl_t, ha="center", va="bottom", fontsize=5.3, color=col, fontweight="bold" if mkey in ("ngram_6", "ngram_8") else "normal")

    ax2.set_title("(b) 3-Mac Zero-RAM N-Gram (Code Refactor)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in macs])
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, 124)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_speculative_speedup")


# ---------------------------------------------------------------------------
# Figure 5: Co-Designed q4m-agent + turn_snap Live M4 Pro Dogfood
# ---------------------------------------------------------------------------
def make_fig5_agent() -> None:
    before = load_json("m2_agent_dogfood_m4pro_before_turnsnap.json")
    after = load_json("m2_agent_dogfood_m4pro_after_turnsnap.json")
    log_txt = (RES_DIR / "m2_agent_dogfood_m4pro_after_srv.log").read_text(encoding="utf-8")

    # Parse 17 per-turn cache ratios from server log
    re_turn = re.compile(r"completions:\s+prefill\s+(\d+)\s+tok.*\|\s+cached\s+(\d+)\s+\|\s+decode\s+(\d+)\s+tok")
    turns_prefill, turns_cached, turns_ratio = [], [], []
    for line in log_txt.splitlines():
        m = re_turn.search(line)
        if m:
            pf, ca = int(m.group(1)), int(m.group(2))
            turns_prefill.append(pf)
            turns_cached.append(ca)
            turns_ratio.append(100.0 * ca / (pf + ca) if (pf + ca) > 0 else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    t_idx = np.arange(1, len(turns_ratio) + 1)
    ax1.bar(t_idx, turns_ratio, color=C_TEAL, edgecolor="white", width=0.72, label="Cached Prefix (%)")
    ax1.plot(t_idx, turns_ratio, color=C_BLUE, marker="o", markersize=3.8, linewidth=1.2)
    # Mark task reset boundaries: Turn 1 = Plan, Turns 2-8 = T1, Turns 9-12 = T2, Turns 13-17 = T3
    for bx in [1.5, 8.5, 12.5]:
        ax1.axvline(bx, color=C_GRAY, linestyle=":", linewidth=0.9)
    for cx, tlbl in [(1.0, "Plan"), (5.0, "Task 1"), (10.5, "Task 2"), (15.0, "Task 3")]:
        ax1.text(cx, 105.5, tlbl, fontsize=6.7, fontweight="bold", color="#333333", ha="center", va="top")
    ax1.set_title("(a) Per-Turn Prefix Cache Hit w/ turn_snap")
    ax1.set_xlabel("Agent LLM Turn Index (17 Turns, 3 Tasks)")
    ax1.set_ylabel("Prompt Tokens Cached (%)")
    ax1.set_ylim(0, 112)
    ax1.set_xticks(t_idx)

    # Panel (b): Wall Time & Freshly Prefilled Compute comparison
    labels = ["Pre-turn_snap\n(1/3 tasks)", "turn_snap\n(3/3, 8/8 pass)"]
    times = [before["elapsed_s"], after["elapsed_s"]]
    fresh_k = [
        (before["total_prompt_tokens"] - before["total_cached_tokens"]) / 1000.0,
        (after["total_prompt_tokens"] - after["total_cached_tokens"]) / 1000.0,
    ]

    xb = np.arange(len(labels))
    wb = 0.34
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b_time = ax2.bar(xb - wb / 2, times, width=wb, color=C_BLUE, label="Wall Time (s)")
    b_tok = ax2_r.bar(xb + wb / 2, fresh_k, width=wb, color=C_ORANGE, label="Fresh Prefill (K tok)")
    for rect, v in zip(b_time, times):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 25, f"{v:.0f}s", ha="center", va="bottom",
                 fontsize=7.0, color=C_BLUE, fontweight="bold")
    for rect, v in zip(b_tok, fresh_k):
        ax2_r.text(rect.get_x() + rect.get_width() / 2, v + 2.2, f"{v:.1f}K", ha="center", va="bottom",
                   fontsize=7.0, color=C_ORANGE, fontweight="bold")

    ax2.set_title("(b) End-to-End M4 Pro Agent Dogfood")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Wall-Clock Time (s)", color=C_BLUE)
    ax2_r.set_ylabel("Freshly Prefilled Tokens (K)", color=C_ORANGE)
    ax2.set_ylim(0, max(times) * 1.18)
    ax2_r.set_ylim(0, max(fresh_k) * 1.18)
    ax2_r.grid(False)

    # Combined legend
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout()
    save_fig(fig, "fig5_agent_turnsnap")


def main() -> None:
    make_fig1_architecture()
    make_fig2_kv_memory()
    make_fig3_ctx_scaling()
    make_fig4_speculative()
    make_fig5_agent()


if __name__ == "__main__":
    main()
