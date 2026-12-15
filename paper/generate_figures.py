#!/usr/bin/env python3
"""Fail-closed vector PDF (+ PNG) figure generator for the qwen4-metal paper.

Reads verified telemetry strictly from benchmarks/results/*.json (and archived
benchmarks/results/archive_c16aab2/*.json for before/after markers). Never falls
back to silent zero/1.0x defaults: any missing row raises SystemExit.

Run via:
  uv run --no-project --with matplotlib --with numpy python3 paper/generate_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
ARCH_DIR = RES_DIR / "archive_c16aab2"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Academic serif typography and colorblind-safe Okabe-Ito-inspired palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "font.size": 8.5,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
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


def load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"FAIL-CLOSED: missing JSON artifact {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def find_one(rows: List[Dict[str, Any]], label: str, **cond: Any) -> Dict[str, Any]:
    hits = [r for r in rows if all(r.get(k) == v for k, v in cond.items())]
    if len(hits) != 1:
        raise SystemExit(f"FAIL-CLOSED: {label}: expected 1 row for {cond}, found {len(hits)}")
    return hits[0]


WRITE_PNG = False


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    if WRITE_PNG:
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
        print(f"Saved {FIG_DIR / (stem + '.pdf')} + .png")
    else:
        print(f"Saved {FIG_DIR / (stem + '.pdf')}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: System Architecture (Slices 12A-13C)
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 4.65))
    ax.set_xlim(0, 114)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#ffffff", ec=C_BLUE, lw=1.25, title_c=C_BLUE):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.5,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top",
                fontsize=7.5, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 4.5, body, ha="center", va="top",
                fontsize=6.25, color="#222222", linespacing=1.30)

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
            ax.text(mx, my, label, ha="center", va="center", fontsize=5.5, fontweight="bold",
                    color=color, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    # Left column
    box(1.0, 33.0, 26.5, 23.0,
        "NVMe Storage Tier",
        "20.48B Engram Table (blk.1)\n"
        "F_NOCACHE + pread() (zero mmap)\n"
        "0 MiB persistent RAM default\n"
        "Persistent lazy 8-thread pool\n"
        "Shared-staging async gather\n"
        "Split-precision --ple-gguf Q8_0\n"
        "Opt-in bounded LRU cache",
        fc="#eef5fc", ec=C_BLUE, title_c=C_BLUE)

    box(1.0, 2.0, 26.5, 23.5,
        "Fail-Closed Guardrails",
        "Non-overlapping XNU RAM probe\n"
        "Pre-load working-set admission\n"
        "- studio: 16 GiB floor (locked)\n"
        "- macbook: 38 GiB cap, 32K ctx\n"
        "- m1-32gb: 19.5 GiB GPU cap\n"
        "Streaming FP64 PPL (bounded)\n"
        "Safe IEEE Metal math mode",
        fc="#fdf2f2", ec=C_RED, title_c=C_RED)

    # Center column
    box(34.5, 30.0, 45.0, 26.0,
        "qwen4-metal Unified GPU Engine (C++20 / MSL)",
        "40-Layer qwen4exp Core (~18.2-20.7 GiB, zero ext deps)\n"
        "- 30x Gated DeltaNet: O(1) 60 MiB state + dk128 & fused norm\n"
        "- 10x QSA Sparse Attn: 20 KiB 4-slot ring + radix top-2048\n"
        "  + NVFP4-style (E2M1/FP16-scale, 6.0-6.73x) / FP16 KV\n"
        "- Grouped MoE prefill (T>=64), T=1 fused SwiGLU & IQ4_XS\n"
        "  TG-LUT, Narrow-K/Split-8/MMA, AdvanceState & shared QSA",
        fc="#f7fbf9", ec=C_TEAL, title_c=C_TEAL)

    box(34.5, 2.0, 45.0, 20.5,
        "Hybrid Speculative Decoding & Rollback",
        "N-Gram Suffix Index (2.3 MiB host, 0 extra draft weights)\n"
        "+ Adaptive AIMD/cost guard + Optional blk.40 MTP head\n"
        "VerifyStepCache (63.09 MiB x K recurrent snaps + idx chunk)\n"
        "-> O(1)-in-context rollback without replay passes\n"
        "100% SHA-256 greedy parity on all 51 code-refactor trials",
        fc="#fff8f0", ec=C_ORANGE, title_c=C_ORANGE)

    # Right column
    box(86.5, 30.0, 26.5, 26.0,
        "127.0.0.1 OpenAI Server",
        "Loopback only, zero disk logs\n"
        "--auth-token-fd & --ready-fd\n"
        "POST /api/tokenize (stateless)\n"
        "Prefix & Pre-Assistant turn_snap\n"
        "(up to 4.43x speedup, MTP KV\n"
        " preserved across restores)\n"
        "Strict terminal tool gating",
        fc="#f5f3fa", ec=C_PURPLE, title_c=C_PURPLE)

    box(86.5, 2.0, 26.5, 20.5,
        "Broker, Agent & SwiftUI App",
        "dir_fd + O_NOFOLLOW broker\n"
        "Seatbelt sandbox & typed checks\n"
        "Predictive /api/tokenize compact\n"
        "--events-jsonl & --control-fd\n"
        "Qwen4 Metal.app (Swift 5 CLT)\n"
        "+ 10-stage Frontier Decompiler",
        fc="#f9f9fb", ec=C_GRAY, title_c="#333333")

    arrow(28.0, 44.5, 34.0, 44.5, "pread\nblk.1", C_BLUE, ly=3.8)
    arrow(14.2, 26.0, 14.2, 32.5, "", C_RED)
    arrow(28.0, 13.5, 34.0, 13.5, "caps", C_RED, ly=2.2)
    arrow(49.0, 23.0, 49.0, 29.5, "verify (K+1)", C_ORANGE, lx=-7.2)
    arrow(65.0, 29.5, 65.0, 23.0, "snaps & logits", C_TEAL, lx=7.8)
    arrow(80.0, 42.5, 86.0, 42.5, "state &\nturn_snap", C_PURPLE, ly=4.5)
    arrow(99.8, 23.0, 99.8, 29.5, "auth &\nJSONL", C_GRAY, lx=5.0)

    save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: GPU Resident Memory Scaling (Verified on M3 Ultra, M4 Pro, M1 Max)
# ---------------------------------------------------------------------------
def make_fig2_kv_memory() -> None:
    st = load_json(RES_DIR / "studio_m3ultra.json")["rows"]
    m4 = load_json(RES_DIR / "macbook_m4pro.json")["rows"]
    m1 = load_json(RES_DIR / "macbook_m1max.json")["rows"]

    ctxs = [4096, 16384, 32768, 65536, 131072]

    def extract_kv(rows: List[Dict[str, Any]], label: str, kv: str):
        xs, ys, ref_xs = [], [], []
        for c in ctxs:
            r = find_one(rows, label, experiment="kvram", kv_mode=kv, requested_max_ctx=c)
            ck = c / 1024.0
            if r["status"] == "ok":
                xs.append(ck)
                ys.append(float(r["gpu_mb"]) / 1024.0)
            elif r["status"] == "guardrail_refused":
                ref_xs.append(ck)
            else:
                raise SystemExit(f"FAIL-CLOSED: unexpected kvram status on {label}: {r}")
        return xs, ys, ref_xs

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.9))
    styles = [
        ("f32", "FP32 KV + Ring", C_RED, "o", "-"),
        ("f16", "FP16 KV + Ring", C_ORANGE, "s", "--"),
        ("nvfp4", "NVFP4-style KV + Ring", C_TEAL, "^", "-"),
    ]

    for kv, lbl, col, mk, ls in styles:
        xs_st, ys_st, _ = extract_kv(st, "studio", kv)
        xs_m4, ys_m4, _ = extract_kv(m4, "m4pro", kv)
        if xs_st != xs_m4 or ys_st != ys_m4:
            raise SystemExit(f"FAIL-CLOSED: Studio vs M4 Pro kvram diverged on {kv}")
        ax1.plot(xs_st, ys_st, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5)
        ax1.annotate(
            f"{ys_st[-1]:.2f} GiB",
            (xs_st[-1], ys_st[-1]),
            textcoords="offset points",
            xytext=(-30, 6 if kv != "f16" else -15),
            fontsize=6.9,
            color=col,
            fontweight="bold",
        )

    # Plot BOTH Studio and M4 Pro populated 128K peak footprint markers explicitly
    st_lc = find_one(st, "st_lc128", experiment="longctx", kv_mode="nvfp4", bucket="128k", status="ok")
    m4_lc = find_one(m4, "m4_lc128", experiment="longctx", kv_mode="nvfp4", bucket="128k", status="ok")
    ax1.scatter([128], [st_lc["peak_footprint_mb"] / 1024.0], marker="D", s=34, color=C_BLUE, zorder=6,
                label=f"128K Peak: Studio {st_lc['peak_footprint_mb']/1024:.2f} GiB")
    ax1.scatter([128], [m4_lc["peak_footprint_mb"] / 1024.0], marker="v", s=32, color=C_PURPLE, zorder=6,
                label=f"128K Peak: M4 Pro {m4_lc['peak_footprint_mb']/1024:.2f} GiB")

    ax1.set_title("(a) M3 Ultra & M4 Pro (i1-Q4_K_M)")
    ax1.set_xlabel("Configured Context Length (K tokens)")
    ax1.set_ylabel("Memory (GiB)")
    ax1.set_xticks([4, 16, 32, 64, 128])
    ax1.set_xticklabels(["4K", "16K", "32K", "64K", "128K"])
    ax1.set_ylim(20.0, 26.8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.2)

    for kv, lbl, col, mk, ls in styles:
        xs, ys, rxs = extract_kv(m1, "m1max", kv)
        ax2.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5)
        if rxs:
            ax2.scatter(rxs, [19.52] * len(rxs), marker="x", s=44, color=col, linewidths=1.5, zorder=5)
            if kv == "f32":
                ax2.annotate("F32 refused >= 32K\nF16 refused >= 64K", (32, 19.52),
                             textcoords="offset points", xytext=(8, 9), fontsize=6.5, color=C_RED,
                             arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
        if kv == "nvfp4":
            ax2.annotate(f"GPU @ 128K:\n{ys[-1]:.2f} GiB", (xs[-1], ys[-1]),
                         textcoords="offset points", xytext=(-74, -30), fontsize=6.8, color=C_TEAL, fontweight="bold",
                         arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))

    m1_lc = find_one(m1, "m1_lc128", experiment="longctx", kv_mode="nvfp4", bucket="128k", status="ok")
    ax2.scatter([128], [m1_lc["peak_footprint_mb"] / 1024.0], marker="D", s=34, color=C_BLUE, zorder=6,
                label=f"128K Populated Peak ({m1_lc['peak_footprint_mb']/1024:.2f} GiB)")
    ax2.axhline(19.5, color=C_GRAY, linestyle=":", linewidth=1.3, label="m1-32gb GPU Cap (19.5 GiB)")
    ax2.set_title("(b) M1 Max 32 GiB (i1-IQ4_XS)")
    ax2.set_xlabel("Configured Context Length (K tokens)")
    ax2.set_ylabel("Memory (GiB)")
    ax2.set_xticks([4, 16, 32, 64, 128])
    ax2.set_xticklabels(["4K", "16K", "32K", "64K", "128K"])
    ax2.set_ylim(18.0, 20.9)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.1)

    fig.tight_layout()
    save_fig(fig, "fig2_kv_memory_scaling")


# ---------------------------------------------------------------------------
# Figure 3: 3-Mac Context Scaling From 41 Tokens Through 122.9K Populated
# ---------------------------------------------------------------------------
def make_fig3_ctx_scaling() -> None:
    hosts = [
        ("M3 Ultra 96GiB (Q4_K_M)", "studio_m3ultra.json", C_BLUE, "o"),
        ("M4 Pro 48GiB (Q4_K_M)", "macbook_m4pro.json", C_ORANGE, "s"),
        ("M1 Max 32GiB (IQ4_XS)", "macbook_m1max.json", C_TEAL, "^"),
    ]
    # Combine ctx (41..28.7K) and genuinely populated longctx (61.9K..122.9K)
    points: List[Tuple[str, str, str]] = [
        ("ctx", "short", "41"),
        ("ctx", "1k", "952"),
        ("ctx", "4k", "3.9K"),
        ("ctx", "16k", "15.9K"),
        ("ctx", "30k", "28.7K"),
        ("longctx", "64k", "61.9K"),
        ("longctx", "96k", "93.9K"),
        ("longctx", "128k", "122.9K"),
    ]
    xs = np.arange(len(points))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.0))

    for label, fname, col, mk in hosts:
        rows = load_json(RES_DIR / fname)["rows"]
        old_rows = load_json(ARCH_DIR / fname)["rows"]
        dec, pre = [], []
        for exp, bkt, _ in points:
            r = find_one(rows, f"{fname}_{exp}_{bkt}", experiment=exp, kv_mode="nvfp4", bucket=bkt, status="ok")
            dec.append(float(r["decode_tps"]))
            pre.append(float(r["prefill_tps"]))

        ax1.plot(xs, dec, label=label, color=col, marker=mk, linewidth=1.7, markersize=5.0)
        ax2.plot(xs, pre, label=label, color=col, marker=mk, linewidth=1.7, markersize=5.0)

        # Overlay c16aab2 30K baseline hollow marker for direct before/after visibility
        old_30k = find_one(old_rows, f"old_{fname}", experiment="ctx", kv_mode="nvfp4", bucket="30k", rc=0)
        ax1.scatter([4], [old_30k["decode_tps"]], facecolors="white", edgecolors=col, marker=mk, s=42, linewidths=1.3, zorder=5)
        ax2.scatter([4], [old_30k["prefill_tps"]], facecolors="white", edgecolors=col, marker=mk, s=42, linewidths=1.3, zorder=5)

        is_m1 = "M1 Max" in label
        is_m4 = "M4 Pro" in label
        for idx in (0, 4, 7):
            dy = -12 if is_m1 else 6
            ax1.annotate(f"{dec[idx]:.1f}", (idx, dec[idx]), textcoords="offset points",
                         xytext=(0, dy), ha="center", fontsize=6.4, color=col, fontweight="bold")
        for idx in (2, 4, 7):
            if is_m1 and idx == 4:
                continue
            dy = -13 if is_m1 else (-13 if (is_m4 and idx == 4) else 6)
            ax2.annotate(f"{pre[idx]:.0f}", (idx, pre[idx]), textcoords="offset points",
                         xytext=(0, dy), ha="center", fontsize=6.4, color=col, fontweight="bold")

    # Add legend proxy for hollow c16aab2 markers
    ax1.scatter([], [], facecolors="white", edgecolors=C_GRAY, marker="o", s=34, linewidths=1.2, label="Prior c16aab2 @ 28.7K")
    ax2.scatter([], [], facecolors="white", edgecolors=C_GRAY, marker="o", s=34, linewidths=1.2, label="Prior c16aab2 @ 28.7K")

    for ax in (ax1, ax2):
        ax.axvline(4.5, color=C_GRAY, linestyle=":", linewidth=0.95)
        ax.set_xticks(xs)
        ax.set_xticklabels([p[2] for p in points], rotation=20, ha="right")
        ax.set_xlabel("Populated Prompt Length (tokens)")

    ax1.set_title("(a) Sustained Decode Throughput (NVFP4-style KV)")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, 66)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.3)

    ax2.set_title("(b) Prefill Throughput (41 to 122.9K Tokens)")
    ax2.set_ylabel("Prefill Throughput (tok/s)")
    ax2.set_ylim(0, 660)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig3_ctx_scaling_3macs")


# ---------------------------------------------------------------------------
# Figure 4: 3-Trial Speculative Decoding Medians, Min-Max Ranges & Adaptive Guard
# ---------------------------------------------------------------------------
def make_fig4_speculative() -> None:
    st_rows = load_json(RES_DIR / "studio_m3ultra.json")["rows"]
    m4_rows = load_json(RES_DIR / "macbook_m4pro.json")["rows"]
    m1_rows = load_json(RES_DIR / "macbook_m1max.json")["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.1, 3.15))

    # Panel (a): M3 Ultra MTP-Q4_K_M across modes (3-trial medians + min/max error bars)
    modes = ["baseline", "ngram_6", "mtp_1", "mtp_2", "mtp_3", "hybrid_ng6_mtp2"]
    mlbls = ["Base", "N-gr 6\n(adapt)", "MTP 1", "MTP 2", "MTP 3", "Hybrid\n(6+2)"]
    x = np.arange(len(modes))
    w = 0.37

    c_rows = [find_one(st_rows, f"st_mtp_c_{m}", experiment="spec", model_tag="mtp", workload="code_refactor", mode=m) for m in modes]
    p_rows = [find_one(st_rows, f"st_mtp_p_{m}", experiment="spec", model_tag="mtp", workload="tech_prose", mode=m) for m in modes]

    yc = [r["decode_tps_median"] for r in c_rows]
    yp = [r["decode_tps_median"] for r in p_rows]
    ec = [[r["decode_tps_median"] - r["decode_tps_min"] for r in c_rows],
          [r["decode_tps_max"] - r["decode_tps_median"] for r in c_rows]]
    ep = [[r["decode_tps_median"] - r["decode_tps_min"] for r in p_rows],
          [r["decode_tps_max"] - r["decode_tps_median"] for r in p_rows]]

    b1 = ax1.bar(x - w / 2, yc, width=w, yerr=ec, capsize=2.0, error_kw={"lw": 0.8}, label="Code Refactor", color=C_BLUE, edgecolor="white")
    b2 = ax1.bar(x + w / 2, yp, width=w, yerr=ep, capsize=2.0, error_kw={"lw": 0.8}, label="Technical Prose", color=C_ORANGE, edgecolor="white")
    for rect, r in zip(b1, c_rows):
        h = r["decode_tps_max"]
        txt = f"{r['decode_tps_median']:.0f}" if r["mode"] == "baseline" else f"{r['decode_tps_median']:.0f}\n({r['spec_accept_rate']:.0f}%)"
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.02, h + 1.8, txt, ha="center", va="bottom", fontsize=5.6, color=C_BLUE, fontweight="bold")
    for rect, r in zip(b2, p_rows):
        h = r["decode_tps_max"]
        txt = f"{r['decode_tps_median']:.0f}" if r["mode"] == "baseline" else f"{r['decode_tps_median']:.0f}\n({r['spec_accept_rate']:.0f}%)"
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.04, h + 1.8, txt, ha="center", va="bottom", fontsize=5.5, color=C_ORANGE)

    ax1.set_title("(a) M3 Ultra MTP-Q4_K_M (3-Trial Medians)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls, fontsize=7.0)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, max(r["decode_tps_max"] for r in c_rows) * 1.28)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (b): 3-Mac N-gram (Base, N-gram 4, Adaptive N-gram 6, Fixed N-gram 6) on Code Refactor
    macs = [
        ("M3 Ultra\n(i1-Q4_K_M)", st_rows),
        ("M4 Pro\n(i1-Q4_K_M)", m4_rows),
        ("M1 Max\n(i1-IQ4_XS)", m1_rows),
    ]
    nmodes = [
        ("baseline", "Base", C_GRAY),
        ("ngram_4", "N-gr 4 (adapt)", C_TEAL),
        ("ngram_6", "N-gr 6 (adapt)", C_BLUE),
        ("ngram_6_fixed", "N-gr 6 (fixed)", C_PURPLE),
    ]
    xm = np.arange(len(macs)) * 1.48
    wb = 0.28
    ymax = 0.0
    for idx, (mkey, mlbl, col) in enumerate(nmodes):
        vals, lo, hi, sps = [], [], [], []
        for hlbl, rlist in macs:
            r = find_one(rlist, f"{hlbl}_{mkey}", experiment="spec", model_tag="primary", workload="code_refactor", mode=mkey)
            v = r["decode_tps_median"]
            vals.append(v)
            lo.append(v - r["decode_tps_min"])
            hi.append(r["decode_tps_max"] - v)
            sps.append(r["speedup_vs_base"])
            ymax = max(ymax, r["decode_tps_max"])
        bars = ax2.bar(xm + (idx - 1.5) * wb, vals, width=wb, yerr=[lo, hi], capsize=1.8, error_kw={"lw": 0.75},
                       label=mlbl, color=col, edgecolor="white")
        dx_lbl = 0.03 if mkey == "ngram_6_fixed" else 0.0
        for rect, v, sp, h_err in zip(bars, vals, sps, hi):
            lbl_t = f"{v:.0f}" if mkey == "baseline" else f"{v:.0f}\n{sp:.2f}x"
            ax2.text(rect.get_x() + rect.get_width() / 2 + dx_lbl, v + h_err + 1.8, lbl_t,
                     ha="center", va="bottom", fontsize=5.0, color=col,
                     fontweight="bold" if mkey == "ngram_6_fixed" else "normal")

    ax2.set_title("(b) 3-Mac N-Gram: Adaptive vs Fixed (Code)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in macs])
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, ymax * 1.26)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig4_speculative_speedup")


# ---------------------------------------------------------------------------
# Figure 5: Controlled Fixed-Transcript Cache Isolation & Live 2x2 Agent Cohort
# ---------------------------------------------------------------------------
def make_fig5_agent() -> None:
    ab_st = load_json(RES_DIR / "agent_ablation_studio.json")
    ab_m4 = load_json(RES_DIR / "agent_ablation_m4pro.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.95))

    # Panel (a): Per-turn wall time on identical 10-turn transcript (404 -> 16,325 tokens)
    turns = np.arange(1, 11)
    for lbl_host, ab, col, mk in [
        ("M4 Pro", ab_m4, C_ORANGE, "s"),
        ("M3 Ultra", ab_st, C_BLUE, "o"),
    ]:
        ft = ab["fixed_transcript"]
        if ft.get("all_turn_outputs_identical_sha") is not True:
            raise SystemExit(f"FAIL-CLOSED: {lbl_host} fixed_transcript SHA mismatch")
        w_off = [t["wall_s"] for t in ft["turn_snap_off"]["turns"]]
        w_on = [t["wall_s"] for t in ft["turn_snap_on"]["turns"]]
        ax1.plot(turns, w_off, color=col, marker=mk, linestyle="--", linewidth=1.45, markersize=4.2,
                 label=f"{lbl_host}: turn_snap OFF ({ft['turn_snap_off']['wall_s']:.0f}s)")
        ax1.plot(turns, w_on, color=col, marker=mk, linestyle="-", linewidth=1.75, markersize=4.6,
                 label=f"{lbl_host}: turn_snap ON ({ft['turn_snap_on']['wall_s']:.0f}s, {ft['wall_speedup']:.2f}x)")

    ax1.set_title("(a) 10-Turn Fixed Transcript (10/10 Exact)")
    ax1.set_xlabel("Turn Index (Cumulative Prompt 0.4K to 16.3K tok)")
    ax1.set_ylabel("Per-Turn Wall Time (s)")
    ax1.set_xticks(turns)
    ax1.set_ylim(0, max(t["wall_s"] for t in ab_m4["fixed_transcript"]["turn_snap_off"]["turns"]) * 1.15)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.1)

    # Panel (b): Controlled Live 2x2 Cohort (Fresh prompt tokens & Wall time on M3 Ultra and M4 Pro)
    def get_cell(ab: Dict[str, Any], cid: str) -> Dict[str, Any]:
        return find_one(ab["live_2x2"], f"live_{cid}", cell=cid)

    groups = [
        ("M3 Ultra\nts=0", get_cell(ab_st, "ts0_recovery")),
        ("M3 Ultra\nts=512", get_cell(ab_st, "ts512_recovery")),
        ("M4 Pro\nts=0", get_cell(ab_m4, "ts0_recovery")),
        ("M4 Pro\nts=512", get_cell(ab_m4, "ts512_recovery")),
    ]
    x_lbls = [
        f"{g[0]}\n({g[1]['tasks_completed']}/{g[1]['tasks_total']}, {g[1]['total_turns']}t)"
        for g in groups
    ]
    walls = [g[1]["wall_s"] for g in groups]
    fresh_k = [g[1]["fresh_prompt_tokens"] / 1000.0 for g in groups]

    xb = np.arange(len(groups))
    wb = 0.35
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b_wall = ax2.bar(xb - wb / 2, walls, width=wb, color=C_BLUE, label="Wall Time (s)")
    b_tok = ax2_r.bar(xb + wb / 2, fresh_k, width=wb, color=C_TEAL, label="Fresh Prefill (K tok)")

    for rect, v in zip(b_wall, walls):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.04, v + 3.5, f"{v:.0f}s", ha="center", va="bottom",
                 fontsize=6.4, color=C_BLUE, fontweight="bold")
    for rect, v in zip(b_tok, fresh_k):
        ax2_r.text(rect.get_x() + rect.get_width() / 2 + 0.05, v + 0.45, f"{v:.1f}K", ha="center", va="bottom",
                   fontsize=6.4, color=C_TEAL, fontweight="bold")

    ax2.set_title("(b) Controlled Live Agent Cohort")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(x_lbls, fontsize=6.7)
    ax2.set_ylabel("Wall Time (s)", color=C_BLUE)
    ax2_r.set_ylabel("Freshly Prefilled Tokens (K)", color=C_TEAL)
    ax2.set_ylim(0, max(walls) * 1.32)
    ax2_r.set_ylim(0, max(fresh_k) * 1.50)
    ax2_r.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=6.1)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig5_agent_turnsnap")


# ---------------------------------------------------------------------------
# Figure 6: 16K-128K NIAH Retrieval & Controlled 128K llama.cpp Comparison
# ---------------------------------------------------------------------------
def make_fig6_niah_llamacpp() -> None:
    niah_st = load_json(RES_DIR / "studio_m3ultra_niah.json")["rows"]
    niah_m4 = load_json(RES_DIR / "macbook_m4pro_niah.json")["rows"]
    niah_m1 = load_json(RES_DIR / "macbook_m1max_niah.json")["rows"]
    cmp_st = load_json(RES_DIR / "llamacpp_comparison_studio.json")["rows"]
    cmp_m4 = load_json(RES_DIR / "llamacpp_comparison_m4pro.json")["rows"]
    cmp_m1 = load_json(RES_DIR / "llamacpp_comparison_m1max.json")["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.15))

    # Panel (a): NIAH exact-match heatmap across 4 host/KV rows x 4 context buckets
    row_specs = [
        ("Studio (NVFP4)", niah_st, "nvfp4"),
        ("Studio (FP16)", niah_st, "f16"),
        ("M4 Pro (NVFP4)", niah_m4, "nvfp4"),
        ("M1 Max (NVFP4)", niah_m1, "nvfp4"),
    ]
    pts = ["16k", "32k", "64k", "128k"]
    grid = np.full((len(row_specs), len(pts)), np.nan)
    labels: List[List[str]] = [["" for _ in pts] for _ in row_specs]

    tot_ok = 0
    tot_hit = 0
    pt_tok_vals: Dict[str, List[int]] = {pt: [] for pt in pts}
    for r_i, (_, rows, kv) in enumerate(row_specs):
        for c_i, pt in enumerate(pts):
            sub = [x for x in rows if x["kv_mode"] == kv and x["bucket"] == pt]
            if not sub:
                labels[r_i][c_i] = "--"
                continue
            ok = [x for x in sub if x["status"] == "ok"]
            ref_rows = [x for x in sub if x["status"] == "guardrail_refused"]
            if len(ok) + len(ref_rows) != len(sub):
                raise SystemExit(f"FAIL-CLOSED: unexpected NIAH status in fig6 at row={r_i} pt={pt}")
            hit = [x for x in ok if x.get("exact_match") is True]
            tot_ok += len(ok)
            tot_hit += len(hit)
            for x in ok:
                pt_tok_vals[pt].append(int(x["prefill_tokens"]))
            ref = len(ref_rows)
            grid[r_i, c_i] = len(hit) / max(1, len(ok))
            labels[r_i][c_i] = f"{len(hit)}/{len(ok)}" + (f"\n({ref} ref.)" if ref else "")

    ax1.grid(False)
    for r_i in range(len(row_specs)):
        for c_i in range(len(pts)):
            val = grid[r_i, c_i]
            if np.isnan(val):
                fc, tc = "#eef0f2", "#666666"
            elif val >= 0.999:
                fc, tc = "#1b9e77", "#ffffff"
            else:
                fc, tc = "#d95f02", "#ffffff"
            rect = patches.FancyBboxPatch(
                (c_i - 0.43, r_i - 0.38), 0.86, 0.76,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor="white", linewidth=1.2,
            )
            ax1.add_patch(rect)
            ax1.text(c_i, r_i, labels[r_i][c_i], ha="center", va="center",
                     fontsize=7.2, fontweight="bold", color=tc)

    ax1.set_xlim(-0.55, len(pts) - 0.45)
    ax1.set_ylim(len(row_specs) - 0.5, -0.5)
    ax1.set_xticks(range(len(pts)))
    xtick_lbls = []
    for pt in pts:
        avg_k = (sum(pt_tok_vals[pt]) / len(pt_tok_vals[pt])) / 1000.0
        xtick_lbls.append(f"{pt.upper()}\n({avg_k:.1f}K)")
    ax1.set_xticklabels(xtick_lbls, fontsize=7.0)
    ax1.set_yticks(range(len(row_specs)))
    ax1.set_yticklabels([x[0] for x in row_specs], fontsize=7.3)
    ax1.set_xlabel("Context Window (Populated Prompt Tokens)")
    ax1.set_title(f"(a) 16K-128K NIAH Exact Passkey Recall ({tot_hit}/{tot_ok})")

    # Panel (b): 128K Memory (Peak Footprint vs mmap RSS) & Decode Retention vs llama.cpp
    hosts_cmp = [
        ("M3 Ultra\n(96 GiB)", cmp_st),
        ("M4 Pro\n(48 GiB)", cmp_m4),
        ("M1 Max\n(32 GiB)", cmp_m1),
    ]
    q_mem, l_mem, q_dec, l_dec = [], [], [], []
    for lbl, rows in hosts_cmp:
        qr = find_one(rows, f"cmp_{lbl}_q", config="q4m_nvfp4_fnocache", bucket="128k", status="ok")
        lr = find_one(rows, f"cmp_{lbl}_l", config="llamacpp_mmap_f16", bucket="128k", status="ok")
        q_mem.append(qr["peak_footprint_mb"] / 1024.0)
        l_mem.append(lr["max_rss_mb"] / 1024.0)
        q_dec.append(qr["decode_tps"])
        l_dec.append(lr["decode_tps"])

    x = np.arange(len(hosts_cmp)) * 1.15
    w = 0.38
    b1 = ax2.bar(x - w / 2, q_mem, width=w, color=C_TEAL, label="qwen4-metal NVFP4 (peak GiB)")
    b2 = ax2.bar(x + w / 2, l_mem, width=w, color=C_ORANGE, label="llama.cpp mmap FP16 (max RSS GiB)")
    for rect, mem, dec in zip(b1, q_mem, q_dec):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.04, mem + 0.35, f"{mem:.2f}\n({dec:.1f} t/s)",
                 ha="center", va="bottom", fontsize=5.8, color=C_TEAL, fontweight="bold")
    for rect, mem, dec in zip(b2, l_mem, l_dec):
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.04, mem + 0.35, f"{mem:.2f}\n({dec:.1f} t/s)",
                 ha="center", va="bottom", fontsize=5.8, color=C_ORANGE, fontweight="bold")

    ax2.plot([x[2] - 0.45, x[2] + 0.45], [19.5, 19.5], color=C_RED, linestyle=":", linewidth=1.4, label="M1 Max 19.5 GiB GPU Cap")
    ax2.set_title("(b) 128K Footprint & Decode: qwen4-metal vs llama.cpp")
    ax2.set_xticks(x)
    ax2.set_xticklabels([h[0] for h in hosts_cmp], fontsize=7.2)
    ax2.set_ylabel("Process Memory at 128K (GiB)")
    ax2.set_ylim(0, 34.5)
    ax2.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=5.9)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig6_niah_llamacpp")


def main() -> None:
    global WRITE_PNG
    ap = argparse.ArgumentParser(description="Generate vector PDF figures for the qwen4-metal paper.")
    ap.add_argument("--png", action="store_true", help="Also emit 200-DPI PNG preview files")
    args = ap.parse_args()
    WRITE_PNG = bool(args.png)
    make_fig1_architecture()
    make_fig2_kv_memory()
    make_fig3_ctx_scaling()
    make_fig4_speculative()
    make_fig5_agent()
    make_fig6_niah_llamacpp()


if __name__ == "__main__":
    main()
