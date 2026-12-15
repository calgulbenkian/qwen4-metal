#!/usr/bin/env python3
"""Fail-closed benchmark validator, manifest builder, and LaTeX macro generator.

Reads verified hardware telemetry from benchmarks/results/*.json (plus archived
c16aab2 baselines for exact before/after optimization deltas), enforces strict
provenance, cardinality, non-zero GPU residency, and greedy SHA-256 parity
invariants, and writes:
  - paper/generated_metrics.tex  (compile-time checked via \\qval{key})
  - benchmarks/results/manifest.json (machine-readable reproducibility manifest)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "benchmarks" / "results"
ARCH = RES / "archive_c16aab2"
OUT_TEX = ROOT / "paper" / "generated_metrics.tex"
OUT_MANIFEST = RES / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_suite(path: Path, expected_rows: int, allowed_refused: int = 0) -> Dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"FAIL-CLOSED: missing required benchmark artifact: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    host = data.get("host", {})
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise SystemExit(
            f"FAIL-CLOSED: {path.name} expected {expected_rows} rows, got {len(rows) if isinstance(rows, list) else type(rows)}"
        )
    if host.get("git_dirty") is not False:
        raise SystemExit(f"FAIL-CLOSED: {path.name} recorded git_dirty={host.get('git_dirty')} (must be false)")
    if not host.get("binary_sha256") or host.get("binary_sha256") == "unknown":
        raise SystemExit(f"FAIL-CLOSED: {path.name} missing binary_sha256")
    bad_status = [r for r in rows if r.get("status") not in ("ok", "guardrail_refused")]
    if bad_status:
        statuses = sorted({str(r.get("status")) for r in bad_status})
        raise SystemExit(
            f"FAIL-CLOSED: {path.name} contains {len(bad_status)} unexpected non-ok/non-refused rows: {statuses}"
        )
    refused = [r for r in rows if r.get("status") == "guardrail_refused"]
    if len(refused) != allowed_refused:
        raise SystemExit(
            f"FAIL-CLOSED: {path.name} expected {allowed_refused} guardrail_refused rows, got {len(refused)}"
        )
    return data


def load_compare(path: Path, expected_rows: int, allowed_refused: int = 0) -> Dict[str, Any]:
    data = load_suite(path, expected_rows=expected_rows, allowed_refused=allowed_refused)
    if not data.get("host", {}).get("llama_git_sha"):
        raise SystemExit(f"FAIL-CLOSED: {path.name} missing llama_git_sha provenance")
    return data


def load_ablation(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"FAIL-CLOSED: missing required ablation artifact: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    host = data.get("host", {})
    if host.get("git_dirty") is not False:
        raise SystemExit(f"FAIL-CLOSED: {path.name} recorded git_dirty={host.get('git_dirty')}")
    ft = data.get("fixed_transcript", {})
    if ft.get("all_turn_outputs_identical_sha") is not True:
        raise SystemExit(f"FAIL-CLOSED: {path.name} fixed_transcript SHA parity mismatch")
    live = data.get("live_2x2", [])
    if len(live) != 4:
        raise SystemExit(f"FAIL-CLOSED: {path.name} expected 4 live_2x2 cells, got {len(live)}")
    return data


def find_one(rows: List[Dict[str, Any]], label: str, **cond: Any) -> Dict[str, Any]:
    matches = [r for r in rows if all(r.get(k) == v for k, v in cond.items())]
    if len(matches) != 1:
        raise SystemExit(f"FAIL-CLOSED: {label}: expected 1 row for {cond}, found {len(matches)}")
    return matches[0]


def pct_delta(val: float, base: float) -> str:
    d = 100.0 * (val - base) / base
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f}\\%"


def pct_gain(new_val: float, old_val: float) -> str:
    d = 100.0 * (new_val - old_val) / old_val
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.1f}\\%"


def fmt_spec_cell(r: Dict[str, Any], is_base: bool = False) -> str:
    tps = r["decode_tps_median"]
    if is_base:
        return f"{tps:.1f} (1.00$\\times$)"
    sp = r["speedup_vs_base"]
    return f"{tps:.1f} ({sp:.2f}$\\times$)"


def main() -> None:
    st_doc = load_suite(RES / "studio_m3ultra.json", expected_rows=72, allowed_refused=0)
    m4_doc = load_suite(RES / "macbook_m4pro.json", expected_rows=38, allowed_refused=0)
    m1_doc = load_suite(RES / "macbook_m1max.json", expected_rows=42, allowed_refused=5)
    m1p_doc = load_suite(RES / "macbook_m1max_ppl.json", expected_rows=11, allowed_refused=0)
    niah_st_doc = load_suite(RES / "studio_m3ultra_niah.json", expected_rows=24, allowed_refused=0)
    niah_m4_doc = load_suite(RES / "macbook_m4pro_niah.json", expected_rows=9, allowed_refused=0)
    niah_m1_doc = load_suite(RES / "macbook_m1max_niah.json", expected_rows=9, allowed_refused=1)
    cmp_st_doc = load_compare(RES / "llamacpp_comparison_studio.json", expected_rows=12, allowed_refused=0)
    cmp_m4_doc = load_compare(RES / "llamacpp_comparison_m4pro.json", expected_rows=9, allowed_refused=0)
    cmp_m1_doc = load_compare(RES / "llamacpp_comparison_m1max.json", expected_rows=9, allowed_refused=1)
    ab_st = load_ablation(RES / "agent_ablation_studio.json")
    ab_m4 = load_ablation(RES / "agent_ablation_m4pro.json")

    st = st_doc["rows"]
    m4 = m4_doc["rows"]
    m1 = m1_doc["rows"]
    m1p = m1p_doc["rows"]
    niah_st = niah_st_doc["rows"]
    niah_m4 = niah_m4_doc["rows"]
    niah_m1 = niah_m1_doc["rows"]
    cmp_st = cmp_st_doc["rows"]
    cmp_m4 = cmp_m4_doc["rows"]
    cmp_m1 = cmp_m1_doc["rows"]

    # Archived c16aab2 baselines for exact before/after Slice 12 comparisons
    old_st = json.loads((ARCH / "studio_m3ultra.json").read_text(encoding="utf-8"))["rows"]
    old_m4 = json.loads((ARCH / "macbook_m4pro.json").read_text(encoding="utf-8"))["rows"]
    old_m1 = json.loads((ARCH / "macbook_m1max.json").read_text(encoding="utf-8"))["rows"]

    m: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. Context scaling (Table tab:ctx) + before/after Slice 12 gains
    # ------------------------------------------------------------------
    for prefix, rows, kv in [("st", st, "nvfp4"), ("stf", st, "f32"), ("m4", m4, "nvfp4"), ("m1", m1, "nvfp4")]:
        for bkey in ("short", "1k", "4k", "16k", "30k"):
            r = find_one(rows, prefix, experiment="ctx", kv_mode=kv, bucket=bkey, status="ok")
            m[f"ctx_{prefix}_{bkey}_dec"] = f"{r['decode_tps']:.1f}"
            m[f"ctx_{prefix}_{bkey}_pre"] = f"{r['prefill_tps']:.1f}"

    # Before-vs-after Slice 12A-13A deltas across all 5 ctx points
    for prefix, new_rows, old_rows in [("st", st, old_st), ("m4", m4, old_m4), ("m1", m1, old_m1)]:
        for bkey in ("short", "1k", "4k", "16k", "30k"):
            nr = find_one(new_rows, f"new_{prefix}", experiment="ctx", kv_mode="nvfp4", bucket=bkey, status="ok")
            orow = find_one(old_rows, f"old_{prefix}", experiment="ctx", kv_mode="nvfp4", bucket=bkey, rc=0)
            m[f"gain_{prefix}_{bkey}_dec"] = pct_gain(nr["decode_tps"], orow["decode_tps"])
            m[f"gain_{prefix}_{bkey}_pre"] = pct_gain(nr["prefill_tps"], orow["prefill_tps"])
            m[f"old_{prefix}_{bkey}_dec"] = f"{orow['decode_tps']:.1f}"
            m[f"old_{prefix}_{bkey}_pre"] = f"{orow['prefill_tps']:.1f}"

    # ------------------------------------------------------------------
    # 2. GPU memory scaling (kvram) + M1 Max guardrail verification
    # ------------------------------------------------------------------
    for host_tag, rows in [("st", st), ("m4", m4), ("m1", m1)]:
        for kv in ("f32", "f16", "nvfp4"):
            for ctx in (4096, 16384, 32768, 65536, 131072):
                r = find_one(rows, f"kvram_{host_tag}", experiment="kvram", kv_mode=kv, requested_max_ctx=ctx)
                if r["status"] == "ok":
                    mb = float(r["gpu_mb"])
                    m[f"kvr_{host_tag}_{kv}_{ctx}_mb"] = f"{mb:,.1f}"
                    m[f"kvr_{host_tag}_{kv}_{ctx}_gib"] = f"{mb / 1024.0:.2f}"
                else:
                    m[f"kvr_{host_tag}_{kv}_{ctx}_mb"] = "refused"

    # Verify M4 Pro and Studio have identical Metal allocation at every point
    for kv in ("f32", "f16", "nvfp4"):
        for ctx in (4096, 16384, 32768, 65536, 131072):
            rs = find_one(st, "st_kvr_eq", experiment="kvram", kv_mode=kv, requested_max_ctx=ctx, status="ok")
            r4 = find_one(m4, "m4_kvr_eq", experiment="kvram", kv_mode=kv, requested_max_ctx=ctx, status="ok")
            if rs["gpu_mb"] != r4["gpu_mb"]:
                raise SystemExit(f"FAIL-CLOSED: Studio vs M4 Pro kvram mismatch at {kv}/{ctx}")

    # ------------------------------------------------------------------
    # 3. Populated Long-Context Capacity (32K, 64K, 96K, 128K on 3 Macs)
    # ------------------------------------------------------------------
    for host_tag, rows in [("st", st), ("m4", m4), ("m1", m1)]:
        for pt in ("32k", "64k", "96k", "128k"):
            r = find_one(rows, f"longctx_{host_tag}", experiment="longctx", kv_mode="nvfp4", bucket=pt, status="ok")
            if r.get("decode_tokens", 0) < 30:
                raise SystemExit(f"FAIL-CLOSED: {host_tag} longctx {pt} decoded too few tokens: {r.get('decode_tokens')}")
            m[f"lc_{host_tag}_{pt}_tok"] = f"{r['prefill_tokens']:,}"
            m[f"lc_{host_tag}_{pt}_pre"] = f"{r['prefill_tps']:.1f}"
            m[f"lc_{host_tag}_{pt}_dec"] = f"{r['decode_tps']:.1f}"
            m[f"lc_{host_tag}_{pt}_gpu_gib"] = f"{r['gpu_mb'] / 1024.0:.2f}"
            m[f"lc_{host_tag}_{pt}_peak_gib"] = f"{r['peak_footprint_mb'] / 1024.0:.2f}"
            m[f"lc_{host_tag}_{pt}_swap"] = f"{int(r['swapouts_delta']):,}"
            m[f"lc_{host_tag}_{pt}_avail_pre"] = f"{r['host_avail_before_mb'] / 1024.0:.1f}"
            m[f"lc_{host_tag}_{pt}_avail_post"] = f"{r['host_avail_after_mb'] / 1024.0:.1f}"

    # ------------------------------------------------------------------
    # 4. WikiText-2 Short (2K) + Streaming Long-Window (4K/8K) PPL
    # ------------------------------------------------------------------
    st_ppl_base = find_one(st, "st_ppl", experiment="ppl", config="native_f32", status="ok")
    for cfg in ("native_f32", "native_f16", "native_nvfp4", "ext_q8_0_f32", "ext_q8_0_nvfp4", "mtp_q4km_f32", "mtp_q4km_nvfp4"):
        r = find_one(st, "st_ppl", experiment="ppl", config=cfg, status="ok")
        m[f"ppl_st_{cfg}_mb"] = f"{r['load_gpu_mb']:,.1f}"
        m[f"ppl_st_{cfg}_nll"] = f"{r['nll']:.6f}"
        m[f"ppl_st_{cfg}_ppl"] = f"{r['ppl']:.4f}"
        m[f"ppl_st_{cfg}_d"] = "base" if cfg == "native_f32" else pct_delta(r["ppl"], st_ppl_base["ppl"])

    m1_ppl_base = find_one(m1p, "m1_ppl", experiment="ppl", config="native_f32", status="ok")
    for cfg in ("native_f32", "native_f16", "native_nvfp4", "ext_q8_0_f32", "ext_q8_0_nvfp4"):
        r = find_one(m1p, "m1_ppl", experiment="ppl", config=cfg, status="ok")
        m[f"ppl_m1_{cfg}_mb"] = f"{r['load_gpu_mb']:,.1f}"
        m[f"ppl_m1_{cfg}_nll"] = f"{r['nll']:.6f}"
        m[f"ppl_m1_{cfg}_ppl"] = f"{r['ppl']:.4f}"
        m[f"ppl_m1_{cfg}_d"] = "base" if cfg == "native_f32" else pct_delta(r["ppl"], m1_ppl_base["ppl"])

    # Streaming long-window PPL (4096 and 8192 windows, active top-2048 sparse selection)
    for host_tag, rows in [("st", st), ("m1", m1p)]:
        for w in (4096, 8192):
            base_r = find_one(rows, f"longppl_{host_tag}", experiment="longppl", ppl_window=w, kv_mode="f32", status="ok")
            for kv in ("f32", "f16", "nvfp4"):
                r = find_one(rows, f"longppl_{host_tag}", experiment="longppl", ppl_window=w, kv_mode=kv, status="ok")
                m[f"lppl_{host_tag}_{w}_{kv}_ppl"] = f"{r['ppl']:.4f}"
                m[f"lppl_{host_tag}_{w}_{kv}_nll"] = f"{r['nll']:.6f}"
                m[f"lppl_{host_tag}_{w}_{kv}_d"] = "base" if kv == "f32" else pct_delta(r["ppl"], base_r["ppl"])
                m[f"lppl_{host_tag}_{w}_{kv}_peak_gib"] = f"{r['peak_footprint_mb'] / 1024.0:.2f}"
                m[f"lppl_{host_tag}_{w}_{kv}_scored"] = f"{r['ppl_scored']:,}"

    # ------------------------------------------------------------------
    # 5. SSD Telemetry (strict gpu_resident_bytes > 0 & direct Engram deltas)
    # ------------------------------------------------------------------
    ssd_specs = [
        ("st", st, ["zero_ram_native", "lru_64mb_native", "zero_ram_ext_q8_0", "lru_64mb_ext_q8_0"]),
        ("m4", m4, ["zero_ram_native", "lru_64mb_native"]),
        ("m1", m1, ["zero_ram_native", "lru_64mb_native", "zero_ram_ext_q8_0", "lru_64mb_ext_q8_0"]),
    ]
    total_ssd_rows = 0
    for host_tag, rows, cfgs in ssd_specs:
        for r in [x for x in rows if x.get("experiment") == "ssd"]:
            total_ssd_rows += 1
            if not isinstance(r.get("gpu_resident_bytes"), int) or r["gpu_resident_bytes"] <= 0:
                raise SystemExit(f"FAIL-CLOSED: invalid gpu_resident_bytes in {host_tag} ssd row: {r}")
            if not isinstance(r.get("engram_rows_delta"), int) or r["engram_rows_delta"] <= 0:
                raise SystemExit(f"FAIL-CLOSED: invalid engram_rows_delta in {host_tag} ssd row: {r}")
        for cfg in cfgs:
            r = find_one(rows, f"ssd_{host_tag}", experiment="ssd", config=cfg, workload="4k_64dec", status="ok")
            hits, misses = int(r["engram_cache_hits"]), int(r["engram_cache_misses"])
            hr = 100.0 * hits / (hits + misses) if (hits + misses) > 0 else 0.0
            m[f"ssd_{host_tag}_{cfg}_pre"] = f"{r['prefill_tps']:.1f}"
            m[f"ssd_{host_tag}_{cfg}_dec"] = f"{r['decode_tps']:.1f}"
            m[f"ssd_{host_tag}_{cfg}_gpu_gib"] = f"{r['gpu_resident_bytes'] / (1024**3):.2f}"
            m[f"ssd_{host_tag}_{cfg}_rows"] = f"{r['engram_rows_delta']:,}"
            m[f"ssd_{host_tag}_{cfg}_eb_mb"] = f"{r['engram_bytes_delta'] / 1e6:.2f}"
            m[f"ssd_{host_tag}_{cfg}_hm"] = f"{hits:,} / {misses:,}"
            m[f"ssd_{host_tag}_{cfg}_hr"] = f"{hr:.1f}\\%"
            m[f"ssd_{host_tag}_{cfg}_rd"] = f"{r['ssd_read_bytes'] / 1e6:,.1f}"
            m[f"ssd_{host_tag}_{cfg}_wr"] = f"{r['ssd_write_bytes'] / 1e6:.1f}"
    m["ssd_total_rows"] = str(total_ssd_rows)

    # Exact device-read reduction ratios for 4k_64dec
    def ssd_ratio(rows: List[Dict[str, Any]], c0: str, c1: str) -> str:
        r0 = find_one(rows, "ssd_r0", experiment="ssd", config=c0, workload="4k_64dec", status="ok")["ssd_read_bytes"]
        r1 = find_one(rows, "ssd_r1", experiment="ssd", config=c1, workload="4k_64dec", status="ok")["ssd_read_bytes"]
        return f"{r0 / r1:.2f}$\\times$"

    m["ssd_cut_st_nat"] = ssd_ratio(st, "zero_ram_native", "lru_64mb_native")
    m["ssd_cut_st_q8"] = ssd_ratio(st, "zero_ram_ext_q8_0", "lru_64mb_ext_q8_0")
    m["ssd_cut_m4_nat"] = ssd_ratio(m4, "zero_ram_native", "lru_64mb_native")
    m["ssd_cut_m1_nat"] = ssd_ratio(m1, "zero_ram_native", "lru_64mb_native")
    m["ssd_cut_m1_q8"] = ssd_ratio(m1, "zero_ram_ext_q8_0", "lru_64mb_ext_q8_0")
    # Engram row cut range across all 3 hosts (exact deterministic engine I/O cut)
    engram_cuts = []
    for rows, c0, c1 in [
        (st, "zero_ram_native", "lru_64mb_native"),
        (st, "zero_ram_ext_q8_0", "lru_64mb_ext_q8_0"),
        (m4, "zero_ram_native", "lru_64mb_native"),
        (m1, "zero_ram_native", "lru_64mb_native"),
        (m1, "zero_ram_ext_q8_0", "lru_64mb_ext_q8_0"),
    ]:
        r0 = find_one(rows, "ec0", experiment="ssd", config=c0, workload="4k_64dec", status="ok")["engram_rows_delta"]
        r1 = find_one(rows, "ec1", experiment="ssd", config=c1, workload="4k_64dec", status="ok")["engram_rows_delta"]
        engram_cuts.append(r0 / r1)
    m["ssd_engram_row_cut_lo"] = f"{min(engram_cuts):.2f}$\\times$"
    m["ssd_engram_row_cut_hi"] = f"{max(engram_cuts):.2f}$\\times$"
    m["ssd_engram_row_cut"] = f"{engram_cuts[0]:.2f}$\\times$"

    # ------------------------------------------------------------------
    # 6. Speculative Decoding (3-trial medians + transparent parity audit)
    # ------------------------------------------------------------------
    all_spec = [r for rows in (st, m4, m1) for r in rows if r.get("experiment") == "spec"]
    if len(all_spec) != 42:
        raise SystemExit(f"FAIL-CLOSED: expected 42 total spec modes across 3 hosts, got {len(all_spec)}")
    non_base_spec = [r for r in all_spec if r["mode"] != "baseline"]
    for r in all_spec:
        if r.get("status") != "ok" or r.get("rc") != 0 or r.get("stdout_bytes", 0) <= 0:
            raise SystemExit(f"FAIL-CLOSED: invalid spec row: {r}")
        if not r.get("stdout_sha256"):
            raise SystemExit(f"FAIL-CLOSED: missing stdout_sha256 on {r.get('mode')}")
        if r.get("trials_count") != 3 or len(r.get("trial_decode_tps", [])) != 3 or r.get("trials_failed", 0) != 0:
            raise SystemExit(
                f"FAIL-CLOSED: incomplete 3-trial record on {r.get('mode')}: "
                f"count={r.get('trials_count')} ok_len={len(r.get('trial_decode_tps', []))} failed={r.get('trials_failed', 0)}"
            )
    # All code_refactor modes across all 3 Macs and all M1 Max modes must stay 100% SHA-exact.
    code_nonbase = [r for r in non_base_spec if r["workload"] == "code_refactor"]
    for r in code_nonbase:
        if r.get("greedy_exact_match") is not True or r.get("all_trials_identical_sha") is not True:
            raise SystemExit(f"FAIL-CLOSED: code_refactor greedy parity mismatch on {r.get('model')} {r.get('mode')}")
    for r in [x for x in m1 if x.get("experiment") == "spec"]:
        if r.get("greedy_exact_match") is not True or r.get("all_trials_identical_sha") is not True:
            raise SystemExit(f"FAIL-CLOSED: M1 Max greedy parity mismatch on {r.get('workload')} {r.get('mode')}")
    # Verify deterministic cross-host agreement on primary tech_prose baselines and ngram runs.
    st_prose_ng_shas = {
        r["stdout_sha256"]
        for r in st
        if r.get("experiment") == "spec" and r.get("model_tag") == "primary" and r.get("workload") == "tech_prose" and r["mode"] != "baseline"
    }
    m4_prose_ng_shas = {
        r["stdout_sha256"]
        for r in m4
        if r.get("experiment") == "spec" and r.get("model_tag") == "primary" and r.get("workload") == "tech_prose" and r["mode"] != "baseline"
    }
    if len(st_prose_ng_shas) != 1 or st_prose_ng_shas != m4_prose_ng_shas:
        raise SystemExit("FAIL-CLOSED: primary tech_prose ngram modes did not agree deterministically across Studio and M4 Pro")

    exact_nonbase = [r for r in non_base_spec if r.get("greedy_exact_match") is True and r.get("all_trials_identical_sha") is True]
    m["spec_total_modes"] = str(len(all_spec))
    m["spec_nonbase_modes"] = str(len(non_base_spec))
    m["spec_total_trials"] = str(sum(r["trials_count"] for r in all_spec))
    m["spec_nonbase_trials"] = str(sum(r["trials_count"] for r in non_base_spec))
    m["spec_exact_nonbase_modes"] = str(len(exact_nonbase))
    m["spec_exact_nonbase_trials"] = str(sum(r["trials_count"] for r in exact_nonbase))
    m["spec_code_nonbase_modes"] = str(len(code_nonbase))
    m["spec_code_nonbase_trials"] = str(sum(r["trials_count"] for r in code_nonbase))
    m["spec_prose_near_tie_modes"] = str(len(non_base_spec) - len(exact_nonbase))

    # Compute exact, un-cherry-picked across-all-archived ranges!
    ng_code = [r for r in non_base_spec if r["workload"] == "code_refactor" and r["mode"].startswith("ngram")]
    ng_prose = [r for r in non_base_spec if r["workload"] == "tech_prose" and r["mode"].startswith("ngram")]
    ng_adapt_prose = [r for r in ng_prose if r["mode"] != "ngram_6_fixed"]
    mtp_prose = [r for r in non_base_spec if r["workload"] == "tech_prose" and r["mode"].startswith("mtp_")]

    m["spec_ng_code_acc_lo"] = f"{min(r['spec_accept_rate'] for r in ng_code):.1f}\\%"
    m["spec_ng_code_acc_hi"] = f"{max(r['spec_accept_rate'] for r in ng_code):.1f}\\%"
    m["spec_ng_code_sp_lo"] = f"{min(r['speedup_vs_base'] for r in ng_code):.2f}$\\times$"
    m["spec_ng_code_sp_hi"] = f"{max(r['speedup_vs_base'] for r in ng_code):.2f}$\\times$"
    m["spec_ng_prose_acc_lo"] = f"{min(r['spec_accept_rate'] for r in ng_prose):.1f}\\%"
    m["spec_ng_prose_acc_hi"] = f"{max(r['spec_accept_rate'] for r in ng_prose):.1f}\\%"
    m["spec_ng_prose_sp_lo"] = f"{min(r['speedup_vs_base'] for r in ng_prose):.2f}$\\times$"
    m["spec_ng_prose_sp_hi"] = f"{max(r['speedup_vs_base'] for r in ng_prose):.2f}$\\times$"
    m["spec_ng_adapt_prose_sp_lo"] = f"{min(r['speedup_vs_base'] for r in ng_adapt_prose):.2f}$\\times$"
    m["spec_ng_adapt_prose_sp_hi"] = f"{max(r['speedup_vs_base'] for r in ng_adapt_prose):.2f}$\\times$"
    m["spec_mtp_prose_sp_lo"] = f"{min(r['speedup_vs_base'] for r in mtp_prose):.2f}$\\times$"
    m["spec_mtp_prose_sp_hi"] = f"{max(r['speedup_vs_base'] for r in mtp_prose):.2f}$\\times$"

    # Export every speculative row cell
    for host_tag, rows, mtag, modes in [
        ("st_mtp", st, "mtp", ["baseline", "ngram_6", "mtp_1", "mtp_2", "mtp_3", "hybrid_ng6_mtp2"]),
        ("st_pri", st, "primary", ["baseline", "ngram_4", "ngram_6", "ngram_8", "ngram_6_fixed"]),
        ("m4_pri", m4, "primary", ["baseline", "ngram_4", "ngram_6", "ngram_8", "ngram_6_fixed"]),
        ("m1_pri", m1, "primary", ["baseline", "ngram_4", "ngram_6", "ngram_8", "ngram_6_fixed"]),
    ]:
        for mode in modes:
            for wk, wsuf in [("code_refactor", "c"), ("tech_prose", "p")]:
                r = find_one(rows, f"spec_{host_tag}", experiment="spec", model_tag=mtag, workload=wk, mode=mode)
                m[f"sp_{host_tag}_{mode}_{wsuf}"] = fmt_spec_cell(r, is_base=(mode == "baseline"))
                m[f"sp_{host_tag}_{mode}_{wsuf}_tps"] = f"{r['decode_tps_median']:.1f}"
                m[f"sp_{host_tag}_{mode}_{wsuf}_sp"] = f"{r['speedup_vs_base']:.2f}$\\times$"
                m[f"sp_{host_tag}_{mode}_{wsuf}_acc"] = "n/a" if mode == "baseline" else f"{r['spec_accept_rate']:.1f}\\%"

    # Adaptive vs fixed N-gram delta on code refactor
    for htag, rows in [("st", st), ("m4", m4)]:
        ad = find_one(rows, f"ad_{htag}", experiment="spec", model_tag="primary", workload="code_refactor", mode="ngram_6")
        fx = find_one(rows, f"fx_{htag}", experiment="spec", model_tag="primary", workload="code_refactor", mode="ngram_6_fixed")
        m[f"sp_{htag}_adapt_vs_fixed_pct"] = f"{100.0 * (fx['decode_tps_median'] - ad['decode_tps_median']) / fx['decode_tps_median']:.1f}\\%"

    # ------------------------------------------------------------------
    # 7. Controlled Agent & turn_snap Ablations (Fixed-Transcript + Live 2x2)
    # ------------------------------------------------------------------
    for hlbl, ab in [("studio", ab_st), ("m4pro", ab_m4)]:
        off_shas = [t["reply_sha256"] for t in ab["fixed_transcript"]["turn_snap_off"]["turns"]]
        on_shas = [t["reply_sha256"] for t in ab["fixed_transcript"]["turn_snap_on"]["turns"]]
        if len(off_shas) != 10 or off_shas != on_shas:
            raise SystemExit(f"FAIL-CLOSED: {hlbl} fixed-transcript OFF vs ON per-turn SHA mismatch")
    st_shas = [t["reply_sha256"] for t in ab_st["fixed_transcript"]["turn_snap_on"]["turns"]]
    m4_shas = [t["reply_sha256"] for t in ab_m4["fixed_transcript"]["turn_snap_on"]["turns"]]
    if st_shas != m4_shas:
        raise SystemExit("FAIL-CLOSED: fixed-transcript cross-host SHA mismatch between Studio and M4 Pro")

    ts512_cells = [c for ab in (ab_st, ab_m4) for c in ab["live_2x2"] if c["turn_snap_mb"] == 512]
    m["lv_ts512_hit_lo"] = f"{min(c['cache_hit_ratio'] for c in ts512_cells)*100:.1f}\\%"
    m["lv_ts512_hit_hi"] = f"{max(c['cache_hit_ratio'] for c in ts512_cells)*100:.1f}\\%"
    m["lv_ts512_tsmb_lo"] = f"{min(c['turn_snap_mb_used'] for c in ts512_cells):.1f}"
    m["lv_ts512_tsmb_hi"] = f"{max(c['turn_snap_mb_used'] for c in ts512_cells):.1f}"

    for host_tag, ab in [("st", ab_st), ("m4", ab_m4)]:
        ft = ab["fixed_transcript"]
        off = ft["turn_snap_off"]
        on = ft["turn_snap_on"]
        m[f"ft_{host_tag}_off_wall"] = f"{off['wall_s']:.1f}"
        m[f"ft_{host_tag}_on_wall"] = f"{on['wall_s']:.1f}"
        m[f"ft_{host_tag}_off_spt"] = f"{off['wall_s'] / off['num_turns']:.1f}"
        m[f"ft_{host_tag}_on_spt"] = f"{on['wall_s'] / on['num_turns']:.1f}"
        m[f"ft_{host_tag}_off_t10"] = f"{off['turns'][-1]['wall_s']:.2f}"
        m[f"ft_{host_tag}_on_t10"] = f"{on['turns'][-1]['wall_s']:.2f}"
        m[f"ft_{host_tag}_t10_sp"] = f"{off['turns'][-1]['wall_s'] / on['turns'][-1]['wall_s']:.2f}$\\times$"
        m[f"ft_{host_tag}_tot_pt"] = f"{off['total_prompt_tokens']:,}"
        m[f"ft_{host_tag}_off_fresh"] = f"{off['fresh_prompt_tokens']:,}"
        m[f"ft_{host_tag}_on_fresh"] = f"{on['fresh_prompt_tokens']:,}"
        m[f"ft_{host_tag}_off_hit"] = f"{off['cache_hit_ratio']*100:.1f}\\%"
        m[f"ft_{host_tag}_on_hit"] = f"{on['cache_hit_ratio']*100:.1f}\\%"
        m[f"ft_{host_tag}_peak_mb"] = f"{on['peak_turn_snap_mb']:.1f}"
        m[f"ft_{host_tag}_wall_sp"] = f"{ft['wall_speedup']:.2f}$\\times$"
        m[f"ft_{host_tag}_fresh_red"] = f"{ft['fresh_prompt_reduction']:.2f}$\\times$"

        by_cell = {c["cell"]: c for c in ab["live_2x2"]}
        spt_off = by_cell["ts0_recovery"]["wall_s"] / by_cell["ts0_recovery"]["total_turns"]
        spt_on = by_cell["ts512_recovery"]["wall_s"] / by_cell["ts512_recovery"]["total_turns"]
        m[f"lv_{host_tag}_spt_sp"] = f"{spt_off / spt_on:.2f}$\\times$"
        m[f"lv_{host_tag}_fresh_red"] = f"{by_cell['ts0_recovery']['fresh_prompt_tokens'] / by_cell['ts512_recovery']['fresh_prompt_tokens']:.2f}$\\times$"
        for cell in ab["live_2x2"]:
            cid = cell["cell"]
            m[f"lv_{host_tag}_{cid}_tasks"] = f"{cell['tasks_completed']}/{cell['tasks_total']}"
            m[f"lv_{host_tag}_{cid}_turns"] = str(cell["total_turns"])
            m[f"lv_{host_tag}_{cid}_pt"] = f"{cell['total_prompt_tokens']:,}"
            m[f"lv_{host_tag}_{cid}_fresh"] = f"{cell['fresh_prompt_tokens']:,}"
            m[f"lv_{host_tag}_{cid}_hit"] = f"{cell['cache_hit_ratio']*100:.1f}\\%"
            m[f"lv_{host_tag}_{cid}_wall"] = f"{cell['wall_s']:.1f}"
            m[f"lv_{host_tag}_{cid}_spt"] = f"{cell['wall_s'] / max(1, cell['total_turns']):.1f}"
            m[f"lv_{host_tag}_{cid}_tsmb"] = f"{cell['turn_snap_mb_used']:.1f}"
            m[f"lv_{host_tag}_{cid}_tshits"] = str(cell["turn_snap_hits"])

    # ------------------------------------------------------------------
    # 8. Needle-in-a-Haystack Retrieval (16K..128K across 3 Macs)
    # ------------------------------------------------------------------
    all_niah = niah_st + niah_m4 + niah_m1
    niah_completed = [r for r in all_niah if r["status"] == "ok"]
    niah_refused = [r for r in all_niah if r["status"] == "guardrail_refused"]
    if len(niah_completed) + len(niah_refused) != len(all_niah):
        raise SystemExit(
            f"FAIL-CLOSED: NIAH unexpected status count: ok={len(niah_completed)} refused={len(niah_refused)} total={len(all_niah)}"
        )
    for r in niah_completed:
        exp_key = r.get("passkey_expected")
        if not isinstance(exp_key, str) or not exp_key:
            raise SystemExit(f"FAIL-CLOSED: NIAH row missing passkey_expected: {r}")
        if r.get("stdout_bytes") != len(exp_key) + 1:
            raise SystemExit(
                f"FAIL-CLOSED: NIAH row stdout_bytes={r.get('stdout_bytes')} != len(passkey)+1 ({len(exp_key) + 1})"
            )
    niah_matched = [r for r in niah_completed if r.get("exact_match") is True]
    if len(niah_matched) != len(niah_completed):
        raise SystemExit(
            f"FAIL-CLOSED: NIAH exact match mismatch ({len(niah_matched)}/{len(niah_completed)} completed)"
        )
    m["niah_total_cells"] = str(len(all_niah))
    m["niah_completed_cells"] = str(len(niah_completed))
    m["niah_matched_cells"] = str(len(niah_matched))
    m["niah_refused_cells"] = str(len(niah_refused))

    def summarize_niah(prefix: str, rows: List[Dict[str, Any]], kv: str, pts: List[str]) -> None:
        sub_all = [r for r in rows if r["kv_mode"] == kv]
        sub_ok = [r for r in sub_all if r["status"] == "ok"]
        sub_hit = [r for r in sub_ok if r.get("exact_match") is True]
        m[f"niah_{prefix}_{kv}_tot"] = f"{len(sub_hit)}/{len(sub_ok)}"
        for pt in pts:
            cell_rows = [r for r in sub_all if r["bucket"] == pt]
            ok_rows = [r for r in cell_rows if r["status"] == "ok"]
            ref_rows = [r for r in cell_rows if r["status"] == "guardrail_refused"]
            if len(ok_rows) + len(ref_rows) != len(cell_rows):
                raise SystemExit(f"FAIL-CLOSED: NIAH {prefix}/{kv}/{pt} contains non-ok/non-refused row")
            hit_rows = [r for r in ok_rows if r.get("exact_match") is True]
            ref_n = len(ref_rows)
            tag = f"{len(hit_rows)}/{len(ok_rows)}" + (f" ({ref_n} ref.)" if ref_n else "")
            m[f"niah_{prefix}_{kv}_{pt}_hit"] = tag
            if ok_rows:
                m[f"niah_{prefix}_{kv}_{pt}_tok"] = f"{ok_rows[0]['prefill_tokens']:,}"
                m[f"niah_{prefix}_{kv}_{pt}_pre"] = f"{sum(r['prefill_tps'] for r in ok_rows)/len(ok_rows):.1f}"
                m[f"niah_{prefix}_{kv}_{pt}_dec"] = f"{sum(r['decode_tps'] for r in ok_rows)/len(ok_rows):.1f}"
                m[f"niah_{prefix}_{kv}_{pt}_peak_gib"] = f"{max(r['peak_footprint_mb'] for r in ok_rows)/1024.0:.2f}"

    summarize_niah("st", niah_st, "nvfp4", ["16k", "32k", "64k", "128k"])
    summarize_niah("st", niah_st, "f16", ["16k", "32k", "64k", "128k"])
    summarize_niah("m4", niah_m4, "nvfp4", ["32k", "64k", "128k"])
    summarize_niah("m1", niah_m1, "nvfp4", ["32k", "64k", "128k"])

    # ------------------------------------------------------------------
    # 9. Controlled Head-to-Head Comparison: qwen4-metal vs llama.cpp
    # ------------------------------------------------------------------
    llama_shas = {
        cmp_st_doc["host"]["llama_git_sha"],
        cmp_m4_doc["host"]["llama_git_sha"],
        cmp_m1_doc["host"]["llama_git_sha"],
    }
    if len(llama_shas) != 1:
        raise SystemExit(f"FAIL-CLOSED: mismatched llama_git_sha across comparison files: {llama_shas}")
    m["cmp_llama_sha"] = next(iter(llama_shas))

    for htag, rows, cfgs in [
        ("st", cmp_st, ["q4m_nvfp4_fnocache", "q4m_f16_fnocache", "llamacpp_mmap_f16", "llamacpp_nommap_f16"]),
        ("m4", cmp_m4, ["q4m_nvfp4_fnocache", "q4m_f16_fnocache", "llamacpp_mmap_f16"]),
        ("m1", cmp_m1, ["q4m_nvfp4_fnocache", "q4m_f16_fnocache", "llamacpp_mmap_f16"]),
    ]:
        for bkt in ("short", "30k", "128k"):
            for cfg in cfgs:
                r = find_one(rows, f"cmp_{htag}", config=cfg, bucket=bkt)
                if r["status"] == "ok":
                    m[f"cmp_{htag}_{cfg}_{bkt}_pre"] = f"{r['prefill_tps']:.1f}"
                    m[f"cmp_{htag}_{cfg}_{bkt}_dec"] = f"{r['decode_tps']:.1f}"
                    m[f"cmp_{htag}_{cfg}_{bkt}_rss_gib"] = f"{r['max_rss_mb'] / 1024.0:.2f}"
                    m[f"cmp_{htag}_{cfg}_{bkt}_peak_gib"] = f"{r['peak_footprint_mb'] / 1024.0:.2f}"
                    m[f"cmp_{htag}_{cfg}_{bkt}_swap"] = f"{int(r['swapouts_delta']):,}"
                elif r["status"] == "guardrail_refused":
                    m[f"cmp_{htag}_{cfg}_{bkt}_pre"] = "refused"
                    m[f"cmp_{htag}_{cfg}_{bkt}_dec"] = "refused"
                    m[f"cmp_{htag}_{cfg}_{bkt}_rss_gib"] = "refused"
                    m[f"cmp_{htag}_{cfg}_{bkt}_peak_gib"] = "refused"
                    m[f"cmp_{htag}_{cfg}_{bkt}_swap"] = f"{int(r.get('swapouts_delta', 0)):,}"
                else:
                    raise SystemExit(
                        f"FAIL-CLOSED: unexpected compare status {r.get('status')!r} on {htag}/{cfg}/{bkt}"
                    )

        # 128K decode retention % and RSS/peak savings of q4m_nvfp4 vs llamacpp_mmap_f16
        q128 = find_one(rows, f"cmp_{htag}_q128", config="q4m_nvfp4_fnocache", bucket="128k", status="ok")
        l128 = find_one(rows, f"cmp_{htag}_l128", config="llamacpp_mmap_f16", bucket="128k", status="ok")
        m[f"cmp_{htag}_128k_dec_pct"] = f"{100.0 * q128['decode_tps'] / l128['decode_tps']:.1f}\\%"
        m[f"cmp_{htag}_128k_mem_save_gib"] = f"{(l128['max_rss_mb'] - q128['peak_footprint_mb']) / 1024.0:.2f}"
        m[f"cmp_{htag}_128k_rss_save_gib"] = f"{(l128['max_rss_mb'] - q128['max_rss_mb']) / 1024.0:.2f}"
        if htag == "m4":
            qf128 = find_one(rows, "cmp_m4_qf128", config="q4m_f16_fnocache", bucket="128k", status="ok")
            m["cmp_m4_128k_f16_dec_pct"] = f"{100.0 * qf128['decode_tps'] / l128['decode_tps']:.1f}\\%"

    # Prefill ratios of llamacpp_mmap_f16 over q4m_nvfp4_fnocache across all lengths and 30K-128K
    all_pre_ratios: List[float] = []
    long_pre_ratios: List[float] = []
    for htag, rows in [("st", cmp_st), ("m4", cmp_m4), ("m1", cmp_m1)]:
        for bkt in ("short", "30k", "128k"):
            qr = find_one(rows, f"cmp_pr_q_{htag}_{bkt}", config="q4m_nvfp4_fnocache", bucket=bkt, status="ok")
            lr = find_one(rows, f"cmp_pr_l_{htag}_{bkt}", config="llamacpp_mmap_f16", bucket=bkt, status="ok")
            ratio = lr["prefill_tps"] / qr["prefill_tps"]
            all_pre_ratios.append(ratio)
            if bkt in ("30k", "128k"):
                long_pre_ratios.append(ratio)
            m[f"cmp_{htag}_{bkt}_pre_ratio"] = f"{ratio:.2f}$\\times$"
    m["cmp_pre_ratio_all_lo"] = f"{min(all_pre_ratios):.1f}$\\times$"
    m["cmp_pre_ratio_all_hi"] = f"{max(all_pre_ratios):.1f}$\\times$"
    m["cmp_pre_ratio_long_lo"] = f"{min(long_pre_ratios):.1f}$\\times$"
    m["cmp_pre_ratio_long_hi"] = f"{max(long_pre_ratios):.1f}$\\times$"

    # ------------------------------------------------------------------
    # Write paper/generated_metrics.tex
    # ------------------------------------------------------------------
    lines = [
        "% Auto-generated by paper/fill_tables.py from verified benchmarks/results/*.json.",
        "% Do not edit by hand; re-run `python3 paper/fill_tables.py`.",
        r"\makeatletter",
        r"\newcommand{\qdef}[2]{\@namedef{qm@#1}{#2}}",
        r"\newcommand{\qval}[1]{\@ifundefined{qm@#1}{\PackageError{qwen4}{Missing generated metric '#1'}{}}{\@nameuse{qm@#1}}}",
    ]
    for k in sorted(m.keys()):
        lines.append(f"\\qdef{{{k}}}{{{m[k]}}}")
    lines.append(r"\makeatother")
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Write machine-readable benchmarks/results/manifest.json
    # ------------------------------------------------------------------
    artifacts = {}
    for fname in (
        "studio_m3ultra.json",
        "studio_m3ultra.csv",
        "studio_m3ultra_niah.json",
        "studio_m3ultra_niah.csv",
        "macbook_m4pro.json",
        "macbook_m4pro.csv",
        "macbook_m4pro_niah.json",
        "macbook_m4pro_niah.csv",
        "macbook_m1max.json",
        "macbook_m1max.csv",
        "macbook_m1max_ppl.json",
        "macbook_m1max_ppl.csv",
        "macbook_m1max_niah.json",
        "macbook_m1max_niah.csv",
        "llamacpp_comparison_studio.json",
        "llamacpp_comparison_m4pro.json",
        "llamacpp_comparison_m1max.json",
        "agent_ablation_studio.json",
        "agent_ablation_m4pro.json",
    ):
        p = RES / fname
        entry: Dict[str, Any] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        if fname.endswith(".json"):
            doc = json.loads(p.read_text(encoding="utf-8"))
            entry["host"] = doc.get("host", {})
            if "rows" in doc:
                entry["row_count"] = len(doc["rows"])
        artifacts[fname] = entry

    manifest = {
        "schema_version": 2,
        "historical_archive": "benchmarks/results/archive_c16aab2/",
        "parity_summary": {
            "speculative_modes": len(all_spec),
            "speculative_non_baseline_modes": len(non_base_spec),
            "speculative_total_trials": sum(r["trials_count"] for r in all_spec),
            "speculative_non_baseline_trials": sum(r["trials_count"] for r in non_base_spec),
            "speculative_exact_non_baseline_modes": len(exact_nonbase),
            "speculative_code_refactor_all_exact": True,
            "speculative_m1max_all_exact": True,
            "niah_completed_cells": len(niah_completed),
            "niah_exact_match_cells": len(niah_matched),
            "niah_guardrail_refused_cells": len(niah_refused),
            "llamacpp_git_sha": m["cmp_llama_sha"],
            "fixed_transcript_hosts_exact_sha": ["studio-m3ultra", "macbook-m4pro"],
        },
        "reproduction_commands": {
            "studio_m3ultra": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf "
                "--ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf "
                "--mtp-model ~/qwen4-benchmarks/Qwen4-35B-A3B-OBLITERATED-MTP-Q4_K_M.gguf "
                "--ppl-file ~/qwen4-benchmarks/wikitext2_test.txt --profile studio --host-label studio-m3ultra "
                "--ctx-kv-modes nvfp4,f32 --exp ctx,kvram,longctx,ssd,ppl,longppl,spec "
                "--longctx-points 32k,64k,96k,128k --longctx-decode-tokens 32 "
                "--longppl-ctxs 4096,8192 --longppl-max-tokens 8192 --repeats 3 --out benchmarks/results/studio_m3ultra"
            ),
            "studio_m3ultra_niah": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf "
                "--profile studio --host-label studio-m3ultra --exp niah "
                "--niah-points 16k,32k,64k,128k --niah-depths 10,50,90 --niah-kv-modes nvfp4,f16 "
                "--out benchmarks/results/studio_m3ultra_niah"
            ),
            "macbook_m4pro": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf "
                "--profile macbook --host-label macbook-m4pro --exp ctx,kvram,longctx,ssd,spec "
                "--longctx-points 32k,64k,96k,128k --longctx-decode-tokens 32 --repeats 3 --out benchmarks/results/macbook_m4pro"
            ),
            "macbook_m4pro_niah": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf "
                "--profile macbook --host-label macbook-m4pro --exp niah "
                "--niah-points 32k,64k,128k --niah-depths 10,50,90 --niah-kv-modes nvfp4 "
                "--out benchmarks/results/macbook_m4pro_niah"
            ),
            "macbook_m1max": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf "
                "--ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf --profile m1-32gb --host-label macbook-m1max "
                "--max-ctx 32768 --exp ctx,kvram,longctx,ssd,spec --longctx-points 32k,64k,96k,128k "
                "--longctx-decode-tokens 32 --repeats 3 --out benchmarks/results/macbook_m1max"
            ),
            "macbook_m1max_ppl": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf "
                "--ple-gguf ~/qwen4-benchmarks/qwen4-obliterated-ple-Q8_0.gguf --ppl-file ~/qwen4-benchmarks/wikitext2_test.txt "
                "--profile m1-32gb --host-label macbook-m1max --max-ctx 8192 --exp ppl,longppl "
                "--ppl-ctx 2048 --ppl-max-tokens 4096 --longppl-ctxs 4096,8192 --longppl-max-tokens 8192 "
                "--out benchmarks/results/macbook_m1max_ppl"
            ),
            "macbook_m1max_niah": (
                "python3 benchmarks/run_suite.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-IQ4_XS.gguf "
                "--profile m1-32gb --host-label macbook-m1max --exp niah "
                "--niah-points 32k,64k,128k --niah-depths 10,50,90 --niah-kv-modes nvfp4 "
                "--out benchmarks/results/macbook_m1max_niah"
            ),
            "llamacpp_compare": (
                "python3 benchmarks/run_llamacpp_compare.py --q4m-bin ./build/qwen4-metal --llama-bin <llama-completion> "
                "--llama-git-sha f5b4584 --model <gguf> --profile <studio|macbook|m1-32gb> "
                "--host-label <studio-m3ultra|macbook-m4pro|macbook-m1max> --points short,30k,128k "
                "[--include-no-mmap on studio] --out benchmarks/results/llamacpp_comparison_<host>.json"
            ),
            "agent_ablation": (
                "python3 benchmarks/run_agent_ablation.py --model ~/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf "
                "--profile <studio|macbook> --host-label <studio-m3ultra|macbook-m4pro> --turns 10 "
                "--out benchmarks/results/agent_ablation_<host>.json"
            ),
        },
        "artifacts": artifacts,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS: validated 163 suite + {len(all_niah)} NIAH + {len(cmp_st)+len(cmp_m4)+len(cmp_m1)} compare rows + 2 ablations, "
        f"wrote {len(m)} macros to {OUT_TEX} and manifest to {OUT_MANIFEST}"
    )


if __name__ == "__main__":
    main()
