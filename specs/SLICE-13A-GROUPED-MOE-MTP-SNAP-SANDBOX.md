# Slice 13A: Grouped MoE Prefill, Specialized Router, MTP Snapshot Preservation, and Broker Seatbelt Sandbox

**Target repository:** `calgulbenkian/qwen4-metal` (`/Users/caloustemain/qwen4-metal`)  
**Branch:** `feature/s13a-grouped-moe-mtp-snap-sandbox` (branched from `main` @ `12798ae`)  
**Scope:** Engine Metal prefill/MoE compute optimizations, IQ4_XS LUT ablation harness, `blk.40` MTP state preservation across `turn_snap` snapshots, configurable `--turn-snap-max-tokens`, and macOS `sandbox-exec` verification isolation in `tools/q4m_broker.py` + `tools/q4m_agent.py`.

---

## 0. Hard Invariants (Non-Negotiable)

1. **Zero external runtime dependencies:** Stock Command Line Tools C++20 / Objective-C++ / Metal (`/usr/bin/clang++ -std=c++20 -O3 -Wall -Wextra -Werror`), stdlib Python 3.9+ in `tools/`. No third-party libraries, no `cmake`, no Xcode required.
2. **Zero `mmap`:** `make check-no-mmap` and `make check-headers` must pass across every production object and final binary.
3. **Host safety:** Never disturb Mac Studio Ollama (`127.0.0.1:11434`), never lower Studio's locked 16 GiB RAM floor, and keep `F_NOCACHE` 0 MiB persistent Engram RAM default intact.
4. **Zero regressions:** All existing suites (`test_smoke`, `test_slice1` through `test_slice12c`, `test-agent`, `app`, `test-app`) plus new `test_slice13a` must pass with zero compiler warnings.

---

## 1. GPU-Side Grouped MoE Prefill (`mul_mat_id` + `moe_ffn_forward`)

### Problem
During multi-token prefill (`T=128` or `T=256`, `k=8`, `n_expert=256`), `kernel_mul_rows_id` launches `k * T = 1024..2048` independent `(token, expert_slot)` pairs using `rows_dot<FMT, MM_NR, 1>`. Because `2048 / 256 = 8` pairs land on the same expert on average, every active expert's weight matrix is streamed from unified memory and dequantized up to 8 times per layer across 40 MoE layers.

### Design
1. **GPU grouping prep kernel (`kernel_moe_group_pairs`):**
   - Single threadgroup of 256 threads, zero CPU synchronization, operating inside the active Metal command encoder.
   - Inputs: `ids[pairs]` (`pairs = k * T`, `n_expert <= 1024`).
   - Counts pairs per expert `e in [0, n_expert)`, routing any invalid `e >= n_expert` into a dedicated invalid bucket `n_expert` so invalid expert IDs fail loud with `NAN` identically to `kernel_mul_rows_id`.
   - Computes prefix offsets and builds:
     - `group_pairs[pairs]` (`uint32_t`): original `pair` indices grouped by bucket in deterministic ascending `pair` order.
     - `tile_desc[max_tiles]` (`struct MoeTileDesc { uint32_t expert; uint32_t start; uint32_t count; uint32_t _pad; }`): contiguous tiles of up to `MOE_GRP_TT = 8` pairs sharing one expert (or `0xFFFFFFFFu` for the invalid bucket).
     - `tile_meta[1]` (`uint32_t`): exact `total_tiles` written.
   - Tight mathematical upper bound on tile count (no indirect dispatch needed):
     `max_tiles = min(pairs, (pairs + (n_expert + 1) * (MOE_GRP_TT - 1)) / MOE_GRP_TT)`.
2. **Grouped indexed matmul kernel (`kernel_mul_rows_id_grp<FMT, MM_NR, MOE_GRP_TT>`):**
   - Instantiated as `mul_mm_id_grp_<sfx>` for all 11 weight formats (`f32, f16, bf16, q4_0, q5_0, q8_0, q4_k, q5_k, q6_k, iq4_nl, iq4_xs`).
   - Grid: `{ceil_div(out_dim, kMetalMmRowsPerTG / split), max_tiles, 1}`; early-exits when `tgid.y >= tile_meta[0]`.
   - If `tile.expert >= p.n_expert`, writes `NAN` for every `pair` in the tile to `y[pair * out_dim + row]`.
   - Otherwise loads `nt = tile.count` (`1..8`) pair indices and input row indices `xi[t] = broadcast_x ? pair[t] / k : pair[t]`, executes `rows_dot_indexed<FMT, MM_NR, MOE_GRP_TT>` decoding each 16-element weight chunk `w[NR][16]` **once** for all `nt` pairs in the tile, reduces identically via `simd_sum` / `split_reduce`, and scatters outputs directly to `y[ulong(pair[t]) * out_dim + row]`.
   - **Exactness contract:** Identical `unit_w<FMT>`, `dot16`, `split_reduce`, and chunk traversal order as `mul_mm_id` -> bit-identical FP32 output (0.0 ULP difference).
3. **Activation threshold and layer reuse:**
   - Expose an internal pre-grouped helper so `moe_ffn_forward` executes `kernel_moe_group_pairs` **once** per MoE layer when `T >= kMoeGroupMinT` (`64`, the first measured win on Studio M3 Ultra and M4 Pro: `1.18x` / `1.24x` at `T=64`, `1.54x` / `1.59x` / `1.20x` at `T=128`, and `1.75x` / `1.80x` / `1.48x` at `T=256` across M3 Ultra, M4 Pro, and M1 Max) and reuses the descriptor across `gate_up_exps` (or `gate_exps` + `up_exps`) and `down_exps`.
   - Keep `T == 1` decode and small `2 <= T < kMoeGroupMinT` speculative verification bursts on the existing `mul_mv_id_*` / `mul_mm_id_*` kernels so small bursts pay zero grouping overhead.
   - Ensure `estimate_working_set()` / pre-load scratch admission accounts for the grouped scratch buffers (~16 KiB at `T=256`, zero violation of `test_slice12b` admission bounds).

---

## 2. Specialized Top-k MoE Router + Benchmarked Fused Gate/Up SwiGLU

1. **Specialized `kernel_moe_router_topk`:**
   - Remove the redundant full-`n_expert` `exp(l[e] - mx)` sum pass (`sum` cancels algebraically when top-`k` probabilities are renormalized by `topsum`).
   - Keep the full `n_expert` NaN check (`bad = isnan(v)` -> poison `ids = 0xFFFFFFFFu`, `weights = NAN`), identical `k`-round argmax with lower-index tie-breaking (`v > bv || (v == bv && e < bi)`), and max-shifted `precise::exp(sel_l[r] - mx_sel)` normalized over the `k` selected experts only.
   - Verify exact expert IDs and `<= 1e-6` weight parity across edge cases (ties, NaN, `k=1`, `k=8`, `n_expert=256`, large negative logits, `±inf`).
2. **Fused MoE Gate/Up + SwiGLU Epilogue (gated on measurement):**
   - Prototype a paired-row fused `gate_up_exps` + `silu(gate) * up` epilogue (writing `h[pair * n_ff + r]` directly without materializing the `2 * n_ff * k * T` `gu` buffer or launching `kernel_swiglu_split`).
   - Benchmark unfused vs fused on Studio M3 Ultra (`T=1, 4, 16, 128, 256`, production `Q4_K_M` / `Q6_K` dimensions). Enable fused path ONLY for the regimes (`T == 1` and/or `T >= kMoeGroupMinT`) where parity is `<= 1e-5` AND measured latency is equal or faster with zero regression.

---

## 3. IQ4_XS LUT Ablation Harness (Measure Before Rewriting)

- Add a self-contained microbenchmark (`tests/test_slice13a.mm` optional ablation mode triggered by `Q4M_BENCH_IQ4XS=1` or a dedicated Makefile target `bench-iq4xs`) comparing:
  1. `constant float kvalues_iq4nl[16]` (current baseline)
  2. `threadgroup float` 16-entry LUT (loaded once per threadgroup + single barrier)
  3. SIMD-lane shuffle LUT (`simd_shuffle(lut_lane, nibble)`)
- Benchmark across production `n_embd=2048`, `n_ff=512`, `out_dim=1024/2048` shapes at `T=1, 4, 16, 128` on M3 Ultra, M4 Pro, and M1 Max.
- **Measured 3-Mac decision:** Threadgroup-local 16-entry LUT wins at `T=1` decode on all three hosts (`-9.4%` / `-3.5%` on M1 Max, `-2.2%` / `-0.2%` on M4 Pro, `-1.4%` / `-0.1%` on M3 Ultra), whereas `constant` LUT wins at `T=128` prefill on all three hosts and `simd_shuffle` is ~2x to 3x slower everywhere. Enable threadgroup-local LUT exclusively on `T=1` `mul_mv_iq4_xs` and `mul_mv_id_iq4_xs` (bit-identical to `constant` LUT) and retain `constant` LUT on all multi-token kernels.

---

## 4. Preserve `blk.40` MTP State in `EngineSnapshot` + `--turn-snap-max-tokens`

1. **MTP snapshot state (`src/qwen4_model.hpp`, `src/qwen4_model.mm`):**
   - Extend `EngineSnapshot` with:
     - `bool has_mtp = false;`
     - `uint32_t mtp_n = 0;`
     - `std::vector<int32_t> mtp_pend_tok;`
     - `std::vector<float> mtp_pend_h;`
     - `std::vector<float> mtp_data;` (FP32 MTP QSA segments: `k`/`v`/`idx_pool` for F32, plus `idx_tail`)
     - `std::vector<uint8_t> mtp_kv_bytes;` (compact F16/NVFP4 MTP `k`/`v`/`idx_pool`)
   - Update `EngineSnapshot::host_bytes()` and `EngineSnapshot::clear()` to include all MTP vectors.
   - Include `mtp_loaded` and MTP QSA geometry/kv_type in `fingerprint()` so MTP and non-MTP snapshots never cross-restore.
   - In `save_snapshot()`: when `mtp_loaded`, fail closed if `!mtp_ok`; copy committed MTP rows `[0, mtp_n)` from `mtp.qsa_cache` (using the same segment logic as base QSA layers) plus `mtp_n`, `mtp_pend_tok`, `mtp_pend_h`.
   - In `estimate_snapshot_bytes(uint32_t np)`: when `mtp_loaded`, add the MTP QSA state bytes for `np` plus conservative pending hidden-state bytes so admission and `/api/tokenize` never underestimate.
   - In `restore_snapshot()`: strictly validate `has_mtp == mtp_loaded`, `mtp_n <= snap.n_past`, `mtp_n + mtp_pend_tok.size() == snap.n_past` (when `snap.n_past > 0`), `mtp_pend_h.size() == mtp_pend_tok.size() * C`, and exact byte lengths of `mtp_data` / `mtp_kv_bytes`. Zero `[snap.mtp_n, old_mtp_cursor)` (or full `mtp.qsa_cache.reset()` when `!state_ok || !mtp_ok`), restore buffers and host vectors, set `mtp_n = mtp_cursor = snap.mtp_n`, `mtp_ok = true`.
2. **Configurable `--turn-snap-max-tokens` (`src/server.hpp`, `src/server.cpp`, `src/main.mm`):**
   - Add `inline constexpr size_t kTurnSnapMaxTokensLimit = 32768;` and `size_t turn_snap_max_tokens = kTurnSnapMaxTokens;` (default `16384`) to `ServerOptions`.
   - Add CLI flag `--turn-snap-max-tokens N` (valid range `64..32768`, `--serve` only).
   - Use `opt.turn_snap_max_tokens` for `turn_snap` capture and `/api/tokenize` eligibility, and expose `"turn_snap_max_tokens"` in `/health` and `/api/tokenize`.

---

## 5. macOS Seatbelt (`sandbox-exec`) Verification Isolation (`tools/q4m_broker.py`, `tools/q4m_agent.py`)

1. Add `sandbox: bool = False` to `WorkspaceBroker.__init__` and `--sandbox` flag to `tools/q4m_agent.py`.
2. When `sandbox=True`:
   - Fail closed unless `sys.platform == "darwin"` and `/usr/bin/sandbox-exec` is an executable file.
   - Canonicalize `workspace_root`, per-command `tmp`, and real user home (`os.path.realpath`). Reject any path containing NUL or ASCII control characters (`< 0x20` or `0x7f`), and safely escape `\` and `"` when building SBPL string literals.
   - Pass an inline SBPL profile via `-p` (zero disk artifacts, zero prompts/secrets in profile) enforcing:
     - `(deny network*)` (blocks all outbound and loopback sockets from verification commands)
     - `(deny file-write*)` with explicit `(allow file-write* (subpath <workspace>) (subpath <tmp>) (literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper"))`
     - `(deny file-read* ...)` for credential paths under real user home (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config/gh`, `~/.netrc`, `~/Library/Keychains`).
   - Run `["/usr/bin/sandbox-exec", "-p", profile, *argv]` (or `.../bin/sh -c <cmd>` when `shell=True`).
   - Record `"sandbox": bool` in run report JSON and `run.started` / `run.finished` events.

---

## 6. Verification Plan (`tests/test_slice13a.mm`, `tests/test_q4m_broker.py`, `tests/test_q4m_agent.py`)

1. **`tests/test_slice13a.mm`** (wired into `Makefile` `make test`):
   - Grouped MoE `mul_mat_id` parity vs ungrouped `mul_mm_id` across all 11 weight formats, skewed/uniform/single-expert routing, `broadcast_x` true/false, `T=1, 7, 16, 32, 64, 128, 256`, and invalid expert IDs (`>= n_expert` -> `NAN`).
   - Specialized `moe_router_topk` parity vs FP64 reference (ties, NaN poison, `k=1`, `k=8`, `n_expert=256`, large negative logits).
   - Full `moe_ffn_forward` parity (including fused SwiGLU if enabled).
   - MTP `EngineSnapshot` roundtrip on synthetic MTP fixture across `f32`, `f16`, and `nvfp4`: save snapshot -> diverge on another branch -> restore -> verify `mtp_draft()` produces bit-identical logits/tokens vs un-interrupted baseline; also verify `estimate_snapshot_bytes()` >= actual `host_bytes()` and fingerprint mismatch rejection between MTP and non-MTP engines.
   - `--turn-snap-max-tokens` CLI validation, `/health` reporting, and `/api/tokenize` `turn_snap_eligible` boundary tests.
2. **`tests/test_q4m_broker.py` & `tests/test_q4m_agent.py`:**
   - Sandboxed `unittest` succeeds inside workspace and `TMPDIR`.
   - Sandboxed process attempting to write outside workspace fails with `PermissionError`.
   - Sandboxed process attempting outbound TCP socket connect fails with `PermissionError` / `OSError`.
   - Sandboxed process attempting to read `~/.ssh` fails with `PermissionError` (tested safely against real home or mocked policy verification).
   - Control-character path rejection fails closed.
3. Full `make clean && make && make test` passes with zero warnings on Mac Studio M3 Ultra.
