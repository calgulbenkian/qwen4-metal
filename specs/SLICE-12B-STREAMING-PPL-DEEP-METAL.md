# Slice 12B: Streaming Long-Window PPL, Working-Set Admission & Deep Metal/Engram Optimization

**Base commit:** `9e9f875` (`main`, post-Slice 12A)
**Branch:** `feature/s12b-streaming-ppl-deep-metal`
**Scope:** Ranks 6 and 8 from the holistic audit (streaming PPL, working-set admission & snapshot telemetry, Hyper-Connection fusion, GDN fusion & `dk=128` specialization, QSA radix selection + sparse selected-block FlashDecoding + combined K/V pack, persistent Engram worker pool + T2..T17 / prefill overlap, MTP sync FFN skip, cost-adaptive speculation stats/guard, and bounded `top_k` sampling).

## 0. Hard Invariants (Never Violate)

1. Zero external runtime dependencies: stock Apple Command Line Tools (`clang++ -std=c++20 -O3 -Wall -Wextra -Werror`, Metal, Foundation) and Python 3 stdlib only.
2. Zero `mmap` anywhere in production objects or `build/qwen4-metal` (`check-no-mmap` must pass).
3. Zero resident Engram RAM by default (`F_NOCACHE` + `pread` preserved; default `engram_cache_bytes == 0`; NO persistent decoded-row cache).
4. Keep ALL 6 existing pinned kernel inventory lists untouched in count and order (`metal_kernel_names()` [47], `metal_forward_kernel_names()` [24], `metal_perf_kernel_names()` [22], `metal_kv_kernel_names()` [5], `metal_opt_kernel_names()` [25], `metal_spec_kernel_names()` [4]). Register all new Slice 12B Metal kernels in a new 7th list `metal_s12b_kernel_names()` loaded by `MetalContext::init()`.
5. Keep all existing direct-tested kernels (`kernel_gdn_gates`, `kernel_index_select`, `kernel_qsa_attn*`, etc.) contract-identical so every prior test suite (`test_smoke`, `test_slice1`..`test_slice10`, `test_slice12a`, `test_q4m_agent.py`) passes with zero regressions.
6. Strictly `127.0.0.1` loopback, zero prompt/reply disk logging, zero disturbance to Studio Ollama.

---

## 1. Bounded Streaming Perplexity (`forward_scored`) (Rank 6a)

- In `src/qwen4_model.hpp` and `src/qwen4_model.mm`:
  - Add:
    ```cpp
    using ScoreBatchFn = std::function<bool(const float* logits, uint32_t count, std::string* err)>;
    bool forward_scored(std::span<const int32_t> tokens, const ScoreBatchFn& on_batch, std::string* err,
                        const std::function<bool()>& cancel_check = {});
    ```
  - Validate `is_loaded`, `state_ok`, `!verify_pending`, non-empty `tokens`, `on_batch != nullptr`, `n_past + tokens.size() <= opt.max_ctx`, and every token ID in `[0, n_vocab)` before touching GPU state.
  - Allocate ONE bounded host microbatch logits vector of size `min(T, ub) * n_vocab` floats (reused across all microbatches in the call; ~242.5 MiB at `ub=256`, `V=248320` instead of 30.31 GiB at 32K or 121.25 GiB at 128K!) and ONE reusable Metal output buffer `lbuf_batch` of `min(T, ub) * n_vocab * 4` bytes (reused across all microbatches instead of reallocating every chunk).
  - For each microbatch `c`: check `cancel_check`, run `forward_chunk(..., ForwardMode::AllLogits, ...)`, copy `c * n_vocab` floats into the single reusable host buffer, invoke `on_batch(host_buf.data(), c, err)`. If `on_batch` returns false, mark `state_ok = false` if `t0 > 0` (or after committed chunk) and fail closed.
- Update `run_ppl()` in `src/main.mm`:
  - Replace the monolithic `eng.forward(..., &logits, &err, true)` call with `eng.forward_scored(...)`, scoring each microbatch inline using the exact existing FP64 log-sum-exp reduction, target token order, `ppl_stride` overlap skipping (`target < next_target`), OOV target rejection, and non-finite checks.
  - Output line format (`ppl: tokens=... scored=... nll=... ppl=... prefill_tok_s=... kv=... engram=... elapsed_s=...`) remains identical.
  - Preserve `eng.forward(..., all_logits=true)` for existing tests.

---

## 2. Full Working-Set Admission Estimate & Snapshot Eligibility Telemetry (Rank 6b)

### 2.1 Pre-Load Working-Set Admission (`src/qwen4_model.hpp`, `src/qwen4_model.mm`)

- Add `struct WorkingSetEstimate` in `src/qwen4_model.hpp`:
  ```cpp
  struct WorkingSetEstimate {
      uint64_t weights_bytes = 0;         // GPU-resident base weights (excluding Engram)
      uint64_t kv_state_bytes = 0;        // QSA KV + idx_pool + idx_tail + GDN + PLE state
      uint64_t mtp_bytes = 0;             // optional MTP weights + MTP KV/state
      uint64_t spec_cache_bytes = 0;      // VerifyStepCache + vbuf + hid_gpu
      uint64_t scratch_arena_bytes = 0;   // persistent lbuf + persistent decode arena
      uint64_t peak_prefill_extra = 0;    // peak batch_arena delta + 1 QSA score/mask pair at max_ctx
      uint64_t resident_gpu_bytes = 0;    // sum of persistent GPU buffers
      uint64_t peak_gpu_bytes = 0;        // resident_gpu_bytes + peak_prefill_extra
  };
  bool estimate_working_set(const GGUFModel& model, const EngineOptions& opt, WorkingSetEstimate* out,
                            std::string* err);
  ```
- Expose `uint64_t spec_cache_bytes() const;` and `const WorkingSetEstimate& working_set() const;` on `Qwen4Engine`.
- Inside `Qwen4Engine::Impl::load()`:
  - After opening `model` and loading `hp`, compute `WorkingSetEstimate est` BEFORE uploading weights.
  - Enforce `opt.max_gpu_bytes` preflight: if `opt.max_gpu_bytes > 0 && est.resident_gpu_bytes > opt.max_gpu_bytes`, fail fast with a clear message naming `resident_gpu_bytes` and `max_gpu_bytes` (so oversized configs like 128K + K8 fail immediately before uploading 20 GiB of weights).
  - Note: for `min_free_ram_bytes`, keep the existing incremental `check_host_ram_floor` on `init`, `upload_tensor`, `alloc`, `reserve_scratch_arena`, and `use_batch_arena` (do NOT reject a load up-front purely because macOS holds clean reclaimable active file cache that evicts smoothly during tensor uploads; DO check `est.resident_gpu_bytes` against `max_gpu_bytes` and check `est.spec_cache_bytes` / `est.scratch_arena_bytes` clearly, while enforcing `check_host_ram_floor` at every allocation!). Wait: if `opt.min_free_ram_bytes > 0`, ALSO check `ctx.check_host_ram_floor(est.spec_cache_bytes + est.scratch_arena_bytes, "load_post_weights", err)` before allocating post-weight buffers so post-weight exhaustion fails cleanly!

### 2.2 Snapshot Eligibility & Host RAM Telemetry (`src/server.cpp`)

- Expose in `GET /health`:
  - `host_available_ram_bytes`, `host_free_unused_bytes`, `host_reclaimable_bytes` (live from `host_ram_info()` or server's injectable `ram_probe` when set)
  - `spec_cache_bytes` (from `eng.spec_cache_bytes()` when loaded, 0 unloaded)
  - `prefix_snap_tokens`, `prefix_snap_bytes`, `prefix_snap_hits`, `prefix_snap_skips_cap`, `prefix_snap_skips_ram`
  - `turn_snap_tokens`, `turn_snap_bytes`, `turn_snap_max_host_bytes`, `turn_snap_hits`, `turn_snap_skips_cap`, `turn_snap_skips_ram`
- In `/v1/chat/completions` `usage.prompt_tokens_details` (alongside existing `cached_tokens`):
  - Add `snapshot_status` (`"live_extend"` | `"turn_snap_hit"` | `"prefix_snap_hit"` | `"full_prefill"`) and `turn_snap_saved` (`bool`) / `turn_snap_skip_reason` (`"none"` | `"cap"` | `"ram"` | `"ineligible"`).
- Track exact hit/skip counters atomically in `Server::Impl` whenever `prefix_snap` or `turn_snap` hits or is skipped due to byte cap or host RAM floor!

---

## 3. Deep Metal Kernel Optimizations (Rank 8a, 8b, 8c)

Register ALL new kernels in `metal_s12b_kernel_names()` (`src/metal_shaders.hpp`, `src/metal_shaders.cpp`), leaving the 6 existing lists untouched:

### 3.1 Fused Hyper-Connection Post-Projection (`kernel_hc_post_proj`) (Rank 8a)

- Replaces 5 serial dispatches on the merged `hc_mix` path (`slice lo` + `slice inj` + `scale inj` + `scale lo` + `silu lo`) with **1 dispatch**:
  - Inputs: `di` (`[lr + hc, T]`), `lo` (`[lr, T]`), `inj` (`[hc, T]`, may bind dummy/same buffer when `want_inj == 0`), inline params `{lr, hc, T, want_inj, inv_hc}`.
  - For `idx < lr`: `v = di[t * (lr + hc) + idx] * inv_hc; lo[t * lr + idx] = v / (1.0f + precise::exp(-v));`
  - For `want_inj != 0 && idx >= lr && idx < lr + hc`: `inj[t * hc + (idx - lr)] = di[t * (lr + hc) + idx] * inv_hc;`
- Eliminates up to **320 dispatches per token** across 80 merged HC mixers.
- Preserve exact separate-weight fallback (`!merged`) and head mixer (`!want_inj`) behavior.

### 3.2 Fused GDN Output Norm + Sigmoid Gate & `dk=128` Specialization (Rank 8b)

- **`kernel_rms_norm_sigmoid_mul`:** Fuses `rms_norm(o, w.norm, dv, dv, H * T, eps)` and `sigmoid_mul(o, z, vdT)` in `mtl::gdn_forward()` into **1 dispatch**, removing **30 dispatches per forward pass** across the 30 DeltaNet layers. Preserves FP32 threadgroup reduction order and `precise::exp(-z)` sigmoid gating.
- **`kernel_gdn_recurrence_dk128` & `kernel_gdn_recurrence_snap_dk128`:** Register-tight specialization for production `dk == 128` (4 `float` state elements per SIMD lane instead of 8, computing `decay = precise::exp(g)` cleanly in FP32 with half the register pressure!). Dispatched automatically in `mtl::gdn_forward()` when `d.head_k_dim == 128` (retaining generic `kernel_gdn_recurrence` / `kernel_gdn_recurrence_snap` for all other `dk`).

### 3.3 QSA 4-Stage Radix Selection + Compacted Sparse FlashDecoding + Combined K/V Pack (Rank 8c)

- **`kernel_index_select_compact`:**
  - Runs an exact 4-stage 8-bit radix histogram threshold selection over the `score_key` uint32 transformation (4 passes instead of 32 binary-search passes — 8x fewer score scans!), preserving exact non-finite handling and deterministic lower-index tie break!
  - Outputs:
    - `selected_blocks[T, budget]` (`uint32_t`, ascending selected block IDs per query token)
    - `selected_counts[T]` (`uint32_t`, number of valid selected blocks `<= budget`)
    - Optional `mask[T, nb]` (`float`, written when `write_mask != 0` so callers requesting explicit `out_mask` get exact parity!).
- **`kernel_qsa_attn_sparse`, `kernel_qsa_attn_f16_sparse`, `kernel_qsa_attn_nvfp4_sparse`:**
  - 8-SIMD-group FlashDecoding kernel that traverses ONLY the `selected_counts[t]` blocks in `selected_blocks[t, :]` (each block = `R` tokens, typically 4 -> at most 2,048 tokens even at 128K context!) PLUS the trailing incomplete block `[nb * R, pos]` (`< R` tokens), instead of scanning all `0..pos` positions (**16x fewer candidates at 32K, 64x fewer at 128K**)!
  - Preserves `precise::exp`, Safe math mode, online softmax merge across 8 SIMD-groups, and exact handling of empty SIMD-groups and `pos < 7`.
  - Dispatched in `mtl::qsa_forward()` whenever `d.indexer() && nb > d.budget()` (using reusable batch scratch slots for `selected_blocks` and `selected_counts`, saving even more memory alongside the 1-pair score buffer!).
- **`kernel_kv_pack_pair_f16` & `kernel_kv_pack_pair_nvfp4`:**
  - Combined K/V packing dispatch for compact KV caches (`F16` and `NVFP4`), packing both `k_tmp` and `vsrc` in a single dispatch (**10 fewer launches per full forward pass**), preserving exact zero/nonfinite/underflow/saturation/padding handling!

---

## 4. Persistent Engram Worker Pool & T2..T17 / Prefill Overlap (Rank 8d)

- **Strict 0 MiB Engram RAM preserved:** Default `engram_cache_bytes == 0`. Never add a persistent decoded-row cache.
- **Persistent worker pool in `EngramTable` (`src/engram.hpp`, `src/engram.cpp`):**
  - Own a bounded worker pool (up to `min(kEngramMaxGatherThreads, hardware_concurrency)`) lazily created on first multi-worker or async gather and cleanly joined/destroyed in `close()` / destructor.
  - Each worker holds its own persistent transient raw `row_buf` (`row_bytes_`), eliminating per-token `std::thread` spawn/join overhead and per-call heap vector allocations!
  - Expose an async job API (`GatherTicket` / `submit_gather(...)` / `wait_gather(...)`) so `Qwen4Engine` can submit Engram gathers directly into Metal shared staging memory (`emb[s]->data()`) without an intermediate CPU `ple_emb` vector copy!
- **Extend overlap beyond `T == 1` (`src/qwen4_model.mm`):**
  - Overlap Engram gathers across layer 0 NOT ONLY for `T == 1` decode, but ALSO for `T == 2..17` (MTP & N-gram speculative verification bursts!) whenever `opt.overlap_engram_prefetch` is enabled and layer 0 has no PLE!
  - In multi-microbatch prefill (`Qwen4Engine::forward`, `forward_state`, `forward_scored`), overlap prefetching microbatch `k + 1`'s Engram rows on the worker pool while the GPU executes microbatch `k` (using exact predecessor-EOS history computed deterministically from the known prompt token slice, and properly joining/canceling on any error or cancellation!).
- **Uncached `F_NOCACHE` consistency (`src/gguf.cpp`, `src/engram.cpp`):**
  - Apply `F_NOCACHE` on `EngramTable`'s optional scale descriptor as well as the main data descriptor, and ensure `GGUFModel` metadata reader opens with `F_NOCACHE` (or small bounded header reads without polluting page cache on large shard opens).

---

## 5. MTP Sync Fast Path, Cost-Adaptive Speculation & Bounded `top_k` Sampling (Rank 8e)

1. **Skip wasted MTP FFN work during `mtp_sync()` (`src/qwen4_model.mm`):**
   - In `mtp_run()`: when `logits_out == nullptr && prev_out == nullptr` (cache-sync only), stop right after `qsa_forward()` writes the MTP K/V and indexer state — skip `hc_post_combine`, `hc_ffn`, `mtp_ffn`, and final `hc_post_combine`!
   - Verify bit-identical MTP draft logits and rollback state compared to running the full MTP block.
2. **Accurate committed-token accounting & measured-cost adaptive speculation (`src/speculative.hpp`):**
   - Extend `SpecStats` (keeping `drafted`, `accepted`, `verify_steps`, `ngram_steps`, `mtp_steps` backward-compatible!) with:
     - `uint64_t verified_accepted = 0;`
     - `uint64_t committed_accepted = 0;` (incremented by exact `keep` AFTER `on_token` stop/cancel truncation!)
     - `uint64_t bonus_tokens = 0;`
     - `uint64_t rejected = 0;`
     - `double draft_ms = 0.0, verify_ms = 0.0, single_ms = 0.0;`
   - In `SpecConfig`, add `bool cost_adaptive = true;` (default on when `adaptive_ngram` is on; `SpecConfig{k, 0}` and `SpecConfig{k, 0, false}` keep exact source compatibility).
   - Track rolling EWMA `ms_per_tok` for single-token decode vs `C_spec = (draft_ms + verify_ms) / (1 + keep)` for speculative steps; after a minimum sample count (`>= 6` steps), if `C_spec > 1.05 * single_ms_per_tok`, apply cooldown / step down `ng_k` with hysteresis and periodic probe exploration so wall-clock slowdowns self-correct even when acceptance > 0!
3. **Bounded `top_k` sampling fast path (`src/sampler.cpp`):**
   - When `p_.top_k > 0 && static_cast<size_t>(p_.top_k) < logits.size()`:
     - Single linear scan validating every logit is finite while maintaining the top-`top_k` `(logit, id)` candidates (ties broken by lowest token ID).
     - Compute `std::exp` ONLY over the `top_k` selected candidates (exact mathematical equivalence to full-vocab softmax + top-k renormalization because `1/Z` cancels out!).
     - Keep full-vocab path for `top_k == 0 || top_k >= logits.size()`.

---

## 6. Verification Requirements (`tests/test_slice12b.mm`)

Add `TEST_SLICE12B := $(BUILD_DIR)/test_slice12b` to `Makefile` (run in `make test`) covering:
1. **Kernel inventory:** All 6 legacy lists unchanged in size and contents; `metal_s12b_kernel_names()` compiled and disjoint.
2. **Streaming `forward_scored` + `--ppl`:** Exact FP64 parity vs `forward(..., all_logits=true)` across multiple microbatch sizes (`ub=3, 7, 16`), sliding `ppl_stride`, OOV target fail-closed, mid-window cancellation, and bounded host/GPU buffer reuse (proving host allocation stays `O(ub * V)`, NOT `O(window * V)`).
3. **Working-set admission & `/health` + `prompt_tokens_details` telemetry:** `estimate_working_set()` accurately predicts resident GPU bytes (within allocator rounding), fails fast when exceeding `max_gpu_bytes` before uploading weights; `/health` reports `host_available_ram_bytes`, `spec_cache_bytes`, and exact `prefix_snap_*` / `turn_snap_*` hit/skip-cap/skip-ram counters.
4. **`kernel_hc_post_proj`:** Exact parity (max abs err `<= 1e-6` or bit-identical) vs legacy 5-dispatch path for both `want_inj=true` and `want_inj=false`, `T=1, 4, 17, 64`.
5. **`kernel_rms_norm_sigmoid_mul` & `dk=128` GDN recurrence (+ snap):** Exact parity (`<= 1e-6`) vs legacy separate `rms_norm` + `sigmoid_mul` and generic `kernel_gdn_recurrence` / `snap` across `T=1, 3, 16`.
6. **QSA 4-stage radix `kernel_index_select_compact` + sparse FlashDecoding (`F32`, `F16`, `NVFP4`) + combined `kernel_kv_pack_pair_*`:**
   - Exact selected block set and exact tie-breaking (including equal scores, negative scores, non-finite scores, `nb > budget`, and tail alignments `0..3`) vs legacy `kernel_index_select` + dense `kernel_qsa_attn*`!
   - Combined K/V pack matches separate K and V pack bit-for-bit (`F16` and `NVFP4`).
7. **Persistent Engram worker pool & T2..T17 / prefill overlap:** Bit-identical PLE embeddings vs serial gather, zero persistent row cache (`cache_bytes == 0`), clean error propagation and shutdown under repeated gather/overlap cycles (`T=1, 2, 3, 5, 16` + multi-chunk prefill).
8. **MTP sync fast path:** Bit-identical MTP draft logits and rollback state when `mtp_sync` skips post-QSA FFN work.
9. **Cost-adaptive speculation stats & bounded `top_k` sampling:**
   - `committed_accepted` accurately reflects `keep` after stop/cancel truncation (never over-counted); greedy 0-diff parity preserved.
   - Bounded `top_k` `sampler_candidates()` matches full-vocab reference probabilities within `1e-12` across `top_k = 1, 5, 40, 200`, equal-logit ties, `top_p`, `min_p`, and still rejects a non-finite logit anywhere in the vocabulary (even outside top-k!).
10. `make clean && make && make test` exits 0 with zero compiler warnings and `check-no-mmap` passes across all production objects and `build/qwen4-metal`.
