# SLICE 10 — Lossless Hybrid Speculative Decoding (Zero-RAM N-Gram Burst + Optional MTP `blk.40` Drafting) with Zero-Replay Hybrid GDN/QSA Rollback

Binding specification for PR #11 (`feature/s10-speculative-decode`, branching from `main` @ `b2f8185`).

## 1. Purpose & Motivation

Single-token autoregressive decode of `Qwen4-35B-A3B` is memory-bandwidth-bound (`2.25–2.74 GB` active weights read per token), so verifying a burst of `T = K + 1` tokens (`K = 1..8`) in one batched Metal forward pass costs nearly the same latency as decoding 1 token (~19 ms vs ~18 ms on M3 Ultra).

However, `Qwen4-35B-A3B` is a **hybrid recurrent-attention architecture** (`30 Gated DeltaNet + 1 PLE rolling conv + 10 QSA`): unlike pure Transformers, GDN updates its `[32 × 128 × 128]` recurrent matrix `M` and 4-tap conv history in place at every token, so rejecting a suffix of draft tokens cannot simply truncate `n_past`.

Slice 10 solves this cleanly with **Zero-Replay Per-Step Hybrid State Rollback** and **mathematically lossless speculative decoding**:
1. **Zero-Replay Per-Step Verify Rollback (`VerifyStepCache`):** During `forward_verify(tokens[0..K])`, each GDN/PLE layer writes its intermediate post-step recurrent state for `t = 0..K-1` directly from registers (`~64.3 MB × K` unified GPU buffers, allocated **only** when speculative decoding is enabled — **0 bytes** when off!), and each QSA layer saves its tiny `(old_tail + T) × idx_dim` `idx_chunk` (`~4 KB/layer`). Rolling back to ANY acceptance count `a ∈ [0, K]` is a single O(1) `memcpy` (`< 0.25 ms`, **zero replay forward passes ever!**).
2. **Zero-RAM N-Gram / Suffix-Tree Burst Drafter (`--spec-ngram K`):** Works on **ANY unmodified GGUF** (including `OBLITERATED.i1-Q4_K_M` and `i1-IQ4_XS`) at **0 MB extra weight RAM** and `< 10 µs` CPU time by matching the longest recent suffix (`len = min(8, n)` down to `3`) in the sequence history.
3. **Optional Learned MTP (`blk.40`) Draft Module (`--spec-mtp K`):** When `nextn_predict_layers >= 1` and `blk.40.nextn.*` tensors are present (e.g., `Qwen4-35B-A3B-OBLITERATED-MTP-Q4_K_M.gguf`), runs the learned QSA+MoE MTP head (`enorm`, `hnorm`, `eh_proj`, `blk.40`, `nextn.hc_head`, `output.weight`) to draft `K` tokens with exact probability distributions `q_i`, supporting standalone MTP or **Hybrid mode** (N-gram burst first, MTP fallback when N-gram finds no match!).
4. **Mathematically Lossless Verification (`src/speculative.{hpp,cpp}`):** Exact argmax verification for greedy (`temp == 0`, 0-diff parity) and exact Leviathan et al. (2023) rejection + residual sampling for `temp > 0` (proven lossless for both deterministic N-gram delta drafts and probabilistic MTP drafts).
5. **Two small defensive fixes carried forward from Slice 9 PR #10 review WARNs:**
   - Mark `committed = true` before/upon invoking `commit_and_continue_batch` in `src/qwen4_model.mm` so an `open_command_buffer` failure after Layer 0 commit always sets `state_ok = false`.
   - Bounds-check `ids[target] >= 0 && static_cast<uint32_t>(ids[target]) < V` in `run_ppl` (`src/main.mm`) before indexing `row[ids[target]]`.

## 2. Hard Guardrails (NEVER List)

- **Zero external libraries, zero `mmap`, zero compiler warnings:** `-std=c++20 -O3 -Wall -Wextra -Werror`, `make check-no-mmap` PASS, `make check-headers` PASS.
- **Pinned kernel lists untouched:** `metal_kernel_names()` (47), `metal_forward_kernel_names()` (24), `metal_perf_kernel_names()` (22), `metal_kv_kernel_names()` (5), and `metal_opt_kernel_names()` (25) MUST keep their exact existing contents and counts. Register all new Slice 10 kernels in a new `metal_spec_kernel_names()` list loaded by `MetalContext::init()`.
- **Zero overhead when off:** When `spec_max_draft == 0` and `enable_mtp == false` (the defaults), `Qwen4Engine` allocates **0 bytes** for `VerifyStepCache` and **0 bytes** for MTP weights/KV, and runs the exact unchanged Slice 9 path!
- **Zero Slice 1–9 test regressions:** Do NOT weaken or modify any check in `tests/test_slice1`–`tests/test_slice9` or `tests/test_q4m_agent.py`.
- **No logging of prompt/reply tokens** in CLI or server operational logs; only numeric counters (`spec_drafted`, `spec_accepted`, `spec_accept_rate`).

## 3. Exact Contracts

### 3.1 New Metal Kernels (`metal_spec_kernel_names()` in `src/metal_shaders.{hpp,cpp}`)

1. **`kernel_gdn_recurrence_snap`:** Identical math to `kernel_gdn_recurrence` (Safe math mode, `fp contract(off)`), taking one extra output buffer `device float* snap_ssm [[buffer(6)]]`: at the end of every step `t` with `t + 1 < p.n_tok`, writes the post-step register state `mr[m]` into `snap_ssm[(t * (n_v_heads * dv) + row) * dk + i]`.
2. **`kernel_ssm_conv_state_snap`:** Writes all `T - 1` intermediate conv histories (`t = 0 .. T - 2`, each `hist * C` floats) from `[old_state | src[0..t]]` into `snap_conv` (run BEFORE `kernel_ssm_conv_state_update` mutates `state`).
3. **`kernel_ple_conv_state_snap`:** Identical for PLE's rolling conv buffer (`t = 0 .. T - 2`, each `hist * C` floats from `[old_ple_state | hidden[0..t]]` into `snap_ple`).
4. **`kernel_mtp_eh_concat`:** Given `enorm_e` (`[n_embd, T]`, post-RMSNorm next-token embedding) and `hnorm_h` (`[n_embd, hc, T]`, post-per-stream-RMSNorm 4-stream base hidden state), writes `out[(t * hc + s) * (2 * n_embd) + d]` = `enorm_e[t * n_embd + d]` for `d < n_embd` and `hnorm_h[(t * hc + s) * n_embd + (d - n_embd)]` for `n_embd <= d < 2 * n_embd` (exact `cat([enorm(e), hnorm(h)], dim=-1)` per stream!).
5. **Small-batch verify GEMM hint (`MetalContext::prefer_small_mm()`):** Default `false` (leaving Slice 9's `metal_mat_kernel()` untouched for all direct `mtl::mul_mat` callers and prefill chunks `T > 17`). Inside `Qwen4Engine::forward_chunk` and `mtp_run`, an RAII guard sets `prefer_small_mm(T >= 2 && T <= 17)` so speculative verify bursts (`T = K + 1 <= 17`) route `MmSg` (32×32 prefill MMA) to `Mm` (Slice 5 Split-K 8-token GEMM), eliminating 9-threadgroup under-occupancy on `hc_*_down_inject` (`8192 -> 260`, 80 calls/step) and zero-padded 32-column MMA tiles on small `T`.

### 3.2 Zero-Replay Verify Rollback API (`src/qwen4_model.{hpp,mm}`)

- Add to `EngineOptions`:
  - `uint32_t spec_max_draft = 0;` (`0..16`, `0` = off; sizes `VerifyStepCache` to `spec_max_draft` intermediate step slots when `> 0`).
  - `bool enable_mtp = false;` (`false` = off; when `true`, requires `hp.nextn_predict_layers >= 1` and loads `blk.<base_layers>.*` MTP weights + MTP `QsaCache`; fails closed if MTP tensors are missing!).
- Add to `Qwen4Engine`:
  - `bool has_mtp() const;` (true iff MTP weights & KV cache are loaded).
  - `bool forward_verify(std::span<const int32_t> tokens, std::vector<float>* all_logits, std::string* err);`
    - Runs `T = tokens.size()` (`2 <= T <= spec_max_draft + 1`, `n_past + T <= max_ctx`) in ONE batched Metal forward pass, capturing per-step recurrent snapshots for `t = 0 .. T - 2` into `VerifyStepCache` and returning `T * n_vocab` logits in `*all_logits`.
    - Enters a `verify_pending_` state: calling `forward()` or `save_snapshot()` while `verify_pending_` is true fails closed until `commit_verify()` or `reset_state()` is called!
    - Also captures `last_hidden_` (`[T, hc * n_embd]` post-last-base-layer 4-stream hidden state) when `has_mtp()` is true!
  - `bool commit_verify(uint32_t accept_draft, std::string* err);`
    - `accept_draft` is in `[0, T - 1]` (so `keep = accept_draft + 1` tokens in `[1, T]` are committed: the anchor token `tokens[0]` plus `accept_draft` accepted draft tokens).
    - If `accept_draft == T - 1` (all draft tokens accepted!): live GPU state is ALREADY exact — simply update `n_past` / `history` / `mtp_pending_hidden_` (from step `T - 1`) and clear `verify_pending_`.
    - If `accept_draft < T - 1`:
      - For every GDN layer: `memcpy` `snap_ssm[accept_draft]` -> `gdn_state.ssm()`, `snap_conv[accept_draft]` -> `gdn_state.conv()`.
      - For every PLE layer: `memcpy` `snap_ple[accept_draft]` -> `ple_state.buffer()`.
      - For every QSA layer: zero `k_` and `v_` rows `[new_n_past, old_n_past + T)`, zero `idx_pool_` blocks `[new_n_past / R, (old_n_past + T) / R)`, reconstruct `idx_tail_[0 .. new_n_past % R)` from `snap_idx_chunk` and zero `[new_n_past % R, R)`.
      - Update `n_past = old_n_past + accept_draft + 1`, update `history` from `old_history + tokens[0 .. accept_draft]`, select `mtp_hidden_` from step `accept_draft`, and clear `verify_pending_`.
    - Note: if `reset_state()` is called while `verify_pending_`, clears `verify_pending_` and resets all state cleanly.
  - **Optional MTP draft step (when `has_mtp()`):**
    - `bool mtp_draft_step(int32_t next_tok, uint32_t mtp_pos, bool use_base_hidden, std::vector<float>* draft_logits, std::string* err);`
      - When `use_base_hidden == true`, reads `mtp_base_hidden_` (`[hc * n_embd]` saved at the last committed base token); when `false` (chained draft step `j >= 1`), reads `mtp_prev_hidden_` from the previous MTP step.
      - Runs `token_embd[next_tok]` -> `rms_norm(nextn.enorm)` + `hc_grouped_rms_norm(res, nextn.hnorm)` -> `kernel_mtp_eh_concat` -> `mul_mat(nextn.eh_proj, 2*n_embd, n_embd, hc)` -> `blk.<base>` (HC+QSA+Indexer+HC+MoE at position `mtp_pos`) -> `hc_mix(nextn.hc_head)` -> `mul_mat(output.weight)` -> `draft_logits` (`[n_vocab]`).
      - Saves post-`blk.<base>` 4-stream state into `mtp_prev_hidden_` for multi-step drafting (`K > 1`).
    - `bool mtp_sync_prefix(uint32_t committed_n_past, std::string* err);` / `mtp_qsa_cache` rollback:
      - Keeps `mtp_qsa_cache` aligned with the committed base sequence: on rollback/re-sync, zeroes stale MTP KV/indexer rows past `mtp_n_past` (including `idx_tail_` from MTP's own tiny `idx_chunk`!).
      - Also `mtp_qsa_cache` is reset in `reset_state()` and included cleanly in `unload()` (`allocated_bytes() == 0`).

### 3.3 Lossless Speculative Sampler & N-Gram Drafter (`src/speculative.{hpp,cpp}`)

Pure C++20 header (`src/speculative.hpp`, added to `PURE_CXX_HEADERS` in `Makefile`!):
- **`class NgramDrafter`:**
  - `void reset();`
  - `void observe(std::span<const int32_t> tokens);` / `void push(int32_t tok);`
  - `std::vector<int32_t> draft(uint32_t max_draft, uint32_t min_match = 3, uint32_t max_match = 8) const;`
    - Searches the recorded sequence `seq` (bounded ring/window of last `65536` tokens) for the longest suffix `m ∈ [min(max_match, len - 1), min_match]` whose most recent earlier occurrence ends at `idx < len - 1`, and returns up to `max_draft` continuation tokens `seq[idx + 1 .. min(len - 1, idx + max_draft)]` (never overlapping past `len - 1`? Actually if `idx + 1 + j < len`, returning `seq[idx + 1 + j]` cleanly even into the matched suffix handles periodic patterns naturally!).
    - Zero allocations per push beyond bounded `seq` (and O(1) average lookup via a hash table mapping 3-gram hash -> most recent positions, bounded to 8 positions per bucket so lookup is `< 5 µs` even at 32K context!).
- **Exact Lossless Speculative Verification (`spec_verify_step`):**
  - `struct SpecDraft { std::vector<int32_t> tokens; std::vector<std::vector<float>> draft_probs; };` (if `draft_probs[i]` is empty, token `i` is a deterministic delta draft `q_i(d_i) = 1`; otherwise `draft_probs[i]` is the filtered probability vector `q_i` of length `n_vocab`!).
  - `struct SpecVerifyResult { uint32_t accepted = 0; std::vector<int32_t> emitted; };` (always emits `accepted + 1` tokens: `draft.tokens[0..accepted-1]` plus the corrected or bonus token!).
  - `bool spec_verify_step(const SpecDraft& draft, std::span<const float> target_all_logits, uint32_t n_vocab, const SamplerParams& sp, uint64_t* rng_state, SpecVerifyResult* out, std::string* err);`
    - **Greedy (`sp.temperature <= 0.0f`):** Exact argmax (`argmax_logit`, lowest id on tie, matching `Sampler::sample` bit-for-bit!). Accepts `draft.tokens[i]` iff `target_argmax == draft.tokens[i]`; on first mismatch emits `target_argmax` and stops (`accepted = i`); if all `K` match, emits `argmax(target_logits[K])` (`accepted = K`).
    - **Stochastic (`sp.temperature > 0.0f`):** Computes exact filtered probability vector `p_i` matching `Sampler` (`temp`, `top_k`, `top_p`, `min_p`, deterministic tie-breaking). For each `i = 0..K-1`:
      - Let `u ∈ [0, 1)` from `xorshift64*` (`rng_state`).
      - If delta draft (`draft_probs[i]` empty): `alpha = p_i[d_i]`. If `u < alpha`, accept `d_i`; else sample from residual `p_res[v] = (v == d_i ? 0.0 : p_i[v])` normalized (if `1 - p_i[d_i] <= 1e-12`, accept `d_i`), emit it, and stop!
      - If `draft_probs[i]` is non-empty (`q_i = draft_probs[i]`): `alpha = (q_i[d_i] > 0.0f) ? min(1.0, p_i[d_i] / q_i[d_i]) : 0.0`. If `u < alpha`, accept `d_i`; else sample from residual `r[v] = max(0.0, p_i[v] - q_i[v])` normalized, emit it, and stop!
      - If all `K` accepted: sample bonus token directly from `p_K`!
    - Fails closed on any non-finite logit or invalid token id.
- **Helper `sampler_filtered_probs(std::span<const float> logits, const SamplerParams& sp, std::vector<float>* probs, std::string* err)`** in `src/sampler.{hpp,cpp}` (shared by `Sampler::sample` and `spec_verify_step` so stochastic filtering is 100% consistent!).

### 3.4 CLI & Server Integration (`src/main.mm`, `src/server.{hpp,cpp}`)

- CLI flags (`src/main.mm`):
  - `--spec-ngram K` (`0..16`, default `0`)
  - `--spec-mtp K` (`0..8`, default `0`; enables `EngineOptions::enable_mtp = true`, fails closed if model lacks MTP tensors)
  - `EngineOptions::spec_max_draft = std::max(spec_ngram, spec_mtp)`
  - Both `--prompt` / `--chat` and `--serve` run speculative decode whenever `spec_ngram > 0 || spec_mtp > 0`:
    - Maintain `NgramDrafter` fed with prompt + emitted tokens (reset on `reset_state`).
    - Each decode step: try N-gram draft up to `spec_ngram` tokens; if `spec_ngram` produced 0 tokens and `spec_mtp > 0` (and `eng.has_mtp()`), draft up to `spec_mtp` tokens with MTP (syncing MTP KV for the newly committed tokens first); if draft is non-empty and fits within remaining `max_tokens` and `max_ctx`, run `forward_verify` + `spec_verify_step` + `commit_verify` (respecting stop tokens & streaming every emitted token in order!); if draft is empty (or remaining budget <= 1), run normal 1-token `forward`!
    - **Note on `Generator` / `Server::generate`:** Keep the exact existing non-speculative code path untouched when `spec_ngram == 0 && spec_mtp == 0`!
  - Operational stats & `/health`:
    - CLI prints `| spec drafted=<D> accepted=<A> rate=<%.1f>%%` when enabled.
    - `GET /health` reports `spec_ngram`, `spec_mtp`, `spec_drafted`, `spec_accepted`, `spec_accept_rate` (0 when disabled).
- Also apply the two Slice 9 WARN fixes:
  - `src/qwen4_model.mm`: mark `committed = true` before/upon `commit_and_continue_batch` so any failure after Layer 0 commit sets `state_ok = false`.
  - `src/main.mm`: bounds-check `ids[target] >= 0 && static_cast<uint32_t>(ids[target]) < V` in `run_ppl`.

## 4. Required Verification (`tests/test_slice10.mm` + `Makefile`)

Wire `build/test_slice10` into `Makefile` (`test` target) and verify ALL of the following:
1. **Kernel inventory & zero-overhead default:**
   - All 5 prior pinned kernel lists unchanged (47 / 24 / 22 / 5 / 25); `metal_spec_kernel_names()` has 4 kernels and compiles cleanly.
   - `EngineOptions{}` (`spec_max_draft == 0`, `enable_mtp == false`) allocates exact same GPU bytes as Slice 9.
2. **Zero-Replay Hybrid Verify Rollback Parity (every `a = 0..K` across block-4 boundaries):**
   - On the synthetic 4-layer model (containing GDN + PLE + QSA with Block-4 indexer, tested for BOTH `F32` AND `NVFP4` KV cache!), run `forward_verify(tokens[0..K]) + commit_verify(a)` for EVERY `a ∈ {0, 1, 2, 3, 4}` starting from EVERY alignment `n_past % 4 ∈ {0, 1, 2, 3}`!
   - After `commit_verify(a)`, advance 3 more tokens and assert logits match a clean reference engine (`forward(tokens[0..a])` then 3 tokens) within `1e-5` (and bit-identical when `a >= 1` on the same `T > 1` path!) AND `save_snapshot()` matches the reference engine's snapshot!
   - Verify `verify_pending_` fail-closed guards (`forward()` and `save_snapshot()` refuse while pending; `reset_state()` clears pending; out-of-range `accept_draft` fails closed).
3. **`NgramDrafter` unit tests:**
   - Longest-match priority (`m = 8..3`), recency preference, periodic repeat drafting, reset, empty/short sequences, bounded window, `< 10 µs` lookup at 16K sequence length.
4. **Mathematically Lossless Speculative Verification (`spec_verify_step`):**
   - **Greedy (`temp == 0`):** exact match to `Sampler::sample` on full accept, partial accept, and full reject.
   - **Stochastic (`temp > 0`, `top_k`, `top_p`, `min_p`):** 50,000-trial Monte Carlo chi-square / TV-distance test (`TV < 0.015` across both deterministic N-gram delta drafts AND skewed/misaligned probabilistic MTP drafts) proving exact preservation of target distribution `p(x)`!
5. **End-to-end Greedy 0-Diff Parity (`--spec-ngram`):**
   - Generate 32 tokens with `temp = 0` on a synthetic model with a repetitive prompt both WITHOUT speculative decoding and WITH `--spec-ngram 4` (exercising real accepted bursts AND rejections!): assert **100% IDENTICAL token IDs and output bytes**, `spec_drafted > 0`, `spec_accepted > 0`!
6. **Optional MTP (`blk.40`) Draft Module Tests:**
   - Build a synthetic 5-layer GGUF (`4` base layers + `blk.40` MTP layer with all 30 `nextn.*` + QSA + MoE tensors); verify `--spec-mtp 2` loads cleanly (`has_mtp() == true`), `mtp_draft_step` matches an independent FP64 MTP reference (`< 1e-3`), end-to-end greedy generation with `--spec-mtp 2` and hybrid `--spec-ngram 4 --spec-mtp 2` produces **100% identical tokens** to non-speculative greedy, `unload()` frees all GPU bytes (`allocated_bytes() == 0`), and requesting `--spec-mtp 1` on a non-MTP GGUF fails closed!
7. **CLI, Server `/health` & Slice 9 WARN regressions:**
   - `--spec-ngram` / `--spec-mtp` CLI validation (fail closed on out-of-range or MTP on non-MTP model), `/health` speculative fields, and `run_ppl` out-of-vocab target guard.
