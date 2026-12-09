# SLICE-5-PERF-PROFILES — Persistent Metal Scratch Arena, Vectorized Apple Silicon GEMV/GEMM/MoE Kernels & Real-Weight Host Profile Calibration

- **Repository**: `calgulbenkian/qwen4-metal`
- **Branch**: `feature/s5-perf-profiles` (branched from `origin/main` `fcb09a4`)
- **Orchestrator**: `gemini-4-neon` (`google`, Fable role)
- **Builder**: `claude-opus-5-5` (`claude`, `claude-longtail`, effort `high`)
- **Reviewer**: `grok-4.7` (`grok`, effort `xhigh`), adversarial cross-family review

## Motivation (Grounded in Live Real-Weight Runs on M3 Ultra & M4 Pro)

Live inference on the 36.0 GB `Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf` (`20.41 GiB` GPU resident weights, `13.11 GiB` NVMe `F_NOCACHE` Engram) succeeded end-to-end on both Apple M3 Ultra (`27–30 tok/s` decode, `47–59 tok/s` warm prefill) and Apple M4 Pro (`14.8–20.0 tok/s` decode) with identical greedy text output, and surfaced three concrete engineering improvements:
1. **Profile RAM-floor calibration:** `upload_tensor` checks `host_available_ram_bytes() >= min_free_ram_bytes + request` on every upload (a **post-load** free-RAM floor), and `host_available_ram_bytes()` currently omits `vs.purgeable_count`. On 96 GB Mac Studio (~44 GiB available when Ollama is idle), `min_free = 42 GiB` post-load rejected loading even with Ollama unloaded; on a busy 48 GB MacBook Pro M4 Pro, `min_free = 6 GiB` tripped by ~60 MB on the final tensor.
2. **2–4x Metal decode & prefill speedup headroom:**
   - Every token currently allocates, CPU-zeroes (`std::memset`), and releases ~1,000 temporary `MTLBuffer` objects across 40 layers (`src/metal_ctx.mm:359,411-415`) plus a 1 MB logits buffer per token.
   - `kernel_mul_mm` runs `T = 1` decode through the `MM_TT = 8` GEMM path (`float acc[8]` register spill, `MM_NSG = 2` = 64 threads/TG), uses software branchy `f16_bits_to_f32` instead of hardware `float(as_type<half>(...))`, compiles without FMA (`#pragma METAL fp contract(off)` without explicit `fma`), and reads `Q4_K`/`Q6_K`/`IQ4_XS` super-block headers and nibble bytes scalarly & redundantly.
3. **Browser Private Chat `max_tokens` cutoff UX:** Default `--max-tokens` is `512` while `Thinking` is checked ON by default in `src/ui_html.cpp`. Qwen4 routinely spends 300–512+ tokens inside `<think>...</think>`, hitting `finish: "length"` mid-reasoning or mid-answer (`527 / 8192` ctx observed live on M4 Pro), and the UI has no `Max tokens` selector or clear cutoff warning.

## Objective

1. **Real-Weight Host Profile Calibration & VM Accounting (`src/profiles.cpp`, `src/metal_ctx.mm`, `tests/test_slice4.mm`):**
   - Update post-load `min_free_ram_bytes` defaults in `src/profiles.cpp`:
     - `macbook`: `max_gpu = 38 GiB`, `min_free = 2 GiB`, `max_ctx = 8192`, `max_ubatch = 256`, `idle_unload = 0`.
     - `m1-32gb`: `max_gpu = 19.5 GiB` (`20937965568` B), `min_free = 2 GiB`, `max_ctx = 4096`, `max_ubatch = 128`, `idle_unload = 300`.
     - `studio`: `max_gpu = 38 GiB`, `min_free = 16 GiB` (requires `~37 GiB` available before loading `20.4 GiB` `Q4_K_M`, so it STILL refuses whenever Studio Ollama holds `gemma4:26b-mxfp8` while loading cleanly with ~23 GiB free headroom when Ollama is idle), `max_ctx = 8192`, `max_ubatch = 256`, `idle_unload = 120`.
   - Include `vs.purgeable_count` in `host_available_ram_bytes()` (`src/metal_ctx.mm`) alongside `free_count + inactive_count + speculative_count` (using overflow-safe arithmetic).
   - Update the profile-constant assertions in `tests/test_slice4.mm` (ONLY the three updated `min_free_ram_bytes` values and any CLI profile-string checks referencing them).
2. **Zero-Per-Token-Allocation Persistent Scratch Arena (`src/metal_ctx.{hpp,mm}`, `src/metal_ops.mm`, `src/qwen4_model.mm`):**
   - Add a persistent bump-allocated scratch arena on `MetalContext`:
     - `bool reserve_scratch_arena(uint64_t bytes, std::string* err)` (allocates one `MetalBuffer`, counted in `allocated_bytes()`, respecting `max_gpu_bytes`)
     - `void release_scratch_arena()` (releases the arena buffer and resets cursor, so `unload()` drops `allocated_bytes()` to **exact `0`**)
     - `uint64_t arena_mark() const` and `void arena_rewind(uint64_t mark)` (reset cursor cleanly between serial layers inside a single command buffer — safe because `MTLComputeCommandEncoder` is strictly serial!)
     - `bool alloc_arena_scratch(uint64_t bytes, MetalBinding* out, std::string* err)` (256-byte aligned bump sub-allocation inside the arena with ZERO `newBufferWithLength` and ZERO `memset`; falls back cleanly to non-zeroed `alloc_scratch` if the arena is absent or exhausted!).
   - Also allow non-zeroing `alloc_scratch` (`zero = false`) when the batch scratch is fully overwritten by GPU kernels (keep `MetalContext::alloc()` zero-initialized so state buffers remain zeroed!).
   - In `Qwen4Engine::load()`: compute the exact single-layer + trunk workspace size needed for decode (`T = 1` or small prefill up to e.g. `min(max_ubatch, 16)` capped cleanly so tiny synthetic models only reserve a few MB and 40-layer Qwen4 reserves ~16–32 MB), call `ctx.reserve_scratch_arena(...)`, and pre-allocate a persistent `lbuf_` (`n_vocab * 4` bytes) for `all_logits == false`!
   - In `Qwen4Engine::forward_chunk()`: reset arena cursor at start of batch, allocate trunk buffers once, take `layer_mark = ctx.arena_mark()`, and call `ctx.arena_rewind(layer_mark)` at the end of EVERY layer `il = 0..n_layer-1`!
   - In `Qwen4Engine::unload()`: call `ctx.release_scratch_arena()` and release `lbuf_` (`allocated_bytes() == 0` strictly preserved!).
   - **CRITICAL COMPATIBILITY INVARIANT:** Keep QSA indexer's variable-size `sc`/`mk` buffers AND the small per-batch host-staged `ids` and `ple_emb` buffers on non-zeroed `ctx.alloc_scratch(...)` (NOT the arena), so `tests/test_slice3.mm`'s `nb = 0 -> nb = 1` mid-prefill budget-guard test AND `eng.allocated_bytes() == resident` BOTH pass 100% unmodified!
3. **High-Throughput Apple Silicon Metal Kernels (`src/metal_shaders.{hpp,cpp}`, `src/metal_ops.mm`, `src/metal_ctx.mm`):**
   - **Keep `metal_kernel_names()` (`11*3 + 14`) and `metal_forward_kernel_names()` (`11 + 13`) pinned at their exact Slice 2 / Slice 3 sizes** so `tests/test_slice2.mm` and `tests/test_slice3.mm` stay 100% unmodified! Register new Slice 5 fast kernels in a third list `metal_perf_kernel_names()` compiled alongside the first two in `MetalContext::init`.
   - **Keep `dequant_*` and `get_rows_*` 100% bit-exact** against CPU `dequant_row` (do not alter `dequant_*` semantics).
   - **Dedicated `T = 1` Decode GEMV (`mul_mv_*`, all 11 types) + `T = 1` Indexed MoE GEMV (`mul_mv_id_*`, all 11 types):**
     - Dispatch `mul_mv_*` in `mtl::mul_mat` whenever `T == 1` (keeping `mul_mm_*` for `T > 1`).
     - Dispatch `mul_mv_id_*` in `mtl::mul_mat_id` whenever `T == 1` (keeping `mul_mm_id_*` for `T > 1`).
     - Optimizations for Apple Silicon GPU:
       - Explicit hardware `fma(...)` in dot-product loops and hardware `float(as_type<half>(rd16(...)))` for FP16 scales in GEMV/GEMM/MoE kernels (exact IEEE-754 for all finite/zero/subnormal FP16 scales; zero software branch overhead!).
       - Vectorized `float4` loads of `x` (when `in_dim % 4 == 0`, with clean scalar tail fallback for unaligned `in_dim`!).
       - Higher occupancy (`NSG = 4` SIMD-groups = 128 threads per threadgroup) and multi-row-per-SIMD-group (`NR = 2` or `4` output rows sharing the same register-cached `float4` loads of `x`!).
       - Specialized fused 2-nibble super-block dot loops for the real-model workhorse formats: **`Q4_K`**, **`Q6_K`**, **`IQ4_XS`**, **`Q5_K`**, **`Q8_0`**, **`BF16`**, and **`F32`** (reading each `Q4_K`/`IQ4_XS` nibble byte ONCE for both low and high nibbles, decoding block scales ONCE instead of 16x per block!).
   - **Upgraded `T > 1` Prefill GEMM (`mul_mm_*`) & MoE (`mul_mm_id_*`):**
     - Upgrade `kernel_mul_mm` and `kernel_mul_mm_id` to use hardware `half` scales, explicit `fma(...)`, `packed_float4` `x` loads, `NSG = 4` occupancy, deterministic `in_dim`-only split-K (for wide-input, narrow-output projections such as `hc_*_down_inject` 8192->260 so merged == separate bit-for-bit), and fused 2-nibble `Q4_K`/`Q6_K`/`IQ4_XS`/`Q5_K` inner loops!
   - **FlashDecoding 8-SIMD-group `kernel_qsa_attn` (`src/metal_shaders.{hpp,cpp}`, `src/metal_ops.mm`):**
     - Live 1K-context real-weight profiling surfaced that the single-SIMD-group `kernel_qsa_attn` (`ATT_PER = 16`, serial `c = 0..pos`) took `63.3 ms` at `pos = 1024` and `136.9 ms` at `pos = 4096` across 10 QSA layers (crushing decode from `43.5 tok/s` to `10.5 tok/s` at 1K context).
     - Upgrade `kernel_qsa_attn` (in place; kernel inventory counts untouched) to launch `kMetalQsaSimdGroups = 8` SIMD-groups (`256` threads) per `(head, t)` threadgroup:
       - Each SIMD-group `sgid` in `0..7` walks `c = sgid; c <= pos; c += 8` (depends only on `c` and `pos`, preserving bit-exact `prefill+decode == step-by-step` parity).
       - Specialized zero-spill `hd == 256` fast path (2 `packed_float4` loads per lane, `fma`, `exp`), plus a general `hd != 256` (up to `512`) 8-SIMD-group path so `hd = 64` and `hd = 512` remain exact.
       - Fixed-order `s = 0..7` FlashDecoding merge in threadgroup memory (`M = max_s(sm_mx[s])`, guarding `sm_l[s] > 0.0f` so empty SIMD-groups when `pos < 7` or sparse blocks never produce `NaN`).
       - Verify in `tests/test_slice5.mm`: `qsa_forward` matches FP64 reference (`<= 1e-4`) across `pos = 0, 1, 3, 7, 8, 63` (empty SIMD-groups + sparse masks) and `hd = 256` (`n_head = 16`, `n_kv = 2`), plus `prefill+decode == step-by-step` remains bit-exact in `test_slice3`.
4. **Private Chat & Server `max_tokens` Cutoff Fix (`src/main.mm`, `src/server.hpp`, `src/server.cpp`, `src/ui_html.cpp`):**
   - Raise default `max_tokens` from `512` to **`4096`** in `src/main.mm` (`GenOptions::max_tokens` + `--help` text) and `src/server.hpp` (`ServerOptions::max_tokens`), keeping `--max-tokens N` override intact.
   - Expose `"max_tokens": opt.max_tokens` in `GET /health` JSON (`src/server.cpp`).
   - In `src/ui_html.cpp`:
     - Add a `Max tokens` `<select id="max-tokens">` control in the composer bar (`512`, `1024`, `2048`, `4096` [default], `8192`), synchronized once from `h.max_tokens` on first `/health` poll (appending a custom `<option>` if `--max-tokens` was set to a non-preset value), and include `max_tokens: Number(maxTokSel.value)` in `POST /api/chat` JSON.
     - On `done` with `finish === 'length'`: surface an unmistakable `textContent`-only notice (e.g., if `parts.open` so reasoning never closed `</think>`, show a subtle `.hint`/`.meta` warning `"Stopped at max_tokens limit during Reasoning (before final answer) — raise Max tokens or uncheck Thinking"`; otherwise append `" • hit max_tokens limit (raise Max tokens or continue)"` in `t.meta.textContent`).
     - Keep `src/ui_html.cpp` 100% compliant with every `tests/test_slice4.mm` `test_ui_audit()` assertion (zero `://`, zero external URLs, zero HTML-injection sinks, `textContent`-only rendering, all existing `id`s and checked tokens preserved!).
5. **Exhaustive Parity, Arena & UI Tests (`tests/test_slice5.mm`, wired into `Makefile`):**
   - Verify all 22 new fast kernels (`11x mul_mv_*` + `11x mul_mv_id_*`) exist in `metal_perf_kernel_names()` and compile on Metal.
   - Verify `mul_mat` at `T = 1` (fast `mul_mv_*`) and `T = 5, 13, 32` (upgraded `mul_mm_*`) across **all 11 weight types**, aligned + unaligned `in_dim` & `out_dim`, non-zero weight offsets, and `out_dim` not divisible by `NR * NSG` (partial tail threadgroups!) match independent FP64 CPU reference within `<= 1e-4`.
   - Verify `mul_mat_id` at `T = 1` (fast `mul_mv_id_*`) and `T = 5` (upgraded `mul_mm_id_*`) across **all 11 weight types**, broadcast and per-expert `x`, out-of-range expert id -> `NaN` fail-loud preserved, matching FP64 CPU reference within `<= 1e-4`.
   - Verify `MetalContext` scratch arena: `reserve_scratch_arena`, `arena_mark`/`arena_rewind`, 256-byte alignment, automatic overflow fallback to `alloc_scratch`, `max_gpu_bytes` enforcement, `release_scratch_arena` returning `allocated_bytes() == 0`.
   - Verify `Qwen4Engine` full synthetic 4-layer model with arena + fast kernels STILL matches FP64 reference within `<= 1e-3`, `allocated_bytes() == resident` after `forward()`, `unload()` -> `0`, and `test_slice3`'s mid-prefill budget test remains 100% green.
   - Verify calibrated `macbook` (`2 GiB`), `m1-32gb` (`2 GiB`), `studio` (`16 GiB`) profiles, `host_available_ram_bytes()`, default `max_tokens == 4096` (`ServerOptions` & `/health`), and the UI `id="max-tokens"` selector + `finish === 'length'` notice.

## Owned files

- `src/profiles.cpp` (calibrated post-load `min_free_ram_bytes` for `macbook`, `m1-32gb`, `studio`)
- `src/metal_ctx.hpp`, `src/metal_ctx.mm` (persistent scratch arena, `vs.purgeable_count` in `host_available_ram_bytes`, compile `metal_perf_kernel_names()`, non-zeroing batch scratch)
- `src/metal_shaders.hpp`, `src/metal_shaders.cpp` (fast `mul_mv_*`, `mul_mv_id_*`, vectorized/FMA `mul_mm_*`, `mul_mm_id_*`, `metal_perf_kernel_names()`)
- `src/metal_ops.mm` (dispatch `mul_mv_*`/`mul_mv_id_*` on `T == 1`, use `alloc_arena_scratch` for fixed layer temps while keeping QSA `sc`/`mk` on `alloc_scratch`)
- `src/qwen4_model.mm` (reserve arena + persistent `lbuf_` at `load()`, `arena_rewind` per layer, release at `unload()`)
- `src/main.mm`, `src/server.hpp`, `src/server.cpp`, `src/ui_html.cpp` (default `max_tokens = 4096`, expose `max_tokens` in `/health`, UI `Max tokens` selector + `length` cutoff notice)
- `tests/test_slice4.mm` (ONLY update the calibrated `min_free_ram_bytes` assertions for `macbook`/`m1-32gb`/`studio`)
- `tests/test_slice5.mm` (new: exhaustive fast-kernel parity, tail/unaligned checks, arena & fallback tests, default `max_tokens` & UI checks)
- `Makefile` (build and run `test_slice5` in `make test`; keep `check-no-mmap`, `check-headers`, `test_smoke`, `test_slice1`, `test_slice2`, `test_slice3`, `test_slice4` green)

## NEVER

- Never modify `ARCHITECTURE.md`, `AGENTS.md`, `README.md`, `LICENSE`, `.github/workflows/ci.yml`, `src/gguf.*`, `src/dequant.*`, `src/engram.*`, `src/tokenizer.*`, `src/sampler.*`, `src/json.*`, `tests/test_smoke.mm`, `tests/test_slice1.cpp`, `tests/test_slice2.mm`, or `tests/test_slice3.mm`.
- Never alter `dequant_*` bit-exact parity or `metal_kernel_names()` / `metal_forward_kernel_names()` counts.
- Never violate Zero-RAM Engram (`per_layer_token_embd.weight` stays strictly `F_NOCACHE` `pread()`).
- Never use `MTLMathModeFast` globally in a way that breaks NaN/Inf propagation (`mul_mat_id` out-of-range expert -> `NaN`, softmax `-INFINITY` causal mask, or `dequant_*` bit-exactness!). Use explicit `fma(...)` and hardware `half` conversions safely while keeping `NaN`/`Inf` semantics intact!

## Named red-team failure classes

1. Multi-row GEMV (`NR = 2` or `4`) reading past `out_dim` on the last threadgroup (OOB GPU weight read / fault when `out_dim % (NR * NSG) != 0`, e.g., `out_dim = 1` for `ffn_gate_inp_shexp` or `out_dim = 271` for synthetic vocab!).
2. `float4` vectorized `x` loads faulting or reading garbage when `in_dim % 4 != 0` or `x` binding offset isn't 16-byte aligned (must check alignment & handle tail cleanly!).
3. Fast `Q4_K` / `Q6_K` / `Q5_K` / `IQ4_XS` nibble-unpack bug introducing silent numerical drift > `1e-4` vs FP64 reference!
4. `arena_rewind` overwriting a buffer still referenced by a LATER op inside the same layer or across layers (e.g., `res`, `ids`, `emb`, `mixed`, `inj`, `blk_out` MUST live before `layer_mark`, NEVER rewound per layer!).
5. Pre-allocated scratch arena breaking `test_slice3.mm`'s `nb = 0 -> nb = 1` mid-prefill budget test (must keep QSA `sc`/`mk` on `ctx.alloc_scratch`, NOT the arena!) or breaking `unload() -> allocated_bytes() == 0`!
6. Fast-math flags breaking `NaN` / `-INFINITY` propagation in `kernel_mul_mm_id` (OOB expert id), `kernel_qsa_attn`, or `kernel_index_score` / `kernel_index_select`.
7. `MetalContext::alloc()` losing zero-initialization (breaking `GdnState` / `QsaCache` / `PleMetalState` zero-start invariants — only `alloc_scratch` / arena may skip zero-fill!).

## Verification bar
```sh
make clean && make && make test
```
All 8 suites (`check-no-mmap`, `check-headers`, `test_smoke`, `test_slice1`, `test_slice2`, `test_slice3`, `test_slice4`, `test_slice5`) must exit `0` with zero warnings under `-Wall -Wextra -Werror`.
