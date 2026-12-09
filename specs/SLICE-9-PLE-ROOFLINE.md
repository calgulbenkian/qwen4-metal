# SLICE 9 — Split-Precision `--ple-gguf`, `--ppl` Perplexity Harness, MTP-GGUF Compatibility & Bandwidth Roofline Optimizations

Binding specification for PR #10 (`feature/s9-ple-gguf-roofline`, branching from `main` @ `772971e`).

## 1. Purpose & Motivation

Slice 9 delivers four synergistic capabilities required for high-throughput Apple Silicon inference and controlled ablation experiments:
1. **Split-Precision `--ple-gguf <path>`:** Allows any compact GPU-core GGUF (`IQ4_XS` / `Q4_K_M`) to stream a standalone higher-precision Engram table (`Q8_0` `per_layer_token_embd.weight`) directly from NVMe via `F_NOCACHE + pread()` at **0 MB extra RAM**.
2. **MTP-GGUF `nextn_predict_layers` Compatibility:** Parses `qwen4exp.nextn_predict_layers` cleanly so 41-layer GGUFs (40 base layers + 1 trailing full-attention MTP layer `blk.40.*`, such as `Qwen4-35B-A3B-OBLITERATED-MTP-Q4_K_M.gguf` with quantized Hyper-Connections) load and execute their 40 base layers cleanly (preparing the foundation for Slice 10 MTP drafting).
3. **Deterministic Perplexity CLI (`--ppl <text_file>`):** Evaluates exact FP64 causal cross-entropy NLL and perplexity (`exp(NLL)`) over a UTF-8 text file (e.g., WikiText-2) for reproducible `--ple-gguf`, `--kv-cache`, and HC-quant ablations.
4. **Bandwidth Roofline & Prefill Compute Optimizations:**
   - Full-SIMD Narrow-K GEMV (`in_dim == 256`, `F32`/`F16`/`BF16`, zero idle lanes on 81×/tok `hc_*_up`).
   - Split-8 Wide-K GEMV (`in_dim >= 8192`, `T == 1`, 256 threads / 8 SGs per TG saturating 60-core M3 Ultra on 80×/tok `hc_*_down_inject`).
   - Vectorized `packed_uchar4` loads in `unit_w<FMT_Q6_K>` (`output.weight`, `417.2 MB/tok`).
   - Hardware `simdgroup_float8x8` (`8x8` MMA) tiled prefill GEMM (`mul_mm_sg_*`) for `T > 1 && in_dim >= 64 && in_dim % 32 == 0` across `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `BF16`, `F16`, `F32`.
   - Async Layer-1 Engram NVMe prefetch overlapped with Layer-0 GPU execution during single-token decode (`T == 1`).

## 2. Hard Guardrails (NEVER List)

- **Zero external libraries, zero `mmap`, zero compiler warnings:** `-std=c++20 -O3 -Wall -Wextra -Werror`, `make check-no-mmap` PASS, `make check-headers` PASS.
- **Pinned kernel lists & policies untouched:**
  - `metal_kernel_names()` (47), `metal_forward_kernel_names()` (24), `metal_perf_kernel_names()` (22), and `metal_kv_kernel_names()` (5) MUST keep their exact existing contents and counts. Register all new Slice 9 kernels in a new `metal_opt_kernel_names()` list loaded by `MetalContext::init()`.
  - `metal_mat_split(in_dim)` stays strictly unchanged (pinned by `tests/test_slice5.mm:154-156`).
  - `deq16<FMT>`, `dequant_*`, and `get_rows_*` stay strictly unchanged (bit-exact vs `src/dequant.cpp`).
  - Safe math mode (`MTLMathModeSafe` + `#pragma METAL fp math_mode(safe)` + `#pragma METAL fp contract(off)`) stays unchanged.
- **Zero Slice 1–8 test regressions:** Do NOT modify or weaken any test in `tests/test_slice1` through `tests/test_slice8` or `tests/test_q4m_agent.py`.
- **Dispatch invariance invariant:** Every `mul_mat` kernel choice MUST depend ONLY on `(type, in_dim, T == 1)` — NEVER on `out_dim` and NEVER on `T`'s value when `T > 1`! This guarantees merged vs separate bit-exactness (`test_slice5.mm:160-186`) AND chunked vs single-chunk prefill bit-exactness (`test_slice5.mm:842`) hold automatically.

## 3. Exact Contracts

### 3.1 Split-Precision `--ple-gguf <path>` (`src/qwen4_model.{hpp,mm}`, `src/main.mm`, `src/server.cpp`)

- Add `std::string ple_gguf_path;` to `EngineOptions` (empty = use main model's embedded `per_layer_token_embd.weight`).
- When `opt.ple_gguf_path` is non-empty in `Qwen4Engine::load()`:
  - Open a standalone `GGUFModel ple_model` on `opt.ple_gguf_path` (single or split GGUF; fails closed if missing/malformed).
  - Require `per_layer_token_embd.weight` to exist in `ple_model` (fails closed otherwise).
  - If the main model ALSO has `per_layer_token_embd.weight`, validate that `ple_ti->ne[0] == main_ti->ne[0]` (`row_elems` match; fail closed on mismatch!).
  - Open `engram.open(ple_model, hp, err, default_engram_io(), opt.engram_cache_bytes)` (validates `n_rows` covers all `hp` head offset+vocab ranges, opens `O_RDONLY | O_CLOEXEC` + `F_NOCACHE`, 0 MB RAM when `engram_cache_bytes == 0`).
  - Downstream `load_ple()` validates `ple_dims.emb_dim == hp.ple_n_heads * engram.row_elems()` against `ple_key.weight` / `ple_value.weight` `ne[0]` (fails closed if incompatible).
  - Mix `ple_model` shard paths + sizes + `static_cast<uint64_t>(engram.type())` into `EngineSnapshot::fingerprint()` so snapshots across different PLE GGUFs fail closed.
- Add `GGMLType engram_type() const;` and `bool external_ple() const;` to `Qwen4Engine`.
- CLI (`src/main.mm`): add `--ple-gguf <path>` (accepted in `--prompt`, `--chat`, `--serve`, `--ppl`, and `--inspect`). Print `engram=<type>` (and `(external)` if external) in the load/serve banner.
- Server (`src/server.cpp`): report `"engram_type": ggml_type_name(...)` and `"ple_external": bool` in `GET /health` (when loaded; `"none"` / `false` when unloaded).

### 3.2 MTP-GGUF `nextn_predict_layers` Compatibility (`src/gguf.{hpp,cpp}`, `src/qwen4_model.{hpp,mm}`)

- Add `uint32_t nextn_predict_layers = 0;` and `uint32_t base_layers() const { return n_layer - nextn_predict_layers; }` to `Qwen4HParams`.
- In `load_qwen4_hparams`:
  - Read optional `qwen4exp.nextn_predict_layers` (default `0`).
  - Fail closed if `hp->nextn_predict_layers >= hp->n_layer`.
  - When checking `full_attention_interval`: for `il < hp->base_layers()`, `from_interval[il] = ((il + 1) % hp->full_attention_interval) != 0 ? 1 : 0`; for trailing MTP layers `il >= hp->base_layers()`, `from_interval[il] = 0` (full attention).
  - Validate that every `ple_layer` id is `< hp->base_layers()` (fails closed otherwise).
- In `Qwen4Engine::load()` and `forward_chunk()`:
  - Load and execute layers `0 .. hp.base_layers() - 1` (`layout.n_layer = hp.base_layers()`; add `uint32_t n_nextn = 0;` to `EngineLayout`, set to `hp.nextn_predict_layers`).
  - Trailing MTP layers (`blk.40.*`) are safely ignored by the base forward pass without error.

### 3.3 Deterministic Perplexity CLI (`--ppl <text_file>`, `src/main.mm`)

- Add CLI flags:
  - `--ppl <path>`: evaluate perplexity over UTF-8 text file `<path>` (mutually exclusive with `--prompt`, `--chat`, `--serve`, `--inspect`).
  - `--ppl-ctx <N>`: chunk/window length (default `min(max_ctx, 2048)`; must be `>= 2` and `<= max_ctx`).
  - `--ppl-stride <N>`: sliding stride (`0` = non-overlapping chunks of `ppl_ctx`, default `0`; if `> 0`, must be `<= ppl_ctx / 2`).
  - `--ppl-max-tokens <N>`: cap tokenized corpus to first `N` tokens (`0` = all tokens, default `0`).
- Algorithm:
  - Read `<path>` in full (fail closed if unreadable or produces `< 2` tokens).
  - Tokenize with `tok.encode(text, &ids, &err, /*parse_special=*/false)`.
  - For each chunk/window `[start, end)` (`L = end - start >= 2`):
    - `engine.reset_state(&err)`, `engine.forward(span(ids + start, L - 1), &logits, &err, /*all_logits=*/true)` (note: logits at index `i` predict `ids[start + i + 1]`!).
    - For each scored position `i` (`0 .. L - 2` for non-overlapping or first window; `(L - 1 - stride) .. L - 2` for subsequent strided windows):
      - Compute exact FP64 `logsumexp` over `logits[i * V .. (i + 1) * V)` and accumulate `nll += lse - double(logits[i * V + target])` (`++scored`).
  - Print one operational summary line (never print text):
    `ppl: tokens=<N> scored=<M> nll=<%.6f> ppl=<%.4f> prefill_tok_s=<%.2f> kv=<type> engram=<type> elapsed_s=<%.3f>`
  - Exit `0` on success (fail closed with non-zero exit if any logit is non-finite or file invalid).

### 3.4 Bandwidth Roofline & Prefill Compute Optimizations

1. **Full-SIMD Narrow-K GEMV + GEMM Twin (`mul_mv_k256_{f32,f16,bf16}` and `mul_mm_k256_{f32,f16,bf16}`):**
   - Dispatched by `mtl::mul_mat` when `in_dim == 256 && (type == F32 || type == F16 || type == BF16)` (GEMV for `T == 1`, GEMM twin for `T > 1` with identical per-lane arithmetic so Slice 8's F32 `in_dim == 256` ring parity stays bit-exact between prefill and decode!).
   - `4` SIMD-groups per TG (`128` threads), `4` output rows per SIMD-group (`16` rows/TG).
   - Every lane `l` (`0..31`) owns `8` consecutive elements (`l * 8 .. l * 8 + 7`), loading `x` once into two `float4` registers (`ld4`) and each row's 8 weights via coalesced `packed_float4` / `packed_half4` / `packed_ushort4` (`bf16_bits_to_f32`), accumulating with explicit `fma`, reducing via `simd_sum`. Zero idle lanes, zero threadgroup barrier.
2. **Split-8 Wide-K GEMV (`mul_mv_s8_<type>` for all 11 matmul formats):**
   - Dispatched by `mtl::mul_mat` when `T == 1 && in_dim >= 8192` (pure function of `in_dim` and `T == 1`, independent of `out_dim`!).
   - `8` SIMD-groups per TG (`256` threads), `NR = 2` rows per TG (all 8 SIMD-groups collaborate on the same 2 rows across disjoint unit strides `sgid * 32 + lane`, step `8 * 32 = 256`), reducing the 8 partials in fixed `s = 0..7` order through threadgroup memory (`threadgroup float red[8 * 2]`).
   - Saturates 60-core M3 Ultra on `hc_*_down_inject` (`8192 -> 260`: `130` TGs × `8` SGs = `1,040` SIMD-groups vs `65` TGs × `4` SGs = `260` previously!).
3. **Vectorized `Q6_K` `unit_w<FMT_Q6_K>` (`src/metal_shaders.cpp`):**
   - Replace scalar per-byte `ql[k]` / `qh[k]` reads in `unit_w<FMT_Q6_K>` with two `packed_uchar4` loads for `ql` and two `packed_uchar4` loads for `qh` (zero alignment constraint, 4× fewer load instructions) + `fma`, while leaving `deq16<FMT_Q6_K>` untouched.
4. **Hardware `simdgroup_float8x8` Tiled Prefill GEMM (`mul_mm_sg_<type>` for `f32`, `f16`, `bf16`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_xs`):**
   - Dispatched by `mtl::mul_mat` when `T > 1 && in_dim >= 512 && (in_dim % 32 == 0)` (`kMetalSgMinK = 512`, keeping Slice 8's `in_dim = 128/256` F32 ring parity bit-exact; direct launches still verified from `in_dim = 32`) for those 8 types (pure function of `(type, in_dim, T > 1)` — NEVER depends on `T`'s magnitude or `out_dim`!).
   - Uses named `simdgroup_float8x8` register tiles (preventing Metal array register spills) and hierarchical FP32 K-summation (`simdgroup_multiply` per 8-wide step, pairwise sums, mid-level flush every 8 K-steps via `thread_elements()`), keeping worst FP64 error `< 1e-6` even at `K = 4096` so Slice 3's `1e-6` GDN chunked-vs-step parity passes unchanged.
   - Tile geometry: `BM = 32` output rows × `BN = 32` tokens per TG, `BK = 32` K-step, `4` SIMD-groups (`128` threads) arranged `2 × 2` (each SG computes a `16 × 16` output sub-tile using `2 × 2` `simdgroup_float8x8` FP32 accumulators).
   - Threadgroup staging (`8 KiB` total): `threadgroup float sm_w[32][32]` and `threadgroup float sm_x[32][32]`.
   - For each `k0 = 0; k0 < in_dim; k0 += 32`:
     - All 128 threads cooperatively fill `sm_w[32][32]` (each of the 64 `(row, half_u)` units decoded once via `unit_w<FMT>` — wait: 32 rows × 2 units of 16 = 64 units; threads `0..63` decode 1 unit each into `sm_w[r][u_local*16..+15]` with `unit_x` element ordering! CRITICAL: remember `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` have non-contiguous `xa`/`xb` offsets inside a 256-element super-block! To keep `sm_w` and `sm_x` 100% matching in K-index, walk `k0` in super-block-aligned units or map each unit `u` to its EXACT `xa..xa+7` and `xb..xb+7` elements of `x`, storing `w[0..7]` at `sm_w[r][0..7]` and `w[8..15]` at `sm_w[r][8..15]` AND loading `x[t, xa..xa+7]` into `sm_x[0..7][t]` and `x[t, xb..xb+7]` into `sm_x[8..15][t]`! Let's double check that: for unit `u = u_base + 0` and `u = u_base + 1`, `xa` and `xb` depend ONLY on `u` (identical for all 32 rows and all 32 tokens!), so matching `sm_w[r][16*du + j]` with `sm_x[16*du + j][t]` is **100% exact for ALL 8 formats** with ZERO scatter!!).
     - After `threadgroup_barrier`, each SG runs 4 `simdgroup_multiply_accumulate` calls over `kk = 0, 8, 16, 24` (`simdgroup_load` from `sm_w` and `sm_x`) into its `2 × 2` `simdgroup_float8x8` accumulators.
     - After the K loop, each SG stores its `2 × 2` `8×8` tiles via `sm_w` scratch (or direct guarded store for full tiles + scratch store for partial tail rows/tokens) into `y[t * out_dim + r]`!
     - Because every `(r, t)` accumulates the exact same sequence of `BK = 32` tiles in the exact same order regardless of `T > 1` or `out_dim`, chunked prefill (`T = 4, 9`) matches full prefill (`T = 64, 520`) **bit-for-bit** AND matches FP64 reference `< 1e-4` AND `mul_mv` `< 1e-5`!
     - Propagates NaN cleanly (check non-finite inputs stay NaN, never masked by clamping rows beyond `out_dim`!).
5. **Async Overlapped Layer-1 Engram Prefetch on `T == 1` Decode (`src/metal_ctx.{hpp,mm}`, `src/qwen4_model.mm`):**
   - Add `bool commit_and_continue_batch(std::string* err)` to `MetalContext`: ends the current encoder, commits the current `MTLCommandBuffer` asynchronously onto the same serial queue (tracking it in `pending_cbs_` so `end_batch_and_wait()` waits on ALL committed buffers in the batch and checks every one's error status, and `abort_batch()` waits on any already-committed prefix CBs before clearing scratch!), and opens a fresh `MTLCommandBuffer` + `MTLComputeCommandEncoder` without resetting the scratch arena or releasing scratch buffers!
   - In `Qwen4Engine::forward_chunk()` when `T == 1 && !hp.ple_layers.empty() && layers[0].ple_slot < 0 && T <= arena_tokens`:
     - Compute PLE `rows` synchronously (fail-closed validation before touching GPU).
     - Allocate `ids` and `emb[s]` scratch buffers BEFORE committing `cmdBuf0` (so `max_gpu_bytes` still fails closed before ANY GPU work starts!).
     - Start `engram.gather_rows(rows, ...)` on a worker `std::thread` (guarded by RAII join on every exit path).
     - Encode `get_rows` + Layer 0 (`il == 0`) into `cmdBuf0`, then call `ctx.commit_and_continue_batch(err)` -> GPU executes Layer 0 immediately while the CPU worker thread finishes NVMe `pread()`s!
     - Join the Engram worker thread; if it returned an error, abort batch cleanly (`state_ok = false` since Layer 0 already ran) and return `false`.
     - `std::memcpy` the gathered `ple_emb[s]` into `emb[s]->data()` (safe: `cmdBuf0` never reads `emb[s]` and `cmdBuf1` hasn't been committed yet!).
     - Encode Layers `1 .. base_layers - 1` + final head into `cmdBuf1` and call `end_batch_and_wait(err)`.
   - Must produce **bit-identical** logits and state to synchronous execution!

## 4. Required Verification (`tests/test_slice9.mm` + `Makefile`)

Wire `build/test_slice9` into `Makefile` (`test` target) and verify ALL of the following:
1. **Kernel inventory:** `metal_kernel_names()` (47), `metal_forward_kernel_names()` (24), `metal_perf_kernel_names()` (22), `metal_kv_kernel_names()` (5) unchanged; `metal_opt_kernel_names()` contains all new Slice 9 kernels and compiles cleanly.
2. **Narrow-K (`in_dim == 256`), Split-8 (`in_dim >= 8192`), Vectorized `Q6_K`, and `simdgroup_float8x8` Tiled Prefill GEMM parity:**
   - Every new kernel tested against FP64 reference `< 1e-4` across non-multiple-of-32 `out_dim` (e.g., `1, 5, 31, 33, 260, 513`) and `T` (`1, 2, 4, 9, 17, 32, 37, 64`), misaligned bindings (`4`-byte offset), guard-band sentinels, and NaN propagation.
   - Merged vs separate bit-exactness at `in_dim = 256` (`BF16`/`F16`/`F32`), `in_dim = 8192` (`Q4_K`/`BF16`), and `in_dim = 512/2048` (`T = 9, 37`).
   - Chunked prefill bit-exactness: `mul_mm_sg` output for `T = 4` + `T = 9` + `T = 32` equals single `T = 45` launch **bit-for-bit (`memcmp == 0`)**!
3. **Split-precision `--ple-gguf`:**
   - Build a synthetic 4-layer model with `IQ4_NL` embedded Engram AND a standalone 1-tensor external `Q8_0` (and `F32`) PLE GGUF; verify loading with `--ple-gguf` uses the external table (`engram_type() == Q8_0`, `external_ple() == true`, `0` cache bytes), matches FP64 reference built with the external table (`< 1e-3`), rejects snapshots across different PLE GGUFs (`fingerprint` mismatch), and fails closed on missing file, missing tensor, mismatched `row_elems`, or insufficient `n_rows`.
4. **MTP-GGUF `nextn_predict_layers` compatibility:**
   - Build a synthetic 5-layer GGUF (`block_count = 5`, `nextn_predict_layers = 1`, `recurrent_layers = [1, 1, 1, 0, 0]`, `full_attention_interval = 4`) with dummy `blk.4.*` MTP tensors; verify `load_qwen4_hparams` succeeds (`base_layers() == 4`, `nextn_predict_layers == 1`), `Qwen4Engine::load()` loads cleanly (`layout.n_layer == 4`, `layout.n_nextn == 1`) and produces bit-identical logits to the 4-layer base GGUF; verify fail-closed when `nextn_predict_layers >= n_layer` or when a base layer violates `full_attention_interval`.
5. **Async overlapped Layer-1 Engram prefetch parity:**
   - Verify `T == 1` overlapped decode produces **bit-identical** logits and `EngineSnapshot` to non-overlapped prefill/step reference, AND verify fail-closed error handling when `engram` fails or `max_gpu_bytes` refuses `emb[s]`.
6. **Perplexity CLI (`--ppl`):**
   - Run `./build/qwen4-metal --model <synthetic> --ppl <txt_file>` (both non-overlapping and `--ppl-stride`), verify exit 0, valid finite `ppl:` output matching independent FP64 cross-entropy calculation within `1e-4`, and verify fail-closed on missing file / 1-token file / conflicting flags.
   - Verify `--ple-gguf` CLI flag + `/health` `"engram_type"` and `"ple_external"`.
