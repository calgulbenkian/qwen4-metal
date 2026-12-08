# SLICE-2-METAL-CORE — Objective-C++ Metal runtime, 11 quantized GEMV/GEMM shaders, fused Hyper-Connections, MoE & PLE kernels

- **Repository**: `calgulbenkian/qwen4-metal`
- **Branch**: `feature/s2-metal-core` (stacked on `feature/s1-gguf-engram` `b4e28241ffa52fc17aee76a0a5fcf3e1216319e9`)
- **Orchestrator**: `gemini-4-neon` (`google`, Fable role)
- **Builder**: `claude-opus-5-5` (`claude`, `claude-longtail`, effort `high`)
- **Reviewer**: `grok-4.7` (`grok`, effort `xhigh`), adversarial cross-family review

## Objective

Build the native Apple Silicon Metal compute layer for `Qwen4-35B-A3B` (`qwen4exp`) per `ARCHITECTURE.md` §§1, 2.2, 2.3, 2.6:
1. Zero-dependency Objective-C++ Metal context, buffer pool, memory budget guard, batched command encoder, and GGUF weight uploader (`src/metal_ctx.hpp`, `src/metal_ctx.mm`) compiling all `.metal` shaders at runtime via `newLibraryWithSource:` (Command Line Tools only, no Xcode CLI).
2. Embedded Metal Shading Language compute kernels (`src/metal_shaders.hpp`, `src/metal_shaders.cpp`) + C++ dispatch wrappers (`src/metal_ops.hpp`, `src/metal_ops.mm`) covering:
   - On-the-fly quantized GEMV (`T=1`) & GEMM (`T>1`) for all 11 formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) using Apple Silicon `simd_sum` reductions — plus indexed expert `mul_mat_id` for 3D MoE tensors `[in_dim, out_dim, n_expert]`.
   - Fused 4-stream Hyper-Connections (`hc_grouped_rms_norm`, `hc_pre_mix`, `hc_post_combine`) plus `rms_norm`, `silu`, `scale`, `vec_add`.
   - Fused MoE router (`softmax` + `top_k=8` + renorm), `swiglu_mul`, and weighted MoE + sigmoid-gated shared-expert accumulation.
   - Metal Layer-2 PLE kernels (grouped RMSNorm, signed-sqrt gate, broadcast value scaling, `ple_norm_conv`, dilated depthwise causal conv1d with `dilation = ngram_size = 3` + `silu` + residual add).
3. Exhaustive Metal-vs-CPU FP64/FP32 numerical parity test suite (`tests/test_slice2.mm`) wired into `Makefile` (`make test`), verifying every kernel within `1e-3` max abs error (`1e-4` for FP32 fused kernels).

## Owned files

- `src/metal_ctx.hpp`, `src/metal_ctx.mm`
- `src/metal_shaders.hpp`, `src/metal_shaders.cpp`
- `src/metal_ops.hpp`, `src/metal_ops.mm`
- `tests/test_slice2.mm`
- `Makefile` (compile new `.cpp`/`.mm` objects and run `tests/test_slice2.mm` in `make test`; keep `check-no-mmap` passing)

## NEVER

- Never modify `ARCHITECTURE.md`, `AGENTS.md`, `README.md`, `LICENSE`, `.github/workflows/ci.yml`, `tests/test_smoke.mm`, `tests/test_slice1.cpp`, or any Slice 1 `src/*.{hpp,cpp}` file.
- Never require `xcrun metal`, `metallib`, `cmake`, or any non-system framework.
- Never allow `upload_tensor_from_gguf` to load `per_layer_token_embd.weight` into RAM/Metal (must fail closed with a clear error).
- Never expand quantized weights into temporary FP32 GPU buffers during matmul; dequantize on the fly in shader registers.
- Never skip parity tests on Metal hardware (only skip gracefully if `MTLCreateSystemDefaultDevice()` returns `nil` on virtualized CI VMs with no GPU, matching `tests/test_smoke.mm`).

## Exact contracts

### 1. Metal Runtime (`src/metal_ctx.hpp`, `src/metal_ctx.mm`)
- Pure C++ public header (`metal_ctx.hpp` must compile cleanly from plain `.cpp` files with zero Objective-C syntax in the header).
- `MetalContext::init(std::string* err, uint64_t max_gpu_bytes = 0, uint64_t min_free_ram_bytes = 0)`:
  - Discovers `MTLCreateSystemDefaultDevice()`.
  - Checks `min_free_ram_bytes` against host available memory (`os_proc_available_memory()` / `vm_statistics64`) when non-zero; fails closed if below floor (Studio production guardrail!).
  - Compiles all kernels from `q4m::metal_shader_source()` via `newLibraryWithSource:` and builds cached `MTLComputePipelineState` handles for every kernel name (fails closed if any shader compile error or missing kernel).
- `MetalBuffer`: RAII `MTLResourceStorageModeShared` buffer wrapper (`data()`, `bytes()`, `allocated_bytes()` tracked on `MetalContext`, respects `max_gpu_bytes` cap).
- `MetalContext::upload_tensor(const GGUFModel& model, const std::string& name, MetalBuffer* out, std::string* err)`:
  - Explicitly refuses `name == kEngramTensorName` (`"per_layer_token_embd.weight"`) -> fail closed!
  - Reads exact `nbytes` at `abs_offset` via `pread_exact` (no `mmap`) into a shared `MetalBuffer`, respecting `max_gpu_bytes`.
- Batched command encoding: `begin_batch()` -> encode arbitrary sequence of ops into ONE `MTLCommandBuffer` + ONE `MTLComputeCommandEncoder` -> `end_batch_and_wait(std::string* err)` (checks `[cb status] == MTLCommandBufferStatusCompleted`, fails closed on GPU error).

### 2. Quantized Metal GEMV / GEMM & MoE `mul_mat_id`
- Exact weight layout matching GGML (`W` has shape `[in_dim, out_dim]` where `in_dim` is fastest, stored as `out_dim` contiguous quantized rows of `ggml_row_bytes(type, in_dim)` bytes).
- Support `T >= 1` tokens (`x` is `[in_dim, T]` FP32, `y` is `[out_dim, T]` FP32):
  `y[t * out_dim + row] = sum_{i=0..in_dim-1} dequant(W[row, i]) * x[t * in_dim + i]`
- All 11 formats MUST match `src/dequant.cpp` bit-exact formulas:
  - `F32`, `F16`, `BF16`
  - `Q4_0`, `Q5_0`, `Q8_0`
  - `Q4_K`, `Q5_K`, `Q6_K`
  - `IQ4_NL`, `IQ4_XS`
- Use Apple Silicon 32-lane SIMD-group parallel reduction (`simd_sum`) per output row (1 or 2 SIMD-groups per threadgroup, 1+ rows per threadgroup) so M1 Max / M4 Pro / M3 Ultra saturate unified memory bandwidth cleanly!
- `mul_mat_id`: given 3D weight `[in_dim, out_dim, n_expert]`, expert index list `ids[T * k]` (`uint32_t`), input `x` (`[in_dim, T]` if `broadcast_x` or `[in_dim, k, T]` if per-expert input like `ffn_down_exps`), outputs `y[out_dim, k, T]`! Validate all expert ids `< n_expert` (shader clamps/guards and host/router guarantees range).

### 3. Fused Hyper-Connections, MoE, and PLE Metal Ops
- `hc_grouped_rms_norm(x[n_embd, hc, T], w_norm[n_embd, hc], out_xn[hc*n_embd, T], eps)`
- `hc_pre_mix(xn[n_embd, hc, T], gate[n_embd, hc, T], out_mixed[n_embd, T])` — `mixed[d,t] = (1/hc) * sum_s xn[d,s,t] * sigmoid(gate[d,s,t])`
- `hc_post_combine(residual[n_embd, hc, T], block_out[n_embd, T], inject[hc, T], out[n_embd, hc, T])` — `out[d,s,t] = residual[d,s,t] + 2*sigmoid(inject[s,t]) * block_out[d,t]`
- `moe_router_topk(logits[n_expert, T], out_ids[k, T], out_weights[k, T])` — numerically stable max-shifted softmax over `n_expert`, top-`k` selection (deterministic tie-break by lower index), renormalized `weight /= sum(top_k)`
- `swiglu_mul(gate[n], up[n], out[n])` — `silu(gate) * up`
- `moe_combine_shared(routed_out[n_embd, k, T], weights[k, T], shared_out[n_embd, T], shared_gate_logit[T], out[n_embd, T])` — `sum_j weights[j,t] * routed_out[:,j,t] + sigmoid(shared_gate_logit[t]) * shared_out[:,t]`
- `ple_metal_forward(...)` — Metal implementation of `ARCHITECTURE.md §2.3` step 3 (`ple_norm_key`, `ple_norm_query`, signed-sqrt gate, broadcast value scale, `ple_norm_conv`, dilated depthwise causal conv1d with `dilation = ngram_size = 3` updating rolling Metal conv-state buffer, `silu`, `hidden + gated + conv_out`), matching Slice 1 CPU `ple_layer_forward()` within `1e-4`!

## Named red-team failure classes
1. Subtle bit-unpack divergence between Metal dequant shader and CPU `src/dequant.cpp` (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` nibbles, scale signs, `kValuesIQ4NL` lookup, `BF16` shifting).
2. `F16` / `half` overflow or precision loss in Metal intermediate dot-product accumulation (all dot accumulators MUST stay `float` FP32!).
3. Out-of-bounds thread indexing when `in_dim` or `out_dim` is not a multiple of threadgroup size (`32`/`64`/`256`).
4. Missing `MTLCommandBuffer` error check silently returning zeroed buffers on GPU timeout/fault.
5. `upload_tensor` accidentally allowing `per_layer_token_embd.weight` to be loaded into GPU RAM, violating the Zero-RAM Engram invariant.
6. Incorrect memory-budget enforcement (`max_gpu_bytes` overflow or `min_free_ram_bytes` ignored).
7. PLE dilated conv1d Metal kernel reading wrong lag (`dilation = 1` instead of `dilation = 3`) or racing on state update across `T > 1` tokens in prefill.
8. Non-Command-Line-Tools dependencies or `.metal` compilation failure on macOS Tahoe 26.3 (`oldfshndog`).

## Verification bar
```sh
make clean && make && make test
```
All tests in `test_smoke`, `test_slice1` (1,528 checks), `test_slice2` (all 11 Metal dequant kernels + HC + MoE + PLE parity + memory guardrails), and `check-no-mmap` must pass with zero warnings under `-Wall -Wextra -Werror`.
