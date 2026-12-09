# SLICE 8 — Native `NVFP4` / `FP16` QSA KV Cache + 4-Slot Indexer Ring Buffer

Binding specification for PR #9 (`feature/s8-kv-nvfp4-ring`, branching from `main` @ `377e035`).

## 1. Purpose & Motivation

In `Qwen4-35B-A3B`, the 30 Gated DeltaNet layers require O(1) flat recurrent state (~64 MiB), whereas the 10 Qwen Sparse Attention (QSA) layers currently allocate FP32 `k_`, FP32 `v_`, FP32 `idx_raw_` (full `max_ctx` unpooled raw keys!), and FP32 `idx_pool_` (`46.25 KiB/tok`, or `1.48 GiB` at 32K and `5.92 GiB` at 128K).

Slice 8 delivers two orthogonal memory reductions that preserve the strict zero-RAM Engram (`F_NOCACHE` + `pread`, zero `mmap`) and zero-external-dependency invariants:
1. **O(1) 4-Slot Indexer Tail Ring Buffer:** Replaces full-context `idx_raw_` (`max_ctx * idx_dim * 4`) with an O(1) `idx_tail_` buffer of size `ratio * idx_dim * 4` (`2 KiB/layer`, `20 KiB` total across 10 QSA layers — bit-identical to full `idx_raw_` across any prefill chunking).
2. **Native `--kv-cache f32|f16|nvfp4` QSA KV Storage & Metal Attention:** Adds compact `FP16` (`20.6 KiB/tok`, `2.24x` smaller) and `NVFP4` (`6.88 KiB/tok`, `6.73x` smaller; `220 MiB` at 32K and `880 MiB` at 128K across all 10 QSA layers) with fused Metal pack/dequant FlashDecoding kernels so `32K-128K` contexts fit comfortably even on a 32 GB M1 Max.

## 2. Hard Guardrails (NEVER List)

- **Zero external libraries, zero `mmap`, zero compiler warnings:** `-std=c++20 -O3 -Wall -Wextra -Werror`, `make check-no-mmap` PASS, `make check-headers` PASS.
- **Pinned kernel lists untouched:** `metal_kernel_names()`, `metal_forward_kernel_names()`, and `metal_perf_kernel_names()` MUST keep their exact existing contents and counts. Register the new Slice 8 kernels in a new `metal_kv_kernel_names()` list loaded by `MetalContext::init()`.
- **Exact backward compatibility for `KvCacheType::F32`:** Default `QsaDims::kv_type` and `EngineOptions::kv_cache` remain `KvCacheType::F32` so all existing Slice 1–7 tests keep exact numerical parity (`kernel_qsa_attn`, FP32 `k_`/`v_`/`idx_pool_`, Safe math mode, `fp contract(off)`).
- **Only update `tests/test_slice7.mm:639`** to reflect the ring buffer snapshot formula (`(np % kRatio) * kIdxD` instead of `np * kIdxD`). Do NOT loosen any tolerance or weaken any check in `test_slice1` through `test_slice7`.

## 3. Exact Contracts

### 3.1 `KvCacheType` & `QsaDims` (`src/metal_ops.hpp`, `src/metal_ops.mm`)

```cpp
enum class KvCacheType : uint8_t { F32 = 0, F16 = 1, NVFP4 = 2 };
const char* kv_cache_type_name(KvCacheType t);               // "f32", "f16", "nvfp4"
bool parse_kv_cache_type(std::string_view s, KvCacheType* out);  // exact lowercase, fail-closed
```

- Add `KvCacheType kv_type = KvCacheType::F32;` to `QsaDims`.
- `QsaDims::valid()` MUST fail closed if:
  - `kv_type` is not one of `F32`, `F16`, `NVFP4`.
  - `kv_type == KvCacheType::NVFP4 && (head_dim % 16 != 0)` (NVFP4 uses 16-element quantization groups).
- Helper `qsa_kv_head_bytes(KvCacheType t, uint32_t head_dim)` and `qsa_kv_row_bytes(KvCacheType t, uint32_t n_kv, uint32_t head_dim)`:
  - `F32`: `head_bytes = head_dim * 4`
  - `F16`: `head_bytes = head_dim * 2`
  - `NVFP4`: `n_grp = head_dim / 16`; `nibble_bytes = n_grp * 8`; `scale_bytes = ((n_grp * 2 + 3) / 4) * 4` (4-byte aligned); `head_bytes = nibble_bytes + scale_bytes` (`128 + 32 = 160` bytes for `head_dim = 256`, 32-byte aligned!).
  - `row_bytes = n_kv * head_bytes` (always a multiple of 4 bytes; check overflow via 64-bit math).

### 3.2 4-Slot Indexer Tail Ring Buffer (`QsaCache` & `qsa_forward`)

- Replace `QsaCache::idx_raw_` with `QsaCache::idx_tail_` (accessor `idx_tail()`):
  - Allocated size when `d.indexer()`: `static_cast<uint64_t>(d.ratio) * d.idx_dim * sizeof(float)` bytes (independent of `max_ctx`!).
  - `idx_pool_` storage:
    - When `d.kv_type == KvCacheType::F32`: FP32 `nb_max * idx_dim * 4` bytes (bit-identical to Slice 3/5/7).
    - When `d.kv_type != KvCacheType::F32`: FP16 `nb_max * idx_dim * 2` bytes (`nb_max = max(1, max_ctx / ratio)`).
- In `qsa_forward`:
  - `tail = pos0 % R` (`0..R-1`), `b_lo = pos0 / R`, `b_hi = (pos0 + T) / R`, `new_tail = (pos0 + T) % R`.
  - Allocate arena scratch `idx_chunk` of `(tail + T) * I * 4` bytes.
  - If `tail > 0`: `slice_cols(ctx, idx_tail_, I, 0, I, tail, idx_chunk, I, 0, err)` copies the incomplete prefix `[0..tail)` into `idx_chunk[0..tail)`.
  - Project `idx_k` via `mul_mat` into `idx_chunk.at(static_cast<uint64_t>(tail) * I * 4)`.
  - If `b_hi > b_lo`:
    - `b_lo * R == pos0 - tail`, so `idx_chunk[0 .. (b_hi - b_lo) * R * I)` holds every raw key for the newly completed blocks `[b_lo, b_hi)`.
    - For `F32`: run `head_norm_rope` (`jp`) from `idx_chunk` straight into `idx_pool_.at(b_lo * I * 4)`.
    - For `F16` / `NVFP4`: run `head_norm_rope` (`jp`) into arena scratch `idx_pool_tmp` (`(b_hi - b_lo) * I * 4` bytes), then pack to FP16 into `idx_pool_.at(b_lo * I * 2)` via `kernel_kv_pack_f16`.
  - If `new_tail > 0`: copy `new_tail` rows from `idx_chunk.at(static_cast<uint64_t>(b_hi - b_lo) * R * I * 4)` into `idx_tail_` via `slice_cols`.
  - When scoring (`nb = b_hi > 0`): dispatch `kernel_index_score` (FP32 `idx_pool_`) when `kv_type == F32`, or `kernel_index_score_f16` (FP16 `idx_pool_`) when `kv_type != F32`.

### 3.3 Exact `NVFP4` Quantization Format & Metal Kernels (`src/metal_shaders.{hpp,cpp}`)

- **FP4 E2M1 16-entry signed LUT (bit 3 = sign, bits 0..2 = magnitude):**
  - Positive levels: `{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f}`.
  - Negative levels (codes `8..15`): `{-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f}`.
  - Midpoint thresholds for nearest-level rounding of `a = fabs(x) / scale` (where `scale = float(half(amax / 6.0f))`):
    - `< 0.25 -> 0`, `< 0.75 -> 1`, `< 1.25 -> 2`, `< 1.75 -> 3`, `< 2.5 -> 4`, `< 3.5 -> 5`, `< 5.0 -> 6`, `else -> 7`.
    - `code = (signbit(x) ? 8u : 0u) | mag_idx`.
  - **Edge cases (fail-closed / NaN-preserving):**
    - If ANY of the 16 elements in a group is non-finite (`!isfinite(x)`): store `scale = half(NAN)` and zero nibbles so `dequant = NAN` propagates cleanly (matching FP32 NaN propagation!).
    - If `amax == 0.0f`: store `scale = half(0.0f)` and zero nibbles (`dequant = 0.0f`, NEVER `0.0f / 0.0f`!).
    - If `amax > 0.0f` and `half(amax / 6.0f) == half(0.0f)` (subnormal underflow below FP16 min subnormal): clamp `scale` to smallest positive FP16 subnormal `as_type<half>(ushort(1))` so division by zero never occurs.
- **Per-head packed byte layout in `k_` / `v_` (stride = `head_bytes = n_grp * 8 + scale_bytes`):**
  - First `n_grp * 8` bytes: packed nibble bytes; byte `k` stores element `2*k` in bits `[3:0]` and element `2*k + 1` in bits `[7:4]`.
  - Next `n_grp * 2` bytes (at byte offset `n_grp * 8`, padded to 4-byte multiple): `half scales[n_grp]` (`scales[g]` is the FP16 scale for elements `[16*g, 16*g + 16)`).
  - For `head_dim = 256` (`n_grp = 16`): `128` nibble bytes + `32` scale bytes = `160` bytes per head (32-byte aligned!).
- **5 New Kernels in `metal_kv_kernel_names()`:**
  1. `kernel_kv_pack_f16`: packs strided FP32 rows `[T, src_stride]` at `src_off` (`n_cols` elements per token) into `half` rows at `dst[pos0 + t]`. Used for K (from `k_tmp`), V (directly from `vsrc`), and FP16 `idx_pool_`.
  2. `kernel_kv_pack_nvfp4`: packs strided FP32 rows `[T, src_stride]` at `src_off` (`n_kv` heads of `head_dim` elements, `head_dim % 16 == 0`) into packed NVFP4 heads at `dst[pos0 + t]`. One thread per `(t, kv_head, group)` handles all 16 elements of its group cleanly without threadgroup sync.
  3. `kernel_index_score_f16`: identical to `kernel_index_score`, reading `device const half* kp` and casting each element to `float` before the FP32 dot product.
  4. `kernel_qsa_attn_f16`: identical 8-SG FlashDecoding algorithm to `kernel_qsa_attn` (same `QSA_NSG = 8`, `QSA_TILE = 256`, `precise::exp`, Safe math mode, empty-SG `sm_l[s] != 0.0f` merge, NaN propagation), reading `packed_half4` -> `float4` in the `hd == 256` fast path and `float(kr[i])` in the general `hd <= 512` path.
  5. `kernel_qsa_attn_nvfp4`: identical 8-SG FlashDecoding algorithm, reading packed NVFP4 K and V:
     - `hd == 256` fast path: lane `l` reads `ushort` (4 nibbles at byte offset `l*2`) + `half` scale `scales[l >> 2]` for `o0 = l*4`, and `ushort` (at byte offset `64 + l*2`) + `half` scale `scales[8 + (l >> 2)]` for `o1 = 128 + l*4`, decoding 4 elements in registers via constant `kFp4E2M1` LUT!
     - General `hd <= 512` (`hd % 16 == 0`) path: lane reads nibble `(nibbles[i >> 1] >> ((i & 1) * 4)) & 0xF` and `float(scales[i >> 4])`.

### 3.4 `EngineOptions`, `EngineSnapshot`, CLI & Server (`src/qwen4_model.{hpp,mm}`, `src/main.mm`, `src/server.cpp`)

- Add `KvCacheType kv_cache = KvCacheType::F32;` to `EngineOptions` (default `F32`).
- Update `EngineSnapshot`:
  - Add `std::vector<uint8_t> kv_bytes;` for non-FP32 QSA `k_`, `v_`, and `idx_pool_` segments (`kv_bytes` stays empty when `kv_cache == F32`).
  - `host_bytes()` includes `kv_bytes.capacity()`.
  - `clear()` frees `kv_bytes` (`std::vector<uint8_t>().swap(kv_bytes)`).
  - `fingerprint()` mixes `static_cast<uint64_t>(L.qsa.kv_type)` so snapshots across different KV modes fail closed.
  - `state_segments()` saves `(np % ratio) * idx_dim` floats for `idx_tail_` (instead of `np * idx_dim`), and copies `k_`, `v_`, `idx_pool_` into `data` (for `F32`) or `kv_bytes` (for `F16` / `NVFP4`).
  - `snapshot_bytes()` returns exact `data_bytes + kv_bytes + history_bytes` with overflow saturation.
  - `restore_snapshot()` zeroes unused KV rows `[snap.n_past, n_past)`, unused `idx_pool_` blocks `[snap.n_past / R, n_past / R)`, AND unused tail slots `[(snap.n_past % R) * I, R * I)` of `idx_tail_`.
  - Update `arena_bytes(T)` to account for `idx_chunk`, `k_tmp` (when `kv_type != F32`), and `idx_pool_tmp` (when `kv_type != F32 && indexer`).
- CLI (`src/main.mm`):
  - Add `--kv-cache f32|f16|nvfp4` (default `f32`; fails closed with non-zero exit + clear stderr error on unknown value).
  - Print `kv_cache` in load/serve operational banner.
- Server (`src/server.cpp`):
  - Report `"kv_cache": kv_cache_type_name(opt.engine.kv_cache)` in `GET /health`.

## 4. Required Verification (`tests/test_slice8.mm` + `Makefile`)

Wire `build/test_slice8` into `Makefile` (`test` target) and verify ALL of the following:
1. **Kernel inventory:** `metal_kernel_names()` (47), `metal_forward_kernel_names()` (24), `metal_perf_kernel_names()` (22) unchanged; `metal_kv_kernel_names()` has 5 entries and all compile cleanly.
2. **4-slot indexer ring buffer:** `idx_tail().bytes() == ratio * idx_dim * 4` independent of `max_ctx` (tested at `max_ctx = 64` and `max_ctx = 32768`); chunked prefill (`1, 3, 5, 7` splits crossing block boundaries) matches token-by-token and FP64 reference bit-for-bit on block selection masks and within `1e-5` on output.
3. **Exact `NVFP4` & `F16` kernel verification against independent CPU FP64 quantized-KV reference:**
   - Independent CPU reference implements the exact IEEE FP16 round-trip and exact FP4 E2M1 quantize/dequantize + FP64 online softmax.
   - Metal `kernel_qsa_attn_f16` and `kernel_qsa_attn_nvfp4` match their respective CPU quantized-KV FP64 references within **`< 1e-4`** across `hd = 64, 128, 256, 320, 512`, edge positions `pos = 0, 1, 7, 8, 63, 520`, random sparse masks, empty-SG masks, all-zero groups (`amax == 0`), subnormal scales, and NaN propagation (including "masked NaN must not leak").
   - Launch-invariance: multi-token launch equals per-token launches bit-for-bit.
   - Fail-closed validation: `NVFP4` rejects `head_dim % 16 != 0`.
4. **Long-context (`> 2,048` tokens) active Block-4 top-2048 sparse parity (`pos = 2100..4100`):**
   - Real QSA dimensions (`n_head = 16`, `n_kv = 2`, `head_dim = 256`, `rope_dim = 64`, `idx_n_head = 4`, `idx_dim = 128`, `idx_rope_dim = 64`, `ratio = 4`, `top_k = 2048`, `max_ctx = 4200`), where `budget = 512` blocks out of `~1,025` causal blocks is actively sparse!
   - Verify exact GPU block selection mask vs FP64 reference, verify `F16` and `NVFP4` attention outputs match CPU quantized-KV FP64 reference `< 1e-4` AND maintain high fidelity (`cosine > 0.999` for `F16`, `cosine > 0.99` for `NVFP4`) against unquantized FP64 reference!
5. **Full 4-layer model + `EngineSnapshot` round-trip for `F16` and `NVFP4`:**
   - `forward(A+B)` equals `forward(A) -> save_snapshot -> reset_state -> restore_snapshot -> forward(B)` bit-for-bit (including non-multiple-of-4 `n_past` so `idx_tail_` restore is exercised!).
   - Cross-`kv_type` snapshot (`F32` -> `NVFP4`, `F16` -> `NVFP4`) fails closed on `fingerprint` mismatch; `snapshot_bytes()` equals exact payload bytes.
6. **Measured GPU RAM scaling proof across 10 real-dim QSA layers:**
   - Measure `ctx.allocated_bytes()` for 10 real-dim QSA caches at `max_ctx = 32768` (`F32` vs `F16` vs `NVFP4`) and `max_ctx = 131072` (`NVFP4`), asserting:
     - `F16` @ 32K < `700 MiB` (`> 2.1x` smaller than `F32`)
     - `NVFP4` @ 32K < `250 MiB` (`> 6.0x` smaller than `F32`)
     - `NVFP4` @ 128K < `900 MiB` (fits comfortably on 32 GB M1 Max alongside 19.5 GiB weights!)
7. **CLI & `/health`:** `--kv-cache f32|f16|nvfp4` valid flags + invalid value refusal + `/health` `"kv_cache"` field.
