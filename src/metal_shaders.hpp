// Embedded Metal Shading Language source for the qwen4-metal compute layer.
//
// Contract: specs/SLICE-2-METAL-CORE.md §2-§3 and ARCHITECTURE.md §§2.2, 2.3,
// 2.6. The source is compiled at runtime through
// -[MTLDevice newLibraryWithSource:options:error:] (no xcrun metal, no
// metallib). Every dequantizer (dequant_*, get_rows_*) reproduces
// src/dequant.cpp bit-exactly (same IEEE operations in the same order, FP
// contraction disabled) and every dot product / reduction accumulates in FP32
// registers; quantized weights are only ever expanded in registers, never
// into FP32 GPU buffers. The matmul kernels (specs/SLICE-5-PERF-PROFILES.md
// §3) decode 16-weight units with hardware FP16 scale conversion and
// explicit fma (both nibbles of each quant byte per load), so they match the
// FP64 reference within 1e-4 rather than bit for bit; NaN / inf propagate
// (math mode stays safe).
//
// Pure C++ header (no Objective-C).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace q4m {

// The complete MSL library source.
const std::string& metal_shader_source();

// Every kernel function name the library must export. MetalContext::init
// builds one cached pipeline per name and fails closed if any is missing.
// metal_kernel_names() is the Slice 2 core inventory (pinned by
// tests/test_slice2.mm); metal_forward_kernel_names() lists the Slice 3
// forward-pass kernels (token gather, Gated DeltaNet, QSA + indexer, merged
// MoE helpers). metal_perf_kernel_names() lists the Slice 5 decode kernels
// (mul_mv_<type> and mul_mv_id_<type>, the T == 1 GEMV / indexed-expert
// GEMV for every matmul format). init builds pipelines for all three lists;
// the first two stay pinned at their Slice 2 / Slice 3 sizes.
const std::vector<std::string>& metal_kernel_names();
const std::vector<std::string>& metal_forward_kernel_names();
const std::vector<std::string>& metal_perf_kernel_names();
// Slice 8 (specs/SLICE-8-KV-NVFP4-RING.md §3.3): compact QSA KV cache
// kernels (kernel_kv_pack_f16, kernel_kv_pack_nvfp4, kernel_index_score_f16,
// kernel_qsa_attn_f16, kernel_qsa_attn_nvfp4). A separate list so the three
// lists above keep their pinned contents and counts; init loads all four.
const std::vector<std::string>& metal_kv_kernel_names();
// Slice 9 (specs/SLICE-9-PLE-ROOFLINE.md §3.4): bandwidth-roofline matmul
// kernels -- mul_mv_k256_{f32,f16,bf16} (full-SIMD narrow-K GEMV),
// mul_mm_k256_{f32,f16,bf16} (its bit-identical T > 1 twin),
// mul_mv_s8_<11 types> (split-8 wide-K GEMV) and mul_mm_sg_<8 types>
// (simdgroup_float8x8 tiled prefill GEMM). Its own list so the four lists
// above keep their pinned contents and counts; init loads all five.
const std::vector<std::string>& metal_opt_kernel_names();
// Slice 10 (specs/SLICE-10-SPECULATIVE.md §3.1): speculative-decoding
// kernels -- kernel_gdn_recurrence_snap (kernel_gdn_recurrence + per-step
// post-step state snapshots), kernel_ssm_conv_state_snap and
// kernel_ple_conv_state_snap (intermediate conv histories, run before the
// state roll-forward) and kernel_mtp_eh_concat (MTP [enorm(e) | hnorm(h)]
// per-stream concatenation). Its own list so the five lists above keep their
// pinned contents and counts; init loads all six.
const std::vector<std::string>& metal_spec_kernel_names();
// Slice 12B fusions, compact selection, sparse attention and paired KV packing.
const std::vector<std::string>& metal_s12b_kernel_names();
const std::vector<std::string>& metal_s13a_kernel_names();
const std::vector<std::string>& metal_s14a_kernel_names();

// Kernel-name suffix for a weight format ("f32", "q4_k", ...), or nullptr if
// the Metal matmul / dequant kernels do not support that format.
const char* metal_type_suffix(GGMLType type);

// Shared launch geometry (must match the constants in the MSL source).
inline constexpr uint32_t kMetalSimdWidth = 32;
inline constexpr uint32_t kMetalMatSimdGroups = 4;    // SIMD-groups per matmul threadgroup (128 threads)
inline constexpr uint32_t kMetalMvRows = 4;           // output rows per SIMD-group, mul_mv / mul_mv_id (T == 1)
inline constexpr uint32_t kMetalMmRows = 2;           // output rows per SIMD-group, mul_mm / mul_mm_id (T > 1)
inline constexpr uint32_t kMetalMatTokTile = 8;       // tokens per mul_mm SIMD-group (GEMM tile)
inline constexpr uint32_t kMetalChunkElems = 16;      // weights decoded per lane step (one unit)
inline constexpr uint32_t kMetalReduceThreads = 256;  // threads for row reductions
inline constexpr uint32_t kMetalEltThreads = 256;     // threads for element-wise kernels
inline constexpr uint32_t kMetalRouterMaxExperts = 1024;
inline constexpr uint32_t kMetalRouterMaxK = 64;
// Slice 3 forward-pass limits (must match the MSL source).
inline constexpr uint32_t kMetalGdnRowsPerTG = 4;     // (head, value-row) SIMD-groups per recurrence threadgroup
inline constexpr uint32_t kMetalGdnMaxKeyDim = 256;   // head_k_dim <= 32 lanes * 8 registers
inline constexpr uint32_t kMetalAttnMaxHeadDim = 512; // head_dim <= 32 lanes * 16 registers
inline constexpr uint32_t kMetalQsaSimdGroups = 8;    // FlashDecoding SIMD-groups per kernel_qsa_attn (head, t) threadgroup
static_assert(kMetalQsaSimdGroups * kMetalSimdWidth == 256, "kernel_qsa_attn merges one dim per thread over 256-dim tiles");
inline constexpr uint32_t kMetalHeadMaxDim = 1024;    // head_norm_rope threadgroup row
inline constexpr uint32_t kMetalHeadThreads = 128;    // head_norm_rope threadgroup size

// Parameter blocks passed with setBytes. Layouts mirror the MSL structs
// exactly (64-bit fields first, no implicit padding).
struct MetalMulMatParams {
    uint64_t row_bytes;     // bytes per quantized row
    uint64_t expert_bytes;  // bytes per expert matrix (mul_mat_id)
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_tok;
    uint32_t n_chunks;      // ceil(in_dim / 16)
    uint32_t n_expert;
    uint32_t k;             // experts used per token (mul_mat_id)
    uint32_t broadcast_x;   // mul_mat_id: x is [in_dim, T] (1) or [in_dim, k, T] (0)
    uint32_t split;         // matmuls: SIMD-groups splitting one row block's K range (1, 2 or 4)
};
// Rows per threadgroup of each matmul kernel family (split == 1).
inline constexpr uint32_t kMetalMvRowsPerTG = kMetalMatSimdGroups * kMetalMvRows;
inline constexpr uint32_t kMetalMmRowsPerTG = kMetalMatSimdGroups * kMetalMmRows;

// Split-K factor of the matmul kernels: how many SIMD-groups of a threadgroup
// walk disjoint unit ranges of the same rows (partial sums reduced in
// threadgroup memory). A function of in_dim only, so two matmuls over the
// same input (e.g. a merged tensor and its separate halves) sum in the same
// order and agree bit for bit.
inline uint32_t metal_mat_split(uint32_t in_dim) {
    const uint32_t units = (in_dim + kMetalChunkElems - 1) / kMetalChunkElems;
    return units >= 8 * kMetalSimdWidth ? 4u : (units >= 4 * kMetalSimdWidth ? 2u : 1u);
}
static_assert(sizeof(MetalMulMatParams) == 48);

// ---------------------------------------------------------------------------
// Slice 9 matmul dispatch policy (specs/SLICE-9-PLE-ROOFLINE.md §2, §3.4).
// metal_mat_kernel() is a pure function of (type, in_dim, T == 1): never of
// out_dim and never of T's magnitude when T > 1, so a merged matrix and its
// separate halves, and every chunking of a prefill, run the same kernel and
// agree bit for bit.
//  * MvK256 / MmK256: float formats with in_dim == 256 (T == 1 / T > 1). The
//    two share one per-lane arithmetic, so a token's prefill output equals
//    its decode output bit for bit (tests/test_slice8.mm ring parity).
//  * MvS8: T == 1, in_dim >= kMetalS8MinK, every format.
//  * MmSg: T > 1, in_dim >= kMetalSgMinK and in_dim % 32 == 0, for the 8
//    formats metal_mm_sg_supported() lists.
//  * Mv / Mm: the Slice 5 kernels otherwise (unchanged).
// ---------------------------------------------------------------------------
enum class MetalMatKernel : uint32_t { Mv = 0, Mm = 1, MvK256 = 2, MmK256 = 3, MvS8 = 4, MmSg = 5 };
inline constexpr uint32_t kMetalK256Dim = 256;     // narrow-K in_dim (32 lanes x 8 elements)
inline constexpr uint32_t kMetalK256Rows = 4;      // rows per SIMD-group (16 rows per threadgroup)
inline constexpr uint32_t kMetalK256TokTile = 8;   // tokens per mul_mm_k256 threadgroup
inline constexpr uint32_t kMetalS8MinK = 8192;     // split-8 threshold (T == 1)
inline constexpr uint32_t kMetalS8SimdGroups = 8;  // 256 threads per mul_mv_s8 threadgroup
inline constexpr uint32_t kMetalS8Rows = 2;        // rows per mul_mv_s8 threadgroup
// simdgroup_float8x8 GEMM threshold (T > 1). The tile kernel accepts any
// in_dim % 32 == 0; below 512 the Slice 5 GEMM stays, so the small QSA / GDN
// layers whose existing tests pin prefill == token-by-token bits (F32
// in_dim 128) or <= 1e-6 (in_dim 256) keep their Slice 5 kernels.
inline constexpr uint32_t kMetalSgMinK = 512;
inline constexpr uint32_t kMetalSgBm = 32;  // output rows per threadgroup
inline constexpr uint32_t kMetalSgBn = 32;  // tokens per threadgroup
inline constexpr uint32_t kMetalSgBk = 32;  // K step
bool metal_mm_sg_supported(GGMLType type);
MetalMatKernel metal_mat_kernel(GGMLType type, uint32_t in_dim, bool single_token);

struct MetalRmsParams {
    uint32_t n;       // row width
    uint32_t n_rows;
    uint32_t w_len;   // weight length; weight index = (row * n + i) % w_len
    float eps;
};
static_assert(sizeof(MetalRmsParams) == 16);

struct MetalHcParams {
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    float inv_hc;
};
static_assert(sizeof(MetalHcParams) == 16);

struct MetalEltParams {
    uint32_t n;
    float s;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalEltParams) == 16);

struct MetalRouterParams {
    uint32_t n_expert;
    uint32_t n_tok;
    uint32_t k;
    uint32_t pad;
};
static_assert(sizeof(MetalRouterParams) == 16);

struct MetalCombineParams {
    uint32_t n_embd;
    uint32_t k;
    uint32_t n_tok;
    uint32_t pad;
};
static_assert(sizeof(MetalCombineParams) == 16);

struct MetalPleParams {
    uint32_t n_embd;
    uint32_t n_streams;
    uint32_t n_tok;
    uint32_t conv_kernel;
    uint32_t dilation;
    uint32_t hist;
    float inv_sqrt_n;
    uint32_t pad;
};
static_assert(sizeof(MetalPleParams) == 32);

// ---------------------------------------------------------------------------
// Slice 3 forward-pass parameter blocks.
// ---------------------------------------------------------------------------
struct MetalGetRowsParams {
    uint64_t row_bytes;  // bytes per quantized embedding row
    uint32_t n_embd;     // row width
    uint32_t n_tok;
    uint32_t n_rep;      // copies written per token (hc streams)
    uint32_t n_chunks;   // ceil(n_embd / 16)
    uint32_t n_vocab;    // rows in the table (ids >= n_vocab -> NaN)
    uint32_t pad;
};
static_assert(sizeof(MetalGetRowsParams) == 32);

// dst[t * dst_stride + dst_off + i] = src[t * src_stride + src_off + i], i < n_cols
struct MetalSliceParams {
    uint32_t n_cols;
    uint32_t n_tok;
    uint32_t src_stride;
    uint32_t src_off;
    uint32_t dst_stride;
    uint32_t dst_off;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalSliceParams) == 32);

struct MetalGdnGateParams {
    uint32_t n_heads;
    uint32_t n_tok;
    uint32_t beta_stride;
    uint32_t beta_off;
    uint32_t alpha_stride;
    uint32_t alpha_off;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalGdnGateParams) == 32);

struct MetalConvParams {
    uint32_t channels;
    uint32_t n_tok;
    uint32_t taps;        // kernel taps; tap k reads lag (taps - 1 - k)
    uint32_t hist;        // taps - 1 history frames
    uint32_t src_stride;  // floats between consecutive token rows of src
    uint32_t src_off;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalConvParams) == 32);

struct MetalL2Params {
    uint32_t dim;
    uint32_t rows_per_tok;
    uint32_t n_tok;
    uint32_t tok_stride;
    uint32_t row_off;
    float eps;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalL2Params) == 32);

struct MetalGdnParams {
    uint32_t n_v_heads;
    uint32_t n_k_heads;
    uint32_t dk;
    uint32_t dv;
    uint32_t n_tok;
    uint32_t qkv_stride;
    uint32_t q_off;
    uint32_t k_off;
    uint32_t v_off;
    float scale;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalGdnParams) == 48);

struct MetalHeadParams {
    uint32_t n_heads;
    uint32_t dim;
    uint32_t n_rot;
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t pos_step;
    uint32_t pool;
    uint32_t has_norm;
    uint32_t src_tok_stride;
    uint32_t src_head_stride;
    uint32_t src_off;
    uint32_t dst_tok_stride;
    uint32_t dst_head_stride;
    float eps;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalHeadParams) == 64);

struct MetalScoreParams {
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t nb;
    uint32_t n_heads;
    uint32_t dim;
    float scale;
    uint32_t pad;
};
static_assert(sizeof(MetalScoreParams) == 32);

struct MetalHcPostParams {
    uint32_t lr, hc, n_tok, want_inj;
    float inv_hc;
};
static_assert(sizeof(MetalHcPostParams) == 20);

// Compact selection uses pad0 as write_mask (0 disabled, 1 float, 2 legacy uint).
// Sparse attention reuses MetalAttnParams with nb = selected row stride (budget).
struct MetalSelectParams {
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t nb;
    uint32_t budget;
    uint32_t pad0, pad1, pad2;
};
static_assert(sizeof(MetalSelectParams) == 32);

struct MetalAttnParams {
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t nb;
    uint32_t use_mask;
    uint32_t gate_stride;
    uint32_t gate_head_stride;
    uint32_t gate_off;
    float scale;
};
static_assert(sizeof(MetalAttnParams) == 48);

// Slice 8 KV packing (kernel_kv_pack_f16 / kernel_kv_pack_nvfp4): token t of
// src (row t * src_stride + src_off) is written to destination row pos0 + t.
//  * f16: n_cols halfs per destination row.
//  * nvfp4: n_kv heads of head_dim elements (head_dim % 16 == 0), each packed
//    into head_bytes = (head_dim / 16) * 8 nibble bytes followed by the FP16
//    group scales padded to a 4-byte multiple; row = n_kv * head_bytes.
struct MetalKvPackParams {
    uint32_t n_tok;
    uint32_t src_stride;
    uint32_t src_off;
    uint32_t pos0;
    uint32_t n_cols;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t head_bytes;
};
static_assert(sizeof(MetalKvPackParams) == 32);

struct MetalSplitParams {
    uint32_t n;       // half width (n_ff)
    uint32_t n_rows;
    uint32_t pad0, pad1;
};
static_assert(sizeof(MetalSplitParams) == 16);

}  // namespace q4m
