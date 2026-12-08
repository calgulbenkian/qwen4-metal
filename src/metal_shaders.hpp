// Embedded Metal Shading Language source for the qwen4-metal compute layer.
//
// Contract: specs/SLICE-2-METAL-CORE.md §2-§3 and ARCHITECTURE.md §§2.2, 2.3,
// 2.6. The source is compiled at runtime through
// -[MTLDevice newLibraryWithSource:options:error:] (no xcrun metal, no
// metallib). Every dequantizer reproduces src/dequant.cpp bit-exactly (same
// IEEE operations in the same order, FP contraction disabled) and every dot
// product / reduction accumulates in FP32 registers; quantized weights are
// only ever expanded in registers, never into FP32 GPU buffers.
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
const std::vector<std::string>& metal_kernel_names();

// Kernel-name suffix for a weight format ("f32", "q4_k", ...), or nullptr if
// the Metal matmul / dequant kernels do not support that format.
const char* metal_type_suffix(GGMLType type);

// Shared launch geometry (must match the constants in the MSL source).
inline constexpr uint32_t kMetalSimdWidth = 32;
inline constexpr uint32_t kMetalMatRowsPerTG = 2;     // SIMD-groups (rows) per matmul threadgroup
inline constexpr uint32_t kMetalMatTokTile = 8;       // tokens per matmul threadgroup (GEMM tile)
inline constexpr uint32_t kMetalChunkElems = 16;      // weights dequantized per lane step
inline constexpr uint32_t kMetalReduceThreads = 256;  // threads for row reductions
inline constexpr uint32_t kMetalEltThreads = 256;     // threads for element-wise kernels
inline constexpr uint32_t kMetalRouterMaxExperts = 1024;
inline constexpr uint32_t kMetalRouterMaxK = 64;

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
    uint32_t pad;
};
static_assert(sizeof(MetalMulMatParams) == 48);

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

}  // namespace q4m
