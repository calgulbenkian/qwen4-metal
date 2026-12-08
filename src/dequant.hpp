// Exact CPU row dequantizers (GGML block layouts), used for Engram row
// dequantization at runtime and as the golden reference for Metal kernels.
//
// Contract: specs/SLICE-1-GGUF-ENGRAM.md §2. Arithmetic order matches the
// GGML reference (dequantize_row_*) so results are bit-identical for the same
// input bytes.
#pragma once

#include <cstdint>
#include <string>

#include "gguf.hpp"

namespace q4m {

// Exact IEEE-754 binary16 -> binary32 (zero, subnormals, inf, NaN payloads).
float f16_to_f32(uint16_t h);
// bfloat16 -> binary32 (exact: upper 16 bits of the float32 pattern).
float bf16_to_f32(uint16_t h);

// GGML IQ4_NL / IQ4_XS non-linear codebook.
extern const int8_t kValuesIQ4NL[16];

// True for the formats dequant_row implements:
// F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS.
bool dequant_supported(GGMLType type);

// Dequantizes `n_elems` values from `src` (which must hold exactly
// ggml_row_bytes(type, n_elems) bytes) into `dst`. Fails closed (returns false,
// writes nothing meaningful) for unsupported types, n_elems <= 0, or n_elems
// not a multiple of the type's block size.
bool dequant_row(GGMLType type, const uint8_t* src, float* dst, int64_t n_elems, std::string* err = nullptr);

}  // namespace q4m
