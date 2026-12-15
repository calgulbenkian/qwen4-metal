// Embedded MSL kernels (see metal_shaders.hpp for the contract).
#include "metal_shaders.hpp"

namespace q4m {

namespace {

// ---------------------------------------------------------------------------
// Part 1: prelude, byte helpers, bit-exact dequantizers.
// ---------------------------------------------------------------------------
const char* const kSrcPrelude = R"MSL(
#include <metal_stdlib>
using namespace metal;

// Reference arithmetic: IEEE-correct functions and no FP contraction, so the
// in-register dequantizers reproduce src/dequant.cpp bit for bit.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define SIMD_W 32
#define MAT_NSG 4      // SIMD-groups per matmul threadgroup (128 threads)
#define MV_NR 4        // output rows per SIMD-group: mul_mv / mul_mv_id (T == 1)
#define MM_NR 2        // output rows per SIMD-group: mul_mm / mul_mm_id (T > 1)
#define MM_TT 8        // tokens per SIMD-group: mul_mm
#define CHUNK 16       // weights dequantized per lane step
#define ROUTER_MAX_K 64

enum {
    FMT_F32 = 0, FMT_F16 = 1, FMT_BF16 = 2, FMT_Q4_0 = 3, FMT_Q5_0 = 4, FMT_Q8_0 = 5,
    FMT_Q4_K = 6, FMT_Q5_K = 7, FMT_Q6_K = 8, FMT_IQ4_NL = 9, FMT_IQ4_XS = 10,
};

struct MulMatParams {
    ulong row_bytes;
    ulong expert_bytes;
    uint in_dim;
    uint out_dim;
    uint n_tok;
    uint n_chunks;
    uint n_expert;
    uint k;
    uint broadcast_x;
    uint split;   // SIMD-groups sharing one row block (split-K): 1, 2 or 4
};

struct RmsParams { uint n; uint n_rows; uint w_len; float eps; };
struct HcParams { uint n_embd; uint hc; uint n_tok; float inv_hc; };
struct EltParams { uint n; float s; uint pad0; uint pad1; };
struct RouterParams { uint n_expert; uint n_tok; uint k; uint pad; };
struct CombineParams { uint n_embd; uint k; uint n_tok; uint pad; };
struct PleParams {
    uint n_embd; uint n_streams; uint n_tok; uint conv_kernel;
    uint dilation; uint hist; float inv_sqrt_n; uint pad;
};

constant float kvalues_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
};

inline ushort rd16(device const uchar* p) { return ushort(p[0]) | ushort(ushort(p[1]) << 8); }
inline uint rd32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
// Exact binary16 -> binary32 (zero, subnormal, inf, NaN), mirroring
// q4m::f16_to_f32 in integer arithmetic so no GPU conversion mode can differ.
inline float f16_bits_to_f32(ushort h) {
    const uint sign = uint(h & 0x8000u) << 16;
    const uint ex = (uint(h) >> 10) & 0x1Fu;
    uint mant = uint(h) & 0x3FFu;
    uint bits;
    if (ex == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -1;
            do { ++e; mant <<= 1; } while ((mant & 0x400u) == 0u);
            mant &= 0x3FFu;
            bits = sign | (uint(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (ex == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((ex + uint(127 - 15)) << 23) | (mant << 13);
    }
    return as_type<float>(bits);
}
inline float h2f(device const uchar* p) { return f16_bits_to_f32(rd16(p)); }
inline float bf16_bits_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }

inline float sigmoid_f(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + precise::exp(-x)); }

// GGML get_scale_min_k4.
inline void get_scale_min_k4(int j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = uchar((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = uchar((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

// deq16<FMT>(row, c, n, w): dequantizes the 16 contiguous row elements
// [16c, 16c + 16) into w. Quantized formats always yield whole chunks (their
// block sizes are multiples of 16); float formats zero-fill past n.
template <int FMT>
inline void deq16(device const uchar* row, uint c, uint n, thread float* w);

template <>
inline void deq16<FMT_F32>(device const uchar* row, uint c, uint n, thread float* w) {
    device const float* f = (device const float*)row;
    for (uint j = 0; j < CHUNK; ++j) {
        const uint e = c * CHUNK + j;
        w[j] = e < n ? f[e] : 0.0f;
    }
}

template <>
inline void deq16<FMT_F16>(device const uchar* row, uint c, uint n, thread float* w) {
    device const ushort* f = (device const ushort*)row;
    for (uint j = 0; j < CHUNK; ++j) {
        const uint e = c * CHUNK + j;
        w[j] = e < n ? f16_bits_to_f32(f[e]) : 0.0f;
    }
}

template <>
inline void deq16<FMT_BF16>(device const uchar* row, uint c, uint n, thread float* w) {
    device const ushort* f = (device const ushort*)row;
    for (uint j = 0; j < CHUNK; ++j) {
        const uint e = c * CHUNK + j;
        w[j] = e < n ? bf16_bits_to_f32(f[e]) : 0.0f;
    }
}

template <>
inline void deq16<FMT_Q4_0>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 1) * 18;
    const float d = h2f(b);
    device const uchar* qs = b + 2;
    if ((c & 1u) == 0u) {
        for (uint j = 0; j < 16; ++j) w[j] = float(int(qs[j] & 0x0F) - 8) * d;
    } else {
        for (uint j = 0; j < 16; ++j) w[j] = float(int(qs[j] >> 4) - 8) * d;
    }
}

template <>
inline void deq16<FMT_Q5_0>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 1) * 22;
    const float d = h2f(b);
    const uint qh = rd32(b + 2);
    device const uchar* qs = b + 6;
    if ((c & 1u) == 0u) {
        for (uint j = 0; j < 16; ++j) {
            const uint xh = ((qh >> (j + 0)) << 4) & 0x10u;
            const int x0 = int((uint(qs[j]) & 0x0Fu) | xh) - 16;
            w[j] = float(x0) * d;
        }
    } else {
        for (uint j = 0; j < 16; ++j) {
            const uint xh = (qh >> (j + 12)) & 0x10u;
            const int x1 = int((uint(qs[j]) >> 4) | xh) - 16;
            w[j] = float(x1) * d;
        }
    }
}

template <>
inline void deq16<FMT_Q8_0>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 1) * 34;
    const float d = h2f(b);
    device const uchar* qs = b + 2 + (c & 1u) * 16;
    for (uint j = 0; j < 16; ++j) w[j] = float(as_type<char>(qs[j])) * d;
}

template <>
inline void deq16<FMT_IQ4_NL>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 1) * 18;
    const float d = h2f(b);
    device const uchar* qs = b + 2;
    if ((c & 1u) == 0u) {
        for (uint j = 0; j < 16; ++j) w[j] = d * kvalues_iq4nl[qs[j] & 0xF];
    } else {
        for (uint j = 0; j < 16; ++j) w[j] = d * kvalues_iq4nl[qs[j] >> 4];
    }
}

template <>
inline void deq16<FMT_Q4_K>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 4) * 144;
    const uint c16 = c & 15u;
    const float d = h2f(b);
    const float dmin = h2f(b + 2);
    device const uchar* scales = b + 4;
    const uint grp = c16 >> 2, sub = c16 & 3u;
    uchar sc, m;
    get_scale_min_k4(int(2 * grp + (sub >> 1)), scales, sc, m);
    const float d1 = d * float(sc);
    const float m1 = dmin * float(m);
    device const uchar* q = b + 16 + grp * 32 + (sub & 1u) * 16;
    if (sub < 2u) {
        for (uint j = 0; j < 16; ++j) w[j] = d1 * float(q[j] & 0xF) - m1;
    } else {
        for (uint j = 0; j < 16; ++j) w[j] = d1 * float(q[j] >> 4) - m1;
    }
}

template <>
inline void deq16<FMT_Q5_K>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 4) * 176;
    const uint c16 = c & 15u;
    const float d = h2f(b);
    const float dmin = h2f(b + 2);
    device const uchar* scales = b + 4;
    device const uchar* qh = b + 16;
    device const uchar* ql = b + 48;
    const uint grp = c16 >> 2, sub = c16 & 3u;
    uchar sc, m;
    get_scale_min_k4(int(2 * grp + (sub >> 1)), scales, sc, m);
    const float d1 = d * float(sc);
    const float m1 = dmin * float(m);
    const uint l0 = (sub & 1u) * 16;
    if (sub < 2u) {
        const uint u = 1u << (2 * grp);
        for (uint j = 0; j < 16; ++j) {
            const uint l = l0 + j;
            const uint v = (uint(ql[grp * 32 + l]) & 0xFu) + ((uint(qh[l]) & u) ? 16u : 0u);
            w[j] = d1 * float(v) - m1;
        }
    } else {
        const uint u = 2u << (2 * grp);
        for (uint j = 0; j < 16; ++j) {
            const uint l = l0 + j;
            const uint v = (uint(ql[grp * 32 + l]) >> 4) + ((uint(qh[l]) & u) ? 16u : 0u);
            w[j] = d1 * float(v) - m1;
        }
    }
}

template <>
inline void deq16<FMT_Q6_K>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 4) * 210;
    const uint c16 = c & 15u;
    const uint hf = c16 >> 3;          // 128-element half
    const uint quad = (c16 & 7u) >> 1; // 32-element quadrant within the half
    const uint lh = c16 & 1u;          // l range [16 lh, 16 lh + 16)
    device const uchar* ql = b + hf * 64 + ((quad & 1u) ? 32u : 0u);
    device const uchar* qh = b + 128 + hf * 32;
    const float d = h2f(b + 208);
    const float sc = float(as_type<char>(b[192 + hf * 8 + lh + 2 * quad]));
    const uint shift = 2 * quad;
    for (uint j = 0; j < 16; ++j) {
        const uint l = lh * 16 + j;
        const uint lo = (quad >= 2u) ? (uint(ql[l]) >> 4) : (uint(ql[l]) & 0xFu);
        const int q = int(lo | (((uint(qh[l]) >> shift) & 3u) << 4)) - 32;
        w[j] = d * sc * float(q);
    }
}

template <>
inline void deq16<FMT_IQ4_XS>(device const uchar* row, uint c, uint, thread float* w) {
    device const uchar* b = row + ulong(c >> 4) * 136;
    const uint c16 = c & 15u;
    const float d = h2f(b);
    const uint scales_h = rd16(b + 2);
    device const uchar* scales_l = b + 4;
    const uint ib = c16 >> 1;
    const int ls = int((uint(scales_l[ib / 2]) >> (4 * (ib % 2))) & 0xFu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
    const float dl = d * float(ls - 32);
    device const uchar* qs = b + 8 + ib * 16;
    if ((c16 & 1u) == 0u) {
        for (uint j = 0; j < 16; ++j) w[j] = dl * kvalues_iq4nl[qs[j] & 0xF];
    } else {
        for (uint j = 0; j < 16; ++j) w[j] = dl * kvalues_iq4nl[qs[j] >> 4];
    }
}
)MSL";

// ---------------------------------------------------------------------------
// Part 2: quantized GEMV / GEMM, indexed expert matmul, dequant (tests).
// ---------------------------------------------------------------------------
const char* const kSrcMatmul = R"MSL(
// ---------------------------------------------------------------------------
// Fast matmul path (Slice 5): GEMV (mul_mv_*, T == 1), GEMM (mul_mm_*,
// T > 1) and indexed expert GEMV (mul_mv_id_* / mul_mm_id_*).
//
// A row is walked in "units" of 16 weights (= CHUNK; n_units = n_chunks).
// Each unit pairs w[0..8) with x[xa .. xa + 8) and w[8..16) with
// x[xb .. xb + 8). For the nibble formats one unit is 8 quant bytes whose
// low AND high nibbles are both used (each byte, block scale and min is
// decoded once per unit), so the two x segments are the low- and
// high-nibble positions of those bytes. Lane L takes units L, L + 32, ...;
// consecutive lanes read consecutive quant bytes.
//
// FP16 scales use the hardware conversion float(as_type<half>(...)) (exact
// for every finite, zero, subnormal, inf and NaN value); products use
// explicit fma (fused even under fp contract(off)); x is read as
// packed_float4 (4-byte alignment, which every FP32 binding has, so any
// binding offset is legal) and the float formats fall back to a scalar loop
// for the partial last unit when in_dim % 16 != 0. Rows past out_dim are
// clamped to a valid row for loading and never stored.
// ---------------------------------------------------------------------------
inline float half_at(device const uchar* p) { return float(as_type<half>(rd16(p))); }
inline float4 ld4(device const float* p) { return float4(*((device const packed_float4*)p)); }

// x offsets of unit u's two 8-element segments.
template <int FMT>
inline void unit_x(uint u, thread uint& xa, thread uint& xb) {
    if (FMT == FMT_Q4_0 || FMT == FMT_Q5_0 || FMT == FMT_IQ4_NL) {
        xa = (u >> 1) * 32u + (u & 1u) * 8u;  // half-block: bytes [8h, 8h + 8)
        xb = xa + 16u;
    } else if (FMT == FMT_Q4_K || FMT == FMT_Q5_K) {
        const uint j = u & 15u;
        xa = (u >> 4) * 256u + (j >> 2) * 64u + (j & 3u) * 8u;  // group j/4, bytes 8 (j%4) ..
        xb = xa + 32u;
    } else if (FMT == FMT_Q6_K) {
        const uint j = u & 15u;
        xa = (u >> 4) * 256u + (j >> 3) * 128u + ((j >> 2) & 1u) * 32u + (j & 3u) * 8u;
        xb = xa + 64u;
    } else if (FMT == FMT_IQ4_XS) {
        const uint j = u & 15u;
        xa = (u >> 4) * 256u + (j >> 1) * 32u + (j & 1u) * 8u;
        xb = xa + 16u;
    } else {  // F32 / F16 / BF16 / Q8_0: 16 contiguous elements
        xa = u * 16u;
        xb = xa + 8u;
    }
}

// The 16 weights of unit u of a row.
template <int FMT>
inline void unit_w(device const uchar* row, uint u, thread float* w);

template <>
inline void unit_w<FMT_F32>(device const uchar* row, uint u, thread float* w) {
    device const float* f = (device const float*)row + ulong(u) * 16;
    for (uint k = 0; k < 4; ++k) {
        const float4 v = float4(*((device const packed_float4*)(f + 4 * k)));
        w[4 * k + 0] = v.x; w[4 * k + 1] = v.y; w[4 * k + 2] = v.z; w[4 * k + 3] = v.w;
    }
}

template <>
inline void unit_w<FMT_F16>(device const uchar* row, uint u, thread float* w) {
    device const half* f = (device const half*)row + ulong(u) * 16;
    for (uint k = 0; k < 4; ++k) {
        const float4 v = float4(half4(*((device const packed_half4*)(f + 4 * k))));
        w[4 * k + 0] = v.x; w[4 * k + 1] = v.y; w[4 * k + 2] = v.z; w[4 * k + 3] = v.w;
    }
}

template <>
inline void unit_w<FMT_BF16>(device const uchar* row, uint u, thread float* w) {
    device const ushort* f = (device const ushort*)row + ulong(u) * 16;
    for (uint k = 0; k < 4; ++k) {
        const ushort4 v = ushort4(*((device const packed_ushort4*)(f + 4 * k)));
        w[4 * k + 0] = bf16_bits_to_f32(v.x); w[4 * k + 1] = bf16_bits_to_f32(v.y);
        w[4 * k + 2] = bf16_bits_to_f32(v.z); w[4 * k + 3] = bf16_bits_to_f32(v.w);
    }
}

template <>
inline void unit_w<FMT_Q8_0>(device const uchar* row, uint u, thread float* w) {
    device const uchar* b = row + ulong(u >> 1) * 34;
    const float d = half_at(b);
    device const char* q = (device const char*)(b + 2 + (u & 1u) * 16);
    for (uint k = 0; k < 16; ++k) w[k] = float(q[k]) * d;
}

template <>
inline void unit_w<FMT_Q4_0>(device const uchar* row, uint u, thread float* w) {
    device const uchar* b = row + ulong(u >> 1) * 18;
    const float d = half_at(b);
    device const uchar* q = b + 2 + (u & 1u) * 8;
    for (uint k = 0; k < 8; ++k) {
        const uint v = q[k];
        w[k] = float(int(v & 0xFu) - 8) * d;
        w[8 + k] = float(int(v >> 4) - 8) * d;
    }
}

template <>
inline void unit_w<FMT_Q5_0>(device const uchar* row, uint u, thread float* w) {
    device const uchar* b = row + ulong(u >> 1) * 22;
    const float d = half_at(b);
    const uint qh = rd32(b + 2);
    const uint h8 = (u & 1u) * 8;
    device const uchar* q = b + 6 + h8;
    for (uint k = 0; k < 8; ++k) {
        const uint v = q[k], e = h8 + k;
        const uint lo = (v & 0xFu) | (((qh >> e) & 1u) << 4);
        const uint hi = (v >> 4) | (((qh >> (e + 16)) & 1u) << 4);
        w[k] = float(int(lo) - 16) * d;
        w[8 + k] = float(int(hi) - 16) * d;
    }
}

template <>
inline void unit_w<FMT_IQ4_NL>(device const uchar* row, uint u, thread float* w) {
    device const uchar* b = row + ulong(u >> 1) * 18;
    const float d = half_at(b);
    device const uchar* q = b + 2 + (u & 1u) * 8;
    for (uint k = 0; k < 8; ++k) {
        const uint v = q[k];
        w[k] = d * kvalues_iq4nl[v & 0xFu];
        w[8 + k] = d * kvalues_iq4nl[v >> 4];
    }
}

// Q4_K: unit = 8 bytes of group g = j/4 (bytes 8 (j%4) ..): low nibbles are
// elements 64g + l (scale/min 2g), high nibbles 64g + 32 + l (2g + 1).
template <>
inline void unit_w<FMT_Q4_K>(device const uchar* row, uint u, thread float* w) {
    const uint j = u & 15u, g = j >> 2;
    device const uchar* b = row + ulong(u >> 4) * 144;
    const float d = half_at(b), dmin = half_at(b + 2);
    uchar sc0, m0, sc1, m1;
    get_scale_min_k4(int(2 * g), b + 4, sc0, m0);
    get_scale_min_k4(int(2 * g + 1), b + 4, sc1, m1);
    const float d0 = d * float(sc0), n0 = dmin * float(m0);
    const float d1 = d * float(sc1), n1 = dmin * float(m1);
    device const uint* q = (device const uint*)(b + 16 + g * 32 + (j & 3u) * 8);  // 4-byte aligned
    for (uint h = 0; h < 2; ++h) {
        const uint v = q[h];
        for (uint s = 0; s < 4; ++s) {
            const uint byte = (v >> (8 * s)) & 0xFFu;
            w[4 * h + s] = fma(d0, float(byte & 0xFu), -n0);
            w[8 + 4 * h + s] = fma(d1, float(byte >> 4), -n1);
        }
    }
}

// Q5_K: as Q4_K plus the fifth bit from qh[l] (bit 2g low, bit 2g + 1 high).
template <>
inline void unit_w<FMT_Q5_K>(device const uchar* row, uint u, thread float* w) {
    const uint j = u & 15u, g = j >> 2, l0 = (j & 3u) * 8;
    device const uchar* b = row + ulong(u >> 4) * 176;
    const float d = half_at(b), dmin = half_at(b + 2);
    uchar sc0, m0, sc1, m1;
    get_scale_min_k4(int(2 * g), b + 4, sc0, m0);
    get_scale_min_k4(int(2 * g + 1), b + 4, sc1, m1);
    const float d0 = d * float(sc0), n0 = dmin * float(m0);
    const float d1 = d * float(sc1), n1 = dmin * float(m1);
    device const uint* qh = (device const uint*)(b + 16 + l0);           // 4-byte aligned
    device const uint* ql = (device const uint*)(b + 48 + g * 32 + l0);  // 4-byte aligned
    const uint s_lo = 2 * g, s_hi = 2 * g + 1;
    for (uint h = 0; h < 2; ++h) {
        const uint vl = ql[h], vh = qh[h];
        for (uint s = 0; s < 4; ++s) {
            const uint byte = (vl >> (8 * s)) & 0xFFu, hb = (vh >> (8 * s)) & 0xFFu;
            const uint lo = (byte & 0xFu) | (((hb >> s_lo) & 1u) << 4);
            const uint hi = (byte >> 4) | (((hb >> s_hi) & 1u) << 4);
            w[4 * h + s] = fma(d0, float(lo), -n0);
            w[8 + 4 * h + s] = fma(d1, float(hi), -n1);
        }
    }
}

// Q6_K: unit (half hf, quad pair qp, l = 8r ..): bytes ql[64 hf + 32 qp + l]
// give quad qp (low nibble, qh bits 2qp) and quad qp + 2 (high nibble, qh
// bits 2qp + 4), i.e. elements 128 hf + 32 qp + l and that + 64.
// Slice 9 (specs/SLICE-9-PLE-ROOFLINE.md §3.4.3): the 8 ql and 8 qh bytes are
// fetched with two packed_uchar4 loads each (210-byte blocks: no alignment
// guarantee, packed_uchar4 needs none) instead of 16 scalar byte loads. The
// arithmetic (one product per weight) is unchanged, so every Q6_K matmul
// keeps its exact bits; deq16<FMT_Q6_K> is untouched.
template <>
inline void unit_w<FMT_Q6_K>(device const uchar* row, uint u, thread float* w) {
    const uint j = u & 15u, hf = j >> 3, qp = (j >> 2) & 1u, r = j & 3u;
    device const uchar* b = row + ulong(u >> 4) * 210;
    device const packed_uchar4* ql4 = (device const packed_uchar4*)(b + hf * 64 + qp * 32 + r * 8);
    device const packed_uchar4* qh4 = (device const packed_uchar4*)(b + 128 + hf * 32 + r * 8);
    device const uchar* sc = b + 192 + hf * 8 + (r >> 1);
    const float d = half_at(b + 208);
    const float da = d * float(as_type<char>(sc[2 * qp]));
    const float db = d * float(as_type<char>(sc[2 * qp + 4]));
    const uint sa = 2 * qp, sb = 2 * qp + 4;
    const uchar4 l4[2] = {uchar4(ql4[0]), uchar4(ql4[1])};
    const uchar4 h4[2] = {uchar4(qh4[0]), uchar4(qh4[1])};
    for (uint h = 0; h < 2; ++h) {
        for (uint s = 0; s < 4; ++s) {
            const uint v = l4[h][s], hb = h4[h][s];
            const int qa = int((v & 0xFu) | (((hb >> sa) & 3u) << 4)) - 32;
            const int qb = int((v >> 4) | (((hb >> sb) & 3u) << 4)) - 32;
            w[4 * h + s] = da * float(qa);
            w[8 + 4 * h + s] = db * float(qb);
        }
    }
}

// IQ4_XS: unit = 8 bytes of sub-block ib = j/2: low nibbles are elements
// 32 ib + l, high nibbles 32 ib + 16 + l; one 6-bit scale per sub-block.
template <>
inline void unit_w<FMT_IQ4_XS>(device const uchar* row, uint u, thread float* w) {
    const uint j = u & 15u, ib = j >> 1;
    device const uchar* b = row + ulong(u >> 4) * 136;
    const float d = half_at(b);
    const uint scales_h = rd16(b + 2);
    const int ls = int((uint(b[4 + ib / 2]) >> (4 * (ib % 2))) & 0xFu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
    const float dl = d * float(ls - 32);
    device const uint* q = (device const uint*)(b + 8 + ib * 16 + (j & 1u) * 8);  // 4-byte aligned
    for (uint h = 0; h < 2; ++h) {
        const uint v = q[h];
        for (uint s = 0; s < 4; ++s) {
            const uint byte = (v >> (8 * s)) & 0xFFu;
            w[4 * h + s] = dl * kvalues_iq4nl[byte & 0xFu];
            w[8 + 4 * h + s] = dl * kvalues_iq4nl[byte >> 4];
        }
    }
}

// IQ4_XS T=1 decode variant reading the 16-entry LUT from threadgroup memory
// (measured -9.4% on M1 Max, -2.2% on M4 Pro, -1.4% on M3 Ultra at T=1;
// bit-identical to unit_w<FMT_IQ4_XS>).
inline void unit_w_iq4_xs_tg(device const uchar* row, uint u, threadgroup const float* lut, thread float* w) {
    const uint j = u & 15u, ib = j >> 1;
    device const uchar* b = row + ulong(u >> 4) * 136;
    const float d = half_at(b);
    const uint scales_h = rd16(b + 2);
    const int ls = int((uint(b[4 + ib / 2]) >> (4 * (ib % 2))) & 0xFu) | int(((scales_h >> (2 * ib)) & 3u) << 4);
    const float dl = d * float(ls - 32);
    device const uint* q = (device const uint*)(b + 8 + ib * 16 + (j & 1u) * 8);
    for (uint h = 0; h < 2; ++h) {
        const uint v = q[h];
        for (uint s = 0; s < 4; ++s) {
            const uint byte = (v >> (8 * s)) & 0xFFu;
            w[4 * h + s] = dl * lut[byte & 0xFu];
            w[8 + 4 * h + s] = dl * lut[byte >> 4];
        }
    }
}

// Single element of a float-format row (partial last unit only).
template <int FMT>
inline float elem_w(device const uchar* row, uint e) {
    if (FMT == FMT_F16) return float(((device const half*)row)[e]);
    if (FMT == FMT_BF16) return bf16_bits_to_f32(((device const ushort*)row)[e]);
    return ((device const float*)row)[e];
}

inline float dot16(thread const float* w, float4 a0, float4 a1, float4 b0, float4 b1, float acc) {
    float s0 = w[0] * a0.x, s1 = w[4] * a1.x, s2 = w[8] * b0.x, s3 = w[12] * b1.x;
    s0 = fma(w[1], a0.y, s0); s1 = fma(w[5], a1.y, s1); s2 = fma(w[9], b0.y, s2); s3 = fma(w[13], b1.y, s3);
    s0 = fma(w[2], a0.z, s0); s1 = fma(w[6], a1.z, s1); s2 = fma(w[10], b0.z, s2); s3 = fma(w[14], b1.z, s3);
    s0 = fma(w[3], a0.w, s0); s1 = fma(w[7], a1.w, s1); s2 = fma(w[11], b0.w, s2); s3 = fma(w[15], b1.w, s3);
    return acc + ((s0 + s1) + (s2 + s3));
}

// Lane partial sums acc[r * TT + t] = sum over this lane's units of
// W[r0 + r, :] . x[t, :] for NR rows starting at r0 and nt <= TT tokens
// (indexed tiles use xi[t] instead of t). The lane walks units
// u0, u0 + ustep, ... Rows >= out_dim read the last valid row (results
// discarded by the caller).
template <int FMT, int NR, int TT, bool Indexed, bool Paired = false, bool TgIq4Lut = false>
inline void rows_dot_indexed(device const uchar* W, ulong row_bytes, uint r0, uint out_dim, device const float* x,
                             uint in_dim, uint n_units, uint nt, uint u0, uint ustep, thread float* acc,
                             thread const uint* xi, threadgroup const float* iq_lut = nullptr) {
    device const uchar* wr[NR];
    for (int r = 0; r < NR; ++r) {
        const uint row = Paired ? r0 + r / 2 + (r % 2) * out_dim : r0 + r;
        wr[r] = W + ulong(min(row, (Paired ? 2u : 1u) * out_dim - 1u)) * row_bytes;
    }
    if (Indexed && TT == 1) x += ulong(xi[0]) * in_dim;
    for (int i = 0; i < NR * TT; ++i) acc[i] = 0.0f;
    for (uint u = u0; u < n_units; u += ustep) {
        if (FMT > FMT_BF16 || (u + 1u) * CHUNK <= in_dim) {
            uint xa, xb;
            unit_x<FMT>(u, xa, xb);
            if (TT == 1) {
                // x loaded once into registers, shared by all NR rows.
                const float4 a0 = ld4(x + xa), a1 = ld4(x + xa + 4), b0 = ld4(x + xb), b1 = ld4(x + xb + 4);
                for (int r = 0; r < NR; ++r) {
                    float w[CHUNK];
                    if (FMT == FMT_IQ4_XS && TgIq4Lut) unit_w_iq4_xs_tg(wr[r], u, iq_lut, w);
                    else unit_w<FMT>(wr[r], u, w);
                    acc[r] = dot16(w, a0, a1, b0, b1, acc[r]);
                }
            } else {
                // Weights decoded once, reused for every token of the tile.
                float w[NR][CHUNK];
                for (int r = 0; r < NR; ++r) unit_w<FMT>(wr[r], u, w[r]);
                for (int t = 0; t < TT; ++t) {
                    if (uint(t) < nt) {
                        device const float* xt = x + ulong(Indexed && TT > 1 ? xi[t] : uint(t)) * in_dim;
                        const float4 a0 = ld4(xt + xa), a1 = ld4(xt + xa + 4), b0 = ld4(xt + xb), b1 = ld4(xt + xb + 4);
                        for (int r = 0; r < NR; ++r) acc[r * TT + t] = dot16(w[r], a0, a1, b0, b1, acc[r * TT + t]);
                    }
                }
            }
        } else {
            // Float formats: partial last unit (in_dim % 16 != 0), scalar.
            const uint base = u * CHUNK, nv = in_dim - base;
            for (uint jj = 0; jj < nv; ++jj) {
                const uint e = base + jj;
                for (int r = 0; r < NR; ++r) {
                    const float wv = elem_w<FMT>(wr[r], e);
                    for (int t = 0; t < TT; ++t) {
                        if (uint(t) >= nt) continue;
                        const uint token = Indexed && TT > 1 ? xi[t] : uint(t);
                        acc[r * TT + t] = fma(wv, x[ulong(token) * in_dim + e], acc[r * TT + t]);
                    }
                }
            }
        }
    }
}

template <int FMT, int NR, int TT>
inline void rows_dot(device const uchar* W, ulong row_bytes, uint r0, uint out_dim, device const float* x,
                     uint in_dim, uint n_units, uint nt, uint u0, uint ustep, thread float* acc) {
    rows_dot_indexed<FMT, NR, TT, false>(W, row_bytes, r0, out_dim, x, in_dim, n_units, nt,
                                         u0, ustep, acc, nullptr);
}

// Split-K reduction: every SIMD-group of the threadgroup reduces its NR * TT
// lane partial sums; lane i of each row group's SIMD-groups then adds the
// `split` partials of accumulator i in part order (fixed: deterministic).
// All threads of the threadgroup must call it (it has a barrier).
template <int NR, int TT>
inline float split_reduce(thread const float* acc, threadgroup float* red, uint split, ushort sgid, ushort lane) {
    for (int i = 0; i < NR * TT; ++i) {
        const float s = simd_sum(acc[i]);
        if (lane == 0) red[uint(sgid) * uint(NR * TT) + uint(i)] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = 0.0f;
    if (uint(lane) < uint(NR * TT)) {
        const uint base = (uint(sgid) / split) * split;
        for (uint q = 0; q < split; ++q) out += red[(base + q) * uint(NR * TT) + uint(lane)];
    }
    return out;
}

// y[t * out_dim + row] = sum_i W[row, i] * x[t * in_dim + i].
// Grid: (ceil(out_dim / ((MAT_NSG / split) * NR)), ceil(n_tok / TT))
// threadgroups of MAT_NSG * 32 threads. SIMD-group s belongs to row group
// g = s / split (rows (tgid.x * MAT_NSG / split + g) * NR ..) and walks the
// units of part s % split; tokens tgid.y * TT ...
// mul_mv_* = <NR = MV_NR, TT = 1>, mul_mm_* = <NR = MM_NR, TT = MM_TT>.
template <int FMT, int NR, int TT>
kernel void kernel_mul_rows(device const uchar* W [[buffer(0)]],
                            device const float* x [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant MulMatParams& p [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            ushort sgid [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[MAT_NSG * NR * TT];
    threadgroup float iq_lut[16];
    constexpr bool use_tg_iq = (FMT == FMT_IQ4_XS && TT == 1);
    if (use_tg_iq) {
        if (sgid == 0 && lane < 16) iq_lut[lane] = kvalues_iq4nl[lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint split = p.split;
    const uint g = uint(sgid) / split, part = uint(sgid) % split;
    const uint r0 = (tgid.x * (MAT_NSG / split) + g) * uint(NR);
    const uint t0 = tgid.y * uint(TT);
    const bool active = r0 < p.out_dim && t0 < p.n_tok;  // uniform per SIMD-group
    const uint nt = active ? min(uint(TT), p.n_tok - t0) : 0u;
    float acc[NR * TT];
    if (active) {
        rows_dot_indexed<FMT, NR, TT, false, false, use_tg_iq>(W, p.row_bytes, r0, p.out_dim, x + ulong(t0) * p.in_dim,
                                                               p.in_dim, p.n_chunks, nt, part * SIMD_W + lane,
                                                               split * SIMD_W, acc, nullptr, use_tg_iq ? iq_lut : nullptr);
    } else {
        for (int i = 0; i < NR * TT; ++i) acc[i] = 0.0f;
    }
    if (split == 1u) {  // uniform per dispatch: no barrier on this path
        if (!active) return;
        for (int r = 0; r < NR; ++r) {
            const uint row = r0 + uint(r);
            for (int t = 0; t < TT; ++t) {
                if (uint(t) < nt) {
                    const float s = simd_sum(acc[r * TT + t]);
                    if (lane == 0 && row < p.out_dim) y[ulong(t0 + uint(t)) * p.out_dim + row] = s;
                }
            }
        }
        return;
    }
    const float s = split_reduce<NR, TT>(acc, red, split, sgid, lane);
    const uint r = uint(lane) / uint(TT), t = uint(lane) % uint(TT);
    if (active && part == 0u && uint(lane) < uint(NR * TT) && r0 + r < p.out_dim && t < nt) {
        y[ulong(t0 + t) * p.out_dim + r0 + r] = s;
    }
}

// Indexed expert matmul over a 3D weight [in_dim, out_dim, n_expert].
// pair = t * k + j (grid y), e = ids[pair];
// y[pair * out_dim + row] = sum_i W[e][row, i] * x_pair[i], where x_pair is
// x[t * in_dim ..] (broadcast_x) or x[pair * in_dim ..] (per-expert input).
// An out-of-range expert id never reads weights: the outputs are NaN (fail
// loud). mul_mv_id_* (T == 1) = <NR = MV_NR>, mul_mm_id_* = <NR = MM_NR>.
template <int FMT, int NR>
kernel void kernel_mul_rows_id(device const uchar* W [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               device const uint* ids [[buffer(3)]],
                               constant MulMatParams& p [[buffer(4)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               ushort sgid [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[MAT_NSG * NR];
    const uint pair = tgid.y;
    if (pair >= p.n_tok * p.k) return;  // uniform per threadgroup
    const uint split = p.split;
    const uint g = uint(sgid) / split, part = uint(sgid) % split;
    const uint r0 = (tgid.x * (MAT_NSG / split) + g) * uint(NR);
    device float* yp = y + ulong(pair) * p.out_dim;
    const uint e = ids[pair];  // uniform per threadgroup
    if (e >= p.n_expert) {
        if (part == 0u && lane == 0) {
            for (int r = 0; r < NR; ++r) {
                if (r0 + uint(r) < p.out_dim) yp[r0 + uint(r)] = NAN;
            }
        }
        return;
    }
    const bool active = r0 < p.out_dim;  // uniform per SIMD-group
    threadgroup float iq_lut[16];
    constexpr bool use_tg_iq = (FMT == FMT_IQ4_XS && NR == MV_NR);
    if (use_tg_iq) {
        if (sgid == 0 && lane < 16) iq_lut[lane] = kvalues_iq4nl[lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint xi = p.broadcast_x != 0u ? pair / p.k : pair;
    float acc[NR];
    if (active) {
        rows_dot_indexed<FMT, NR, 1, false, false, use_tg_iq>(W + ulong(e) * p.expert_bytes, p.row_bytes, r0, p.out_dim,
                                                              x + ulong(xi) * p.in_dim, p.in_dim, p.n_chunks, 1u,
                                                              part * SIMD_W + lane, split * SIMD_W, acc, nullptr,
                                                              use_tg_iq ? iq_lut : nullptr);
    } else {
        for (int i = 0; i < NR; ++i) acc[i] = 0.0f;
    }
    if (split == 1u) {  // uniform per dispatch: no barrier on this path
        if (!active) return;
        for (int r = 0; r < NR; ++r) {
            const float s = simd_sum(acc[r]);
            if (lane == 0 && r0 + uint(r) < p.out_dim) yp[r0 + uint(r)] = s;
        }
        return;
    }
    const float s = split_reduce<NR, 1>(acc, red, split, sgid, lane);
    if (active && part == 0u && uint(lane) < uint(NR) && r0 + uint(lane) < p.out_dim) yp[r0 + uint(lane)] = s;
}

#define MOE_GRP_TT 8
struct MoeTileDesc { uint expert, start, count, offset; };

// Large Qwen batches use private histograms for consecutive input ranges.
// Each range scatters in order into its own slice of each expert bucket.
// The general path below still supports up to 1024 experts.
kernel void kernel_moe_group_pairs(device const uint* ids [[buffer(0)]],
                                   device uint* pairs [[buffer(1)]],
                                   device MoeTileDesc* tiles [[buffer(2)]],
                                   device uint* meta [[buffer(3)]],
                                   constant uint2& p [[buffer(4)]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[1025], starts[1025], first[1025];
    const uint n = p.x, experts = p.y;
    constexpr uint parts = 16, stride = 257;
    threadgroup uint hist[parts * stride];
    const bool partition = n >= 2048 && experts < stride;
    const uint lo = uint(ulong(n) * tid / parts), hi = uint(ulong(n) * (tid + 1) / parts);
    if (partition) {
        for (uint i = tid; i < parts * stride; i += 256) hist[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < parts) {
            for (uint i = lo; i < hi; ++i) ++hist[tid * stride + min(ids[i], experts)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = tid; e <= experts; e += 256) {
        uint count = 0;
        if (partition) {
            for (uint i = 0; i < parts; ++i) {
                const uint off = i * stride + e, size = hist[off];
                hist[off] = count;
                count += size;
            }
        } else {
            for (uint i = 0; i < n; ++i) count += uint(min(ids[i], experts) == e);
        }
        counts[e] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint pos = 0, tile = 0;
        for (uint e = 0; e <= experts; ++e) {
            starts[e] = pos;
            first[e] = tile;
            pos += counts[e];
            tile += counts[e] / MOE_GRP_TT + uint(counts[e] % MOE_GRP_TT != 0);
        }
        meta[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition && tid < parts) {
        for (uint i = lo; i < hi; ++i) {
            const uint e = min(ids[i], experts);
            pairs[starts[e] + hist[tid * stride + e]++] = i;
        }
    }
    for (uint e = tid; e <= experts; e += 256) {
        if (!counts[e]) continue;
        if (!partition) {
            uint dst = starts[e];
            for (uint i = 0; i < n; ++i) {
                if (min(ids[i], experts) == e) pairs[dst++] = i;
            }
        }
        for (ulong j = 0; j < counts[e]; j += MOE_GRP_TT) {
            tiles[first[e] + j / MOE_GRP_TT] = MoeTileDesc{
                e == experts ? 0xFFFFFFFFu : e, starts[e] + uint(j), min(uint(MOE_GRP_TT), counts[e] - uint(j)), uint(j)};
        }
    }
}

// Paired maps adjacent accumulators to the gate and up halves of a
// merged expert. TT=1 uses raw IDs without grouping.
template <int FMT, int NR, int TT, bool Paired = false>
kernel void kernel_mul_rows_id_grp(device const uchar* W [[buffer(0)]],
                                   device const float* x [[buffer(1)]],
                                   device float* y [[buffer(2)]],
                                   device const uint* pairs [[buffer(3)]],
                                   device const MoeTileDesc* tiles [[buffer(4)]],
                                   device const uint* meta [[buffer(5)]],
                                   constant MulMatParams& p [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   ushort sgid [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[MAT_NSG * NR * TT];
    if (TT > 1 && tgid.y >= meta[0]) return;
    const MoeTileDesc tile = TT == 1 ? MoeTileDesc{pairs[tgid.y], tgid.y, 1u, 0u} : tiles[tgid.y];
    const uint split = p.split, g = sgid / split, part = sgid % split;
    const uint rows = Paired ? NR / 2 : NR;
    const uint r0 = (tgid.x * (MAT_NSG / split) + g) * rows;
    const uint nt = tile.count;
    uint pair[TT], xi[TT];
    for (int t = 0; t < TT; ++t) {
        if (uint(t) < nt) {
            pair[t] = TT == 1 ? tgid.y : pairs[tile.start + t];
            xi[t] = p.broadcast_x ? pair[t] / p.k : pair[t];
        }
    }
    if (tile.expert >= p.n_expert) {
        if (part == 0 && lane < nt) {
            for (uint r = r0; r < min(r0 + rows, p.out_dim); ++r)
                y[ulong(pair[lane]) * p.out_dim + r] = NAN;
        }
        return;
    }
    float acc[NR * TT] = {};
    if (r0 < p.out_dim) {
        rows_dot_indexed<FMT, NR, TT, true, Paired>(W + ulong(tile.expert) * p.expert_bytes, p.row_bytes,
            r0, p.out_dim, x, p.in_dim, p.n_chunks, nt, part * SIMD_W + lane, split * SIMD_W, acc, xi);
    }
    if (split == 1u) {
        for (uint r = 0; r < rows; ++r) {
            for (int t = 0; t < TT; ++t) {
                if (uint(t) >= nt) continue;
                const uint i = (Paired ? 2 * r : r) * TT + t;
                float v = simd_sum(acc[i]);
                if (Paired) v = silu_f(v) * simd_sum(acc[i + TT]);
                if (lane == 0 && r0 + r < p.out_dim) y[ulong(pair[t]) * p.out_dim + r0 + r] = v;
            }
        }
        return;
    }
    float v = split_reduce<NR, TT>(acc, red, split, sgid, lane);
    const uint i = lane / TT, t = lane % TT;
    const uint row = r0 + (Paired ? i / 2 : i);
    if (Paired) v = silu_f(v) * simd_shuffle_xor(v, ushort(TT));
    if (part == 0 && i < NR && (!Paired || i % 2 == 0) && row < p.out_dim && t < nt)
        y[ulong(pair[t]) * p.out_dim + row] = v;
}

// Verification-only: expands rows to FP32 so tests can compare the shader
// dequantizers bit-for-bit against src/dequant.cpp. Never used by matmuls.
// Grid: threads (n_chunks, out_dim).
template <int FMT>
kernel void kernel_dequant(device const uchar* W [[buffer(0)]],
                           device float* out [[buffer(1)]],
                           constant MulMatParams& p [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, row = gid.y;
    if (c >= p.n_chunks || row >= p.out_dim) return;
    float w[CHUNK];
    deq16<FMT>(W + ulong(row) * p.row_bytes, c, p.in_dim, w);
    for (uint j = 0; j < CHUNK; ++j) {
        const uint e = c * CHUNK + j;
        if (e < p.in_dim) out[ulong(row) * p.in_dim + e] = w[j];
    }
}

typedef decltype(kernel_mul_rows<FMT_F32, MV_NR, 1>) mul_rows_t;
typedef decltype(kernel_mul_rows_id<FMT_F32, MV_NR>) mul_rows_id_t;
typedef decltype(kernel_mul_rows_id_grp<FMT_F32, MM_NR, MOE_GRP_TT>) mul_grp_t;
typedef decltype(kernel_dequant<FMT_F32>) dequant_t;

#define Q4M_INSTANTIATE(SFX, FMT)                                                                       \
    template [[host_name("mul_mm_" #SFX)]] kernel mul_rows_t kernel_mul_rows<FMT, MM_NR, MM_TT>;        \
    template [[host_name("mul_mv_" #SFX)]] kernel mul_rows_t kernel_mul_rows<FMT, MV_NR, 1>;            \
    template [[host_name("mul_mm_id_grp_" #SFX)]] kernel mul_grp_t kernel_mul_rows_id_grp<FMT, MM_NR, MOE_GRP_TT>; \
    template [[host_name("mul_mm_id_" #SFX)]] kernel mul_rows_id_t kernel_mul_rows_id<FMT, MM_NR>;      \
    template [[host_name("mul_mv_id_" #SFX)]] kernel mul_rows_id_t kernel_mul_rows_id<FMT, MV_NR>;      \
    template [[host_name("dequant_" #SFX)]] kernel dequant_t kernel_dequant<FMT>;

Q4M_INSTANTIATE(f32, FMT_F32)
Q4M_INSTANTIATE(f16, FMT_F16)
Q4M_INSTANTIATE(bf16, FMT_BF16)
Q4M_INSTANTIATE(q4_0, FMT_Q4_0)
Q4M_INSTANTIATE(q5_0, FMT_Q5_0)
Q4M_INSTANTIATE(q8_0, FMT_Q8_0)
Q4M_INSTANTIATE(q4_k, FMT_Q4_K)
Q4M_INSTANTIATE(q5_k, FMT_Q5_K)
Q4M_INSTANTIATE(q6_k, FMT_Q6_K)
Q4M_INSTANTIATE(iq4_nl, FMT_IQ4_NL)
Q4M_INSTANTIATE(iq4_xs, FMT_IQ4_XS)

template [[host_name("pair_mv_q4_k")]] kernel mul_grp_t kernel_mul_rows_id_grp<FMT_Q4_K, MV_NR, 1, true>;
template [[host_name("pair_mv_q6_k")]] kernel mul_grp_t kernel_mul_rows_id_grp<FMT_Q6_K, MV_NR, 1, true>;
)MSL";

// ---------------------------------------------------------------------------
// Part 3: norms, Hyper-Connections, element-wise ops.
// ---------------------------------------------------------------------------
const char* const kSrcNorm = R"MSL(
// Threadgroup-wide FP32 sum. All threads of the threadgroup must call it.
inline float tg_sum(float v, threadgroup float* scratch, ushort sgid, ushort lane, ushort ntg) {
    v = simd_sum(v);
    if (lane == 0) scratch[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    const ushort nsg = (ntg + SIMD_W - 1) / SIMD_W;
    for (ushort s = 0; s < nsg; ++s) tot += scratch[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

// One threadgroup per row of n elements:
// y[row, i] = x[row, i] / sqrt(mean(x[row]^2) + eps) * w[(row * n + i) % w_len]
// (x may alias y).
inline void rms_norm_row(device const float* x, device const float* w, device float* y, constant RmsParams& p,
                         threadgroup float* scratch, uint row, ushort tid, ushort ntg, ushort sgid, ushort lane,
                         device const float* z = nullptr) {
    if (row >= p.n_rows) return;  // uniform per threadgroup
    device const float* xr = x + ulong(row) * p.n;
    device float* yr = y + ulong(row) * p.n;
    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += ntg) {
        const float v = xr[i];
        ss += v * v;
    }
    const float tot = tg_sum(ss, scratch, sgid, lane, ntg);
    const float inv = 1.0f / precise::sqrt(tot / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += ntg) {
        const ulong wi = (ulong(row) * p.n + i) % ulong(p.w_len);
        const float norm = xr[i] * inv * w[wi];
        yr[i] = z ? norm * sigmoid_f(z[ulong(row) * p.n + i]) : norm;
    }
}

struct HcPostParams { uint lr, hc, n_tok, want_inj; float inv_hc; };
kernel void kernel_hc_post_proj(device const float* di [[buffer(0)]], device float* lo [[buffer(1)]],
                                device float* inj [[buffer(2)]], constant HcPostParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint width = p.lr + p.hc;
    const uint t = gid / width, i = gid % width;
    if (t >= p.n_tok) return;
    const float v = di[gid] * p.inv_hc;
    if (i < p.lr) lo[t * p.lr + i] = v / (1.0f + precise::exp(-v));
    else if (p.want_inj) inj[t * p.hc + i - p.lr] = v;
}

kernel void kernel_rms_norm_sigmoid_mul(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                                        device const float* z [[buffer(2)]], device float* y [[buffer(3)]],
                                        constant RmsParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]],
                                        ushort sgid [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    rms_norm_row(x, w, y, p, scratch, row, tid, ntg, sgid, lane, z);
}

kernel void kernel_rms_norm(device const float* x [[buffer(0)]],
                            device const float* w [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant RmsParams& p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort ntg [[threads_per_threadgroup]],
                            ushort sgid [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    rms_norm_row(x, w, y, p, scratch, row, tid, ntg, sgid, lane);
}

// Per-(stream, token) RMSNorm of x[n_embd, hc, T] with w_norm[n_embd, hc]
// (or [n_embd] shared): rows are (t * hc + s), w_len = hc * n_embd or n_embd.
kernel void kernel_hc_grouped_rms_norm(device const float* x [[buffer(0)]],
                                       device const float* w [[buffer(1)]],
                                       device float* y [[buffer(2)]],
                                       constant RmsParams& p [[buffer(3)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort ntg [[threads_per_threadgroup]],
                                       ushort sgid [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    rms_norm_row(x, w, y, p, scratch, row, tid, ntg, sgid, lane);
}

// mixed[d, t] = (1 / hc) * sum_s xn[d, s, t] * sigmoid(gate[d, s, t])
kernel void kernel_hc_pre_mix(device const float* xn [[buffer(0)]],
                              device const float* gate [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant HcParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_embd * p.n_tok) return;
    const uint t = gid / p.n_embd, d = gid % p.n_embd;
    float acc = 0.0f;
    for (uint s = 0; s < p.hc; ++s) {
        const ulong i = (ulong(t) * p.hc + s) * p.n_embd + d;
        acc += xn[i] * sigmoid_f(gate[i]);
    }
    out[gid] = p.inv_hc * acc;
}

// out[d, s, t] = residual[d, s, t] + 2 * sigmoid(inject[s, t]) * block_out[d, t]
kernel void kernel_hc_post_combine(device const float* residual [[buffer(0)]],
                                   device const float* block_out [[buffer(1)]],
                                   device const float* inject [[buffer(2)]],
                                   device float* out [[buffer(3)]],
                                   constant HcParams& p [[buffer(4)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_embd * p.hc * p.n_tok) return;
    const uint d = gid % p.n_embd;
    const uint ts = gid / p.n_embd;  // t * hc + s
    const uint t = ts / p.hc;
    out[gid] = residual[gid] + 2.0f * sigmoid_f(inject[ts]) * block_out[ulong(t) * p.n_embd + d];
}

kernel void kernel_silu(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                        constant EltParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    y[gid] = silu_f(x[gid]);
}

kernel void kernel_scale(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                         constant EltParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    y[gid] = x[gid] * p.s;
}

kernel void kernel_vec_add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                           device float* y [[buffer(2)]], constant EltParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    y[gid] = a[gid] + b[gid];
}

// out = silu(gate) * up
kernel void kernel_swiglu_mul(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                              device float* y [[buffer(2)]], constant EltParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    y[gid] = silu_f(g[gid]) * u[gid];
}
)MSL";

// ---------------------------------------------------------------------------
// Part 4: MoE router + combine, Layer-2 PLE.
// ---------------------------------------------------------------------------
const char* const kSrcMoePle = R"MSL(
// One SIMD-group per token. Lane L owns experts L, L + 32, ... (bit i of
// `taken` marks expert L + 32 i). k rounds
// of argmax with ties broken by the lower expert index, max-shifted softmax
// over the selected logits only. A NaN logit poisons the token: ids = 0xFFFFFFFF (which
// mul_mm_id turns into NaN outputs) and NaN weights.
kernel void kernel_moe_router_topk(device const float* logits [[buffer(0)]],
                                   device uint* ids [[buffer(1)]],
                                   device float* weights [[buffer(2)]],
                                   constant RouterParams& p [[buffer(3)]],
                                   uint t [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    if (t >= p.n_tok) return;
    device const float* l = logits + ulong(t) * p.n_expert;
    device uint* id_out = ids + ulong(t) * p.k;
    device float* w_out = weights + ulong(t) * p.k;
    bool bad = false;
    for (uint e = lane; e < p.n_expert; e += SIMD_W) bad = bad || isnan(l[e]);
    if (simd_any(bad)) {
        if (lane == 0) {
            for (uint r = 0; r < p.k; ++r) {
                id_out[r] = 0xFFFFFFFFu;
                w_out[r] = NAN;
            }
        }
        return;
    }
    float mx_sel = -INFINITY;
    uint taken = 0u;
    float sel[ROUTER_MAX_K];
    float topsum = 0.0f;
    for (uint r = 0; r < p.k; ++r) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint i = 0;
        for (uint e = lane; e < p.n_expert; e += SIMD_W, ++i) {
            if ((taken >> i) & 1u) continue;
            const float v = l[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        for (ushort off = SIMD_W / 2; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi != 0xFFFFFFFFu && lane == (bi % SIMD_W)) taken |= 1u << (bi / SIMD_W);
        if (r == 0) mx_sel = bv;
        const float prob = precise::exp(bv - mx_sel);
        sel[r] = prob;
        topsum += prob;
        if (lane == 0) id_out[r] = bi;
    }
    if (lane == 0) {
        for (uint r = 0; r < p.k; ++r) w_out[r] = sel[r] / topsum;
    }
}

// out[d, t] = sum_j weights[j, t] * routed[d, j, t] + sigmoid(gate_logit[t]) * shared[d, t]
kernel void kernel_moe_combine_shared(device const float* routed [[buffer(0)]],
                                      device const float* weights [[buffer(1)]],
                                      device const float* shared_out [[buffer(2)]],
                                      device const float* shared_gate_logit [[buffer(3)]],
                                      device float* out [[buffer(4)]],
                                      constant CombineParams& p [[buffer(5)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_embd * p.n_tok) return;
    const uint t = gid / p.n_embd, d = gid % p.n_embd;
    float acc = 0.0f;
    for (uint j = 0; j < p.k; ++j) {
        const ulong pj = ulong(t) * p.k + j;
        acc += weights[pj] * routed[pj * p.n_embd + d];
    }
    acc += sigmoid_f(shared_gate_logit[t]) * shared_out[gid];
    out[gid] = acc;
}

// PLE gate: one threadgroup per g = t * S + s.
// score = dot(k_n[g], q_n[g]) / sqrt(n_embd);
// gate[g] = sigmoid(sgn(score) * sqrt(max(|score|, 1e-6)))
kernel void kernel_ple_gate(device const float* kn [[buffer(0)]],
                            device const float* qn [[buffer(1)]],
                            device float* gate [[buffer(2)]],
                            constant PleParams& p [[buffer(3)]],
                            uint g [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort ntg [[threads_per_threadgroup]],
                            ushort sgid [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    if (g >= p.n_tok * p.n_streams) return;  // uniform per threadgroup
    const ulong base = ulong(g) * p.n_embd;
    float acc = 0.0f;
    for (uint d = tid; d < p.n_embd; d += ntg) acc += kn[base + d] * qn[base + d];
    const float dot = tg_sum(acc, scratch, sgid, lane, ntg);
    if (tid == 0) {
        const float s = dot * p.inv_sqrt_n;
        const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
        const float mag = precise::sqrt(max(fabs(s), 1e-6f));
        gate[g] = sigmoid_f(sgn * mag);
    }
}

// gated[t][s * n + d] = value[t][d] * gate[t * S + s]
kernel void kernel_ple_value_scale(device const float* value [[buffer(0)]],
                                   device const float* gate [[buffer(1)]],
                                   device float* gated [[buffer(2)]],
                                   constant PleParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    const uint C = p.n_embd * p.n_streams;
    if (gid >= C * p.n_tok) return;
    const uint t = gid / C, ch = gid % C;
    const uint s = ch / p.n_embd, d = ch % p.n_embd;
    gated[gid] = value[ulong(t) * p.n_embd + d] * gate[ulong(t) * p.n_streams + s];
}

// Dilated depthwise causal conv1d + silu + residual.
// conv_out[ch, t] = silu(sum_k w[ch * K + k] * x[ch, t - (K - 1 - k) * dilation])
// where x is `normed` inside the chunk and the rolling state before it:
// state[(lag - 1) * C + ch] holds the frame `lag` steps before the chunk.
// out = hidden + gated + conv_out (out may alias hidden). The state is not
// written here (ple_state_update runs as the next, ordered dispatch).
kernel void kernel_ple_conv(device const float* hidden [[buffer(0)]],
                            device const float* gated [[buffer(1)]],
                            device const float* normed [[buffer(2)]],
                            device const float* wconv [[buffer(3)]],
                            device const float* state [[buffer(4)]],
                            device float* out [[buffer(5)]],
                            constant PleParams& p [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint C = p.n_embd * p.n_streams;
    if (gid >= C * p.n_tok) return;
    const uint t = gid / C, ch = gid % C;
    const uint K = p.conv_kernel;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        const uint lag = (K - 1 - k) * p.dilation;
        const float xv = lag <= t ? normed[ulong(t - lag) * C + ch] : state[ulong(lag - t - 1) * C + ch];
        acc += wconv[ulong(ch) * K + k] * xv;
    }
    out[gid] = hidden[gid] + gated[gid] + silu_f(acc);
}

// Rolls the conv history forward by n_tok frames: one thread per channel,
// lags visited from oldest to newest so in-place reads never see new data.
kernel void kernel_ple_state_update(device const float* normed [[buffer(0)]],
                                    device float* state [[buffer(1)]],
                                    constant PleParams& p [[buffer(2)]],
                                    uint ch [[thread_position_in_grid]]) {
    const uint C = p.n_embd * p.n_streams;
    if (ch >= C) return;
    const uint T = p.n_tok;
    for (uint lag = p.hist; lag >= 1; --lag) {
        state[ulong(lag - 1) * C + ch] =
            lag <= T ? normed[ulong(T - lag) * C + ch] : state[ulong(lag - T - 1) * C + ch];
    }
}
)MSL";


// ---------------------------------------------------------------------------
// Part 5: Slice 3 forward pass (token gather, Gated DeltaNet, QSA + Block-4
// indexer, merged-MoE helpers).
// ---------------------------------------------------------------------------
const char* const kSrcForward = R"MSL(
struct GetRowsParams {
    ulong row_bytes;
    uint n_embd; uint n_tok; uint n_rep; uint n_chunks; uint n_vocab; uint pad;
};
struct SliceParams { uint n_cols; uint n_tok; uint src_stride; uint src_off; uint dst_stride; uint dst_off; uint pad0; uint pad1; };
struct GdnGateParams { uint n_heads; uint n_tok; uint beta_stride; uint beta_off; uint alpha_stride; uint alpha_off; uint pad0; uint pad1; };
struct ConvParams { uint channels; uint n_tok; uint taps; uint hist; uint src_stride; uint src_off; uint pad0; uint pad1; };
struct L2Params { uint dim; uint rows_per_tok; uint n_tok; uint tok_stride; uint row_off; float eps; uint pad0; uint pad1; };
struct GdnParams {
    uint n_v_heads; uint n_k_heads; uint dk; uint dv; uint n_tok; uint qkv_stride;
    uint q_off; uint k_off; uint v_off; float scale; uint pad0; uint pad1;
};
struct HeadParams {
    uint n_heads; uint dim; uint n_rot; uint n_tok; uint pos0; uint pos_step; uint pool; uint has_norm;
    uint src_tok_stride; uint src_head_stride; uint src_off; uint dst_tok_stride; uint dst_head_stride;
    float eps; uint pad0; uint pad1;
};
struct ScoreParams { uint n_tok; uint pos0; uint ratio; uint nb; uint n_heads; uint dim; float scale; uint pad; };
struct SelectParams { uint n_tok; uint pos0; uint ratio; uint nb; uint budget; uint pad0; uint pad1; uint pad2; };
struct AttnParams {
    uint n_head; uint n_kv; uint hd; uint n_tok; uint pos0; uint ratio; uint nb; uint use_mask;
    uint gate_stride; uint gate_head_stride; uint gate_off; float scale;
};
struct SplitParams { uint n; uint n_rows; uint pad0; uint pad1; };

#define GDN_ROWS 4
#define GDN_PER 8      // head_k_dim <= 32 * 8
#define ATT_PER 16     // head_dim <= 32 * 16
#define HEAD_MAX_DIM 1024

// Token embedding gather: out[(t * n_rep + r) * n_embd + d] = dequant(W[ids[t], d])
// for every replica r (the hc identical residual streams). An id outside
// [0, n_vocab) yields NaN (never an out-of-range read).
// Grid: threads (n_chunks, n_tok).
template <int FMT>
kernel void kernel_get_rows(device const uchar* W [[buffer(0)]],
                            device const int* ids [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant GetRowsParams& p [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y;
    if (c >= p.n_chunks || t >= p.n_tok) return;
    const int id = ids[t];
    float w[CHUNK];
    if (id < 0 || uint(id) >= p.n_vocab) {
        for (uint j = 0; j < CHUNK; ++j) w[j] = NAN;
    } else {
        deq16<FMT>(W + ulong(uint(id)) * p.row_bytes, c, p.n_embd, w);
    }
    for (uint r = 0; r < p.n_rep; ++r) {
        device float* o = out + (ulong(t) * p.n_rep + r) * p.n_embd;
        for (uint j = 0; j < CHUNK; ++j) {
            const uint e = c * CHUNK + j;
            if (e < p.n_embd) o[e] = w[j];
        }
    }
}

typedef decltype(kernel_get_rows<FMT_F32>) get_rows_t;
#define Q4M_INSTANTIATE_ROWS(SFX, FMT) \
    template [[host_name("get_rows_" #SFX)]] kernel get_rows_t kernel_get_rows<FMT>;
Q4M_INSTANTIATE_ROWS(f32, FMT_F32)
Q4M_INSTANTIATE_ROWS(f16, FMT_F16)
Q4M_INSTANTIATE_ROWS(bf16, FMT_BF16)
Q4M_INSTANTIATE_ROWS(q4_0, FMT_Q4_0)
Q4M_INSTANTIATE_ROWS(q5_0, FMT_Q5_0)
Q4M_INSTANTIATE_ROWS(q8_0, FMT_Q8_0)
Q4M_INSTANTIATE_ROWS(q4_k, FMT_Q4_K)
Q4M_INSTANTIATE_ROWS(q5_k, FMT_Q5_K)
Q4M_INSTANTIATE_ROWS(q6_k, FMT_Q6_K)
Q4M_INSTANTIATE_ROWS(iq4_nl, FMT_IQ4_NL)
Q4M_INSTANTIATE_ROWS(iq4_xs, FMT_IQ4_XS)

// Strided column copy: dst[t * dst_stride + dst_off + i] = src[t * src_stride + src_off + i].
kernel void kernel_slice_cols(device const float* src [[buffer(0)]],
                              device float* dst [[buffer(1)]],
                              constant SliceParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_cols * p.n_tok) return;
    const uint t = gid / p.n_cols, i = gid % p.n_cols;
    dst[ulong(t) * p.dst_stride + p.dst_off + i] = src[ulong(t) * p.src_stride + p.src_off + i];
}

// y = a * sigmoid(b)
kernel void kernel_sigmoid_mul(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                               device float* y [[buffer(2)]], constant EltParams& p [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    y[gid] = a[gid] * sigmoid_f(b[gid]);
}

// Merged gate_up: out[r * n + i] = silu(in[r * 2n + i]) * in[r * 2n + n + i].
kernel void kernel_swiglu_split(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                                constant SplitParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n * p.n_rows) return;
    const uint r = gid / p.n, i = gid % p.n;
    device const float* row = x + ulong(r) * 2 * p.n;
    y[gid] = silu_f(row[i]) * row[p.n + i];
}

// Routed-only MoE combine (no shared expert): out[d, t] = sum_j w[j, t] * routed[d, j, t].
kernel void kernel_moe_combine_routed(device const float* routed [[buffer(0)]],
                                      device const float* weights [[buffer(1)]],
                                      device float* out [[buffer(2)]],
                                      constant CombineParams& p [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_embd * p.n_tok) return;
    const uint t = gid / p.n_embd, d = gid % p.n_embd;
    float acc = 0.0f;
    for (uint j = 0; j < p.k; ++j) {
        const ulong pj = ulong(t) * p.k + j;
        acc += weights[pj] * routed[pj * p.n_embd + d];
    }
    out[gid] = acc;
}

// Gated DeltaNet gates: beta = sigmoid(beta_raw);
// g = softplus(alpha_raw + dt[h]) * a[h]   (a = -exp(A_log), pre-stored).
kernel void kernel_gdn_gates(device const float* bsrc [[buffer(0)]],
                             device const float* asrc [[buffer(1)]],
                             device const float* dt [[buffer(2)]],
                             device const float* a [[buffer(3)]],
                             device float* beta [[buffer(4)]],
                             device float* g [[buffer(5)]],
                             constant GdnGateParams& p [[buffer(6)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_heads * p.n_tok) return;
    const uint t = gid / p.n_heads, h = gid % p.n_heads;
    const float braw = bsrc[ulong(t) * p.beta_stride + p.beta_off + h];
    const float araw = asrc[ulong(t) * p.alpha_stride + p.alpha_off + h];
    beta[gid] = sigmoid_f(braw);
    const float x = araw + dt[h];
    const float sp = x > 20.0f ? x : precise::log(1.0f + precise::exp(x));
    g[gid] = sp * a[h];
}

// Depthwise causal conv1d (dilation 1) + silu over src rows
// x(t, ch) = src[t * src_stride + src_off + ch]:
// out[t * C + ch] = silu(sum_k w[ch * K + k] * x(t - (K - 1 - k), ch)),
// reading frames before the chunk from state[(lag - 1) * C + ch].
kernel void kernel_ssm_conv_silu(device const float* src [[buffer(0)]],
                                 device const float* w [[buffer(1)]],
                                 device const float* state [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant ConvParams& p [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint C = p.channels;
    if (gid >= C * p.n_tok) return;
    const uint t = gid / C, ch = gid % C;
    const uint K = p.taps;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        const uint lag = K - 1 - k;
        const float xv = lag <= t ? src[ulong(t - lag) * p.src_stride + p.src_off + ch]
                                  : state[ulong(lag - t - 1) * C + ch];
        acc += w[ulong(ch) * K + k] * xv;
    }
    out[gid] = silu_f(acc);
}

// Rolls the conv history forward by n_tok frames (one thread per channel,
// oldest lag first so in-place reads never observe new data).
kernel void kernel_ssm_conv_state_update(device const float* src [[buffer(0)]],
                                         device float* state [[buffer(1)]],
                                         constant ConvParams& p [[buffer(2)]],
                                         uint ch [[thread_position_in_grid]]) {
    const uint C = p.channels;
    if (ch >= C) return;
    const uint T = p.n_tok;
    for (uint lag = p.hist; lag >= 1; --lag) {
        state[ulong(lag - 1) * C + ch] = lag <= T ? src[ulong(T - lag) * p.src_stride + p.src_off + ch]
                                                  : state[ulong(lag - T - 1) * C + ch];
    }
}

// In-place per-head L2 norm: x / sqrt(sum(x^2) + eps). Row r = t * rows_per_tok + i
// starts at t * tok_stride + row_off + i * dim. One threadgroup per row.
kernel void kernel_l2_norm_rows(device float* x [[buffer(0)]],
                                constant L2Params& p [[buffer(1)]],
                                uint row [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort ntg [[threads_per_threadgroup]],
                                ushort sgid [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    if (row >= p.rows_per_tok * p.n_tok) return;  // uniform per threadgroup
    const uint t = row / p.rows_per_tok, i = row % p.rows_per_tok;
    device float* r = x + ulong(t) * p.tok_stride + p.row_off + ulong(i) * p.dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += ntg) ss += r[d] * r[d];
    const float tot = tg_sum(ss, scratch, sgid, lane, ntg);
    const float inv = 1.0f / precise::sqrt(tot + p.eps);
    for (uint d = tid; d < p.dim; d += ntg) r[d] = r[d] * inv;
}

// Gated DeltaNet delta rule, FP32 state M[h][j][i] = S[i][j] ([dv rows of dk]).
// One SIMD-group per (v-head h, value row j); lane owns i = lane + 32 m.
// Modulo QK head mapping: hq = hk = h % n_k_heads. Tokens are processed in
// order inside the kernel, so a chunk equals the same tokens one at a time:
//   M *= exp(g); delta = (v[j] - M[j,:] . k) * beta; M[j,:] += delta * k;
//   o[j] = (M[j,:] . q) * scale
template <uint Width, bool Capture>
inline void gdn_step_rows(device const float* qkv, device const float* beta, device const float* g,
                          device float* state, device float* out, device float* snap_ssm,
                          constant GdnParams& p, uint tgid, ushort sgid, ushort lane) {
    const uint row = tgid * GDN_ROWS + sgid;
    if (row >= p.n_v_heads * p.dv) return;  // uniform per SIMD-group
    if (Width == 4 && p.dk != 128u) return;
    const uint h = row / p.dv, j = row % p.dv;
    const uint hq = h % p.n_k_heads, hk = h % p.n_k_heads;
    const uint dk = Width == 4 ? 128u : p.dk;
    const uint per = (dk + SIMD_W - 1) / SIMD_W;
    device float* M = state + ulong(row) * dk;
    float mr[Width];
    for (uint m = 0; m < Width; ++m) {
        const uint i = lane + SIMD_W * m;
        mr[m] = (m < per && i < dk) ? M[i] : 0.0f;
    }
    const uint HV = p.n_v_heads * p.dv;
    for (uint t = 0; t < p.n_tok; ++t) {
        device const float* base = qkv + ulong(t) * p.qkv_stride;
        device const float* qp = base + p.q_off + ulong(hq) * dk;
        device const float* kp = base + p.k_off + ulong(hk) * dk;
        const float vv = base[p.v_off + ulong(h) * p.dv + j];
        const float decay = precise::exp(g[ulong(t) * p.n_v_heads + h]);
        const float b = beta[ulong(t) * p.n_v_heads + h];
        float kr[Width], qr[Width];
        float dkp = 0.0f;
        for (uint m = 0; m < Width; ++m) {
            const uint i = lane + SIMD_W * m;
            const bool ok = m < per && i < dk;
            kr[m] = ok ? kp[i] : 0.0f;
            qr[m] = ok ? qp[i] : 0.0f;
            mr[m] = mr[m] * decay;
            dkp += mr[m] * kr[m];
        }
        const float dot_k = simd_sum(dkp);
        const float delta = (vv - dot_k) * b;
        float dqp = 0.0f;
        for (uint m = 0; m < Width; ++m) {
            mr[m] = mr[m] + delta * kr[m];
            dqp += mr[m] * qr[m];
        }
        const float dot_q = simd_sum(dqp);
        if (lane == 0) out[ulong(t) * HV + ulong(h) * p.dv + j] = dot_q * p.scale;
        if (Capture && t + 1 < p.n_tok) {
            device float* S = snap_ssm + (ulong(t) * HV + row) * dk;
            for (uint m = 0; m < Width; ++m) {
                const uint i = lane + SIMD_W * m;
                if (m < per && i < dk) S[i] = mr[m];
            }
        }
    }
    for (uint m = 0; m < Width; ++m) {
        const uint i = lane + SIMD_W * m;
        if (m < per && i < dk) M[i] = mr[m];
    }
}

kernel void kernel_gdn_recurrence(device const float* qkv [[buffer(0)]],
                                  device const float* beta [[buffer(1)]],
                                  device const float* g [[buffer(2)]],
                                  device float* state [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant GdnParams& p [[buffer(5)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  ushort sgid [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    gdn_step_rows<GDN_PER, false>(qkv, beta, g, state, out, nullptr, p, tgid, sgid, lane);
}

kernel void kernel_gdn_recurrence_dk128(device const float* qkv [[buffer(0)]],
                                  device const float* beta [[buffer(1)]],
                                  device const float* g [[buffer(2)]],
                                  device float* state [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant GdnParams& p [[buffer(5)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  ushort sgid [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    gdn_step_rows<4, false>(qkv, beta, g, state, out, nullptr, p, tgid, sgid, lane);
}

// Per-head RMSNorm (optional) + NeoX half-split RoPE over the first n_rot
// dims (pairs (i, i + n_rot/2), angle = pos * freq[i]); dims [n_rot, dim)
// are copied unchanged. With pool > 1 the source row is the mean of `pool`
// consecutive token rows (Block-4 indexer key pooling: pool BEFORE norm and
// RoPE). Row (head, t) reads
//   src[(t * pool + r) * src_tok_stride + head * src_head_stride + src_off + d]
// and writes dst[t * dst_tok_stride + head * dst_head_stride + d] at
// position pos0 + t * pos_step. One threadgroup per (head, t).
kernel void kernel_head_norm_rope(device const float* src [[buffer(0)]],
                                  device const float* w [[buffer(1)]],
                                  device const float* freq [[buffer(2)]],
                                  device float* dst [[buffer(3)]],
                                  constant HeadParams& p [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  uint2 tptg [[threads_per_threadgroup]],
                                  ushort sgid [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ushort ntg = ushort(tptg.x);
    threadgroup float row[HEAD_MAX_DIM];
    threadgroup float scratch[32];
    const uint head = tg.x, t = tg.y;
    if (head >= p.n_heads || t >= p.n_tok) return;  // uniform per threadgroup
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += ntg) {
        float v = 0.0f;
        for (uint r = 0; r < p.pool; ++r) {
            v += src[(ulong(t) * p.pool + r) * p.src_tok_stride + ulong(head) * p.src_head_stride + p.src_off + d];
        }
        if (p.pool > 1u) v = v / float(p.pool);
        row[d] = v;
        ss += v * v;
    }
    const float tot = tg_sum(ss, scratch, sgid, lane, ntg);
    if (p.has_norm != 0u) {
        const float inv = 1.0f / precise::sqrt(tot / float(p.dim) + p.eps);
        for (uint d = tid; d < p.dim; d += ntg) row[d] = row[d] * inv * w[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o = dst + ulong(t) * p.dst_tok_stride + ulong(head) * p.dst_head_stride;
    const float pos = float(p.pos0 + t * p.pos_step);
    const uint half_rot = p.n_rot / 2;
    for (uint i = tid; i < half_rot; i += ntg) {
        const float a = row[i], b = row[i + half_rot];
        const float ang = pos * freq[i];
        const float c = precise::cos(ang), s = precise::sin(ang);
        o[i] = a * c - b * s;
        o[i + half_rot] = a * s + b * c;
    }
    for (uint d = p.n_rot + tid; d < p.dim; d += ntg) o[d] = row[d];
}

// Block-4 indexer score for query t and pooled block b (causal: b < n_pool(t)
// with n_pool(t) = (pos0 + t + 1) / ratio):
// score = scale * sum_h relu(q[t, h] . kpool[b]); non-causal slots get -inf.
kernel void kernel_index_score(device const float* q [[buffer(0)]],
                               device const float* kp [[buffer(1)]],
                               device float* scores [[buffer(2)]],
                               constant ScoreParams& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint b = gid.x, t = gid.y;
    if (b >= p.nb || t >= p.n_tok) return;
    const uint n_pool = (p.pos0 + t + 1) / p.ratio;
    device float* so = scores + ulong(t) * p.nb + b;
    if (b >= n_pool) {
        *so = -INFINITY;
        return;
    }
    device const float* kr = kp + ulong(b) * p.dim;
    float acc = 0.0f;
    for (uint h = 0; h < p.n_heads; ++h) {
        device const float* qr = q + (ulong(t) * p.n_heads + h) * p.dim;
        float d = 0.0f;
        for (uint i = 0; i < p.dim; ++i) d += qr[i] * kr[i];
        acc += max(d, 0.0f);
    }
    const float s = acc * p.scale;
    *so = s == 0.0f ? 0.0f : s;  // canonical +0 for exact ties
}

inline uint score_key(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

inline uint tg_sum_u(uint v, threadgroup uint* scratch, ushort sgid, ushort lane, ushort ntg) {
    v = simd_sum(v);
    if (lane == 0) scratch[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    const ushort nsg = (ntg + SIMD_W - 1) / SIMD_W;
    for (ushort s = 0; s < nsg; ++s) tot += scratch[s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

// Top-`budget` causal block selection per query token (ties -> lower block
// index). mask[t * nb + b] = 1 for selected blocks, 0 otherwise (including
// every non-causal slot). When n_pool <= budget every causal block is kept.
// Exact radix select over order-preserving score keys. One threadgroup per t.
kernel void kernel_index_select(device const float* scores [[buffer(0)]],
                                device uint* mask [[buffer(1)]],
                                constant SelectParams& p [[buffer(2)]],
                                uint t [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort ntg [[threads_per_threadgroup]],
                                ushort sgid [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint scratch[32];
    if (t >= p.n_tok) return;  // uniform per threadgroup
    const uint n = min((p.pos0 + t + 1) / p.ratio, p.nb);
    device const float* s = scores + ulong(t) * p.nb;
    device uint* m = mask + ulong(t) * p.nb;
    if (n <= p.budget) {
        for (uint b = tid; b < p.nb; b += ntg) m[b] = b < n ? 1u : 0u;
        return;
    }
    uint v = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint tr = v | (1u << uint(bit));
        uint c = 0u;
        for (uint b = tid; b < n; b += ntg) c += score_key(s[b]) >= tr ? 1u : 0u;
        c = tg_sum_u(c, scratch, sgid, lane, ntg);
        if (c >= p.budget) v = tr;
    }
    uint cg = 0u;
    for (uint b = tid; b < n; b += ntg) cg += score_key(s[b]) > v ? 1u : 0u;
    cg = tg_sum_u(cg, scratch, sgid, lane, ntg);
    const uint need = p.budget - cg;  // >= 1 ties at v, taken lowest index first
    uint run = 0u;
    for (uint base = 0; base < n; base += ntg) {
        const uint b = base + tid;
        const uint key = b < n ? score_key(s[b]) : 0u;
        const bool eq = b < n && key == v;
        const uint e = eq ? 1u : 0u;
        const uint pre_sg = simd_prefix_exclusive_sum(e);
        const uint sg_tot = simd_sum(e);
        if (lane == 0) scratch[sgid] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pre = pre_sg, tot = 0u;
        const ushort nsg = (ntg + SIMD_W - 1) / SIMD_W;
        for (ushort q = 0; q < nsg; ++q) {
            if (q < sgid) pre += scratch[q];
            tot += scratch[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b < n) m[b] = (key > v || (eq && run + pre < need)) ? 1u : 0u;
        run += tot;
    }
    for (uint b = n + tid; b < p.nb; b += ntg) m[b] = 0u;
}

// Exclusive rank in thread order, including prior SIMD groups.
inline uint block_rank(uint flag, threadgroup uint* sums, ushort tid, ushort ntg, thread uint& total) {
    const uint sg = tid / SIMD_W;
    const uint local_rank = simd_prefix_exclusive_sum(flag);
    const uint count = simd_sum(flag);
    if (tid % SIMD_W == 0) sums[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = local_rank;
    total = 0;
    for (uint i = 0; i < ntg / SIMD_W; ++i) {
        if (i < sg) rank += sums[i];
        total += sums[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rank;
}

// Descend the four most-significant-byte histograms. rank is one-based
// within the winning prefix, hence exactly the number of ties to keep
// after the last digit. score_key preserves even signed zeros and NaN bits.
kernel void kernel_index_select_compact(device const float* scores [[buffer(0)]],
                                        device uint* blocks [[buffer(1)]], device uint* counts [[buffer(2)]],
                                        device uint* mask [[buffer(3)]], constant SelectParams& p [[buffer(4)]],
                                        uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_uint bins[256];
    threadgroup uint sums[32], winner[2];
    if (t >= p.n_tok) return;
    const uint n = min((p.pos0 + t + 1) / p.ratio, p.nb);
    device const float* s = scores + ulong(t) * p.nb;
    device uint* dst = blocks + ulong(t) * p.budget;
    if (tid == 0) counts[t] = min(n, p.budget);
    const uint one = p.pad0 == 1 ? as_type<uint>(1.0f) : 1u;
    if (n <= p.budget || !p.budget) {
        for (uint b = tid; b < min(n, p.budget); b += ntg) dst[b] = b;
        if (p.pad0) for (uint b = tid; b < p.nb; b += ntg)
            mask[ulong(t) * p.nb + b] = b < min(n, p.budget) ? one : 0u;
        return;
    }
    uint prefix = 0, known = 0, rank = p.budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += ntg) atomic_store_explicit(&bins[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < n; b += ntg) {
            const uint key = score_key(s[b]);
            if ((key & known) == prefix)
                atomic_fetch_add_explicit(&bins[(key >> shift) & 255], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One SIMD group scans the bins in descending order.
        if (tid < SIMD_W) {
            uint above = 0;
            for (uint i = 0; i < 256; i += SIMD_W) {
                const uint digit = 255 - i - tid;
                const uint count = atomic_load_explicit(&bins[digit], memory_order_relaxed);
                const uint before = above + simd_prefix_exclusive_sum(count);
                if (before < rank && rank <= before + count) {
                    winner[0] = digit;
                    winner[1] = rank - before;
                }
                above += simd_sum(count);
                if (above >= rank) break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= winner[0] << shift;
        rank = winner[1];
        known |= 255u << shift;
    }
    uint ties = 0, used = 0;
    for (uint base = 0; base < n; base += ntg) {
        const uint b = base + tid;
        const uint key = b < n ? score_key(s[b]) : 0u;
        const bool eq = b < n && key == prefix;
        uint count;
        const uint tie = ties + block_rank(uint(eq), sums, tid, ntg, count);
        ties += count;
        const bool take = b < n && (key > prefix || (eq && tie < rank));
        const uint slot = used + block_rank(uint(take), sums, tid, ntg, count);
        if (take) dst[slot] = b;
        if (p.pad0 && b < n) mask[ulong(t) * p.nb + b] = take ? one : 0u;
        used += count;
    }
    if (p.pad0) for (uint b = n + tid; b < p.nb; b += ntg) mask[ulong(t) * p.nb + b] = 0u;
}

// QSA causal GQA attention over the selected cells (kv head = h / (n_head / n_kv)),
// scale = 1/sqrt(head_dim), online softmax in FP32, output multiplied by
// sigmoid(gate). Query t (position pos0 + t) visits cells c <= pos; with the
// indexer active, a cell in a complete block (c < n_pool * ratio) is kept
// only when its block is selected; the incomplete tail is always kept.
//
// FlashDecoding: QSA_NSG SIMD-groups per (head, t) threadgroup. SIMD-group s
// visits c = s, s + QSA_NSG, ... <= pos (a partition that depends only on c
// and pos, never on pos0 or n_tok, so a query gives identical bits in a
// prefill chunk and a decode step) with its own online softmax (mx, l, acc).
// The partials merge in threadgroup memory in fixed s = 0..QSA_NSG-1 order.
// A SIMD-group that visited no cell (pos < QSA_NSG - 1, or all of its cells
// masked out) keeps l == 0 and is skipped, so -inf - -inf never forms; a NaN
// l (a NaN score or value) is not skipped, so NaN still propagates.
// head_dim == 256: each lane owns dims [4 lane, 4 lane + 4) and
// [128 + 4 lane, 128 + 4 lane + 4) in registers. Otherwise lane owns dims
// lane + 32 m (m < ATT_PER), merged in passes of QSA_TILE dims.
#define QSA_NSG 8
#define QSA_TILE 256

// Merge weights w[s] = exp(mx_s - M) (0 for an empty partial), M = max over
// non-empty partials; returns L = sum_s w[s] * l_s, all in fixed s order.
inline float qsa_merge_weights(threadgroup const float* sm_mx, threadgroup const float* sm_l, thread float* w) {
    float M = -INFINITY;
    for (uint s = 0; s < QSA_NSG; ++s) {
        if (sm_l[s] != 0.0f) M = max(M, sm_mx[s]);
    }
    float L = 0.0f;
    for (uint s = 0; s < QSA_NSG; ++s) {
        w[s] = sm_l[s] != 0.0f ? precise::exp(sm_mx[s] - M) : 0.0f;
        L = fma(w[s], sm_l[s], L);
    }
    return L;
}

inline float qsa_dot4(float4 a, float4 b, float acc) {
    acc = fma(a.x, b.x, acc);
    acc = fma(a.y, b.y, acc);
    acc = fma(a.z, b.z, acc);
    return fma(a.w, b.w, acc);
}

inline float4 qsa_ld4(device const float* p) { return float4(*(device const packed_float4*)p); }

kernel void kernel_qsa_attn(device const float* q [[buffer(0)]],
                            device const float* kc [[buffer(1)]],
                            device const float* vc [[buffer(2)]],
                            device const uint* mask [[buffer(3)]],
                            device const float* gsrc [[buffer(4)]],
                            device float* out [[buffer(5)]],
                            constant AttnParams& p [[buffer(6)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sgid [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_mx[QSA_NSG], sm_l[QSA_NSG];
    threadgroup float4 sm_acc4[QSA_NSG * QSA_TILE / 4];
    threadgroup float* sm_acc = (threadgroup float*)sm_acc4;
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;  // uniform per threadgroup
    const uint kvh = h / (p.n_head / p.n_kv);
    const uint pos = p.pos0 + t;
    const uint n_pool = p.use_mask != 0u ? (pos + 1) / p.ratio : 0u;
    const uint tail0 = n_pool * p.ratio;
    device const uint* mrow = mask + ulong(t) * p.nb;
    const ulong kv_stride = ulong(p.n_kv) * p.hd;
    device const float* kb = kc + ulong(kvh) * p.hd;
    device const float* vb = vc + ulong(kvh) * p.hd;
    device const float* qr = q + (ulong(t) * p.n_head + h) * p.hd;
    device const float* gr = gsrc + (ulong(t) * p.gate_stride + ulong(h) * p.gate_head_stride + p.gate_off);
    device float* orow = out + (ulong(t) * p.n_head + h) * p.hd;
    float mx = -INFINITY, l = 0.0f;
    float w[QSA_NSG];

    if (p.hd == QSA_TILE) {
        const uint o0 = uint(lane) * 4u, o1 = QSA_TILE / 2 + uint(lane) * 4u;
        const float4 q0 = qsa_ld4(qr + o0), q1 = qsa_ld4(qr + o1);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint c = uint(sgid); c <= pos; c += QSA_NSG) {
            if (c < tail0 && mrow[c / p.ratio] == 0u) continue;
            device const float* kr = kb + ulong(c) * kv_stride;
            const float d = qsa_dot4(q1, qsa_ld4(kr + o1), qsa_dot4(q0, qsa_ld4(kr + o0), 0.0f));
            const float sc = simd_sum(d) * p.scale;
            const float nm = max(mx, sc);
            const float corr = precise::exp(mx - nm);
            const float pe = precise::exp(sc - nm);
            l = fma(l, corr, pe);
            device const float* vr = vb + ulong(c) * kv_stride;
            a0 = fma(float4(pe), qsa_ld4(vr + o0), a0 * corr);
            a1 = fma(float4(pe), qsa_ld4(vr + o1), a1 * corr);
            mx = nm;
        }
        if (lane == 0) {
            sm_mx[sgid] = mx;
            sm_l[sgid] = l;
        }
        sm_acc4[(uint(sgid) * QSA_TILE + o0) / 4] = a0;
        sm_acc4[(uint(sgid) * QSA_TILE + o1) / 4] = a1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float L = qsa_merge_weights(sm_mx, sm_l, w);
        float num = 0.0f;
        for (uint s = 0; s < QSA_NSG; ++s) num = fma(w[s], sm_acc[s * QSA_TILE + tid], num);
        orow[tid] = (num / L) * sigmoid_f(gr[tid]);
        return;
    }

    const uint per = (p.hd + SIMD_W - 1) / SIMD_W;
    float qv[ATT_PER], acc[ATT_PER];
    for (uint m = 0; m < ATT_PER; ++m) {
        const uint i = lane + SIMD_W * m;
        qv[m] = (m < per && i < p.hd) ? qr[i] : 0.0f;
        acc[m] = 0.0f;
    }
    for (uint c = uint(sgid); c <= pos; c += QSA_NSG) {
        if (c < tail0 && mrow[c / p.ratio] == 0u) continue;
        device const float* kr = kb + ulong(c) * kv_stride;
        float d = 0.0f;
        for (uint m = 0; m < ATT_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            if (m < per && i < p.hd) d = fma(qv[m], kr[i], d);
        }
        const float sc = simd_sum(d) * p.scale;
        const float nm = max(mx, sc);
        const float corr = precise::exp(mx - nm);
        const float pe = precise::exp(sc - nm);
        l = fma(l, corr, pe);
        device const float* vr = vb + ulong(c) * kv_stride;
        for (uint m = 0; m < ATT_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            if (m < per && i < p.hd) acc[m] = fma(pe, vr[i], acc[m] * corr);
        }
        mx = nm;
    }
    if (lane == 0) {
        sm_mx[sgid] = mx;
        sm_l[sgid] = l;
    }
    float L = 0.0f;
    // Pass b merges dims [b * QSA_TILE, (b + 1) * QSA_TILE): register m holds
    // dim lane + 32 m, so the pass covers m in [8 b, 8 b + 8).
    for (uint base = 0; base < p.hd; base += QSA_TILE) {  // uniform: <= 2 passes
        for (uint m = 0; m < ATT_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            if (m < per && i >= base && i < base + QSA_TILE && i < p.hd) sm_acc[uint(sgid) * QSA_TILE + (i - base)] = acc[m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base == 0) L = qsa_merge_weights(sm_mx, sm_l, w);
        const uint i = base + tid;
        if (i < p.hd) {
            float num = 0.0f;
            for (uint s = 0; s < QSA_NSG; ++s) num = fma(w[s], sm_acc[s * QSA_TILE + tid], num);
            orow[i] = (num / L) * sigmoid_f(gr[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // before the next pass reuses sm_acc
    }
}
)MSL";

// ---------------------------------------------------------------------------
// Part 6: Slice 8 compact QSA KV cache (specs/SLICE-8-KV-NVFP4-RING.md §3.3).
// Same safe math mode and fp contract(off) as every kernel above.
// ---------------------------------------------------------------------------
const char* const kSrcKv = R"MSL(
struct KvPackParams {
    uint n_tok; uint src_stride; uint src_off; uint pos0; uint n_cols; uint n_kv; uint head_dim; uint head_bytes;
};

// FP4 E2M1 levels: bit 3 = sign, bits 0..2 = magnitude index.
constant float kFp4E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Nearest FP4 E2M1 level of a = |x| / scale (midpoint thresholds).
inline uint fp4_e2m1_code(float x, float scale) {
    const float a = fabs(x) / scale;
    const uint m = a < 0.25f ? 0u
                 : a < 0.75f ? 1u
                 : a < 1.25f ? 2u
                 : a < 1.75f ? 3u
                 : a < 2.5f  ? 4u
                 : a < 3.5f  ? 5u
                 : a < 5.0f  ? 6u
                 : 7u;
    return (signbit(x) ? 8u : 0u) | m;
}

// FP32 rows -> FP16 rows: dst[(pos0 + t) * n_cols + i] = half(src[t * src_stride + src_off + i]).
inline void pack_f16(device const float* src, device half* dst, KvPackParams p, uint gid) {
    if (gid >= p.n_cols * p.n_tok) return;
    const uint t = gid / p.n_cols, i = gid % p.n_cols;
    dst[(ulong(p.pos0) + t) * p.n_cols + i] = half(src[ulong(t) * p.src_stride + p.src_off + i]);
}

kernel void kernel_kv_pack_f16(device const float* src [[buffer(0)]],
                               device half* dst [[buffer(1)]],
                               constant KvPackParams& p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    pack_f16(src, dst, p, gid);
}

kernel void kernel_kv_pack_pair_f16(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                    device half* kc [[buffer(2)]], device half* vc [[buffer(3)]],
                                    constant KvPackParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    KvPackParams kp = p;
    kp.src_stride = p.n_cols;
    kp.src_off = 0;
    if (gid.y == 0) pack_f16(k, kc, kp, gid.x);
    else pack_f16(v, vc, p, gid.x);
}

// FP32 rows -> packed NVFP4 heads. One thread per (t, kv head, 16-element
// group): scale = half(amax / 6) (a non-finite element -> NaN scale and zero
// nibbles; amax == 0 -> zero scale and nibbles; an underflowing positive
// scale -> the smallest FP16 subnormal; an overflowing one saturates at the
// largest finite FP16 so finite inputs never dequantize to NaN). Nibble
// byte k of a head holds element 2k in bits [3:0] and 2k + 1 in [7:4]; the
// FP16 scales follow at byte n_grp * 8 and the 4-byte pad is written as zero.
inline void pack_nvfp4(device const float* src, device uchar* dst, KvPackParams p, uint gid) {
    const uint n_grp = p.head_dim / 16u;
    const uint per_tok = p.n_kv * n_grp;
    if (gid >= per_tok * p.n_tok) return;
    const uint t = gid / per_tok, r = gid % per_tok, kvh = r / n_grp, g = r % n_grp;
    device const float* s = src + ulong(t) * p.src_stride + p.src_off + ulong(kvh) * p.head_dim + g * 16u;
    float x[16];
    float amax = 0.0f;
    bool finite = true;
    for (uint j = 0; j < 16u; ++j) {
        x[j] = s[j];
        finite = finite && isfinite(x[j]);
        amax = max(amax, fabs(x[j]));
    }
    half sh = half(0.0f);
    uint w0 = 0u, w1 = 0u;
    if (!finite) {
        sh = as_type<half>(ushort(0x7E00));  // canonical quiet NaN
    } else if (amax > 0.0f) {
        sh = half(amax / 6.0f);
        if (sh == half(0.0f)) sh = as_type<half>(ushort(1));        // smallest FP16 subnormal
        if (isinf(sh)) sh = as_type<half>(ushort(0x7BFF));           // largest finite FP16
        const float sc = float(sh);
        for (uint j = 0; j < 8u; ++j) w0 |= fp4_e2m1_code(x[j], sc) << (4u * j);
        for (uint j = 0; j < 8u; ++j) w1 |= fp4_e2m1_code(x[8u + j], sc) << (4u * j);
    }
    device uchar* hb = dst + (ulong(p.pos0) + t) * (ulong(p.n_kv) * p.head_bytes) + ulong(kvh) * p.head_bytes;
    device uint* nw = (device uint*)(hb + g * 8u);
    nw[0] = w0;
    nw[1] = w1;
    device half* scales = (device half*)(hb + n_grp * 8u);
    scales[g] = sh;
    if (g + 1u == n_grp && (n_grp & 1u) != 0u) scales[n_grp] = as_type<half>(ushort(0));
}

kernel void kernel_kv_pack_nvfp4(device const float* src [[buffer(0)]],
                                 device uchar* dst [[buffer(1)]],
                                 constant KvPackParams& p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    pack_nvfp4(src, dst, p, gid);
}

kernel void kernel_kv_pack_pair_nvfp4(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                    device uchar* kc [[buffer(2)]], device uchar* vc [[buffer(3)]],
                                    constant KvPackParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    KvPackParams kp = p;
    kp.src_stride = p.n_cols;
    kp.src_off = 0;
    if (gid.y == 0) pack_nvfp4(k, kc, kp, gid.x);
    else pack_nvfp4(v, vc, p, gid.x);
}

// kernel_index_score over an FP16 pooled-key cache (each key element widened
// to float before the FP32 dot product).
kernel void kernel_index_score_f16(device const float* q [[buffer(0)]],
                                   device const half* kp [[buffer(1)]],
                                   device float* scores [[buffer(2)]],
                                   constant ScoreParams& p [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const uint b = gid.x, t = gid.y;
    if (b >= p.nb || t >= p.n_tok) return;
    const uint n_pool = (p.pos0 + t + 1) / p.ratio;
    device float* so = scores + ulong(t) * p.nb + b;
    if (b >= n_pool) {
        *so = -INFINITY;
        return;
    }
    device const half* kr = kp + ulong(b) * p.dim;
    float acc = 0.0f;
    for (uint h = 0; h < p.n_heads; ++h) {
        device const float* qr = q + (ulong(t) * p.n_heads + h) * p.dim;
        float d = 0.0f;
        for (uint i = 0; i < p.dim; ++i) d += qr[i] * float(kr[i]);
        acc += max(d, 0.0f);
    }
    const float s = acc * p.scale;
    *so = s == 0.0f ? 0.0f : s;  // canonical +0 for exact ties
}

// KV readers for the compact attention kernels. `base` points at kv head
// kvh of cell 0; `stride` is the cell (row) stride in elements (f16) or bytes
// (nvfp4). ld4(c, o) reads dims [o, o + 4) (o % 4 == 0), ld1(c, i) dim i.
struct QsaKvF16 {
    device const half* base;
    ulong stride;
    float4 ld4(uint c, uint o) const { return float4(*(device const packed_half4*)(base + ulong(c) * stride + o)); }
    float ld1(uint c, uint i) const { return float(base[ulong(c) * stride + i]); }
};

struct QsaKvNvfp4 {
    device const uchar* base;
    ulong stride;
    uint nib_bytes;  // (head_dim / 16) * 8: the FP16 group scales start here
    float4 ld4(uint c, uint o) const {
        device const uchar* hb = base + ulong(c) * stride;
        const uint u = uint(*(device const ushort*)(hb + (o >> 1)));
        const float s = float(*(device const half*)(hb + nib_bytes + (o >> 4) * 2u));
        return float4(kFp4E2M1[u & 0xFu], kFp4E2M1[(u >> 4) & 0xFu], kFp4E2M1[(u >> 8) & 0xFu],
                      kFp4E2M1[(u >> 12) & 0xFu]) * s;
    }
    float ld1(uint c, uint i) const {
        device const uchar* hb = base + ulong(c) * stride;
        const uint code = (uint(hb[i >> 1]) >> ((i & 1u) * 4u)) & 0xFu;
        return kFp4E2M1[code] * float(*(device const half*)(hb + nib_bytes + (i >> 4) * 2u));
    }
};

// The kernel_qsa_attn algorithm (same QSA_NSG FlashDecoding partition,
// online softmax with precise::exp, fixed-order merge skipping empty
// partials, NaN propagation), reading K / V through a compact KV reader.
// head_dim == 256: lane owns dims [4 lane, 4 lane + 4) and
// [128 + 4 lane, 128 + 4 lane + 4); otherwise dims lane + 32 m.
struct QsaKvF32 {
    device const float* base;
    ulong stride;
    float4 ld4(uint c, uint o) const { return qsa_ld4(base + ulong(c) * stride + o); }
    float ld1(uint c, uint i) const { return base[ulong(c) * stride + i]; }
};

// Sparse rows use nb as their block stride. Preserve c % 8 even
// across skipped blocks to reproduce dense FP32 reduction order.
template <bool Sparse, typename KV>
inline void qsa_attn_compact(KV kr, KV vr, device const float* q, device const uint* mask,
                             device const float* gsrc, device float* out, constant AttnParams& p, uint h, uint t,
                             ushort tid, ushort sgid, ushort lane, threadgroup float* sm_mx,
                             threadgroup float* sm_l, threadgroup float4* sm_acc4, device const uint* counts) {
    threadgroup float* sm_acc = (threadgroup float*)sm_acc4;
    const uint pos = p.pos0 + t;
    const uint n_pool = Sparse || p.use_mask != 0u ? (pos + 1) / p.ratio : 0u;
    const uint tail0 = n_pool * p.ratio;
    device const uint* mrow = mask + ulong(t) * p.nb;
    device const float* qr = q + (ulong(t) * p.n_head + h) * p.hd;
    device const float* gr = gsrc + (ulong(t) * p.gate_stride + ulong(h) * p.gate_head_stride + p.gate_off);
    device float* orow = out + (ulong(t) * p.n_head + h) * p.hd;
    float mx = -INFINITY, l = 0.0f;
    float w[QSA_NSG];
    const uint selected = Sparse ? counts[t] : 0u;

    if (p.hd == QSA_TILE) {
        const uint o0 = uint(lane) * 4u, o1 = QSA_TILE / 2 + uint(lane) * 4u;
        const float4 q0 = qsa_ld4(qr + o0), q1 = qsa_ld4(qr + o1);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint r = 0; r <= selected; ++r) {
            const uint start = !Sparse ? 0u : (r < selected ? mrow[r] * p.ratio : tail0);
            const uint end = r < selected ? start + p.ratio : pos + 1;
            const uint first = start + ((uint(sgid) - start) & (QSA_NSG - 1));
            for (uint c = first; c < end; c += QSA_NSG) {
                if (!Sparse && c < tail0 && mrow[c / p.ratio] == 0u) continue;
                const float d = qsa_dot4(q1, kr.ld4(c, o1), qsa_dot4(q0, kr.ld4(c, o0), 0.0f));
                const float sc = simd_sum(d) * p.scale;
                const float nm = max(mx, sc);
                const float corr = precise::exp(mx - nm);
                const float pe = precise::exp(sc - nm);
                l = fma(l, corr, pe);
                a0 = fma(float4(pe), vr.ld4(c, o0), a0 * corr);
                a1 = fma(float4(pe), vr.ld4(c, o1), a1 * corr);
                mx = nm;
            }
        }
        if (lane == 0) {
            sm_mx[sgid] = mx;
            sm_l[sgid] = l;
        }
        sm_acc4[(uint(sgid) * QSA_TILE + o0) / 4] = a0;
        sm_acc4[(uint(sgid) * QSA_TILE + o1) / 4] = a1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float L = qsa_merge_weights(sm_mx, sm_l, w);
        float num = 0.0f;
        for (uint s = 0; s < QSA_NSG; ++s) num = fma(w[s], sm_acc[s * QSA_TILE + tid], num);
        orow[tid] = (num / L) * sigmoid_f(gr[tid]);
        return;
    }

    const uint per = (p.hd + SIMD_W - 1) / SIMD_W;
    float qv[ATT_PER], acc[ATT_PER];
    for (uint m = 0; m < ATT_PER; ++m) {
        const uint i = lane + SIMD_W * m;
        qv[m] = (m < per && i < p.hd) ? qr[i] : 0.0f;
        acc[m] = 0.0f;
    }
    for (uint r = 0; r <= selected; ++r) {
        const uint start = !Sparse ? 0u : (r < selected ? mrow[r] * p.ratio : tail0);
        const uint end = r < selected ? start + p.ratio : pos + 1;
        const uint first = start + ((uint(sgid) - start) & (QSA_NSG - 1));
        for (uint c = first; c < end; c += QSA_NSG) {
            if (!Sparse && c < tail0 && mrow[c / p.ratio] == 0u) continue;
            float d = 0.0f;
            for (uint m = 0; m < ATT_PER; ++m) {
                const uint i = lane + SIMD_W * m;
                if (m < per && i < p.hd) d = fma(qv[m], kr.ld1(c, i), d);
            }
            const float sc = simd_sum(d) * p.scale;
            const float nm = max(mx, sc);
            const float corr = precise::exp(mx - nm);
            const float pe = precise::exp(sc - nm);
            l = fma(l, corr, pe);
            for (uint m = 0; m < ATT_PER; ++m) {
                const uint i = lane + SIMD_W * m;
                if (m < per && i < p.hd) acc[m] = fma(pe, vr.ld1(c, i), acc[m] * corr);
            }
            mx = nm;
        }
    }
    if (lane == 0) {
        sm_mx[sgid] = mx;
        sm_l[sgid] = l;
    }
    float L = 0.0f;
    for (uint base = 0; base < p.hd; base += QSA_TILE) {  // uniform: <= 2 passes
        for (uint m = 0; m < ATT_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            if (m < per && i >= base && i < base + QSA_TILE && i < p.hd) sm_acc[uint(sgid) * QSA_TILE + (i - base)] = acc[m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base == 0) L = qsa_merge_weights(sm_mx, sm_l, w);
        const uint i = base + tid;
        if (i < p.hd) {
            float num = 0.0f;
            for (uint s = 0; s < QSA_NSG; ++s) num = fma(w[s], sm_acc[s * QSA_TILE + tid], num);
            orow[i] = (num / L) * sigmoid_f(gr[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // before the next pass reuses sm_acc
    }
}

// QSA attention over an FP16 KV cache [max_ctx, n_kv, head_dim] (halfs).
kernel void kernel_qsa_attn_f16(device const float* q [[buffer(0)]],
                                device const half* kc [[buffer(1)]],
                                device const half* vc [[buffer(2)]],
                                device const uint* mask [[buffer(3)]],
                                device const float* gsrc [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                constant AttnParams& p [[buffer(6)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sgid [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_mx[QSA_NSG], sm_l[QSA_NSG];
    threadgroup float4 sm_acc4[QSA_NSG * QSA_TILE / 4];
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;  // uniform per threadgroup
    const uint kvh = h / (p.n_head / p.n_kv);
    const ulong stride = ulong(p.n_kv) * p.hd;
    const QsaKvF16 kr{kc + ulong(kvh) * p.hd, stride};
    const QsaKvF16 vr{vc + ulong(kvh) * p.hd, stride};
    qsa_attn_compact<false>(kr, vr, q, mask, gsrc, out, p, h, t, tid, sgid, lane, sm_mx, sm_l, sm_acc4, nullptr);
}

kernel void kernel_qsa_attn_f16_sparse(device const float* q [[buffer(0)]],
                                device const half* kc [[buffer(1)]],
                                device const half* vc [[buffer(2)]],
                                device const uint* mask [[buffer(3)]],
                                device const float* gsrc [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                device const uint* counts [[buffer(6)]],
                                constant AttnParams& p [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sgid [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_mx[QSA_NSG], sm_l[QSA_NSG];
    threadgroup float4 sm_acc4[QSA_NSG * QSA_TILE / 4];
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;  // uniform per threadgroup
    const uint kvh = h / (p.n_head / p.n_kv);
    const ulong stride = ulong(p.n_kv) * p.hd;
    const QsaKvF16 kr{kc + ulong(kvh) * p.hd, stride};
    const QsaKvF16 vr{vc + ulong(kvh) * p.hd, stride};
    qsa_attn_compact<true>(kr, vr, q, mask, gsrc, out, p, h, t, tid, sgid, lane, sm_mx, sm_l, sm_acc4, counts);
}

kernel void kernel_qsa_attn_sparse(device const float* q [[buffer(0)]],
                                device const float* kc [[buffer(1)]],
                                device const float* vc [[buffer(2)]],
                                device const uint* mask [[buffer(3)]],
                                device const float* gsrc [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                device const uint* counts [[buffer(6)]],
                                constant AttnParams& p [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sgid [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_mx[QSA_NSG], sm_l[QSA_NSG];
    threadgroup float4 sm_acc4[QSA_NSG * QSA_TILE / 4];
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;  // uniform per threadgroup
    const uint kvh = h / (p.n_head / p.n_kv);
    const ulong stride = ulong(p.n_kv) * p.hd;
    const QsaKvF32 kr{kc + ulong(kvh) * p.hd, stride};
    const QsaKvF32 vr{vc + ulong(kvh) * p.hd, stride};
    qsa_attn_compact<true>(kr, vr, q, mask, gsrc, out, p, h, t, tid, sgid, lane, sm_mx, sm_l, sm_acc4, counts);
}

// QSA attention over a packed NVFP4 KV cache [max_ctx, n_kv, head_bytes].
kernel void kernel_qsa_attn_nvfp4(device const float* q [[buffer(0)]],
                                  device const uchar* kc [[buffer(1)]],
                                  device const uchar* vc [[buffer(2)]],
                                  device const uint* mask [[buffer(3)]],
                                  device const float* gsrc [[buffer(4)]],
                                  device float* out [[buffer(5)]],
                                  constant AttnParams& p [[buffer(6)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sgid [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_mx[QSA_NSG], sm_l[QSA_NSG];
    threadgroup float4 sm_acc4[QSA_NSG * QSA_TILE / 4];
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;  // uniform per threadgroup
    const uint kvh = h / (p.n_head / p.n_kv);
    const uint n_grp = p.hd / 16u;
    const uint nib = n_grp * 8u;
    const uint head_bytes = nib + ((n_grp * 2u + 3u) / 4u) * 4u;
    const ulong stride = ulong(p.n_kv) * head_bytes;
    const QsaKvNvfp4 kr{kc + ulong(kvh) * head_bytes, stride, nib};
    const QsaKvNvfp4 vr{vc + ulong(kvh) * head_bytes, stride, nib};
    qsa_attn_compact<false>(kr, vr, q, mask, gsrc, out, p, h, t, tid, sgid, lane, sm_mx, sm_l, sm_acc4, nullptr);
}

kernel void kernel_qsa_attn_nvfp4_sparse(device const float* q [[buffer(0)]],
                                  device const uchar* kc [[buffer(1)]],
                                  device const uchar* vc [[buffer(2)]],
                                  device const uint* mask [[buffer(3)]],
                                  device const float* gsrc [[buffer(4)]],
                                  device float* out [[buffer(5)]],
                                  device const uint* counts [[buffer(6)]],
                                constant AttnParams& p [[buffer(7)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sgid [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_mx[QSA_NSG], sm_l[QSA_NSG];
    threadgroup float4 sm_acc4[QSA_NSG * QSA_TILE / 4];
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;  // uniform per threadgroup
    const uint kvh = h / (p.n_head / p.n_kv);
    const uint n_grp = p.hd / 16u;
    const uint nib = n_grp * 8u;
    const uint head_bytes = nib + ((n_grp * 2u + 3u) / 4u) * 4u;
    const ulong stride = ulong(p.n_kv) * head_bytes;
    const QsaKvNvfp4 kr{kc + ulong(kvh) * head_bytes, stride, nib};
    const QsaKvNvfp4 vr{vc + ulong(kvh) * head_bytes, stride, nib};
    qsa_attn_compact<true>(kr, vr, q, mask, gsrc, out, p, h, t, tid, sgid, lane, sm_mx, sm_l, sm_acc4, counts);
}
)MSL";

// ---------------------------------------------------------------------------
// Part 7 (Slice 9, specs/SLICE-9-PLE-ROOFLINE.md §3.4): bandwidth-roofline
// GEMVs and the simdgroup_float8x8 prefill GEMM. Selected by
// metal_mat_kernel() from (type, in_dim, T == 1) only.
// ---------------------------------------------------------------------------
const char* const kSrcOpt = R"MSL(
#include <metal_simdgroup_matrix>

#define K256_DIM 256   // mul_mv_k256 / mul_mm_k256: in_dim (32 lanes x 8 elements)
#define K256_NR 4      // output rows per SIMD-group
#define K256_TT 8      // tokens per mul_mm_k256 threadgroup
#define S8_NSG 8       // SIMD-groups per mul_mv_s8 threadgroup (256 threads)
#define S8_NR 2        // output rows per mul_mv_s8 threadgroup
#define SG_BM 32       // mul_mm_sg: output rows per threadgroup
#define SG_BN 32       // mul_mm_sg: tokens per threadgroup
#define SG_BK 32       // mul_mm_sg: K step (two 16-weight units)
#define SG_MID 8       // mul_mm_sg: K steps per mid-level partial sum

// ---- Full-SIMD Narrow-K (in_dim == 256, float formats) --------------------
// Lane l owns elements [8l, 8l + 8) of the row: x once in two float4
// registers, each row's 8 weights as two coalesced packed 4-vectors.
template <int FMT>
inline void k256_w8(device const uchar* row, uint e, thread float4& w0, thread float4& w1);

template <>
inline void k256_w8<FMT_F32>(device const uchar* row, uint e, thread float4& w0, thread float4& w1) {
    device const float* f = (device const float*)row + e;
    w0 = float4(*((device const packed_float4*)f));
    w1 = float4(*((device const packed_float4*)(f + 4)));
}

template <>
inline void k256_w8<FMT_F16>(device const uchar* row, uint e, thread float4& w0, thread float4& w1) {
    device const half* f = (device const half*)row + e;
    w0 = float4(half4(*((device const packed_half4*)f)));
    w1 = float4(half4(*((device const packed_half4*)(f + 4))));
}

template <>
inline void k256_w8<FMT_BF16>(device const uchar* row, uint e, thread float4& w0, thread float4& w1) {
    device const ushort* f = (device const ushort*)row + e;
    const ushort4 a = ushort4(*((device const packed_ushort4*)f));
    const ushort4 b = ushort4(*((device const packed_ushort4*)(f + 4)));
    w0 = float4(bf16_bits_to_f32(a.x), bf16_bits_to_f32(a.y), bf16_bits_to_f32(a.z), bf16_bits_to_f32(a.w));
    w1 = float4(bf16_bits_to_f32(b.x), bf16_bits_to_f32(b.y), bf16_bits_to_f32(b.z), bf16_bits_to_f32(b.w));
}

// One lane's 8-element partial dot product: two explicit fma chains.
// mul_mv_k256 and mul_mm_k256 share it, so a token's GEMM output equals its
// GEMV output bit for bit (same lane partials, same simd_sum).
inline float k256_dot8(float4 w0, float4 w1, float4 a0, float4 a1) {
    float s0 = w0.x * a0.x, s1 = w1.x * a1.x;
    s0 = fma(w0.y, a0.y, s0); s1 = fma(w1.y, a1.y, s1);
    s0 = fma(w0.z, a0.z, s0); s1 = fma(w1.z, a1.z, s1);
    s0 = fma(w0.w, a0.w, s0); s1 = fma(w1.w, a1.w, s1);
    return s0 + s1;
}

// GEMV, T == 1: MAT_NSG SIMD-groups x K256_NR rows per threadgroup.
// Grid: ceil(out_dim / (MAT_NSG * K256_NR)) threadgroups of 128 threads.
// No threadgroup memory, no barrier; rows >= out_dim load a clamped row and
// are never stored.
template <int FMT>
kernel void kernel_mul_mv_k256(device const uchar* W [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant MulMatParams& p [[buffer(3)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               ushort sgid [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tgid * MAT_NSG + uint(sgid)) * K256_NR;
    if (r0 >= p.out_dim) return;  // uniform per SIMD-group
    const uint e = uint(lane) * 8u;
    const float4 a0 = ld4(x + e), a1 = ld4(x + e + 4);
    for (uint r = 0; r < K256_NR; ++r) {
        const uint row = r0 + r;
        float4 w0, w1;
        k256_w8<FMT>(W + ulong(min(row, p.out_dim - 1u)) * p.row_bytes, e, w0, w1);
        const float s = simd_sum(k256_dot8(w0, w1, a0, a1));
        if (lane == 0 && row < p.out_dim) y[row] = s;
    }
}

// GEMM twin of mul_mv_k256 (T > 1, in_dim == 256): K256_NR rows' weights
// held in registers and reused for K256_TT tokens.
// Grid: (ceil(out_dim / (MAT_NSG * K256_NR)), ceil(n_tok / K256_TT)).
template <int FMT>
kernel void kernel_mul_mm_k256(device const uchar* W [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant MulMatParams& p [[buffer(3)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               ushort sgid [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tgid.x * MAT_NSG + uint(sgid)) * K256_NR;
    const uint t0 = tgid.y * K256_TT;
    if (r0 >= p.out_dim || t0 >= p.n_tok) return;  // uniform per SIMD-group
    const uint nt = min(uint(K256_TT), p.n_tok - t0);
    const uint e = uint(lane) * 8u;
    float4 w[K256_NR][2];
    for (uint r = 0; r < K256_NR; ++r) {
        k256_w8<FMT>(W + ulong(min(r0 + r, p.out_dim - 1u)) * p.row_bytes, e, w[r][0], w[r][1]);
    }
    for (uint t = 0; t < nt; ++t) {  // uniform trip count
        device const float* xt = x + ulong(t0 + t) * K256_DIM + e;
        const float4 a0 = ld4(xt), a1 = ld4(xt + 4);
        for (uint r = 0; r < K256_NR; ++r) {
            const float s = simd_sum(k256_dot8(w[r][0], w[r][1], a0, a1));
            if (lane == 0 && r0 + r < p.out_dim) y[ulong(t0 + t) * p.out_dim + r0 + r] = s;
        }
    }
}

// ---- Split-8 Wide-K GEMV (T == 1, in_dim >= 8192, every format) ------------
// All S8_NSG SIMD-groups of a threadgroup walk disjoint unit strides of the
// same S8_NR rows (unit u = sgid * 32 + lane, step 256); the 8 partials of
// each row are added in fixed s = 0..7 order through threadgroup memory.
// Grid: ceil(out_dim / S8_NR) threadgroups of 256 threads.
template <int FMT>
kernel void kernel_mul_mv_s8(device const uchar* W [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             constant MulMatParams& p [[buffer(3)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             ushort sgid [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[S8_NSG * S8_NR];
    const uint r0 = tgid * S8_NR;  // < out_dim by construction of the grid
    float acc[S8_NR];
    rows_dot<FMT, S8_NR, 1>(W, p.row_bytes, r0, p.out_dim, x, p.in_dim, p.n_chunks, 1u,
                            uint(sgid) * SIMD_W + uint(lane), S8_NSG * SIMD_W, acc);
    for (uint r = 0; r < S8_NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) red[uint(sgid) * S8_NR + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && uint(lane) < S8_NR) {
        const uint row = r0 + uint(lane);
        if (row < p.out_dim) {
            float out = 0.0f;
            for (uint s = 0; s < S8_NSG; ++s) out += red[s * S8_NR + uint(lane)];
            y[row] = out;
        }
    }
}

// ---- simdgroup_float8x8 tiled prefill GEMM (T > 1) -------------------------
// Each SIMD-group owns a 16 x 16 output sub-tile as 2 x 2 FP32 8x8 tiles.
// Stage matching 16-wide units of W and x using the same K permutation,
// including the non-contiguous K-quant and IQ4_XS units. Both paths pad
// partial tiles with zeros and use the same reduction tree.
//
// Accumulation is hierarchical FP32 (the MMA chains its 8 products onto its
// accumulator, so a single accumulator over K would be a K-long FMA chain):
// each 8-wide product starts a fresh tile (simdgroup_multiply), a K step's
// four tiles are added pairwise, SG_MID steps accumulate in a mid-level tile
// that is flushed into the total every SG_MID steps. Element-wise adds use
// thread_elements(), so a non-finite value never leaks across rows or
// tokens. The structure depends only on in_dim: each output accumulates the
// same K tiles in the same order whatever T, out_dim or its tile position,
// so chunked prefill and merged / separate matrices agree bit for bit.
// The simdgroup matrices are named variables (never arrays indexed in loops,
// which spill them out of registers).
#define SG_TILE(I, J, MID)                                                                        \
    {                                                                                             \
        threadgroup const float* wa = sm_w + (sr * 16u + 8u * (I)) * SG_BK;                       \
        threadgroup const float* xs = sm_x + st * 16u + 8u * (J);                                 \
        simdgroup_float8x8 a, b, q0, q1, q2, q3;                                                  \
        simdgroup_load(a, wa + 0, SG_BK);                                                         \
        simdgroup_load(b, xs + 0 * BN, BN);                                                       \
        simdgroup_multiply(q0, a, b);                                                             \
        simdgroup_load(a, wa + 8, SG_BK);                                                         \
        simdgroup_load(b, xs + 8 * BN, BN);                                                       \
        simdgroup_multiply(q1, a, b);                                                             \
        simdgroup_load(a, wa + 16, SG_BK);                                                        \
        simdgroup_load(b, xs + 16 * BN, BN);                                                      \
        simdgroup_multiply(q2, a, b);                                                             \
        simdgroup_load(a, wa + 24, SG_BK);                                                        \
        simdgroup_load(b, xs + 24 * BN, BN);                                                      \
        simdgroup_multiply(q3, a, b);                                                             \
        MID.thread_elements() +=                                                                  \
            (q0.thread_elements() + q1.thread_elements()) + (q2.thread_elements() + q3.thread_elements()); \
    }

template <int FMT, uint BM, uint BN, bool Indexed>
inline void mma_tile(device const uchar* W, device const float* x, device float* y,
                     constant MulMatParams& p, uint r0, uint t0, uint nt, device const uint* pairs,
                     threadgroup float* sm_w, threadgroup float* sm_x, ushort tid, ushort sgid) {
    constexpr uint threads = (BM / 16) * (BN / 16) * SIMD_W;
    const uint sr = sgid / (BN / 16), st = sgid % (BN / 16);
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c00 = zero, c01 = zero, c10 = zero, c11 = zero;  // totals
    simdgroup_float8x8 m00 = zero, m01 = zero, m10 = zero, m11 = zero;  // mid-level partials
    const uint n_steps = p.n_chunks / 2u;  // in_dim % 32 == 0
    for (uint ks = 0; ks < n_steps; ++ks) {
        if (tid < 2 * BM) {
            const uint r = uint(tid) >> 1, du = uint(tid) & 1u, row = r0 + r;
            threadgroup float* dst = sm_w + r * SG_BK + du * 16u;
            if (row < p.out_dim) {
                float w[CHUNK];
                unit_w<FMT>(W + ulong(row) * p.row_bytes, 2u * ks + du, w);
                for (uint j = 0; j < CHUNK; ++j) dst[j] = w[j];
            } else {
                for (uint j = 0; j < CHUNK; ++j) dst[j] = 0.0f;
            }
        }
        // Dense uses the second 64 threads for x. The 64-thread expert
        // tile reuses its first SIMD-group to gather up to 16 pairs.
        const uint q = Indexed ? uint(tid) : uint(tid) - 2 * BM;
        if (q < 2 * BN) {
            const uint du = q / BN, t = q % BN;
            threadgroup float* dst = sm_x + (du * 16u) * BN + t;
            if (t < nt) {
                uint xa, xb;
                unit_x<FMT>(2u * ks + du, xa, xb);
                const uint pair = Indexed ? pairs[t] : t0 + t;
                const uint xi = Indexed && p.broadcast_x ? pair / p.k : pair;
                device const float* xt = x + ulong(xi) * p.in_dim;
                const float4 v0 = ld4(xt + xa), v1 = ld4(xt + xa + 4), v2 = ld4(xt + xb), v3 = ld4(xt + xb + 4);
                dst[0 * BN] = v0.x; dst[1 * BN] = v0.y; dst[2 * BN] = v0.z; dst[3 * BN] = v0.w;
                dst[4 * BN] = v1.x; dst[5 * BN] = v1.y; dst[6 * BN] = v1.z; dst[7 * BN] = v1.w;
                dst[8 * BN] = v2.x; dst[9 * BN] = v2.y; dst[10 * BN] = v2.z; dst[11 * BN] = v2.w;
                dst[12 * BN] = v3.x; dst[13 * BN] = v3.y; dst[14 * BN] = v3.z; dst[15 * BN] = v3.w;
            } else {
                for (uint j = 0; j < CHUNK; ++j) dst[j * BN] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        SG_TILE(0u, 0u, m00)
        SG_TILE(0u, 1u, m01)
        SG_TILE(1u, 0u, m10)
        SG_TILE(1u, 1u, m11)
        if ((ks + 1u) % SG_MID == 0u || ks + 1u == n_steps) {  // uniform
            c00.thread_elements() += m00.thread_elements();
            c01.thread_elements() += m01.thread_elements();
            c10.thread_elements() += m10.thread_elements();
            c11.thread_elements() += m11.thread_elements();
            m00 = zero;
            m01 = zero;
            m10 = zero;
            m11 = zero;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Reuse sm_w for the transposed result. Adjacent threads write adjacent rows.
    threadgroup float* cs = sm_w;
    simdgroup_store(c00, cs + (st * 16u + 0u) * BM + sr * 16u + 0u, BM, ulong2(0, 0), true);
    simdgroup_store(c01, cs + (st * 16u + 8u) * BM + sr * 16u + 0u, BM, ulong2(0, 0), true);
    simdgroup_store(c10, cs + (st * 16u + 0u) * BM + sr * 16u + 8u, BM, ulong2(0, 0), true);
    simdgroup_store(c11, cs + (st * 16u + 8u) * BM + sr * 16u + 8u, BM, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = uint(tid); i < BM * BN; i += threads) {
        const uint t = i / BM, r = i % BM;
        if (r0 + r < p.out_dim && t < nt) {
            const uint pair = Indexed ? pairs[t] : t0 + t;
            y[ulong(pair) * p.out_dim + r0 + r] = cs[i];
        }
    }
}

template <int FMT>
kernel void kernel_mul_mm_sg(device const uchar* W [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             constant MulMatParams& p [[buffer(3)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_w[SG_BM * SG_BK];  // [row][k]
    threadgroup float sm_x[SG_BK * SG_BN];  // [k][token]
    const uint t0 = tgid.y * SG_BN;
    if (t0 >= p.n_tok) return;
    mma_tile<FMT, SG_BM, SG_BN, false>(W, x, y, p, tgid.x * SG_BM, t0, min(uint(SG_BN), p.n_tok - t0),
                                         nullptr, sm_w, sm_x, tid, sgid);
}

// A group is stored once as 8-pair descriptors so a scalar projection and
// an MMA projection can share the same stable permutation.
template <int FMT>
kernel void kernel_mul_mm_id_sg(device const uchar* W [[buffer(0)]],
                                device const float* x [[buffer(1)]],
                                device float* y [[buffer(2)]],
                                device const uint* pairs [[buffer(3)]],
                                device const MoeTileDesc* tiles [[buffer(4)]],
                                device const uint* meta [[buffer(5)]],
                                constant MulMatParams& p [[buffer(6)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sgid [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= meta[0]) return;
    const MoeTileDesc tile = tiles[tgid.y];
    constexpr uint BM = 32, BN = 16;
    if (tile.offset % BN) return;
    uint nt = tile.count;
    if (tgid.y + 1 < meta[0] && tiles[tgid.y + 1].expert == tile.expert)
        nt += tiles[tgid.y + 1].count;
    const uint r0 = tgid.x * BM;
    pairs += tile.start;
    if (tile.expert >= p.n_expert) {
        if (tid < BM && r0 + tid < p.out_dim)
            for (uint t = 0; t < nt; ++t) y[ulong(pairs[t]) * p.out_dim + r0 + tid] = NAN;
        return;
    }
    threadgroup float sm_w[BM * SG_BK], sm_x[SG_BK * BN];
    mma_tile<FMT, BM, BN, true>(W + ulong(tile.expert) * p.expert_bytes, x, y, p, r0, 0, nt,
                                  pairs, sm_w, sm_x, tid, sgid);
}

typedef decltype(kernel_mul_mm_id_sg<FMT_F32>) mul_id_sg_t;
typedef decltype(kernel_mul_mv_k256<FMT_F32>) mul_k256_mv_t;
typedef decltype(kernel_mul_mm_k256<FMT_F32>) mul_k256_mm_t;
typedef decltype(kernel_mul_mv_s8<FMT_F32>) mul_s8_t;
typedef decltype(kernel_mul_mm_sg<FMT_F32>) mul_sg_t;

#define Q4M_INST_K256(SFX, FMT)                                                                  \
    template [[host_name("mul_mv_k256_" #SFX)]] kernel mul_k256_mv_t kernel_mul_mv_k256<FMT>;    \
    template [[host_name("mul_mm_k256_" #SFX)]] kernel mul_k256_mm_t kernel_mul_mm_k256<FMT>;
#define Q4M_INST_S8(SFX, FMT) template [[host_name("mul_mv_s8_" #SFX)]] kernel mul_s8_t kernel_mul_mv_s8<FMT>;
#define Q4M_INST_SG(SFX, FMT) \
    template [[host_name("mul_mm_id_sg_" #SFX)]] kernel mul_id_sg_t kernel_mul_mm_id_sg<FMT>; \
    template [[host_name("mul_mm_sg_" #SFX)]] kernel mul_sg_t kernel_mul_mm_sg<FMT>;

Q4M_INST_K256(f32, FMT_F32)
Q4M_INST_K256(f16, FMT_F16)
Q4M_INST_K256(bf16, FMT_BF16)

Q4M_INST_S8(f32, FMT_F32)
Q4M_INST_S8(f16, FMT_F16)
Q4M_INST_S8(bf16, FMT_BF16)
Q4M_INST_S8(q4_0, FMT_Q4_0)
Q4M_INST_S8(q5_0, FMT_Q5_0)
Q4M_INST_S8(q8_0, FMT_Q8_0)
Q4M_INST_S8(q4_k, FMT_Q4_K)
Q4M_INST_S8(q5_k, FMT_Q5_K)
Q4M_INST_S8(q6_k, FMT_Q6_K)
Q4M_INST_S8(iq4_nl, FMT_IQ4_NL)
Q4M_INST_S8(iq4_xs, FMT_IQ4_XS)

Q4M_INST_SG(f32, FMT_F32)
Q4M_INST_SG(f16, FMT_F16)
Q4M_INST_SG(bf16, FMT_BF16)
Q4M_INST_SG(q8_0, FMT_Q8_0)
Q4M_INST_SG(q4_k, FMT_Q4_K)
Q4M_INST_SG(q5_k, FMT_Q5_K)
Q4M_INST_SG(q6_k, FMT_Q6_K)
Q4M_INST_SG(iq4_xs, FMT_IQ4_XS)
)MSL";


// ---------------------------------------------------------------------------
// Part 8: Slice 10 speculative decoding (specs/SLICE-10-SPECULATIVE.md §3.1):
// per-step recurrent-state snapshots for zero-replay verify rollback and the
// MTP (blk.<base>) [enorm(e) | hnorm(h)] concatenation.
// ---------------------------------------------------------------------------
const char* const kSrcSpec = R"MSL(
// kernel_gdn_recurrence with one extra output: after every step t with
// t + 1 < n_tok the post-step register state M is written to
// snap_ssm[(t * (n_v_heads * dv) + row) * dk + i]. The recurrence itself
// (and the final state / outputs) is bit-identical to kernel_gdn_recurrence.
// Inline parameters follow the six device buffers.
kernel void kernel_gdn_recurrence_snap(device const float* qkv [[buffer(0)]],
                                       device const float* beta [[buffer(1)]],
                                       device const float* g [[buffer(2)]],
                                       device float* state [[buffer(3)]],
                                       device float* out [[buffer(4)]],
                                       device float* snap_ssm [[buffer(5)]],
                                       constant GdnParams& p [[buffer(6)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       ushort sgid [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    gdn_step_rows<GDN_PER, true>(qkv, beta, g, state, out, snap_ssm, p, tgid, sgid, lane);
}

kernel void kernel_gdn_recurrence_snap_dk128(device const float* qkv [[buffer(0)]],
                                       device const float* beta [[buffer(1)]],
                                       device const float* g [[buffer(2)]],
                                       device float* state [[buffer(3)]],
                                       device float* out [[buffer(4)]],
                                       device float* snap_ssm [[buffer(5)]],
                                       constant GdnParams& p [[buffer(6)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       ushort sgid [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    gdn_step_rows<4, true>(qkv, beta, g, state, out, snap_ssm, p, tgid, sgid, lane);
}

// Intermediate Gated DeltaNet conv histories: for every step t < n_tok - 1
// the history after t + 1 frames, [old state | src[0..t]], in the state
// layout (frame `lag` back at (lag - 1) * channels + ch), written to
// snap[t * hist * channels ..]. Must run BEFORE kernel_ssm_conv_state_update
// mutates `state`. One thread per (t, ch).
kernel void kernel_ssm_conv_state_snap(device const float* src [[buffer(0)]],
                                       device const float* state [[buffer(1)]],
                                       device float* snap [[buffer(2)]],
                                       constant ConvParams& p [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    const uint C = p.channels;
    if (p.n_tok < 2 || gid >= C * (p.n_tok - 1)) return;
    const uint t = gid / C, ch = gid % C;
    const uint n = t + 1;  // frames consumed after step t
    device float* dst = snap + ulong(t) * p.hist * C;
    for (uint lag = 1; lag <= p.hist; ++lag) {
        dst[ulong(lag - 1) * C + ch] = lag <= n ? src[ulong(n - lag) * p.src_stride + p.src_off + ch]
                                                : state[ulong(lag - n - 1) * C + ch];
    }
}

// The same for PLE's rolling conv buffer: snap[t * hist * C ..] holds the
// history after t + 1 frames, [old state | normed[0..t]] (C = n_embd *
// n_streams). Must run BEFORE kernel_ple_state_update.
kernel void kernel_ple_conv_state_snap(device const float* normed [[buffer(0)]],
                                       device const float* state [[buffer(1)]],
                                       device float* snap [[buffer(2)]],
                                       constant PleParams& p [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    const uint C = p.n_embd * p.n_streams;
    if (p.n_tok < 2 || gid >= C * (p.n_tok - 1)) return;
    const uint t = gid / C, ch = gid % C;
    const uint n = t + 1;
    device float* dst = snap + ulong(t) * p.hist * C;
    for (uint lag = 1; lag <= p.hist; ++lag) {
        dst[ulong(lag - 1) * C + ch] = lag <= n ? normed[ulong(n - lag) * C + ch] : state[ulong(lag - n - 1) * C + ch];
    }
}

// MTP input concatenation per Hyper-Connection stream:
// out[(t * hc + s) * 2n + d] = e[t * n + d] (d < n), h[(t * hc + s) * n + d - n] (n <= d < 2n),
// i.e. cat([enorm(e), hnorm(h_s)], dim=-1) for every stream s. Plain copies.
kernel void kernel_mtp_eh_concat(device const float* e [[buffer(0)]],
                                 device const float* hs [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant HcParams& p [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint n = p.n_embd, two = 2 * n;
    if (gid >= p.n_tok * p.hc * two) return;
    const uint row = gid / two, d = gid % two;
    const uint t = row / p.hc;
    out[gid] = d < n ? e[ulong(t) * n + d] : hs[ulong(row) * n + (d - n)];
}
)MSL";

}  // namespace

const std::string& metal_shader_source() {
    static const std::string src =
        std::string(kSrcPrelude) + kSrcMatmul + kSrcNorm + kSrcMoePle + kSrcForward + kSrcKv + kSrcOpt + kSrcSpec;
    return src;
}

const std::vector<std::string>& metal_opt_kernel_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const char* sfx : {"f32", "f16", "bf16"}) v.push_back(std::string("mul_mv_k256_") + sfx);
        for (const char* sfx : {"f32", "f16", "bf16"}) v.push_back(std::string("mul_mm_k256_") + sfx);
        for (const char* sfx : {"f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"}) {
            v.push_back(std::string("mul_mv_s8_") + sfx);
        }
        for (const char* sfx : {"f32", "f16", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs"}) {
            v.push_back(std::string("mul_mm_sg_") + sfx);
        }
        return v;
    }();
    return names;
}

bool metal_mm_sg_supported(GGMLType type) {
    switch (type) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::Q8_0:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS: return true;
        default: return false;
    }
}

MetalMatKernel metal_mat_kernel(GGMLType type, uint32_t in_dim, bool single_token) {
    const bool flt = type == GGMLType::F32 || type == GGMLType::F16 || type == GGMLType::BF16;
    if (flt && in_dim == kMetalK256Dim) return single_token ? MetalMatKernel::MvK256 : MetalMatKernel::MmK256;
    if (single_token) return in_dim >= kMetalS8MinK ? MetalMatKernel::MvS8 : MetalMatKernel::Mv;
    if (metal_mm_sg_supported(type) && in_dim >= kMetalSgMinK && in_dim % kMetalSgBk == 0) return MetalMatKernel::MmSg;
    return MetalMatKernel::Mm;
}

const char* metal_type_suffix(GGMLType type) {
    switch (type) {
        case GGMLType::F32: return "f32";
        case GGMLType::F16: return "f16";
        case GGMLType::BF16: return "bf16";
        case GGMLType::Q4_0: return "q4_0";
        case GGMLType::Q5_0: return "q5_0";
        case GGMLType::Q8_0: return "q8_0";
        case GGMLType::Q4_K: return "q4_k";
        case GGMLType::Q5_K: return "q5_k";
        case GGMLType::Q6_K: return "q6_k";
        case GGMLType::IQ4_NL: return "iq4_nl";
        case GGMLType::IQ4_XS: return "iq4_xs";
        default: return nullptr;
    }
}

const std::vector<std::string>& metal_s14a_kernel_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const char* sfx : {"f32", "f16", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs"})
            v.push_back(std::string("mul_mm_id_sg_") + sfx);
        return v;
    }();
    return names;
}

const std::vector<std::string>& metal_s13a_kernel_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v{"kernel_moe_group_pairs", "pair_mv_q4_k", "pair_mv_q6_k"};
        for (const char* sfx : {"f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"})
            v.push_back(std::string("mul_mm_id_grp_") + sfx);
        return v;
    }();
    return names;
}

const std::vector<std::string>& metal_kernel_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const char* sfx : {"f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"}) {
            v.push_back(std::string("mul_mm_") + sfx);
            v.push_back(std::string("mul_mm_id_") + sfx);
            v.push_back(std::string("dequant_") + sfx);
        }
        for (const char* k : {"kernel_rms_norm", "kernel_hc_grouped_rms_norm", "kernel_hc_pre_mix", "kernel_hc_post_combine",
                              "kernel_silu", "kernel_scale", "kernel_vec_add", "kernel_swiglu_mul", "kernel_moe_router_topk",
                              "kernel_moe_combine_shared", "kernel_ple_gate", "kernel_ple_value_scale", "kernel_ple_conv",
                              "kernel_ple_state_update"}) {
            v.emplace_back(k);
        }
        return v;
    }();
    return names;
}

const std::vector<std::string>& metal_perf_kernel_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const char* sfx : {"f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"}) {
            v.push_back(std::string("mul_mv_") + sfx);
        }
        for (const char* sfx : {"f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"}) {
            v.push_back(std::string("mul_mv_id_") + sfx);
        }
        return v;
    }();
    return names;
}

const std::vector<std::string>& metal_forward_kernel_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const char* sfx : {"f32", "f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"}) {
            v.push_back(std::string("get_rows_") + sfx);
        }
        for (const char* k : {"kernel_slice_cols", "kernel_sigmoid_mul", "kernel_swiglu_split", "kernel_moe_combine_routed",
                              "kernel_gdn_gates", "kernel_ssm_conv_silu", "kernel_ssm_conv_state_update",
                              "kernel_l2_norm_rows", "kernel_gdn_recurrence", "kernel_head_norm_rope",
                              "kernel_index_score", "kernel_index_select", "kernel_qsa_attn"}) {
            v.emplace_back(k);
        }
        return v;
    }();
    return names;
}

const std::vector<std::string>& metal_s12b_kernel_names() {
    static const std::vector<std::string> names = {
        "kernel_hc_post_proj", "kernel_rms_norm_sigmoid_mul", "kernel_gdn_recurrence_dk128",
        "kernel_gdn_recurrence_snap_dk128", "kernel_index_select_compact", "kernel_qsa_attn_sparse",
        "kernel_qsa_attn_f16_sparse", "kernel_qsa_attn_nvfp4_sparse", "kernel_kv_pack_pair_f16",
        "kernel_kv_pack_pair_nvfp4"};
    return names;
}

const std::vector<std::string>& metal_spec_kernel_names() {
    static const std::vector<std::string> names = {"kernel_gdn_recurrence_snap", "kernel_ssm_conv_state_snap",
                                                   "kernel_ple_conv_state_snap", "kernel_mtp_eh_concat"};
    return names;
}

const std::vector<std::string>& metal_kv_kernel_names() {
    static const std::vector<std::string> names = {"kernel_kv_pack_f16", "kernel_kv_pack_nvfp4", "kernel_index_score_f16",
                                                   "kernel_qsa_attn_f16", "kernel_qsa_attn_nvfp4"};
    return names;
}

}  // namespace q4m
