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
#define MM_NSG 2       // rows (SIMD-groups) per matmul threadgroup
#define MM_TT 8        // tokens per matmul threadgroup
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
    uint pad;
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
// FP32 dot of a dequantized chunk with x[base ..]; only the first nv entries
// are valid (nv == 16 for quantized formats).
inline float chunk_dot(thread const float* w, device const float* xp, uint nv) {
    float s = 0.0f;
    if (nv == CHUNK) {
        for (uint j = 0; j < CHUNK; ++j) s += w[j] * xp[j];
    } else {
        for (uint j = 0; j < nv; ++j) s += w[j] * xp[j];
    }
    return s;
}

// y[t * out_dim + row] = sum_i W[row, i] * x[t * in_dim + i]
// Grid: (ceil(out_dim / MM_NSG), ceil(n_tok / MM_TT)) threadgroups of
// MM_NSG * 32 threads. One SIMD-group per row; each lane walks chunks
// lane, lane + 32, ...; each dequantized chunk is reused for the whole token
// tile. FP32 accumulators reduced with simd_sum.
template <int FMT>
kernel void kernel_mul_mm(device const uchar* W [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant MulMatParams& p [[buffer(3)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          ushort sgid [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x * MM_NSG + sgid;
    if (row >= p.out_dim) return;
    const uint t0 = tgid.y * MM_TT;
    if (t0 >= p.n_tok) return;
    const uint nt = min(uint(MM_TT), p.n_tok - t0);
    device const uchar* wr = W + ulong(row) * p.row_bytes;
    float acc[MM_TT];
    for (uint t = 0; t < MM_TT; ++t) acc[t] = 0.0f;
    for (uint c = lane; c < p.n_chunks; c += SIMD_W) {
        float w[CHUNK];
        deq16<FMT>(wr, c, p.in_dim, w);
        const uint base = c * CHUNK;
        const uint nv = min(uint(CHUNK), p.in_dim - base);
        for (uint t = 0; t < MM_TT; ++t) {
            if (t < nt) acc[t] += chunk_dot(w, x + ulong(t0 + t) * p.in_dim + base, nv);
        }
    }
    for (uint t = 0; t < MM_TT; ++t) {
        if (t < nt) {
            const float r = simd_sum(acc[t]);
            if (lane == 0) y[ulong(t0 + t) * p.out_dim + row] = r;
        }
    }
}

// Indexed expert matmul over a 3D weight [in_dim, out_dim, n_expert].
// pair = t * k + j (grid y), e = ids[pair];
// y[pair * out_dim + row] = sum_i W[e][row, i] * x_pair[i], where x_pair is
// x[t * in_dim ..] (broadcast_x) or x[pair * in_dim ..] (per-expert input).
// An out-of-range expert id never reads weights: the output is NaN (fail loud).
template <int FMT>
kernel void kernel_mul_mm_id(device const uchar* W [[buffer(0)]],
                             device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             device const uint* ids [[buffer(3)]],
                             constant MulMatParams& p [[buffer(4)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             ushort sgid [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x * MM_NSG + sgid;
    if (row >= p.out_dim) return;
    const uint pair = tgid.y;
    if (pair >= p.n_tok * p.k) return;
    device float* yp = y + ulong(pair) * p.out_dim + row;
    const uint e = ids[pair];
    if (e >= p.n_expert) {
        if (lane == 0) *yp = NAN;
        return;
    }
    device const uchar* wr = W + ulong(e) * p.expert_bytes + ulong(row) * p.row_bytes;
    const uint xi = p.broadcast_x != 0u ? pair / p.k : pair;
    device const float* xp = x + ulong(xi) * p.in_dim;
    float acc = 0.0f;
    for (uint c = lane; c < p.n_chunks; c += SIMD_W) {
        float w[CHUNK];
        deq16<FMT>(wr, c, p.in_dim, w);
        const uint base = c * CHUNK;
        acc += chunk_dot(w, xp + base, min(uint(CHUNK), p.in_dim - base));
    }
    const float r = simd_sum(acc);
    if (lane == 0) *yp = r;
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

typedef decltype(kernel_mul_mm<FMT_F32>) mul_mm_t;
typedef decltype(kernel_mul_mm_id<FMT_F32>) mul_mm_id_t;
typedef decltype(kernel_dequant<FMT_F32>) dequant_t;

#define Q4M_INSTANTIATE(SFX, FMT)                                                       \
    template [[host_name("mul_mm_" #SFX)]] kernel mul_mm_t kernel_mul_mm<FMT>;          \
    template [[host_name("mul_mm_id_" #SFX)]] kernel mul_mm_id_t kernel_mul_mm_id<FMT>; \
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
                         threadgroup float* scratch, uint row, ushort tid, ushort ntg, ushort sgid, ushort lane) {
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
        yr[i] = xr[i] * inv * w[wi];
    }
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
// `taken` marks expert L + 32 i). Max-shifted softmax over n_expert, k rounds
// of argmax with ties broken by the lower expert index, weights renormalized
// by their top-k sum. A NaN logit poisons the token: ids = 0xFFFFFFFF (which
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
    float mx = -INFINITY;
    bool bad = false;
    for (uint e = lane; e < p.n_expert; e += SIMD_W) {
        const float v = l[e];
        bad = bad || isnan(v);
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (simd_any(bad)) {
        if (lane == 0) {
            for (uint r = 0; r < p.k; ++r) {
                id_out[r] = 0xFFFFFFFFu;
                w_out[r] = NAN;
            }
        }
        return;
    }
    float sum = 0.0f;
    for (uint e = lane; e < p.n_expert; e += SIMD_W) sum += precise::exp(l[e] - mx);
    sum = simd_sum(sum);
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
        const float prob = precise::exp(bv - mx) / sum;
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
kernel void kernel_gdn_recurrence(device const float* qkv [[buffer(0)]],
                                  device const float* beta [[buffer(1)]],
                                  device const float* g [[buffer(2)]],
                                  device float* state [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant GdnParams& p [[buffer(5)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  ushort sgid [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tgid * GDN_ROWS + sgid;
    if (row >= p.n_v_heads * p.dv) return;  // uniform per SIMD-group
    const uint h = row / p.dv, j = row % p.dv;
    const uint hq = h % p.n_k_heads, hk = h % p.n_k_heads;
    const uint per = (p.dk + SIMD_W - 1) / SIMD_W;
    device float* M = state + ulong(row) * p.dk;
    float mr[GDN_PER];
    for (uint m = 0; m < GDN_PER; ++m) {
        const uint i = lane + SIMD_W * m;
        mr[m] = (m < per && i < p.dk) ? M[i] : 0.0f;
    }
    const uint HV = p.n_v_heads * p.dv;
    for (uint t = 0; t < p.n_tok; ++t) {
        device const float* base = qkv + ulong(t) * p.qkv_stride;
        device const float* qp = base + p.q_off + ulong(hq) * p.dk;
        device const float* kp = base + p.k_off + ulong(hk) * p.dk;
        const float vv = base[p.v_off + ulong(h) * p.dv + j];
        const float decay = precise::exp(g[ulong(t) * p.n_v_heads + h]);
        const float b = beta[ulong(t) * p.n_v_heads + h];
        float kr[GDN_PER], qr[GDN_PER];
        float dkp = 0.0f;
        for (uint m = 0; m < GDN_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            const bool ok = m < per && i < p.dk;
            kr[m] = ok ? kp[i] : 0.0f;
            qr[m] = ok ? qp[i] : 0.0f;
            mr[m] = mr[m] * decay;
            dkp += mr[m] * kr[m];
        }
        const float dot_k = simd_sum(dkp);
        const float delta = (vv - dot_k) * b;
        float dqp = 0.0f;
        for (uint m = 0; m < GDN_PER; ++m) {
            mr[m] = mr[m] + delta * kr[m];
            dqp += mr[m] * qr[m];
        }
        const float dot_q = simd_sum(dqp);
        if (lane == 0) out[ulong(t) * HV + ulong(h) * p.dv + j] = dot_q * p.scale;
    }
    for (uint m = 0; m < GDN_PER; ++m) {
        const uint i = lane + SIMD_W * m;
        if (m < per && i < p.dk) M[i] = mr[m];
    }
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

// QSA causal GQA attention over the selected cells (kv head = h / (n_head / n_kv)),
// scale = 1/sqrt(head_dim), online softmax in FP32, output multiplied by
// sigmoid(gate). Query t (position pos0 + t) visits cells c <= pos; with the
// indexer active, a cell in a complete block (c < n_pool * ratio) is kept
// only when its block is selected; the incomplete tail is always kept.
// One SIMD-group per (head, t).
kernel void kernel_qsa_attn(device const float* q [[buffer(0)]],
                            device const float* kc [[buffer(1)]],
                            device const float* vc [[buffer(2)]],
                            device const uint* mask [[buffer(3)]],
                            device const float* gsrc [[buffer(4)]],
                            device float* out [[buffer(5)]],
                            constant AttnParams& p [[buffer(6)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y;
    if (h >= p.n_head || t >= p.n_tok) return;
    const uint kvh = h / (p.n_head / p.n_kv);
    const uint pos = p.pos0 + t;
    const uint n_pool = p.use_mask != 0u ? (pos + 1) / p.ratio : 0u;
    const uint tail0 = n_pool * p.ratio;
    const uint per = (p.hd + SIMD_W - 1) / SIMD_W;
    device const float* qr = q + (ulong(t) * p.n_head + h) * p.hd;
    float qv[ATT_PER], acc[ATT_PER];
    for (uint m = 0; m < ATT_PER; ++m) {
        const uint i = lane + SIMD_W * m;
        qv[m] = (m < per && i < p.hd) ? qr[i] : 0.0f;
        acc[m] = 0.0f;
    }
    float mx = -INFINITY, l = 0.0f;
    for (uint c = 0; c <= pos; ++c) {
        if (c < tail0 && mask[ulong(t) * p.nb + c / p.ratio] == 0u) continue;
        device const float* kr = kc + (ulong(c) * p.n_kv + kvh) * p.hd;
        float d = 0.0f;
        for (uint m = 0; m < ATT_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            if (m < per && i < p.hd) d += qv[m] * kr[i];
        }
        const float sc = simd_sum(d) * p.scale;
        const float nm = max(mx, sc);
        const float corr = precise::exp(mx - nm);
        const float pe = precise::exp(sc - nm);
        l = l * corr + pe;
        device const float* vr = vc + (ulong(c) * p.n_kv + kvh) * p.hd;
        for (uint m = 0; m < ATT_PER; ++m) {
            const uint i = lane + SIMD_W * m;
            if (m < per && i < p.hd) acc[m] = acc[m] * corr + pe * vr[i];
        }
        mx = nm;
    }
    for (uint m = 0; m < ATT_PER; ++m) {
        const uint i = lane + SIMD_W * m;
        if (m < per && i < p.hd) {
            const float gv = gsrc[ulong(t) * p.gate_stride + ulong(h) * p.gate_head_stride + p.gate_off + i];
            out[(ulong(t) * p.n_head + h) * p.hd + i] = (acc[m] / l) * sigmoid_f(gv);
        }
    }
}
)MSL";

}  // namespace

const std::string& metal_shader_source() {
    static const std::string src = std::string(kSrcPrelude) + kSrcMatmul + kSrcNorm + kSrcMoePle + kSrcForward;
    return src;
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

}  // namespace q4m
