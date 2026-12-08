// Exact GGML row dequantizers. Block layouts (all little-endian, packed):
//   Q4_0  : f16 d; u8 qs[16]                                   (32 elems, 18 B)
//   Q5_0  : f16 d; u8 qh[4]; u8 qs[16]                         (32 elems, 22 B)
//   Q8_0  : f16 d; i8 qs[32]                                   (32 elems, 34 B)
//   IQ4_NL: f16 d; u8 qs[16]                                   (32 elems, 18 B)
//   Q4_K  : f16 d; f16 dmin; u8 scales[12]; u8 qs[128]         (256 elems, 144 B)
//   Q5_K  : f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] (256, 176 B)
//   Q6_K  : u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d        (256 elems, 210 B)
//   IQ4_XS: f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]    (256 elems, 136 B)
#include "dequant.hpp"

#include <cstring>

// Reference arithmetic: one IEEE rounding per operation, never fused, so the
// result does not depend on -ffp-contract / optimization level.
#pragma STDC FP_CONTRACT OFF

namespace q4m {

namespace {

constexpr int kQK = 32;
constexpr int kQKK = 256;

inline uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
inline float h2f(const uint8_t* p) { return f16_to_f32(rd16(p)); }

// GGML get_scale_min_k4: unpacks the 6-bit (scale, min) pair j in 0..7 from
// the 12-byte K-quant scale block.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

void deq_f32(const uint8_t* x, float* y, int64_t n) { std::memcpy(y, x, static_cast<size_t>(n) * sizeof(float)); }

void deq_f16(const uint8_t* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = f16_to_f32(rd16(x + 2 * i));
}

void deq_bf16(const uint8_t* x, float* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = bf16_to_f32(rd16(x + 2 * i));
}

void deq_q4_0(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQK; ++b, x += 18, y += kQK) {
        const float d = h2f(x);
        const uint8_t* qs = x + 2;
        for (int j = 0; j < kQK / 2; ++j) {
            const int x0 = (qs[j] & 0x0F) - 8;
            const int x1 = (qs[j] >> 4) - 8;
            y[j] = static_cast<float>(x0) * d;
            y[j + kQK / 2] = static_cast<float>(x1) * d;
        }
    }
}

void deq_q5_0(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQK; ++b, x += 22, y += kQK) {
        const float d = h2f(x);
        const uint32_t qh = rd32(x + 2);
        const uint8_t* qs = x + 6;
        for (int j = 0; j < kQK / 2; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
            const uint8_t xh_1 = static_cast<uint8_t>(((qh >> (j + 12))) & 0x10);
            const int32_t x0 = ((qs[j] & 0x0F) | xh_0) - 16;
            const int32_t x1 = ((qs[j] >> 4) | xh_1) - 16;
            y[j] = static_cast<float>(x0) * d;
            y[j + kQK / 2] = static_cast<float>(x1) * d;
        }
    }
}

void deq_q8_0(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQK; ++b, x += 34, y += kQK) {
        const float d = h2f(x);
        const auto* qs = reinterpret_cast<const int8_t*>(x + 2);
        for (int j = 0; j < kQK; ++j) y[j] = static_cast<float>(qs[j]) * d;
    }
}

void deq_iq4_nl(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQK; ++b, x += 18, y += kQK) {
        const float d = h2f(x);
        const uint8_t* qs = x + 2;
        for (int j = 0; j < kQK / 2; ++j) {
            y[j] = d * static_cast<float>(kValuesIQ4NL[qs[j] & 0xf]);
            y[j + kQK / 2] = d * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
        }
    }
}

void deq_q4_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQKK; ++b, x += 144) {
        const float d = h2f(x);
        const float min = h2f(x + 2);
        const uint8_t* scales = x + 4;
        const uint8_t* q = x + 16;
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < kQKK; j += 64) {
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void deq_q5_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQKK; ++b, x += 176) {
        const float d = h2f(x);
        const float min = h2f(x + 2);
        const uint8_t* scales = x + 4;
        const uint8_t* qh = x + 16;
        const uint8_t* ql = x + 48;
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < kQKK; j += 64) {
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
}

void deq_q6_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQKK; ++b, x += 210) {
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(x + 192);
        const float d = h2f(x + 208);
        for (int nn = 0; nn < kQKK; nn += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void deq_iq4_xs(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / kQKK; ++b, x += 136) {
        const float d = h2f(x);
        const uint16_t scales_h = rd16(x + 2);
        const uint8_t* scales_l = x + 4;
        const uint8_t* qs = x + 8;
        for (int ib = 0; ib < kQKK / 32; ++ib) {
            const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * static_cast<float>(kValuesIQ4NL[qs[j] & 0xf]);
                y[j + 16] = dl * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
            }
            y += 32;
            qs += 16;
        }
    }
}

}  // namespace

const int8_t kValuesIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // signed zero
        } else {
            // Subnormal: normalize. value = mant * 2^-24.
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);  // inf / NaN (payload preserved)
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool dequant_supported(GGMLType type) {
    switch (type) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::Q4_0:
        case GGMLType::Q5_0:
        case GGMLType::Q8_0:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_NL:
        case GGMLType::IQ4_XS: return true;
        default: return false;
    }
}

bool dequant_row(GGMLType type, const uint8_t* src, float* dst, int64_t n_elems, std::string* err) {
    const GGMLTypeTraits* tr = ggml_type_traits(static_cast<uint32_t>(type));
    if (!tr || !dequant_supported(type)) {
        if (err) *err = std::string("dequant_row: unsupported type ") + (tr ? tr->name : "UNKNOWN");
        return false;
    }
    if (n_elems <= 0 || n_elems % tr->block_size != 0) {
        if (err) *err = std::string("dequant_row: n_elems ") + std::to_string(n_elems) + " is not a positive multiple of " +
                        tr->name + " block size " + std::to_string(tr->block_size);
        return false;
    }
    if (!src || !dst) {
        if (err) *err = "dequant_row: null buffer";
        return false;
    }
    switch (type) {
        case GGMLType::F32: deq_f32(src, dst, n_elems); break;
        case GGMLType::F16: deq_f16(src, dst, n_elems); break;
        case GGMLType::BF16: deq_bf16(src, dst, n_elems); break;
        case GGMLType::Q4_0: deq_q4_0(src, dst, n_elems); break;
        case GGMLType::Q5_0: deq_q5_0(src, dst, n_elems); break;
        case GGMLType::Q8_0: deq_q8_0(src, dst, n_elems); break;
        case GGMLType::Q4_K: deq_q4_k(src, dst, n_elems); break;
        case GGMLType::Q5_K: deq_q5_k(src, dst, n_elems); break;
        case GGMLType::Q6_K: deq_q6_k(src, dst, n_elems); break;
        case GGMLType::IQ4_NL: deq_iq4_nl(src, dst, n_elems); break;
        case GGMLType::IQ4_XS: deq_iq4_xs(src, dst, n_elems); break;
        default: return false;
    }
    return true;
}

}  // namespace q4m
