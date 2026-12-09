// Slice 8 suite (specs/SLICE-8-KV-NVFP4-RING.md §4): native F16 / NVFP4 QSA
// KV cache + the O(1) 4-slot indexer tail ring.
//  1. kernel inventory (pinned Slice 2 / 3 / 5 lists unchanged, 5 new kernels);
//  2. the indexer tail ring: O(1) allocation independent of max_ctx and
//     chunked prefill (1 / 3 / 5 / 7 splits across block boundaries) ==
//     token-by-token == FP64 reference (selection masks bit for bit);
//  3. kernel_kv_pack_{f16,nvfp4} bit-exact against an independent CPU IEEE
//     FP16 / FP4 E2M1 packer, and kernel_qsa_attn_{f16,nvfp4} against an
//     independent CPU quantized-KV FP64 reference (< 1e-4) over head_dim
//     64 / 80 / 128 / 256 / 320 / 512, edge positions, random sparse and
//     empty-SG masks, zero groups, subnormal scales, NaN propagation, plus
//     launch invariance and fail-closed validation;
//  4. long-context (> 2048 tokens) actively sparse Block-4 top-2048 parity at
//     real QSA dims for pos 2100..4100;
//  5. the full 4-layer engine: F16 / NVFP4 snapshots bit-exact, cross-type
//     snapshots fail closed, snapshot_bytes exact;
//  6. measured GPU RAM of 10 real-dim QSA caches at 32K / 128K;
//  7. the --kv-cache CLI flag and the /health "kv_cache" field.
//
// The synthetic 4-layer qwen4exp GGUF writer and the QSA fixtures are reused
// from tests/test_slice3.mm (included with its main() renamed, exactly like
// tests/test_slice5.mm and tests/test_slice7.mm). Self-contained: no
// network, no real weights.
// Usage: test_slice8 <path-to-qwen4-metal-binary>
#define main test_slice3_main
#include "test_slice3.mm"
#undef main

#include <netinet/in.h>
#include <sys/socket.h>

#include <array>
#include <atomic>
#include <mutex>
#include <thread>

#include "json.hpp"
#include "server.hpp"

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

namespace {

// ---------------------------------------------------------------------------
// Parallel loop for the FP64 references.
// ---------------------------------------------------------------------------
void parallel_for(uint32_t n, const std::function<void(uint32_t)>& fn) {
    const uint32_t hw = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    std::atomic<uint32_t> next{0};
    std::vector<std::thread> pool;
    for (uint32_t w = 0; w < hw; ++w) {
        pool.emplace_back([&] {
            for (uint32_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i);
        });
    }
    for (auto& t : pool) t.join();
}

// ---------------------------------------------------------------------------
// Independent IEEE FP16 + FP4 E2M1 (NVFP4) reference.
// ---------------------------------------------------------------------------
// float -> IEEE binary16 bits, round to nearest even, gradual underflow,
// overflow to inf, NaN -> canonical quiet NaN 0x7E00 (sign kept).
uint16_t f2h(float f) {
    const double x = f;
    const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    if (std::isnan(x)) return static_cast<uint16_t>(sign | 0x7E00);
    const double ax = std::fabs(x);
    if (std::isinf(ax)) return static_cast<uint16_t>(sign | 0x7C00);
    if (ax < std::ldexp(1.0, -14)) {  // subnormal range: units of 2^-24 (exact scaling)
        const double n = std::nearbyint(ax * std::ldexp(1.0, 24));  // ties to even; 1024 == smallest normal
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(n));
    }
    int e2 = 0;
    std::frexp(ax, &e2);  // ax = m * 2^e2, m in [0.5, 1)
    int e = e2 - 1;       // ax in [2^e, 2^(e + 1))
    double n = std::nearbyint(std::ldexp(ax, 10 - e));  // in [1024, 2048]
    if (n == 2048.0) {
        n = 1024.0;
        ++e;
    }
    if (e > 15) return static_cast<uint16_t>(sign | 0x7C00);
    return static_cast<uint16_t>(sign | ((e + 15) << 10) | (static_cast<uint32_t>(n) - 1024u));
}

double h2d(uint16_t h) {
    const double s = (h & 0x8000) ? -1.0 : 1.0;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) return s * std::ldexp(static_cast<double>(m), -24);
    if (e == 31) return m ? std::numeric_limits<double>::quiet_NaN() : s * INFINITY;
    return s * std::ldexp(static_cast<double>(1024 + m), static_cast<int>(e) - 25);
}

const double kE2M1[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

uint32_t ref_head_bytes(KvCacheType t, uint32_t hd) {
    switch (t) {
        case KvCacheType::F32: return hd * 4;
        case KvCacheType::F16: return hd * 2;
        case KvCacheType::NVFP4: {
            const uint32_t g = hd / 16;
            return g * 8 + (g * 2 + 3) / 4 * 4;
        }
    }
    return 0;
}

// One 16-element group: 8 nibble bytes + FP16 scale bits.
void ref_nvfp4_group(const float* x, uint8_t* nib, uint16_t* scale_bits) {
    bool finite = true;
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
        finite = finite && std::isfinite(x[j]);
        if (std::isfinite(x[j])) amax = std::max(amax, std::fabs(x[j]));
    }
    std::memset(nib, 0, 8);
    if (!finite) {
        *scale_bits = 0x7E00;
        return;
    }
    if (amax == 0.0f) {
        *scale_bits = 0;
        return;
    }
    const float q = amax / 6.0f;  // IEEE FP32 division
    uint16_t sb = f2h(q);
    if ((sb & 0x7FFF) == 0) sb = 1;            // underflow -> smallest subnormal
    if ((sb & 0x7FFF) == 0x7C00) sb = 0x7BFF;  // overflow -> largest finite
    *scale_bits = sb;
    const float sc = static_cast<float>(h2d(sb));
    for (int j = 0; j < 16; ++j) {
        const float a = std::fabs(x[j]) / sc;  // IEEE FP32 division
        const uint8_t m = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5
                        : a < 5.0f ? 6 : 7;
        const uint8_t code = static_cast<uint8_t>((std::signbit(x[j]) ? 8 : 0) | m);
        nib[j / 2] = static_cast<uint8_t>(nib[j / 2] | (code << ((j & 1) * 4)));
    }
}

// Packs `rows` FP32 rows [rows][n_kv * hd] into the cache byte layout.
std::vector<uint8_t> ref_pack(KvCacheType t, const float* src, uint32_t rows, uint32_t n_kv, uint32_t hd) {
    const uint32_t hb = ref_head_bytes(t, hd);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * n_kv * hb, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < n_kv; ++h) {
            const float* s = src + (static_cast<size_t>(r) * n_kv + h) * hd;
            uint8_t* d = out.data() + (static_cast<size_t>(r) * n_kv + h) * hb;
            if (t == KvCacheType::F32) {
                std::memcpy(d, s, hd * 4);
            } else if (t == KvCacheType::F16) {
                for (uint32_t i = 0; i < hd; ++i) {
                    const uint16_t b = f2h(s[i]);
                    std::memcpy(d + 2 * i, &b, 2);
                }
            } else {
                const uint32_t ng = hd / 16;
                for (uint32_t g = 0; g < ng; ++g) {
                    uint16_t sb = 0;
                    ref_nvfp4_group(s + 16 * g, d + 8 * g, &sb);
                    std::memcpy(d + ng * 8 + 2 * g, &sb, 2);
                }
            }
        }
    }
    return out;
}

// Cache bytes -> FP64 values [rows][n_kv * hd].
std::vector<double> ref_dequant(KvCacheType t, const uint8_t* bytes, uint32_t rows, uint32_t n_kv, uint32_t hd) {
    const uint32_t hb = ref_head_bytes(t, hd);
    std::vector<double> out(static_cast<size_t>(rows) * n_kv * hd);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < n_kv; ++h) {
            const uint8_t* s = bytes + (static_cast<size_t>(r) * n_kv + h) * hb;
            double* d = out.data() + (static_cast<size_t>(r) * n_kv + h) * hd;
            for (uint32_t i = 0; i < hd; ++i) {
                if (t == KvCacheType::F32) {
                    float f;
                    std::memcpy(&f, s + 4 * i, 4);
                    d[i] = f;
                } else if (t == KvCacheType::F16) {
                    uint16_t b;
                    std::memcpy(&b, s + 2 * i, 2);
                    d[i] = h2d(b);
                } else {
                    const uint32_t code = (s[i / 2] >> ((i & 1) * 4)) & 0xF;
                    uint16_t sb;
                    std::memcpy(&sb, s + (hd / 16) * 8 + 2 * (i / 16), 2);
                    d[i] = kE2M1[code] * h2d(sb);
                }
            }
        }
    }
    return out;
}

// Number of differing elements between two packed caches. F16 compares NaN
// by NaN-ness (the GPU NaN payload is not specified for F16); F32 / NVFP4
// compare raw bytes (NVFP4 NaN scales are canonical).
size_t pack_mismatches(KvCacheType t, const uint8_t* gpu, const uint8_t* ref, size_t bytes) {
    size_t bad = 0;
    if (t == KvCacheType::F16) {
        for (size_t i = 0; i + 1 < bytes; i += 2) {
            uint16_t a, b;
            std::memcpy(&a, gpu + i, 2);
            std::memcpy(&b, ref + i, 2);
            const bool na = (a & 0x7C00) == 0x7C00 && (a & 0x3FF), nb = (b & 0x7C00) == 0x7C00 && (b & 0x3FF);
            if (na || nb ? !(na && nb && (a & 0x8000) == (b & 0x8000)) : a != b) ++bad;
        }
        return bad;
    }
    for (size_t i = 0; i < bytes; ++i) bad += gpu[i] != ref[i];
    return bad;
}

// ---------------------------------------------------------------------------
// FP64 attention reference (one query, all heads). Kd / Vd: [cells][n_kv*hd].
// Visits c <= pos; with a mask row, a cell in a complete block is visited
// only when its block is selected. NaN scores poison the whole head (as an
// IEEE softmax does); NaN values poison only their dims.
// ---------------------------------------------------------------------------
struct AttnShape {
    uint32_t n_head = 0, n_kv = 0, hd = 0, ratio = 1;
};

void ref_attend(const AttnShape& s, const double* Kd, const double* Vd, uint32_t pos, const double* q,
                const double* gate, const uint8_t* keep_block /* nullable: per complete block */, double* att) {
    const uint32_t grp = s.n_head / s.n_kv, KV = s.n_kv * s.hd;
    const uint32_t n_pool = keep_block ? (pos + 1) / s.ratio : 0, tail0 = n_pool * s.ratio;
    const double scale = 1.0 / std::sqrt(static_cast<double>(s.hd));
    std::vector<double> acc(s.hd);
    for (uint32_t h = 0; h < s.n_head; ++h) {
        const uint32_t kvh = h / grp;
        const double* qh = q + static_cast<size_t>(h) * s.hd;
        double m = -INFINITY, l = 0.0;
        bool nan_score = false;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (uint32_t c = 0; c <= pos; ++c) {
            if (c < tail0 && !keep_block[c / s.ratio]) continue;
            const double* k = Kd + static_cast<size_t>(c) * KV + static_cast<size_t>(kvh) * s.hd;
            const double* v = Vd + static_cast<size_t>(c) * KV + static_cast<size_t>(kvh) * s.hd;
            double dot = 0.0;
            for (uint32_t i = 0; i < s.hd; ++i) dot += qh[i] * k[i];
            const double sc = dot * scale;
            if (std::isnan(sc)) {
                nan_score = true;
                break;
            }
            if (sc > m) {
                const double corr = std::exp(m - sc);
                l *= corr;
                for (uint32_t i = 0; i < s.hd; ++i) acc[i] *= corr;
                m = sc;
            }
            const double p = std::exp(sc - m);
            l += p;
            for (uint32_t i = 0; i < s.hd; ++i) acc[i] += p * v[i];
        }
        double* o = att + static_cast<size_t>(h) * s.hd;
        const double* g = gate + static_cast<size_t>(h) * s.hd;
        for (uint32_t i = 0; i < s.hd; ++i) {
            o[i] = nan_score ? std::numeric_limits<double>::quiet_NaN() : acc[i] / l * sigmoid_d(g[i]);
        }
    }
}

struct NanErr {
    double max_err = 0.0;
    size_t nan_mismatch = 0, n_nan = 0;
};
NanErr nan_aware_err(const float* gpu, const double* ref, size_t n) {
    NanErr e;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(ref[i])) {
            ++e.n_nan;
            if (!std::isnan(gpu[i])) ++e.nan_mismatch;
        } else if (!std::isfinite(gpu[i])) {
            ++e.nan_mismatch;
        } else {
            e.max_err = std::max(e.max_err, std::fabs(static_cast<double>(gpu[i]) - ref[i]));
        }
    }
    return e;
}

double cosine(const float* a, const double* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        ab += a[i] * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

std::string e2s(double e) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.3e", e);
    return b;
}

const KvCacheType kAllKv[3] = {KvCacheType::F32, KvCacheType::F16, KvCacheType::NVFP4};

MetalBuffer alloc_bytes(uint64_t n) {
    MetalBuffer b;
    std::string err;
    if (!g_ctx->alloc(std::max<uint64_t>(n, 4), &b, &err)) std::fprintf(stderr, "alloc failed: %s\n", err.c_str());
    return b;
}

}  // namespace

// ===========================================================================
// 1. Kernel inventory
// ===========================================================================
static void test_s8_inventory() {
    CHECK(metal_kernel_names().size() == 47);
    CHECK(metal_forward_kernel_names().size() == 24);
    CHECK(metal_perf_kernel_names().size() == 22);
    const std::vector<std::string> want = {"kernel_kv_pack_f16", "kernel_kv_pack_nvfp4", "kernel_index_score_f16",
                                           "kernel_qsa_attn_f16", "kernel_qsa_attn_nvfp4"};
    CHECK(metal_kv_kernel_names() == want);
    for (const auto& k : metal_kv_kernel_names()) {
        CHECK_MSG(g_ctx->has_kernel(k), k);
        CHECK_MSG(g_ctx->kernel_max_threads(k) >= 256, k + " max threads " + std::to_string(g_ctx->kernel_max_threads(k)));
        for (const auto* list : {&metal_kernel_names(), &metal_forward_kernel_names(), &metal_perf_kernel_names()}) {
            CHECK_MSG(std::find(list->begin(), list->end(), k) == list->end(), k + " leaked into a pinned list");
        }
    }
    // The Slice 3 kernels the F32 path keeps using are still there.
    for (const char* k : {"kernel_qsa_attn", "kernel_index_score", "kernel_slice_cols", "kernel_head_norm_rope"}) {
        CHECK_MSG(g_ctx->has_kernel(k), k);
    }
}

// ===========================================================================
// Host-only: KvCacheType helpers, FP16 / FP4 reference self-checks.
// ===========================================================================
static void test_s8_types_host() {
    CHECK(std::string(kv_cache_type_name(KvCacheType::F32)) == "f32");
    CHECK(std::string(kv_cache_type_name(KvCacheType::F16)) == "f16");
    CHECK(std::string(kv_cache_type_name(KvCacheType::NVFP4)) == "nvfp4");
    CHECK(std::string(kv_cache_type_name(static_cast<KvCacheType>(7))) == "invalid");
    KvCacheType t = KvCacheType::NVFP4;
    CHECK(parse_kv_cache_type("f32", &t) && t == KvCacheType::F32);
    CHECK(parse_kv_cache_type("f16", &t) && t == KvCacheType::F16);
    CHECK(parse_kv_cache_type("nvfp4", &t) && t == KvCacheType::NVFP4);
    for (const char* bad : {"", "F16", "NVFP4", "fp16", "f16 ", " f16", "nvfp", "q8_0", "f32\n", "bf16"}) {
        t = KvCacheType::F16;
        CHECK_MSG(!parse_kv_cache_type(bad, &t) && t == KvCacheType::F16, std::string("accepted '") + bad + "'");
    }
    CHECK(EngineOptions().kv_cache == KvCacheType::F32);
    CHECK(mtl::QsaDims().kv_type == KvCacheType::F32);
    // Byte sizes.
    using mtl::qsa_kv_head_bytes;
    using mtl::qsa_kv_row_bytes;
    CHECK(qsa_kv_head_bytes(KvCacheType::F32, 256) == 1024 && qsa_kv_head_bytes(KvCacheType::F16, 256) == 512);
    CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, 256) == 160);  // 128 nibble + 32 scale bytes
    CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, 16) == 12);    // 8 + 2 (padded to 4)
    CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, 48) == 32);    // 24 + 6 -> 8
    CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, 320) == 200);
    CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, 512) == 320);
    CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, 40) == 0 && qsa_kv_head_bytes(KvCacheType::F16, 0) == 0);
    CHECK(qsa_kv_head_bytes(static_cast<KvCacheType>(3), 256) == 0);
    CHECK(qsa_kv_row_bytes(KvCacheType::NVFP4, 2, 256) == 320 && qsa_kv_row_bytes(KvCacheType::F16, 2, 256) == 1024 &&
          qsa_kv_row_bytes(KvCacheType::F32, 2, 256) == 2048);
    for (uint32_t hd = 16; hd <= 1024; hd += 16) {
        CHECK(qsa_kv_head_bytes(KvCacheType::NVFP4, hd) == ref_head_bytes(KvCacheType::NVFP4, hd));
        CHECK(qsa_kv_row_bytes(KvCacheType::NVFP4, 3, hd) % 4 == 0);
    }
    // QsaDims fail closed on the kv type.
    mtl::QsaDims d;
    d.n_embd = 64;
    d.n_head = 4;
    d.n_kv = 2;
    d.head_dim = 40;
    d.rope_dim = 16;
    d.max_ctx = 16;
    std::string err;
    CHECK(d.valid(&err));
    d.kv_type = KvCacheType::F16;
    CHECK(d.valid(&err));
    d.kv_type = KvCacheType::NVFP4;
    CHECK(!d.valid(&err) && err.find("head_dim % 16") != std::string::npos);
    d.head_dim = 48;
    CHECK(d.valid(&err));
    d.kv_type = static_cast<KvCacheType>(9);
    CHECK(!d.valid(&err) && err.find("kv cache type") != std::string::npos);

    // The independent FP16 converter agrees with the compiler's __fp16 on
    // random values, every half boundary class and the subnormal range.
    Rng r(808);
    size_t bad = 0;
    std::vector<float> probe = {0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, 65519.99f, 65520.0f, 1e9f, -1e9f,
                                std::ldexp(1.0f, -24), std::ldexp(1.0f, -25), std::ldexp(1.5f, -25),
                                std::ldexp(1.0f, -14), std::ldexp(1023.5f, -24), 6.1e-5f, 5.96e-8f, 2.98e-8f};
    for (int i = 0; i < 200000; ++i) {
        uint32_t u = static_cast<uint32_t>(r.next());
        float f;
        std::memcpy(&f, &u, 4);
        if (std::isnan(f)) continue;
        probe.push_back(f);
        probe.push_back(r.uniform(-70000.0f, 70000.0f));
        probe.push_back(std::ldexp(r.uniform(-1.0f, 1.0f), -static_cast<int>(r.u32(30))));
    }
    for (float f : probe) {
        const __fp16 h = static_cast<__fp16>(f);
        uint16_t hb;
        std::memcpy(&hb, &h, 2);
        if (hb != f2h(f)) ++bad;
        if (!std::isnan(h2d(hb)) && h2d(hb) != static_cast<double>(static_cast<float>(h))) ++bad;
    }
    CHECK_MSG(bad == 0, "f2h / h2d disagree with __fp16 on " + std::to_string(bad) + " values");

    // FP4 E2M1 group reference: thresholds, ties, sign, edge cases.
    {
        float g[16] = {0.0f, 0.24f, 0.25f, 0.74f, 0.75f, 1.25f, 1.75f, 2.49f, 2.5f, 3.5f, 4.99f, 5.0f, 6.0f, -6.0f, -0.5f,
                       -0.0f};
        uint8_t nib[8];
        uint16_t sb = 0;
        ref_nvfp4_group(g, nib, &sb);
        CHECK(sb == 0x3C00);  // amax 6 -> scale 1.0
        const uint8_t want[16] = {0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 6, 7, 7, 15, 9, 8};
        bool ok = true;
        for (int j = 0; j < 16; ++j) ok = ok && ((nib[j / 2] >> ((j & 1) * 4)) & 0xF) == want[j];
        CHECK_MSG(ok, "E2M1 threshold / tie / sign codes");
        float z[16] = {};
        z[3] = -0.0f;
        ref_nvfp4_group(z, nib, &sb);
        CHECK(sb == 0 && std::all_of(nib, nib + 8, [](uint8_t b) { return b == 0; }));
        float n[16] = {};
        n[7] = NAN;
        n[2] = 3.0f;
        ref_nvfp4_group(n, nib, &sb);
        CHECK(sb == 0x7E00 && std::all_of(nib, nib + 8, [](uint8_t b) { return b == 0; }));
        float tiny[16] = {};
        tiny[0] = 1e-8f;  // amax / 6 underflows FP16 -> smallest subnormal scale
        ref_nvfp4_group(tiny, nib, &sb);
        CHECK(sb == 1);
        float huge[16] = {};
        huge[0] = 1e6f;  // amax / 6 overflows FP16 -> largest finite scale
        ref_nvfp4_group(huge, nib, &sb);
        CHECK(sb == 0x7BFF && (nib[0] & 0xF) == 7);
    }
}

// ===========================================================================
// 3a. Packing kernels: bit-exact against the CPU reference.
// ===========================================================================
static void test_s8_pack_bits() {
    const uint32_t T = 96, KVH = 2;
    for (uint32_t hd : {16u, 48u, 64u, 256u, 320u}) {
        Rng r(1000 + hd);
        const uint32_t KV = KVH * hd, stride = KV + 24, off = 8;  // strided source with an offset
        std::vector<float> src(static_cast<size_t>(T) * stride);
        for (auto& v : src) v = r.uniform(-3.0f, 3.0f);
        auto at = [&](uint32_t t, uint32_t i) -> float& { return src[static_cast<size_t>(t) * stride + off + i]; };
        // Special groups.
        for (uint32_t i = 0; i < 16; ++i) {
            at(1, i) = 0.0f;                                      // amax == 0
            at(2, i) = (i & 1) ? -0.0f : 0.0f;                    // signed zeros
            at(3, i) = r.uniform(-1e-6f, 1e-6f);                  // subnormal FP16 scale
            at(4, i) = r.uniform(-3e-9f, 3e-9f);                  // scale underflow -> clamp
            at(5, i) = r.uniform(-2e6f, 2e6f);                    // scale overflow -> saturate
            at(6, i) = static_cast<float>(i) * 0.25f + 0.25f;     // exact thresholds (amax 4 -> scale 0.666..)
            at(7, i) = std::ldexp(r.uniform(-1.0f, 1.0f), -20);   // F16 subnormals
            at(10, i) = 6.0f * static_cast<float>(i) / 15.0f;     // amax 6 -> scale 1, ties at thresholds
        }
        at(8, 3) = NAN;
        at(9, 5) = INFINITY;
        at(9, 11) = -INFINITY;
        at(11, 0) = 70000.0f;  // F16 overflow -> inf
        at(11, 1) = -65520.0f;
        at(11, 2) = 65519.0f;
        // Logical rows for the reference (strip stride / offset).
        std::vector<float> rows(static_cast<size_t>(T) * KV);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < KV; ++i) rows[static_cast<size_t>(t) * KV + i] = at(t, i);
        }
        MetalBuffer bsrc = up_f32(src);
        for (KvCacheType kt : kAllKv) {
            if (kt == KvCacheType::NVFP4 && hd % 16 != 0) continue;
            const uint32_t pos0 = 5;
            const uint64_t row_b = mtl::qsa_kv_row_bytes(kt, KVH, hd);
            MetalBuffer dst = alloc_bytes((pos0 + T + 3) * row_b);
            std::memset(dst.data(), 0xA5, static_cast<size_t>(dst.bytes()));  // poison: pad bytes must be written
            std::string err;
            // Two launches (rows 0..40 then 41..T-1) exercise pos0.
            const bool ok = g_ctx->run_batch(
                [&] {
                    return mtl::kv_pack(*g_ctx, kt, MetalBinding(bsrc), stride, off, KVH, hd, 41, MetalBinding(dst),
                                        pos0, &err) &&
                           mtl::kv_pack(*g_ctx, kt, MetalBinding(bsrc).at(41ull * stride * 4), stride, off, KVH, hd,
                                        T - 41, MetalBinding(dst), pos0 + 41, &err);
                },
                &err);
            CHECK_MSG(ok, err);
            const std::vector<uint8_t> want = ref_pack(kt, rows.data(), T, KVH, hd);
            const uint8_t* g = static_cast<const uint8_t*>(dst.data());
            const size_t bad = pack_mismatches(kt, g + pos0 * row_b, want.data(), want.size());
            CHECK_MSG(bad == 0, std::string(kv_cache_type_name(kt)) + " hd " + std::to_string(hd) + ": " +
                                    std::to_string(bad) + " packed elements differ from the CPU reference");
            // Rows outside [pos0, pos0 + T) untouched.
            bool untouched = true;
            for (uint64_t i = 0; i < pos0 * row_b; ++i) untouched = untouched && g[i] == 0xA5;
            for (uint64_t i = (pos0 + T) * row_b; i < dst.bytes(); ++i) untouched = untouched && g[i] == 0xA5;
            CHECK_MSG(untouched, "kv_pack wrote outside its rows");
            if (kt == KvCacheType::NVFP4) {
                // Specific semantics: NaN group -> canonical NaN scale + zero nibbles; zero group -> zero scale;
                // inf group -> NaN scale.
                const uint32_t hb = ref_head_bytes(kt, hd), ng = hd / 16;
                auto scale_of = [&](uint32_t t, uint32_t grp) {
                    uint16_t s;
                    std::memcpy(&s, g + (pos0 + t) * row_b + ng * 8 + 2 * grp, 2);
                    return s;
                };
                CHECK(scale_of(8, 0) == 0x7E00 && scale_of(9, 0) == 0x7E00 && scale_of(1, 0) == 0 &&
                      scale_of(2, 0) == 0 && scale_of(4, 0) == 1 && scale_of(5, 0) == 0x7BFF);
                CHECK((scale_of(3, 0) & 0x7C00) == 0 && (scale_of(3, 0) & 0x3FF) != 0);  // FP16 subnormal scale
                (void)hb;
            }
        }
    }
}

// ===========================================================================
// 3b. kernel_qsa_attn_{f16,nvfp4} vs the CPU quantized-KV FP64 reference.
// ===========================================================================
struct AttnRig {
    KvCacheType kt = KvCacheType::F32;
    AttnShape s;
    uint32_t C = 0;               // cells
    std::vector<float> K, V;      // FP32 inputs [C][n_kv * hd]
    std::vector<double> Kd, Vd;   // dequantized (what the cache holds)
    MetalBuffer kc, vc;
    size_t pack_bad = 0;

    bool build(std::string* err) {
        const uint32_t KV = s.n_kv * s.hd;
        const uint64_t row_b = mtl::qsa_kv_row_bytes(kt, s.n_kv, s.hd);
        MetalBuffer bk = up_f32(K), bv = up_f32(V);
        kc = alloc_bytes(C * row_b);
        vc = alloc_bytes(C * row_b);
        if (!g_ctx->run_batch(
                [&] {
                    return mtl::kv_pack(*g_ctx, kt, MetalBinding(bk), KV, 0, s.n_kv, s.hd, C, MetalBinding(kc), 0,
                                        err) &&
                           mtl::kv_pack(*g_ctx, kt, MetalBinding(bv), KV, 0, s.n_kv, s.hd, C, MetalBinding(vc), 0,
                                        err);
                },
                err)) {
            return false;
        }
        const auto pk = ref_pack(kt, K.data(), C, s.n_kv, s.hd), pv = ref_pack(kt, V.data(), C, s.n_kv, s.hd);
        pack_bad = pack_mismatches(kt, static_cast<const uint8_t*>(kc.data()), pk.data(), pk.size()) +
                   pack_mismatches(kt, static_cast<const uint8_t*>(vc.data()), pv.data(), pv.size());
        Kd = ref_dequant(kt, pk.data(), C, s.n_kv, s.hd);
        Vd = ref_dequant(kt, pv.data(), C, s.n_kv, s.hd);
        return true;
    }

    // n_tok queries at pos0..; q / gate [n_tok][n_head * hd]; masks [n_tok][nb] (empty: no mask).
    bool run(uint32_t pos0, uint32_t n_tok, const std::vector<float>& q, const std::vector<float>& gate,
             const std::vector<uint32_t>& masks, uint32_t nb, std::vector<float>* out, std::string* err) {
        const uint32_t QH = s.n_head * s.hd;
        MetalBuffer bq = up_f32(q), bg = up_f32(gate), bo = zeros(static_cast<size_t>(n_tok) * QH);
        MetalBuffer bm = masks.empty() ? zeros(1) : up_bytes(masks.data(), masks.size() * 4);
        mtl::QsaAttnJob j;
        j.kv_type = kt;
        j.n_head = s.n_head;
        j.n_kv = s.n_kv;
        j.head_dim = s.hd;
        j.n_tok = n_tok;
        j.pos0 = pos0;
        j.ratio = s.ratio;
        j.nb = masks.empty() ? 1 : nb;
        j.use_mask = !masks.empty();
        j.gate_stride = QH;
        j.gate_head_stride = s.hd;
        j.gate_off = 0;
        if (!g_ctx->run_batch(
                [&] {
                    return mtl::qsa_attend(*g_ctx, j, MetalBinding(bq), MetalBinding(kc), MetalBinding(vc),
                                           MetalBinding(bm), MetalBinding(bg), MetalBinding(bo), err);
                },
                err)) {
            return false;
        }
        *out = rd_f32(bo, static_cast<size_t>(n_tok) * QH);
        return true;
    }

    std::vector<double> ref(uint32_t pos, const float* q, const float* gate, const uint32_t* mrow) const {
        const uint32_t QH = s.n_head * s.hd;
        std::vector<double> qd(q, q + QH), gd(gate, gate + QH), att(QH);
        std::vector<uint8_t> keep;
        if (mrow) {
            const uint32_t n_pool = (pos + 1) / s.ratio;
            keep.resize(std::max<uint32_t>(n_pool, 1));
            for (uint32_t b = 0; b < n_pool; ++b) keep[b] = mrow[b] != 0;
        }
        ref_attend(s, Kd.data(), Vd.data(), pos, qd.data(), gd.data(), mrow ? keep.data() : nullptr, att.data());
        return att;
    }
};

static void attn_case(KvCacheType kt, uint32_t hd, uint64_t seed, double* worst) {
    const std::string L = std::string(kv_cache_type_name(kt)) + " hd " + std::to_string(hd) + ": ";
    AttnRig rig;
    rig.kt = kt;
    rig.s = AttnShape{4, 2, hd, 4};
    rig.C = 528;
    const uint32_t KV = 2 * hd, QH = 4 * hd, NB = rig.C / 4;
    Rng r(seed);
    rig.K = rand_f32(r, static_cast<size_t>(rig.C) * KV, -2.0f, 2.0f);
    rig.V = rand_f32(r, static_cast<size_t>(rig.C) * KV, -2.0f, 2.0f);
    auto grp = [&](std::vector<float>& X, uint32_t c, uint32_t kvh, uint32_t g) {
        return &X[static_cast<size_t>(c) * KV + static_cast<size_t>(kvh) * hd + 16 * g];
    };
    const uint32_t ng = hd / 16;
    for (uint32_t i = 0; i < 16; ++i) {
        grp(rig.K, 9, 0, 0)[i] = (i & 1) ? -0.0f : 0.0f;            // all-zero K group
        grp(rig.V, 12, 1, 1 % ng)[i] = 0.0f;                         // all-zero V group
        grp(rig.K, 20, 1, 0)[i] = r.uniform(-1e-6f, 1e-6f);          // subnormal scale
        grp(rig.V, 21, 0, 0)[i] = r.uniform(-3e-9f, 3e-9f);          // underflowing scale
        grp(rig.V, 22, 1, ng - 1)[i] = r.uniform(-2e-5f, 2e-5f);     // subnormal scale
        grp(rig.K, 517, 0, ng / 2)[i] = 0.0f;                        // zero group inside the hot window
        grp(rig.V, 519, 1, 0)[i] = r.uniform(-1e-6f, 1e-6f);
    }
    std::string err;
    CHECK_MSG(rig.build(&err), L + err);
    CHECK_MSG(rig.pack_bad == 0, L + std::to_string(rig.pack_bad) + " packed K/V elements differ");

    // Single-query launches at the edge positions, with and without masks.
    struct Qc {
        uint32_t pos;
        int mask;  // 0 none, 1 random, 2 one block (empty SIMD-groups), 3 all
    };
    const std::vector<Qc> qs = {{0, 0}, {1, 0}, {7, 0}, {8, 0}, {63, 0}, {520, 0}, {1, 1}, {7, 1}, {8, 1},
                                {63, 1}, {520, 1}, {520, 2}, {519, 2}, {8, 2}, {63, 3}, {527, 1}};
    for (const Qc& qc : qs) {
        const auto q = rand_f32(r, QH, -1.0f, 1.0f), gate = rand_f32(r, QH, -2.0f, 2.0f);
        std::vector<uint32_t> mask;
        if (qc.mask) {
            mask.assign(NB, 0);
            const uint32_t n_pool = (qc.pos + 1) / 4;
            if (qc.mask == 1) {
                for (uint32_t b = 0; b < n_pool; ++b) mask[b] = r.u32(2);
                if (n_pool > 0) mask[r.u32(n_pool)] = 1;  // the indexer always keeps >= 1 block
            } else if (qc.mask == 2 && n_pool > 0) {
                mask[r.u32(n_pool)] = 1;
            } else if (qc.mask == 3) {
                for (uint32_t b = 0; b < n_pool; ++b) mask[b] = 1;
            }
        }
        std::vector<float> out;
        CHECK_MSG(rig.run(qc.pos, 1, q, gate, mask, NB, &out, &err), L + err);
        const auto want = rig.ref(qc.pos, q.data(), gate.data(), mask.empty() ? nullptr : mask.data());
        const NanErr e = nan_aware_err(out.data(), want.data(), want.size());
        *worst = std::max(*worst, e.max_err);
        CHECK_MSG(e.nan_mismatch == 0 && e.n_nan == 0 && e.max_err < 1e-4,
                  L + "pos " + std::to_string(qc.pos) + " mask " + std::to_string(qc.mask) + " max_abs_err " +
                      e2s(e.max_err) + " nan_mismatch " + std::to_string(e.nan_mismatch));
    }

    // Launch invariance: one 16-token launch == 16 single-token launches, bit for bit.
    const uint32_t P0 = 512, NT = 16;
    const auto q = rand_f32(r, static_cast<size_t>(NT) * QH, -1.0f, 1.0f);
    const auto gate = rand_f32(r, static_cast<size_t>(NT) * QH, -2.0f, 2.0f);
    std::vector<uint32_t> masks(static_cast<size_t>(NT) * NB, 0);
    for (uint32_t t = 0; t < NT; ++t) {
        for (uint32_t b = 0; b < (P0 + t + 1) / 4; ++b) masks[static_cast<size_t>(t) * NB + b] = r.u32(3) != 0;
    }
    std::vector<float> multi;
    CHECK_MSG(rig.run(P0, NT, q, gate, masks, NB, &multi, &err), L + err);
    bool same = true;
    double e_ref = 0.0;
    for (uint32_t t = 0; t < NT; ++t) {
        const std::vector<float> qt(q.begin() + t * QH, q.begin() + (t + 1) * QH);
        const std::vector<float> gt(gate.begin() + t * QH, gate.begin() + (t + 1) * QH);
        const std::vector<uint32_t> mt(masks.begin() + static_cast<size_t>(t) * NB,
                                       masks.begin() + static_cast<size_t>(t + 1) * NB);
        std::vector<float> one;
        CHECK_MSG(rig.run(P0 + t, 1, qt, gt, mt, NB, &one, &err), L + err);
        same = same && std::memcmp(one.data(), multi.data() + static_cast<size_t>(t) * QH, QH * 4) == 0;
        const auto want = rig.ref(P0 + t, qt.data(), gt.data(), mt.data());
        e_ref = std::max(e_ref, nan_aware_err(multi.data() + static_cast<size_t>(t) * QH, want.data(), QH).max_err);
    }
    *worst = std::max(*worst, e_ref);
    CHECK_MSG(same, L + "multi-token launch differs from per-token launches");
    CHECK_MSG(e_ref < 1e-4, L + "multi-token launch vs FP64 " + e2s(e_ref));
}

static double g_s8_kernel_worst[3] = {0, 0, 0};

static void test_s8_attn_kernels() {
    uint64_t seed = 8100;
    for (KvCacheType kt : kAllKv) {
        for (uint32_t hd : {64u, 80u, 128u, 256u, 320u, 512u}) attn_case(kt, hd, ++seed, &g_s8_kernel_worst[int(kt)]);
    }
    std::printf("    worst |GPU - CPU quantized-KV FP64| (kernel level): f32 %s  f16 %s  nvfp4 %s\n",
                e2s(g_s8_kernel_worst[0]).c_str(), e2s(g_s8_kernel_worst[1]).c_str(), e2s(g_s8_kernel_worst[2]).c_str());
}

// NaN propagation and "masked NaN must not leak".
static void test_s8_attn_nan() {
    for (KvCacheType kt : kAllKv) {
        for (uint32_t hd : {128u, 256u}) {
            const std::string L = std::string(kv_cache_type_name(kt)) + " hd " + std::to_string(hd) + ": ";
            AttnRig rig;
            rig.kt = kt;
            rig.s = AttnShape{4, 2, hd, 4};
            rig.C = 16;
            const uint32_t KV = 2 * hd, QH = 4 * hd, NB = 4;
            Rng r(9000 + hd + 7 * int(kt));
            rig.K = rand_f32(r, static_cast<size_t>(rig.C) * KV, -2.0f, 2.0f);
            rig.V = rand_f32(r, static_cast<size_t>(rig.C) * KV, -2.0f, 2.0f);
            rig.K[3 * KV + 0 * hd + 5] = NAN;   // cell 3, kv head 0
            rig.V[6 * KV + 1 * hd + 17] = NAN;  // cell 6, kv head 1, dim 17
            std::string err;
            CHECK_MSG(rig.build(&err), L + err);
            CHECK_MSG(rig.pack_bad == 0, L + "pack mismatch");
            const auto q = rand_f32(r, QH, -1.0f, 1.0f), gate = rand_f32(r, QH, -2.0f, 2.0f);
            // (a) both NaN cells visited: kv-head-0 heads all NaN; kv-head-1 heads NaN only in V's poisoned dims.
            std::vector<float> out;
            CHECK_MSG(rig.run(10, 1, q, gate, {}, NB, &out, &err), L + err);
            auto want = rig.ref(10, q.data(), gate.data(), nullptr);
            NanErr e = nan_aware_err(out.data(), want.data(), QH);
            const size_t want_nan = 2 * hd + 2 * (kt == KvCacheType::NVFP4 ? 16 : 1);
            CHECK_MSG(e.nan_mismatch == 0 && e.n_nan == want_nan && e.max_err < 1e-4,
                      L + "NaN propagation: n_nan " + std::to_string(e.n_nan) + " mismatch " +
                          std::to_string(e.nan_mismatch) + " err " + e2s(e.max_err));
            bool head0_nan = true, head2_partial = true;
            for (uint32_t i = 0; i < hd; ++i) {
                head0_nan = head0_nan && std::isnan(out[i]) && std::isnan(out[hd + i]);
                const bool poisoned = kt == KvCacheType::NVFP4 ? (i >= 16 && i < 32) : i == 17;
                head2_partial = head2_partial && std::isnan(out[2 * hd + i]) == poisoned;
            }
            CHECK_MSG(head0_nan && head2_partial, L + "NaN pattern");
            // (b) masked NaN must not leak: blocks 0 (cells 0..3) and 1 (4..7) deselected.
            const std::vector<uint32_t> m = {0, 0, 1, 1};
            CHECK_MSG(rig.run(10, 1, q, gate, m, NB, &out, &err), L + err);
            want = rig.ref(10, q.data(), gate.data(), m.data());
            e = nan_aware_err(out.data(), want.data(), QH);
            bool finite = true;
            for (float v : out) finite = finite && std::isfinite(v);
            CHECK_MSG(finite && e.n_nan == 0 && e.max_err < 1e-4, L + "masked NaN leaked: err " + e2s(e.max_err));
            // (c) the NaN cells are in the future of pos 2: never read.
            CHECK_MSG(rig.run(2, 1, q, gate, {}, NB, &out, &err), L + err);
            want = rig.ref(2, q.data(), gate.data(), nullptr);
            e = nan_aware_err(out.data(), want.data(), QH);
            CHECK_MSG(e.n_nan == 0 && e.nan_mismatch == 0 && e.max_err < 1e-4, L + "future NaN read");
        }
    }
}

static void test_s8_fail_closed() {
    std::string err;
    mtl::QsaDims d = small_qsa(8);
    d.head_dim = 40;
    d.kv_type = KvCacheType::NVFP4;
    mtl::QsaCache cache;
    CHECK(!cache.init(*g_ctx, d, &err) && err.find("head_dim % 16") != std::string::npos);
    MetalBuffer src = zeros(4096), dst = zeros(4096);
    CHECK(!g_ctx->run_batch(
              [&] {
                  return mtl::kv_pack(*g_ctx, KvCacheType::NVFP4, MetalBinding(src), 80, 0, 2, 40, 1, MetalBinding(dst),
                                      0, &err);
              },
              &err) &&
          err.find("head_dim % 16") != std::string::npos);
    CHECK(!g_ctx->run_batch(
              [&] {
                  return mtl::kv_pack(*g_ctx, static_cast<KvCacheType>(5), MetalBinding(src), 64, 0, 2, 32, 1,
                                      MetalBinding(dst), 0, &err);
              },
              &err));
    // Destination too small for rows [pos0, pos0 + T).
    CHECK(!g_ctx->run_batch(
              [&] {
                  return mtl::kv_pack(*g_ctx, KvCacheType::NVFP4, MetalBinding(src), 64, 0, 2, 32, 4, MetalBinding(dst),
                                      1000, &err);
              },
              &err) &&
          err.find("too small") != std::string::npos);
    mtl::QsaAttnJob j;
    j.kv_type = KvCacheType::NVFP4;
    j.n_head = 4;
    j.n_kv = 2;
    j.head_dim = 40;
    j.n_tok = 1;
    j.gate_stride = 160;
    j.gate_head_stride = 40;
    CHECK(!g_ctx->run_batch(
              [&] {
                  return mtl::qsa_attend(*g_ctx, j, MetalBinding(src), MetalBinding(src), MetalBinding(src),
                                         MetalBinding(src), MetalBinding(src), MetalBinding(dst), &err);
              },
              &err) &&
          err.find("head_dim % 16") != std::string::npos);
    // A cache built for one kv type is refused for another.
    mtl::QsaDims a = small_qsa(8);
    a.kv_type = KvCacheType::F16;
    CHECK_MSG(cache.init(*g_ctx, a, &err), err);
    mtl::QsaDims b = a;
    b.kv_type = KvCacheType::NVFP4;
    CHECK(cache.ready_for(a) && !cache.ready_for(b));
    QsaFixture f;
    f.d = b;
    f.init(3, GGMLType::F32, GGMLType::F32, 4);
    MetalBuffer x = zeros(256), y = zeros(256);
    const auto w = f.weights(false);
    CHECK(!g_ctx->run_batch([&] { return mtl::qsa_forward(*g_ctx, b, w, x, 1, 0, &cache, y, &err); }, &err) &&
          err.find("cache not initialized") != std::string::npos);
}

// ===========================================================================
// FP64 QSA reference with the GPU's FP32 RoPE angle convention.
// ===========================================================================
// RoPE angles are formed as float(pos) * inv_freq in FP32 by
// kernel_head_norm_rope (ARCHITECTURE.md §2.5 / Slice 3 contract); at
// positions ~4000 the FP32 product differs from the exact angle by up to
// ~2e-4 rad, so the reference evaluates cos / sin in FP64 at that FP32
// angle. Everything else (projections, norms, pooling, selection, softmax)
// is FP64.
struct Ref8 {
    mtl::QsaDims d;
    const QsaFixture* f = nullptr;
    uint32_t T = 0, KV = 0, QH = 0, IH = 0, NBT = 0;
    std::vector<float> freq, ifreq;
    std::vector<double> K, V, Q, G, QI, pooled, pooled_h;

    static std::vector<float> inv_freq(float base, uint32_t n_rot) {
        std::vector<float> fr(std::max<uint32_t>(1, n_rot / 2), 0.0f);
        for (uint32_t i = 0; i < n_rot / 2; ++i) {
            fr[i] = static_cast<float>(std::pow(static_cast<double>(base), -2.0 * i / static_cast<double>(n_rot)));
        }
        return fr;
    }
    static void rope(double* x, uint32_t pos, uint32_t n_rot, const std::vector<float>& fr) {
        const uint32_t half = n_rot / 2;
        for (uint32_t i = 0; i < half; ++i) {
            const float a32 = static_cast<float>(pos) * fr[i];
            const double ang = a32;
            const double c = std::cos(ang), s = std::sin(ang);
            const double a = x[i], b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
    }
    static void rms(double* x, uint32_t n, const float* w, double eps) {
        double ss = 0;
        for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
        const double inv = 1.0 / std::sqrt(ss / n + eps);
        for (uint32_t i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
    }

    void build(const QsaFixture& fx, const std::vector<float>& x, uint32_t T_) {
        f = &fx;
        d = fx.d;
        T = T_;
        const uint32_t hd = d.head_dim, I = d.idx_dim, R = d.ratio;
        KV = d.n_kv * hd;
        QH = d.n_head * hd;
        IH = d.idx_n_head * I;
        freq = inv_freq(d.rope_base, d.rope_dim);
        ifreq = inv_freq(d.rope_base, d.idx_rope_dim);
        K.assign(static_cast<size_t>(T) * KV, 0);
        V.assign(static_cast<size_t>(T) * KV, 0);
        Q.assign(static_cast<size_t>(T) * QH, 0);
        G.assign(static_cast<size_t>(T) * QH, 0);
        std::vector<double> raw;
        if (d.indexer()) {
            QI.assign(static_cast<size_t>(T) * IH, 0);
            raw.assign(static_cast<size_t>(T) * I, 0);
        }
        parallel_for(T, [&](uint32_t t) {
            const auto xd = to_d(x.data() + static_cast<size_t>(t) * d.n_embd, d.n_embd);
            const auto qf = mv(f->q, xd), kr = mv(f->k, xd), vr = mv(f->v, xd);
            for (uint32_t h = 0; h < d.n_kv; ++h) {
                double* k = &K[static_cast<size_t>(t) * KV + h * hd];
                std::copy(kr.begin() + h * hd, kr.begin() + (h + 1) * hd, k);
                rms(k, hd, f->kn.data(), d.eps);
                rope(k, t, d.rope_dim, freq);
            }
            std::copy(vr.begin(), vr.end(), V.begin() + static_cast<size_t>(t) * KV);
            for (uint32_t h = 0; h < d.n_head; ++h) {
                double* q = &Q[static_cast<size_t>(t) * QH + h * hd];
                std::copy(qf.begin() + h * 2 * hd, qf.begin() + h * 2 * hd + hd, q);
                rms(q, hd, f->qn.data(), d.eps);
                rope(q, t, d.rope_dim, freq);
                std::copy(qf.begin() + h * 2 * hd + hd, qf.begin() + (h + 1) * 2 * hd,
                          G.begin() + static_cast<size_t>(t) * QH + h * hd);
            }
            if (d.indexer()) {
                const auto rk = mv(f->ik, xd);
                std::copy(rk.begin(), rk.end(), raw.begin() + static_cast<size_t>(t) * I);
                const auto qi = mv(f->iq, xd);
                for (uint32_t h = 0; h < d.idx_n_head; ++h) {
                    double* p = &QI[static_cast<size_t>(t) * IH + h * I];
                    std::copy(qi.begin() + h * I, qi.begin() + (h + 1) * I, p);
                    rms(p, I, f->iqn.data(), d.eps);
                    rope(p, t, d.idx_rope_dim, ifreq);
                }
            }
        });
        if (d.indexer()) {
            NBT = T / R;
            pooled.assign(static_cast<size_t>(NBT) * I, 0);
            pooled_h.assign(static_cast<size_t>(NBT) * I, 0);
            for (uint32_t b = 0; b < NBT; ++b) {
                double* p = &pooled[static_cast<size_t>(b) * I];
                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t i = 0; i < I; ++i) p[i] += raw[(static_cast<size_t>(b) * R + r) * I + i];
                }
                for (uint32_t i = 0; i < I; ++i) p[i] /= R;
                rms(p, I, f->ikn.data(), d.eps);
                rope(p, b * R, d.idx_rope_dim, ifreq);
                for (uint32_t i = 0; i < I; ++i) {
                    pooled_h[static_cast<size_t>(b) * I + i] = h2d(f2h(static_cast<float>(p[i])));
                }
            }
        }
    }

    // Top-budget causal block selection for position p over FP64 (or
    // FP16-rounded) pooled keys; margin = gap at the selection boundary.
    std::vector<uint8_t> select(uint32_t p, bool half_keys, double* margin) const {
        const uint32_t I = d.idx_dim, n_pool = (p + 1) / d.ratio, B = d.budget();
        std::vector<uint8_t> keep(n_pool, 1);
        if (n_pool <= B) return keep;
        const std::vector<double>& pk = half_keys ? pooled_h : pooled;
        std::vector<double> sc(n_pool);
        for (uint32_t b = 0; b < n_pool; ++b) {
            double acc = 0;
            for (uint32_t h = 0; h < d.idx_n_head; ++h) {
                const double* q = &QI[static_cast<size_t>(p) * IH + h * I];
                const double* k = &pk[static_cast<size_t>(b) * I];
                double dot = 0;
                for (uint32_t i = 0; i < I; ++i) dot += q[i] * k[i];
                acc += std::max(dot, 0.0);
            }
            sc[b] = acc / std::sqrt(static_cast<double>(I));
        }
        std::vector<uint32_t> idx(n_pool);
        std::iota(idx.begin(), idx.end(), 0u);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return sc[a] > sc[b]; });
        if (margin) *margin = std::min(*margin, sc[idx[B - 1]] - sc[idx[B]]);
        std::fill(keep.begin(), keep.end(), 0);
        for (uint32_t j = 0; j < B; ++j) keep[idx[j]] = 1;
        return keep;
    }

    // Layer output (n_embd) at position p attending over Kd / Vd.
    std::vector<double> output(uint32_t p, const std::vector<double>& Kd, const std::vector<double>& Vd,
                               const std::vector<uint8_t>* keep) const {
        std::vector<double> att(QH);
        const AttnShape s{d.n_head, d.n_kv, d.head_dim, d.indexer() ? d.ratio : 1};
        ref_attend(s, Kd.data(), Vd.data(), p, &Q[static_cast<size_t>(p) * QH], &G[static_cast<size_t>(p) * QH],
                   keep && !keep->empty() ? keep->data() : nullptr, att.data());
        return mv(f->o, att);
    }
};

// F32 weight matrix with explicit values (row-major [out][in]).
static TW f32_tw(uint32_t in, uint32_t out, const std::vector<float>& w) {
    TW t;
    t.t = GGMLType::F32;
    t.in = in;
    t.out = out;
    t.deq = w;
    t.raw.resize(w.size() * 4);
    std::memcpy(t.raw.data(), w.data(), t.raw.size());
    return t;
}

// Runs qsa_forward over x in `chunks` with a fresh cache of kv type kt.
struct QsaRun {
    std::vector<float> y;
    std::vector<std::vector<uint32_t>> masks;
    std::vector<uint8_t> k, v, idx_pool, idx_tail;
};
static bool qsa_run(QsaFixture& f, KvCacheType kt, const std::vector<float>& x, uint32_t T,
                    const std::vector<uint32_t>& chunks, QsaRun* out, std::string* err) {
    f.d.kv_type = kt;
    mtl::QsaCache cache;
    if (!cache.init(*g_ctx, f.d, err)) return false;
    if (!run_qsa(f, false, x, T, chunks, &cache, &out->y, err, &out->masks)) return false;
    auto grab = [](const MetalBuffer& b, uint64_t n) {
        const auto* p = static_cast<const uint8_t*>(b.data());
        return std::vector<uint8_t>(p, p + n);
    };
    const uint64_t row = mtl::qsa_kv_row_bytes(kt, f.d.n_kv, f.d.head_dim);
    out->k = grab(cache.k(), T * row);
    out->v = grab(cache.v(), T * row);
    if (f.d.indexer()) {
        out->idx_pool = grab(cache.idx_pool(), (T / f.d.ratio) * f.d.idx_dim * (kt == KvCacheType::F32 ? 4 : 2));
        out->idx_tail = grab(cache.idx_tail(), (T % f.d.ratio) * f.d.idx_dim * 4);
    }
    return true;
}

// Quantized-KV inputs for the reference: the FP32 rows the cache was packed
// from (the F32-cache run of the same input) re-packed by the CPU
// reference; the GPU's packed bytes must equal them exactly.
static void quantized_kv(KvCacheType kt, const QsaRun& f32run, const QsaRun& run, const mtl::QsaDims& d, uint32_t T,
                         std::vector<double>* Kd, std::vector<double>* Vd, size_t* bad) {
    const auto* kf = reinterpret_cast<const float*>(f32run.k.data());
    const auto* vf = reinterpret_cast<const float*>(f32run.v.data());
    const auto pk = ref_pack(kt, kf, T, d.n_kv, d.head_dim), pv = ref_pack(kt, vf, T, d.n_kv, d.head_dim);
    *bad = pack_mismatches(kt, run.k.data(), pk.data(), pk.size()) +
           pack_mismatches(kt, run.v.data(), pv.data(), pv.size()) + (run.k.size() != pk.size()) +
           (run.v.size() != pv.size());
    *Kd = ref_dequant(kt, pk.data(), T, d.n_kv, d.head_dim);
    *Vd = ref_dequant(kt, pv.data(), T, d.n_kv, d.head_dim);
}

// ===========================================================================
// 2. The 4-slot indexer tail ring.
// ===========================================================================
static void test_s8_ring_alloc() {
    for (KvCacheType kt : kAllKv) {
        for (uint32_t mc : {64u, 32768u}) {
            mtl::QsaDims d;
            d.n_embd = 64;
            d.n_head = 16;
            d.n_kv = 2;
            d.head_dim = 256;
            d.rope_dim = 64;
            d.rope_base = 10000000.0f;
            d.max_ctx = mc;
            d.idx_n_head = 4;
            d.idx_dim = 128;
            d.idx_rope_dim = 64;
            d.ratio = 4;
            d.top_k = 2048;
            d.kv_type = kt;
            mtl::QsaCache c;
            std::string err;
            CHECK_MSG(c.init(*g_ctx, d, &err), err);
            const std::string L = std::string(kv_cache_type_name(kt)) + " max_ctx " + std::to_string(mc) + ": ";
            CHECK_MSG(c.idx_tail().bytes() == 4ull * 128 * 4, L + "idx_tail bytes " + std::to_string(c.idx_tail().bytes()));
            const uint64_t pool_elem = kt == KvCacheType::F32 ? 4 : 2;
            CHECK_MSG(c.idx_pool().bytes() == std::max<uint64_t>(1, mc / 4) * 128 * pool_elem, L + "idx_pool bytes");
            CHECK_MSG(c.k().bytes() == uint64_t(mc) * mtl::qsa_kv_row_bytes(kt, 2, 256) && c.v().bytes() == c.k().bytes(),
                      L + "k / v bytes");
        }
    }
}

static void ring_case(KvCacheType kt, uint64_t seed, double* worst_ref) {
    const std::string L = std::string("ring ") + kv_cache_type_name(kt) + ": ";
    const uint32_t T = 30;
    QsaFixture f;
    f.d = small_qsa(8);  // head_dim 32, ratio 4, budget 2 blocks: sparse from pos 11
    f.init(seed, GGMLType::F32, GGMLType::F32, 4);
    Rng r(seed * 3 + 1);
    const auto x = rand_f32(r, static_cast<size_t>(f.d.n_embd) * T, -1.0f, 1.0f);
    Ref8 ref;
    ref.build(f, x, T);
    std::string err;
    QsaRun f32run, one, steps, split;
    CHECK_MSG(qsa_run(f, KvCacheType::F32, x, T, std::vector<uint32_t>(T, 1), &f32run, &err), L + err);
    // 1 / 3 / 5 / 7 splits: chunk boundaries land at every offset within a 4-token block.
    std::vector<uint32_t> mixed;
    for (uint32_t left = T, i = 0; left > 0; ++i) {
        const uint32_t c = std::min<uint32_t>(left, std::array<uint32_t, 4>{1, 3, 5, 7}[i % 4]);
        mixed.push_back(c);
        left -= c;
    }
    CHECK_MSG(qsa_run(f, kt, x, T, {T}, &one, &err), L + err);
    CHECK_MSG(qsa_run(f, kt, x, T, std::vector<uint32_t>(T, 1), &steps, &err), L + err);
    CHECK_MSG(qsa_run(f, kt, x, T, mixed, &split, &err), L + err);
    // Chunking never changes a bit: outputs, masks, packed K / V, pooled keys and the live tail.
    CHECK_MSG(same_bits(one.y, steps.y) && same_bits(split.y, steps.y), L + "chunked != token-by-token");
    // Mask rows are nb = (t0 + c) / ratio wide per chunk: compare the causal
    // blocks and require zeros beyond.
    auto norm_masks = [&](const QsaRun& q) {
        std::vector<std::vector<uint32_t>> m(T);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t n_pool = (t + 1) / f.d.ratio;
            m[t].assign(n_pool, 0);
            for (uint32_t b = 0; b < q.masks[t].size(); ++b) {
                if (b < n_pool) {
                    m[t][b] = q.masks[t][b];
                } else if (q.masks[t][b] != 0) {
                    m[t].push_back(0xDEAD);  // a non-causal block selected
                }
            }
        }
        return m;
    };
    CHECK_MSG(norm_masks(split) == norm_masks(steps) && norm_masks(one) == norm_masks(steps),
              L + "masks differ across chunkings");
    CHECK_MSG(one.k == steps.k && split.k == steps.k && one.v == steps.v && split.v == steps.v, L + "packed K/V differ");
    CHECK_MSG(one.idx_pool == steps.idx_pool && split.idx_pool == steps.idx_pool, L + "idx_pool differs");
    CHECK_MSG(one.idx_tail == steps.idx_tail && split.idx_tail == steps.idx_tail && split.idx_tail.size() == 2 * 32 * 4,
              L + "idx_tail differs");
    // The live tail holds the raw keys of positions 28, 29 (bit-identical to the F32 run's tail).
    CHECK_MSG(split.idx_tail == f32run.idx_tail, L + "tail differs from the F32 cache tail");
    {
        const auto* tf = reinterpret_cast<const float*>(split.idx_tail.data());
        double e = 0;
        for (uint32_t s = 0; s < 2; ++s) {
            const auto rk = mv(f.ik, to_d(x.data() + static_cast<size_t>(28 + s) * f.d.n_embd, f.d.n_embd));
            for (uint32_t i = 0; i < 32; ++i) e = std::max(e, std::fabs(tf[s * 32 + i] - rk[i]));
        }
        CHECK_MSG(e < 1e-5, L + "tail raw keys vs FP64 " + e2s(e));
    }
    if (kt != KvCacheType::F32) {  // FP16 pooled keys == half(F32 pooled keys)
        const auto* pf = reinterpret_cast<const float*>(f32run.idx_pool.data());
        size_t bad = 0;
        for (size_t i = 0; i < split.idx_pool.size() / 2; ++i) {
            uint16_t h;
            std::memcpy(&h, split.idx_pool.data() + 2 * i, 2);
            bad += h != f2h(pf[i]);
        }
        CHECK_MSG(bad == 0, L + std::to_string(bad) + " FP16 pooled keys differ from half(FP32 pooled)");
    }
    // Reference: selection masks bit for bit, outputs within 1e-5.
    std::vector<double> Kd = ref.K, Vd = ref.V;
    if (kt != KvCacheType::F32) {
        size_t bad = 0;
        quantized_kv(kt, f32run, split, f.d, T, &Kd, &Vd, &bad);
        CHECK_MSG(bad == 0, L + std::to_string(bad) + " packed K/V elements differ from the CPU packer");
    }
    double margin = INFINITY, e = 0;
    bool masks_ok = true;
    uint32_t sparse = 0;
    for (uint32_t t = 0; t < T; ++t) {
        const auto keep = ref.select(t, kt != KvCacheType::F32, &margin);
        const auto& m = split.masks[t];
        const uint32_t n_pool = (t + 1) / 4;
        for (uint32_t b = 0; b < m.size(); ++b) masks_ok = masks_ok && m[b] == (b < n_pool ? keep[b] : 0u);
        sparse += n_pool > f.d.budget();
        const auto want = ref.output(t, Kd, Vd, &keep);
        for (uint32_t i = 0; i < f.d.n_embd; ++i) {
            e = std::max(e, std::fabs(split.y[static_cast<size_t>(t) * f.d.n_embd + i] - want[i]));
        }
    }
    *worst_ref = std::max(*worst_ref, e);
    CHECK_MSG(margin > 1e-5, L + "fixture selection margin too small: " + e2s(margin));
    CHECK_MSG(sparse > 10, L + "selection never sparse");
    CHECK_MSG(masks_ok, L + "GPU block-selection mask differs from the FP64 reference");
    CHECK_MSG(e < 1e-5, L + "chunked prefill vs FP64 reference " + e2s(e));
}

static void test_s8_ring_parity() {
    double worst = 0;
    for (KvCacheType kt : kAllKv) ring_case(kt, 101, &worst);
    std::printf("    worst |GPU - FP64| over 1/3/5/7 chunked prefill: %s\n", e2s(worst).c_str());
}

// ===========================================================================
// 4. Long context: actively sparse Block-4 top-2048 at real dims.
// ===========================================================================
struct LongStats {
    double err[3] = {0, 0, 0};          // |GPU - reference with the same KV storage|
    double cos_min[3] = {1, 1, 1};      // per-position cosine vs the unquantized FP64 reference
    double cos_mean[3] = {0, 0, 0};
    double y_max[3] = {0, 0, 0};        // max |GPU output| (scale of the absolute errors)
    double margin = INFINITY;
} g_s8_long;

static void test_s8_long_context() {
    constexpr uint32_t P_LO = 2100, P_HI = 4100, T = P_HI + 1;
    QsaFixture f;
    f.d.n_embd = 64;
    f.d.n_head = 16;
    f.d.n_kv = 2;
    f.d.head_dim = 256;
    f.d.rope_dim = 64;
    f.d.rope_base = 10000000.0f;
    f.d.eps = 1e-6f;
    f.d.max_ctx = 4200;
    f.d.idx_n_head = 4;
    f.d.idx_dim = 128;
    f.d.idx_rope_dim = 64;
    f.d.ratio = 4;
    f.d.top_k = 2048;
    CHECK(f.d.budget() == 512);
    f.init(4242, GGMLType::F32, GGMLType::F32, 4);
    const uint32_t N = f.d.n_embd, I = 128;
    // Inputs: x[0..3] = {1, alpha_b, 1, 1} (alpha_b a per-block strength),
    // x[4..] = uniform noise. The indexer reads alpha_b through the
    // unrotated key dims (well-separated block scores, so the top-512
    // boundary is never an FP32 near-tie) plus small noise through the
    // rotated dims; Q / K use every feature. V reads only the noise features,
    // so it is zero-mean: the hardest case for the cosine-fidelity bound (a
    // shared V component would hide quantization error).
    Rng r(777);
    const uint32_t NBLK = (T + 3) / 4;
    std::vector<uint32_t> perm(NBLK);
    std::iota(perm.begin(), perm.end(), 0u);
    for (uint32_t i = NBLK - 1; i > 0; --i) std::swap(perm[i], perm[r.u32(i + 1)]);
    std::vector<float> x(static_cast<size_t>(T) * N);
    for (uint32_t t = 0; t < T; ++t) {
        float* xt = &x[static_cast<size_t>(t) * N];
        xt[0] = 1.0f;
        xt[1] = 0.25f + 1.5f * static_cast<float>(perm[t / 4]) / static_cast<float>(NBLK);
        xt[2] = 1.0f;
        xt[3] = 1.0f;
        for (uint32_t j = 4; j < N; ++j) xt[j] = r.uniform(-1.0f, 1.0f);
    }
    {
        std::vector<float> wk(static_cast<size_t>(I) * N, 0.0f), wq(static_cast<size_t>(4 * I) * N, 0.0f);
        for (uint32_t i = 0; i < I; ++i) {
            float* row = &wk[static_cast<size_t>(i) * N];
            if (i >= 64 && i < 96) {
                row[1] = 1.0f;
            } else if (i >= 96) {
                row[3] = 1.0f;
            } else {
                for (uint32_t j = 4; j < N; ++j) row[j] = r.uniform(-0.005f, 0.005f);
            }
        }
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t i = 0; i < I; ++i) {
                float* row = &wq[(static_cast<size_t>(h) * I + i) * N];
                if (i >= 64 && i < 96) {
                    row[2] = 1.0f;
                } else if (i < 64) {
                    for (uint32_t j = 4; j < N; ++j) row[j] = r.uniform(-0.005f, 0.005f);
                }
            }
        }
        f.ik = f32_tw(N, I, wk);
        f.iq = f32_tw(N, 4 * I, wq);
        for (uint32_t o = 0; o < f.v.out; ++o) {
            for (uint32_t j = 0; j < 4; ++j) f.v.deq[static_cast<size_t>(o) * N + j] = 0.0f;
        }
        std::memcpy(f.v.raw.data(), f.v.deq.data(), f.v.raw.size());
        f.b_ik = up_u8(f.ik.raw);
        f.b_iq = up_u8(f.iq.raw);
        f.b_v = up_u8(f.v.raw);
    }
    Ref8 ref;
    ref.build(f, x, T);

    std::string err;
    std::vector<uint32_t> chunks;
    for (uint32_t left = T; left > 0;) {
        const uint32_t c = std::min<uint32_t>(left, 512);
        chunks.push_back(c);
        left -= c;
    }
    QsaRun runs[3];
    bool ran = true;
    for (KvCacheType kt : kAllKv) {
        const bool ok = qsa_run(f, kt, x, T, chunks, &runs[int(kt)], &err);
        CHECK_MSG(ok, err);
        ran = ran && ok;
    }
    if (!ran) return;

    // Exact quantized storage: GPU bytes == CPU packer applied to the F32 run's rows.
    std::vector<double> Kd[3], Vd[3];
    Kd[0] = ref.K;
    Vd[0] = ref.V;
    for (KvCacheType kt : {KvCacheType::F16, KvCacheType::NVFP4}) {
        size_t bad = 0;
        quantized_kv(kt, runs[0], runs[int(kt)], f.d, T, &Kd[int(kt)], &Vd[int(kt)], &bad);
        CHECK_MSG(bad == 0, std::string(kv_cache_type_name(kt)) + ": " + std::to_string(bad) +
                                " packed K/V elements differ from the CPU packer");
        size_t pbad = 0;
        const auto* pf = reinterpret_cast<const float*>(runs[0].idx_pool.data());
        for (size_t i = 0; i < runs[int(kt)].idx_pool.size() / 2; ++i) {
            uint16_t h;
            std::memcpy(&h, runs[int(kt)].idx_pool.data() + 2 * i, 2);
            pbad += h != f2h(pf[i]);
        }
        CHECK_MSG(pbad == 0, std::string(kv_cache_type_name(kt)) + ": FP16 pooled keys differ");
    }

    // Selection masks: exact vs the FP64 reference at every position
    // (FP64 pooled keys for F32, FP16-rounded pooled keys otherwise).
    std::vector<std::vector<uint8_t>> keep32(T), keep16(T);
    std::vector<double> margins(T, INFINITY);
    parallel_for(T, [&](uint32_t t) {
        double m = INFINITY;
        keep32[t] = ref.select(t, false, &m);
        keep16[t] = ref.select(t, true, &m);
        margins[t] = m;
    });
    for (double m : margins) g_s8_long.margin = std::min(g_s8_long.margin, m);
    CHECK_MSG(g_s8_long.margin > 1e-3, "fixture selection margin too small: " + e2s(g_s8_long.margin));
    for (KvCacheType kt : kAllKv) {
        const auto& masks = runs[int(kt)].masks;
        uint32_t bad = 0, sparse = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const auto& keep = kt == KvCacheType::F32 ? keep32[t] : keep16[t];
            const uint32_t n_pool = (t + 1) / 4;
            uint32_t n_sel = 0;
            for (uint32_t b = 0; b < masks[t].size(); ++b) {
                n_sel += masks[t][b];
                if (masks[t][b] != (b < n_pool ? keep[b] : 0u)) ++bad;
            }
            if (n_sel != std::min(n_pool, 512u)) ++bad;
            if (t >= P_LO && n_pool > 512) ++sparse;
        }
        CHECK_MSG(bad == 0, std::string(kv_cache_type_name(kt)) + ": " + std::to_string(bad) +
                                " selection-mask entries differ from the FP64 reference");
        CHECK_MSG(sparse == P_HI - P_LO + 1, "positions 2100..4100 must all be actively sparse");
    }

    // Outputs for pos 2100..4100: quantized-KV FP64 reference (< 1e-4) and
    // the unquantized FP64 reference (cosine).
    const uint32_t NP = P_HI - P_LO + 1;
    std::vector<std::vector<double>> want_unq(NP), want_q[3];
    for (auto& w : want_q) w.resize(NP);
    parallel_for(NP * 3, [&](uint32_t job) {
        const uint32_t i = job / 3, k = job % 3, p = P_LO + i;
        if (k == 0) {
            want_unq[i] = ref.output(p, ref.K, ref.V, &keep32[p]);  // FP32 storage == unquantized reference
        } else {
            want_q[k][i] = ref.output(p, Kd[k], Vd[k], &keep16[p]);
        }
    });
    for (KvCacheType kt : kAllKv) {
        const int k = int(kt);
        double e = 0, cmin = 1, csum = 0, ymax = 0;
        for (uint32_t i = 0; i < NP; ++i) {
            const float* y = &runs[k].y[static_cast<size_t>(P_LO + i) * N];
            const auto& wq = k == 0 ? want_unq[i] : want_q[k][i];
            for (uint32_t j = 0; j < N; ++j) {
                e = std::max(e, std::fabs(static_cast<double>(y[j]) - wq[j]));
                ymax = std::max(ymax, std::fabs(static_cast<double>(y[j])));
            }
            const double c = cosine(y, want_unq[i].data(), N);
            cmin = std::min(cmin, c);
            csum += c;
        }
        g_s8_long.err[k] = e;
        g_s8_long.cos_min[k] = cmin;
        g_s8_long.cos_mean[k] = csum / NP;
        g_s8_long.y_max[k] = ymax;
        CHECK_MSG(ymax > 1e-3, std::string(kv_cache_type_name(kt)) + " outputs too small to be meaningful: " + e2s(ymax));
        CHECK_MSG(e < 1e-3 * ymax, std::string(kv_cache_type_name(kt)) + " relative error vs quantized-KV FP64 " + e2s(e / ymax));
        CHECK_MSG(e < 1e-4, std::string(kv_cache_type_name(kt)) + " vs quantized-KV FP64 reference " + e2s(e));
    }
    CHECK_MSG(g_s8_long.cos_min[0] > 0.999999, "f32 cosine " + std::to_string(g_s8_long.cos_min[0]));
    CHECK_MSG(g_s8_long.cos_min[1] > 0.999, "f16 cosine vs unquantized " + std::to_string(g_s8_long.cos_min[1]));
    CHECK_MSG(g_s8_long.cos_min[2] > 0.99, "nvfp4 cosine vs unquantized " + std::to_string(g_s8_long.cos_min[2]));
    std::printf("    selection margin (min over %u positions): %s\n", T, e2s(g_s8_long.margin).c_str());
    for (KvCacheType kt : kAllKv) {
        const int k = int(kt);
        std::printf("    %-5s pos %u..%u: max |GPU - quantized-KV FP64| %s (max |y| %s), cosine vs unquantized FP64 "
                    "min %.7f mean %.7f\n",
                    kv_cache_type_name(kt), P_LO, P_HI, e2s(g_s8_long.err[k]).c_str(), e2s(g_s8_long.y_max[k]).c_str(),
                    g_s8_long.cos_min[k], g_s8_long.cos_mean[k]);
    }
}

// ===========================================================================
// 5. Full 4-layer engine + EngineSnapshot.
// ===========================================================================
static bool load_kv(Qwen4Engine& e, KvCacheType kt, std::string* err, uint32_t ubatch, uint32_t max_ctx) {
    EngineOptions o;
    o.max_ctx = max_ctx;
    o.max_ubatch = ubatch;
    o.kv_cache = kt;
    return e.load(g_unmerged_path, o, err);
}

static void test_s8_engine_snapshot() {
    ensure_synth_files();
    using namespace synth;
    const std::vector<int32_t> A = synth_prompt(13, 8001), B = synth_prompt(10, 8002), C = synth_prompt(6, 8003);
    const std::vector<int32_t> AB = cat(A, B);
    const uint64_t C_gdn = 2 * kNk * kDk + kNv * kDv;
    const uint64_t gdn = (kConvK - 1) * C_gdn + uint64_t(kNv) * kDv * kDk;
    const uint64_t ple = uint64_t(4 - 1) * 3 * kHD;
    std::string err;
    std::vector<float> l32;
    {
        Qwen4Engine e32;
        CHECK_MSG(load_kv(e32, KvCacheType::F32, &err, 13, 64), err);
        CHECK_MSG(e32.forward(AB, &l32, &err), err);
    }
    uint64_t fps[3] = {0, 0, 0};
    EngineSnapshot snaps[3];
    for (KvCacheType kt : kAllKv) {
        const std::string L = std::string(kv_cache_type_name(kt)) + ": ";
        Qwen4Engine ref;
        CHECK_MSG(load_kv(ref, kt, &err, 13, 64), L + err);
        std::vector<float> l_ref;
        CHECK_MSG(ref.forward(AB, &l_ref, &err), L + err);
        EngineSnapshot s_ref;
        CHECK_MSG(ref.save_snapshot(&s_ref, &err), L + err);
        fps[int(kt)] = ref.state_fingerprint();

        Qwen4Engine eng;
        CHECK_MSG(load_kv(eng, kt, &err, 13, 64), L + err);
        const uint64_t gpu0 = eng.allocated_bytes();
        std::vector<float> l;
        CHECK_MSG(eng.forward(A, &l, &err), L + err);
        EngineSnapshot snap;
        CHECK_MSG(eng.save_snapshot(&snap, &err), L + err);
        CHECK(snap.n_past == 13 && snap.fingerprint == eng.state_fingerprint());
        // Exact payload: FP32 GDN / PLE state + the live tail slots (13 % 4 = 1)
        // in data; compact K / V rows [0, 13) + 3 FP16 pooled blocks in kv_bytes.
        const uint64_t row = mtl::qsa_kv_row_bytes(kt, kKv, kHdim);
        const bool compact = kt != KvCacheType::F32;
        const uint64_t want_data = 3 * gdn + ple + (13 % kRatio) * kIdxD + (compact ? 0 : 2 * 13 * kKv * kHdim + 3 * kIdxD);
        const uint64_t want_kv = compact ? 2 * 13 * row + 3 * kIdxD * 2 : 0;
        CHECK_MSG(snap.data.size() == want_data, L + "data floats " + std::to_string(snap.data.size()));
        CHECK_MSG(snap.kv_bytes.size() == want_kv, L + "kv_bytes " + std::to_string(snap.kv_bytes.size()));
        CHECK_MSG(eng.snapshot_bytes() == snap.data.size() * 4 + snap.kv_bytes.size() + snap.history.size() * 4,
                  L + "snapshot_bytes");
        CHECK(snap.host_bytes() >= snap.data.size() * 4 + snap.kv_bytes.size());
        CHECK_MSG(eng.allocated_bytes() == gpu0, L + "snapshot allocated GPU memory");
        CHECK_MSG(eng.reset_state(&err) && eng.restore_snapshot(snap, &err), L + err);
        CHECK_MSG(eng.forward(B, &l, &err), L + err);
        CHECK_MSG(same_bits(l, l_ref), L + "forward(A+B) != forward(A) -> save -> reset -> restore -> forward(B)");
        // arena_bytes() covers the compact-mode temporaries (k_tmp, idx_chunk, idx_pool_tmp).
        CHECK_MSG(eng.context().arena_fallbacks() == 0 && ref.context().arena_fallbacks() == 0,
                  L + "arena fallbacks " + std::to_string(eng.context().arena_fallbacks()));
        EngineSnapshot s_eng;
        CHECK_MSG(eng.save_snapshot(&s_eng, &err), L + err);
        CHECK(same_bits(s_eng.data, s_ref.data) && s_eng.kv_bytes == s_ref.kv_bytes && s_eng.history == s_ref.history);
        // Restore over a longer dirty state in a larger engine (stale K/V rows,
        // pooled blocks and tail slots past n_past must be cleared).
        Qwen4Engine big;
        CHECK_MSG(load_kv(big, kt, &err, 13, 256), L + err);
        CHECK_MSG(big.forward(cat(AB, C), &l, &err) && big.restore_snapshot(snap, &err) && big.forward(B, &l, &err),
                  L + err);
        CHECK_MSG(same_bits(l, l_ref), L + "restore over a dirty longer state not bit-exact");
        EngineSnapshot s_big;
        CHECK_MSG(big.save_snapshot(&s_big, &err), L + err);
        CHECK(same_bits(s_big.data, s_ref.data) && s_big.kv_bytes == s_ref.kv_bytes);
        // Round trip at a block boundary (n_past 12: empty tail) and n_past 14 (two tail slots).
        for (uint32_t cut : {12u, 14u}) {
            Qwen4Engine a, b2;
            CHECK_MSG(load_kv(a, kt, &err, cut, 64) && load_kv(b2, kt, &err, cut, 64), L + err);
            std::vector<float> la, lb;
            const std::vector<int32_t> head(AB.begin(), AB.begin() + cut), rest(AB.begin() + cut, AB.end());
            CHECK_MSG(a.forward(AB, &la, &err), L + err);
            EngineSnapshot sc;
            CHECK_MSG(b2.forward(head, &lb, &err) && b2.save_snapshot(&sc, &err) && b2.reset_state(&err) &&
                          b2.restore_snapshot(sc, &err) && b2.forward(rest, &lb, &err),
                      L + err);
            CHECK_MSG(same_bits(la, lb), L + "round trip at n_past " + std::to_string(cut));
            CHECK(sc.data.size() == 3 * gdn + ple + (cut % kRatio) * kIdxD +
                                        (compact ? 0 : 2 * uint64_t(cut) * kKv * kHdim + (cut / kRatio) * kIdxD));
        }
        // Compact logits stay close to the F32 engine (sanity, not parity).
        if (compact) {
            double e = 0, mx = 0;
            for (size_t i = 0; i < l_ref.size(); ++i) {
                e = std::max(e, std::fabs(double(l_ref[i]) - l32[i]));
                mx = std::max(mx, std::fabs(double(l32[i])));
            }
            CHECK_MSG(std::isfinite(e) && e < 0.25 * mx, L + "logits drifted from F32: " + e2s(e));
        }
        snaps[int(kt)] = snap;
    }
    // Fingerprints differ per KV mode; cross-type restores fail closed.
    CHECK(fps[0] != fps[1] && fps[0] != fps[2] && fps[1] != fps[2]);
    Qwen4Engine nv;
    CHECK_MSG(load_kv(nv, KvCacheType::NVFP4, &err, 13, 64), err);
    std::vector<float> l;
    CHECK_MSG(nv.forward(A, &l, &err), err);
    EngineSnapshot before;
    CHECK_MSG(nv.save_snapshot(&before, &err), err);
    for (int src : {0, 1}) {
        err.clear();
        CHECK_MSG(!nv.restore_snapshot(snaps[src], &err) && err.find("different model or layout") != std::string::npos,
                  std::string(kv_cache_type_name(kAllKv[src])) + " -> nvfp4 restore must fail closed: " + err);
    }
    CHECK(nv.n_past() == 13);
    EngineSnapshot after;
    CHECK_MSG(nv.save_snapshot(&after, &err), err);
    CHECK_MSG(after.kv_bytes == before.kv_bytes && same_bits(after.data, before.data), "failed restore touched state");
    // A malformed compact payload fails closed too.
    EngineSnapshot bad = snaps[2];
    bad.kv_bytes.pop_back();
    CHECK(!nv.restore_snapshot(bad, &err) && err.find("compact KV bytes") != std::string::npos);
    bad = snaps[2];
    bad.data.push_back(0.0f);
    CHECK(!nv.restore_snapshot(bad, &err) && err.find("state floats") != std::string::npos);
    CHECK_MSG(nv.restore_snapshot(snaps[2], &err), err);
    // clear() frees kv_bytes.
    EngineSnapshot c2 = snaps[2];
    c2.clear();
    CHECK(c2.empty() && c2.host_bytes() == 0 && c2.kv_bytes.capacity() == 0);
    // An unknown kv_cache value fails closed at load.
    EngineOptions o;
    o.kv_cache = static_cast<KvCacheType>(4);
    Qwen4Engine z;
    CHECK(!z.load(g_unmerged_path, o, &err) && err.find("kv_cache") != std::string::npos);
}

// ===========================================================================
// 6. Measured GPU RAM: 10 real-dim QSA caches.
// ===========================================================================
static constexpr double kMiB = 1048576.0;
struct RamStats {
    uint64_t f32_32k = 0, f16_32k = 0, nv_32k = 0, nv_128k = 0, legacy_f32_32k = 0;
} g_s8_ram;

static uint64_t measure_qsa_layers(KvCacheType kt, uint32_t max_ctx, bool legacy_idx_raw) {
    mtl::QsaDims d;
    d.n_embd = 2048;
    d.n_head = 16;
    d.n_kv = 2;
    d.head_dim = 256;
    d.rope_dim = 64;
    d.rope_base = 10000000.0f;
    d.max_ctx = max_ctx;
    d.idx_n_head = 4;
    d.idx_dim = 128;
    d.idx_rope_dim = 64;
    d.ratio = 4;
    d.top_k = 2048;
    d.kv_type = kt;
    const uint64_t before = g_ctx->allocated_bytes();
    std::vector<mtl::QsaCache> caches(10);
    std::vector<MetalBuffer> legacy(10);
    std::string err;
    for (auto& c : caches) CHECK_MSG(c.init(*g_ctx, d, &err), err);
    // The Slice 7 F32 layout additionally held a full-context raw indexer key
    // cache [max_ctx, idx_dim] per layer (what the tail ring replaced).
    if (legacy_idx_raw) {
        for (auto& b : legacy) CHECK_MSG(g_ctx->alloc(uint64_t(max_ctx) * d.idx_dim * 4, &b, &err), err);
    }
    const uint64_t used = g_ctx->allocated_bytes() - before;
    for (auto& c : caches) c.release();
    for (auto& b : legacy) b.release();
    CHECK(g_ctx->allocated_bytes() == before);
    return used;
}

static void test_s8_gpu_ram() {
    RamStats& s = g_s8_ram;
    s.f32_32k = measure_qsa_layers(KvCacheType::F32, 32768, false);
    s.legacy_f32_32k = measure_qsa_layers(KvCacheType::F32, 32768, true);
    s.f16_32k = measure_qsa_layers(KvCacheType::F16, 32768, false);
    s.nv_32k = measure_qsa_layers(KvCacheType::NVFP4, 32768, false);
    s.nv_128k = measure_qsa_layers(KvCacheType::NVFP4, 131072, false);
    const double f32 = s.f32_32k / kMiB, legacy = s.legacy_f32_32k / kMiB, f16 = s.f16_32k / kMiB,
                 nv = s.nv_32k / kMiB, nv128 = s.nv_128k / kMiB;
    std::printf("    10 QSA layers @32K: Slice 7 F32 (with idx_raw) %.2f MiB, F32 + ring %.2f MiB, F16 %.2f MiB, "
                "NVFP4 %.2f MiB; NVFP4 @128K %.2f MiB\n",
                legacy, f32, f16, nv, nv128);
    std::printf("    ratios vs Slice 7 F32: F16 %.3fx, NVFP4 %.3fx; vs F32 + ring: F16 %.3fx, NVFP4 %.3fx\n",
                legacy / f16, legacy / nv, f32 / f16, f32 / nv);
    CHECK_MSG(f16 < 700.0, "F16 @32K " + std::to_string(f16) + " MiB");
    CHECK_MSG(nv < 250.0, "NVFP4 @32K " + std::to_string(nv) + " MiB");
    CHECK_MSG(nv128 < 900.0, "NVFP4 @128K " + std::to_string(nv128) + " MiB");
    CHECK_MSG(legacy / f16 > 2.1, "F16 vs Slice 7 F32 ratio " + std::to_string(legacy / f16));
    CHECK_MSG(legacy / nv > 6.0, "NVFP4 vs Slice 7 F32 ratio " + std::to_string(legacy / nv));
    // Against the new (ring-buffer) F32 layout the storage ratios are 2x / 6x
    // up to the fixed-size buffers.
    CHECK_MSG(f32 / f16 > 1.99 && f32 / nv > 5.95, "ratios vs F32 + ring");
    // The ring saved 16 MiB per layer at 32K.
    CHECK(s.legacy_f32_32k - s.f32_32k >= 10ull * (32768ull * 128 * 4 - 4 * 128 * 4));
}

// ===========================================================================
// 7. CLI --kv-cache and /health.
// ===========================================================================
static std::string s8_http_get(uint16_t port, const std::string& path) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    timeval tv{};
    tv.tv_sec = 30;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::string raw;
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
        const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        if (::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size())) {
            char buf[4096];
            for (;;) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                raw.append(buf, static_cast<size_t>(n));
            }
        }
    }
    ::close(fd);
    const size_t he = raw.find("\r\n\r\n");
    return he == std::string::npos ? "" : raw.substr(he + 4);
}

static void test_s8_cli_health() {
    CHECK_MSG(!g_bin.empty(), "test_slice8 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    ensure_synth_files();
    const std::string base = "'" + g_bin + "' --model '" + g_unmerged_path + "' --max-ctx 64 --prompt hi --raw --temp 0 --max-tokens 2";
    std::string out, eo;
    for (const char* t : {"f32", "f16", "nvfp4"}) {
        const int rc = run_cmd(base + " --kv-cache " + t, &out, &eo);
        CHECK_MSG(rc == 0 && eo.find(std::string("kv_cache ") + t + ")") != std::string::npos, t + std::string(": ") + eo);
    }
    int rc = run_cmd(base, &out, &eo);
    CHECK_MSG(rc == 0 && eo.find("kv_cache f32)") != std::string::npos, "default kv_cache: " + eo);
    for (const char* badv : {"q8_0", "F16", "fp4", "''"}) {
        rc = run_cmd(base + " --kv-cache " + badv, &out, &eo);
        CHECK_MSG(rc == 2 && eo.find("--kv-cache") != std::string::npos && out.empty(),
                  std::string("--kv-cache ") + badv + " rc " + std::to_string(rc) + ": " + eo);
    }
    rc = run_cmd("'" + g_bin + "' --model '" + g_unmerged_path + "' --prompt hi --kv-cache", &out, &eo);
    CHECK_MSG(rc == 2 && eo.find("--kv-cache") != std::string::npos, "missing value: " + eo);
    rc = run_cmd("'" + g_bin + "' --help", &out, &eo);
    CHECK(rc == 0 && out.find("--kv-cache") != std::string::npos);

    // /health reports the configured kv_cache; the serve / load log lines name it.
    for (KvCacheType kt : kAllKv) {
        std::mutex mu;
        std::string log;
        ServerOptions so;
        so.model_path = g_unmerged_path;
        so.port = 0;
        so.engine.max_ctx = 64;
        so.engine.kv_cache = kt;
        so.lazy_load = kt == KvCacheType::F16;  // one lazy server: /health must not need the engine
        so.log = [&](const std::string& l) {
            std::lock_guard<std::mutex> lk(mu);
            log += l + "\n";
        };
        Server srv(so);
        std::string err;
        CHECK_MSG(srv.start(&err), err);
        const std::string body = s8_http_get(srv.bound_port(), "/health");
        json::Value v;
        CHECK_MSG(json::parse(body, &v, nullptr), body);
        const json::Value* kc = v.find("kv_cache");
        CHECK_MSG(kc && kc->is_string() && kc->as_string() == kv_cache_type_name(kt), body);
        srv.stop();
        std::lock_guard<std::mutex> lk(mu);
        const std::string want = std::string("kv_cache ") + kv_cache_type_name(kt);
        CHECK_MSG(log.find("serve: listening") != std::string::npos && log.find(want + ")") != std::string::npos, log);
        if (!so.lazy_load) CHECK_MSG(log.find("load: ") != std::string::npos, log);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice8\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice8_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();
        run_test("types: KvCacheType names / parse / bytes, FP16 + E2M1 reference", test_s8_types_host);
        if (!MetalContext::device_available()) {
            std::printf("test_slice8: no Metal device (GPU checks skipped; %d host checks %s)\n", g_checks,
                        g_failures ? "FAILED" : "passed");
            ::rmdir(g_tmpdir.c_str());
            return g_failures ? 1 : 0;
        }
        MetalContext ctx;
        std::string err;
        if (!ctx.init(&err)) {
            std::fprintf(stderr, "test_slice8: Metal init failed: %s\n", err.c_str());
            return 1;
        }
        g_ctx = &ctx;
        std::printf("  device: %s\n", ctx.device_name().c_str());
        run_test("1 inventory: pinned lists unchanged + 5 KV kernels", test_s8_inventory);
        run_test("2 ring: idx_tail O(1) bytes at max_ctx 64 / 32768", test_s8_ring_alloc);
        run_test("2 ring: 1/3/5/7 chunked == steps == FP64 (masks exact)", test_s8_ring_parity);
        run_test("3 pack: kv_pack f16 / nvfp4 bit-exact vs CPU", test_s8_pack_bits);
        run_test("3 attn: f16 / nvfp4 vs quantized-KV FP64, hd 64..512", test_s8_attn_kernels);
        run_test("3 attn: NaN propagation + masked NaN never leaks", test_s8_attn_nan);
        run_test("3 fail-closed: nvfp4 head_dim % 16, kv type mismatch", test_s8_fail_closed);
        run_test("4 long: top-2048 sparse parity pos 2100..4100", test_s8_long_context);
        run_test("5 engine: f16 / nvfp4 snapshots exact, cross-type closed", test_s8_engine_snapshot);
        run_test("6 ram: 10 real-dim QSA layers @32K / @128K", test_s8_gpu_ram);
        run_test("7 cli: --kv-cache + /health kv_cache", test_s8_cli_health);
        g_ctx = nullptr;
        for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
        ::rmdir(g_tmpdir.c_str());
        if (g_failures) {
            std::printf("test_slice8: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice8: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
