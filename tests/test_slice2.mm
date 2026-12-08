// Slice 2 Metal-vs-CPU parity suite: runtime shader compilation, bit-exact
// in-register dequantizers, quantized GEMV/GEMM (11 formats), indexed MoE
// mul_mat_id, router top-k, full 256-expert MoE + shared expert,
// Hyper-Connections, Layer-2 PLE vs ple_layer_forward, and the Zero-RAM
// Engram / max_gpu_bytes / min_free_ram_bytes guardrails.
//
// Self-contained: every fixture is generated here (no network, no weights).
// Skips GPU checks only when MTLCreateSystemDefaultDevice() returns nil.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "dequant.hpp"
#include "engram.hpp"
#include "gguf.hpp"
#include "metal_ctx.hpp"
#include "metal_ops.hpp"
#include "metal_shaders.hpp"

using namespace q4m;

// ---------------------------------------------------------------------------
// Minimal test harness
// ---------------------------------------------------------------------------
static int g_checks = 0, g_failures = 0;
static const char* g_current = "";

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failures;                                                                        \
            std::fprintf(stderr, "FAIL [%s] %s:%d: %s\n", g_current, __FILE__, __LINE__, #cond); \
        }                                                                                        \
    } while (0)

#define CHECK_MSG(cond, msg)                                                                     \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failures;                                                                        \
            std::fprintf(stderr, "FAIL [%s] %s:%d: %s (%s)\n", g_current, __FILE__, __LINE__, #cond, \
                         std::string(msg).c_str());                                              \
        }                                                                                        \
    } while (0)

static void run_test(const char* name, const std::function<void()>& fn) {
    g_current = name;
    const int before = g_failures;
    @autoreleasepool {
        fn();
    }
    std::printf("  %-52s %s\n", name, g_failures == before ? "ok" : "FAILED");
}

// Deterministic PRNG (splitmix64).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t u32(uint32_t n) { return static_cast<uint32_t>(next() % n); }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) / 9007199254740992.0);
    }
};

static MetalContext* g_ctx = nullptr;

static std::string g_tmpdir;
static std::vector<std::string> g_tmpfiles;

static std::string tmp_path(const std::string& name) {
    std::string p = g_tmpdir + "/" + name;
    g_tmpfiles.push_back(p);
    return p;
}

static bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), f) == data.size();
    return std::fclose(f) == 0 && ok;
}

// ---------------------------------------------------------------------------
// Buffers + numeric helpers
// ---------------------------------------------------------------------------
static MetalBuffer up_bytes(const void* p, size_t n) {
    MetalBuffer b;
    std::string err;
    if (!g_ctx->upload(p, n, &b, &err)) std::fprintf(stderr, "upload failed: %s\n", err.c_str());
    return b;
}
static MetalBuffer up_f32(const std::vector<float>& v) { return up_bytes(v.data(), v.size() * sizeof(float)); }
static MetalBuffer up_u8(const std::vector<uint8_t>& v) { return up_bytes(v.data(), v.size()); }
static MetalBuffer up_u32(const std::vector<uint32_t>& v) { return up_bytes(v.data(), v.size() * sizeof(uint32_t)); }
static MetalBuffer zeros(size_t n_floats) {
    MetalBuffer b;
    std::string err;
    if (!g_ctx->alloc(n_floats * sizeof(float), &b, &err)) std::fprintf(stderr, "alloc failed: %s\n", err.c_str());
    return b;
}
static std::vector<float> rd_f32(const MetalBuffer& b, size_t n) {
    std::vector<float> v(n);
    std::memcpy(v.data(), b.data(), n * sizeof(float));
    return v;
}
static std::vector<uint32_t> rd_u32(const MetalBuffer& b, size_t n) {
    std::vector<uint32_t> v(n);
    std::memcpy(v.data(), b.data(), n * sizeof(uint32_t));
    return v;
}

// Max |a - b|; a non-finite GPU value counts as +inf.
static double max_abs_err(const std::vector<float>& gpu, const std::vector<double>& ref) {
    if (gpu.size() != ref.size()) return INFINITY;
    double m = 0.0;
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (!std::isfinite(gpu[i])) return INFINITY;
        m = std::max(m, std::fabs(static_cast<double>(gpu[i]) - ref[i]));
    }
    return m;
}
static double max_abs_err(const std::vector<float>& gpu, const std::vector<float>& ref) {
    std::vector<double> r(ref.begin(), ref.end());
    return max_abs_err(gpu, r);
}
static std::string errs(double e) { return "max_abs_err=" + std::to_string(e); }

static std::vector<float> rand_f32(Rng& r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = r.uniform(lo, hi);
    return v;
}

static double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// ---------------------------------------------------------------------------
// Quantized weight synthesis
// ---------------------------------------------------------------------------
static const GGMLType kTypes[11] = {GGMLType::F32,  GGMLType::F16,  GGMLType::BF16,   GGMLType::Q4_0,
                                    GGMLType::Q5_0, GGMLType::Q8_0, GGMLType::Q4_K,   GGMLType::Q5_K,
                                    GGMLType::Q6_K, GGMLType::IQ4_NL, GGMLType::IQ4_XS};

static uint32_t block_elems(GGMLType t) { return ggml_type_traits(static_cast<uint32_t>(t))->block_size; }
static uint32_t block_bytes(GGMLType t) { return ggml_type_traits(static_cast<uint32_t>(t))->type_size; }

static void put16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>(v >> 8);
}

// Random binary16 with biased exponent field in [e_lo, e_hi] (0 = subnormal),
// never inf/NaN.
static uint16_t rand_f16(Rng& r, int e_lo, int e_hi, bool rand_sign) {
    e_lo = std::max(0, e_lo);
    e_hi = std::min(30, std::max(e_lo, e_hi));
    const uint16_t e = static_cast<uint16_t>(e_lo + static_cast<int>(r.u32(static_cast<uint32_t>(e_hi - e_lo + 1))));
    uint16_t m = static_cast<uint16_t>(r.u32(1024));
    if (e == 0 && m == 0) m = 1;  // subnormal, not zero
    const uint16_t s = rand_sign && (r.next() & 1) ? 0x8000 : 0;
    return static_cast<uint16_t>(s | (e << 10) | m);
}

// Scale exponent ranges per format chosen so dequantized elements are O(1)
// (before `shift`, which lowers every exponent to shrink magnitudes).
// wide = true spans subnormal..large scales for the bit-exact test.
static std::vector<uint8_t> make_weights(GGMLType t, uint32_t in_dim, uint32_t rows, Rng& r, bool wide, int shift = 0) {
    uint64_t rb = 0;
    if (!ggml_row_bytes(t, in_dim, &rb)) return {};
    std::vector<uint8_t> w(static_cast<size_t>(rb) * rows);
    for (auto& b : w) b = static_cast<uint8_t>(r.next());
    const size_t n_el = static_cast<size_t>(in_dim) * rows;
    auto sc = [&](uint8_t* p, int lo, int hi) {
        if (wide) {
            lo = 0;
            hi = 20;
        }
        put16(p, rand_f16(r, lo - shift, hi - shift, true));
    };
    switch (t) {
        case GGMLType::F32: {
            auto* f = reinterpret_cast<float*>(w.data());
            for (size_t i = 0; i < n_el; ++i) f[i] = r.uniform(-1.0f, 1.0f) * std::ldexp(1.0f, -shift);
            break;
        }
        case GGMLType::F16:
            for (size_t i = 0; i < n_el; ++i) put16(&w[2 * i], rand_f16(r, wide ? 0 : 0, wide ? 30 : 14 - shift, true));
            break;
        case GGMLType::BF16:
            for (size_t i = 0; i < n_el; ++i) {
                const uint16_t e = static_cast<uint16_t>((wide ? 1 : 100 - shift) + r.u32(wide ? 250 : 27));
                const uint16_t bits = static_cast<uint16_t>(((r.next() & 1) ? 0x8000 : 0) | (e << 7) | r.u32(128));
                put16(&w[2 * i], bits);
            }
            break;
        default: {
            const uint32_t bb = block_bytes(t);
            for (size_t off = 0; off < w.size(); off += bb) {
                uint8_t* b = &w[off];
                switch (t) {
                    case GGMLType::Q4_0: sc(b, 10, 12); break;
                    case GGMLType::Q5_0: sc(b, 9, 11); break;
                    case GGMLType::Q8_0: sc(b, 5, 7); break;
                    case GGMLType::IQ4_NL: sc(b, 5, 7); break;
                    case GGMLType::Q4_K:
                        sc(b, 3, 5);
                        sc(b + 2, 3, 5);
                        break;
                    case GGMLType::Q5_K:
                        sc(b, 2, 4);
                        sc(b + 2, 2, 4);
                        break;
                    case GGMLType::Q6_K: sc(b + 208, 1, 3); break;
                    case GGMLType::IQ4_XS: sc(b, 1, 3); break;
                    default: break;
                }
            }
            break;
        }
    }
    return w;
}

// Dequantized FP32 rows via the Slice 1 golden reference.
static std::vector<float> deq_rows(GGMLType t, const std::vector<uint8_t>& w, uint32_t in_dim, uint32_t rows) {
    uint64_t rb = 0;
    ggml_row_bytes(t, in_dim, &rb);
    std::vector<float> out(static_cast<size_t>(in_dim) * rows);
    for (uint32_t r = 0; r < rows; ++r) {
        std::string err;
        if (!dequant_row(t, w.data() + r * rb, out.data() + static_cast<size_t>(r) * in_dim, in_dim, &err)) {
            std::fprintf(stderr, "dequant_row failed: %s\n", err.c_str());
        }
    }
    return out;
}

// y[t * out + o] = sum_i Wd[o * in + i] * x[t * in + i]  (FP64)
static std::vector<double> ref_matmul(const std::vector<float>& wd, const std::vector<float>& x, uint32_t in_dim,
                                      uint32_t out_dim, uint32_t T) {
    std::vector<double> y(static_cast<size_t>(out_dim) * T);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            const float* wr = wd.data() + static_cast<size_t>(o) * in_dim;
            const float* xr = x.data() + static_cast<size_t>(t) * in_dim;
            for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(wr[i]) * static_cast<double>(xr[i]);
            y[static_cast<size_t>(t) * out_dim + o] = acc;
        }
    return y;
}

// ===========================================================================
// 1. Runtime
// ===========================================================================
static void test_runtime_init() {
    CHECK(g_ctx->initialized());
    CHECK(!g_ctx->device_name().empty());
    for (const auto& k : metal_kernel_names()) CHECK_MSG(g_ctx->has_kernel(k), k);
    CHECK(metal_kernel_names().size() == 11 * 3 + 14);
    CHECK(!g_ctx->has_kernel("no_such_kernel"));
    for (GGMLType t : kTypes) CHECK(mtl::mul_mat_supported(t) && dequant_supported(t));
    CHECK(!mtl::mul_mat_supported(GGMLType::Q4_1) && !mtl::mul_mat_supported(GGMLType::Q2_K));
    // The library is compiled from source at runtime (no metallib on disk).
    CHECK(metal_shader_source().find("#include <metal_stdlib>") != std::string::npos);
    CHECK(metal_shader_source().find("fp contract(off)") != std::string::npos);
    std::string err;
    CHECK(!g_ctx->init(&err) && err.find("already initialized") != std::string::npos);
}

static void test_command_status() {
    std::string err;
    CHECK(metal_command_status_ok(4, "", &err));
    CHECK(!metal_command_status_ok(5, "GPU page fault", &err) && err.find("GPU page fault") != std::string::npos &&
          err.find("error") != std::string::npos);
    CHECK(!metal_command_status_ok(2, "", &err) && err.find("committed") != std::string::npos);
    CHECK(!metal_command_status_ok(0, "", &err));
    CHECK(!metal_command_status_ok(99, "", &err));
}

static void test_batch_errors() {
    std::string err;
    MetalBuffer a = zeros(16), b = zeros(16);
    // Encode / end outside a batch.
    CHECK(!mtl::silu(*g_ctx, a, 16, b, &err) && err.find("outside a batch") != std::string::npos);
    CHECK(!g_ctx->end_batch_and_wait(&err));
    // Nested begin.
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!g_ctx->begin_batch(&err));
    CHECK(g_ctx->end_batch_and_wait(&err));  // empty batch completes
    // Unknown kernel poisons the batch; nothing is committed.
    static_cast<float*>(b.data())[0] = 42.0f;
    std::vector<float> ones(16, 1.0f);
    std::memcpy(a.data(), ones.data(), 64);
    CHECK(g_ctx->begin_batch(&err));
    CHECK(mtl::scale(*g_ctx, a, 3.0f, 16, b, &err));
    CHECK(!g_ctx->encode("no_such_kernel", {a}, nullptr, 0, MetalGrid{}, MetalGrid{}, &err));
    CHECK(!g_ctx->end_batch_and_wait(&err) && err.find("no_such_kernel") != std::string::npos);
    CHECK(static_cast<float*>(b.data())[0] == 42.0f);  // scale never ran
    // Host-side size validation poisons the batch too.
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::vec_add(*g_ctx, a, b, 17, b, &err) && err.find("too small") != std::string::npos);
    CHECK(!mtl::silu(*g_ctx, a, 16, b, &err));  // poisoned: later ops refuse
    CHECK(!g_ctx->end_batch_and_wait(&err));
    // Misaligned offset / offset past end / unbound / zero n.
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::silu(*g_ctx, MetalBinding(a, 2), 4, b, &err));
    g_ctx->abort_batch();
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::silu(*g_ctx, MetalBinding(a, 64), 1, b, &err));
    g_ctx->abort_batch();
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::silu(*g_ctx, MetalBinding(), 1, b, &err));
    g_ctx->abort_batch();
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::silu(*g_ctx, a, 0, b, &err));
    g_ctx->abort_batch();
    // Unsupported weight type and non-block-multiple in_dim fail closed.
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::mul_mat(*g_ctx, GGMLType::Q4_1, a, 32, 1, a, 1, b, &err));
    g_ctx->abort_batch();
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::mul_mat(*g_ctx, GGMLType::Q8_0, a, 33, 1, a, 1, b, &err) && err.find("blocks") != std::string::npos);
    g_ctx->abort_batch();
    // Router bounds.
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::moe_router_topk(*g_ctx, a, 4, 1, 5, b, b, &err));
    g_ctx->abort_batch();
    // A clean batch afterwards works and produces results.
    CHECK(g_ctx->begin_batch(&err));
    CHECK(mtl::scale(*g_ctx, a, 3.0f, 16, b, &err));
    CHECK_MSG(g_ctx->end_batch_and_wait(&err), err);
    CHECK(static_cast<float*>(b.data())[15] == 3.0f);
    // alloc_scratch requires a batch.
    const MetalBuffer* s = nullptr;
    CHECK(!g_ctx->alloc_scratch(64, &s, &err) && s == nullptr);
    // Buffers from another context are rejected.
    MetalContext other;
    CHECK_MSG(other.init(&err), err);
    MetalBuffer foreign;
    CHECK(other.alloc(64, &foreign, &err));
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::silu(*g_ctx, foreign, 16, b, &err) && err.find("another context") != std::string::npos);
    g_ctx->abort_batch();
}

// ===========================================================================
// 2. Dequant + GEMV / GEMM
// ===========================================================================
static void test_dequant_bit_exact() {
    for (GGMLType t : kTypes) {
        const uint32_t be = block_elems(t);
        for (uint32_t in_dim : {be == 1 ? 1037u : be * 7, be == 1 ? 16u : be}) {
            const uint32_t rows = 9;
            Rng r(1000 + static_cast<uint64_t>(t) * 31 + in_dim);
            const auto w = make_weights(t, in_dim, rows, r, true);
            const auto ref = deq_rows(t, w, in_dim, rows);
            MetalBuffer wb = up_u8(w), ob = zeros(ref.size());
            std::string err;
            const bool ok = g_ctx->run_batch([&] { return mtl::dequantize_rows(*g_ctx, t, wb, in_dim, rows, ob, &err); },
                                             &err);
            CHECK_MSG(ok, err);
            const auto got = rd_f32(ob, ref.size());
            size_t mism = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                uint32_t a, b;
                std::memcpy(&a, &got[i], 4);
                std::memcpy(&b, &ref[i], 4);
                mism += a != b;
            }
            CHECK_MSG(mism == 0, std::string(ggml_type_name(t)) + " in_dim " + std::to_string(in_dim) + ": " +
                                     std::to_string(mism) + " bit mismatches");
        }
    }
}

static void check_mul_mat(GGMLType t, uint32_t in_dim, uint32_t out_dim, uint64_t seed) {
    Rng r(seed);
    const auto w = make_weights(t, in_dim, out_dim, r, false);
    const auto wd = deq_rows(t, w, in_dim, out_dim);
    MetalBuffer wb = up_u8(w);
    for (uint32_t T : {1u, 5u, 13u}) {
        const auto x = rand_f32(r, static_cast<size_t>(in_dim) * T, -1.0f, 1.0f);
        const auto ref = ref_matmul(wd, x, in_dim, out_dim, T);
        // Guard bands: NaN after x (any read past in_dim * T poisons the
        // result) and a sentinel after y (any write past out_dim * T shows).
        std::vector<float> xg = x, yg(ref.size() + 16, 12345.0f);
        xg.insert(xg.end(), 16, NAN);
        MetalBuffer xb = up_f32(xg), yb = up_f32(yg);
        std::string err;
        const bool ok = g_ctx->run_batch([&] { return mtl::mul_mat(*g_ctx, t, wb, in_dim, out_dim, xb, T, yb, &err); },
                                         &err);
        CHECK_MSG(ok, err);
        const auto tail = rd_f32(yb, yg.size());
        CHECK(std::all_of(tail.begin() + static_cast<ptrdiff_t>(ref.size()), tail.end(),
                          [](float v) { return v == 12345.0f; }));
        const double e = max_abs_err(rd_f32(yb, ref.size()), ref);
        CHECK_MSG(e <= 1e-3, std::string(ggml_type_name(t)) + " in " + std::to_string(in_dim) + " out " +
                                 std::to_string(out_dim) + " T " + std::to_string(T) + " " + errs(e));
    }
}

static void test_mul_mat_all_types() {
    for (GGMLType t : kTypes) {
        const uint32_t be = block_elems(t);
        // Non-aligned shapes: odd out_dim (not a multiple of the 2 rows per
        // threadgroup), chunk counts not a multiple of 32 lanes, a single
        // block, and (float types) in_dim not a multiple of 16.
        if (be == 1) {
            check_mul_mat(t, 1037, 67, 11);
            check_mul_mat(t, 7, 3, 12);
        } else {
            check_mul_mat(t, be * (be == 32 ? 37u : 5u), 67, 13);
            check_mul_mat(t, be, 3, 14);
        }
        check_mul_mat(t, 2048, 129, 15);  // real n_embd
    }
}

static void test_mul_mat_offsets_and_gguf_layout() {
    // Weights bound at a non-zero offset inside a larger buffer (as when
    // tensors share an upload) and T crossing the 8-token GEMM tile.
    const GGMLType t = GGMLType::Q6_K;
    const uint32_t in_dim = 512, out_dim = 33, T = 17;
    Rng r(77);
    std::vector<uint8_t> pad(256, 0xAB);
    const auto w = make_weights(t, in_dim, out_dim, r, false);
    std::vector<uint8_t> all = pad;
    all.insert(all.end(), w.begin(), w.end());
    const auto wd = deq_rows(t, w, in_dim, out_dim);
    const auto x = rand_f32(r, static_cast<size_t>(in_dim) * T, -1, 1);
    const auto ref = ref_matmul(wd, x, in_dim, out_dim, T);
    MetalBuffer wb = up_u8(all), xb = up_f32(x), yb = zeros(ref.size());
    std::string err;
    CHECK_MSG(g_ctx->run_batch(
                  [&] { return mtl::mul_mat(*g_ctx, t, MetalBinding(wb, pad.size()), in_dim, out_dim, xb, T, yb, &err); },
                  &err),
              err);
    const double e = max_abs_err(rd_f32(yb, ref.size()), ref);
    CHECK_MSG(e <= 1e-3, errs(e));
}

// Grids wider than 65535 threadgroups in x (output head: 248320 rows) and in
// y (mul_mat_id: k * T = 72000 pairs).
static void test_large_grids() {
    Rng r(8080);
    {
        const uint32_t in_dim = 16, out_dim = 248320;
        const auto w = make_weights(GGMLType::F16, in_dim, out_dim, r, false);
        const auto x = rand_f32(r, in_dim, -1, 1);
        const auto ref = ref_matmul(deq_rows(GGMLType::F16, w, in_dim, out_dim), x, in_dim, out_dim, 1);
        MetalBuffer wb = up_u8(w), xb = up_f32(x), yb = zeros(out_dim);
        std::string err;
        CHECK_MSG(g_ctx->run_batch(
                      [&] { return mtl::mul_mat(*g_ctx, GGMLType::F16, wb, in_dim, out_dim, xb, 1, yb, &err); }, &err),
                  err);
        const double e = max_abs_err(rd_f32(yb, out_dim), ref);
        CHECK_MSG(e <= 1e-3, "head " + errs(e));
    }
    {
        const uint32_t in_dim = 32, out_dim = 3, n_expert = 4, k = 8, T = 9000;
        const auto w = make_weights(GGMLType::Q8_0, in_dim, out_dim * n_expert, r, false);
        const auto wd = deq_rows(GGMLType::Q8_0, w, in_dim, out_dim * n_expert);
        std::vector<uint32_t> ids(static_cast<size_t>(k) * T);
        for (auto& id : ids) id = r.u32(n_expert);
        const auto x = rand_f32(r, static_cast<size_t>(in_dim) * T, -1, 1);
        std::vector<double> ref(static_cast<size_t>(out_dim) * k * T);
        for (size_t pair = 0; pair < ids.size(); ++pair)
            for (uint32_t o = 0; o < out_dim; ++o) {
                double acc = 0;
                for (uint32_t i = 0; i < in_dim; ++i)
                    acc += static_cast<double>(wd[(ids[pair] * out_dim + o) * in_dim + i]) * x[(pair / k) * in_dim + i];
                ref[pair * out_dim + o] = acc;
            }
        MetalBuffer wb = up_u8(w), ib = up_u32(ids), xb = up_f32(x), yb = zeros(ref.size());
        std::string err;
        CHECK_MSG(g_ctx->run_batch(
                      [&] {
                          return mtl::mul_mat_id(*g_ctx, GGMLType::Q8_0, wb, in_dim, out_dim, n_expert, ib, k, xb, true, T,
                                                 yb, &err);
                      },
                      &err),
                  err);
        const double e = max_abs_err(rd_f32(yb, ref.size()), ref);
        CHECK_MSG(e <= 1e-3, "mul_mat_id pairs " + errs(e));
    }
}

// ===========================================================================
// 3. MoE
// ===========================================================================
static void test_mul_mat_id() {
    for (GGMLType t : kTypes) {
        const uint32_t be = block_elems(t);
        const uint32_t in_dim = be == 1 ? 40 : (be == 32 ? 96 : 256), out_dim = 37, n_expert = 16, k = 4, T = 3;
        Rng r(500 + static_cast<uint64_t>(t));
        const auto w = make_weights(t, in_dim, out_dim * n_expert, r, false);
        const auto wd = deq_rows(t, w, in_dim, out_dim * n_expert);
        std::vector<uint32_t> ids(k * T);
        for (auto& id : ids) id = r.u32(n_expert);
        ids[1] = ids[0];  // repeated expert within a token is still exact
        MetalBuffer wb = up_u8(w), idb = up_u32(ids);
        for (bool bcast : {true, false}) {
            const size_t nx = static_cast<size_t>(in_dim) * (bcast ? T : k * T);
            const auto x = rand_f32(r, nx, -1, 1);
            std::vector<double> ref(static_cast<size_t>(out_dim) * k * T);
            for (uint32_t tt = 0; tt < T; ++tt)
                for (uint32_t j = 0; j < k; ++j) {
                    const uint32_t pair = tt * k + j, e = ids[pair];
                    const float* xp = x.data() + static_cast<size_t>(bcast ? tt : pair) * in_dim;
                    for (uint32_t o = 0; o < out_dim; ++o) {
                        const float* wr = wd.data() + (static_cast<size_t>(e) * out_dim + o) * in_dim;
                        double acc = 0;
                        for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(wr[i]) * xp[i];
                        ref[static_cast<size_t>(pair) * out_dim + o] = acc;
                    }
                }
            MetalBuffer xb = up_f32(x), yb = zeros(ref.size());
            std::string err;
            CHECK_MSG(g_ctx->run_batch(
                          [&] {
                              return mtl::mul_mat_id(*g_ctx, t, wb, in_dim, out_dim, n_expert, idb, k, xb, bcast, T, yb,
                                                     &err);
                          },
                          &err),
                      err);
            const double e = max_abs_err(rd_f32(yb, ref.size()), ref);
            CHECK_MSG(e <= 1e-3, std::string(ggml_type_name(t)) + (bcast ? " broadcast " : " per-expert ") + errs(e));
        }
    }
    // An out-of-range expert id yields NaN for that slot only (never reads
    // past the expert tensor); other slots stay exact.
    const GGMLType t = GGMLType::Q4_K;
    const uint32_t in_dim = 256, out_dim = 5, n_expert = 3, k = 2, T = 1;
    Rng r(9);
    const auto w = make_weights(t, in_dim, out_dim * n_expert, r, false);
    const auto wd = deq_rows(t, w, in_dim, out_dim * n_expert);
    const auto x = rand_f32(r, in_dim, -1, 1);
    MetalBuffer wb = up_u8(w), idb = up_u32({2, 3}), xb = up_f32(x), yb = zeros(out_dim * k);
    std::string err;
    CHECK_MSG(g_ctx->run_batch(
                  [&] { return mtl::mul_mat_id(*g_ctx, t, wb, in_dim, out_dim, n_expert, idb, k, xb, true, T, yb, &err); },
                  &err),
              err);
    const auto y = rd_f32(yb, out_dim * k);
    bool nan_slot = true, good_slot = true;
    for (uint32_t o = 0; o < out_dim; ++o) {
        nan_slot = nan_slot && std::isnan(y[out_dim + o]);
        double acc = 0;
        for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(wd[(2 * out_dim + o) * in_dim + i]) * x[i];
        good_slot = good_slot && std::fabs(y[o] - acc) <= 1e-3;
    }
    CHECK(nan_slot && good_slot);
}

struct RouterRef {
    std::vector<uint32_t> ids;
    std::vector<double> w;
    double gap = INFINITY;  // min over tokens of logit[k-1] - logit[k] (selection margin)
};

static RouterRef ref_router(const std::vector<double>& logits, uint32_t n_expert, uint32_t T, uint32_t k) {
    RouterRef rr;
    rr.ids.resize(static_cast<size_t>(k) * T);
    rr.w.resize(static_cast<size_t>(k) * T);
    for (uint32_t t = 0; t < T; ++t) {
        const double* l = logits.data() + static_cast<size_t>(t) * n_expert;
        std::vector<uint32_t> idx(n_expert);
        std::iota(idx.begin(), idx.end(), 0u);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
        const double mx = l[idx[0]];
        double sum = 0;
        for (uint32_t e = 0; e < n_expert; ++e) sum += std::exp(l[e] - mx);
        double top = 0;
        for (uint32_t j = 0; j < k; ++j) top += std::exp(l[idx[j]] - mx) / sum;
        for (uint32_t j = 0; j < k; ++j) {
            rr.ids[t * k + j] = idx[j];
            rr.w[t * k + j] = (std::exp(l[idx[j]] - mx) / sum) / top;
        }
        if (k < n_expert) rr.gap = std::min(rr.gap, l[idx[k - 1]] - l[idx[k]]);
    }
    return rr;
}

static void test_router_topk() {
    struct Case {
        uint32_t n_expert, T, k;
    };
    for (const Case c : {Case{256, 7, 8}, Case{1000, 3, 1}, Case{1024, 2, 64}, Case{8, 2, 8}, Case{45, 4, 3}}) {
        Rng r(c.n_expert * 7 + c.k);
        auto lf = rand_f32(r, static_cast<size_t>(c.n_expert) * c.T, -6.0f, 6.0f);
        if (c.n_expert == 256) {
            // Token 1: all equal -> ids 0..7 (lower index wins), equal weights.
            for (uint32_t e = 0; e < 256; ++e) lf[256 + e] = 0.25f;
            // Token 2: a tie straddling the top-8 boundary at expert 200 vs 17.
            for (uint32_t e = 0; e < 256; ++e) lf[512 + e] = -1.0f;
            for (uint32_t e = 0; e < 7; ++e) lf[512 + 100 + e] = 3.0f;
            lf[512 + 200] = 2.0f;
            lf[512 + 17] = 2.0f;
        }
        std::vector<double> ld(lf.begin(), lf.end());
        const RouterRef rr = ref_router(ld, c.n_expert, c.T, c.k);
        MetalBuffer lb = up_f32(lf), ib = zeros(static_cast<size_t>(c.k) * c.T), wb = zeros(static_cast<size_t>(c.k) * c.T);
        std::string err;
        CHECK_MSG(g_ctx->run_batch([&] { return mtl::moe_router_topk(*g_ctx, lb, c.n_expert, c.T, c.k, ib, wb, &err); },
                                   &err),
                  err);
        const auto ids = rd_u32(ib, rr.ids.size());
        CHECK_MSG(ids == rr.ids, "router ids differ n_expert=" + std::to_string(c.n_expert));
        const double e = max_abs_err(rd_f32(wb, rr.w.size()), rr.w);
        CHECK_MSG(e <= 1e-5, errs(e));
        if (c.n_expert == 256) {
            CHECK(ids[8] == 0 && ids[15] == 7);  // all-equal token
            CHECK(ids[16 + 7] == 17);             // tie at the boundary -> lower index
            double s = 0;
            for (uint32_t j = 0; j < 8; ++j) s += rd_f32(wb, 24)[8 + j];
            CHECK(std::fabs(s - 1.0) < 1e-6);
        }
    }
    // A NaN logit poisons only its token (ids invalid, weights NaN).
    std::vector<float> lf(64, 0.5f);
    lf[32 + 5] = NAN;
    MetalBuffer lb = up_f32(lf), ib = zeros(4), wb = zeros(4);
    std::string err;
    CHECK(g_ctx->run_batch([&] { return mtl::moe_router_topk(*g_ctx, lb, 32, 2, 2, ib, wb, &err); }, &err));
    const auto ids = rd_u32(ib, 4);
    const auto w = rd_f32(wb, 4);
    CHECK(ids[0] == 0 && ids[1] == 1 && std::fabs(w[0] - 0.5f) < 1e-6f);
    CHECK(ids[2] == 0xFFFFFFFFu && ids[3] == 0xFFFFFFFFu && std::isnan(w[2]) && std::isnan(w[3]));
}

static void test_moe_elementwise() {
    Rng r(31);
    const uint32_t n_embd = 300, k = 8, T = 3, n = 1234;
    const auto g = rand_f32(r, n, -8, 8), u = rand_f32(r, n, -2, 2);
    const auto routed = rand_f32(r, static_cast<size_t>(n_embd) * k * T, -2, 2);
    const auto wts = rand_f32(r, static_cast<size_t>(k) * T, 0, 1);
    const auto shared = rand_f32(r, static_cast<size_t>(n_embd) * T, -2, 2);
    const std::vector<float> sgl = {-3.0f, 0.0f, 50.0f};
    MetalBuffer gb = up_f32(g), ub = up_f32(u), hb = zeros(n);
    MetalBuffer rb = up_f32(routed), wb = up_f32(wts), sb = up_f32(shared), lb = up_f32(sgl),
                ob = zeros(static_cast<size_t>(n_embd) * T);
    MetalBuffer sl = zeros(n), scb = zeros(n), ab = zeros(n);
    std::string err;
    CHECK_MSG(g_ctx->run_batch(
                  [&] {
                      return mtl::swiglu_mul(*g_ctx, gb, ub, n, hb, &err) &&
                             mtl::moe_combine_shared(*g_ctx, rb, wb, n_embd, k, T, sb, lb, ob, &err) &&
                             mtl::silu(*g_ctx, gb, n, sl, &err) && mtl::scale(*g_ctx, gb, -0.25f, n, scb, &err) &&
                             mtl::vec_add(*g_ctx, gb, ub, n, ab, &err);
                  },
                  &err),
              err);
    std::vector<double> rh(n), rs(n), rsc(n), ra(n);
    for (uint32_t i = 0; i < n; ++i) {
        rh[i] = silu_d(g[i]) * u[i];
        rs[i] = silu_d(g[i]);
        rsc[i] = static_cast<double>(g[i]) * -0.25;
        ra[i] = static_cast<double>(g[i]) + u[i];
    }
    double e = max_abs_err(rd_f32(hb, n), rh);
    CHECK_MSG(e <= 1e-5, "swiglu " + errs(e));
    e = max_abs_err(rd_f32(sl, n), rs);
    CHECK_MSG(e <= 1e-5, "silu " + errs(e));
    e = max_abs_err(rd_f32(scb, n), rsc);
    CHECK_MSG(e == 0.0, "scale " + errs(e));
    e = max_abs_err(rd_f32(ab, n), ra);
    CHECK_MSG(e <= 1e-6, "vec_add " + errs(e));
    std::vector<double> ro(static_cast<size_t>(n_embd) * T);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t d = 0; d < n_embd; ++d) {
            double acc = 0;
            for (uint32_t j = 0; j < k; ++j) acc += static_cast<double>(wts[t * k + j]) * routed[(t * k + j) * n_embd + d];
            ro[t * n_embd + d] = acc + sigmoid_d(sgl[t]) * shared[t * n_embd + d];
        }
    e = max_abs_err(rd_f32(ob, ro.size()), ro);
    CHECK_MSG(e <= 1e-5, "moe_combine_shared " + errs(e));
}

// Full ARCHITECTURE.md §2.6 MoE FFN: 256 experts, top-8, sigmoid-gated
// shared expert, mixed weight formats, vs a CPU FP64 reference built from
// dequant_row.
static void test_moe_full() {
    const uint32_t n_embd = 512, n_expert = 256, k = 8, n_ff = 256, n_ff_sh = 256, T = 4;
    Rng r(2026);
    const int shift = 4;  // keep activations O(1)
    const auto w_router = make_weights(GGMLType::F32, n_embd, n_expert, r, false, 0);
    const auto w_gate = make_weights(GGMLType::Q4_K, n_embd, n_ff * n_expert, r, false, shift);
    const auto w_up = make_weights(GGMLType::Q5_K, n_embd, n_ff * n_expert, r, false, shift);
    const auto w_down = make_weights(GGMLType::Q6_K, n_ff, n_embd * n_expert, r, false, shift);
    const auto w_sgi = make_weights(GGMLType::BF16, n_embd, 1, r, false, 4);
    const auto w_gsh = make_weights(GGMLType::Q8_0, n_embd, n_ff_sh, r, false, shift);
    const auto w_ush = make_weights(GGMLType::IQ4_XS, n_embd, n_ff_sh, r, false, shift);
    const auto w_dsh = make_weights(GGMLType::F16, n_ff_sh, n_embd, r, false, shift);
    const auto x = rand_f32(r, static_cast<size_t>(n_embd) * T, -1, 1);

    // CPU reference.
    const auto d_router = deq_rows(GGMLType::F32, w_router, n_embd, n_expert);
    const auto logits = ref_matmul(d_router, x, n_embd, n_expert, T);
    const RouterRef rr = ref_router(logits, n_expert, T, k);
    CHECK_MSG(rr.gap > 1e-4, "fixture router margin too small: " + std::to_string(rr.gap));
    uint64_t rb_gate = 0, rb_down = 0;
    ggml_row_bytes(GGMLType::Q4_K, n_embd, &rb_gate);
    ggml_row_bytes(GGMLType::Q6_K, n_ff, &rb_down);
    uint64_t rb_up = 0;
    ggml_row_bytes(GGMLType::Q5_K, n_embd, &rb_up);
    auto expert_rows = [&](GGMLType t, const std::vector<uint8_t>& w, uint64_t rb, uint32_t in, uint32_t out, uint32_t e) {
        std::vector<uint8_t> sub(w.begin() + static_cast<ptrdiff_t>(rb * out * e),
                                 w.begin() + static_cast<ptrdiff_t>(rb * out * (e + 1)));
        return deq_rows(t, sub, in, out);
    };
    std::vector<double> ref(static_cast<size_t>(n_embd) * T, 0.0);
    const auto d_sgi = deq_rows(GGMLType::BF16, w_sgi, n_embd, 1);
    const auto d_gsh = deq_rows(GGMLType::Q8_0, w_gsh, n_embd, n_ff_sh);
    const auto d_ush = deq_rows(GGMLType::IQ4_XS, w_ush, n_embd, n_ff_sh);
    const auto d_dsh = deq_rows(GGMLType::F16, w_dsh, n_ff_sh, n_embd);
    for (uint32_t t = 0; t < T; ++t) {
        const std::vector<float> xt(x.begin() + t * n_embd, x.begin() + (t + 1) * n_embd);
        for (uint32_t j = 0; j < k; ++j) {
            const uint32_t e = rr.ids[t * k + j];
            const auto g = ref_matmul(expert_rows(GGMLType::Q4_K, w_gate, rb_gate, n_embd, n_ff, e), xt, n_embd, n_ff, 1);
            const auto u = ref_matmul(expert_rows(GGMLType::Q5_K, w_up, rb_up, n_embd, n_ff, e), xt, n_embd, n_ff, 1);
            std::vector<float> h(n_ff);
            for (uint32_t i = 0; i < n_ff; ++i) h[i] = static_cast<float>(silu_d(g[i]) * u[i]);
            const auto dn = ref_matmul(expert_rows(GGMLType::Q6_K, w_down, rb_down, n_ff, n_embd, e), h, n_ff, n_embd, 1);
            for (uint32_t d = 0; d < n_embd; ++d) ref[t * n_embd + d] += rr.w[t * k + j] * dn[d];
        }
        const auto sg = ref_matmul(d_gsh, xt, n_embd, n_ff_sh, 1);
        const auto su = ref_matmul(d_ush, xt, n_embd, n_ff_sh, 1);
        std::vector<float> sh(n_ff_sh);
        for (uint32_t i = 0; i < n_ff_sh; ++i) sh[i] = static_cast<float>(silu_d(sg[i]) * su[i]);
        const auto sd = ref_matmul(d_dsh, sh, n_ff_sh, n_embd, 1);
        const double gate = sigmoid_d(ref_matmul(d_sgi, xt, n_embd, 1, 1)[0]);
        for (uint32_t d = 0; d < n_embd; ++d) ref[t * n_embd + d] += gate * sd[d];
    }

    MetalBuffer b_router = up_u8(w_router), b_gate = up_u8(w_gate), b_up = up_u8(w_up), b_down = up_u8(w_down),
                b_sgi = up_u8(w_sgi), b_gsh = up_u8(w_gsh), b_ush = up_u8(w_ush), b_dsh = up_u8(w_dsh), b_x = up_f32(x),
                b_out = zeros(ref.size()), b_ids = zeros(static_cast<size_t>(k) * T), b_w = zeros(static_cast<size_t>(k) * T);
    mtl::MoeWeights mw;
    mw.router_type = GGMLType::F32;
    mw.router = b_router;
    mw.gate_exps_type = GGMLType::Q4_K;
    mw.gate_exps = b_gate;
    mw.up_exps_type = GGMLType::Q5_K;
    mw.up_exps = b_up;
    mw.down_exps_type = GGMLType::Q6_K;
    mw.down_exps = b_down;
    mw.shared_gate_inp_type = GGMLType::BF16;
    mw.shared_gate_inp = b_sgi;
    mw.gate_sh_type = GGMLType::Q8_0;
    mw.gate_sh = b_gsh;
    mw.up_sh_type = GGMLType::IQ4_XS;
    mw.up_sh = b_ush;
    mw.down_sh_type = GGMLType::F16;
    mw.down_sh = b_dsh;
    mtl::MoeDims md{n_embd, n_expert, k, n_ff, n_ff_sh};
    std::string err;
    const uint64_t before = g_ctx->allocated_bytes();
    CHECK_MSG(g_ctx->run_batch([&] { return mtl::moe_ffn_forward(*g_ctx, md, mw, b_x, T, b_out, &err, b_ids, b_w); },
                               &err),
              err);
    CHECK(g_ctx->allocated_bytes() == before);  // batch scratch released
    CHECK(rd_u32(b_ids, rr.ids.size()) == rr.ids);
    double e = max_abs_err(rd_f32(b_w, rr.w.size()), rr.w);
    CHECK_MSG(e <= 1e-5, "router weights " + errs(e));
    e = max_abs_err(rd_f32(b_out, ref.size()), ref);
    CHECK_MSG(e <= 1e-3, "moe out " + errs(e));
    double mag = 0;
    for (double v : ref) mag = std::max(mag, std::fabs(v));
    CHECK_MSG(mag > 0.05, "fixture output too small to be meaningful: " + std::to_string(mag));
}

// ===========================================================================
// 4. Hyper-Connections
// ===========================================================================
static std::vector<double> ref_grouped_rms(const std::vector<float>& x, const std::vector<float>& w, uint32_t n,
                                           uint32_t rows, double eps) {
    std::vector<double> y(static_cast<size_t>(n) * rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0;
        for (uint32_t i = 0; i < n; ++i) ss += static_cast<double>(x[r * n + i]) * x[r * n + i];
        const double inv = 1.0 / std::sqrt(ss / n + eps);
        for (uint32_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(r) * n + i;
            y[idx] = x[idx] * inv * w[idx % w.size()];
        }
    }
    return y;
}

static void test_hc_kernels() {
    const uint32_t n = 2048, hc = 4, T = 3;
    const float eps = 1e-6f;
    Rng r(4242);
    const size_t N = static_cast<size_t>(n) * hc * T;
    const auto x = rand_f32(r, N, -2, 2), gate = rand_f32(r, N, -4, 4);
    const auto wn = rand_f32(r, static_cast<size_t>(n) * hc, 0.5f, 1.5f), wn_shared = rand_f32(r, n, 0.5f, 1.5f);
    const auto blk = rand_f32(r, static_cast<size_t>(n) * T, -1, 1), inject = rand_f32(r, hc * T, -3, 3);
    MetalBuffer bx = up_f32(x), bg = up_f32(gate), bw = up_f32(wn), bws = up_f32(wn_shared), bb = up_f32(blk),
                bi = up_f32(inject);
    MetalBuffer xn = zeros(N), xn_s = zeros(N), mixed = zeros(static_cast<size_t>(n) * T), comb = zeros(N),
                plain = zeros(N), inplace = up_f32(x);
    std::string err;
    CHECK_MSG(g_ctx->run_batch(
                  [&] {
                      return mtl::hc_grouped_rms_norm(*g_ctx, bx, bw, n * hc, n, hc, T, eps, xn, &err) &&
                             mtl::hc_grouped_rms_norm(*g_ctx, bx, bws, n, n, hc, T, eps, xn_s, &err) &&
                             mtl::hc_pre_mix(*g_ctx, xn, bg, n, hc, T, mixed, &err) &&
                             mtl::hc_post_combine(*g_ctx, bx, bb, bi, n, hc, T, comb, &err) &&
                             mtl::rms_norm(*g_ctx, bx, bws, n, n, hc * T, eps, plain, &err) &&
                             mtl::rms_norm(*g_ctx, inplace, bws, n, n, hc * T, eps, inplace, &err);
                  },
                  &err),
              err);
    const auto r_xn = ref_grouped_rms(x, wn, n, hc * T, eps);
    double e = max_abs_err(rd_f32(xn, N), r_xn);
    CHECK_MSG(e <= 1e-4, "hc_grouped_rms_norm " + errs(e));
    const auto r_xn_s = ref_grouped_rms(x, wn_shared, n, hc * T, eps);
    e = max_abs_err(rd_f32(xn_s, N), r_xn_s);
    CHECK_MSG(e <= 1e-4, "hc_grouped_rms_norm shared " + errs(e));
    e = max_abs_err(rd_f32(plain, N), r_xn_s);
    CHECK_MSG(e <= 1e-4, "rms_norm " + errs(e));
    e = max_abs_err(rd_f32(inplace, N), r_xn_s);
    CHECK_MSG(e <= 1e-4, "rms_norm in-place " + errs(e));
    // pre_mix over the GPU-normalized xn (isolates the mix kernel).
    const auto g_xn = rd_f32(xn, N);
    std::vector<double> r_mix(static_cast<size_t>(n) * T);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t d = 0; d < n; ++d) {
            double acc = 0;
            for (uint32_t s = 0; s < hc; ++s) {
                const size_t i = (static_cast<size_t>(t) * hc + s) * n + d;
                acc += static_cast<double>(g_xn[i]) * sigmoid_d(gate[i]);
            }
            r_mix[t * n + d] = acc / hc;
        }
    e = max_abs_err(rd_f32(mixed, r_mix.size()), r_mix);
    CHECK_MSG(e <= 1e-4, "hc_pre_mix " + errs(e));
    std::vector<double> r_comb(N);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t d = 0; d < n; ++d) {
                const size_t i = (static_cast<size_t>(t) * hc + s) * n + d;
                r_comb[i] = x[i] + 2.0 * sigmoid_d(inject[t * hc + s]) * blk[t * n + d];
            }
    e = max_abs_err(rd_f32(comb, N), r_comb);
    CHECK_MSG(e <= 1e-4, "hc_post_combine " + errs(e));
}

// Full ARCHITECTURE.md §2.2 hc_mix + hc_combine composed from the Metal ops,
// vs an end-to-end FP64 reference.
static void test_hc_mix_composite() {
    const uint32_t n = 2048, hc = 4, lr = 256, T = 2, HD = n * hc;
    const float eps = 1e-6f;
    Rng r(777);
    const auto res = rand_f32(r, static_cast<size_t>(HD) * T, -2, 2);
    const auto wn = rand_f32(r, HD, 0.5f, 1.5f);
    const auto w_down = rand_f32(r, static_cast<size_t>(HD) * lr, -0.02f, 0.02f);  // [HD, lr]
    const auto w_up = rand_f32(r, static_cast<size_t>(lr) * HD, -0.2f, 0.2f);     // [lr, HD]
    const auto w_inj = rand_f32(r, static_cast<size_t>(HD) * hc, -0.02f, 0.02f);  // [HD, hc]
    const auto blk = rand_f32(r, static_cast<size_t>(n) * T, -1, 1);
    MetalBuffer b_res = up_f32(res), b_wn = up_f32(wn), b_wd = up_f32(w_down), b_wu = up_f32(w_up), b_wi = up_f32(w_inj),
                b_blk = up_f32(blk);
    MetalBuffer xn = zeros(static_cast<size_t>(HD) * T), lo = zeros(static_cast<size_t>(lr) * T),
                gate = zeros(static_cast<size_t>(HD) * T), mixed = zeros(static_cast<size_t>(n) * T),
                inj = zeros(static_cast<size_t>(hc) * T), out = zeros(static_cast<size_t>(HD) * T);
    std::string err;
    CHECK_MSG(g_ctx->run_batch(
                  [&] {
                      return mtl::hc_grouped_rms_norm(*g_ctx, b_res, b_wn, HD, n, hc, T, eps, xn, &err) &&
                             mtl::mul_mat(*g_ctx, GGMLType::F32, b_wd, HD, lr, xn, T, lo, &err) &&
                             mtl::scale(*g_ctx, lo, 0.25f, lr * T, lo, &err) && mtl::silu(*g_ctx, lo, lr * T, lo, &err) &&
                             mtl::mul_mat(*g_ctx, GGMLType::F32, b_wu, lr, HD, lo, T, gate, &err) &&
                             mtl::hc_pre_mix(*g_ctx, xn, gate, n, hc, T, mixed, &err) &&
                             mtl::mul_mat(*g_ctx, GGMLType::F32, b_wi, HD, hc, xn, T, inj, &err) &&
                             mtl::scale(*g_ctx, inj, 0.25f, hc * T, inj, &err) &&
                             mtl::hc_post_combine(*g_ctx, b_res, b_blk, inj, n, hc, T, out, &err);
                  },
                  &err),
              err);
    std::vector<double> r_mixed(static_cast<size_t>(n) * T), r_out(static_cast<size_t>(HD) * T);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> xt(res.begin() + t * HD, res.begin() + (t + 1) * HD);
        const auto xnd = ref_grouped_rms(xt, wn, n, hc, eps);
        std::vector<double> lod(lr), gd(HD), injd(hc);
        for (uint32_t o = 0; o < lr; ++o) {
            double acc = 0;
            for (uint32_t i = 0; i < HD; ++i) acc += static_cast<double>(w_down[o * HD + i]) * xnd[i];
            lod[o] = silu_d(acc / 4.0);
        }
        for (uint32_t o = 0; o < HD; ++o) {
            double acc = 0;
            for (uint32_t i = 0; i < lr; ++i) acc += static_cast<double>(w_up[o * lr + i]) * lod[i];
            gd[o] = acc;
        }
        for (uint32_t s = 0; s < hc; ++s) {
            double acc = 0;
            for (uint32_t i = 0; i < HD; ++i) acc += static_cast<double>(w_inj[s * HD + i]) * xnd[i];
            injd[s] = acc / 4.0;
        }
        for (uint32_t d = 0; d < n; ++d) {
            double acc = 0;
            for (uint32_t s = 0; s < hc; ++s) acc += xnd[s * n + d] * sigmoid_d(gd[s * n + d]);
            r_mixed[t * n + d] = acc / 4.0;
        }
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t d = 0; d < n; ++d)
                r_out[t * HD + s * n + d] = xt[s * n + d] + 2.0 * sigmoid_d(injd[s]) * blk[t * n + d];
    }
    double e = max_abs_err(rd_f32(mixed, r_mixed.size()), r_mixed);
    CHECK_MSG(e <= 1e-4, "hc_mix mixed " + errs(e));
    e = max_abs_err(rd_f32(out, r_out.size()), r_out);
    CHECK_MSG(e <= 1e-4, "hc_combine out " + errs(e));
}

// ===========================================================================
// 5. Layer-2 PLE vs Slice 1 ple_layer_forward
// ===========================================================================
struct PleCase {
    PleDims dims;
    GGMLType key_type = GGMLType::F32, value_type = GGMLType::F32;
    bool broadcast_norms = false;
    // CPU (dequantized) weights.
    std::vector<float> key, value, nk, nq, nc, conv;
    std::vector<uint8_t> key_raw, value_raw;
    PleWeights cw;
    MetalBuffer bk, bv, bnk, bnq, bnc, bconv;
    mtl::PleMetalWeights mw;

    void init(uint64_t seed) {
        Rng r(seed);
        const PleDims& d = dims;
        const uint32_t C = d.channels();
        key_raw = make_weights(key_type, d.emb_dim, C, r, false, 1);
        value_raw = make_weights(value_type, d.emb_dim, d.n_embd, r, false, 1);
        key = deq_rows(key_type, key_raw, d.emb_dim, C);
        value = deq_rows(value_type, value_raw, d.emb_dim, d.n_embd);
        const size_t nl = broadcast_norms ? d.n_embd : C;
        nk = rand_f32(r, nl, 0.5f, 1.5f);
        nq = rand_f32(r, nl, 0.5f, 1.5f);
        nc = rand_f32(r, nl, 0.5f, 1.5f);
        conv = rand_f32(r, static_cast<size_t>(C) * d.conv_kernel, -1.0f, 1.0f);
        cw.key = key.data();
        cw.value = value.data();
        cw.norm_key = nk.data();
        cw.norm_query = nq.data();
        cw.norm_conv = nc.data();
        cw.norm_key_len = cw.norm_query_len = cw.norm_conv_len = nl;
        cw.conv = conv.data();
        bk = up_u8(key_raw);
        bv = up_u8(value_raw);
        bnk = up_f32(nk);
        bnq = up_f32(nq);
        bnc = up_f32(nc);
        bconv = up_f32(conv);
        mw.key_type = key_type;
        mw.key = bk;
        mw.value_type = value_type;
        mw.value = bv;
        mw.norm_key = bnk;
        mw.norm_query = bnq;
        mw.norm_conv = bnc;
        mw.norm_key_len = mw.norm_query_len = mw.norm_conv_len = static_cast<uint32_t>(nl);
        mw.conv = bconv;
    }
};

static double state_err(const PleConvState& cpu, const mtl::PleMetalState& gpu) {
    double m = 0;
    for (uint32_t lag = 1; lag <= cpu.hist_len(); ++lag)
        for (uint32_t ch = 0; ch < cpu.channels(); ++ch)
            m = std::max(m, std::fabs(static_cast<double>(cpu.at(lag, ch)) - gpu.at(lag, ch)));
    return m;
}

static void run_ple_case(PleCase& pc, size_t T, const std::vector<size_t>& chunks, const char* label) {
    const PleDims& d = pc.dims;
    const uint32_t C = d.channels();
    Rng r(9000 + T);
    const auto hidden = rand_f32(r, T * C, -2, 2);
    const auto emb = rand_f32(r, T * d.emb_dim, -1, 1);
    std::string err;

    // CPU reference: whole sequence in one call.
    PleConvState cst;
    cst.init(d);
    std::vector<float> ref(hidden.size());
    CHECK_MSG(ple_layer_forward(d, pc.cw, hidden.data(), emb.data(), T, &cst, ref.data(), &err), err);

    MetalBuffer bh = up_f32(hidden), be = up_f32(emb);
    // (a) Step by step: one token per batch.
    {
        mtl::PleMetalState gst;
        CHECK_MSG(gst.init(*g_ctx, d, &err), err);
        MetalBuffer out = zeros(hidden.size());
        bool ok = true;
        for (size_t t = 0; t < T && ok; ++t) {
            ok = g_ctx->run_batch(
                [&] {
                    return mtl::ple_metal_forward(*g_ctx, d, pc.mw, MetalBinding(bh, t * C * 4),
                                                  MetalBinding(be, t * d.emb_dim * 4), 1, &gst,
                                                  MetalBinding(out, t * C * 4), &err);
                },
                &err);
        }
        CHECK_MSG(ok, err);
        const double e = max_abs_err(rd_f32(out, ref.size()), ref);
        CHECK_MSG(e <= 1e-4, std::string(label) + " step " + errs(e));
        const double se = state_err(cst, gst);
        CHECK_MSG(se <= 1e-4, std::string(label) + " step state " + errs(se));
    }
    // (b) Uneven multi-token chunks, all encoded into ONE batch (the state
    // roll-forward of chunk i must be ordered before chunk i + 1 reads it).
    {
        mtl::PleMetalState gst;
        CHECK_MSG(gst.init(*g_ctx, d, &err), err);
        MetalBuffer out = zeros(hidden.size());
        const bool ok = g_ctx->run_batch(
            [&] {
                size_t p = 0;
                for (size_t c : chunks) {
                    if (!mtl::ple_metal_forward(*g_ctx, d, pc.mw, MetalBinding(bh, p * C * 4),
                                                MetalBinding(be, p * d.emb_dim * 4), static_cast<uint32_t>(c), &gst,
                                                MetalBinding(out, p * C * 4), &err)) {
                        return false;
                    }
                    p += c;
                }
                return p == T;
            },
            &err);
        CHECK_MSG(ok, err);
        const double e = max_abs_err(rd_f32(out, ref.size()), ref);
        CHECK_MSG(e <= 1e-4, std::string(label) + " chunked " + errs(e));
        const double se = state_err(cst, gst);
        CHECK_MSG(se <= 1e-4, std::string(label) + " chunked state " + errs(se));
        // reset() replays from the sequence start; whole-sequence prefill
        // (T tokens in one dispatch, in place: hidden_out aliases hidden).
        gst.reset();
        MetalBuffer inplace = up_f32(hidden);
        CHECK_MSG(g_ctx->run_batch(
                      [&] {
                          return mtl::ple_metal_forward(*g_ctx, d, pc.mw, inplace, be, static_cast<uint32_t>(T), &gst,
                                                        inplace, &err);
                      },
                      &err),
                  err);
        const double e2 = max_abs_err(rd_f32(inplace, ref.size()), ref);
        CHECK_MSG(e2 <= 1e-4, std::string(label) + " prefill in-place " + errs(e2));
    }
    // Dilation matters: a dilation-1 CPU run is detectably different.
    {
        PleDims d1 = d;
        d1.dilation = 1;
        PleConvState c1;
        c1.init(d1);
        std::vector<float> wrong(hidden.size());
        CHECK(ple_layer_forward(d1, pc.cw, hidden.data(), emb.data(), T, &c1, wrong.data(), &err));
        CHECK(max_abs_err(wrong, ref) > 1e-3);
    }
}

static void test_ple_small() {
    for (int bc = 0; bc < 2; ++bc) {
        PleCase pc;
        pc.dims.n_embd = 8;
        pc.dims.n_streams = 4;
        pc.dims.emb_dim = 12;
        pc.dims.conv_kernel = 4;
        pc.dims.dilation = 3;
        pc.dims.eps = 1e-6f;
        pc.broadcast_norms = bc == 1;
        pc.init(100 + static_cast<uint64_t>(bc));
        CHECK(pc.dims.hist_len() == 9);
        run_ple_case(pc, 23, {2, 9, 1, 4, 7}, bc ? "small/broadcast" : "small");
    }
}

static void test_ple_real_dims() {
    // Real Qwen4 dims: n_embd 2048 x 4 streams (8192 channels), kernel 4,
    // dilation 3 (hist 9); quantized key/value projections (emb_dim 64).
    PleCase pc;
    pc.dims.n_embd = 2048;
    pc.dims.n_streams = 4;
    pc.dims.emb_dim = 64;
    pc.dims.conv_kernel = 4;
    pc.dims.dilation = 3;
    pc.dims.eps = 1e-6f;
    pc.key_type = GGMLType::Q8_0;
    pc.value_type = GGMLType::F16;
    pc.init(321);
    run_ple_case(pc, 14, {1, 10, 3}, "real");

    // Fail closed: uninitialized / mismatched state, bad norm length.
    std::string err;
    mtl::PleMetalState bad;
    MetalBuffer h = zeros(pc.dims.channels()), e = zeros(pc.dims.emb_dim), o = zeros(pc.dims.channels());
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::ple_metal_forward(*g_ctx, pc.dims, pc.mw, h, e, 1, &bad, o, &err) &&
          err.find("conv state") != std::string::npos);
    g_ctx->abort_batch();
    mtl::PleMetalState gst;
    CHECK(gst.init(*g_ctx, pc.dims, &err));
    mtl::PleMetalWeights w2 = pc.mw;
    w2.norm_conv_len = 7;
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::ple_metal_forward(*g_ctx, pc.dims, w2, h, e, 1, &gst, o, &err));
    g_ctx->abort_batch();
    CHECK(g_ctx->begin_batch(&err));
    CHECK(!mtl::ple_metal_forward(*g_ctx, pc.dims, pc.mw, h, e, 2, &gst, o, &err) &&
          err.find("too small") != std::string::npos);  // buffers hold 1 token
    g_ctx->abort_batch();
}

// ===========================================================================
// 6. Guardrails: Zero-RAM Engram, max_gpu_bytes, min_free_ram_bytes
// ===========================================================================
struct TSpec {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type;
    std::vector<uint8_t> data;
    uint64_t offset_override = UINT64_MAX;
};

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

struct WBuf {
    std::vector<uint8_t> b;
    template <typename T>
    void put(T v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(v));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

static std::vector<uint8_t> build_gguf(const std::vector<TSpec>& ts, uint32_t align = 32) {
    WBuf b;
    b.put<uint32_t>(0x46554747u);
    b.put<uint32_t>(3);
    b.put<uint64_t>(ts.size());
    b.put<uint64_t>(1);
    b.str("general.architecture");
    b.put<uint32_t>(static_cast<uint32_t>(GGUFValueType::STRING));
    b.str("qwen4exp");
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    for (const auto& t : ts) {
        off = align_up(off, align);
        offs.push_back(off);
        off += t.data.size();
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        b.str(ts[i].name);
        b.put<uint32_t>(static_cast<uint32_t>(ts[i].ne.size()));
        for (uint64_t d : ts[i].ne) b.put<uint64_t>(d);
        b.put<uint32_t>(ts[i].type);
        b.put<uint64_t>(ts[i].offset_override != UINT64_MAX ? ts[i].offset_override : offs[i]);
    }
    const uint64_t data_start = align_up(b.b.size(), align);
    b.b.resize(data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.b.resize(data_start + offs[i], 0);
        b.b.insert(b.b.end(), ts[i].data.begin(), ts[i].data.end());
    }
    return b.b;
}

namespace io_fake {
int opens = 0, preads = 0, closes = 0, nocache = 0;
int mode = 0;  // 0 real, 1 EOF on pread, 2 F_NOCACHE fails
int open_f(const char* p) {
    ++opens;
    return default_engram_io().open_ro(p);
}
int nocache_f(int fd) {
    ++nocache;
    if (mode == 2) return -1;
    return ::fcntl(fd, F_NOCACHE, 1);
}
ssize_t pread_f(int fd, void* buf, size_t n, off_t off) {
    ++preads;
    if (mode == 1) return 0;
    return ::pread(fd, buf, n, off);
}
int close_f(int fd) {
    ++closes;
    return ::close(fd);
}
EngramIo io() { return EngramIo{open_f, nocache_f, pread_f, close_f}; }
void reset(int m) {
    opens = preads = closes = nocache = 0;
    mode = m;
}
}  // namespace io_fake

struct GuardModel {
    std::string path;
    std::vector<uint8_t> ffn, norm, engram;
};

static GuardModel write_guard_model(const std::string& name, bool with_alias) {
    Rng r(55);
    GuardModel gm;
    gm.ffn = make_weights(GGMLType::Q4_K, 512, 24, r, false);
    gm.norm.resize(64 * 4);
    for (size_t i = 0; i < 64; ++i) {
        const float v = 1.0f + 0.01f * static_cast<float>(i);
        std::memcpy(&gm.norm[i * 4], &v, 4);
    }
    gm.engram = make_weights(GGMLType::Q8_0, 256, 48, r, false);
    std::vector<TSpec> ts = {
        {"blk.0.ffn_down.weight", {512, 24}, static_cast<uint32_t>(GGMLType::Q4_K), gm.ffn},
        {"output_norm.weight", {64}, static_cast<uint32_t>(GGMLType::F32), gm.norm},
        {kEngramTensorName, {256, 48}, static_cast<uint32_t>(GGMLType::Q8_0), gm.engram},
    };
    if (with_alias) {
        // A second directory entry pointing into the Engram bytes.
        uint64_t off = 0;
        for (size_t i = 0; i < 2; ++i) off = align_up(off, 32) + ts[i].data.size();
        off = align_up(off, 32) + 34 * 8;  // 8 Q8_0 blocks into the Engram rows
        ts.push_back({"alias.weight", {32, 2}, static_cast<uint32_t>(GGMLType::Q8_0), {}, off});
    }
    gm.path = tmp_path(name);
    write_file(gm.path, build_gguf(ts));
    return gm;
}

static void test_engram_guard() {
    const GuardModel gm = write_guard_model("guard.gguf", false);
    GGUFModel model;
    std::string err;
    CHECK_MSG(model.open(gm.path, &err), err);

    // Normal tensors upload byte-exact via pread.
    MetalBuffer ffn, norm;
    io_fake::reset(0);
    CHECK_MSG(g_ctx->upload_tensor(model, "blk.0.ffn_down.weight", &ffn, &err, io_fake::io()), err);
    CHECK(ffn.valid() && ffn.bytes() == gm.ffn.size() && std::memcmp(ffn.data(), gm.ffn.data(), gm.ffn.size()) == 0);
    CHECK(io_fake::opens == 1 && io_fake::nocache == 1 && io_fake::preads >= 1 && io_fake::closes == 1);
    CHECK_MSG(g_ctx->upload_tensor(model, "output_norm.weight", &norm, &err), err);
    CHECK(norm.bytes() == gm.norm.size() && std::memcmp(norm.data(), gm.norm.data(), gm.norm.size()) == 0);
    // The uploaded quantized tensor drives a GEMV end to end.
    {
        Rng r(3);
        const auto x = rand_f32(r, 512, -1, 1);
        const auto ref = ref_matmul(deq_rows(GGMLType::Q4_K, gm.ffn, 512, 24), x, 512, 24, 1);
        MetalBuffer xb = up_f32(x), yb = zeros(24);
        CHECK(g_ctx->run_batch([&] { return mtl::mul_mat(*g_ctx, GGMLType::Q4_K, ffn, 512, 24, xb, 1, yb, &err); }, &err));
        CHECK(max_abs_err(rd_f32(yb, 24), ref) <= 1e-3);
    }

    // Engram tensor: refused before any I/O or allocation.
    const uint64_t before = g_ctx->allocated_bytes();
    MetalBuffer eg = zeros(4);
    io_fake::reset(0);
    CHECK(!g_ctx->upload_tensor(model, kEngramTensorName, &eg, &err, io_fake::io()));
    CHECK(err.find("per_layer_token_embd.weight") != std::string::npos && err.find("refuses") != std::string::npos);
    CHECK(io_fake::opens == 0 && io_fake::preads == 0);
    CHECK(g_ctx->allocated_bytes() == before + eg.charged_bytes());
    // Refused even on an uninitialized context.
    MetalContext cold;
    MetalBuffer eg2;
    CHECK(!cold.upload_tensor(model, kEngramTensorName, &eg2, &err) && !eg2.valid() &&
          err.find("refuses") != std::string::npos);

    // Missing tensor / short read / F_NOCACHE failure fail closed.
    MetalBuffer t;
    CHECK(!g_ctx->upload_tensor(model, "nope.weight", &t, &err) && !t.valid());
    const uint64_t before2 = g_ctx->allocated_bytes();
    io_fake::reset(1);
    CHECK(!g_ctx->upload_tensor(model, "blk.0.ffn_down.weight", &t, &err, io_fake::io()) && !t.valid() &&
          err.find("EOF") != std::string::npos);
    CHECK(io_fake::closes == io_fake::opens);
    io_fake::reset(2);
    CHECK(!g_ctx->upload_tensor(model, "blk.0.ffn_down.weight", &t, &err, io_fake::io()) && !t.valid() &&
          err.find("F_NOCACHE") != std::string::npos);
    CHECK(g_ctx->allocated_bytes() == before2);  // nothing leaked
    io_fake::reset(0);

    // A directory alias overlapping the Engram bytes is refused too.
    const GuardModel am = write_guard_model("guard_alias.gguf", true);
    GGUFModel amodel;
    if (amodel.open(am.path, &err)) {
        CHECK(!g_ctx->upload_tensor(amodel, "alias.weight", &t, &err) && err.find("overlap") != std::string::npos);
        CHECK_MSG(g_ctx->upload_tensor(amodel, "output_norm.weight", &t, &err), err);
    } else {
        // The Slice 1 parser already rejects overlapping tensors: also fail closed.
        CHECK(!err.empty());
    }
}

static void test_gpu_budget() {
    std::string err;
    const uint64_t page = 16384;
    MetalContext ctx;
    CHECK_MSG(ctx.init(&err, 3 * page, 0), err);
    CHECK(ctx.max_gpu_bytes() == 3 * page && ctx.allocated_bytes() == 0);
    MetalBuffer a, b, c;
    CHECK_MSG(ctx.alloc(page, &a, &err), err);
    CHECK_MSG(ctx.alloc(2 * page, &b, &err), err);
    CHECK(ctx.allocated_bytes() == a.charged_bytes() + b.charged_bytes());
    CHECK(ctx.allocated_bytes() <= 3 * page);
    CHECK(!ctx.alloc(1, &c, &err) && !c.valid() && err.find("max_gpu_bytes") != std::string::npos);
    a.release();
    CHECK(ctx.allocated_bytes() == b.charged_bytes());
    CHECK_MSG(ctx.alloc(page, &c, &err), err);
    // Moves transfer the charge; destruction returns it.
    {
        MetalBuffer moved = std::move(c);
        CHECK(!c.valid() && moved.valid() && ctx.allocated_bytes() == b.charged_bytes() + moved.charged_bytes());
    }
    CHECK(ctx.allocated_bytes() == b.charged_bytes());
    // Overflow-sized and zero-sized requests fail closed.
    CHECK(!ctx.alloc(std::numeric_limits<uint64_t>::max(), &c, &err));
    CHECK(!ctx.alloc(0, &c, &err));
    CHECK(ctx.allocated_bytes() == b.charged_bytes());
    // upload_tensor respects the cap.
    const GuardModel gm = write_guard_model("budget.gguf", false);
    GGUFModel model;
    CHECK_MSG(model.open(gm.path, &err), err);
    MetalBuffer big;
    CHECK_MSG(ctx.upload_tensor(model, "blk.0.ffn_down.weight", &big, &err), err);  // 6912 B fits in one page
    CHECK(big.charged_bytes() >= gm.ffn.size());
    // Fill any remaining budget so output_norm.weight cannot fit before testing
    // upload_tensor refusal. On devices whose MTLBuffer.allocatedSize rounds up
    // to a full page (e.g., Apple Paravirtual GPU), big already fills the third
    // page so remaining budget is 0.
    std::vector<MetalBuffer> fillers;
    while (3 * page - ctx.allocated_bytes() >= gm.norm.size()) {
        const uint64_t rem = 3 * page - ctx.allocated_bytes();
        const uint64_t ask = rem > gm.norm.size() ? rem - (gm.norm.size() / 2) : 1;
        MetalBuffer f;
        err.clear();
        if (!ctx.alloc(ask, &f, &err)) {
            if (ask == 1) break;
            err.clear();
            if (!ctx.alloc(1, &f, &err)) break;
        }
        fillers.push_back(std::move(f));
    }
    MetalBuffer more;
    io_fake::reset(0);
    err.clear();
    CHECK(!ctx.upload_tensor(model, "output_norm.weight", &more, &err, io_fake::io()) && !more.valid() &&
          err.find("max_gpu_bytes") != std::string::npos);
    CHECK(io_fake::opens == 0);  // refused before any read
    fillers.clear();
    big.release();
    CHECK(ctx.allocated_bytes() == b.charged_bytes());
    // The charge is what the device really reserves (page rounding included).
    MetalBuffer odd;
    CHECK_MSG(ctx.alloc(page / 2 + 1, &odd, &err), err);
    CHECK(odd.charged_bytes() >= page / 2 + 1 && ctx.allocated_bytes() == b.charged_bytes() + odd.charged_bytes());
    odd.release();
    // Batch scratch is charged too and returned when the batch ends.
    CHECK(ctx.begin_batch(&err));
    const MetalBuffer* s = nullptr;
    CHECK(ctx.alloc_scratch(page, &s, &err) && s != nullptr);
    CHECK(!ctx.alloc_scratch(page, &s, &err));
    ctx.abort_batch();
    CHECK(ctx.allocated_bytes() == b.charged_bytes());  // scratch returned
    // An op whose scratch exceeds the cap fails closed and poisons its batch.
    CHECK(ctx.begin_batch(&err));
    PleDims d;
    d.n_embd = 2048;
    d.n_streams = 4;
    d.emb_dim = 16;
    d.conv_kernel = 4;
    d.dilation = 3;
    mtl::PleMetalState st;
    CHECK(!st.init(ctx, d, &err));  // 9 * 8192 * 4 bytes > remaining budget
    ctx.abort_batch();
}

static uint64_t g_fake_avail = 0;
static bool fake_probe(uint64_t* avail, std::string*) {
    *avail = g_fake_avail;
    return true;
}
static bool failing_probe(uint64_t*, std::string* err) {
    if (err) *err = "probe offline";
    return false;
}

static void test_ram_floor() {
    std::string err;
    uint64_t avail = 0;
    CHECK_MSG(host_available_ram_bytes(&avail, &err), err);
    CHECK(avail > 0);
    {
        MetalContext ctx;  // real probe: an impossible floor refuses to start
        CHECK(!ctx.init(&err, 0, std::numeric_limits<uint64_t>::max()) && !ctx.initialized());
        CHECK(err.find("min_free_ram_bytes") != std::string::npos);
    }
    {
        MetalContext ctx;
        ctx.set_ram_probe(fake_probe);
        g_fake_avail = 1ull << 30;
        CHECK(!ctx.init(&err, 0, 2ull << 30) && err.find("below min_free_ram_bytes") != std::string::npos);
    }
    {
        MetalContext ctx;
        ctx.set_ram_probe(failing_probe);
        CHECK(!ctx.init(&err, 0, 1) && err.find("probe offline") != std::string::npos);
    }
    {
        MetalContext ctx;  // floor 0 never consults the probe
        ctx.set_ram_probe(failing_probe);
        CHECK_MSG(ctx.init(&err, 0, 0), err);
    }
    // Weight uploads must leave floor + nbytes available.
    const GuardModel gm = write_guard_model("floor.gguf", false);
    GGUFModel model;
    CHECK_MSG(model.open(gm.path, &err), err);
    MetalContext ctx;
    ctx.set_ram_probe(fake_probe);
    const uint64_t floor = 1ull << 30;
    g_fake_avail = floor;
    CHECK_MSG(ctx.init(&err, 0, floor), err);
    CHECK(ctx.min_free_ram_bytes() == floor);
    MetalBuffer t;
    io_fake::reset(0);
    CHECK(!ctx.upload_tensor(model, "blk.0.ffn_down.weight", &t, &err, io_fake::io()) && !t.valid() &&
          err.find("refusing to load") != std::string::npos);
    CHECK(io_fake::opens == 0 && ctx.allocated_bytes() == 0);
    g_fake_avail = floor + gm.ffn.size() - 1;
    CHECK(!ctx.upload_tensor(model, "blk.0.ffn_down.weight", &t, &err));
    g_fake_avail = floor + gm.ffn.size();
    CHECK_MSG(ctx.upload_tensor(model, "blk.0.ffn_down.weight", &t, &err), err);
    ctx.set_ram_probe(failing_probe);
    MetalBuffer t2;
    CHECK(!ctx.upload_tensor(model, "output_norm.weight", &t2, &err) && err.find("probe offline") != std::string::npos);
}

// ===========================================================================
int main() {
    @autoreleasepool {
        std::printf("test_slice2\n");
        // Pure host checks run everywhere.
        run_test("metal: command buffer status mapping", test_command_status);
        if (!MetalContext::device_available()) {
            // Headless VM runners without a Metal GPU (e.g., virtualized CI).
            MetalBuffer b;
            std::string err;
            MetalContext cold;
            GGUFModel m;
            CHECK(!cold.upload_tensor(m, kEngramTensorName, &b, &err) && err.find("refuses") != std::string::npos);
            std::printf("test_slice2: no Metal device (GPU parity checks skipped; %d host checks %s)\n", g_checks,
                        g_failures ? "FAILED" : "passed");
            return g_failures ? 1 : 0;
        }

        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice2_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();

        MetalContext ctx;
        std::string err;
        if (!ctx.init(&err)) {
            std::fprintf(stderr, "test_slice2: Metal init failed: %s\n", err.c_str());
            return 1;
        }
        g_ctx = &ctx;
        std::printf("  device: %s\n", ctx.device_name().c_str());

        run_test("metal: runtime init + kernel inventory", test_runtime_init);
        run_test("metal: batch validation + poisoning", test_batch_errors);
        run_test("dequant: Metal bit-exact vs dequant_row (11 types)", test_dequant_bit_exact);
        run_test("matmul: GEMV/GEMM 11 types, T=1/5/13, unaligned", test_mul_mat_all_types);
        run_test("matmul: weight offset + GEMM tile crossing", test_mul_mat_offsets_and_gguf_layout);
        run_test("matmul: >65535-threadgroup grids (head, pairs)", test_large_grids);
        run_test("moe: mul_mat_id 11 types, broadcast/per-expert", test_mul_mat_id);
        run_test("moe: router softmax top-k + renorm + ties", test_router_topk);
        run_test("moe: swiglu/combine/silu/scale/vec_add", test_moe_elementwise);
        run_test("moe: 256-expert top-8 + shared expert", test_moe_full);
        run_test("hc: grouped rms norm, pre_mix, post_combine", test_hc_kernels);
        run_test("hc: hc_mix + hc_combine composite", test_hc_mix_composite);
        run_test("ple: Metal vs ple_layer_forward (small)", test_ple_small);
        run_test("ple: Metal vs ple_layer_forward (real dims)", test_ple_real_dims);
        run_test("guard: upload_tensor + Zero-RAM Engram", test_engram_guard);
        run_test("guard: max_gpu_bytes", test_gpu_budget);
        run_test("guard: min_free_ram_bytes", test_ram_floor);

        g_ctx = nullptr;
        for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
        ::rmdir(g_tmpdir.c_str());
        if (g_failures) {
            std::printf("test_slice2: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice2: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
