// Slice 3 parity suite: Metal Gated DeltaNet, Qwen Sparse Attention + Block-4
// indexer + NeoX partial RoPE, token gather, merged MoE, full synthetic
// qwen4exp model through Qwen4Engine vs an independent CPU FP64 reference,
// W1/W2 hostile-header hardening, sampler + UTF-8 streaming, and the CLI.
//
// Self-contained: every fixture is generated here (no network, no weights).
// Usage: test_slice3 <path-to-qwen4-metal-binary>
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
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "dequant.hpp"
#include "engram.hpp"
#include "gguf.hpp"
#include "metal_ctx.hpp"
#include "metal_ops.hpp"
#include "metal_shaders.hpp"
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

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

#define CHECK_MSG(cond, msg)                                                                         \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failures;                                                                            \
            std::fprintf(stderr, "FAIL [%s] %s:%d: %s (%s)\n", g_current, __FILE__, __LINE__, #cond, \
                         std::string(msg).c_str());                                                  \
        }                                                                                            \
    } while (0)

static void run_test(const char* name, const std::function<void()>& fn) {
    g_current = name;
    const int before = g_failures;
    @autoreleasepool {
        fn();
    }
    std::printf("  %-56s %s\n", name, g_failures == before ? "ok" : "FAILED");
    std::fflush(stdout);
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
static std::string g_bin;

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
        if (!std::isfinite(gpu[i]) || !std::isfinite(ref[i])) return INFINITY;
        m = std::max(m, std::fabs(static_cast<double>(gpu[i]) - ref[i]));
    }
    return m;
}
static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<double> r(b.begin(), b.end());
    return max_abs_err(a, r);
}
static double max_abs(const std::vector<double>& v) {
    double m = 0;
    for (double x : v) m = std::max(m, std::fabs(x));
    return m;
}
static std::string errs(double e) { return "max_abs_err=" + std::to_string(e); }

static std::vector<float> rand_f32(Rng& r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = r.uniform(lo, hi);
    return v;
}

static double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
static double softplus_d(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

// ---------------------------------------------------------------------------
// Quantized weight synthesis (random blocks with bounded scales; Slice 1
// dequant_row is the golden decoder for the CPU reference).
// ---------------------------------------------------------------------------
static uint32_t block_bytes(GGMLType t) { return ggml_type_traits(static_cast<uint32_t>(t))->type_size; }

static void put16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>(v >> 8);
}

static uint16_t rand_f16(Rng& r, int e_lo, int e_hi, bool rand_sign) {
    e_lo = std::max(0, e_lo);
    e_hi = std::min(30, std::max(e_lo, e_hi));
    const uint16_t e = static_cast<uint16_t>(e_lo + static_cast<int>(r.u32(static_cast<uint32_t>(e_hi - e_lo + 1))));
    uint16_t m = static_cast<uint16_t>(r.u32(1024));
    if (e == 0 && m == 0) m = 1;
    const uint16_t s = rand_sign && (r.next() & 1) ? 0x8000 : 0;
    return static_cast<uint16_t>(s | (e << 10) | m);
}

// Elements are O(2^-shift).
static std::vector<uint8_t> make_weights(GGMLType t, uint32_t in_dim, uint32_t rows, Rng& r, int shift) {
    uint64_t rb = 0;
    if (!ggml_row_bytes(t, in_dim, &rb)) {
        std::fprintf(stderr, "make_weights: bad shape %s in=%u\n", ggml_type_name(t), in_dim);
        std::abort();
    }
    std::vector<uint8_t> w(static_cast<size_t>(rb) * rows);
    for (auto& b : w) b = static_cast<uint8_t>(r.next());
    const size_t n_el = static_cast<size_t>(in_dim) * rows;
    auto sc = [&](uint8_t* p, int lo, int hi) { put16(p, rand_f16(r, lo - shift, hi - shift, true)); };
    switch (t) {
        case GGMLType::F32: {
            auto* f = reinterpret_cast<float*>(w.data());
            for (size_t i = 0; i < n_el; ++i) f[i] = r.uniform(-1.0f, 1.0f) * std::ldexp(1.0f, -shift);
            break;
        }
        case GGMLType::F16:
            for (size_t i = 0; i < n_el; ++i) put16(&w[2 * i], rand_f16(r, 0, 14 - shift, true));
            break;
        case GGMLType::BF16:
            for (size_t i = 0; i < n_el; ++i) {
                const uint16_t e = static_cast<uint16_t>(100 - shift + r.u32(27));
                put16(&w[2 * i], static_cast<uint16_t>(((r.next() & 1) ? 0x8000 : 0) | (e << 7) | r.u32(128)));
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

// A test weight matrix W [in, out]: raw GGUF bytes + FP32 dequantization.
struct TW {
    GGMLType t = GGMLType::F32;
    uint32_t in = 0, out = 0;
    std::vector<uint8_t> raw;
    std::vector<float> deq;
    void make(GGMLType type, uint32_t in_dim, uint32_t out_dim, Rng& r, int shift) {
        t = type;
        in = in_dim;
        out = out_dim;
        raw = make_weights(type, in_dim, out_dim, r, shift);
        deq = deq_rows(type, raw, in_dim, out_dim);
    }
    // Row concatenation (the merged-tensor layout): this rows then o rows.
    static TW concat(const TW& a, const TW& b) {
        TW c;
        c.t = a.t;
        c.in = a.in;
        c.out = a.out + b.out;
        c.raw = a.raw;
        c.raw.insert(c.raw.end(), b.raw.begin(), b.raw.end());
        c.deq = a.deq;
        c.deq.insert(c.deq.end(), b.deq.begin(), b.deq.end());
        return c;
    }
};

// y = W x in FP64 (W rows of `in` floats).
static std::vector<double> mv(const std::vector<float>& W, uint32_t in, uint32_t out, const std::vector<double>& x,
                              size_t row0 = 0) {
    std::vector<double> y(out);
    for (uint32_t o = 0; o < out; ++o) {
        const float* wr = W.data() + (row0 + o) * in;
        double acc = 0.0;
        for (uint32_t i = 0; i < in; ++i) acc += static_cast<double>(wr[i]) * x[i];
        y[o] = acc;
    }
    return y;
}
static std::vector<double> mv(const TW& w, const std::vector<double>& x) { return mv(w.deq, w.in, w.out, x); }

static std::vector<double> rms_d(const std::vector<double>& x, const float* w, double eps) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * (w ? static_cast<double>(w[i]) : 1.0);
    return y;
}

// NeoX half-split RoPE over the first n_rot dims of x (in place).
static void rope_d(std::vector<double>& x, double pos, uint32_t n_rot, double base) {
    const uint32_t half = n_rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const double ang = pos * std::pow(base, -2.0 * i / static_cast<double>(n_rot));
        const double c = std::cos(ang), s = std::sin(ang);
        const double a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

static std::vector<double> to_d(const float* p, size_t n) { return std::vector<double>(p, p + n); }

static mtl::MatW matw(const TW& w, const MetalBuffer& b) {
    mtl::MatW m;
    m.type = w.t;
    m.w = MetalBinding(b);
    return m;
}

// ===========================================================================
// 1. Gated DeltaNet
// ===========================================================================
struct GdnFixture {
    mtl::GdnDims d;
    TW qkv, z, beta, alpha, out, qkv_gate, beta_alpha;
    std::vector<float> conv, dt, a, norm;
    MetalBuffer b_qkv, b_z, b_beta, b_alpha, b_out, b_qkvg, b_ba, b_conv, b_dt, b_a, b_norm;

    void init(uint64_t seed, GGMLType tq, GGMLType tba, GGMLType tout, int shift) {
        Rng r(seed);
        const uint32_t C = d.conv_dim(), VD = d.value_dim(), H = d.n_v_heads;
        qkv.make(tq, d.n_embd, C, r, shift);
        z.make(tq, d.n_embd, VD, r, shift);
        beta.make(tba, d.n_embd, H, r, shift);
        alpha.make(tba, d.n_embd, H, r, shift);
        out.make(tout, VD, d.n_embd, r, shift);
        qkv_gate = TW::concat(qkv, z);
        beta_alpha = TW::concat(beta, alpha);
        conv = rand_f32(r, static_cast<size_t>(C) * d.conv_kernel, -0.6f, 0.6f);
        dt = rand_f32(r, H, -1.0f, 1.0f);
        a = rand_f32(r, H, -1.5f, -0.2f);  // -exp(A_log) < 0
        norm = rand_f32(r, d.head_v_dim, 0.5f, 1.5f);
        b_qkv = up_u8(qkv.raw);
        b_z = up_u8(z.raw);
        b_beta = up_u8(beta.raw);
        b_alpha = up_u8(alpha.raw);
        b_out = up_u8(out.raw);
        b_qkvg = up_u8(qkv_gate.raw);
        b_ba = up_u8(beta_alpha.raw);
        b_conv = up_f32(conv);
        b_dt = up_f32(dt);
        b_a = up_f32(a);
        b_norm = up_f32(norm);
    }
    mtl::GdnWeights weights(bool merged) const {
        mtl::GdnWeights w;
        if (merged) {
            w.qkv_gate = matw(qkv_gate, b_qkvg);
            w.beta_alpha = matw(beta_alpha, b_ba);
        } else {
            w.qkv = matw(qkv, b_qkv);
            w.gate = matw(z, b_z);
            w.beta = matw(beta, b_beta);
            w.alpha = matw(alpha, b_alpha);
        }
        w.conv = MetalBinding(b_conv);
        w.dt_bias = MetalBinding(b_dt);
        w.ssm_a = MetalBinding(b_a);
        w.norm = MetalBinding(b_norm);
        w.out = matw(out, b_out);
        return w;
    }
};

// Independent FP64 Gated DeltaNet (ARCHITECTURE.md §2.4), one token per step.
struct RefGdn {
    const mtl::GdnDims* d = nullptr;
    const TW *qkv = nullptr, *z = nullptr, *beta = nullptr, *alpha = nullptr, *out = nullptr;
    const float *conv = nullptr, *dt = nullptr, *a = nullptr, *norm = nullptr;
    // Negative-control switches (the production rule is the default).
    bool div_mapping = false;   // h / (n_v / n_k) instead of h % n_k
    bool silu_gate = false;     // silu(z) instead of sigmoid(z)
    bool no_q_scale = false;    // omit 1/sqrt(head_k_dim)
    std::vector<std::vector<double>> hist;  // hist[l - 1] = raw qkv frame l back
    std::vector<double> S;                  // M[h][j][i]

    void reset() {
        hist.assign(d->conv_kernel - 1, std::vector<double>(d->conv_dim(), 0.0));
        S.assign(static_cast<size_t>(d->n_v_heads) * d->head_v_dim * d->head_k_dim, 0.0);
    }
    template <typename F>
    void bind(const F& f) {
        d = &f.d;
        qkv = &f.qkv;
        z = &f.z;
        beta = &f.beta;
        alpha = &f.alpha;
        out = &f.out;
        conv = f.conv.data();
        dt = f.dt.data();
        a = f.a.data();
        norm = f.norm.data();
        reset();
    }
    std::vector<double> step(const std::vector<double>& x) {
        const uint32_t C = d->conv_dim(), KD = d->key_dim(), H = d->n_v_heads, dk = d->head_k_dim,
                       dv = d->head_v_dim, K = d->conv_kernel;
        const double eps = d->eps;
        const auto raw = mv(*qkv, x);
        const auto zz = mv(*z, x);
        const auto br = mv(*beta, x);
        const auto ar = mv(*alpha, x);
        std::vector<double> c(C);
        for (uint32_t ch = 0; ch < C; ++ch) {
            double acc = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t lag = K - 1 - k;
                const double xv = lag == 0 ? raw[ch] : hist[lag - 1][ch];
                acc += static_cast<double>(conv[static_cast<size_t>(ch) * K + k]) * xv;
            }
            c[ch] = silu_d(acc);
        }
        if (K > 1) {
            for (uint32_t l = K - 1; l >= 2; --l) hist[l - 1] = hist[l - 2];
            hist[0] = raw;
        }
        auto l2 = [&](size_t off) {
            double ss = 0;
            for (uint32_t i = 0; i < dk; ++i) ss += c[off + i] * c[off + i];
            const double inv = 1.0 / std::sqrt(ss + eps);
            for (uint32_t i = 0; i < dk; ++i) c[off + i] *= inv;
        };
        for (uint32_t h = 0; h < 2 * d->n_k_heads; ++h) l2(static_cast<size_t>(h) * dk);
        std::vector<double> y(static_cast<size_t>(H) * dv);
        const double scale = no_q_scale ? 1.0 : 1.0 / std::sqrt(static_cast<double>(dk));
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t hk = div_mapping ? h / (H / d->n_k_heads) : h % d->n_k_heads;
            const double* q = &c[static_cast<size_t>(hk) * dk];
            const double* kk = &c[KD + static_cast<size_t>(hk) * dk];
            const double* v = &c[2 * KD + static_cast<size_t>(h) * dv];
            const double b = sigmoid_d(br[h]);
            const double g = softplus_d(ar[h] + dt[h]) * a[h];
            const double decay = std::exp(g);
            std::vector<double> o(dv);
            for (uint32_t j = 0; j < dv; ++j) {
                double* M = &S[(static_cast<size_t>(h) * dv + j) * dk];
                double dot = 0;
                for (uint32_t i = 0; i < dk; ++i) {
                    M[i] *= decay;
                    dot += M[i] * kk[i];
                }
                const double delta = (v[j] - dot) * b;
                double dq = 0;
                for (uint32_t i = 0; i < dk; ++i) {
                    M[i] += delta * kk[i];
                    dq += M[i] * q[i];
                }
                o[j] = dq * scale;
            }
            const auto on = rms_d(o, norm, eps);
            for (uint32_t j = 0; j < dv; ++j) {
                const double zv = zz[static_cast<size_t>(h) * dv + j];
                y[static_cast<size_t>(h) * dv + j] = on[j] * (silu_gate ? silu_d(zv) : sigmoid_d(zv));
            }
        }
        return mv(*out, y);
    }
};

// Runs the Metal layer over x [T][n_embd] in the given chunk sizes.
static bool run_gdn(GdnFixture& f, bool merged, const std::vector<float>& x, uint32_t T,
                    const std::vector<uint32_t>& chunks, mtl::GdnState* st, std::vector<float>* y, std::string* err) {
    const uint32_t n = f.d.n_embd;
    MetalBuffer bx = up_f32(x), by = zeros(static_cast<size_t>(n) * T);
    const mtl::GdnWeights w = f.weights(merged);
    uint32_t t0 = 0;
    for (uint32_t c : chunks) {
        const MetalBinding xb(bx, static_cast<uint64_t>(t0) * n * 4), yb(by, static_cast<uint64_t>(t0) * n * 4);
        if (!g_ctx->run_batch([&] { return mtl::gdn_forward(*g_ctx, f.d, w, xb, c, st, yb, err); }, err)) return false;
        t0 += c;
    }
    if (t0 != T) {
        *err = "chunks do not cover T";
        return false;
    }
    *y = rd_f32(by, static_cast<size_t>(n) * T);
    return true;
}

static void gdn_case(const mtl::GdnDims& d, uint32_t T, uint64_t seed, GGMLType tq, GGMLType tba, GGMLType tout,
                     int shift, bool controls) {
    GdnFixture f;
    f.d = d;
    f.init(seed, tq, tba, tout, shift);
    Rng r(seed ^ 0xABCDu);
    const auto x = rand_f32(r, static_cast<size_t>(d.n_embd) * T, -1.0f, 1.0f);
    RefGdn ref;
    ref.bind(f);
    std::vector<double> want;
    for (uint32_t t = 0; t < T; ++t) {
        const auto y = ref.step(to_d(x.data() + static_cast<size_t>(t) * d.n_embd, d.n_embd));
        want.insert(want.end(), y.begin(), y.end());
    }
    CHECK_MSG(max_abs(want) > 0.05, "fixture output too small: " + std::to_string(max_abs(want)));

    mtl::GdnState st;
    std::string err;
    CHECK_MSG(st.init(*g_ctx, d, &err), err);
    std::vector<float> y_chunk, y_step, y_mixed, y_merged;
    std::vector<uint32_t> steps(T, 1), mixed;
    for (uint32_t left = T, c = 4; left > 0; c = c == 4 ? 1 : (c == 1 ? 3 : 4)) {
        const uint32_t n = std::min(c, left);
        mixed.push_back(n);
        left -= n;
    }
    CHECK_MSG(run_gdn(f, false, x, T, {T}, &st, &y_chunk, &err), err);
    // Final recurrent + conv state vs the reference after T tokens.
    {
        const uint32_t dk = d.head_k_dim;
        const auto ssm = rd_f32(st.ssm(), ref.S.size());
        CHECK_MSG(max_abs_err(ssm, ref.S) <= 1e-4, "ssm state " + errs(max_abs_err(ssm, ref.S)));
        double ce = 0;
        const auto cs = rd_f32(st.conv(), static_cast<size_t>(d.conv_kernel - 1) * d.conv_dim());
        for (uint32_t l = 0; l + 1 < d.conv_kernel; ++l)
            for (uint32_t ch = 0; ch < d.conv_dim(); ++ch)
                ce = std::max(ce, std::fabs(cs[static_cast<size_t>(l) * d.conv_dim() + ch] - ref.hist[l][ch]));
        CHECK_MSG(ce <= 1e-4, "conv state err " + std::to_string(ce));
        (void)dk;
    }
    st.reset();
    CHECK_MSG(run_gdn(f, false, x, T, steps, &st, &y_step, &err), err);
    st.reset();
    CHECK_MSG(run_gdn(f, false, x, T, mixed, &st, &y_mixed, &err), err);
    st.reset();
    CHECK_MSG(run_gdn(f, true, x, T, {T}, &st, &y_merged, &err), err);
    double e = max_abs_err(y_chunk, want);
    CHECK_MSG(e <= 1e-4, "chunked vs FP64 ref " + errs(e));
    e = max_abs_err(y_step, want);
    CHECK_MSG(e <= 1e-4, "step-by-step vs FP64 ref " + errs(e));
    e = max_abs_err(y_chunk, y_step);
    CHECK_MSG(e <= 1e-6, "chunked vs step-by-step " + errs(e));
    e = max_abs_err(y_mixed, y_step);
    CHECK_MSG(e <= 1e-6, "mixed chunks vs step-by-step " + errs(e));
    e = max_abs_err(y_merged, y_chunk);
    CHECK_MSG(e <= 1e-6, "merged qkv_gate/beta_alpha vs separate " + errs(e));

    if (!controls) return;
    // Negative controls: each named red-team bug moves the output far past
    // the tolerance, so the parity check above really pins the rule.
    auto ctrl = [&](const char* what, const std::function<void(RefGdn&)>& set) {
        RefGdn bad;
        bad.bind(f);
        set(bad);
        std::vector<double> yb;
        for (uint32_t t = 0; t < T; ++t) {
            const auto y = bad.step(to_d(x.data() + static_cast<size_t>(t) * d.n_embd, d.n_embd));
            yb.insert(yb.end(), y.begin(), y.end());
        }
        const double diff = max_abs_err(y_chunk, yb);
        CHECK_MSG(diff > 1e-2, std::string("negative control '") + what + "' indistinguishable: " + std::to_string(diff));
    };
    ctrl("h / 2 QK head mapping", [](RefGdn& g) { g.div_mapping = true; });
    ctrl("silu output gate", [](RefGdn& g) { g.silu_gate = true; });
    ctrl("missing 1/sqrt(head_k_dim)", [](RefGdn& g) { g.no_q_scale = true; });
}

static void test_gdn_small() {
    mtl::GdnDims d;
    d.n_embd = 256;
    d.n_k_heads = 4;
    d.n_v_heads = 8;
    d.head_k_dim = 32;
    d.head_v_dim = 16;
    d.conv_kernel = 4;
    d.eps = 1e-6f;
    gdn_case(d, 11, 31, GGMLType::Q8_0, GGMLType::F16, GGMLType::Q4_0, 4, true);
    gdn_case(d, 6, 32, GGMLType::Q4_K, GGMLType::Q8_0, GGMLType::Q8_0, 4, false);
}

static void test_gdn_real_dims() {
    mtl::GdnDims d;
    d.n_embd = 2048;
    d.n_k_heads = 16;
    d.n_v_heads = 32;
    d.head_k_dim = 128;
    d.head_v_dim = 128;
    d.conv_kernel = 4;
    d.eps = 1e-6f;
    gdn_case(d, 5, 77, GGMLType::Q4_K, GGMLType::Q8_0, GGMLType::Q6_K, 6, true);
}

static void test_gdn_errors() {
    mtl::GdnDims d;
    d.n_embd = 256;
    d.n_k_heads = 2;
    d.n_v_heads = 4;
    d.head_k_dim = 512;  // > 256 lanes*registers
    d.head_v_dim = 16;
    d.conv_kernel = 4;
    std::string err;
    mtl::GdnState st;
    CHECK(!st.init(*g_ctx, d, &err) && err.find("head_k_dim") != std::string::npos);
    d.head_k_dim = 32;
    CHECK_MSG(st.init(*g_ctx, d, &err), err);
    mtl::GdnDims d2 = d;
    d2.n_v_heads = 8;
    GdnFixture f;
    f.d = d;
    f.init(5, GGMLType::F32, GGMLType::F32, GGMLType::F32, 3);
    MetalBuffer x = zeros(256), y = zeros(256);
    const auto w = f.weights(false);
    // State built for other dims -> fail closed before encoding.
    CHECK(!g_ctx->run_batch([&] { return mtl::gdn_forward(*g_ctx, d2, w, x, 1, &st, y, &err); }, &err));
    // Missing weight.
    mtl::GdnWeights w2 = w;
    w2.alpha = mtl::MatW();
    CHECK(!g_ctx->run_batch([&] { return mtl::gdn_forward(*g_ctx, d, w2, x, 1, &st, y, &err); }, &err) &&
          err.find("alpha") != std::string::npos);
}

// ===========================================================================
// 2. Qwen Sparse Attention + Block-4 indexer
// ===========================================================================
struct QsaFixture {
    mtl::QsaDims d;
    TW q, k, v, o, iq, ik, qkv;
    std::vector<float> qn, kn, iqn, ikn;
    MetalBuffer b_q, b_k, b_v, b_o, b_iq, b_ik, b_qkv, b_qn, b_kn, b_iqn, b_ikn;

    void init(uint64_t seed, GGMLType tw, GGMLType to, int shift) {
        Rng r(seed);
        const uint32_t hd = d.head_dim, QF = 2 * d.n_head * hd, KV = d.n_kv * hd;
        q.make(tw, d.n_embd, QF, r, shift);
        k.make(tw, d.n_embd, KV, r, shift);
        v.make(tw, d.n_embd, KV, r, shift);
        o.make(to, d.n_head * hd, d.n_embd, r, shift);
        qkv = TW::concat(TW::concat(q, k), v);
        qn = rand_f32(r, hd, 0.5f, 1.5f);
        kn = rand_f32(r, hd, 0.5f, 1.5f);
        b_q = up_u8(q.raw);
        b_k = up_u8(k.raw);
        b_v = up_u8(v.raw);
        b_o = up_u8(o.raw);
        b_qkv = up_u8(qkv.raw);
        b_qn = up_f32(qn);
        b_kn = up_f32(kn);
        if (d.indexer() || d.idx_dim) {
            iq.make(tw, d.n_embd, d.idx_n_head * d.idx_dim, r, shift);
            ik.make(tw, d.n_embd, d.idx_dim, r, shift);
            iqn = rand_f32(r, d.idx_dim, 0.5f, 1.5f);
            ikn = rand_f32(r, d.idx_dim, 0.5f, 1.5f);
            b_iq = up_u8(iq.raw);
            b_ik = up_u8(ik.raw);
            b_iqn = up_f32(iqn);
            b_ikn = up_f32(ikn);
        }
    }
    mtl::QsaWeights weights(bool merged) const {
        mtl::QsaWeights w;
        if (merged) {
            w.qkv = matw(qkv, b_qkv);
        } else {
            w.q = matw(q, b_q);
            w.k = matw(k, b_k);
            w.v = matw(v, b_v);
        }
        w.q_norm = MetalBinding(b_qn);
        w.k_norm = MetalBinding(b_kn);
        w.o = matw(o, b_o);
        if (b_iq.valid()) {
            w.idx_q = matw(iq, b_iq);
            w.idx_k = matw(ik, b_ik);
            w.idx_q_norm = MetalBinding(b_iqn);
            w.idx_k_norm = MetalBinding(b_ikn);
        }
        return w;
    }
};

// Independent FP64 QSA (ARCHITECTURE.md §2.5 + specs/SLICE-3 §2).
struct RefQsa {
    mtl::QsaDims d;
    const TW *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *iq = nullptr, *ik = nullptr;
    const float *qn = nullptr, *kn = nullptr, *iqn = nullptr, *ikn = nullptr;
    // Negative controls.
    bool dense = false;        // ignore the indexer (attend every causal cell)
    bool rotate_all = false;   // RoPE over all head_dim dims
    bool no_gate = false;      // skip sigmoid(gate)
    bool norm_before_pool = false;  // normalize + rotate raw keys before pooling
    std::vector<std::vector<double>> K, V, raw, pooled;
    double margin = INFINITY;  // min selection / relu decision margin seen
    std::vector<std::vector<uint8_t>> sel;  // per step: selected flag per complete block (when sparse)

    template <typename F>
    void bind(const F& f) {
        d = f.d;
        q = &f.q;
        k = &f.k;
        v = &f.v;
        o = &f.o;
        qn = f.qn.data();
        kn = f.kn.data();
        if (!f.iq.deq.empty()) {
            iq = &f.iq;
            ik = &f.ik;
            iqn = f.iqn.data();
            ikn = f.ikn.data();
        }
        reset();
    }
    void reset() {
        K.clear();
        V.clear();
        raw.clear();
        pooled.clear();
        sel.clear();
        margin = INFINITY;
    }
    std::vector<double> step(const std::vector<double>& x) {
        const uint32_t hd = d.head_dim, p = static_cast<uint32_t>(K.size());
        const double eps = d.eps, base = d.rope_base;
        const uint32_t nrot = rotate_all ? hd : d.rope_dim;
        const auto qf = mv(*q, x);
        const auto kr = mv(*k, x);
        const auto vr = mv(*v, x);
        std::vector<double> kc(static_cast<size_t>(d.n_kv) * hd), vc(vr);
        for (uint32_t h = 0; h < d.n_kv; ++h) {
            std::vector<double> kh(kr.begin() + h * hd, kr.begin() + (h + 1) * hd);
            kh = rms_d(kh, kn, eps);
            rope_d(kh, p, nrot, base);
            std::copy(kh.begin(), kh.end(), kc.begin() + h * hd);
        }
        K.push_back(kc);
        V.push_back(vc);
        std::vector<uint8_t> keep(p + 1, 1);
        if (d.indexer() && !dense) {
            const uint32_t I = d.idx_dim, R = d.ratio;
            raw.push_back(mv(*ik, x));
            if ((p + 1) % R == 0) {
                const uint32_t b = (p + 1) / R - 1;
                std::vector<double> m(I, 0.0);
                for (uint32_t r = 0; r < R; ++r) {
                    std::vector<double> rr = raw[b * R + r];
                    if (norm_before_pool) {
                        rr = rms_d(rr, ikn, eps);
                        rope_d(rr, b * R + r, d.idx_rope_dim, base);
                    }
                    for (uint32_t i = 0; i < I; ++i) m[i] += rr[i];
                }
                for (auto& mi : m) mi /= R;
                if (!norm_before_pool) {
                    m = rms_d(m, ikn, eps);
                    rope_d(m, b * R, d.idx_rope_dim, base);
                }
                pooled.push_back(m);
            }
            const auto qi_all = mv(*iq, x);
            std::vector<std::vector<double>> qi(d.idx_n_head);
            for (uint32_t h = 0; h < d.idx_n_head; ++h) {
                qi[h].assign(qi_all.begin() + h * I, qi_all.begin() + (h + 1) * I);
                qi[h] = rms_d(qi[h], iqn, eps);
                rope_d(qi[h], p, d.idx_rope_dim, base);
            }
            const uint32_t n_pool = (p + 1) / R, B = d.budget();
            if (n_pool > B) {
                std::vector<double> sc(n_pool, 0.0);
                for (uint32_t b = 0; b < n_pool; ++b) {
                    double acc = 0;
                    for (uint32_t h = 0; h < d.idx_n_head; ++h) {
                        double dot = 0;
                        for (uint32_t i = 0; i < I; ++i) dot += qi[h][i] * pooled[b][i];
                        margin = std::min(margin, std::fabs(dot));
                        acc += std::max(dot, 0.0);
                    }
                    sc[b] = acc / std::sqrt(static_cast<double>(I));
                }
                std::vector<uint32_t> idx(n_pool);
                std::iota(idx.begin(), idx.end(), 0u);
                std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return sc[a] > sc[b]; });
                if (sc[idx[B - 1]] != sc[idx[B]]) margin = std::min(margin, sc[idx[B - 1]] - sc[idx[B]]);
                std::vector<uint8_t> chosen(n_pool, 0);
                for (uint32_t j = 0; j < B; ++j) chosen[idx[j]] = 1;
                sel.push_back(chosen);
                for (uint32_t c = 0; c < n_pool * R; ++c) keep[c] = chosen[c / R];
            } else {
                sel.push_back(std::vector<uint8_t>(n_pool, 1));
            }
        }
        const uint32_t grp = d.n_head / d.n_kv;
        std::vector<double> att(static_cast<size_t>(d.n_head) * hd);
        for (uint32_t h = 0; h < d.n_head; ++h) {
            std::vector<double> qh(qf.begin() + h * 2 * hd, qf.begin() + h * 2 * hd + hd);
            const double* gate = &qf[static_cast<size_t>(h) * 2 * hd + hd];
            qh = rms_d(qh, qn, eps);
            rope_d(qh, p, nrot, base);
            const uint32_t kvh = h / grp;
            std::vector<double> s;
            std::vector<uint32_t> cells;
            for (uint32_t c = 0; c <= p; ++c) {
                if (!keep[c]) continue;
                double dot = 0;
                for (uint32_t i = 0; i < hd; ++i) dot += qh[i] * K[c][kvh * hd + i];
                s.push_back(dot / std::sqrt(static_cast<double>(hd)));
                cells.push_back(c);
            }
            const double mx = *std::max_element(s.begin(), s.end());
            double l = 0;
            for (double& e : s) {
                e = std::exp(e - mx);
                l += e;
            }
            for (uint32_t i = 0; i < hd; ++i) {
                double acc = 0;
                for (size_t j = 0; j < cells.size(); ++j) acc += s[j] * V[cells[j]][kvh * hd + i];
                acc /= l;
                att[static_cast<size_t>(h) * hd + i] = no_gate ? acc : acc * sigmoid_d(gate[i]);
            }
        }
        return mv(*o, att);
    }
};

static bool run_qsa(QsaFixture& f, bool merged, const std::vector<float>& x, uint32_t T,
                    const std::vector<uint32_t>& chunks, mtl::QsaCache* cache, std::vector<float>* y,
                    std::string* err, std::vector<std::vector<uint32_t>>* masks = nullptr) {
    const uint32_t n = f.d.n_embd;
    MetalBuffer bx = up_f32(x), by = zeros(static_cast<size_t>(n) * T);
    const mtl::QsaWeights w = f.weights(merged);
    uint32_t t0 = 0;
    for (uint32_t c : chunks) {
        const MetalBinding xb(bx, static_cast<uint64_t>(t0) * n * 4), yb(by, static_cast<uint64_t>(t0) * n * 4);
        const uint32_t nb = f.d.indexer() ? (t0 + c) / f.d.ratio : 0;
        MetalBuffer mb;
        if (masks && nb > 0) mb = zeros(static_cast<size_t>(nb) * c);
        if (!g_ctx->run_batch(
                [&] {
                    return mtl::qsa_forward(*g_ctx, f.d, w, xb, c, t0, cache, yb, err,
                                            mb.valid() ? MetalBinding(mb) : MetalBinding());
                },
                err)) {
            return false;
        }
        if (masks) {
            const auto m = mb.valid() ? rd_u32(mb, static_cast<size_t>(nb) * c) : std::vector<uint32_t>();
            for (uint32_t t = 0; t < c; ++t) {
                masks->push_back(nb ? std::vector<uint32_t>(m.begin() + t * nb, m.begin() + (t + 1) * nb)
                                    : std::vector<uint32_t>());
            }
        }
        t0 += c;
    }
    *y = rd_f32(by, static_cast<size_t>(n) * T);
    return t0 == T;
}

static void qsa_case(const mtl::QsaDims& d, uint32_t T, uint64_t seed, GGMLType tw, GGMLType to, int shift,
                     bool controls, const char* label) {
    QsaFixture f;
    f.d = d;
    f.init(seed, tw, to, shift);
    Rng r(seed * 7 + 1);
    const auto x = rand_f32(r, static_cast<size_t>(d.n_embd) * T, -1.0f, 1.0f);
    auto ref_run = [&](const std::function<void(RefQsa&)>& set, RefQsa* keep_ref = nullptr) {
        RefQsa rq;
        rq.bind(f);
        if (set) set(rq);
        std::vector<double> yy;
        for (uint32_t t = 0; t < T; ++t) {
            const auto y = rq.step(to_d(x.data() + static_cast<size_t>(t) * d.n_embd, d.n_embd));
            yy.insert(yy.end(), y.begin(), y.end());
        }
        if (keep_ref) *keep_ref = rq;
        return yy;
    };
    RefQsa ref;
    const auto want = ref_run(nullptr, &ref);
    const std::string L = std::string(label) + ": ";
    CHECK_MSG(max_abs(want) > 0.05, L + "fixture output too small");
    if (d.indexer()) CHECK_MSG(ref.margin > 1e-5, L + "fixture selection margin too small: " + std::to_string(ref.margin));

    mtl::QsaCache cache;
    std::string err;
    CHECK_MSG(cache.init(*g_ctx, d, &err), err);
    std::vector<float> y_chunk, y_step, y_mixed, y_merged;
    std::vector<std::vector<uint32_t>> masks;
    std::vector<uint32_t> steps(T, 1), mixed;
    for (uint32_t left = T, i = 0; left > 0; ++i) {
        const uint32_t c = std::min<uint32_t>(left, (i % 3 == 0) ? 7 : (i % 3 == 1 ? 1 : 5));
        mixed.push_back(c);
        left -= c;
    }
    CHECK_MSG(run_qsa(f, false, x, T, {T}, &cache, &y_chunk, &err), L + err);
    cache.reset();
    CHECK_MSG(run_qsa(f, false, x, T, steps, &cache, &y_step, &err), L + err);
    cache.reset();
    CHECK_MSG(run_qsa(f, false, x, T, mixed, &cache, &y_mixed, &err, &masks), L + err);
    cache.reset();
    CHECK_MSG(run_qsa(f, true, x, T, {T}, &cache, &y_merged, &err), L + err);
    double e = max_abs_err(y_chunk, want);
    CHECK_MSG(e <= 1e-4, L + "prefill vs FP64 ref " + errs(e));
    e = max_abs_err(y_step, want);
    CHECK_MSG(e <= 1e-4, L + "decode steps vs FP64 ref " + errs(e));
    e = max_abs_err(y_mixed, y_step);
    CHECK_MSG(e <= 1e-6, L + "mixed chunks vs steps " + errs(e));
    e = max_abs_err(y_chunk, y_step);
    CHECK_MSG(e <= 1e-6, L + "prefill vs steps " + errs(e));
    e = max_abs_err(y_merged, y_chunk);
    CHECK_MSG(e <= 1e-6, L + "merged attn_qkv vs separate " + errs(e));

    if (d.indexer()) {
        // GPU block selection == reference selection, and never a future block.
        bool same = masks.size() == T;
        uint32_t sparse_steps = 0;
        for (uint32_t t = 0; same && t < T; ++t) {
            const uint32_t n_pool = (t + 1) / d.ratio;
            const auto& m = masks[t];
            for (uint32_t b = 0; b < m.size(); ++b) {
                const uint32_t want_sel = b < n_pool ? ref.sel[t][b] : 0u;
                if (m[b] != want_sel) same = false;
            }
            if (n_pool > d.budget()) ++sparse_steps;
            uint32_t n_sel = 0;
            for (uint32_t b = 0; b < m.size(); ++b) n_sel += m[b];
            if (n_sel != std::min(n_pool, d.budget())) same = false;
        }
        CHECK_MSG(same, L + "GPU block-selection mask differs from the reference");
        const bool sparse = (T / d.ratio) > d.budget();
        if (sparse) CHECK_MSG(sparse_steps > 0, L + "sparse case never exercised selection");
    }

    if (!controls) return;
    auto ctrl = [&](const char* what, const std::function<void(RefQsa&)>& set, bool expect_diff) {
        const auto yb = ref_run(set);
        const double diff = max_abs_err(y_chunk, yb);
        if (expect_diff) {
            CHECK_MSG(diff > 1e-2, L + "negative control '" + what + "' indistinguishable: " + std::to_string(diff));
        } else {
            CHECK_MSG(diff <= 1e-4, L + "'" + what + "' should match: " + std::to_string(diff));
        }
    };
    const bool sparse = d.indexer() && (T / d.ratio) > d.budget();
    // seq <= top_k: the indexer selects everything -> exact dense equivalence.
    ctrl("dense attention", [](RefQsa& q) { q.dense = true; }, sparse);
    ctrl("RoPE over all head dims", [](RefQsa& q) { q.rotate_all = true; }, true);
    ctrl("missing sigmoid(gate)", [](RefQsa& q) { q.no_gate = true; }, true);
    if (sparse) ctrl("norm/RoPE before pooling", [](RefQsa& q) { q.norm_before_pool = true; }, true);
}

static mtl::QsaDims small_qsa(uint32_t top_k) {
    mtl::QsaDims d;
    d.n_embd = 256;
    d.n_head = 4;
    d.n_kv = 2;
    d.head_dim = 32;
    d.rope_dim = 16;
    d.rope_base = 10000.0f;
    d.eps = 1e-6f;
    d.max_ctx = 64;
    d.idx_n_head = 4;
    d.idx_dim = 32;
    d.idx_rope_dim = 16;
    d.ratio = 4;
    d.top_k = top_k;
    return d;
}

static void test_qsa_sparse() { qsa_case(small_qsa(8), 30, 101, GGMLType::Q4_K, GGMLType::Q8_0, 4, true, "sparse"); }

static void test_qsa_dense() {
    qsa_case(small_qsa(32), 30, 102, GGMLType::IQ4_XS, GGMLType::Q8_0, 4, true, "dense seq<=top_k");
    mtl::QsaDims d = small_qsa(0);  // no indexer at all
    qsa_case(d, 9, 103, GGMLType::F16, GGMLType::Q8_0, 4, false, "no indexer");
}

static void test_qsa_real_dims() {
    mtl::QsaDims d;
    d.n_embd = 512;
    d.n_head = 16;
    d.n_kv = 2;
    d.head_dim = 256;
    d.rope_dim = 64;
    d.rope_base = 10000000.0f;
    d.eps = 1e-6f;
    d.max_ctx = 40;
    d.idx_n_head = 4;
    d.idx_dim = 128;
    d.idx_rope_dim = 64;
    d.ratio = 4;
    d.top_k = 16;
    qsa_case(d, 26, 104, GGMLType::Q4_K, GGMLType::Q8_0, 5, true, "real dims");
}

static void test_qsa_errors() {
    mtl::QsaDims d = small_qsa(8);
    d.max_ctx = 8;
    QsaFixture f;
    f.d = d;
    f.init(9, GGMLType::F32, GGMLType::F32, 4);
    mtl::QsaCache cache;
    std::string err;
    CHECK_MSG(cache.init(*g_ctx, d, &err), err);
    MetalBuffer x = zeros(256 * 9), y = zeros(256 * 9);
    const auto w = f.weights(false);
    CHECK(!g_ctx->run_batch([&] { return mtl::qsa_forward(*g_ctx, d, w, x, 9, 0, &cache, y, &err); }, &err) &&
          err.find("context overflow") != std::string::npos);
    mtl::QsaDims bad = d;
    bad.top_k = 2;  // budget 0 blocks
    CHECK(!bad.valid(&err) && err.find("top_k") != std::string::npos);
    bad = d;
    bad.rope_dim = 33;
    CHECK(!bad.valid(&err));
    mtl::QsaWeights w2 = w;
    w2.idx_k = mtl::MatW();  // never silently drop the indexer
    CHECK(!g_ctx->run_batch([&] { return mtl::qsa_forward(*g_ctx, d, w2, x, 1, 0, &cache, y, &err); }, &err) &&
          err.find("idx_k") != std::string::npos);
}

// ===========================================================================
// 3. Token gather + merged MoE + routed-only MoE
// ===========================================================================
static void test_get_rows() {
    Rng r(55);
    const uint32_t n_embd = 256, n_vocab = 40, hc = 4, T = 5;
    for (GGMLType t : {GGMLType::Q4_K, GGMLType::IQ4_XS, GGMLType::Q8_0, GGMLType::F16, GGMLType::BF16}) {
        TW w;
        w.make(t, n_embd, n_vocab, r, 2);
        MetalBuffer bw = up_u8(w.raw);
        const std::vector<int32_t> ids = {3, 0, 39, 3, 17};
        MetalBuffer bi = up_bytes(ids.data(), ids.size() * 4), out = zeros(static_cast<size_t>(n_embd) * hc * T);
        std::string err;
        CHECK_MSG(g_ctx->run_batch(
                      [&] { return mtl::get_rows(*g_ctx, t, bw, n_embd, n_vocab, bi, T, hc, out, &err); }, &err),
                  err);
        const auto got = rd_f32(out, static_cast<size_t>(n_embd) * hc * T);
        bool exact = true;
        for (uint32_t tt = 0; tt < T; ++tt)
            for (uint32_t s = 0; s < hc; ++s)
                for (uint32_t dd = 0; dd < n_embd; ++dd) {
                    const float want = w.deq[static_cast<size_t>(ids[tt]) * n_embd + dd];
                    const float g = got[(static_cast<size_t>(tt) * hc + s) * n_embd + dd];
                    if (std::memcmp(&want, &g, 4) != 0) exact = false;
                }
        CHECK_MSG(exact, std::string("get_rows not bit-exact for ") + ggml_type_name(t));
    }
    // Out-of-range id -> NaN, never an out-of-range read.
    TW w;
    w.make(GGMLType::Q8_0, 64, 4, r, 2);
    MetalBuffer bw = up_u8(w.raw);
    const int32_t bad[2] = {4, -1};
    MetalBuffer bi = up_bytes(bad, 8), out = zeros(64 * 2);
    std::string err;
    CHECK_MSG(g_ctx->run_batch([&] { return mtl::get_rows(*g_ctx, GGMLType::Q8_0, bw, 64, 4, bi, 2, 1, out, &err); },
                               &err),
              err);
    const auto got = rd_f32(out, 128);
    CHECK(std::isnan(got[0]) && std::isnan(got[64]));
}

static void test_moe_merged(uint32_t T) {
    const uint32_t n_embd = 256, n_expert = 16, k = 4, n_ff = 256, n_ff_sh = 256;
    Rng r(808);
    TW router, gate, up, down, gsh, ush, dsh, sgi;
    router.make(GGMLType::F32, n_embd, n_expert, r, 0);
    gate.make(GGMLType::Q4_K, n_embd, n_ff * n_expert, r, 4);
    up.make(GGMLType::Q4_K, n_embd, n_ff * n_expert, r, 4);
    down.make(GGMLType::IQ4_XS, n_ff, n_embd * n_expert, r, 4);
    gsh.make(GGMLType::Q8_0, n_embd, n_ff_sh, r, 4);
    ush.make(GGMLType::Q8_0, n_embd, n_ff_sh, r, 4);
    dsh.make(GGMLType::Q6_K, n_ff_sh, n_embd, r, 4);
    sgi.make(GGMLType::F32, n_embd, 1, r, 3);
    // Merged gate_up: per expert e, gate rows then up rows.
    uint64_t rb = 0;
    ggml_row_bytes(GGMLType::Q4_K, n_embd, &rb);
    std::vector<uint8_t> gu;
    for (uint32_t e = 0; e < n_expert; ++e) {
        gu.insert(gu.end(), gate.raw.begin() + rb * n_ff * e, gate.raw.begin() + rb * n_ff * (e + 1));
        gu.insert(gu.end(), up.raw.begin() + rb * n_ff * e, up.raw.begin() + rb * n_ff * (e + 1));
    }
    const auto x = rand_f32(r, static_cast<size_t>(n_embd) * T, -1, 1);
    MetalBuffer b_r = up_u8(router.raw), b_g = up_u8(gate.raw), b_u = up_u8(up.raw), b_gu = up_u8(gu),
                b_d = up_u8(down.raw), b_gs = up_u8(gsh.raw), b_us = up_u8(ush.raw), b_ds = up_u8(dsh.raw),
                b_sgi = up_u8(sgi.raw), b_x = up_f32(x);
    mtl::MoeWeights w;
    w.router = b_r;
    w.gate_exps_type = w.up_exps_type = GGMLType::Q4_K;
    w.gate_exps = b_g;
    w.up_exps = b_u;
    w.down_exps_type = GGMLType::IQ4_XS;
    w.down_exps = b_d;
    w.shared_gate_inp = b_sgi;
    w.gate_sh_type = w.up_sh_type = GGMLType::Q8_0;
    w.gate_sh = b_gs;
    w.up_sh = b_us;
    w.down_sh_type = GGMLType::Q6_K;
    w.down_sh = b_ds;
    mtl::MoeWeights wm = w;
    wm.gate_exps = wm.up_exps = MetalBinding();
    wm.gate_up_exps_type = GGMLType::Q4_K;
    wm.gate_up_exps = b_gu;
    std::string err;
    for (int shared = 1; shared >= 0; --shared) {
        const mtl::MoeDims md{n_embd, n_expert, k, n_ff, shared ? n_ff_sh : 0u};
        MetalBuffer o1 = zeros(static_cast<size_t>(n_embd) * T), o2 = zeros(static_cast<size_t>(n_embd) * T);
        CHECK_MSG(g_ctx->run_batch([&] { return mtl::moe_ffn_forward(*g_ctx, md, w, b_x, T, o1, &err); }, &err), err);
        CHECK_MSG(g_ctx->run_batch([&] { return mtl::moe_ffn_forward(*g_ctx, md, wm, b_x, T, o2, &err); }, &err), err);
        const auto a = rd_f32(o1, static_cast<size_t>(n_embd) * T), b = rd_f32(o2, static_cast<size_t>(n_embd) * T);
        CHECK_MSG(max_abs_err(a, b) == 0.0, "merged gate_up != separate: " + errs(max_abs_err(a, b)));
        // FP64 reference (router decisions + experts).
        std::vector<double> ref;
        double gap = INFINITY;
        for (uint32_t t = 0; t < T; ++t) {
            const auto xt = to_d(x.data() + static_cast<size_t>(t) * n_embd, n_embd);
            const auto lg = mv(router, xt);
            std::vector<uint32_t> idx(n_expert);
            std::iota(idx.begin(), idx.end(), 0u);
            std::stable_sort(idx.begin(), idx.end(), [&](uint32_t p, uint32_t q) { return lg[p] > lg[q]; });
            gap = std::min(gap, lg[idx[k - 1]] - lg[idx[k]]);
            const double mx = lg[idx[0]];
            double sum = 0, top = 0;
            for (double v : lg) sum += std::exp(v - mx);
            for (uint32_t j = 0; j < k; ++j) top += std::exp(lg[idx[j]] - mx) / sum;
            std::vector<double> acc(n_embd, 0.0);
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t e = idx[j];
                const double wt = (std::exp(lg[e] - mx) / sum) / top;
                const auto g = mv(gate.deq, n_embd, n_ff, xt, static_cast<size_t>(e) * n_ff);
                const auto u = mv(up.deq, n_embd, n_ff, xt, static_cast<size_t>(e) * n_ff);
                std::vector<double> h(n_ff);
                for (uint32_t i = 0; i < n_ff; ++i) h[i] = static_cast<float>(silu_d(g[i]) * u[i]);
                const auto dn = mv(down.deq, n_ff, n_embd, h, static_cast<size_t>(e) * n_embd);
                for (uint32_t dd = 0; dd < n_embd; ++dd) acc[dd] += wt * dn[dd];
            }
            if (shared) {
                const auto g = mv(gsh, xt), u = mv(ush, xt);
                std::vector<double> h(n_ff_sh);
                for (uint32_t i = 0; i < n_ff_sh; ++i) h[i] = silu_d(g[i]) * u[i];
                const auto dn = mv(dsh, h);
                const double sg = sigmoid_d(mv(sgi, xt)[0]);
                for (uint32_t dd = 0; dd < n_embd; ++dd) acc[dd] += sg * dn[dd];
            }
            ref.insert(ref.end(), acc.begin(), acc.end());
        }
        CHECK_MSG(gap > 1e-4, "router margin too small: " + std::to_string(gap));
        CHECK_MSG(max_abs_err(a, ref) <= 1e-3, std::string(shared ? "shared" : "routed-only") + " moe " +
                                                   errs(max_abs_err(a, ref)));
    }
}

static void test_hc_mix_merged() {
    const uint32_t n = 256, hc = 4, lr = 32, T = 3, HD = n * hc;
    Rng r(4242);
    TW down, inj, up;
    down.make(GGMLType::Q4_K, HD, lr, r, 5);
    inj.make(GGMLType::Q4_K, HD, hc, r, 5);
    up.make(GGMLType::Q8_0, lr, HD, r, 3);
    const TW di = TW::concat(down, inj);
    const auto norm = rand_f32(r, HD, 0.5f, 1.5f);
    const auto x = rand_f32(r, static_cast<size_t>(HD) * T, -2, 2);
    MetalBuffer b_d = up_u8(down.raw), b_i = up_u8(inj.raw), b_u = up_u8(up.raw), b_di = up_u8(di.raw),
                b_n = up_f32(norm), b_x = up_f32(x);
    mtl::HcDims hd{n, hc, lr, 1e-6f};
    mtl::HcMixWeights ws, wm;
    ws.norm = wm.norm = b_n;
    ws.norm_len = wm.norm_len = HD;
    ws.down = matw(down, b_d);
    ws.inject = matw(inj, b_i);
    ws.up = wm.up = matw(up, b_u);
    wm.down_inject = matw(di, b_di);
    MetalBuffer m1 = zeros(n * T), m2 = zeros(n * T), i1 = zeros(hc * T), i2 = zeros(hc * T);
    std::string err;
    CHECK_MSG(g_ctx->run_batch([&] { return mtl::hc_mix(*g_ctx, hd, ws, b_x, T, m1, i1, &err); }, &err), err);
    CHECK_MSG(g_ctx->run_batch([&] { return mtl::hc_mix(*g_ctx, hd, wm, b_x, T, m2, i2, &err); }, &err), err);
    std::vector<double> rm, ri;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<double> xn(HD);
        for (uint32_t s = 0; s < hc; ++s) {
            const auto part = rms_d(to_d(x.data() + static_cast<size_t>(t) * HD + s * n, n), norm.data() + s * n, 1e-6);
            std::copy(part.begin(), part.end(), xn.begin() + s * n);
        }
        auto lo = mv(down, xn);
        for (auto& v : lo) v = silu_d(v / hc);
        const auto g = mv(up, lo);
        for (uint32_t dd = 0; dd < n; ++dd) {
            double acc = 0;
            for (uint32_t s = 0; s < hc; ++s) acc += xn[s * n + dd] * sigmoid_d(g[s * n + dd]);
            rm.push_back(acc / hc);
        }
        const auto ij = mv(inj, xn);
        for (uint32_t s = 0; s < hc; ++s) ri.push_back(ij[s] / hc);
    }
    CHECK_MSG(max_abs_err(rd_f32(m1, n * T), rm) <= 1e-4, "hc_mix mixed " + errs(max_abs_err(rd_f32(m1, n * T), rm)));
    CHECK_MSG(max_abs_err(rd_f32(i1, hc * T), ri) <= 1e-4, "hc_mix inject " + errs(max_abs_err(rd_f32(i1, hc * T), ri)));
    CHECK(max_abs_err(rd_f32(m2, n * T), rd_f32(m1, n * T)) == 0.0);
    CHECK(max_abs_err(rd_f32(i2, hc * T), rd_f32(i1, hc * T)) == 0.0);
}

// ===========================================================================
// 4. GGUF writer + synthetic tokenizer (test-only)
// ===========================================================================
struct Buf {
    std::vector<uint8_t> b;
    void raw(const void* p, size_t n) {
        const auto* c = static_cast<const uint8_t*>(p);
        b.insert(b.end(), c, c + n);
    }
    template <typename T>
    void put(T v) {
        raw(&v, sizeof(v));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        raw(s.data(), s.size());
    }
};

struct KV {
    std::string key;
    std::vector<uint8_t> val;  // u32 type + payload
};

template <typename T>
static KV kv_scalar(const std::string& k, GGUFValueType t, T v) {
    Buf b;
    b.put<uint32_t>(static_cast<uint32_t>(t));
    b.put<T>(v);
    return {k, b.b};
}
static KV kv_u32(const std::string& k, uint32_t v) { return kv_scalar(k, GGUFValueType::UINT32, v); }
static KV kv_f32(const std::string& k, float v) { return kv_scalar(k, GGUFValueType::FLOAT32, v); }
static KV kv_str(const std::string& k, const std::string& v) {
    Buf b;
    b.put<uint32_t>(static_cast<uint32_t>(GGUFValueType::STRING));
    b.str(v);
    return {k, b.b};
}
template <typename T>
static KV kv_arr(const std::string& k, GGUFValueType et, const std::vector<T>& v) {
    Buf b;
    b.put<uint32_t>(static_cast<uint32_t>(GGUFValueType::ARRAY));
    b.put<uint32_t>(static_cast<uint32_t>(et));
    b.put<uint64_t>(v.size());
    for (const T& x : v) b.put<T>(x);
    return {k, b.b};
}
static KV kv_arr_u32(const std::string& k, const std::vector<uint32_t>& v) { return kv_arr(k, GGUFValueType::UINT32, v); }
static KV kv_arr_i32(const std::string& k, const std::vector<int32_t>& v) { return kv_arr(k, GGUFValueType::INT32, v); }
static KV kv_arr_u64(const std::string& k, const std::vector<uint64_t>& v) { return kv_arr(k, GGUFValueType::UINT64, v); }
static KV kv_arr_str(const std::string& k, const std::vector<std::string>& v) {
    Buf b;
    b.put<uint32_t>(static_cast<uint32_t>(GGUFValueType::ARRAY));
    b.put<uint32_t>(static_cast<uint32_t>(GGUFValueType::STRING));
    b.put<uint64_t>(v.size());
    for (const auto& s : v) b.str(s);
    return {k, b.b};
}

struct TSpec {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type;
    std::vector<uint8_t> data;
};

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

static std::vector<uint8_t> build_gguf(const std::vector<KV>& kvs, const std::vector<TSpec>& ts, uint32_t align = 32) {
    Buf b;
    b.put<uint32_t>(0x46554747u);
    b.put<uint32_t>(3);
    b.put<uint64_t>(ts.size());
    b.put<uint64_t>(kvs.size());
    for (const auto& kv : kvs) {
        b.str(kv.key);
        b.raw(kv.val.data(), kv.val.size());
    }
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
        b.put<uint64_t>(offs[i]);
    }
    const uint64_t data_start = align_up(b.b.size(), align);
    b.b.resize(data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.b.resize(data_start + offs[i], 0);
        b.raw(ts[i].data.data(), ts[i].data.size());
    }
    return b.b;
}

static uint32_t ref_b2u(uint8_t b) {
    static uint32_t map[256];
    static bool init = false;
    if (!init) {
        uint32_t n = 0;
        for (int x = 0; x < 256; ++x) {
            const bool keep = (x >= '!' && x <= '~') || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE && x <= 0xFF);
            map[x] = keep ? static_cast<uint32_t>(x) : 256 + n++;
        }
        init = true;
    }
    return map[b];
}
static std::string cp_utf8(uint32_t cp) {
    std::string s;
    utf8_append(&s, cp);
    return s;
}
static std::string bl(const std::string& raw) {
    std::string s;
    for (unsigned char c : raw) s += cp_utf8(ref_b2u(c));
    return s;
}

struct SynthVocab {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    int32_t id(const std::string& t) const {
        for (size_t i = 0; i < tokens.size(); ++i)
            if (tokens[i] == t) return static_cast<int32_t>(i);
        return -1;
    }
};

static SynthVocab make_vocab() {
    SynthVocab v;
    for (int b = 0; b < 256; ++b) {
        v.tokens.push_back(cp_utf8(ref_b2u(static_cast<uint8_t>(b))));
        v.types.push_back(1);
    }
    const char* merged[] = {"he", "ll", "hell", "hello", " w", "or", " wor", "ld", " world", "\xC3\xA9"};
    for (const char* m : merged) {
        v.tokens.push_back(bl(m));
        v.types.push_back(1);
    }
    const std::pair<const char*, int> specials[] = {
        {"<|endoftext|>", 3}, {"<|im_start|>", 3}, {"<|im_end|>", 3}, {"<think>", 4}, {"</think>", 4},
    };
    for (const auto& [t, ty] : specials) {
        v.tokens.push_back(t);
        v.types.push_back(ty);
    }
    const std::pair<const char*, const char*> mg[] = {
        {"h", "e"}, {"l", "l"}, {"he", "ll"}, {"hell", "o"}, {" ", "w"}, {"o", "r"}, {" w", "or"},
        {"l", "d"}, {" wor", "ld"}, {"\xC3", "\xA9"},
    };
    for (const auto& [a, b] : mg) v.merges.push_back(bl(a) + " " + bl(b));
    return v;
}

// ===========================================================================
// 5. Synthetic qwen4exp model: 4 layers (3 Gated DeltaNet + 1 QSA with the
//    Block-4 indexer), PLE at il = 1, hc = 4, 16-expert top-4 MoE + shared
//    expert, quantized weights, NVMe Engram; merged and separate layouts
//    carry byte-identical weights.
// ===========================================================================
namespace synth {
constexpr uint32_t kN = 256, kHc = 4, kLr = 32, kL = 4, kHD = kN * kHc;
constexpr uint32_t kNk = 2, kNv = 4, kDk = 64, kDv = 64, kConvK = 4;
constexpr uint32_t kHeads = 4, kKv = 2, kHdim = 64, kRope = 16, kIdxH = 4, kIdxD = 32, kTopK = 8, kRatio = 4;
constexpr uint32_t kE = 16, kK = 4, kFf = 256, kFfSh = 256;
constexpr uint32_t kRowElems = 32, kRows = 48, kPleLayer = 1;
const uint64_t kMult[3] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull};
const uint64_t kVocabSz[4] = {7, 11, 13, 17};
const uint64_t kOffs[4] = {0, 7, 18, 31};
constexpr float kRopeBase = 10000.0f;
}  // namespace synth

struct BuildOpts {
    bool merged = false;
    bool drop_indexer = false;     // indexer configured but tensors missing
    bool drop_ssm_a = false;       // no ssm_a at all on layer 0
    bool bad_out_shape = false;    // ssm_out with the wrong output width
    bool transposed_conv = false;  // ssm_conv1d written as [C, K] instead of [K, C]
    uint32_t ple_layer = synth::kPleLayer;
    uint32_t block_count = synth::kL;
};

struct SynthModel {
    SynthVocab vocab;
    uint32_t n_vocab = 0;
    int32_t eos = 0;
    std::map<std::string, TW> m;                  // canonical (separate) matrices; experts flattened
    std::map<std::string, std::vector<float>> v;  // FP32 vectors
    TW engram;                                     // [kRowElems, kRows]
    float engram_scale = 0.75f;

    void mat(const std::string& name, GGMLType t, uint32_t in, uint32_t out, Rng& r, int shift) {
        m[name].make(t, in, out, r, shift);
    }
    void vec(const std::string& name, size_t n, float lo, float hi, Rng& r) { v[name] = rand_f32(r, n, lo, hi); }

    void init(uint64_t seed, bool tool_tokens = false) {
        using namespace synth;
        vocab = make_vocab();
        if (tool_tokens) {
            vocab.tokens.insert(vocab.tokens.end(), {"<tool_call>", "</tool_call>"});
            vocab.types.insert(vocab.types.end(), {4, 4});
        }
        n_vocab = static_cast<uint32_t>(vocab.tokens.size());
        eos = vocab.id("<|endoftext|>");
        Rng r(seed);
        mat("token_embd.weight", GGMLType::Q8_0, kN, n_vocab, r, 0);
        mat("output.weight", GGMLType::Q6_K, kN, n_vocab, r, 3);
        vec("output_hc_norm.weight", kHD, 0.5f, 1.5f, r);
        mat("output_hc_down.weight", GGMLType::Q4_K, kHD, kLr, r, 5);
        mat("output_hc_up.weight", GGMLType::Q8_0, kLr, kHD, r, 1);
        engram.make(GGMLType::Q8_0, kRowElems, kRows, r, 1);
        for (uint32_t il = 0; il < kL; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            if (il == kPleLayer || il == 2) {  // il = 2 weights serve the ple.layers = [2] variant
                mat(b + "ple_key.weight", GGMLType::Q8_0, kRowElems * 4, kHD, r, 2);
                mat(b + "ple_value.weight", GGMLType::Q8_0, kRowElems * 4, kN, r, 2);
                vec(b + "ple_norm_key.weight", kHD, 0.5f, 1.5f, r);
                vec(b + "ple_norm_query.weight", kN, 0.5f, 1.5f, r);  // shared across streams
                vec(b + "ple_norm_conv.weight", kHD, 0.5f, 1.5f, r);
                vec(b + "ple_conv1d.weight", static_cast<size_t>(kHD) * 4, -0.6f, 0.6f, r);
            }
            for (const char* which : {"hc_attn", "hc_ffn"}) {
                const std::string p = b + which;
                vec(p + "_norm.weight", kHD, 0.5f, 1.5f, r);
                mat(p + "_down.weight", GGMLType::Q4_K, kHD, kLr, r, 5);
                mat(p + "_inject.weight", GGMLType::Q4_K, kHD, kHc, r, 5);
                mat(p + "_up.weight", GGMLType::Q8_0, kLr, kHD, r, 1);
            }
            if ((il + 1) % 4 != 0) {
                const uint32_t C = 2 * kNk * kDk + kNv * kDv, VD = kNv * kDv;
                mat(b + "attn_qkv.weight", GGMLType::IQ4_XS, kN, C, r, 3);
                mat(b + "attn_gate.weight", GGMLType::IQ4_XS, kN, VD, r, 3);
                mat(b + "ssm_beta.weight", GGMLType::Q8_0, kN, kNv, r, 3);
                mat(b + "ssm_alpha.weight", GGMLType::Q8_0, kN, kNv, r, 3);
                vec(b + "ssm_conv1d.weight", static_cast<size_t>(C) * kConvK, -0.6f, 0.6f, r);
                vec(b + "ssm_dt.bias", kNv, -1.0f, 1.0f, r);
                vec(b + "ssm_a", kNv, -1.5f, -0.2f, r);
                vec(b + "ssm_norm.weight", kDv, 0.5f, 1.5f, r);
                mat(b + "ssm_out.weight", GGMLType::Q4_K, VD, kN, r, 4);
            } else {
                mat(b + "attn_q.weight", GGMLType::Q4_K, kN, 2 * kHeads * kHdim, r, 3);
                mat(b + "attn_k.weight", GGMLType::Q4_K, kN, kKv * kHdim, r, 3);
                mat(b + "attn_v.weight", GGMLType::Q4_K, kN, kKv * kHdim, r, 3);
                vec(b + "attn_q_norm.weight", kHdim, 0.5f, 1.5f, r);
                vec(b + "attn_k_norm.weight", kHdim, 0.5f, 1.5f, r);
                mat(b + "attn_output.weight", GGMLType::Q5_K, kHeads * kHdim, kN, r, 4);
                mat(b + "indexer.q_proj.weight", GGMLType::Q8_0, kN, kIdxH * kIdxD, r, 3);
                mat(b + "indexer.k_proj.weight", GGMLType::Q8_0, kN, kIdxD, r, 3);
                vec(b + "indexer.q_norm.weight", kIdxD, 0.5f, 1.5f, r);
                vec(b + "indexer.k_norm.weight", kIdxD, 0.5f, 1.5f, r);
            }
            mat(b + "ffn_gate_inp.weight", GGMLType::F32, kN, kE, r, 1);
            mat(b + "ffn_gate_exps.weight", GGMLType::Q4_K, kN, kFf * kE, r, 3);
            mat(b + "ffn_up_exps.weight", GGMLType::Q4_K, kN, kFf * kE, r, 3);
            mat(b + "ffn_down_exps.weight", GGMLType::IQ4_XS, kFf, kN * kE, r, 4);
            mat(b + "ffn_gate_inp_shexp.weight", GGMLType::F32, kN, 1, r, 3);
            mat(b + "ffn_gate_shexp.weight", GGMLType::Q8_0, kN, kFfSh, r, 3);
            mat(b + "ffn_up_shexp.weight", GGMLType::Q8_0, kN, kFfSh, r, 3);
            mat(b + "ffn_down_shexp.weight", GGMLType::Q6_K, kFfSh, kN, r, 4);
        }
    }

    std::vector<KV> kvs(const BuildOpts& o) const {
        using namespace synth;
        const std::string p = "qwen4exp.";
        std::vector<uint32_t> cr(o.block_count, 0);
        for (uint32_t il = 0; il < o.block_count; ++il) cr[il] = (il + 1) % 4 == 0 ? kRatio : 0;
        return {
            kv_str("general.architecture", "qwen4exp"),
            kv_u32(p + "block_count", o.block_count),
            kv_u32(p + "embedding_length", kN),
            kv_u32(p + "attention.head_count", kHeads),
            kv_u32(p + "attention.head_count_kv", kKv),
            kv_u32(p + "attention.key_length", kHdim),
            kv_u32(p + "attention.value_length", kHdim),
            kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            kv_f32(p + "rope.freq_base", kRopeBase),
            kv_u32(p + "rope.dimension_count", kRope),
            kv_arr_i32(p + "rope.dimension_sections", {3, 3, 2, 0}),
            kv_u32(p + "expert_count", kE),
            kv_u32(p + "expert_used_count", kK),
            kv_u32(p + "expert_feed_forward_length", kFf),
            kv_u32(p + "expert_shared_feed_forward_length", kFfSh),
            kv_u32(p + "ssm.conv_kernel", kConvK),
            kv_u32(p + "ssm.inner_size", kNv * kDv),
            kv_u32(p + "ssm.state_size", kDk),
            kv_u32(p + "ssm.time_step_rank", kNv),
            kv_u32(p + "ssm.group_count", kNk),
            kv_u32(p + "hyper_connection.count", kHc),
            kv_u32(p + "hyper_connection.low_rank", kLr),
            kv_u32(p + "attention.indexer.head_count", kIdxH),
            kv_u32(p + "attention.indexer.key_length", kIdxD),
            kv_u32(p + "attention.indexer.top_k", kTopK),
            kv_arr_u32(p + "attention.compress_ratios", cr),
            kv_u32(p + "full_attention_interval", 4),
            kv_arr_u32(p + "ple.layers", {o.ple_layer}),
            kv_u32(p + "ple.ngram_size", 3),
            kv_u32(p + "ple.heads_per_ngram", 2),
            kv_u32(p + "ple.conv_kernel", 4),
            kv_u32(p + "ple.eos_token_id", static_cast<uint32_t>(eos)),
            kv_u32(p + "embedding_length_per_layer", kRowElems),
            kv_arr_u64(p + "ple.layer_multipliers", {kMult[0], kMult[1], kMult[2]}),
            kv_arr_u64(p + "ple.head_offsets", {kOffs[0], kOffs[1], kOffs[2], kOffs[3]}),
            kv_arr_u64(p + "ple.head_vocab_sizes", {kVocabSz[0], kVocabSz[1], kVocabSz[2], kVocabSz[3]}),
            kv_str("tokenizer.ggml.model", "gpt2"),
            kv_str("tokenizer.ggml.pre", "qwen35"),
            kv_arr_str("tokenizer.ggml.tokens", vocab.tokens),
            kv_arr_i32("tokenizer.ggml.token_type", vocab.types),
            kv_arr_str("tokenizer.ggml.merges", vocab.merges),
            kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(vocab.id("<|endoftext|>"))),
            kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vocab.id("<|im_end|>"))),
        };
    }

    std::vector<TSpec> tensors(const BuildOpts& o) const {
        using namespace synth;
        std::vector<TSpec> ts;
        auto t2 = [&](const std::string& name, const TW& w) {
            ts.push_back({name, {w.in, w.out}, static_cast<uint32_t>(w.t), w.raw});
        };
        auto t3 = [&](const std::string& name, const TW& w, uint32_t E) {
            ts.push_back({name, {w.in, w.out / E, E}, static_cast<uint32_t>(w.t), w.raw});
        };
        auto vf = [&](const std::string& name, const std::vector<uint64_t>& ne, const std::vector<float>& x) {
            std::vector<uint8_t> raw(x.size() * 4);
            std::memcpy(raw.data(), x.data(), raw.size());
            ts.push_back({name, ne, 0u, raw});
        };
        auto M = [&](const std::string& n) -> const TW& { return m.at(n); };
        auto V = [&](const std::string& n) -> const std::vector<float>& { return v.at(n); };
        t2("token_embd.weight", M("token_embd.weight"));
        t2("output.weight", M("output.weight"));
        vf("output_hc_norm.weight", {kN, kHc}, V("output_hc_norm.weight"));
        t2("output_hc_down.weight", M("output_hc_down.weight"));
        t2("output_hc_up.weight", M("output_hc_up.weight"));
        t2("per_layer_token_embd.weight", engram);
        if (engram_scale != 1.0f) vf("per_layer_token_embd.scale", {1}, {engram_scale});
        for (uint32_t il = 0; il < kL; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            if (il == o.ple_layer) {
                t2(b + "ple_key.weight", M(b + "ple_key.weight"));
                t2(b + "ple_value.weight", M(b + "ple_value.weight"));
                vf(b + "ple_norm_key.weight", {kN, kHc}, V(b + "ple_norm_key.weight"));
                vf(b + "ple_norm_query.weight", {kN}, V(b + "ple_norm_query.weight"));
                vf(b + "ple_norm_conv.weight", {kHD}, V(b + "ple_norm_conv.weight"));
                vf(b + "ple_conv1d.weight", {4, 1, kHD}, V(b + "ple_conv1d.weight"));
            }
            for (const char* which : {"hc_attn", "hc_ffn"}) {
                const std::string p = b + which;
                vf(p + "_norm.weight", {kN, kHc}, V(p + "_norm.weight"));
                if (o.merged) {
                    t2(p + "_down_inject.weight", TW::concat(M(p + "_down.weight"), M(p + "_inject.weight")));
                } else {
                    t2(p + "_down.weight", M(p + "_down.weight"));
                    t2(p + "_inject.weight", M(p + "_inject.weight"));
                }
                t2(p + "_up.weight", M(p + "_up.weight"));
            }
            if ((il + 1) % 4 != 0) {
                const uint32_t C = 2 * kNk * kDk + kNv * kDv;
                if (o.merged) {
                    t2(b + "attn_qkv_gate.weight", TW::concat(M(b + "attn_qkv.weight"), M(b + "attn_gate.weight")));
                    t2(b + "ssm_beta_alpha.weight", TW::concat(M(b + "ssm_beta.weight"), M(b + "ssm_alpha.weight")));
                } else {
                    t2(b + "attn_qkv.weight", M(b + "attn_qkv.weight"));
                    t2(b + "attn_gate.weight", M(b + "attn_gate.weight"));
                    t2(b + "ssm_beta.weight", M(b + "ssm_beta.weight"));
                    t2(b + "ssm_alpha.weight", M(b + "ssm_alpha.weight"));
                }
                if (o.transposed_conv && il == 0) {
                    vf(b + "ssm_conv1d.weight", {C, kConvK}, V(b + "ssm_conv1d.weight"));
                } else {
                    vf(b + "ssm_conv1d.weight", {kConvK, C}, V(b + "ssm_conv1d.weight"));
                }
                vf(b + "ssm_dt.bias", {kNv}, V(b + "ssm_dt.bias"));
                // Real qwen4exp GGUFs store blk.N.ssm_a without ".weight"; the
                // separate layout uses the ".weight" fallback on layer 2.
                if (!(o.drop_ssm_a && il == 0)) {
                    vf(b + (!o.merged && il == 2 ? "ssm_a.weight" : "ssm_a"), {kNv}, V(b + "ssm_a"));
                }
                vf(b + "ssm_norm.weight", {kDv}, V(b + "ssm_norm.weight"));
                TW so = M(b + "ssm_out.weight");
                if (o.bad_out_shape) {
                    so.out -= 1;
                    so.raw.resize(so.raw.size() - so.raw.size() / kN);
                }
                t2(b + "ssm_out.weight", so);
            } else {
                if (o.merged) {
                    t2(b + "attn_qkv.weight", TW::concat(TW::concat(M(b + "attn_q.weight"), M(b + "attn_k.weight")),
                                                         M(b + "attn_v.weight")));
                } else {
                    t2(b + "attn_q.weight", M(b + "attn_q.weight"));
                    t2(b + "attn_k.weight", M(b + "attn_k.weight"));
                    t2(b + "attn_v.weight", M(b + "attn_v.weight"));
                }
                vf(b + "attn_q_norm.weight", {kHdim}, V(b + "attn_q_norm.weight"));
                vf(b + "attn_k_norm.weight", {kHdim}, V(b + "attn_k_norm.weight"));
                t2(b + "attn_output.weight", M(b + "attn_output.weight"));
                if (!o.drop_indexer) {
                    t2(b + "indexer.q_proj.weight", M(b + "indexer.q_proj.weight"));
                    t2(b + "indexer.k_proj.weight", M(b + "indexer.k_proj.weight"));
                    vf(b + "indexer.q_norm.weight", {kIdxD}, V(b + "indexer.q_norm.weight"));
                    vf(b + "indexer.k_norm.weight", {kIdxD}, V(b + "indexer.k_norm.weight"));
                }
            }
            t2(b + "ffn_gate_inp.weight", M(b + "ffn_gate_inp.weight"));
            if (o.merged) {
                // Per expert: gate rows 0..n_ff-1 then up rows n_ff..2*n_ff-1.
                const TW& g = M(b + "ffn_gate_exps.weight");
                const TW& u = M(b + "ffn_up_exps.weight");
                const size_t eb = g.raw.size() / kE;
                TW gu;
                gu.t = g.t;
                gu.in = g.in;
                gu.out = 2 * g.out;
                for (uint32_t e = 0; e < kE; ++e) {
                    gu.raw.insert(gu.raw.end(), g.raw.begin() + eb * e, g.raw.begin() + eb * (e + 1));
                    gu.raw.insert(gu.raw.end(), u.raw.begin() + eb * e, u.raw.begin() + eb * (e + 1));
                }
                t3(b + "ffn_gate_up_exps.weight", gu, kE);
            } else {
                t3(b + "ffn_gate_exps.weight", M(b + "ffn_gate_exps.weight"), kE);
                t3(b + "ffn_up_exps.weight", M(b + "ffn_up_exps.weight"), kE);
            }
            t3(b + "ffn_down_exps.weight", M(b + "ffn_down_exps.weight"), kE);
            vf(b + "ffn_gate_inp_shexp.weight", {kN}, M(b + "ffn_gate_inp_shexp.weight").deq);
            t2(b + "ffn_gate_shexp.weight", M(b + "ffn_gate_shexp.weight"));
            t2(b + "ffn_up_shexp.weight", M(b + "ffn_up_shexp.weight"));
            t2(b + "ffn_down_shexp.weight", M(b + "ffn_down_shexp.weight"));
        }
        return ts;
    }

    std::string write(const std::string& stem, const BuildOpts& o) const {
        const std::string path = tmp_path(stem + ".gguf");
        if (!write_file(path, build_gguf(kvs(o), tensors(o)))) std::fprintf(stderr, "write %s failed\n", path.c_str());
        return path;
    }
};

struct GdnRefW {
    mtl::GdnDims d;
    TW qkv, z, beta, alpha, out;
    std::vector<float> conv, dt, a, norm;
};
struct QsaRefW {
    mtl::QsaDims d;
    TW q, k, v, o, iq, ik;
    std::vector<float> qn, kn, iqn, ikn;
};

// Independent FP64 reference of the whole model, one token per step.
struct RefModel {
    const SynthModel* sm = nullptr;
    // Negative controls.
    int ple_layer = static_cast<int>(synth::kPleLayer);
    bool gdn_div_mapping = false;
    bool qsa_dense = false;
    bool head_double_inv_hc = false;
    bool skip_head_mixer = false;

    std::vector<GdnRefW> gw;
    std::vector<RefGdn> gdn;
    QsaRefW qw;
    RefQsa qsa;
    std::vector<std::vector<double>> ple_hist;  // ple_hist[l - 1]: normed frame l back
    std::vector<int32_t> seq;
    double router_gap = INFINITY;

    RefModel() = default;
    RefModel(const RefModel&) = delete;
    RefModel& operator=(const RefModel&) = delete;

    void init(const SynthModel& s) {
        using namespace synth;
        sm = &s;
        gw.clear();
        gdn.clear();
        gw.reserve(3);
        for (uint32_t il = 0; il < kL; ++il) {
            if ((il + 1) % 4 == 0) continue;
            const std::string b = "blk." + std::to_string(il) + ".";
            GdnRefW g;
            g.d.n_embd = kN;
            g.d.n_k_heads = kNk;
            g.d.n_v_heads = kNv;
            g.d.head_k_dim = kDk;
            g.d.head_v_dim = kDv;
            g.d.conv_kernel = kConvK;
            g.d.eps = 1e-6f;
            g.qkv = s.m.at(b + "attn_qkv.weight");
            g.z = s.m.at(b + "attn_gate.weight");
            g.beta = s.m.at(b + "ssm_beta.weight");
            g.alpha = s.m.at(b + "ssm_alpha.weight");
            g.out = s.m.at(b + "ssm_out.weight");
            g.conv = s.v.at(b + "ssm_conv1d.weight");
            g.dt = s.v.at(b + "ssm_dt.bias");
            g.a = s.v.at(b + "ssm_a");
            g.norm = s.v.at(b + "ssm_norm.weight");
            gw.push_back(std::move(g));
        }
        for (auto& g : gw) {
            RefGdn r;
            r.bind(g);
            r.div_mapping = gdn_div_mapping;
            gdn.push_back(r);
        }
        const std::string b = "blk.3.";
        qw.d.n_embd = kN;
        qw.d.n_head = kHeads;
        qw.d.n_kv = kKv;
        qw.d.head_dim = kHdim;
        qw.d.rope_dim = kRope;
        qw.d.rope_base = kRopeBase;
        qw.d.eps = 1e-6f;
        qw.d.max_ctx = 1024;
        qw.d.idx_n_head = kIdxH;
        qw.d.idx_dim = kIdxD;
        qw.d.idx_rope_dim = std::min(kRope, kIdxD);
        qw.d.ratio = kRatio;
        qw.d.top_k = kTopK;
        qw.q = s.m.at(b + "attn_q.weight");
        qw.k = s.m.at(b + "attn_k.weight");
        qw.v = s.m.at(b + "attn_v.weight");
        qw.o = s.m.at(b + "attn_output.weight");
        qw.iq = s.m.at(b + "indexer.q_proj.weight");
        qw.ik = s.m.at(b + "indexer.k_proj.weight");
        qw.qn = s.v.at(b + "attn_q_norm.weight");
        qw.kn = s.v.at(b + "attn_k_norm.weight");
        qw.iqn = s.v.at(b + "indexer.q_norm.weight");
        qw.ikn = s.v.at(b + "indexer.k_norm.weight");
        qsa.bind(qw);
        qsa.dense = qsa_dense;
        ple_hist.assign(9, std::vector<double>(kHD, 0.0));
        seq.clear();
        router_gap = INFINITY;
    }

    // hc_mix (ARCHITECTURE.md §2.2) over res [hc][n].
    void hc_mix(const std::vector<double>& res, const std::string& p, bool inject, std::vector<double>* mixed,
                std::vector<double>* inj, double extra_inv = 1.0) const {
        using namespace synth;
        const auto& nw = sm->v.at(p + "_norm.weight");
        std::vector<double> xn(kHD);
        for (uint32_t s = 0; s < kHc; ++s) {
            std::vector<double> part(res.begin() + s * kN, res.begin() + (s + 1) * kN);
            part = rms_d(part, nw.data() + (s * kN) % nw.size(), 1e-6);
            std::copy(part.begin(), part.end(), xn.begin() + s * kN);
        }
        auto lo = mv(sm->m.at(p + "_down.weight"), xn);
        for (auto& x : lo) x = silu_d(x / kHc);
        const auto g = mv(sm->m.at(p + "_up.weight"), lo);
        mixed->assign(kN, 0.0);
        for (uint32_t d = 0; d < kN; ++d) {
            double acc = 0;
            for (uint32_t s = 0; s < kHc; ++s) acc += xn[s * kN + d] * sigmoid_d(g[s * kN + d]);
            (*mixed)[d] = acc / kHc * extra_inv;
        }
        if (inject) {
            *inj = mv(sm->m.at(p + "_inject.weight"), xn);
            for (auto& x : *inj) x /= kHc;
        }
    }

    std::vector<double> moe(uint32_t il, const std::vector<double>& x) {
        using namespace synth;
        const std::string b = "blk." + std::to_string(il) + ".";
        const auto lg = mv(sm->m.at(b + "ffn_gate_inp.weight"), x);
        std::vector<uint32_t> idx(kE);
        std::iota(idx.begin(), idx.end(), 0u);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t p, uint32_t q) { return lg[p] > lg[q]; });
        router_gap = std::min(router_gap, lg[idx[kK - 1]] - lg[idx[kK]]);
        const double mx = lg[idx[0]];
        double sum = 0, top = 0;
        for (double l : lg) sum += std::exp(l - mx);
        for (uint32_t j = 0; j < kK; ++j) top += std::exp(lg[idx[j]] - mx) / sum;
        std::vector<double> out(kN, 0.0);
        const TW& G = sm->m.at(b + "ffn_gate_exps.weight");
        const TW& U = sm->m.at(b + "ffn_up_exps.weight");
        const TW& D = sm->m.at(b + "ffn_down_exps.weight");
        for (uint32_t j = 0; j < kK; ++j) {
            const uint32_t e = idx[j];
            const double w = (std::exp(lg[e] - mx) / sum) / top;
            const auto g = mv(G.deq, kN, kFf, x, static_cast<size_t>(e) * kFf);
            const auto u = mv(U.deq, kN, kFf, x, static_cast<size_t>(e) * kFf);
            std::vector<double> h(kFf);
            for (uint32_t i = 0; i < kFf; ++i) h[i] = silu_d(g[i]) * u[i];
            const auto dn = mv(D.deq, kFf, kN, h, static_cast<size_t>(e) * kN);
            for (uint32_t d = 0; d < kN; ++d) out[d] += w * dn[d];
        }
        const auto g = mv(sm->m.at(b + "ffn_gate_shexp.weight"), x);
        const auto u = mv(sm->m.at(b + "ffn_up_shexp.weight"), x);
        std::vector<double> h(kFfSh);
        for (uint32_t i = 0; i < kFfSh; ++i) h[i] = silu_d(g[i]) * u[i];
        const auto dn = mv(sm->m.at(b + "ffn_down_shexp.weight"), h);
        const double sg = sigmoid_d(mv(sm->m.at(b + "ffn_gate_inp_shexp.weight"), x)[0]);
        for (uint32_t d = 0; d < kN; ++d) out[d] += sg * dn[d];
        return out;
    }

    // Layer PLE (ARCHITECTURE.md §2.3) on res [hc][n] for the current token.
    void ple(uint32_t il, std::vector<double>& res) {
        using namespace synth;
        const std::string b = "blk." + std::to_string(il) + ".";
        // Independent n-gram hash.
        const size_t t = seq.size() - 1;
        int64_t ctx[3];
        ctx[0] = seq[t];
        bool cut = false;
        for (uint32_t s = 1; s < 3; ++s) {
            if (cut || t < s || seq[t - s] == sm->eos) {
                cut = true;
                ctx[s] = sm->eos;
            } else {
                ctx[s] = seq[t - s];
            }
        }
        std::vector<double> emb;
        for (uint32_t n = 2; n <= 3; ++n) {
            uint64_t mixed = 0;
            for (uint32_t j = 0; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * kMult[j];
            for (uint32_t g = 0; g < 2; ++g) {
                const uint32_t h = (n - 2) * 2 + g;
                const uint64_t row = mixed % kVocabSz[h] + kOffs[h];
                for (uint32_t i = 0; i < kRowElems; ++i) {
                    emb.push_back(static_cast<double>(sm->engram.deq[row * kRowElems + i]) * sm->engram_scale);
                }
            }
        }
        const auto key = mv(sm->m.at(b + "ple_key.weight"), emb);
        const auto val = mv(sm->m.at(b + "ple_value.weight"), emb);
        auto grms = [&](const std::vector<double>& x, const std::vector<float>& w) {
            std::vector<double> y(kHD);
            for (uint32_t s = 0; s < kHc; ++s) {
                double ss = 0;
                for (uint32_t d = 0; d < kN; ++d) ss += x[s * kN + d] * x[s * kN + d];
                const double inv = 1.0 / std::sqrt(ss / kN + 1e-6);
                for (uint32_t d = 0; d < kN; ++d) y[s * kN + d] = x[s * kN + d] * inv * w[(s * kN + d) % w.size()];
            }
            return y;
        };
        const auto kn = grms(key, sm->v.at(b + "ple_norm_key.weight"));
        const auto qn = grms(res, sm->v.at(b + "ple_norm_query.weight"));
        std::vector<double> gated(kHD);
        for (uint32_t s = 0; s < kHc; ++s) {
            double dot = 0;
            for (uint32_t d = 0; d < kN; ++d) dot += kn[s * kN + d] * qn[s * kN + d];
            const double sc = dot / std::sqrt(static_cast<double>(kN));
            const double sgn = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0);
            const double gate = sigmoid_d(sgn * std::sqrt(std::max(std::fabs(sc), 1e-6)));
            for (uint32_t d = 0; d < kN; ++d) gated[s * kN + d] = val[d] * gate;
        }
        const auto normed = grms(gated, sm->v.at(b + "ple_norm_conv.weight"));
        const auto& cw = sm->v.at(b + "ple_conv1d.weight");
        for (uint32_t ch = 0; ch < kHD; ++ch) {
            double acc = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t lag = (3 - k) * 3;
                const double xv = lag == 0 ? normed[ch] : ple_hist[lag - 1][ch];
                acc += static_cast<double>(cw[static_cast<size_t>(ch) * 4 + k]) * xv;
            }
            res[ch] = res[ch] + gated[ch] + silu_d(acc);
        }
        for (size_t l = ple_hist.size() - 1; l >= 1; --l) ple_hist[l] = ple_hist[l - 1];
        ple_hist[0] = normed;
    }

    std::vector<double> step(int32_t tok) {
        using namespace synth;
        seq.push_back(tok);
        const TW& E = sm->m.at("token_embd.weight");
        std::vector<double> res(kHD);
        for (uint32_t s = 0; s < kHc; ++s)
            for (uint32_t d = 0; d < kN; ++d) res[s * kN + d] = E.deq[static_cast<size_t>(tok) * kN + d];
        size_t gi = 0;
        for (uint32_t il = 0; il < kL; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            if (static_cast<int>(il) == ple_layer) ple(il, res);
            std::vector<double> mixed, inj;
            hc_mix(res, b + "hc_attn", true, &mixed, &inj);
            const auto out = (il + 1) % 4 != 0 ? gdn[gi++].step(mixed) : qsa.step(mixed);
            for (uint32_t s = 0; s < kHc; ++s)
                for (uint32_t d = 0; d < kN; ++d) res[s * kN + d] += 2.0 * sigmoid_d(inj[s]) * out[d];
            hc_mix(res, b + "hc_ffn", true, &mixed, &inj);
            const auto f = moe(il, mixed);
            for (uint32_t s = 0; s < kHc; ++s)
                for (uint32_t d = 0; d < kN; ++d) res[s * kN + d] += 2.0 * sigmoid_d(inj[s]) * f[d];
        }
        std::vector<double> head, none;
        if (skip_head_mixer) {
            head.assign(res.begin(), res.begin() + kN);
        } else {
            hc_mix(res, "output_hc", false, &head, &none, head_double_inv_hc ? 1.0 / kHc : 1.0);
        }
        return mv(sm->m.at("output.weight"), head);
    }
};

static SynthModel& synth_model() {
    static SynthModel sm;
    static bool init = false;
    if (!init) {
        sm.init(20261208);
        init = true;
    }
    return sm;
}

static std::vector<int32_t> synth_prompt(uint32_t n, uint64_t seed) {
    const SynthModel& sm = synth_model();
    Rng r(seed);
    std::vector<int32_t> p(n);
    for (auto& t : p) t = static_cast<int32_t>(r.u32(sm.n_vocab));
    if (n > 5) p[5] = sm.eos;  // exercises the PLE n-gram EOS cut
    return p;
}

struct RefStats {
    double router_gap = INFINITY, idx_margin = INFINITY;
    uint32_t sparse_steps = 0;
};

// Reference logits for every position of `prompt` (token-major).
static std::vector<double> ref_logits(const std::vector<int32_t>& prompt, RefStats* stats = nullptr,
                                      const std::function<void(RefModel&)>& set = nullptr) {
    RefModel rm;
    if (set) set(rm);
    rm.init(synth_model());
    std::vector<double> all;
    for (int32_t t : prompt) {
        const auto l = rm.step(t);
        all.insert(all.end(), l.begin(), l.end());
    }
    if (stats) {
        stats->router_gap = rm.router_gap;
        stats->idx_margin = rm.qsa.margin;
        for (const auto& s : rm.qsa.sel) {
            uint32_t n = 0;
            for (uint8_t x : s) n += x;
            if (n < s.size()) ++stats->sparse_steps;
        }
    }
    return all;
}

static std::string g_unmerged_path, g_merged_path;
static std::vector<int32_t> g_prompt;
static std::vector<double> g_ref;
static RefStats g_ref_stats;

static void ensure_synth_files() {
    if (!g_unmerged_path.empty()) return;
    const SynthModel& sm = synth_model();
    BuildOpts o;
    g_unmerged_path = sm.write("synth_separate", o);
    o.merged = true;
    g_merged_path = sm.write("synth_merged", o);
    g_prompt = synth_prompt(16, 99);
    g_ref = ref_logits(g_prompt, &g_ref_stats);
}

static bool load_engine(Qwen4Engine& e, const std::string& path, std::string* err, uint32_t ubatch = 256,
                        uint32_t max_ctx = 64) {
    EngineOptions o;
    o.max_ctx = max_ctx;
    o.max_ubatch = ubatch;
    return e.load(path, o, err);
}

static void test_model_vs_reference() {
    ensure_synth_files();
    const uint32_t V = synth_model().n_vocab, T = static_cast<uint32_t>(g_prompt.size());
    CHECK_MSG(g_ref_stats.router_gap > 1e-4, "fixture router margin too small: " + std::to_string(g_ref_stats.router_gap));
    CHECK_MSG(g_ref_stats.idx_margin > 1e-5, "fixture indexer margin too small: " + std::to_string(g_ref_stats.idx_margin));
    CHECK_MSG(g_ref_stats.sparse_steps >= 3, "fixture never exercised sparse block selection");
    CHECK_MSG(max_abs(g_ref) > 0.5, "fixture logits too small: " + std::to_string(max_abs(g_ref)));

    Qwen4Engine eng;
    std::string err;
    CHECK_MSG(load_engine(eng, g_unmerged_path, &err), err);
    const EngineLayout& lay = eng.layout();
    CHECK(lay.n_layer == 4 && lay.n_recurrent == 3 && lay.n_attention == 1 && lay.n_indexer == 1 && lay.n_moe == 4);
    CHECK(lay.ple_layers == std::vector<uint32_t>{1});
    CHECK(lay.merged_hc == 0 && lay.merged_qkv_gate == 0 && lay.merged_beta_alpha == 0 && lay.merged_attn_qkv == 0 &&
          lay.merged_gate_up == 0);
    CHECK(lay.ssm_a_plain == 2);  // layers 0, 1 plain; layer 2 via the ".weight" fallback
    CHECK(!lay.tied_output);
    std::vector<float> logits;
    CHECK_MSG(eng.forward(g_prompt, &logits, &err, true), err);
    const double e = max_abs_err(logits, g_ref);
    CHECK_MSG(e <= 1e-3, "Metal forward vs FP64 full-model reference " + errs(e));
    std::printf("    full model: max |logit err| = %.3g over %u positions x %u vocab (max |logit| %.3g)\n", e, T, V,
                max_abs(g_ref));
    // Zero-RAM Engram: exactly ple_n_heads rows per token were pread from NVMe.
    CHECK_MSG(eng.engram_rows_read() == static_cast<uint64_t>(T) * 4,
              "engram rows read " + std::to_string(eng.engram_rows_read()));
    CHECK(eng.engram_bytes_read() == eng.engram_rows_read() * 34);
    CHECK(eng.n_past() == T);

    // Negative controls: each named red-team bug moves the logits far away.
    auto ctrl = [&](const char* what, const std::function<void(RefModel&)>& set) {
        const auto bad = ref_logits(g_prompt, nullptr, set);
        const double d = max_abs_err(logits, bad);
        CHECK_MSG(d > 1e-2, std::string("negative control '") + what + "' indistinguishable: " + std::to_string(d));
    };
    ctrl("PLE on hardcoded il == 2", [](RefModel& r) { r.ple_layer = 2; });
    ctrl("GDN h / 2 head mapping", [](RefModel& r) { r.gdn_div_mapping = true; });
    ctrl("QSA indexer dropped (dense)", [](RefModel& r) { r.qsa_dense = true; });
    ctrl("double 1/hc in head mixer", [](RefModel& r) { r.head_double_inv_hc = true; });
    ctrl("missing output_hc head mixer", [](RefModel& r) { r.skip_head_mixer = true; });
}

static void test_model_merged_layout() {
    ensure_synth_files();
    Qwen4Engine a, b;
    std::string err;
    CHECK_MSG(load_engine(a, g_unmerged_path, &err), err);
    CHECK_MSG(load_engine(b, g_merged_path, &err), err);
    const EngineLayout& lay = b.layout();
    CHECK(lay.merged_hc == 4 * 2 && lay.merged_qkv_gate == 3 && lay.merged_beta_alpha == 3 && lay.merged_attn_qkv == 1 &&
          lay.merged_gate_up == 4);
    CHECK(lay.ssm_a_plain == 3);
    std::vector<float> la, lb;
    CHECK_MSG(a.forward(g_prompt, &la, &err, true), err);
    CHECK_MSG(b.forward(g_prompt, &lb, &err, true), err);
    const double e = max_abs_err(lb, la);
    CHECK_MSG(e <= 1e-5, "merged layout vs separate layout " + errs(e));
    CHECK_MSG(max_abs_err(lb, g_ref) <= 1e-3, "merged layout vs FP64 reference " + errs(max_abs_err(lb, g_ref)));
}

static void test_model_prefill_decode() {
    ensure_synth_files();
    const uint32_t V = synth_model().n_vocab, T = static_cast<uint32_t>(g_prompt.size()), P = 12;
    Qwen4Engine eng;
    std::string err;
    CHECK_MSG(load_engine(eng, g_merged_path, &err), err);
    // Step-by-step: every token its own command buffer.
    std::vector<std::vector<float>> step(T);
    for (uint32_t t = 0; t < T; ++t) CHECK_MSG(eng.forward({&g_prompt[t], 1}, &step[t], &err), err);
    // Prefill P tokens, then decode the rest one at a time.
    CHECK_MSG(eng.reset_state(&err), err);
    CHECK(eng.n_past() == 0);
    std::vector<float> l;
    CHECK_MSG(eng.forward({g_prompt.data(), P}, &l, &err), err);
    double worst = max_abs_err(l, step[P - 1]);
    for (uint32_t t = P; t < T; ++t) {
        CHECK_MSG(eng.forward({&g_prompt[t], 1}, &l, &err), err);
        worst = std::max(worst, max_abs_err(l, step[t]));
    }
    CHECK_MSG(worst <= 1e-4, "prefill+decode vs step-by-step " + errs(worst));
    // Step-by-step logits also match the FP64 reference at every position.
    double eref = 0;
    for (uint32_t t = 0; t < T; ++t) {
        const std::vector<double> want(g_ref.begin() + static_cast<ptrdiff_t>(t) * V,
                                       g_ref.begin() + static_cast<ptrdiff_t>(t + 1) * V);
        eref = std::max(eref, max_abs_err(step[t], want));
    }
    CHECK_MSG(eref <= 1e-3, "decode steps vs FP64 reference " + errs(eref));
    // Micro-batching (max_ubatch = 5 splits the prompt into 5 + 5 + 5 + 1).
    Qwen4Engine small;
    CHECK_MSG(load_engine(small, g_unmerged_path, &err, 5), err);
    std::vector<float> all;
    CHECK_MSG(small.forward(g_prompt, &all, &err, true), err);
    CHECK_MSG(max_abs_err(all, g_ref) <= 1e-3, "ubatch=5 vs FP64 reference " + errs(max_abs_err(all, g_ref)));
    std::vector<float> last(all.end() - V, all.end());
    CHECK_MSG(max_abs_err(last, step[T - 1]) <= 1e-4, "ubatch=5 last logits vs steps");
    // reset_state() reproduces the first run exactly.
    CHECK_MSG(small.reset_state(&err), err);
    std::vector<float> again;
    CHECK_MSG(small.forward(g_prompt, &again, &err, true), err);
    CHECK(max_abs_err(again, all) == 0.0);
}

static void test_model_unload_and_guards() {
    ensure_synth_files();
    std::string err;
    Qwen4Engine eng;
    CHECK_MSG(load_engine(eng, g_unmerged_path, &err), err);
    CHECK(eng.allocated_bytes() > 0 && eng.loaded());
    const uint64_t resident = eng.allocated_bytes();
    std::vector<float> l;
    CHECK_MSG(eng.forward(g_prompt, &l, &err), err);
    CHECK_MSG(eng.allocated_bytes() == resident, "forward leaked GPU memory");
    eng.unload();
    CHECK_MSG(eng.allocated_bytes() == 0, "unload left " + std::to_string(eng.allocated_bytes()) + " bytes");
    CHECK(!eng.loaded());
    CHECK(!eng.forward(g_prompt, &l, &err) && err.find("not loaded") != std::string::npos);
    // Reload (Studio idle-unload cycle) gives the same logits.
    CHECK_MSG(load_engine(eng, g_unmerged_path, &err), err);
    std::vector<float> l2;
    CHECK_MSG(eng.forward(g_prompt, &l2, &err), err);
    std::vector<double> want(g_ref.end() - synth_model().n_vocab, g_ref.end());
    CHECK_MSG(max_abs_err(l2, want) <= 1e-3, "reloaded engine " + errs(max_abs_err(l2, want)));
    // Bad tokens / context overflow fail closed without touching state.
    const uint32_t past = eng.n_past();
    const int32_t bad_tok[2] = {3, static_cast<int32_t>(synth_model().n_vocab)};
    CHECK(!eng.forward({bad_tok, 2}, &l, &err) && err.find("outside the vocabulary") != std::string::npos);
    std::vector<int32_t> big(64, 1);
    CHECK(!eng.forward(big, &l, &err) && err.find("context overflow") != std::string::npos);
    CHECK(eng.n_past() == past);
    eng.unload();
    CHECK(eng.allocated_bytes() == 0);

    // Load-time validation (fail closed, nothing left resident).
    const SynthModel& sm = synth_model();
    BuildOpts o;
    o.drop_indexer = true;
    CHECK(!load_engine(eng, sm.write("synth_noidx", o), &err) && err.find("indexer") != std::string::npos);
    CHECK(eng.allocated_bytes() == 0);
    o = BuildOpts();
    o.drop_ssm_a = true;
    CHECK(!load_engine(eng, sm.write("synth_nossma", o), &err) && err.find("ssm_a") != std::string::npos);
    o = BuildOpts();
    o.bad_out_shape = true;
    CHECK(!load_engine(eng, sm.write("synth_badshape", o), &err) && err.find("ssm_out") != std::string::npos);
    CHECK(eng.allocated_bytes() == 0);
    o = BuildOpts();
    o.transposed_conv = true;
    CHECK(!load_engine(eng, sm.write("synth_transconv", o), &err) && err.find("ssm_conv1d") != std::string::npos);
    CHECK(eng.allocated_bytes() == 0);
    // PLE layer comes from hp.ple_layers (moving it to il = 2 loads il = 2 weights).
    o = BuildOpts();
    o.ple_layer = 2;
    CHECK_MSG(load_engine(eng, sm.write("synth_ple2", o), &err), err);
    CHECK(eng.layout().ple_layers == std::vector<uint32_t>{2});
    std::vector<float> l3;
    CHECK_MSG(eng.forward(g_prompt, &l3, &err, true), err);
    const auto ref2 = ref_logits(g_prompt, nullptr, [](RefModel& r) { r.ple_layer = 2; });
    CHECK_MSG(max_abs_err(l3, ref2) <= 1e-3, "PLE at il=2 vs reference " + errs(max_abs_err(l3, ref2)));
    eng.unload();
    // GPU budget cap: a tiny max_gpu_bytes refuses the load and frees everything.
    Qwen4Engine capped;
    EngineOptions co;
    co.max_ctx = 64;
    co.max_gpu_bytes = 1 << 20;
    CHECK(!capped.load(g_unmerged_path, co, &err) && err.find("max_gpu_bytes") != std::string::npos);
    CHECK(capped.allocated_bytes() == 0);

    // Multi-ubatch mid-prefill failure poisons sequence state until reset_state().
    // At ratio 4 and budget 2, selection first needs two extra buffers at
    // token 12. Request all logits so each microbatch needs an output buffer
    // and the padding search can still provoke a first-chunk failure.
    Qwen4Engine partial;
    EngineOptions po;
    po.max_ctx = 64;
    po.max_ubatch = 2;
    po.max_gpu_bytes = resident + (32ull << 20);
    CHECK_MSG(partial.load(g_unmerged_path, po, &err), err);
    const uint64_t avail = po.max_gpu_bytes - partial.allocated_bytes();
    uint64_t lo = 0, hi = avail;
    while (lo + 16384 < hi) {
        const uint64_t mid = ((lo + hi) / 2) & ~16383ull;
        if (mid <= lo) break;
        MetalBuffer hold;
        bool ok = partial.context().alloc(mid, &hold, &err) && partial.reset_state(&err) &&
                  partial.forward({g_prompt.data(), 2}, &l, &err, true);
        if (ok) lo = mid;
        else hi = mid;
    }
    CHECK_MSG(lo > 0, "failed to bracket chunk-0 GPU headroom");
    {
        MetalBuffer hold;
        CHECK_MSG(partial.context().alloc(lo, &hold, &err), err);
        std::vector<MetalBuffer> pads;
        bool saw_chunk0_fail = false;
        for (uint64_t step = 65536; step >= 1; step >>= 1) {
            while (pads.size() < 256) {
                MetalBuffer pad;
                if (!partial.context().alloc(step, &pad, &err)) break;
                pads.push_back(std::move(pad));
                CHECK_MSG(partial.reset_state(&err), err);
                if (!partial.forward({g_prompt.data(), 2}, &l, &err, true)) {
                    // Chunk 0 failed on host alloc: n_past stays 0, logits cleared, state NOT poisoned.
                    CHECK(partial.n_past() == 0 && l.empty());
                    saw_chunk0_fail = true;
                    pads.pop_back();
                    break;
                }
            }
        }
        CHECK_MSG(saw_chunk0_fail, "failed to tighten headroom below one GPU buffer quantum");
        // Verify chunk-0 failure did NOT poison state_ok (succeeds without reset_state()).
        CHECK_MSG(partial.forward({g_prompt.data(), 2}, &l, &err, true), "chunk-0 failure must not poison state: " + err);
        // Now chunk 0 (nb = 0) fits, and chunk 5 (nb = 3, +2 buffers) MUST fail after commit.
        CHECK_MSG(partial.reset_state(&err), err);
        err.clear();
        CHECK(!partial.forward({g_prompt.data(), 12}, &l, &err, true));
        CHECK_MSG(partial.n_past() == 10, "expected five chunks committed (n_past==10), got " + std::to_string(partial.n_past()));
        CHECK_MSG(l.empty(), "partial failure must clear stale logits");
        CHECK_MSG(err.find("partial prefill") != std::string::npos && err.find("reset_state") != std::string::npos, err);
    }
    // Even after releasing hold+pads, retrying without reset_state() must fail closed.
    err.clear();
    CHECK(!partial.forward({g_prompt.data(), 1}, &l, &err, true) && err.find("reset_state") != std::string::npos);
    CHECK_MSG(partial.reset_state(&err), err);
    CHECK(partial.n_past() == 0);
    CHECK_MSG(partial.forward({g_prompt.data(), 12}, &l, &err, true), err);
    partial.unload();
    CHECK(partial.allocated_bytes() == 0);
}

// ===========================================================================
// 6. W1 / W2 hostile-header hardening (host only)
// ===========================================================================
static std::vector<KV> replace_kv(std::vector<KV> kvs, const KV& repl) {
    for (auto& kv : kvs)
        if (kv.key == repl.key) kv = repl;
    return kvs;
}

static bool hp_from_kvs(const std::vector<KV>& kvs, const std::string& name, Qwen4HParams* hp, std::string* err) {
    const std::string p = tmp_path(name + ".gguf");
    write_file(p, build_gguf(kvs, {}));
    GGUFModel m;
    if (!m.open(p, err)) return false;
    return load_qwen4_hparams(m, hp, err);
}

static void test_w1_block_count() {
    const SynthModel& sm = synth_model();
    BuildOpts o;
    Qwen4HParams hp;
    std::string err;
    o.block_count = 4096;
    CHECK_MSG(hp_from_kvs(sm.kvs(o), "w1_ok", &hp, &err), err);
    CHECK(hp.n_layer == 4096 && hp.recurrent.size() == 4096);
    o.block_count = 4097;
    CHECK(!hp_from_kvs(sm.kvs(o), "w1_4097", &hp, &err) && err.find("block_count") != std::string::npos &&
          err.find("4096") != std::string::npos);
    auto kvs = replace_kv(sm.kvs(BuildOpts()), kv_u32("qwen4exp.block_count", 0xFFFFFFFFu));
    CHECK(!hp_from_kvs(kvs, "w1_huge", &hp, &err) && err.find("exceeds the limit") != std::string::npos);
}

static void test_w2_ple_offsets() {
    const SynthModel& sm = synth_model();
    std::string err;
    Qwen4HParams hp;
    const std::string p = "qwen4exp.";
    // Two PLE layers; per-layer offsets (8 entries) but shared vocab sizes
    // (4 entries). The second layer's offsets are hostile.
    auto base = replace_kv(sm.kvs(BuildOpts()), kv_arr_u32(p + "ple.layers", {1, 2}));
    auto good = replace_kv(base, kv_arr_u64(p + "ple.head_offsets", {0, 7, 18, 31, 0, 7, 18, 31}));
    CHECK_MSG(hp_from_kvs(good, "w2_good", &hp, &err), err);
    auto bad = replace_kv(base, kv_arr_u64(p + "ple.head_offsets", {0, 7, 18, 31, 0, 7, 0xFFFFFFFFFFFFFFF0ull, 31}));
    CHECK(!hp_from_kvs(bad, "w2_bad_off", &hp, &err) && err.find("exceeds uint32") != std::string::npos);
    auto bad2 = replace_kv(base, kv_arr_u64(p + "ple.head_offsets", {0, 7, 18, 31, 0, 7, 0xFFFFFFFAull, 31}));
    CHECK(!hp_from_kvs(bad2, "w2_bad_off32", &hp, &err) && err.find("exceeds uint32") != std::string::npos);
    // Mirror case: per-layer vocab sizes, shared offsets.
    auto bad3 = replace_kv(base, kv_arr_u64(p + "ple.head_vocab_sizes", {7, 11, 13, 17, 7, 11, 0, 17}));
    CHECK(!hp_from_kvs(bad3, "w2_bad_voc", &hp, &err) && err.find("zero") != std::string::npos);
    // compute_ple_rows itself refuses a wrapping row id (hparams built in
    // memory, bypassing the loader).
    Qwen4HParams h;
    h.ple_layers = {1};
    h.ple_ngram_size = 3;
    h.ple_heads_per_ngram = 2;
    h.ple_n_heads = 4;
    h.ple_eos_token_id = 0;
    h.ple_multipliers = {3, 5, 7};
    h.ple_head_offsets = {0, 0, 0, 0xFFFFFFFFFFFFFFFFull - 2};
    h.ple_head_vocab_sizes = {7, 7, 7, 7};
    std::vector<uint32_t> rows;
    const int32_t toks[3] = {11, 12, 13};
    CHECK(!compute_ple_rows(toks, {}, h, 1000, &rows, &err) && err.find("overflow") != std::string::npos);
    h.ple_head_offsets = {0, 0, 0, 900};
    CHECK_MSG(compute_ple_rows(toks, {}, h, 1000, &rows, &err), err);
}

// ===========================================================================
// 7. Sampler + UTF-8 streaming (host only)
// ===========================================================================
static void test_sampler() {
    const SamplerParams def;
    CHECK(def.temperature == 0.7f && def.top_p == 0.95f && def.min_p == 0.08f && def.top_k == 0);
    std::string err;
    CHECK(def.valid(&err));
    // Greedy: argmax, ties to the lowest id, no RNG.
    const std::vector<float> lg = {0.5f, 2.0f, -1.0f, 2.0f, 1.9f};
    SamplerParams g;
    g.temperature = 0.0f;
    Sampler sg(g);
    for (int i = 0; i < 5; ++i) CHECK(sg.sample(lg) == 1);
    CHECK(greedy_argmax(lg) == 1);
    // Full softmax when every filter is off.
    SamplerParams full;
    full.temperature = 1.0f;
    full.top_p = 1.0f;
    full.min_p = 0.0f;
    full.top_k = 0;
    Sampler sf(full);
    std::vector<std::pair<int32_t, double>> c;
    CHECK(sf.candidates(lg, &c, &err) && c.size() == 5);
    double z = 0;
    for (float l : lg) z += std::exp(static_cast<double>(l));
    bool ok = true;
    for (const auto& [id, p] : c) ok = ok && std::fabs(p - std::exp(static_cast<double>(lg[id])) / z) < 1e-12;
    CHECK(ok);
    CHECK(c[0].first == 1 && c[1].first == 3);  // tie ordered by id
    // top_k.
    SamplerParams k2 = full;
    k2.top_k = 2;
    CHECK(Sampler(k2).candidates(lg, &c, &err) && c.size() == 2 && c[0].first == 1 && c[1].first == 3);
    // min_p: keep p >= min_p * p_max (p4 / p1 = e^-0.1 = 0.905, p0 / p1 = e^-1.5).
    SamplerParams mp = full;
    mp.min_p = 0.5f;
    CHECK(Sampler(mp).candidates(lg, &c, &err) && c.size() == 3);
    mp.min_p = 0.95f;
    CHECK(Sampler(mp).candidates(lg, &c, &err) && c.size() == 2);
    // top_p: smallest prefix with mass >= top_p.
    SamplerParams tp = full;
    tp.top_p = 0.5f;
    CHECK(Sampler(tp).candidates(lg, &c, &err) && c.size() == 2);
    tp.top_p = 0.2f;
    CHECK(Sampler(tp).candidates(lg, &c, &err) && c.size() == 1 && c[0].first == 1);
    // Temperature sharpens before the filters (small T keeps only the leaders).
    SamplerParams sharp = full;
    sharp.temperature = 0.05f;
    sharp.min_p = 0.2f;  // T = 0.05: p(1.9) / p(2.0) = e^-2 = 0.135 < 0.2
    CHECK(Sampler(sharp).candidates(lg, &c, &err) && c.size() == 2);
    // Determinism: same seed -> same stream; empirical frequencies match.
    SamplerParams sp = full;
    sp.seed = 1234;
    const std::vector<float> three = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    Sampler a(sp), b(sp);
    std::vector<int> hist(3, 0);
    bool same = true;
    const int N = 40000;
    for (int i = 0; i < N; ++i) {
        const int32_t x = a.sample(three), y = b.sample(three);
        same = same && x == y;
        if (x >= 0 && x < 3) ++hist[static_cast<size_t>(x)];
    }
    CHECK(same);
    CHECK_MSG(std::fabs(hist[0] / static_cast<double>(N) - 0.5) < 0.015 &&
                  std::fabs(hist[1] / static_cast<double>(N) - 0.3) < 0.015 &&
                  std::fabs(hist[2] / static_cast<double>(N) - 0.2) < 0.015,
              "frequencies " + std::to_string(hist[0]) + "/" + std::to_string(hist[1]) + "/" + std::to_string(hist[2]));
    SamplerParams sp2 = sp;
    sp2.seed = 99;
    Sampler d(sp2);
    a.reset(sp);
    int diff = 0;
    for (int i = 0; i < 64; ++i) diff += a.sample(three) != d.sample(three);
    CHECK(diff > 0);
    // OBLITERATED defaults never pick a token below min_p * p_max.
    Sampler od(def);
    const std::vector<float> tail = {5.0f, 4.8f, 1.0f, 0.0f, -3.0f};
    bool in_set = true;
    for (int i = 0; i < 2000; ++i) {
        const int32_t x = od.sample(tail);
        in_set = in_set && (x == 0 || x == 1);
    }
    CHECK(in_set);
    // Fail closed.
    const std::vector<float> nanv = {1.0f, NAN};
    CHECK(Sampler(full).sample(nanv, &err) == -1 && err.find("non-finite") != std::string::npos);
    SamplerParams badp = full;
    badp.top_p = 0.0f;
    CHECK(!badp.valid(&err) && Sampler(badp).sample(lg, &err) == -1);
    badp = full;
    badp.temperature = -1.0f;
    CHECK(!badp.valid(&err));
    badp = full;
    badp.min_p = 1.5f;
    CHECK(!badp.valid(&err));
    CHECK(Sampler(full).sample(std::vector<float>{}, &err) == -1);
}

static void test_utf8_stream() {
    Utf8Stream s;
    // "é" (C3 A9) and a 4-byte emoji (F0 9F 98 80) split across pushes.
    std::string out = s.push("a\xC3");
    CHECK(out == "a" && s.pending() == 1);
    out = s.push("\xA9" "b\xF0\x9F");
    CHECK(out == "\xC3\xA9" "b" && s.pending() == 2);
    out = s.push("\x98");
    CHECK(out.empty() && s.pending() == 3);
    out = s.push("\x80!");
    CHECK(out == "\xF0\x9F\x98\x80!" && s.pending() == 0);
    // A truncated sequence at the end is flushed as-is; invalid bytes never stall.
    out = s.push("x\xE2\x82");
    CHECK(out == "x");
    CHECK(s.finish() == "\xE2\x82" && s.pending() == 0);
    out = s.push("\xFF" "z");
    CHECK(out == "\xFF" "z");
}

// ===========================================================================
// 8. CLI end-to-end (--prompt, --chat, sampling flags, guardrails)
// ===========================================================================
static std::string slurp(const std::string& p) {
    std::string s;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}

static int run_cmd(const std::string& cmd, std::string* out, std::string* errout) {
    const std::string o = tmp_path("cli_out_" + std::to_string(g_tmpfiles.size()));
    const std::string e = tmp_path("cli_err_" + std::to_string(g_tmpfiles.size()));
    const int st = std::system((cmd + " >'" + o + "' 2>'" + e + "'").c_str());
    *out = slurp(o);
    *errout = slurp(e);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

// In-process greedy generation (the CLI must reproduce it byte for byte).
static std::string greedy_text(const std::string& path, const std::string& prompt_text, uint32_t max_tokens) {
    Qwen4Engine eng;
    std::string err;
    if (!load_engine(eng, path, &err, 256, 160)) return "<load failed: " + err + ">";
    Tokenizer tok;
    if (!tok.load(eng.model(), &err)) return "<tok failed>";
    std::vector<int32_t> ids;
    tok.encode(prompt_text, &ids, &err, true);
    std::vector<float> logits;
    if (!eng.forward(ids, &logits, &err)) return "<forward failed: " + err + ">";
    const std::vector<int32_t> stops = {tok.eos_id(), tok.token_id("<|im_end|>"), tok.token_id("<|endoftext|>")};
    std::string text;
    for (uint32_t i = 0; i < max_tokens; ++i) {
        const int32_t id = greedy_argmax(logits);
        if (std::find(stops.begin(), stops.end(), id) != stops.end()) break;
        std::string piece;
        tok.decode_piece(id, &piece, &err);
        text += piece;
        if (i + 1 == max_tokens) break;
        if (!eng.forward({&id, 1}, &logits, &err)) return "<decode failed>";
    }
    return text;
}

static void test_cli() {
    CHECK_MSG(!g_bin.empty(), "test_slice3 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    ensure_synth_files();
    const std::string bin = "'" + g_bin + "'";
    const std::string model = " --model '" + g_merged_path + "' --max-ctx 160";
    std::string out, eout;
    // --prompt --raw greedy.
    int rc = run_cmd(bin + model + " --prompt 'hello world' --raw --temp 0 --max-tokens 6", &out, &eout);
    CHECK_MSG(rc == 0, eout);
    const std::string want = greedy_text(g_merged_path, "hello world", 6);
    CHECK_MSG(out == want + "\n", "CLI --prompt output differs from in-process greedy generation");
    CHECK_MSG(!want.empty(), "greedy generation produced no text");
    CHECK_MSG(eout.find("prefill") != std::string::npos && eout.find("decode") != std::string::npos &&
                  eout.find("tok/s") != std::string::npos && eout.find("gpu resident") != std::string::npos &&
                  eout.find("engram nvme rows") != std::string::npos,
              eout);
    // --prompt through the chat template (system + --no-think).
    std::string chat_text;
    format_chat({{"system", "be brief"}, {"user", "hello"}}, false, &chat_text, nullptr);
    rc = run_cmd(bin + model + " --prompt hello --system 'be brief' --no-think --temp 0 --max-tokens 5", &out, &eout);
    CHECK_MSG(rc == 0, eout);
    CHECK_MSG(out == greedy_text(g_merged_path, chat_text, 5) + "\n", "CLI chat-template prompt output differs");
    // --chat REPL: one turn, then /exit.
    const std::string in = tmp_path("chat_in.txt");
    const std::string script = "hello\n/exit\n";
    write_file(in, std::vector<uint8_t>(script.begin(), script.end()));
    format_chat({{"user", "hello"}}, true, &chat_text, nullptr);
    rc = run_cmd(bin + model + " --chat --temp 0 --max-tokens 4 < '" + in + "'", &out, &eout);
    CHECK_MSG(rc == 0, eout);
    CHECK_MSG(out == greedy_text(g_merged_path, chat_text, 4) + "\n", "CLI --chat first turn differs");
    // Two turns + /reset keep working (incremental KV continuation).
    const std::string in2 = tmp_path("chat_in2.txt");
    const std::string script2 = "hello\nworld\n/reset\nhello\n";
    write_file(in2, std::vector<uint8_t>(script2.begin(), script2.end()));
    rc = run_cmd(bin + model + " --chat --temp 0 --max-tokens 3 --no-think < '" + in2 + "'", &out, &eout);
    CHECK_MSG(rc == 0, eout);
    CHECK_MSG(eout.find("conversation reset") != std::string::npos, eout);
    // Seeded sampling (OBLITERATED-style flags) is reproducible.
    const std::string samp = model + " --prompt hello --raw --temp 0.7 --top-p 0.95 --min-p 0.08 --top-k 0 "
                                     "--seed 7 --max-tokens 8";
    std::string out2;
    rc = run_cmd(bin + samp, &out, &eout);
    CHECK_MSG(rc == 0, eout);
    rc = run_cmd(bin + samp, &out2, &eout);
    CHECK(rc == 0 && out == out2 && !out.empty());
    // Context-full auto-reset in --chat resets and still answers the current turn.
    const std::string in_full = tmp_path("chat_full.txt");
    const std::string script_full = "hello world\nhello\n/exit\n";
    write_file(in_full, std::vector<uint8_t>(script_full.begin(), script_full.end()));
    std::string turn1_txt, turn2_txt;
    format_chat({{"user", "hello world"}}, false, &turn1_txt, nullptr);
    format_chat({{"user", "hello"}}, false, &turn2_txt, nullptr);
    rc = run_cmd(bin + " --model '" + g_merged_path + "' --max-ctx 80 --chat --temp 0 --max-tokens 4 --no-think < '" +
                     in_full + "'",
                 &out, &eout);
    CHECK_MSG(rc == 0, eout);
    CHECK_MSG(eout.find("resetting conversation") != std::string::npos, eout);
    const std::string want_full =
        greedy_text(g_merged_path, turn1_txt, 4) + "\n" + greedy_text(g_merged_path, turn2_txt, 4) + "\n";
    CHECK_MSG(out == want_full, "CLI --chat context-full reset dropped or altered turn 2");
    // A single turn exceeding max_ctx alone is reported clearly and skipped without crashing.
    rc = run_cmd(bin + " --model '" + g_merged_path + "' --max-ctx 20 --chat --temp 0 --max-tokens 4 --no-think < '" +
                     in_full + "'",
                 &out, &eout);
    CHECK_MSG(rc == 0 && eout.find("exceeds max_ctx") != std::string::npos, eout);
    // Guardrails and usage errors.
    rc = run_cmd(bin + model + " --prompt hi --min-free-gb 1000000", &out, &eout);
    CHECK_MSG(rc == 1 && eout.find("load failed") != std::string::npos &&
                  eout.find("min_free_ram_bytes") != std::string::npos,
              eout);
    rc = run_cmd(bin + model + " --prompt hi --max-gpu-gb 0.0001", &out, &eout);
    CHECK_MSG(rc == 1 && eout.find("max_gpu_bytes") != std::string::npos, eout);
    // Tiny positive --max-gpu-gb must NOT truncate to 0 (uncapped).
    rc = run_cmd(bin + model + " --prompt hi --max-gpu-gb 1e-10", &out, &eout);
    CHECK_MSG(rc == 1 && eout.find("max_gpu_bytes") != std::string::npos, eout);
    CHECK(run_cmd(bin + model + " --prompt hi --chat", &out, &eout) == 2);
    CHECK(run_cmd(bin + model + " --prompt hi --top-p 0", &out, &eout) == 2);
    CHECK(run_cmd(bin + " --prompt hi", &out, &eout) == 2);
    CHECK(run_cmd(bin + model + " --prompt hi --bogus", &out, &eout) == 2);
}

// ===========================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice3\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice3_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();

        // Host-only checks (run on every machine, Metal or not).
        run_test("w1: block_count cap (4096)", test_w1_block_count);
        run_test("w2: mixed-length PLE offsets/vocab + checked rows", test_w2_ple_offsets);
        run_test("sampler: greedy/temp/top_k/top_p/min_p/seed", test_sampler);
        run_test("sampler: UTF-8 boundary-safe streaming", test_utf8_stream);

        if (!MetalContext::device_available()) {
            std::printf("test_slice3: no Metal device (GPU parity checks skipped; %d host checks %s)\n", g_checks,
                        g_failures ? "FAILED" : "passed");
            for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
            ::rmdir(g_tmpdir.c_str());
            return g_failures ? 1 : 0;
        }
        MetalContext ctx;
        std::string err;
        if (!ctx.init(&err)) {
            std::fprintf(stderr, "test_slice3: Metal init failed: %s\n", err.c_str());
            return 1;
        }
        g_ctx = &ctx;
        std::printf("  device: %s\n", ctx.device_name().c_str());
        run_test("metal: forward kernel inventory", [] {
            for (const auto& k : metal_forward_kernel_names()) CHECK_MSG(g_ctx->has_kernel(k), k);
            CHECK(metal_forward_kernel_names().size() == 11 + 13);
        });
        run_test("gather: get_rows bit-exact + hc broadcast", test_get_rows);
        run_test("hc: hc_mix merged down_inject == separate == FP64", test_hc_mix_merged);
        run_test("moe: merged gate_up_exps + routed-only", [] { test_moe_merged(3); });
        run_test("gdn: small (modulo map, sigmoid gate, chunks)", test_gdn_small);
        run_test("gdn: real dims 16->32 heads, 128x128 state", test_gdn_real_dims);
        run_test("gdn: fail-closed validation", test_gdn_errors);
        run_test("qsa: sparse block-4 indexer + tail + causal", test_qsa_sparse);
        run_test("qsa: dense equivalence (seq <= top_k), no indexer", test_qsa_dense);
        run_test("qsa: real dims (16/2 heads, hd 256, rope 64)", test_qsa_real_dims);
        run_test("qsa: fail-closed validation", test_qsa_errors);
        run_test("model: Metal logits vs FP64 full-model reference", test_model_vs_reference);
        run_test("model: merged layout == separate layout", test_model_merged_layout);
        run_test("model: prefill+decode == step-by-step, ubatch", test_model_prefill_decode);
        run_test("model: unload frees all, reload, guards", test_model_unload_and_guards);
        run_test("cli: --prompt / --chat / sampling / guardrails", test_cli);

        g_ctx = nullptr;
        for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
        ::rmdir(g_tmpdir.c_str());
        if (g_failures) {
            std::printf("test_slice3: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice3: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
