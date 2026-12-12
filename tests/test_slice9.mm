// Slice 9 suite (specs/SLICE-9-PLE-ROOFLINE.md §4):
//  1. kernel inventory: the four pinned lists keep their contents / counts,
//     metal_opt_kernel_names() holds every Slice 9 kernel (all compiled), the
//     dispatch policy is a pure function of (type, in_dim, T == 1);
//  2. matmul parity: full-SIMD narrow-K GEMV (+ its T > 1 twin), split-8
//     wide-K GEMV, vectorized Q6_K unit loads and the simdgroup_float8x8
//     tiled prefill GEMM against an FP64 reference (non-multiple-of-32
//     out_dim and T, misaligned bindings, guard-band sentinels, NaN
//     propagation), merged == separate bits, chunked == single-launch bits;
//  3. split-precision --ple-gguf: external Q8_0 / F32 Engram tables over an
//     IQ4_NL model (FP64 reference, zero cache bytes, fingerprint
//     isolation, fail-closed loads);
//  4. MTP GGUF nextn_predict_layers: 5-block GGUF with one trailing MTP
//     layer == the 4-layer base GGUF bit for bit, fail-closed hparams;
//  5. overlapped layer-1 Engram prefetch: T == 1 decode bit-identical to the
//     synchronous path (logits + snapshot), fail closed on an Engram I/O
//     failure and on a max_gpu_bytes refusal of the PLE staging buffer;
//  6. --ppl perplexity CLI (non-overlapping + strided) vs an independent FP64
//     cross-entropy, fail-closed inputs, --ple-gguf CLI + /health fields;
// plus GPU-timestamp microbenchmarks of every new kernel against the kernel
// it replaces (printed, not asserted).
//
// The synthetic GGUF writer, the FP64 full-model reference and the CLI
// helpers are reused verbatim from tests/test_slice3.mm (included below with
// its main() renamed). Self-contained: no network, no real weights.
// Usage: test_slice9 <path-to-qwen4-metal-binary>
#define main test_slice3_main
#include "test_slice3.mm"
#undef main

#import <Metal/Metal.h>

#include <netinet/in.h>
#include <sys/socket.h>

#include <chrono>
#include <mutex>
#include <set>
#include <thread>

#include "json.hpp"
#include "server.hpp"

namespace {

const GGMLType kS9All[] = {GGMLType::F32,  GGMLType::F16,  GGMLType::BF16,   GGMLType::Q4_0,
                           GGMLType::Q5_0, GGMLType::Q8_0, GGMLType::Q4_K,   GGMLType::Q5_K,
                           GGMLType::Q6_K, GGMLType::IQ4_NL, GGMLType::IQ4_XS};
const GGMLType kS9Sg[] = {GGMLType::F32,  GGMLType::F16,  GGMLType::BF16, GGMLType::Q8_0,
                          GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::IQ4_XS};
const GGMLType kS9Flt[] = {GGMLType::F32, GGMLType::F16, GGMLType::BF16};

constexpr float kS9Sentinel = 12345.0f;

uint32_t s9_blk(GGMLType t) { return static_cast<uint32_t>(ggml_type_traits(static_cast<uint32_t>(t))->block_size); }

bool s9_same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool s9_has(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

std::string e2s(double e) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.3g", e);
    return b;
}

// FP64 y[t * out + o] = sum_i W[o, i] * x[t * in + i].
std::vector<double> s9_ref_mm(const std::vector<float>& W, const std::vector<float>& x, uint32_t in, uint32_t out,
                              uint32_t T) {
    std::vector<double> y(static_cast<size_t>(out) * T);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xr = x.data() + static_cast<size_t>(t) * in;
        for (uint32_t o = 0; o < out; ++o) {
            const float* wr = W.data() + static_cast<size_t>(o) * in;
            double acc = 0.0;
            for (uint32_t i = 0; i < in; ++i) acc += static_cast<double>(wr[i]) * xr[i];
            y[static_cast<size_t>(t) * out + o] = acc;
        }
    }
    return y;
}

MetalBuffer s9_guarded(const std::vector<float>& body, size_t pre, size_t post, float fill) {
    std::vector<float> v(pre, fill);
    v.insert(v.end(), body.begin(), body.end());
    v.insert(v.end(), post, fill);
    return up_f32(v);
}

// One matmul launch. kernel == nullptr: mtl::mul_mat (the production
// dispatch); otherwise that kernel launched directly with its own geometry.
struct S9Mm {
    GGMLType t = GGMLType::F32;
    uint32_t in = 0, out = 0, T = 1;
    uint32_t woff = 0, xoff = 0, yoff = 0;  // bytes / floats / floats
    const char* kernel = nullptr;
};

bool s9_launch_direct(const S9Mm& c, MetalBinding W, MetalBinding x, MetalBinding y, std::string* err) {
    uint64_t rb = 0;
    ggml_row_bytes(c.t, c.in, &rb);
    MetalMulMatParams p{};
    p.row_bytes = rb;
    p.expert_bytes = rb * c.out;
    p.in_dim = c.in;
    p.out_dim = c.out;
    p.n_tok = c.T;
    p.n_chunks = (c.in + 15) / 16;
    p.n_expert = 1;
    p.k = 1;
    p.split = metal_mat_split(c.in);
    const std::string k = c.kernel;
    auto cd = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
    MetalGrid grid, tg{128, 1, 1};
    if (k.rfind("mul_mm_sg_", 0) == 0) {
        grid = {cd(c.out, 32), cd(c.T, 32), 1};
    } else if (k.rfind("mul_mv_s8_", 0) == 0) {
        grid = {cd(c.out, 2), 1, 1};
        tg = {256, 1, 1};
    } else if (k.rfind("mul_mv_k256_", 0) == 0) {
        grid = {cd(c.out, 16), 1, 1};
    } else if (k.rfind("mul_mm_k256_", 0) == 0) {
        grid = {cd(c.out, 16), cd(c.T, 8), 1};
    } else if (k.rfind("mul_mm_", 0) == 0) {
        grid = {cd(c.out, 8 / p.split), cd(c.T, 8), 1};
    } else {
        grid = {cd(c.out, 16 / p.split), 1, 1};
    }
    return g_ctx->encode(k, {W, x, y}, &p, sizeof(p), grid, tg, err);
}

// Runs one matmul over raw weights / x with guard bands: 0xAB bytes before W
// and 0xCD after, NaN before / after x (any out-of-range x read poisons the
// result), sentinels before / after y (any stray write shows).
bool s9_run(const S9Mm& c, const std::vector<uint8_t>& wraw, const std::vector<float>& x, std::vector<float>* y,
            bool* guards_ok, std::string* err) {
    std::vector<uint8_t> wall(c.woff, 0xAB);
    wall.insert(wall.end(), wraw.begin(), wraw.end());
    wall.insert(wall.end(), 64, 0xCD);
    const size_t ny = static_cast<size_t>(c.out) * c.T;
    MetalBuffer wb = up_u8(wall), xb = s9_guarded(x, c.xoff, 16, NAN),
                yb = s9_guarded(std::vector<float>(ny, kS9Sentinel), c.yoff, 16, kS9Sentinel);
    const MetalBinding W(wb, c.woff), X(xb, 4ull * c.xoff), Y(yb, 4ull * c.yoff);
    const bool ok = g_ctx->run_batch(
        [&] {
            return c.kernel ? s9_launch_direct(c, W, X, Y, err)
                            : mtl::mul_mat(*g_ctx, c.t, W, c.in, c.out, X, c.T, Y, err);
        },
        err);
    if (!ok) return false;
    const auto all = rd_f32(yb, c.yoff + ny + 16);
    bool g = true;
    for (size_t i = 0; i < all.size(); ++i) {
        if ((i < c.yoff || i >= c.yoff + ny) && all[i] != kS9Sentinel) g = false;
    }
    *guards_ok = g;
    y->assign(all.begin() + c.yoff, all.begin() + static_cast<ptrdiff_t>(c.yoff + ny));
    return true;
}

struct S9Worst {
    double k256 = 0, s8 = 0, q6k = 0, sg = 0, sg_direct = 0;
} g_s9w;

// FP64 parity of one case (<= 1e-4). Returns the GPU output.
std::vector<float> s9_parity(const S9Mm& c, uint64_t seed, double* worst, const std::string& family) {
    Rng r(seed);
    const auto w = make_weights(c.t, c.in, c.out, r, 5);
    const auto wd = deq_rows(c.t, w, c.in, c.out);
    const auto x = rand_f32(r, static_cast<size_t>(c.in) * c.T, -1.0f, 1.0f);
    const auto ref = s9_ref_mm(wd, x, c.in, c.out, c.T);
    std::vector<float> y;
    bool guards = false;
    std::string err;
    const std::string what = family + " " + ggml_type_name(c.t) + " in " + std::to_string(c.in) + " out " +
                             std::to_string(c.out) + " T " + std::to_string(c.T) + " woff " + std::to_string(c.woff) +
                             " xoff " + std::to_string(c.xoff) + " yoff " + std::to_string(c.yoff);
    const bool ok = s9_run(c, w, x, &y, &guards, &err);
    CHECK_MSG(ok, what + ": " + err);
    if (!ok) return {};
    CHECK_MSG(guards, what + ": write outside y");
    const double e = max_abs_err(y, ref);
    *worst = std::max(*worst, e);
    CHECK_MSG(e <= 1e-4, what + " vs FP64 " + errs(e));
    return y;
}

std::string s9_http_get(uint16_t port, const std::string& path) {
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

}  // namespace

// ===========================================================================
// 1. Kernel inventory + dispatch policy
// ===========================================================================
static void test_s9_inventory() {
    CHECK(metal_kernel_names().size() == 47);
    CHECK(metal_forward_kernel_names().size() == 24);
    CHECK(metal_perf_kernel_names().size() == 22);
    CHECK(metal_kv_kernel_names().size() == 5);
    const auto& opt = metal_opt_kernel_names();
    std::vector<std::string> want;
    for (const char* s : {"f32", "f16", "bf16"}) want.push_back(std::string("mul_mv_k256_") + s);
    for (const char* s : {"f32", "f16", "bf16"}) want.push_back(std::string("mul_mm_k256_") + s);
    for (GGMLType t : kS9All) want.push_back(std::string("mul_mv_s8_") + metal_type_suffix(t));
    for (GGMLType t : kS9Sg) want.push_back(std::string("mul_mm_sg_") + metal_type_suffix(t));
    CHECK_MSG(opt == want, "metal_opt_kernel_names() has " + std::to_string(opt.size()) + " entries");
    CHECK(opt.size() == 3 + 3 + 11 + 8);
    std::set<std::string> seen;
    for (const auto* list : {&metal_kernel_names(), &metal_forward_kernel_names(), &metal_perf_kernel_names(),
                             &metal_kv_kernel_names(), &metal_opt_kernel_names()}) {
        for (const auto& k : *list) {
            CHECK_MSG(seen.insert(k).second, "kernel listed twice: " + k);
            CHECK_MSG(g_ctx->has_kernel(k), "no pipeline: " + k);
        }
    }
    for (const auto& k : opt) {
        const uint32_t need = k.rfind("mul_mv_s8_", 0) == 0 ? 256u : 128u;
        CHECK_MSG(g_ctx->kernel_max_threads(k) >= need, k + " max threads " + std::to_string(g_ctx->kernel_max_threads(k)));
    }
    // Pinned split policy and safe math unchanged.
    CHECK(metal_mat_split(1) == 1 && metal_mat_split(2032) == 1 && metal_mat_split(2033) == 2 &&
          metal_mat_split(2048) == 2 && metal_mat_split(4080) == 2 && metal_mat_split(4081) == 4 &&
          metal_mat_split(8192) == 4);
    const std::string& src = metal_shader_source();
    CHECK(s9_has(src, "#pragma METAL fp math_mode(safe)") && s9_has(src, "#pragma METAL fp contract(off)"));
    // Q6_K unit loads are vectorized; deq16<FMT_Q6_K> keeps its scalar reads.
    const size_t uw = src.find("inline void unit_w<FMT_Q6_K>");
    CHECK(uw != std::string::npos && src.find("packed_uchar4", uw) < src.find("\n}\n", uw));
    const size_t dq = src.find("inline void deq16<FMT_Q6_K>");
    CHECK(dq != std::string::npos && src.find("packed_uchar4", dq) > src.find("\n}\n", dq));

    // Dispatch policy: (type, in_dim, T == 1) only.
    using K = MetalMatKernel;
    for (GGMLType t : kS9Flt) {
        CHECK(metal_mat_kernel(t, 256, true) == K::MvK256 && metal_mat_kernel(t, 256, false) == K::MmK256);
        CHECK(metal_mat_kernel(t, 128, false) == K::Mm && metal_mat_kernel(t, 128, true) == K::Mv);
        CHECK(metal_mat_kernel(t, 1037, false) == K::Mm);  // in % 32 != 0
        CHECK(metal_mat_kernel(t, 8200, true) == K::MvS8);
    }
    for (GGMLType t : kS9All) {
        CHECK(metal_mat_kernel(t, 8192, true) == K::MvS8);
        CHECK(metal_mat_kernel(t, 2048, true) == K::Mv);
        const bool sg = std::find(std::begin(kS9Sg), std::end(kS9Sg), t) != std::end(kS9Sg);
        CHECK(metal_mat_kernel(t, 2048, false) == (sg ? K::MmSg : K::Mm));
        CHECK(metal_mat_kernel(t, 8192, false) == (sg ? K::MmSg : K::Mm));
        CHECK(metal_mat_kernel(t, 8191 - 8191 % s9_blk(t), true) == K::Mv);
    }
    CHECK(metal_mat_kernel(GGMLType::Q4_K, 256, false) == K::Mm && metal_mat_kernel(GGMLType::Q4_K, 512, false) == K::MmSg);
    CHECK(kMetalSgMinK == 512 && kMetalS8MinK == 8192 && kMetalK256Dim == 256);
}

// ===========================================================================
// 2. Matmul parity
// ===========================================================================
static void test_s9_k256() {
    uint64_t seed = 91000;
    for (GGMLType t : kS9Flt) {
        for (uint32_t out : {1u, 5u, 31u, 33u, 260u, 513u}) {
            for (uint32_t T : {1u, 2u, 4u, 9u, 17u, 32u, 37u, 64u}) {
                S9Mm c;
                c.t = t;
                c.in = 256;
                c.out = out;
                c.T = T;
                c.woff = (seed & 1) ? 4 : 260;
                c.xoff = (seed & 2) ? 1 : 0;
                c.yoff = (seed & 4) ? 3 : 0;
                s9_parity(c, seed++, &g_s9w.k256, "k256");
            }
        }
        // T > 1 twin == per-token GEMV, bit for bit.
        for (uint32_t out : {33u, 260u}) {
            const uint32_t T = 37;
            Rng r(seed++);
            const auto w = make_weights(t, 256, out, r, 5);
            const auto x = rand_f32(r, 256ull * T, -1, 1);
            MetalBuffer wb = up_u8(w), xb = up_f32(x), ym = zeros(static_cast<size_t>(out) * T),
                        yv = zeros(static_cast<size_t>(out) * T);
            std::string err;
            CHECK_MSG(g_ctx->run_batch([&] { return mtl::mul_mat(*g_ctx, t, wb, 256, out, xb, T, ym, &err); }, &err),
                      err);
            CHECK_MSG(g_ctx->run_batch(
                          [&] {
                              for (uint32_t tt = 0; tt < T; ++tt) {
                                  if (!mtl::mul_mat(*g_ctx, t, wb, 256, out, MetalBinding(xb, 1024ull * tt), 1,
                                                    MetalBinding(yv, 4ull * tt * out), &err)) {
                                      return false;
                                  }
                              }
                              return true;
                          },
                          &err),
                      err);
            CHECK_MSG(s9_same_bits(rd_f32(ym, out * T), rd_f32(yv, out * T)),
                      std::string(ggml_type_name(t)) + ": mul_mm_k256 != per-token mul_mv_k256 bits");
        }
    }
    std::printf("    narrow-K (k256 GEMV + twin): worst |err| vs FP64 = %.3g\n", g_s9w.k256);
}

static void test_s9_s8() {
    uint64_t seed = 92000;
    for (GGMLType t : kS9All) {
        std::vector<uint32_t> ins = {8192};
        if (s9_blk(t) == 1) ins.push_back(8200);  // float partial last unit (in % 16 == 8)
        if (t == GGMLType::Q4_K || t == GGMLType::BF16) ins.push_back(16384);
        for (uint32_t in : ins) {
            for (uint32_t out : {1u, 5u, 31u, 33u, 260u}) {
                if (in == 16384 && out > 33) continue;
                S9Mm c;
                c.t = t;
                c.in = in;
                c.out = out;
                c.T = 1;
                c.woff = (seed & 1) ? 4 : 0;
                c.xoff = (seed & 2) ? 1 : 0;
                c.yoff = (seed & 4) ? 3 : 0;
                CHECK(metal_mat_kernel(t, in, true) == MetalMatKernel::MvS8);
                s9_parity(c, seed++, &g_s9w.s8, "s8");
            }
        }
    }
    std::printf("    split-8 GEMV (11 types): worst |err| vs FP64 = %.3g\n", g_s9w.s8);
}

static void test_s9_q6k() {
    uint64_t seed = 93000;
    // Vectorized unit_w<FMT_Q6_K> in every Q6_K path: GEMV (split 1 / 2 / 4),
    // split-8 GEMV, Slice 5 GEMM, simdgroup GEMM.
    for (uint32_t in : {256u, 2048u, 4096u}) {
        for (uint32_t out : {1u, 33u, 1000u}) {
            for (uint32_t T : {1u, 5u, 37u}) {
                S9Mm c;
                c.t = GGMLType::Q6_K;
                c.in = in;
                c.out = out;
                c.T = T;
                c.woff = (seed & 1) ? 4 : 0;
                c.xoff = (seed & 2) ? 1 : 0;
                s9_parity(c, seed++, &g_s9w.q6k, "q6k");
            }
        }
    }
    // Slice 5 GEMM token == GEMV bit for bit (both decode units through unit_w).
    {
        const uint32_t in = 256, out = 45, T = 9;
        Rng r(seed++);
        const auto w = make_weights(GGMLType::Q6_K, in, out, r, 5);
        const auto x = rand_f32(r, static_cast<size_t>(in) * T, -1, 1);
        MetalBuffer wb = up_u8(w), xb = up_f32(x), ym = zeros(out * T), yv = zeros(out * T);
        std::string err;
        CHECK_MSG(g_ctx->run_batch([&] { return mtl::mul_mat(*g_ctx, GGMLType::Q6_K, wb, in, out, xb, T, ym, &err); },
                                   &err),
                  err);
        CHECK_MSG(g_ctx->run_batch(
                      [&] {
                          for (uint32_t tt = 0; tt < T; ++tt) {
                              if (!mtl::mul_mat(*g_ctx, GGMLType::Q6_K, wb, in, out, MetalBinding(xb, 4ull * tt * in), 1,
                                                MetalBinding(yv, 4ull * tt * out), &err)) {
                                  return false;
                              }
                          }
                          return true;
                      },
                      &err),
                  err);
        CHECK_MSG(s9_same_bits(rd_f32(ym, out * T), rd_f32(yv, out * T)), "Q6_K mul_mm token != mul_mv bits");
    }
    // deq16<FMT_Q6_K> (unchanged) still reproduces src/dequant.cpp bit for bit.
    {
        const uint32_t in = 512, rows = 7;
        Rng r(seed++);
        const auto w = make_weights(GGMLType::Q6_K, in, rows, r, 3);
        const auto want = deq_rows(GGMLType::Q6_K, w, in, rows);
        MetalBuffer wb = up_u8(w), ob = zeros(static_cast<size_t>(in) * rows);
        std::string err;
        CHECK_MSG(g_ctx->run_batch(
                      [&] { return mtl::dequantize_rows(*g_ctx, GGMLType::Q6_K, wb, in, rows, ob, &err); }, &err),
                  err);
        CHECK(s9_same_bits(rd_f32(ob, want.size()), want));
    }
    std::printf("    Q6_K vectorized unit loads: worst |err| vs FP64 = %.3g\n", g_s9w.q6k);
}

static void test_s9_sg() {
    uint64_t seed = 94000;
    for (GGMLType t : kS9Sg) {
        for (uint32_t out : {1u, 5u, 31u, 33u, 260u, 513u}) {
            for (uint32_t T : {2u, 4u, 9u, 17u, 32u, 37u, 64u}) {
                S9Mm c;
                c.t = t;
                c.in = 512;
                c.out = out;
                c.T = T;
                c.woff = (seed & 1) ? 4 : 260;
                c.xoff = (seed & 2) ? 1 : 0;
                c.yoff = (seed & 4) ? 3 : 0;
                CHECK(metal_mat_kernel(t, 512, false) == MetalMatKernel::MmSg);
                s9_parity(c, seed++, &g_s9w.sg, "mm_sg");
            }
        }
        for (uint32_t out : {33u, 260u}) {
            for (uint32_t T : {9u, 64u}) {
                S9Mm c;
                c.t = t;
                c.in = 2048;
                c.out = out;
                c.T = T;
                c.woff = 4;
                c.xoff = 1;
                s9_parity(c, seed++, &g_s9w.sg, "mm_sg");
            }
        }
    }
    // The tile kernel itself below the dispatch threshold (any in_dim % 32 == 0).
    for (GGMLType t : kS9Sg) {
        const std::vector<uint32_t> ins = s9_blk(t) == 256 ? std::vector<uint32_t>{256} : std::vector<uint32_t>{32, 64, 96, 256};
        for (uint32_t in : ins) {
            const std::string k = std::string("mul_mm_sg_") + metal_type_suffix(t);
            S9Mm c;
            c.t = t;
            c.in = in;
            c.out = 37;
            c.T = 33;
            c.woff = 4;
            c.xoff = 1;
            c.yoff = 3;
            c.kernel = k.c_str();
            s9_parity(c, seed++, &g_s9w.sg_direct, "mm_sg direct");
        }
    }
    std::printf("    simdgroup_float8x8 GEMM: worst |err| vs FP64 = %.3g (direct sub-threshold launches %.3g)\n",
                g_s9w.sg, g_s9w.sg_direct);
}

// NaN in one token's x poisons exactly that token; NaN in one weight row
// poisons exactly that row; everything else stays finite and correct.
static void s9_nan_case(GGMLType t, uint32_t in, uint32_t out, uint32_t T, const char* label) {
    Rng r(95000 + in + T + static_cast<uint32_t>(t));
    auto w = make_weights(t, in, out, r, 5);
    const uint32_t bad_row = out > 2 ? 2 : 0, bad_tok = T > 3 ? 3 : 0;
    uint64_t rb = 0;
    ggml_row_bytes(t, in, &rb);
    if (t == GGMLType::F32) {
        float nanv = NAN;
        std::memcpy(&w[bad_row * rb + 5 * 4], &nanv, 4);
    } else if (t == GGMLType::F16 || t == GGMLType::BF16) {
        const uint16_t nanh = t == GGMLType::F16 ? 0x7E00 : 0x7FC0;
        std::memcpy(&w[bad_row * rb + 5 * 2], &nanh, 2);
    } else {
        const uint16_t nanh = 0x7E00;  // NaN block scale (first block of the row)
        const size_t d_off = t == GGMLType::Q6_K ? 208 : 0;
        std::memcpy(&w[bad_row * rb + d_off], &nanh, 2);
    }
    const auto wd = deq_rows(t, w, in, out);
    auto x = rand_f32(r, static_cast<size_t>(in) * T, -1, 1);
    if (T > 1) x[static_cast<size_t>(bad_tok) * in + 7] = NAN;
    S9Mm c;
    c.t = t;
    c.in = in;
    c.out = out;
    c.T = T;
    std::vector<float> y;
    bool guards = false;
    std::string err;
    CHECK_MSG(s9_run(c, w, x, &y, &guards, &err), err);
    CHECK(guards);
    const auto ref = s9_ref_mm(wd, x, in, out, T);
    bool ok = y.size() == ref.size();
    double e = 0;
    for (uint32_t tt = 0; ok && tt < T; ++tt) {
        for (uint32_t o = 0; o < out; ++o) {
            const float g = y[static_cast<size_t>(tt) * out + o];
            const bool poisoned = o == bad_row || (T > 1 && tt == bad_tok);
            if (poisoned) {
                ok = ok && std::isnan(g);
            } else {
                ok = ok && std::isfinite(g);
                e = std::max(e, std::fabs(g - ref[static_cast<size_t>(tt) * out + o]));
            }
        }
    }
    CHECK_MSG(ok && e <= 1e-4, std::string(label) + " " + ggml_type_name(t) + ": NaN isolation / propagation, err " + e2s(e));
}

static void test_s9_nan() {
    for (GGMLType t : kS9Flt) {
        s9_nan_case(t, 256, 37, 1, "k256 GEMV");
        s9_nan_case(t, 256, 37, 9, "k256 GEMM");
    }
    for (GGMLType t : {GGMLType::F32, GGMLType::BF16, GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::IQ4_NL}) {
        s9_nan_case(t, 8192, 9, 1, "split-8");
    }
    for (GGMLType t : kS9Sg) s9_nan_case(t, 512, 37, 37, "mm_sg");
}

// A merged matrix and its separate halves (same in_dim, different out_dim)
// agree bit for bit for every new kernel.
static void s9_merged_case(GGMLType t, uint32_t in, uint32_t T) {
    Rng r(96000 + in * 7 + T + static_cast<uint32_t>(t));
    const uint32_t a = 37, b = 4;
    TW wa, wb;
    wa.make(t, in, a, r, 5);
    wb.make(t, in, b, r, 5);
    const TW wm = TW::concat(wa, wb);
    const auto x = rand_f32(r, static_cast<size_t>(in) * T, -1, 1);
    MetalBuffer ba = up_u8(wa.raw), bb = up_u8(wb.raw), bm = up_u8(wm.raw), xb = up_f32(x), ya = zeros(a * T),
                yb = zeros(b * T), ym = zeros((a + b) * T);
    std::string err;
    CHECK_MSG(g_ctx->run_batch(
                  [&] {
                      return mtl::mul_mat(*g_ctx, t, ba, in, a, xb, T, ya, &err) &&
                             mtl::mul_mat(*g_ctx, t, bb, in, b, xb, T, yb, &err) &&
                             mtl::mul_mat(*g_ctx, t, bm, in, a + b, xb, T, ym, &err);
                  },
                  &err),
              err);
    const auto va = rd_f32(ya, a * T), vb = rd_f32(yb, b * T), vm = rd_f32(ym, (a + b) * T);
    bool same = true;
    for (uint32_t tt = 0; tt < T; ++tt) {
        for (uint32_t o = 0; o < a + b; ++o) {
            const float want = o < a ? va[tt * a + o] : vb[tt * b + o - a];
            same = same && std::memcmp(&want, &vm[tt * (a + b) + o], 4) == 0;
        }
    }
    CHECK_MSG(same, std::string("merged != separate: ") + ggml_type_name(t) + " in " + std::to_string(in) + " T " +
                        std::to_string(T));
}

static void test_s9_merged() {
    for (GGMLType t : kS9Flt) {
        for (uint32_t T : {1u, 9u, 37u}) s9_merged_case(t, 256, T);
    }
    for (GGMLType t : {GGMLType::Q4_K, GGMLType::BF16}) s9_merged_case(t, 8192, 1);
    for (GGMLType t : {GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::BF16, GGMLType::IQ4_XS, GGMLType::Q8_0}) {
        for (uint32_t in : {512u, 2048u}) {
            for (uint32_t T : {9u, 37u}) s9_merged_case(t, in, T);
        }
    }
}

// Chunked prefill: launches of T = 4, 9 and 32 over consecutive token
// ranges == one T = 45 launch, bit for bit.
static void s9_chunk_case(GGMLType t, uint32_t in, uint32_t out) {
    const uint32_t T = 45;
    Rng r(97000 + in + out + static_cast<uint32_t>(t));
    const auto w = make_weights(t, in, out, r, 5);
    const auto x = rand_f32(r, static_cast<size_t>(in) * T, -1, 1);
    MetalBuffer wb = up_u8(w), xb = up_f32(x), y1 = zeros(static_cast<size_t>(out) * T),
                y2 = zeros(static_cast<size_t>(out) * T);
    std::string err;
    CHECK_MSG(g_ctx->run_batch([&] { return mtl::mul_mat(*g_ctx, t, wb, in, out, xb, T, y1, &err); }, &err), err);
    CHECK_MSG(g_ctx->run_batch(
                  [&] {
                      uint32_t t0 = 0;
                      for (uint32_t c : {4u, 9u, 32u}) {
                          if (!mtl::mul_mat(*g_ctx, t, wb, in, out, MetalBinding(xb, 4ull * t0 * in), c,
                                            MetalBinding(y2, 4ull * t0 * out), &err)) {
                              return false;
                          }
                          t0 += c;
                      }
                      return true;
                  },
                  &err),
              err);
    CHECK_MSG(s9_same_bits(rd_f32(y1, out * T), rd_f32(y2, out * T)),
              std::string("chunked 4+9+32 != single 45: ") + ggml_type_name(t) + " in " + std::to_string(in));
}

static void test_s9_chunked() {
    for (GGMLType t : kS9Sg) s9_chunk_case(t, 512, 70);
    for (GGMLType t : {GGMLType::Q4_K, GGMLType::BF16, GGMLType::Q6_K}) s9_chunk_case(t, 2048, 37);
    for (GGMLType t : kS9Flt) s9_chunk_case(t, 256, 70);
}

// ===========================================================================
// 3. Split-precision --ple-gguf
// ===========================================================================
namespace {

std::string g_s9_iq4nl, g_s9_noengram, g_s9_ple_q8, g_s9_ple_f32;
TW g_s9_tab_q8, g_s9_tab_f32;

SynthModel& s9_iq4nl_model() {
    static SynthModel m = [] {
        SynthModel s = synth_model();
        Rng r(99001);
        s.engram.make(GGMLType::IQ4_NL, synth::kRowElems, synth::kRows, r, 1);
        return s;
    }();
    return m;
}

std::string s9_write_ple(const std::string& stem, GGMLType t, uint32_t row_elems, uint32_t rows, uint64_t seed,
                         TW* out = nullptr, const char* name = kEngramTensorName) {
    Rng r(seed);
    TW tab;
    tab.make(t, row_elems, rows, r, 1);
    const std::string p = tmp_path(stem + ".gguf");
    write_file(p, build_gguf({kv_str("general.name", "s9-ple")},
                             {TSpec{name, {row_elems, rows}, static_cast<uint32_t>(t), tab.raw}}));
    if (out) *out = tab;
    return p;
}

void s9_ensure_files() {
    ensure_synth_files();
    if (!g_s9_iq4nl.empty()) return;
    const SynthModel& sm = s9_iq4nl_model();
    BuildOpts o;
    g_s9_iq4nl = sm.write("s9_iq4nl", o);
    auto ts = sm.tensors(o);
    ts.erase(std::remove_if(ts.begin(), ts.end(),
                            [](const TSpec& s) { return s.name.rfind("per_layer_token_embd", 0) == 0; }),
             ts.end());
    g_s9_noengram = tmp_path("s9_noengram.gguf");
    write_file(g_s9_noengram, build_gguf(sm.kvs(o), ts));
    g_s9_ple_q8 = s9_write_ple("s9_ple_q8", GGMLType::Q8_0, synth::kRowElems, synth::kRows, 99101, &g_s9_tab_q8);
    g_s9_ple_f32 = s9_write_ple("s9_ple_f32", GGMLType::F32, synth::kRowElems, synth::kRows, 99102, &g_s9_tab_f32);
}

std::vector<double> s9_ref_logits(const SynthModel& sm, const std::vector<int32_t>& prompt) {
    RefModel rm;
    rm.init(sm);
    std::vector<double> all;
    for (int32_t t : prompt) {
        const auto l = rm.step(t);
        all.insert(all.end(), l.begin(), l.end());
    }
    return all;
}

// The IQ4_NL model with its Engram table replaced by `tab` (no scale tensor
// in the standalone GGUF: scale 1).
SynthModel s9_with_table(const TW& tab) {
    SynthModel s = s9_iq4nl_model();
    s.engram = tab;
    s.engram_scale = 1.0f;
    return s;
}

bool s9_load(Qwen4Engine& e, const std::string& path, const std::string& ple, std::string* err, uint32_t max_ctx = 64,
             bool overlap = true, uint64_t max_gpu = 0) {
    EngineOptions o;
    o.max_ctx = max_ctx;
    o.ple_gguf_path = ple;
    o.overlap_engram_prefetch = overlap;
    o.max_gpu_bytes = max_gpu;
    return e.load(path, o, err);
}

}  // namespace

static void test_s9_ple_gguf() {
    s9_ensure_files();
    const uint32_t V = synth_model().n_vocab, T = static_cast<uint32_t>(g_prompt.size());
    std::string err;
    // Embedded IQ4_NL table (the compact core GGUF on its own).
    Qwen4Engine base;
    CHECK_MSG(s9_load(base, g_s9_iq4nl, "", &err), err);
    CHECK(base.engram_type() == GGMLType::IQ4_NL && !base.external_ple());
    std::vector<float> lb;
    CHECK_MSG(base.forward(g_prompt, &lb, &err, true), err);
    const auto ref_base = s9_ref_logits(s9_iq4nl_model(), g_prompt);
    CHECK_MSG(max_abs_err(lb, ref_base) <= 1e-3, "embedded IQ4_NL vs FP64 " + errs(max_abs_err(lb, ref_base)));

    double worst = 0;
    for (int which = 0; which < 2; ++which) {
        const std::string& ple = which == 0 ? g_s9_ple_q8 : g_s9_ple_f32;
        const TW& tab = which == 0 ? g_s9_tab_q8 : g_s9_tab_f32;
        const GGMLType want_t = which == 0 ? GGMLType::Q8_0 : GGMLType::F32;
        const std::string L = std::string(ggml_type_name(want_t)) + " --ple-gguf: ";
        Qwen4Engine eng;
        CHECK_MSG(s9_load(eng, g_s9_iq4nl, ple, &err), L + err);
        CHECK(eng.engram_type() == want_t && eng.external_ple());
        CHECK(eng.engram_cache_bytes() == 0 && eng.engram_cache_hits() == 0);
        std::vector<float> l;
        CHECK_MSG(eng.forward(g_prompt, &l, &err, true), L + err);
        const SynthModel ext = s9_with_table(tab);
        const auto ref = s9_ref_logits(ext, g_prompt);
        const double e = max_abs_err(l, ref);
        worst = std::max(worst, e);
        CHECK_MSG(e <= 1e-3, L + "vs FP64 reference with the external table " + errs(e));
        CHECK_MSG(max_abs_err(l, ref_base) > 1e-3, L + "indistinguishable from the embedded table");
        // Zero-RAM Engram from the external file: exactly ple_n_heads rows per token.
        uint64_t rb = 0;
        ggml_row_bytes(want_t, synth::kRowElems, &rb);
        CHECK(eng.engram_rows_read() == static_cast<uint64_t>(T) * 4 && eng.engram_bytes_read() == eng.engram_rows_read() * rb);
        CHECK(l.size() == static_cast<size_t>(T) * V);
    }
    // A core GGUF without any embedded table runs from the external one.
    {
        Qwen4Engine eng;
        CHECK_MSG(s9_load(eng, g_s9_noengram, g_s9_ple_q8, &err), err);
        std::vector<float> l;
        CHECK_MSG(eng.forward(g_prompt, &l, &err, true), err);
        const double e = max_abs_err(l, s9_ref_logits(s9_with_table(g_s9_tab_q8), g_prompt));
        worst = std::max(worst, e);
        CHECK_MSG(e <= 1e-3, "no embedded table + --ple-gguf vs FP64 " + errs(e));
        Qwen4Engine none;
        CHECK(!s9_load(none, g_s9_noengram, "", &err) && s9_has(err, "per_layer_token_embd.weight"));
    }
    std::printf("    --ple-gguf: worst |logit err| vs FP64 (external Q8_0 / F32) = %.3g\n", worst);

    // Snapshots never cross Engram tables.
    {
        Qwen4Engine a, a2, b, c;
        CHECK_MSG(s9_load(a, g_s9_iq4nl, g_s9_ple_q8, &err) && s9_load(a2, g_s9_iq4nl, g_s9_ple_q8, &err) &&
                      s9_load(b, g_s9_iq4nl, g_s9_ple_f32, &err) && s9_load(c, g_s9_iq4nl, "", &err),
                  err);
        std::vector<float> l;
        CHECK_MSG(a.forward({g_prompt.data(), 6}, &l, &err), err);
        EngineSnapshot snap;
        CHECK_MSG(a.save_snapshot(&snap, &err), err);
        CHECK(a.state_fingerprint() != b.state_fingerprint() && a.state_fingerprint() != c.state_fingerprint() &&
              b.state_fingerprint() != c.state_fingerprint());
        CHECK(a.state_fingerprint() == a2.state_fingerprint());
        err.clear();
        CHECK(!b.restore_snapshot(snap, &err) && s9_has(err, "different model"));
        err.clear();
        CHECK(!c.restore_snapshot(snap, &err) && s9_has(err, "different model"));
        CHECK_MSG(a2.restore_snapshot(snap, &err), err);
        CHECK(a2.n_past() == 6);
    }

    // Fail closed.
    struct Bad {
        std::string path, needle;
    };
    const std::string garbage = tmp_path("s9_garbage.gguf");
    write_file(garbage, std::vector<uint8_t>{'n', 'o', 't', ' ', 'g', 'g', 'u', 'f'});
    const std::vector<Bad> bad = {
        {g_tmpdir + "/s9_missing.gguf", "--ple-gguf"},
        {garbage, "--ple-gguf"},
        {s9_write_ple("s9_ple_notensor", GGMLType::F32, 32, 48, 99103, nullptr, "other.weight"),
         "per_layer_token_embd.weight"},
        {s9_write_ple("s9_ple_wide", GGMLType::Q8_0, 64, 48, 99104), "row_elems"},
        {s9_write_ple("s9_ple_short", GGMLType::Q8_0, 32, 40, 99105), "exceed table rows"},
    };
    for (const Bad& b : bad) {
        Qwen4Engine eng;
        err.clear();
        CHECK_MSG(!s9_load(eng, g_s9_iq4nl, b.path, &err) && s9_has(err, b.needle), b.path + ": " + err);
        CHECK(!eng.loaded() && eng.allocated_bytes() == 0 && !eng.external_ple());
    }
}

// ===========================================================================
// 4. MTP GGUF nextn_predict_layers
// ===========================================================================
namespace {

std::vector<KV> s9_mtp_kvs(const std::vector<uint32_t>& recurrent, uint32_t nextn, uint32_t block_count = 5) {
    BuildOpts o;
    o.block_count = block_count;
    auto kvs = synth_model().kvs(o);
    kvs.push_back(kv_u32("qwen4exp.nextn_predict_layers", nextn));
    kvs.push_back(kv_arr_u32("qwen4exp.attention.recurrent_layers", recurrent));
    return kvs;
}

}  // namespace

static void test_s9_mtp() {
    s9_ensure_files();
    const SynthModel& sm = synth_model();
    Rng r(99200);
    // 5 blocks: the 4 base layers + one trailing full-attention MTP layer with
    // quantized Hyper-Connections (never loaded by the base forward pass).
    auto ts = sm.tensors(BuildOpts());
    TW hcdi, q, eh, gi;
    hcdi.make(GGMLType::Q4_K, synth::kHD, synth::kLr + synth::kHc, r, 5);
    q.make(GGMLType::Q8_0, synth::kN, 2 * synth::kHeads * synth::kHdim, r, 3);
    eh.make(GGMLType::F16, 2 * synth::kN, synth::kN, r, 3);
    gi.make(GGMLType::BF16, synth::kN, synth::kE, r, 1);
    ts.push_back({"blk.4.hc_attn_down_inject.weight", {hcdi.in, hcdi.out}, static_cast<uint32_t>(hcdi.t), hcdi.raw});
    ts.push_back({"blk.4.attn_q.weight", {q.in, q.out}, static_cast<uint32_t>(q.t), q.raw});
    ts.push_back({"blk.4.nextn.eh_proj.weight", {eh.in, eh.out}, static_cast<uint32_t>(eh.t), eh.raw});
    ts.push_back({"blk.4.ffn_gate_inp.weight", {gi.in, gi.out}, static_cast<uint32_t>(gi.t), gi.raw});
    const std::string mtp = tmp_path("s9_mtp.gguf");
    write_file(mtp, build_gguf(s9_mtp_kvs({1, 1, 1, 0, 0}, 1), ts));

    std::string err;
    GGUFModel m;
    Qwen4HParams hp;
    CHECK_MSG(m.open(mtp, &err) && load_qwen4_hparams(m, &hp, &err), err);
    CHECK(hp.n_layer == 5 && hp.nextn_predict_layers == 1 && hp.base_layers() == 4);
    CHECK(hp.recurrent == std::vector<uint8_t>({1, 1, 1, 0, 0}) && hp.full_attention_interval == 4);

    Qwen4Engine a, b;
    CHECK_MSG(load_engine(a, mtp, &err), err);
    CHECK_MSG(load_engine(b, g_unmerged_path, &err), err);
    const EngineLayout& lay = a.layout();
    CHECK(lay.n_layer == 4 && lay.n_nextn == 1 && lay.n_recurrent == 3 && lay.n_attention == 1 && lay.n_indexer == 1 &&
          lay.n_moe == 4 && lay.ple_layers == std::vector<uint32_t>{1});
    CHECK(b.layout().n_layer == 4 && b.layout().n_nextn == 0);
    CHECK(lay.weight_bytes == b.layout().weight_bytes);  // no MTP tensor uploaded
    std::vector<float> la, lb;
    CHECK_MSG(a.forward(g_prompt, &la, &err, true), err);
    CHECK_MSG(b.forward(g_prompt, &lb, &err, true), err);
    CHECK_MSG(s9_same_bits(la, lb), "MTP GGUF base layers != 4-layer base GGUF (prefill)");
    for (int32_t tok : {3, 17, 5}) {
        CHECK_MSG(a.forward({&tok, 1}, &la, &err) && b.forward({&tok, 1}, &lb, &err), err);
        CHECK_MSG(s9_same_bits(la, lb), "MTP GGUF base layers != 4-layer base GGUF (decode)");
    }
    const auto ref = ref_logits(g_prompt);
    {
        Qwen4Engine c;
        CHECK_MSG(load_engine(c, mtp, &err), err);
        std::vector<float> l;
        CHECK_MSG(c.forward(g_prompt, &l, &err, true), err);
        CHECK_MSG(max_abs_err(l, ref) <= 1e-3, "MTP GGUF vs FP64 reference " + errs(max_abs_err(l, ref)));
    }

    // Fail closed.
    auto hp_fails = [&](const std::vector<KV>& kvs, const char* name, const char* needle) {
        Qwen4HParams h;
        std::string e;
        const bool ok = hp_from_kvs(kvs, name, &h, &e);
        CHECK_MSG(!ok && s9_has(e, needle), std::string(name) + ": " + e);
    };
    hp_fails(s9_mtp_kvs({1, 1, 1, 0, 0}, 5), "s9_nextn5", "nextn_predict_layers");
    hp_fails(s9_mtp_kvs({1, 1, 1, 0, 0}, 7), "s9_nextn7", "nextn_predict_layers");
    hp_fails(s9_mtp_kvs({1, 1, 0, 0, 0}, 1), "s9_base_violates", "disagrees with full_attention_interval");
    hp_fails(s9_mtp_kvs({1, 1, 1, 0, 1}, 1), "s9_mtp_recurrent", "disagrees with full_attention_interval");
    {
        auto kvs = replace_kv(s9_mtp_kvs({1, 1, 1, 0, 0}, 1), kv_arr_u32("qwen4exp.ple.layers", {4}));
        hp_fails(kvs, "s9_ple_on_mtp", "trailing MTP layer");
    }
    {
        // Without the key, block 4 follows the interval (recurrent) and the
        // explicit schedule disagrees.
        BuildOpts o;
        o.block_count = 5;
        auto kvs = sm.kvs(o);
        kvs.push_back(kv_arr_u32("qwen4exp.attention.recurrent_layers", {1, 1, 1, 0, 0}));
        hp_fails(kvs, "s9_no_nextn", "disagrees with full_attention_interval");
    }
    {
        Qwen4HParams h;
        std::string e;
        CHECK_MSG(hp_from_kvs(s9_mtp_kvs({1, 1, 1, 0}, 0, 4), "s9_nextn0", &h, &e), e);
        CHECK(h.base_layers() == 4 && h.nextn_predict_layers == 0);
    }
}

// ===========================================================================
// 5. Overlapped layer-1 Engram prefetch
// ===========================================================================
static void test_s9_prefetch() {
    s9_ensure_files();
    std::string err;
    for (int ext = 0; ext < 2; ++ext) {
        const std::string model = ext ? g_s9_iq4nl : g_unmerged_path;
        const std::string ple = ext ? g_s9_ple_q8 : "";
        const std::string L = ext ? "external Q8_0: " : "embedded: ";
        Qwen4Engine a, b;
        CHECK_MSG(s9_load(a, model, ple, &err, 64, true) && s9_load(b, model, ple, &err, 64, false), L + err);
        // Token-by-token from position 0: every step is a T == 1 decode.
        bool same = true;
        std::vector<float> la, lb;
        for (int32_t tok : g_prompt) {
            CHECK_MSG(a.forward({&tok, 1}, &la, &err) && b.forward({&tok, 1}, &lb, &err), L + err);
            same = same && s9_same_bits(la, lb);
        }
        CHECK_MSG(same, L + "overlapped decode logits != synchronous decode logits");
        CHECK_MSG(a.engram_prefetch_overlaps() == g_prompt.size() && b.engram_prefetch_overlaps() == 0,
                  L + "overlaps " + std::to_string(a.engram_prefetch_overlaps()));
        CHECK(a.engram_rows_read() == b.engram_rows_read() && a.engram_rows_read() == g_prompt.size() * 4);
        EngineSnapshot sa, sb;
        CHECK_MSG(a.save_snapshot(&sa, &err) && b.save_snapshot(&sb, &err), L + err);
        CHECK_MSG(sa.n_past == sb.n_past && sa.history == sb.history && s9_same_bits(sa.data, sb.data) &&
                      sa.kv_bytes == sb.kv_bytes && sa.fingerprint == sb.fingerprint,
                  L + "overlapped snapshot != synchronous snapshot");
        // Prefill (synchronous gather) then overlapped decode.
        CHECK_MSG(a.reset_state(&err) && b.reset_state(&err), err);
        CHECK_MSG(a.forward({g_prompt.data(), 8}, &la, &err) && b.forward({g_prompt.data(), 8}, &lb, &err), L + err);
        same = s9_same_bits(la, lb);
        for (size_t i = 8; i < g_prompt.size(); ++i) {
            CHECK_MSG(a.forward({&g_prompt[i], 1}, &la, &err) && b.forward({&g_prompt[i], 1}, &lb, &err), L + err);
            same = same && s9_same_bits(la, lb);
        }
        CHECK_MSG(same, L + "prefill + overlapped decode != synchronous");
        CHECK(a.save_snapshot(&sa, &err) && b.save_snapshot(&sb, &err) && s9_same_bits(sa.data, sb.data));
    }
    // Overlapped decode vs the FP64 reference.
    {
        Qwen4Engine a;
        CHECK_MSG(s9_load(a, g_unmerged_path, "", &err), err);
        const uint32_t V = synth_model().n_vocab;
        double e = 0;
        std::vector<float> l;
        for (size_t t = 0; t < g_prompt.size(); ++t) {
            CHECK_MSG(a.forward({&g_prompt[t], 1}, &l, &err), err);
            const std::vector<double> want(g_ref.begin() + static_cast<ptrdiff_t>(t * V),
                                           g_ref.begin() + static_cast<ptrdiff_t>((t + 1) * V));
            e = std::max(e, max_abs_err(l, want));
        }
        CHECK_MSG(e <= 1e-3, "overlapped decode vs FP64 " + errs(e));
        std::printf("    overlapped decode: max |logit err| vs FP64 = %.3g, %llu overlapped steps\n", e,
                    static_cast<unsigned long long>(a.engram_prefetch_overlaps()));
    }

    // Engram I/O failure.
    {
        const std::string copy = tmp_path("s9_ple_trunc.gguf");
        write_file(copy, [&] {
            std::vector<uint8_t> v;
            FILE* f = std::fopen(g_s9_ple_q8.c_str(), "rb");
            if (f) {
                uint8_t buf[4096];
                size_t n;
                while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) v.insert(v.end(), buf, buf + n);
                std::fclose(f);
            }
            return v;
        }());
        Qwen4Engine e;
        CHECK_MSG(s9_load(e, g_s9_iq4nl, copy, &err), err);
        std::vector<float> l;
        CHECK_MSG(e.forward({g_prompt.data(), 4}, &l, &err), err);
        CHECK(::truncate(copy.c_str(), 0) == 0);
        // Prefill (synchronous gather): fails before any GPU work, state intact.
        err.clear();
        CHECK(!e.forward({g_prompt.data() + 4, 2}, &l, &err) && !err.empty());
        EngineSnapshot s;
        std::string e2;
        CHECK_MSG(e.n_past() == 4 && e.save_snapshot(&s, &e2), "after prefill Engram failure: " + e2);
        // Overlapped decode: layer 0 was already committed -> invalid state.
        err.clear();
        CHECK_MSG(!e.forward({&g_prompt[4], 1}, &l, &err) && s9_has(err, "reset_state"), err);
        CHECK(e.n_past() == 4);
        err.clear();
        CHECK(!e.save_snapshot(&s, &err) && s9_has(err, "invalid"));
        err.clear();
        CHECK(!e.forward({&g_prompt[4], 1}, &l, &err) && s9_has(err, "invalid"));
        CHECK_MSG(e.reset_state(&err), err);
        CHECK(e.n_past() == 0 && !e.context().in_batch());
    }

    // max_gpu_bytes refuses the PLE staging buffer emb[s]: nothing reaches
    // the GPU or NVMe, state intact.
    {
        Qwen4Engine u;
        CHECK_MSG(s9_load(u, g_unmerged_path, "", &err), err);
        const uint64_t A = u.allocated_bytes();
        u.unload();
        MetalBuffer p4, p512;
        CHECK_MSG(g_ctx->alloc(4, &p4, &err) && g_ctx->alloc(512, &p512, &err), err);
        const uint64_t c4 = p4.charged_bytes(), c512 = p512.charged_bytes();
        // Slice 12B admission rounds the resident estimate up independently
        // of this device's actual charges. Set the exact runtime cap on the
        // context so this test reaches staging even on sub-page allocators.
        Qwen4Engine e;
        CHECK_MSG(e.context().init(&err, A + c4), err);
        CHECK_MSG(s9_load(e, g_unmerged_path, "", &err), err);
        CHECK(e.context().max_gpu_bytes() == A + c4);
        CHECK(e.allocated_bytes() == A);
        std::vector<float> l;
        err.clear();
        CHECK_MSG(!e.forward({&g_prompt[0], 1}, &l, &err) && s9_has(err, "max_gpu_bytes"), err);
        CHECK(e.n_past() == 0 && e.engram_rows_read() == 0 && e.engram_prefetch_overlaps() == 0 &&
              e.allocated_bytes() == A && !e.context().in_batch());
        EngineSnapshot s;
        CHECK_MSG(e.save_snapshot(&s, &err), err);  // state still valid
        // The bracket: ids + emb fit with one more emb-sized allowance.
        Qwen4Engine f;
        CHECK_MSG(f.context().init(&err, A + c4 + c512), err);
        CHECK_MSG(s9_load(f, g_unmerged_path, "", &err), err);
        CHECK(f.context().max_gpu_bytes() == A + c4 + c512);
        CHECK_MSG(f.forward({&g_prompt[0], 1}, &l, &err), "cap A + ids + emb: " + err);
        CHECK(f.engram_prefetch_overlaps() == 1);
    }
}

// ===========================================================================
// 6. --ppl CLI, --ple-gguf CLI, /health
// ===========================================================================
namespace {

const char* kPplText =
    "hello world, hello world! The zebra-quokka sentinel walks: hello w\xC3\xA9rld. "
    "hello world hello world, world hello, hello world.";

struct PplLine {
    bool ok = false;
    uint64_t tokens = 0, scored = 0;
    double nll = 0, ppl = 0;
    std::string kv, engram;
};

PplLine parse_ppl(const std::string& out) {
    PplLine p;
    const size_t at = out.find("ppl: tokens=");
    if (at == std::string::npos) return p;
    unsigned long long tk = 0, sc = 0;
    double nll = 0, ppl = 0, tps = 0, el = 0;
    char kv[32] = {0}, en[32] = {0};
    const int n = std::sscanf(out.c_str() + at,
                              "ppl: tokens=%llu scored=%llu nll=%lf ppl=%lf prefill_tok_s=%lf kv=%31s engram=%31s "
                              "elapsed_s=%lf",
                              &tk, &sc, &nll, &ppl, &tps, kv, en, &el);
    p.ok = n == 8;
    p.tokens = tk;
    p.scored = sc;
    p.nll = nll;
    p.ppl = ppl;
    p.kv = kv;
    p.engram = en;
    return p;
}

// Independent FP64 cross-entropy over the engine's logits: every target p
// is scored once, from the window that the --ppl policy assigns it
// (non-overlapping: window floor(p / L), target p % L != 0; strided: the
// first window whose end covers p), with context ids[start .. p).
struct PplRef {
    double nll = 0;
    uint64_t scored = 0;
    size_t n_tokens = 0;
};

PplRef ppl_reference(Qwen4Engine& eng, const std::vector<int32_t>& ids, size_t L, size_t stride) {
    PplRef r;
    r.n_tokens = ids.size();
    const size_t N = ids.size(), V = eng.n_vocab();
    std::map<size_t, std::vector<size_t>> by_start;
    for (size_t p = 1; p < N; ++p) {
        size_t start = 0;
        if (stride == 0) {
            if (p % L == 0) continue;  // first token of a window: no context
            start = p / L * L;
        } else if (p >= L) {
            start = (p + 1 - L + stride - 1) / stride * stride;
        }
        by_start[start].push_back(p);
    }
    std::string err;
    for (const auto& [start, targets] : by_start) {
        const size_t last = targets.back();
        std::vector<float> logits;
        if (!eng.reset_state(&err) ||
            !eng.forward(std::span<const int32_t>(ids.data() + start, last - start), &logits, &err, true)) {
            r.scored = 0;
            return r;
        }
        for (size_t p : targets) {
            const float* row = logits.data() + (p - start - 1) * V;
            const double lt = row[static_cast<size_t>(ids[p])];
            double s = 0;
            for (size_t v = 0; v < V; ++v) s += std::exp(static_cast<double>(row[v]) - lt);
            r.nll += std::log(s);
            ++r.scored;
        }
    }
    return r;
}

}  // namespace

static void test_s9_ppl_cli() {
    CHECK_MSG(!g_bin.empty(), "test_slice9 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    s9_ensure_files();
    const std::string txt = tmp_path("s9_corpus.txt");
    write_file(txt, std::vector<uint8_t>(kPplText, kPplText + std::strlen(kPplText)));
    const std::string bin = "'" + g_bin + "'";
    const std::string model = " --model '" + g_unmerged_path + "' --max-ctx 64";
    std::string out, eo;

    Qwen4Engine eng;
    std::string err;
    CHECK_MSG(load_engine(eng, g_unmerged_path, &err, 256, 64), err);
    Tokenizer tok;
    CHECK_MSG(tok.load(eng.model(), &err), err);
    std::vector<int32_t> ids;
    CHECK_MSG(tok.encode(kPplText, &ids, &err, false), err);
    CHECK_MSG(ids.size() >= 40 && ids.size() < 64, "corpus tokens " + std::to_string(ids.size()));

    struct Mode {
        std::string flags;
        size_t L, stride;
        uint64_t max_tokens;
    };
    const std::vector<Mode> modes = {
        {"", 64, 0, 0},                                    // default ctx = min(max_ctx, 2048): one window
        {" --ppl-ctx 16", 16, 0, 0},                       // non-overlapping windows
        {" --ppl-ctx 16 --ppl-stride 4", 16, 4, 0},        // sliding windows
        {" --ppl-ctx 12 --ppl-stride 6", 12, 6, 0},
        {" --ppl-ctx 16 --ppl-max-tokens 30", 16, 0, 30},  // corpus cap
    };
    double worst = 0;
    for (const Mode& m : modes) {
        const int rc = run_cmd(bin + model + " --ppl '" + txt + "'" + m.flags, &out, &eo);
        const PplLine p = parse_ppl(out);
        CHECK_MSG(rc == 0 && p.ok, "ppl" + m.flags + " rc " + std::to_string(rc) + ": " + out + eo);
        std::vector<int32_t> use = ids;
        if (m.max_tokens) use.resize(std::min<size_t>(use.size(), m.max_tokens));
        const PplRef ref = ppl_reference(eng, use, m.L, m.stride);
        const double mean = ref.scored ? ref.nll / static_cast<double>(ref.scored) : NAN;
        CHECK_MSG(p.tokens == use.size() && p.scored == ref.scored,
                  "ppl" + m.flags + ": tokens " + std::to_string(p.tokens) + " scored " + std::to_string(p.scored) +
                      " want " + std::to_string(use.size()) + " / " + std::to_string(ref.scored));
        const double e = std::fabs(p.nll - mean);
        worst = std::max(worst, e);
        CHECK_MSG(std::isfinite(p.nll) && e <= 1e-4, "ppl" + m.flags + ": nll " + e2s(p.nll) + " vs FP64 " + e2s(mean));
        CHECK_MSG(std::fabs(p.ppl - std::exp(mean)) <= 1e-4 * std::exp(mean) + 1e-4, "ppl" + m.flags + ": ppl");
        if (m.stride) CHECK(p.scored == use.size() - 1);  // every target exactly once
        CHECK(p.kv == "f32" && p.engram == "Q8_0");
        // The corpus text never appears in the output.
        CHECK_MSG(!s9_has(out, "zebra") && !s9_has(eo, "zebra") && !s9_has(out, "hello"), "ppl output leaked text");
    }
    std::printf("    --ppl: worst |nll - independent FP64 cross-entropy| = %.3g over %zu modes (%zu tokens)\n", worst,
                modes.size(), ids.size());
    // The single-window NLL also agrees with the FP64 full-model reference.
    {
        RefModel rm;
        rm.init(synth_model());
        double nll = 0;
        for (size_t p = 0; p + 1 < ids.size(); ++p) {
            const auto lg = rm.step(ids[p]);
            double mx = -INFINITY, s = 0;
            for (double v : lg) mx = std::max(mx, v);
            for (double v : lg) s += std::exp(v - mx);
            nll += mx + std::log(s) - lg[static_cast<size_t>(ids[p + 1])];
        }
        nll /= static_cast<double>(ids.size() - 1);
        run_cmd(bin + model + " --ppl '" + txt + "'", &out, &eo);
        const PplLine p = parse_ppl(out);
        CHECK_MSG(p.ok && std::fabs(p.nll - nll) <= 1e-3, "ppl vs FP64 model " + e2s(p.nll) + " / " + e2s(nll));
        std::printf("    --ppl: nll %.6f (FP64 model %.6f), ppl %.4f\n", p.nll, nll, p.ppl);
    }
    // --ple-gguf through --ppl: external table reported and used.
    {
        const int rc = run_cmd(bin + " --model '" + g_s9_iq4nl + "' --max-ctx 64 --ple-gguf '" + g_s9_ple_f32 +
                                   "' --ppl '" + txt + "' --ppl-ctx 16",
                               &out, &eo);
        const PplLine p = parse_ppl(out);
        CHECK_MSG(rc == 0 && p.ok && p.engram == "F32" && s9_has(eo, "engram=F32 (external)"), out + eo);
        const int rc2 = run_cmd(bin + " --model '" + g_s9_iq4nl + "' --max-ctx 64 --ppl '" + txt + "' --ppl-ctx 16",
                                &out, &eo);
        const PplLine q = parse_ppl(out);
        CHECK_MSG(rc2 == 0 && q.ok && q.engram == "IQ4_NL" && q.nll != p.nll && s9_has(eo, "engram=IQ4_NL, kv_cache f32)"),
                  out + eo);
    }

    // Fail closed.
    const std::string one = tmp_path("s9_one.txt"), empty = tmp_path("s9_empty.txt");
    write_file(one, std::vector<uint8_t>{'h'});
    write_file(empty, {});
    {
        std::vector<int32_t> t1;
        CHECK(tok.encode("h", &t1, &err, false) && t1.size() == 1);
    }
    auto fails = [&](const std::string& args, int want_rc, const char* needle) {
        const int rc = run_cmd(bin + args, &out, &eo);
        CHECK_MSG(rc == want_rc && s9_has(eo, needle) && !s9_has(out, "ppl: tokens"),
                  args + " -> rc " + std::to_string(rc) + ": " + eo);
    };
    fails(model + " --ppl '" + g_tmpdir + "/s9_nope.txt'", 1, "cannot read");
    fails(model + " --ppl '" + one + "'", 1, "at least 2");
    fails(model + " --ppl '" + empty + "'", 1, "at least 2");
    fails(model + " --ppl '" + txt + "' --prompt hi", 2, "exactly one");
    fails(model + " --ppl '" + txt + "' --serve", 2, "exactly one");
    fails(model + " --ppl '" + txt + "' --chat", 2, "exactly one");
    fails(model + " --ppl '" + txt + "' --raw", 2, "--raw");
    fails(model + " --prompt hi --ppl-ctx 16", 2, "apply to --ppl only");
    fails(model + " --ppl '" + txt + "' --ppl-ctx 16 --ppl-stride 9", 2, "--ppl-stride");
    fails(model + " --ppl '" + txt + "' --ppl-ctx 1", 2, "--ppl-ctx");
    fails(model + " --ppl '" + txt + "' --ppl-ctx 128", 2, "--ppl-ctx");
    fails(model + " --ppl", 2, "--ppl");
    fails(" --inspect '" + g_unmerged_path + "' --ppl '" + txt + "'", 2, "usage");
}

static void test_s9_ple_cli_health() {
    CHECK_MSG(!g_bin.empty(), "test_slice9 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    s9_ensure_files();
    const std::string bin = "'" + g_bin + "'";
    std::string out, eo;
    const std::string gen = " --max-ctx 64 --prompt hi --raw --temp 0 --max-tokens 2";
    int rc = run_cmd(bin + " --model '" + g_s9_iq4nl + "' --ple-gguf '" + g_s9_ple_q8 + "'" + gen, &out, &eo);
    CHECK_MSG(rc == 0 && s9_has(eo, "engram=Q8_0 (external), kv_cache f32)"), eo);
    rc = run_cmd(bin + " --model '" + g_s9_iq4nl + "'" + gen, &out, &eo);
    CHECK_MSG(rc == 0 && s9_has(eo, "engram=IQ4_NL, kv_cache f32)"), eo);
    rc = run_cmd(bin + " --model '" + g_s9_iq4nl + "' --ple-gguf '" + g_tmpdir + "/s9_missing.gguf'" + gen, &out, &eo);
    CHECK_MSG(rc == 1 && s9_has(eo, "--ple-gguf"), eo);
    rc = run_cmd(bin + " --model '" + g_s9_iq4nl + "'" + gen + " --ple-gguf", &out, &eo);
    CHECK_MSG(rc == 2 && s9_has(eo, "--ple-gguf"), eo);
    rc = run_cmd(bin + " --help", &out, &eo);
    CHECK(rc == 0 && s9_has(out, "--ple-gguf") && s9_has(out, "--ppl-stride"));
    // --inspect with an external table.
    rc = run_cmd(bin + " --inspect '" + g_s9_iq4nl + "' --ple-gguf '" + g_s9_ple_q8 + "'", &out, &eo);
    CHECK_MSG(rc == 0 && s9_has(out, "type=Q8_0") && s9_has(out, "(external --ple-gguf)") && s9_has(out, "inspect: OK"),
              out + eo);
    rc = run_cmd(bin + " --inspect '" + g_s9_iq4nl + "'", &out, &eo);
    CHECK_MSG(rc == 0 && s9_has(out, "type=IQ4_NL") && s9_has(out, "base=4 nextn=0"), out + eo);
    rc = run_cmd(bin + " --inspect '" + g_s9_iq4nl + "' --ple-gguf", &out, &eo);
    CHECK(rc == 2);
    rc = run_cmd(bin + " --inspect '" + g_s9_iq4nl + "' --ple-gguf '" + g_s9_ple_q8 + "x'", &out, &eo);
    CHECK(rc == 1 && s9_has(eo, "--ple-gguf"));

    // /health: engram_type + ple_external.
    struct H {
        std::string model, ple;
        bool lazy;
        std::string want_type;
        bool want_ext;
    };
    const std::vector<H> hs = {{g_s9_iq4nl, g_s9_ple_q8, false, "Q8_0", true},
                               {g_s9_iq4nl, "", false, "IQ4_NL", false},
                               {g_s9_iq4nl, g_s9_ple_f32, true, "none", false}};
    for (const H& h : hs) {
        std::mutex mu;
        std::string log;
        ServerOptions so;
        so.model_path = h.model;
        so.port = 0;
        so.engine.max_ctx = 64;
        so.engine.ple_gguf_path = h.ple;
        so.lazy_load = h.lazy;
        so.log = [&](const std::string& l) {
            std::lock_guard<std::mutex> lk(mu);
            log += l + "\n";
        };
        Server srv(so);
        std::string err;
        CHECK_MSG(srv.start(&err), err);
        const std::string body = s9_http_get(srv.bound_port(), "/health");
        json::Value v;
        CHECK_MSG(json::parse(body, &v, nullptr), body);
        const json::Value* et = v.find("engram_type");
        const json::Value* pe = v.find("ple_external");
        CHECK_MSG(et && et->is_string() && et->as_string() == h.want_type, body);
        CHECK_MSG(pe && pe->is_bool() && pe->as_bool() == h.want_ext, body);
        srv.stop();
        std::lock_guard<std::mutex> lk(mu);
        if (!h.lazy) {
            const std::string want = "engram=" + h.want_type + (h.want_ext ? " (external)" : "") + ", kv_cache f32)";
            CHECK_MSG(s9_has(log, want), log);
        }
    }
}

// ===========================================================================
// Microbenchmarks (GPU timestamps; printed, not asserted)
// ===========================================================================
namespace {

// The Slice 5 scalar-byte unit_w<FMT_Q6_K> (the baseline the vectorized
// loads replace), for the benchmark library only.
const char* kOldQ6kUnit = R"MSL(template <>
inline void unit_w<FMT_Q6_K>(device const uchar* row, uint u, thread float* w) {
    const uint j = u & 15u, hf = j >> 3, qp = (j >> 2) & 1u, r = j & 3u;
    device const uchar* b = row + ulong(u >> 4) * 210;
    device const uchar* ql = b + hf * 64 + qp * 32 + r * 8;
    device const uchar* qh = b + 128 + hf * 32 + r * 8;
    device const uchar* sc = b + 192 + hf * 8 + (r >> 1);
    const float d = half_at(b + 208);
    const float da = d * float(as_type<char>(sc[2 * qp]));
    const float db = d * float(as_type<char>(sc[2 * qp + 4]));
    const uint sa = 2 * qp, sb = 2 * qp + 4;
    for (uint k = 0; k < 8; ++k) {
        const uint v = ql[k], hb = qh[k];
        const int qa = int((v & 0xFu) | (((hb >> sa) & 3u) << 4)) - 32;
        const int qb = int((v >> 4) | (((hb >> sb) & 3u) << 4)) - 32;
        w[k] = da * float(qa);
        w[8 + k] = db * float(qb);
    }
}
)MSL";

struct S9Bench {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> cur = nil, old = nil;

    id<MTLLibrary> compile(const std::string& s) {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError* e = nil;
        NSString* ns = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib = [dev newLibraryWithSource:ns options:o error:&e];
        if (!lib) std::fprintf(stderr, "bench compile: %s\n", e ? [[e localizedDescription] UTF8String] : "?");
        return lib;
    }
    bool init() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        q = [dev newCommandQueue];
        std::string src = metal_shader_source();
        cur = compile(src);
        const size_t a = src.find("template <>\ninline void unit_w<FMT_Q6_K>");
        const size_t b = a == std::string::npos ? a : src.find("\n}\n", a);
        if (a == std::string::npos || b == std::string::npos) return false;
        src.replace(a, b + 3 - a, kOldQ6kUnit);
        old = compile(src);
        return cur && old;
    }
    // Best-of-3 GPU microseconds per dispatch over `reps` dispatches.
    double us(id<MTLLibrary> lib, const std::string& kernel, id<MTLBuffer> W, id<MTLBuffer> x, id<MTLBuffer> y,
              const MetalMulMatParams& p, MTLSize grid, MTLSize tg, int reps) {
        NSError* e = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kernel.c_str()]];
        if (!fn) return -1;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!pso) return -1;
        double best = 1e30;
        for (int trial = 0; trial < 3; ++trial) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            for (int i = 0; i < reps; ++i) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:W offset:0 atIndex:0];
                [enc setBuffer:x offset:0 atIndex:1];
                [enc setBuffer:y offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps);
        }
        return best;
    }
};

MetalMulMatParams s9_params(GGMLType t, uint32_t in, uint32_t out, uint32_t T) {
    uint64_t rb = 0;
    ggml_row_bytes(t, in, &rb);
    MetalMulMatParams p{};
    p.row_bytes = rb;
    p.expert_bytes = rb * out;
    p.in_dim = in;
    p.out_dim = out;
    p.n_tok = T;
    p.n_chunks = (in + 15) / 16;
    p.n_expert = 1;
    p.k = 1;
    p.split = metal_mat_split(in);
    return p;
}

}  // namespace

static void test_s9_bench() {
    S9Bench b;
    CHECK_MSG(b.init(), "benchmark libraries failed to compile");
    if (!b.cur || !b.old) return;
    // rnd: x as uniform(-1, 1) floats; otherwise random weight bytes (the
    // same bytes for the before / after kernels).
    auto buf = [&](uint64_t bytes, bool rnd) {
        id<MTLBuffer> m = [b.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!m) return m;
        Rng r(4242);
        if (rnd) {
            auto* f = static_cast<float*>([m contents]);
            for (uint64_t i = 0; i < bytes / 4; ++i) f[i] = r.uniform(-1, 1);
        } else {
            auto* u = static_cast<uint8_t*>([m contents]);
            for (uint64_t i = 0; i + 8 <= bytes; i += 8) {
                const uint64_t v = r.next();
                std::memcpy(u + i, &v, 8);
            }
        }
        return m;
    };
    auto cd = [](uint32_t a, uint32_t c) { return static_cast<NSUInteger>((a + c - 1) / c); };
    struct Row {
        std::string what;
        double before, after;
        uint64_t bytes;
    };
    std::vector<Row> rows;
    auto mv_old = [&](GGMLType t, uint32_t out, id<MTLLibrary> lib, const MetalMulMatParams& p, id<MTLBuffer> W,
                      id<MTLBuffer> x, id<MTLBuffer> y, int reps) {
        return b.us(lib, std::string("mul_mv_") + metal_type_suffix(t), W, x, y, p,
                    MTLSizeMake(cd(out, 16 / p.split), 1, 1), MTLSizeMake(128, 1, 1), reps);
    };
    // Narrow-K 256 -> 8192 BF16 (T = 1).
    {
        const auto p = s9_params(GGMLType::BF16, 256, 8192, 1);
        id<MTLBuffer> W = buf(p.row_bytes * 8192, false), x = buf(256 * 4, true), y = buf(8192 * 4, false);
        const double before = mv_old(GGMLType::BF16, 8192, b.cur, p, W, x, y, 400);
        const double after = b.us(b.cur, "mul_mv_k256_bf16", W, x, y, p, MTLSizeMake(cd(8192, 16), 1, 1),
                                  MTLSizeMake(128, 1, 1), 400);
        rows.push_back({"narrow-K BF16 256->8192 (T=1)", before, after, p.row_bytes * 8192});
    }
    // Split-8 8192 -> 260 BF16 / Q4_K (T = 1).
    for (GGMLType t : {GGMLType::BF16, GGMLType::Q4_K}) {
        const auto p = s9_params(t, 8192, 260, 1);
        id<MTLBuffer> W = buf(p.row_bytes * 260, false), x = buf(8192 * 4, true), y = buf(260 * 4, false);
        const double before = mv_old(t, 260, b.cur, p, W, x, y, 400);
        const double after = b.us(b.cur, std::string("mul_mv_s8_") + metal_type_suffix(t), W, x, y, p,
                                  MTLSizeMake(cd(260, 2), 1, 1), MTLSizeMake(256, 1, 1), 400);
        rows.push_back({std::string("split-8 ") + ggml_type_name(t) + " 8192->260 (T=1)", before, after,
                        p.row_bytes * 260});
    }
    // Vectorized Q6_K 2048 -> 248320 (output head, T = 1).
    {
        const auto p = s9_params(GGMLType::Q6_K, 2048, 248320, 1);
        id<MTLBuffer> W = buf(p.row_bytes * 248320, false), x = buf(2048 * 4, true), y = buf(248320 * 4, false);
        const double before = mv_old(GGMLType::Q6_K, 248320, b.old, p, W, x, y, 20);
        const double after = mv_old(GGMLType::Q6_K, 248320, b.cur, p, W, x, y, 20);
        rows.push_back({"Q6_K vectorized 2048->248320 (T=1)", before, after, p.row_bytes * 248320});
    }
    // simdgroup_float8x8 GEMM vs the Slice 5 scalar mul_mm, Q4_K 2048 -> 8192.
    for (uint32_t T : {64u, 256u}) {
        const auto p = s9_params(GGMLType::Q4_K, 2048, 8192, T);
        id<MTLBuffer> W = buf(p.row_bytes * 8192, false), x = buf(2048ull * T * 4, true), y = buf(8192ull * T * 4, false);
        const double before = b.us(b.cur, "mul_mm_q4_k", W, x, y, p, MTLSizeMake(cd(8192, 8 / p.split), cd(T, 8), 1),
                                   MTLSizeMake(128, 1, 1), 10);
        const double after = b.us(b.cur, "mul_mm_sg_q4_k", W, x, y, p, MTLSizeMake(cd(8192, 32), cd(T, 32), 1),
                                  MTLSizeMake(128, 1, 1), 10);
        rows.push_back({"mm_sg Q4_K 2048->8192 (T=" + std::to_string(T) + ")", before, after, p.row_bytes * 8192});
    }
    for (const Row& r : rows) {
        CHECK_MSG(r.before > 0 && r.after > 0, r.what + ": benchmark launch failed");
        std::printf("    bench %-38s before %9.2f us  after %9.2f us  speedup %5.2fx  (weights %.1f GB/s after)\n",
                    r.what.c_str(), r.before, r.after, r.before / r.after,
                    static_cast<double>(r.bytes) / (r.after * 1e-6) / 1e9);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice9\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice9_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();
        if (!MetalContext::device_available()) {
            std::printf("test_slice9: no Metal device (GPU checks skipped)\n");
            ::rmdir(g_tmpdir.c_str());
            return 0;
        }
        MetalContext ctx;
        std::string err;
        if (!ctx.init(&err)) {
            std::fprintf(stderr, "test_slice9: Metal init failed: %s\n", err.c_str());
            return 1;
        }
        g_ctx = &ctx;
        std::printf("  device: %s\n", ctx.device_name().c_str());
        run_test("1 inventory: pinned lists + 25 opt kernels + policy", test_s9_inventory);
        run_test("2 narrow-K k256 GEMV / GEMM twin vs FP64 + bits", test_s9_k256);
        run_test("2 split-8 wide-K GEMV, 11 types vs FP64", test_s9_s8);
        run_test("2 Q6_K vectorized unit loads vs FP64 + bits", test_s9_q6k);
        run_test("2 simdgroup_float8x8 GEMM, 8 types vs FP64", test_s9_sg);
        run_test("2 NaN propagation / isolation, every new kernel", test_s9_nan);
        run_test("2 merged == separate bits (k256, s8, mm_sg)", test_s9_merged);
        run_test("2 chunked 4+9+32 == single 45 launch bits", test_s9_chunked);
        run_test("3 --ple-gguf: external Q8_0 / F32 Engram tables", test_s9_ple_gguf);
        run_test("4 MTP: nextn_predict_layers 5-block == 4-layer bits", test_s9_mtp);
        run_test("5 overlapped Engram prefetch: bits + fail-closed", test_s9_prefetch);
        run_test("6 --ppl CLI vs FP64 cross-entropy + fail-closed", test_s9_ppl_cli);
        run_test("6 --ple-gguf CLI / --inspect / /health", test_s9_ple_cli_health);
        run_test("bench: new kernels vs the kernels they replace", test_s9_bench);
        g_ctx = nullptr;
        for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
        ::rmdir(g_tmpdir.c_str());
        if (g_failures) {
            std::printf("test_slice9: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice9: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
