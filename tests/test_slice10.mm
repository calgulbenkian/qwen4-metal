// Slice 10 suite (specs/SLICE-10-SPECULATIVE.md §4):
//  1. kernel inventory + zero-overhead default: the five pinned lists keep
//     their contents / counts, metal_spec_kernel_names() holds the 4 new
//     kernels (all compiled), each new kernel against a CPU reference
//     (snapshots bit-exact vs the plain kernel), EngineOptions{} allocates
//     no VerifyStepCache / MTP bytes;
//  2. zero-replay hybrid verify rollback: forward_verify + commit_verify(a)
//     for every a in 0..4 from every n_past % 4 in 0..3, F32 / F16 / NVFP4
//     KV caches, vs a clean reference engine (logits after 3 more tokens and
//     save_snapshot()), plus the verify_pending fail-closed guards;
//  3. NgramDrafter: longest match, recency, periodic drafts, reset, short
//     sequences, bounded window, < 10 us lookups at 16K tokens;
//  4. spec_verify_step: greedy == Sampler::sample (full / partial / full
//     reject), 50,000-trial Monte Carlo TV distance for delta (N-gram) and
//     skewed probabilistic (MTP) drafts, fail-closed inputs;
//  5. end-to-end greedy 0-diff parity with --spec-ngram (in process + CLI);
//  6. MTP: synthetic 5-layer GGUF (4 base + blk.4 with all 30 MTP tensors),
//     mtp_draft_step vs an independent FP64 MTP reference, MTP rollback,
//     greedy parity with --spec-mtp 2 and hybrid, unload, fail-closed;
//  7. CLI validation, /health speculative fields, --ppl out-of-vocabulary
//     target guard.
//
// The synthetic GGUF writer, the FP64 full-model reference and the CLI
// helpers are reused verbatim from tests/test_slice3.mm (included below with
// its main() renamed). Self-contained: no network, no real weights.
// Usage: test_slice10 <path-to-qwen4-metal-binary>
#define main test_slice3_main
#include "test_slice3.mm"
#undef main

#import <Metal/Metal.h>

#include <netinet/in.h>
#include <sys/socket.h>

#include <chrono>
#include <map>
#include <mutex>
#include <set>

#include "json.hpp"
#include "server.hpp"
#include "speculative.hpp"

namespace {

bool s10_same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool s10_has(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

double s10_max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

std::string e2s(double v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.3e", v);
    return b;
}

// Worst-case numbers reported at the end of the run.
struct S10Report {
    double tv_max = 0;
    std::vector<std::pair<std::string, double>> tv;
    double mtp_err = 0;
    double rollback_bits_max = 0;  // a >= 1 (bit-identical expected: 0)
    double rollback_a0_max = 0;    // a == 0 (T == 1 reference path)
    uint32_t rollback_cases = 0;
    uint64_t kv_byte_diffs_a0 = 0;
    std::string ngram_stats, mtp_stats, hybrid_stats;
    double ngram_us = 0;
} g_rep;

std::string s10_http(uint16_t port, const std::string& method, const std::string& path, const std::string& body = "") {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    timeval tv{};
    tv.tv_sec = 60;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::string raw;
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        if (!body.empty()) {
            req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += "\r\n" + body;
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

// Concatenated `token` event texts of an /api/chat SSE body.
std::string s10_sse_text(const std::string& body, std::string* finish = nullptr) {
    std::string text;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t end = body.find("\n\n", pos);
        if (end == std::string::npos) end = body.size();
        const std::string block = body.substr(pos, end - pos);
        pos = end + 2;
        const size_t ev = block.find("event: ");
        const size_t da = block.find("data: ");
        if (ev == std::string::npos || da == std::string::npos) continue;
        const std::string name = block.substr(ev + 7, block.find('\n', ev) - ev - 7);
        json::Value v;
        if (!json::parse(block.substr(da + 6), &v, nullptr)) continue;
        if (name == "token") {
            if (const json::Value* t = v.find("text"); t && t->is_string()) text += t->as_string();
        } else if (name == "done" && finish) {
            if (const json::Value* f = v.find("finish"); f && f->is_string()) *finish = f->as_string();
        }
    }
    return text;
}

double s10_num(const json::Value& v, const char* k) {
    const json::Value* x = v.find(k);
    return x && x->is_number() ? x->as_number() : -1.0;
}

}  // namespace

// ===========================================================================
// 1. Kernel inventory, kernel parity, zero-overhead default
// ===========================================================================
static void test_s10_inventory() {
    // The five pinned lists keep their Slice 2 / 3 / 5 / 8 / 9 counts.
    CHECK(metal_kernel_names().size() == 47);
    CHECK(metal_forward_kernel_names().size() == 24);
    CHECK(metal_perf_kernel_names().size() == 22);
    CHECK(metal_kv_kernel_names().size() == 5);
    CHECK(metal_opt_kernel_names().size() == 25);
    CHECK(metal_kv_kernel_names() == std::vector<std::string>({"kernel_kv_pack_f16", "kernel_kv_pack_nvfp4",
                                                               "kernel_index_score_f16", "kernel_qsa_attn_f16",
                                                               "kernel_qsa_attn_nvfp4"}));
    const auto& spec = metal_spec_kernel_names();
    CHECK(spec == std::vector<std::string>({"kernel_gdn_recurrence_snap", "kernel_ssm_conv_state_snap",
                                            "kernel_ple_conv_state_snap", "kernel_mtp_eh_concat"}));
    for (const auto& k : spec) CHECK_MSG(g_ctx->has_kernel(k), k);
    // No name is shared with an earlier list.
    std::set<std::string> all;
    size_t n = 0;
    for (const auto* l : {&metal_kernel_names(), &metal_forward_kernel_names(), &metal_perf_kernel_names(),
                          &metal_kv_kernel_names(), &metal_opt_kernel_names(), &metal_spec_kernel_names()}) {
        for (const auto& k : *l) {
            all.insert(k);
            ++n;
        }
    }
    CHECK(all.size() == n && n == 47 + 24 + 22 + 5 + 25 + 4);
    // Safe math source: the snapshot recurrence lives in the same pragma scope.
    CHECK(s10_has(metal_shader_source(), "#pragma METAL fp math_mode(safe)"));
    CHECK(s10_has(metal_shader_source(), "kernel void kernel_gdn_recurrence_snap"));
}

// kernel_gdn_recurrence_snap vs kernel_gdn_recurrence (bits) and FP64.
static void test_s10_gdn_snap_kernel() {
    const uint32_t H = 4, Hk = 2, dk = 64, dv = 32, T = 6, KD = Hk * dk, VD = H * dv, C = 2 * KD + VD;
    Rng r(1010);
    std::vector<float> qkv = rand_f32(r, static_cast<size_t>(C) * T, -0.4f, 0.4f);
    std::vector<float> beta = rand_f32(r, static_cast<size_t>(H) * T, 0.05f, 0.95f);
    std::vector<float> g = rand_f32(r, static_cast<size_t>(H) * T, -0.8f, -0.01f);
    std::vector<float> s0 = rand_f32(r, static_cast<size_t>(H) * dv * dk, -0.3f, 0.3f);
    const size_t SE = static_cast<size_t>(H) * dv * dk;
    MetalGdnParams rp{};
    rp.n_v_heads = H;
    rp.n_k_heads = Hk;
    rp.dk = dk;
    rp.dv = dv;
    rp.qkv_stride = C;
    rp.q_off = 0;
    rp.k_off = KD;
    rp.v_off = 2 * KD;
    rp.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dk)));
    const MetalGrid grid{(H * dv + kMetalGdnRowsPerTG - 1) / kMetalGdnRowsPerTG, 1, 1};
    const MetalGrid tg{kMetalGdnRowsPerTG * kMetalSimdWidth, 1, 1};
    MetalBuffer bq = up_f32(qkv), bb = up_f32(beta), bg = up_f32(g);
    std::string err;
    // Plain kernel, T tokens.
    MetalBuffer st_a = up_f32(s0), out_a = zeros(static_cast<size_t>(VD) * T);
    rp.n_tok = T;
    CHECK_MSG(g_ctx->run_batch([&] { return g_ctx->encode("kernel_gdn_recurrence", {bq, bb, bg, st_a, out_a}, &rp,
                                                          sizeof(rp), grid, tg, &err); },
                               &err),
              err);
    // Snapshot kernel (params bound as buffer 5, snap_ssm as buffer 6).
    MetalBuffer st_b = up_f32(s0), out_b = zeros(static_cast<size_t>(VD) * T), snap = zeros(SE * (T - 1));
    MetalBuffer pb = up_bytes(&rp, sizeof(rp));
    CHECK_MSG(g_ctx->run_batch([&] { return g_ctx->encode("kernel_gdn_recurrence_snap", {bq, bb, bg, st_b, out_b, pb, snap},
                                                          nullptr, 0, grid, tg, &err); },
                               &err),
              err);
    CHECK_MSG(s10_same_bits(rd_f32(out_a, VD * T), rd_f32(out_b, VD * T)), "snap kernel outputs != plain kernel bits");
    CHECK_MSG(s10_same_bits(rd_f32(st_a, SE), rd_f32(st_b, SE)), "snap kernel final state != plain kernel bits");
    const std::vector<float> sn = rd_f32(snap, SE * (T - 1));
    // Every snapshot step == the plain kernel run for t + 1 tokens (bits).
    for (uint32_t t = 0; t + 1 < T; ++t) {
        MetalBuffer st = up_f32(s0), o = zeros(static_cast<size_t>(VD) * (t + 1));
        MetalGdnParams p1 = rp;
        p1.n_tok = t + 1;
        CHECK_MSG(g_ctx->run_batch([&] { return g_ctx->encode("kernel_gdn_recurrence", {bq, bb, bg, st, o}, &p1,
                                                              sizeof(p1), grid, tg, &err); },
                                   &err),
                  err);
        const std::vector<float> want = rd_f32(st, SE);
        CHECK_MSG(std::memcmp(want.data(), sn.data() + t * SE, SE * sizeof(float)) == 0,
                  "snapshot step " + std::to_string(t) + " != state after t + 1 tokens");
    }
    // FP64 reference of the delta rule (M[h][j][i]).
    std::vector<double> M(s0.begin(), s0.end());
    double worst = 0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t hk = h % Hk;
            const double decay = std::exp(static_cast<double>(g[t * H + h])), b = beta[t * H + h];
            for (uint32_t j = 0; j < dv; ++j) {
                double* m = &M[(static_cast<size_t>(h) * dv + j) * dk];
                double dot = 0;
                for (uint32_t i = 0; i < dk; ++i) {
                    m[i] *= decay;
                    dot += m[i] * qkv[static_cast<size_t>(t) * C + KD + hk * dk + i];
                }
                const double delta = (qkv[static_cast<size_t>(t) * C + 2 * KD + h * dv + j] - dot) * b;
                for (uint32_t i = 0; i < dk; ++i) m[i] += delta * qkv[static_cast<size_t>(t) * C + KD + hk * dk + i];
            }
        }
        if (t + 1 < T) {
            for (size_t e = 0; e < SE; ++e) worst = std::max(worst, std::fabs(M[e] - sn[t * SE + e]));
        }
    }
    CHECK_MSG(worst <= 1e-4, "gdn snapshot vs FP64 " + e2s(worst));
    std::printf("    kernel_gdn_recurrence_snap: snapshots == plain-kernel bits, FP64 max_abs_err %.3e\n", worst);
}

// kernel_ssm_conv_state_snap / kernel_ple_conv_state_snap / kernel_mtp_eh_concat vs CPU (exact copies).
static void test_s10_copy_kernels() {
    Rng r(1011);
    std::string err;
    // GDN conv histories: strided src, hist 3.
    {
        const uint32_t C = 40, T = 5, hist = 3, stride = 52, off = 7;
        const std::vector<float> src = rand_f32(r, static_cast<size_t>(stride) * T, -1, 1);
        const std::vector<float> st = rand_f32(r, static_cast<size_t>(hist) * C, -1, 1);
        MetalBuffer bs = up_f32(src), bst = up_f32(st), sn = zeros(static_cast<size_t>(hist) * C * (T - 1));
        MetalConvParams cp{};
        cp.channels = C;
        cp.n_tok = T;
        cp.taps = hist + 1;
        cp.hist = hist;
        cp.src_stride = stride;
        cp.src_off = off;
        CHECK_MSG(g_ctx->run_batch([&] { return g_ctx->encode("kernel_ssm_conv_state_snap", {bs, bst, sn}, &cp, sizeof(cp),
                                                              MetalGrid{1, 1, 1}, MetalGrid{256, 1, 1}, &err); },
                                   &err),
                  err);
        const auto got = rd_f32(sn, static_cast<size_t>(hist) * C * (T - 1));
        bool ok = true;
        for (uint32_t t = 0; t + 1 < T; ++t) {
            const uint32_t nfr = t + 1;
            for (uint32_t lag = 1; lag <= hist; ++lag) {
                for (uint32_t ch = 0; ch < C; ++ch) {
                    const float want = lag <= nfr ? src[(nfr - lag) * stride + off + ch] : st[(lag - nfr - 1) * C + ch];
                    ok = ok && got[(static_cast<size_t>(t) * hist + lag - 1) * C + ch] == want;
                }
            }
        }
        CHECK_MSG(ok, "kernel_ssm_conv_state_snap != CPU");
        // The state itself is untouched.
        CHECK(s10_same_bits(rd_f32(bst, static_cast<size_t>(hist) * C), st));
    }
    // PLE conv histories: hist 9 (dilated), n_tok 4.
    {
        const uint32_t n = 16, S = 4, C = n * S, T = 4, hist = 9;
        const std::vector<float> normed = rand_f32(r, static_cast<size_t>(C) * T, -1, 1);
        const std::vector<float> st = rand_f32(r, static_cast<size_t>(hist) * C, -1, 1);
        MetalBuffer bn = up_f32(normed), bst = up_f32(st), sn = zeros(static_cast<size_t>(hist) * C * (T - 1));
        MetalPleParams p{};
        p.n_embd = n;
        p.n_streams = S;
        p.n_tok = T;
        p.conv_kernel = 4;
        p.dilation = 3;
        p.hist = hist;
        CHECK_MSG(g_ctx->run_batch([&] { return g_ctx->encode("kernel_ple_conv_state_snap", {bn, bst, sn}, &p, sizeof(p),
                                                              MetalGrid{1, 1, 1}, MetalGrid{256, 1, 1}, &err); },
                                   &err),
                  err);
        const auto got = rd_f32(sn, static_cast<size_t>(hist) * C * (T - 1));
        bool ok = true;
        for (uint32_t t = 0; t + 1 < T; ++t) {
            const uint32_t nfr = t + 1;
            for (uint32_t lag = 1; lag <= hist; ++lag) {
                for (uint32_t ch = 0; ch < C; ++ch) {
                    const float want = lag <= nfr ? normed[(nfr - lag) * C + ch] : st[(lag - nfr - 1) * C + ch];
                    ok = ok && got[(static_cast<size_t>(t) * hist + lag - 1) * C + ch] == want;
                }
            }
        }
        CHECK_MSG(ok, "kernel_ple_conv_state_snap != CPU");
    }
    // MTP [enorm(e) | hnorm(h)] concat.
    {
        const uint32_t n = 24, hc = 4, T = 3;
        const std::vector<float> e = rand_f32(r, static_cast<size_t>(n) * T, -1, 1);
        const std::vector<float> h = rand_f32(r, static_cast<size_t>(n) * hc * T, -1, 1);
        MetalBuffer be = up_f32(e), bh = up_f32(h), bo = zeros(static_cast<size_t>(2) * n * hc * T);
        CHECK_MSG(g_ctx->run_batch([&] { return mtl::mtp_eh_concat(*g_ctx, be, bh, n, hc, T, bo, &err); }, &err), err);
        const auto got = rd_f32(bo, static_cast<size_t>(2) * n * hc * T);
        bool ok = true;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < hc; ++s) {
                for (uint32_t d = 0; d < 2 * n; ++d) {
                    const float want = d < n ? e[t * n + d] : h[(t * hc + s) * n + d - n];
                    ok = ok && got[(static_cast<size_t>(t) * hc + s) * 2 * n + d] == want;
                }
            }
        }
        CHECK_MSG(ok, "kernel_mtp_eh_concat != CPU");
        // Fail closed on short buffers.
        MetalBuffer small = zeros(4);
        CHECK(!g_ctx->run_batch([&] { return mtl::mtp_eh_concat(*g_ctx, be, bh, n, hc, T, small, &err); }, &err));
    }
}

static void test_s10_zero_overhead() {
    ensure_synth_files();
    const EngineOptions def{};
    CHECK(def.spec_max_draft == 0 && !def.enable_mtp);
    std::string err;
    Qwen4Engine a, b, c;
    CHECK_MSG(load_engine(a, g_unmerged_path, &err), err);
    EngineOptions o;
    o.max_ctx = 64;
    o.spec_max_draft = 0;
    o.enable_mtp = false;
    CHECK_MSG(b.load(g_unmerged_path, o, &err), err);
    CHECK(a.allocated_bytes() == b.allocated_bytes());
    CHECK(a.spec_cache_bytes() == 0 && a.mtp_bytes() == 0 && !a.has_mtp() && !a.layout().mtp);
    o.spec_max_draft = 4;
    CHECK_MSG(c.load(g_unmerged_path, o, &err), err);
    // Exactly the VerifyStepCache + verify logits buffer on top.
    using namespace synth;
    const uint64_t K = 4, C = 2 * kNk * kDk + kNv * kDv, ssm = uint64_t(kNv) * kDv * kDk * 4;
    const uint64_t want = 3 * K * (ssm + (kConvK - 1) * C * 4) +  // 3 GDN layers
                          K * 9 * kHD * 4 +                       // PLE hist (4 - 1) * 3, channels n * hc
                          (kRatio - 1 + K + 1) * kIdxD * 4 +      // QSA idx_chunk
                          (K + 1) * uint64_t(c.n_vocab()) * 4;    // verify logits
    CHECK_MSG(c.spec_cache_bytes() >= want && c.allocated_bytes() - a.allocated_bytes() == c.spec_cache_bytes(),
              std::to_string(c.spec_cache_bytes()) + " vs " + std::to_string(want));
    CHECK(c.layout().weight_bytes == a.layout().weight_bytes && c.state_fingerprint() == a.state_fingerprint());
    std::printf("    default %llu GPU bytes (VerifyStepCache 0, MTP 0); spec_max_draft 4 adds %llu bytes\n",
                static_cast<unsigned long long>(a.allocated_bytes()),
                static_cast<unsigned long long>(c.spec_cache_bytes()));
    // spec_max_draft is bounded.
    Qwen4Engine d;
    o.spec_max_draft = 17;
    CHECK(!d.load(g_unmerged_path, o, &err) && s10_has(err, "spec_max_draft"));
    CHECK(d.allocated_bytes() == 0);
    // Identical logits with and without the cache (the plain path is untouched).
    std::vector<float> la, lc;
    CHECK_MSG(a.forward(g_prompt, &la, &err, true) && c.forward(g_prompt, &lc, &err, true), err);
    CHECK(s10_same_bits(la, lc));
}

// ===========================================================================
// 2. Zero-replay hybrid verify rollback
// ===========================================================================
static void test_s10_rollback() {
    ensure_synth_files();
    const char* names[] = {"f32", "f16", "nvfp4"};
    const KvCacheType kvs[] = {KvCacheType::F32, KvCacheType::F16, KvCacheType::NVFP4};
    for (int ki = 0; ki < 3; ++ki) {
        std::string err;
        EngineOptions o;
        o.max_ctx = 64;
        o.kv_cache = kvs[ki];
        Qwen4Engine ref;
        CHECK_MSG(ref.load(g_unmerged_path, o, &err), err);
        o.spec_max_draft = 4;
        Qwen4Engine eng;
        CHECK_MSG(eng.load(g_unmerged_path, o, &err), err);
        double bits_max = 0, a0_max = 0;
        for (uint32_t align = 0; align < 4; ++align) {
            const std::vector<int32_t> P = synth_prompt(8 + align, 300 + align);
            const std::vector<int32_t> V = synth_prompt(5, 400 + align + 10 * ki);
            const std::vector<int32_t> tail = synth_prompt(3, 500 + align);
            // forward_verify rows == the reference's batched T = 5 forward.
            {
                std::vector<float> all, rall;
                CHECK_MSG(eng.reset_state(&err) && eng.forward(P, &rall, &err), err);
                CHECK_MSG(eng.forward_verify(V, &all, &err), err);
                CHECK(eng.verify_pending() && all.size() == 5ull * eng.n_vocab());
                CHECK_MSG(ref.reset_state(&err) && ref.forward(P, &rall, &err) && ref.forward(V, &rall, &err, true), err);
                CHECK_MSG(s10_same_bits(all, rall), "forward_verify logits != batched forward bits");
                CHECK_MSG(eng.commit_verify(4, &err), err);
            }
            for (uint32_t a = 0; a <= 4; ++a) {
                std::vector<float> l1, l2;
                CHECK_MSG(eng.reset_state(&err) && eng.forward(P, &l1, &err), err);
                CHECK(eng.n_past() % 4 == align);
                std::vector<float> all;
                CHECK_MSG(eng.forward_verify(V, &all, &err), err);
                CHECK_MSG(eng.commit_verify(a, &err), err);
                CHECK(!eng.verify_pending() && eng.n_past() == P.size() + a + 1);
                CHECK_MSG(ref.reset_state(&err) && ref.forward(P, &l2, &err), err);
                CHECK_MSG(ref.forward(std::span<const int32_t>(V.data(), a + 1), &l2, &err), err);
                // Snapshot right after the commit.
                EngineSnapshot s1, s2;
                CHECK_MSG(eng.save_snapshot(&s1, &err) && ref.save_snapshot(&s2, &err), err);
                CHECK(s1.n_past == s2.n_past && s1.history == s2.history && s1.fingerprint == s2.fingerprint);
                CHECK(s1.data.size() == s2.data.size() && s1.kv_bytes.size() == s2.kv_bytes.size());
                const double sd = s10_max_diff(s1.data, s2.data);
                uint64_t kvd = 0;
                for (size_t i = 0; i < std::min(s1.kv_bytes.size(), s2.kv_bytes.size()); ++i) {
                    kvd += s1.kv_bytes[i] != s2.kv_bytes[i];
                }
                // 3 more tokens.
                double ld = 0;
                for (int32_t t : tail) {
                    CHECK_MSG(eng.forward({&t, 1}, &l1, &err) && ref.forward({&t, 1}, &l2, &err), err);
                    ld = std::max(ld, s10_max_diff(l1, l2));
                    if (a >= 1) CHECK_MSG(s10_same_bits(l1, l2), std::string(names[ki]) + " a=" + std::to_string(a));
                }
                EngineSnapshot s3, s4;
                CHECK_MSG(eng.save_snapshot(&s3, &err) && ref.save_snapshot(&s4, &err), err);
                const double sd2 = s10_max_diff(s3.data, s4.data);
                const std::string tag = std::string(names[ki]) + " align=" + std::to_string(align) +
                                        " a=" + std::to_string(a);
                CHECK_MSG(ld <= 1e-5 && sd <= 1e-5 && sd2 <= 1e-5, tag + ": logits " + e2s(ld) + " state " + e2s(sd) +
                                                                     " / " + e2s(sd2));
                if (a >= 1) {
                    CHECK_MSG(s1.data == s2.data && s1.kv_bytes == s2.kv_bytes && s3.data == s4.data &&
                                  s3.kv_bytes == s4.kv_bytes,
                              tag + ": snapshot not bit-identical");
                    bits_max = std::max({bits_max, ld, sd, sd2});
                } else {
                    a0_max = std::max({a0_max, ld, sd, sd2});
                    g_rep.kv_byte_diffs_a0 += kvd;
                    if (kvs[ki] == KvCacheType::F32) CHECK_MSG(s1.kv_bytes.empty(), tag);
                }
                ++g_rep.rollback_cases;
            }
        }
        // Shorter verify (T = 3) and the snapshot restore round trip.
        {
            const std::vector<int32_t> P = synth_prompt(9, 610), V = synth_prompt(3, 611);
            std::vector<float> l1, l2, all;
            CHECK_MSG(eng.reset_state(&err) && eng.forward(P, &l1, &err) && eng.forward_verify(V, &all, &err) &&
                          eng.commit_verify(1, &err),
                      err);
            CHECK_MSG(ref.reset_state(&err) && ref.forward(P, &l2, &err) &&
                          ref.forward(std::span<const int32_t>(V.data(), 2), &l2, &err),
                      err);
            EngineSnapshot s1, s2;
            CHECK_MSG(eng.save_snapshot(&s1, &err) && ref.save_snapshot(&s2, &err), err);
            CHECK(s1.data == s2.data && s1.kv_bytes == s2.kv_bytes && s1.n_past == 11);
            // Rows past n_past were zeroed: restoring a shorter snapshot and
            // a longer verify leave no stale cells (snapshot round trip).
            CHECK_MSG(eng.restore_snapshot(s2, &err), err);
            EngineSnapshot s5;
            CHECK_MSG(eng.save_snapshot(&s5, &err), err);
            CHECK(s5.data == s2.data && s5.kv_bytes == s2.kv_bytes);
        }
        g_rep.rollback_bits_max = std::max(g_rep.rollback_bits_max, bits_max);
        g_rep.rollback_a0_max = std::max(g_rep.rollback_a0_max, a0_max);
        std::printf("    %-5s rollback: a>=1 max diff %.3e (bit-identical), a=0 max diff %.3e\n", names[ki], bits_max,
                    a0_max);
    }
}

static void test_s10_guards() {
    ensure_synth_files();
    std::string err;
    EngineOptions o;
    o.max_ctx = 16;
    o.spec_max_draft = 3;
    Qwen4Engine eng;
    CHECK_MSG(eng.load(g_unmerged_path, o, &err), err);
    const std::vector<int32_t> P = synth_prompt(6, 701);
    std::vector<float> l, all;
    CHECK_MSG(eng.forward(P, &l, &err), err);
    const int32_t t3[3] = {1, 2, 3};
    // Not pending: commit fails.
    CHECK(!eng.commit_verify(0, &err) && s10_has(err, "without a pending"));
    // Bad T.
    CHECK(!eng.forward_verify({t3, 1}, &all, &err) && s10_has(err, "2 .. spec_max_draft + 1"));
    const int32_t t5[5] = {1, 2, 3, 4, 5};
    CHECK(!eng.forward_verify({t5, 5}, &all, &err) && s10_has(err, "2 .. spec_max_draft + 1"));
    const int32_t bad[2] = {1, 1 << 30};
    CHECK(!eng.forward_verify({bad, 2}, &all, &err) && s10_has(err, "outside the vocabulary"));
    CHECK(!eng.verify_pending() && eng.n_past() == 6);
    // Pending: every state-changing call refuses.
    CHECK_MSG(eng.forward_verify({t3, 3}, &all, &err), err);
    CHECK(eng.verify_pending() && eng.n_past() == 9);
    CHECK(!eng.forward({t3, 1}, &l, &err) && s10_has(err, "verify is pending"));
    EngineSnapshot s;
    CHECK(!eng.save_snapshot(&s, &err) && s10_has(err, "verify is pending"));
    CHECK(eng.snapshot_bytes() == 0);
    CHECK(!eng.forward_verify({t3, 2}, &all, &err) && s10_has(err, "already pending"));
    // Out-of-range accept fails closed and keeps the verify pending.
    CHECK(!eng.commit_verify(3, &err) && s10_has(err, "outside [0, 2]"));
    CHECK(eng.verify_pending());
    CHECK_MSG(eng.commit_verify(2, &err), err);
    CHECK(!eng.verify_pending() && eng.n_past() == 9);
    CHECK_MSG(eng.save_snapshot(&s, &err), err);
    CHECK_MSG(eng.restore_snapshot(s, &err), err);  // allowed once nothing is pending
    // reset_state() clears a pending verify.
    CHECK_MSG(eng.forward_verify({t3, 2}, &all, &err), err);
    CHECK_MSG(eng.reset_state(&err), err);
    CHECK(!eng.verify_pending() && eng.n_past() == 0);
    CHECK_MSG(eng.forward(P, &l, &err), err);
    // Pending blocks restore_snapshot too.
    CHECK_MSG(eng.forward_verify({t3, 2}, &all, &err), err);
    CHECK(!eng.restore_snapshot(s, &err) && s10_has(err, "pending"));
    CHECK_MSG(eng.commit_verify(0, &err), err);
    CHECK(eng.n_past() == 7);
    // Context overflow (max_ctx 16).
    const int32_t t4[4] = {1, 2, 3, 4};
    std::vector<int32_t> fill(7, 5);
    CHECK_MSG(eng.forward(fill, &l, &err), err);  // n_past 14
    CHECK(!eng.forward_verify({t4, 3}, &all, &err) && s10_has(err, "context overflow"));
    CHECK_MSG(eng.forward_verify({t4, 2}, &all, &err) && eng.commit_verify(1, &err), err);
    CHECK(!eng.context().prefer_small_mm());
    CHECK(eng.n_past() == 16);
    // Disabled engine.
    Qwen4Engine plain;
    CHECK_MSG(load_engine(plain, g_unmerged_path, &err), err);
    CHECK_MSG(plain.forward(P, &l, &err), err);
    CHECK(!plain.forward_verify({t3, 2}, &all, &err) && s10_has(err, "spec_max_draft == 0"));
    // Unloaded.
    eng.unload();
    CHECK(!eng.forward_verify({t3, 2}, &all, &err) && !eng.commit_verify(0, &err) && eng.allocated_bytes() == 0);
}

// ===========================================================================
// 3. NgramDrafter
// ===========================================================================
static void test_s10_ngram() {
    NgramDrafter d;
    const uint64_t hb = d.host_bytes();
    CHECK(d.draft(4).empty());
    for (int32_t t : {1, 2, 3}) {
        d.push(t);
        CHECK(d.draft(4).empty());
    }
    d.reset();
    // Basic: suffix 1 2 3 recurs -> its continuation.
    d.observe(std::vector<int32_t>{1, 2, 3, 4, 5, 9, 1, 2, 3});
    uint32_t m = 0;
    CHECK(d.draft(3, 3, 8, &m) == std::vector<int32_t>({4, 5, 9}) && m == 3);
    CHECK(d.draft(10) == std::vector<int32_t>({4, 5, 9, 1, 2, 3}));  // stops at the sequence end
    CHECK(d.draft(0).empty());
    // Longest match wins over a more recent shorter one.
    d.reset();
    d.observe(std::vector<int32_t>{7, 1, 2, 3, 40, 5, 6, 1, 2, 3, 50, 8, 8, 9, 1, 2, 3, 60, 8, 5, 6, 1, 2, 3});
    CHECK(d.draft(2, 3, 8, &m) == std::vector<int32_t>({50, 8}) && m == 5);
    // max_match 3: all three occurrences tie -> the most recent.
    CHECK(d.draft(2, 3, 3, &m) == std::vector<int32_t>({60, 8}) && m == 3);
    // min_match above every match length -> nothing.
    CHECK(d.draft(2, 6, 8).empty());
    // Recency with equal lengths.
    d.reset();
    d.observe(std::vector<int32_t>{4, 4, 1, 2, 3, 70, 9, 9, 1, 2, 3, 80, 4, 1, 2, 3});
    CHECK(d.draft(1, 3, 8, &m) == std::vector<int32_t>({70}) && m == 4);  // 4 1 2 3 is longer
    d.push(99);
    d.observe(std::vector<int32_t>{1, 2, 3});
    CHECK(d.draft(1, 3, 8, &m) == std::vector<int32_t>({99}) && m == 3);  // all length 3 -> most recent
    // Periodic repeat: the continuation may run into the matched suffix.
    d.reset();
    d.observe(std::vector<int32_t>{5, 6, 7, 5, 6, 7, 5, 6, 7});
    CHECK(d.draft(4) == std::vector<int32_t>({5, 6, 7}));
    d.reset();
    d.observe(std::vector<int32_t>{3, 3, 3, 3, 3, 3});
    CHECK(d.draft(4) == std::vector<int32_t>({3}));
    // No 3-gram repeats -> nothing; reset forgets.
    d.reset();
    d.observe(std::vector<int32_t>{1, 2, 3, 4, 1, 2, 5, 1, 2});
    CHECK(d.draft(4).empty());
    d.reset();
    CHECK(d.total() == 0 && d.size() == 0 && d.draft(4).empty());
    // Bounded window: an occurrence older than kWindow tokens is gone.
    {
        NgramDrafter w;
        w.observe(std::vector<int32_t>{100001, 100002, 100003, 42});
        for (int32_t i = 0; i < 1000; ++i) w.push(i);
        w.observe(std::vector<int32_t>{100001, 100002, 100003});
        CHECK(w.draft(1) == std::vector<int32_t>({42}));
        w.reset();
        w.observe(std::vector<int32_t>{100001, 100002, 100003, 42});
        for (int32_t i = 0; i < 70000; ++i) w.push(i);
        CHECK(w.size() == NgramDrafter::kWindow && w.total() == 70004);
        w.observe(std::vector<int32_t>{100001, 100002, 100003});
        CHECK(w.draft(1).empty());
        // Recent repeats still work at the window edge.
        w.observe(std::vector<int32_t>{11, 12, 100001, 100002, 100003});
        CHECK(w.draft(2) == std::vector<int32_t>({11, 12}));
    }
    CHECK(d.host_bytes() == hb);  // fixed tables, nothing grows
    // Timing: lookups at 16K tokens of context.
    {
        NgramDrafter t;
        Rng r(77);
        std::vector<int32_t> seq;
        for (int i = 0; i < 16384; ++i) seq.push_back(i % 97 == 0 ? 5 : static_cast<int32_t>(r.u32(2000)));
        const auto p0 = std::chrono::steady_clock::now();
        t.observe(seq);
        const double push_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - p0).count() / seq.size();
        size_t got = 0;
        const int iters = 20000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            t.push(static_cast<int32_t>(seq[static_cast<size_t>(i) % 4096]));
            got += t.draft(8).size();
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        CHECK_MSG(us < 10.0, std::to_string(us) + " us per push + draft");
        CHECK(got > 0);
        g_rep.ngram_us = us;
        std::printf("    NgramDrafter at 16K+ tokens: %.3f us per push + draft(8), %.3f us per push, %.1f MB fixed\n",
                    us, push_us, static_cast<double>(t.host_bytes()) / (1 << 20));
    }
}

// ===========================================================================
// 4. spec_verify_step
// ===========================================================================
namespace {

std::vector<float> s10_logits(Rng& r, uint32_t V, uint32_t rows, float scale) {
    std::vector<float> l(static_cast<size_t>(V) * rows);
    for (auto& x : l) x = r.uniform(-scale, scale);
    return l;
}

double s10_tv(const std::vector<double>& counts, double n, const std::vector<float>& p) {
    double tv = 0;
    for (size_t v = 0; v < p.size(); ++v) tv += std::fabs(counts[v] / n - static_cast<double>(p[v]));
    return 0.5 * tv;
}

}  // namespace

static void test_s10_verify_greedy() {
    const uint32_t V = 37, K = 4;
    Rng r(4040);
    const std::vector<float> lg = s10_logits(r, V, K + 1, 3.0f);
    SamplerParams sp;
    sp.temperature = 0.0f;
    Sampler smp(sp);
    std::vector<int32_t> am;
    for (uint32_t i = 0; i <= K; ++i) am.push_back(smp.sample(std::span<const float>(lg).subspan(i * V, V)));
    std::string err;
    uint64_t rng = 1;
    SpecVerifyResult res;
    // Full accept: emits the drafts + the bonus argmax.
    SpecDraft d;
    d.tokens.assign(am.begin(), am.begin() + K);
    CHECK_MSG(spec_verify_step(d, lg, V, sp, &rng, &res, &err), err);
    CHECK(res.accepted == K && res.emitted == am);
    // Partial: draft 2 is wrong.
    d.tokens[2] = (am[2] + 1) % static_cast<int32_t>(V);
    CHECK_MSG(spec_verify_step(d, lg, V, sp, &rng, &res, &err), err);
    CHECK(res.accepted == 2 && res.emitted == std::vector<int32_t>({am[0], am[1], am[2]}));
    // Full reject.
    d.tokens[0] = (am[0] + 1) % static_cast<int32_t>(V);
    CHECK_MSG(spec_verify_step(d, lg, V, sp, &rng, &res, &err), err);
    CHECK(res.accepted == 0 && res.emitted == std::vector<int32_t>({am[0]}));
    // Ties -> lowest id (exactly Sampler::sample).
    std::vector<float> tie(static_cast<size_t>(V) * 2, 0.0f);
    tie[7] = tie[3] = 5.0f;
    SpecDraft dt;
    dt.tokens = {7};
    CHECK_MSG(spec_verify_step(dt, tie, V, sp, &rng, &res, &err), err);
    CHECK(res.accepted == 0 && res.emitted == std::vector<int32_t>({3}) &&
          smp.sample(std::span<const float>(tie).subspan(0, V)) == 3);
    // K == 0: one token, the argmax.
    SpecDraft d0;
    CHECK_MSG(spec_verify_step(d0, std::span<const float>(lg).subspan(0, V), V, sp, &rng, &res, &err), err);
    CHECK(res.accepted == 0 && res.emitted == std::vector<int32_t>({am[0]}));
    // Fail closed.
    std::vector<float> nan = lg;
    nan[V * 3 + 5] = NAN;
    d.tokens.assign(am.begin(), am.begin() + K);
    CHECK(!spec_verify_step(d, nan, V, sp, &rng, &res, &err) && s10_has(err, "non-finite"));
    nan[V * 3 + 5] = INFINITY;
    CHECK(!spec_verify_step(d, nan, V, sp, &rng, &res, &err));
    SpecDraft oob = d;
    oob.tokens[1] = static_cast<int32_t>(V);
    CHECK(!spec_verify_step(oob, lg, V, sp, &rng, &res, &err) && s10_has(err, "outside the vocabulary"));
    oob.tokens[1] = -1;
    CHECK(!spec_verify_step(oob, lg, V, sp, &rng, &res, &err));
    CHECK(!spec_verify_step(d, std::span<const float>(lg).subspan(0, V * K), V, sp, &rng, &res, &err));
    SpecDraft badq = d;
    badq.draft_probs.resize(2);
    CHECK(!spec_verify_step(badq, lg, V, sp, &rng, &res, &err));
    badq.draft_probs.assign(K, std::vector<float>());
    badq.draft_probs[1].assign(V, 0.0f);
    badq.draft_probs[1][0] = -1.0f;
    SamplerParams st = sp;
    st.temperature = 0.7f;
    CHECK(!spec_verify_step(badq, lg, V, st, &rng, &res, &err));
    CHECK(!spec_verify_step(d, lg, V, st, nullptr, &res, &err));
    CHECK(!spec_verify_step(d, lg, V, sp, &rng, nullptr, &err));
}

static void test_s10_verify_monte_carlo() {
    const uint32_t V = 48;
    const int N = 50000;
    Rng r(5050);
    const std::vector<float> lg = s10_logits(r, V, 3, 2.5f);
    SamplerParams sp;
    sp.temperature = 0.8f;
    sp.top_k = 24;
    sp.top_p = 0.92f;
    sp.min_p = 0.02f;
    std::string err;
    std::vector<float> p0, p1;
    CHECK_MSG(sampler_filtered_probs(std::span<const float>(lg).subspan(0, V), sp, &p0, &err), err);
    CHECK_MSG(sampler_filtered_probs(std::span<const float>(lg).subspan(V, V), sp, &p1, &err), err);
    // sampler_filtered_probs == Sampler::candidates, densely.
    {
        std::vector<std::pair<int32_t, double>> c;
        CHECK(Sampler(sp).candidates(std::span<const float>(lg).subspan(0, V), &c, &err));
        std::vector<float> dense(V, 0.0f);
        for (auto& [id, pr] : c) dense[id] = static_cast<float>(pr);
        CHECK(dense == p0);
        double s = 0;
        uint32_t support = 0;
        for (float x : p0) {
            s += x;
            support += x > 0;
        }
        CHECK(std::fabs(s - 1.0) < 1e-5 && support >= 3 && support < V);
        std::vector<float> g;
        SamplerParams gs = sp;
        gs.temperature = 0;
        CHECK(sampler_filtered_probs(std::span<const float>(lg).subspan(0, V), gs, &g, &err));
        CHECK(g[greedy_argmax(std::span<const float>(lg).subspan(0, V))] == 1.0f);
    }
    // Tokens by p0 rank.
    std::vector<int32_t> rank(V);
    std::iota(rank.begin(), rank.end(), 0);
    std::stable_sort(rank.begin(), rank.end(), [&](int32_t a, int32_t b) { return p0[a] > p0[b]; });
    int32_t filtered_out = -1;
    for (int32_t v : rank) {
        if (p0[v] == 0.0f) {
            filtered_out = v;
            break;
        }
    }
    CHECK(filtered_out >= 0);
    // A crafted draft token with q[d] == 0 and p[d] == 0 must never be accepted.
    {
        SpecDraft zd;
        zd.tokens = {filtered_out};
        zd.draft_probs = {std::vector<float>(V, 0.0f)};
        zd.draft_probs[0][static_cast<size_t>(rank[0])] = 1.0f;
        uint64_t zrng = 777;
        SpecVerifyResult zr;
        CHECK_MSG(spec_verify_step(zd, std::span<const float>(lg).subspan(0, 2 * V), V, sp, &zrng, &zr, &err), err);
        CHECK(zr.accepted == 0 && zr.emitted.size() == 1 && zr.emitted[0] != filtered_out);
    }
    // Skewed / misaligned MTP draft distributions.
    auto skewed = [&](uint64_t seed, float temp) {
        Rng rq(seed);
        std::vector<float> ql = s10_logits(rq, V, 1, 3.0f);
        SamplerParams qs;
        qs.temperature = temp;
        qs.top_k = 30;
        qs.top_p = 1.0f;
        qs.min_p = 0.0f;
        std::vector<float> q;
        sampler_filtered_probs(ql, qs, &q, nullptr);
        return q;
    };
    const std::vector<float> q0 = skewed(9001, 0.6f), q1 = skewed(9002, 1.3f);
    auto record = [&](const std::string& what, double tv) {
        g_rep.tv.emplace_back(what, tv);
        g_rep.tv_max = std::max(g_rep.tv_max, tv);
        CHECK_MSG(tv < 0.015, what + " TV " + e2s(tv));
    };
    struct Case {
        std::string name;
        int32_t d0;
        bool prob;  // draw d0 ~ q0 each trial (MTP) instead of a fixed delta draft
    };
    const std::vector<Case> cases = {{"delta draft (top-1)", rank[0], false},
                                     {"delta draft (rank-3)", rank[3], false},
                                     {"delta draft (filtered-out)", filtered_out, false},
                                     {"MTP draft q skewed (T=0.6)", -1, true}};
    for (const Case& c : cases) {
        std::vector<double> cnt(V, 0.0);
        uint64_t rng = 0x1234567ull + c.d0, qrng = 99;
        uint64_t acc = 0;
        for (int i = 0; i < N; ++i) {
            SpecDraft d;
            if (c.prob) {
                d.tokens = {spec_sample_dense(q0, &qrng)};
                d.draft_probs = {q0};
            } else {
                d.tokens = {c.d0};
            }
            SpecVerifyResult res;
            if (!spec_verify_step(d, std::span<const float>(lg).subspan(0, 2 * V), V, sp, &rng, &res, &err)) break;
            cnt[res.emitted[0]] += 1;
            acc += res.accepted;
        }
        record(c.name, s10_tv(cnt, N, p0));
        if (c.d0 == filtered_out) CHECK(acc == 0);
    }
    // Two-token drafts: the second token, given the first was accepted, is
    // distributed as p1 (delta and probabilistic chains).
    for (int prob = 0; prob < 2; ++prob) {
        std::vector<double> c0(V, 0.0), c1(V, 0.0);
        double n1 = 0;
        int trials = 0;
        uint64_t rng = 777 + prob, qrng = 31;
        // N trials for token 1; the delta chain keeps going until N samples
        // of token 2 given an accepted token 1 (a 50K-sample conditional).
        for (int i = 0; i < 40 * N && (i < N || (!prob && n1 < N)); ++i) {
            ++trials;
            SpecDraft d;
            if (prob) {
                d.tokens = {spec_sample_dense(q0, &qrng), spec_sample_dense(q1, &qrng)};
                d.draft_probs = {q0, q1};
            } else {
                d.tokens = {rank[1], rank[0]};
            }
            SpecVerifyResult res;
            if (!spec_verify_step(d, lg, V, sp, &rng, &res, &err)) break;
            c0[res.emitted[0]] += 1;
            if (res.accepted >= 1) {
                c1[res.emitted[1]] += 1;
                n1 += 1;
            }
        }
        record(prob ? "MTP chain token 1" : "delta chain token 1", s10_tv(c0, trials, p0));
        // Conditional on token 1 == d0 (which differs per trial for MTP):
        // only the delta chain has a fixed context; MTP's second row is
        // conditioned on its own d0, so compare its marginal over accepted.
        if (!prob) {
            CHECK(n1 >= N);
            record("delta chain token 2 | token 1 accepted", s10_tv(c1, n1, p1));
        }
        CHECK(n1 > 1000);
    }
    // Plain Sampler draws from the same p0 (sanity of the shared filter).
    {
        Sampler smp(sp);
        std::vector<double> cnt(V, 0.0);
        for (int i = 0; i < N; ++i) cnt[smp.sample(std::span<const float>(lg).subspan(0, V))] += 1;
        record("Sampler::sample reference", s10_tv(cnt, N, p0));
    }
    for (const auto& [w, tv] : g_rep.tv) std::printf("    MC %-40s TV %.5f (N=%d)\n", w.c_str(), tv, N);
}

// ===========================================================================
// 5. End-to-end greedy parity with --spec-ngram
// ===========================================================================
namespace {

struct GenOut {
    std::vector<int32_t> ids;
    SpecStats st;
    uint32_t n_past = 0;
    std::string err;
};

// Greedy generation of n tokens (stop tokens ignored), plain or speculative.
GenOut s10_generate(const std::string& path, EngineOptions o, const std::vector<int32_t>& prompt, uint32_t n,
                    const SpecConfig& cfg) {
    GenOut g;
    o.spec_max_draft = std::max(cfg.ngram, cfg.mtp);
    o.enable_mtp = cfg.mtp > 0;
    Qwen4Engine eng;
    if (!eng.load(path, o, &g.err)) return g;
    SamplerParams sp;
    sp.temperature = 0.0f;
    Sampler smp(sp);
    std::vector<float> logits;
    if (!eng.forward(prompt, &logits, &g.err)) return g;
    if (!cfg.enabled()) {
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t id = smp.sample(logits, &g.err);
            g.ids.push_back(id);
            if (i + 1 == n) break;
            if (!eng.forward({&id, 1}, &logits, &g.err)) return g;
        }
    } else {
        NgramDrafter ng;
        ng.observe(prompt);
        uint64_t rng = 1;
        auto on = [&](int32_t id, uint32_t i, uint32_t) {
            g.ids.push_back(id);
            return i + 1 == n ? SpecAction::Stop : SpecAction::Continue;
        };
        if (!spec_decode(eng, smp, ng, cfg, &rng, &logits, n, on, &g.st, &g.err)) return g;
        if (eng.verify_pending()) g.err = "verify left pending";
    }
    g.n_past = eng.n_past();
    return g;
}

std::string s10_stat(const SpecStats& s) {
    char b[160];
    std::snprintf(b, sizeof(b), "drafted=%llu accepted=%llu rate=%.1f%% verify_steps=%llu",
                  static_cast<unsigned long long>(s.drafted), static_cast<unsigned long long>(s.accepted),
                  s.accept_rate(), static_cast<unsigned long long>(s.verify_steps));
    return b;
}

// "spec drafted=D accepted=A" from the CLI stats line.
bool s10_parse_spec(const std::string& eo, uint64_t* d, uint64_t* a) {
    const size_t p = eo.find("| spec drafted=");
    if (p == std::string::npos) return false;
    unsigned long long dd = 0, aa = 0;
    double rate = 0;
    if (std::sscanf(eo.c_str() + p, "| spec drafted=%llu accepted=%llu rate=%lf%%", &dd, &aa, &rate) != 3) return false;
    *d = dd;
    *a = aa;
    return true;
}

}  // namespace

static void test_s10_e2e_ngram() {
    ensure_synth_files();
    EngineOptions o;
    o.max_ctx = 256;
    const std::vector<int32_t> phrase = synth_prompt(6, 8097);
    for (KvCacheType kv : {KvCacheType::F32, KvCacheType::NVFP4}) {
        o.kv_cache = kv;
        // Repetitive prompt: a 6-token phrase four times followed by the
        // model's own 96-token greedy continuation, whose recurring n-grams
        // ("... 87 193 75 ...") come back in the next 32 tokens.
        std::vector<int32_t> prompt;
        for (int i = 0; i < 4; ++i) prompt.insert(prompt.end(), phrase.begin(), phrase.end());
        const GenOut warm = s10_generate(g_unmerged_path, o, prompt, 96, SpecConfig{});
        CHECK_MSG(warm.err.empty() && warm.ids.size() == 96, warm.err);
        prompt.insert(prompt.end(), warm.ids.begin(), warm.ids.end());
        const GenOut base = s10_generate(g_unmerged_path, o, prompt, 32, SpecConfig{});
        CHECK_MSG(base.err.empty() && base.ids.size() == 32, base.err);
        for (uint32_t k : {1u, 4u, 8u}) {
            const GenOut sp = s10_generate(g_unmerged_path, o, prompt, 32, SpecConfig{k, 0});
            CHECK_MSG(sp.err.empty(), sp.err);
            CHECK_MSG(sp.ids == base.ids, "--spec-ngram " + std::to_string(k) + " tokens differ (" +
                                              kv_cache_type_name(kv) + ")");
            CHECK(sp.n_past == base.n_past);
            CHECK_MSG(sp.st.drafted > 0 && sp.st.accepted > 0 && sp.st.accepted < sp.st.drafted + 1,
                      s10_stat(sp.st));
            if (k == 4 && kv == KvCacheType::F32) {
                g_rep.ngram_stats = s10_stat(sp.st);
                // Rejections happened too (both paths of commit_verify).
                CHECK_MSG(sp.st.accepted < sp.st.drafted, s10_stat(sp.st));
                std::printf("    --spec-ngram 4 (in process, 32 tokens): %s, 0 token diffs\n", g_rep.ngram_stats.c_str());
            }
        }
    }
    // CLI: byte-identical stdout, stats line with real drafts.
    CHECK_MSG(!g_bin.empty(), "test_slice10 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    const std::string bin = "'" + g_bin + "'";
    const std::string text = "hello world hello world hello world hello world hello world hello";
    const std::string base_cmd = bin + " --model '" + g_merged_path + "' --max-ctx 256 --prompt '" + text +
                                 "' --raw --temp 0 --max-tokens 128";
    std::string out0, eo0, out1, eo1;
    int rc = run_cmd(base_cmd, &out0, &eo0);
    CHECK_MSG(rc == 0 && !out0.empty(), eo0);
    CHECK(!s10_has(eo0, "spec drafted"));
    rc = run_cmd(base_cmd + " --spec-ngram 4", &out1, &eo1);
    CHECK_MSG(rc == 0, eo1);
    CHECK_MSG(out1 == out0, "CLI --spec-ngram 4 stdout differs from plain greedy");
    uint64_t dd = 0, aa = 0;
    CHECK_MSG(s10_parse_spec(eo1, &dd, &aa) && dd > 0 && aa > 0, eo1);
    std::printf("    CLI --spec-ngram 4: %zu identical stdout bytes, drafted=%llu accepted=%llu\n", out1.size(),
                static_cast<unsigned long long>(dd), static_cast<unsigned long long>(aa));
    // Seeded sampling with speculation is reproducible.
    const std::string samp = bin + " --model '" + g_merged_path + "' --max-ctx 256 --prompt '" + text +
                             "' --raw --temp 0.9 --seed 11 --max-tokens 24 --spec-ngram 4";
    std::string s1, s2, se;
    CHECK(run_cmd(samp, &s1, &se) == 0 && run_cmd(samp, &s2, &se) == 0 && s1 == s2 && !s1.empty());
    // --chat with two turns and /reset stays byte-identical.
    const std::string in = tmp_path("s10_chat.txt");
    const std::string script = "hello world hello world\nhello world\n/reset\nhello\n";
    write_file(in, std::vector<uint8_t>(script.begin(), script.end()));
    const std::string chat = bin + " --model '" + g_merged_path + "' --max-ctx 256 --chat --temp 0 --max-tokens 12 "
                                   "--no-think < '" + in + "'";
    std::string c0, c1, ce0, ce1;
    CHECK(run_cmd(chat, &c0, &ce0) == 0);
    CHECK_MSG(run_cmd(chat + " --spec-ngram 3", &c1, &ce1) == 0, ce1);
    CHECK_MSG(c1 == c0 && !c0.empty(), "--chat --spec-ngram output differs");
}

// ===========================================================================
// 6. MTP (blk.4) draft module
// ===========================================================================
namespace {

// The synthetic base model plus one trailing MTP block (blk.4): QSA with the
// Block-4 indexer and separate attn_q / attn_k / attn_v, MoE with separate
// gate / up experts, merged hc_*_down_inject, nextn.{enorm, hnorm, eh_proj,
// hc_head_{norm,down,up}} -- the 30 tensors of the real MTP GGUF's blk.40.
SynthModel& s10_mtp_model() {
    static SynthModel sm;
    static bool init = false;
    if (init) return sm;
    init = true;
    using namespace synth;
    sm = synth_model();
    Rng r(20261210);
    const std::string b = "blk.4.";
    for (const char* which : {"hc_attn", "hc_ffn"}) {
        const std::string p = b + which;
        sm.vec(p + "_norm.weight", kHD, 0.5f, 1.5f, r);
        sm.mat(p + "_down.weight", GGMLType::Q4_K, kHD, kLr, r, 5);
        sm.mat(p + "_inject.weight", GGMLType::Q4_K, kHD, kHc, r, 5);
        sm.mat(p + "_up.weight", GGMLType::Q8_0, kLr, kHD, r, 1);
    }
    sm.mat(b + "attn_q.weight", GGMLType::Q4_K, kN, 2 * kHeads * kHdim, r, 3);
    sm.mat(b + "attn_k.weight", GGMLType::Q4_K, kN, kKv * kHdim, r, 3);
    sm.mat(b + "attn_v.weight", GGMLType::Q6_K, kN, kKv * kHdim, r, 3);
    sm.vec(b + "attn_q_norm.weight", kHdim, 0.5f, 1.5f, r);
    sm.vec(b + "attn_k_norm.weight", kHdim, 0.5f, 1.5f, r);
    sm.mat(b + "attn_output.weight", GGMLType::Q5_K, kHeads * kHdim, kN, r, 4);
    sm.mat(b + "indexer.q_proj.weight", GGMLType::Q8_0, kN, kIdxH * kIdxD, r, 3);
    sm.mat(b + "indexer.k_proj.weight", GGMLType::Q8_0, kN, kIdxD, r, 3);
    sm.vec(b + "indexer.q_norm.weight", kIdxD, 0.5f, 1.5f, r);
    sm.vec(b + "indexer.k_norm.weight", kIdxD, 0.5f, 1.5f, r);
    sm.mat(b + "ffn_gate_inp.weight", GGMLType::F32, kN, kE, r, 1);
    sm.mat(b + "ffn_gate_exps.weight", GGMLType::Q4_K, kN, kFf * kE, r, 3);
    sm.mat(b + "ffn_up_exps.weight", GGMLType::Q4_K, kN, kFf * kE, r, 3);
    sm.mat(b + "ffn_down_exps.weight", GGMLType::IQ4_XS, kFf, kN * kE, r, 4);
    sm.mat(b + "ffn_gate_inp_shexp.weight", GGMLType::F32, kN, 1, r, 3);
    sm.mat(b + "ffn_gate_shexp.weight", GGMLType::Q8_0, kN, kFfSh, r, 3);
    sm.mat(b + "ffn_up_shexp.weight", GGMLType::Q8_0, kN, kFfSh, r, 3);
    sm.mat(b + "ffn_down_shexp.weight", GGMLType::Q6_K, kFfSh, kN, r, 4);
    sm.vec(b + "nextn.enorm.weight", kN, 0.5f, 1.5f, r);
    sm.vec(b + "nextn.hnorm.weight", kHD, 0.5f, 1.5f, r);
    sm.mat(b + "nextn.eh_proj.weight", GGMLType::Q8_0, 2 * kN, kN, r, 2);
    sm.vec(b + "nextn.hc_head_norm.weight", kHD, 0.5f, 1.5f, r);
    sm.mat(b + "nextn.hc_head_down.weight", GGMLType::Q4_K, kHD, kLr, r, 5);
    sm.mat(b + "nextn.hc_head_up.weight", GGMLType::Q8_0, kLr, kHD, r, 1);
    return sm;
}

std::vector<TSpec> s10_mtp_tensors(const SynthModel& sm, bool drop_enorm = false) {
    using namespace synth;
    std::vector<TSpec> ts = sm.tensors(BuildOpts());
    auto t2 = [&](const std::string& name, const TW& w) {
        ts.push_back({name, {w.in, w.out}, static_cast<uint32_t>(w.t), w.raw});
    };
    auto t3 = [&](const std::string& name, const TW& w) {
        ts.push_back({name, {w.in, w.out / kE, kE}, static_cast<uint32_t>(w.t), w.raw});
    };
    auto vf = [&](const std::string& name, const std::vector<uint64_t>& ne, const std::vector<float>& x) {
        std::vector<uint8_t> raw(x.size() * 4);
        std::memcpy(raw.data(), x.data(), raw.size());
        ts.push_back({name, ne, 0u, raw});
    };
    const std::string b = "blk.4.";
    auto M = [&](const std::string& n) -> const TW& { return sm.m.at(b + n); };
    auto V = [&](const std::string& n) -> const std::vector<float>& { return sm.v.at(b + n); };
    for (const char* which : {"hc_attn", "hc_ffn"}) {
        const std::string p = which;
        vf(b + p + "_norm.weight", {kN * kHc}, V(p + "_norm.weight"));
        t2(b + p + "_down_inject.weight", TW::concat(M(p + "_down.weight"), M(p + "_inject.weight")));
        t2(b + p + "_up.weight", M(p + "_up.weight"));
    }
    t2(b + "attn_q.weight", M("attn_q.weight"));
    t2(b + "attn_k.weight", M("attn_k.weight"));
    t2(b + "attn_v.weight", M("attn_v.weight"));
    vf(b + "attn_q_norm.weight", {kHdim}, V("attn_q_norm.weight"));
    vf(b + "attn_k_norm.weight", {kHdim}, V("attn_k_norm.weight"));
    t2(b + "attn_output.weight", M("attn_output.weight"));
    t2(b + "indexer.q_proj.weight", M("indexer.q_proj.weight"));
    t2(b + "indexer.k_proj.weight", M("indexer.k_proj.weight"));
    vf(b + "indexer.q_norm.weight", {kIdxD}, V("indexer.q_norm.weight"));
    vf(b + "indexer.k_norm.weight", {kIdxD}, V("indexer.k_norm.weight"));
    t2(b + "ffn_gate_inp.weight", M("ffn_gate_inp.weight"));
    t3(b + "ffn_gate_exps.weight", M("ffn_gate_exps.weight"));
    t3(b + "ffn_up_exps.weight", M("ffn_up_exps.weight"));
    t3(b + "ffn_down_exps.weight", M("ffn_down_exps.weight"));
    vf(b + "ffn_gate_inp_shexp.weight", {kN}, M("ffn_gate_inp_shexp.weight").deq);
    t2(b + "ffn_gate_shexp.weight", M("ffn_gate_shexp.weight"));
    t2(b + "ffn_up_shexp.weight", M("ffn_up_shexp.weight"));
    t2(b + "ffn_down_shexp.weight", M("ffn_down_shexp.weight"));
    if (!drop_enorm) vf(b + "nextn.enorm.weight", {kN}, V("nextn.enorm.weight"));
    vf(b + "nextn.hnorm.weight", {kHD}, V("nextn.hnorm.weight"));
    t2(b + "nextn.eh_proj.weight", M("nextn.eh_proj.weight"));
    vf(b + "nextn.hc_head_norm.weight", {kHD}, V("nextn.hc_head_norm.weight"));
    t2(b + "nextn.hc_head_down.weight", M("nextn.hc_head_down.weight"));
    t2(b + "nextn.hc_head_up.weight", M("nextn.hc_head_up.weight"));
    return ts;
}

std::vector<KV> s10_mtp_kvs() {
    BuildOpts o;
    o.block_count = 5;
    auto kvs = synth_model().kvs(o);
    kvs.push_back(kv_u32("qwen4exp.nextn_predict_layers", 1));
    kvs.push_back(kv_arr_u32("qwen4exp.attention.recurrent_layers", {1, 1, 1, 0, 0}));
    return replace_kv(kvs, kv_arr_u32("qwen4exp.attention.compress_ratios", {0, 0, 0, synth::kRatio, synth::kRatio}));
}

std::string g_mtp_path;

void s10_ensure_mtp() {
    if (!g_mtp_path.empty()) return;
    ensure_synth_files();
    g_mtp_path = tmp_path("s10_mtp.gguf");
    write_file(g_mtp_path, build_gguf(s10_mtp_kvs(), s10_mtp_tensors(s10_mtp_model())));
}

// RefModel::step up to (not including) the final head: the 4-stream
// post-last-base-layer state [hc][n] (FP64).
std::vector<double> s10_ref_hidden(RefModel& rm, int32_t tok) {
    using namespace synth;
    rm.seq.push_back(tok);
    const TW& E = rm.sm->m.at("token_embd.weight");
    std::vector<double> res(kHD);
    for (uint32_t s = 0; s < kHc; ++s)
        for (uint32_t d = 0; d < kN; ++d) res[s * kN + d] = E.deq[static_cast<size_t>(tok) * kN + d];
    size_t gi = 0;
    for (uint32_t il = 0; il < kL; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        if (static_cast<int>(il) == rm.ple_layer) rm.ple(il, res);
        std::vector<double> mixed, inj;
        rm.hc_mix(res, b + "hc_attn", true, &mixed, &inj);
        const auto out = (il + 1) % 4 != 0 ? rm.gdn[gi++].step(mixed) : rm.qsa.step(mixed);
        for (uint32_t s = 0; s < kHc; ++s)
            for (uint32_t d = 0; d < kN; ++d) res[s * kN + d] += 2.0 * sigmoid_d(inj[s]) * out[d];
        rm.hc_mix(res, b + "hc_ffn", true, &mixed, &inj);
        const auto f = rm.moe(il, mixed);
        for (uint32_t s = 0; s < kHc; ++s)
            for (uint32_t d = 0; d < kN; ++d) res[s * kN + d] += 2.0 * sigmoid_d(inj[s]) * f[d];
    }
    return res;
}

// Independent FP64 MTP block: row j = (hidden h_j, token t_{j+1}).
struct RefMtp {
    RefModel* rm = nullptr;  // hc_mix / moe helpers over the MTP model's weights
    QsaRefW qw;
    RefQsa qsa;
    void init(RefModel& m) {
        using namespace synth;
        rm = &m;
        const SynthModel& s = *m.sm;
        const std::string b = "blk.4.";
        qw.d = m.qw.d;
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
    }
    // Returns the logits; *post receives the post-block state.
    std::vector<double> step(const std::vector<double>& h, int32_t tok, std::vector<double>* post) {
        using namespace synth;
        const SynthModel& s = *rm->sm;
        const std::string b = "blk.4.";
        const TW& E = s.m.at("token_embd.weight");
        std::vector<double> e(E.deq.begin() + static_cast<size_t>(tok) * kN,
                              E.deq.begin() + static_cast<size_t>(tok + 1) * kN);
        const auto en = rms_d(e, s.v.at(b + "nextn.enorm.weight").data(), 1e-6);
        const auto& hw = s.v.at(b + "nextn.hnorm.weight");
        std::vector<double> res(kHD);
        for (uint32_t st = 0; st < kHc; ++st) {
            std::vector<double> hs(h.begin() + st * kN, h.begin() + (st + 1) * kN);
            hs = rms_d(hs, hw.data() + st * kN, 1e-6);
            std::vector<double> cat(en);
            cat.insert(cat.end(), hs.begin(), hs.end());
            const auto x = mv(s.m.at(b + "nextn.eh_proj.weight"), cat);
            std::copy(x.begin(), x.end(), res.begin() + st * kN);
        }
        std::vector<double> mixed, inj;
        rm->hc_mix(res, b + "hc_attn", true, &mixed, &inj);
        const auto out = qsa.step(mixed);
        for (uint32_t st = 0; st < kHc; ++st)
            for (uint32_t d = 0; d < kN; ++d) res[st * kN + d] += 2.0 * sigmoid_d(inj[st]) * out[d];
        rm->hc_mix(res, b + "hc_ffn", true, &mixed, &inj);
        const auto f = rm->moe(4, mixed);
        for (uint32_t st = 0; st < kHc; ++st)
            for (uint32_t d = 0; d < kN; ++d) res[st * kN + d] += 2.0 * sigmoid_d(inj[st]) * f[d];
        if (post) *post = res;
        std::vector<double> head, none;
        rm->hc_mix(res, b + "nextn.hc_head", false, &head, &none);
        return mv(s.m.at("output.weight"), head);
    }
};

}  // namespace

static void test_s10_mtp_load() {
    s10_ensure_mtp();
    std::string err;
    EngineOptions o;
    o.max_ctx = 128;
    // Without enable_mtp: the base path only, zero MTP bytes.
    Qwen4Engine plain, base4;
    CHECK_MSG(plain.load(g_mtp_path, o, &err), err);
    CHECK_MSG(base4.load(g_unmerged_path, o, &err), err);
    CHECK(!plain.has_mtp() && plain.mtp_bytes() == 0 && plain.layout().n_nextn == 1);
    CHECK(plain.allocated_bytes() == base4.allocated_bytes());
    // enable_mtp: loads blk.4, the base layout counters are unchanged.
    o.enable_mtp = true;
    o.spec_max_draft = 2;
    Qwen4Engine m;
    CHECK_MSG(m.load(g_mtp_path, o, &err), err);
    CHECK(m.has_mtp() && m.layout().mtp && m.layout().mtp_weight_bytes > 0 && m.mtp_bytes() > 0);
    const EngineLayout& la = m.layout();
    const EngineLayout& lb = plain.layout();
    CHECK(la.n_layer == 4 && la.n_attention == lb.n_attention && la.n_indexer == lb.n_indexer &&
          la.n_moe == lb.n_moe && la.merged_hc == lb.merged_hc && la.weight_bytes == lb.weight_bytes);
    CHECK(m.state_fingerprint() == plain.state_fingerprint());
    // Base logits are unchanged by the MTP block.
    std::vector<float> l1, l2;
    CHECK_MSG(m.forward(g_prompt, &l1, &err, true) && plain.forward(g_prompt, &l2, &err, true), err);
    CHECK(s10_same_bits(l1, l2));
    CHECK(m.mtp_n_past() == g_prompt.size() - 1 && m.mtp_draft_ready());
    // unload() frees everything.
    m.unload();
    CHECK(m.allocated_bytes() == 0 && !m.has_mtp() && m.mtp_bytes() == 0);
    CHECK_MSG(m.load(g_mtp_path, o, &err) && m.has_mtp(), err);
    m.unload();
    CHECK(m.allocated_bytes() == 0);
    // Fail closed: MTP requested on a GGUF without an MTP layer, or with a
    // missing nextn tensor.
    Qwen4Engine f;
    CHECK(!f.load(g_unmerged_path, o, &err) && s10_has(err, "nextn_predict_layers") && f.allocated_bytes() == 0);
    const std::string bad = tmp_path("s10_mtp_noenorm.gguf");
    write_file(bad, build_gguf(s10_mtp_kvs(), s10_mtp_tensors(s10_mtp_model(), true)));
    CHECK(!f.load(bad, o, &err) && s10_has(err, "nextn.enorm") && f.allocated_bytes() == 0);
    o.enable_mtp = false;
    CHECK_MSG(f.load(bad, o, &err), err);  // the base model still loads without MTP
}

static void test_s10_mtp_parity() {
    s10_ensure_mtp();
    std::string err;
    EngineOptions o;
    o.max_ctx = 128;
    o.enable_mtp = true;
    o.spec_max_draft = 2;
    Qwen4Engine eng;
    CHECK_MSG(eng.load(g_mtp_path, o, &err), err);
    const std::vector<int32_t> P = synth_prompt(14, 909);
    std::vector<float> logits;
    CHECK_MSG(eng.forward(P, &logits, &err), err);
    // FP64 reference: base hidden states, then MTP rows 0 .. n - 2.
    RefModel rm;
    rm.init(s10_mtp_model());
    std::vector<std::vector<double>> H;
    for (int32_t t : P) H.push_back(s10_ref_hidden(rm, t));
    RefMtp mt;
    mt.init(rm);
    for (size_t j = 0; j + 1 < P.size(); ++j) mt.step(H[j], P[j + 1], nullptr);
    std::vector<float> hb;
    CHECK(eng.mtp_base_hidden(&hb) && hb.size() == synth::kHD);
    const double herr = max_abs_err(hb, H.back());
    CHECK_MSG(herr <= 1e-3, "base hidden vs FP64 " + e2s(herr));
    // Draft step 0 (base hidden) and a chained step 1.
    const uint32_t n = static_cast<uint32_t>(P.size());
    const int32_t x0 = greedy_argmax(logits);
    std::vector<float> d0, d1, d0b;
    CHECK_MSG(eng.mtp_draft_step(x0, n - 1, true, &d0, &err), err);
    std::vector<double> post;
    const auto r0 = mt.step(H.back(), x0, &post);
    const double e0 = max_abs_err(d0, r0);
    const int32_t y1 = greedy_argmax(d0);
    CHECK_MSG(eng.mtp_draft_step(y1, n, false, &d1, &err), err);
    const auto r1 = mt.step(post, y1, nullptr);
    const double e1 = max_abs_err(d1, r1);
    CHECK_MSG(e0 <= 1e-3 && e1 <= 1e-3, "MTP vs FP64: step0 " + e2s(e0) + " step1 " + e2s(e1));
    g_rep.mtp_err = std::max({g_rep.mtp_err, e0, e1});
    // Rollback: syncing drops the tentative rows; drafting again from the
    // base hidden state reproduces step 0 bit for bit.
    CHECK_MSG(eng.mtp_sync_prefix(eng.n_past(), &err), err);
    CHECK(eng.mtp_n_past() == n - 1);
    CHECK_MSG(eng.mtp_draft_step(x0, n - 1, true, &d0b, &err), err);
    CHECK_MSG(s10_same_bits(d0, d0b), "MTP rollback: redrafted step 0 differs");
    // Chained-step guards.
    std::vector<float> tmp;
    CHECK(!eng.mtp_draft_step(y1, n + 5, false, &tmp, &err) && s10_has(err, "previous mtp_pos + 1"));
    CHECK(!eng.mtp_draft_step(x0, n, true, &tmp, &err) && s10_has(err, "n_past - 1"));
    CHECK(!eng.mtp_sync_prefix(n + 3, &err));
    // Commit x0 through a verify (all of [x0, y1] accepted), then the MTP
    // rows follow the committed sequence: row n - 1 = (h_{n-1}, x0), row n =
    // (h_n, y1); compare a fresh draft from h_{n+1}.
    std::vector<float> all;
    const int32_t vt[2] = {x0, y1};
    CHECK_MSG(eng.forward_verify({vt, 2}, &all, &err), err);
    CHECK(!eng.mtp_draft_ready());  // pending verify blocks MTP
    CHECK(!eng.mtp_draft_step(x0, n - 1, true, &tmp, &err) && s10_has(err, "pending"));
    CHECK_MSG(eng.commit_verify(1, &err), err);
    CHECK(eng.n_past() == n + 2 && eng.mtp_n_past() == n + 1);
    RefMtp mt2;
    mt2.init(rm);
    std::vector<int32_t> seq = P;
    seq.push_back(x0);
    seq.push_back(y1);
    H.push_back(s10_ref_hidden(rm, x0));
    H.push_back(s10_ref_hidden(rm, y1));
    for (size_t j = 0; j + 1 < seq.size(); ++j) mt2.step(H[j], seq[j + 1], nullptr);
    const int32_t z = 7;
    std::vector<float> d2;
    CHECK_MSG(eng.mtp_draft_step(z, n + 1, true, &d2, &err), err);
    const double e2 = max_abs_err(d2, mt2.step(H.back(), z, nullptr));
    CHECK_MSG(e2 <= 1e-3, "MTP after commit vs FP64 " + e2s(e2));
    g_rep.mtp_err = std::max(g_rep.mtp_err, e2);
    // A partial commit (a = 0) keeps only the anchor.
    CHECK_MSG(eng.mtp_sync_prefix(eng.n_past(), &err), err);
    const int32_t vt2[3] = {z, 3, 4};
    Qwen4Engine e3;
    o.spec_max_draft = 2;
    CHECK_MSG(e3.load(g_mtp_path, o, &err), err);
    std::vector<int32_t> pre = seq;
    CHECK_MSG(e3.forward(pre, &logits, &err) && e3.forward_verify({vt2, 3}, &all, &err) && e3.commit_verify(0, &err),
              err);
    CHECK(e3.n_past() == seq.size() + 1 && e3.mtp_n_past() == seq.size());
    std::vector<float> d3;
    CHECK_MSG(e3.mtp_draft_step(9, static_cast<uint32_t>(seq.size()), true, &d3, &err), err);
    RefMtp mt3;
    mt3.init(rm);
    seq.push_back(z);
    H.push_back(s10_ref_hidden(rm, z));
    for (size_t j = 0; j + 1 < seq.size(); ++j) mt3.step(H[j], seq[j + 1], nullptr);
    const double e3e = max_abs_err(d3, mt3.step(H.back(), 9, nullptr));
    CHECK_MSG(e3e <= 1e-3, "MTP after partial commit vs FP64 " + e2s(e3e));
    g_rep.mtp_err = std::max(g_rep.mtp_err, e3e);
    // reset_state clears the MTP rows; restore_snapshot restarts them.
    EngineSnapshot s;
    CHECK_MSG(e3.save_snapshot(&s, &err), err);
    CHECK_MSG(e3.reset_state(&err), err);
    CHECK(e3.mtp_n_past() == 0 && !e3.mtp_draft_ready());
    CHECK_MSG(e3.restore_snapshot(s, &err), err);
    CHECK(e3.mtp_n_past() == s.n_past && !e3.mtp_draft_ready());
    const int32_t one = 5;
    CHECK_MSG(e3.forward({&one, 1}, &logits, &err), err);
    CHECK(e3.mtp_draft_ready() && e3.mtp_draft_step(4, s.n_past, true, &d3, &err));
    std::printf("    MTP blk.4 vs FP64: step0 %.3e, chained step1 %.3e, after commit %.3e / %.3e (base hidden %.3e)\n",
                e0, e1, e2, e3e, herr);
}

static void test_s10_mtp_e2e() {
    s10_ensure_mtp();
    EngineOptions o;
    o.max_ctx = 256;
    const std::vector<int32_t> phrase = synth_prompt(6, 8181);
    std::vector<int32_t> prompt;
    for (int i = 0; i < 4; ++i) prompt.insert(prompt.end(), phrase.begin(), phrase.end());
    {
        // Append the model's own greedy continuation (recurring n-grams, so
        // the hybrid mode really alternates N-gram and MTP drafts).
        const GenOut warm = s10_generate(g_mtp_path, o, prompt, 64, SpecConfig{});
        CHECK_MSG(warm.err.empty() && warm.ids.size() == 64, warm.err);
        prompt.insert(prompt.end(), warm.ids.begin(), warm.ids.end());
    }
    for (KvCacheType kv : {KvCacheType::F32, KvCacheType::NVFP4}) {
        o.kv_cache = kv;
        const GenOut base = s10_generate(g_mtp_path, o, prompt, 32, SpecConfig{});
        CHECK_MSG(base.err.empty() && base.ids.size() == 32, base.err);
        const GenOut mtp = s10_generate(g_mtp_path, o, prompt, 32, SpecConfig{0, 2});
        CHECK_MSG(mtp.err.empty() && mtp.ids == base.ids, "--spec-mtp 2 tokens differ: " + mtp.err);
        CHECK_MSG(mtp.st.mtp_steps > 0 && mtp.st.drafted > 0 && mtp.st.ngram_steps == 0, s10_stat(mtp.st));
        const GenOut hyb = s10_generate(g_mtp_path, o, prompt, 32, SpecConfig{4, 2});
        CHECK_MSG(hyb.err.empty() && hyb.ids == base.ids, "hybrid tokens differ: " + hyb.err);
        CHECK_MSG(hyb.st.ngram_steps > 0 && hyb.st.mtp_steps > 0, s10_stat(hyb.st));
        CHECK(mtp.n_past == base.n_past && hyb.n_past == base.n_past);
        if (kv == KvCacheType::F32) {
            g_rep.mtp_stats = s10_stat(mtp.st);
            g_rep.hybrid_stats = s10_stat(hyb.st) + " (ngram steps " + std::to_string(hyb.st.ngram_steps) +
                                 ", mtp steps " + std::to_string(hyb.st.mtp_steps) + ")";
            std::printf("    --spec-mtp 2: %s\n    hybrid --spec-ngram 4 --spec-mtp 2: %s\n", g_rep.mtp_stats.c_str(),
                        g_rep.hybrid_stats.c_str());
        }
    }
    // Stochastic MTP drafting runs (probabilistic drafts) and is reproducible.
    {
        o.kv_cache = KvCacheType::F32;
        o.spec_max_draft = 2;
        o.enable_mtp = true;
        std::vector<int32_t> runs[2];
        for (auto& out : runs) {
            Qwen4Engine eng;
            std::string err;
            CHECK_MSG(eng.load(g_mtp_path, o, &err), err);
            SamplerParams sp;
            sp.temperature = 0.9f;
            sp.seed = 5;
            Sampler smp(sp);
            std::vector<float> logits;
            CHECK_MSG(eng.forward(prompt, &logits, &err), err);
            NgramDrafter ng;
            ng.observe(prompt);
            uint64_t rng = 3;
            SpecStats st;
            auto on = [&](int32_t id, uint32_t i, uint32_t) {
                out.push_back(id);
                return i + 1 == 24 ? SpecAction::Stop : SpecAction::Continue;
            };
            CHECK_MSG(spec_decode(eng, smp, ng, SpecConfig{0, 2}, &rng, &logits, 24, on, &st, &err), err);
            CHECK(st.mtp_steps > 0 && out.size() == 24);
        }
        CHECK(runs[0] == runs[1]);
    }
    // CLI: --spec-mtp 2 and hybrid are byte-identical to plain greedy.
    if (g_bin.empty()) return;
    const std::string bin = "'" + g_bin + "'";
    const std::string cmd = bin + " --model '" + g_mtp_path + "' --max-ctx 256 --prompt 'hello world hello world " +
                            "hello world hello' --raw --temp 0 --max-tokens 128";
    std::string o0, e0, o1, e1, o2, e2;
    CHECK(run_cmd(cmd, &o0, &e0) == 0 && !o0.empty());
    CHECK_MSG(run_cmd(cmd + " --spec-mtp 2", &o1, &e1) == 0, e1);
    CHECK_MSG(o1 == o0, "CLI --spec-mtp 2 differs");
    CHECK_MSG(run_cmd(cmd + " --spec-ngram 4 --spec-mtp 2", &o2, &e2) == 0, e2);
    CHECK_MSG(o2 == o0, "CLI hybrid differs");
    uint64_t dd = 0, aa = 0;
    CHECK_MSG(s10_parse_spec(e1, &dd, &aa) && dd > 0, e1);
    CHECK_MSG(s10_has(e1, "1 mtp (drafting)") && s10_has(e0, "1 mtp (not run)"), e1 + e0);
}

// ===========================================================================
// 7. CLI validation, /health, --ppl OOB target
// ===========================================================================
static void test_s10_cli() {
    CHECK_MSG(!g_bin.empty(), "test_slice10 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    s10_ensure_mtp();
    const std::string bin = "'" + g_bin + "'";
    const std::string model = " --model '" + g_unmerged_path + "' --max-ctx 64";
    std::string out, eo;
    auto rc_of = [&](const std::string& args) { return run_cmd(bin + args, &out, &eo); };
    CHECK(rc_of(model + " --prompt hi --spec-ngram 17") == 2 && s10_has(eo, "--spec-ngram"));
    CHECK(rc_of(model + " --prompt hi --spec-ngram -1") == 2);
    CHECK(rc_of(model + " --prompt hi --spec-ngram x") == 2);
    CHECK(rc_of(model + " --prompt hi --spec-ngram") == 2);
    CHECK(rc_of(model + " --prompt hi --spec-mtp 9") == 2 && s10_has(eo, "--spec-mtp"));
    CHECK(rc_of(model + " --prompt hi --spec-mtp") == 2);
    CHECK(rc_of(" --model '" + g_unmerged_path + "' --ppl /dev/null --spec-ngram 2") == 2);
    // MTP on a non-MTP GGUF fails closed at load.
    CHECK(rc_of(model + " --prompt hi --raw --temp 0 --max-tokens 2 --spec-mtp 1") == 1 &&
          s10_has(eo, "load failed") && s10_has(eo, "nextn_predict_layers") && out.empty());
    // Limits accepted; --spec-ngram 0 is the plain path (no stats suffix).
    CHECK(rc_of(model + " --prompt hi --raw --temp 0 --max-tokens 3 --spec-ngram 16") == 0 &&
          s10_has(eo, "| spec drafted="));
    CHECK(rc_of(model + " --prompt hi --raw --temp 0 --max-tokens 3 --spec-ngram 0") == 0 &&
          !s10_has(eo, "spec drafted"));
    CHECK(rc_of(" --model '" + g_mtp_path + "' --max-ctx 64 --prompt hi --raw --temp 0 --max-tokens 3 --spec-mtp 8") ==
          0);
    CHECK(rc_of(" --help") == 0 && s10_has(out, "--spec-ngram") && s10_has(out, "--spec-mtp"));
    // The stats line never carries token content: only counters.
    CHECK(rc_of(model + " --prompt 'hello world' --raw --temp 0 --max-tokens 4 --spec-ngram 4") == 0);
    CHECK(!s10_has(eo, "hello"));
}

static void test_s10_health() {
    s10_ensure_mtp();
    struct H {
        std::string model;
        uint32_t ng, mtp;
    };
    std::string texts[3];
    double drafted[3] = {0, 0, 0};
    const std::vector<H> hs = {{g_merged_path, 0, 0}, {g_merged_path, 4, 0}, {g_mtp_path, 4, 2}};
    for (size_t i = 0; i < hs.size(); ++i) {
        const H& h = hs[i];
        std::mutex mu;
        std::string log;
        ServerOptions so;
        so.model_path = h.model;
        so.port = 0;
        so.engine.max_ctx = 256;
        so.spec_ngram = h.ng;
        so.spec_mtp = h.mtp;
        so.log = [&](const std::string& l) {
            std::lock_guard<std::mutex> lk(mu);
            log += l + "\n";
        };
        Server srv(so);
        std::string err;
        CHECK_MSG(srv.start(&err), err);
        json::Value v;
        const std::string b0 = s10_http(srv.bound_port(), "GET", "/health");
        CHECK_MSG(json::parse(b0, &v, nullptr), b0);
        CHECK(s10_num(v, "spec_ngram") == h.ng && s10_num(v, "spec_mtp") == h.mtp &&
              s10_num(v, "spec_drafted") == 0 && s10_num(v, "spec_accepted") == 0 &&
              s10_num(v, "spec_accept_rate") == 0);
        const std::string msg = "hello world hello world hello world hello world";
        std::string body = "{\"message\":\"" + msg + "\",\"think\":false,\"temperature\":0,\"max_tokens\":160}";
        std::string finish;
        texts[i] = s10_sse_text(s10_http(srv.bound_port(), "POST", "/api/chat", body), &finish);
        CHECK(!texts[i].empty() && !finish.empty());
        const std::string b1 = s10_http(srv.bound_port(), "GET", "/health");
        CHECK_MSG(json::parse(b1, &v, nullptr), b1);
        drafted[i] = s10_num(v, "spec_drafted");
        const double acc = s10_num(v, "spec_accepted"), rate = s10_num(v, "spec_accept_rate");
        if (h.ng == 0 && h.mtp == 0) {
            CHECK(drafted[i] == 0 && acc == 0 && rate == 0);
        } else {
            CHECK_MSG(drafted[i] > 0 && acc >= 0 && acc <= drafted[i] &&
                          std::fabs(rate - 100.0 * acc / drafted[i]) < 0.01,
                      b1);
        }
        srv.stop();
        std::lock_guard<std::mutex> lk(mu);
        CHECK_MSG(!s10_has(log, "hello"), log);  // zero content logged
    }
    CHECK_MSG(texts[1] == texts[0], "server --spec-ngram reply differs from plain greedy");
    // The MTP GGUF's base layers equal the 4-layer model (separate == merged
    // layout bits), so the hybrid server reply is the same text too.
    CHECK_MSG(texts[2] == texts[0], "server hybrid --spec-ngram 4 --spec-mtp 2 reply differs from plain greedy");
    std::printf("    /health: spec_drafted %.0f (ngram) / %.0f (hybrid); replies byte-identical\n", drafted[1],
                drafted[2]);
}

static void test_s10_adaptive_ngram() {
    // Pure host mock engine driving spec_decode() directly so both GPU Macs
    // and headless CI verify adaptive N-gram backoff, recovery, hybrid MTP
    // yield, stochastic exactness, and 0-diff parity.
    struct MockEng {
        std::vector<int32_t> target;
        uint32_t V = 64, mctx = 256, np = 0;
        bool enable_mtp = false;
        uint32_t max_verify_batch = 0;
        std::vector<int32_t> fed, pending;
        uint32_t n_vocab() const { return V; }
        uint32_t n_past() const { return np; }
        uint32_t max_ctx() const { return mctx; }
        bool has_mtp() const { return enable_mtp; }
        bool mtp_draft_ready() const { return enable_mtp; }
        bool mtp_draft_step(int32_t, uint32_t pos_prev, bool, std::vector<float>* out, std::string*) {
            out->resize(V);
            // Draft token at pos_prev + 2 (next token after the anchor at pos_prev + 1).
            logits_at(pos_prev + 2, out->data());
            return true;
        }
        void logits_at(uint32_t pos, float* dst) const {
            std::fill(dst, dst + V, -10.0f);
            const int32_t tok = pos < target.size() ? target[pos] : 1;
            dst[tok] = 10.0f;
        }
        bool forward(std::span<const int32_t> toks, std::vector<float>* out, std::string*) {
            for (int32_t t : toks) fed.push_back(t);
            np += static_cast<uint32_t>(toks.size());
            out->resize(V);
            logits_at(np, out->data());
            return true;
        }
        bool forward_verify(std::span<const int32_t> batch, std::vector<float>* all, std::string*) {
            max_verify_batch = std::max(max_verify_batch, static_cast<uint32_t>(batch.size()));
            pending.assign(batch.begin(), batch.end());
            all->resize(batch.size() * V);
            for (size_t i = 0; i < batch.size(); ++i) logits_at(np + static_cast<uint32_t>(i + 1), all->data() + i * V);
            return true;
        }
        bool commit_verify(uint32_t keep, std::string*) {
            const uint32_t n = 1 + keep;
            for (uint32_t i = 0; i < n; ++i) fed.push_back(pending[i]);
            np += n;
            pending.clear();
            return true;
        }
    };
    auto run_mock = [](const std::vector<int32_t>& prompt, const std::vector<int32_t>& target, SpecConfig cfg,
                       SpecStats* st_out, bool with_mtp = false, uint32_t* max_batch_out = nullptr,
                       float temp = 0.0f) {
        MockEng eng;
        eng.target = target;
        eng.enable_mtp = with_mtp;
        SamplerParams sp;
        sp.temperature = temp;
        sp.seed = 42;
        Sampler smp(sp);
        std::vector<float> logits;
        std::string err;
        CHECK_MSG(eng.forward(prompt, &logits, &err), err);
        NgramDrafter ng;
        ng.observe(prompt);
        uint64_t rng = 7;
        std::vector<int32_t> emitted;
        const uint32_t N = static_cast<uint32_t>(target.size() - prompt.size());
        auto on = [&](int32_t id, uint32_t step, uint32_t) {
            emitted.push_back(id);
            return step + 1 == N ? SpecAction::Stop : SpecAction::Continue;
        };
        SpecStats st;
        CHECK_MSG(spec_decode(eng, smp, ng, cfg, &rng, &logits, N, on, &st, &err), err);
        CHECK(eng.n_past() == prompt.size() + N - 1);
        CHECK(eng.fed.size() == eng.n_past());
        if (st_out) *st_out = st;
        if (max_batch_out) *max_batch_out = eng.max_verify_batch;
        return emitted;
    };
    // Case 1: Adversarial 3-gram collisions (miss every draft) -> adaptive cuts
    // wasted drafted tokens drastically while staying bit-identical.
    {
        std::vector<int32_t> prompt = {1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 57};
        std::vector<int32_t> target = prompt;
        for (int r = 0; r < 16; ++r) {
            target.push_back(1);
            target.push_back(2);
            target.push_back(3);
            target.push_back(10 + (r % 20));  // always differs from 50
        }
        SpecStats s_fix, s_adp;
        const auto o_fix = run_mock(prompt, target, SpecConfig{8, 0, false}, &s_fix);
        const auto o_adp = run_mock(prompt, target, SpecConfig{8, 0, true}, &s_adp);
        CHECK(o_adp == o_fix);
        CHECK(s_fix.drafted >= 64 && s_fix.accepted == 0);
        CHECK(s_adp.drafted < s_fix.drafted / 3 && s_adp.ngram_steps < s_fix.ngram_steps);
    }
    // Case 2: Recovery back to full cfg.ngram == 8 after an initial miss streak
    // (verified directly via observed max_verify_batch == 1 + 8 == 9).
    {
        std::vector<int32_t> prompt = {1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 57, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
        std::vector<int32_t> target = prompt;
        for (int r = 0; r < 3; ++r) {
            target.push_back(1);
            target.push_back(2);
            target.push_back(3);
            target.push_back(40 + r);
        }
        for (int r = 0; r < 6; ++r) {
            for (int32_t t = 20; t <= 31; ++t) target.push_back(t);
        }
        SpecStats s_fix, s_adp;
        uint32_t max_b = 0;
        const auto o_fix = run_mock(prompt, target, SpecConfig{8, 0, false}, &s_fix);
        const auto o_adp = run_mock(prompt, target, SpecConfig{8, 0, true}, &s_adp, false, &max_b);
        CHECK(o_adp == o_fix);
        CHECK(s_adp.accepted >= 40 && max_b == 9);  // recovered all the way to full ng_k == 8
    }
    // Case 3: cfg.ngram == 1 floor safety (never drafts > 1 token -> max_verify_batch == 2).
    {
        std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<int32_t> target = prompt;
        for (int r = 0; r < 4; ++r) {
            for (int32_t t = 1; t <= 8; ++t) target.push_back(t);
        }
        SpecStats s1;
        uint32_t max_b = 0;
        const auto o1 = run_mock(prompt, target, SpecConfig{1, 0, true}, &s1, false, &max_b);
        const auto o0 = run_mock(prompt, target, SpecConfig{0, 0, false}, nullptr);
        CHECK(o1 == o0 && s1.drafted == s1.ngram_steps && s1.accepted > 0 && max_b == 2);
    }
    // Case 4: Hybrid N-gram + MTP during cooldown yields to MTP, decrements
    // cooldown by actual emitted tokens (1 + accepted), and keeps 0-diff parity.
    {
        std::vector<int32_t> prompt = {1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 57};
        std::vector<int32_t> target = prompt;
        for (int r = 0; r < 10; ++r) {
            target.push_back(1);
            target.push_back(2);
            target.push_back(3);
            target.push_back(10 + (r % 20));
        }
        SpecStats s_hyb;
        const auto o_base = run_mock(prompt, target, SpecConfig{0, 0, false}, nullptr);
        const auto o_hyb = run_mock(prompt, target, SpecConfig{8, 2, true}, &s_hyb, true);
        CHECK(o_hyb == o_base);
        CHECK(s_hyb.ngram_steps > 0 && s_hyb.mtp_steps > 0 && s_hyb.accepted > 0);
    }
    // Case 5: Stochastic mode (temp=0.7) completes cleanly and tracks exact engine state.
    {
        std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<int32_t> target = prompt;
        for (int r = 0; r < 4; ++r) {
            for (int32_t t = 1; t <= 8; ++t) target.push_back(t);
        }
        SpecStats s_st;
        const auto o_st = run_mock(prompt, target, SpecConfig{4, 0, true}, &s_st, false, nullptr, 0.7f);
        CHECK(o_st.size() == target.size() - prompt.size() && s_st.drafted > 0);
    }
}

static void test_s10_ppl_oob() {
    CHECK_MSG(!g_bin.empty(), "test_slice10 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    ensure_synth_files();
    // A model whose output / embedding rows stop at 262 while the tokenizer
    // still knows 271 ids: " world" (264) is a valid token but no logit row.
    SynthModel sm = synth_model();
    const uint32_t V = 262;
    for (const char* name : {"token_embd.weight", "output.weight"}) {
        TW& w = sm.m.at(name);
        w.raw.resize(w.raw.size() / w.out * V);
        w.deq.resize(static_cast<size_t>(w.in) * V);
        w.out = V;
    }
    const std::string path = tmp_path("s10_short_vocab.gguf");
    write_file(path, build_gguf(sm.kvs(BuildOpts()), sm.tensors(BuildOpts())));
    Tokenizer tok;
    {
        GGUFModel m;
        std::string err;
        CHECK_MSG(m.open(path, &err) && tok.load(m, &err), err);
        std::vector<int32_t> ids;
        CHECK(tok.encode("hellohello world", &ids, &err, false) && ids.size() == 3 && ids[2] >= static_cast<int32_t>(V) &&
              ids[0] < static_cast<int32_t>(V) && ids[1] < static_cast<int32_t>(V));
    }
    const std::string bad = tmp_path("s10_oob.txt"), good = tmp_path("s10_ok.txt");
    const std::string tb = "hellohello world", tg = "hellohellohello";
    write_file(bad, std::vector<uint8_t>(tb.begin(), tb.end()));
    write_file(good, std::vector<uint8_t>(tg.begin(), tg.end()));
    std::string out, eo;
    const std::string bin = "'" + g_bin + "' --model '" + path + "' --max-ctx 64 --ppl ";
    int rc = run_cmd(bin + "'" + bad + "'", &out, &eo);
    CHECK_MSG(rc == 1 && s10_has(eo, "outside the model vocabulary") && !s10_has(out, "ppl: tokens"), eo + out);
    rc = run_cmd(bin + "'" + good + "'", &out, &eo);
    CHECK_MSG(rc == 0 && s10_has(out, "ppl: tokens=3"), eo + out);
}

// ===========================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice10\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice10_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();
        // Host-only checks.
        run_test("3 NgramDrafter: longest / recent / periodic / window / us", test_s10_ngram);
        run_test("4 spec_verify_step greedy == Sampler + fail-closed", test_s10_verify_greedy);
        run_test("4 spec_verify_step 50K-trial Monte Carlo TV < 0.015", test_s10_verify_monte_carlo);
        run_test("4 adaptive N-gram backoff / recovery + 0-diff parity", test_s10_adaptive_ngram);
        if (!MetalContext::device_available()) {
            std::printf("test_slice10: no Metal device (GPU checks skipped)\n");
            for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
            ::rmdir(g_tmpdir.c_str());
            return g_failures ? 1 : 0;
        }
        MetalContext ctx;
        std::string err;
        if (!ctx.init(&err)) {
            std::fprintf(stderr, "test_slice10: Metal init failed: %s\n", err.c_str());
            return 1;
        }
        g_ctx = &ctx;
        std::printf("  device: %s\n", ctx.device_name().c_str());
        run_test("1 inventory: 5 pinned lists + 4 spec kernels", test_s10_inventory);
        run_test("1 kernel_gdn_recurrence_snap vs plain bits + FP64", test_s10_gdn_snap_kernel);
        run_test("1 conv / PLE snapshot + eh_concat kernels vs CPU", test_s10_copy_kernels);
        run_test("1 zero overhead: EngineOptions{} allocates 0 spec bytes", test_s10_zero_overhead);
        run_test("2 rollback a=0..4 x n_past%4=0..3, F32/F16/NVFP4", test_s10_rollback);
        run_test("2 verify_pending fail-closed guards", test_s10_guards);
        run_test("5 e2e greedy 0-diff --spec-ngram (engine + CLI)", test_s10_e2e_ngram);
        run_test("6 MTP load / unload / fail-closed", test_s10_mtp_load);
        run_test("6 MTP draft step vs FP64 reference + rollback", test_s10_mtp_parity);
        run_test("6 MTP e2e greedy 0-diff --spec-mtp 2 + hybrid", test_s10_mtp_e2e);
        run_test("7 CLI --spec-ngram / --spec-mtp validation", test_s10_cli);
        run_test("7 /health spec fields + server parity", test_s10_health);
        run_test("7 --ppl out-of-vocabulary target fails closed", test_s10_ppl_oob);
        g_ctx = nullptr;
        for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
        ::rmdir(g_tmpdir.c_str());
        std::printf("  report: MC TV max %.5f | MTP vs FP64 max %.3e | rollback a>=1 max %.3e, a=0 max %.3e over %u "
                    "cases (a=0 compact KV byte diffs %llu) | ngram %.3f us\n",
                    g_rep.tv_max, g_rep.mtp_err, g_rep.rollback_bits_max, g_rep.rollback_a0_max, g_rep.rollback_cases,
                    static_cast<unsigned long long>(g_rep.kv_byte_diffs_a0), g_rep.ngram_us);
        if (g_failures) {
            std::printf("test_slice10: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice10: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
