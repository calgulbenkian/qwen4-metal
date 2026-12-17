// Slice 4 private-surface suite: host guardrail profiles + CLI override
// precedence, the strict RFC 8259 JSON codec, the embedded UI audit (zero
// external URLs, no HTML-injection sinks), Host / Origin validation, and
// live loopback integration tests of the 127.0.0.1-only HTTP/SSE server
// against the synthetic merged qwen4exp GGUF on ephemeral ports.
//
// Self-contained: every fixture is generated here (no network beyond
// 127.0.0.1, no weights). Usage: test_slice4 <path-to-qwen4-metal-binary>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "dequant.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "profiles.hpp"
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include "ui_html.hpp"

extern char** environ;

using namespace q4m;
using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Minimal test harness (failures go to stdout: stderr is captured during the
// live server tests to prove no prompt text reaches it).
// ---------------------------------------------------------------------------
static int g_checks = 0, g_failures = 0;
static const char* g_current = "";

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failures;                                                                        \
            std::fprintf(stdout, "FAIL [%s] %s:%d: %s\n", g_current, __FILE__, __LINE__, #cond); \
        }                                                                                        \
    } while (0)

#define CHECK_MSG(cond, msg)                                                                         \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failures;                                                                            \
            std::fprintf(stdout, "FAIL [%s] %s:%d: %s (%s)\n", g_current, __FILE__, __LINE__, #cond, \
                         std::string(msg).c_str());                                                  \
        }                                                                                            \
    } while (0)

static void run_test(const char* name, const std::function<void()>& fn) {
    g_current = name;
    const int before = g_failures;
    @autoreleasepool {
        fn();
    }
    std::printf("  %-60s %s\n", name, g_failures == before ? "ok" : "FAILED");
    std::fflush(stdout);
}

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
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    return std::fclose(f) == 0 && ok;
}

static bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

static std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ===========================================================================
// Synthetic qwen4exp fixture (copied from tests/test_slice3.mm, which this
// slice must not modify): quantized weight synthesis, GGUF writer, byte-level
// vocabulary and the 4-layer model. Only the merged layout is written.
// ===========================================================================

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

static std::vector<float> rand_f32(Rng& r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = r.uniform(lo, hi);
    return v;
}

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

    void init(uint64_t seed) {
        using namespace synth;
        vocab = make_vocab();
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


    std::string write(const std::string& stem) const {
        const std::string path = tmp_path(stem + ".gguf");
        BuildOpts o;
        o.merged = true;
        if (!write_file(path, build_gguf(kvs(o), tensors(o)))) std::printf("write %s failed\n", path.c_str());
        return path;
    }
};

static std::string g_model;  // synthetic merged qwen4exp GGUF

static void ensure_model() {
    if (!g_model.empty()) return;
    SynthModel sm;
    sm.init(20261208);
    g_model = sm.write("synth_merged");
}

// ===========================================================================
// 1. Host guardrail profiles + CLI precedence
// ===========================================================================
static void test_profiles() {
    constexpr uint64_t GiB = 1ull << 30;
    const auto ps = host_profiles();
    CHECK(ps.size() == 3);
    const HostProfile* mb = find_host_profile("macbook");
    const HostProfile* m1 = find_host_profile("m1-32gb");
    const HostProfile* st = find_host_profile("studio");
    CHECK(mb && m1 && st);
    if (!mb || !m1 || !st) return;
    CHECK(mb->max_gpu_bytes == 38 * GiB && mb->min_free_ram_bytes == 2 * GiB && mb->max_ctx == 32768 &&
          mb->max_ubatch == 512 && mb->idle_unload_sec == 0);
    CHECK(m1->max_gpu_bytes == 20937965568ull && m1->min_free_ram_bytes == 2 * GiB && m1->max_ctx == 4096 &&
          m1->max_ubatch == 128 && m1->idle_unload_sec == 300);
    CHECK(st->max_gpu_bytes == 38 * GiB && st->min_free_ram_bytes == 16 * GiB && st->max_ctx == 32768 &&
          st->max_ubatch == 512 && st->idle_unload_sec == 120);
    // Unknown / near-miss names fail closed.
    for (const char* bad : {"Studio", "STUDIO", "studio ", " studio", "m1", "m1-32GB", "mac", "laptop", "default"}) {
        CHECK_MSG(find_host_profile(bad) == nullptr, bad);
        Guardrails g;
        std::string err;
        CHECK_MSG(!resolve_guardrails(bad, {}, &g, &err) && contains(err, "unknown profile"), bad);
    }
    CHECK(host_profile_names() == "macbook, m1-32gb, studio");
    // No profile: historical CLI defaults.
    Guardrails g;
    std::string err;
    CHECK(resolve_guardrails("", {}, &g, &err));
    CHECK(g.max_gpu_bytes == 0 && g.min_free_ram_bytes == 0 && g.max_ctx == 4096 && g.max_ubatch == 256 &&
          g.idle_unload_sec == 0);
    const EngineOptions eo;
    CHECK(g.max_ctx == eo.max_ctx && g.max_ubatch == eo.max_ubatch && g.max_gpu_bytes == eo.max_gpu_bytes &&
          g.min_free_ram_bytes == eo.min_free_ram_bytes);
    // Profile only.
    CHECK(resolve_guardrails("studio", {}, &g, &err));
    CHECK(g.max_gpu_bytes == 38 * GiB && g.min_free_ram_bytes == 16 * GiB && g.max_ctx == 32768 && g.idle_unload_sec == 120);
    // Studio enforces a minimum even with explicit overrides.
    GuardrailOverrides ov;
    ov.max_ctx = 4096;
    ov.max_ubatch = 64;
    ov.max_gpu_bytes = 0;
    ov.min_free_ram_bytes = 1;
    ov.idle_unload_sec = 0;
    CHECK(!resolve_guardrails("studio", ov, &g, &err));
    ov.min_free_ram_bytes = 17 * GiB;
    CHECK(resolve_guardrails("studio", ov, &g, &err));
    ov.min_free_ram_bytes = 1;
    CHECK(resolve_guardrails("macbook", ov, &g, &err));
    CHECK(g.max_ctx == 4096 && g.max_ubatch == 64 && g.max_gpu_bytes == 0 && g.min_free_ram_bytes == 1 &&
          g.idle_unload_sec == 0);
    GuardrailOverrides partial;
    partial.idle_unload_sec = 5;
    CHECK(resolve_guardrails("m1-32gb", partial, &g, &err));
    CHECK(g.idle_unload_sec == 5 && g.max_ctx == 4096 && g.max_ubatch == 128 && g.max_gpu_bytes == 20937965568ull);
}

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

// Flag precedence through the real CLI parser (no model load needed: the
// resolved guardrails are printed before the load fails on a missing file).
static void test_cli_flags() {
    CHECK_MSG(!g_bin.empty(), "test_slice4 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    const std::string bin = "'" + g_bin + "' --model '" + g_tmpdir + "/missing.gguf'";
    std::string out, err;
    int rc = run_cmd(bin + " --prompt hi --max-ctx 2048 --profile studio", &out, &err);
    CHECK_MSG(rc == 1 && contains(err, "profile: studio (max_gpu 38.00 GiB, min_free 16.00 GiB, max_ctx 2048, ubatch 512"), err);
    rc = run_cmd(bin + " --profile studio --max-ctx 2048 --prompt hi", &out, &err);
    CHECK_MSG(rc == 1 && contains(err, "max_ctx 2048, ubatch 512"), err);
    rc = run_cmd(bin + " --ubatch 32 --min-free-gb 2 --max-gpu-gb 1.5 --profile m1-32gb --chat", &out, &err);
    CHECK_MSG(rc == 1 && contains(err, "profile: m1-32gb (max_gpu 1.50 GiB, min_free 2.00 GiB, max_ctx 4096, ubatch 32"),
              err);
    rc = run_cmd(bin + " --profile m1-32gb --serve --idle-unload-sec 7 --port 0", &out, &err);
    CHECK_MSG(rc == 1 && contains(err, "max_gpu 19.50 GiB") && contains(err, "idle_unload 7 s"), err);
    // (Eager load so the missing model ends the process; --lazy-load is exercised in test_cli_serve.)
    rc = run_cmd(bin + " --idle-unload-sec 9 --serve --profile macbook --port 0", &out, &err);
    CHECK_MSG(rc == 1 && contains(err, "ubatch 512, idle_unload 9 s"), err);
    // Fail closed / usage errors (exit 2).
    rc = run_cmd(bin + " --prompt hi --profile laptop", &out, &err);
    CHECK_MSG(rc == 2 && contains(err, "unknown profile 'laptop'"), err);
    CHECK(run_cmd(bin + " --prompt hi --profile", &out, &err) == 2);
    CHECK(run_cmd(bin + " --prompt hi --serve", &out, &err) == 2);
    CHECK(run_cmd(bin + " --chat --serve", &out, &err) == 2);
    CHECK(run_cmd(bin + " --serve --raw", &out, &err) == 2);
    CHECK(run_cmd(bin + " --prompt hi --port 9000", &out, &err) == 2);
    CHECK(run_cmd(bin + " --chat --lazy-load", &out, &err) == 2);
    CHECK(run_cmd(bin + " --chat --idle-unload-sec 3", &out, &err) == 2);
    CHECK(run_cmd(bin + " --serve --port 70000", &out, &err) == 2);
    CHECK(run_cmd(bin + " --serve --port -1", &out, &err) == 2);
    rc = run_cmd("'" + g_bin + "' --help", &out, &err);
    CHECK(rc == 0 && contains(out, "--serve") && contains(out, "--profile") && contains(out, "--lazy-load") &&
          contains(out, "127.0.0.1 only"));
    rc = run_cmd("'" + g_bin + "' --version", &out, &err);
    CHECK(rc == 0 && out == "qwen4-metal 0.1.0-bootstrap\n");
}

// ===========================================================================
// 2. JSON codec
// ===========================================================================
static bool jparse(const std::string& s, json::Value* v = nullptr, std::string* e = nullptr) {
    json::Value tmp;
    std::string err;
    const bool ok = json::parse(s, v ? v : &tmp, e ? e : &err);
    return ok;
}

static void test_json_parse() {
    json::Value v;
    std::string err;
    CHECK_MSG(jparse("  {\"a\":[1,2.5,-3e2,true,false,null,\"x\"],\"b\":{\"c\":\"\\u00e9\\ud83d\\ude00\"},\"d\":{}}\n", &v, &err),
              err);
    CHECK(v.is_object() && v.size() == 3);
    const json::Value* a = v.find("a");
    CHECK(a && a->is_array() && a->size() == 7);
    if (a && a->size() == 7) {
        const auto& arr = a->as_array();
        CHECK(arr[0].is_number() && arr[0].as_number() == 1.0);
        CHECK(arr[1].as_number() == 2.5 && arr[2].as_number() == -300.0);
        CHECK(arr[3].is_bool() && arr[3].as_bool() && arr[4].is_bool() && !arr[4].as_bool() && arr[5].is_null());
        CHECK(arr[6].is_string() && arr[6].as_string() == "x");
    }
    const json::Value* b = v.find("b");
    CHECK(b && b->find("c") && b->find("c")->as_string() == "\xC3\xA9\xF0\x9F\x98\x80");
    CHECK(v.find("zz") == nullptr && v.find("d")->is_object() && v.find("d")->size() == 0);
    CHECK(jparse("\"\\\"\\\\\\/\\b\\f\\n\\r\\t\"", &v) && v.as_string() == "\"\\/\b\f\n\r\t");
    CHECK(jparse("\"\\u0000\"", &v) && v.as_string() == std::string(1, '\0'));
    CHECK(jparse("\"\\uD834\\uDD1E\"", &v) && v.as_string() == "\xF0\x9D\x84\x9E");  // upper-case hex pair
    CHECK(jparse("\"h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80\"", &v) && v.as_string() == "h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80");
    CHECK(jparse("0", &v) && v.as_number() == 0.0);
    CHECK(jparse("-0.0e+0", &v) && v.is_number());
    CHECK(jparse("1E3", &v) && v.as_number() == 1000.0);
    CHECK(jparse("[]", &v) && v.is_array() && v.size() == 0);
    CHECK(jparse("null", &v) && v.is_null());
    // Exact integer reads.
    uint64_t u = 0;
    int64_t i = 0;
    CHECK(jparse("18446744073709551615", &v) && v.as_u64(&u) && u == UINT64_MAX);
    CHECK(jparse("18446744073709551616", &v) && !v.as_u64(&u));
    CHECK(jparse("-9223372036854775808", &v) && v.as_i64(&i) && i == INT64_MIN);
    CHECK(jparse("9223372036854775808", &v) && !v.as_i64(&i));
    CHECK(jparse("1.0", &v) && !v.as_u64(&u));
    CHECK(jparse("1e2", &v) && !v.as_u64(&u));
    CHECK(jparse("-1", &v) && !v.as_u64(&u) && v.as_i64(&i) && i == -1);

    // Malformed input is refused.
    const std::vector<std::string> bad = {
        "", " ", "{", "}", "[", "[1,]", "[,1]", "{\"a\":1,}", "{\"a\" 1}", "{\"a\":}", "{1:2}", "{a:1}", "[1 2]",
        "01", "-01", "1.", ".5", "-", "1e", "1e+", "+1", "0x10", "NaN", "Infinity", "-Infinity", "1e400", "tru",
        "nul", "True", "'a'", "[1] x", "{} {}", "[1]]", "\"abc", "\"\\x\"", "\"\\u12\"", "\"\\u12G4\"",
        std::string("\"a\x01\""), std::string("\"a\nb\""), std::string("\"a\tb\""), "\"\\",
        "\"\\ud83d\"", "\"\\ude00\"", "\"\\ud83d\\u0041\"", "\"\\ud83dx\"", "\"\xC3\"", "\"\xC0\xAF\"", "\"\xED\xA0\x80\"",
        "\"\xF4\x90\x80\x80\"", "\"\xFF\"", "\"\x80\"", "{\"a\":1,\"a\":2}", "\xEF\xBB\xBF{}", "/*c*/1",
        "[1,2,3", "{\"a\":[}", "\v1",
    };
    for (const auto& s : bad) {
        json::Value out;
        std::string e;
        CHECK_MSG(!json::parse(s, &out, &e) && contains(e, "json:"), "accepted malformed input: " + s);
    }
    CHECK(!jparse(std::string("[1]") + std::string(1, '\0')));
    // Depth: 64 levels accepted, 65 refused (arrays and objects).
    auto nest = [](size_t n, bool obj) {
        std::string s;
        for (size_t k = 0; k < n; ++k) s += obj ? "{\"k\":" : "[";
        s += "1";
        for (size_t k = 0; k < n; ++k) s += obj ? "}" : "]";
        return s;
    };
    CHECK(jparse(nest(64, false)));
    CHECK(jparse(nest(64, true)));
    CHECK(!jparse(nest(65, false), nullptr, &err) && contains(err, "depth"));
    CHECK(!jparse(nest(65, true)));
    CHECK(!jparse(nest(100000, false)));  // hostile depth: refused, no stack overflow
    // Size cap: 16 MiB accepted, 16 MiB + 1 refused before parsing.
    std::string big(json::kMaxInputBytes, ' ');
    big[0] = '"';
    big[big.size() - 1] = '"';
    CHECK(jparse(big, &v) && v.as_string().size() == json::kMaxInputBytes - 2);
    big.push_back(' ');
    CHECK(!jparse(big, nullptr, &err) && contains(err, "16 MiB"));
    // Wide hostile objects stay linear (duplicate detection is hashed).
    std::string wide = "{";
    for (int k = 0; k < 200000; ++k) wide += (k ? ",\"k" : "\"k") + std::to_string(k) + "\":0";
    wide += "}";
    const auto t0 = Clock::now();
    CHECK(jparse(wide, &v) && v.size() == 200000);
    CHECK_MSG(ms_since(t0) < 5000, "200k-key object took " + std::to_string(ms_since(t0)) + " ms");
}

static void test_json_write() {
    using json::Value;
    std::string s;
    json::escape_string(std::string("a\"b\\c\n\r\t\b\f\x01\x1f/") + std::string(1, '\0'), &s);
    CHECK_MSG(s == "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\\u001f/\\u0000\"", s);
    s.clear();
    json::escape_string("\xC3\xA9\xF0\x9F\x98\x80\xE2\x80\xA8", &s);  // valid UTF-8 preserved
    CHECK(s == "\"\xC3\xA9\xF0\x9F\x98\x80\xE2\x80\xA8\"");
    s.clear();
    json::escape_string("a\xFF" "b\xC3" "\xED\xA0\x80" "c", &s);  // invalid bytes -> U+FFFD each
    CHECK_MSG(s == "\"a\xEF\xBF\xBD" "b\xEF\xBF\xBD" "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD" "c\"", s);
    // Every escape_string output is valid JSON that round-trips (for valid UTF-8).
    std::string all;
    for (int c = 1; c < 128; ++c) all.push_back(static_cast<char>(c));
    all += "\xC3\xA9\xF0\x9F\x98\x80";
    s.clear();
    json::escape_string(all, &s);
    Value back;
    CHECK(json::parse(s, &back, nullptr) && back.as_string() == all);
    CHECK(json::is_valid_utf8(all) && json::is_valid_utf8("") && json::is_valid_utf8("\xF4\x8F\xBF\xBF"));
    for (const char* inv : {"\xFF", "\xC3", "\x80", "\xC0\xAF", "\xED\xA0\x80", "\xF4\x90\x80\x80", "a\xE2\x82"}) {
        CHECK_MSG(!json::is_valid_utf8(inv), inv);
    }

    Value o = Value::object();
    o.set("z", 1);
    o.set("a", "x");
    o.set("n", nullptr);
    o.set("b", false);
    o.set("u", UINT64_MAX);
    o.set("i", static_cast<int64_t>(INT64_MIN));
    o.set("d", 0.5);
    o.set("nan", std::nan(""));
    o.set("inf", HUGE_VAL);
    Value arr = Value::array();
    arr.push(1);
    arr.push(Value::array());
    arr.push(Value::object());
    o.set("arr", arr);
    o.set("z", 2);  // replace keeps insertion order
    const std::string out = json::serialize(o);
    CHECK_MSG(out ==
                  "{\"z\":2,\"a\":\"x\",\"n\":null,\"b\":false,\"u\":18446744073709551615,\"i\":-9223372036854775808,"
                  "\"d\":0.5,\"nan\":null,\"inf\":null,\"arr\":[1,[],{}]}",
              out);
    Value rt;
    CHECK(json::parse(out, &rt, nullptr) && json::serialize(rt) == out);
    uint64_t u = 0;
    CHECK(rt.find("u")->as_u64(&u) && u == UINT64_MAX);
    // Copy-on-write: mutating a copy leaves the original intact.
    Value copy = o;
    copy.set("a", "changed");
    copy.find("arr");
    CHECK(o.find("a")->as_string() == "x" && copy.find("a")->as_string() == "changed");
    Value arr2 = arr;
    arr2.push(5);
    CHECK(arr.size() == 3 && arr2.size() == 4);
    CHECK(json::serialize(Value(0.1)) == "0.10000000000000001" || json::serialize(Value(0.1)) == "0.1");
    CHECK(json::serialize(Value(3.0)) == "3" && json::serialize(Value(-2.0)) == "-2");
}

// ===========================================================================
// 3. Embedded UI audit + Host / Origin validation
// ===========================================================================
static size_t count_of(const std::string& hay, const std::string& needle) {
    size_t n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + 1)) ++n;
    return n;
}

static void test_ui_audit() {
    const std::string html(private_chat_html());
    const std::string l = lower(html);
    CHECK(l.rfind("<!doctype html>", 0) == 0 && contains(l, "</html>"));
    // Zero external URLs / remote loads / exfiltration primitives.
    for (const char* banned : {"://", "http:", "https:", "ws:", "wss:", "ftp:", "<script src", "src=", "//cdn",
                               "@import", "url(", "<iframe", "<img", "<object", "<embed", "rel=\"stylesheet\"",
                               "sendbeacon", "websocket", "xmlhttprequest", "eventsource", "navigator.", "localstorage",
                               "sessionstorage", "indexeddb", "document.cookie", "analytics", "telemetry.", "gtag",
                               "googleapis", "unpkg", "jsdelivr", "cloudflare"}) {
        CHECK_MSG(!contains(l, banned), std::string("UI contains banned token: ") + banned);
    }
    // No HTML-injection sinks: model text goes through textContent only.
    for (const char* sink : {"innerhtml", "outerhtml", "insertadjacenthtml", "document.write", "eval(", "new function",
                             "settimeout('", "settimeout(\"", "createcontextualfragment", "domparser", "srcdoc"}) {
        CHECK_MSG(!contains(l, sink), std::string("UI contains HTML sink: ") + sink);
    }
    CHECK(count_of(l, "<script") == 1 && contains(l, "<script>\n"));
    CHECK(count_of(l, "<style") == 1);
    CHECK(contains(html, "textContent") && contains(html, "t.ans.textContent = parts.answer"));
    CHECK(contains(html, "t.text += String(j.text"));
    // Required controls and telemetry.
    for (const char* need : {"127.0.0.1 only &bull; Zero logging", "id=\"pill-model\"", "id=\"pill-profile\"",
                             "id=\"pill-state\"", "Unloaded (idle)", "'Loaded '", "el('details', 'reasoning')",
                             "'reasoning'", "</think>", "id=\"think\"", "Thinking", "System prompt", "id=\"system\"",
                             ">Send<", ">Stop<", ">Reset<", ">Unload GPU<", "'Escape'", "metaKey", "ctrlKey",
                             "prefill <b id=\"t-prefill\">", "decode <b id=\"t-decode\">", "GPU resident",
                             "NVMe Engram", "id=\"t-rows\"", "id=\"t-emb\"", "id=\"t-ctx\"", "id=\"t-idle\"",
                             "'/api/chat'", "'/api/stop'", "'/api/reset'", "'/api/unload'", "'/health'",
                             "getReader()", "event:", "data:", "rel=\"icon\" href=\"data:,\""}) {
        CHECK_MSG(contains(html, need), std::string("UI lacks: ") + need);
    }
    CHECK(contains(html, "<meta charset=\"utf-8\">") && contains(html, "name=\"referrer\" content=\"no-referrer\""));
}

static void test_host_origin() {
    const uint16_t p = 8484;
    for (const char* ok : {"127.0.0.1", "127.0.0.1:8484", "localhost", "localhost:8484", "LOCALHOST:8484",
                           "LocalHost", " localhost:8484 ", "\t127.0.0.1:8484"}) {
        CHECK_MSG(http_host_allowed(ok, p), ok);
    }
    for (const char* bad : {"", "evil.example", "evil.example:8484", "127.0.0.1:8485", "127.0.0.1:", "localhost:",
                            "localhost:08484", "localhost:+8484", "localhost:8484:1", "127.0.0.1.evil.example",
                            "localhost.evil.example", "localhost.", "[::1]:8484", "[::1]", "0.0.0.0:8484",
                            "127.0.0.2:8484", "127.1:8484", "2130706433", "localhost:84840", "local host",
                            "127.0.0.1:8484 x", "user@localhost:8484"}) {
        CHECK_MSG(!http_host_allowed(bad, p), bad);
    }
    for (const char* ok : {"http://127.0.0.1:8484", "http://localhost:8484", "HTTP://LOCALHOST:8484", " http://localhost:8484"}) {
        CHECK_MSG(http_origin_allowed(ok, p), ok);
    }
    for (const char* bad : {"", "null", "https://127.0.0.1:8484", "http://127.0.0.1", "http://localhost",
                            "http://127.0.0.1:8485", "http://evil.example", "https://evil.example",
                            "http://localhost:8484/", "http://localhost.evil:8484", "http://127.0.0.1:8484.evil",
                            "http://evil.example#http://localhost:8484", "file://", "http://[::1]:8484",
                            "http://0.0.0.0:8484", "http://user@localhost:8484"}) {
        CHECK_MSG(!http_origin_allowed(bad, p), bad);
    }
    // Default port: browsers omit :80 from Origin.
    CHECK(http_origin_allowed("http://localhost", 80) && http_host_allowed("localhost:80", 80));
}

// ===========================================================================
// 4. Loopback HTTP client helpers
// ===========================================================================
struct HttpResp {
    int status = 0;
    std::map<std::string, std::string> headers;  // lower-cased names
    std::string body;
    std::string raw;
    std::string header(const std::string& k) const {
        auto it = headers.find(k);
        return it == headers.end() ? std::string() : it->second;
    }
    bool has(const std::string& k) const { return headers.count(k) != 0; }
};

static int connect_port(uint16_t port, int timeout_ms = 20000) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static bool send_str(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

static std::string recv_all(int fd) {
    std::string s;
    char buf[8192];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        s.append(buf, static_cast<size_t>(n));
    }
    return s;
}

static HttpResp parse_resp(const std::string& raw) {
    HttpResp r;
    r.raw = raw;
    const size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos || raw.compare(0, 9, "HTTP/1.1 ") != 0) return r;
    r.status = std::atoi(raw.c_str() + 9);
    size_t pos = raw.find("\r\n") + 2;
    while (pos < he) {
        const size_t e = raw.find("\r\n", pos);
        const std::string line = raw.substr(pos, e - pos);
        const size_t c = line.find(':');
        if (c != std::string::npos) {
            std::string v = line.substr(c + 1);
            while (!v.empty() && v[0] == ' ') v.erase(0, 1);
            r.headers[lower(line.substr(0, c))] = v;
        }
        pos = e + 2;
    }
    r.body = raw.substr(he + 4);
    return r;
}

static HttpResp http_raw(uint16_t port, const std::string& request) {
    const int fd = connect_port(port);
    if (fd < 0) return HttpResp();
    send_str(fd, request);
    const std::string raw = recv_all(fd);
    ::close(fd);
    return parse_resp(raw);
}

static std::string build_req(uint16_t port, const std::string& method, const std::string& path, const std::string& body,
                             const std::vector<std::string>& extra, bool host = true) {
    std::string r = method + " " + path + " HTTP/1.1\r\n";
    if (host) r += "Host: 127.0.0.1:" + std::to_string(port) + "\r\n";
    for (const auto& h : extra) r += h + "\r\n";
    if (!body.empty()) {
        bool has_ct = false;
        for (const auto& h : extra) has_ct = has_ct || lower(h).rfind("content-type:", 0) == 0;
        if (!has_ct) r += "Content-Type: application/json\r\n";
        r += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    r += "\r\n" + body;
    return r;
}

static HttpResp http(uint16_t port, const std::string& method, const std::string& path, const std::string& body = "",
                     const std::vector<std::string>& extra = {}, bool host = true) {
    return http_raw(port, build_req(port, method, path, body, extra, host));
}

static json::Value body_json(const HttpResp& r) {
    json::Value v;
    json::parse(r.body, &v, nullptr);
    return v;
}

struct SseEvent {
    std::string event;
    std::string data;
    json::Value json;
};

static std::vector<SseEvent> parse_sse(const std::string& body) {
    std::vector<SseEvent> out;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t e = body.find("\n\n", pos);
        if (e == std::string::npos) e = body.size();
        const std::string block = body.substr(pos, e - pos);
        pos = e + 2;
        if (block.empty()) continue;
        SseEvent ev;
        ev.event = "message";
        size_t lp = 0;
        while (lp <= block.size()) {
            size_t le = block.find('\n', lp);
            if (le == std::string::npos) le = block.size();
            const std::string line = block.substr(lp, le - lp);
            if (line.rfind("event: ", 0) == 0) ev.event = line.substr(7);
            if (line.rfind("data: ", 0) == 0) ev.data += line.substr(6);
            lp = le + 1;
        }
        json::parse(ev.data, &ev.json, nullptr);
        out.push_back(ev);
    }
    return out;
}

static std::string from_hex(const std::string& h) {
    std::string out;
    auto nib = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (size_t i = 0; i + 1 < h.size(); i += 2) out.push_back(static_cast<char>(nib(h[i]) * 16 + nib(h[i + 1])));
    return out;
}

// The U+FFFD-substituted form a JSON transport carries for arbitrary bytes.
static std::string sanitize(const std::string& raw) {
    std::string q;
    json::escape_string(raw, &q);
    json::Value v;
    json::parse(q, &v, nullptr);
    return v.as_string();
}

struct ChatOut {
    int status = 0;
    int raw_hex_events = 0;
    bool text_consistent = true;
    std::string text;
    std::vector<SseEvent> events;
    json::Value done, status_ev, error;
    HttpResp resp;
};

static ChatOut chat(uint16_t port, const std::string& body_json_text) {
    ChatOut c;
    c.resp = http(port, "POST", "/api/chat", body_json_text);
    c.status = c.resp.status;
    if (c.status != 200) {
        c.error = body_json(c.resp);
        return c;
    }
    c.events = parse_sse(c.resp.body);
    for (const auto& e : c.events) {
        if (e.event == "token") {
            const json::Value* hex = e.json.find("raw_hex");
            const json::Value* txt = e.json.find("text");
            if (hex && hex->is_string()) {
                const std::string raw = from_hex(hex->as_string());
                c.text += raw;
                c.raw_hex_events++;
                // The JSON-safe text is exactly the U+FFFD-sanitized form of the raw bytes.
                c.text_consistent = c.text_consistent && txt && txt->as_string() == sanitize(raw);
            } else if (txt) {
                c.text_consistent = c.text_consistent && json::is_valid_utf8(txt->as_string());
                c.text += txt->as_string();
            }
        }
        if (e.event == "done") c.done = e.json;
        if (e.event == "status") c.status_ev = e.json;
        if (e.event == "error") c.error = e.json;
    }
    return c;
}

static std::string chat_body(const std::string& msg, uint32_t max_tokens, bool reset = false,
                             const std::string& extra = "") {
    std::string s;
    json::escape_string(msg, &s);
    return "{\"message\":" + s + ",\"think\":false,\"temperature\":0,\"max_tokens\":" + std::to_string(max_tokens) +
           (reset ? ",\"reset\":true" : "") + extra + "}";
}

static json::Value health(uint16_t port) { return body_json(http(port, "GET", "/health")); }

static uint64_t hnum(const json::Value& h, const char* k) {
    uint64_t u = 0;
    const json::Value* v = h.find(k);
    if (v) v->as_u64(&u);
    return u;
}

static bool hbool(const json::Value& h, const char* k) {
    const json::Value* v = h.find(k);
    return v && v->is_bool() && v->as_bool();
}

// In-process greedy generation (the server must reproduce it byte for byte).
static std::string greedy_text(const std::vector<EncodeSegment>& prompt, uint32_t max_tokens, uint32_t max_ctx = 160) {
    Qwen4Engine eng;
    std::string err;
    EngineOptions eo;
    eo.max_ctx = max_ctx;
    if (!eng.load(g_model, eo, &err)) return "<load failed: " + err + ">";
    Tokenizer tok;
    if (!tok.load(eng.model(), &err)) return "<tok failed>";
    std::vector<int32_t> ids;
    encode_chat_segments(tok, prompt, &ids, &err);
    std::vector<float> logits;
    if (!eng.forward(ids, &logits, &err)) return "<forward failed: " + err + ">";
    const std::vector<int32_t> stops = {tok.eos_id(), tok.token_id("<|im_end|>"), tok.token_id("<|endoftext|>")};
    std::string text;
    Utf8Stream utf8;
    for (uint32_t i = 0; i < max_tokens; ++i) {
        const int32_t id = greedy_argmax(logits);
        if (std::find(stops.begin(), stops.end(), id) != stops.end()) break;
        std::string piece;
        tok.decode_piece(id, &piece, &err);
        text += utf8.push(piece);
        if (i + 1 == max_tokens) break;
        if (!eng.forward({&id, 1}, &logits, &err)) return "<decode failed>";
    }
    return text + utf8.finish();
}

static std::vector<EncodeSegment> fmt_user(const std::string& msg, bool think, const std::string& system = "",
                                          std::vector<std::string> parts = {}) {
    std::vector<ChatMessage> m;
    if (!system.empty()) m.push_back({"system", system});
    m.push_back({"user", msg});
    m.back().content_parts = std::move(parts);
    std::vector<EncodeSegment> t;
    ChatFormatOptions opt;
    opt.enable_thinking = think;
    format_chat_segments(m, {}, opt, &t, nullptr);
    return t;
}

// Operational log collector shared by every in-process server.
struct LogSink {
    std::mutex mu;
    std::string all;
    void add(const std::string& line) {
        std::lock_guard<std::mutex> lk(mu);
        all += line + "\n";
    }
    std::string get() {
        std::lock_guard<std::mutex> lk(mu);
        return all;
    }
};
static LogSink g_log;

static ServerOptions base_opts(uint32_t max_ctx = 160) {
    ServerOptions o;
    o.model_path = g_model;
    o.port = 0;
    o.engine.max_ctx = max_ctx;
    o.io_timeout_ms = 5000;
    o.log = [](const std::string& line) { g_log.add(line); };
    return o;
}

// Captures fd 2 for the live tests (proves no prompt text reaches stderr).
struct StderrCapture {
    int saved = -1, rd = -1;
    std::thread reader;
    std::mutex mu;
    std::string data;
    void begin() {
        std::fflush(stderr);
        int p[2];
        if (::pipe(p) != 0) return;
        ::fcntl(p[0], F_SETFD, FD_CLOEXEC);
        saved = ::dup(2);
        ::fcntl(saved, F_SETFD, FD_CLOEXEC);
        ::dup2(p[1], 2);
        ::close(p[1]);
        rd = p[0];
        reader = std::thread([this] {
            char buf[4096];
            ssize_t n;
            while ((n = ::read(rd, buf, sizeof(buf))) > 0) {
                std::lock_guard<std::mutex> lk(mu);
                data.append(buf, static_cast<size_t>(n));
            }
        });
    }
    std::string end() {
        if (saved < 0) return std::string();
        std::fflush(stderr);
        ::dup2(saved, 2);
        ::close(saved);
        saved = -1;
        reader.join();
        ::close(rd);
        std::lock_guard<std::mutex> lk(mu);
        return data;
    }
};

static const char* kCanary = "CANARY-q4m-7f3a9c51-private-prompt-text";

// ===========================================================================
// 5. Live loopback integration tests
// ===========================================================================
static std::string g_turn1;  // greedy reply to "hello" (no think, 5 tokens)

static void test_serve_ui_health() {
    Server srv(base_opts());
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    CHECK(port != 0 && srv.running() && srv.loaded() && srv.gpu_resident_bytes() > 0);
    HttpResp r = http(port, "GET", "/");
    CHECK(r.status == 200);
    CHECK(r.header("content-type") == "text/html; charset=utf-8");
    CHECK_MSG(r.header("content-security-policy") ==
                  "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
                  "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'",
              r.header("content-security-policy"));
    CHECK(r.header("x-content-type-options") == "nosniff");
    CHECK(r.header("cache-control") == "no-store");
    CHECK(r.header("connection") == "close");
    CHECK(!r.has("access-control-allow-origin"));
    CHECK(r.body == std::string(private_chat_html()));
    CHECK(std::stoul(r.header("content-length")) == r.body.size());
    // localhost Host + query string are fine.
    r = http(port, "GET", "/?x=1", "", {"Host: localhost:" + std::to_string(port)}, false);
    CHECK(r.status == 200);

    r = http(port, "GET", "/health");
    CHECK(r.status == 200 && r.header("content-type") == "application/json");
    CHECK(r.header("cache-control") == "no-store" && r.header("x-content-type-options") == "nosniff");
    CHECK(!r.has("access-control-allow-origin"));
    json::Value h = body_json(r);
    CHECK(h.is_object());
    for (const char* k : {"ok", "loaded", "busy"}) CHECK_MSG(h.find(k) && h.find(k)->is_bool(), k);
    for (const char* k : {"model", "device", "profile"}) CHECK_MSG(h.find(k) && h.find(k)->is_string(), k);
    for (const char* k : {"gpu_resident_bytes", "max_gpu_bytes", "min_free_ram_bytes", "engram_rows_read",
                          "engram_bytes_read", "n_past", "max_ctx", "idle_unload_sec", "idle_seconds"}) {
        CHECK_MSG(h.find(k) && h.find(k)->is_number(), k);
    }
    CHECK(hbool(h, "ok") && hbool(h, "loaded") && !hbool(h, "busy"));
    CHECK(h.find("model")->as_string() == "synth_merged.gguf");
    CHECK(!h.find("device")->as_string().empty());
    CHECK(h.find("profile")->as_string() == "custom");
    CHECK(hnum(h, "gpu_resident_bytes") == srv.gpu_resident_bytes() && hnum(h, "gpu_resident_bytes") > 0);
    CHECK(hnum(h, "max_ctx") == 160 && hnum(h, "n_past") == 0 && hnum(h, "idle_unload_sec") == 0);
    CHECK(h.find("bind")->as_string() == "127.0.0.1" && hnum(h, "port") == port);
    srv.stop();
    CHECK(!srv.running() && !srv.loaded() && srv.gpu_resident_bytes() == 0);
    CHECK(connect_port(port, 500) < 0);  // listener closed
    srv.stop();                            // idempotent
}

static void test_serve_chat_parity() {
    ensure_model();
    g_turn1 = greedy_text(fmt_user("hello", false), 5);
    CHECK_MSG(!g_turn1.empty(), "greedy reference produced no text");
    Server srv(base_opts());
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();

    ChatOut t1 = chat(port, chat_body("hello", 5));
    CHECK_MSG(t1.status == 200, t1.resp.raw);
    CHECK(t1.resp.header("content-type") == "text/event-stream; charset=utf-8");
    CHECK(t1.resp.header("cache-control") == "no-store" && !t1.resp.has("access-control-allow-origin"));
    CHECK(!t1.events.empty() && t1.events.front().event == "status" && t1.events.back().event == "done");
    CHECK_MSG(t1.text == g_turn1, "SSE greedy output differs from in-process greedy: [" + t1.text + "] vs [" + g_turn1 + "]");
    CHECK(t1.text_consistent);
    std::printf("    greedy parity: %zu bytes, valid UTF-8 %s, %d raw_hex token event(s)\n", g_turn1.size(),
                json::is_valid_utf8(g_turn1) ? "yes" : "no", t1.raw_hex_events);
    CHECK(t1.status_ev.find("prompt_tokens") && hnum(t1.status_ev, "prompt_tokens") > 0 && !hbool(t1.status_ev, "auto_reset"));
    CHECK(t1.done.find("finish") && t1.done.find("prefill_tps") && t1.done.find("decode_tps"));
    CHECK(hnum(t1.done, "max_ctx") == 160 && hnum(t1.done, "gpu_resident_bytes") > 0 && hnum(t1.done, "engram_rows_read") > 0);
    json::Value h1 = health(port);
    const uint64_t n1 = hnum(h1, "n_past");
    CHECK(n1 > 0 && n1 == hnum(t1.done, "n_past") && hnum(h1, "engram_rows_read") > 0 && hnum(h1, "engram_bytes_read") > 0);

    // Turn 2 continues the KV / GDN / PLE state (same as the CLI --chat REPL).
    ChatOut t2 = chat(port, chat_body("world", 5));
    CHECK(t2.status == 200 && t2.done.is_object());
    const uint64_t n2 = hnum(health(port), "n_past");
    CHECK(n2 > n1);
    if (!g_bin.empty()) {
        const std::string in = tmp_path("chat_in.txt");
        const std::string script = "hello\nworld\n/exit\n";
        write_file(in, std::vector<uint8_t>(script.begin(), script.end()));
        std::string out, eout;
        const int rc = run_cmd("'" + g_bin + "' --model '" + g_model + "' --max-ctx 160 --chat --no-think --temp 0 --max-tokens 5 < '" + in + "'", &out, &eout);
        (void)rc;
        CHECK_MSG(out == t1.text + "\n" + t2.text + "\n",
                  "server multi-turn differs from CLI --chat: [" + out + "] vs [" + t1.text + "\\n" + t2.text + "]");
    }
    // /api/reset then turn 1 reproduces identically.
    HttpResp r = http(port, "POST", "/api/reset", "{}");
    CHECK(r.status == 200 && r.body == "{\"ok\":true,\"n_past\":0}");
    CHECK(hnum(health(port), "n_past") == 0);
    ChatOut t1b = chat(port, chat_body("hello", 5));
    CHECK(t1b.status == 200 && t1b.text == t1.text);
    // reset:true in the request does the same without a separate call.
    ChatOut t1c = chat(port, chat_body("hello", 5, true));
    CHECK(t1c.status == 200 && t1c.text == t1.text);
    // Changing the system prompt starts a fresh conversation with it.
    ChatOut ts = chat(port, chat_body("hello", 4, false, ",\"system\":\"be brief\""));
    CHECK(ts.status == 200 && ts.text == greedy_text(fmt_user("hello", false, "be brief"), 4));
    // Bodyless reset works too (curl -X POST).
    r = http_raw(port, "POST /api/reset HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(r.status == 200);
    // Validation errors are 400 JSON (no SSE), and leave the server usable.
    for (const char* bad : {"{}", "{\"message\":\"\"}", "{\"message\":5}", "{\"message\":\"x\",\"think\":\"yes\"}",
                            "{\"message\":\"x\",\"temperature\":-1}", "{\"message\":\"x\",\"top_p\":0}",
                            "{\"message\":\"x\",\"max_tokens\":1.5}", "{\"message\":\"x\",\"max_tokens\":-1}",
                            "{\"message\":\"x\",\"seed\":\"7\"}", "{\"message\":\"x\",\"system\":[]}", "[]", "\"x\""}) {
        HttpResp b = http(port, "POST", "/api/chat", bad);
        CHECK_MSG(b.status == 400 && body_json(b).find("error"), std::string(bad) + " -> " + std::to_string(b.status));
    }
    srv.stop();
}

static void test_serve_ctx_full() {
    // max_ctx 80: turn 2 no longer fits, so the conversation is reset and the
    // turn retried (matches the CLI); a lone oversized message is a 400.
    Server srv(base_opts(80));
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    ChatOut a = chat(port, chat_body("hello world", 4));
    ChatOut b = chat(port, chat_body("hello", 4));
    CHECK(a.status == 200 && b.status == 200);
    CHECK(a.text == greedy_text(fmt_user("hello world", false), 4, 80));
    CHECK(hbool(b.status_ev, "auto_reset") && hbool(b.done, "auto_reset"));
    CHECK(b.text == greedy_text(fmt_user("hello", false), 4, 80));
    CHECK(contains(g_log.get(), "context full; conversation reset"));
    std::string longmsg;
    for (int k = 0; k < 60; ++k) longmsg += "x ";
    ChatOut c = chat(port, chat_body(longmsg, 4));
    CHECK(c.status == 400 && c.error.find("error") && contains(c.error.find("error")->as_string(), "exceeds max_ctx"));
    ChatOut d = chat(port, chat_body("hello", 4));
    CHECK(d.status == 200 && d.text == b.text);
    srv.stop();
}

static void test_serve_unload_reload() {
    Server srv(base_opts());
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    CHECK(hnum(health(port), "gpu_resident_bytes") > 0);
    HttpResp r = http(port, "POST", "/api/unload", "{}");
    CHECK_MSG(r.status == 200 && r.body == "{\"ok\":true,\"loaded\":false,\"gpu_resident_bytes\":0}", r.body);
    json::Value h = health(port);
    CHECK(!hbool(h, "loaded") && hnum(h, "gpu_resident_bytes") == 0 && hnum(h, "n_past") == 0);
    CHECK(!srv.loaded() && srv.gpu_resident_bytes() == 0);
    CHECK(contains(g_log.get(), "unload: explicit /api/unload (gpu resident now 0.0 MB)"));
    // Unload when already unloaded is harmless; reset while unloaded too.
    CHECK(http(port, "POST", "/api/unload", "{}").status == 200);
    CHECK(http(port, "POST", "/api/reset", "{}").status == 200);
    ChatOut c = chat(port, chat_body("hello", 5));
    CHECK(c.status == 200 && c.text == g_turn1 && hbool(c.status_ev, "reloaded"));
    h = health(port);
    CHECK(hbool(h, "loaded") && hnum(h, "gpu_resident_bytes") > 0);
    srv.stop();
}

static void test_serve_idle_watchdog() {
    ServerOptions o = base_opts();
    o.idle_unload_sec = 1;
    Server srv(o);
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    CHECK(srv.loaded());
    // /health polling must not count as activity.
    bool unloaded = false;
    const auto t0 = Clock::now();
    while (ms_since(t0) < 6000) {
        json::Value h = health(port);
        if (!hbool(h, "loaded")) {
            unloaded = hnum(h, "gpu_resident_bytes") == 0;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const double took = ms_since(t0);
    CHECK_MSG(unloaded, "watchdog did not unload within 6 s");
    CHECK_MSG(took >= 900 && took < 3000, "idle unload after " + std::to_string(took) + " ms (want ~1000)");
    CHECK(contains(g_log.get(), "unload: idle for 1 s (gpu resident now 0.0 MB)"));
    ChatOut c = chat(port, chat_body("hello", 5));
    CHECK(c.status == 200 && c.text == g_turn1 && hbool(c.status_ev, "reloaded"));
    CHECK(srv.loaded());
    // ... and it idles out again after the reload.
    const auto t1 = Clock::now();
    while (srv.loaded() && ms_since(t1) < 6000) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!srv.loaded() && srv.gpu_resident_bytes() == 0);
    const auto ts = Clock::now();
    srv.stop();
    CHECK_MSG(ms_since(ts) < 1500, "stop() took " + std::to_string(ms_since(ts)) + " ms");

    // A long idle timeout must not delay stop(): the watchdog wakes at once.
    o.idle_unload_sec = 120;
    Server slow(o);
    CHECK_MSG(slow.start(&err), err);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto ts2 = Clock::now();
    slow.stop();
    CHECK_MSG(ms_since(ts2) < 1500, "stop() with idle_unload_sec=120 took " + std::to_string(ms_since(ts2)) + " ms");
}

static void test_serve_ram_floor() {
    ServerOptions o = base_opts();
    o.lazy_load = true;
    o.engine.min_free_ram_bytes = 1ull << 50;  // 1 PiB: no host can satisfy it
    o.profile = "studio";
    Server srv(o);
    std::string err;
    CHECK_MSG(srv.start(&err), err);  // lazy: starts cleanly with zero GPU bytes
    const uint16_t port = srv.bound_port();
    json::Value h = health(port);
    CHECK(!hbool(h, "loaded") && hnum(h, "gpu_resident_bytes") == 0 && hbool(h, "lazy_load"));
    CHECK(hnum(h, "min_free_ram_bytes") == (1ull << 50) && h.find("profile")->as_string() == "studio");
    ChatOut c = chat(port, chat_body("hello", 5));
    CHECK_MSG(c.status == 503, c.resp.raw);
    CHECK(c.resp.header("content-type") == "application/json");
    CHECK(c.error.find("error") && contains(c.error.find("error")->as_string(), "min_free_ram_bytes"));
    HttpResp r = http(port, "POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    CHECK(r.status == 503 && contains(r.body, "min_free_ram_bytes"));
    h = health(port);
    CHECK(!hbool(h, "loaded") && !hbool(h, "busy") && hnum(h, "gpu_resident_bytes") == 0);
    CHECK(!srv.loaded() && srv.gpu_resident_bytes() == 0);
    // An eager start under the same floor fails loudly instead.
    ServerOptions eager = o;
    eager.lazy_load = false;
    Server bad(eager);
    std::string e2;
    CHECK(!bad.start(&e2) && contains(e2, "min_free_ram_bytes"));
    srv.stop();
}

static void test_serve_security() {
    ServerOptions o = base_opts();
    o.lazy_load = true;          // none of these may ever reach the engine
    o.io_timeout_ms = 400;       // slow-loris bound
    o.max_body_bytes = 4096;
    Server srv(o);
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    const std::string P = std::to_string(port);
    const std::string chat_ok = chat_body("hello", 2);

    auto expect = [&](const HttpResp& r, int code, const std::string& what) {
        CHECK_MSG(r.status == code, what + " -> " + std::to_string(r.status) + " " + r.raw.substr(0, 200));
        CHECK_MSG(!r.has("access-control-allow-origin"), what);
        if (code >= 400 && code != 405) CHECK_MSG(body_json(r).find("error"), what);
    };
    // DNS rebinding / CSRF.
    expect(http(port, "POST", "/api/chat", chat_ok, {"Origin: https://evil.example"}), 403, "evil Origin");
    expect(http(port, "POST", "/api/unload", "{}", {"Origin: null"}), 403, "null Origin");
    expect(http(port, "POST", "/api/stop", "{}", {"Origin: http://127.0.0.1:1"}), 403, "wrong-port Origin");
    expect(http(port, "POST", "/api/reset", "{}", {"Origin: http://localhost:" + P}), 200, "localhost Origin");
    expect(http(port, "POST", "/api/reset", "{}", {"Origin: http://127.0.0.1:" + P}), 200, "127.0.0.1 Origin");
    expect(http(port, "GET", "/", "", {"Host: evil.example"}, false), 403, "evil Host");
    expect(http(port, "GET", "/health", "", {"Host: evil.example:" + P}, false), 403, "evil Host:port");
    expect(http(port, "GET", "/health", "", {"Host: 127.0.0.1:1"}, false), 403, "wrong-port Host");
    expect(http(port, "GET", "/health", "", {"Host: localhost:" + P}, false), 200, "localhost Host");
    expect(http(port, "GET", "/health", "", {"Origin: https://evil.example"}), 403, "evil Origin on GET");
    expect(http_raw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + P + "\r\nHost: evil.example\r\n\r\n"), 400,
           "duplicate Host");
    // Protocol errors.
    expect(http(port, "POST", "/api/chat", "", {"Content-Length: 4097"}), 413, "oversized body");
    expect(http(port, "POST", "/api/chat", std::string(5000, ' ')), 413, "oversized body (sent)");
    expect(http(port, "POST", "/api/chat", "{\"message\":"), 400, "bad JSON");
    expect(http(port, "POST", "/api/chat", "{\"message\":\"x\",}"), 400, "trailing comma");
    expect(http(port, "POST", "/api/chat", chat_ok, {"Content-Type: text/plain"}), 415, "text/plain body");
    expect(http(port, "POST", "/api/chat", chat_ok, {"Content-Type: application/x-www-form-urlencoded"}), 415, "form body");
    expect(http(port, "GET", "/nope"), 404, "unknown route");
    expect(http(port, "GET", "/api/chat/"), 404, "trailing slash route");
    expect(http(port, "POST", "/v1/models", "{}"), 404, "unknown v1 route");
    HttpResp m = http(port, "GET", "/api/chat");
    expect(m, 405, "GET /api/chat");
    CHECK(m.header("allow") == "POST");
    m = http(port, "POST", "/health", "{}");
    expect(m, 405, "POST /health");
    CHECK(m.header("allow") == "GET");
    expect(http(port, "OPTIONS", "/api/chat"), 405, "CORS preflight");
    expect(http(port, "DELETE", "/"), 405, "DELETE /");
    expect(http_raw(port, "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
           501, "chunked body");
    expect(http_raw(port, "GARBAGE\r\n\r\n"), 400, "garbage request line");
    expect(http_raw(port, "get / HTTP/1.1\r\n\r\n"), 400, "lower-case method");
    expect(http_raw(port, "GET http://evil.example/ HTTP/1.1\r\n\r\n"), 400, "absolute-form target");
    expect(http_raw(port, "GET / HTTP/2.0\r\n\r\n"), 505, "HTTP/2.0");
    expect(http_raw(port, "GET / HTTP/1.1\r\nX-A: 1\r\n folded\r\n\r\n"), 400, "obs-fold");
    expect(http_raw(port, "GET / HTTP/1.1\r\nBad Name: 1\r\n\r\n"), 400, "bad header name");
    expect(http_raw(port, "POST /api/reset HTTP/1.1\r\nContent-Length: -1\r\n\r\n"), 400, "negative Content-Length");
    expect(http_raw(port, "POST /api/reset HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\nContent-Type: application/json\r\n\r\n{"), 400,
           "duplicate Content-Length");
    expect(http_raw(port, "GET / HTTP/1.1\r\nX-Big: " + std::string(20000, 'a') + "\r\n\r\n"), 431, "huge header");
    expect(http_raw(port, "GET / HTTP/1.0\r\n\r\n"), 200, "HTTP/1.0 without Host");
    // Slow-loris: half a header, then silence -> 408 within the I/O deadline.
    {
        const int fd = connect_port(port);
        const auto t0 = Clock::now();
        send_str(fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n");
        const HttpResp r = parse_resp(recv_all(fd));
        ::close(fd);
        CHECK_MSG(r.status == 408 && ms_since(t0) < 2000, std::to_string(r.status) + " after " + std::to_string(ms_since(t0)));
    }
    // Body shorter than Content-Length -> 408 (no hang).
    {
        const int fd = connect_port(port);
        const auto t0 = Clock::now();
        send_str(fd, "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"mess");
        const HttpResp r = parse_resp(recv_all(fd));
        ::close(fd);
        CHECK_MSG(r.status == 408 && ms_since(t0) < 2000, std::to_string(r.status));
    }
    // A client that connects and leaves, or sends nothing, never wedges the server.
    for (int k = 0; k < 8; ++k) {
        const int fd = connect_port(port);
        if (fd >= 0) ::close(fd);
    }
    // Partial reads: the request trickles in byte by byte (well inside the deadline).
    {
        const int fd = connect_port(port);
        const std::string req = build_req(port, "POST", "/api/reset", "{}", {});
        for (char ch : req) {
            send_str(fd, std::string(1, ch));
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        const HttpResp r = parse_resp(recv_all(fd));
        ::close(fd);
        CHECK_MSG(r.status == 200, r.raw.substr(0, 120));
    }
    // Expect: 100-continue is answered before the body.
    {
        const int fd = connect_port(port);
        send_str(fd, "POST /api/reset HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\n"
                     "Expect: 100-continue\r\n\r\n");
        char buf[64] = {0};
        const ssize_t n = ::recv(fd, buf, sizeof(buf) - 1, 0);
        CHECK(n > 0 && std::string(buf).rfind("HTTP/1.1 100 Continue\r\n\r\n", 0) == 0);
        send_str(fd, "{}");
        const HttpResp r = parse_resp(recv_all(fd));
        ::close(fd);
        CHECK(r.status == 200);
    }
    // Nothing above reached the engine.
    json::Value h = health(port);
    CHECK(!hbool(h, "loaded") && hnum(h, "gpu_resident_bytes") == 0 && !hbool(h, "busy"));

    // Loopback only: the port is unreachable through every non-loopback IPv4 address.
    ifaddrs* ifs = nullptr;
    int probed = 0;
    if (::getifaddrs(&ifs) == 0) {
        for (ifaddrs* i = ifs; i; i = i->ifa_next) {
            if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || (i->ifa_flags & IFF_LOOPBACK)) continue;
            sockaddr_in a = *reinterpret_cast<sockaddr_in*>(i->ifa_addr);
            if ((ntohl(a.sin_addr.s_addr) >> 24) == 127) continue;
            a.sin_port = htons(port);
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            const int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
            const bool connected = ::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0;
            ::close(fd);
            char ip[INET_ADDRSTRLEN] = {0};
            ::inet_ntop(AF_INET, &a.sin_addr, ip, sizeof(ip));
            CHECK_MSG(!connected, std::string("server reachable via non-loopback ") + ip);
            ++probed;
        }
        ::freeifaddrs(ifs);
    }
    std::printf("    loopback-only bind: %d non-loopback IPv4 address(es) probed, all refused\n", probed);
    srv.stop();
}

// Blocks the generation thread at the first streamed token until released,
// so concurrency checks run against a deterministic in-flight generation.
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool armed = false, entered = false, released = false;
    void arm() {
        std::lock_guard<std::mutex> lk(m);
        armed = true;
        entered = released = false;
    }
    void hook() {
        std::unique_lock<std::mutex> lk(m);
        if (!armed) return;
        armed = false;
        entered = true;
        cv.notify_all();
        cv.wait_for(lk, std::chrono::seconds(15), [&] { return released; });
    }
    bool wait_entered() {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(15), [&] { return entered; });
    }
    void release() {
        std::lock_guard<std::mutex> lk(m);
        released = true;
        cv.notify_all();
    }
};
static Gate g_gate;

static void test_serve_concurrency() {
    ServerOptions o = base_opts(256);
    o.on_token_step = [](uint32_t) { g_gate.hook(); };
    Server srv(o);
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();

    // 1. In-flight generation: single-flight 409s; /health, / and /api/stop answer at once.
    g_gate.arm();
    ChatOut first;
    std::thread th([&] { first = chat(port, chat_body("hello", 40, true)); });
    CHECK_MSG(g_gate.wait_entered(), "generation never reached the first token");
    auto t0 = Clock::now();
    HttpResp hr = http(port, "GET", "/health");
    const double health_ms = ms_since(t0);
    CHECK(hr.status == 200 && hbool(body_json(hr), "busy") && hbool(body_json(hr), "loaded"));
    CHECK_MSG(health_ms < 1000, "/health took " + std::to_string(health_ms) + " ms during generation");
    t0 = Clock::now();
    CHECK(http(port, "GET", "/").status == 200 && ms_since(t0) < 1000);
    HttpResp c2 = http(port, "POST", "/api/chat", chat_body("again", 3));
    CHECK(c2.status == 409 && contains(c2.body, "in progress"));
    CHECK(http(port, "POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}").status == 409);
    CHECK(http(port, "POST", "/api/reset", "{}").status == 409);
    CHECK(http(port, "POST", "/api/unload", "{}").status == 409);
    CHECK(srv.busy() && srv.loaded());
    t0 = Clock::now();
    HttpResp st = http(port, "POST", "/api/stop", "{}");
    CHECK_MSG(st.status == 200 && st.body == "{\"ok\":true,\"stopping\":true}", st.body);
    CHECK(ms_since(t0) < 1000);
    g_gate.release();
    th.join();
    CHECK_MSG(first.status == 200 && first.done.find("finish") && first.done.find("finish")->as_string() == "cancelled",
              first.resp.raw.substr(0, 400));
    CHECK(hnum(first.done, "completion_tokens") == 1 && !first.text.empty() && g_turn1.rfind(first.text, 0) == 0);
    json::Value h = health(port);
    CHECK(!hbool(h, "busy") && hbool(h, "loaded"));
    // Stop with nothing running.
    CHECK(http(port, "POST", "/api/stop").body == "{\"ok\":true,\"stopping\":false}");
    // The cancelled turn left consistent state: the conversation continues.
    ChatOut next = chat(port, chat_body("world", 3));
    CHECK(next.status == 200 && next.done.is_object() && hnum(next.done, "n_past") > hnum(first.done, "n_past"));

    // 2. Client vanishes mid-stream: no SIGPIPE, generation ends, lock released.
    g_gate.arm();
    std::atomic<int> drop_fd{-1};
    std::thread th2([&] {
        const int fd = connect_port(port);
        drop_fd.store(fd);
        send_str(fd, build_req(port, "POST", "/api/chat", chat_body("hello", 60, true), {}));
    });
    CHECK(g_gate.wait_entered());
    th2.join();
    ::close(drop_fd.load());  // browser tab closed
    g_gate.release();
    bool idle = false;
    t0 = Clock::now();
    while (ms_since(t0) < 5000) {
        if (!hbool(health(port), "busy")) {
            idle = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    CHECK_MSG(idle, "generation still busy 5 s after the client disconnected");
    const std::string lg = g_log.get();
    CHECK(contains(lg, "finish disconnected") || contains(lg, "finish stop") || contains(lg, "finish length"));
    ChatOut after = chat(port, chat_body("hello", 5, true));
    CHECK(after.status == 200 && after.text == g_turn1);

    // 3. stop() during an in-flight generation: cancels, joins, unloads.
    g_gate.arm();
    ChatOut third;
    std::thread th3([&] { third = chat(port, chat_body("hello", 40, true)); });
    CHECK(g_gate.wait_entered());
    std::thread releaser([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        g_gate.release();
    });
    t0 = Clock::now();
    srv.stop();
    CHECK_MSG(ms_since(t0) < 3000, "stop() during generation took " + std::to_string(ms_since(t0)) + " ms");
    releaser.join();
    th3.join();
    CHECK(!srv.running() && srv.gpu_resident_bytes() == 0);
}

static void test_serve_openai() {
    Server srv(base_opts());
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    // Leave a conversation in flight first: the stateless endpoint must not see it.
    CHECK(chat(port, chat_body("world", 4)).status == 200);
    const std::string req =
        "{\"model\":\"anything\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"think\":false,"
        "\"temperature\":0,\"max_tokens\":5";
    HttpResp r = http(port, "POST", "/v1/chat/completions", req + "}");
    CHECK_MSG(r.status == 200 && r.header("content-type") == "application/json", r.raw.substr(0, 300));
    json::Value v = body_json(r);
    CHECK(v.find("object") && v.find("object")->as_string() == "chat.completion");
    CHECK(v.find("id") && v.find("id")->as_string().rfind("chatcmpl-", 0) == 0);
    CHECK(v.find("model") && v.find("model")->as_string() == "synth_merged.gguf" && v.find("created"));
    const json::Value* ch = v.find("choices");
    CHECK(ch && ch->is_array() && ch->size() == 1);
    std::string content;
    if (ch && ch->size() == 1) {
        const json::Value& c0 = ch->as_array()[0];
        const json::Value* msg = c0.find("message");
        CHECK(msg && msg->find("role")->as_string() == "assistant");
        content = msg ? msg->find("content")->as_string() : "";
        const std::string fr = c0.find("finish_reason")->as_string();
        CHECK(fr == "stop" || fr == "length");
    }
    CHECK_MSG(content == sanitize(g_turn1), "v1 content [" + content + "] vs greedy [" + g_turn1 + "]");
    const json::Value* usage = v.find("usage");
    CHECK(usage && hnum(*usage, "prompt_tokens") > 0 &&
          hnum(*usage, "total_tokens") == hnum(*usage, "prompt_tokens") + hnum(*usage, "completion_tokens"));
    // Content-part arrays and a system message are accepted.
    r = http(port, "POST", "/v1/chat/completions",
             "{\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\","
             "\"text\":\"hel\"},{\"type\":\"text\",\"text\":\"lo\"}]}],\"think\":false,\"temperature\":0,\"max_tokens\":4}");
    CHECK(r.status == 200);
    const json::Value v2 = body_json(r);
    CHECK(v2.find("choices") && v2.find("choices")->size() == 1 &&
          v2.find("choices")->as_array()[0].find("message")->find("content")->as_string() ==
              sanitize(greedy_text(fmt_user("", false, "be brief", {"hel", "lo"}), 4)));

    // stream: true -> chat.completion.chunk SSE ending in data: [DONE].
    r = http(port, "POST", "/v1/chat/completions", req + ",\"stream\":true}");
    CHECK(r.status == 200 && r.header("content-type") == "text/event-stream; charset=utf-8");
    CHECK(r.body.size() >= 14 && r.body.compare(r.body.size() - 14, 14, "data: [DONE]\n\n") == 0);
    const auto evs = parse_sse(r.body);
    std::string streamed;
    bool role_first = false, finish_last = false;
    for (size_t k = 0; k < evs.size(); ++k) {
        if (evs[k].data == "[DONE]") continue;
        const json::Value& j = evs[k].json;
        CHECK(j.find("object") && j.find("object")->as_string() == "chat.completion.chunk");
        const json::Value& c0 = j.find("choices")->as_array()[0];
        const json::Value* d = c0.find("delta");
        if (k == 0) role_first = d && d->find("role") && d->find("role")->as_string() == "assistant";
        if (d && d->find("content")) streamed += d->find("content")->as_string();
        if (k + 2 == evs.size()) finish_last = c0.find("finish_reason") && c0.find("finish_reason")->is_string();
    }
    CHECK(role_first && finish_last);
    CHECK_MSG(streamed == sanitize(g_turn1), "streamed [" + streamed + "] vs [" + g_turn1 + "]");
    // The stateless call ended the /api/chat conversation: a plain turn starts fresh.
    ChatOut c = chat(port, chat_body("hello", 5));
    CHECK(c.status == 200 && c.text == g_turn1);
    // Bad requests.
    for (const char* bad : {"{}", "{\"messages\":[]}", "{\"messages\":{}}", "{\"messages\":[{\"content\":\"x\"}]}",
                            "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
                            "{\"messages\":[{\"role\":\"user\",\"content\":null}]}",
                            "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\"}]}]}",
                            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":1}"}) {
        CHECK_MSG(http(port, "POST", "/v1/chat/completions", bad).status == 400, bad);
    }
    srv.stop();
}

static void test_serve_privacy(const std::string& captured_so_far) {
    // Canary text in every prompt-bearing field, on success and error paths.
    Server srv(base_opts(512));
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();
    const std::string canary = kCanary;
    CHECK(chat(port, chat_body(canary + " hello", 3, false, ",\"system\":\"" + canary + " sys\"")).status == 200);
    CHECK(chat(port, chat_body("again " + canary, 3)).status == 200);
    CHECK(http(port, "POST", "/v1/chat/completions",
               "{\"messages\":[{\"role\":\"system\",\"content\":\"" + canary + "\"},{\"role\":\"user\",\"content\":\"" +
                   canary + "\"}],\"max_tokens\":3,\"stream\":true}")
              .status == 200);
    CHECK(http(port, "POST", "/api/chat", "{\"message\":\"" + canary + "\",\"top_p\":7}").status == 400);
    CHECK(http(port, "POST", "/api/chat", "{\"message\":\"" + canary).status == 400);
    srv.stop();
    const std::string lg = g_log.get();
    CHECK(contains(lg, "load: synth_merged.gguf") && contains(lg, "chat: prefill") && contains(lg, "completions: prefill") &&
          contains(lg, "tok/s") && contains(lg, "serve: listening on 127.0.0.1:"));
    CHECK_MSG(!contains(lg, "CANARY"), "prompt text leaked into the server log");
    CHECK_MSG(!contains(captured_so_far, "CANARY"), "prompt text leaked into stderr");
    CHECK(!contains(lg, g_tmpdir));  // operational lines carry the model basename only
}

// --serve end to end: profile + explicit-flag precedence, SIGTERM / SIGINT
// shutdown with exit 0.
static void cli_serve_case(int sig, bool lazy) {
    int ep[2];
    if (::pipe(ep) != 0) {
        CHECK(false);
        return;
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, ep[1], 2);
    posix_spawn_file_actions_addclose(&fa, ep[0]);
    posix_spawn_file_actions_addclose(&fa, ep[1]);
    posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    std::vector<std::string> args = {g_bin, "--max-ctx", "160", "--model", g_model, "--serve", "--profile", "m1-32gb",
                                     "--port", "0", "--ubatch", "16"};
    if (lazy) args.push_back("--lazy-load");
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, g_bin.c_str(), &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    ::close(ep[1]);
    CHECK(rc == 0);
    if (rc != 0) {
        ::close(ep[0]);
        return;
    }
    std::string out;
    auto read_some = [&](int ms) {
        pollfd p{ep[0], POLLIN, 0};
        if (::poll(&p, 1, ms) <= 0) return false;
        char buf[4096];
        const ssize_t n = ::read(ep[0], buf, sizeof(buf));
        if (n <= 0) return false;
        out.append(buf, static_cast<size_t>(n));
        return true;
    };
    const std::string marker = "serve: open http://127.0.0.1:";
    const auto t0 = Clock::now();
    while (!contains(out, marker) && ms_since(t0) < 20000) read_some(200);
    uint16_t port = 0;
    if (const size_t k = out.find(marker); k != std::string::npos) port = static_cast<uint16_t>(std::atoi(out.c_str() + k + marker.size()));
    CHECK_MSG(port != 0, out);
    if (port != 0) {
        const json::Value h = health(port);
        CHECK(h.find("profile") && h.find("profile")->as_string() == "m1-32gb");
        CHECK(hnum(h, "max_ctx") == 160);                       // explicit flag before --profile wins
        CHECK(hnum(h, "max_gpu_bytes") == 20937965568ull);     // profile value
        CHECK(hnum(h, "min_free_ram_bytes") == 2ull << 30);
        CHECK(hnum(h, "idle_unload_sec") == 300);
        CHECK(hbool(h, "loaded") == !lazy);
        if (!lazy) {
            ChatOut c = chat(port, chat_body("hello", 5));
            CHECK(c.status == 200 && c.text == g_turn1);
        }
    }
    ::kill(pid, sig);
    int status = -1;
    bool exited = false;
    const auto t1 = Clock::now();
    while (ms_since(t1) < 10000) {
        read_some(20);
        if (::waitpid(pid, &status, WNOHANG) == pid) {
            exited = true;
            break;
        }
    }
    if (!exited) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
    }
    while (read_some(50)) {
    }
    ::close(ep[0]);
    CHECK_MSG(exited && WIFEXITED(status) && WEXITSTATUS(status) == 0, out);
    CHECK_MSG(contains(out, sig == SIGINT ? "SIGINT received" : "SIGTERM received") && contains(out, "serve: stopped"), out);
    CHECK_MSG(contains(out, "profile: m1-32gb (max_gpu 19.50 GiB, min_free 2.00 GiB, max_ctx 160, ubatch 16, idle_unload 300 s)"), out);
    if (!lazy) CHECK_MSG(contains(out, "unload: shutdown"), out);
    CHECK(!contains(out, "hello"));  // the prompt never reaches the server's stderr
    if (port != 0) CHECK(connect_port(port, 500) < 0);
}

static void test_cli_serve() {
    CHECK_MSG(!g_bin.empty(), "test_slice4 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    cli_serve_case(SIGTERM, false);
    cli_serve_case(SIGINT, true);
}

// ===========================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice4\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice4_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();
        auto cleanup = [] {
            for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
            ::rmdir(g_tmpdir.c_str());
        };

        // Host-only checks (run on every machine, Metal or not).
        run_test("profiles: macbook / m1-32gb / studio + fail closed", test_profiles);
        run_test("cli: --profile precedence (any order) + usage errors", test_cli_flags);
        run_test("json: strict RFC 8259 parser (surrogates, depth, size)", test_json_parse);
        run_test("json: escaping writer + UTF-8 safety + round trip", test_json_write);
        run_test("ui: self-contained, zero external URLs, no HTML sinks", test_ui_audit);
        run_test("http: Host / Origin validation (rebinding, CSRF)", test_host_origin);

        if (!MetalContext::device_available()) {
            std::printf("test_slice4: no Metal device (loopback server checks skipped; %d host checks %s)\n", g_checks,
                        g_failures ? "FAILED" : "passed");
            cleanup();
            return g_failures ? 1 : 0;
        }
        ensure_model();
        StderrCapture cap;
        cap.begin();
        run_test("serve: GET / (CSP, nosniff, no-store) + GET /health", test_serve_ui_health);
        run_test("serve: /api/chat SSE == greedy, multi-turn == CLI, reset", test_serve_chat_parity);
        run_test("serve: context-full auto-reset + oversized turn", test_serve_ctx_full);
        run_test("serve: /api/unload -> 0 GPU bytes, auto-reload", test_serve_unload_reload);
        run_test("serve: idle watchdog unload + reload + prompt stop()", test_serve_idle_watchdog);
        run_test("serve: RAM-floor refusal on lazy reload -> 503", test_serve_ram_floor);
        run_test("serve: 403/404/405/408/413/415/431/501 + loopback only", test_serve_security);
        run_test("serve: 409 single-flight, /health + /api/stop never block", test_serve_concurrency);
        run_test("serve: /v1/chat/completions stream false / true", test_serve_openai);
        run_test("serve: zero prompt logging (canary)", [&] {
            std::string so_far;
            {
                std::lock_guard<std::mutex> lk(cap.mu);
                so_far = cap.data;
            }
            test_serve_privacy(so_far);
        });
        const std::string captured = cap.end();
        run_test("serve: no prompt text in captured stderr", [&] {
            CHECK_MSG(!contains(captured, "CANARY"), "prompt text reached stderr");
            CHECK_MSG(!contains(captured, "hello"), "prompt text reached stderr");
        });
        run_test("cli: --serve SIGTERM / SIGINT clean exit + precedence", test_cli_serve);

        cleanup();
        if (g_failures) {
            std::printf("test_slice4: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice4: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
