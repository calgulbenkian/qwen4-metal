// Slice 1 synthetic unit tests: GGUF v3 parser (single + split), qwen4exp
// hparams, exact dequantizers, PLE n-gram hash, F_NOCACHE Engram gather,
// Layer-2 PLE forward, byte-level BPE tokenizer, ChatML, and --inspect.
//
// Self-contained: every fixture is generated here (no network, no weights).
// Usage: test_slice1 <path-to-qwen4-metal-binary>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "dequant.hpp"
#include "engram.hpp"
#include "gguf.hpp"
#include "tokenizer.hpp"

using namespace q4m;

// ---------------------------------------------------------------------------
// Minimal test harness
// ---------------------------------------------------------------------------
static int g_checks = 0, g_failures = 0;
static const char* g_current = "";

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            ++g_failures;                                                                     \
            std::fprintf(stderr, "FAIL [%s] %s:%d: %s\n", g_current, __FILE__, __LINE__, #cond); \
        }                                                                                     \
    } while (0)

#define CHECK_MSG(cond, msg)                                                                              \
    do {                                                                                                  \
        ++g_checks;                                                                                       \
        if (!(cond)) {                                                                                    \
            ++g_failures;                                                                                 \
            std::fprintf(stderr, "FAIL [%s] %s:%d: %s (%s)\n", g_current, __FILE__, __LINE__, #cond,          \
                         std::string(msg).c_str());                                                       \
        }                                                                                                 \
    } while (0)

static void run_test(const char* name, const std::function<void()>& fn) {
    g_current = name;
    const int before = g_failures;
    fn();
    std::printf("  %-44s %s\n", name, g_failures == before ? "ok" : "FAILED");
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

// ---------------------------------------------------------------------------
// Temp files
// ---------------------------------------------------------------------------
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
// GGUF writer (test-only)
// ---------------------------------------------------------------------------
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
static KV kv_u16(const std::string& k, uint16_t v) { return kv_scalar(k, GGUFValueType::UINT16, v); }
static KV kv_i32(const std::string& k, int32_t v) { return kv_scalar(k, GGUFValueType::INT32, v); }
static KV kv_u64(const std::string& k, uint64_t v) { return kv_scalar(k, GGUFValueType::UINT64, v); }
static KV kv_f32(const std::string& k, float v) { return kv_scalar(k, GGUFValueType::FLOAT32, v); }
static KV kv_bool(const std::string& k, bool v) { return kv_scalar(k, GGUFValueType::BOOL, static_cast<uint8_t>(v)); }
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
static KV kv_arr_i64(const std::string& k, const std::vector<int64_t>& v) { return kv_arr(k, GGUFValueType::INT64, v); }
static KV kv_arr_f32(const std::string& k, const std::vector<float>& v) { return kv_arr(k, GGUFValueType::FLOAT32, v); }
static KV kv_arr_bool(const std::string& k, const std::vector<uint8_t>& v) { return kv_arr(k, GGUFValueType::BOOL, v); }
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
    uint64_t offset_override = UINT64_MAX;
};

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

static std::vector<uint8_t> build_gguf(const std::vector<KV>& kvs, const std::vector<TSpec>& ts, uint32_t align = 32,
                                       uint32_t version = 3, uint32_t magic = 0x46554747u) {
    Buf b;
    b.put<uint32_t>(magic);
    b.put<uint32_t>(version);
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
        b.put<uint64_t>(ts[i].offset_override != UINT64_MAX ? ts[i].offset_override : offs[i]);
    }
    const uint64_t data_start = align_up(b.b.size(), align);
    b.b.resize(data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.b.resize(data_start + offs[i], 0);
        b.raw(ts[i].data.data(), ts[i].data.size());
    }
    return b.b;
}

static std::vector<uint8_t> rand_bytes(Rng& r, size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& x : v) x = static_cast<uint8_t>(r.next());
    return v;
}

static bool parse_bytes(const std::vector<uint8_t>& bytes, const std::string& name, GGUFShard* sh, std::string* err) {
    const std::string p = tmp_path(name);
    if (!write_file(p, bytes)) {
        *err = "write failed";
        return false;
    }
    return gguf_parse_shard(p, sh, err);
}

static bool fails_with(const std::vector<uint8_t>& bytes, const std::string& name, const std::string& needle) {
    GGUFShard sh;
    std::string err;
    const bool ok = parse_bytes(bytes, name, &sh, &err);
    if (ok) {
        std::fprintf(stderr, "    expected failure containing '%s' for %s but parse succeeded\n", needle.c_str(), name.c_str());
        return false;
    }
    if (err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "    %s: error '%s' lacks '%s'\n", name.c_str(), err.c_str(), needle.c_str());
        return false;
    }
    return true;
}

// Header-only builder for hand-made malformed files.
static Buf header(uint64_t n_tensors, uint64_t n_kv, uint32_t version = 3) {
    Buf b;
    b.put<uint32_t>(0x46554747u);
    b.put<uint32_t>(version);
    b.put<uint64_t>(n_tensors);
    b.put<uint64_t>(n_kv);
    return b;
}

// ---------------------------------------------------------------------------
// Synthetic tokenizer vocabulary (shared by tokenizer + inspect tests)
// ---------------------------------------------------------------------------
// Independent GPT-2 bytes_to_unicode.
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

static std::string bl(const std::string& raw) {  // raw bytes -> byte-level token text
    std::string s;
    for (unsigned char c : raw) s += cp_utf8(ref_b2u(c));
    return s;
}

struct SynthVocab {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    int32_t id(const std::string& t) const {
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == t) return static_cast<int32_t>(i);
        }
        return -1;
    }
};

static SynthVocab make_vocab() {
    SynthVocab v;
    for (int b = 0; b < 256; ++b) {
        v.tokens.push_back(cp_utf8(ref_b2u(static_cast<uint8_t>(b))));
        v.types.push_back(1);
    }
    const char* merged[] = {"he", "ll", "hell", "hello", " w", "or", " wor", "ld", " world", "bc", "ab", "xy", "yz"};
    for (const char* m : merged) {
        v.tokens.push_back(bl(m));
        v.types.push_back(1);
    }
    v.tokens.push_back(bl("\xC3\xA9"));  // é
    v.types.push_back(1);
    const std::pair<const char*, int> specials[] = {
        {"<|endoftext|>", 3}, {"<|im_start|>", 3}, {"<|im_end|>", 3}, {"<think>", 4},
        {"</think>", 4},      {"<tool>", 4},       {"<tool_call>", 4}, {"[UNUSED]", 5},
    };
    for (const auto& [t, ty] : specials) {
        v.tokens.push_back(t);
        v.types.push_back(ty);
    }
    const std::pair<const char*, const char*> mg[] = {
        {"h", "e"}, {"l", "l"}, {"he", "ll"}, {"hell", "o"}, {" ", "w"}, {"o", "r"}, {" w", "or"},
        {"l", "d"}, {" wor", "ld"}, {"b", "c"}, {"a", "b"}, {"x", "y"}, {"y", "z"}, {"\xC3", "\xA9"},
    };
    for (const auto& [a, b] : mg) v.merges.push_back(bl(a) + " " + bl(b));
    return v;
}

static void add_tokenizer_kvs(std::vector<KV>& kvs, const SynthVocab& v, const std::string& pre = "qwen35") {
    kvs.push_back(kv_str("tokenizer.ggml.model", "gpt2"));
    kvs.push_back(kv_str("tokenizer.ggml.pre", pre));
    kvs.push_back(kv_arr_str("tokenizer.ggml.tokens", v.tokens));
    kvs.push_back(kv_arr_i32("tokenizer.ggml.token_type", v.types));
    kvs.push_back(kv_arr_str("tokenizer.ggml.merges", v.merges));
    kvs.push_back(kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(v.id("<|endoftext|>"))));
    kvs.push_back(kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(v.id("<|im_end|>"))));
}

// ---------------------------------------------------------------------------
// Synthetic qwen4exp model
// ---------------------------------------------------------------------------
static const uint64_t kMult[3] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull};
static const uint64_t kVocab[4] = {7, 11, 13, 17};
static const uint64_t kOffs[4] = {0, 7, 18, 31};
static constexpr uint64_t kRows = 48;
static constexpr uint64_t kRowElems = 256;
static constexpr int32_t kPleEos = 3;

static std::vector<KV> small_hparam_kvs() {
    const std::string p = "qwen4exp.";
    return {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32(p + "block_count", 8),
        kv_u32(p + "embedding_length", 64),
        kv_u32(p + "attention.head_count", 4),
        kv_arr_u32(p + "attention.head_count_kv", {0, 0, 0, 2, 0, 0, 0, 2}),
        kv_u32(p + "attention.key_length", 16),
        kv_u32(p + "attention.value_length", 16),
        kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
        kv_f32(p + "rope.freq_base", 1e7f),
        kv_u32(p + "rope.dimension_count", 4),
        kv_arr_i32(p + "rope.dimension_sections", {1, 1, 0, 0}),
        kv_u32(p + "expert_count", 8),
        kv_u32(p + "expert_used_count", 2),
        kv_u32(p + "expert_feed_forward_length", 16),
        kv_u32(p + "expert_shared_feed_forward_length", 16),
        kv_u32(p + "ssm.conv_kernel", 4),
        kv_u32(p + "ssm.inner_size", 32),
        kv_u32(p + "ssm.state_size", 8),
        kv_u32(p + "ssm.time_step_rank", 4),
        kv_u32(p + "ssm.group_count", 2),
        kv_u32(p + "hyper_connection.count", 4),
        kv_u32(p + "hyper_connection.low_rank", 8),
        kv_u32(p + "attention.indexer.head_count", 4),
        kv_u32(p + "attention.indexer.key_length", 8),
        kv_u32(p + "attention.indexer.top_k", 16),
        kv_u32(p + "full_attention_interval", 4),
        kv_arr_u32(p + "ple.layers", {2}),
        kv_u32(p + "ple.ngram_size", 3),
        kv_u32(p + "ple.heads_per_ngram", 2),
        kv_u32(p + "ple.conv_kernel", 4),
        kv_u32(p + "ple.eos_token_id", kPleEos),
        kv_u32(p + "embedding_length_per_layer", static_cast<uint32_t>(kRowElems)),
        kv_arr_u64(p + "ple.layer_multipliers", {kMult[0], kMult[1], kMult[2]}),
        kv_arr_u64(p + "ple.head_offsets", {kOffs[0], kOffs[1], kOffs[2], kOffs[3]}),
        kv_arr_u64(p + "ple.head_vocab_sizes", {kVocab[0], kVocab[1], kVocab[2], kVocab[3]}),
    };
}

// Real Qwen4-35B-A3B dimensions (ARCHITECTURE.md §2.1), metadata only.
static std::vector<KV> real_hparam_kvs() {
    const std::string p = "qwen4exp.";
    std::vector<uint64_t> vocab(16), offs(16);
    uint64_t acc = 0;
    for (int h = 0; h < 16; ++h) {
        vocab[h] = 1000003 + 2 * static_cast<uint64_t>(h);
        offs[h] = acc;
        acc += vocab[h];
    }
    return {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32(p + "block_count", 40),
        kv_u32(p + "embedding_length", 2048),
        kv_u32(p + "attention.head_count", 16),
        kv_u32(p + "attention.head_count_kv", 2),
        kv_u32(p + "attention.key_length", 256),
        kv_u32(p + "attention.value_length", 256),
        kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
        kv_f32(p + "rope.freq_base", 10000000.0f),
        kv_u32(p + "rope.dimension_count", 64),
        kv_arr_i32(p + "rope.dimension_sections", {11, 11, 10, 0}),
        kv_u32(p + "expert_count", 256),
        kv_u32(p + "expert_used_count", 8),
        kv_u32(p + "expert_feed_forward_length", 512),
        kv_u32(p + "expert_shared_feed_forward_length", 512),
        kv_u32(p + "ssm.conv_kernel", 4),
        kv_u32(p + "ssm.inner_size", 4096),
        kv_u32(p + "ssm.state_size", 128),
        kv_u32(p + "ssm.time_step_rank", 32),
        kv_u32(p + "ssm.group_count", 16),
        kv_u32(p + "hyper_connection.count", 4),
        kv_u32(p + "hyper_connection.low_rank", 256),
        kv_u32(p + "attention.indexer.head_count", 4),
        kv_u32(p + "attention.indexer.key_length", 128),
        kv_u32(p + "attention.indexer.top_k", 2048),
        kv_u32(p + "full_attention_interval", 4),
        kv_arr_u32(p + "ple.layers", {2}),
        kv_u32(p + "ple.ngram_size", 3),
        kv_u32(p + "ple.heads_per_ngram", 8),
        kv_u32(p + "ple.conv_kernel", 4),
        kv_u32(p + "ple.eos_token_id", 248046),
        kv_u32(p + "ple.image_token_id", 248056),
        kv_arr_i64(p + "ple.layer_multipliers", {static_cast<int64_t>(kMult[0]), 7, 11}),
        kv_arr_u64(p + "ple.head_offsets", offs),
        kv_arr_u64(p + "ple.head_vocab_sizes", vocab),
    };
}

// Q8_0 Engram rows with finite scales: row r, block b: d = 2^-(r%4+1), q = small ints.
static std::vector<uint8_t> q8_rows(uint64_t rows, uint64_t elems, Rng& rng) {
    std::vector<uint8_t> out;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t b = 0; b < elems / 32; ++b) {
            const uint16_t d = static_cast<uint16_t>(0x3800 - 0x400 * (r % 4));  // 0.5, 0.25, 0.125, 0.0625
            out.push_back(static_cast<uint8_t>(d & 0xFF));
            out.push_back(static_cast<uint8_t>(d >> 8));
            for (int j = 0; j < 32; ++j) out.push_back(static_cast<uint8_t>(static_cast<int8_t>(rng.u32(255) - 127)));
        }
    }
    return out;
}

struct ModelFiles {
    std::string path;  // path to open (single file or shard 00001)
    std::vector<uint8_t> engram_bytes;
};

// Writes the synthetic qwen4exp model. If split, tensors are spread over two
// shards with the Engram tensor in shard 2.
static ModelFiles write_model(const std::string& stem, bool split, uint32_t engram_type = 8,
                              std::vector<uint8_t> engram_bytes = {}, const std::vector<TSpec>& extra = {}) {
    Rng rng(42);
    const SynthVocab v = make_vocab();
    std::vector<KV> kvs = small_hparam_kvs();
    add_tokenizer_kvs(kvs, v);
    if (engram_bytes.empty()) engram_bytes = q8_rows(kRows, kRowElems, rng);
    std::vector<uint8_t> embd(64 * v.tokens.size() * 2);
    for (size_t i = 0; i < embd.size(); i += 2) {
        embd[i] = 0x00;
        embd[i + 1] = 0x3C;  // F16 1.0
    }
    std::vector<uint8_t> norm(64 * 4);
    TSpec t_embd{"token_embd.weight", {64, v.tokens.size()}, 1, embd};
    TSpec t_norm{"blk.0.attn_norm.weight", {64}, 0, norm};
    TSpec t_engram{"per_layer_token_embd.weight", {kRowElems, kRows}, engram_type, engram_bytes};
    ModelFiles mf;
    mf.engram_bytes = engram_bytes;
    if (!split) {
        std::vector<TSpec> ts = {t_embd, t_norm, t_engram};
        for (const auto& e : extra) ts.push_back(e);
        mf.path = tmp_path(stem + ".gguf");
        write_file(mf.path, build_gguf(kvs, ts));
        return mf;
    }
    std::vector<KV> kv1 = kvs;
    kv1.push_back(kv_u16("split.no", 0));
    kv1.push_back(kv_u16("split.count", 2));
    kv1.push_back(kv_i32("split.tensors.count", static_cast<int32_t>(3 + extra.size())));
    std::vector<KV> kv2 = {kv_str("general.architecture", "qwen4exp"), kv_u16("split.no", 1), kv_u16("split.count", 2)};
    std::vector<TSpec> ts2 = {t_engram};
    for (const auto& e : extra) ts2.push_back(e);
    mf.path = tmp_path(stem + "-00001-of-00002.gguf");
    write_file(mf.path, build_gguf(kv1, {t_embd, t_norm}));
    write_file(tmp_path(stem + "-00002-of-00002.gguf"), build_gguf(kv2, ts2));
    return mf;
}

// ===========================================================================
// 1. GGUF parser
// ===========================================================================
static void test_gguf_valid_single() {
    Rng rng(1);
    std::vector<KV> kvs = {
        kv_str("general.architecture", "test"),
        kv_u32("u32", 7),
        kv_scalar<int8_t>("i8", GGUFValueType::INT8, -3),
        kv_scalar<uint8_t>("u8", GGUFValueType::UINT8, 200),
        kv_scalar<int16_t>("i16", GGUFValueType::INT16, -300),
        kv_u16("u16", 60000),
        kv_i32("i32", -70000),
        kv_u64("u64", 0xFFFFFFFFFFFFFFF0ull),
        kv_scalar<int64_t>("i64", GGUFValueType::INT64, -5),
        kv_f32("f32", 1.5f),
        kv_scalar<double>("f64", GGUFValueType::FLOAT64, 2.25),
        kv_bool("b", true),
        kv_arr_u32("arr_u32", {1, 2, 3}),
        kv_arr_i32("arr_i32", {-1, 2}),
        kv_arr_f32("arr_f32", {0.5f}),
        kv_arr_str("arr_str", {"a", "", "ccc"}),
        kv_arr_bool("arr_bool", {1, 0}),
        kv_arr_u64("arr_empty", {}),
    };
    const auto f32d = rand_bytes(rng, 4 * 10 * 3);
    const auto q4kd = rand_bytes(rng, 144 * 2);
    const auto q80d = rand_bytes(rng, 34 * 4);
    const std::vector<TSpec> ts = {
        {"a.f32", {10, 3}, 0, f32d},
        {"b.q4k", {256, 2}, 12, q4kd},
        {"c.q8", {32, 2, 2}, 8, q80d},
    };
    const auto bytes = build_gguf(kvs, ts);
    GGUFShard sh;
    std::string err;
    CHECK_MSG(parse_bytes(bytes, "valid.gguf", &sh, &err), err);
    CHECK(sh.version == 3);
    CHECK(sh.n_kv == kvs.size());
    CHECK(sh.n_tensors == 3);
    CHECK(sh.alignment == 32);
    CHECK(sh.data_offset % 32 == 0 && sh.data_offset >= sh.header_end && sh.data_offset - sh.header_end < 32);
    CHECK(sh.tensors.size() == 3);
    if (sh.tensors.size() == 3) {
        CHECK(sh.tensors[0].nbytes == 120 && sh.tensors[0].n_elems == 30);
        CHECK(sh.tensors[1].nbytes == 288 && sh.tensors[1].type == GGMLType::Q4_K);
        CHECK(sh.tensors[2].nbytes == 136 && sh.tensors[2].n_dims == 3 && sh.tensors[2].ne[2] == 2);
        // Exact absolute offsets: the bytes there are the tensor data.
        const std::vector<uint8_t>* datas[3] = {&f32d, &q4kd, &q80d};
        for (int i = 0; i < 3; ++i) {
            const auto& t = sh.tensors[static_cast<size_t>(i)];
            CHECK(t.abs_offset == sh.data_offset + t.rel_offset);
            CHECK(std::memcmp(bytes.data() + t.abs_offset, datas[i]->data(), datas[i]->size()) == 0);
        }
    }
    const GGUFValue* v = sh.find("i16");
    CHECK(v && v->type == GGUFValueType::INT16 && v->i64 == -300);
    v = sh.find("u64");
    CHECK(v && v->u64 == 0xFFFFFFFFFFFFFFF0ull);
    v = sh.find("f64");
    CHECK(v && v->f64 == 2.25);
    v = sh.find("arr_str");
    CHECK(v && v->is_array() && v->arr_str.size() == 3 && v->arr_str[2] == "ccc" && v->arr_str[1].empty());
    v = sh.find("arr_bool");
    CHECK(v && v->arr_u.size() == 2 && v->arr_u[0] == 1);
    v = sh.find("arr_empty");
    CHECK(v && v->array_size() == 0);

    // Model-level typed accessors.
    const std::string p = tmp_path("valid_model.gguf");
    write_file(p, bytes);
    GGUFModel m;
    CHECK_MSG(m.open(p, &err), err);
    uint32_t u32 = 0;
    int64_t i64 = 0;
    uint64_t u64 = 0;
    double f = 0;
    bool present = true;
    CHECK(m.get_u32("u32", &u32, true, nullptr, &err) && u32 == 7);
    CHECK(m.get_i64("i32", &i64, true, nullptr, &err) && i64 == -70000);
    CHECK(!m.get_u64("i32", &u64, true, nullptr, &err));  // negative -> not u64
    CHECK(!m.get_u32("u64", &u32, true, nullptr, &err));  // out of uint32 range
    CHECK(m.get_f64("f32", &f, true, nullptr, &err) && f == 1.5);
    CHECK(!m.get_u32("missing", &u32, true, nullptr, &err) && err.find("missing") != std::string::npos);
    CHECK(m.get_u32("missing", &u32, false, &present, &err) && !present);
    std::vector<uint32_t> arr;
    CHECK(!m.get_u32_array("arr_i32", &arr, true, nullptr, &err));  // negative element
    CHECK(m.get_u32_or_arr("u32", 5, &arr, true, nullptr, &err) && arr.size() == 5 && arr[4] == 7);
    CHECK(!m.get_u32_or_arr("arr_u32", 5, &arr, true, nullptr, &err));  // wrong per-layer length
    CHECK(m.find_tensor("b.q4k") && m.find_tensor("b.q4k")->shard_index == 0);
    CHECK(m.find_tensor("nope") == nullptr);
}

static void test_gguf_alignment() {
    Rng rng(2);
    const auto d = rand_bytes(rng, 18);
    {
        const auto bytes = build_gguf({kv_u32("general.alignment", 64)}, {{"t", {32}, 2, d}, {"u", {32}, 2, d}}, 64);
        GGUFShard sh;
        std::string err;
        CHECK_MSG(parse_bytes(bytes, "align64.gguf", &sh, &err), err);
        CHECK(sh.alignment == 64 && sh.data_offset % 64 == 0);
        CHECK(sh.tensors.size() == 2 && sh.tensors[1].rel_offset == 64);
    }
    CHECK(fails_with(build_gguf({kv_u32("general.alignment", 0)}, {}), "align0.gguf", "power of two"));
    CHECK(fails_with(build_gguf({kv_u32("general.alignment", 48)}, {}), "align48.gguf", "power of two"));
    CHECK(fails_with(build_gguf({kv_str("general.alignment", "32")}, {}), "alignstr.gguf", "alignment"));
    // Offset not aligned to the declared alignment.
    TSpec t{"t", {32}, 2, d, 8};
    CHECK(fails_with(build_gguf({}, {t}), "misaligned.gguf", "not aligned"));
}

static void test_gguf_malformed() {
    Rng rng(3);
    const auto d18 = rand_bytes(rng, 18);
    CHECK(fails_with(build_gguf({}, {}, 32, 3, 0x46554746u), "magic.gguf", "magic"));
    CHECK(fails_with(build_gguf({}, {}, 32, 2), "v2.gguf", "version 2"));
    CHECK(fails_with(build_gguf({}, {}, 32, 4), "v4.gguf", "version 4"));
    CHECK(fails_with({0x47, 0x47}, "tiny.gguf", "truncated"));
    CHECK(fails_with({}, "empty.gguf", "truncated"));

    // String length overflow / beyond file.
    {
        Buf b = header(0, 1);
        b.put<uint64_t>(UINT64_MAX);
        CHECK(fails_with(b.b, "strmax.gguf", "string length"));
    }
    {
        Buf b = header(0, 1);
        b.put<uint64_t>(1000);
        b.raw("abc", 3);
        CHECK(fails_with(b.b, "strlong.gguf", "truncated"));
    }
    // Array length * elem size overflows uint64.
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(9);
        b.put<uint32_t>(10);  // u64 elements
        b.put<uint64_t>(1ull << 62);
        CHECK(fails_with(b.b, "arrovf.gguf", "array"));
    }
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(9);
        b.put<uint32_t>(8);  // strings
        b.put<uint64_t>(1ull << 40);
        CHECK(fails_with(b.b, "arrstr.gguf", "array"));
    }
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(9);
        b.put<uint32_t>(4);
        b.put<uint64_t>(5);  // claims 5 u32 but provides 2
        b.put<uint32_t>(1);
        b.put<uint32_t>(2);
        CHECK(fails_with(b.b, "arrshort.gguf", "truncated"));
    }
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(9);
        b.put<uint32_t>(9);  // nested
        b.put<uint64_t>(0);
        CHECK(fails_with(b.b, "nested.gguf", "nested"));
    }
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(13);
        CHECK(fails_with(b.b, "badtype.gguf", "invalid kv value type"));
    }
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(9);
        b.put<uint32_t>(99);
        b.put<uint64_t>(0);
        CHECK(fails_with(b.b, "badelem.gguf", "element type"));
    }
    {
        Buf b = header(0, 1);
        b.str("k");
        b.put<uint32_t>(7);
        b.put<uint8_t>(2);
        CHECK(fails_with(b.b, "badbool.gguf", "bool"));
    }
    CHECK(fails_with(build_gguf({kv_u32("k", 1), kv_u32("k", 2)}, {}), "dupkey.gguf", "duplicate kv key"));
    CHECK(fails_with(build_gguf({kv_u32("", 1)}, {}), "emptykey.gguf", "empty kv key"));
    // Count limits (hostile counts never drive allocations).
    CHECK(fails_with(header(1ull << 40, 0).b, "ntensors.gguf", "exceeds limit"));
    CHECK(fails_with(header(0, 1ull << 40).b, "nkv.gguf", "exceeds limit"));
    CHECK(fails_with(header(1000, 0).b, "ntrunc.gguf", "truncated"));

    // Tensor directory violations.
    auto tensor_file = [&](const std::vector<uint64_t>& ne, uint32_t type, uint64_t off, uint32_t n_dims_override = 0) {
        Buf b = header(1, 0);
        b.str("t");
        b.put<uint32_t>(n_dims_override ? n_dims_override : static_cast<uint32_t>(ne.size()));
        for (uint64_t x : ne) b.put<uint64_t>(x);
        b.put<uint32_t>(type);
        b.put<uint64_t>(off);
        b.b.resize(align_up(b.b.size(), 32) + 64, 0);
        return b.b;
    };
    {
        Buf b = header(1, 0);
        b.str("t");
        b.put<uint32_t>(0);
        CHECK(fails_with(b.b, "ndims0.gguf", "n_dims 0"));
    }
    {
        Buf b = header(1, 0);
        b.str("t");
        b.put<uint32_t>(5);
        CHECK(fails_with(b.b, "ndims5.gguf", "n_dims 5"));
    }
    CHECK(fails_with(tensor_file({0}, 0, 0), "dim0.gguf", "invalid dim"));
    CHECK(fails_with(tensor_file({1ull << 63}, 0, 0), "dimbig.gguf", "invalid dim"));
    CHECK(fails_with(tensor_file({1ull << 32, 1ull << 32}, 0, 0), "dimovf.gguf", "overflows"));
    CHECK(fails_with(tensor_file({1ull << 62, 4}, 30, 0), "dimovf2.gguf", "overflows"));
    CHECK(fails_with(tensor_file({1ull << 62, 1}, 0, 0), "bytesovf.gguf", "overflows"));
    CHECK(fails_with(tensor_file({1ull << 61, 1}, 0, 0), "bytesbig.gguf", "exceeds file size"));
    CHECK(fails_with(tensor_file({32}, 4, 0), "type4.gguf", "unsupported ggml type 4"));
    CHECK(fails_with(tensor_file({32}, 31, 0), "type31.gguf", "unsupported ggml type 31"));
    CHECK(fails_with(tensor_file({32}, 0xFFFFFFFFu, 0), "typemax.gguf", "unsupported ggml type"));
    CHECK(fails_with(tensor_file({100}, 12, 0), "blockmul.gguf", "not a multiple"));
    CHECK(fails_with(tensor_file({16}, 0, 32), "pastend.gguf", "exceeds file size"));
    CHECK(fails_with(tensor_file({16}, 0, UINT64_MAX - 31), "offovf.gguf", "overflows"));
    CHECK(fails_with(tensor_file({16}, 0, 1ull << 62), "offfar.gguf", "exceeds file size"));
    {
        // Overlapping tensors.
        TSpec a{"a", {32}, 2, d18, 0}, bb{"b", {32}, 2, d18, 0};
        CHECK(fails_with(build_gguf({}, {a, bb}), "overlap.gguf", "overlaps"));
    }
    {
        TSpec a{"a", {32}, 2, d18}, bb{"a", {32}, 2, d18};
        CHECK(fails_with(build_gguf({}, {a, bb}), "duptensor.gguf", "duplicate tensor name"));
    }
    {
        TSpec a{"", {32}, 2, d18};
        CHECK(fails_with(build_gguf({}, {a}), "emptyname.gguf", "empty tensor name"));
    }
}

static void test_gguf_truncation_and_fuzz() {
    Rng rng(4);
    std::vector<KV> kvs = {kv_str("general.architecture", "x"), kv_arr_str("s", {"ab", "cde"}), kv_arr_u32("u", {1, 2, 3}),
                           kv_f32("f", 1.0f)};
    const auto bytes = build_gguf(kvs, {{"t0", {64}, 0, rand_bytes(rng, 256)}, {"t1", {32, 2}, 8, rand_bytes(rng, 68)}});
    GGUFShard sh;
    std::string err;
    CHECK_MSG(parse_bytes(bytes, "trunc_base.gguf", &sh, &err), err);
    // Every strict prefix must fail cleanly (no crash, error set).
    const std::string p = tmp_path("trunc.gguf");
    int failures_ok = 0;
    for (size_t len = 0; len < bytes.size(); ++len) {
        write_file(p, std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(len)));
        err.clear();
        if (!gguf_parse_shard(p, &sh, &err) && !err.empty()) ++failures_ok;
    }
    CHECK_MSG(failures_ok == static_cast<int>(bytes.size()), std::to_string(failures_ok) + "/" + std::to_string(bytes.size()));
    // Random corruption of the header region: must never crash; any accepted
    // file must still satisfy the bounds invariants.
    const size_t header_len = sh.header_end;
    int accepted = 0;
    for (int it = 0; it < 3000; ++it) {
        auto c = bytes;
        const int flips = 1 + static_cast<int>(rng.u32(4));
        for (int k = 0; k < flips; ++k) c[rng.u32(static_cast<uint32_t>(header_len))] ^= static_cast<uint8_t>(1u << rng.u32(8));
        write_file(p, c);
        GGUFShard s2;
        if (gguf_parse_shard(p, &s2, &err)) {
            ++accepted;
            for (const auto& t : s2.tensors) {
                CHECK(t.abs_offset + t.nbytes <= s2.file_size);
                CHECK(t.abs_offset >= s2.data_offset);
            }
        }
    }
    CHECK(accepted < 3000);
}

static void test_gguf_split() {
    Rng rng(5);
    const auto a = rand_bytes(rng, 4 * 16), b = rand_bytes(rng, 34 * 2), c = rand_bytes(rng, 144);
    const std::string stem = g_tmpdir + "/split";
    auto shard = [&](uint16_t no, uint16_t count, const std::vector<TSpec>& ts, bool tensors_count = true,
                     int32_t total = 3) {
        std::vector<KV> kvs = {kv_str("general.architecture", "x"), kv_u16("split.no", no), kv_u16("split.count", count)};
        if (no == 0 && tensors_count) kvs.push_back(kv_i32("split.tensors.count", total));
        return build_gguf(kvs, ts);
    };
    const std::string p1 = stem + "-00001-of-00002.gguf", p2 = stem + "-00002-of-00002.gguf";
    g_tmpfiles.push_back(p1);
    g_tmpfiles.push_back(p2);
    const auto s1 = shard(0, 2, {{"a", {16}, 0, a}, {"b", {32, 2}, 8, b}});
    const auto s2 = shard(1, 2, {{"c", {256}, 12, c}});
    write_file(p1, s1);
    write_file(p2, s2);
    GGUFModel m;
    std::string err;
    CHECK_MSG(m.open(p1, &err), err);
    CHECK(m.shards().size() == 2);
    CHECK(m.tensors().size() == 3);
    const GGUFTensorInfo* tc = m.find_tensor("c");
    const GGUFTensorInfo* ta = m.find_tensor("a");
    CHECK(tc && tc->shard_index == 1 && ta && ta->shard_index == 0);
    if (tc && ta) {
        CHECK(tc->abs_offset == m.shards()[1].data_offset + tc->rel_offset);
        CHECK(std::memcmp(s2.data() + tc->abs_offset, c.data(), c.size()) == 0);
        CHECK(std::memcmp(s1.data() + ta->abs_offset, a.data(), a.size()) == 0);
        CHECK(m.shard_path(tc->shard_index) == p2);
    }
    // Opening through shard 2 is refused.
    CHECK(!m.open(p2, &err) && err.find("00001") != std::string::npos);
    // Wrong split.tensors.count.
    write_file(p1, shard(0, 2, {{"a", {16}, 0, a}, {"b", {32, 2}, 8, b}}, true, 7));
    CHECK(!m.open(p1, &err) && err.find("split.tensors.count") != std::string::npos);
    // Duplicate tensor across shards.
    write_file(p1, shard(0, 2, {{"a", {16}, 0, a}, {"c", {256}, 12, c}}, false));
    CHECK(!m.open(p1, &err) && err.find("duplicate tensor name 'c' across shards") != std::string::npos);
    // split.no mismatch.
    write_file(p1, shard(0, 2, {{"a", {16}, 0, a}}, false));
    write_file(p2, shard(0, 2, {{"c", {256}, 12, c}}));
    CHECK(!m.open(p1, &err) && err.find("split metadata") != std::string::npos);
    // split.count mismatch.
    write_file(p2, shard(1, 3, {{"c", {256}, 12, c}}));
    CHECK(!m.open(p1, &err) && err.find("split metadata") != std::string::npos);
    // Missing split metadata.
    write_file(p2, build_gguf({}, {{"c", {256}, 12, c}}));
    CHECK(!m.open(p1, &err) && err.find("missing split") != std::string::npos);
    // Missing shard file.
    ::unlink(p2.c_str());
    CHECK(!m.open(p1, &err) && err.find("cannot open") != std::string::npos);
    // A single file that declares itself part of a split is refused.
    const std::string single = tmp_path("lonely.gguf");
    write_file(single, shard(0, 2, {{"a", {16}, 0, a}}, false));
    CHECK(!m.open(single, &err) && err.find("split.count") != std::string::npos);
    // -00001-of-00001 is a plain single file.
    const std::string one = tmp_path("solo-00001-of-00001.gguf");
    write_file(one, build_gguf({}, {{"a", {16}, 0, a}}));
    CHECK_MSG(m.open(one, &err), err);
    CHECK(m.shards().size() == 1);

    std::string pre;
    uint32_t idx = 0, cnt = 0;
    CHECK(gguf_split_name_parse("/x/model-00001-of-00012.gguf", &pre, &idx, &cnt) && pre == "/x/model" && idx == 1 &&
          cnt == 12);
    CHECK(!gguf_split_name_parse("/x/model-0001-of-00012.gguf", &pre, &idx, &cnt));
    CHECK(!gguf_split_name_parse("/x/model-00001-of-00012.bin", &pre, &idx, &cnt));
    CHECK(!gguf_split_name_parse("-00001-of-00002.gguf", &pre, &idx, &cnt));
    CHECK(gguf_split_name("/x/m", 3, 12) == "/x/m-00003-of-00012.gguf");
}

static void test_type_traits() {
    struct E {
        uint32_t id;
        uint32_t bs, ts;
    };
    const E expect[] = {{0, 1, 4},     {1, 1, 2},     {30, 1, 2},    {2, 32, 18},   {3, 32, 20},   {6, 32, 22},
                        {7, 32, 24},   {8, 32, 34},   {9, 32, 36},   {10, 256, 84}, {11, 256, 110}, {12, 256, 144},
                        {13, 256, 176}, {14, 256, 210}, {15, 256, 292}, {20, 32, 18},  {23, 256, 136}, {18, 256, 98},
                        {21, 256, 110}, {16, 256, 66}, {17, 256, 74},  {22, 256, 82}, {19, 256, 50},  {29, 256, 56},
                        {24, 1, 1},    {25, 1, 2},    {26, 1, 4},    {27, 1, 8},    {28, 1, 8}};
    for (const auto& e : expect) {
        const GGMLTypeTraits* t = ggml_type_traits(e.id);
        CHECK_MSG(t && t->block_size == e.bs && t->type_size == e.ts, std::to_string(e.id));
    }
    CHECK(ggml_type_traits(4) == nullptr && ggml_type_traits(5) == nullptr && ggml_type_traits(31) == nullptr &&
          ggml_type_traits(39) == nullptr);
    uint64_t nb = 0;
    CHECK(ggml_row_bytes(GGMLType::Q4_K, 512, &nb) && nb == 288);
    CHECK(!ggml_row_bytes(GGMLType::Q4_K, 100, &nb));
    CHECK(!ggml_row_bytes(GGMLType::F32, UINT64_MAX / 2, &nb));
}

// ===========================================================================
// 2. hparams
// ===========================================================================
static bool open_kvs(const std::vector<KV>& kvs, const std::string& name, GGUFModel* m, std::string* err) {
    const std::string p = tmp_path(name);
    write_file(p, build_gguf(kvs, {}));
    return m->open(p, err);
}

static std::vector<KV> replace_kv(std::vector<KV> kvs, const KV& repl) {
    for (auto& kv : kvs) {
        if (kv.key == repl.key) {
            kv = repl;
            return kvs;
        }
    }
    kvs.push_back(repl);
    return kvs;
}

static std::vector<KV> drop_kv(std::vector<KV> kvs, const std::string& key) {
    kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const KV& k) { return k.key == key; }), kvs.end());
    return kvs;
}

static void test_hparams() {
    GGUFModel m;
    std::string err;
    Qwen4HParams hp;
    // Real Qwen4-35B-A3B schedule & PLE derived dims.
    CHECK_MSG(open_kvs(real_hparam_kvs(), "real_hp.gguf", &m, &err), err);
    CHECK_MSG(load_qwen4_hparams(m, &hp, &err), err);
    CHECK(hp.n_layer == 40 && hp.n_embd == 2048 && hp.hc_count == 4 && hp.hc_lowrank == 256);
    std::vector<uint32_t> attn;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_recurrent(il)) attn.push_back(il);
    }
    CHECK((attn == std::vector<uint32_t>{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}));
    CHECK(hp.ple_n_heads == 16 && hp.ple_dilation == 3 && hp.ple_hist == 9 && hp.ple_conv_kernel == 4);
    CHECK(hp.ple_layers == std::vector<uint32_t>{2});
    CHECK(hp.ple_eos_token_id == 248046 && hp.ple_image_token_id == 248056);
    CHECK(hp.n_head.size() == 40 && hp.n_head[39] == 16 && hp.n_head_kv[3] == 2);
    CHECK((hp.rope_sections == std::vector<uint32_t>{11, 11, 10, 0}));
    CHECK(hp.ple_multipliers.size() == 3 && hp.ple_multipliers[0] == kMult[0]);  // int64 bits reinterpreted
    CHECK(std::fabs(hp.rms_eps - 1e-6f) < 1e-12f && hp.rope_freq_base == 10000000.0f);
    CHECK(hp.n_expert == 256 && hp.n_expert_used == 8 && hp.n_ff_exp[0] == 512 && hp.indexer_top_k == 2048);

    // Small model with per-layer head_count_kv array.
    const auto base = small_hparam_kvs();
    CHECK_MSG(open_kvs(base, "small_hp.gguf", &m, &err), err);
    CHECK_MSG(load_qwen4_hparams(m, &hp, &err), err);
    CHECK(hp.n_head_kv == (std::vector<uint32_t>{0, 0, 0, 2, 0, 0, 0, 2}));
    CHECK(hp.ple_n_heads == 4 && hp.ple_mult_for(0) && hp.ple_mult_for(0)[2] == kMult[2] && !hp.ple_mult_for(1));

    // recurrent_layers as bool flags and as index list (consistent with interval).
    const std::string p = "qwen4exp.";
    CHECK(open_kvs(replace_kv(base, kv_arr_bool(p + "attention.recurrent_layers", {1, 1, 1, 0, 1, 1, 1, 0})), "rl1.gguf", &m,
                   &err));
    CHECK_MSG(load_qwen4_hparams(m, &hp, &err), err);
    CHECK(open_kvs(drop_kv(replace_kv(base, kv_arr_u32(p + "attention.recurrent_layers", {0, 1, 2, 4, 5, 6})),
                           p + "full_attention_interval"),
                   "rl2.gguf", &m, &err));
    CHECK_MSG(load_qwen4_hparams(m, &hp, &err), err);
    CHECK(hp.is_recurrent(0) && !hp.is_recurrent(3) && !hp.is_recurrent(7) && hp.full_attention_interval == 0);

    struct Bad {
        std::vector<KV> kvs;
        const char* needle;
    };
    const Bad bad[] = {
        {replace_kv(base, kv_str("general.architecture", "qwen3next")), "unsupported architecture"},
        {drop_kv(base, p + "block_count"), "block_count"},
        {replace_kv(base, kv_u32(p + "embedding_length", 0)), "non-zero"},
        {replace_kv(base, kv_u32(p + "hyper_connection.count", 1)), "must be > 1"},
        {replace_kv(base, kv_arr_u32(p + "attention.head_count_kv", {2, 2})), "per-layer array"},
        {replace_kv(base, kv_arr_u32(p + "attention.head_count_kv", {2, 2, 2, 3, 2, 2, 2, 2})), "invalid head_count"},
        {replace_kv(base, kv_arr_u32(p + "ple.layers", {8})), ">= block_count"},
        {replace_kv(base, kv_arr_u32(p + "ple.layers", {2, 2})), "duplicate"},
        {replace_kv(base, kv_arr_u64(p + "ple.layer_multipliers", {1, 2})), "layer_multipliers"},
        {replace_kv(base, kv_arr_u64(p + "ple.head_offsets", {0, 1, 2})), "head_offsets"},
        {replace_kv(base, kv_arr_u64(p + "ple.head_vocab_sizes", {7, 0, 13, 17})), "zero entry"},
        {replace_kv(base, kv_arr_u64(p + "ple.head_vocab_sizes", {7, 11, 13, 0xFFFFFFFFull})), "uint32"},
        {replace_kv(base, kv_arr_i64(p + "ple.head_offsets", {0, -7, 18, 31})), "negative"},
        {replace_kv(base, kv_u32(p + "ple.ngram_size", 1)), "ngram_size"},
        {replace_kv(base, kv_i32(p + "ple.eos_token_id", -1)), "eos_token_id"},
        {replace_kv(base, kv_f32(p + "attention.layer_norm_rms_epsilon", 0.0f)), "epsilon"},
        {replace_kv(base, kv_u32(p + "expert_used_count", 9)), "expert_used_count"},
        {replace_kv(base, kv_arr_bool(p + "attention.recurrent_layers", {1, 1, 0, 1, 1, 1, 1, 0})), "disagrees"},
        {drop_kv(base, p + "full_attention_interval"), "full_attention_interval or"},
        {replace_kv(base, kv_str(p + "block_count", "8")), "block_count"},
    };
    int i = 0;
    for (const auto& b : bad) {
        const std::string name = "badhp" + std::to_string(i++) + ".gguf";
        CHECK_MSG(open_kvs(b.kvs, name, &m, &err), err);
        err.clear();
        const bool ok = load_qwen4_hparams(m, &hp, &err);
        CHECK_MSG(!ok && err.find(b.needle) != std::string::npos, std::string(b.needle) + " got: " + err);
    }
}

// ===========================================================================
// 3. Dequantization (independent packers + hand-derived literals)
// ===========================================================================
static const int8_t kRefIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static void put16(std::vector<uint8_t>& v, size_t off, uint16_t x) {
    v[off] = static_cast<uint8_t>(x & 0xFF);
    v[off + 1] = static_cast<uint8_t>(x >> 8);
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static std::vector<float> deq(GGMLType t, const std::vector<uint8_t>& src, int64_t n) {
    std::vector<float> out(static_cast<size_t>(n), -12345.0f);
    std::string err;
    if (!dequant_row(t, src.data(), out.data(), n, &err)) {
        std::fprintf(stderr, "    dequant_row(%s) failed: %s\n", ggml_type_name(t), err.c_str());
    }
    return out;
}

static double ref_f16(uint16_t h) {
    const int sign = (h >> 15) ? -1 : 1;
    const int e = (h >> 10) & 31;
    const int m = h & 1023;
    if (e == 0) return sign * std::ldexp(static_cast<double>(m), -24);
    if (e == 31) return m ? std::numeric_limits<double>::quiet_NaN() : sign * std::numeric_limits<double>::infinity();
    return sign * std::ldexp(static_cast<double>(1024 + m), e - 25);
}

static void test_f16_bf16() {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = f16_to_f32(static_cast<uint16_t>(h));
        const double r = ref_f16(static_cast<uint16_t>(h));
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        if (std::isnan(r)) {
            // NaN: payload preserved, sign preserved.
            const uint32_t want = (static_cast<uint32_t>(h & 0x8000) << 16) | 0x7F800000u | ((h & 0x3FFu) << 13);
            if (!std::isnan(f) || bits != want) ++bad;
        } else if (static_cast<double>(f) != r || std::signbit(f) != std::signbit(r)) {
            ++bad;
        }
#if defined(__FLT16_MAX__)
        _Float16 hf;
        const uint16_t hh = static_cast<uint16_t>(h);
        std::memcpy(&hf, &hh, 2);
        const float cf = static_cast<float>(hf);
        if (!(std::isnan(cf) ? std::isnan(f) : (cf == f && std::signbit(cf) == std::signbit(f)))) ++bad;
#endif
        // bf16: exactly the upper half of the float32 pattern.
        const float b = bf16_to_f32(static_cast<uint16_t>(h));
        uint32_t bb;
        std::memcpy(&bb, &b, 4);
        if (bb != (h << 16)) ++bad;
    }
    CHECK_MSG(bad == 0, std::to_string(bad) + " mismatches");
    CHECK(f16_to_f32(0x3C00) == 1.0f && f16_to_f32(0xC000) == -2.0f && f16_to_f32(0x0001) == std::ldexp(1.0f, -24));
    CHECK(f16_to_f32(0x7BFF) == 65504.0f && std::isinf(f16_to_f32(0x7C00)) && std::isnan(f16_to_f32(0x7E00)));
    CHECK(std::signbit(f16_to_f32(0x8000)) && f16_to_f32(0x8000) == 0.0f);
    CHECK(bf16_to_f32(0x3F80) == 1.0f && bf16_to_f32(0xC000) == -2.0f && bf16_to_f32(0x0001) == std::ldexp(1.0f, -133));
}

static void test_dequant_plain() {
    Rng rng(6);
    const int64_t n = 64;
    std::vector<float> vals(n);
    for (auto& v : vals) v = rng.uniform(-100, 100);
    std::vector<uint8_t> f32(n * 4);
    std::memcpy(f32.data(), vals.data(), f32.size());
    CHECK(same_bits(deq(GGMLType::F32, f32, n), vals));
    std::vector<uint8_t> f16(n * 2), bf(n * 2);
    std::vector<float> e16(n), ebf(n);
    for (int64_t i = 0; i < n; ++i) {
        const auto h = static_cast<uint16_t>(rng.next() & 0x7BFF);  // finite
        put16(f16, static_cast<size_t>(2 * i), h);
        e16[static_cast<size_t>(i)] = static_cast<float>(ref_f16(h));
        const auto bh = static_cast<uint16_t>(rng.next());
        put16(bf, static_cast<size_t>(2 * i), bh);
        const uint32_t bits = static_cast<uint32_t>(bh) << 16;
        std::memcpy(&ebf[static_cast<size_t>(i)], &bits, 4);
    }
    CHECK(same_bits(deq(GGMLType::F16, f16, n), e16));
    CHECK(same_bits(deq(GGMLType::BF16, bf, n), ebf));
}

static void test_dequant_q4_0_q5_0_q8_0_iq4nl() {
    Rng rng(7);
    const int nb = 3;
    const uint16_t dh[3] = {0x3800, 0xB400, 0x4000};  // 0.5, -0.25, 2.0
    // Q4_0
    {
        std::vector<uint8_t> blk(18 * nb, 0);
        std::vector<float> exp(32 * nb);
        for (int b = 0; b < nb; ++b) {
            put16(blk, 18 * b, dh[b]);
            for (int e = 0; e < 32; ++e) {
                const uint32_t q = rng.u32(16);
                const int j = e % 16;
                blk[18 * b + 2 + j] |= static_cast<uint8_t>(e < 16 ? q : q << 4);
                exp[32 * b + e] = static_cast<float>((static_cast<int>(q) - 8) * ref_f16(dh[b]));
            }
        }
        CHECK(same_bits(deq(GGMLType::Q4_0, blk, 32 * nb), exp));
        // Hand literal: d = 1.0, qs[0] = 0x9F -> y[0] = 15-8 = 7, y[16] = 9-8 = 1; qs[1] = 0x00 -> -8, -8.
        std::vector<uint8_t> lit(18, 0x88);
        put16(lit, 0, 0x3C00);
        lit[2] = 0x9F;
        lit[3] = 0x00;
        const auto y = deq(GGMLType::Q4_0, lit, 32);
        CHECK(y[0] == 7.0f && y[16] == 1.0f && y[1] == -8.0f && y[17] == -8.0f && y[2] == 0.0f && y[31] == 0.0f);
    }
    // Q5_0
    {
        std::vector<uint8_t> blk(22 * nb, 0);
        std::vector<float> exp(32 * nb);
        for (int b = 0; b < nb; ++b) {
            put16(blk, 22 * b, dh[b]);
            uint32_t qh = 0;
            for (int e = 0; e < 32; ++e) {
                const uint32_t q = rng.u32(32);
                const int j = e % 16;
                blk[22 * b + 6 + j] |= static_cast<uint8_t>(e < 16 ? (q & 15) : (q & 15) << 4);
                if (q & 16) qh |= 1u << e;
                exp[32 * b + e] = static_cast<float>((static_cast<int>(q) - 16) * ref_f16(dh[b]));
            }
            for (int k = 0; k < 4; ++k) blk[22 * b + 2 + k] = static_cast<uint8_t>(qh >> (8 * k));
        }
        CHECK(same_bits(deq(GGMLType::Q5_0, blk, 32 * nb), exp));
    }
    // Q8_0
    {
        std::vector<uint8_t> blk(34 * nb, 0);
        std::vector<float> exp(32 * nb);
        for (int b = 0; b < nb; ++b) {
            put16(blk, 34 * b, dh[b]);
            for (int e = 0; e < 32; ++e) {
                const auto q = static_cast<int8_t>(rng.next());
                blk[34 * b + 2 + e] = static_cast<uint8_t>(q);
                exp[32 * b + e] = static_cast<float>(q * ref_f16(dh[b]));
            }
        }
        CHECK(same_bits(deq(GGMLType::Q8_0, blk, 32 * nb), exp));
    }
    // IQ4_NL
    {
        std::vector<uint8_t> blk(18 * nb, 0);
        std::vector<float> exp(32 * nb);
        for (int b = 0; b < nb; ++b) {
            put16(blk, 18 * b, dh[b]);
            for (int e = 0; e < 32; ++e) {
                const uint32_t q = rng.u32(16);
                blk[18 * b + 2 + e % 16] |= static_cast<uint8_t>(e < 16 ? q : q << 4);
                exp[32 * b + e] = static_cast<float>(ref_f16(dh[b]) * kRefIQ4NL[q]);
            }
        }
        CHECK(same_bits(deq(GGMLType::IQ4_NL, blk, 32 * nb), exp));
    }
}

// Packs 8 (scale, min) 6-bit pairs into the 12-byte K-quant scale block.
static void pack_k4_scales(uint8_t* s, const uint8_t sc[8], const uint8_t mn[8]) {
    for (int j = 0; j < 4; ++j) {
        s[j] = static_cast<uint8_t>((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
        s[j + 4] = static_cast<uint8_t>((mn[j] & 63) | ((mn[j + 4] >> 4) << 6));
        s[j + 8] = static_cast<uint8_t>((sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4));
    }
}

static void test_dequant_k_quants() {
    Rng rng(8);
    const int nb = 2;
    // Q4_K / Q5_K: y = d * sc[sb] * q - dmin * m[sb], sb = e / 32;
    // q nibble: chunk c = e / 64, low nibble of qs[c*32 + l] for e%64 < 32, else high nibble.
    for (int five = 0; five < 2; ++five) {
        const size_t bs = five ? 176 : 144;
        std::vector<uint8_t> blk(bs * nb, 0);
        std::vector<float> exp(256 * nb);
        for (int b = 0; b < nb; ++b) {
            uint8_t* x = blk.data() + bs * b;
            const uint16_t d = b ? 0x3400 : 0x3800, dmin = b ? 0x3000 : 0x2C00;  // 0.25/0.125, 0.5/0.0625
            put16(blk, bs * b, d);
            put16(blk, bs * b + 2, dmin);
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>(rng.u32(64));
                mn[j] = static_cast<uint8_t>(rng.u32(64));
            }
            sc[7] = 63;  // exercise the high-bit packing paths
            mn[5] = 63;
            pack_k4_scales(x + 4, sc, mn);
            uint8_t* qh = x + 16;
            uint8_t* qs = x + (five ? 48 : 16);
            for (int e = 0; e < 256; ++e) {
                const uint32_t q = rng.u32(five ? 32 : 16);
                const int c = e / 64, r = e % 64, l = r % 32;
                qs[c * 32 + l] |= static_cast<uint8_t>(r < 32 ? (q & 15) : (q & 15) << 4);
                if (five && (q & 16)) qh[l] |= static_cast<uint8_t>(1u << (2 * c + (r < 32 ? 0 : 1)));
                const int sb = e / 32;
                exp[256 * b + e] = static_cast<float>(ref_f16(d) * sc[sb] * q - ref_f16(dmin) * mn[sb]);
            }
        }
        CHECK_MSG(same_bits(deq(five ? GGMLType::Q5_K : GGMLType::Q4_K, blk, 256 * nb), exp), five ? "Q5_K" : "Q4_K");
    }
    // Hand literal Q4_K: d = dmin = 1.0; scales[0] = 0x42 (sc0 = 2, sc4 hi bits = 1),
    // scales[4] = 0x01 (m0 = 1), scales[8] = 0x31 (sc4 lo = 1, m4 lo = 3) -> sc4 = 17, m4 = 3.
    {
        std::vector<uint8_t> lit(144, 0);
        put16(lit, 0, 0x3C00);
        put16(lit, 2, 0x3C00);
        lit[4 + 0] = 0x42;
        lit[4 + 4] = 0x01;
        lit[4 + 8] = 0x31;
        lit[16 + 0] = 0x53;   // elem 0 = 3 (sub-block 0), elem 32 = 5 (sub-block 1: sc = m = 0)
        lit[16 + 64] = 0x07;  // elem 128 = 7 (sub-block 4)
        const auto y = deq(GGMLType::Q4_K, lit, 256);
        CHECK(y[0] == 5.0f);    // 1*2*3 - 1*1
        CHECK(y[1] == -1.0f);   // 1*2*0 - 1
        CHECK(y[32] == 0.0f);   // sc1 = m1 = 0
        CHECK(y[128] == 116.0f);  // 1*17*7 - 3
        CHECK(y[129] == -3.0f);
    }
    // Q6_K: y = d * sc[e/16] * (q - 32), q 6-bit.
    {
        std::vector<uint8_t> blk(210 * nb, 0);
        std::vector<float> exp(256 * nb);
        for (int b = 0; b < nb; ++b) {
            uint8_t* x = blk.data() + 210 * b;
            const uint16_t d = b ? 0xB800 : 0x3800;  // -0.5, 0.5
            put16(blk, 210 * b + 208, d);
            int8_t sc[16];
            for (int k = 0; k < 16; ++k) {
                sc[k] = static_cast<int8_t>(rng.next());
                x[192 + k] = static_cast<uint8_t>(sc[k]);
            }
            sc[3] = -128;
            x[192 + 3] = 0x80;
            for (int e = 0; e < 256; ++e) {
                const uint32_t q = rng.u32(64);
                const int half = e / 128, p = e % 128, quarter = p / 32, l = p % 32;
                uint8_t* ql = x + half * 64;
                uint8_t* qh = x + 128 + half * 32;
                const int ql_idx = l + (quarter & 1 ? 32 : 0);
                ql[ql_idx] |= static_cast<uint8_t>(quarter < 2 ? (q & 15) : (q & 15) << 4);
                qh[l] |= static_cast<uint8_t>((q >> 4) << (2 * quarter));
                exp[256 * b + e] = static_cast<float>(ref_f16(d) * sc[e / 16] * (static_cast<int>(q) - 32));
            }
        }
        CHECK_MSG(same_bits(deq(GGMLType::Q6_K, blk, 256 * nb), exp), "Q6_K");
    }
    // IQ4_XS: y = d * (ls[ib] - 32) * kvalues[idx], ls 6-bit split into scales_l nibble + scales_h 2 bits.
    {
        std::vector<uint8_t> blk(136 * nb, 0);
        std::vector<float> exp(256 * nb);
        for (int b = 0; b < nb; ++b) {
            uint8_t* x = blk.data() + 136 * b;
            const uint16_t d = b ? 0x3000 : 0x3400;
            put16(blk, 136 * b, d);
            uint16_t sh = 0;
            int ls[8];
            for (int ib = 0; ib < 8; ++ib) {
                ls[ib] = static_cast<int>(rng.u32(64));
                if (ib == 2) ls[ib] = 63;
                if (ib == 5) ls[ib] = 0;
                x[4 + ib / 2] |= static_cast<uint8_t>((ls[ib] & 15) << (4 * (ib % 2)));
                sh = static_cast<uint16_t>(sh | ((ls[ib] >> 4) << (2 * ib)));
            }
            put16(blk, 136 * b + 2, sh);
            for (int e = 0; e < 256; ++e) {
                const uint32_t q = rng.u32(16);
                const int ib = e / 32, j = e % 32;
                x[8 + ib * 16 + j % 16] |= static_cast<uint8_t>(j < 16 ? q : q << 4);
                exp[256 * b + e] = static_cast<float>(ref_f16(d) * (ls[ib] - 32) * kRefIQ4NL[q]);
            }
        }
        CHECK_MSG(same_bits(deq(GGMLType::IQ4_XS, blk, 256 * nb), exp), "IQ4_XS");
    }
}

static void test_dequant_fail_closed() {
    std::vector<uint8_t> buf(1024, 0);
    std::vector<float> out(1024);
    std::string err;
    CHECK(!dequant_row(GGMLType::Q4_K, buf.data(), out.data(), 128, &err) && err.find("multiple") != std::string::npos);
    CHECK(!dequant_row(GGMLType::Q8_0, buf.data(), out.data(), 33, &err));
    CHECK(!dequant_row(GGMLType::F32, buf.data(), out.data(), 0, &err));
    CHECK(!dequant_row(GGMLType::F32, buf.data(), out.data(), -32, &err));
    CHECK(!dequant_row(GGMLType::Q2_K, buf.data(), out.data(), 256, &err) && err.find("unsupported") != std::string::npos);
    CHECK(!dequant_row(GGMLType::Q4_1, buf.data(), out.data(), 32, &err));
    CHECK(!dequant_row(static_cast<GGMLType>(4), buf.data(), out.data(), 32, &err));
    CHECK(!dequant_row(GGMLType::F32, nullptr, out.data(), 32, &err));
    const GGMLType ok[] = {GGMLType::F32,  GGMLType::F16,  GGMLType::BF16, GGMLType::Q4_0,   GGMLType::Q5_0,  GGMLType::Q8_0,
                           GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::IQ4_NL, GGMLType::IQ4_XS};
    for (GGMLType t : ok) CHECK(dequant_supported(t));
}

// ===========================================================================
// 4. PLE n-gram hash
// ===========================================================================
static Qwen4HParams small_hp() {
    GGUFModel m;
    std::string err;
    Qwen4HParams hp;
    if (!open_kvs(small_hparam_kvs(), "hash_hp.gguf", &m, &err) || !load_qwen4_hparams(m, &hp, &err)) {
        std::fprintf(stderr, "small_hp: %s\n", err.c_str());
    }
    return hp;
}

static uint32_t ref_row(const int32_t* ctx, int n, int h) {
    uint64_t mixed = 0;
    for (int j = 0; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * kMult[j];
    return static_cast<uint32_t>(mixed % kVocab[h] + kOffs[h]);
}

static void test_ple_hash() {
    const Qwen4HParams hp = small_hp();
    const int32_t E = kPleEos;
    // Hand-derived windows (ARCHITECTURE.md §2.3): seq = [10, E, 20, 30, 40]
    const std::vector<int32_t> seq = {10, E, 20, 30, 40};
    const int32_t want[5][3] = {
        {10, E, E},   // no predecessor -> cut
        {E, 10, E},   // own EOS does not cut its own context; s=2 missing -> cut
        {20, E, E},   // predecessor is EOS -> cut at s=1
        {30, 20, E},  // s=2 predecessor is EOS -> cut at s=2
        {40, 30, 20}, // full window
    };
    for (size_t t = 0; t < seq.size(); ++t) {
        int32_t ctx[3] = {-9, -9, -9};
        ple_build_context(seq, t, 3, E, ctx);
        CHECK_MSG(ctx[0] == want[t][0] && ctx[1] == want[t][1] && ctx[2] == want[t][2], "t=" + std::to_string(t));
    }
    // Negative predecessor ids are "missing" and cut.
    {
        const std::vector<int32_t> s2 = {-1, 7, 8};
        int32_t ctx[3];
        ple_build_context(s2, 2, 3, E, ctx);
        CHECK(ctx[0] == 8 && ctx[1] == 7 && ctx[2] == E);
    }
    std::vector<uint32_t> rows;
    std::string err;
    CHECK_MSG(compute_ple_rows(seq, {}, hp, kRows, &rows, &err), err);
    CHECK(rows.size() == seq.size() * 4);
    for (size_t t = 0; t < seq.size() && rows.size() == seq.size() * 4; ++t) {
        for (int n = 2; n <= 3; ++n) {
            for (int g = 0; g < 2; ++g) {
                const int h = (n - 2) * 2 + g;
                CHECK(rows[t * 4 + static_cast<size_t>(h)] == ref_row(want[t], n, h));
                CHECK(rows[t * 4 + static_cast<size_t>(h)] >= kOffs[h] && rows[t * 4 + static_cast<size_t>(h)] < kOffs[h] + kVocab[h]);
            }
        }
    }
    // Hand-computed wraparound value for t=4, n=3, h=2.
    {
        const uint64_t mixed = (40ull * kMult[0]) ^ (30ull * kMult[1]) ^ (20ull * kMult[2]);
        CHECK(rows.size() == 20 && rows[4 * 4 + 2] == static_cast<uint32_t>(mixed % 13 + 18));
    }
    // Chunked with history == whole sequence (including EOS across the boundary).
    Rng rng(9);
    std::vector<int32_t> longseq(200);
    for (auto& t : longseq) t = rng.u32(6) == 0 ? E : static_cast<int32_t>(rng.u32(100000));
    std::vector<uint32_t> whole;
    CHECK(compute_ple_rows(longseq, {}, hp, kRows, &whole, &err));
    std::vector<uint32_t> chunked;
    size_t pos = 0;
    const size_t chunks[] = {1, 2, 37, 1, 59, 100};
    for (size_t c : chunks) {
        std::vector<uint32_t> part;
        const std::span<const int32_t> all(longseq);
        CHECK(compute_ple_rows(all.subspan(pos, c), all.subspan(0, pos), hp, kRows, &part, &err));
        chunked.insert(chunked.end(), part.begin(), part.end());
        pos += c;
    }
    CHECK(chunked == whole);
    // Failure modes.
    const std::vector<int32_t> neg = {5, -2};
    CHECK(!compute_ple_rows(neg, {}, hp, kRows, &rows, &err) && err.find("negative") != std::string::npos);
    CHECK(!compute_ple_rows(seq, {}, hp, 40, &rows, &err) && err.find("out of range") != std::string::npos);
    Qwen4HParams broken = hp;
    broken.ple_multipliers.resize(2);
    CHECK(!compute_ple_rows(seq, {}, broken, kRows, &rows, &err));
}

// ===========================================================================
// 5. F_NOCACHE Engram gather
// ===========================================================================
namespace io_fake {
int opens = 0, nocache_calls = 0, closes = 0, preads = 0;
int mode = 0;  // 0 real, 1 nocache fails, 2 short+EINTR, 3 EOF, 4 EIO, 5 open fails
int real_open(const char* p) {
    ++opens;
    if (mode == 5) {
        errno = ENOENT;
        return -1;
    }
    return default_engram_io().open_ro(p);
}
int nocache(int fd) {
    ++nocache_calls;
    if (mode == 1) {
        errno = EINVAL;
        return -1;
    }
    return ::fcntl(fd, F_NOCACHE, 1);
}
ssize_t pread_f(int fd, void* buf, size_t n, off_t off) {
    ++preads;
    if (mode == 2) {
        if (preads % 2 == 0) {
            errno = EINTR;
            return -1;
        }
        return ::pread(fd, buf, std::min<size_t>(n, 7), off);
    }
    if (mode == 3) return 0;
    if (mode == 4) {
        errno = EIO;
        return -1;
    }
    return ::pread(fd, buf, n, off);
}
int close_f(int fd) {
    ++closes;
    return ::close(fd);
}
EngramIo io() { return EngramIo{real_open, nocache, pread_f, close_f}; }
void reset(int m) {
    opens = nocache_calls = closes = preads = 0;
    mode = m;
}
}  // namespace io_fake

static std::vector<uint8_t> random_rows(uint32_t type, Rng& rng) {
    uint64_t rb = 0;
    ggml_row_bytes(static_cast<GGMLType>(type), kRowElems, &rb);
    auto bytes = rand_bytes(rng, rb * kRows);
    // Keep fp16/bf16 scale fields finite so values compare cleanly as numbers too.
    if (type == 1 || type == 30) {
        for (size_t i = 1; i < bytes.size(); i += 2) bytes[i] &= 0x3B;
    }
    return bytes;
}

static void test_engram_gather() {
    const Qwen4HParams hp = small_hp();
    Rng rng(10);
    const uint32_t types[] = {0, 1, 30, 2, 6, 8, 12, 13, 14, 20, 23};
    for (uint32_t ty : types) {
        const auto rows_bytes = random_rows(ty, rng);
        const ModelFiles mf = write_model("engram_t" + std::to_string(ty), false, ty, rows_bytes);
        GGUFModel m;
        std::string err;
        CHECK_MSG(m.open(mf.path, &err), err);
        EngramTable et;
        io_fake::reset(0);
        CHECK_MSG(et.open(m, hp, &err, io_fake::io()), err);
        CHECK(io_fake::nocache_calls == 1 && et.is_open());
        const uint64_t rb = et.row_bytes();
        const std::vector<uint32_t> want = {3, 0, 47, 3, 18};
        std::vector<float> got(want.size() * kRowElems);
        CHECK_MSG(et.gather_rows(want, got.data(), &err), err);
        for (size_t i = 0; i < want.size(); ++i) {
            std::vector<uint8_t> raw(rows_bytes.begin() + static_cast<std::ptrdiff_t>(want[i] * rb),
                                     rows_bytes.begin() + static_cast<std::ptrdiff_t>((want[i] + 1) * rb));
            const auto ref = deq(static_cast<GGMLType>(ty), raw, static_cast<int64_t>(kRowElems));
            CHECK_MSG(std::memcmp(ref.data(), got.data() + i * kRowElems, kRowElems * 4) == 0,
                      std::string(ggml_type_name(static_cast<GGMLType>(ty))) + " row " + std::to_string(want[i]));
        }
        // Only the requested rows were read: one pread per row, row_bytes each.
        CHECK(et.rows_read() == want.size() && et.bytes_read() == want.size() * rb);
        CHECK(io_fake::preads == static_cast<int>(want.size()));
        CHECK(et.bytes_read() < kRows * rb);
        // Out-of-range row fails closed.
        const std::vector<uint32_t> oob = {static_cast<uint32_t>(kRows)};
        CHECK(!et.gather_rows(oob, got.data(), &err) && err.find(">= n_rows") != std::string::npos);
        et.close();
        CHECK(io_fake::closes == 1);
    }
}

static void test_engram_fail_closed_and_io() {
    const Qwen4HParams hp = small_hp();
    const ModelFiles mf = write_model("engram_io", false);
    GGUFModel m;
    std::string err;
    CHECK_MSG(m.open(mf.path, &err), err);
    // The real syscall wrapper sets F_NOCACHE on a real fd and fails on a bad fd.
    {
        const int fd = ::open(mf.path.c_str(), O_RDONLY);
        CHECK(fd >= 0 && default_engram_io().set_nocache(fd) == 0);
        if (fd >= 0) ::close(fd);
        CHECK(default_engram_io().set_nocache(-1) == -1);
    }
    // fcntl(F_NOCACHE) failure: refuse to open, fd closed, no reads.
    {
        EngramTable et;
        io_fake::reset(1);
        CHECK(!et.open(m, hp, &err, io_fake::io()) && err.find("F_NOCACHE") != std::string::npos);
        CHECK(!et.is_open() && io_fake::opens == 1 && io_fake::closes == 1 && io_fake::preads == 0);
        std::vector<float> out(kRowElems);
        const std::vector<uint32_t> r = {0};
        CHECK(!et.gather_rows(r, out.data(), &err) && err.find("not open") != std::string::npos);
    }
    // open() failure.
    {
        EngramTable et;
        io_fake::reset(5);
        CHECK(!et.open(m, hp, &err, io_fake::io()) && err.find("cannot open") != std::string::npos);
    }
    // Partial reads + EINTR are looped to completion with identical results.
    {
        EngramTable a, b;
        io_fake::reset(0);
        CHECK(a.open(m, hp, &err, io_fake::io()));
        const std::vector<uint32_t> rows = {5, 6, 47};
        std::vector<float> ra(rows.size() * kRowElems), rb(rows.size() * kRowElems);
        CHECK(a.gather_rows(rows, ra.data(), &err));
        io_fake::reset(2);
        CHECK(b.open(m, hp, &err, io_fake::io()));
        CHECK_MSG(b.gather_rows(rows, rb.data(), &err), err);
        CHECK(same_bits(ra, rb));
        CHECK(io_fake::preads > 3 * 34 * 8 / 7);  // many partial reads happened
        // Row 5 against the file bytes (Q8_0).
        std::vector<uint8_t> raw(mf.engram_bytes.begin() + 5 * 272, mf.engram_bytes.begin() + 6 * 272);
        CHECK(std::memcmp(deq(GGMLType::Q8_0, raw, kRowElems).data(), ra.data(), kRowElems * 4) == 0);
    }
    // EOF and EIO surface as errors.
    {
        EngramTable et;
        io_fake::reset(0);
        CHECK(et.open(m, hp, &err, io_fake::io()));
        std::vector<float> out(kRowElems);
        const std::vector<uint32_t> r = {1};
        io_fake::mode = 3;
        CHECK(!et.gather_rows(r, out.data(), &err) && err.find("EOF") != std::string::npos);
        io_fake::mode = 4;
        CHECK(!et.gather_rows(r, out.data(), &err) && err.find("pread failed") != std::string::npos);
        io_fake::mode = 0;
    }
    // pread_exact refuses offset overflow.
    {
        char c;
        CHECK(!pread_exact(default_engram_io(), 0, &c, 1, UINT64_MAX, &err) && err.find("overflow") != std::string::npos);
    }
    // Head ranges beyond the table / unsupported type / missing tensor fail closed.
    {
        Qwen4HParams big = hp;
        big.ple_head_vocab_sizes[3] = 18;  // 31 + 18 > 48
        EngramTable et;
        CHECK(!et.open(m, big, &err) && err.find("exceed table rows") != std::string::npos);
        Qwen4HParams wrong_w = hp;
        wrong_w.n_embd_per_layer = 100;
        CHECK(!et.open(m, wrong_w, &err) && err.find("embedding_length_per_layer") != std::string::npos);
    }
    {
        Rng rng(11);
        const ModelFiles q2 = write_model("engram_q2k", false, 10, rand_bytes(rng, 84 * kRows));
        GGUFModel m2;
        CHECK(m2.open(q2.path, &err));
        EngramTable et;
        CHECK(!et.open(m2, hp, &err) && err.find("unsupported Engram type") != std::string::npos);
    }
    {
        const std::string p = tmp_path("no_engram.gguf");
        write_file(p, build_gguf(small_hparam_kvs(), {}));
        GGUFModel m3;
        CHECK(m3.open(p, &err));
        EngramTable et;
        CHECK(!et.open(m3, hp, &err) && err.find("not found") != std::string::npos);
    }
}

static void test_engram_scale_and_split() {
    const Qwen4HParams hp = small_hp();
    std::string err;
    // Scalar F32 scale = 0.5 and per-column F16 scale.
    std::vector<uint8_t> s32(4);
    const float half = 0.5f;
    std::memcpy(s32.data(), &half, 4);
    std::vector<uint8_t> s16(kRowElems * 2);
    for (uint64_t k = 0; k < kRowElems; ++k) put16(s16, 2 * k, k % 2 ? 0x4000 : 0x3400);  // 2.0 / 0.25
    const ModelFiles base = write_model("scale_none", false);
    const ModelFiles sc1 = write_model("scale_scalar", false, 8, base.engram_bytes,
                                       {{"per_layer_token_embd.scale", {1}, 0, s32}});
    const ModelFiles sc2 = write_model("scale_col", true, 8, base.engram_bytes,
                                       {{"per_layer_token_embd.scale", {kRowElems}, 1, s16}});
    GGUFModel m0, m1, m2;
    CHECK(m0.open(base.path, &err) && m1.open(sc1.path, &err));
    CHECK_MSG(m2.open(sc2.path, &err), err);
    EngramTable e0, e1, e2;
    CHECK(e0.open(m0, hp, &err) && e0.scale_size() == 0);
    CHECK_MSG(e1.open(m1, hp, &err), err);
    CHECK(e1.scale_size() == 1);
    CHECK_MSG(e2.open(m2, hp, &err), err);
    CHECK(e2.scale_size() == kRowElems);
    // Split model: the Engram tensor lives in shard 2 and is read from that file.
    CHECK(e2.path().find("-00002-of-00002.gguf") != std::string::npos);
    CHECK(m2.find_tensor(kEngramTensorName)->shard_index == 1);
    const std::vector<uint32_t> rows = {9, 30};
    std::vector<float> r0(2 * kRowElems), r1(2 * kRowElems), r2(2 * kRowElems);
    CHECK(e0.gather_rows(rows, r0.data(), &err) && e1.gather_rows(rows, r1.data(), &err) &&
          e2.gather_rows(rows, r2.data(), &err));
    int bad = 0;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (r1[i] != r0[i] * 0.5f) ++bad;
        if (r2[i] != r0[i] * ((i % kRowElems) % 2 ? 2.0f : 0.25f)) ++bad;
    }
    CHECK_MSG(bad == 0, std::to_string(bad));
    // Wrong-shaped scale is rejected.
    const ModelFiles sc3 = write_model("scale_bad", false, 8, base.engram_bytes,
                                       {{"per_layer_token_embd.scale", {2}, 0, std::vector<uint8_t>(8)}});
    GGUFModel m3;
    CHECK(m3.open(sc3.path, &err));
    EngramTable e3;
    CHECK(!e3.open(m3, hp, &err) && err.find("scale") != std::string::npos);
}

// ===========================================================================
// 6. Layer-2 PLE forward
// ===========================================================================
struct PleFixture {
    PleDims dims;
    std::vector<float> key, value, nk, nq, nc, conv;
    PleWeights w;
    void init(const PleDims& d, uint64_t seed, bool broadcast_norms = false) {
        dims = d;
        Rng r(seed);
        const uint32_t C = d.channels();
        auto fill = [&](std::vector<float>& v, size_t n, float lo, float hi) {
            v.resize(n);
            for (auto& x : v) x = r.uniform(lo, hi);
        };
        fill(key, static_cast<size_t>(C) * d.emb_dim, -0.5f, 0.5f);
        fill(value, static_cast<size_t>(d.n_embd) * d.emb_dim, -0.5f, 0.5f);
        const size_t nl = broadcast_norms ? d.n_embd : C;
        fill(nk, nl, 0.5f, 1.5f);
        fill(nq, nl, 0.5f, 1.5f);
        fill(nc, nl, 0.5f, 1.5f);
        fill(conv, static_cast<size_t>(C) * d.conv_kernel, -1.0f, 1.0f);
        w.key = key.data();
        w.value = value.data();
        w.norm_key = nk.data();
        w.norm_query = nq.data();
        w.norm_conv = nc.data();
        w.norm_key_len = w.norm_query_len = w.norm_conv_len = nl;
        w.conv = conv.data();
    }
};

// Independent whole-sequence reference: zero-padded causal dilated conv over
// the full normalized history (no rolling state), plus the per-stream scores.
static std::vector<double> ref_ple(const PleFixture& f, const std::vector<float>& hidden, const std::vector<float>& emb,
                                   size_t T, uint32_t dilation, int* n_neg, int* n_pos) {
    const PleDims& d = f.dims;
    const uint32_t n = d.n_embd, S = d.n_streams, C = d.channels(), E = d.emb_dim, K = d.conv_kernel;
    auto wv = [&](const std::vector<float>& w, size_t i) { return static_cast<double>(w[i % w.size()]); };
    auto rms = [&](const std::vector<double>& x, const std::vector<float>& w) {
        std::vector<double> y(C);
        for (uint32_t s = 0; s < S; ++s) {
            double ss = 0;
            for (uint32_t j = 0; j < n; ++j) ss += x[s * n + j] * x[s * n + j];
            const double r = std::sqrt(ss / n + static_cast<double>(d.eps));
            for (uint32_t j = 0; j < n; ++j) y[s * n + j] = x[s * n + j] / r * wv(w, s * n + j);
        }
        return y;
    };
    std::vector<std::vector<double>> xs(T);
    std::vector<double> out(T * C);
    for (size_t t = 0; t < T; ++t) {
        std::vector<double> key(C, 0), val(n, 0), h(C);
        for (uint32_t o = 0; o < C; ++o)
            for (uint32_t i = 0; i < E; ++i) key[o] += static_cast<double>(f.key[o * E + i]) * emb[t * E + i];
        for (uint32_t o = 0; o < n; ++o)
            for (uint32_t i = 0; i < E; ++i) val[o] += static_cast<double>(f.value[o * E + i]) * emb[t * E + i];
        for (uint32_t c = 0; c < C; ++c) h[c] = hidden[t * C + c];
        const auto kn = rms(key, f.nk), qn = rms(h, f.nq);
        std::vector<double> gated(C);
        for (uint32_t s = 0; s < S; ++s) {
            double dot = 0;
            for (uint32_t j = 0; j < n; ++j) dot += kn[s * n + j] * qn[s * n + j];
            const double sc = dot / std::sqrt(static_cast<double>(n));
            (sc < 0 ? *n_neg : *n_pos) += 1;
            const double sg = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0);
            const double g = 1.0 / (1.0 + std::exp(-(sg * std::sqrt(std::max(std::fabs(sc), 1e-6)))));
            for (uint32_t j = 0; j < n; ++j) gated[s * n + j] = val[j] * g;
        }
        xs[t] = rms(gated, f.nc);
        for (uint32_t c = 0; c < C; ++c) {
            double acc = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const long src = static_cast<long>(t) - static_cast<long>((K - 1 - k) * dilation);
                if (src >= 0) acc += static_cast<double>(f.conv[c * K + k]) * xs[static_cast<size_t>(src)][c];
            }
            out[t * C + c] = h[c] + gated[c] + acc / (1.0 + std::exp(-acc));
        }
    }
    return out;
}

static void test_signed_sqrt_gate() {
    auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    CHECK(ple_signed_sqrt_gate(0.0) == 0.5 && ple_signed_sqrt_gate(-0.0) == 0.5);
    CHECK(std::fabs(ple_signed_sqrt_gate(4.0) - sig(2.0)) < 1e-15);
    CHECK(std::fabs(ple_signed_sqrt_gate(-4.0) - sig(-2.0)) < 1e-15);
    CHECK(std::fabs(ple_signed_sqrt_gate(1e-9) - sig(1e-3)) < 1e-15);   // clamp to 1e-6 before sqrt
    CHECK(std::fabs(ple_signed_sqrt_gate(-1e-9) - sig(-1e-3)) < 1e-15);
    CHECK(ple_signed_sqrt_gate(-0.25) < 0.5);  // sign preserved (a missing sgn would give > 0.5)
    for (double s : {-1e300, -1e6, 1e6, 1e300}) {  // saturates cleanly, never NaN
        const double g = ple_signed_sqrt_gate(s);
        CHECK(std::isfinite(g) && g >= 0.0 && g <= 1.0);
    }
    for (double s : {-300.0, -3.0, -1e-300, 1e-300, 0.7, 300.0}) {
        const double g = ple_signed_sqrt_gate(s);
        CHECK(std::isfinite(g) && g > 0.0 && g < 1.0);
        CHECK(std::fabs(g + ple_signed_sqrt_gate(-s) - 1.0) < 1e-12);
    }
}

static void test_ple_forward() {
    PleDims d;
    d.n_embd = 8;
    d.n_streams = 4;
    d.emb_dim = 12;
    d.conv_kernel = 4;
    d.dilation = 3;
    d.eps = 1e-6f;
    CHECK(d.hist_len() == 9 && d.channels() == 32);
    for (int bc = 0; bc < 2; ++bc) {
        PleFixture f;
        f.init(d, 100 + static_cast<uint64_t>(bc), bc == 1);
        const size_t T = 23;
        Rng r(200);
        std::vector<float> hidden(T * d.channels()), emb(T * d.emb_dim);
        for (auto& x : hidden) x = r.uniform(-2, 2);
        for (auto& x : emb) x = r.uniform(-1, 1);
        std::string err;

        PleConvState st_full;
        st_full.init(d);
        std::vector<float> out_full(hidden.size());
        CHECK_MSG(ple_layer_forward(d, f.w, hidden.data(), emb.data(), T, &st_full, out_full.data(), &err), err);

        int neg = 0, pos = 0;
        const auto ref = ref_ple(f, hidden, emb, T, d.dilation, &neg, &pos);
        double max_err = 0;
        for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - out_full[i]));
        CHECK_MSG(max_err < 1e-5, "max_err=" + std::to_string(max_err));
        CHECK(neg > 0 && pos > 0);  // both gate signs exercised

        // A dilation-1 conv (wrong) must be detectably different.
        int n2 = 0, p2 = 0;
        const auto wrong = ref_ple(f, hidden, emb, T, 1, &n2, &p2);
        double diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) diff = std::max(diff, std::fabs(wrong[i] - out_full[i]));
        CHECK(diff > 1e-3);

        // Token-by-token and uneven chunks: bit-identical outputs and state.
        PleConvState st_step;
        st_step.init(d);
        std::vector<float> out_step(hidden.size());
        for (size_t t = 0; t < T; ++t) {
            CHECK(ple_layer_forward(d, f.w, hidden.data() + t * d.channels(), emb.data() + t * d.emb_dim, 1, &st_step,
                                    out_step.data() + t * d.channels(), &err));
        }
        CHECK(same_bits(out_full, out_step));
        PleConvState st_chunk;
        st_chunk.init(d);
        std::vector<float> out_chunk(hidden.size());
        size_t p = 0;
        for (size_t c : {size_t(2), size_t(9), size_t(1), size_t(4), size_t(7)}) {
            CHECK(ple_layer_forward(d, f.w, hidden.data() + p * d.channels(), emb.data() + p * d.emb_dim, c, &st_chunk,
                                    out_chunk.data() + p * d.channels(), &err));
            p += c;
        }
        CHECK(p == T && same_bits(out_full, out_chunk));
        bool state_eq = true;
        for (uint32_t lag = 1; lag <= d.hist_len(); ++lag)
            for (uint32_t ch = 0; ch < d.channels(); ++ch)
                state_eq = state_eq && st_full.at(lag, ch) == st_step.at(lag, ch) && st_full.at(lag, ch) == st_chunk.at(lag, ch);
        CHECK(state_eq);

        // reset() reproduces the run from the sequence start.
        st_step.reset();
        std::vector<float> again(hidden.size());
        CHECK(ple_layer_forward(d, f.w, hidden.data(), emb.data(), T, &st_step, again.data(), &err));
        CHECK(same_bits(out_full, again));
    }
}

static void test_ple_forward_real_dims_and_errors() {
    // Real Qwen4 dims from hparams: 2048 x 4 streams, kernel 4, dilation 3, hist 9.
    GGUFModel m;
    std::string err;
    Qwen4HParams hp;
    CHECK(open_kvs(real_hparam_kvs(), "real_hp2.gguf", &m, &err) && load_qwen4_hparams(m, &hp, &err));
    const PleDims d = PleDims::from_hparams(hp, 4);  // ple_head_dim 4 -> emb_dim 64 (small)
    CHECK(d.n_embd == 2048 && d.n_streams == 4 && d.channels() == 8192 && d.dilation == 3 && d.hist_len() == 9 &&
          d.emb_dim == 64 && d.conv_kernel == 4);
    PleFixture f;
    f.init(d, 300);
    const size_t T = 12;
    Rng r(301);
    std::vector<float> hidden(T * d.channels()), emb(T * d.emb_dim);
    for (auto& x : hidden) x = r.uniform(-1, 1);
    for (auto& x : emb) x = r.uniform(-1, 1);
    PleConvState a, b;
    a.init(d);
    b.init(d);
    std::vector<float> oa(hidden.size()), ob(hidden.size());
    CHECK(ple_layer_forward(d, f.w, hidden.data(), emb.data(), T, &a, oa.data(), &err));
    for (size_t t = 0; t < T; ++t)
        CHECK(ple_layer_forward(d, f.w, hidden.data() + t * d.channels(), emb.data() + t * d.emb_dim, 1, &b,
                                ob.data() + t * d.channels(), &err));
    CHECK(same_bits(oa, ob));
    int neg = 0, pos = 0;
    const auto ref = ref_ple(f, hidden, emb, T, 3, &neg, &pos);
    double max_err = 0;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - oa[i]));
    CHECK_MSG(max_err < 1e-4, std::to_string(max_err));

    // Fail-closed paths.
    PleConvState uninit;
    CHECK(!ple_layer_forward(d, f.w, hidden.data(), emb.data(), 1, &uninit, oa.data(), &err) &&
          err.find("state") != std::string::npos);
    PleWeights bad = f.w;
    bad.norm_key_len = 7;
    CHECK(!ple_layer_forward(d, bad, hidden.data(), emb.data(), 1, &a, oa.data(), &err));
    bad = f.w;
    bad.conv = nullptr;
    CHECK(!ple_layer_forward(d, bad, hidden.data(), emb.data(), 1, &a, oa.data(), &err));
    PleDims dz = d;
    dz.dilation = 0;
    CHECK(!ple_layer_forward(dz, f.w, hidden.data(), emb.data(), 1, &a, oa.data(), &err));
    std::vector<float> nanh(d.channels(), std::numeric_limits<float>::quiet_NaN());
    CHECK(!ple_layer_forward(d, f.w, nanh.data(), emb.data(), 1, &a, oa.data(), &err) &&
          err.find("non-finite") != std::string::npos);
}

// ===========================================================================
// 7. Tokenizer
// ===========================================================================
static bool load_tok(Tokenizer* tok, const std::string& pre = "qwen35") {
    std::vector<KV> kvs = {kv_str("general.architecture", "qwen4exp")};
    add_tokenizer_kvs(kvs, make_vocab(), pre);
    GGUFModel m;
    std::string err;
    if (!open_kvs(kvs, "tok_" + pre + ".gguf", &m, &err) || !tok->load(m, &err)) {
        std::fprintf(stderr, "    tokenizer load failed: %s\n", err.c_str());
        return false;
    }
    return true;
}

static std::vector<std::string> split(std::string_view s, PreTokenizer k) {
    std::vector<std::string> out;
    for (const auto& [b, e] : pretokenize(s, k)) out.emplace_back(s.substr(b, e - b));
    return out;
}

static void test_unicode_utf8() {
    CHECK(ref_b2u(' ') == 0x120 && ref_b2u('\n') == 0x10A && ref_b2u(0xA0) == 0x142 && ref_b2u(0xAD) == 0x143);
    int bad = 0;
    for (int b = 0; b < 256; ++b) {
        if (byte_to_unicode(static_cast<uint8_t>(b)) != ref_b2u(static_cast<uint8_t>(b))) ++bad;
        if (unicode_to_byte(ref_b2u(static_cast<uint8_t>(b))) != b) ++bad;
    }
    CHECK(bad == 0);
    CHECK(unicode_to_byte(0x41) == 0x41 && unicode_to_byte(0x20) == -1 && unicode_to_byte(0x4F60) == -1);
    CHECK(unicode_class('a') == 1 && unicode_class(0x4F60) == 1 && unicode_class(0x0301) == 2 && unicode_class('7') == 3 &&
          unicode_class(0x0663) == 3 && unicode_class('!') == 0 && unicode_class(0x1F600) == 0 && unicode_class(0xE9) == 1);
    CHECK(unicode_is_whitespace(' ') && unicode_is_whitespace(0x3000) && unicode_is_whitespace(0x85) &&
          !unicode_is_whitespace('a') && !unicode_is_whitespace(0x200B));
    size_t len = 0;
    CHECK(utf8_decode_one("\xF0\x9F\x98\x80", 0, &len) == 0x1F600 && len == 4);
    CHECK(utf8_decode_one("\xE4\xBD\xA0", 0, &len) == 0x4F60 && len == 3);
    CHECK(utf8_decode_one("\xC0\x80", 0, &len) == 0xFFFD && len == 1);      // overlong
    CHECK(utf8_decode_one("\xED\xA0\x80", 0, &len) == 0xFFFD && len == 1);  // surrogate
    CHECK(utf8_decode_one("\xF5\x80\x80\x80", 0, &len) == 0xFFFD && len == 1);
    CHECK(utf8_decode_one("\xE4\xBD", 0, &len) == 0xFFFD && len == 1);      // truncated
    CHECK(utf8_decode_one("\xF4\x90\x80\x80", 0, &len) == 0xFFFD);          // > U+10FFFF
    CHECK(utf8_complete_prefix_len("ab\xE4\xBD") == 2);
    CHECK(utf8_complete_prefix_len("ab\xE4\xBD\xA0") == 5);
    CHECK(utf8_complete_prefix_len("\xF0\x9F\x98") == 0);
    CHECK(utf8_complete_prefix_len("a\xF0") == 1);
    CHECK(utf8_complete_prefix_len("a\xE0\x80") == 3);  // invalid prefix: nothing to wait for
    CHECK(utf8_complete_prefix_len("a\x80") == 2);
    CHECK(utf8_complete_prefix_len("") == 0);
}

static void test_pretokenizer() {
    const auto q2 = PreTokenizer::Qwen2, q35 = PreTokenizer::Qwen35;
    CHECK((split("Hello, world! 123 don't\n\n  x", q2) ==
           std::vector<std::string>{"Hello", ",", " world", "!", " ", "1", "2", "3", " don", "'t", "\n\n", " ", " x"}));
    CHECK((split("DON'T we'LL", q2) == std::vector<std::string>{"DON", "'T", " we", "'LL"}));
    CHECK((split("a  ", q2) == std::vector<std::string>{"a", "  "}));
    CHECK((split("a\r\n b", q2) == std::vector<std::string>{"a", "\r\n", " b"}));
    CHECK((split("!!\n\nx", q2) == std::vector<std::string>{"!!\n\n", "x"}));
    CHECK((split(" ...", q2) == std::vector<std::string>{" ..."}));
    // Combining mark: Qwen2 treats U+0301 as a prefix of the next letter run; Qwen3.5 keeps it in the run.
    CHECK((split("e\xCC\x81x", q2) == std::vector<std::string>{"e", "\xCC\x81x"}));
    CHECK((split("e\xCC\x81x", q35) == std::vector<std::string>{"e\xCC\x81x"}));
    // Multi-byte letters / numbers / symbols.
    CHECK((split("caf\xC3\xA9 \xE4\xBD\xA0\xE5\xA5\xBD\xF0\x9F\x98\x80\xD9\xA3", q35) ==
           std::vector<std::string>{"caf\xC3\xA9", " \xE4\xBD\xA0\xE5\xA5\xBD", "\xF0\x9F\x98\x80", "\xD9\xA3"}));
    // Invalid UTF-8 bytes survive as their own pre-tokens (exact byte coverage).
    const std::string inv = "a\xFF\xFE b";
    std::string joined;
    for (const auto& s : split(inv, q35)) joined += s;
    CHECK(joined == inv);
}

static void test_tokenizer() {
    Tokenizer tok;
    CHECK(load_tok(&tok));
    const SynthVocab v = make_vocab();
    CHECK(tok.n_vocab() == v.tokens.size() && tok.n_merges() == v.merges.size() && tok.n_special() == 7);
    CHECK(tok.eos_id() == v.id("<|im_end|>") && tok.bos_id() == v.id("<|endoftext|>"));
    CHECK(tok.pre() == PreTokenizer::Qwen35);
    std::vector<int32_t> ids;
    std::string err, out;

    CHECK(tok.encode("hello world", &ids, &err));
    CHECK((ids == std::vector<int32_t>{v.id(bl("hello")), v.id(bl(" world"))}));
    // Rank priority (not left-to-right): "b c" (rank 9) beats "a b" (rank 10); "x y" beats "y z".
    CHECK(tok.encode("abc", &ids, &err) && (ids == std::vector<int32_t>{v.id("a"), v.id("bc")}));
    CHECK(tok.encode("xyz", &ids, &err) && (ids == std::vector<int32_t>{v.id("xy"), v.id("z")}));
    // Multi-byte UTF-8: é merges to one token; 你 and 😀 fall back to byte tokens.
    const std::string mb = "\xC3\xA9\xE4\xBD\xA0\xF0\x9F\x98\x80";
    CHECK(tok.encode(mb, &ids, &err));
    std::vector<int32_t> want_mb = {v.id(bl("\xC3\xA9"))};
    for (unsigned char c : std::string("\xE4\xBD\xA0\xF0\x9F\x98\x80")) want_mb.push_back(c);  // byte ids == byte values
    CHECK(ids == want_mb);
    CHECK(tok.decode(ids, &out, &err) && out == mb);

    // Special tokens are atomic, longest match wins, and parse_special=false disables them.
    const std::string chat = "<|im_start|>user\nhello<|im_end|><tool_call><tool><think>x</think>";
    CHECK(tok.encode(chat, &ids, &err));
    CHECK((ids == std::vector<int32_t>{v.id("<|im_start|>"), v.id("u"), v.id("s"), v.id("e"), v.id("r"), v.id(bl("\n")),
                                       v.id(bl("hello")), v.id("<|im_end|>"), v.id("<tool_call>"), v.id("<tool>"),
                                       v.id("<think>"), v.id("x"), v.id("</think>")}));
    CHECK(tok.decode(ids, &out, &err) && out == chat);
    CHECK(tok.encode("<|im_start|>", &ids, &err, false));
    CHECK(ids.size() == 12 && std::find(ids.begin(), ids.end(), v.id("<|im_start|>")) == ids.end());
    CHECK(tok.encode("<|im_sta", &ids, &err) && ids.size() == 8);  // partial special: plain bytes

    // Exact byte round trip for arbitrary (including invalid UTF-8) input.
    Rng rng(12);
    int rt_bad = 0;
    for (int it = 0; it < 300; ++it) {
        std::string s;
        const size_t n = rng.u32(40);
        for (size_t k = 0; k < n; ++k) {
            const uint32_t pick = rng.u32(6);
            if (pick == 0) s += "<|im_end|>";
            else if (pick == 1) s += "\xE4\xBD\xA0";
            else if (pick == 2) s += " hello";
            else s.push_back(static_cast<char>(rng.next()));
        }
        if (!tok.encode(s, &ids, &err) || !tok.decode(ids, &out, &err) || out != s) ++rt_bad;
    }
    CHECK_MSG(rt_bad == 0, std::to_string(rt_bad));

    // decode_piece and failure modes.
    CHECK(tok.decode_piece(v.id(bl(" world")), &out, &err) && out == " world");
    CHECK(tok.decode_piece(v.id("[UNUSED]"), &out, &err) && out.empty());
    CHECK(!tok.decode_piece(-1, &out, &err) && !tok.decode_piece(static_cast<int32_t>(v.tokens.size()), &out, &err));
    CHECK(tok.token_type(v.id("<think>")) == TokenType::USER_DEFINED && tok.token_type(v.id("<|im_end|>")) == TokenType::CONTROL);

    // No quadratic blowup: long single word, long mixed text, many specials.
    const auto t0 = std::chrono::steady_clock::now();
    std::string longw(200000, 'a');
    CHECK(tok.encode(longw, &ids, &err) && ids.size() == 200000);
    std::string mixed;
    for (int i = 0; i < 40000; ++i) mixed += (i % 7 == 0) ? "<|im_end|>" : (i % 3 ? "hello " : "abc\xE4\xBD\xA0");
    CHECK(tok.encode(mixed, &ids, &err) && tok.decode(ids, &out, &err) && out == mixed);
    std::string hl;
    for (int i = 0; i < 50000; ++i) hl += "hel";
    CHECK(tok.encode(hl, &ids, &err) && tok.decode(ids, &out, &err) && out == hl);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK_MSG(secs < 10.0, std::to_string(secs) + "s");

    // Qwen2 pre-tokenizer variant loads too; unknown variants / models fail closed.
    Tokenizer t2;
    CHECK(load_tok(&t2, "qwen2") && t2.pre() == PreTokenizer::Qwen2);
    {
        std::vector<KV> kvs = {kv_str("general.architecture", "qwen4exp")};
        add_tokenizer_kvs(kvs, make_vocab(), "llama-bpe");
        GGUFModel m;
        Tokenizer t3;
        CHECK(open_kvs(kvs, "tok_bad_pre.gguf", &m, &err) && !t3.load(m, &err) && err.find("pre") != std::string::npos);
        auto k2 = replace_kv(kvs, kv_str("tokenizer.ggml.pre", "qwen2"));
        k2 = replace_kv(k2, kv_str("tokenizer.ggml.model", "llama"));
        CHECK(open_kvs(k2, "tok_bad_model.gguf", &m, &err) && !t3.load(m, &err));
        auto k3 = replace_kv(replace_kv(kvs, kv_str("tokenizer.ggml.pre", "qwen2")), kv_arr_i32("tokenizer.ggml.token_type", {1, 1}));
        CHECK(open_kvs(k3, "tok_bad_types.gguf", &m, &err) && !t3.load(m, &err) && err.find("token_type") != std::string::npos);
        auto k4 = replace_kv(replace_kv(kvs, kv_str("tokenizer.ggml.pre", "qwen2")), kv_arr_str("tokenizer.ggml.merges", {"ab"}));
        CHECK(open_kvs(k4, "tok_bad_merge.gguf", &m, &err) && !t3.load(m, &err) && err.find("merge") != std::string::npos);
        auto k5 = replace_kv(replace_kv(kvs, kv_str("tokenizer.ggml.pre", "qwen2")), kv_u32("tokenizer.ggml.eos_token_id", 100000));
        CHECK(open_kvs(k5, "tok_bad_eos.gguf", &m, &err) && !t3.load(m, &err) && err.find("eos") != std::string::npos);
    }
}

static void test_chat_format() {
    std::string out, err;
    const std::vector<ChatMessage> msgs = {{"system", "You are Cal."}, {"user", "hi"}};
    CHECK(format_chat(msgs, true, &out, &err));
    const std::string turns = "<|im_start|>system\nYou are Cal.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                              "<|im_start|>assistant\n<think>";
    const std::string high = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
    CHECK(out == high + turns);
    CHECK(format_chat(msgs, false, &out, &err));
    CHECK(out == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" + turns + "</think>");
    const std::vector<ChatMessage> multi = {
        {"user", "q1"}, {"assistant", "a1", {}, {}, {}, "r1"}, {"user", "q2"}, {"assistant", "a2", {}, {}, {}, "r2"}};
    CHECK(format_chat(multi, true, &out, &err, false));
    CHECK(out == high + "<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>r1</think>a1<|im_end|>\n"
                        "<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>r2</think>a2<|im_end|>\n");
    CHECK(!format_chat({{"tool", "x"}}, true, &out, &err) && err.find("role") != std::string::npos);
    // The formatted prompt tokenizes with atomic control tokens.
    Tokenizer tok;
    CHECK(load_tok(&tok));
    const SynthVocab v = make_vocab();
    std::vector<int32_t> ids;
    CHECK(format_chat({{"user", "hello"}}, false, &out, &err) && tok.encode(out, &ids, &err));
    CHECK(!ids.empty() && ids.front() == v.id("<|im_start|>"));
    CHECK(std::count(ids.begin(), ids.end(), v.id("<|im_start|>")) == 3 &&
          std::count(ids.begin(), ids.end(), v.id("<|im_end|>")) == 2 &&
          std::count(ids.begin(), ids.end(), v.id("<think>")) == 1 &&
          std::count(ids.begin(), ids.end(), v.id("</think>")) == 1);
    std::string back;
    CHECK(tok.decode(ids, &back, &err) && back == out);
}

// ===========================================================================
// 8. --inspect smoke
// ===========================================================================
static int run_capture(const std::string& cmd, std::string* out) {
    out->clear();
    FILE* p = ::popen((cmd + " 2>&1").c_str(), "r");
    if (!p) return -1;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) out->append(buf, n);
    const int st = ::pclose(p);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static void test_inspect(const char* bin) {
    CHECK_MSG(bin != nullptr, "test_slice1 needs the qwen4-metal binary path as argv[1]");
    if (!bin) return;
    const ModelFiles single = write_model("inspect_single", false);
    const ModelFiles split = write_model("inspect_split", true);
    std::string out;
    for (const ModelFiles* mf : {&single, &split}) {
        const int rc = run_capture(std::string("'") + bin + "' --inspect '" + mf->path + "'", &out);
        CHECK_MSG(rc == 0, out);
        CHECK_MSG(out.find("architecture: qwen4exp") != std::string::npos, out);
        CHECK(out.find("hparams: n_layer=8 n_embd=64") != std::string::npos);
        CHECK(out.find("attention_ids=[3,7]") != std::string::npos);
        CHECK(out.find("ple: layers=[2] ngram_size=3 heads_per_ngram=2 n_heads=4 conv_kernel=4 dilation=3 hist=9") !=
              std::string::npos);
        CHECK(out.find("tensors: total=3") != std::string::npos);
        CHECK(out.find("type Q8_0") != std::string::npos);
        CHECK(out.find("tokenizer: model=gpt2 pre=qwen35") != std::string::npos);
        CHECK(out.find("engram: F_NOCACHE open OK") != std::string::npos);
        CHECK(out.find("rows_read=1 bytes_read=272") != std::string::npos);
        CHECK(out.find("finite=yes") != std::string::npos);
        CHECK(out.find("inspect: OK") != std::string::npos);
    }
    CHECK(out.find("shards=2") != std::string::npos && out.find("shard=2") != std::string::npos);
    // Malformed input fails loudly with a non-zero exit.
    const std::string bad = tmp_path("inspect_bad.gguf");
    write_file(bad, build_gguf({}, {}, 32, 2));
    CHECK(run_capture(std::string("'") + bin + "' --inspect '" + bad + "'", &out) == 1 &&
          out.find("inspect: FAILED") != std::string::npos && out.find("version 2") != std::string::npos);
    CHECK(run_capture(std::string("'") + bin + "' --inspect", &out) == 2);
    CHECK(run_capture(std::string("'") + bin + "' --version", &out) == 0);
}

// ===========================================================================
int main(int argc, char** argv) {
    const char* tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice1_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!::mkdtemp(buf.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    g_tmpdir = buf.data();
    std::printf("test_slice1 (tmp %s)\n", g_tmpdir.c_str());

    run_test("gguf: type traits", test_type_traits);
    run_test("gguf: valid single file + accessors", test_gguf_valid_single);
    run_test("gguf: alignment", test_gguf_alignment);
    run_test("gguf: malformed / overflow headers", test_gguf_malformed);
    run_test("gguf: every-prefix truncation + fuzz", test_gguf_truncation_and_fuzz);
    run_test("gguf: split shards", test_gguf_split);
    run_test("hparams: qwen4exp load + validation", test_hparams);
    run_test("dequant: f16/bf16 exhaustive", test_f16_bf16);
    run_test("dequant: F32/F16/BF16 rows", test_dequant_plain);
    run_test("dequant: Q4_0/Q5_0/Q8_0/IQ4_NL", test_dequant_q4_0_q5_0_q8_0_iq4nl);
    run_test("dequant: Q4_K/Q5_K/Q6_K/IQ4_XS", test_dequant_k_quants);
    run_test("dequant: fail closed", test_dequant_fail_closed);
    run_test("ple: n-gram hash + EOS cut", test_ple_hash);
    run_test("engram: F_NOCACHE pread gather (11 types)", test_engram_gather);
    run_test("engram: fail closed + partial I/O", test_engram_fail_closed_and_io);
    run_test("engram: scale + split shard", test_engram_scale_and_split);
    run_test("ple: signed-sqrt gate", test_signed_sqrt_gate);
    run_test("ple: forward, dilation, chunk == step", test_ple_forward);
    run_test("ple: real dims + fail closed", test_ple_forward_real_dims_and_errors);
    run_test("tokenizer: unicode + utf8", test_unicode_utf8);
    run_test("tokenizer: qwen2/qwen35 pre-tokenizer", test_pretokenizer);
    run_test("tokenizer: BPE, specials, round trip", test_tokenizer);
    run_test("tokenizer: Qwen4 ChatML", test_chat_format);
    run_test("cli: --inspect smoke", [&] { test_inspect(argc > 1 ? argv[1] : nullptr); });

    for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
    ::rmdir(g_tmpdir.c_str());
    if (g_failures) {
        std::printf("test_slice1: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
        return 1;
    }
    std::printf("test_slice1: PASS (%d checks)\n", g_checks);
    return 0;
}
