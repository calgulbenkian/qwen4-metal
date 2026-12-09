#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <pthread.h>
#include <unistd.h>

#include "dequant.hpp"
#include "engram.hpp"
#include "gguf.hpp"
#include "profiles.hpp"
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

namespace {

std::string join_u32(const std::vector<uint32_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s;
}

int inspect_fail(const std::string& msg) {
    std::fprintf(stderr, "inspect: FAILED: %s\n", msg.c_str());
    return 1;
}

// --inspect <gguf_path>: parse (single or split) GGUF, validate qwen4exp
// hparams + tokenizer, report the tensor inventory, and prove the Engram
// table opens with F_NOCACHE and serves a single pread() row. The Engram
// tensor is never mapped or read beyond that one row.
int run_inspect(const char* path) {
    std::string err;
    q4m::GGUFModel model;
    if (!model.open(path, &err)) return inspect_fail(err);

    const auto& shards = model.shards();
    std::printf("gguf: version=%u shards=%zu tensors=%zu kv=%zu\n", shards.front().version, shards.size(),
                model.tensors().size(), model.kv().size());
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto& sh = shards[i];
        std::printf("  shard %zu/%zu: %s size=%llu alignment=%u data_offset=%llu tensors=%zu kv=%zu\n", i + 1,
                    shards.size(), sh.path.c_str(), static_cast<unsigned long long>(sh.file_size), sh.alignment,
                    static_cast<unsigned long long>(sh.data_offset), sh.tensors.size(), sh.kv.size());
    }

    q4m::Qwen4HParams hp;
    if (!q4m::load_qwen4_hparams(model, &hp, &err)) return inspect_fail(err);
    std::printf("architecture: %s\n", hp.arch.c_str());
    std::printf("hparams: n_layer=%u n_embd=%u n_vocab=%u head_dim_k=%u head_dim_v=%u rms_eps=%g rope_base=%g rope_dim=%u",
                hp.n_layer, hp.n_embd, hp.n_vocab, hp.head_dim_k, hp.head_dim_v, static_cast<double>(hp.rms_eps),
                static_cast<double>(hp.rope_freq_base), hp.rope_dim);
    if (!hp.rope_sections.empty()) std::printf(" rope_sections=[%s]", join_u32(hp.rope_sections).c_str());
    std::printf("\n");
    std::printf("hparams: n_expert=%u n_expert_used=%u n_ff_exp[0]=%u n_ff_shexp=%u hc_count=%u hc_lowrank=%u\n",
                hp.n_expert, hp.n_expert_used, hp.n_ff_exp.front(), hp.n_ff_shexp, hp.hc_count, hp.hc_lowrank);
    std::printf("hparams: ssm conv_kernel=%u inner=%u state=%u dt_rank=%u groups=%u indexer heads=%u dim=%u top_k=%u\n",
                hp.ssm_d_conv, hp.ssm_d_inner, hp.ssm_d_state, hp.ssm_dt_rank, hp.ssm_n_group, hp.indexer_n_head,
                hp.indexer_head_dim, hp.indexer_top_k);
    std::vector<uint32_t> attn_layers;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_recurrent(il)) attn_layers.push_back(il);
    }
    std::printf("layers: recurrent=%zu attention=%zu attention_ids=[%s] full_attention_interval=%u\n",
                hp.n_layer - attn_layers.size(), attn_layers.size(), join_u32(attn_layers).c_str(),
                hp.full_attention_interval);
    std::printf("ple: layers=[%s] ngram_size=%u heads_per_ngram=%u n_heads=%u conv_kernel=%u dilation=%u hist=%u eos=%d\n",
                join_u32(hp.ple_layers).c_str(), hp.ple_ngram_size, hp.ple_heads_per_ngram, hp.ple_n_heads,
                hp.ple_conv_kernel, hp.ple_dilation, hp.ple_hist, hp.ple_eos_token_id);

    std::map<std::string, std::pair<size_t, unsigned long long>> by_type;
    unsigned long long total_bytes = 0;
    for (const auto& t : model.tensors()) {
        auto& e = by_type[q4m::ggml_type_name(t.type)];
        e.first++;
        e.second += t.nbytes;
        total_bytes += t.nbytes;
    }
    std::printf("tensors: total=%zu bytes=%llu\n", model.tensors().size(), total_bytes);
    for (const auto& [name, e] : by_type) {
        std::printf("  type %-8s count=%zu bytes=%llu\n", name.c_str(), e.first, e.second);
    }

    q4m::Tokenizer tok;
    if (!tok.load(model, &err)) return inspect_fail(err);
    std::printf("tokenizer: model=gpt2 pre=%s vocab=%zu merges=%zu specials=%zu bos=%d eos=%d\n",
                tok.pre_name().c_str(), tok.n_vocab(), tok.n_merges(), tok.n_special(), tok.bos_id(), tok.eos_id());

    q4m::EngramTable engram;
    if (!engram.open(model, hp, &err)) return inspect_fail(err);
    const q4m::GGUFTensorInfo* et = model.find_tensor(q4m::kEngramTensorName);
    std::printf("engram: tensor=%s shard=%u type=%s rows=%llu row_elems=%llu row_bytes=%llu abs_offset=%llu scale=%zu\n",
                q4m::kEngramTensorName, et->shard_index + 1, q4m::ggml_type_name(engram.type()),
                static_cast<unsigned long long>(engram.n_rows()), static_cast<unsigned long long>(engram.row_elems()),
                static_cast<unsigned long long>(engram.row_bytes()), static_cast<unsigned long long>(engram.abs_offset()),
                engram.scale_size());

    // Hash the first PLE row of a single sequence-start token and read it.
    const int32_t probe_tok = 0;
    std::vector<uint32_t> rows;
    if (!q4m::compute_ple_rows(std::span<const int32_t>(&probe_tok, 1), {}, hp, engram.n_rows(), &rows, &err)) {
        return inspect_fail(err);
    }
    std::vector<float> row(static_cast<size_t>(engram.row_elems()));
    if (!engram.gather_rows(std::span<const uint32_t>(rows.data(), 1), row.data(), &err)) return inspect_fail(err);
    bool finite = true;
    for (float v : row) finite = finite && std::isfinite(v);
    std::printf("engram: F_NOCACHE open OK; pread row %u (%llu bytes, rows_read=%llu bytes_read=%llu) first=[",
                rows[0], static_cast<unsigned long long>(engram.row_bytes()),
                static_cast<unsigned long long>(engram.rows_read()), static_cast<unsigned long long>(engram.bytes_read()));
    for (size_t i = 0; i < row.size() && i < 4; ++i) std::printf(i ? ", %g" : "%g", static_cast<double>(row[i]));
    std::printf("] finite=%s\n", finite ? "yes" : "no");
    if (!finite) return inspect_fail("Engram row contains non-finite values");
    std::printf("inspect: OK\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Generation (--prompt / --chat) and the private server (--serve)
// ---------------------------------------------------------------------------
struct GenOptions {
    std::string model;
    std::string prompt;
    std::string system;
    bool have_prompt = false;
    bool chat = false;
    bool serve = false;
    bool think = true;
    bool raw = false;
    uint32_t max_tokens = 4096;
    q4m::EngineOptions engine;
    q4m::SamplerParams sampling;
    // Host profile + explicit guardrail flags, resolved after parsing so an
    // explicit flag wins regardless of its position relative to --profile.
    std::string profile;
    q4m::GuardrailOverrides overrides;
    uint32_t idle_unload_sec = 0;
    uint16_t port = 8484;
    bool have_port = false;
    bool lazy_load = false;
};

void usage(FILE* f) {
    std::fprintf(f,
                 "usage:\n"
                 "  qwen4-metal --version\n"
                 "  qwen4-metal --inspect <gguf_path>\n"
                 "  qwen4-metal --model <gguf_path> (--prompt <text> | --chat | --serve) [options]\n"
                 "options:\n"
                 "  --profile NAME      host guardrails: macbook | m1-32gb | studio (explicit flags override)\n"
                 "  --system <text>     system message (chat template)\n"
                 "  --think | --no-think  enable / disable the <think> block (default: --think)\n"
                 "  --raw               feed --prompt verbatim (no chat template)\n"
                 "  --max-tokens N      tokens to generate per reply (default 4096)\n"
                 "  --max-ctx N         context capacity in tokens (default 4096)\n"
                 "  --ubatch N          prefill micro-batch tokens (default 256)\n"
                 "  --temp F --top-p F --min-p F --top-k N --seed N\n"
                 "                      sampling (defaults 0.7 / 0.95 / 0.08 / 0; --temp 0 = greedy)\n"
                 "  --max-gpu-gb F      cap on GPU memory (0 = uncapped)\n"
                 "  --min-free-gb F     refuse to load unless this much host RAM stays free\n"
                 "  --engram-cache-mb N opt-in RAM cache of raw Engram rows, 0..4096 MiB\n"
                 "                      (default 0: zero-RAM Engram, every row a direct NVMe read)\n"
                 "  --kv-cache TYPE     QSA KV cache storage: f32 | f16 | nvfp4 (default f32)\n"
                 "server (--serve; binds 127.0.0.1 only, never another interface):\n"
                 "  --port N            TCP port on 127.0.0.1 (default 8484; 0 = ephemeral)\n"
                 "  --idle-unload-sec N release the GPU after N idle seconds (0 = never)\n"
                 "  --lazy-load         start with no GPU memory; load on the first chat request\n"
                 "Generated text goes to stdout; telemetry goes to stderr. Nothing is written to disk.\n"
                 "In --serve mode prompts and replies stay in RAM and are never logged.\n");
}

bool parse_u64_arg(const char* s, uint64_t* out) {
    if (!s || !*s || *s == '-') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = v;
    return true;
}

bool parse_f64_arg(const char* s, double* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

// Returns 0 on success, 2 on a usage error.
int parse_gen_args(int argc, char** argv, GenOptions* o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        auto bad = [&](const char* what) {
            std::fprintf(stderr, "qwen4-metal: invalid or missing value for %s\n", what);
            return 2;
        };
        uint64_t u = 0;
        double f = 0;
        if (a == "--model" || a == "-m") {
            const char* v = val();
            if (!v) return bad("--model");
            o->model = v;
        } else if (a == "--prompt" || a == "-p") {
            const char* v = val();
            if (!v) return bad("--prompt");
            o->prompt = v;
            o->have_prompt = true;
        } else if (a == "--system") {
            const char* v = val();
            if (!v) return bad("--system");
            o->system = v;
        } else if (a == "--chat") {
            o->chat = true;
        } else if (a == "--think") {
            o->think = true;
        } else if (a == "--no-think") {
            o->think = false;
        } else if (a == "--raw") {
            o->raw = true;
        } else if (a == "--max-tokens") {
            if (!parse_u64_arg(val(), &u) || u > (1u << 24)) return bad("--max-tokens");
            o->max_tokens = static_cast<uint32_t>(u);
        } else if (a == "--max-ctx") {
            if (!parse_u64_arg(val(), &u) || u == 0 || u > (1u << 24)) return bad("--max-ctx");
            o->overrides.max_ctx = static_cast<uint32_t>(u);
        } else if (a == "--ubatch") {
            if (!parse_u64_arg(val(), &u) || u == 0 || u > 65536) return bad("--ubatch");
            o->overrides.max_ubatch = static_cast<uint32_t>(u);
        } else if (a == "--temp") {
            if (!parse_f64_arg(val(), &f) || f < 0) return bad("--temp");
            o->sampling.temperature = static_cast<float>(f);
        } else if (a == "--top-p") {
            if (!parse_f64_arg(val(), &f)) return bad("--top-p");
            o->sampling.top_p = static_cast<float>(f);
        } else if (a == "--min-p") {
            if (!parse_f64_arg(val(), &f)) return bad("--min-p");
            o->sampling.min_p = static_cast<float>(f);
        } else if (a == "--top-k") {
            if (!parse_u64_arg(val(), &u) || u > 0x7FFFFFFF) return bad("--top-k");
            o->sampling.top_k = static_cast<int32_t>(u);
        } else if (a == "--seed") {
            if (!parse_u64_arg(val(), &u)) return bad("--seed");
            o->sampling.seed = u;
        } else if (a == "--max-gpu-gb") {
            if (!parse_f64_arg(val(), &f) || f < 0 || f > 1e6) return bad("--max-gpu-gb");
            o->overrides.max_gpu_bytes =
                f == 0.0 ? 0 : std::max<uint64_t>(1, static_cast<uint64_t>(std::ceil(f * 1073741824.0)));
        } else if (a == "--min-free-gb") {
            if (!parse_f64_arg(val(), &f) || f < 0 || f > 1e6) return bad("--min-free-gb");
            o->overrides.min_free_ram_bytes =
                f == 0.0 ? 0 : std::max<uint64_t>(1, static_cast<uint64_t>(std::ceil(f * 1073741824.0)));
        } else if (a == "--engram-cache-mb") {
            if (!parse_u64_arg(val(), &u) || u > (q4m::kEngramMaxCacheBytes >> 20)) return bad("--engram-cache-mb");
            o->engine.engram_cache_bytes = u << 20;
        } else if (a == "--kv-cache") {
            const char* v = val();
            if (!v || !q4m::parse_kv_cache_type(v, &o->engine.kv_cache)) {
                std::fprintf(stderr, "qwen4-metal: invalid or missing value for --kv-cache (expected f32, f16 or nvfp4)\n");
                return 2;
            }
        } else if (a == "--profile") {
            const char* v = val();
            if (!v || !*v) return bad("--profile");
            o->profile = v;
        } else if (a == "--serve") {
            o->serve = true;
        } else if (a == "--port") {
            if (!parse_u64_arg(val(), &u) || u > 65535) return bad("--port");
            o->port = static_cast<uint16_t>(u);
            o->have_port = true;
        } else if (a == "--idle-unload-sec") {
            if (!parse_u64_arg(val(), &u) || u > 7u * 24u * 3600u) return bad("--idle-unload-sec");
            o->overrides.idle_unload_sec = static_cast<uint32_t>(u);
        } else if (a == "--lazy-load") {
            o->lazy_load = true;
        } else if (a == "--help" || a == "-h") {
            usage(stdout);
            std::exit(0);
        } else {
            std::fprintf(stderr, "qwen4-metal: unknown argument '%s'\n", a.c_str());
            usage(stderr);
            return 2;
        }
    }
    std::string err;
    if (o->model.empty()) {
        std::fprintf(stderr, "qwen4-metal: --model is required\n");
        return 2;
    }
    if (static_cast<int>(o->chat) + static_cast<int>(o->have_prompt) + static_cast<int>(o->serve) != 1) {
        std::fprintf(stderr, "qwen4-metal: pass exactly one of --prompt, --chat or --serve\n");
        return 2;
    }
    if ((o->chat || o->serve) && o->raw) {
        std::fprintf(stderr, "qwen4-metal: --raw applies to --prompt only\n");
        return 2;
    }
    if (!o->serve && (o->have_port || o->lazy_load || o->overrides.idle_unload_sec)) {
        std::fprintf(stderr, "qwen4-metal: --port, --lazy-load and --idle-unload-sec apply to --serve only\n");
        return 2;
    }
    // Defaults -> profile -> explicit flags (order-independent).
    q4m::Guardrails g;
    if (!q4m::resolve_guardrails(o->profile, o->overrides, &g, &err)) {
        std::fprintf(stderr, "qwen4-metal: --profile: %s\n", err.c_str());
        return 2;
    }
    o->engine.max_gpu_bytes = g.max_gpu_bytes;
    o->engine.min_free_ram_bytes = g.min_free_ram_bytes;
    o->engine.max_ctx = g.max_ctx;
    o->engine.max_ubatch = g.max_ubatch;
    o->idle_unload_sec = g.idle_unload_sec;
    if (!o->sampling.valid(&err)) {
        std::fprintf(stderr, "qwen4-metal: %s\n", err.c_str());
        return 2;
    }
    return 0;
}

double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Telemetry {
    uint64_t prefill_tokens = 0, decode_tokens = 0;
    double prefill_s = 0, decode_s = 0;
};

void print_telemetry(const Telemetry& t, q4m::Qwen4Engine& eng) {
    auto rate = [](uint64_t n, double s) { return s > 0 ? static_cast<double>(n) / s : 0.0; };
    std::fprintf(stderr,
                 "stats: prefill %llu tok in %.3f s (%.2f tok/s) | decode %llu tok in %.3f s (%.2f tok/s) | "
                 "gpu resident %.1f MB | engram nvme rows %llu bytes %llu | ctx %u/%u\n",
                 static_cast<unsigned long long>(t.prefill_tokens), t.prefill_s, rate(t.prefill_tokens, t.prefill_s),
                 static_cast<unsigned long long>(t.decode_tokens), t.decode_s, rate(t.decode_tokens, t.decode_s),
                 static_cast<double>(eng.allocated_bytes()) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(eng.engram_rows_read()),
                 static_cast<unsigned long long>(eng.engram_bytes_read()), eng.n_past(), eng.max_ctx());
    if (eng.engram_cache_bytes() > 0) {
        std::fprintf(stderr, "stats: engram cache %llu hits / %llu misses (%.1f MB RAM)\n",
                     static_cast<unsigned long long>(eng.engram_cache_hits()),
                     static_cast<unsigned long long>(eng.engram_cache_misses()),
                     static_cast<double>(eng.engram_cache_bytes()) / (1024.0 * 1024.0));
    }
}

struct Generator {
    q4m::Qwen4Engine& eng;
    const q4m::Tokenizer& tok;
    q4m::Sampler sampler;
    std::vector<int32_t> stops;
    Telemetry tel;

    bool is_stop(int32_t id) const { return std::find(stops.begin(), stops.end(), id) != stops.end(); }

    // Prefills `prompt` then streams up to max_tokens sampled tokens to stdout.
    // *last receives the final sampled token (a stop token, or a generated
    // token that has not been fed back yet; -1 if nothing was sampled).
    bool run(const std::vector<int32_t>& prompt, uint32_t max_tokens, int32_t* last, std::string* err) {
        *last = -1;
        std::vector<float> logits;
        const auto t0 = std::chrono::steady_clock::now();
        if (!eng.forward(prompt, &logits, err)) return false;
        tel.prefill_s += secs_since(t0);
        tel.prefill_tokens += prompt.size();
        q4m::Utf8Stream utf8;
        const auto t1 = std::chrono::steady_clock::now();
        uint64_t fed = 0;
        for (uint32_t i = 0; i < max_tokens; ++i) {
            const int32_t id = sampler.sample(logits, err);
            if (id < 0) return false;
            *last = id;
            if (is_stop(id)) break;
            std::string piece;
            if (!tok.decode_piece(id, &piece, err)) return false;
            const std::string out = utf8.push(piece);
            if (!out.empty()) {
                std::fwrite(out.data(), 1, out.size(), stdout);
                std::fflush(stdout);
            }
            if (i + 1 == max_tokens || eng.n_past() >= eng.max_ctx()) break;
            const int32_t one[1] = {id};
            if (!eng.forward(one, &logits, err)) return false;
            ++fed;
            *last = -1;
        }
        const std::string tail = utf8.finish();
        if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
        std::fflush(stdout);
        tel.decode_s += secs_since(t1);
        tel.decode_tokens += fed;
        return true;
    }
};

int gen_fail(const std::string& msg) {
    std::fprintf(stderr, "qwen4-metal: %s\n", msg.c_str());
    return 1;
}

void print_guardrails(const GenOptions& o) {
    if (o.profile.empty()) return;
    std::fprintf(stderr,
                 "profile: %s (max_gpu %.2f GiB, min_free %.2f GiB, max_ctx %u, ubatch %u, idle_unload %u s)\n",
                 o.profile.c_str(), static_cast<double>(o.engine.max_gpu_bytes) / 1073741824.0,
                 static_cast<double>(o.engine.min_free_ram_bytes) / 1073741824.0, o.engine.max_ctx,
                 o.engine.max_ubatch, o.idle_unload_sec);
}

// --serve: 127.0.0.1-only HTTP/SSE server until SIGINT / SIGTERM.
int run_serve(const GenOptions& o) {
    // Block the shutdown signals before any server thread exists (threads
    // inherit the mask), then take them synchronously with sigwait().
    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);
    std::signal(SIGPIPE, SIG_IGN);  // belt and braces: every socket also has SO_NOSIGPIPE

    q4m::ServerOptions so;
    so.model_path = o.model;
    so.profile = o.profile;
    so.engine = o.engine;
    so.port = o.port;
    so.idle_unload_sec = o.idle_unload_sec;
    so.lazy_load = o.lazy_load;
    so.think = o.think;
    so.max_tokens = o.max_tokens;
    so.sampling = o.sampling;
    so.system = o.system;
    q4m::Server srv(so);
    std::string err;
    if (!srv.start(&err)) return gen_fail("serve: " + err);
    std::fprintf(stderr, "serve: open http://127.0.0.1:%u/ (127.0.0.1 only, zero logging, kv_cache %s; Ctrl-C stops)\n",
                 static_cast<unsigned>(srv.bound_port()), q4m::kv_cache_type_name(o.engine.kv_cache));
    int sig = 0;
    while (sigwait(&sigs, &sig) != 0) {
    }
    std::fprintf(stderr, "serve: %s received; shutting down\n", sig == SIGINT ? "SIGINT" : "SIGTERM");
    srv.stop();
    return 0;
}

int run_generate(int argc, char** argv) {
    GenOptions o;
    if (const int rc = parse_gen_args(argc, argv, &o)) return rc;
    print_guardrails(o);
    if (o.serve) return run_serve(o);
    std::string err;
    q4m::Qwen4Engine eng;
    const auto tl = std::chrono::steady_clock::now();
    if (!eng.load(o.model, o.engine, &err)) return gen_fail("load failed: " + err);
    std::fprintf(stderr, "load: %s in %.2f s (%u layers, vocab %u, gpu resident %.1f MB, kv_cache %s)\n",
                 o.model.c_str(), secs_since(tl), eng.hparams().n_layer, eng.n_vocab(),
                 static_cast<double>(eng.allocated_bytes()) / (1024.0 * 1024.0),
                 q4m::kv_cache_type_name(o.engine.kv_cache));
    q4m::Tokenizer tok;
    if (!tok.load(eng.model(), &err)) return gen_fail("tokenizer: " + err);
    Generator g{eng, tok, q4m::Sampler(o.sampling), {}, {}};
    for (int32_t id : {tok.eos_id(), tok.token_id("<|im_end|>"), tok.token_id("<|endoftext|>")}) {
        if (id >= 0 && !g.is_stop(id)) g.stops.push_back(id);
    }
    auto encode = [&](const std::string& text, std::vector<int32_t>* ids) { return tok.encode(text, ids, &err, true); };

    if (!o.chat) {
        std::string text = o.prompt;
        if (!o.raw) {
            std::vector<q4m::ChatMessage> msgs;
            if (!o.system.empty()) msgs.push_back({"system", o.system});
            msgs.push_back({"user", o.prompt});
            if (!q4m::format_chat(msgs, o.think, &text, &err)) return gen_fail(err);
        }
        std::vector<int32_t> ids;
        if (!encode(text, &ids)) return gen_fail("encode: " + err);
        if (ids.empty()) return gen_fail("prompt encodes to zero tokens");
        int32_t last = -1;
        if (!g.run(ids, o.max_tokens, &last, &err)) return gen_fail(err);
        std::fputc('\n', stdout);
        print_telemetry(g.tel, eng);
        return 0;
    }

    // --chat: interactive private REPL (stdin lines; /reset, /exit). The
    // conversation lives only in memory and in the engine state.
    const bool tty = ::isatty(STDIN_FILENO) != 0;
    bool fresh = true;
    int32_t last = -1;
    std::string line;
    std::fprintf(stderr, "chat: type a message; /reset clears the conversation, /exit quits\n");
    while (true) {
        if (tty) std::fprintf(stderr, "> ");
        if (!std::getline(std::cin, line)) break;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset") {
            if (!eng.reset_state(&err)) return gen_fail(err);
            fresh = true;
            last = -1;
            std::fprintf(stderr, "chat: conversation reset\n");
            continue;
        }
        if (line.empty()) continue;
        auto encode_fresh = [&](const std::string& msg, std::vector<int32_t>* out_ids) -> bool {
            std::vector<q4m::ChatMessage> msgs;
            if (!o.system.empty()) msgs.push_back({"system", o.system});
            msgs.push_back({"user", msg});
            std::string formatted;
            if (!q4m::format_chat(msgs, o.think, &formatted, &err)) return false;
            out_ids->clear();
            return encode(formatted, out_ids);
        };
        std::vector<int32_t> ids;
        if (fresh) {
            if (!encode_fresh(line, &ids)) return gen_fail("encode: " + err);
        } else {
            // Close the previous assistant turn, then append the new user turn.
            const int32_t im_end = tok.token_id("<|im_end|>");
            if (last >= 0) ids.push_back(last);  // sampled but not yet fed (stop token or truncation)
            std::string text;
            if (last < 0 || last != im_end) text = "<|im_end|>";
            std::string turn;
            if (!q4m::format_chat({{"user", line}}, o.think, &turn, &err)) return gen_fail(err);
            text += "\n" + turn;
            std::vector<int32_t> more;
            if (!encode(text, &more)) return gen_fail("encode: " + err);
            ids.insert(ids.end(), more.begin(), more.end());
        }
        if (static_cast<uint64_t>(eng.n_past()) + ids.size() + 1 > eng.max_ctx()) {
            if (!fresh) {
                std::fprintf(stderr, "chat: context full (%u tokens); resetting conversation and retrying turn\n",
                             eng.n_past());
                if (!eng.reset_state(&err)) return gen_fail(err);
                fresh = true;
                last = -1;
                if (!encode_fresh(line, &ids)) return gen_fail("encode: " + err);
            }
            if (ids.size() + 1 > eng.max_ctx()) {
                std::fprintf(stderr, "chat: message alone (%zu tokens) exceeds max_ctx (%u); skipped\n", ids.size(),
                             eng.max_ctx());
                continue;
            }
        }
        const uint32_t room = eng.max_ctx() - eng.n_past() - static_cast<uint32_t>(ids.size());
        if (!g.run(ids, std::min(o.max_tokens, room), &last, &err)) return gen_fail(err);
        std::fputc('\n', stdout);
        std::fflush(stdout);
        fresh = false;
    }
    print_telemetry(g.tel, eng);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc > 1 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("qwen4-metal 0.1.0-bootstrap\n");
            return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--inspect") == 0) {
            if (argc != 3) {
                std::fprintf(stderr, "usage: qwen4-metal --inspect <gguf_path>\n");
                return 2;
            }
            return run_inspect(argv[2]);
        }
        if (argc > 1 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
            usage(stdout);
            return 0;
        }
        if (argc > 1) return run_generate(argc, argv);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "qwen4-metal: no Metal device available\n");
            return 1;
        }
        std::printf("qwen4-metal: device=%s maxBufferLength=%lluMB unified=%s\n",
                    [[dev name] UTF8String],
                    static_cast<unsigned long long>([dev maxBufferLength] / (1024ULL * 1024ULL)),
                    [dev hasUnifiedMemory] ? "yes" : "no");
        return 0;
    }
}
