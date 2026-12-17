#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <pthread.h>
#include <unistd.h>

#include <memory>

#include "dequant.hpp"
#include "engram.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "profiles.hpp"
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "speculative.hpp"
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

// --inspect <gguf_path> [--ple-gguf <path>]: parse (single or split) GGUF,
// validate qwen4exp hparams + tokenizer, report the tensor inventory, and
// prove the Engram table (the model's own, or the standalone --ple-gguf
// table) opens with F_NOCACHE and serves a single pread() row. The Engram
// tensor is never mapped or read beyond that one row.
int run_inspect(const char* path, const char* ple_path) {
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
    std::printf("layers: recurrent=%zu attention=%zu attention_ids=[%s] full_attention_interval=%u base=%u nextn=%u\n",
                hp.n_layer - attn_layers.size(), attn_layers.size(), join_u32(attn_layers).c_str(),
                hp.full_attention_interval, hp.base_layers(), hp.nextn_predict_layers);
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

    q4m::GGUFModel ple_model;
    const q4m::GGUFModel* esrc = &model;
    if (ple_path) {
        if (!ple_model.open(ple_path, &err)) return inspect_fail(std::string("--ple-gguf: ") + err);
        const q4m::GGUFTensorInfo* pti = ple_model.find_tensor(q4m::kEngramTensorName);
        if (!pti) return inspect_fail(std::string("--ple-gguf has no ") + q4m::kEngramTensorName);
        const q4m::GGUFTensorInfo* mti = model.find_tensor(q4m::kEngramTensorName);
        if (mti && mti->ne[0] != pti->ne[0]) {
            return inspect_fail("--ple-gguf row_elems " + std::to_string(pti->ne[0]) +
                                " does not match the model's embedded Engram row_elems " + std::to_string(mti->ne[0]));
        }
        esrc = &ple_model;
    }
    q4m::EngramTable engram;
    if (!engram.open(*esrc, hp, &err)) return inspect_fail(err);
    const q4m::GGUFTensorInfo* et = esrc->find_tensor(q4m::kEngramTensorName);
    std::printf("engram: tensor=%s shard=%u type=%s rows=%llu row_elems=%llu row_bytes=%llu abs_offset=%llu scale=%zu%s\n",
                q4m::kEngramTensorName, et->shard_index + 1, q4m::ggml_type_name(engram.type()),
                static_cast<unsigned long long>(engram.n_rows()), static_cast<unsigned long long>(engram.row_elems()),
                static_cast<unsigned long long>(engram.row_bytes()), static_cast<unsigned long long>(engram.abs_offset()),
                engram.scale_size(), ple_path ? " (external --ple-gguf)" : "");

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
    std::optional<bool> think;
    q4m::ReasoningEffort effort = q4m::ReasoningEffort::Unspecified;
    bool raw = false;
    uint32_t max_tokens = 4096;
    uint32_t dump_k = 0;
    q4m::EngineOptions engine;
    q4m::SamplerParams sampling;
    // Host profile + explicit guardrail flags, resolved after parsing so an
    // explicit flag wins regardless of its position relative to --profile.
    std::string profile;
    q4m::GuardrailOverrides overrides;
    uint32_t idle_unload_sec = 0;
    uint16_t port = 8484;
    bool have_port = false;
    int auth_token_fd = -1, ready_fd = -1;
    bool lazy_load = false;
    std::optional<size_t> turn_snap_max_tokens;
    std::optional<uint64_t> turn_snap_max_host_bytes;
    // --ppl (specs/SLICE-9-PLE-ROOFLINE.md §3.3).
    std::string ppl_path;
    bool have_ppl = false;
    uint32_t ppl_ctx = 0;  // 0 = min(max_ctx, 2048)
    bool have_ppl_ctx = false;
    uint32_t ppl_stride = 0;
    bool have_ppl_stride = false;
    uint64_t ppl_max_tokens = 0;
    bool have_ppl_max_tokens = false;
    // Speculative decoding (specs/SLICE-10-SPECULATIVE.md §3.4).
    q4m::SpecConfig spec;
};

void usage(FILE* f) {
    std::fprintf(f,
                 "usage:\n"
                 "  qwen4-metal --version\n"
                 "  qwen4-metal --inspect <gguf_path> [--ple-gguf <path>]\n"
                 "  qwen4-metal --model <gguf_path> (--prompt <text> | --chat | --serve | --ppl <text_file>) [options]\n"
                 "options:\n"
                 "  --ple-gguf PATH     stream the Engram table (per_layer_token_embd.weight) from this\n"
                 "                      standalone GGUF instead of the model's own (F_NOCACHE, 0 MB RAM)\n"
                 "  --profile NAME      host guardrails: macbook | m1-32gb | studio (explicit flags override)\n"
                 "  --system <text>     system message (chat template)\n"
                 "  --reasoning-effort off|low|high|xhigh  Qwen4 reasoning level (default: high)\n"
                 "  --think | --no-think  enable / disable reasoning\n"
                 "  --dump-next-logits K  print next-token JSON after --prompt (1..256, --max-tokens 0 for JSON only)\n"
                 "  --raw               feed --prompt verbatim (no chat template)\n"
                 "  --max-tokens N      tokens to generate per reply (default 4096)\n"
                 "  --max-ctx N         context capacity in tokens (default 4096)\n"
                 "  --ubatch N          prefill micro-batch tokens (profile default)\n"
                 "  --temp F --top-p F --min-p F --top-k N --seed N\n"
                 "                      sampling (defaults 0.7 / 0.95 / 0.08 / 0; --temp 0 = greedy)\n"
                 "  --max-gpu-gb F      cap on GPU memory (0 = uncapped except m1-32gb, maximum 19.5 GiB)\n"
                 "  --min-free-gb F     refuse to load unless this much host RAM stays free\n"
                 "  --engram-cache-mb N opt-in RAM cache of raw Engram rows, 0..4096 MiB\n"
                 "                      (default 0: direct NVMe reads, no rows retained between batches)\n"
                 "  --kv-cache TYPE     QSA KV cache storage: f32 | f16 | nvfp4 (default f32)\n"
                 "speculative decoding (lossless: greedy output is identical, sampling keeps the exact distribution):\n"
                 "  --spec-ngram K      draft up to K tokens from the longest repeated suffix (0..16, default 0 = off)\n"
                 "  --spec-mtp K        draft up to K tokens with the GGUF's MTP block when the N-gram drafter has\n"
                 "                      no match (0..8, default 0 = off; needs an MTP GGUF)\n"
                 "  --no-adaptive-ngram disable adaptive N-gram AIMD/cost backoff (controlled ablation only)\n"
                 "perplexity (--ppl <text_file>; prints one summary line, never the text):\n"
                 "  --ppl-ctx N         window length in tokens (default min(max_ctx, 2048); 2..max_ctx)\n"
                 "  --ppl-stride N      sliding stride (0 = non-overlapping windows, default; else <= ctx / 2)\n"
                 "  --ppl-max-tokens N  score only the first N corpus tokens (0 = all, default)\n"
                 "server (--serve; binds 127.0.0.1 only, never another interface):\n"
                 "  --auth-token-fd N   read a bearer token from inherited descriptor N (max 4096 bytes)\n"
                 "  --ready-fd N        write one JSON line after listen, then close N\n"
                 "  --port N            TCP port on 127.0.0.1 (default 8484; 0 = ephemeral)\n"
                 "  --idle-unload-sec N release the GPU after N idle seconds (0 = never)\n"
                 "  --turn-snap-max-tokens N  per-turn snapshot token cap, 64..32768 (default 16384)\n"
                 "  --turn-snap-mb N    host RAM cap for per-turn prefix snapshots, 0..4096 MiB (0 = off, default 512)\n"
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
        } else if (a == "--reasoning-effort") {
            const char* v = val();
            if (!v || !q4m::parse_reasoning_effort(v, &o->effort)) return bad("--reasoning-effort");
        } else if (a == "--think") {
            o->think = true;
        } else if (a == "--no-think") {
            o->think = false;
        } else if (a == "--raw") {
            o->raw = true;
        } else if (a == "--dump-next-logits") {
            if (!parse_u64_arg(val(), &u) || u < 1 || u > 256) return bad("--dump-next-logits (1..256)");
            o->dump_k = static_cast<uint32_t>(u);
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
        } else if (a == "--ple-gguf") {
            const char* v = val();
            if (!v || !*v) return bad("--ple-gguf");
            o->engine.ple_gguf_path = v;
        } else if (a == "--ppl") {
            const char* v = val();
            if (!v || !*v) return bad("--ppl");
            o->ppl_path = v;
            o->have_ppl = true;
        } else if (a == "--ppl-ctx") {
            if (!parse_u64_arg(val(), &u) || u < 2 || u > (1u << 24)) return bad("--ppl-ctx");
            o->ppl_ctx = static_cast<uint32_t>(u);
            o->have_ppl_ctx = true;
        } else if (a == "--ppl-stride") {
            if (!parse_u64_arg(val(), &u) || u > (1u << 24)) return bad("--ppl-stride");
            o->ppl_stride = static_cast<uint32_t>(u);
            o->have_ppl_stride = true;
        } else if (a == "--ppl-max-tokens") {
            if (!parse_u64_arg(val(), &u) || u > (1ull << 40)) return bad("--ppl-max-tokens");
            o->ppl_max_tokens = u;
            o->have_ppl_max_tokens = true;
        } else if (a == "--spec-ngram") {
            if (!parse_u64_arg(val(), &u) || u > 16) return bad("--spec-ngram (0..16)");
            o->spec.ngram = static_cast<uint32_t>(u);
        } else if (a == "--spec-mtp") {
            if (!parse_u64_arg(val(), &u) || u > 8) return bad("--spec-mtp (0..8)");
            o->spec.mtp = static_cast<uint32_t>(u);
        } else if (a == "--no-adaptive-ngram") {
            o->spec.adaptive_ngram = false;
            o->spec.cost_adaptive = false;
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
        } else if (a == "--auth-token-fd" || a == "--ready-fd") {
            int& fd = a == "--ready-fd" ? o->ready_fd : o->auth_token_fd;
            if (fd >= 0 || !parse_u64_arg(val(), &u) || u > INT_MAX) return bad(a.c_str());
            fd = static_cast<int>(u);
            if (o->ready_fd == o->auth_token_fd) return bad(a.c_str());
        } else if (a == "--port") {
            if (!parse_u64_arg(val(), &u) || u > 65535) return bad("--port");
            o->port = static_cast<uint16_t>(u);
            o->have_port = true;
        } else if (a == "--idle-unload-sec") {
            if (!parse_u64_arg(val(), &u) || u > 7u * 24u * 3600u) return bad("--idle-unload-sec");
            o->overrides.idle_unload_sec = static_cast<uint32_t>(u);
        } else if (a == "--turn-snap-max-tokens") {
            if (!parse_u64_arg(val(), &u) || u < q4m::kPrefixMinTokens || u > q4m::kTurnSnapMaxTokensLimit)
                return bad("--turn-snap-max-tokens (64..32768)");
            o->turn_snap_max_tokens = static_cast<size_t>(u);
        } else if (a == "--turn-snap-mb") {
            if (!parse_u64_arg(val(), &u) || u > 4096) return bad("--turn-snap-mb (0..4096)");
            o->turn_snap_max_host_bytes = u << 20;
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
    if (!q4m::resolve_reasoning_effort(o->think, o->effort, &o->effort, &err)) {
        std::fprintf(stderr, "qwen4-metal: %s\n", err.c_str());
        return 2;
    }
    if (o->model.empty()) {
        std::fprintf(stderr, "qwen4-metal: --model is required\n");
        return 2;
    }
    if (o->dump_k && (!o->have_prompt || o->chat || o->serve || o->have_ppl)) {
        std::fprintf(stderr, "qwen4-metal: --dump-next-logits requires --prompt alone\n");
        return 2;
    }
    if (static_cast<int>(o->chat) + static_cast<int>(o->have_prompt) + static_cast<int>(o->serve) +
            static_cast<int>(o->have_ppl) !=
        1) {
        std::fprintf(stderr, "qwen4-metal: pass exactly one of --prompt, --chat, --serve or --ppl\n");
        return 2;
    }
    if ((o->chat || o->serve || o->have_ppl) && o->raw) {
        std::fprintf(stderr, "qwen4-metal: --raw applies to --prompt only\n");
        return 2;
    }
    if (!o->have_ppl && (o->have_ppl_ctx || o->have_ppl_stride || o->have_ppl_max_tokens)) {
        std::fprintf(stderr, "qwen4-metal: --ppl-ctx, --ppl-stride and --ppl-max-tokens apply to --ppl only\n");
        return 2;
    }
    if (!o->serve && (o->have_port || o->lazy_load || o->overrides.idle_unload_sec ||
                      o->turn_snap_max_tokens || o->turn_snap_max_host_bytes || o->ready_fd >= 0 || o->auth_token_fd >= 0)) {
        std::fprintf(stderr, "qwen4-metal: server options apply to --serve only\n");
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
    // Speculative decoding sizes the VerifyStepCache / loads the MTP block;
    // both stay off (0 bytes) unless requested.
    o->engine.spec_max_draft = std::max(o->spec.ngram, o->spec.mtp);
    o->engine.enable_mtp = o->spec.mtp > 0;
    if (o->have_ppl && o->spec.enabled()) {
        std::fprintf(stderr, "qwen4-metal: --spec-ngram / --spec-mtp do not apply to --ppl\n");
        return 2;
    }
    if (o->have_ppl) {
        if (o->ppl_ctx == 0) o->ppl_ctx = std::min<uint32_t>(o->engine.max_ctx, 2048);
        if (o->ppl_ctx < 2 || o->ppl_ctx > o->engine.max_ctx) {
            std::fprintf(stderr, "qwen4-metal: --ppl-ctx %u must be in [2, max_ctx %u]\n", o->ppl_ctx,
                         o->engine.max_ctx);
            return 2;
        }
        if (o->ppl_stride > o->ppl_ctx / 2) {
            std::fprintf(stderr, "qwen4-metal: --ppl-stride %u must be <= --ppl-ctx / 2 (%u)\n", o->ppl_stride,
                         o->ppl_ctx / 2);
            return 2;
        }
    }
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

void print_telemetry(const Telemetry& t, q4m::Qwen4Engine& eng, const q4m::SpecStats* spec = nullptr) {
    auto rate = [](uint64_t n, double s) { return s > 0 ? static_cast<double>(n) / s : 0.0; };
    // Speculative counters only (never token content).
    char sbuf[160] = "";
    if (spec) {
        std::snprintf(sbuf, sizeof(sbuf), " | spec drafted=%llu accepted=%llu rate=%.1f%%",
                      static_cast<unsigned long long>(spec->drafted), static_cast<unsigned long long>(spec->accepted),
                      spec->accept_rate());
    }
    std::fprintf(stderr,
                 "stats: prefill %llu tok in %.3f s (%.2f tok/s) | decode %llu tok in %.3f s (%.2f tok/s) | "
                 "gpu resident %.1f MB | engram nvme rows %llu bytes %llu | ctx %u/%u%s\n",
                 static_cast<unsigned long long>(t.prefill_tokens), t.prefill_s, rate(t.prefill_tokens, t.prefill_s),
                 static_cast<unsigned long long>(t.decode_tokens), t.decode_s, rate(t.decode_tokens, t.decode_s),
                 static_cast<double>(eng.allocated_bytes()) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(eng.engram_rows_read()),
                 static_cast<unsigned long long>(eng.engram_bytes_read()), eng.n_past(), eng.max_ctx(), sbuf);
    if (eng.engram_cache_bytes() > 0) {
        std::fprintf(stderr, "stats: engram cache %llu hits / %llu misses (%.1f MB RAM)\n",
                     static_cast<unsigned long long>(eng.engram_cache_hits()),
                     static_cast<unsigned long long>(eng.engram_cache_misses()),
                     static_cast<double>(eng.engram_cache_bytes()) / (1024.0 * 1024.0));
    }
}

// Keep the FP32 logits untouched. Normalize over the entire vocabulary in
// double precision, including tokens outside the reported top K.
bool dump_next_logits(const std::vector<float>& logits, size_t n_prompt, size_t k, std::string* err) {
    using q4m::json::Value;
    if (logits.size() < k || !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
        *err = "--dump-next-logits: K exceeds vocabulary or logits are non-finite";
        return false;
    }
    std::vector<size_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), size_t{0});
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](size_t a, size_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    const double mx = logits[ids.front()];
    double sum = 0, squares = 0, z = 0, weighted = 0;
    for (double x : logits) {
        sum += x;
        squares += x * x;
        const double w = std::exp(x - mx);
        z += w;
        weighted += w * (mx - x);
    }
    Value result = Value::object(), top = Value::array(), probes = Value::array(), values = Value::array();
    for (size_t i = 0; i < k; ++i) {
        const size_t id = ids[i];
        Value item = Value::object();
        item.set("id", id);
        item.set("logit", logits[id]);
        item.set("prob", std::exp(logits[id] - mx) / z);
        top.push(std::move(item));
    }
    for (size_t i = 0; i < 64; ++i) {
        const size_t id = i * (logits.size() / 64);
        probes.push(id);
        values.push(logits[id]);
    }
    result.set("n_prompt", n_prompt);
    result.set("vocab", logits.size());
    result.set("top_k", std::move(top));
    result.set("probe_ids", std::move(probes));
    result.set("probe_logits", std::move(values));
    result.set("logit_l2", std::sqrt(squares));
    result.set("logit_mean", sum / logits.size());
    result.set("logit_min", *std::min_element(logits.begin(), logits.end()));
    result.set("logit_max", mx);
    result.set("logsumexp", mx + std::log(z));
    result.set("entropy", std::log(z) + weighted / z);
    if (std::puts(q4m::json::serialize(result).c_str()) == EOF || std::fflush(stdout) != 0) {
        *err = "--dump-next-logits: stdout write failed";
        return false;
    }
    return true;
}

struct Generator {
    q4m::Qwen4Engine& eng;
    const q4m::Tokenizer& tok;
    q4m::Sampler sampler;
    std::vector<int32_t> stops;
    Telemetry tel;
    // Speculative decoding (off unless --spec-ngram / --spec-mtp): the
    // drafter exists only when enabled.
    q4m::SpecConfig spec;
    std::unique_ptr<q4m::NgramDrafter> ng;
    q4m::SpecStats spec_stats;
    uint64_t spec_rng = 0;

    bool is_stop(int32_t id) const { return std::find(stops.begin(), stops.end(), id) != stops.end(); }

    void enable_spec(const q4m::SpecConfig& c) {
        spec = c;
        if (!spec.enabled()) return;
        ng = std::make_unique<q4m::NgramDrafter>();
        spec_rng = sampler.params().seed ^ 0xD1B54A32D192ED03ull;
    }
    // The conversation was reset: the drafter forgets it too.
    void reset_spec() {
        if (ng) ng->reset();
    }

    // Prefills `prompt` then streams up to max_tokens sampled tokens to stdout.
    // *last receives the final sampled token (a stop token, or a generated
    // token that has not been fed back yet; -1 if nothing was sampled).
    bool run(const std::vector<int32_t>& prompt, uint32_t max_tokens, int32_t* last, std::string* err,
             uint32_t dump_k = 0) {
        *last = -1;
        std::vector<float> logits;
        const auto t0 = std::chrono::steady_clock::now();
        if (!eng.forward(prompt, &logits, err)) return false;
        tel.prefill_s += secs_since(t0);
        tel.prefill_tokens += prompt.size();
        if (dump_k && !dump_next_logits(logits, prompt.size(), dump_k, err)) return false;
        if (max_tokens == 0) return true;
        if (spec.enabled()) return run_spec(prompt, logits, max_tokens, last, err);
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

    // run() with speculative decoding: the same token stream and engine
    // state as the plain loop (q4m::spec_decode), drafts from the N-gram
    // drafter (prompt + generated tokens) and / or the MTP block.
    bool run_spec(const std::vector<int32_t>& prompt, std::vector<float>& logits, uint32_t max_tokens,
                  int32_t* last, std::string* err) {
        ng->observe(prompt);
        q4m::Utf8Stream utf8;
        const auto t1 = std::chrono::steady_clock::now();
        uint64_t fed = 0;
        auto on_token = [&](int32_t id, uint32_t i, uint32_t np) -> q4m::SpecAction {
            *last = id;
            if (is_stop(id)) return q4m::SpecAction::Stop;
            std::string piece;
            if (!tok.decode_piece(id, &piece, err)) return q4m::SpecAction::Error;
            const std::string out = utf8.push(piece);
            if (!out.empty()) {
                std::fwrite(out.data(), 1, out.size(), stdout);
                std::fflush(stdout);
            }
            if (i + 1 == max_tokens || np >= eng.max_ctx()) return q4m::SpecAction::Stop;
            ++fed;
            *last = -1;
            return q4m::SpecAction::Continue;
        };
        const bool ok = q4m::spec_decode(eng, sampler, *ng, spec, &spec_rng, &logits, max_tokens, on_token,
                                         &spec_stats, err);
        if (!ok) return false;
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

// One printable bearer token terminated by EOF. Reject oversize input instead
// of silently authenticating a prefix. Never include the input in diagnostics.
bool read_auth_token(int fd, std::string* token) {
    char buf[4097];
    struct Wipe {
        char* p;
        size_t n;
        ~Wipe() {
            volatile char* v = p;
            for (size_t i = 0; i < n; ++i) v[i] = 0;
        }
    } wipe{buf, sizeof(buf)};
    size_t used = 0;
    while (used < sizeof(buf)) {
        const ssize_t n = ::read(fd, buf + used, sizeof(buf) - used);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return false;
        if (!n) break;
        used += size_t(n);
    }
    if (used == sizeof(buf)) return false;
    while (used && (buf[used - 1] == '\r' || buf[used - 1] == '\n')) --used;
    token->assign(buf, used);
    return used && std::all_of(token->begin(), token->end(), [](unsigned char c) { return c > 32 && c < 127; });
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
    so.ready_fd = o.ready_fd;
    if (o.auth_token_fd >= 0) {
        const bool ok = read_auth_token(o.auth_token_fd, &so.auth_token);
        ::close(o.auth_token_fd);
        if (!ok) return gen_fail("serve: invalid or unreadable bearer token fd");
    }
    so.idle_unload_sec = o.idle_unload_sec;
    if (o.turn_snap_max_tokens) so.turn_snap_max_tokens = *o.turn_snap_max_tokens;
    if (o.turn_snap_max_host_bytes) so.turn_snap_max_host_bytes = *o.turn_snap_max_host_bytes;
    so.lazy_load = o.lazy_load;
    so.think = o.think;
    so.reasoning_effort = o.effort;
    so.max_tokens = o.max_tokens;
    so.sampling = o.sampling;
    so.system = o.system;
    so.spec_ngram = o.spec.ngram;
    so.spec_mtp = o.spec.mtp;
    // Resolve the server's active mode before readiness and /health. A saved
    // hybrid preference can outlive the model it was selected for. Leave
    // malformed metadata and broken MTP layers to normal load validation.
    if (so.spec_mtp) {
        q4m::GGUFModel metadata;
        std::string error;
        uint32_t layers = 0;
        bool present = false;
        if (metadata.open(o.model, &error) &&
            metadata.get_u32("qwen4exp.nextn_predict_layers", &layers, false, &present, &error) &&
            (!present || layers == 0)) {
            std::fprintf(stderr, "serve: no MTP layer, disabling --spec-mtp (N-gram %u)\n", so.spec_ngram);
            so.spec_mtp = 0;
            so.engine.enable_mtp = false;
            so.engine.spec_max_draft = so.spec_ngram;
        }
    }
    so.spec_adaptive_ngram = o.spec.adaptive_ngram;
    so.spec_cost_adaptive = o.spec.cost_adaptive;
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

// "load: ..." line (kv_cache stays last; tests match "kv_cache <type>)").
void print_load_banner(const GenOptions& o, q4m::Qwen4Engine& eng, double secs) {
    const q4m::EngineLayout& lay = eng.layout();
    std::string layers = std::to_string(lay.n_layer) + " layers";
    if (lay.n_nextn) layers += " + " + std::to_string(lay.n_nextn) + (eng.has_mtp() ? " mtp (drafting)" : " mtp (not run)");
    std::fprintf(stderr, "load: %s in %.2f s (%s, vocab %u, gpu resident %.1f MB, engram=%s%s, kv_cache %s)\n",
                 o.model.c_str(), secs, layers.c_str(), eng.n_vocab(),
                 static_cast<double>(eng.allocated_bytes()) / (1024.0 * 1024.0),
                 q4m::ggml_type_name(eng.engram_type()), eng.external_ple() ? " (external)" : "",
                 q4m::kv_cache_type_name(o.engine.kv_cache));
}

int ppl_fail(const std::string& msg) {
    std::fprintf(stderr, "ppl: FAILED: %s\n", msg.c_str());
    return 1;
}

// --ppl <text_file> (specs/SLICE-9-PLE-ROOFLINE.md §3.3): exact FP64 causal
// cross-entropy over the tokenized file in windows of ppl_ctx tokens (non-
// overlapping, or sliding by ppl_stride with only the new targets scored).
// Prints one operational summary line; the text itself is never printed.
int run_ppl(const GenOptions& o) {
    std::string err;
    std::string text;
    {
        std::ifstream f(o.ppl_path, std::ios::binary);
        if (!f) return ppl_fail("cannot read --ppl file '" + o.ppl_path + "'");
        std::ostringstream ss;
        ss << f.rdbuf();
        if (f.bad()) return ppl_fail("cannot read --ppl file '" + o.ppl_path + "'");
        text = ss.str();
    }
    q4m::Qwen4Engine eng;
    const auto tl = std::chrono::steady_clock::now();
    if (!eng.load(o.model, o.engine, &err)) return gen_fail("load failed: " + err);
    print_load_banner(o, eng, secs_since(tl));
    q4m::Tokenizer tok;
    if (!tok.load(eng.model(), &err)) return gen_fail("tokenizer: " + err);
    std::vector<int32_t> ids;
    if (!tok.encode(text, &ids, &err, /*parse_special=*/false)) return ppl_fail("encode: " + err);
    std::string().swap(text);  // the corpus text is not needed (or kept) past tokenization
    if (o.ppl_max_tokens > 0 && ids.size() > o.ppl_max_tokens) ids.resize(static_cast<size_t>(o.ppl_max_tokens));
    const size_t N = ids.size();
    if (N < 2) return ppl_fail("the file tokenizes to " + std::to_string(N) + " token(s); need at least 2");
    const size_t L = o.ppl_ctx, V = eng.n_vocab();
    const auto t0 = std::chrono::steady_clock::now();
    double nll = 0.0, fwd_s = 0.0;
    uint64_t scored = 0, fed = 0;
    size_t next_target = 1;  // first target not scored yet
    for (size_t start = 0;;) {
        const size_t end = std::min(start + L, N);
        if (end - start < 2) break;
        const size_t len = end - start;
        if (!eng.reset_state(&err)) return ppl_fail(err);
        const auto tf = std::chrono::steady_clock::now();
        size_t offset = 0;
        double score_s = 0;
        auto score = [&](const float* logits, uint32_t count, std::string* error) {
            const auto ts = std::chrono::steady_clock::now();
            auto reject = [&](const std::string& reason) {
                *error = reason;
                return false;
            };
            for (size_t j = 0; j < count; ++j) {
                const size_t target = start + offset + j + 1;
                if (target < next_target) continue;  // already scored with more context
                const float* row = logits + j * V;
                double mx = -INFINITY;
                for (size_t v = 0; v < V; ++v) {
                    if (!std::isfinite(row[v])) {
                        return reject("non-finite logit at corpus position " + std::to_string(target - 1));
                    }
                    mx = std::max(mx, static_cast<double>(row[v]));
                }
                double sum = 0.0;
                for (size_t v = 0; v < V; ++v) sum += std::exp(static_cast<double>(row[v]) - mx);
                const double lse = mx + std::log(sum);
                // The tokenizer may know more ids than the model's output rows:
                // never index past the logits row.
                if (ids[target] < 0 || static_cast<uint32_t>(ids[target]) >= V) {
                    return reject("target token id " + std::to_string(ids[target]) + " at corpus position " +
                                    std::to_string(target) + " is outside the model vocabulary (" + std::to_string(V) + ")");
                }
                const double tl_ = static_cast<double>(row[static_cast<size_t>(ids[target])]);
                if (!std::isfinite(lse)) return reject("non-finite log-sum-exp");
                nll += lse - tl_;
                ++scored;
            }
            offset += count;
            score_s += secs_since(ts);
            return true;
        };
        if (!eng.forward_scored({ids.data() + start, len - 1}, score, &err)) return ppl_fail(err);
        fwd_s += secs_since(tf) - score_s;
        fed += len - 1;
        next_target = std::max(next_target, end);
        if (end == N) break;
        start += o.ppl_stride > 0 ? o.ppl_stride : L;
    }
    if (scored == 0) return ppl_fail("no target token was scored");
    const double mean = nll / static_cast<double>(scored);
    const double ppl = std::exp(mean);
    if (!std::isfinite(mean) || !std::isfinite(ppl)) return ppl_fail("non-finite perplexity");
    std::printf("ppl: tokens=%zu scored=%llu nll=%.6f ppl=%.4f prefill_tok_s=%.2f kv=%s engram=%s elapsed_s=%.3f\n", N,
                static_cast<unsigned long long>(scored), mean, ppl,
                fwd_s > 0 ? static_cast<double>(fed) / fwd_s : 0.0, q4m::kv_cache_type_name(o.engine.kv_cache),
                q4m::ggml_type_name(eng.engram_type()), secs_since(t0));
    std::fflush(stdout);
    return 0;
}

int run_generate(int argc, char** argv) {
    GenOptions o;
    if (const int rc = parse_gen_args(argc, argv, &o)) return rc;
    print_guardrails(o);
    if (o.serve) return run_serve(o);
    if (o.have_ppl) return run_ppl(o);
    std::string err;
    q4m::Qwen4Engine eng;
    const auto tl = std::chrono::steady_clock::now();
    if (!eng.load(o.model, o.engine, &err)) return gen_fail("load failed: " + err);
    print_load_banner(o, eng, secs_since(tl));
    q4m::Tokenizer tok;
    if (!tok.load(eng.model(), &err)) return gen_fail("tokenizer: " + err);
    Generator g{eng, tok, q4m::Sampler(o.sampling), {}, {}, {}, {}, {}, 0};
    g.enable_spec(o.spec);
    for (int32_t id : {tok.eos_id(), tok.token_id("<|im_end|>"), tok.token_id("<|endoftext|>")}) {
        if (id >= 0 && !g.is_stop(id)) g.stops.push_back(id);
    }
    auto encode_fresh = [&](const std::string& msg, std::vector<int32_t>* ids) {
        std::vector<q4m::ChatMessage> msgs;
        if (!o.system.empty()) msgs.push_back({"system", o.system});
        msgs.push_back({"user", msg});
        std::vector<q4m::EncodeSegment> segs;
        q4m::ChatFormatOptions opt;
        opt.reasoning_effort = o.effort;
        return q4m::format_chat_segments(msgs, {}, opt, &segs, &err) &&
               q4m::encode_chat_segments(tok, segs, ids, &err);
    };

    if (!o.chat) {
        std::vector<int32_t> ids;
        if (!(o.raw ? tok.encode(o.prompt, &ids, &err, true) : encode_fresh(o.prompt, &ids)))
            return gen_fail("encode: " + err);
        if (ids.empty()) return gen_fail("prompt encodes to zero tokens");
        int32_t last = -1;
        if (!g.run(ids, o.max_tokens, &last, &err, o.dump_k)) return gen_fail(err);
        if (!o.dump_k || o.max_tokens) std::fputc('\n', stdout);
        print_telemetry(g.tel, eng, o.spec.enabled() ? &g.spec_stats : nullptr);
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
            g.reset_spec();
            fresh = true;
            last = -1;
            std::fprintf(stderr, "chat: conversation reset\n");
            continue;
        }
        if (line.empty()) continue;
        std::vector<int32_t> ids;
        if (fresh) {
            if (!encode_fresh(line, &ids)) return gen_fail("encode: " + err);
        } else {
            // Close the previous assistant turn, then append the new user turn.
            const int32_t im_end = tok.token_id("<|im_end|>");
            if (last >= 0) ids.push_back(last);  // sampled but not yet fed (stop token or truncation)
            std::vector<q4m::EncodeSegment> turn;
            std::vector<int32_t> more;
            if (!q4m::format_chat_turn_continuation_segments(line, o.effort, last < 0 || last != im_end, &turn, &err) ||
                !q4m::encode_chat_segments(tok, turn, &more, &err)) return gen_fail("encode: " + err);
            ids.insert(ids.end(), more.begin(), more.end());
        }
        if (static_cast<uint64_t>(eng.n_past()) + ids.size() + 1 > eng.max_ctx()) {
            if (!fresh) {
                std::fprintf(stderr, "chat: context full (%u tokens); resetting conversation and retrying turn\n",
                             eng.n_past());
                if (!eng.reset_state(&err)) return gen_fail(err);
                g.reset_spec();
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
    print_telemetry(g.tel, eng, o.spec.enabled() ? &g.spec_stats : nullptr);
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
            if (argc == 3) return run_inspect(argv[2], nullptr);
            if (argc == 5 && std::strcmp(argv[3], "--ple-gguf") == 0 && argv[4][0] != '\0') {
                return run_inspect(argv[2], argv[4]);
            }
            std::fprintf(stderr, "usage: qwen4-metal --inspect <gguf_path> [--ple-gguf <path>]\n");
            return 2;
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
