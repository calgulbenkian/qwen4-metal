#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "dequant.hpp"
#include "engram.hpp"
#include "gguf.hpp"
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
