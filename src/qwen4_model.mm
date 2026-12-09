// Qwen4Engine: full qwen4exp forward pass (see qwen4_model.hpp for the contract).
#include "qwen4_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <system_error>
#include <thread>

#include "dequant.hpp"
#include "engram.hpp"
#include "metal_ops.hpp"
#include "metal_shaders.hpp"

namespace q4m {

namespace {

constexpr uint64_t kF = sizeof(float);
constexpr uint32_t kIndexerDefaultRatio = 4;  // ARCHITECTURE.md §2.1 indexer_kpool
// Micro-batch size the persistent scratch arena is sized for: decode (T = 1)
// and small prefill chunks run inside it; larger prefill chunks acquire one
// batch-scoped arena for arena_bytes(T) so layers still recycle temporaries
// instead of accumulating per-layer fallback buffers across all 40 layers.
constexpr uint32_t kArenaMaxTokens = 16;

// Sum of arena sub-allocations, each rounded up to the arena alignment
// (overflow-checked).
struct ArenaSize {
    uint64_t T = 1;
    uint64_t total = 0;
    bool overflow = false;
    void f32(uint64_t elems_per_tok) {
        if (overflow) return;
        const uint64_t a = MetalContext::kArenaAlign;
        uint64_t elems = 0, bytes = 0, rounded = 0, next = 0;
        if (!checked_mul_u64(elems_per_tok, T, &elems) || !checked_mul_u64(elems, kF, &bytes) ||
            !checked_add_u64(bytes, a - 1, &rounded)) {
            overflow = true;
            return;
        }
        rounded -= rounded % a;
        if (!checked_add_u64(total, rounded, &next)) {
            overflow = true;
            return;
        }
        total = next;
    }
    // One allocation of (T + extra_tok) * elems_per_tok floats.
    void f32_plus(uint64_t elems_per_tok, uint64_t extra_tok) {
        if (overflow) return;
        ArenaSize one{0, 0, false};
        if (!checked_add_u64(T, extra_tok, &one.T)) {
            overflow = true;
            return;
        }
        one.f32(elems_per_tok);
        uint64_t next = 0;
        if (one.overflow || !checked_add_u64(total, one.total, &next)) {
            overflow = true;
            return;
        }
        total = next;
    }
};

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string blk(uint32_t il, const char* suffix) { return "blk." + std::to_string(il) + "." + suffix; }

struct Mat {
    MetalBuffer buf;
    GGMLType type = GGMLType::F32;
    bool present() const { return buf.valid(); }
    mtl::MatW view() const {
        mtl::MatW m;
        if (buf.valid()) {
            m.type = type;
            m.w = MetalBinding(buf);
        }
        return m;
    }
};

struct Vec {
    MetalBuffer buf;  // FP32
    uint32_t len = 0;
    MetalBinding bind() const { return buf.valid() ? MetalBinding(buf) : MetalBinding(); }
};

struct HcW {
    Vec norm;
    Mat down, inject, down_inject, up;
    mtl::HcMixWeights view() const {
        mtl::HcMixWeights w;
        w.norm = norm.bind();
        w.norm_len = norm.len;
        w.down = down.view();
        w.inject = inject.view();
        w.down_inject = down_inject.view();
        w.up = up.view();
        return w;
    }
};

struct Layer {
    bool recurrent = false;
    int ple_slot = -1;
    HcW hc_attn, hc_ffn;
    // Gated DeltaNet.
    mtl::GdnDims gdn;
    Mat qkv_gate, qkv, gate, beta_alpha, beta, alpha, ssm_out;
    Vec conv, dt, ssm_a, ssm_norm;
    mtl::GdnState gdn_state;
    // QSA.
    mtl::QsaDims qsa;
    Mat attn_qkv, wq, wk, wv, wo, idx_q, idx_k;
    Vec q_norm, k_norm, idx_q_norm, idx_k_norm;
    mtl::QsaCache qsa_cache;
    // FFN.
    bool moe = false;
    mtl::MoeDims moe_d;
    Mat router, gate_exps, up_exps, gate_up_exps, down_exps, sh_gate_inp, gate_sh, up_sh, down_sh;
    Mat ffn_gate, ffn_up, ffn_down;
    uint32_t n_ff_dense = 0;
    // PLE.
    Mat ple_key, ple_value;
    Vec ple_nk, ple_nq, ple_nc, ple_conv;
    mtl::PleMetalState ple_state;

    mtl::GdnWeights gdn_w() const {
        mtl::GdnWeights w;
        w.qkv_gate = qkv_gate.view();
        w.qkv = qkv.view();
        w.gate = gate.view();
        w.beta_alpha = beta_alpha.view();
        w.beta = beta.view();
        w.alpha = alpha.view();
        w.conv = conv.bind();
        w.dt_bias = dt.bind();
        w.ssm_a = ssm_a.bind();
        w.norm = ssm_norm.bind();
        w.out = ssm_out.view();
        return w;
    }
    mtl::QsaWeights qsa_w() const {
        mtl::QsaWeights w;
        w.qkv = attn_qkv.view();
        w.q = wq.view();
        w.k = wk.view();
        w.v = wv.view();
        w.q_norm = q_norm.bind();
        w.k_norm = k_norm.bind();
        w.o = wo.view();
        w.idx_q = idx_q.view();
        w.idx_k = idx_k.view();
        w.idx_q_norm = idx_q_norm.bind();
        w.idx_k_norm = idx_k_norm.bind();
        return w;
    }
    mtl::MoeWeights moe_w() const {
        mtl::MoeWeights w;
        w.router_type = router.type;
        w.router = MetalBinding(router.buf);
        if (gate_up_exps.present()) {
            w.gate_up_exps_type = gate_up_exps.type;
            w.gate_up_exps = MetalBinding(gate_up_exps.buf);
        } else {
            w.gate_exps_type = gate_exps.type;
            w.gate_exps = MetalBinding(gate_exps.buf);
            w.up_exps_type = up_exps.type;
            w.up_exps = MetalBinding(up_exps.buf);
        }
        w.down_exps_type = down_exps.type;
        w.down_exps = MetalBinding(down_exps.buf);
        if (moe_d.n_ff_sh) {
            w.shared_gate_inp_type = sh_gate_inp.type;
            w.shared_gate_inp = MetalBinding(sh_gate_inp.buf);
            w.gate_sh_type = gate_sh.type;
            w.gate_sh = MetalBinding(gate_sh.buf);
            w.up_sh_type = up_sh.type;
            w.up_sh = MetalBinding(up_sh.buf);
            w.down_sh_type = down_sh.type;
            w.down_sh = MetalBinding(down_sh.buf);
        }
        return w;
    }
    mtl::PleMetalWeights ple_w() const {
        mtl::PleMetalWeights w;
        w.key_type = ple_key.type;
        w.key = MetalBinding(ple_key.buf);
        w.value_type = ple_value.type;
        w.value = MetalBinding(ple_value.buf);
        w.norm_key = ple_nk.bind();
        w.norm_query = ple_nq.bind();
        w.norm_conv = ple_nc.bind();
        w.norm_key_len = ple_nk.len;
        w.norm_query_len = ple_nq.len;
        w.norm_conv_len = ple_nc.len;
        w.conv = ple_conv.bind();
        return w;
    }
};

}  // namespace

struct Qwen4Engine::Impl {
    MetalContext ctx;
    GGUFModel model;
    GGUFModel ple_model;        // --ple-gguf standalone Engram GGUF (empty when embedded)
    bool external_ple = false;  // engram reads ple_model
    uint64_t prefetch_overlaps = 0;
    Qwen4HParams hp;
    EngineOptions opt;
    EngineLayout layout;
    bool is_loaded = false;
    bool state_ok = false;

    uint32_t n_vocab = 0, n_past = 0;
    Mat tok_embd, output;
    bool tied = false;
    HcW head;
    mtl::HcDims hc_dims;
    std::vector<Layer> layers;
    EngramTable engram;
    PleDims ple_dims;
    std::vector<int32_t> history;  // last (ngram_size - 1) tokens for the n-gram hash
    MetalBuffer lbuf;              // persistent last-token logits [n_vocab] (all_logits == false)
    uint32_t arena_tokens = 0;     // micro-batch size the scratch arena covers

    // ---- tensor loading ---------------------------------------------------
    const GGUFTensorInfo* find(const std::string& name) const { return model.find_tensor(name); }

    bool upload(const std::string& name, MetalBuffer* out, std::string* err) {
        if (!ctx.upload_tensor(model, name, out, err)) return false;
        layout.weight_bytes += out->bytes();
        return true;
    }

    // W [in, out] (optionally [in, out, n_expert]).
    bool load_mat(const std::string& name, uint64_t in, uint64_t out, Mat* m, std::string* err, uint64_t n_exp = 1) {
        const GGUFTensorInfo* ti = find(name);
        if (!ti) {
            set_err(err, "load: missing tensor '" + name + "'");
            return false;
        }
        if (ti->ne[0] != in || ti->ne[1] != out || ti->ne[2] != n_exp || ti->ne[3] != 1) {
            set_err(err, "load: tensor '" + name + "' has shape [" + std::to_string(ti->ne[0]) + ", " +
                             std::to_string(ti->ne[1]) + ", " + std::to_string(ti->ne[2]) + "], expected [" +
                             std::to_string(in) + ", " + std::to_string(out) + ", " + std::to_string(n_exp) + "]");
            return false;
        }
        if (!mtl::mul_mat_supported(ti->type)) {
            set_err(err, "load: tensor '" + name + "' has unsupported type " + ggml_type_name(ti->type));
            return false;
        }
        m->type = ti->type;
        return upload(name, &m->buf, err);
    }

    // FP32 vector whose element count is one of `lens` (dequantized on the host if needed).
    bool load_vec(const std::string& name, std::initializer_list<uint64_t> lens, Vec* v, std::string* err) {
        const GGUFTensorInfo* ti = find(name);
        if (!ti) {
            set_err(err, "load: missing tensor '" + name + "'");
            return false;
        }
        if (std::find(lens.begin(), lens.end(), ti->n_elems) == lens.end() || ti->n_elems > (1ull << 31)) {
            set_err(err, "load: tensor '" + name + "' has " + std::to_string(ti->n_elems) +
                             " elements (unexpected length)");
            return false;
        }
        if (!dequant_supported(ti->type)) {
            set_err(err, "load: tensor '" + name + "' has unsupported type " + ggml_type_name(ti->type));
            return false;
        }
        MetalBuffer raw;
        if (!upload(name, &raw, err)) return false;
        if (ti->type == GGMLType::F32) {
            v->buf = std::move(raw);
        } else {
            layout.weight_bytes -= raw.bytes();
            MetalBuffer f;
            if (!ctx.alloc(ti->n_elems * kF, &f, err)) return false;
            if (!dequant_row(ti->type, static_cast<const uint8_t*>(raw.data()), static_cast<float*>(f.data()),
                             static_cast<int64_t>(ti->n_elems), err)) {
                set_err(err, "load: tensor '" + name + "': " + (err ? *err : std::string("dequant failed")));
                return false;
            }
            layout.weight_bytes += f.bytes();
            v->buf = std::move(f);
        }
        v->len = static_cast<uint32_t>(ti->n_elems);
        return true;
    }

    // Depthwise conv1d filter: GGML shape [K, C] or [K, 1, C] (never transposed [C, K]).
    bool load_conv_vec(const std::string& name, uint64_t K, uint64_t C, Vec* v, std::string* err) {
        const GGUFTensorInfo* ti = find(name);
        if (!ti) {
            set_err(err, "load: missing tensor '" + name + "'");
            return false;
        }
        const bool ok_shape = ti->ne[0] == K &&
                              ((ti->ne[1] == C && ti->ne[2] == 1) || (ti->ne[1] == 1 && ti->ne[2] == C)) &&
                              ti->ne[3] == 1;
        if (!ok_shape) {
            set_err(err, "load: tensor '" + name + "' has shape [" + std::to_string(ti->ne[0]) + ", " +
                             std::to_string(ti->ne[1]) + ", " + std::to_string(ti->ne[2]) + "], expected [" +
                             std::to_string(K) + ", " + std::to_string(C) + "] or [" + std::to_string(K) + ", 1, " +
                             std::to_string(C) + "]");
            return false;
        }
        return load_vec(name, {K * C}, v, err);
    }

    // hc_{attn,ffn} or the final output_hc head (prefix without the trailing '_').
    bool load_hc(const std::string& prefix, bool with_inject, HcW* w, std::string* err) {
        const uint64_t n = hp.n_embd, hc = hp.hc_count, lr = hp.hc_lowrank, HD = n * hc;
        if (!load_vec(prefix + "_norm.weight", {HD, n}, &w->norm, err)) return false;
        if (!load_mat(prefix + "_up.weight", lr, HD, &w->up, err)) return false;
        if (with_inject && find(prefix + "_down_inject.weight")) {
            ++layout.merged_hc;
            return load_mat(prefix + "_down_inject.weight", HD, lr + hc, &w->down_inject, err);
        }
        if (!load_mat(prefix + "_down.weight", HD, lr, &w->down, err)) return false;
        return !with_inject || load_mat(prefix + "_inject.weight", HD, hc, &w->inject, err);
    }

    bool load_gdn(uint32_t il, Layer& L, std::string* err) {
        mtl::GdnDims& d = L.gdn;
        d.n_embd = hp.n_embd;
        d.n_k_heads = hp.ssm_n_group;
        d.n_v_heads = hp.ssm_dt_rank;
        d.head_k_dim = hp.ssm_d_state;
        d.conv_kernel = hp.ssm_d_conv;
        d.eps = hp.rms_eps;
        if (hp.ssm_d_inner % hp.ssm_dt_rank != 0) {
            set_err(err, "load: ssm.inner_size is not a multiple of ssm.time_step_rank");
            return false;
        }
        d.head_v_dim = hp.ssm_d_inner / hp.ssm_dt_rank;
        if (!d.valid(err)) return false;
        const uint64_t n = hp.n_embd, C = d.conv_dim(), VD = d.value_dim(), H = d.n_v_heads;
        if (find(blk(il, "attn_qkv_gate.weight"))) {
            ++layout.merged_qkv_gate;
            if (!load_mat(blk(il, "attn_qkv_gate.weight"), n, C + VD, &L.qkv_gate, err)) return false;
        } else if (!load_mat(blk(il, "attn_qkv.weight"), n, C, &L.qkv, err) ||
                   !load_mat(blk(il, "attn_gate.weight"), n, VD, &L.gate, err)) {
            return false;
        }
        if (find(blk(il, "ssm_beta_alpha.weight"))) {
            ++layout.merged_beta_alpha;
            if (!load_mat(blk(il, "ssm_beta_alpha.weight"), n, 2 * H, &L.beta_alpha, err)) return false;
        } else if (!load_mat(blk(il, "ssm_beta.weight"), n, H, &L.beta, err) ||
                   !load_mat(blk(il, "ssm_alpha.weight"), n, H, &L.alpha, err)) {
            return false;
        }
        // blk.N.ssm_a is stored without a ".weight" suffix in qwen4exp GGUFs.
        std::string a_name = blk(il, "ssm_a");
        if (find(a_name)) {
            ++layout.ssm_a_plain;
        } else {
            a_name = blk(il, "ssm_a.weight");
        }
        std::string dt_name = blk(il, "ssm_dt.bias");
        if (!find(dt_name) && find(blk(il, "ssm_dt.weight"))) dt_name = blk(il, "ssm_dt.weight");
        return load_conv_vec(blk(il, "ssm_conv1d.weight"), d.conv_kernel, C, &L.conv, err) &&
               load_vec(dt_name, {H}, &L.dt, err) && load_vec(a_name, {H}, &L.ssm_a, err) &&
               load_vec(blk(il, "ssm_norm.weight"), {d.head_v_dim}, &L.ssm_norm, err) &&
               load_mat(blk(il, "ssm_out.weight"), VD, n, &L.ssm_out, err) && L.gdn_state.init(ctx, d, err);
    }

    bool load_qsa(uint32_t il, Layer& L, std::string* err) {
        mtl::QsaDims& d = L.qsa;
        d.n_embd = hp.n_embd;
        d.n_head = hp.n_head[il];
        d.n_kv = hp.n_head_kv[il];
        d.head_dim = hp.head_dim_k;
        d.rope_dim = hp.rope_dim;
        d.rope_base = hp.rope_freq_base;
        d.eps = hp.rms_eps;
        d.max_ctx = opt.max_ctx;
        d.kv_type = opt.kv_cache;
        if (hp.head_dim_v != hp.head_dim_k) {
            set_err(err, "load: QSA requires attention.key_length == attention.value_length");
            return false;
        }
        // Indexer configuration.
        uint32_t ratio = 0;
        const auto& cr = hp.compress_ratios;
        if (cr.size() == hp.n_layer) {
            ratio = cr[il];
        } else if (cr.size() == 1) {
            ratio = cr[0];
        } else if (cr.empty()) {
            ratio = kIndexerDefaultRatio;
        } else {
            set_err(err, "load: attention.compress_ratios must have 1 or block_count entries");
            return false;
        }
        const bool has_tensors = find(blk(il, "indexer.q_proj.weight")) || find(blk(il, "indexer.k_proj.weight")) ||
                                 find(blk(il, "indexer.q_norm.weight")) || find(blk(il, "indexer.k_norm.weight"));
        const bool hp_wants = hp.indexer_top_k > 0 && hp.indexer_n_head > 0 && ratio > 0;
        if (has_tensors) {
            if (!hp_wants || hp.indexer_head_dim == 0) {
                set_err(err, "load: layer " + std::to_string(il) +
                                 " has QSA indexer tensors but the indexer hparams (head_count, key_length, top_k, "
                                 "compress_ratios) disable it");
                return false;
            }
            d.idx_n_head = hp.indexer_n_head;
            d.idx_dim = hp.indexer_head_dim;
            d.idx_rope_dim = std::min(hp.rope_dim, hp.indexer_head_dim);
            d.ratio = ratio;
            d.top_k = hp.indexer_top_k;
        } else if (hp_wants) {
            set_err(err, "load: layer " + std::to_string(il) +
                             " configures the QSA indexer but its indexer.* tensors are missing (refusing to drop it)");
            return false;
        }
        if (!d.valid(err)) return false;
        const uint64_t n = hp.n_embd, hd = d.head_dim, QF = 2ull * d.n_head * hd, KV = static_cast<uint64_t>(d.n_kv) * hd;
        if (find(blk(il, "attn_qkv.weight"))) {
            ++layout.merged_attn_qkv;
            if (!load_mat(blk(il, "attn_qkv.weight"), n, QF + 2 * KV, &L.attn_qkv, err)) return false;
        } else if (!load_mat(blk(il, "attn_q.weight"), n, QF, &L.wq, err) ||
                   !load_mat(blk(il, "attn_k.weight"), n, KV, &L.wk, err) ||
                   !load_mat(blk(il, "attn_v.weight"), n, KV, &L.wv, err)) {
            return false;
        }
        if (!load_vec(blk(il, "attn_q_norm.weight"), {hd}, &L.q_norm, err) ||
            !load_vec(blk(il, "attn_k_norm.weight"), {hd}, &L.k_norm, err) ||
            !load_mat(blk(il, "attn_output.weight"), static_cast<uint64_t>(d.n_head) * hd, n, &L.wo, err)) {
            return false;
        }
        if (d.indexer()) {
            ++layout.n_indexer;
            if (!load_mat(blk(il, "indexer.q_proj.weight"), n, static_cast<uint64_t>(d.idx_n_head) * d.idx_dim,
                          &L.idx_q, err) ||
                !load_mat(blk(il, "indexer.k_proj.weight"), n, d.idx_dim, &L.idx_k, err) ||
                !load_vec(blk(il, "indexer.q_norm.weight"), {d.idx_dim}, &L.idx_q_norm, err) ||
                !load_vec(blk(il, "indexer.k_norm.weight"), {d.idx_dim}, &L.idx_k_norm, err)) {
                return false;
            }
        }
        return L.qsa_cache.init(ctx, d, err);
    }

    bool load_ffn(uint32_t il, Layer& L, std::string* err) {
        const uint64_t n = hp.n_embd;
        if (!find(blk(il, "ffn_gate_inp.weight"))) {
            // Optional dense SwiGLU FFN.
            const GGUFTensorInfo* up = find(blk(il, "ffn_up.weight"));
            if (!up) {
                set_err(err, "load: layer " + std::to_string(il) + " has neither ffn_gate_inp (MoE) nor ffn_up (dense)");
                return false;
            }
            if (up->ne[1] == 0 || up->ne[1] > (1u << 20)) {
                set_err(err, "load: invalid dense FFN width");
                return false;
            }
            L.n_ff_dense = static_cast<uint32_t>(up->ne[1]);
            ++layout.n_dense_ffn;
            return load_mat(blk(il, "ffn_gate.weight"), n, L.n_ff_dense, &L.ffn_gate, err) &&
                   load_mat(blk(il, "ffn_up.weight"), n, L.n_ff_dense, &L.ffn_up, err) &&
                   load_mat(blk(il, "ffn_down.weight"), L.n_ff_dense, n, &L.ffn_down, err);
        }
        L.moe = true;
        ++layout.n_moe;
        mtl::MoeDims& d = L.moe_d;
        d.n_embd = hp.n_embd;
        d.n_expert = hp.n_expert;
        d.k = hp.n_expert_used;
        d.n_ff = hp.n_ff_exp[il];
        if (d.n_expert > kMetalRouterMaxExperts || d.k > kMetalRouterMaxK) {
            set_err(err, "load: expert_count must be <= 1024 and expert_used_count <= 64");
            return false;
        }
        const uint64_t E = d.n_expert, F = d.n_ff;
        if (!load_mat(blk(il, "ffn_gate_inp.weight"), n, E, &L.router, err)) return false;
        if (find(blk(il, "ffn_gate_up_exps.weight"))) {
            ++layout.merged_gate_up;
            if (!load_mat(blk(il, "ffn_gate_up_exps.weight"), n, 2 * F, &L.gate_up_exps, err, E)) return false;
        } else if (!load_mat(blk(il, "ffn_gate_exps.weight"), n, F, &L.gate_exps, err, E) ||
                   !load_mat(blk(il, "ffn_up_exps.weight"), n, F, &L.up_exps, err, E)) {
            return false;
        }
        if (!load_mat(blk(il, "ffn_down_exps.weight"), F, n, &L.down_exps, err, E)) return false;
        if (const GGUFTensorInfo* ush = find(blk(il, "ffn_up_shexp.weight"))) {
            const uint64_t fs = hp.n_ff_shexp ? hp.n_ff_shexp : ush->ne[1];
            if (fs == 0 || fs > (1u << 20)) {
                set_err(err, "load: invalid shared expert width");
                return false;
            }
            d.n_ff_sh = static_cast<uint32_t>(fs);
            return load_mat(blk(il, "ffn_gate_inp_shexp.weight"), n, 1, &L.sh_gate_inp, err) &&
                   load_mat(blk(il, "ffn_gate_shexp.weight"), n, fs, &L.gate_sh, err) &&
                   load_mat(blk(il, "ffn_up_shexp.weight"), n, fs, &L.up_sh, err) &&
                   load_mat(blk(il, "ffn_down_shexp.weight"), fs, n, &L.down_sh, err);
        }
        d.n_ff_sh = 0;
        return true;
    }

    bool load_ple(uint32_t il, Layer& L, std::string* err) {
        const uint64_t n = hp.n_embd, C = ple_dims.channels(), E = ple_dims.emb_dim;
        return load_mat(blk(il, "ple_key.weight"), E, C, &L.ple_key, err) &&
               load_mat(blk(il, "ple_value.weight"), E, n, &L.ple_value, err) &&
               load_vec(blk(il, "ple_norm_key.weight"), {C, n}, &L.ple_nk, err) &&
               load_vec(blk(il, "ple_norm_query.weight"), {C, n}, &L.ple_nq, err) &&
               load_vec(blk(il, "ple_norm_conv.weight"), {C, n}, &L.ple_nc, err) &&
               load_conv_vec(blk(il, "ple_conv1d.weight"), ple_dims.conv_kernel, C, &L.ple_conv, err) &&
               L.ple_state.init(ctx, ple_dims, err);
    }

    bool load(const std::string& path, const EngineOptions& o, std::string* err) {
        release();
        opt = o;
        if (opt.max_ctx == 0 || opt.max_ctx > (1u << 24) || opt.max_ubatch == 0) {
            set_err(err, "load: max_ctx must be in [1, 2^24] and max_ubatch >= 1");
            return false;
        }
        if (std::string(mtl::kv_cache_type_name(opt.kv_cache)) == "invalid") {
            set_err(err, "load: unknown kv_cache type");
            return false;
        }
        if (!ctx.initialized() && !ctx.init(err, opt.max_gpu_bytes, opt.min_free_ram_bytes)) return false;
        if (!model.open(path, err)) return false;
        if (!load_qwen4_hparams(model, &hp, err)) return false;
        layout = EngineLayout();
        // MTP GGUFs: only the base layers run; trailing nextn layers are ignored.
        layout.n_layer = hp.base_layers();
        layout.n_nextn = hp.nextn_predict_layers;
        layout.ple_layers = hp.ple_layers;
        const uint64_t n = hp.n_embd, hc = hp.hc_count;
        if (n * hc > (1u << 28)) {
            set_err(err, "load: n_embd * hc_count too large");
            return false;
        }
        hc_dims = mtl::HcDims{hp.n_embd, hp.hc_count, hp.hc_lowrank, hp.rms_eps};

        const GGUFTensorInfo* te = find("token_embd.weight");
        if (!te || te->ne[0] != n || te->ne[1] == 0 || te->ne[1] > 0x7FFFFFFFull || te->ne[2] != 1) {
            set_err(err, "load: token_embd.weight missing or not [n_embd, n_vocab]");
            return false;
        }
        n_vocab = static_cast<uint32_t>(te->ne[1]);
        if (!load_mat("token_embd.weight", n, n_vocab, &tok_embd, err)) return false;
        if (find("output.weight")) {
            if (!load_mat("output.weight", n, n_vocab, &output, err)) return false;
        } else {
            tied = layout.tied_output = true;
        }
        if (!load_hc("output_hc", false, &head, err)) return false;

        // Engram (NVMe, F_NOCACHE) for the PLE layers; the raw-row cache
        // exists only when explicitly requested (engram_cache_bytes > 0).
        // --ple-gguf: the table comes from a standalone GGUF instead.
        const GGUFModel* engram_src = &model;
        if (!opt.ple_gguf_path.empty()) {
            if (!ple_model.open(opt.ple_gguf_path, err)) {
                set_err(err, "load: --ple-gguf '" + opt.ple_gguf_path + "': " + (err ? *err : std::string()));
                return false;
            }
            const GGUFTensorInfo* pti = ple_model.find_tensor(kEngramTensorName);
            if (!pti) {
                set_err(err, "load: --ple-gguf '" + opt.ple_gguf_path + "' has no " + kEngramTensorName);
                return false;
            }
            if (const GGUFTensorInfo* mti = find(kEngramTensorName); mti && mti->ne[0] != pti->ne[0]) {
                set_err(err, "load: --ple-gguf row_elems " + std::to_string(pti->ne[0]) +
                                 " does not match the model's embedded Engram row_elems " + std::to_string(mti->ne[0]));
                return false;
            }
            engram_src = &ple_model;
            external_ple = true;
        }
        if (!engram.open(*engram_src, hp, err, default_engram_io(), opt.engram_cache_bytes)) {
            if (external_ple) set_err(err, "load: --ple-gguf: " + (err ? *err : std::string()));
            return false;
        }
        ple_dims = PleDims::from_hparams(hp, engram.row_elems());
        if (ple_dims.emb_dim == 0) {
            set_err(err, "load: PLE embedding width overflows");
            return false;
        }

        layers.resize(hp.base_layers());
        for (uint32_t il = 0; il < hp.base_layers(); ++il) {
            Layer& L = layers[il];
            L.recurrent = hp.is_recurrent(il);
            for (size_t s = 0; s < hp.ple_layers.size(); ++s) {
                if (hp.ple_layers[s] == il) L.ple_slot = static_cast<int>(s);
            }
            if (L.ple_slot >= 0 && !load_ple(il, L, err)) return false;
            if (!load_hc(blk(il, "hc_attn"), true, &L.hc_attn, err) || !load_hc(blk(il, "hc_ffn"), true, &L.hc_ffn, err)) {
                return false;
            }
            if (L.recurrent) {
                ++layout.n_recurrent;
                if (!load_gdn(il, L, err)) return false;
            } else {
                ++layout.n_attention;
                if (!load_qsa(il, L, err)) return false;
            }
            if (!load_ffn(il, L, err)) return false;
        }
        // Persistent decode working set: last-token logits + scratch arena.
        arena_tokens = std::min(opt.max_ubatch, kArenaMaxTokens);
        const uint64_t init_arena = arena_bytes(arena_tokens);
        if (init_arena == 0) {
            set_err(err, "load: scratch arena size overflow");
            return false;
        }
        if (!ctx.alloc(static_cast<uint64_t>(n_vocab) * kF, &lbuf, err) ||
            !ctx.reserve_scratch_arena(init_arena, err)) {
            return false;
        }
        is_loaded = true;
        state_ok = true;
        n_past = 0;
        history.clear();
        return true;
    }

    // Arena bytes for one micro-batch of T tokens: the trunk buffers that live
    // for the whole batch plus the largest per-layer (or final-head) set of op
    // temporaries; forward_chunk rewinds the arena after every layer. Mirrors
    // the scratch requests of metal_ops.mm (an underestimate only costs
    // fallback allocations, never correctness).
    uint64_t arena_bytes(uint32_t T) const {
        const uint64_t n = hp.n_embd, hc = hp.hc_count, lr = hp.hc_lowrank, HD = n * hc;
        auto mix_temps = [&](ArenaSize& a, const HcW& w) {
            a.f32(HD);  // xn
            a.f32(lr);  // lo
            a.f32(HD);  // gate
            if (w.down_inject.present()) a.f32(lr + hc);
        };
        ArenaSize trunk{T, 0};
        trunk.f32(HD);  // res
        trunk.f32(n);   // mixed
        trunk.f32(hc);  // inj
        trunk.f32(n);   // blk_out
        ArenaSize fin{T, 0};
        mix_temps(fin, head);
        uint64_t peak = fin.total;
        for (const Layer& L : layers) {
            ArenaSize a{T, 0};
            if (L.ple_slot >= 0) {
                const uint64_t C = ple_dims.channels(), S = ple_dims.n_streams;
                for (int i = 0; i < 5; ++i) a.f32(C);  // key, kn, qn, gated, normed
                a.f32(n);                              // value
                a.f32(S);                              // gate
            }
            mix_temps(a, L.hc_attn);
            if (L.recurrent) {
                const uint64_t C = L.gdn.conv_dim(), VD = L.gdn.value_dim(), H = L.gdn.n_v_heads;
                a.f32(L.qkv_gate.present() ? C + VD : C);  // proj
                a.f32(VD);                                  // z
                a.f32(L.beta_alpha.present() ? 2 * H : H);  // ba
                if (!L.beta_alpha.present()) a.f32(H);      // ar
                a.f32(H);                                   // beta
                a.f32(H);                                   // g
                a.f32(C);                                   // conv_out
                a.f32(VD);                                  // o
            } else {
                const uint64_t hd = L.qsa.head_dim, QF = 2ull * L.qsa.n_head * hd, KV = uint64_t(L.qsa.n_kv) * hd,
                               QH = uint64_t(L.qsa.n_head) * hd;
                if (L.attn_qkv.present()) {
                    a.f32(QF + 2 * KV);
                } else {
                    a.f32(QF);
                    a.f32(KV);
                    a.f32(KV);
                }
                a.f32(QH);  // q
                a.f32(QH);  // att
                const bool compact = L.qsa.kv_type != mtl::KvCacheType::F32;
                if (compact) a.f32(KV);  // k_tmp
                if (L.qsa.indexer()) {
                    a.f32(uint64_t(L.qsa.idx_n_head) * L.qsa.idx_dim);  // qi_raw
                    a.f32(uint64_t(L.qsa.idx_n_head) * L.qsa.idx_dim);  // qi
                    a.f32_plus(L.qsa.idx_dim, L.qsa.ratio - 1);         // idx_chunk: (tail + T) rows, tail < ratio
                    // idx_pool_tmp: b_hi - b_lo <= (ratio - 1 + T) / ratio <= T blocks.
                    if (compact) a.f32(L.qsa.idx_dim);
                }
            }
            mix_temps(a, L.hc_ffn);
            if (L.moe) {
                const uint64_t E = L.moe_d.n_expert, K = L.moe_d.k, F = L.moe_d.n_ff, Fs = L.moe_d.n_ff_sh;
                a.f32(E);      // logits
                a.f32(F * K);  // h
                a.f32(n * K);  // routed
                if (L.gate_up_exps.present()) {
                    a.f32(2 * F * K);
                } else {
                    a.f32(F * K);
                    a.f32(F * K);
                }
                if (Fs) {
                    a.f32(Fs);  // sg
                    a.f32(Fs);  // su
                    a.f32(Fs);  // sh
                    a.f32(n);   // sout
                    a.f32(1);   // sgl
                }
                a.f32(K);  // ids
                a.f32(K);  // weights
            } else {
                a.f32(L.n_ff_dense);
                a.f32(L.n_ff_dense);
            }
            if (a.overflow) return 0;
            peak = std::max(peak, a.total);
        }
        uint64_t sum = 0;
        if (trunk.overflow || fin.overflow || !checked_add_u64(trunk.total, peak, &sum)) return 0;
        return sum;
    }

    void release() {
        if (ctx.in_batch()) ctx.abort_batch();
        lbuf.release();
        ctx.release_scratch_arena();
        arena_tokens = 0;
        layers.clear();  // releases every per-layer weight + state buffer
        tok_embd = Mat();
        output = Mat();
        head = HcW();
        engram.close();
        ple_model = GGUFModel();
        external_ple = false;
        prefetch_overlaps = 0;
        is_loaded = state_ok = tied = false;
        n_vocab = n_past = 0;
        history.clear();
        hp = Qwen4HParams();
        model = GGUFModel();
    }

    bool reset(std::string* err) {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        for (Layer& L : layers) {
            L.gdn_state.reset();
            L.qsa_cache.reset();
            L.ple_state.reset();
        }
        n_past = 0;
        history.clear();
        state_ok = true;
        return true;
    }

    // ---- host-RAM sequence snapshots ----------------------------------------
    // One contiguous run of state bytes at the start of a state buffer, held
    // in EngineSnapshot::data (FP32, kv == false) or ::kv_bytes (compact
    // F16 / NVFP4 QSA k / v / idx_pool, kv == true).
    struct StateSeg {
        const MetalBuffer* buf = nullptr;
        uint64_t bytes = 0;
        bool kv = false;
    };
    struct StateTotals {
        uint64_t data_floats = 0, kv_bytes = 0;
    };
    static StateTotals state_totals(const std::vector<StateSeg>& segs) {
        StateTotals t;
        for (const StateSeg& s : segs) {
            if (s.kv) {
                t.kv_bytes += s.bytes;
            } else {
                t.data_floats += s.bytes / kF;
            }
        }
        return t;
    }

    // Every state segment a snapshot of `np` tokens holds, in canonical
    // order: per layer, the PLE rolling conv history (whole buffer), the GDN
    // conv history + ssm state (whole buffers), or the QSA k / v rows
    // [0, np), the live indexer tail slots [0, np % ratio) and idx_pool
    // blocks [0, np / ratio).
    bool state_segments(uint32_t np, std::vector<StateSeg>* segs, std::string* err) const {
        segs->clear();
        auto whole = [&](const MetalBuffer& b) {
            segs->push_back(StateSeg{&b, b.bytes() - b.bytes() % kF, false});
            return b.valid() && b.bytes() % kF == 0;
        };
        auto rows = [&](const MetalBuffer& b, uint64_t n_bytes, bool kv) {
            segs->push_back(StateSeg{&b, n_bytes, kv});
            return b.valid() && n_bytes <= b.bytes() && (kv || n_bytes % kF == 0);
        };
        for (const Layer& L : layers) {
            bool ok = true;
            if (L.ple_slot >= 0) ok = whole(L.ple_state.buffer());
            if (L.recurrent) {
                ok = ok && whole(L.gdn_state.conv()) && whole(L.gdn_state.ssm());
            } else {
                const bool compact = L.qsa.kv_type != mtl::KvCacheType::F32;
                const uint64_t kv = static_cast<uint64_t>(np) * mtl::qsa_kv_row_bytes(L.qsa.kv_type, L.qsa.n_kv,
                                                                                      L.qsa.head_dim);
                ok = ok && rows(L.qsa_cache.k(), kv, compact) && rows(L.qsa_cache.v(), kv, compact);
                if (ok && L.qsa.indexer()) {
                    const uint64_t I = L.qsa.idx_dim, R = L.qsa.ratio, pool_elem = compact ? 2 : kF;
                    ok = rows(L.qsa_cache.idx_tail(), (np % R) * I * kF, false) &&
                         rows(L.qsa_cache.idx_pool(), (np / R) * I * pool_elem, compact);
                }
            }
            if (!ok) {
                set_err(err, "engine: sequence state buffers are missing or too small for a snapshot");
                return false;
            }
        }
        return true;
    }

    // FNV-1a over the model identity (shard paths + sizes, uploaded weight
    // bytes, vocabulary) and every dimension that shapes the state layout.
    // max_ctx is deliberately excluded: snapshots hold only rows [0, n_past)
    // and restore checks n_past <= max_ctx explicitly.
    uint64_t fingerprint() const {
        if (!is_loaded) return 0;
        uint64_t h = 0xcbf29ce484222325ull;
        auto bytes = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) {
                h ^= b[i];
                h *= 0x100000001b3ull;
            }
        };
        auto u64 = [&](uint64_t v) { bytes(&v, sizeof(v)); };
        auto f32 = [&](float v) {
            uint32_t u = 0;
            std::memcpy(&u, &v, sizeof(u));
            u64(u);
        };
        for (const GGUFShard& sh : model.shards()) {
            u64(sh.path.size());
            bytes(sh.path.data(), sh.path.size());
            u64(sh.file_size);
        }
        // Engram source: a snapshot never crosses PLE tables (--ple-gguf).
        u64(external_ple ? 1 : 0);
        for (const GGUFShard& sh : ple_model.shards()) {
            u64(sh.path.size());
            bytes(sh.path.data(), sh.path.size());
            u64(sh.file_size);
        }
        u64(static_cast<uint64_t>(engram.type()));
        u64(layout.weight_bytes);
        u64(n_vocab);
        u64(hp.n_layer);
        u64(hp.n_embd);
        u64(hp.hc_count);
        u64(hp.ple_ngram_size);
        u64(ple_dims.channels());
        u64(ple_dims.hist_len());
        u64(ple_dims.emb_dim);
        for (const Layer& L : layers) {
            u64(L.recurrent ? 1 : 0);
            u64(static_cast<uint64_t>(static_cast<int64_t>(L.ple_slot)));
            if (L.ple_slot >= 0) u64(L.ple_state.buffer().bytes());
            if (L.recurrent) {
                u64(L.gdn.conv_dim());
                u64(L.gdn.value_dim());
                u64(L.gdn.n_v_heads);
                u64(L.gdn.head_k_dim);
                u64(L.gdn.head_v_dim);
                u64(L.gdn.conv_kernel);
                u64(L.gdn_state.conv().bytes());
                u64(L.gdn_state.ssm().bytes());
            } else {
                u64(L.qsa.n_kv);
                u64(L.qsa.head_dim);
                u64(L.qsa.rope_dim);
                f32(L.qsa.rope_base);
                u64(L.qsa.idx_dim);
                u64(L.qsa.idx_rope_dim);
                u64(L.qsa.ratio);
                u64(L.qsa.top_k);
                u64(static_cast<uint64_t>(L.qsa.kv_type));
            }
        }
        return h == 0 ? 1 : h;  // 0 is reserved for "empty snapshot"
    }

    uint64_t snapshot_bytes() const {
        if (!is_loaded || ctx.in_batch() || !state_ok) return 0;
        std::vector<StateSeg> segs;
        if (!state_segments(n_past, &segs, nullptr)) return 0;
        const StateTotals t = state_totals(segs);
        if (t.data_floats > UINT64_MAX / kF) return UINT64_MAX;
        const uint64_t hist_b = static_cast<uint64_t>(history.size()) * sizeof(int32_t);
        uint64_t sum = 0, all = 0;
        if (!checked_add_u64(t.data_floats * kF, t.kv_bytes, &sum) || !checked_add_u64(sum, hist_b, &all)) {
            return UINT64_MAX;
        }
        return all;
    }

    bool save_snapshot(EngineSnapshot* out, std::string* err) const {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (!out) {
            set_err(err, "engine: save_snapshot needs an output snapshot");
            return false;
        }
        if (ctx.in_batch()) {
            set_err(err, "engine: cannot snapshot while a batch is open");
            return false;
        }
        if (!state_ok) {
            set_err(err, "engine: sequence state is invalid after a partial or GPU failure; call reset_state()");
            return false;
        }
        std::vector<StateSeg> segs;
        if (!state_segments(n_past, &segs, err)) return false;
        const StateTotals t = state_totals(segs);
        EngineSnapshot snap;
        try {
            snap.data.resize(static_cast<size_t>(t.data_floats));
            snap.kv_bytes.resize(static_cast<size_t>(t.kv_bytes));
            snap.history = history;
        } catch (const std::bad_alloc&) {
            set_err(err, "engine: cannot allocate " + std::to_string(t.data_floats * kF + t.kv_bytes) +
                             " host bytes for a snapshot");
            return false;
        }
        uint8_t* pd = reinterpret_cast<uint8_t*>(snap.data.data());
        uint8_t* pk = snap.kv_bytes.data();
        for (const StateSeg& s : segs) {
            uint8_t*& p = s.kv ? pk : pd;
            if (s.bytes) std::memcpy(p, s.buf->data(), static_cast<size_t>(s.bytes));
            p += s.bytes;
        }
        snap.n_past = n_past;
        snap.fingerprint = fingerprint();
        *out = std::move(snap);
        return true;
    }

    bool restore_snapshot(const EngineSnapshot& snap, std::string* err) {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (ctx.in_batch()) {
            set_err(err, "engine: cannot restore a snapshot while a batch is open");
            return false;
        }
        if (snap.empty()) {
            set_err(err, "engine: snapshot is empty");
            return false;
        }
        if (snap.fingerprint != fingerprint()) {
            set_err(err, "engine: snapshot was taken from a different model or layout");
            return false;
        }
        if (snap.n_past > opt.max_ctx) {
            set_err(err, "engine: snapshot n_past " + std::to_string(snap.n_past) + " exceeds max_ctx " +
                             std::to_string(opt.max_ctx));
            return false;
        }
        const size_t keep = hp.ple_ngram_size > 1 ? hp.ple_ngram_size - 1 : 0;
        if (snap.history.size() != std::min<size_t>(snap.n_past, keep)) {
            set_err(err, "engine: snapshot history length does not match its n_past");
            return false;
        }
        for (int32_t t : snap.history) {
            if (t < 0 || static_cast<uint32_t>(t) >= n_vocab) {
                set_err(err, "engine: snapshot history holds an out-of-vocabulary token");
                return false;
            }
        }
        std::vector<StateSeg> segs;
        if (!state_segments(snap.n_past, &segs, err)) return false;
        const StateTotals t = state_totals(segs);
        if (t.data_floats != snap.data.size()) {
            set_err(err, "engine: snapshot holds " + std::to_string(snap.data.size()) + " state floats, expected " +
                             std::to_string(t.data_floats));
            return false;
        }
        if (t.kv_bytes != snap.kv_bytes.size()) {
            set_err(err, "engine: snapshot holds " + std::to_string(snap.kv_bytes.size()) +
                             " compact KV bytes, expected " + std::to_string(t.kv_bytes));
            return false;
        }
        // From here on nothing can fail. Cells past snap.n_past must read as
        // they would after reset_state(): with valid state they are zero
        // beyond the current n_past, so only [snap.n_past, n_past) needs
        // clearing; after a failure everything is cleared.
        if (!state_ok) {
            for (Layer& L : layers) {
                L.gdn_state.reset();
                L.qsa_cache.reset();
                L.ple_state.reset();
            }
        } else {
            for (const Layer& L : layers) {
                if (L.recurrent) continue;
                // Byte range [from, to) of b.
                auto zero = [](const MetalBuffer& b, uint64_t from, uint64_t to) {
                    if (b.valid() && to > from && to <= b.bytes()) {
                        std::memset(static_cast<uint8_t*>(b.data()) + from, 0, static_cast<size_t>(to - from));
                    }
                };
                const bool compact = L.qsa.kv_type != mtl::KvCacheType::F32;
                const uint64_t row = mtl::qsa_kv_row_bytes(L.qsa.kv_type, L.qsa.n_kv, L.qsa.head_dim);
                zero(L.qsa_cache.k(), snap.n_past * row, static_cast<uint64_t>(n_past) * row);
                zero(L.qsa_cache.v(), snap.n_past * row, static_cast<uint64_t>(n_past) * row);
                if (L.qsa.indexer()) {
                    const uint64_t I = L.qsa.idx_dim, R = L.qsa.ratio, pool_elem = compact ? 2 : kF;
                    zero(L.qsa_cache.idx_pool(), (snap.n_past / R) * I * pool_elem, (n_past / R) * I * pool_elem);
                    zero(L.qsa_cache.idx_tail(), (snap.n_past % R) * I * kF, R * I * kF);
                }
            }
        }
        const uint8_t* pd = reinterpret_cast<const uint8_t*>(snap.data.data());
        const uint8_t* pk = snap.kv_bytes.data();
        for (const StateSeg& s : segs) {
            const uint8_t*& p = s.kv ? pk : pd;
            if (s.bytes) std::memcpy(s.buf->data(), p, static_cast<size_t>(s.bytes));
            p += s.bytes;
        }
        n_past = snap.n_past;
        history = snap.history;
        state_ok = true;
        return true;
    }

    // One micro-batch (one command buffer; two when the T == 1 Engram gather
    // overlaps layer 0, specs/SLICE-9-PLE-ROOFLINE.md §3.4.5).
    bool forward_chunk(const int32_t* toks, uint32_t T, bool all_logits, float* logits_out, std::string* err) {
        const uint32_t n = hp.n_embd, hc = hp.hc_count;
        const uint64_t C = static_cast<uint64_t>(n) * hc;
        // Host side: PLE n-gram rows for every PLE layer (fail-closed row
        // validation before anything touches the GPU), then the F_NOCACHE
        // gathers -- synchronously, or on a worker thread overlapped with the
        // GPU's layer 0 for a single-token decode whose layer 0 has no PLE.
        const bool overlap = opt.overlap_engram_prefetch && T == 1 && !hp.ple_layers.empty() && !layers.empty() &&
                             layers[0].ple_slot < 0 && T <= arena_tokens;
        std::vector<std::vector<uint32_t>> ple_rows(hp.ple_layers.size());
        std::vector<std::vector<float>> ple_emb(hp.ple_layers.size());
        for (size_t s = 0; s < hp.ple_layers.size(); ++s) {
            if (!compute_ple_rows(std::span<const int32_t>(toks, T), history, hp, engram.n_rows(), &ple_rows[s], err,
                                  s)) {
                return false;
            }
            ple_emb[s].resize(static_cast<size_t>(T) * ple_dims.emb_dim);
            if (!overlap && !engram.gather_rows(ple_rows[s], ple_emb[s].data(), err)) return false;
        }
        const uint32_t n_out = all_logits ? T : 1;
        // Last-token logits land in the persistent lbuf; all-token logits need
        // a buffer of their own.
        MetalBuffer lbuf_all;
        const MetalBuffer* lout = &lbuf;
        if (all_logits) {
            if (!ctx.alloc(static_cast<uint64_t>(n_out) * n_vocab * kF, &lbuf_all, err)) return false;
            lout = &lbuf_all;
        }
        // Engram worker (overlap only). Declared after ple_rows / ple_emb, so
        // its destructor joins the thread on every exit path before the
        // buffers it writes are freed.
        struct Prefetch {
            std::thread th;
            bool ok = true;
            std::string err;
            void join() {
                if (th.joinable()) th.join();
            }
            ~Prefetch() { join(); }
        } pf;
        auto gather_all = [this, &ple_rows, &ple_emb, &pf]() {
            for (size_t s = 0; s < ple_rows.size(); ++s) {
                if (!engram.gather_rows(ple_rows[s], ple_emb[s].data(), &pf.err)) {
                    pf.ok = false;
                    return;
                }
            }
        };
        bool committed = false;  // a command buffer of this batch already reached the GPU
        if (!ctx.begin_batch(err)) return false;  // restarts the arena cursor
        bool ok = [&]() -> bool {
            // Host-written inputs (token ids, PLE rows) are staged in per-batch
            // buffers, so every micro-batch still passes the max_gpu_bytes
            // check before anything is committed (fails closed with state
            // intact, as tests/test_slice3.mm's mid-prefill guard requires).
            // With the overlap the PLE staging buffers are allocated here too,
            // before the layer-0 command buffer is committed.
            const MetalBuffer* ids = nullptr;
            if (!ctx.alloc_scratch(static_cast<uint64_t>(T) * 4, &ids, err, false)) return false;
            std::memcpy(ids->data(), toks, static_cast<size_t>(T) * 4);
            std::vector<const MetalBuffer*> emb(ple_emb.size(), nullptr);
            for (size_t s = 0; s < ple_emb.size(); ++s) {
                if (!ctx.alloc_scratch(ple_emb[s].size() * kF, &emb[s], err, false)) return false;
                if (!overlap) std::memcpy(emb[s]->data(), ple_emb[s].data(), ple_emb[s].size() * kF);
            }
            // Large prefill chunks (T > persistent arena) get one batch-scoped
            // arena so arena_rewind recycles per-layer temporaries across all
            // layers instead of accumulating 40 layers of fallback buffers.
            if (T > arena_tokens) {
                const uint64_t need = arena_bytes(T);
                if (need == 0) {
                    set_err(err, "engine: prefill scratch arena size overflow");
                    return false;
                }
                if (need > ctx.scratch_arena_bytes() && !ctx.use_batch_arena(need, err)) return false;
            }
            // Trunk buffers live for the whole batch (allocated before the
            // layer mark, never rewound); every op temporary of a layer is
            // allocated after it and recycled when the layer ends.
            MetalBinding res, mixed, inj, blk_out;
            if (!ctx.alloc_arena_scratch(C * T * kF, &res, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(n) * T * kF, &mixed, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(hc) * T * kF, &inj, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(n) * T * kF, &blk_out, err)) {
                return false;
            }
            const uint64_t layer_mark = ctx.arena_mark();
            if (overlap) {
                // Every GPU allocation of this step is done: start the NVMe
                // gather while layer 0 is encoded and executed.
                try {
                    pf.th = std::thread(gather_all);
                } catch (const std::system_error&) {
                    gather_all();  // no thread available: gather inline (same bits)
                }
            }
            if (!mtl::get_rows(ctx, tok_embd.type, tok_embd.buf, n, n_vocab, *ids, T, hc, res, err)) return false;
            for (uint32_t il = 0; il < layers.size(); ++il) {
                Layer& L = layers[il];
                if (overlap && il == 1) {
                    // Layer 0 runs on the GPU while the worker finishes its preads.
                    if (!ctx.commit_and_continue_batch(err)) return false;
                    committed = true;
                    pf.join();
                    if (!pf.ok) {
                        set_err(err, pf.err);
                        return false;
                    }
                    // Safe: the committed command buffer never reads emb[s] and
                    // the one that does has not been committed yet.
                    for (size_t s = 0; s < ple_emb.size(); ++s) {
                        std::memcpy(emb[s]->data(), ple_emb[s].data(), ple_emb[s].size() * kF);
                    }
                    ++prefetch_overlaps;
                }
                if (L.ple_slot >= 0 &&
                    !mtl::ple_metal_forward(ctx, ple_dims, L.ple_w(), res, *emb[static_cast<size_t>(L.ple_slot)], T,
                                            &L.ple_state, res, err)) {
                    return false;
                }
                if (!mtl::hc_mix(ctx, hc_dims, L.hc_attn.view(), res, T, mixed, inj, err)) return false;
                const bool mix_ok = L.recurrent
                                        ? mtl::gdn_forward(ctx, L.gdn, L.gdn_w(), mixed, T, &L.gdn_state, blk_out, err)
                                        : mtl::qsa_forward(ctx, L.qsa, L.qsa_w(), mixed, T, n_past, &L.qsa_cache,
                                                           blk_out, err);
                if (!mix_ok || !mtl::hc_post_combine(ctx, res, blk_out, inj, n, hc, T, res, err) ||
                    !mtl::hc_mix(ctx, hc_dims, L.hc_ffn.view(), res, T, mixed, inj, err)) {
                    return false;
                }
                if (L.moe) {
                    if (!mtl::moe_ffn_forward(ctx, L.moe_d, L.moe_w(), mixed, T, blk_out, err)) return false;
                } else {
                    MetalBinding g, u;
                    const uint64_t fb = static_cast<uint64_t>(L.n_ff_dense) * T * kF;
                    if (fb / kF > std::numeric_limits<uint32_t>::max() || !ctx.alloc_arena_scratch(fb, &g, err) ||
                        !ctx.alloc_arena_scratch(fb, &u, err)) {
                        return false;
                    }
                    const uint32_t nf = static_cast<uint32_t>(fb / kF);
                    if (!(mtl::mul_mat(ctx, L.ffn_gate.type, L.ffn_gate.buf, n, L.n_ff_dense, mixed, T, g, err) &&
                          mtl::mul_mat(ctx, L.ffn_up.type, L.ffn_up.buf, n, L.n_ff_dense, mixed, T, u, err) &&
                          mtl::swiglu_mul(ctx, g, u, nf, g, err) &&
                          mtl::mul_mat(ctx, L.ffn_down.type, L.ffn_down.buf, L.n_ff_dense, n, g, T, blk_out, err))) {
                        return false;
                    }
                }
                if (!mtl::hc_post_combine(ctx, res, blk_out, inj, n, hc, T, res, err)) return false;
                // Layer temporaries are dead: the next layer reuses the region
                // (the serial encoder -- and, across a commit_and_continue
                // split, the serial queue -- orders every later dispatch after them).
                ctx.arena_rewind(layer_mark);
            }
            // Final head: hc_mix over the trunk streams (no inject), then output.weight.
            const MetalBinding last = res.at(all_logits ? 0 : static_cast<uint64_t>(T - 1) * C * kF);
            const Mat& out_w = tied ? tok_embd : output;
            return mtl::hc_mix(ctx, hc_dims, head.view(), last, n_out, mixed, MetalBinding(), err) &&
                   mtl::mul_mat(ctx, out_w.type, out_w.buf, n, n_vocab, mixed, n_out, *lout, err);
        }();
        if (!ok) {
            // Before any commit: host-side validation failed, nothing reached
            // the GPU, state intact. After the layer-0 commit (Engram failure
            // or a later validation error): layer 0 already advanced its
            // recurrent / KV state, so the sequence state is invalid.
            std::string keep = err ? *err : std::string();
            if (ctx.in_batch()) ctx.abort_batch();  // waits for the committed prefix
            pf.join();
            if (committed) {
                state_ok = false;
                if (err) *err = keep + " (layer 0 already committed; call reset_state())";
            }
            return false;
        }
        if (!ctx.end_batch_and_wait(err)) {
            state_ok = false;  // the GPU may have partially advanced recurrent state
            return false;
        }
        std::memcpy(logits_out, lout->data(), static_cast<size_t>(n_out) * n_vocab * kF);
        n_past += T;
        const size_t keep = hp.ple_ngram_size > 1 ? hp.ple_ngram_size - 1 : 0;
        history.insert(history.end(), toks, toks + T);
        if (history.size() > keep) history.erase(history.begin(), history.end() - static_cast<std::ptrdiff_t>(keep));
        return true;
    }

    bool forward(std::span<const int32_t> tokens, std::vector<float>* logits, std::string* err, bool all_logits) {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (!state_ok) {
            set_err(err, "engine: sequence state is invalid after a partial or GPU failure; call reset_state()");
            return false;
        }
        if (tokens.empty() || !logits) {
            set_err(err, "engine: forward needs at least one token");
            return false;
        }
        if (static_cast<uint64_t>(n_past) + tokens.size() > opt.max_ctx) {
            set_err(err, "engine: context overflow (" + std::to_string(n_past) + " + " + std::to_string(tokens.size()) +
                             " > max_ctx " + std::to_string(opt.max_ctx) + ")");
            return false;
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) >= n_vocab) {
                set_err(err, "engine: token id " + std::to_string(tokens[i]) + " at index " + std::to_string(i) +
                                 " is outside the vocabulary (" + std::to_string(n_vocab) + ")");
                return false;
            }
        }
        const size_t T = tokens.size();
        logits->assign(all_logits ? T * n_vocab : n_vocab, 0.0f);
        for (size_t t0 = 0; t0 < T;) {
            const uint32_t c = static_cast<uint32_t>(std::min<size_t>(opt.max_ubatch, T - t0));
            float* dst = all_logits ? logits->data() + t0 * n_vocab : logits->data();
            if (!forward_chunk(tokens.data() + t0, c, all_logits, dst, err)) {
                logits->clear();
                if (t0 > 0) {
                    state_ok = false;
                    if (err) {
                        *err += " (partial prefill committed after " + std::to_string(t0) +
                                " tokens; call reset_state())";
                    }
                }
                return false;
            }
            t0 += c;
        }
        return true;
    }
};

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() { impl_->release(); }

bool Qwen4Engine::load(const std::string& gguf_path, const EngineOptions& opt, std::string* err) {
    if (!impl_->load(gguf_path, opt, err)) {
        impl_->release();
        return false;
    }
    return true;
}
void Qwen4Engine::unload() { impl_->release(); }
bool Qwen4Engine::loaded() const { return impl_->is_loaded; }
bool Qwen4Engine::reset_state(std::string* err) { return impl_->reset(err); }
uint64_t Qwen4Engine::snapshot_bytes() const { return impl_->snapshot_bytes(); }
bool Qwen4Engine::save_snapshot(EngineSnapshot* out, std::string* err) const { return impl_->save_snapshot(out, err); }
bool Qwen4Engine::restore_snapshot(const EngineSnapshot& snap, std::string* err) {
    return impl_->restore_snapshot(snap, err);
}
uint64_t Qwen4Engine::state_fingerprint() const { return impl_->fingerprint(); }
bool Qwen4Engine::forward(std::span<const int32_t> tokens, std::vector<float>* logits, std::string* err,
                          bool all_logits) {
    return impl_->forward(tokens, logits, err, all_logits);
}
uint32_t Qwen4Engine::n_past() const { return impl_->n_past; }
uint32_t Qwen4Engine::n_vocab() const { return impl_->n_vocab; }
uint32_t Qwen4Engine::max_ctx() const { return impl_->opt.max_ctx; }
const Qwen4HParams& Qwen4Engine::hparams() const { return impl_->hp; }
const GGUFModel& Qwen4Engine::model() const { return impl_->model; }
const EngineLayout& Qwen4Engine::layout() const { return impl_->layout; }
MetalContext& Qwen4Engine::context() { return impl_->ctx; }
uint64_t Qwen4Engine::allocated_bytes() const { return impl_->ctx.allocated_bytes(); }
uint64_t Qwen4Engine::engram_rows_read() const { return impl_->engram.rows_read(); }
uint64_t Qwen4Engine::engram_bytes_read() const { return impl_->engram.bytes_read(); }
uint64_t Qwen4Engine::engram_cache_hits() const { return impl_->engram.cache_hits(); }
uint64_t Qwen4Engine::engram_cache_misses() const { return impl_->engram.cache_misses(); }
uint64_t Qwen4Engine::engram_cache_bytes() const { return impl_->engram.cache_bytes(); }
GGMLType Qwen4Engine::engram_type() const {
    return impl_->is_loaded ? impl_->engram.type() : GGMLType::F32;
}
bool Qwen4Engine::external_ple() const { return impl_->is_loaded && impl_->external_ple; }
uint64_t Qwen4Engine::engram_prefetch_overlaps() const { return impl_->prefetch_overlaps; }

}  // namespace q4m
