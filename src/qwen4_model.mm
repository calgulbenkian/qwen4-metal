// Qwen4Engine: full qwen4exp forward pass (see qwen4_model.hpp for the contract).
#include "qwen4_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <unistd.h>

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
// Slice 10: EngineOptions::spec_max_draft upper bound, and the largest
// micro-batch whose MTP hidden states are captured at once (prefill chunks
// are capped at it while the MTP block is loaded).
constexpr uint32_t kSpecMaxDraft = 16;
constexpr uint32_t kMtpMaxCapture = 256;

// Sum of arena sub-allocations, each rounded up to the arena alignment
// (overflow-checked).
struct ArenaSize {
    uint64_t T = 1;
    uint64_t total = 0;
    bool overflow = false;
    void f32(uint64_t elems_per_tok) {
        uint64_t bytes = 0;
        if (!checked_mul_u64(elems_per_tok, T, &bytes) || !checked_mul_u64(bytes, kF, &bytes)) overflow = true;
        add_bytes(bytes);
    }
    void add_bytes(uint64_t bytes) {
        if (overflow) return;
        const uint64_t a = MetalContext::kArenaAlign;
        uint64_t rounded = 0, next = 0;
        if (!checked_add_u64(bytes, a - 1, &rounded)) {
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
    bool planned = false;
    bool present() const { return planned; }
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
    // Slice 10 VerifyStepCache (allocated only when spec_max_draft > 0):
    // per-step GDN ssm / conv and PLE conv snapshots, QSA idx_chunk.
    MetalBuffer snap_ssm, snap_conv, snap_ple, snap_idx;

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
    uint64_t head_projections = 0;
    MetalBuffer lbuf;              // persistent last-token logits [n_vocab] (all_logits == false)
    uint32_t arena_tokens = 0;     // micro-batch size the scratch arena covers

    // ---- Slice 10: zero-replay verify rollback -----------------------------
    MetalBuffer vbuf;              // verify logits [(spec_max_draft + 1) * n_vocab]
    uint64_t spec_bytes = 0;       // VerifyStepCache + vbuf + hidden capture
    bool verify_pending = false;
    uint32_t verify_old_n_past = 0, verify_T = 0;
    std::vector<int32_t> verify_tokens, verify_old_history;
    std::vector<float> verify_hidden;  // [T, hc * n_embd] post-last-base-layer state (MTP only)

    // ---- Slice 10: MTP draft module (blk.<base_layers()>) -----------------
    bool mtp_loaded = false;
    bool mtp_ok = true;            // false after an MTP failure (until reset_state)
    std::string mtp_err;
    uint64_t mtp_gpu_bytes = 0;
    Layer mtp;                     // HC + QSA (+ indexer) + HC + MoE / dense FFN
    Vec mtp_enorm, mtp_hnorm;
    Mat mtp_eh;
    HcW mtp_head;                  // nextn.hc_head_{norm,down,up}
    MetalBuffer hid_gpu;           // captured 4-stream hidden states [cap, hc * n_embd]
    uint32_t hid_cap = 0;          // tokens hid_gpu holds
    uint32_t mtp_n = 0;            // committed MTP rows: pairs (h_j, t_{j+1}), j < mtp_n
    uint32_t mtp_cursor = 0;       // rows written (tentative draft rows in [mtp_n, mtp_cursor))
    // Base hidden states and tokens of positions [mtp_n, n_past).
    std::vector<float> mtp_pend_h;
    std::vector<int32_t> mtp_pend_tok;
    std::vector<float> mtp_prev_hidden;  // post-block state of the last draft step [hc * n_embd]

    // ---- tensor loading ---------------------------------------------------
    // Resolve the actual layout once, before making any GPU allocation.
    // Destinations live in fixed engine members or the already-sized layers array.
    struct Weight {
        std::string name;
        MetalBuffer* dst;
        uint64_t bytes;
        bool expand;
    };
    std::vector<Weight> weights;
    size_t base_weights = 0;
    const GGUFModel* source = nullptr;
    WorkingSetEstimate est;
    const GGUFTensorInfo* find(const std::string& name) const { return source->find_tensor(name); }

    bool plan_weight(const std::string& name, MetalBuffer* dst, uint64_t bytes, bool expand, std::string* err) {
        if (!checked_add_u64(layout.weight_bytes, bytes, &layout.weight_bytes)) {
            set_err(err, "load: weight size overflow");
            return false;
        }
        weights.push_back({name, dst, bytes, expand});
        return true;
    }

    bool upload(const Weight& w, std::string* err) {
        if (!w.expand) return ctx.upload_tensor(model, w.name, w.dst, err);
        MetalBuffer raw;
        const auto* ti = find(w.name);
        if (!ctx.upload_tensor(model, w.name, &raw, err) || !ctx.alloc(w.bytes, w.dst, err)) return false;
        return dequant_row(ti->type, static_cast<const uint8_t*>(raw.data()), static_cast<float*>(w.dst->data()),
                           static_cast<int64_t>(ti->n_elems), err);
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
        m->planned = true;
        return plan_weight(name, &m->buf, ti->nbytes, false, err);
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
        v->len = static_cast<uint32_t>(ti->n_elems);
        return plan_weight(name, &v->buf, ti->n_elems * kF, ti->type != GGMLType::F32, err);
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
               load_mat(blk(il, "ssm_out.weight"), VD, n, &L.ssm_out, err);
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
        return true;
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
               load_conv_vec(blk(il, "ple_conv1d.weight"), ple_dims.conv_kernel, C, &L.ple_conv, err);
    }

    bool plan(const GGUFModel& input, const EngineOptions& o, std::string* err) {
        source = &input;
        opt = o;
        if (opt.max_ctx == 0 || opt.max_ctx > (1u << 24) || opt.max_ubatch == 0) {
            set_err(err, "load: max_ctx must be in [1, 2^24] and max_ubatch >= 1");
            return false;
        }
        if (std::string(mtl::kv_cache_type_name(opt.kv_cache)) == "invalid") {
            set_err(err, "load: unknown kv_cache type");
            return false;
        }
        if (opt.spec_max_draft > kSpecMaxDraft) {
            set_err(err, "load: spec_max_draft must be in [0, " + std::to_string(kSpecMaxDraft) + "]");
            return false;
        }
        if (!load_qwen4_hparams(input, &hp, err)) return false;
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

        // Resolve the PLE row width from metadata without reading any rows.
        // --ple-gguf: the table comes from a standalone GGUF instead.
        const GGUFModel* engram_src = source;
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
        const auto* table = engram_src->find_tensor(kEngramTensorName);
        if (!table) {
            set_err(err, std::string("load: missing ") + kEngramTensorName);
            return false;
        }
        ple_dims = PleDims::from_hparams(hp, table->ne[0]);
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
        base_weights = weights.size();
        if (opt.enable_mtp && !load_mtp(err)) return false;
        arena_tokens = std::min(opt.max_ubatch, kArenaMaxTokens);
        return estimate(err);
    }

    bool estimate(std::string* err) {
        // Round every non-zero Metal buffer conservatively to a whole VM page
        // so preflight never under-counts paravirtualized GPUs that page-align
        // small buffers; actual Metal allocatedSize remains authoritative.
        using Size = __uint128_t;
        const Size page = getpagesize();
        auto charge = [page](Size n) { return n == 0 ? Size(0) : (n + page - 1) / page * page; };
        Size base = 0, state = 0, next = 0, spec = 0, scores = 0;
        for (size_t i = 0; i < weights.size(); ++i)
            (i < base_weights ? base : next) += charge(weights[i].bytes);
        const Size K = opt.spec_max_draft;
        // Verify runs draft + 1 rows in one launch even with a smaller
        // prefill override. MTP sync may also use the whole capture buffer.
        const uint32_t prefill = mtp_loaded ? std::min(opt.max_ubatch, hid_cap) : opt.max_ubatch;
        const uint32_t ub = std::min(opt.max_ctx, std::max(prefill, opt.spec_max_draft + 1));
        auto qsa = [&](const mtl::QsaDims& d, bool is_mtp) {
            Size& bytes = is_mtp ? next : state;
            bytes += 2 * charge(Size(d.max_ctx) * mtl::qsa_kv_row_bytes(d.kv_type, d.n_kv, d.head_dim));
            bytes += charge(std::max(1u, d.rope_dim / 2) * kF);
            if (!d.indexer()) return;
            const Size nb = d.max_ctx / d.ratio;
            const Size tail = Size(d.ratio) * d.idx_dim * kF;
            bytes += charge(tail) + charge(std::max(1u, d.idx_rope_dim / 2) * kF);
            bytes += charge(std::max<Size>(1, nb) * d.idx_dim * (d.kv_type == KvCacheType::F32 ? kF : 2));
            if (is_mtp) next += charge(tail);
            else if (K) spec += charge((d.ratio + K) * d.idx_dim * kF);
            if (nb > d.budget()) scores = std::max(scores, 2 * charge(nb * ub * kF));
        };
        for (const auto& L : layers) {
            if (L.ple_slot >= 0) {
                const Size hist = Size(ple_dims.conv_kernel - 1) * ple_dims.dilation;
                const Size row = Size(ple_dims.channels()) * kF;
                state += charge(std::max<Size>(1, hist) * row);
                spec += charge(K * hist * row);
            }
            if (L.recurrent) {
                const auto& d = L.gdn;
                const Size ssm = Size(d.value_dim()) * d.head_k_dim * kF;
                const Size row = Size(d.conv_dim()) * kF;
                state += charge(ssm) + charge(std::max(1u, d.conv_kernel - 1) * row);
                spec += charge(K * ssm) + charge(K * (d.conv_kernel - 1) * row);
            } else {
                qsa(L.qsa, false);
            }
        }
        if (mtp_loaded) {
            qsa(mtp.qsa, true);
            spec += charge(Size(hid_cap) * hp.n_embd * hp.hc_count * kF);
        }
        if (K) spec += charge((K + 1) * n_vocab * kF);
        const uint64_t arena = arena_bytes(arena_tokens), batch = arena_bytes(ub);
        const Size scratch = charge(arena) + charge(n_vocab * kF);
        const Size resident = base + state + next + spec + scratch;
        // A batch arena coexists with the persistent one. Include staging,
        // the optional second PLE buffer and bounded all-row projection.
        const Size ple = charge(Size(ub) * ple_dims.emb_dim * hp.ple_layers.size() * kF);
        // forward_scored keeps its output buffer through mtp_append.
        // The current PLE gather is released before MTP hidden staging,
        // but the next prefetched gather may still be live during sync.
        const Size ahead = opt.overlap_engram_prefetch && ub < opt.max_ctx ? ple : 0;
        const Size hidden = mtp_loaded ? charge(Size(ub) * hp.n_embd * hp.hc_count * kF) : 0;
        const Size extra = (batch > arena ? charge(batch) : 0) + scores + charge(ub * kF) +
                           ahead + std::max(ple, hidden) + charge(Size(ub) * n_vocab * kF);
        if (!arena || !batch || resident + extra > UINT64_MAX) {
            set_err(err, "load: working set size overflow");
            return false;
        }
        est = {uint64_t(base), uint64_t(state), uint64_t(next), uint64_t(spec), uint64_t(scratch),
               uint64_t(extra), uint64_t(resident), uint64_t(resident + extra)};
        return true;
    }

    bool load(const std::string& path, const EngineOptions& o, std::string* err) {
        release();
        if (!model.open(path, err) || !plan(model, o, err)) return false;
        if (opt.max_gpu_bytes && est.resident_gpu_bytes > opt.max_gpu_bytes) {
            set_err(err, "load: resident_gpu_bytes " + std::to_string(est.resident_gpu_bytes) +
                         " exceeds max_gpu_bytes " + std::to_string(opt.max_gpu_bytes));
            return false;
        }
        if (!ctx.initialized() && !ctx.init(err, opt.max_gpu_bytes, opt.min_free_ram_bytes)) return false;
        if (!engram.open(external_ple ? ple_model : model, hp, err, default_engram_io(), opt.engram_cache_bytes)) {
            if (external_ple) set_err(err, "load: --ple-gguf: " + (err ? *err : std::string()));
            return false;
        }
        for (size_t i = 0; i < weights.size(); ++i) {
            if (!upload(weights[i], err)) return false;
            if (i >= base_weights) mtp_gpu_bytes += weights[i].dst->charged_bytes();
        }
        weights.clear();
        if (!ctx.check_host_ram_floor(est.spec_cache_bytes + est.scratch_arena_bytes, "load_post_weights", err))
            return false;
        for (Layer& L : layers) {
            if (L.ple_slot >= 0 && !L.ple_state.init(ctx, ple_dims, err)) return false;
            if (L.recurrent ? !L.gdn_state.init(ctx, L.gdn, err) : !L.qsa_cache.init(ctx, L.qsa, err)) return false;
        }
        if (mtp_loaded) {
            const uint64_t before = ctx.allocated_bytes();
            if (!mtp.qsa_cache.init(ctx, mtp.qsa, err)) return false;
            if (mtp.qsa.indexer() &&
                !ctx.alloc(uint64_t(mtp.qsa.ratio) * mtp.qsa.idx_dim * kF, &mtp.snap_idx, err)) return false;
            mtp_gpu_bytes += ctx.allocated_bytes() - before;
        }
        const uint64_t before = ctx.allocated_bytes();
        if (mtp_loaded && !ctx.alloc(uint64_t(hid_cap) * hp.n_embd * hp.hc_count * kF, &hid_gpu, err)) return false;
        if (opt.spec_max_draft && !alloc_spec_cache(err)) return false;
        spec_bytes = ctx.allocated_bytes() - before;
        const uint64_t init_arena = arena_bytes(arena_tokens);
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
        std::vector<const Layer*> all;
        for (const Layer& L : layers) all.push_back(&L);
        if (mtp_loaded) {
            // MTP block (Slice 10): embedding, hnorm(h) and the [e | h] concat.
            trunk.f32(n);
            trunk.f32(HD);
            trunk.f32(2 * HD);
            all.push_back(&mtp);
        }
        ArenaSize fin{T, 0};
        mix_temps(fin, head);
        if (mtp_loaded) {
            ArenaSize mf{T, 0};
            mix_temps(mf, mtp_head);
            fin.total = std::max(fin.total, mf.total);
            fin.overflow = fin.overflow || mf.overflow;
        }
        uint64_t peak = fin.total;
        for (const Layer* LP : all) {
            const Layer& L = *LP;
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
                if (T >= mtl::kMoeGroupMinT) a.add_bytes(mtl::moe_group_bytes(K * T, E));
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
        weights.clear();
        source = nullptr;
        est = {};
        lbuf.release();
        ctx.release_scratch_arena();
        arena_tokens = 0;
        layers.clear();  // releases every per-layer weight + state buffer
        vbuf.release();
        spec_bytes = 0;
        clear_verify();
        mtp = Layer();
        mtp_enorm = Vec();
        mtp_hnorm = Vec();
        mtp_eh = Mat();
        mtp_head = HcW();
        hid_gpu.release();
        hid_cap = 0;
        mtp_loaded = false;
        mtp_gpu_bytes = 0;
        mtp_clear_host();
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
        clear_verify();
        if (mtp_loaded) mtp.qsa_cache.reset();
        mtp_clear_host();
        return true;
    }

    void clear_verify() {
        verify_pending = false;
        verify_old_n_past = verify_T = 0;
        verify_tokens.clear();
        verify_old_history.clear();
        verify_hidden.clear();
    }

    // MTP host bookkeeping back to an empty sequence (n_past == 0).
    void mtp_clear_host() {
        mtp_ok = true;
        mtp_err.clear();
        mtp_n = mtp_cursor = 0;
        mtp_pend_h.clear();
        mtp_pend_tok.clear();
        mtp_prev_hidden.clear();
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
    bool state_segments(std::span<const Layer> blocks, uint32_t np, std::vector<StateSeg>* segs, std::string* err,
                        bool sizing_only = false) const {
        segs->clear();
        auto whole = [&](const MetalBuffer& b) {
            segs->push_back(StateSeg{&b, b.bytes() - b.bytes() % kF, false});
            return b.valid() && b.bytes() % kF == 0;
        };
        auto rows = [&](const MetalBuffer& b, uint64_t n_bytes, bool kv) {
            segs->push_back(StateSeg{&b, n_bytes, kv});
            return b.valid() && (sizing_only || n_bytes <= b.bytes()) && (kv || n_bytes % kF == 0);
        };
        for (const Layer& L : blocks) {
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
        auto qsa_layout = [&](const mtl::QsaDims& d) {
            u64(d.n_head);
            f32(d.eps);
            u64(d.idx_n_head);
            u64(d.n_kv);
            u64(d.head_dim);
            u64(d.rope_dim);
            f32(d.rope_base);
            u64(d.idx_dim);
            u64(d.idx_rope_dim);
            u64(d.ratio);
            u64(d.top_k);
            u64(static_cast<uint64_t>(d.kv_type));
        };
        u64(mtp_loaded);
        if (mtp_loaded) qsa_layout(mtp.qsa);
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
                qsa_layout(L.qsa);
            }
        }
        return h == 0 ? 1 : h;  // 0 is reserved for "empty snapshot"
    }

    uint64_t snapshot_bytes() const {
        if (!is_loaded || ctx.in_batch() || !state_ok || verify_pending || (mtp_loaded && !mtp_ok)) return 0;
        return snapshot_size(n_past, mtp_n, mtp_pend_tok.size());
    }

    uint64_t estimate_snapshot_bytes(uint32_t np) const {
        // Eager sync leaves one pending token. Also cover a restored backlog
        // until the next sync and a full indexer tail at a block boundary.
        const uint64_t pending = std::min<uint64_t>(np, std::max<size_t>(1, mtp_pend_tok.size()));
        return snapshot_size(np, np, pending, true);
    }

    uint64_t snapshot_size(uint32_t np, uint32_t committed, uint64_t pending, bool bound = false) const {
        if (!is_loaded) return 0;
        std::vector<StateSeg> segs;
        if (!state_segments(layers, np, &segs, nullptr, true)) return 0;
        const StateTotals t = state_totals(segs);
        if (t.data_floats > UINT64_MAX / kF) return UINT64_MAX;
        const uint32_t keep = hp.ple_ngram_size > 1 ? hp.ple_ngram_size - 1 : 0;
        const uint64_t hist_b = uint64_t(std::min(np, keep)) * sizeof(int32_t);
        uint64_t sum = 0, all = 0;
        if (!checked_add_u64(t.data_floats * kF, t.kv_bytes, &sum) || !checked_add_u64(sum, hist_b, &all)) {
            return UINT64_MAX;
        }
        if (mtp_loaded) {
            if (!state_segments({&mtp, 1}, committed, &segs, nullptr, true)) return UINT64_MAX;
            const uint64_t C = uint64_t(hp.n_embd) * hp.hc_count;
            uint64_t hidden = 0;
            if (!checked_mul_u64(C, kF, &hidden) || !checked_add_u64(hidden, sizeof(int32_t), &hidden) ||
                !checked_mul_u64(pending, hidden, &hidden) || !checked_add_u64(all, hidden, &all)) return UINT64_MAX;
            for (const StateSeg& seg : segs) {
                uint64_t bytes = seg.bytes;
                if (bound && mtp.qsa.indexer() && seg.buf == &mtp.qsa_cache.idx_tail())
                    bytes = uint64_t(std::min(np, mtp.qsa.ratio - 1)) * mtp.qsa.idx_dim * kF;
                if (!checked_add_u64(all, bytes, &all)) return UINT64_MAX;
            }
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
        if (verify_pending) {
            set_err(err, "engine: cannot snapshot while a speculative verify is pending; call commit_verify()");
            return false;
        }
        if (mtp_loaded && !mtp_check(err)) return false;
        std::vector<StateSeg> segs, next;
        if (!state_segments(layers, n_past, &segs, err) ||
            (mtp_loaded && !state_segments({&mtp, 1}, mtp_n, &next, err))) return false;
        EngineSnapshot snap;
        auto capture = [&](const std::vector<StateSeg>& segments, auto& data, auto& kv) {
            const auto t = state_totals(segments);
            data.resize(t.data_floats);
            kv.resize(t.kv_bytes);
            auto* pd = reinterpret_cast<uint8_t*>(data.data());
            auto* pk = kv.data();
            for (const StateSeg& seg : segments) {
                if (!seg.bytes) continue;
                auto*& dst = seg.kv ? pk : pd;
                std::memcpy(dst, seg.buf->data(), seg.bytes);
                dst += seg.bytes;
            }
        };
        try {
            capture(segs, snap.data, snap.kv_bytes);
            snap.history = history;
            if (mtp_loaded) {
                // Draft steps may have overwritten the incomplete block.
                // Its committed slots are in the first step's rollback copy.
                if (mtp_cursor > mtp_n && mtp.qsa.indexer()) {
                    for (StateSeg& seg : next)
                        if (seg.buf == &mtp.qsa_cache.idx_tail()) seg.buf = &mtp.snap_idx;
                }
                capture(next, snap.mtp_data, snap.mtp_kv_bytes);
                snap.has_mtp = true;
                snap.mtp_n = mtp_n;
                snap.mtp_pend_tok = mtp_pend_tok;
                snap.mtp_pend_h = mtp_pend_h;
            }
        } catch (const std::bad_alloc&) {
            set_err(err, "engine: cannot allocate host bytes for a snapshot");
            return false;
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
        if (verify_pending) {
            set_err(err, "engine: cannot restore a snapshot while a speculative verify is pending");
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
        if (!state_segments(layers, snap.n_past, &segs, err)) return false;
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
        std::vector<StateSeg> next;
        if (mtp_loaded && !state_segments({&mtp, 1}, snap.mtp_n, &next, err)) return false;
        const auto m = state_totals(next);
        const size_t pending = snap.mtp_pend_tok.size();
        uint64_t hidden = 0;
        if (snap.has_mtp != mtp_loaded || snap.mtp_n > snap.n_past ||
            (mtp_loaded ? pending != snap.n_past - snap.mtp_n : pending || snap.mtp_n) ||
            !checked_mul_u64(pending, uint64_t(hp.n_embd) * hp.hc_count, &hidden) ||
            snap.mtp_pend_h.size() != hidden || snap.mtp_data.size() != m.data_floats ||
            snap.mtp_kv_bytes.size() != m.kv_bytes ||
            std::any_of(snap.mtp_pend_tok.begin(), snap.mtp_pend_tok.end(),
                        [&](int32_t id) { return id < 0 || uint32_t(id) >= n_vocab; })) {
            set_err(err, "engine: invalid snapshot MTP state");
            return false;
        }
        // Finish allocations before touching the live sequence.
        try {
            history.reserve(snap.history.size());
            mtp_pend_h.reserve(hidden);
            mtp_pend_tok.reserve(pending);
        } catch (const std::bad_alloc&) {
            set_err(err, "engine: cannot allocate snapshot history");
            return false;
        }
        auto trim = [](const Layer& L, uint64_t keep_rows, uint64_t old) {
            const uint64_t row = mtl::qsa_kv_row_bytes(L.qsa.kv_type, L.qsa.n_kv, L.qsa.head_dim);
            zero_range(L.qsa_cache.k(), keep_rows * row, old * row);
            zero_range(L.qsa_cache.v(), keep_rows * row, old * row);
            if (L.qsa.indexer()) {
                const uint64_t I = L.qsa.idx_dim, R = L.qsa.ratio;
                const uint64_t pool_row = I * (L.qsa.kv_type == mtl::KvCacheType::F32 ? kF : 2);
                zero_range(L.qsa_cache.idx_pool(), (keep_rows / R) * pool_row, (old / R) * pool_row);
                zero_range(L.qsa_cache.idx_tail(), (keep_rows % R) * I * kF, R * I * kF);
            }
        };
        auto restore = [](const std::vector<StateSeg>& segments, const auto& data, const auto& kv) {
            const auto* pd = reinterpret_cast<const uint8_t*>(data.data());
            const auto* pk = kv.data();
            for (const StateSeg& seg : segments) {
                if (!seg.bytes) continue;
                const auto*& src = seg.kv ? pk : pd;
                std::memcpy(seg.buf->data(), src, seg.bytes);
                src += seg.bytes;
            }
        };
        for (Layer& L : layers) {
            if (!state_ok) {
                L.gdn_state.reset();
                L.qsa_cache.reset();
                L.ple_state.reset();
            } else if (!L.recurrent) trim(L, snap.n_past, n_past);
        }
        restore(segs, snap.data, snap.kv_bytes);
        if (mtp_loaded) {
            if (!state_ok || !mtp_ok) mtp.qsa_cache.reset();
            else trim(mtp, snap.mtp_n, mtp_cursor);
            restore(next, snap.mtp_data, snap.mtp_kv_bytes);
            mtp_clear_host();
            mtp_n = mtp_cursor = snap.mtp_n;
            mtp_pend_tok = snap.mtp_pend_tok;
            mtp_pend_h = snap.mtp_pend_h;
        }
        n_past = snap.n_past;
        history = snap.history;
        state_ok = true;
        return true;
    }

    // One outstanding gather owns both the row IDs and the shared Metal
    // destination. Its lifetime extends past any GPU abort and worker join.
    struct Gather {
        EngramTable& table;
        MetalBuffer emb;
        std::vector<uint32_t> rows;
        EngramTable::GatherTicket ticket;
        explicit Gather(EngramTable& t) : table(t) {}
        bool wait(std::string* err) {
            if (!ticket.id) return true;
            const bool ok = table.wait_gather(ticket, err);
            ticket = {};
            return ok;
        }
        ~Gather() { wait(nullptr); }
    };

    bool stage(Gather& g, std::span<const int32_t> tokens, std::span<const int32_t> prev,
               bool async, std::string* err) {
        if (hp.ple_layers.empty()) return true;
        uint64_t bytes;
        if (!checked_mul_u64(tokens.size() * kF * ple_dims.emb_dim, hp.ple_layers.size(), &bytes)) {
            set_err(err, "engine: PLE staging size overflow");
            return false;
        }
        if (!ctx.alloc(bytes, &g.emb, err)) return false;
        g.rows.clear();
        std::vector<uint32_t> slot;
        for (size_t s = 0; s < hp.ple_layers.size(); ++s) {
            auto& rows = hp.ple_layers.size() == 1 ? g.rows : slot;
            if (!compute_ple_rows(tokens, prev, hp, engram.n_rows(), &rows, err, s)) return false;
            if (&rows == &slot) g.rows.insert(g.rows.end(), slot.begin(), slot.end());
        }
        float* dst = static_cast<float*>(g.emb.data());
        // Long prefills often repeat n-grams. Collapse duplicate preads in
        // this staging buffer without retaining a row between batches.
        const bool coalesce = tokens.size() >= 256;
        if (async || coalesce) return engram.submit_gather(g.rows, dst, &g.ticket, err, coalesce);
        return engram.gather_rows(g.rows, dst, err);
    }

    void prefetch(Gather& next, std::span<const int32_t> current, std::span<const int32_t> future) {
        const size_t keep = hp.ple_ngram_size > 1 ? hp.ple_ngram_size - 1 : 0;
        std::vector<int32_t> prev;
        if (current.size() < keep) {
            const size_t n = std::min(history.size(), keep - current.size());
            prev.assign(history.end() - n, history.end());
        }
        const auto tail = current.last(std::min(keep, current.size()));
        prev.insert(prev.end(), tail.begin(), tail.end());
        // Lookahead is optional. If the second buffer cannot fit, retry
        // staging after this batch releases its scratch. Submitted I/O errors
        // are always reported by wait(), never retried or silently discarded.
        if (stage(next, future, prev, true, nullptr)) ++prefetch_overlaps;
        else next.emb.release();
    }

    // take_snap captures each intermediate verify step. A prefetched batch
    // can already be reading while the preceding command buffer executes.
    bool forward_chunk(const int32_t* toks, uint32_t T, ForwardMode mode, float* logits_out, std::string* err,
                       bool take_snap = false, std::vector<float>* hidden_out = nullptr,
                       const MetalBuffer* batch_output = nullptr, Gather* current = nullptr,
                       Gather* next = nullptr, std::span<const int32_t> lookahead = {}) {
        const uint32_t n = hp.n_embd, hc = hp.hc_count;
        const uint64_t C = static_cast<uint64_t>(n) * hc;
        Gather local(engram);
        Gather& gather = current ? *current : local;
        const bool overlap = opt.overlap_engram_prefetch && T <= 17 && !hp.ple_layers.empty() &&
                             layers[0].ple_slot < 0 && !gather.ticket.id;
        // Catch an already truncated shard before a multi-token prefill can
        // advance layer 0. A read failure after commit still poisons state.
        if (overlap && T > 1 && !engram.check_extent(err)) return false;
        const bool all_logits = mode == ForwardMode::AllLogits;
        const uint32_t n_out = all_logits ? T : 1;
        // Last-token logits land in the persistent lbuf; all-token logits need
        // a buffer of their own.
        MetalBuffer lbuf_all;
        const MetalBuffer* lout = &lbuf;
        if (batch_output) {
            lout = batch_output;
        } else if (all_logits && take_snap && vbuf.valid() &&
                   static_cast<uint64_t>(n_out) * n_vocab * kF <= vbuf.bytes()) {
            lout = &vbuf;  // persistent verify logits (Slice 10)
        } else if (all_logits) {
            if (!ctx.alloc(static_cast<uint64_t>(n_out) * n_vocab * kF, &lbuf_all, err)) return false;
            lout = &lbuf_all;
        }
        if (hidden_out && (!hid_gpu.valid() || T > hid_cap)) {
            set_err(err, "engine: MTP hidden-state capture buffer is missing or too small");
            return false;
        }
        const bool snap_here = take_snap && T >= 2;
        bool committed = false;  // a command buffer of this batch already reached the GPU
        // Small multi-token batches (2 <= T <= 17, e.g. speculative verify bursts)
        // avoid 32x32 MMA under-occupancy on wide-K HC projections (8192 -> 260).
        const SmallMmGuard small_mm_guard(ctx, T >= 2 && T <= 17);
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
            if (!gather.ticket.id && !stage(gather, {toks, T}, history, overlap, err)) return false;
            if (!overlap && !gather.wait(err)) return false;
            if (!mtl::get_rows(ctx, tok_embd.type, tok_embd.buf, n, n_vocab, *ids, T, hc, res, err)) return false;
            for (uint32_t il = 0; il < layers.size(); ++il) {
                Layer& L = layers[il];
                if (overlap && il == 1) {
                    // Layer 0 runs on the GPU while the worker finishes its preads.
                    // Mark first: once the layer-0 command buffer may have
                    // reached the GPU (even if opening the next one fails),
                    // any error must invalidate the sequence state.
                    committed = true;
                    if (!ctx.commit_and_continue_batch(err)) return false;
                    if (!gather.wait(err)) return false;
                    ++prefetch_overlaps;
                }
                const MetalBinding ple_snap =
                    snap_here && L.snap_ple.valid() ? MetalBinding(L.snap_ple) : MetalBinding();
                if (L.ple_slot >= 0 &&
                    !mtl::ple_metal_forward(ctx, ple_dims, L.ple_w(), res,
                                            MetalBinding(gather.emb, uint64_t(L.ple_slot) * T * ple_dims.emb_dim * kF), T,
                                            &L.ple_state, res, err, ple_snap)) {
                    return false;
                }
                if (!mtl::hc_mix(ctx, hc_dims, L.hc_attn.view(), res, T, mixed, inj, err)) return false;
                mtl::GdnSnap gsnap;
                if (snap_here && L.recurrent) {
                    gsnap.ssm = MetalBinding(L.snap_ssm);
                    gsnap.conv = MetalBinding(L.snap_conv);
                }
                const MetalBinding idx_snap =
                    snap_here && L.snap_idx.valid() ? MetalBinding(L.snap_idx) : MetalBinding();
                const bool mix_ok =
                    L.recurrent ? mtl::gdn_forward(ctx, L.gdn, L.gdn_w(), mixed, T, &L.gdn_state, blk_out, err,
                                                   snap_here ? &gsnap : nullptr)
                                : mtl::qsa_forward(ctx, L.qsa, L.qsa_w(), mixed, T, n_past, &L.qsa_cache, blk_out,
                                                   err, MetalBinding(), idx_snap);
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
            // MTP (Slice 10): keep the post-last-base-layer streams.
            if (hidden_out && !mtl::slice_cols(ctx, res, static_cast<uint32_t>(C), 0, static_cast<uint32_t>(C), T,
                                               MetalBinding(hid_gpu), static_cast<uint32_t>(C), 0, err)) {
                return false;
            }
            if (mode == ForwardMode::AdvanceState) return true;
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
            if (committed) {
                state_ok = false;
                if (err) *err = keep + " (layer 0 already committed; call reset_state())";
            }
            return false;
        }
        if (next && !lookahead.empty()) prefetch(*next, {toks, T}, lookahead);
        if (!ctx.end_batch_and_wait(err)) {
            state_ok = false;  // the GPU may have partially advanced recurrent state
            return false;
        }
        if (mode != ForwardMode::AdvanceState) {
            ++head_projections;
            std::memcpy(logits_out, lout->data(), static_cast<size_t>(n_out) * n_vocab * kF);
        }
        if (hidden_out) {
            const float* hp_ = static_cast<const float*>(hid_gpu.data());
            hidden_out->assign(hp_, hp_ + static_cast<size_t>(T) * C);
        }
        n_past += T;
        const size_t keep = hp.ple_ngram_size > 1 ? hp.ple_ngram_size - 1 : 0;
        history.insert(history.end(), toks, toks + T);
        if (history.size() > keep) history.erase(history.begin(), history.end() - static_cast<std::ptrdiff_t>(keep));
        return true;
    }

    bool forward(std::span<const int32_t> tokens, std::vector<float>* logits, std::string* err,
                 ForwardMode mode, const std::function<bool()>& cancel_check, const ScoreBatchFn* score = nullptr) {
        const bool all_logits = mode == ForwardMode::AllLogits;
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (!state_ok) {
            set_err(err, "engine: sequence state is invalid after a partial or GPU failure; call reset_state()");
            return false;
        }
        if (verify_pending) {
            set_err(err, "engine: a speculative verify is pending; call commit_verify() or reset_state()");
            return false;
        }
        if (score && !*score) {
            set_err(err, "engine: forward_scored requires a callback");
            return false;
        }
        if (tokens.empty() || (!logits && !score && mode != ForwardMode::AdvanceState)) {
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
        const uint32_t ub = mtp_loaded ? std::min(opt.max_ubatch, hid_cap) : opt.max_ubatch;
        MetalBuffer lbuf_batch;
        std::vector<float> host;
        if (score) {
            const size_t count = std::min<size_t>(T, ub) * n_vocab;
            if (!ctx.alloc(count * kF, &lbuf_batch, err) ||
                !ctx.check_host_ram_floor(count * kF, "forward_scored", err)) return false;
            try {
                host.resize(count);
            } catch (const std::bad_alloc&) {
                set_err(err, "forward_scored: cannot allocate host logits buffer");
                return false;
            }
        }
        Gather a(engram), b(engram);
        Gather *current = &a, *next = &b;
        if (logits) logits->assign(all_logits ? T * n_vocab : n_vocab, 0.0f);
        for (size_t t0 = 0; t0 < T;) {
            if (cancel_check && cancel_check()) {
                if (t0 > 0) state_ok = false;
                if (logits) logits->clear();
                set_err(err, "prefill cancelled");
                return false;
            }
            const uint32_t c = static_cast<uint32_t>(std::min<size_t>(ub, T - t0));
            const ForwardMode chunk_mode = !all_logits && t0 + c < T ? ForwardMode::AdvanceState : mode;
            float* dst = logits ? logits->data() + (all_logits ? t0 * n_vocab : 0) : nullptr;
            if (score) dst = host.data();
            std::vector<float> hid;
            const size_t ahead = opt.overlap_engram_prefetch && !hp.ple_layers.empty()
                                     ? std::min<size_t>(ub, T - t0 - c) : 0;
            if (!forward_chunk(tokens.data() + t0, c, chunk_mode, dst, err, false, mtp_loaded ? &hid : nullptr,
                               score ? &lbuf_batch : nullptr, current, next, tokens.subspan(t0 + c, ahead))) {
                if (logits) logits->clear();
                if (t0 > 0) {
                    state_ok = false;
                    if (err) {
                        *err += " (partial prefill committed after " + std::to_string(t0) +
                                " tokens; call reset_state())";
                    }
                }
                return false;
            }
            current->emb.release();
            std::swap(current, next);
            if (mtp_loaded) mtp_append(tokens.data() + t0, c, hid);
            if (score && !(*score)(host.data(), c, err)) {
                state_ok = false;
                return false;
            }
            t0 += c;
        }
        return true;
    }


    // =======================================================================
    // Slice 10: speculative decoding (specs/SLICE-10-SPECULATIVE.md §3.2)
    // =======================================================================

    // VerifyStepCache: spec_max_draft per-step slots of every GDN ssm / conv
    // and PLE conv state, a (ratio - 1 + spec_max_draft + 1)-row idx_chunk
    // per indexer layer, plus the persistent verify logits buffer.
    bool alloc_spec_cache(std::string* err) {
        const uint64_t K = opt.spec_max_draft;
        auto alloc_n = [&](uint64_t per_step, uint64_t steps, MetalBuffer* b) {
            if (per_step == 0 || steps == 0) return true;
            uint64_t bytes = 0;
            if (!checked_mul_u64(per_step, steps, &bytes)) {
                set_err(err, "load: VerifyStepCache size overflow");
                return false;
            }
            return ctx.alloc(bytes, b, err);
        };
        for (Layer& L : layers) {
            if (L.recurrent) {
                const uint64_t C = L.gdn.conv_dim(), hist = L.gdn.conv_kernel - 1;
                if (!alloc_n(L.gdn_state.ssm().bytes(), K, &L.snap_ssm) || !alloc_n(hist * C * kF, K, &L.snap_conv)) {
                    return false;
                }
            } else if (L.qsa.indexer()) {
                const uint64_t rows = static_cast<uint64_t>(L.qsa.ratio) - 1 + K + 1;
                if (!alloc_n(static_cast<uint64_t>(L.qsa.idx_dim) * kF, rows, &L.snap_idx)) return false;
            }
            if (L.ple_slot >= 0) {
                const uint64_t hist = L.ple_state.hist_len(), C = L.ple_state.channels();
                if (!alloc_n(hist * C * kF, K, &L.snap_ple)) return false;
            }
        }
        if (!alloc_n(static_cast<uint64_t>(n_vocab) * kF, K + 1, &vbuf)) return false;
        return true;
    }

    // Resolve the MTP block layout separately from the base layout counters.
    bool load_mtp(std::string* err) {
        if (hp.nextn_predict_layers < 1) {
            set_err(err,
                    "load: enable_mtp (--spec-mtp) requires an MTP GGUF (qwen4exp.nextn_predict_layers >= 1 with "
                    "blk.<base>.nextn.* tensors); this model has no MTP layer");
            return false;
        }
        const uint32_t il = hp.base_layers();
        if (hp.is_recurrent(il)) {
            set_err(err, "load: MTP layer blk." + std::to_string(il) + " must be a full-attention (QSA) layer");
            return false;
        }
        const EngineLayout saved = layout;
        const uint64_t n = hp.n_embd, HD = n * hp.hc_count;
        Layer& L = mtp;
        L.recurrent = false;
        L.ple_slot = -1;
        const bool ok = load_hc(blk(il, "hc_attn"), true, &L.hc_attn, err) &&
                        load_hc(blk(il, "hc_ffn"), true, &L.hc_ffn, err) && load_qsa(il, L, err) &&
                        load_ffn(il, L, err) && load_vec(blk(il, "nextn.enorm.weight"), {n}, &mtp_enorm, err) &&
                        load_vec(blk(il, "nextn.hnorm.weight"), {HD, n}, &mtp_hnorm, err) &&
                        load_mat(blk(il, "nextn.eh_proj.weight"), 2 * n, n, &mtp_eh, err) &&
                        load_hc(blk(il, "nextn.hc_head"), false, &mtp_head, err);
        if (!ok) {
            set_err(err, "load: MTP block (enable_mtp / --spec-mtp): " + (err ? *err : std::string()));
            return false;
        }
        const uint64_t w = layout.weight_bytes - saved.weight_bytes;
        layout = saved;
        layout.mtp = true;
        layout.mtp_weight_bytes = w;
        hid_cap = std::max(std::min(opt.max_ubatch, kMtpMaxCapture), opt.spec_max_draft + 1);
        mtp_loaded = true;
        mtp_clear_host();
        return true;
    }

    bool forward_verify(std::span<const int32_t> tokens, std::vector<float>* all_logits, std::string* err) {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (!state_ok) {
            set_err(err, "engine: sequence state is invalid after a partial or GPU failure; call reset_state()");
            return false;
        }
        if (verify_pending) {
            set_err(err, "engine: a speculative verify is already pending; call commit_verify() or reset_state()");
            return false;
        }
        if (opt.spec_max_draft == 0) {
            set_err(err, "engine: speculative decoding is disabled (EngineOptions::spec_max_draft == 0)");
            return false;
        }
        if (!all_logits) {
            set_err(err, "engine: forward_verify needs an output logits vector");
            return false;
        }
        const size_t T = tokens.size();
        if (T < 2 || T > static_cast<size_t>(opt.spec_max_draft) + 1) {
            set_err(err, "engine: forward_verify needs 2 .. spec_max_draft + 1 (" +
                             std::to_string(opt.spec_max_draft + 1) + ") tokens, got " + std::to_string(T));
            return false;
        }
        if (static_cast<uint64_t>(n_past) + T > opt.max_ctx) {
            set_err(err, "engine: context overflow (" + std::to_string(n_past) + " + " + std::to_string(T) +
                             " > max_ctx " + std::to_string(opt.max_ctx) + ")");
            return false;
        }
        for (size_t i = 0; i < T; ++i) {
            if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) >= n_vocab) {
                set_err(err, "engine: token id " + std::to_string(tokens[i]) + " at index " + std::to_string(i) +
                                 " is outside the vocabulary (" + std::to_string(n_vocab) + ")");
                return false;
            }
        }
        std::vector<int32_t> old_hist = history;
        const uint32_t old = n_past;
        all_logits->assign(T * n_vocab, 0.0f);
        std::vector<float> hid;
        if (!forward_chunk(tokens.data(), static_cast<uint32_t>(T), ForwardMode::AllLogits, all_logits->data(), err, true,
                           mtp_loaded ? &hid : nullptr)) {
            all_logits->clear();
            return false;
        }
        verify_pending = true;
        verify_old_n_past = old;
        verify_T = static_cast<uint32_t>(T);
        verify_tokens.assign(tokens.begin(), tokens.end());
        verify_old_history = std::move(old_hist);
        verify_hidden = std::move(hid);
        return true;
    }

    // Byte range [from, to) of b (clamped no-op when empty or out of range).
    static void zero_range(const MetalBuffer& b, uint64_t from, uint64_t to) {
        if (b.valid() && to > from && to <= b.bytes()) {
            std::memset(static_cast<uint8_t*>(b.data()) + from, 0, static_cast<size_t>(to - from));
        }
    }

    struct SmallMmGuard {
        MetalContext& c;
        bool prev;
        SmallMmGuard(MetalContext& ctx_, bool on) : c(ctx_), prev(ctx_.prefer_small_mm()) {
            c.set_prefer_small_mm(on);
        }
        ~SmallMmGuard() { c.set_prefer_small_mm(prev); }
    };

    bool commit_verify(uint32_t a, std::string* err) {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (!verify_pending) {
            set_err(err, "engine: commit_verify without a pending forward_verify");
            return false;
        }
        if (a >= verify_T) {
            set_err(err, "engine: accept_draft " + std::to_string(a) + " is outside [0, " + std::to_string(verify_T - 1) +
                             "] (the verify stays pending)");
            return false;
        }
        const uint32_t T = verify_T, old = verify_old_n_past, nn = old + a + 1, end = old + T;
        if (a + 1 < T) {
            // Zero replay: every recurrent state from snapshot step a, every
            // QSA cache truncated to nn tokens.
            for (Layer& L : layers) {
                if (L.recurrent) {
                    const uint64_t sb = L.gdn_state.ssm().bytes();
                    std::memcpy(L.gdn_state.ssm().data(), static_cast<const uint8_t*>(L.snap_ssm.data()) + a * sb,
                                static_cast<size_t>(sb));
                    const uint64_t cb = static_cast<uint64_t>(L.gdn.conv_kernel - 1) * L.gdn.conv_dim() * kF;
                    if (cb) {
                        std::memcpy(L.gdn_state.conv().data(),
                                    static_cast<const uint8_t*>(L.snap_conv.data()) + a * cb, static_cast<size_t>(cb));
                    }
                } else {
                    const bool compact = L.qsa.kv_type != mtl::KvCacheType::F32;
                    const uint64_t row = mtl::qsa_kv_row_bytes(L.qsa.kv_type, L.qsa.n_kv, L.qsa.head_dim);
                    zero_range(L.qsa_cache.k(), nn * row, end * row);
                    zero_range(L.qsa_cache.v(), nn * row, end * row);
                    if (L.qsa.indexer()) {
                        const uint64_t I = L.qsa.idx_dim, R = L.qsa.ratio, pe = compact ? 2 : kF;
                        zero_range(L.qsa_cache.idx_pool(), (nn / R) * I * pe, (end / R) * I * pe);
                        // idx_chunk row r is position (old / R) * R + r.
                        const uint64_t keep = nn % R, first = (nn / R) * R - (old / R) * R;
                        if (keep) {
                            std::memcpy(L.qsa_cache.idx_tail().data(),
                                        static_cast<const float*>(L.snap_idx.data()) + first * I,
                                        static_cast<size_t>(keep * I * kF));
                        }
                        zero_range(L.qsa_cache.idx_tail(), keep * I * kF, R * I * kF);
                    }
                }
                if (L.ple_slot >= 0) {
                    const uint64_t pb = static_cast<uint64_t>(L.ple_state.hist_len()) * L.ple_state.channels() * kF;
                    if (pb) {
                        std::memcpy(L.ple_state.buffer().data(), static_cast<const uint8_t*>(L.snap_ple.data()) + a * pb,
                                    static_cast<size_t>(pb));
                    }
                }
            }
            n_past = nn;
            history = verify_old_history;
            const size_t keep_h = hp.ple_ngram_size > 1 ? hp.ple_ngram_size - 1 : 0;
            history.insert(history.end(), verify_tokens.begin(), verify_tokens.begin() + a + 1);
            if (history.size() > keep_h) {
                history.erase(history.begin(), history.end() - static_cast<std::ptrdiff_t>(keep_h));
            }
        }
        if (mtp_loaded) {
            const size_t C = static_cast<size_t>(hp.n_embd) * hp.hc_count;
            std::vector<float> hid(verify_hidden.begin(),
                                   verify_hidden.begin() + static_cast<std::ptrdiff_t>((a + 1) * C));
            mtp_append(verify_tokens.data(), a + 1, hid);
        }
        clear_verify();
        return true;
    }

    // ---- MTP ---------------------------------------------------------------
    bool mtp_fail(std::string* err) {
        mtp_ok = false;
        mtp_err = err && !err->empty() ? *err : std::string("MTP failure");
        mtp_pend_h.clear();
        mtp_pend_tok.clear();
        mtp_prev_hidden.clear();
        return false;
    }

    // Base hidden states of `T` newly committed tokens: queue them and sync
    // eagerly (an MTP failure only disables MTP).
    void mtp_append(const int32_t* toks, uint32_t T, const std::vector<float>& hid) {
        if (!mtp_ok) return;
        mtp_pend_tok.insert(mtp_pend_tok.end(), toks, toks + T);
        mtp_pend_h.insert(mtp_pend_h.end(), hid.begin(), hid.end());
        std::string e;
        mtp_sync(&e);
    }

    // Tentative draft rows [mtp_n, mtp_cursor) back to the committed state:
    // K / V rows and pooled blocks zeroed, the tail ring rebuilt from the
    // idx_chunk the first draft step captured.
    void mtp_rollback() {
        if (mtp_cursor <= mtp_n) {
            mtp_cursor = mtp_n;
            return;
        }
        const Layer& L = mtp;
        const bool compact = L.qsa.kv_type != mtl::KvCacheType::F32;
        const uint64_t row = mtl::qsa_kv_row_bytes(L.qsa.kv_type, L.qsa.n_kv, L.qsa.head_dim);
        zero_range(L.qsa_cache.k(), static_cast<uint64_t>(mtp_n) * row, static_cast<uint64_t>(mtp_cursor) * row);
        zero_range(L.qsa_cache.v(), static_cast<uint64_t>(mtp_n) * row, static_cast<uint64_t>(mtp_cursor) * row);
        if (L.qsa.indexer()) {
            const uint64_t I = L.qsa.idx_dim, R = L.qsa.ratio, pe = compact ? 2 : kF;
            zero_range(L.qsa_cache.idx_pool(), (mtp_n / R) * I * pe, (mtp_cursor / R) * I * pe);
            const uint64_t keep = mtp_n % R;
            if (keep) {
                std::memcpy(L.qsa_cache.idx_tail().data(), L.snap_idx.data(), static_cast<size_t>(keep * I * kF));
            }
            zero_range(L.qsa_cache.idx_tail(), keep * I * kF, R * I * kF);
        }
        mtp_cursor = mtp_n;
    }

    // Rows j in [mtp_n, n_past - 1) from the pairs (h_j, t_{j+1}).
    bool mtp_sync(std::string* err) {
        if (!mtp_loaded) {
            set_err(err, "engine: no MTP block loaded (enable_mtp / --spec-mtp)");
            return false;
        }
        if (!mtp_ok) {
            set_err(err, "engine: MTP disabled after an earlier failure (" + mtp_err + "); call reset_state()");
            return false;
        }
        mtp_rollback();
        const size_t C = static_cast<size_t>(hp.n_embd) * hp.hc_count;
        const size_t pairs = mtp_pend_tok.empty() ? 0 : mtp_pend_tok.size() - 1;
        size_t done = 0;
        while (done < pairs) {
            const uint32_t c = static_cast<uint32_t>(std::min<size_t>(pairs - done, hid_cap));
            std::vector<float> discarded;
            if (!mtp_run(mtp_pend_h.data() + done * C, mtp_pend_tok.data() + done + 1, c, mtp_n, nullptr,
                         opt.mtp_sync_full_block ? &discarded : nullptr, false, err)) {
                return mtp_fail(err);
            }
            mtp_n += c;
            mtp_cursor = mtp_n;
            done += c;
        }
        if (done) {
            mtp_pend_tok.erase(mtp_pend_tok.begin(), mtp_pend_tok.begin() + static_cast<std::ptrdiff_t>(done));
            mtp_pend_h.erase(mtp_pend_h.begin(), mtp_pend_h.begin() + static_cast<std::ptrdiff_t>(done * C));
        }
        return true;
    }

    // FFN of the MTP block (MoE or dense SwiGLU), x [n_embd, T] -> out.
    bool mtp_ffn(const Layer& L, MetalBinding x, uint32_t T, MetalBinding out, std::string* err) {
        const uint32_t n = hp.n_embd;
        if (L.moe) return mtl::moe_ffn_forward(ctx, L.moe_d, L.moe_w(), x, T, out, err);
        MetalBinding g, u;
        const uint64_t fb = static_cast<uint64_t>(L.n_ff_dense) * T * kF;
        if (fb / kF > std::numeric_limits<uint32_t>::max() || !ctx.alloc_arena_scratch(fb, &g, err) ||
            !ctx.alloc_arena_scratch(fb, &u, err)) {
            return false;
        }
        const uint32_t nf = static_cast<uint32_t>(fb / kF);
        return mtl::mul_mat(ctx, L.ffn_gate.type, L.ffn_gate.buf, n, L.n_ff_dense, x, T, g, err) &&
               mtl::mul_mat(ctx, L.ffn_up.type, L.ffn_up.buf, n, L.n_ff_dense, x, T, u, err) &&
               mtl::swiglu_mul(ctx, g, u, nf, g, err) &&
               mtl::mul_mat(ctx, L.ffn_down.type, L.ffn_down.buf, L.n_ff_dense, n, g, T, out, err);
    }

    // The MTP block over T pairs at MTP rows pos0 .. pos0 + T - 1:
    // hid [T, hc * n_embd] base (or chained) hidden states, toks [T] the
    // token following each. Optional outputs for the last pair: logits
    // (n_vocab) and its post-block 4-stream state. snap_tail captures the
    // MTP idx_chunk (first draft step only). One command buffer.
    bool mtp_run(const float* hid, const int32_t* toks, uint32_t T, uint32_t pos0, std::vector<float>* logits_out,
                 std::vector<float>* prev_out, bool snap_tail, std::string* err) {
        const uint32_t n = hp.n_embd, hc = hp.hc_count;
        const uint64_t C = static_cast<uint64_t>(n) * hc;
        if (T == 0 || static_cast<uint64_t>(pos0) + T > opt.max_ctx) {
            set_err(err, "engine: MTP context overflow (" + std::to_string(pos0) + " + " + std::to_string(T) +
                             " > max_ctx " + std::to_string(opt.max_ctx) + ")");
            return false;
        }
        const SmallMmGuard small_mm_guard(ctx, T >= 2 && T <= 17);
        if (!ctx.begin_batch(err)) return false;
        const bool ok = [&]() -> bool {
            const MetalBuffer *ids = nullptr, *hb = nullptr;
            if (!ctx.alloc_scratch(static_cast<uint64_t>(T) * 4, &ids, err, false) ||
                !ctx.alloc_scratch(static_cast<uint64_t>(T) * C * kF, &hb, err, false)) {
                return false;
            }
            std::memcpy(ids->data(), toks, static_cast<size_t>(T) * 4);
            std::memcpy(hb->data(), hid, static_cast<size_t>(T * C) * kF);
            if (T > arena_tokens) {
                const uint64_t need = arena_bytes(T);
                if (need == 0) {
                    set_err(err, "engine: MTP scratch arena size overflow");
                    return false;
                }
                if (need > ctx.scratch_arena_bytes() && !ctx.use_batch_arena(need, err)) return false;
            }
            MetalBinding res, mixed, inj, blk_out, e, hn, cat;
            if (!ctx.alloc_arena_scratch(C * T * kF, &res, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(n) * T * kF, &mixed, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(hc) * T * kF, &inj, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(n) * T * kF, &blk_out, err) ||
                !ctx.alloc_arena_scratch(static_cast<uint64_t>(n) * T * kF, &e, err) ||
                !ctx.alloc_arena_scratch(C * T * kF, &hn, err) || !ctx.alloc_arena_scratch(2 * C * T * kF, &cat, err)) {
                return false;
            }
            // e = enorm(token_embd[t_{j+1}]); hn = hnorm(h_j) per stream;
            // res = eh_proj @ [e | hn_s] for every stream s.
            if (!(mtl::get_rows(ctx, tok_embd.type, tok_embd.buf, n, n_vocab, *ids, T, 1, e, err) &&
                  mtl::rms_norm(ctx, e, mtp_enorm.bind(), mtp_enorm.len, n, T, hp.rms_eps, e, err) &&
                  mtl::hc_grouped_rms_norm(ctx, MetalBinding(*hb), mtp_hnorm.bind(), mtp_hnorm.len, n, hc, T,
                                           hp.rms_eps, hn, err) &&
                  mtl::mtp_eh_concat(ctx, e, hn, n, hc, T, cat, err) &&
                  mtl::mul_mat(ctx, mtp_eh.type, mtp_eh.buf, 2 * n, n, cat, T * hc, res, err))) {
                return false;
            }
            const uint64_t mark = ctx.arena_mark();
            Layer& L = mtp;
            const MetalBinding idx_snap = snap_tail && L.snap_idx.valid() ? MetalBinding(L.snap_idx) : MetalBinding();
            if (!(mtl::hc_mix(ctx, hc_dims, L.hc_attn.view(), res, T, mixed, inj, err) &&
                  mtl::qsa_forward(ctx, L.qsa, L.qsa_w(), mixed, T, pos0, &L.qsa_cache, blk_out, err, MetalBinding(),
                                   idx_snap))) return false;
            // Cache sync consumes only the K/V and indexer writes.
            if (!logits_out && !prev_out) return true;
            if (!(mtl::hc_post_combine(ctx, res, blk_out, inj, n, hc, T, res, err) &&
                  mtl::hc_mix(ctx, hc_dims, L.hc_ffn.view(), res, T, mixed, inj, err) &&
                  mtp_ffn(L, mixed, T, blk_out, err) &&
                  mtl::hc_post_combine(ctx, res, blk_out, inj, n, hc, T, res, err))) {
                return false;
            }
            ctx.arena_rewind(mark);
            const MetalBinding last = res.at(static_cast<uint64_t>(T - 1) * C * kF);
            if (prev_out && !mtl::slice_cols(ctx, last, static_cast<uint32_t>(C), 0, static_cast<uint32_t>(C), 1,
                                             MetalBinding(hid_gpu), static_cast<uint32_t>(C), 0, err)) {
                return false;
            }
            if (logits_out) {
                const Mat& out_w = tied ? tok_embd : output;
                if (!(mtl::hc_mix(ctx, hc_dims, mtp_head.view(), last, 1, mixed, MetalBinding(), err) &&
                      mtl::mul_mat(ctx, out_w.type, out_w.buf, n, n_vocab, mixed, 1, lbuf, err))) {
                    return false;
                }
            }
            return true;
        }();
        if (!ok) {
            if (ctx.in_batch()) ctx.abort_batch();
            return false;
        }
        if (!ctx.end_batch_and_wait(err)) return false;
        if (logits_out) {
            const float* l = static_cast<const float*>(lbuf.data());
            logits_out->assign(l, l + n_vocab);
        }
        if (prev_out) {
            const float* h = static_cast<const float*>(hid_gpu.data());
            prev_out->assign(h, h + C);
        }
        return true;
    }

    bool mtp_check(std::string* err) const {
        if (!is_loaded) {
            set_err(err, "engine: not loaded");
            return false;
        }
        if (!mtp_loaded) {
            set_err(err, "engine: no MTP block loaded (enable_mtp / --spec-mtp)");
            return false;
        }
        if (!state_ok) {
            set_err(err, "engine: sequence state is invalid after a partial or GPU failure; call reset_state()");
            return false;
        }
        if (verify_pending) {
            set_err(err, "engine: a speculative verify is pending; call commit_verify() or reset_state()");
            return false;
        }
        if (!mtp_ok) {
            set_err(err, "engine: MTP disabled after an earlier failure (" + mtp_err + "); call reset_state()");
            return false;
        }
        return true;
    }

    bool mtp_draft_ready() const {
        return is_loaded && mtp_loaded && mtp_ok && state_ok && !verify_pending && n_past > 0 &&
               !mtp_pend_tok.empty() && mtp_n + mtp_pend_tok.size() == n_past;
    }

    bool mtp_draft_step(int32_t next_tok, uint32_t mtp_pos, bool use_base, std::vector<float>* logits,
                        std::string* err) {
        if (!mtp_check(err)) return false;
        if (!logits) {
            set_err(err, "engine: mtp_draft_step needs an output logits vector");
            return false;
        }
        if (next_tok < 0 || static_cast<uint32_t>(next_tok) >= n_vocab) {
            set_err(err, "engine: MTP token id " + std::to_string(next_tok) + " is outside the vocabulary (" +
                             std::to_string(n_vocab) + ")");
            return false;
        }
        const size_t C = static_cast<size_t>(hp.n_embd) * hp.hc_count;
        std::vector<float> h;
        if (use_base) {
            if (!mtp_sync(err)) return false;
            if (n_past == 0 || mtp_pend_tok.size() != 1 || mtp_n + 1 != n_past) {
                set_err(err, "engine: MTP has no base hidden state for position n_past - 1 (forward a token first)");
                return false;
            }
            if (mtp_pos != mtp_n) {
                set_err(err, "engine: mtp_draft_step from the base hidden state needs mtp_pos == n_past - 1 (" +
                                 std::to_string(mtp_n) + "), got " + std::to_string(mtp_pos));
                return false;
            }
            h = mtp_pend_h;
        } else {
            if (mtp_cursor <= mtp_n || mtp_prev_hidden.size() != C) {
                set_err(err, "engine: chained mtp_draft_step (use_base_hidden == false) without a preceding draft step");
                return false;
            }
            if (mtp_pos != mtp_cursor) {
                set_err(err, "engine: chained mtp_draft_step needs mtp_pos == previous mtp_pos + 1 (" +
                                 std::to_string(mtp_cursor) + "), got " + std::to_string(mtp_pos));
                return false;
            }
            h = mtp_prev_hidden;
        }
        if (static_cast<uint64_t>(mtp_pos) + 1 > opt.max_ctx) {
            set_err(err, "engine: MTP context overflow (mtp_pos " + std::to_string(mtp_pos) + " >= max_ctx " +
                             std::to_string(opt.max_ctx) + ")");
            return false;
        }
        if (!mtp_run(h.data(), &next_tok, 1, mtp_pos, logits, &mtp_prev_hidden, use_base, err)) {
            logits->clear();
            return mtp_fail(err);
        }
        mtp_cursor = mtp_pos + 1;
        return true;
    }

    bool mtp_sync_prefix(uint32_t committed_n_past, std::string* err) {
        if (!mtp_check(err)) return false;
        if (committed_n_past != n_past) {
            set_err(err, "engine: mtp_sync_prefix(" + std::to_string(committed_n_past) + ") must name the committed n_past " +
                             std::to_string(n_past));
            return false;
        }
        return mtp_sync(err);
    }

    bool mtp_base_hidden(std::vector<float>* out) const {
        const size_t C = static_cast<size_t>(hp.n_embd) * hp.hc_count;
        if (!out || !mtp_loaded || mtp_pend_tok.empty() || mtp_pend_h.size() < C) return false;
        out->assign(mtp_pend_h.end() - static_cast<std::ptrdiff_t>(C), mtp_pend_h.end());
        return true;
    }
};

bool estimate_working_set(const GGUFModel& model, const EngineOptions& opt, WorkingSetEstimate* out, std::string* err) {
    if (!out) {
        set_err(err, "estimate_working_set: null output");
        return false;
    }
    Qwen4Engine::Impl plan;
    if (!plan.plan(model, opt, err)) return false;
    *out = plan.est;
    return true;
}

const WorkingSetEstimate& Qwen4Engine::working_set() const { return impl_->est; }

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
uint64_t Qwen4Engine::estimate_snapshot_bytes(uint32_t np) const { return impl_->estimate_snapshot_bytes(np); }
bool Qwen4Engine::save_snapshot(EngineSnapshot* out, std::string* err) const { return impl_->save_snapshot(out, err); }
bool Qwen4Engine::restore_snapshot(const EngineSnapshot& snap, std::string* err) {
    return impl_->restore_snapshot(snap, err);
}
uint64_t Qwen4Engine::state_fingerprint() const { return impl_->fingerprint(); }
bool Qwen4Engine::forward(std::span<const int32_t> tokens, std::vector<float>* logits, std::string* err,
                          bool all_logits, const std::function<bool()>& cancel_check) {
    return impl_->forward(tokens, logits, err, all_logits ? ForwardMode::AllLogits : ForwardMode::LastLogits,
                          cancel_check);
}
bool Qwen4Engine::forward_scored(std::span<const int32_t> tokens, const ScoreBatchFn& on_batch, std::string* err,
                                 const std::function<bool()>& cancel_check) {
    return impl_->forward(tokens, nullptr, err, ForwardMode::AllLogits, cancel_check, &on_batch);
}
bool Qwen4Engine::forward_state(std::span<const int32_t> tokens, std::string* err,
                                const std::function<bool()>& cancel_check) {
    return impl_->forward(tokens, nullptr, err, ForwardMode::AdvanceState, cancel_check);
}
uint64_t Qwen4Engine::head_projections() const { return impl_->head_projections; }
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
bool Qwen4Engine::forward_verify(std::span<const int32_t> tokens, std::vector<float>* all_logits, std::string* err) {
    return impl_->forward_verify(tokens, all_logits, err);
}
bool Qwen4Engine::commit_verify(uint32_t accept_draft, std::string* err) {
    return impl_->commit_verify(accept_draft, err);
}
bool Qwen4Engine::verify_pending() const { return impl_->verify_pending; }
uint64_t Qwen4Engine::spec_cache_bytes() const { return impl_->spec_bytes; }
bool Qwen4Engine::has_mtp() const { return impl_->is_loaded && impl_->mtp_loaded; }
uint64_t Qwen4Engine::mtp_bytes() const { return impl_->mtp_gpu_bytes; }
bool Qwen4Engine::mtp_draft_ready() const { return impl_->mtp_draft_ready(); }
uint32_t Qwen4Engine::mtp_n_past() const { return impl_->mtp_n; }
bool Qwen4Engine::mtp_draft_step(int32_t next_tok, uint32_t mtp_pos, bool use_base_hidden,
                                 std::vector<float>* draft_logits, std::string* err) {
    return impl_->mtp_draft_step(next_tok, mtp_pos, use_base_hidden, draft_logits, err);
}
bool Qwen4Engine::mtp_sync_prefix(uint32_t committed_n_past, std::string* err) {
    return impl_->mtp_sync_prefix(committed_n_past, err);
}
bool Qwen4Engine::mtp_base_hidden(std::vector<float>* out) const { return impl_->mtp_base_hidden(out); }

}  // namespace q4m
