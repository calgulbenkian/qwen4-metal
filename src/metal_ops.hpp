// C++ dispatch wrappers for the qwen4-metal compute kernels.
//
// Contract: specs/SLICE-2-METAL-CORE.md §2-§3, ARCHITECTURE.md §§2.2, 2.3,
// 2.6. Every op validates its dimensions and buffer extents on the host
// (fails closed, poisoning the batch, before any out-of-bounds GPU access
// could be encoded) and then encodes into the MetalContext's active batch;
// results are visible after end_batch_and_wait. All activations are FP32.
//
// Layouts (GGML ne order, ne[0] fastest):
//  * W [in_dim, out_dim]: out_dim contiguous rows of ggml_row_bytes(type, in_dim).
//  * 3D experts [in_dim, out_dim, n_expert]: n_expert contiguous matrices.
//  * x [in_dim, T] -> x[t * in_dim + i]; y [out_dim, T] -> y[t * out_dim + o].
//  * Hyper-Connection streams [n_embd, hc, T] -> index (t * hc + s) * n_embd + d.
//
// Pure C++ header.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "engram.hpp"
#include "gguf.hpp"
#include "metal_ctx.hpp"

namespace q4m::mtl {

// True for the 11 formats the Metal matmul kernels decode.
bool mul_mat_supported(GGMLType type);

// y[t * out_dim + row] = sum_i dequant(W[row, i]) * x[t * in_dim + i], T >= 1
// (T == 1 is the GEMV path, T > 1 the GEMM path).
bool mul_mat(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t out_dim, MetalBinding x,
             uint32_t T, MetalBinding y, std::string* err);

// One arena allocation: descriptors, stable pair permutation and live tile count.
// First measured win for gate/up + down including grouping on M3 Ultra.
inline constexpr uint32_t kMoeGroupMinT = 64;
inline constexpr uint32_t kMoeGroupTile = 8;
// At T=64 scalar grouping still wins. MMA amortizes padding by T=128.
inline constexpr uint32_t kMoeSgMinT = 128;
inline constexpr uint32_t kMoeSgRows = 32;
inline constexpr uint32_t kMoeSgThreads = 64;
struct MoeTileDesc { uint32_t expert, start, count, offset; };
static_assert(sizeof(MoeTileDesc) == 16);
inline uint64_t moe_max_tiles(uint64_t pairs, uint64_t experts) {
    const auto bound = (pairs + (experts + 1) * (kMoeGroupTile - 1)) / kMoeGroupTile;
    return pairs < bound ? pairs : bound;
}
inline uint64_t moe_group_bytes(uint64_t pairs, uint64_t experts) {
    return moe_max_tiles(pairs, experts) * sizeof(MoeTileDesc) + (pairs + 1) * sizeof(uint32_t);
}

// Indexed expert matmul over W [in_dim, out_dim, n_expert] with
// ids [k, T] (uint32): y[(t * k + j) * out_dim + row] =
//   sum_i W[ids[t * k + j]][row, i] * x_tj[i]
// with x_tj = x[t * in_dim ..] when broadcast_x (x is [in_dim, T]) or
// x[(t * k + j) * in_dim ..] otherwise (x is [in_dim, k, T]). An id >= n_expert
// yields NaN outputs for that (t, j) slot (never an out-of-range read).
bool mul_mat_id(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t out_dim, uint32_t n_expert,
                MetalBinding ids, uint32_t k, MetalBinding x, bool broadcast_x, uint32_t T, MetalBinding y,
                std::string* err);

// Verification only: expands n_rows rows of W to FP32 out[row * in_dim + i]
// with the same in-register dequantizers the matmuls use.
bool dequantize_rows(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t n_rows,
                     MetalBinding out, std::string* err);

// y[r, i] = x[r, i] / sqrt(mean(x[r]^2) + eps) * w[(r * n + i) % w_len],
// r < n_rows. w_len >= 1 (n for one shared weight, n * groups for per-group
// weights over rows ordered t * groups + g). x may alias y.
bool rms_norm(MetalContext& ctx, MetalBinding x, MetalBinding w, uint32_t w_len, uint32_t n, uint32_t n_rows, float eps,
              MetalBinding y, std::string* err);

// Per-stream RMSNorm of x [n_embd, hc, T] with w_norm [n_embd, hc]
// (w_len = hc * n_embd) or a shared [n_embd] weight (w_len = n_embd);
// out_xn is [hc * n_embd, T].
bool hc_grouped_rms_norm(MetalContext& ctx, MetalBinding x, MetalBinding w_norm, uint32_t w_len, uint32_t n_embd,
                         uint32_t hc, uint32_t T, float eps, MetalBinding out_xn, std::string* err);

// mixed[d, t] = (1 / hc) * sum_s xn[d, s, t] * sigmoid(gate[d, s, t])
bool hc_pre_mix(MetalContext& ctx, MetalBinding xn, MetalBinding gate, uint32_t n_embd, uint32_t hc, uint32_t T,
                MetalBinding out_mixed, std::string* err);

// out[d, s, t] = residual[d, s, t] + 2 * sigmoid(inject[s, t]) * block_out[d, t]
bool hc_post_combine(MetalContext& ctx, MetalBinding residual, MetalBinding block_out, MetalBinding inject,
                     uint32_t n_embd, uint32_t hc, uint32_t T, MetalBinding out, std::string* err);

bool silu(MetalContext& ctx, MetalBinding x, uint32_t n, MetalBinding y, std::string* err);
bool scale(MetalContext& ctx, MetalBinding x, float s, uint32_t n, MetalBinding y, std::string* err);
bool vec_add(MetalContext& ctx, MetalBinding a, MetalBinding b, uint32_t n, MetalBinding y, std::string* err);
// out = silu(gate) * up over n elements.
bool swiglu_mul(MetalContext& ctx, MetalBinding gate, MetalBinding up, uint32_t n, MetalBinding out, std::string* err);

// Router over logits [n_expert, T]: top-k (ties to the lower index),
// then max-shifted softmax over selected logits. out_ids [k, T]
// (uint32), out_weights [k, T]. n_expert <= 1024, 1 <= k <= min(64, n_expert).
bool moe_router_topk(MetalContext& ctx, MetalBinding logits, uint32_t n_expert, uint32_t T, uint32_t k,
                     MetalBinding out_ids, MetalBinding out_weights, std::string* err);

// out[d, t] = sum_j weights[j, t] * routed_out[d, j, t]
//           + sigmoid(shared_gate_logit[t]) * shared_out[d, t]
bool moe_combine_shared(MetalContext& ctx, MetalBinding routed_out, MetalBinding weights, uint32_t n_embd, uint32_t k,
                        uint32_t T, MetalBinding shared_out, MetalBinding shared_gate_logit, MetalBinding out,
                        std::string* err);

// Full MoE FFN (ARCHITECTURE.md §2.6) for x [n_embd, T]:
// router -> top-k -> gate/up mul_mat_id -> swiglu -> down mul_mat_id, plus
// the sigmoid-gated shared expert, combined into out [n_embd, T].
// Intermediates live in batch scratch. Optional out_ids / out_weights expose
// the routing decision ([k, T]); pass unbound bindings to skip.
// Merged experts: when gate_up_exps is bound ([n_embd, 2 * n_ff, n_expert];
// per expert rows 0..n_ff-1 = gate, rows n_ff..2*n_ff-1 = up) it is used and
// gate_exps / up_exps are ignored. With n_ff_sh == 0 the shared expert is
// skipped (routed-only output) and its bindings are ignored.
struct MoeWeights {
    GGMLType router_type = GGMLType::F32;  // ffn_gate_inp [n_embd, n_expert]
    MetalBinding router;
    GGMLType gate_exps_type = GGMLType::F32, up_exps_type = GGMLType::F32, down_exps_type = GGMLType::F32;
    MetalBinding gate_exps, up_exps;  // [n_embd, n_ff, n_expert]
    MetalBinding down_exps;           // [n_ff, n_embd, n_expert]
    GGMLType gate_up_exps_type = GGMLType::F32;
    MetalBinding gate_up_exps;        // [n_embd, 2 * n_ff, n_expert] (merged)
    GGMLType shared_gate_inp_type = GGMLType::F32;  // ffn_gate_inp_shexp [n_embd, 1]
    MetalBinding shared_gate_inp;
    GGMLType gate_sh_type = GGMLType::F32, up_sh_type = GGMLType::F32, down_sh_type = GGMLType::F32;
    MetalBinding gate_sh, up_sh;  // [n_embd, n_ff_sh]
    MetalBinding down_sh;         // [n_ff_sh, n_embd]
};
struct MoeDims {
    uint32_t n_embd = 0, n_expert = 0, k = 0, n_ff = 0, n_ff_sh = 0;
};
bool moe_ffn_forward(MetalContext& ctx, const MoeDims& dims, const MoeWeights& w, MetalBinding x, uint32_t T,
                     MetalBinding out, std::string* err, MetalBinding out_ids = MetalBinding(),
                     MetalBinding out_weights = MetalBinding());

// ---------------------------------------------------------------------------
// Layer-2 PLE (ARCHITECTURE.md §2.3 step 3) on Metal.
// ---------------------------------------------------------------------------
struct PleMetalWeights {
    GGMLType key_type = GGMLType::F32;    // ple_key [emb_dim, channels]
    MetalBinding key;
    GGMLType value_type = GGMLType::F32;  // ple_value [emb_dim, n_embd]
    MetalBinding value;
    MetalBinding norm_key, norm_query, norm_conv;  // FP32, length channels or n_embd
    uint32_t norm_key_len = 0, norm_query_len = 0, norm_conv_len = 0;
    MetalBinding conv;  // FP32 [conv_kernel, channels] -> conv[ch * K + k]
};

// Rolling conv history on the GPU: state[(lag - 1) * channels + ch] is the
// normalized conv input `lag` frames back (lag 1..hist_len), zero at start.
class PleMetalState {
public:
    bool init(MetalContext& ctx, const PleDims& dims, std::string* err);
    void reset();  // zero history (call outside a batch)
    bool ready_for(const PleDims& dims) const;
    uint32_t hist_len() const { return hist_len_; }
    uint32_t channels() const { return channels_; }
    // Frame `lag` (1..hist_len) for channel ch; reads the shared buffer
    // (valid after the batch that produced it has completed).
    float at(uint32_t lag, uint32_t ch) const;
    const MetalBuffer& buffer() const { return buf_; }

private:
    MetalBuffer buf_;
    uint32_t hist_len_ = 0, channels_ = 0;
};

// hidden / hidden_out: [T][channels]; emb: [T][emb_dim]. hidden_out may alias
// hidden. Matches q4m::ple_layer_forward for chunked and step-by-step calls;
// T tokens are processed in one batch-ordered pass (conv first, state
// roll-forward afterwards) so prefill never races on the state.
// Slice 10: with snap bound and T >= 2 (and hist > 0), the T - 1 intermediate
// conv histories (after tokens 0..t, t < T - 1; hist * channels floats each)
// are written to snap[t * hist * channels ..] by kernel_ple_conv_state_snap
// before the state roll-forward. Unbound (the default) = the Slice 9 path.
bool ple_metal_forward(MetalContext& ctx, const PleDims& dims, const PleMetalWeights& w, MetalBinding hidden,
                       MetalBinding emb, uint32_t T, PleMetalState* state, MetalBinding hidden_out, std::string* err,
                       MetalBinding snap = MetalBinding());

// ===========================================================================
// Slice 3 forward pass (ARCHITECTURE.md §§2.2, 2.4, 2.5; specs/SLICE-3).
// ===========================================================================

// A weight matrix W [in, out] in any mul_mat format (unbound = absent).
struct MatW {
    GGMLType type = GGMLType::F32;
    MetalBinding w;
    bool bound() const { return w.buf != nullptr; }
};

// Token embedding gather from a quantized table W [n_embd, n_vocab]:
// out[(t * n_rep + r) * n_embd + d] = W[ids[t], d] for r < n_rep (n_rep = hc
// broadcasts the embedding into the hc identical residual streams). ids are
// int32 [T]; an id outside [0, n_vocab) yields NaN.
bool get_rows(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t n_embd, uint32_t n_vocab, MetalBinding ids,
              uint32_t T, uint32_t n_rep, MetalBinding out, std::string* err);

// dst[t * dst_stride + dst_off + i] = src[t * src_stride + src_off + i], i < n_cols, t < T.
bool slice_cols(MetalContext& ctx, MetalBinding src, uint32_t src_stride, uint32_t src_off, uint32_t n_cols, uint32_t T,
                MetalBinding dst, uint32_t dst_stride, uint32_t dst_off, std::string* err);

// y = a * sigmoid(b) over n elements.
bool sigmoid_mul(MetalContext& ctx, MetalBinding a, MetalBinding b, uint32_t n, MetalBinding y, std::string* err);

// Hyper-Connection pre-mix (ARCHITECTURE.md §2.2 hc_mix) over x [n_embd, hc, T]:
//   xn = per-stream RMSNorm(x, norm); lo = silu((W_down @ xn) / hc);
//   gate = W_up @ lo; mixed[d] = (1/hc) sum_s xn[d, s] * sigmoid(gate[d, s]);
//   inject = (W_inject @ xn) / hc   (only when out_inject is bound).
// The merged W_down_inject [hc * n_embd, lowrank + hc] (rows: down then
// inject) is used when bound; otherwise separate W_down + W_inject.
struct HcMixWeights {
    MetalBinding norm;  // FP32, hc * n_embd or n_embd
    uint32_t norm_len = 0;
    MatW down, inject, down_inject, up;
};
struct HcDims {
    uint32_t n_embd = 0, hc = 0, lowrank = 0;
    float eps = 1e-6f;
};
bool hc_mix(MetalContext& ctx, const HcDims& d, const HcMixWeights& w, MetalBinding x, uint32_t T,
            MetalBinding out_mixed, MetalBinding out_inject, std::string* err);

// ---------------------------------------------------------------------------
// Gated DeltaNet (ARCHITECTURE.md §2.4).
// ---------------------------------------------------------------------------
struct GdnDims {
    uint32_t n_embd = 0;
    uint32_t n_k_heads = 0, n_v_heads = 0;   // ssm.group_count, ssm.time_step_rank
    uint32_t head_k_dim = 0, head_v_dim = 0; // ssm.state_size, inner_size / time_step_rank
    uint32_t conv_kernel = 0;                // ssm.conv_kernel
    float eps = 1e-6f;
    uint32_t key_dim() const { return n_k_heads * head_k_dim; }
    uint32_t value_dim() const { return n_v_heads * head_v_dim; }
    uint32_t conv_dim() const { return 2 * key_dim() + value_dim(); }
    bool valid(std::string* err) const;
};
// conv_dim rows are [q (key_dim) | k (key_dim) | v (value_dim)].
struct GdnWeights {
    MatW qkv_gate;          // merged [n_embd, conv_dim + value_dim] (qkv rows then z rows)
    MatW qkv, gate;         // separate [n_embd, conv_dim], [n_embd, value_dim]
    MatW beta_alpha;        // merged [n_embd, 2 * n_v_heads] (beta rows then alpha rows)
    MatW beta, alpha;       // separate [n_embd, n_v_heads]
    MetalBinding conv;      // FP32 [conv_kernel, conv_dim] -> conv[ch * K + k]
    MetalBinding dt_bias;   // FP32 [n_v_heads]
    MetalBinding ssm_a;     // FP32 [n_v_heads] (= -exp(A_log))
    MetalBinding norm;      // FP32 [head_v_dim] (ssm_norm)
    MatW out;               // [value_dim, n_embd]
};
// Persistent per-layer state: conv history [conv_kernel - 1, conv_dim]
// (frame `lag` back at (lag - 1) * conv_dim + ch) and the FP32 delta-rule
// state M [n_v_heads, head_v_dim, head_k_dim] (M[h][j][i] = S[h][i][j]).
class GdnState {
public:
    bool init(MetalContext& ctx, const GdnDims& d, std::string* err);
    void reset();  // zero (call outside a batch)
    void release();
    bool ready_for(const GdnDims& d) const;
    const MetalBuffer& conv() const { return conv_; }
    const MetalBuffer& ssm() const { return ssm_; }

private:
    MetalBuffer conv_, ssm_;
    uint32_t conv_dim_ = 0, hist_ = 0, ssm_elems_ = 0;
};
// Slice 10 per-step snapshots (specs/SLICE-10-SPECULATIVE.md §3.1): for
// every step t < T - 1, ssm receives the post-step delta-rule state
// (n_v_heads * head_v_dim * head_k_dim floats at t * that) and conv the conv
// history after tokens 0..t ((conv_kernel - 1) * conv_dim floats at t * that).
struct GdnSnap {
    MetalBinding ssm, conv;
};
// x / out: [n_embd, T]. Chunked calls equal token-by-token calls. With snap
// non-null and T >= 2 the recurrence runs kernel_gdn_recurrence_snap
// (bit-identical outputs and final state) and the conv histories are
// snapshotted before the state update; nullptr (the default) = Slice 9 path.
bool gdn_forward(MetalContext& ctx, const GdnDims& d, const GdnWeights& w, MetalBinding x, uint32_t T, GdnState* state,
                 MetalBinding out, std::string* err, const GdnSnap* snap = nullptr);

// ---------------------------------------------------------------------------
// Qwen Sparse Attention + Block-4 indexer (ARCHITECTURE.md §2.5).
// ---------------------------------------------------------------------------

// QSA KV cache storage (specs/SLICE-8-KV-NVFP4-RING.md §3.1). F32 is the
// Slice 3 layout (bit-identical numerics); F16 stores IEEE half K / V rows
// and FP16 pooled indexer keys; NVFP4 stores FP4 E2M1 nibbles with one FP16
// scale per 16-element group (head_dim % 16 == 0) and FP16 pooled keys.
enum class KvCacheType : uint8_t { F32 = 0, F16 = 1, NVFP4 = 2 };
// "f32", "f16", "nvfp4" ("invalid" for any other value).
const char* kv_cache_type_name(KvCacheType t);
// Exact lowercase "f32" | "f16" | "nvfp4"; anything else returns false and
// leaves *out untouched.
bool parse_kv_cache_type(std::string_view s, KvCacheType* out);
// Bytes of one cached head: F32 head_dim * 4, F16 head_dim * 2, NVFP4
// (head_dim / 16) * 8 nibble bytes + the FP16 group scales padded to a
// 4-byte multiple (160 for head_dim 256). 0 for an invalid type, head_dim 0,
// or NVFP4 with head_dim % 16 != 0.
uint64_t qsa_kv_head_bytes(KvCacheType t, uint32_t head_dim);
// n_kv * qsa_kv_head_bytes (64-bit; 0 when invalid). Always a multiple of 4.
uint64_t qsa_kv_row_bytes(KvCacheType t, uint32_t n_kv, uint32_t head_dim);

struct QsaDims {
    uint32_t n_embd = 0, n_head = 0, n_kv = 0, head_dim = 0;
    uint32_t rope_dim = 0;      // rotated dims (NeoX half split), <= head_dim, even
    float rope_base = 10000.0f;
    float eps = 1e-6f;
    uint32_t max_ctx = 0;
    // Indexer (active when top_k > 0).
    uint32_t idx_n_head = 0, idx_dim = 0, idx_rope_dim = 0, ratio = 0, top_k = 0;
    KvCacheType kv_type = KvCacheType::F32;  // K / V (and pooled indexer key) storage
    bool indexer() const { return top_k > 0; }
    uint32_t budget() const { return ratio ? top_k / ratio : 0; }  // blocks kept per query
    bool valid(std::string* err) const;
};
// attn_q packs [q | gate] per head: head h occupies rows
// [h * 2 * head_dim, (h + 1) * 2 * head_dim) with q first. The merged
// attn_qkv [n_embd, 2 * n_head * head_dim + 2 * n_kv * head_dim] (rows:
// interleaved q|gate, then k, then v) is used when bound.
struct QsaWeights {
    MatW qkv;              // merged (optional)
    MatW q, k, v;          // separate
    MetalBinding q_norm, k_norm;  // FP32 [head_dim]
    MatW o;                // [n_head * head_dim, n_embd]
    MatW idx_q, idx_k;     // [n_embd, idx_n_head * idx_dim], [n_embd, idx_dim]
    MetalBinding idx_q_norm, idx_k_norm;  // FP32 [idx_dim]
};
// KV cache [max_ctx, n_kv, head_bytes] (post-norm, post-RoPE K; raw V) in the
// dims' kv_type, the indexer raw-key tail ring [ratio, idx_dim] (FP32 raw
// keys of the incomplete block: slots [0, n_past % ratio) are live), pooled
// block keys [max(1, max_ctx / ratio), idx_dim] (FP32 for F32, FP16
// otherwise) and the RoPE inverse-frequency tables.
class QsaCache {
public:
    bool init(MetalContext& ctx, const QsaDims& d, std::string* err);
    void reset();
    void release();
    bool ready_for(const QsaDims& d) const;
    const MetalBuffer& k() const { return k_; }
    const MetalBuffer& v() const { return v_; }
    const MetalBuffer& idx_tail() const { return idx_tail_; }
    const MetalBuffer& idx_pool() const { return idx_pool_; }
    const MetalBuffer& freq() const { return freq_; }
    const MetalBuffer& idx_freq() const { return idx_freq_; }

private:
    MetalBuffer k_, v_, idx_tail_, idx_pool_, freq_, idx_freq_;
    QsaDims dims_{};
};
// x / out: [n_embd, T] for positions pos0 .. pos0 + T - 1 (pos0 = tokens
// already cached; pos0 + T <= max_ctx). Optional out_mask receives the uint32
// block-selection mask [T, nb] with nb = (pos0 + T) / ratio (indexer only).
// Optional snap_idx_chunk (Slice 10, indexer only) receives the FP32
// idx_chunk [(pos0 % ratio) + T, idx_dim] = [live tail raw keys | the T new
// raw keys], from which any shorter prefix's tail ring can be rebuilt.
bool qsa_forward(MetalContext& ctx, const QsaDims& d, const QsaWeights& w, MetalBinding x, uint32_t T, uint32_t pos0,
                 QsaCache* cache, MetalBinding out, std::string* err, MetalBinding out_mask = MetalBinding(),
                 MetalBinding snap_idx_chunk = MetalBinding());

// MTP input concatenation (kernel_mtp_eh_concat): e [n_embd, T], h
// [n_embd, hc, T] -> out [2 * n_embd, hc, T] with
// out[(t * hc + s) * 2n + d] = d < n ? e[t * n + d] : h[(t * hc + s) * n + d - n].
bool mtp_eh_concat(MetalContext& ctx, MetalBinding e, MetalBinding h, uint32_t n_embd, uint32_t hc, uint32_t T,
                   MetalBinding out, std::string* err);

// Writes T FP32 rows (token t at src[t * src_stride + src_off ..], n_kv heads
// of head_dim floats) into KV cache rows pos0 .. pos0 + T - 1 of `dst` in
// format t (row stride qsa_kv_row_bytes): F32 copies, F16 rounds to nearest
// even half, NVFP4 packs (head_dim % 16 == 0). Also packs FP16 pooled keys
// (F16 with n_kv = 1, head_dim = idx_dim).
bool kv_pack(MetalContext& ctx, KvCacheType t, MetalBinding src, uint32_t src_stride, uint32_t src_off, uint32_t n_kv,
             uint32_t head_dim, uint32_t T, MetalBinding dst, uint32_t pos0, std::string* err);

// QSA attention (the dispatch qsa_forward ends with) over cached K / V in
// format kv_type: for query t (position pos0 + t) of q [T, n_head, head_dim]
// out[t, h] = softmax-weighted V over the visited cells c <= pos0 + t,
// times sigmoid(gate[t * gate_stride + h * gate_head_stride + gate_off ..]).
// With use_mask, a cell in a complete block (c < ((pos + 1) / ratio) * ratio)
// is visited only when mask[t * nb + c / ratio] != 0.
struct QsaAttnJob {
    KvCacheType kv_type = KvCacheType::F32;
    uint32_t n_head = 0, n_kv = 0, head_dim = 0, n_tok = 0, pos0 = 0;
    uint32_t ratio = 1, nb = 1;
    bool use_mask = false;
    uint32_t gate_stride = 0, gate_head_stride = 0, gate_off = 0;
};
bool qsa_attend(MetalContext& ctx, const QsaAttnJob& j, MetalBinding q, MetalBinding k, MetalBinding v,
                MetalBinding mask, MetalBinding gate, MetalBinding out, std::string* err);

}  // namespace q4m::mtl
