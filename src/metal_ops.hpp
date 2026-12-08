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

// Router over logits [n_expert, T]: max-shifted softmax, top-k (ties to the
// lower index), weights renormalized by their top-k sum. out_ids [k, T]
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
struct MoeWeights {
    GGMLType router_type = GGMLType::F32;  // ffn_gate_inp [n_embd, n_expert]
    MetalBinding router;
    GGMLType gate_exps_type = GGMLType::F32, up_exps_type = GGMLType::F32, down_exps_type = GGMLType::F32;
    MetalBinding gate_exps, up_exps;  // [n_embd, n_ff, n_expert]
    MetalBinding down_exps;           // [n_ff, n_embd, n_expert]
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
bool ple_metal_forward(MetalContext& ctx, const PleDims& dims, const PleMetalWeights& w, MetalBinding hidden,
                       MetalBinding emb, uint32_t T, PleMetalState* state, MetalBinding hidden_out, std::string* err);

}  // namespace q4m::mtl
