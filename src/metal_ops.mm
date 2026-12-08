// C++ dispatch wrappers (see metal_ops.hpp for the contract).
#include "metal_ops.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include "metal_shaders.hpp"

namespace q4m::mtl {

namespace {

constexpr uint64_t kF = sizeof(float);
constexpr uint64_t kU32Max = std::numeric_limits<uint32_t>::max();

bool fail(MetalContext& ctx, std::string* err, const std::string& msg) {
    ctx.poison_batch(msg);
    if (err) *err = msg;
    return false;
}

uint32_t ceil_div(uint64_t a, uint64_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

// a * b * c with overflow detection.
bool mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) {
    uint64_t ab = 0;
    return checked_mul_u64(a, b, &ab) && checked_mul_u64(ab, c, out);
}

// Requires `b` to expose at least `bytes` bytes.
bool need(MetalContext& ctx, std::string* err, const MetalBinding& b, uint64_t bytes, const char* op,
          const char* what) {
    if (!b.buf || !b.buf->valid()) return fail(ctx, err, std::string(op) + ": buffer '" + what + "' is not bound");
    if (b.avail() < bytes) {
        return fail(ctx, err,
                    std::string(op) + ": buffer '" + what + "' too small (" + std::to_string(b.avail()) + " < " +
                        std::to_string(bytes) + " bytes)");
    }
    return true;
}

// FP32 element count n * m (in bytes) that also fits the uint32 indexing of
// the element-wise kernels.
bool f32_bytes(MetalContext& ctx, std::string* err, uint64_t n, uint64_t m, const char* op, uint64_t* bytes) {
    uint64_t elems = 0;
    if (!checked_mul_u64(n, m, &elems) || elems == 0 || elems > kU32Max) {
        return fail(ctx, err, std::string(op) + ": element count is zero or exceeds 2^32-1");
    }
    *bytes = elems * kF;
    return true;
}

bool scratch(MetalContext& ctx, std::string* err, uint64_t bytes, const MetalBuffer** out) {
    if (!ctx.alloc_scratch(bytes, out, err)) {
        ctx.poison_batch(err ? *err : std::string("scratch allocation failed"));
        return false;
    }
    return true;
}

bool elementwise(MetalContext& ctx, const char* kernel, std::initializer_list<MetalBinding> bufs, uint32_t n, float s,
                 std::string* err) {
    const MetalEltParams p{n, s, 0, 0};
    return ctx.encode(kernel, bufs, &p, sizeof(p), MetalGrid{ceil_div(n, kMetalEltThreads), 1, 1},
                      MetalGrid{kMetalEltThreads, 1, 1}, err);
}

}  // namespace

bool mul_mat_supported(GGMLType type) { return metal_type_suffix(type) != nullptr; }

bool mul_mat(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t out_dim, MetalBinding x,
             uint32_t T, MetalBinding y, std::string* err) {
    const char* sfx = metal_type_suffix(wtype);
    if (!sfx) return fail(ctx, err, std::string("mul_mat: unsupported weight type ") + ggml_type_name(wtype));
    if (in_dim == 0 || out_dim == 0 || T == 0 || in_dim > kU32Max - kMetalChunkElems) {
        return fail(ctx, err, "mul_mat: invalid dims (in_dim, out_dim and T must be > 0)");
    }
    uint64_t row_bytes = 0, w_bytes = 0, x_bytes = 0, y_bytes = 0;
    if (!ggml_row_bytes(wtype, in_dim, &row_bytes)) {
        return fail(ctx, err, std::string("mul_mat: in_dim ") + std::to_string(in_dim) + " is not a whole number of " +
                                  ggml_type_name(wtype) + " blocks");
    }
    if (!checked_mul_u64(row_bytes, out_dim, &w_bytes) || !mul3(in_dim, T, kF, &x_bytes) ||
        !mul3(out_dim, T, kF, &y_bytes)) {
        return fail(ctx, err, "mul_mat: size overflow");
    }
    if (!need(ctx, err, W, w_bytes, "mul_mat", "W") || !need(ctx, err, x, x_bytes, "mul_mat", "x") ||
        !need(ctx, err, y, y_bytes, "mul_mat", "y")) {
        return false;
    }
    MetalMulMatParams p{};
    p.row_bytes = row_bytes;
    p.expert_bytes = w_bytes;
    p.in_dim = in_dim;
    p.out_dim = out_dim;
    p.n_tok = T;
    p.n_chunks = ceil_div(in_dim, kMetalChunkElems);
    p.n_expert = 1;
    p.k = 1;
    return ctx.encode(std::string("mul_mm_") + sfx, {W, x, y}, &p, sizeof(p),
                      MetalGrid{ceil_div(out_dim, kMetalMatRowsPerTG), ceil_div(T, kMetalMatTokTile), 1},
                      MetalGrid{kMetalMatRowsPerTG * kMetalSimdWidth, 1, 1}, err);
}

bool mul_mat_id(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t out_dim, uint32_t n_expert,
                MetalBinding ids, uint32_t k, MetalBinding x, bool broadcast_x, uint32_t T, MetalBinding y,
                std::string* err) {
    const char* sfx = metal_type_suffix(wtype);
    if (!sfx) return fail(ctx, err, std::string("mul_mat_id: unsupported weight type ") + ggml_type_name(wtype));
    if (in_dim == 0 || out_dim == 0 || n_expert == 0 || k == 0 || T == 0 || in_dim > kU32Max - kMetalChunkElems) {
        return fail(ctx, err, "mul_mat_id: invalid dims (in_dim, out_dim, n_expert, k and T must be > 0)");
    }
    const uint64_t pairs = static_cast<uint64_t>(k) * T;
    if (pairs > kU32Max) return fail(ctx, err, "mul_mat_id: k * T exceeds 2^32-1");
    uint64_t row_bytes = 0, e_bytes = 0, w_bytes = 0, x_bytes = 0, y_bytes = 0;
    if (!ggml_row_bytes(wtype, in_dim, &row_bytes)) {
        return fail(ctx, err, std::string("mul_mat_id: in_dim ") + std::to_string(in_dim) +
                                  " is not a whole number of " + ggml_type_name(wtype) + " blocks");
    }
    if (!checked_mul_u64(row_bytes, out_dim, &e_bytes) || !checked_mul_u64(e_bytes, n_expert, &w_bytes) ||
        !mul3(in_dim, broadcast_x ? T : pairs, kF, &x_bytes) || !mul3(out_dim, pairs, kF, &y_bytes)) {
        return fail(ctx, err, "mul_mat_id: size overflow");
    }
    if (!need(ctx, err, W, w_bytes, "mul_mat_id", "W") || !need(ctx, err, ids, pairs * 4, "mul_mat_id", "ids") ||
        !need(ctx, err, x, x_bytes, "mul_mat_id", "x") || !need(ctx, err, y, y_bytes, "mul_mat_id", "y")) {
        return false;
    }
    MetalMulMatParams p{};
    p.row_bytes = row_bytes;
    p.expert_bytes = e_bytes;
    p.in_dim = in_dim;
    p.out_dim = out_dim;
    p.n_tok = T;
    p.n_chunks = ceil_div(in_dim, kMetalChunkElems);
    p.n_expert = n_expert;
    p.k = k;
    p.broadcast_x = broadcast_x ? 1u : 0u;
    return ctx.encode(std::string("mul_mm_id_") + sfx, {W, x, y, ids}, &p, sizeof(p),
                      MetalGrid{ceil_div(out_dim, kMetalMatRowsPerTG), static_cast<uint32_t>(pairs), 1},
                      MetalGrid{kMetalMatRowsPerTG * kMetalSimdWidth, 1, 1}, err);
}

bool dequantize_rows(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t n_rows,
                     MetalBinding out, std::string* err) {
    const char* sfx = metal_type_suffix(wtype);
    if (!sfx) return fail(ctx, err, std::string("dequantize_rows: unsupported weight type ") + ggml_type_name(wtype));
    if (in_dim == 0 || n_rows == 0 || in_dim > kU32Max - kMetalChunkElems) {
        return fail(ctx, err, "dequantize_rows: invalid dims");
    }
    uint64_t row_bytes = 0, w_bytes = 0, o_bytes = 0;
    if (!ggml_row_bytes(wtype, in_dim, &row_bytes)) {
        return fail(ctx, err, "dequantize_rows: in_dim is not a whole number of blocks");
    }
    if (!checked_mul_u64(row_bytes, n_rows, &w_bytes) || !mul3(in_dim, n_rows, kF, &o_bytes)) {
        return fail(ctx, err, "dequantize_rows: size overflow");
    }
    if (!need(ctx, err, W, w_bytes, "dequantize_rows", "W") || !need(ctx, err, out, o_bytes, "dequantize_rows", "out")) {
        return false;
    }
    MetalMulMatParams p{};
    p.row_bytes = row_bytes;
    p.in_dim = in_dim;
    p.out_dim = n_rows;
    p.n_tok = 1;
    p.n_chunks = ceil_div(in_dim, kMetalChunkElems);
    return ctx.encode(std::string("dequant_") + sfx, {W, out}, &p, sizeof(p),
                      MetalGrid{ceil_div(p.n_chunks, kMetalSimdWidth), n_rows, 1}, MetalGrid{kMetalSimdWidth, 1, 1},
                      err);
}

namespace {

bool rms_common(MetalContext& ctx, const char* kernel, const char* op, MetalBinding x, MetalBinding w, uint32_t w_len,
                uint32_t n, uint32_t n_rows, float eps, MetalBinding y, std::string* err) {
    if (n == 0 || n_rows == 0 || w_len == 0) return fail(ctx, err, std::string(op) + ": invalid dims");
    if (!(eps > 0.0f) || !std::isfinite(eps)) return fail(ctx, err, std::string(op) + ": eps must be finite and > 0");
    uint64_t xy_bytes = 0;
    if (!mul3(n, n_rows, kF, &xy_bytes)) return fail(ctx, err, std::string(op) + ": size overflow");
    if (!need(ctx, err, x, xy_bytes, op, "x") || !need(ctx, err, w, static_cast<uint64_t>(w_len) * kF, op, "w") ||
        !need(ctx, err, y, xy_bytes, op, "y")) {
        return false;
    }
    const MetalRmsParams p{n, n_rows, w_len, eps};
    return ctx.encode(kernel, {x, w, y}, &p, sizeof(p), MetalGrid{n_rows, 1, 1}, MetalGrid{kMetalReduceThreads, 1, 1},
                      err);
}

}  // namespace

bool rms_norm(MetalContext& ctx, MetalBinding x, MetalBinding w, uint32_t w_len, uint32_t n, uint32_t n_rows, float eps,
              MetalBinding y, std::string* err) {
    return rms_common(ctx, "kernel_rms_norm", "rms_norm", x, w, w_len, n, n_rows, eps, y, err);
}

bool hc_grouped_rms_norm(MetalContext& ctx, MetalBinding x, MetalBinding w_norm, uint32_t w_len, uint32_t n_embd,
                         uint32_t hc, uint32_t T, float eps, MetalBinding out_xn, std::string* err) {
    const uint64_t rows = static_cast<uint64_t>(hc) * T;
    if (hc == 0 || T == 0 || rows > kU32Max) return fail(ctx, err, "hc_grouped_rms_norm: invalid dims");
    if (w_len != n_embd && static_cast<uint64_t>(w_len) != static_cast<uint64_t>(n_embd) * hc) {
        return fail(ctx, err, "hc_grouped_rms_norm: w_len must be n_embd or hc * n_embd");
    }
    return rms_common(ctx, "kernel_hc_grouped_rms_norm", "hc_grouped_rms_norm", x, w_norm, w_len, n_embd,
                      static_cast<uint32_t>(rows), eps, out_xn, err);
}

bool hc_pre_mix(MetalContext& ctx, MetalBinding xn, MetalBinding gate, uint32_t n_embd, uint32_t hc, uint32_t T,
                MetalBinding out_mixed, std::string* err) {
    if (n_embd == 0 || hc == 0 || T == 0) return fail(ctx, err, "hc_pre_mix: invalid dims");
    uint64_t in_bytes = 0, out_bytes = 0;
    if (!f32_bytes(ctx, err, static_cast<uint64_t>(n_embd) * hc, T, "hc_pre_mix", &in_bytes) ||
        !f32_bytes(ctx, err, n_embd, T, "hc_pre_mix", &out_bytes)) {
        return false;
    }
    if (!need(ctx, err, xn, in_bytes, "hc_pre_mix", "xn") || !need(ctx, err, gate, in_bytes, "hc_pre_mix", "gate") ||
        !need(ctx, err, out_mixed, out_bytes, "hc_pre_mix", "out")) {
        return false;
    }
    const MetalHcParams p{n_embd, hc, T, 1.0f / static_cast<float>(hc)};
    const uint64_t n = static_cast<uint64_t>(n_embd) * T;
    return ctx.encode("kernel_hc_pre_mix", {xn, gate, out_mixed}, &p, sizeof(p),
                      MetalGrid{ceil_div(n, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err);
}

bool hc_post_combine(MetalContext& ctx, MetalBinding residual, MetalBinding block_out, MetalBinding inject,
                     uint32_t n_embd, uint32_t hc, uint32_t T, MetalBinding out, std::string* err) {
    if (n_embd == 0 || hc == 0 || T == 0) return fail(ctx, err, "hc_post_combine: invalid dims");
    uint64_t res_bytes = 0, blk_bytes = 0, inj_bytes = 0;
    if (!f32_bytes(ctx, err, static_cast<uint64_t>(n_embd) * hc, T, "hc_post_combine", &res_bytes) ||
        !f32_bytes(ctx, err, n_embd, T, "hc_post_combine", &blk_bytes) ||
        !f32_bytes(ctx, err, hc, T, "hc_post_combine", &inj_bytes)) {
        return false;
    }
    if (!need(ctx, err, residual, res_bytes, "hc_post_combine", "residual") ||
        !need(ctx, err, block_out, blk_bytes, "hc_post_combine", "block_out") ||
        !need(ctx, err, inject, inj_bytes, "hc_post_combine", "inject") ||
        !need(ctx, err, out, res_bytes, "hc_post_combine", "out")) {
        return false;
    }
    const MetalHcParams p{n_embd, hc, T, 1.0f / static_cast<float>(hc)};
    return ctx.encode("kernel_hc_post_combine", {residual, block_out, inject, out}, &p, sizeof(p),
                      MetalGrid{ceil_div(res_bytes / kF, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1},
                      err);
}

bool silu(MetalContext& ctx, MetalBinding x, uint32_t n, MetalBinding y, std::string* err) {
    if (n == 0) return fail(ctx, err, "silu: n must be > 0");
    if (!need(ctx, err, x, n * kF, "silu", "x") || !need(ctx, err, y, n * kF, "silu", "y")) return false;
    return elementwise(ctx, "kernel_silu", {x, y}, n, 0.0f, err);
}

bool scale(MetalContext& ctx, MetalBinding x, float s, uint32_t n, MetalBinding y, std::string* err) {
    if (n == 0) return fail(ctx, err, "scale: n must be > 0");
    if (!need(ctx, err, x, n * kF, "scale", "x") || !need(ctx, err, y, n * kF, "scale", "y")) return false;
    return elementwise(ctx, "kernel_scale", {x, y}, n, s, err);
}

bool vec_add(MetalContext& ctx, MetalBinding a, MetalBinding b, uint32_t n, MetalBinding y, std::string* err) {
    if (n == 0) return fail(ctx, err, "vec_add: n must be > 0");
    if (!need(ctx, err, a, n * kF, "vec_add", "a") || !need(ctx, err, b, n * kF, "vec_add", "b") ||
        !need(ctx, err, y, n * kF, "vec_add", "y")) {
        return false;
    }
    return elementwise(ctx, "kernel_vec_add", {a, b, y}, n, 0.0f, err);
}

bool swiglu_mul(MetalContext& ctx, MetalBinding gate, MetalBinding up, uint32_t n, MetalBinding out, std::string* err) {
    if (n == 0) return fail(ctx, err, "swiglu_mul: n must be > 0");
    if (!need(ctx, err, gate, n * kF, "swiglu_mul", "gate") || !need(ctx, err, up, n * kF, "swiglu_mul", "up") ||
        !need(ctx, err, out, n * kF, "swiglu_mul", "out")) {
        return false;
    }
    return elementwise(ctx, "kernel_swiglu_mul", {gate, up, out}, n, 0.0f, err);
}

bool moe_router_topk(MetalContext& ctx, MetalBinding logits, uint32_t n_expert, uint32_t T, uint32_t k,
                     MetalBinding out_ids, MetalBinding out_weights, std::string* err) {
    if (n_expert == 0 || n_expert > kMetalRouterMaxExperts || T == 0 || k == 0 || k > kMetalRouterMaxK ||
        k > n_expert) {
        return fail(ctx, err, "moe_router_topk: need 1 <= k <= min(64, n_expert), n_expert <= 1024, T > 0");
    }
    uint64_t l_bytes = 0, k_bytes = 0;
    if (!f32_bytes(ctx, err, n_expert, T, "moe_router_topk", &l_bytes) ||
        !f32_bytes(ctx, err, k, T, "moe_router_topk", &k_bytes)) {
        return false;
    }
    if (!need(ctx, err, logits, l_bytes, "moe_router_topk", "logits") ||
        !need(ctx, err, out_ids, k_bytes, "moe_router_topk", "out_ids") ||
        !need(ctx, err, out_weights, k_bytes, "moe_router_topk", "out_weights")) {
        return false;
    }
    const MetalRouterParams p{n_expert, T, k, 0};
    return ctx.encode("kernel_moe_router_topk", {logits, out_ids, out_weights}, &p, sizeof(p), MetalGrid{T, 1, 1},
                      MetalGrid{kMetalSimdWidth, 1, 1}, err);
}

bool moe_combine_shared(MetalContext& ctx, MetalBinding routed_out, MetalBinding weights, uint32_t n_embd, uint32_t k,
                        uint32_t T, MetalBinding shared_out, MetalBinding shared_gate_logit, MetalBinding out,
                        std::string* err) {
    if (n_embd == 0 || k == 0 || T == 0) return fail(ctx, err, "moe_combine_shared: invalid dims");
    uint64_t r_bytes = 0, w_bytes = 0, o_bytes = 0, g_bytes = 0;
    if (!f32_bytes(ctx, err, static_cast<uint64_t>(n_embd) * k, T, "moe_combine_shared", &r_bytes) ||
        !f32_bytes(ctx, err, k, T, "moe_combine_shared", &w_bytes) ||
        !f32_bytes(ctx, err, n_embd, T, "moe_combine_shared", &o_bytes) ||
        !f32_bytes(ctx, err, 1, T, "moe_combine_shared", &g_bytes)) {
        return false;
    }
    if (!need(ctx, err, routed_out, r_bytes, "moe_combine_shared", "routed_out") ||
        !need(ctx, err, weights, w_bytes, "moe_combine_shared", "weights") ||
        !need(ctx, err, shared_out, o_bytes, "moe_combine_shared", "shared_out") ||
        !need(ctx, err, shared_gate_logit, g_bytes, "moe_combine_shared", "shared_gate_logit") ||
        !need(ctx, err, out, o_bytes, "moe_combine_shared", "out")) {
        return false;
    }
    const MetalCombineParams p{n_embd, k, T, 0};
    return ctx.encode("kernel_moe_combine_shared", {routed_out, weights, shared_out, shared_gate_logit, out}, &p,
                      sizeof(p), MetalGrid{ceil_div(o_bytes / kF, kMetalEltThreads), 1, 1},
                      MetalGrid{kMetalEltThreads, 1, 1}, err);
}

bool moe_ffn_forward(MetalContext& ctx, const MoeDims& d, const MoeWeights& w, MetalBinding x, uint32_t T,
                     MetalBinding out, std::string* err, MetalBinding out_ids, MetalBinding out_weights) {
    if (d.n_embd == 0 || d.n_expert == 0 || d.k == 0 || d.n_ff == 0 || d.n_ff_sh == 0 || T == 0) {
        return fail(ctx, err, "moe_ffn_forward: invalid dims");
    }
    uint64_t logit_b = 0, kt_b = 0, ff_b = 0, routed_b = 0, sh_b = 0, emb_b = 0, tok_b = 0;
    if (!f32_bytes(ctx, err, d.n_expert, T, "moe_ffn_forward", &logit_b) ||
        !f32_bytes(ctx, err, d.k, T, "moe_ffn_forward", &kt_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(d.n_ff) * d.k, T, "moe_ffn_forward", &ff_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(d.n_embd) * d.k, T, "moe_ffn_forward", &routed_b) ||
        !f32_bytes(ctx, err, d.n_ff_sh, T, "moe_ffn_forward", &sh_b) ||
        !f32_bytes(ctx, err, d.n_embd, T, "moe_ffn_forward", &emb_b) ||
        !f32_bytes(ctx, err, 1, T, "moe_ffn_forward", &tok_b)) {
        return false;
    }
    const MetalBuffer *logits = nullptr, *ids_s = nullptr, *wts_s = nullptr, *g = nullptr, *u = nullptr, *h = nullptr,
                      *routed = nullptr, *sg = nullptr, *su = nullptr, *sh = nullptr, *sout = nullptr, *sgl = nullptr;
    if (!scratch(ctx, err, logit_b, &logits) || !scratch(ctx, err, ff_b, &g) || !scratch(ctx, err, ff_b, &u) ||
        !scratch(ctx, err, ff_b, &h) || !scratch(ctx, err, routed_b, &routed) || !scratch(ctx, err, sh_b, &sg) ||
        !scratch(ctx, err, sh_b, &su) || !scratch(ctx, err, sh_b, &sh) || !scratch(ctx, err, emb_b, &sout) ||
        !scratch(ctx, err, tok_b, &sgl)) {
        return false;
    }
    MetalBinding ids = out_ids, wts = out_weights;
    if (!ids.buf) {
        if (!scratch(ctx, err, kt_b, &ids_s)) return false;
        ids = MetalBinding(*ids_s);
    }
    if (!wts.buf) {
        if (!scratch(ctx, err, kt_b, &wts_s)) return false;
        wts = MetalBinding(*wts_s);
    }
    const uint32_t kt_ff = static_cast<uint32_t>(ff_b / kF);
    const uint32_t t_sh = static_cast<uint32_t>(sh_b / kF);
    return mul_mat(ctx, w.router_type, w.router, d.n_embd, d.n_expert, x, T, *logits, err) &&
           moe_router_topk(ctx, *logits, d.n_expert, T, d.k, ids, wts, err) &&
           mul_mat_id(ctx, w.gate_exps_type, w.gate_exps, d.n_embd, d.n_ff, d.n_expert, ids, d.k, x, true, T, *g,
                      err) &&
           mul_mat_id(ctx, w.up_exps_type, w.up_exps, d.n_embd, d.n_ff, d.n_expert, ids, d.k, x, true, T, *u, err) &&
           swiglu_mul(ctx, *g, *u, kt_ff, *h, err) &&
           mul_mat_id(ctx, w.down_exps_type, w.down_exps, d.n_ff, d.n_embd, d.n_expert, ids, d.k, *h, false, T,
                      *routed, err) &&
           mul_mat(ctx, w.gate_sh_type, w.gate_sh, d.n_embd, d.n_ff_sh, x, T, *sg, err) &&
           mul_mat(ctx, w.up_sh_type, w.up_sh, d.n_embd, d.n_ff_sh, x, T, *su, err) &&
           swiglu_mul(ctx, *sg, *su, t_sh, *sh, err) &&
           mul_mat(ctx, w.down_sh_type, w.down_sh, d.n_ff_sh, d.n_embd, *sh, T, *sout, err) &&
           mul_mat(ctx, w.shared_gate_inp_type, w.shared_gate_inp, d.n_embd, 1, x, T, *sgl, err) &&
           moe_combine_shared(ctx, *routed, wts, d.n_embd, d.k, T, *sout, *sgl, out, err);
}

// ---------------------------------------------------------------------------
// PLE
// ---------------------------------------------------------------------------
bool PleMetalState::init(MetalContext& ctx, const PleDims& dims, std::string* err) {
    buf_.release();
    hist_len_ = channels_ = 0;
    const uint64_t C = static_cast<uint64_t>(dims.n_embd) * dims.n_streams;
    if (C == 0 || C > kU32Max || dims.conv_kernel == 0 || dims.dilation == 0) {
        if (err) *err = "PleMetalState::init: invalid dims";
        return false;
    }
    const uint64_t hist = static_cast<uint64_t>(dims.conv_kernel - 1) * dims.dilation;
    if (hist > (1u << 20)) {
        if (err) *err = "PleMetalState::init: history too long";
        return false;
    }
    uint64_t bytes = 0;
    if (!mul3(hist == 0 ? 1 : hist, C, kF, &bytes)) {
        if (err) *err = "PleMetalState::init: size overflow";
        return false;
    }
    if (!ctx.alloc(bytes, &buf_, err)) return false;  // zero-filled: history starts at zero
    hist_len_ = static_cast<uint32_t>(hist);
    channels_ = static_cast<uint32_t>(C);
    return true;
}

void PleMetalState::reset() {
    if (buf_.valid()) std::memset(buf_.data(), 0, static_cast<size_t>(buf_.bytes()));
}

bool PleMetalState::ready_for(const PleDims& dims) const {
    return buf_.valid() && hist_len_ == dims.hist_len() && channels_ == dims.channels();
}

float PleMetalState::at(uint32_t lag, uint32_t ch) const {
    if (!buf_.valid() || lag == 0 || lag > hist_len_ || ch >= channels_) return 0.0f;
    return static_cast<const float*>(buf_.data())[static_cast<size_t>(lag - 1) * channels_ + ch];
}

bool ple_metal_forward(MetalContext& ctx, const PleDims& dims, const PleMetalWeights& w, MetalBinding hidden,
                       MetalBinding emb, uint32_t T, PleMetalState* state, MetalBinding hidden_out, std::string* err) {
    const uint32_t n = dims.n_embd, S = dims.n_streams, E = dims.emb_dim, K = dims.conv_kernel;
    if (n == 0 || S == 0 || E == 0 || K == 0 || dims.dilation == 0 || !(dims.eps > 0.0f) || T == 0) {
        return fail(ctx, err, "ple_metal_forward: invalid dims");
    }
    const uint64_t C64 = static_cast<uint64_t>(n) * S;
    if (C64 > kU32Max || static_cast<uint64_t>(K - 1) * dims.dilation > (1u << 20)) {
        return fail(ctx, err, "ple_metal_forward: dims too large");
    }
    const uint32_t C = static_cast<uint32_t>(C64);
    auto norm_len_ok = [&](uint32_t len) { return len == C || len == n; };
    if (!norm_len_ok(w.norm_key_len) || !norm_len_ok(w.norm_query_len) || !norm_len_ok(w.norm_conv_len)) {
        return fail(ctx, err, "ple_metal_forward: norm weight length is neither channels nor n_embd");
    }
    if (!state || !state->ready_for(dims)) {
        return fail(ctx, err, "ple_metal_forward: conv state not initialized for these dims");
    }
    uint64_t ct_b = 0, nt_b = 0, st_b = 0, et_b = 0, conv_b = 0;
    if (!f32_bytes(ctx, err, C, T, "ple_metal_forward", &ct_b) || !f32_bytes(ctx, err, n, T, "ple_metal_forward", &nt_b) ||
        !f32_bytes(ctx, err, S, T, "ple_metal_forward", &st_b) || !f32_bytes(ctx, err, E, T, "ple_metal_forward", &et_b) ||
        !f32_bytes(ctx, err, C, K, "ple_metal_forward", &conv_b)) {
        return false;
    }
    if (!need(ctx, err, hidden, ct_b, "ple_metal_forward", "hidden") ||
        !need(ctx, err, emb, et_b, "ple_metal_forward", "emb") ||
        !need(ctx, err, hidden_out, ct_b, "ple_metal_forward", "hidden_out") ||
        !need(ctx, err, w.conv, conv_b, "ple_metal_forward", "conv")) {
        return false;
    }
    const MetalBuffer *key = nullptr, *value = nullptr, *kn = nullptr, *qn = nullptr, *gate = nullptr,
                      *gated = nullptr, *normed = nullptr;
    if (!scratch(ctx, err, ct_b, &key) || !scratch(ctx, err, nt_b, &value) || !scratch(ctx, err, ct_b, &kn) ||
        !scratch(ctx, err, ct_b, &qn) || !scratch(ctx, err, st_b, &gate) || !scratch(ctx, err, ct_b, &gated) ||
        !scratch(ctx, err, ct_b, &normed)) {
        return false;
    }
    const uint32_t rows = static_cast<uint32_t>(st_b / kF);  // S * T
    MetalPleParams p{};
    p.n_embd = n;
    p.n_streams = S;
    p.n_tok = T;
    p.conv_kernel = K;
    p.dilation = dims.dilation;
    p.hist = state->hist_len();
    p.inv_sqrt_n = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n)));
    const uint32_t ct = static_cast<uint32_t>(ct_b / kF);
    const MetalBinding st(state->buffer());
    if (!(mul_mat(ctx, w.key_type, w.key, E, C, emb, T, *key, err) &&
          mul_mat(ctx, w.value_type, w.value, E, n, emb, T, *value, err) &&
          rms_norm(ctx, *key, w.norm_key, w.norm_key_len, n, rows, dims.eps, *kn, err) &&
          rms_norm(ctx, hidden, w.norm_query, w.norm_query_len, n, rows, dims.eps, *qn, err) &&
          ctx.encode("kernel_ple_gate", {*kn, *qn, *gate}, &p, sizeof(p), MetalGrid{rows, 1, 1},
                     MetalGrid{kMetalReduceThreads, 1, 1}, err) &&
          ctx.encode("kernel_ple_value_scale", {*value, *gate, *gated}, &p, sizeof(p),
                     MetalGrid{ceil_div(ct, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err) &&
          rms_norm(ctx, *gated, w.norm_conv, w.norm_conv_len, n, rows, dims.eps, *normed, err) &&
          ctx.encode("kernel_ple_conv", {hidden, *gated, *normed, w.conv, st, hidden_out}, &p, sizeof(p),
                     MetalGrid{ceil_div(ct, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err))) {
        return false;
    }
    if (p.hist == 0) return true;
    return ctx.encode("kernel_ple_state_update", {*normed, st}, &p, sizeof(p),
                      MetalGrid{ceil_div(C, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err);
}

}  // namespace q4m::mtl
