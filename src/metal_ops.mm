// C++ dispatch wrappers (see metal_ops.hpp for the contract).
#include "metal_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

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

// Fixed-size op temporaries: bump-allocated from the context's persistent
// scratch arena (no newBufferWithLength, no memset), falling back to a
// non-zeroed batch scratch buffer when the arena is absent or full. Every
// such temporary is fully written by a GPU dispatch before any read.
bool scratch(MetalContext& ctx, std::string* err, uint64_t bytes, MetalBinding* out) {
    if (!ctx.alloc_arena_scratch(bytes, out, err)) {
        ctx.poison_batch(err ? *err : std::string("scratch allocation failed"));
        return false;
    }
    return true;
}

// Variable-size batch buffers (QSA indexer scores / mask, whose size depends
// on pos0 + T) share two batch slots, outside the arena.
bool batch_scratch(MetalContext& ctx, uint32_t slot, std::string* err, uint64_t bytes, const MetalBuffer** out) {
    if (!ctx.alloc_reusable_batch_scratch(slot, bytes, out, err)) {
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
    p.split = metal_mat_split(in_dim);
    const MetalGrid tg{kMetalMatSimdGroups * kMetalSimdWidth, 1, 1};
    // Kernel choice: (type, in_dim, T == 1) only (metal_shaders.hpp), with
    // Slice 10's opt-in small-batch hint routing MmSg -> Mm for T <= 17 bursts.
    MetalMatKernel mk = metal_mat_kernel(wtype, in_dim, T == 1);
    if (mk == MetalMatKernel::MmSg && ctx.prefer_small_mm()) mk = MetalMatKernel::Mm;
    switch (mk) {
        case MetalMatKernel::MvK256:
            return ctx.encode(std::string("mul_mv_k256_") + sfx, {W, x, y}, &p, sizeof(p),
                              MetalGrid{ceil_div(out_dim, kMetalMatSimdGroups * kMetalK256Rows), 1, 1}, tg, err);
        case MetalMatKernel::MmK256:
            return ctx.encode(std::string("mul_mm_k256_") + sfx, {W, x, y}, &p, sizeof(p),
                              MetalGrid{ceil_div(out_dim, kMetalMatSimdGroups * kMetalK256Rows),
                                        ceil_div(T, kMetalK256TokTile), 1},
                              tg, err);
        case MetalMatKernel::MvS8:
            return ctx.encode(std::string("mul_mv_s8_") + sfx, {W, x, y}, &p, sizeof(p),
                              MetalGrid{ceil_div(out_dim, kMetalS8Rows), 1, 1},
                              MetalGrid{kMetalS8SimdGroups * kMetalSimdWidth, 1, 1}, err);
        case MetalMatKernel::MmSg:
            return ctx.encode(std::string("mul_mm_sg_") + sfx, {W, x, y}, &p, sizeof(p),
                              MetalGrid{ceil_div(out_dim, kMetalSgBm), ceil_div(T, kMetalSgBn), 1}, tg, err);
        case MetalMatKernel::Mv:  // decode GEMV (Slice 5)
            return ctx.encode(std::string("mul_mv_") + sfx, {W, x, y}, &p, sizeof(p),
                              MetalGrid{ceil_div(out_dim, kMetalMvRowsPerTG / p.split), 1, 1}, tg, err);
        case MetalMatKernel::Mm:
            break;
    }
    return ctx.encode(std::string("mul_mm_") + sfx, {W, x, y}, &p, sizeof(p),
                      MetalGrid{ceil_div(out_dim, kMetalMmRowsPerTG / p.split), ceil_div(T, kMetalMatTokTile), 1}, tg,
                      err);
}

namespace {
struct MoeGroup {
    MetalBinding pairs, tiles, meta;
    uint32_t max_tiles = 0;
};

bool group_pairs(MetalContext& ctx, MetalBinding ids, uint32_t pairs, uint32_t experts, MoeGroup& group,
                 std::string* err) {
    if (!scratch(ctx, err, moe_group_bytes(pairs, experts), &group.tiles)) return false;
    group.max_tiles = static_cast<uint32_t>(moe_max_tiles(pairs, experts));
    group.pairs = group.tiles.at(group.max_tiles * sizeof(MoeTileDesc));
    group.meta = group.pairs.at(pairs * sizeof(uint32_t));
    const uint32_t p[] = {pairs, experts};
    return ctx.encode("kernel_moe_group_pairs", {ids, group.pairs, group.tiles, group.meta}, p, sizeof(p),
                      {1}, {256}, err);
}

bool indexed_mm(const MoeGroup* prepared, MetalContext& ctx, GGMLType wtype, MetalBinding W,
                uint32_t in_dim, uint32_t out_dim, uint32_t n_expert,
                MetalBinding ids, uint32_t k, MetalBinding x, bool broadcast_x, uint32_t T, MetalBinding y,
                std::string* err, bool paired = false) {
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
        !mul3(in_dim, broadcast_x ? T : pairs, kF, &x_bytes) ||
        !mul3(paired ? out_dim / 2 : out_dim, pairs, kF, &y_bytes)) {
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
    p.split = metal_mat_split(in_dim);
    const MetalGrid tg{kMetalMatSimdGroups * kMetalSimdWidth, 1, 1};
    if (paired) {
        // W and the grid still cover both halves. Only the output stride
        // shrinks. The TT=1 specialization ignores the two tile bindings.
        p.out_dim = out_dim / 2;
        return ctx.encode(std::string("pair_mv_") + sfx, {W, x, y, ids, ids, ids}, &p, sizeof(p),
                          {ceil_div(out_dim, kMetalMvRowsPerTG / p.split), k}, tg, err);
    }
    MoeGroup local;
    if (!prepared && T >= kMoeGroupMinT && n_expert <= kMetalRouterMaxExperts) {
        if (!group_pairs(ctx, ids, static_cast<uint32_t>(pairs), n_expert, local, err)) return false;
        prepared = &local;
    }
    if (prepared && T >= kMoeSgMinT && out_dim >= 16 &&
        metal_mat_kernel(wtype, in_dim, false) == MetalMatKernel::MmSg) {
        return ctx.encode(std::string("mul_mm_id_sg_") + sfx,
                          {W, x, y, prepared->pairs, prepared->tiles, prepared->meta}, &p, sizeof(p),
                          {ceil_div(out_dim, kMoeSgRows), prepared->max_tiles}, {kMoeSgThreads}, err);
    }
    if (prepared) {
        return ctx.encode(std::string("mul_mm_id_grp_") + sfx,
                          {W, x, y, prepared->pairs, prepared->tiles, prepared->meta}, &p, sizeof(p),
                          {ceil_div(out_dim, kMetalMmRowsPerTG / p.split), prepared->max_tiles}, tg, err);
    }
    if (T == 1) {  // decode: k pairs, 4 rows per SIMD-group
        return ctx.encode(std::string("mul_mv_id_") + sfx, {W, x, y, ids}, &p, sizeof(p),
                          MetalGrid{ceil_div(out_dim, kMetalMvRowsPerTG / p.split), static_cast<uint32_t>(pairs), 1},
                          tg, err);
    }
    return ctx.encode(std::string("mul_mm_id_") + sfx, {W, x, y, ids}, &p, sizeof(p),
                      MetalGrid{ceil_div(out_dim, kMetalMmRowsPerTG / p.split), static_cast<uint32_t>(pairs), 1}, tg,
                      err);
}

}  // namespace

bool mul_mat_id(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t in_dim, uint32_t out_dim, uint32_t n_expert,
                MetalBinding ids, uint32_t k, MetalBinding x, bool broadcast_x, uint32_t T, MetalBinding y,
                std::string* err) {
    return indexed_mm(nullptr, ctx, wtype, W, in_dim, out_dim, n_expert, ids, k, x, broadcast_x, T, y, err);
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

namespace {

bool swiglu_split(MetalContext& ctx, MetalBinding x, uint32_t n, uint32_t n_rows, MetalBinding y, std::string* err) {
    uint64_t in_b = 0, out_b = 0;
    if (n == 0 || n_rows == 0) return fail(ctx, err, "swiglu_split: invalid dims");
    if (!f32_bytes(ctx, err, static_cast<uint64_t>(n) * 2, n_rows, "swiglu_split", &in_b) ||
        !f32_bytes(ctx, err, n, n_rows, "swiglu_split", &out_b)) {
        return false;
    }
    if (!need(ctx, err, x, in_b, "swiglu_split", "x") || !need(ctx, err, y, out_b, "swiglu_split", "y")) return false;
    const MetalSplitParams p{n, n_rows, 0, 0};
    return ctx.encode("kernel_swiglu_split", {x, y}, &p, sizeof(p),
                      MetalGrid{ceil_div(out_b / kF, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err);
}

bool moe_combine_routed(MetalContext& ctx, MetalBinding routed_out, MetalBinding weights, uint32_t n_embd, uint32_t k,
                        uint32_t T, MetalBinding out, std::string* err) {
    if (n_embd == 0 || k == 0 || T == 0) return fail(ctx, err, "moe_combine_routed: invalid dims");
    uint64_t r_bytes = 0, w_bytes = 0, o_bytes = 0;
    if (!f32_bytes(ctx, err, static_cast<uint64_t>(n_embd) * k, T, "moe_combine_routed", &r_bytes) ||
        !f32_bytes(ctx, err, k, T, "moe_combine_routed", &w_bytes) ||
        !f32_bytes(ctx, err, n_embd, T, "moe_combine_routed", &o_bytes)) {
        return false;
    }
    if (!need(ctx, err, routed_out, r_bytes, "moe_combine_routed", "routed_out") ||
        !need(ctx, err, weights, w_bytes, "moe_combine_routed", "weights") ||
        !need(ctx, err, out, o_bytes, "moe_combine_routed", "out")) {
        return false;
    }
    const MetalCombineParams p{n_embd, k, T, 0};
    return ctx.encode("kernel_moe_combine_routed", {routed_out, weights, out}, &p, sizeof(p),
                      MetalGrid{ceil_div(o_bytes / kF, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1},
                      err);
}

}  // namespace

bool moe_ffn_forward(MetalContext& ctx, const MoeDims& d, const MoeWeights& w, MetalBinding x, uint32_t T,
                     MetalBinding out, std::string* err, MetalBinding out_ids, MetalBinding out_weights) {
    if (d.n_embd == 0 || d.n_expert == 0 || d.k == 0 || d.n_ff == 0 || T == 0) {
        return fail(ctx, err, "moe_ffn_forward: invalid dims");
    }
    const bool merged = w.gate_up_exps.buf != nullptr;
    // Decode won on both measured formats. Keep verification and grouped
    // prefill separate: the paired epilogue did not win consistently there.
    const bool paired = merged && T == 1 && d.n_embd == 2048 && d.n_ff == 512 && d.k == 8 &&
                        (w.gate_up_exps_type == GGMLType::Q4_K || w.gate_up_exps_type == GGMLType::Q6_K);
    const bool shared = d.n_ff_sh != 0;
    uint64_t logit_b = 0, kt_b = 0, ff_b = 0, ff2_b = 0, routed_b = 0, sh_b = 0, emb_b = 0, tok_b = 0;
    if (!f32_bytes(ctx, err, d.n_expert, T, "moe_ffn_forward", &logit_b) ||
        !f32_bytes(ctx, err, d.k, T, "moe_ffn_forward", &kt_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(d.n_ff) * d.k, T, "moe_ffn_forward", &ff_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(d.n_ff) * 2 * d.k, T, "moe_ffn_forward", &ff2_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(d.n_embd) * d.k, T, "moe_ffn_forward", &routed_b) ||
        !f32_bytes(ctx, err, d.n_embd, T, "moe_ffn_forward", &emb_b) ||
        !f32_bytes(ctx, err, 1, T, "moe_ffn_forward", &tok_b)) {
        return false;
    }
    if (shared && !f32_bytes(ctx, err, d.n_ff_sh, T, "moe_ffn_forward", &sh_b)) return false;
    MetalBinding logits, g, u, gu, h, routed, sg, su, sh, sout, sgl;
    if (!scratch(ctx, err, logit_b, &logits) || !scratch(ctx, err, ff_b, &h) ||
        !scratch(ctx, err, routed_b, &routed)) {
        return false;
    }
    if (merged) {
        if (!paired && !scratch(ctx, err, ff2_b, &gu)) return false;
    } else if (!scratch(ctx, err, ff_b, &g) || !scratch(ctx, err, ff_b, &u)) {
        return false;
    }
    if (shared && (!scratch(ctx, err, sh_b, &sg) || !scratch(ctx, err, sh_b, &su) || !scratch(ctx, err, sh_b, &sh) ||
                   !scratch(ctx, err, emb_b, &sout) || !scratch(ctx, err, tok_b, &sgl))) {
        return false;
    }
    MetalBinding ids = out_ids, wts = out_weights;
    if (!ids.buf && !scratch(ctx, err, kt_b, &ids)) return false;
    if (!wts.buf && !scratch(ctx, err, kt_b, &wts)) return false;
    const uint32_t kt_ff = static_cast<uint32_t>(ff_b / kF);
    if (!(mul_mat(ctx, w.router_type, w.router, d.n_embd, d.n_expert, x, T, logits, err) &&
          moe_router_topk(ctx, logits, d.n_expert, T, d.k, ids, wts, err))) {
        return false;
    }
    MoeGroup group;
    if (T >= kMoeGroupMinT && !group_pairs(ctx, ids, d.k * T, d.n_expert, group, err)) return false;
    auto project = [&](GGMLType type, MetalBinding weight, uint32_t in, uint32_t rows,
                       MetalBinding input, bool broadcast, MetalBinding output) {
        return indexed_mm(group.max_tiles ? &group : nullptr, ctx, type, weight, in, rows, d.n_expert,
                          ids, d.k, input, broadcast, T, output, err);
    };
    if (paired) {
        if (!indexed_mm(nullptr, ctx, w.gate_up_exps_type, w.gate_up_exps, d.n_embd, 2 * d.n_ff, d.n_expert,
                        ids, d.k, x, true, T, h, err, true)) return false;
    } else if (merged) {
        if (!project(w.gate_up_exps_type, w.gate_up_exps, d.n_embd, 2 * d.n_ff, x, true, gu) ||
            !swiglu_split(ctx, gu, d.n_ff, d.k * T, h, err)) return false;
    } else if (!project(w.gate_exps_type, w.gate_exps, d.n_embd, d.n_ff, x, true, g) ||
               !project(w.up_exps_type, w.up_exps, d.n_embd, d.n_ff, x, true, u) ||
               !swiglu_mul(ctx, g, u, kt_ff, h, err)) {
        return false;
    }
    if (!project(w.down_exps_type, w.down_exps, d.n_ff, d.n_embd, h, false, routed)) return false;
    if (!shared) return moe_combine_routed(ctx, routed, wts, d.n_embd, d.k, T, out, err);
    const uint32_t t_sh = static_cast<uint32_t>(sh_b / kF);
    return mul_mat(ctx, w.gate_sh_type, w.gate_sh, d.n_embd, d.n_ff_sh, x, T, sg, err) &&
           mul_mat(ctx, w.up_sh_type, w.up_sh, d.n_embd, d.n_ff_sh, x, T, su, err) &&
           swiglu_mul(ctx, sg, su, t_sh, sh, err) &&
           mul_mat(ctx, w.down_sh_type, w.down_sh, d.n_ff_sh, d.n_embd, sh, T, sout, err) &&
           mul_mat(ctx, w.shared_gate_inp_type, w.shared_gate_inp, d.n_embd, 1, x, T, sgl, err) &&
           moe_combine_shared(ctx, routed, wts, d.n_embd, d.k, T, sout, sgl, out, err);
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
                       MetalBinding emb, uint32_t T, PleMetalState* state, MetalBinding hidden_out, std::string* err,
                       MetalBinding snap) {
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
    const bool take_snap = snap.buf != nullptr && T >= 2 && state->hist_len() > 0;
    if (take_snap) {
        uint64_t sb = 0;
        if (C64 * (T - 1) > kU32Max || !mul3(static_cast<uint64_t>(T - 1) * state->hist_len(), C64, kF, &sb)) {
            return fail(ctx, err, "ple_metal_forward: snapshot size overflow");
        }
        if (!need(ctx, err, snap, sb, "ple_metal_forward", "snap")) return false;
    }
    MetalBinding key, value, kn, qn, gate, gated, normed;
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
    if (!(mul_mat(ctx, w.key_type, w.key, E, C, emb, T, key, err) &&
          mul_mat(ctx, w.value_type, w.value, E, n, emb, T, value, err) &&
          rms_norm(ctx, key, w.norm_key, w.norm_key_len, n, rows, dims.eps, kn, err) &&
          rms_norm(ctx, hidden, w.norm_query, w.norm_query_len, n, rows, dims.eps, qn, err) &&
          ctx.encode("kernel_ple_gate", {kn, qn, gate}, &p, sizeof(p), MetalGrid{rows, 1, 1},
                     MetalGrid{kMetalReduceThreads, 1, 1}, err) &&
          ctx.encode("kernel_ple_value_scale", {value, gate, gated}, &p, sizeof(p),
                     MetalGrid{ceil_div(ct, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err) &&
          rms_norm(ctx, gated, w.norm_conv, w.norm_conv_len, n, rows, dims.eps, normed, err) &&
          ctx.encode("kernel_ple_conv", {hidden, gated, normed, w.conv, st, hidden_out}, &p, sizeof(p),
                     MetalGrid{ceil_div(ct, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err))) {
        return false;
    }
    if (p.hist == 0) return true;
    // Slice 10: intermediate histories, read from the not-yet-rolled state.
    if (take_snap && !ctx.encode("kernel_ple_conv_state_snap", {normed, st, snap}, &p, sizeof(p),
                                 MetalGrid{ceil_div(static_cast<uint64_t>(C) * (T - 1), kMetalEltThreads), 1, 1},
                                 MetalGrid{kMetalEltThreads, 1, 1}, err)) {
        return false;
    }
    return ctx.encode("kernel_ple_state_update", {normed, st}, &p, sizeof(p),
                      MetalGrid{ceil_div(C, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err);
}

// ===========================================================================
// Slice 3 forward pass
// ===========================================================================
namespace {

bool mat_need(MetalContext& ctx, std::string* err, const MatW& m, uint32_t in, uint32_t out, const char* op,
              const char* what) {
    if (!m.bound()) return fail(ctx, err, std::string(op) + ": weight '" + what + "' is not bound");
    if (!mul_mat_supported(m.type)) {
        return fail(ctx, err, std::string(op) + ": weight '" + what + "' has unsupported type " + ggml_type_name(m.type));
    }
    uint64_t rb = 0, bytes = 0;
    if (!ggml_row_bytes(m.type, in, &rb) || !checked_mul_u64(rb, out, &bytes)) {
        return fail(ctx, err, std::string(op) + ": weight '" + what + "' has an invalid shape for its type");
    }
    return need(ctx, err, m.w, bytes, op, what);
}

bool fp32_need(MetalContext& ctx, std::string* err, const MetalBinding& b, uint64_t n, const char* op, const char* what) {
    return need(ctx, err, b, n * kF, op, what);
}

// Inverse RoPE frequencies freq[i] = base^(-2 i / n_rot), i < n_rot / 2, in FP64 rounded once.
std::vector<float> rope_inv_freq(float base, uint32_t n_rot) {
    std::vector<float> f(std::max<uint32_t>(1, n_rot / 2), 0.0f);
    for (uint32_t i = 0; i < n_rot / 2; ++i) {
        f[i] = static_cast<float>(std::pow(static_cast<double>(base), -2.0 * i / static_cast<double>(n_rot)));
    }
    return f;
}

struct HeadJob {
    uint32_t n_heads, dim, n_rot, n_tok, pos0, pos_step, pool;
    bool has_norm;
    uint32_t src_tok_stride, src_head_stride, src_off, dst_tok_stride, dst_head_stride;
    float eps;
};

// Validated launch of kernel_head_norm_rope (all extents checked on the host).
bool head_norm_rope(MetalContext& ctx, const HeadJob& j, MetalBinding src, MetalBinding w, MetalBinding freq,
                    MetalBinding dst, std::string* err) {
    const char* op = "head_norm_rope";
    if (j.n_heads == 0 || j.dim == 0 || j.dim > kMetalHeadMaxDim || j.n_tok == 0 || j.pool == 0 || j.n_rot > j.dim ||
        (j.n_rot & 1u) != 0) {
        return fail(ctx, err, "head_norm_rope: invalid dims");
    }
    // Highest element index read / written (+1), in 64-bit.
    const uint64_t src_rows = static_cast<uint64_t>(j.n_tok) * j.pool;
    const uint64_t src_end = (src_rows - 1) * j.src_tok_stride + static_cast<uint64_t>(j.n_heads - 1) * j.src_head_stride +
                             j.src_off + j.dim;
    const uint64_t dst_end = static_cast<uint64_t>(j.n_tok - 1) * j.dst_tok_stride +
                             static_cast<uint64_t>(j.n_heads - 1) * j.dst_head_stride + j.dim;
    const uint64_t last_pos = j.pos0 + static_cast<uint64_t>(j.n_tok - 1) * j.pos_step;
    if (last_pos > (1ull << 24)) return fail(ctx, err, "head_norm_rope: position exceeds 2^24 (FP32 exact range)");
    if (!fp32_need(ctx, err, src, src_end, op, "src") || !fp32_need(ctx, err, dst, dst_end, op, "dst") ||
        !fp32_need(ctx, err, freq, std::max<uint32_t>(1, j.n_rot / 2), op, "freq") ||
        (j.has_norm && !fp32_need(ctx, err, w, j.dim, op, "norm"))) {
        return false;
    }
    MetalHeadParams p{};
    p.n_heads = j.n_heads;
    p.dim = j.dim;
    p.n_rot = j.n_rot;
    p.n_tok = j.n_tok;
    p.pos0 = j.pos0;
    p.pos_step = j.pos_step;
    p.pool = j.pool;
    p.has_norm = j.has_norm ? 1u : 0u;
    p.src_tok_stride = j.src_tok_stride;
    p.src_head_stride = j.src_head_stride;
    p.src_off = j.src_off;
    p.dst_tok_stride = j.dst_tok_stride;
    p.dst_head_stride = j.dst_head_stride;
    p.eps = j.eps;
    const MetalBinding wb = j.has_norm ? w : freq;  // any valid buffer when unused
    return ctx.encode("kernel_head_norm_rope", {src, wb, freq, dst}, &p, sizeof(p), MetalGrid{j.n_heads, j.n_tok, 1},
                      MetalGrid{kMetalHeadThreads, 1, 1}, err);
}

}  // namespace

bool get_rows(MetalContext& ctx, GGMLType wtype, MetalBinding W, uint32_t n_embd, uint32_t n_vocab, MetalBinding ids,
              uint32_t T, uint32_t n_rep, MetalBinding out, std::string* err) {
    const char* sfx = metal_type_suffix(wtype);
    if (!sfx) return fail(ctx, err, std::string("get_rows: unsupported weight type ") + ggml_type_name(wtype));
    if (n_embd == 0 || n_vocab == 0 || T == 0 || n_rep == 0 || n_embd > kU32Max - kMetalChunkElems) {
        return fail(ctx, err, "get_rows: invalid dims");
    }
    uint64_t rb = 0, w_bytes = 0, o_bytes = 0;
    if (!ggml_row_bytes(wtype, n_embd, &rb) || !checked_mul_u64(rb, n_vocab, &w_bytes)) {
        return fail(ctx, err, "get_rows: n_embd is not a whole number of blocks");
    }
    if (!f32_bytes(ctx, err, static_cast<uint64_t>(n_embd) * n_rep, T, "get_rows", &o_bytes)) return false;
    if (!need(ctx, err, W, w_bytes, "get_rows", "W") || !need(ctx, err, ids, static_cast<uint64_t>(T) * 4, "get_rows", "ids") ||
        !need(ctx, err, out, o_bytes, "get_rows", "out")) {
        return false;
    }
    MetalGetRowsParams p{};
    p.row_bytes = rb;
    p.n_embd = n_embd;
    p.n_tok = T;
    p.n_rep = n_rep;
    p.n_chunks = ceil_div(n_embd, kMetalChunkElems);
    p.n_vocab = n_vocab;
    return ctx.encode(std::string("get_rows_") + sfx, {W, ids, out}, &p, sizeof(p),
                      MetalGrid{ceil_div(p.n_chunks, kMetalSimdWidth), T, 1}, MetalGrid{kMetalSimdWidth, 1, 1}, err);
}

bool slice_cols(MetalContext& ctx, MetalBinding src, uint32_t src_stride, uint32_t src_off, uint32_t n_cols, uint32_t T,
                MetalBinding dst, uint32_t dst_stride, uint32_t dst_off, std::string* err) {
    if (n_cols == 0 || T == 0) return fail(ctx, err, "slice_cols: invalid dims");
    if (static_cast<uint64_t>(src_off) + n_cols > src_stride || static_cast<uint64_t>(dst_off) + n_cols > dst_stride) {
        return fail(ctx, err, "slice_cols: column range exceeds the row stride");
    }
    uint64_t n = 0, s_b = 0, d_b = 0;
    if (!f32_bytes(ctx, err, n_cols, T, "slice_cols", &n) || !f32_bytes(ctx, err, src_stride, T, "slice_cols", &s_b) ||
        !f32_bytes(ctx, err, dst_stride, T, "slice_cols", &d_b)) {
        return false;
    }
    // Last row only needs off + n_cols elements.
    const uint64_t s_need = (static_cast<uint64_t>(T - 1) * src_stride + src_off + n_cols) * kF;
    const uint64_t d_need = (static_cast<uint64_t>(T - 1) * dst_stride + dst_off + n_cols) * kF;
    if (!need(ctx, err, src, s_need, "slice_cols", "src") || !need(ctx, err, dst, d_need, "slice_cols", "dst")) {
        return false;
    }
    const MetalSliceParams p{n_cols, T, src_stride, src_off, dst_stride, dst_off, 0, 0};
    return ctx.encode("kernel_slice_cols", {src, dst}, &p, sizeof(p), MetalGrid{ceil_div(n / kF, kMetalEltThreads), 1, 1},
                      MetalGrid{kMetalEltThreads, 1, 1}, err);
}

bool sigmoid_mul(MetalContext& ctx, MetalBinding a, MetalBinding b, uint32_t n, MetalBinding y, std::string* err) {
    if (n == 0) return fail(ctx, err, "sigmoid_mul: n must be > 0");
    if (!need(ctx, err, a, n * kF, "sigmoid_mul", "a") || !need(ctx, err, b, n * kF, "sigmoid_mul", "b") ||
        !need(ctx, err, y, n * kF, "sigmoid_mul", "y")) {
        return false;
    }
    return elementwise(ctx, "kernel_sigmoid_mul", {a, b, y}, n, 0.0f, err);
}

bool hc_mix(MetalContext& ctx, const HcDims& d, const HcMixWeights& w, MetalBinding x, uint32_t T,
            MetalBinding out_mixed, MetalBinding out_inject, std::string* err) {
    const char* op = "hc_mix";
    if (d.n_embd == 0 || d.hc == 0 || d.lowrank == 0 || T == 0) return fail(ctx, err, "hc_mix: invalid dims");
    const uint64_t HD64 = static_cast<uint64_t>(d.n_embd) * d.hc;
    if (HD64 > kU32Max || static_cast<uint64_t>(d.lowrank) + d.hc > kU32Max) return fail(ctx, err, "hc_mix: dims too large");
    const uint32_t HD = static_cast<uint32_t>(HD64), lr = d.lowrank, hc = d.hc;
    const bool merged = w.down_inject.bound();
    const bool want_inj = out_inject.buf != nullptr;
    uint64_t hd_b = 0, lr_b = 0, mix_b = 0, inj_b = 0, di_b = 0;
    if (!f32_bytes(ctx, err, HD, T, op, &hd_b) || !f32_bytes(ctx, err, lr, T, op, &lr_b) ||
        !f32_bytes(ctx, err, d.n_embd, T, op, &mix_b) || !f32_bytes(ctx, err, hc, T, op, &inj_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(lr) + hc, T, op, &di_b)) {
        return false;
    }
    if (!need(ctx, err, x, hd_b, op, "x") || !need(ctx, err, out_mixed, mix_b, op, "out_mixed") ||
        (want_inj && !need(ctx, err, out_inject, inj_b, op, "out_inject"))) {
        return false;
    }
    if (!mat_need(ctx, err, w.up, lr, HD, op, "up")) return false;
    if (merged) {
        if (!mat_need(ctx, err, w.down_inject, HD, lr + hc, op, "down_inject")) return false;
    } else {
        if (!mat_need(ctx, err, w.down, HD, lr, op, "down")) return false;
        if (want_inj && !mat_need(ctx, err, w.inject, HD, hc, op, "inject")) return false;
    }
    MetalBinding xn, lo, gate, di;
    if (!scratch(ctx, err, hd_b, &xn) || !scratch(ctx, err, lr_b, &lo) || !scratch(ctx, err, hd_b, &gate)) return false;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (!hc_grouped_rms_norm(ctx, x, w.norm, w.norm_len, d.n_embd, hc, T, d.eps, xn, err)) return false;
    if (merged) {
        if (!scratch(ctx, err, di_b, &di)) return false;
        const MetalHcPostParams p{lr, hc, T, uint32_t(want_inj), inv_hc};
        if (!mul_mat(ctx, w.down_inject.type, w.down_inject.w, HD, lr + hc, xn, T, di, err) ||
            !ctx.encode("kernel_hc_post_proj", {di, lo, want_inj ? out_inject : lo}, &p, sizeof(p),
                        MetalGrid{ceil_div(di_b / kF, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err))
            return false;
    } else {
        if (!mul_mat(ctx, w.down.type, w.down.w, HD, lr, xn, T, lo, err)) return false;
        if (want_inj && !(mul_mat(ctx, w.inject.type, w.inject.w, HD, hc, xn, T, out_inject, err) &&
                          scale(ctx, out_inject, inv_hc, hc * T, out_inject, err))) {
            return false;
        }
        const uint32_t lrT = static_cast<uint32_t>(lr_b / kF);
        if (!scale(ctx, lo, inv_hc, lrT, lo, err) || !silu(ctx, lo, lrT, lo, err)) return false;
    }
    return mul_mat(ctx, w.up.type, w.up.w, lr, HD, lo, T, gate, err) &&
           hc_pre_mix(ctx, xn, gate, d.n_embd, hc, T, out_mixed, err);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet
// ---------------------------------------------------------------------------
bool GdnDims::valid(std::string* err) const {
    auto bad = [&](const char* m) {
        if (err) *err = std::string("gdn: ") + m;
        return false;
    };
    if (n_embd == 0 || n_k_heads == 0 || n_v_heads == 0 || head_k_dim == 0 || head_v_dim == 0 || conv_kernel == 0) {
        return bad("all dims must be > 0");
    }
    if (head_k_dim > kMetalGdnMaxKeyDim) return bad("head_k_dim exceeds 256");
    if (conv_kernel > 64) return bad("conv_kernel exceeds 64");
    if (!(eps > 0.0f) || !std::isfinite(eps)) return bad("eps must be finite and > 0");
    const uint64_t kd = static_cast<uint64_t>(n_k_heads) * head_k_dim, vd = static_cast<uint64_t>(n_v_heads) * head_v_dim;
    if (2 * kd + 2 * vd > (1u << 28) || static_cast<uint64_t>(n_v_heads) * head_v_dim * head_k_dim > (1u << 30)) {
        return bad("dims too large");
    }
    return true;
}

bool GdnState::init(MetalContext& ctx, const GdnDims& d, std::string* err) {
    release();
    if (!d.valid(err)) return false;
    const uint32_t C = d.conv_dim(), hist = d.conv_kernel - 1;
    const uint64_t ssm = static_cast<uint64_t>(d.n_v_heads) * d.head_v_dim * d.head_k_dim;
    if (!ctx.alloc(static_cast<uint64_t>(std::max<uint32_t>(hist, 1)) * C * kF, &conv_, err) ||
        !ctx.alloc(ssm * kF, &ssm_, err)) {
        release();
        return false;
    }
    conv_dim_ = C;
    hist_ = hist;
    ssm_elems_ = static_cast<uint32_t>(ssm);
    return true;
}

void GdnState::reset() {
    if (conv_.valid()) std::memset(conv_.data(), 0, static_cast<size_t>(conv_.bytes()));
    if (ssm_.valid()) std::memset(ssm_.data(), 0, static_cast<size_t>(ssm_.bytes()));
}

void GdnState::release() {
    conv_.release();
    ssm_.release();
    conv_dim_ = hist_ = ssm_elems_ = 0;
}

bool GdnState::ready_for(const GdnDims& d) const {
    return conv_.valid() && ssm_.valid() && conv_dim_ == d.conv_dim() && hist_ == d.conv_kernel - 1 &&
           static_cast<uint64_t>(ssm_elems_) == static_cast<uint64_t>(d.n_v_heads) * d.head_v_dim * d.head_k_dim;
}

bool gdn_forward(MetalContext& ctx, const GdnDims& d, const GdnWeights& w, MetalBinding x, uint32_t T, GdnState* state,
                 MetalBinding out, std::string* err, const GdnSnap* snap) {
    const char* op = "gdn_forward";
    std::string verr;
    if (!d.valid(&verr)) return fail(ctx, err, verr);
    if (T == 0) return fail(ctx, err, "gdn_forward: T must be > 0");
    if (!state || !state->ready_for(d)) return fail(ctx, err, "gdn_forward: state not initialized for these dims");
    const uint32_t C = d.conv_dim(), VD = d.value_dim(), KD = d.key_dim(), H = d.n_v_heads, K = d.conv_kernel;
    const bool merged_qkv = w.qkv_gate.bound(), merged_ba = w.beta_alpha.bound();
    uint64_t x_b = 0, proj_b = 0, c_b = 0, vd_b = 0, h_b = 0, ba_b = 0;
    if (!f32_bytes(ctx, err, d.n_embd, T, op, &x_b) || !f32_bytes(ctx, err, static_cast<uint64_t>(C) + VD, T, op, &proj_b) ||
        !f32_bytes(ctx, err, C, T, op, &c_b) || !f32_bytes(ctx, err, VD, T, op, &vd_b) ||
        !f32_bytes(ctx, err, H, T, op, &h_b) || !f32_bytes(ctx, err, 2ull * H, T, op, &ba_b)) {
        return false;
    }
    if (!need(ctx, err, x, x_b, op, "x") || !need(ctx, err, out, x_b, op, "out") ||
        !fp32_need(ctx, err, w.conv, static_cast<uint64_t>(C) * K, op, "conv") ||
        !fp32_need(ctx, err, w.dt_bias, H, op, "dt_bias") || !fp32_need(ctx, err, w.ssm_a, H, op, "ssm_a") ||
        !fp32_need(ctx, err, w.norm, d.head_v_dim, op, "norm") || !mat_need(ctx, err, w.out, VD, d.n_embd, op, "out")) {
        return false;
    }
    if (merged_qkv) {
        if (!mat_need(ctx, err, w.qkv_gate, d.n_embd, C + VD, op, "qkv_gate")) return false;
    } else if (!mat_need(ctx, err, w.qkv, d.n_embd, C, op, "qkv") || !mat_need(ctx, err, w.gate, d.n_embd, VD, op, "gate")) {
        return false;
    }
    if (merged_ba) {
        if (!mat_need(ctx, err, w.beta_alpha, d.n_embd, 2 * H, op, "beta_alpha")) return false;
    } else if (!mat_need(ctx, err, w.beta, d.n_embd, H, op, "beta") ||
               !mat_need(ctx, err, w.alpha, d.n_embd, H, op, "alpha")) {
        return false;
    }
    // Slice 10 per-step snapshots (T >= 2 only: a single token has no
    // intermediate state).
    const bool take_snap = snap != nullptr && T >= 2;
    const uint64_t ssm_elems = static_cast<uint64_t>(H) * d.head_v_dim * d.head_k_dim;
    if (take_snap) {
        uint64_t ssm_b = 0, conv_b = 0;
        if (static_cast<uint64_t>(C) * (T - 1) > kU32Max || !mul3(ssm_elems, T - 1, kF, &ssm_b) ||
            !mul3(static_cast<uint64_t>(K - 1) * C, T - 1, kF, &conv_b)) {
            return fail(ctx, err, "gdn_forward: snapshot size overflow");
        }
        if (!need(ctx, err, snap->ssm, ssm_b, op, "snap.ssm") ||
            (K > 1 && !need(ctx, err, snap->conv, conv_b, op, "snap.conv"))) {
            return false;
        }
    }
    MetalBinding proj, z, ba, ar, beta, g, conv_out, o;
    if (!scratch(ctx, err, merged_qkv ? proj_b : c_b, &proj) || !scratch(ctx, err, vd_b, &z) ||
        !scratch(ctx, err, merged_ba ? ba_b : h_b, &ba) || !scratch(ctx, err, h_b, &beta) ||
        !scratch(ctx, err, h_b, &g) || !scratch(ctx, err, c_b, &conv_out) || !scratch(ctx, err, vd_b, &o)) {
        return false;
    }
    if (!merged_ba && !scratch(ctx, err, h_b, &ar)) return false;
    uint32_t src_stride = C;
    if (merged_qkv) {
        src_stride = C + VD;
        if (!(mul_mat(ctx, w.qkv_gate.type, w.qkv_gate.w, d.n_embd, C + VD, x, T, proj, err) &&
              slice_cols(ctx, proj, C + VD, C, VD, T, z, VD, 0, err))) {
            return false;
        }
    } else if (!(mul_mat(ctx, w.qkv.type, w.qkv.w, d.n_embd, C, x, T, proj, err) &&
                 mul_mat(ctx, w.gate.type, w.gate.w, d.n_embd, VD, x, T, z, err))) {
        return false;
    }
    MetalGdnGateParams gp{};
    gp.n_heads = H;
    gp.n_tok = T;
    MetalBinding bsrc(ba), asrc(ba);
    if (merged_ba) {
        if (!mul_mat(ctx, w.beta_alpha.type, w.beta_alpha.w, d.n_embd, 2 * H, x, T, ba, err)) return false;
        gp.beta_stride = gp.alpha_stride = 2 * H;
        gp.beta_off = 0;
        gp.alpha_off = H;
    } else {
        if (!(mul_mat(ctx, w.beta.type, w.beta.w, d.n_embd, H, x, T, ba, err) &&
              mul_mat(ctx, w.alpha.type, w.alpha.w, d.n_embd, H, x, T, ar, err))) {
            return false;
        }
        asrc = MetalBinding(ar);
        gp.beta_stride = gp.alpha_stride = H;
    }
    if (!ctx.encode("kernel_gdn_gates", {bsrc, asrc, w.dt_bias, w.ssm_a, beta, g}, &gp, sizeof(gp),
                    MetalGrid{ceil_div(h_b / kF, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err)) {
        return false;
    }
    MetalConvParams cp{};
    cp.channels = C;
    cp.n_tok = T;
    cp.taps = K;
    cp.hist = K - 1;
    cp.src_stride = src_stride;
    cp.src_off = 0;
    const MetalBinding cst(state->conv());
    if (!ctx.encode("kernel_ssm_conv_silu", {proj, w.conv, cst, conv_out}, &cp, sizeof(cp),
                    MetalGrid{ceil_div(c_b / kF, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err)) {
        return false;
    }
    // Slice 10: intermediate conv histories, read from the not-yet-rolled state.
    if (take_snap && cp.hist > 0 &&
        !ctx.encode("kernel_ssm_conv_state_snap", {proj, cst, snap->conv}, &cp, sizeof(cp),
                    MetalGrid{ceil_div(static_cast<uint64_t>(C) * (T - 1), kMetalEltThreads), 1, 1},
                    MetalGrid{kMetalEltThreads, 1, 1}, err)) {
        return false;
    }
    if (cp.hist > 0 && !ctx.encode("kernel_ssm_conv_state_update", {proj, cst}, &cp, sizeof(cp),
                                   MetalGrid{ceil_div(C, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1},
                                   err)) {
        return false;
    }
    const MetalL2Params lp{d.head_k_dim, 2 * d.n_k_heads, T, C, 0, d.eps, 0, 0};
    if (!ctx.encode("kernel_l2_norm_rows", {conv_out}, &lp, sizeof(lp), MetalGrid{2 * d.n_k_heads * T, 1, 1},
                    MetalGrid{kMetalSimdWidth, 1, 1}, err)) {
        return false;
    }
    MetalGdnParams rp{};
    rp.n_v_heads = H;
    rp.n_k_heads = d.n_k_heads;
    rp.dk = d.head_k_dim;
    rp.dv = d.head_v_dim;
    rp.n_tok = T;
    rp.qkv_stride = C;
    rp.q_off = 0;
    rp.k_off = KD;
    rp.v_off = 2 * KD;
    rp.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d.head_k_dim)));
    const MetalBinding sst(state->ssm());
    const MetalGrid rgrid{ceil_div(static_cast<uint64_t>(H) * d.head_v_dim, kMetalGdnRowsPerTG), 1, 1};
    const MetalGrid rtg{kMetalGdnRowsPerTG * kMetalSimdWidth, 1, 1};
    if (take_snap) {
        if (!ctx.encode(d.head_k_dim == 128 ? "kernel_gdn_recurrence_snap_dk128" : "kernel_gdn_recurrence_snap",
                        {conv_out, beta, g, sst, o, snap->ssm},
                        &rp, sizeof(rp), rgrid, rtg, err)) {
            return false;
        }
    } else if (!ctx.encode(d.head_k_dim == 128 ? "kernel_gdn_recurrence_dk128" : "kernel_gdn_recurrence",
                           {conv_out, beta, g, sst, o}, &rp, sizeof(rp), rgrid, rtg, err)) {
        return false;
    }
    const MetalRmsParams norm{d.head_v_dim, H * T, d.head_v_dim, d.eps};
    return ctx.encode("kernel_rms_norm_sigmoid_mul", {o, w.norm, z, o}, &norm, sizeof(norm),
                      MetalGrid{H * T, 1, 1}, MetalGrid{kMetalReduceThreads, 1, 1}, err) &&
           mul_mat(ctx, w.out.type, w.out.w, VD, d.n_embd, o, T, out, err);
}

// ---------------------------------------------------------------------------
// QSA + Block-4 indexer
// ---------------------------------------------------------------------------
const char* kv_cache_type_name(KvCacheType t) {
    switch (t) {
        case KvCacheType::F32: return "f32";
        case KvCacheType::F16: return "f16";
        case KvCacheType::NVFP4: return "nvfp4";
    }
    return "invalid";
}

bool parse_kv_cache_type(std::string_view s, KvCacheType* out) {
    KvCacheType t;
    if (s == "f32") {
        t = KvCacheType::F32;
    } else if (s == "f16") {
        t = KvCacheType::F16;
    } else if (s == "nvfp4") {
        t = KvCacheType::NVFP4;
    } else {
        return false;
    }
    if (out) *out = t;
    return true;
}

uint64_t qsa_kv_head_bytes(KvCacheType t, uint32_t head_dim) {
    if (head_dim == 0) return 0;
    switch (t) {
        case KvCacheType::F32: return static_cast<uint64_t>(head_dim) * 4;
        case KvCacheType::F16: return static_cast<uint64_t>(head_dim) * 2;
        case KvCacheType::NVFP4: {
            if (head_dim % 16 != 0) return 0;
            const uint64_t n_grp = head_dim / 16;
            return n_grp * 8 + ((n_grp * 2 + 3) / 4) * 4;
        }
    }
    return 0;
}

uint64_t qsa_kv_row_bytes(KvCacheType t, uint32_t n_kv, uint32_t head_dim) {
    return static_cast<uint64_t>(n_kv) * qsa_kv_head_bytes(t, head_dim);  // < 2^32 * 2^12: no overflow
}

namespace {
bool kv_type_known(KvCacheType t) {
    return t == KvCacheType::F32 || t == KvCacheType::F16 || t == KvCacheType::NVFP4;
}
}  // namespace

bool QsaDims::valid(std::string* err) const {
    auto bad = [&](const std::string& m) {
        if (err) *err = "qsa: " + m;
        return false;
    };
    if (n_embd == 0 || n_head == 0 || n_kv == 0 || head_dim == 0 || max_ctx == 0) return bad("dims must be > 0");
    if (n_head % n_kv != 0) return bad("n_head must be a multiple of n_kv");
    if (head_dim > kMetalAttnMaxHeadDim) return bad("head_dim exceeds 512");
    if (rope_dim > head_dim || (rope_dim & 1u) != 0) return bad("rope_dim must be even and <= head_dim");
    if (!(rope_base > 0.0f) || !std::isfinite(rope_base)) return bad("rope_base must be finite and > 0");
    if (!(eps > 0.0f) || !std::isfinite(eps)) return bad("eps must be finite and > 0");
    if (max_ctx > (1u << 24)) return bad("max_ctx exceeds 2^24");
    if (static_cast<uint64_t>(max_ctx) * n_kv * head_dim > (1ull << 31)) return bad("KV cache too large");
    if (static_cast<uint64_t>(n_head) * 2 * head_dim + 2ull * n_kv * head_dim > kU32Max) return bad("dims too large");
    if (!kv_type_known(kv_type)) return bad("unknown kv cache type");
    if (kv_type == KvCacheType::NVFP4 && head_dim % 16 != 0) {
        return bad("nvfp4 kv cache requires head_dim % 16 == 0 (16-element quantization groups)");
    }
    if (top_k > 0) {
        if (idx_n_head == 0 || idx_dim == 0 || ratio == 0) return bad("indexer dims must be > 0");
        if (idx_dim > kMetalHeadMaxDim) return bad("indexer key_length exceeds 1024");
        if (idx_rope_dim > idx_dim || (idx_rope_dim & 1u) != 0) return bad("indexer rope dims must be even and <= idx_dim");
        if (top_k < ratio) return bad("indexer top_k must be >= the compress ratio (block budget >= 1)");
        if (static_cast<uint64_t>(max_ctx) * idx_dim > (1ull << 31)) return bad("indexer cache too large");
    }
    return true;
}

bool QsaCache::init(MetalContext& ctx, const QsaDims& d, std::string* err) {
    release();
    if (!d.valid(err)) return false;
    const uint64_t kv = static_cast<uint64_t>(d.max_ctx) * qsa_kv_row_bytes(d.kv_type, d.n_kv, d.head_dim);
    const std::vector<float> f = rope_inv_freq(d.rope_base, d.rope_dim);
    bool ok = ctx.alloc(kv, &k_, err) && ctx.alloc(kv, &v_, err) &&
              ctx.upload(f.data(), f.size() * kF, &freq_, err);
    if (ok && d.indexer()) {
        const std::vector<float> fi = rope_inv_freq(d.rope_base, d.idx_rope_dim);
        const uint64_t nb = std::max<uint64_t>(1, d.max_ctx / d.ratio);
        const uint64_t pool_elem = d.kv_type == KvCacheType::F32 ? kF : 2;
        // O(1) tail: only the raw keys of the incomplete block are kept.
        ok = ctx.alloc(static_cast<uint64_t>(d.ratio) * d.idx_dim * kF, &idx_tail_, err) &&
             ctx.alloc(nb * d.idx_dim * pool_elem, &idx_pool_, err) &&
             ctx.upload(fi.data(), fi.size() * kF, &idx_freq_, err);
    }
    if (!ok) {
        release();
        return false;
    }
    dims_ = d;
    return true;
}

void QsaCache::reset() {
    for (MetalBuffer* b : {&k_, &v_, &idx_tail_, &idx_pool_}) {
        if (b->valid()) std::memset(b->data(), 0, static_cast<size_t>(b->bytes()));
    }
}

void QsaCache::release() {
    for (MetalBuffer* b : {&k_, &v_, &idx_tail_, &idx_pool_, &freq_, &idx_freq_}) b->release();
    dims_ = QsaDims();
}

bool QsaCache::ready_for(const QsaDims& d) const {
    const QsaDims& c = dims_;
    return k_.valid() && v_.valid() && freq_.valid() && c.n_kv == d.n_kv && c.head_dim == d.head_dim &&
           c.max_ctx == d.max_ctx && c.rope_dim == d.rope_dim && c.rope_base == d.rope_base &&
           c.kv_type == d.kv_type &&
           c.top_k == d.top_k && (!d.indexer() || (idx_tail_.valid() && idx_pool_.valid() && idx_freq_.valid() &&
                                                    c.idx_dim == d.idx_dim && c.ratio == d.ratio &&
                                                    c.idx_rope_dim == d.idx_rope_dim));
}

bool kv_pack(MetalContext& ctx, KvCacheType t, MetalBinding src, uint32_t src_stride, uint32_t src_off, uint32_t n_kv,
             uint32_t head_dim, uint32_t T, MetalBinding dst, uint32_t pos0, std::string* err) {
    const char* op = "kv_pack";
    if (!kv_type_known(t)) return fail(ctx, err, "kv_pack: unknown kv cache type");
    if (n_kv == 0 || head_dim == 0 || T == 0) return fail(ctx, err, "kv_pack: invalid dims");
    if (t == KvCacheType::NVFP4 && head_dim % 16 != 0) {
        return fail(ctx, err, "kv_pack: nvfp4 requires head_dim % 16 == 0");
    }
    const uint64_t cols = static_cast<uint64_t>(n_kv) * head_dim;
    if (cols > kU32Max || static_cast<uint64_t>(src_off) + cols > src_stride) {
        return fail(ctx, err, "kv_pack: column range exceeds the source row stride");
    }
    if (t == KvCacheType::F32) {
        const MetalBinding d0 = dst.at(static_cast<uint64_t>(pos0) * cols * kF);
        if (!need(ctx, err, dst, (static_cast<uint64_t>(pos0) + T) * cols * kF, op, "dst")) return false;
        return slice_cols(ctx, src, src_stride, src_off, static_cast<uint32_t>(cols), T, d0,
                          static_cast<uint32_t>(cols), 0, err);
    }
    const uint64_t head_b = qsa_kv_head_bytes(t, head_dim);
    const uint64_t row_b = qsa_kv_row_bytes(t, n_kv, head_dim);
    const uint64_t threads = t == KvCacheType::F16 ? cols * T : (cols / 16) * T;
    if (head_b == 0 || head_b > kU32Max || threads > kU32Max) return fail(ctx, err, "kv_pack: dims too large");
    const uint64_t s_need = (static_cast<uint64_t>(T - 1) * src_stride + src_off + cols) * kF;
    if (!need(ctx, err, src, s_need, op, "src") ||
        !need(ctx, err, dst, (static_cast<uint64_t>(pos0) + T) * row_b, op, "dst")) {
        return false;
    }
    const MetalKvPackParams p{T, src_stride, src_off, pos0, static_cast<uint32_t>(cols), n_kv, head_dim,
                              static_cast<uint32_t>(head_b)};
    return ctx.encode(t == KvCacheType::F16 ? "kernel_kv_pack_f16" : "kernel_kv_pack_nvfp4", {src, dst}, &p, sizeof(p),
                      MetalGrid{ceil_div(threads, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err);
}

static bool attend(MetalContext& ctx, const QsaAttnJob& j, MetalBinding q, MetalBinding k, MetalBinding v,
                   MetalBinding mask, MetalBinding gate, MetalBinding out, std::string* err, MetalBinding counts) {
    const char* op = "qsa_attend";
    if (!kv_type_known(j.kv_type)) return fail(ctx, err, "qsa_attend: unknown kv cache type");
    if (j.n_head == 0 || j.n_kv == 0 || j.head_dim == 0 || j.n_tok == 0 || j.n_head % j.n_kv != 0 ||
        j.head_dim > kMetalAttnMaxHeadDim || j.ratio == 0 || j.nb == 0) {
        return fail(ctx, err, "qsa_attend: invalid dims");
    }
    if (j.kv_type == KvCacheType::NVFP4 && j.head_dim % 16 != 0) {
        return fail(ctx, err, "qsa_attend: nvfp4 requires head_dim % 16 == 0");
    }
    const uint64_t last = static_cast<uint64_t>(j.pos0) + j.n_tok;  // cells [0, last) are read
    if (last > (1ull << 24)) return fail(ctx, err, "qsa_attend: position exceeds 2^24");
    const uint64_t qh = static_cast<uint64_t>(j.n_tok) * j.n_head * j.head_dim;
    const uint64_t g_need = static_cast<uint64_t>(j.n_tok - 1) * j.gate_stride +
                            static_cast<uint64_t>(j.n_head - 1) * j.gate_head_stride + j.gate_off + j.head_dim;
    const uint64_t kv_need = last * qsa_kv_row_bytes(j.kv_type, j.n_kv, j.head_dim);
    if (qh > kU32Max || !need(ctx, err, q, qh * kF, op, "q") || !need(ctx, err, out, qh * kF, op, "out") ||
        !need(ctx, err, gate, g_need * kF, op, "gate") || !need(ctx, err, k, kv_need, op, "k") ||
        !need(ctx, err, v, kv_need, op, "v") ||
        !need(ctx, err, mask, j.use_mask ? static_cast<uint64_t>(j.n_tok) * j.nb * 4 : 4, op, "mask")) {
        return false;
    }
    MetalAttnParams ap{};
    ap.n_head = j.n_head;
    ap.n_kv = j.n_kv;
    ap.hd = j.head_dim;
    ap.n_tok = j.n_tok;
    ap.pos0 = j.pos0;
    ap.ratio = j.ratio;
    ap.nb = j.nb;
    ap.use_mask = j.use_mask ? 1u : 0u;
    ap.gate_stride = j.gate_stride;
    ap.gate_head_stride = j.gate_head_stride;
    ap.gate_off = j.gate_off;
    ap.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(j.head_dim)));
    const char* kernel = j.kv_type == KvCacheType::F32   ? "kernel_qsa_attn"
                         : j.kv_type == KvCacheType::F16 ? "kernel_qsa_attn_f16"
                                                         : "kernel_qsa_attn_nvfp4";
    if (counts.buf) {
        return ctx.encode(std::string(kernel) + "_sparse", {q, k, v, mask, gate, out, counts}, &ap, sizeof(ap),
                          MetalGrid{j.n_head, j.n_tok, 1}, MetalGrid{kMetalQsaSimdGroups * kMetalSimdWidth, 1, 1}, err);
    }
    return ctx.encode(kernel, {q, k, v, mask, gate, out}, &ap, sizeof(ap), MetalGrid{j.n_head, j.n_tok, 1},
                      MetalGrid{kMetalQsaSimdGroups * kMetalSimdWidth, 1, 1}, err);
}

bool qsa_attend(MetalContext& ctx, const QsaAttnJob& j, MetalBinding q, MetalBinding k, MetalBinding v,
                MetalBinding mask, MetalBinding gate, MetalBinding out, std::string* err) {
    return attend(ctx, j, q, k, v, mask, gate, out, err, {});
}

bool qsa_forward(MetalContext& ctx, const QsaDims& d, const QsaWeights& w, MetalBinding x, uint32_t T, uint32_t pos0,
                 QsaCache* cache, MetalBinding out, std::string* err, MetalBinding out_mask,
                 MetalBinding snap_idx_chunk) {
    const char* op = "qsa_forward";
    std::string verr;
    if (!d.valid(&verr)) return fail(ctx, err, verr);
    if (T == 0) return fail(ctx, err, "qsa_forward: T must be > 0");
    if (!cache || !cache->ready_for(d)) return fail(ctx, err, "qsa_forward: cache not initialized for these dims");
    if (static_cast<uint64_t>(pos0) + T > d.max_ctx) {
        return fail(ctx, err, "qsa_forward: context overflow (" + std::to_string(pos0) + " + " + std::to_string(T) +
                                  " > max_ctx " + std::to_string(d.max_ctx) + ")");
    }
    const uint32_t hd = d.head_dim, QF = 2 * d.n_head * hd, KV = d.n_kv * hd, QH = d.n_head * hd;
    const bool merged = w.qkv.bound();
    uint64_t x_b = 0, proj_b = 0, qf_b = 0, kv_b = 0, qh_b = 0;
    if (!f32_bytes(ctx, err, d.n_embd, T, op, &x_b) ||
        !f32_bytes(ctx, err, static_cast<uint64_t>(QF) + 2ull * KV, T, op, &proj_b) ||
        !f32_bytes(ctx, err, QF, T, op, &qf_b) || !f32_bytes(ctx, err, KV, T, op, &kv_b) ||
        !f32_bytes(ctx, err, QH, T, op, &qh_b)) {
        return false;
    }
    if (!need(ctx, err, x, x_b, op, "x") || !need(ctx, err, out, x_b, op, "out") ||
        !fp32_need(ctx, err, w.q_norm, hd, op, "q_norm") || !fp32_need(ctx, err, w.k_norm, hd, op, "k_norm") ||
        !mat_need(ctx, err, w.o, QH, d.n_embd, op, "o")) {
        return false;
    }
    if (merged) {
        if (!mat_need(ctx, err, w.qkv, d.n_embd, QF + 2 * KV, op, "qkv")) return false;
    } else if (!mat_need(ctx, err, w.q, d.n_embd, QF, op, "q") || !mat_need(ctx, err, w.k, d.n_embd, KV, op, "k") ||
               !mat_need(ctx, err, w.v, d.n_embd, KV, op, "v")) {
        return false;
    }
    if (d.indexer() && (!mat_need(ctx, err, w.idx_q, d.n_embd, d.idx_n_head * d.idx_dim, op, "idx_q") ||
                        !mat_need(ctx, err, w.idx_k, d.n_embd, d.idx_dim, op, "idx_k") ||
                        !fp32_need(ctx, err, w.idx_q_norm, d.idx_dim, op, "idx_q_norm") ||
                        !fp32_need(ctx, err, w.idx_k_norm, d.idx_dim, op, "idx_k_norm"))) {
        return false;
    }

    // Projections.
    MetalBinding proj, kraw, vraw, q, att;
    MetalBinding qsrc, ksrc, vsrc;
    uint32_t qstride = QF, kstride = KV, vstride = KV, qoff = 0, koff = 0, voff = 0;
    if (merged) {
        if (!scratch(ctx, err, proj_b, &proj)) return false;
        if (!mul_mat(ctx, w.qkv.type, w.qkv.w, d.n_embd, QF + 2 * KV, x, T, proj, err)) return false;
        qsrc = ksrc = vsrc = MetalBinding(proj);
        qstride = kstride = vstride = QF + 2 * KV;
        koff = QF;
        voff = QF + KV;
    } else {
        if (!scratch(ctx, err, qf_b, &proj) || !scratch(ctx, err, kv_b, &kraw) || !scratch(ctx, err, kv_b, &vraw)) {
            return false;
        }
        if (!(mul_mat(ctx, w.q.type, w.q.w, d.n_embd, QF, x, T, proj, err) &&
              mul_mat(ctx, w.k.type, w.k.w, d.n_embd, KV, x, T, kraw, err) &&
              mul_mat(ctx, w.v.type, w.v.w, d.n_embd, KV, x, T, vraw, err))) {
            return false;
        }
        qsrc = MetalBinding(proj);
        ksrc = MetalBinding(kraw);
        vsrc = MetalBinding(vraw);
    }
    if (!scratch(ctx, err, qh_b, &q) || !scratch(ctx, err, qh_b, &att)) return false;
    const MetalBinding freq(cache->freq());
    // Q: interleaved [q | gate] per head -> per-head RMSNorm + NeoX RoPE.
    const HeadJob jq{d.n_head, hd, d.rope_dim, T, pos0, 1, 1, true, qstride, 2 * hd, qoff, QH, hd, d.eps};
    // K: per-head RMSNorm + RoPE written straight into the cache rows pos0..
    const HeadJob jk{d.n_kv, hd, d.rope_dim, T, pos0, 1, 1, true, kstride, hd, koff, KV, hd, d.eps};
    if (d.kv_type == KvCacheType::F32) {
        const MetalBinding kdst(cache->k(), static_cast<uint64_t>(pos0) * KV * kF);
        const MetalBinding vdst(cache->v(), static_cast<uint64_t>(pos0) * KV * kF);
        if (!(head_norm_rope(ctx, jq, qsrc, w.q_norm, freq, q, err) &&
              head_norm_rope(ctx, jk, ksrc, w.k_norm, freq, kdst, err) &&
              slice_cols(ctx, vsrc, vstride, voff, KV, T, vdst, KV, 0, err))) {
            return false;
        }
    } else {
        // Compact cache: K is normalized + rotated in FP32 scratch, then K and
        // V (straight from the projection) are packed into rows pos0..
        MetalBinding k_tmp;
        if (!scratch(ctx, err, kv_b, &k_tmp)) return false;
        const MetalKvPackParams pack{T, vstride, voff, pos0, KV, d.n_kv, hd,
                                     static_cast<uint32_t>(qsa_kv_head_bytes(d.kv_type, hd))};
        const bool half = d.kv_type == KvCacheType::F16;
        const uint64_t threads = kv_b / kF / (half ? 1 : 16);
        if (!(head_norm_rope(ctx, jq, qsrc, w.q_norm, freq, q, err) &&
              head_norm_rope(ctx, jk, ksrc, w.k_norm, freq, k_tmp, err) &&
              ctx.encode(half ? "kernel_kv_pack_pair_f16" : "kernel_kv_pack_pair_nvfp4",
                         {k_tmp, vsrc, cache->k(), cache->v()}, &pack, sizeof(pack),
                         MetalGrid{ceil_div(threads, kMetalEltThreads), 2, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err))) {
            return false;
        }
    }

    // Block-4 indexer.
    bool use_mask = false;
    uint32_t nb = 0;
    MetalBinding counts, mask(q);  // placeholder binding when no block is complete
    if (d.indexer()) {
        const uint32_t I = d.idx_dim, R = d.ratio, IH = d.idx_n_head * I;
        // 4-slot tail ring: idx_chunk = [tail raw keys of the incomplete block
        // | the T new raw keys]; b_lo * R == pos0 - tail, so its first
        // (b_hi - b_lo) * R rows are exactly the raw keys of the newly
        // completed blocks and the last new_tail rows become the next tail.
        const uint32_t tail = pos0 % R, b_lo = pos0 / R, b_hi = (pos0 + T) / R, new_tail = (pos0 + T) % R;
        uint64_t chunk_b = 0;
        if (!f32_bytes(ctx, err, static_cast<uint64_t>(tail) + T, I, op, &chunk_b)) return false;
        MetalBinding idx_chunk;
        if (!scratch(ctx, err, chunk_b, &idx_chunk)) return false;
        const MetalBinding tail_buf(cache->idx_tail());
        if (tail > 0 && !slice_cols(ctx, tail_buf, I, 0, I, tail, idx_chunk, I, 0, err)) return false;
        if (!mul_mat(ctx, w.idx_k.type, w.idx_k.w, d.n_embd, I, x, T, idx_chunk.at(static_cast<uint64_t>(tail) * I * kF),
                     err)) {
            return false;
        }
        // Slice 10: keep [tail | T new raw keys] for verify rollback.
        if (snap_idx_chunk.buf &&
            (!need(ctx, err, snap_idx_chunk, chunk_b, op, "snap_idx_chunk") ||
             !slice_cols(ctx, idx_chunk, I, 0, I, tail + T, snap_idx_chunk, I, 0, err))) {
            return false;
        }
        // Pool every block completed by this chunk: mean of R raw keys ->
        // index_k_norm -> RoPE at the block's first position.
        if (b_hi > b_lo) {
            const HeadJob jp{1, I, d.idx_rope_dim, b_hi - b_lo, b_lo * R, R, R, true, I, 0, 0, I, 0, d.eps};
            const MetalBinding ifreq(cache->idx_freq());
            if (d.kv_type == KvCacheType::F32) {
                const MetalBinding pdst(cache->idx_pool(), static_cast<uint64_t>(b_lo) * I * kF);
                if (!head_norm_rope(ctx, jp, idx_chunk, w.idx_k_norm, ifreq, pdst, err)) return false;
            } else {
                MetalBinding idx_pool_tmp;
                if (!scratch(ctx, err, static_cast<uint64_t>(b_hi - b_lo) * I * kF, &idx_pool_tmp) ||
                    !head_norm_rope(ctx, jp, idx_chunk, w.idx_k_norm, ifreq, idx_pool_tmp, err) ||
                    !kv_pack(ctx, KvCacheType::F16, idx_pool_tmp, I, 0, 1, I, b_hi - b_lo,
                             MetalBinding(cache->idx_pool()), b_lo, err)) {
                    return false;
                }
            }
        }
        if (new_tail > 0 &&
            !slice_cols(ctx, idx_chunk.at(static_cast<uint64_t>(b_hi - b_lo) * R * I * kF), I, 0, I, new_tail,
                        tail_buf, I, 0, err)) {
            return false;
        }
        nb = b_hi;
        const bool need_select = nb > d.budget() || out_mask.buf != nullptr;
        use_mask = nb > 0 && need_select;
        if (use_mask) {
            uint64_t qi_b = 0;
            if (!f32_bytes(ctx, err, IH, T, op, &qi_b)) return false;
            MetalBinding qi_raw, qi;
            if (!scratch(ctx, err, qi_b, &qi_raw) || !scratch(ctx, err, qi_b, &qi)) return false;
            const HeadJob jqi{d.idx_n_head, I, d.idx_rope_dim, T, pos0, 1, 1, true, IH, I, 0, IH, I, d.eps};
            if (!(mul_mat(ctx, w.idx_q.type, w.idx_q.w, d.n_embd, IH, x, T, qi_raw, err) &&
                  head_norm_rope(ctx, jqi, qi_raw, w.idx_q_norm, MetalBinding(cache->idx_freq()), qi, err))) {
                return false;
            }
            uint64_t s_b = 0;
            if (!f32_bytes(ctx, err, nb, T, op, &s_b)) return false;
            const MetalBuffer *sc = nullptr, *compact = nullptr;
            if (!batch_scratch(ctx, 0, err, s_b, &sc)) return false;
            if (out_mask.buf && !need(ctx, err, out_mask, s_b, op, "out_mask")) return false;
            const MetalScoreParams sp{T, pos0, R, nb, d.idx_n_head, I,
                                      static_cast<float>(1.0 / std::sqrt(static_cast<double>(I))), 0};
            const MetalSelectParams selp{T, pos0, R, nb, d.budget(), out_mask.buf ? 2u : 0u, 0, 0};
            const char* score_kernel = d.kv_type == KvCacheType::F32 ? "kernel_index_score" : "kernel_index_score_f16";
            if (!ctx.encode(score_kernel, {qi, MetalBinding(cache->idx_pool()), *sc}, &sp, sizeof(sp),
                            MetalGrid{ceil_div(nb, 64), T, 1}, MetalGrid{64, 1, 1}, err)) return false;
            const MetalGrid grid{T, 1, 1}, tg{kMetalReduceThreads, 1, 1};
            if (nb > d.budget()) {
                // One reusable slot for both arrays. budget + 1 <= nb.
                const uint64_t ids_bytes = uint64_t(T) * d.budget() * sizeof(uint32_t);
                // Keep the small-batch scratch pair interchangeable up to one arena alignment.
                const uint64_t slot = std::max(ids_bytes + T * kF, std::min<uint64_t>(s_b, MetalContext::kArenaAlign));
                if (!batch_scratch(ctx, 1, err, slot, &compact)) return false;
                mask = MetalBinding(*compact, 0, ids_bytes);
                counts = MetalBinding(*compact, ids_bytes);
                if (!ctx.encode("kernel_index_select_compact", {*sc, mask, counts, out_mask.buf ? out_mask : mask},
                                &selp, sizeof(selp), grid, tg, err)) return false;
            } else {
                mask = out_mask;
                if (!ctx.encode("kernel_index_select", {*sc, mask}, &selp, sizeof(selp), grid, tg, err)) return false;
            }
        }
    }

    QsaAttnJob aj;
    aj.kv_type = d.kv_type;
    aj.n_head = d.n_head;
    aj.n_kv = d.n_kv;
    aj.head_dim = hd;
    aj.n_tok = T;
    aj.pos0 = pos0;
    aj.ratio = d.indexer() ? d.ratio : 1;
    aj.nb = counts.buf ? d.budget() : std::max<uint32_t>(nb, 1);
    aj.use_mask = use_mask;
    aj.gate_stride = qstride;
    aj.gate_head_stride = 2 * hd;
    aj.gate_off = qoff + hd;
    return attend(ctx, aj, q, MetalBinding(cache->k()), MetalBinding(cache->v()), mask, qsrc, att, err, counts) &&
           mul_mat(ctx, w.o.type, w.o.w, QH, d.n_embd, att, T, out, err);
}

bool mtp_eh_concat(MetalContext& ctx, MetalBinding e, MetalBinding h, uint32_t n_embd, uint32_t hc, uint32_t T,
                   MetalBinding out, std::string* err) {
    const char* op = "mtp_eh_concat";
    if (n_embd == 0 || hc == 0 || T == 0) return fail(ctx, err, "mtp_eh_concat: invalid dims");
    uint64_t rows = 0, total = 0, e_b = 0, h_b = 0, o_b = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(hc), T, &rows) || !checked_mul_u64(rows, 2ull * n_embd, &total) ||
        total > kU32Max) {
        return fail(ctx, err, "mtp_eh_concat: dims too large");
    }
    if (!f32_bytes(ctx, err, n_embd, T, op, &e_b) || !f32_bytes(ctx, err, n_embd, rows, op, &h_b) ||
        !f32_bytes(ctx, err, 2ull * n_embd, rows, op, &o_b)) {
        return false;
    }
    if (!need(ctx, err, e, e_b, op, "e") || !need(ctx, err, h, h_b, op, "h") || !need(ctx, err, out, o_b, op, "out")) {
        return false;
    }
    const MetalHcParams p{n_embd, hc, T, 1.0f / static_cast<float>(hc)};
    return ctx.encode("kernel_mtp_eh_concat", {e, h, out}, &p, sizeof(p),
                      MetalGrid{ceil_div(total, kMetalEltThreads), 1, 1}, MetalGrid{kMetalEltThreads, 1, 1}, err);
}

}  // namespace q4m::mtl
