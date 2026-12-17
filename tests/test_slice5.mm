// Slice 5 suite (specs/SLICE-5-PERF-PROFILES.md): fast T == 1 GEMV /
// indexed-expert kernels (mul_mv_*, mul_mv_id_*) and the upgraded GEMM path
// (mul_mm_*, mul_mm_id_*) against an independent FP64 reference for all 11
// weight formats (aligned + unaligned dims, non-zero offsets, partial tail
// threadgroups, out-of-range expert -> NaN, guard bands against OOB reads /
// writes), the persistent Metal scratch arena (alignment, mark / rewind,
// fallback, max_gpu_bytes, release), the 8-SIMD-group FlashDecoding
// kernel_qsa_attn (edge positions with empty SIMD-groups, sparse block
// masks, hd 64 / 80 / 256 / 320 / 512, launch-invariant bits, NaN fail-loud)
// and qsa_forward vs FP64 up to pos 520, the full synthetic 4-layer qwen4exp
// model on the arena + fast kernels, calibrated host profiles, the host RAM
// probe, and the max_tokens default / Private Chat UI controls.
//
// The synthetic GGUF writer, the FP64 full-model reference and the Slice 3
// mid-prefill budget test are reused verbatim from tests/test_slice3.mm
// (included below with its main() renamed), so they cannot drift apart.
// Self-contained: no network, no real weights.
// Usage: test_slice5 <path-to-qwen4-metal-binary>
#define main test_slice3_main
#include "test_slice3.mm"
#undef main

#include <mach/mach.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include "json.hpp"
#include "profiles.hpp"
#include "server.hpp"
#include "ui_html.hpp"

namespace {

const GGMLType kAllTypes[] = {GGMLType::F32,  GGMLType::F16,  GGMLType::BF16, GGMLType::Q4_0,
                              GGMLType::Q5_0, GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q5_K,
                              GGMLType::Q6_K, GGMLType::IQ4_NL, GGMLType::IQ4_XS};

uint32_t blk_elems(GGMLType t) { return static_cast<uint32_t>(ggml_type_traits(static_cast<uint32_t>(t))->block_size); }

bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// FP64 y[t * out + o] = sum_i W[o, i] * x[t * in + i] (W rows of `in` floats).
std::vector<double> ref_mm(const std::vector<float>& W, const std::vector<float>& x, uint32_t in, uint32_t out,
                           uint32_t T, size_t row0 = 0) {
    std::vector<double> y(static_cast<size_t>(out) * T);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t o = 0; o < out; ++o) {
            const float* wr = W.data() + (row0 + o) * in;
            const float* xr = x.data() + static_cast<size_t>(t) * in;
            double acc = 0.0;
            for (uint32_t i = 0; i < in; ++i) acc += static_cast<double>(wr[i]) * xr[i];
            y[static_cast<size_t>(t) * out + o] = acc;
        }
    }
    return y;
}

constexpr float kSentinel = 12345.0f;

// Uploads `body` behind `pre` copies of `fill` and ahead of `post` copies.
MetalBuffer up_guarded(const std::vector<float>& body, size_t pre, size_t post, float fill) {
    std::vector<float> v(pre, fill);
    v.insert(v.end(), body.begin(), body.end());
    v.insert(v.end(), post, fill);
    return up_f32(v);
}

bool sentinels_intact(const std::vector<float>& all, size_t pre, size_t n) {
    for (size_t i = 0; i < all.size(); ++i) {
        if ((i < pre || i >= pre + n) && all[i] != kSentinel) return false;
    }
    return true;
}

double g_worst_mm = 0.0, g_worst_id = 0.0;

// One mul_mat case: W at byte offset woff, x at float offset xoff (NaN guard
// bands before and after, so any out-of-range x read poisons the result), y
// at float offset yoff inside sentinel guard bands.
void mm_case(GGMLType t, uint32_t in_dim, uint32_t out_dim, uint32_t T, uint32_t woff, uint32_t xoff, uint32_t yoff,
             uint64_t seed) {
    Rng r(seed);
    const auto w = make_weights(t, in_dim, out_dim, r, 5);
    const auto wd = deq_rows(t, w, in_dim, out_dim);
    std::vector<uint8_t> wall(woff, 0xAB);
    wall.insert(wall.end(), w.begin(), w.end());
    wall.insert(wall.end(), 64, 0xCD);
    const auto x = rand_f32(r, static_cast<size_t>(in_dim) * T, -1.0f, 1.0f);
    const auto ref = ref_mm(wd, x, in_dim, out_dim, T);
    MetalBuffer wb = up_u8(wall), xb = up_guarded(x, xoff, 16, NAN),
                yb = up_guarded(std::vector<float>(ref.size(), kSentinel), yoff, 16, kSentinel);
    std::string err;
    const bool ok = g_ctx->run_batch(
        [&] {
            return mtl::mul_mat(*g_ctx, t, MetalBinding(wb, woff), in_dim, out_dim, MetalBinding(xb, xoff * 4ull), T,
                                MetalBinding(yb, yoff * 4ull), &err);
        },
        &err);
    const std::string what = std::string(ggml_type_name(t)) + " in " + std::to_string(in_dim) + " out " +
                             std::to_string(out_dim) + " T " + std::to_string(T) + " woff " + std::to_string(woff) +
                             " xoff " + std::to_string(xoff);
    CHECK_MSG(ok, what + ": " + err);
    const auto all = rd_f32(yb, yoff + ref.size() + 16);
    CHECK_MSG(sentinels_intact(all, yoff, ref.size()), what + ": write outside y");
    const std::vector<float> got(all.begin() + yoff, all.begin() + yoff + static_cast<ptrdiff_t>(ref.size()));
    const double e = max_abs_err(got, ref);
    g_worst_mm = std::max(g_worst_mm, e);
    CHECK_MSG(e <= 1e-4, what + " " + errs(e));
}

}  // namespace

// ===========================================================================
// 1. Kernel inventory
// ===========================================================================
static void test_perf_inventory() {
    const auto& perf = metal_perf_kernel_names();
    CHECK(perf.size() == 22);
    CHECK(metal_kernel_names().size() == 11 * 3 + 14);
    CHECK(metal_forward_kernel_names().size() == 11 + 13);
    for (GGMLType t : kAllTypes) {
        const std::string sfx = metal_type_suffix(t);
        for (const std::string& k : {"mul_mv_" + sfx, "mul_mv_id_" + sfx}) {
            CHECK_MSG(std::find(perf.begin(), perf.end(), k) != perf.end(), k);
        }
        // Every matmul pipeline compiled and fits the 128-thread threadgroup.
        for (const std::string& k : {"mul_mv_" + sfx, "mul_mv_id_" + sfx, "mul_mm_" + sfx, "mul_mm_id_" + sfx}) {
            CHECK_MSG(g_ctx->has_kernel(k), k);
            CHECK_MSG(g_ctx->kernel_max_threads(k) >= kMetalMatSimdGroups * kMetalSimdWidth, k);
        }
    }
    for (const auto& k : perf) CHECK_MSG(g_ctx->has_kernel(k), k);
    // The three lists are disjoint.
    for (const auto& k : perf) {
        CHECK(std::find(metal_kernel_names().begin(), metal_kernel_names().end(), k) == metal_kernel_names().end());
        CHECK(std::find(metal_forward_kernel_names().begin(), metal_forward_kernel_names().end(), k) ==
              metal_forward_kernel_names().end());
    }
    CHECK(kMetalMvRowsPerTG == 16 && kMetalMmRowsPerTG == 8);
}

// ===========================================================================
// 2. mul_mat: T = 1 (mul_mv_*) and T = 5, 13, 32 (mul_mm_*), all 11 types
// ===========================================================================
static void test_split_policy() {
    // Split-K depends on in_dim only (16-weight units): 1 below 128 units,
    // 2 below 256, else 4.
    CHECK(metal_mat_split(1) == 1 && metal_mat_split(2032) == 1 && metal_mat_split(2033) == 2 &&
          metal_mat_split(2048) == 2 && metal_mat_split(4080) == 2 && metal_mat_split(4081) == 4 &&
          metal_mat_split(8192) == 4);
    // A merged matrix and its separate halves (same in_dim, different
    // out_dim) agree bit for bit under every split (hc down_inject and
    // gate_up rely on it).
    for (uint32_t in_dim : {1024u, 2048u, 8192u}) {
        for (uint32_t T : {1u, 6u}) {
            Rng r(9000 + in_dim + T);
            const uint32_t a = 37, b = 4;
            TW wa, wb;
            wa.make(GGMLType::Q4_K, in_dim, a, r, 5);
            wb.make(GGMLType::Q4_K, in_dim, b, r, 5);
            const TW wm = TW::concat(wa, wb);
            const auto x = rand_f32(r, static_cast<size_t>(in_dim) * T, -1, 1);
            MetalBuffer ba = up_u8(wa.raw), bb = up_u8(wb.raw), bm = up_u8(wm.raw), xb = up_f32(x),
                        ya = zeros(a * T), yb = zeros(b * T), ym = zeros((a + b) * T);
            std::string err;
            CHECK_MSG(g_ctx->run_batch(
                          [&] {
                              return mtl::mul_mat(*g_ctx, GGMLType::Q4_K, ba, in_dim, a, xb, T, ya, &err) &&
                                     mtl::mul_mat(*g_ctx, GGMLType::Q4_K, bb, in_dim, b, xb, T, yb, &err) &&
                                     mtl::mul_mat(*g_ctx, GGMLType::Q4_K, bm, in_dim, a + b, xb, T, ym, &err);
                          },
                          &err),
                      err);
            const auto va = rd_f32(ya, a * T), vb = rd_f32(yb, b * T), vm = rd_f32(ym, (a + b) * T);
            bool same = true;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t o = 0; o < a + b; ++o) {
                    const float want = o < a ? va[t * a + o] : vb[t * b + o - a];
                    same = same && std::memcmp(&want, &vm[t * (a + b) + o], 4) == 0;
                }
            }
            CHECK_MSG(same, "merged != separate at in_dim " + std::to_string(in_dim) + " T " + std::to_string(T));
        }
    }
}

static void test_mul_mat_fast() {
    uint64_t seed = 1000;
    for (GGMLType t : kAllTypes) {
        const uint32_t be = blk_elems(t);
        struct Shape {
            uint32_t in, out;
        };
        std::vector<Shape> shapes;
        // Split-K 1 (< 128 units), 2 (128..255 units) and 4 (>= 256 units);
        // out not a multiple of the rows per threadgroup (partial tails).
        if (be == 1) {
            // in % 16 != 0 and in % 4 != 0 (scalar tail), in < 16 (tail only).
            shapes = {{1037, 67}, {7, 3}, {64, 1}, {2048, 271}, {4100, 17}, {2051, 9}};
        } else if (be == 32) {
            shapes = {{32 * 37, 67}, {32, 1}, {32 * 64, 271}, {32 * 3, 16}, {32 * 129, 13}};
        } else {
            shapes = {{256 * 3, 67}, {256, 1}, {2048, 271}, {512, 33}, {4096, 21}};
        }
        for (const Shape& s : shapes) {
            for (uint32_t T : {1u, 5u, 13u, 32u}) {
                // Alternate aligned / unaligned (4-byte) weight and x offsets.
                const uint32_t woff = (seed & 1) ? 4 : 260;
                const uint32_t xoff = (seed & 2) ? 1 : 0;
                const uint32_t yoff = (seed & 4) ? 3 : 0;
                mm_case(t, s.in, s.out, T, woff, xoff, yoff, seed++);
            }
        }
    }
    std::printf("    mul_mat: worst |err| vs FP64 = %.3g\n", g_worst_mm);
}

// mul_mv (T = 1) and mul_mm (T > 1) agree on the same token: the GEMM's
// token t equals the GEMV of that token alone.
static void test_mv_mm_agree() {
    for (GGMLType t : {GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::IQ4_XS, GGMLType::F16}) {
        const uint32_t in_dim = 512, out_dim = 45, T = 9;
        Rng r(4000 + static_cast<uint64_t>(t));
        const auto w = make_weights(t, in_dim, out_dim, r, 5);
        const auto x = rand_f32(r, static_cast<size_t>(in_dim) * T, -1, 1);
        MetalBuffer wb = up_u8(w), xb = up_f32(x), yb = zeros(static_cast<size_t>(out_dim) * T),
                    y1 = zeros(static_cast<size_t>(out_dim) * T);
        std::string err;
        CHECK_MSG(g_ctx->run_batch([&] { return mtl::mul_mat(*g_ctx, t, wb, in_dim, out_dim, xb, T, yb, &err); }, &err),
                  err);
        CHECK_MSG(g_ctx->run_batch(
                      [&] {
                          for (uint32_t tt = 0; tt < T; ++tt) {
                              if (!mtl::mul_mat(*g_ctx, t, wb, in_dim, out_dim, MetalBinding(xb, 4ull * tt * in_dim), 1,
                                                MetalBinding(y1, 4ull * tt * out_dim), &err)) {
                                  return false;
                              }
                          }
                          return true;
                      },
                      &err),
                  err);
        const double e = max_abs_err(rd_f32(yb, out_dim * T), rd_f32(y1, out_dim * T));
        CHECK_MSG(e <= 1e-5, std::string(ggml_type_name(t)) + " GEMM vs per-token GEMV " + errs(e));
    }
}

// ===========================================================================
// 3. mul_mat_id: T = 1 (mul_mv_id_*) and T = 5 (mul_mm_id_*), all 11 types
// ===========================================================================
static void id_case(GGMLType t, uint32_t in_dim, uint32_t out_dim, uint32_t T, bool broadcast, uint64_t seed) {
    const uint32_t n_expert = 6, k = 3, pairs = k * T;
    Rng r(seed);
    const auto w = make_weights(t, in_dim, out_dim * n_expert, r, 5);
    const auto wd = deq_rows(t, w, in_dim, out_dim * n_expert);
    std::vector<uint8_t> wall(4, 0xAB);  // weights at a 4-byte offset
    wall.insert(wall.end(), w.begin(), w.end());
    std::vector<uint32_t> ids(pairs);
    for (auto& id : ids) id = r.u32(n_expert);
    // Fail-loud slots: an id just past n_expert and the router's poison id.
    ids[1] = n_expert;
    if (pairs > 4) ids[pairs - 2] = 0xFFFFFFFFu;
    const uint32_t nx = broadcast ? T : pairs;
    const auto x = rand_f32(r, static_cast<size_t>(in_dim) * nx, -1, 1);
    MetalBuffer wb = up_u8(wall), ib = up_bytes(ids.data(), ids.size() * 4), xb = up_guarded(x, 1, 16, NAN),
                yb = up_guarded(std::vector<float>(static_cast<size_t>(out_dim) * pairs, kSentinel), 0, 16, kSentinel);
    std::string err;
    const bool ok = g_ctx->run_batch(
        [&] {
            return mtl::mul_mat_id(*g_ctx, t, MetalBinding(wb, 4), in_dim, out_dim, n_expert, ib, k,
                                   MetalBinding(xb, 4), broadcast, T, yb, &err);
        },
        &err);
    const std::string what = std::string(ggml_type_name(t)) + " in " + std::to_string(in_dim) + " out " +
                             std::to_string(out_dim) + " T " + std::to_string(T) + (broadcast ? " bcast" : " per-pair");
    CHECK_MSG(ok, what + ": " + err);
    const auto all = rd_f32(yb, static_cast<size_t>(out_dim) * pairs + 16);
    CHECK_MSG(sentinels_intact(all, 0, static_cast<size_t>(out_dim) * pairs), what + ": write outside y");
    double e = 0.0;
    bool nan_ok = true;
    for (uint32_t pr = 0; pr < pairs; ++pr) {
        const uint32_t xi = broadcast ? pr / k : pr;
        if (ids[pr] >= n_expert) {
            for (uint32_t o = 0; o < out_dim; ++o) nan_ok = nan_ok && std::isnan(all[pr * out_dim + o]);
            continue;
        }
        const std::vector<float> xr(x.begin() + static_cast<ptrdiff_t>(xi) * in_dim,
                                    x.begin() + static_cast<ptrdiff_t>(xi + 1) * in_dim);
        const auto ref = ref_mm(wd, xr, in_dim, out_dim, 1, static_cast<size_t>(ids[pr]) * out_dim);
        for (uint32_t o = 0; o < out_dim; ++o) {
            const float g = all[pr * out_dim + o];
            e = std::max(e, std::isfinite(g) ? std::fabs(static_cast<double>(g) - ref[o]) : INFINITY);
        }
    }
    g_worst_id = std::max(g_worst_id, e);
    CHECK_MSG(nan_ok, what + ": out-of-range expert id did not yield NaN");
    CHECK_MSG(e <= 1e-4, what + " " + errs(e));
}

static void test_mul_mat_id_fast() {
    uint64_t seed = 7000;
    for (GGMLType t : kAllTypes) {
        const uint32_t be = blk_elems(t);
        // Split-K 1, 2 and 4 (in_dim >= 4096).
        const std::vector<uint32_t> ins = be == 1 ? std::vector<uint32_t>{40, 37, 2051, 4099}
                                                  : (be == 32 ? std::vector<uint32_t>{96, 32 * 65, 32 * 130}
                                                              : std::vector<uint32_t>{512, 2048, 4096});
        for (uint32_t in_dim : ins) {
            for (uint32_t out_dim : {37u, 5u, 1u}) {
                for (uint32_t T : {1u, 5u}) {
                    for (bool bc : {true, false}) id_case(t, in_dim, out_dim, T, bc, seed++);
                }
            }
        }
    }
    std::printf("    mul_mat_id: worst |err| vs FP64 = %.3g\n", g_worst_id);
}

// ===========================================================================
// 4. MetalContext scratch arena
// ===========================================================================
static void test_scratch_arena() {
    MetalContext ctx;
    std::string err;
    CHECK_MSG(ctx.init(&err), err);
    const uint64_t base = ctx.allocated_bytes();
    MetalBinding b;
    // Requires a batch; zero bytes refused.
    CHECK(!ctx.alloc_arena_scratch(64, &b, &err) && b.buf == nullptr);
    // No arena: every request falls back to (charged, batch-scoped) scratch.
    CHECK_MSG(ctx.begin_batch(&err), err);
    CHECK(!ctx.alloc_arena_scratch(0, &b, &err));
    const uint64_t fb0 = ctx.arena_fallbacks();
    CHECK(ctx.alloc_arena_scratch(100, &b, &err) && b.buf && b.offset == 0 && b.avail() == 100);
    CHECK(ctx.arena_fallbacks() == fb0 + 1 && ctx.allocated_bytes() > base);
    ctx.abort_batch();
    CHECK(ctx.allocated_bytes() == base);

    // Reserve (rounded up to 256 B, charged, refused inside a batch).
    CHECK_MSG(ctx.reserve_scratch_arena(64 * 1024 - 7, &err), err);
    CHECK(ctx.scratch_arena_bytes() == 64 * 1024);
    const uint64_t with_arena = ctx.allocated_bytes();
    CHECK(with_arena >= base + 64 * 1024);
    CHECK_MSG(ctx.begin_batch(&err), err);
    CHECK(!ctx.reserve_scratch_arena(4096, &err) && contains(err, "inside a batch"));
    MetalBinding a1, a2, a3, a4, a5;
    CHECK(ctx.alloc_arena_scratch(100, &a1, &err) && a1.offset == 0 && a1.avail() == 100);
    CHECK(ctx.alloc_arena_scratch(1, &a2, &err) && a2.offset == 256 && a2.avail() == 1);
    CHECK(ctx.alloc_arena_scratch(300, &a3, &err) && a3.offset == 512 && a3.avail() == 300);
    CHECK(a1.buf == a2.buf && a2.buf == a3.buf);
    const uint64_t mark = ctx.arena_mark();
    CHECK(mark == 812);
    CHECK(ctx.alloc_arena_scratch(1000, &a4, &err) && a4.offset == 1024);
    ctx.arena_rewind(mark);
    CHECK(ctx.arena_mark() == mark);
    CHECK(ctx.alloc_arena_scratch(8, &a5, &err) && a5.offset == 1024);  // region reused
    ctx.arena_rewind(1u << 30);                                         // marks past the cursor are ignored
    CHECK(ctx.arena_mark() == 1032);
    for (const MetalBinding* x : {&a1, &a2, &a3, &a4, &a5}) CHECK(x->offset % MetalContext::kArenaAlign == 0);
    // Sub-views keep the length cap.
    CHECK(a3.at(100).offset == 612 && a3.at(100).avail() == 200 && a3.at(300).avail() == 0 && a3.at(400).avail() == 0);
    // Exhaustion falls back to a separate non-zeroed scratch buffer.
    const uint64_t fb1 = ctx.arena_fallbacks();
    MetalBinding big;
    CHECK(ctx.alloc_arena_scratch(64 * 1024, &big, &err) && big.buf && big.buf != a1.buf && big.offset == 0);
    CHECK(ctx.arena_fallbacks() == fb1 + 1);
    CHECK(ctx.arena_mark() == 1032);  // a fallback does not move the cursor
    // Host-side extents stay exact: an op longer than a sub-allocation fails
    // closed even though the arena buffer itself is larger.
    CHECK(!mtl::silu(ctx, a1, 26, a1, &err) && contains(err, "too small"));
    ctx.abort_batch();
    CHECK(ctx.allocated_bytes() == with_arena);  // fallback returned, arena kept

    // The cursor restarts with every batch; rewound regions are reused by
    // later dispatches in submission order (serial encoder).
    {
        const uint32_t n = 1000;
        std::vector<float> xv(n);
        for (uint32_t i = 0; i < n; ++i) xv[i] = static_cast<float>(i) - 300.0f;
        MetalBuffer xb, o1, o2;
        CHECK(ctx.upload(xv.data(), n * 4, &xb, &err) && ctx.alloc(n * 4, &o1, &err) && ctx.alloc(n * 4, &o2, &err));
        CHECK_MSG(ctx.begin_batch(&err), err);
        CHECK(ctx.arena_mark() == 0);
        const uint64_t m = ctx.arena_mark();
        MetalBinding r1, r2;
        bool ok = ctx.alloc_arena_scratch(n * 4, &r1, &err) && mtl::scale(ctx, xb, 2.0f, n, r1, &err) &&
                  mtl::vec_add(ctx, r1, xb, n, o1, &err);  // o1 = 3x
        ctx.arena_rewind(m);
        ok = ok && ctx.alloc_arena_scratch(n * 4, &r2, &err) && r2.offset == r1.offset &&
             mtl::scale(ctx, xb, -5.0f, n, r2, &err) && mtl::vec_add(ctx, r2, xb, n, o2, &err);  // o2 = -4x
        CHECK_MSG(ok, err);
        CHECK_MSG(ctx.end_batch_and_wait(&err), err);
        const auto* p1 = static_cast<const float*>(o1.data());
        const auto* p2 = static_cast<const float*>(o2.data());
        bool exact = true;
        for (uint32_t i = 0; i < n; ++i) exact = exact && p1[i] == 3.0f * xv[i] && p2[i] == -4.0f * xv[i];
        CHECK_MSG(exact, "arena rewind reuse raced or corrupted results");
    }
    // alloc() stays zero-initialized (state buffers rely on it).
    {
        MetalBuffer z;
        CHECK(ctx.alloc(1 << 16, &z, &err));
        const auto* zp = static_cast<const uint8_t*>(z.data());
        CHECK(std::all_of(zp, zp + (1 << 16), [](uint8_t v) { return v == 0; }));
        CHECK_MSG(ctx.begin_batch(&err), err);
        const MetalBuffer* s = nullptr;
        CHECK(ctx.alloc_scratch(4096, &s, &err) && s);  // default zero = true
        if (s) {
            const auto* sp = static_cast<const uint8_t*>(s->data());
            CHECK(std::all_of(sp, sp + 4096, [](uint8_t v) { return v == 0; }));
        }
        ctx.abort_batch();
    }
    // Release returns every byte.
    ctx.release_scratch_arena();
    CHECK(ctx.scratch_arena_bytes() == 0 && ctx.allocated_bytes() == base);
    CHECK(base == 0);

    // MetalBinding::at overflow safety (even when length == 0 and off == UINT64_MAX).
    {
        MetalBuffer z;
        CHECK(ctx.alloc(1024, &z, &err));
        const MetalBinding full(z);
        CHECK(full.at(256).avail() == 768 && full.at(1024).avail() == 0 && full.at(UINT64_MAX).avail() == 0);
        const MetalBinding capped_b(z, 64, 128);
        CHECK(capped_b.at(32).avail() == 96 && capped_b.at(128).avail() == 0 && capped_b.at(UINT64_MAX).avail() == 0);
    }
    // Batch-scoped arena override (large prefill chunks): fail closed outside
    // batch, on zero/overflow size, after prior arena allocs or a second call;
    // recycles via arena_mark/arena_rewind and releases completely on batch end.
    CHECK(!ctx.use_batch_arena(4096, &err) && contains(err, "active batch"));
    {
        CHECK_MSG(ctx.reserve_scratch_arena(4096, &err), err);
        const uint64_t with_small = ctx.allocated_bytes();
        const uint64_t bu0 = ctx.batch_arena_uses();
        CHECK_MSG(ctx.begin_batch(&err), err);
        CHECK(!ctx.use_batch_arena(0, &err));
        CHECK(!ctx.use_batch_arena(UINT64_MAX, &err));
        CHECK_MSG(ctx.use_batch_arena(64 * 1024 - 13, &err), err);
        CHECK(ctx.batch_arena_uses() == bu0 + 1);
        CHECK(!ctx.use_batch_arena(4096, &err));  // second call in same batch refused
        const uint64_t fb_b = ctx.arena_fallbacks();
        MetalBinding b1, b2, b3;
        CHECK(ctx.alloc_arena_scratch(16 * 1024, &b1, &err) && b1.offset == 0 && b1.avail() == 16 * 1024);
        const uint64_t m = ctx.arena_mark();
        CHECK(ctx.alloc_arena_scratch(32 * 1024, &b2, &err) && b2.offset == 16 * 1024);
        ctx.arena_rewind(m);
        CHECK(ctx.alloc_arena_scratch(32 * 1024, &b3, &err) && b3.offset == 16 * 1024 && b3.buf == b2.buf);
        CHECK(ctx.arena_fallbacks() == fb_b);
        CHECK_MSG(ctx.end_batch_and_wait(&err), err);
        // Temporary batch arena is gone; persistent small arena stays intact.
        CHECK(ctx.allocated_bytes() == with_small && ctx.scratch_arena_bytes() == 4096);
        // Calling use_batch_arena after an arena allocation in the same batch fails closed.
        CHECK_MSG(ctx.begin_batch(&err), err);
        CHECK(ctx.alloc_arena_scratch(64, &b1, &err));
        CHECK(!ctx.use_batch_arena(8192, &err));
        ctx.abort_batch();
        ctx.release_scratch_arena();
        CHECK(ctx.allocated_bytes() == base);
    }
    // max_gpu_bytes: a reservation past the cap fails closed and leaves no arena.
    MetalContext capped;
    CHECK_MSG(capped.init(&err, 1ull << 20), err);
    MetalBuffer hold;
    CHECK(capped.alloc(512 * 1024, &hold, &err));
    const uint64_t before = capped.allocated_bytes();
    CHECK(!capped.reserve_scratch_arena(1ull << 20, &err) && contains(err, "max_gpu_bytes"));
    CHECK(capped.scratch_arena_bytes() == 0 && capped.allocated_bytes() == before);
    CHECK_MSG(capped.reserve_scratch_arena(64 * 1024, &err), err);
    CHECK(capped.scratch_arena_bytes() == 64 * 1024);
    // Batch arena past max_gpu_bytes fails closed without leaking.
    CHECK_MSG(capped.begin_batch(&err), err);
    const uint64_t cap_bu = capped.batch_arena_uses();
    CHECK(!capped.use_batch_arena(1ull << 20, &err) && contains(err, "max_gpu_bytes"));
    CHECK(capped.batch_arena_uses() == cap_bu);
    capped.abort_batch();
    // A replaced reservation releases the old one first.
    CHECK_MSG(capped.reserve_scratch_arena(128 * 1024, &err), err);
    CHECK(capped.allocated_bytes() <= before + 128 * 1024 + 16384);
    hold.release();
    capped.release_scratch_arena();
    CHECK(capped.allocated_bytes() == 0);
}

// ===========================================================================
// 4b. QSA FlashDecoding kernel_qsa_attn (8 SIMD-groups per (head, t))
// ===========================================================================
namespace {

constexpr uint32_t kQsaNsg = kMetalQsaSimdGroups;

// Synthetic kernel_qsa_attn inputs laid out exactly as qsa_forward binds
// them: q [T][n_head][hd], K/V cache rows [cell][n_kv][hd], the gate read
// from an interleaved [q | gate] source (non-tight token stride, odd float
// offset), and the per-token block mask [T][nb].
struct AttnCase {
    uint32_t n_head = 0, n_kv = 0, hd = 0, pos0 = 0, T = 0;
    uint32_t ratio = 0;  // 0: indexer off (dense causal attention)
    uint32_t nb = 1;
    uint32_t gate_stride = 0, gate_head_stride = 0, gate_off = 0;
    std::vector<float> q, k, v, g;
    std::vector<uint32_t> mask;

    uint32_t cells() const { return pos0 + T; }
    bool kept(uint32_t t, uint32_t c) const {
        const uint32_t pos = pos0 + t;
        if (c > pos) return false;
        const uint32_t n_pool = ratio ? (pos + 1) / ratio : 0;
        return !(c < n_pool * ratio && mask[static_cast<size_t>(t) * nb + c / ratio] == 0u);
    }
};

enum class MaskMode { Random, EvenBlocks };

// budget = 0: dense (every complete block selected).
AttnCase make_attn(uint32_t n_head, uint32_t n_kv, uint32_t hd, uint32_t pos0, uint32_t T, uint32_t ratio,
                   uint32_t budget, MaskMode mode, uint64_t seed) {
    AttnCase a;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.hd = hd;
    a.pos0 = pos0;
    a.T = T;
    a.ratio = ratio;
    Rng r(seed);
    a.q = rand_f32(r, static_cast<size_t>(T) * n_head * hd, -1.0f, 1.0f);
    // Larger K spread -> peaky softmax, so the per-SIMD-group maxima differ.
    a.k = rand_f32(r, static_cast<size_t>(a.cells()) * n_kv * hd, -2.0f, 2.0f);
    a.v = rand_f32(r, static_cast<size_t>(a.cells()) * n_kv * hd, -1.0f, 1.0f);
    a.gate_head_stride = 2 * hd;
    a.gate_stride = n_head * 2 * hd + 5;
    a.gate_off = 3 + hd;
    a.g = rand_f32(r, static_cast<size_t>(T) * a.gate_stride + a.gate_off, -2.0f, 2.0f);
    if (ratio) {
        a.nb = std::max<uint32_t>(1, a.cells() / ratio);
        a.mask.assign(static_cast<size_t>(T) * a.nb, 0u);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t n_pool = (pos0 + t + 1) / ratio;
            uint32_t* m = a.mask.data() + static_cast<size_t>(t) * a.nb;
            if (mode == MaskMode::EvenBlocks) {
                // Ratio 4: only cells c % 8 in [0, 4) survive in complete
                // blocks, so SIMD-groups 4..7 see only the tail (or nothing).
                for (uint32_t b = 0; b < n_pool; ++b) m[b] = (b % 2 == 0) ? 1u : 0u;
            } else if (budget == 0 || n_pool <= budget) {
                for (uint32_t b = 0; b < n_pool; ++b) m[b] = 1u;
            } else {
                for (uint32_t j = 0; j < budget;) {
                    const uint32_t b = r.u32(n_pool);
                    if (!m[b]) {
                        m[b] = 1u;
                        ++j;
                    }
                }
            }
        }
    }
    return a;
}

// FP64 reference: softmax over the kept cells, times sigmoid(gate).
std::vector<double> ref_attn(const AttnCase& a) {
    const uint32_t hd = a.hd, grp = a.n_head / a.n_kv;
    std::vector<double> out(static_cast<size_t>(a.T) * a.n_head * hd, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    for (uint32_t t = 0; t < a.T; ++t) {
        for (uint32_t h = 0; h < a.n_head; ++h) {
            const float* qh = a.q.data() + (static_cast<size_t>(t) * a.n_head + h) * hd;
            const uint32_t kvh = h / grp;
            std::vector<double> s;
            std::vector<uint32_t> cells;
            for (uint32_t c = 0; c <= a.pos0 + t; ++c) {
                if (!a.kept(t, c)) continue;
                const float* kr = a.k.data() + (static_cast<size_t>(c) * a.n_kv + kvh) * hd;
                double d = 0;
                for (uint32_t i = 0; i < hd; ++i) d += static_cast<double>(qh[i]) * kr[i];
                s.push_back(d * scale);
                cells.push_back(c);
            }
            const double mx = *std::max_element(s.begin(), s.end());
            double l = 0;
            for (double& e : s) {
                e = std::exp(e - mx);
                l += e;
            }
            const float* gr = a.g.data() + static_cast<size_t>(t) * a.gate_stride + static_cast<size_t>(h) * a.gate_head_stride +
                              a.gate_off;
            for (uint32_t i = 0; i < hd; ++i) {
                double acc = 0;
                for (size_t j = 0; j < cells.size(); ++j) {
                    acc += s[j] * a.v[(static_cast<size_t>(cells[j]) * a.n_kv + kvh) * hd + i];
                }
                out[(static_cast<size_t>(t) * a.n_head + h) * hd + i] = acc / l * sigmoid_d(gr[i]);
            }
        }
    }
    return out;
}

// (t, s) pairs, pos >= QSA_NSG - 1 or not, where SIMD-group s visits no cell.
uint32_t empty_simdgroups(const AttnCase& a) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < a.T; ++t) {
        for (uint32_t s = 0; s < kQsaNsg; ++s) {
            bool any = false;
            for (uint32_t c = s; c <= a.pos0 + t && !any; c += kQsaNsg) any = a.kept(t, c);
            n += any ? 0u : 1u;
        }
    }
    return n;
}

// Runs kernel_qsa_attn as qsa_forward launches it: one launch over all T
// tokens, or (per_token) T single-token launches at pos0 + t. q / K / V are
// bound at 4-byte (not 16-byte) aligned offsets; out sits inside sentinel
// guard bands. Returns false (with err) on an encode failure.
bool run_attn(const AttnCase& a, bool per_token, std::vector<float>* out, bool* guards_ok, std::string* err) {
    constexpr size_t kPre = 7, kPost = 13;
    const size_t n_out = static_cast<size_t>(a.T) * a.n_head * a.hd;
    std::vector<float> qpad(1, 0.0f), kpad(3, 0.0f), vpad(5, 0.0f);
    qpad.insert(qpad.end(), a.q.begin(), a.q.end());
    kpad.insert(kpad.end(), a.k.begin(), a.k.end());
    vpad.insert(vpad.end(), a.v.begin(), a.v.end());
    std::vector<uint32_t> mk = a.ratio ? a.mask : std::vector<uint32_t>(1, 0u);
    MetalBuffer qb = up_f32(qpad), kb = up_f32(kpad), vb = up_f32(vpad), gb = up_f32(a.g),
                mb = up_bytes(mk.data(), mk.size() * sizeof(uint32_t)),
                ob = up_guarded(std::vector<float>(n_out, kSentinel), kPre, kPost, kSentinel);
    const MetalBinding kbind(kb, 3 * 4ull), vbind(vb, 5 * 4ull);
    const bool ok = g_ctx->run_batch(
        [&] {
            const uint32_t n_launch = per_token ? a.T : 1, tok = per_token ? 1 : a.T;
            for (uint32_t i = 0; i < n_launch; ++i) {
                MetalAttnParams ap{};
                ap.n_head = a.n_head;
                ap.n_kv = a.n_kv;
                ap.hd = a.hd;
                ap.n_tok = tok;
                ap.pos0 = a.pos0 + i;
                ap.ratio = a.ratio ? a.ratio : 1;
                ap.nb = a.nb;
                ap.use_mask = a.ratio ? 1u : 0u;
                ap.gate_stride = a.gate_stride;
                ap.gate_head_stride = a.gate_head_stride;
                ap.gate_off = a.gate_off;
                ap.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(a.hd)));
                const uint64_t qo = 4ull * (1 + static_cast<uint64_t>(i) * a.n_head * a.hd);
                const uint64_t mo = a.ratio ? 4ull * i * a.nb : 0;
                const uint64_t go = 4ull * i * a.gate_stride;
                const uint64_t oo = 4ull * (kPre + static_cast<uint64_t>(i) * a.n_head * a.hd);
                if (!g_ctx->encode("kernel_qsa_attn",
                                   {MetalBinding(qb, qo), kbind, vbind, MetalBinding(mb, mo), MetalBinding(gb, go),
                                    MetalBinding(ob, oo)},
                                   &ap, sizeof(ap), MetalGrid{a.n_head, tok, 1},
                                   MetalGrid{kMetalQsaSimdGroups * kMetalSimdWidth, 1, 1}, err)) {
                    return false;
                }
            }
            return true;
        },
        err);
    if (!ok) return false;
    const auto all = rd_f32(ob, kPre + n_out + kPost);
    *guards_ok = sentinels_intact(all, kPre, n_out);
    out->assign(all.begin() + kPre, all.begin() + static_cast<ptrdiff_t>(kPre + n_out));
    return true;
}

double g_worst_attn = 0.0, g_worst_qsa = 0.0;

// GPU (single launch + per-token launches) vs FP64; per-token == single
// launch bit-for-bit. Returns the number of empty (t, SIMD-group) pairs.
uint32_t attn_case(const AttnCase& a, const std::string& label) {
    std::string err;
    std::vector<float> one, steps;
    bool g1 = false, g2 = false;
    CHECK_MSG(run_attn(a, false, &one, &g1, &err), label + ": " + err);
    CHECK_MSG(run_attn(a, true, &steps, &g2, &err), label + ": " + err);
    CHECK_MSG(g1 && g2, label + ": write outside out");
    const auto want = ref_attn(a);
    const double e = max_abs_err(one, want);
    g_worst_attn = std::max(g_worst_attn, e);
    CHECK_MSG(e <= 1e-4, label + " vs FP64 " + errs(e));
    CHECK_MSG(one.size() == steps.size() && std::memcmp(one.data(), steps.data(), one.size() * sizeof(float)) == 0,
              label + ": per-token launches differ from one launch (partition must depend only on c and pos)");
    return empty_simdgroups(a);
}

}  // namespace

static void test_qsa_flash_kernel() {
    // The MSL partition width is the host launch width.
    CHECK(contains(metal_shader_source(), "#define QSA_NSG " + std::to_string(kMetalQsaSimdGroups) + "\n"));
    CHECK(kMetalQsaSimdGroups * kMetalSimdWidth == 256);
    const auto& fw = metal_forward_kernel_names();
    CHECK(std::count(fw.begin(), fw.end(), std::string("kernel_qsa_attn")) == 1);

    // hd = 64 (generic path), pos 0..63 in one launch: pos 0, 1, 3 < 7
    // leave SIMD-groups empty, 7 / 8 are the first full rounds, 63 the last.
    // pos 0..6 alone leave 7 + 6 + ... + 1 = 28 (t, SIMD-group) pairs empty.
    const uint32_t warmup = attn_case(make_attn(4, 2, 64, 0, 64, 0, 0, MaskMode::Random, 11), "hd64 dense pos 0..63");
    CHECK_MSG(warmup == 28, "dense pos 0..63 empty SIMD-groups: " + std::to_string(warmup));
    attn_case(make_attn(4, 2, 64, 0, 64, 4, 2, MaskMode::Random, 12), "hd64 block-4 budget 2 pos 0..63");
    // Even blocks only: SIMD-groups 4..7 see only the incomplete tail, so
    // many of them are empty well past pos 7 (all four at pos 63).
    const uint32_t even = attn_case(make_attn(4, 2, 64, 0, 64, 4, 0, MaskMode::EvenBlocks, 13), "hd64 even blocks");
    CHECK_MSG(even > 28 + 20, "even-block mask should empty SIMD-groups: " + std::to_string(even));
    for (uint32_t pos : {0u, 1u, 3u, 7u, 8u, 63u}) {
        attn_case(make_attn(4, 2, 64, pos, 1, 4, 2, MaskMode::Random, 20 + pos), "hd64 block-4 pos " + std::to_string(pos));
    }

    // hd = 256 (register fast path), real head layout 16 / 2.
    attn_case(make_attn(16, 2, 256, 0, 65, 4, 4, MaskMode::Random, 31), "hd256 block-4 budget 4 pos 0..64");
    attn_case(make_attn(16, 2, 256, 0, 65, 4, 0, MaskMode::EvenBlocks, 32), "hd256 even blocks pos 0..64");
    attn_case(make_attn(16, 2, 256, 520, 1, 4, 16, MaskMode::Random, 33), "hd256 block-4 budget 16 pos 520");
    attn_case(make_attn(16, 2, 256, 520, 1, 0, 0, MaskMode::Random, 34), "hd256 dense pos 520");
    attn_case(make_attn(16, 2, 256, 1021, 4, 0, 0, MaskMode::Random, 35), "hd256 dense pos 1021..1024");
    attn_case(make_attn(16, 2, 256, 4093, 3, 4, 64, MaskMode::Random, 36), "hd256 block-4 budget 64 pos 4093..4095");

    // Generic path: partial lanes (80), two merge passes (320, 512).
    attn_case(make_attn(4, 1, 80, 0, 20, 4, 2, MaskMode::Random, 41), "hd80 block-4 pos 0..19");
    attn_case(make_attn(4, 2, 320, 0, 20, 4, 2, MaskMode::Random, 42), "hd320 block-4 pos 0..19");
    attn_case(make_attn(2, 1, 512, 0, 16, 0, 0, MaskMode::Random, 43), "hd512 dense pos 0..15");
    attn_case(make_attn(2, 1, 512, 0, 16, 4, 1, MaskMode::Random, 44), "hd512 block-4 budget 1 pos 0..15");
    attn_case(make_attn(2, 1, 512, 300, 2, 0, 0, MaskMode::Random, 45), "hd512 dense pos 300..301");
    std::printf("    attention kernel: max |err| vs FP64 = %.3g\n", g_worst_attn);

    // NaN fail-loud: a NaN K or V at a visited cell reaches the output (an
    // empty SIMD-group is skipped, a NaN partial is not); a NaN in a cell
    // the mask drops does not. Cell 3 is SIMD-group 3's first cell.
    for (uint32_t hd : {64u, 256u}) {
        for (int which = 0; which < 3; ++which) {  // 0: K, 1: V (dim 5), 2: K in a masked block
            AttnCase a = make_attn(4, 2, hd, 0, 24, which == 2 ? 4 : 0, 0, MaskMode::Random, 50 + which);
            if (which == 2) {
                for (uint32_t t = 0; t < a.T; ++t) {
                    if ((t + 1) / 4 >= 2) a.mask[static_cast<size_t>(t) * a.nb + 0] = 0u;  // drop block 0
                }
            }
            AttnCase clean = a;
            const size_t cell3 = static_cast<size_t>(3) * a.n_kv * hd;  // kv head 0
            if (which == 1) {
                a.v[cell3 + 5] = NAN;
            } else {
                a.k[cell3 + 7] = NAN;
            }
            std::vector<float> got;
            bool guards = false;
            std::string err;
            if (!run_attn(a, false, &got, &guards, &err)) {
                CHECK_MSG(false, err);
                continue;
            }
            const auto want = ref_attn(clean);
            bool pattern = guards;
            double e = 0.0;
            for (uint32_t t = 0; t < a.T; ++t) {
                for (uint32_t h = 0; h < a.n_head; ++h) {
                    for (uint32_t i = 0; i < hd; ++i) {
                        const size_t o = (static_cast<size_t>(t) * a.n_head + h) * hd + i;
                        const bool hit = h / (a.n_head / a.n_kv) == 0 && a.kept(t, 3) && (which != 1 || i == 5);
                        if (std::isnan(got[o]) != hit) pattern = false;
                        if (!hit) e = std::max(e, std::fabs(static_cast<double>(got[o]) - want[o]));
                    }
                }
            }
            const std::string L = "hd" + std::to_string(hd) + (which == 0 ? " NaN K" : which == 1 ? " NaN V" : " masked NaN K");
            CHECK_MSG(pattern, L + ": NaN propagation pattern wrong");
            CHECK_MSG(e <= 1e-4, L + ": finite outputs vs FP64 " + errs(e));
        }
    }
}

// mtl::qsa_forward end to end (projections, norm / RoPE, KV cache, Block-4
// indexer, FlashDecoding attention, output projection) vs the independent
// FP64 RefQsa of tests/test_slice3.mm.
static void flash_forward_case(const mtl::QsaDims& d, uint32_t T, uint64_t seed, int shift, bool steps,
                               const char* label) {
    QsaFixture f;
    f.d = d;
    f.init(seed, GGMLType::Q4_K, GGMLType::Q8_0, shift);
    Rng r(seed * 7 + 1);
    const auto x = rand_f32(r, static_cast<size_t>(d.n_embd) * T, -1.0f, 1.0f);
    RefQsa ref;
    ref.bind(f);
    std::vector<double> want;
    for (uint32_t t = 0; t < T; ++t) {
        const auto y = ref.step(to_d(x.data() + static_cast<size_t>(t) * d.n_embd, d.n_embd));
        want.insert(want.end(), y.begin(), y.end());
    }
    const std::string L = std::string(label) + ": ";
    std::printf("    %s: max |y| %.3g\n", label, max_abs(want));
    CHECK_MSG(max_abs(want) > 0.05, L + "fixture output too small");

    mtl::QsaCache cache;
    std::string err;
    CHECK_MSG(cache.init(*g_ctx, d, &err), err);
    std::vector<float> y_pre, y_pd, y_chunks, y_step;
    std::vector<std::vector<uint32_t>> masks;
    CHECK_MSG(run_qsa(f, false, x, T, {T}, &cache, &y_pre, &err, &masks), L + err);
    cache.reset();
    CHECK_MSG(run_qsa(f, false, x, T, {T - 1, 1}, &cache, &y_pd, &err), L + err);
    // Multi-token chunks only (every projection on the GEMM path), so the
    // whole layer must reproduce the single prefill bit-for-bit.
    std::vector<uint32_t> chunks;
    for (uint32_t left = T, i = 0; left > 0; ++i) {
        uint32_t c = std::min<uint32_t>(left, (i % 2 == 0) ? 9 : 4);
        if (left - c == 1) ++c;
        chunks.push_back(c);
        left -= c;
    }
    cache.reset();
    CHECK_MSG(run_qsa(f, false, x, T, chunks, &cache, &y_chunks, &err), L + err);
    if (steps) {
        cache.reset();
        CHECK_MSG(run_qsa(f, false, x, T, std::vector<uint32_t>(T, 1), &cache, &y_step, &err), L + err);
    }

    // The reference attends the same cells the GPU indexer selected.
    if (d.indexer()) {
        bool same = masks.size() == T;
        uint32_t sparse_steps = 0;
        for (uint32_t t = 0; same && t < T; ++t) {
            const uint32_t n_pool = (t + 1) / d.ratio;
            for (uint32_t b = 0; b < masks[t].size(); ++b) {
                if (masks[t][b] != (b < n_pool ? ref.sel[t][b] : 0u)) same = false;
            }
            sparse_steps += n_pool > d.budget() ? 1u : 0u;
        }
        CHECK_MSG(same, L + "GPU block-selection mask differs from the reference");
        CHECK_MSG(sparse_steps > 0, L + "indexer never masked a block");
    }
    double e = max_abs_err(y_pre, want);
    g_worst_qsa = std::max(g_worst_qsa, e);
    CHECK_MSG(e <= 1e-4, L + "prefill vs FP64 " + errs(e));
    e = max_abs_err(y_pd, want);
    g_worst_qsa = std::max(g_worst_qsa, e);
    CHECK_MSG(e <= 1e-4, L + "prefill+decode vs FP64 " + errs(e));
    CHECK_MSG(std::memcmp(y_chunks.data(), y_pre.data(), y_pre.size() * sizeof(float)) == 0,
              L + "chunked prefill differs from one prefill (bits)");
    if (steps) {
        e = max_abs_err(y_step, want);
        g_worst_qsa = std::max(g_worst_qsa, e);
        CHECK_MSG(e <= 1e-4, L + "decode steps vs FP64 " + errs(e));
        // GEMM vs GEMV projections round differently (<= 1e-5, test_mv_mm_agree);
        // the attention itself is launch-invariant (test_qsa_flash_kernel).
        e = max_abs_err(y_pd, y_step);
        CHECK_MSG(e <= 1e-6, L + "prefill+decode vs steps " + errs(e));
        const size_t last = static_cast<size_t>(T - 1) * d.n_embd;
        e = max_abs_err(std::vector<float>(y_pd.begin() + static_cast<ptrdiff_t>(last), y_pd.end()),
                        std::vector<float>(y_step.begin() + static_cast<ptrdiff_t>(last), y_step.end()));
        CHECK_MSG(e <= 1e-6, L + "decode token vs step " + errs(e));
    }
}

static mtl::QsaDims flash_dims(uint32_t n_embd, uint32_t n_head, uint32_t n_kv, uint32_t hd, uint32_t rope,
                               uint32_t max_ctx, uint32_t idx_dim, uint32_t top_k) {
    mtl::QsaDims d;
    d.n_embd = n_embd;
    d.n_head = n_head;
    d.n_kv = n_kv;
    d.head_dim = hd;
    d.rope_dim = rope;
    d.rope_base = 10000000.0f;
    d.eps = 1e-6f;
    d.max_ctx = max_ctx;
    d.idx_n_head = 4;
    d.idx_dim = idx_dim;
    d.idx_rope_dim = idx_dim / 2;
    d.ratio = 4;
    d.top_k = top_k;
    return d;
}

static void test_qsa_flash_forward() {
    // hd = 64: positions 0..63 (0, 1, 3, 7, 8, 63 included), budget 2 blocks.
    flash_forward_case(flash_dims(256, 4, 2, 64, 32, 64, 32, 8), 64, 501, 4, true, "hd64 sparse");
    // Real head layout (16 / 2, hd 256, rope 64): positions 0..64, budget 4.
    flash_forward_case(flash_dims(512, 16, 2, 256, 64, 65, 128, 16), 65, 502, 5, true, "hd256 real dims");
    // Long context: query at pos 520 over 130 complete blocks, 16 kept.
    flash_forward_case(flash_dims(256, 16, 2, 256, 64, 521, 128, 64), 521, 503, 5, true, "hd256 pos 520");
    // hd = 512 (generic two-pass merge): positions 0..15, budget 1.
    flash_forward_case(flash_dims(256, 2, 1, 512, 64, 16, 64, 4), 16, 504, 4, true, "hd512");
    std::printf("    qsa_forward: max |err| vs FP64 = %.3g\n", g_worst_qsa);
}

// ===========================================================================
// 5. Full synthetic 4-layer model on the arena + fast kernels
// ===========================================================================
static void test_model_arena_parity() {
    ensure_synth_files();
    const uint32_t V = synth_model().n_vocab, T = static_cast<uint32_t>(g_prompt.size());
    std::string err;
    for (const std::string* path : {&g_unmerged_path, &g_merged_path}) {
        Qwen4Engine eng;
        CHECK_MSG(load_engine(eng, *path, &err), err);
        MetalContext& ctx = eng.context();
        const uint64_t arena = ctx.scratch_arena_bytes();
        CHECK_MSG(arena > 0 && arena < (8ull << 20), "arena " + std::to_string(arena));
        const uint64_t resident = eng.allocated_bytes();
        // Prefill of 16 tokens (= the arena's token budget): zero fallbacks.
        uint64_t fb = ctx.arena_fallbacks();
        std::vector<float> logits;
        CHECK_MSG(eng.forward(g_prompt, &logits, &err, true), err);
        CHECK_MSG(ctx.arena_fallbacks() == fb, "T=16 prefill overflowed the arena");
        const double e = max_abs_err(logits, g_ref);
        CHECK_MSG(e <= 1e-3, "arena prefill vs FP64 reference " + errs(e));
        CHECK_MSG(eng.allocated_bytes() == resident, "forward leaked GPU memory");
        // Decode: every step runs entirely inside the arena.
        CHECK_MSG(eng.reset_state(&err), err);
        fb = ctx.arena_fallbacks();
        double ed = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> l;
            CHECK_MSG(eng.forward({&g_prompt[t], 1}, &l, &err), err);
            const std::vector<double> want(g_ref.begin() + static_cast<ptrdiff_t>(t) * V,
                                           g_ref.begin() + static_cast<ptrdiff_t>(t + 1) * V);
            ed = std::max(ed, max_abs_err(l, want));
        }
        CHECK_MSG(ctx.arena_fallbacks() == fb, "T=1 decode overflowed the arena");
        CHECK_MSG(ed <= 1e-3, "arena decode vs FP64 reference " + errs(ed));
        CHECK(eng.allocated_bytes() == resident);
        eng.unload();
        CHECK_MSG(eng.allocated_bytes() == 0, "unload left " + std::to_string(eng.allocated_bytes()) + " bytes");
        CHECK(eng.context().scratch_arena_bytes() == 0);
    }

    // A 40-token prefill in one micro-batch acquires one batch-scoped arena
    // (zero per-layer fallbacks, recycled across every layer and freed at
    // batch end); with max_ubatch = 16 it stays on the persistent arena.
    const auto prompt = synth_prompt(40, 4242);
    const auto ref = ref_logits(prompt);
    for (uint32_t ub : {256u, 16u}) {
        Qwen4Engine eng;
        CHECK_MSG(load_engine(eng, g_unmerged_path, &err, ub), err);
        const uint64_t resident = eng.allocated_bytes();
        const uint64_t fb = eng.context().arena_fallbacks();
        const uint64_t bu = eng.context().batch_arena_uses();
        std::vector<float> logits;
        CHECK_MSG(eng.forward(prompt, &logits, &err, true), err);
        const double e = max_abs_err(logits, ref);
        CHECK_MSG(e <= 1e-3, "ubatch " + std::to_string(ub) + " T=40 vs FP64 " + errs(e));
        CHECK_MSG(eng.context().arena_fallbacks() == fb, "ubatch " + std::to_string(ub) + " fell back outside arena");
        if (ub == 256) {
            CHECK_MSG(eng.context().batch_arena_uses() == bu + 1, "T=40 should use one batch-scoped arena");
        } else {
            CHECK_MSG(eng.context().batch_arena_uses() == bu, "16-token micro-batches should not need a batch arena");
        }
        CHECK(eng.allocated_bytes() == resident);
        eng.unload();
        CHECK(eng.allocated_bytes() == 0);
    }
    // Tight GPU cap on a single T = 40 prefill chunk: passes with batch-arena
    // layer reuse (4 layers share one ~3x-of-16-tok arena instead of 4x copies).
    {
        Qwen4Engine probe;
        CHECK_MSG(load_engine(probe, g_merged_path, &err, 256), err);
        const uint64_t res = probe.allocated_bytes();
        const uint64_t a16 = probe.context().scratch_arena_bytes();
        probe.unload();
        // Budget allows resident + one batch arena (~2.6 * a16) + small staging,
        // far below 4x unrecycled layers.
        EngineOptions eo;
        eo.max_ctx = 64;
        eo.max_ubatch = 256;
        eo.max_gpu_bytes = res + a16 * 3 + (256ull << 10);
        Qwen4Engine eng;
        CHECK_MSG(eng.load(g_merged_path, eo, &err), err);
        std::vector<float> logits;
        CHECK_MSG(eng.forward(prompt, &logits, &err, false), err);
        CHECK(eng.context().arena_fallbacks() == 0 && eng.context().batch_arena_uses() == 1);
        CHECK(eng.allocated_bytes() == res);
        eng.unload();
        CHECK(eng.allocated_bytes() == 0);
    }
}

// ===========================================================================
// 6. Profiles + host RAM probe
// ===========================================================================
static void test_profiles_and_ram() {
    constexpr uint64_t GiB = 1ull << 30;
    const HostProfile* mb = find_host_profile("macbook");
    const HostProfile* m1 = find_host_profile("m1-32gb");
    const HostProfile* st = find_host_profile("studio");
    CHECK(mb && m1 && st);
    if (!mb || !m1 || !st) return;
    CHECK(mb->max_gpu_bytes == 38 * GiB && mb->min_free_ram_bytes == 2 * GiB && mb->max_ctx == 32768 &&
          mb->max_ubatch == 512 && mb->idle_unload_sec == 0);
    CHECK(m1->max_gpu_bytes == 20937965568ull && m1->min_free_ram_bytes == 2 * GiB && m1->max_ctx == 4096 &&
          m1->max_ubatch == 128 && m1->idle_unload_sec == 300);
    CHECK(st->max_gpu_bytes == 38 * GiB && st->min_free_ram_bytes == 16 * GiB && st->max_ctx == 32768 &&
          st->max_ubatch == 512 && st->idle_unload_sec == 120);
    // Post-load floor semantics: the Studio floor plus the 20.41 GiB Q4_K_M
    // resident weights must fit the ~37 GiB available with Ollama idle and
    // must not fit when ~23 GiB less is available.
    const uint64_t q4km = 2041ull * GiB / 100;
    CHECK(st->min_free_ram_bytes + q4km <= 37 * GiB);
    CHECK(st->min_free_ram_bytes + q4km > 23 * GiB);

    uint64_t avail = 0;
    std::string err;
    CHECK_MSG(host_available_ram_bytes(&avail, &err), err);
    CHECK(!host_available_ram_bytes(nullptr, &err));
    const uint64_t phys = static_cast<uint64_t>([[NSProcessInfo processInfo] physicalMemory]);
    CHECK_MSG(avail > 0 && avail <= phys, std::to_string(avail));
    HostRamInfo info;
    CHECK(host_ram_info(&info, &err));
    CHECK(info.physical_bytes == phys);
    CHECK(info.available_bytes == std::min(phys, info.free_unused_bytes + info.speculative_bytes + info.inactive_bytes));
    const mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool ok = host_page_size(host, &page) == KERN_SUCCESS &&
                    host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &count) ==
                        KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    CHECK(ok);
    if (ok) {
        const uint64_t want = (static_cast<uint64_t>(vs.free_count) + vs.inactive_count) * page;
        uint64_t again = 0;
        CHECK(host_available_ram_bytes(&again, &err));
        const uint64_t diff = again > want ? again - want : want - again;
        CHECK_MSG(diff <= GiB, "probe " + std::to_string(again) + " vs vm_stat sum " + std::to_string(want));
    }
}

// ===========================================================================
// 7. max_tokens default (CLI, ServerOptions, /health) + Private Chat UI
// ===========================================================================
static std::string http_get(uint16_t port, const std::string& path) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return std::string();
    timeval tv{};
    tv.tv_sec = 10;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::string out;
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
        const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                                "\r\nConnection: close\r\n\r\n";
        if (::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size())) {
            char buf[8192];
            for (;;) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                out.append(buf, static_cast<size_t>(n));
            }
        }
    }
    ::close(fd);
    const size_t he = out.find("\r\n\r\n");
    return he == std::string::npos ? std::string() : out.substr(he + 4);
}

static uint64_t health_max_tokens(uint32_t configured, bool set) {
    ServerOptions o;
    o.model_path = g_unmerged_path;
    o.port = 0;
    o.lazy_load = true;  // /health without loading the model
    o.engine.max_ctx = 64;
    o.log = [](const std::string&) {};
    if (set) o.max_tokens = configured;
    Server srv(o);
    std::string err;
    if (!srv.start(&err)) {
        CHECK_MSG(false, "server start: " + err);
        return 0;
    }
    const std::string body = http_get(srv.bound_port(), "/health");
    srv.stop();
    json::Value h;
    if (!json::parse(body, &h, &err)) {
        CHECK_MSG(false, "health json: " + err + " body " + body);
        return 0;
    }
    uint64_t v = 0;
    const json::Value* mt = h.find("max_tokens");
    CHECK_MSG(mt && mt->as_u64(&v), body);
    return v;
}

static void test_max_tokens_and_ui() {
    ensure_synth_files();
    CHECK(ServerOptions().max_tokens == 4096);
    CHECK(health_max_tokens(0, false) == 4096);
    CHECK(health_max_tokens(3000, true) == 3000);  // custom --max-tokens reaches the UI sync

    // CLI default and help text.
    CHECK_MSG(!g_bin.empty(), "test_slice5 needs the qwen4-metal binary path as argv[1]");
    if (!g_bin.empty()) {
        std::string out;
        if (FILE* p = ::popen(("'" + g_bin + "' --help 2>&1").c_str(), "r")) {
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
            ::pclose(p);
        }
        CHECK_MSG(contains(out, "--max-tokens N") && contains(out, "(default 4096)"), out);
        CHECK(!contains(out, "(default 512)"));
    }

    const std::string html(private_chat_html());
    const std::string l = lower(html);
    // Max tokens selector: presets, 4096 default, synced once from /health.
    CHECK(contains(html, "<select id=\"max-tokens\""));
    for (const char* v : {"512", "1024", "2048", "8192"}) {
        CHECK_MSG(contains(html, std::string("<option value=\"") + v + "\">" + v + "</option>"), v);
    }
    CHECK(contains(html, "<option value=\"4096\" selected>4096</option>"));
    CHECK(contains(html, "max_tokens: Number(maxTokSel.value)"));
    CHECK(contains(html, "h.max_tokens") && contains(html, "maxTokSynced = true") &&
          contains(html, "syncMaxTokens(h.max_tokens)"));
    CHECK(contains(html, "(server default)"));  // custom --max-tokens value appended as an option
    // Unmistakable length-cutoff notice, distinguishing open reasoning.
    CHECK(contains(html, "j.finish === 'length'"));
    CHECK(contains(html, "split(t.text, t.think).open"));
    CHECK(contains(html, "during Reasoning (before final answer)"));
    CHECK(contains(html, "raise Max tokens or set Thinking to Off"));
    CHECK(contains(html, "(raise Max tokens or continue)"));
    CHECK(contains(html, "el('div', 'cutoff', cut)"));
    // Still textContent-only, no injection sinks, no external URLs.
    for (const char* bad : {"innerhtml", "outerhtml", "insertadjacenthtml", "document.write", "eval(", "://", "src=",
                            "navigator.", "localstorage"}) {
        CHECK_MSG(!contains(l, bad), bad);
    }
}

// ===========================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice5\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice5_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();
        auto cleanup = [] {
            for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
            ::rmdir(g_tmpdir.c_str());
        };

        if (!MetalContext::device_available()) {
            run_test("profiles: calibrated floors + host RAM probe", test_profiles_and_ram);
            std::printf("test_slice5: no Metal device (GPU checks skipped; %d host checks %s)\n", g_checks,
                        g_failures ? "FAILED" : "passed");
            cleanup();
            return g_failures ? 1 : 0;
        }
        MetalContext ctx;
        std::string err;
        if (!ctx.init(&err)) {
            std::fprintf(stderr, "test_slice5: Metal init failed: %s\n", err.c_str());
            return 1;
        }
        g_ctx = &ctx;
        std::printf("  device: %s\n", ctx.device_name().c_str());
        run_test("perf: 22 mul_mv / mul_mv_id kernels, pinned lists", test_perf_inventory);
        run_test("matmul: 11 types, T=1/5/13/32, offsets, tails", test_mul_mat_fast);
        run_test("matmul: GEMM token == per-token GEMV", test_mv_mm_agree);
        run_test("matmul: split-K policy, merged == separate bits", test_split_policy);
        run_test("moe: mul_mat_id 11 types, T=1/5, OOB -> NaN", test_mul_mat_id_fast);
        run_test("arena: align, mark/rewind, fallback, cap, release", test_scratch_arena);
        run_test("qsa: FlashDecoding kernel, edges, masks, hd 64-512", test_qsa_flash_kernel);
        run_test("qsa: FlashDecoding qsa_forward vs FP64 (pos 520)", test_qsa_flash_forward);
        run_test("model: 4-layer parity on arena + fast kernels", test_model_arena_parity);
        run_test("model: slice 3 mid-prefill budget guard", test_model_unload_and_guards);
        run_test("profiles: calibrated floors + host RAM probe", test_profiles_and_ram);
        run_test("ui: max_tokens 4096 default, selector, cutoff", test_max_tokens_and_ui);

        g_ctx = nullptr;
        cleanup();
        if (g_failures) {
            std::printf("test_slice5: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice5: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
