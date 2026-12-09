// Slice 5 suite (specs/SLICE-5-PERF-PROFILES.md): fast T == 1 GEMV /
// indexed-expert kernels (mul_mv_*, mul_mv_id_*) and the upgraded GEMM path
// (mul_mm_*, mul_mm_id_*) against an independent FP64 reference for all 11
// weight formats (aligned + unaligned dims, non-zero offsets, partial tail
// threadgroups, out-of-range expert -> NaN, guard bands against OOB reads /
// writes), the persistent Metal scratch arena (alignment, mark / rewind,
// fallback, max_gpu_bytes, release), the full synthetic 4-layer qwen4exp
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
    // A replaced reservation releases the old one first.
    CHECK_MSG(capped.reserve_scratch_arena(128 * 1024, &err), err);
    CHECK(capped.allocated_bytes() <= before + 128 * 1024 + 16384);
    hold.release();
    capped.release_scratch_arena();
    CHECK(capped.allocated_bytes() == 0);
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

    // A 40-token prefill in one micro-batch overflows the 16-token arena and
    // falls back to per-batch scratch; with max_ubatch = 16 it never does.
    const auto prompt = synth_prompt(40, 4242);
    const auto ref = ref_logits(prompt);
    for (uint32_t ub : {256u, 16u}) {
        Qwen4Engine eng;
        CHECK_MSG(load_engine(eng, g_unmerged_path, &err, ub), err);
        const uint64_t resident = eng.allocated_bytes();
        const uint64_t fb = eng.context().arena_fallbacks();
        std::vector<float> logits;
        CHECK_MSG(eng.forward(prompt, &logits, &err, true), err);
        const double e = max_abs_err(logits, ref);
        CHECK_MSG(e <= 1e-3, "ubatch " + std::to_string(ub) + " T=40 vs FP64 " + errs(e));
        if (ub == 256) {
            CHECK_MSG(eng.context().arena_fallbacks() > fb, "T=40 should overflow the arena");
        } else {
            CHECK_MSG(eng.context().arena_fallbacks() == fb, "16-token micro-batches overflowed the arena");
        }
        CHECK(eng.allocated_bytes() == resident);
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
    CHECK(mb->max_gpu_bytes == 38 * GiB && mb->min_free_ram_bytes == 2 * GiB && mb->max_ctx == 8192 &&
          mb->max_ubatch == 256 && mb->idle_unload_sec == 0);
    CHECK(m1->max_gpu_bytes == 20937965568ull && m1->min_free_ram_bytes == 2 * GiB && m1->max_ctx == 4096 &&
          m1->max_ubatch == 128 && m1->idle_unload_sec == 300);
    CHECK(st->max_gpu_bytes == 38 * GiB && st->min_free_ram_bytes == 16 * GiB && st->max_ctx == 8192 &&
          st->max_ubatch == 256 && st->idle_unload_sec == 120);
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
    // The probe counts free + inactive + speculative + purgeable pages.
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
        const uint64_t want = (static_cast<uint64_t>(vs.free_count) + vs.inactive_count + vs.speculative_count +
                               vs.purgeable_count) * page;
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
    CHECK(contains(html, "raise Max tokens or uncheck Thinking"));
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
