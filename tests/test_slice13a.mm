#define SLICE7_MAIN test_slice7_main
#include "test_slice7.mm"
#include "synthetic_mtp.hpp"
#import <Metal/Metal.h>

namespace {
MetalMulMatParams params(GGMLType type, uint32_t in, uint32_t rows, uint32_t E, uint32_t k, uint32_t T, bool bc) {
    uint64_t rb = 0;
    CHECK(ggml_row_bytes(type, in, &rb));
    return {rb, rb * rows, in, rows, T, (in + 15) / 16, E, k, uint32_t(bc), metal_mat_split(in)};
}

void grouping() {
    using namespace mtl;
    std::string err;
    Rng rng(131);
    constexpr uint32_t K = 8, rows = 5;
    for (auto type : {GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q4_0, GGMLType::Q5_0,
                      GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K,
                      GGMLType::IQ4_NL, GGMLType::IQ4_XS}) {
        // Partial float units, incomplete row groups and both split-K widths.
        const uint32_t in = type == GGMLType::F32 ? 259 : type == GGMLType::F16 ? 2049 :
                            type == GGMLType::Q6_K ? 4096 : 256;
        const uint32_t E = type == GGMLType::Q4_K ? 1024 : 17;
        const auto raw = make_weights(type, in, E*rows, rng, 4);
        auto w = up_u8(raw);
        const auto host_x = rand_f32(rng, 256*K*in, -1, 1);
        auto x = up_f32(host_x);
        const auto cpu = deq_rows(type, raw, in, rows);
        for (uint32_t T : {1, 7, 16, 32, 64, 128, 256}) {
            const uint32_t n = K*T, bound = moe_max_tiles(n, E);
            auto pairs = zeros(n), tiles = zeros(4*bound), meta = zeros(1);
            auto ref = zeros(n*rows), got = zeros(n*rows), actual = zeros(n*rows);
            for (int dist = 0; dist < 4; ++dist) {
                std::vector<uint32_t> routes(n);
                std::vector<std::vector<uint32_t>> buckets(E+1);
                for (uint32_t i = 0; i < n; ++i) {
                    uint32_t e = i % E;
                    if (dist == 1 && i % 7) e = 0;
                    if (dist == 2) e = 0;
                    if (dist == 3 && i % 3) e = i % 2 ? E : UINT32_MAX;
                    routes[i] = e;
                    buckets[std::min(e,E)].push_back(i);
                }
                auto ids = up_bytes(routes.data(), n*4);
                for (bool bc : {false, true}) {
                    auto p = params(type, in, rows, E, K, T, bc);
                    const uint32_t prep[] = {n, E};
                    const uint32_t block = kMetalMmRowsPerTG / p.split, gx = (rows + block-1) / block;
                    const std::string suffix = metal_type_suffix(type);
                    auto& ctx = *g_ctx;
                    CHECK_MSG(ctx.run_batch([&] {
                        return ctx.encode("kernel_moe_group_pairs", {ids,pairs,tiles,meta}, prep, sizeof(prep),
                                          {1}, {256}, &err) &&
                               ctx.encode("mul_mm_id_grp_" + suffix, {w,x,got,pairs,tiles,meta}, &p, sizeof(p),
                                          {gx,bound}, {128}, &err) &&
                               ctx.encode("mul_mm_id_" + suffix, {w,x,ref,ids}, &p, sizeof(p), {gx,n}, {128}, &err) &&
                               mul_mat_id(ctx, type, w, in, rows, E, ids, K, x, bc, T, actual, &err);
                    }, &err), err);
                    if (g_failures) return;
                    const auto perm = rd_u32(pairs, n);
                    const auto* desc = static_cast<const MoeTileDesc*>(tiles.data());
                    uint32_t off = 0, tile = 0;
                    for (uint32_t e = 0; e <= E; ++e) {
                        const auto& b = buckets[e];
                        CHECK(std::equal(b.begin(), b.end(), perm.begin()+off));
                        for (size_t j = 0; j < b.size(); j += 8) {
                            CHECK(tile < bound);
                            if (tile >= bound) return;
                            const auto& d = desc[tile++];
                            CHECK(d.expert == (e == E ? UINT32_MAX : e) && d.start == off+j &&
                                  d.count == std::min<size_t>(8,b.size()-j));
                        }
                        off += b.size();
                    }
                    CHECK(rd_u32(meta,1)[0] == tile);
                    const auto baseline = rd_f32(ref,n*rows);
                    for (auto* out : {&got,&actual}) {
                        const auto result = rd_f32(*out,n*rows);
                        bool exact = true;
                        for (uint32_t i = 0; i < n*rows; ++i) {
                            if (routes[i/rows] >= E) exact &= std::isnan(result[i]) && std::isnan(baseline[i]);
                            else exact &= std::isfinite(result[i]) && !std::memcmp(&result[i], &baseline[i], 4);
                        }
                        CHECK_MSG(exact, suffix + " T=" + std::to_string(T));
                        for (uint32_t r = 0; r < rows; ++r) {
                            const double dot = std::inner_product(host_x.begin(), host_x.begin()+in,
                                                                 cpu.begin()+r*in, 0.0);
                            CHECK(std::abs(dot - result[r]) <= 1e-3);
                        }
                    }
                }
            }
        }
    }
}

void router() {
    constexpr uint32_t E = 256, T = 7;
    Rng rng(132);
    auto data = rand_f32(rng,E*T,-10,10);
    std::fill_n(data.begin(), E, 1.f);
    for (uint32_t i = E; i < 2*E; ++i) data[i] -= 10000.f;
    data[3*E-1] = NAN;
    data[3*E+3] = data[3*E+66] = INFINITY;
    std::fill_n(data.begin()+4*E, E, -INFINITY);
    data[5*E] = -INFINITY;
    auto logits = up_f32(data);
    std::string err;
    for (uint32_t k : {1,8}) {
        auto ids = zeros(k*T), w = zeros(k*T);
        CHECK_MSG(g_ctx->run_batch([&] {
            return mtl::moe_router_topk(*g_ctx, logits, E,T,k,ids,w,&err);
        }, &err), err);
        const auto indices = rd_u32(ids,k*T);
        const auto weights = rd_f32(w,k*T);
        for (uint32_t t = 0; t < T; ++t) {
            if (t == 2) {
                for (uint32_t r = 0; r < k; ++r)
                    CHECK(indices[t*k+r] == UINT32_MAX && std::isnan(weights[t*k+r]));
                continue;
            }
            std::vector<uint32_t> order(E);
            std::iota(order.begin(), order.end(), 0);
            const float* l = data.data()+t*E;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
            const double mx = l[order[0]];
            double sum = 0;
            for (uint32_t r = 0; r < k; ++r) sum += std::exp(l[order[r]]-mx);
            for (uint32_t r = 0; r < k; ++r) {
                CHECK(indices[t*k+r] == order[r]);
                const double ref = std::exp(l[order[r]]-mx)/sum;
                CHECK(std::isnan(ref) ? std::isnan(weights[t*k+r]) : std::abs(weights[t*k+r]-ref) <= 1e-6);
            }
        }
    }
    // Cover k == n_expert selection across multi-word lane bitmasks (32 and 64).
    for (uint32_t ke : {32u, 64u}) {
        const auto full_l = rand_f32(rng, ke * 2, -5.f, 5.f);
        auto lbuf = up_f32(full_l), ids = zeros(ke * 2), w = zeros(ke * 2);
        CHECK_MSG(g_ctx->run_batch([&] {
            return mtl::moe_router_topk(*g_ctx, lbuf, ke, 2, ke, ids, w, &err);
        }, &err), err);
        const auto indices = rd_u32(ids, ke * 2);
        const auto weights = rd_f32(w, ke * 2);
        for (uint32_t t = 0; t < 2; ++t) {
            std::vector<uint32_t> order(ke);
            std::iota(order.begin(), order.end(), 0);
            const float* l = full_l.data() + t * ke;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
            const double mx = l[order[0]];
            double sum = 0;
            for (uint32_t r = 0; r < ke; ++r) sum += std::exp(l[order[r]] - mx);
            for (uint32_t r = 0; r < ke; ++r) {
                CHECK(indices[t * ke + r] == order[r]);
                CHECK(std::abs(weights[t * ke + r] - std::exp(l[order[r]] - mx) / sum) <= 1e-6);
            }
        }
    }
}

void decode() {
    // Production geometry with eight active experts. Validate pair_mv_q4_k /
    // pair_mv_q6_k directly against both a CPU FP64 reference and the separate
    // GPU gate/up path, plus CPU parity for the T=1 IQ4_XS threadgroup LUT path.
    constexpr uint32_t C = 2048, F = 512, E = 8;
    Rng rng(133);
    const auto host_x = rand_f32(rng, C, -1, 1);
    const auto host_rw = rand_f32(rng, E * C, -.01f, .01f);
    const auto down_raw = make_weights(GGMLType::Q6_K, F, E * C, rng, 4);
    const auto down_cpu = deq_rows(GGMLType::Q6_K, down_raw, F, E * C);
    auto x = up_f32(host_x), router_w = up_f32(host_rw);
    auto down = up_u8(down_raw);

    // CPU reference router logits and normalized weights for x.
    std::vector<double> rlogits(E);
    for (uint32_t e = 0; e < E; ++e) {
        rlogits[e] = std::inner_product(host_x.begin(), host_x.end(), host_rw.begin() + e * C, 0.0);
    }
    std::vector<uint32_t> order(E);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return rlogits[a] > rlogits[b]; });
    const double rmx = rlogits[order[0]];
    double rsum = 0.0;
    std::vector<double> rwts(E);
    for (uint32_t r = 0; r < E; ++r) {
        rwts[r] = std::exp(rlogits[order[r]] - rmx);
        rsum += rwts[r];
    }
    for (uint32_t r = 0; r < E; ++r) rwts[r] /= rsum;

    for (auto type : {GGMLType::Q4_K, GGMLType::Q6_K}) {
        const auto raw = make_weights(type, C, E * 2 * F, rng, 4);
        const auto gu_cpu = deq_rows(type, raw, C, E * 2 * F);
        const size_t bytes = raw.size() / (2 * E);
        std::vector<uint8_t> g(bytes * E), u(bytes * E);
        for (uint32_t e = 0; e < E; ++e) {
            std::memcpy(g.data() + e * bytes, raw.data() + 2 * e * bytes, bytes);
            std::memcpy(u.data() + e * bytes, raw.data() + (2 * e + 1) * bytes, bytes);
        }
        auto gate = up_u8(g), up = up_u8(u), merged = up_u8(raw), ref = zeros(C), got = zeros(C);
        auto ids_buf = up_bytes(order.data(), E * 4);
        auto pair_out = zeros(E * F);
        mtl::MoeWeights w;
        w.router = router_w;
        w.gate_exps = gate;
        w.up_exps = up;
        w.down_exps = down;
        w.gate_exps_type = w.up_exps_type = w.gate_up_exps_type = type;
        w.down_exps_type = GGMLType::Q6_K;
        const mtl::MoeDims d{C, E, E, F, 0};
        auto fp = params(type, C, 2 * F, E, E, 1, true);
        fp.out_dim = F;
        const uint32_t gx = 2 * F * fp.split / kMetalMvRowsPerTG;
        std::string err;
        CHECK_MSG(g_ctx->run_batch([&] {
            if (!mtl::moe_ffn_forward(*g_ctx, d, w, x, 1, ref, &err)) return false;
            w.gate_up_exps = merged;
            if (!mtl::moe_ffn_forward(*g_ctx, d, w, x, 1, got, &err)) return false;
            return g_ctx->encode(std::string("pair_mv_") + metal_type_suffix(type),
                                 {merged, x, pair_out, ids_buf, ids_buf, ids_buf}, &fp, sizeof(fp),
                                 {gx, E, 1}, {128, 1, 1}, &err);
        }, &err), err);

        // Independent CPU FP64 gate/up + SwiGLU and full MoE FFN reference.
        std::vector<float> cpu_h(E * F), cpu_out(C, 0.f);
        for (uint32_t j = 0; j < E; ++j) {
            const uint32_t e = order[j];
            for (uint32_t r = 0; r < F; ++r) {
                const double gv = std::inner_product(host_x.begin(), host_x.end(),
                                                     gu_cpu.begin() + (size_t(e) * 2 * F + r) * C, 0.0);
                const double uv = std::inner_product(host_x.begin(), host_x.end(),
                                                     gu_cpu.begin() + (size_t(e) * 2 * F + F + r) * C, 0.0);
                cpu_h[j * F + r] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            for (uint32_t c = 0; c < C; ++c) {
                double acc = 0.0;
                for (uint32_t r = 0; r < F; ++r) {
                    acc += double(cpu_h[j * F + r]) * double(down_cpu[(size_t(e) * C + c) * F + r]);
                }
                cpu_out[c] += static_cast<float>(rwts[j] * acc);
            }
        }
        CHECK(max_abs_err(cpu_h, rd_f32(pair_out, E * F)) <= 1e-3);
        CHECK(max_abs_err(cpu_out, rd_f32(got, C)) <= 1e-3);
        CHECK(max_abs_err(rd_f32(ref, C), rd_f32(got, C)) <= 1e-5);
    }

    // CPU FP64 parity for T=1 IQ4_XS threadgroup-LUT kernels (mul_mv_iq4_xs and mul_mv_id_iq4_xs).
    const auto iq_raw = make_weights(GGMLType::IQ4_XS, C, E * F, rng, 4);
    const auto iq_cpu = deq_rows(GGMLType::IQ4_XS, iq_raw, C, E * F);
    auto iq_w = up_u8(iq_raw), iq_mv = zeros(F), iq_id = zeros(E * F);
    auto iq_ids = up_bytes(order.data(), E * 4);
    std::string err;
    CHECK_MSG(g_ctx->run_batch([&] {
        return mtl::mul_mat(*g_ctx, GGMLType::IQ4_XS, iq_w, C, F, x, 1, iq_mv, &err) &&
               mtl::mul_mat_id(*g_ctx, GGMLType::IQ4_XS, iq_w, C, F, E, iq_ids, E, x, true, 1, iq_id, &err);
    }, &err), err);
    std::vector<float> cpu_iq_mv(F), cpu_iq_id(E * F);
    for (uint32_t r = 0; r < F; ++r) {
        cpu_iq_mv[r] = static_cast<float>(
            std::inner_product(host_x.begin(), host_x.end(), iq_cpu.begin() + size_t(r) * C, 0.0));
    }
    for (uint32_t j = 0; j < E; ++j) {
        const uint32_t e = order[j];
        for (uint32_t r = 0; r < F; ++r) {
            cpu_iq_id[j * F + r] = static_cast<float>(
                std::inner_product(host_x.begin(), host_x.end(), iq_cpu.begin() + (size_t(e) * F + r) * C, 0.0));
        }
    }
    CHECK(max_abs_err(cpu_iq_mv, rd_f32(iq_mv, F)) <= 1e-3);
    CHECK(max_abs_err(cpu_iq_id, rd_f32(iq_id, E * F)) <= 1e-3);
}

void snapshots() {
    s10_ensure_mtp();
    for (auto type : {KvCacheType::F32, KvCacheType::F16, KvCacheType::NVFP4}) {
        EngineOptions opt;
        opt.max_ctx = 128;
        opt.max_ubatch = 64;
        opt.kv_cache = type;
        Qwen4Engine plain, eng;
        std::string err;
        CHECK_MSG(plain.load(g_mtp_path,opt,&err), err);
        opt.enable_mtp = true;
        opt.mtp_sync_full_block = type == KvCacheType::F16;
        GGUFModel model;
        WorkingSetEstimate est;
        CHECK_MSG(model.open(g_mtp_path,&err) && estimate_working_set(model,opt,&est,&err),err);
        opt.max_gpu_bytes = est.peak_gpu_bytes;
        CHECK_MSG(eng.load(g_mtp_path,opt,&err), err);
        if (!eng.has_mtp()) return;
        EngineSnapshot empty, no_mtp;
        CHECK(plain.save_snapshot(&no_mtp,&err) && eng.save_snapshot(&empty,&err));
        CHECK(empty.has_mtp && !no_mtp.has_mtp && empty.fingerprint != no_mtp.fingerprint);
        CHECK(!plain.restore_snapshot(empty,&err) && !eng.restore_snapshot(no_mtp,&err));
        // Exercise a second grouped batch while the scoring buffer remains live.
        CHECK_MSG(eng.forward_scored(synth_prompt(128, 13),
                                     [](const float*, uint32_t count, std::string*) { return count == 64; },
                                     &err), err);
        CHECK(eng.mtp_draft_ready() && eng.context().arena_fallbacks() == 0);
        auto draft = [&] {
            std::vector<std::vector<float>> logits(4);
            int32_t tok = 7;
            for (size_t j = 0; j < logits.size(); ++j) {
                CHECK_MSG(eng.mtp_draft_step(tok, eng.n_past()-1+j, !j, &logits[j], &err), err);
                tok = greedy_argmax(logits[j]);
            }
            return logits;
        };
        for (uint32_t n : {1, 4, 5, 64}) {
            CHECK_MSG(eng.restore_snapshot(empty,&err),err);
            const auto bound = eng.estimate_snapshot_bytes(n);
            CHECK_MSG(eng.forward_state(synth_prompt(n,131),&err),err);
            CHECK(eng.context().arena_fallbacks() == 0);
            EngineSnapshot snap, during;
            CHECK_MSG(eng.save_snapshot(&snap,&err),err);
            CHECK(snap.has_mtp && snap.mtp_n+1 == n && snap.mtp_pend_tok.size() == 1);
            CHECK(snap.host_bytes() == eng.snapshot_bytes() && bound >= snap.host_bytes());
            const auto baseline = draft();
            CHECK_MSG(eng.save_snapshot(&during,&err),err);
            CHECK(same_bits(during.mtp_data,snap.mtp_data) && during.mtp_kv_bytes == snap.mtp_kv_bytes);
            CHECK_MSG(eng.forward_state(synth_prompt(7,77),&err),err);
            draft();
            for (int bad = 0; bad < 8; ++bad) {
                auto corrupt = snap;
                if (bad == 0) corrupt.has_mtp = false;
                if (bad == 1) corrupt.mtp_n = n+1;
                if (bad == 2) corrupt.mtp_pend_tok.clear();
                if (bad == 3) corrupt.mtp_pend_h.clear();
                if (bad == 4) corrupt.mtp_data.push_back(0);
                if (bad == 5) corrupt.mtp_kv_bytes.push_back(0);
                if (bad == 6) corrupt.mtp_pend_tok[0] = -1;
                if (bad == 7) corrupt.mtp_pend_tok[0] = 999999;
                CHECK(!eng.restore_snapshot(corrupt,&err) && eng.n_past() == n+7);
            }
            CHECK_MSG(eng.restore_snapshot(during,&err),err);
            CHECK(eng.mtp_draft_ready() && eng.mtp_n_past() == n-1);
            auto after = draft();
            for (size_t j = 0; j < after.size(); ++j) {
                CHECK(same_bits(after[j],baseline[j]));
                CHECK(greedy_argmax(after[j]) == greedy_argmax(baseline[j]));
            }
            snap.clear();
            CHECK(!snap.has_mtp && !snap.mtp_n && snap.empty() && !snap.host_bytes());
        }
    }
}

void limits() {
    ensure_synth_files();
    CHECK(ServerOptions{}.turn_snap_max_tokens == 16384);
    std::string out, err;
    const std::string base = "'" + g_bin + "' --model '" + g_unmerged_path + "' ";
    for (const std::string arg : {"63", "32769", "-1", "a", "0", ""}) {
        CHECK(run_cmd(base + "--serve --turn-snap-max-tokens " + arg, &out, &err) == 2);
        CHECK(err.find("turn-snap-max-tokens") != std::string::npos);
    }
    for (const std::string arg : {"64", "32768"}) {
        CHECK(run_cmd(base + "--prompt hi --turn-snap-max-tokens " + arg, &out, &err) == 2);
        CHECK(err.find("apply to --serve only") != std::string::npos);
    }
    auto opt = s7_opts(g_unmerged_path,512);
    opt.turn_snap_max_tokens = 80;
    Server server(opt);
    CHECK_MSG(server.start(&err),err);
    auto port = server.bound_port();
    CHECK(jnum(s7_http(port,"GET","/health").json.find("turn_snap_max_tokens")) == 80);
    for (unsigned n : {63,64,79,80,81}) {
        auto r = s7_http(port,"POST","/api/tokenize","{\"text\":\"" + std::string(n,'z') + "\"}");
        CHECK_MSG(r.status == 200 && jnum(r.json.find("tokens")) == n,r.body);
        CHECK(jnum(r.json.find("turn_snap_max_tokens")) == 80);
        auto flag = r.json.find("turn_snap_eligible");
        CHECK(flag && flag->as_bool() == (n >= 64 && n <= 80));
    }
    server.stop();
}

// Test-only instantiations. The IQ4_XS experiment uses the same launch,
// input offsets, dot16 and reduction for all three lookup strategies.
const char* experiments = R"MSL(
#define PAIR(S, F) \
template [[host_name("pair_mm_" #S)]] kernel mul_grp_t kernel_mul_rows_id_grp<F, MM_NR, 1, true>; \
template [[host_name("pair_grp_" #S)]] kernel mul_grp_t kernel_mul_rows_id_grp<F, MM_NR, MOE_GRP_TT, true>;
PAIR(q4_k, FMT_Q4_K)
PAIR(q6_k, FMT_Q6_K)

template<int Mode, int NR, int TT>
kernel void iq_test(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                    device float* y [[buffer(2)]], device const uint* pairs [[buffer(3)]],
                    device const MoeTileDesc* tiles [[buffer(4)]], device const uint* meta [[buffer(5)]],
                    constant MulMatParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (TT > 1 && tg.y >= meta[0]) return;
    const MoeTileDesc d = TT == 1 ? MoeTileDesc{pairs[tg.y], tg.y, 1u, 0u} : tiles[tg.y];
    threadgroup float lut[16], red[MAT_NSG * NR * TT];
    if (Mode == 1) {
        if (sg == 0 && lane < 16) lut[lane] = kvalues_iq4nl[lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float lut_lane = kvalues_iq4nl[lane & 15];
    const uint row = (tg.x * (MAT_NSG / p.split) + sg / p.split) * NR;
    const uint part = sg % p.split;
    uint pair[TT];
    for (uint t = 0; t < d.count; ++t) pair[t] = TT == 1 ? tg.y : pairs[d.start + t];
    float acc[NR * TT] = {};
    for (uint u = part * SIMD_W + lane; u < p.n_chunks; u += p.split * SIMD_W) {
        uint xa, xb;
        unit_x<FMT_IQ4_XS>(u, xa, xb);
        float w[NR][16];
        for (int r = 0; r < NR; ++r) {
            device const uchar* wr = W + ulong(d.expert) * p.expert_bytes + (row + r) * p.row_bytes;
            if (Mode == 0) {
                unit_w<FMT_IQ4_XS>(wr, u, w[r]);
            } else {
                const uint j = u & 15u, ib = j >> 1;
                device const uchar* b = wr + ulong(u >> 4) * 136;
                const int ls = int((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) |
                               int(((rd16(b + 2) >> (2 * ib)) & 3) << 4);
                const float dl = half_at(b) * float(ls - 32);
                device const uint* q = (device const uint*)(b + 8 + ib * 16 + (j & 1u) * 8);
                for (uint i = 0; i < 8; ++i) {
                    const uint byte = (q[i / 4] >> (8 * (i % 4))) & 255u;
                    const ushort lo = byte & 15u, hi = byte >> 4;
                    w[r][i] = dl * (Mode == 1 ? lut[lo] : simd_shuffle(lut_lane, lo));
                    w[r][8+i] = dl * (Mode == 1 ? lut[hi] : simd_shuffle(lut_lane, hi));
                }
            }
        }
        for (int t = 0; t < TT; ++t) if (uint(t) < d.count) {
            device const float* a = x + ulong(p.broadcast_x ? pair[t] / p.k : pair[t]) * p.in_dim;
            for (int r = 0; r < NR; ++r)
                acc[r*TT+t] = dot16(w[r], ld4(a+xa), ld4(a+xa+4), ld4(a+xb), ld4(a+xb+4), acc[r*TT+t]);
        }
    }
    if (p.split == 1) {
        for (int r = 0; r < NR; ++r) for (int t = 0; t < TT; ++t) if (uint(t) < d.count) {
            const float v = simd_sum(acc[r*TT+t]);
            if (!lane) y[ulong(pair[t]) * p.out_dim + row + r] = v;
        }
    } else {
        const float v = split_reduce<NR, TT>(acc, red, p.split, sg, lane);
        if (!part && lane < NR * TT && lane % TT < d.count)
            y[ulong(pair[lane % TT]) * p.out_dim + row + lane / TT] = v;
    }
}
#define IQ(M) \
template [[host_name("iq_mv_" #M)]] kernel mul_grp_t iq_test<M, MV_NR, 1>; \
template [[host_name("iq_mm_" #M)]] kernel mul_grp_t iq_test<M, MM_NR, 1>; \
template [[host_name("iq_grp_" #M)]] kernel mul_grp_t iq_test<M, MM_NR, MOE_GRP_TT>;
IQ(0)
IQ(1)
IQ(2)
)MSL";

// Measure GPU time only. Warm every pipeline and rotate order between
// samples. A single command buffer repeats the same workload for small T.
struct Bench {
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    using Encoder = id<MTLComputeCommandEncoder>;

    explicit Bench(const MetalBuffer& buffer) {
        id<MTLDevice> dev = ((__bridge id<MTLBuffer>)buffer.native_handle()).device;
        queue = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError* error = nil;
        NSString* code = [NSString stringWithUTF8String:(metal_shader_source() + experiments).c_str()];
        lib = [dev newLibraryWithSource:code options:opts error:&error];
        if (!lib) { NSLog(@"%@", error); std::abort(); }
        std::printf("GPU %s, median of 9 samples (us)\n", dev.name.UTF8String);
    }

    template<class P>
    void dispatch(Encoder enc, const std::string& name, std::initializer_list<const MetalBuffer*> buffers,
                  const P& p, uint32_t gx, uint32_t gy, uint32_t threads = 128) {
        auto& ps = pipelines[name];
        if (!ps) {
            auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
            NSError* error = nil;
            ps = [queue.device newComputePipelineStateWithFunction:fn error:&error];
            if (!ps) { NSLog(@"%@", error); std::abort(); }
        }
        [enc setComputePipelineState:ps];
        NSUInteger i = 0;
        for (auto b : buffers) [enc setBuffer:(__bridge id<MTLBuffer>)b->native_handle() offset:0 atIndex:i++];
        [enc setBytes:&p length:sizeof(p) atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    template<class F>
    std::vector<double> measure(int variants, int repeats, F encode) {
        std::vector<std::vector<double>> times(variants);
        for (int pass = -2; pass < 9; ++pass) for (int i = 0; i < variants; ++i) @autoreleasepool {
            const int mode = (i + pass + 2) % variants;
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            for (int it = 0; it < repeats; ++it) encode(enc, mode);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); std::abort(); }
            if (pass >= 0) times[mode].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats);
        }
        std::vector<double> result;
        for (auto& t : times) {
            std::sort(t.begin(), t.end());
            result.push_back(t[4]);
        }
        return result;
    }
};

void benchmark(bool iq) {
    constexpr uint32_t C = 2048, F = 512, E = 256, K = 8, P = 256*K;
    Rng rng(1313);
    std::vector<uint32_t> routes(P);
    for (uint32_t i = 0; i < P; ++i) {
        auto first = routes.begin() + i / K * K;
        do { routes[i] = rng.u32(E); } while (std::find(first, routes.begin()+i, routes[i]) != routes.begin()+i);
    }
    auto ids = up_bytes(routes.data(), P*4), pairs = zeros(P), tiles = zeros(4*mtl::moe_max_tiles(P,E)), meta = zeros(1);
    auto x = up_f32(rand_f32(rng, C*256, -1, 1)), gu = zeros(2*F*P), h = zeros(F*P), fused = zeros(F*P);
    if (iq) h = up_f32(rand_f32(rng, F*P, -1, 1));
    auto down = zeros(C*P), alt = zeros(C*P), other = zeros(C*P);
    Bench bench(ids);
    auto wt = [&](GGMLType type, uint32_t in, uint32_t out) {
        return up_u8(make_weights(type, in, out * E, rng, 3));
    };
    auto dw = wt(iq ? GGMLType::IQ4_XS : GGMLType::Q6_K, F, C);
    for (auto type : {GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::IQ4_XS}) {
        if (iq != (type == GGMLType::IQ4_XS)) continue;
        auto gw = wt(type, C, 2*F);
        for (uint32_t T : {1, 4, 8, 16, 32, 64, 128, 256}) {
            const bool layer = T >= 8 && type == GGMLType::Q4_K;
            const bool epilogue = T != 8 && T != 32 && T != 64 && (!iq || T != 256);
            if (!layer && !epilogue) continue;
            const uint32_t n = T*K, bound = mtl::moe_max_tiles(n,E);
            const int reps = std::max(1u, 32/T);
            const bool grouped = T >= mtl::kMoeGroupMinT;
            const std::string mode = grouped ? "grp_" : T == 1 ? "mv_" : "mm_";
            const auto gp = params(type, C, 2*F, E, K, T, true);
            const auto dp = params(iq ? type : GGMLType::Q6_K, F, C, E, K, T, false);
            auto prep = [&](Bench::Encoder enc) {
                const uint32_t p[] = {n, E};
                bench.dispatch(enc, "kernel_moe_group_pairs", {&ids,&pairs,&tiles,&meta}, p, 1, 1, 256);
            };
            auto mat = [&](Bench::Encoder enc, const MetalMulMatParams& p, bool group, const MetalBuffer& w,
                           const MetalBuffer& in, MetalBuffer& out, const std::string& special = "") {
                const uint32_t gx = p.out_dim * p.split / (T == 1 ? kMetalMvRowsPerTG : kMetalMmRowsPerTG);
                std::string name = T == 1 ? "mul_mv_id_" : group ? "mul_mm_id_grp_" : "mul_mm_id_";
                name += metal_type_suffix(p.in_dim == C ? type : iq ? type : GGMLType::Q6_K);
                if (group || !special.empty()) {
                    bench.dispatch(enc, special.empty() ? name : special,
                                   {&w,&in,&out,group ? &pairs : &ids,&tiles,&meta}, p, gx, group ? bound : n);
                } else bench.dispatch(enc, name, {&w,&in,&out,&ids}, p, gx, n);
            };
            auto gate = [&](Bench::Encoder enc, bool group) {
                mat(enc, gp, group, gw, x, gu);
                bench.dispatch(enc, "kernel_swiglu_split", {&gu,&h}, MetalSplitParams{F,n,0,0}, F*n/256, 1, 256);
            };
            if (layer) {
                const auto us = bench.measure(2, reps, [&](Bench::Encoder enc, int group) {
                    if (group) prep(enc);
                    gate(enc, group);
                    mat(enc, dp, group, dw, h, group ? alt : down);
                });
                CHECK(!std::memcmp(down.data(), alt.data(), n*C*4));
                std::printf("layer T=%u plain=%.3f grouped=%.3f\n", T, us[0], us[1]);
            }
            if (!epilogue) continue;
            if (grouped) bench.measure(1, 1, [&](Bench::Encoder enc, int) { prep(enc); });
            if (!iq) {
                auto fp = gp;
                fp.out_dim = F;
                const auto us = bench.measure(2, reps, [&](Bench::Encoder enc, int paired) {
                    if (!paired) gate(enc, grouped);
                    else {
                        // Half as many output rows per SIMD-group, same grid as merged projection.
                        const auto gx = 2*F*fp.split / (T == 1 ? kMetalMvRowsPerTG : kMetalMmRowsPerTG);
                        bench.dispatch(enc, "pair_" + mode + metal_type_suffix(type),
                                       {&gw,&x,&fused,grouped ? &pairs : &ids,&tiles,&meta}, fp, gx, grouped ? bound : n);
                    }
                });
                const double diff = max_abs_err(rd_f32(h,F*n), rd_f32(fused,F*n));
                CHECK(diff <= 1e-5);
                std::printf("%s T=%u unfused=%.3f fused=%.3f maxerr=%g\n", metal_type_suffix(type), T, us[0], us[1], diff);
            } else {
                for (bool up : {true, false}) {
                    const auto& p = up ? gp : dp;
                    auto& input = up ? x : h;
                    const auto us = bench.measure(3, reps, [&](Bench::Encoder enc, int m) {
                        mat(enc, p, grouped, up ? gw : dw, input, m == 0 ? down : m == 1 ? alt : other,
                            "iq_" + mode + std::to_string(m));
                    });
                    CHECK(!std::memcmp(down.data(), alt.data(), p.out_dim*n*4));
                    CHECK(!std::memcmp(down.data(), other.data(), p.out_dim*n*4));
                    std::printf("iq %ux%u T=%u constant=%.3f tg=%.3f shuffle=%.3f\n",
                                p.in_dim,p.out_dim,T,us[0],us[1],us[2]);
                }
            }
            std::fflush(stdout);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        g_bin = argc > 1 ? argv[1] : "";
        MetalContext ctx;
        std::string err;
        const bool moe = std::getenv("Q4M_BENCH_MOE") && std::string(std::getenv("Q4M_BENCH_MOE")) == "1";
        const bool iq = std::getenv("Q4M_BENCH_IQ4XS") && std::string(std::getenv("Q4M_BENCH_IQ4XS")) == "1";
        if (!MetalContext::device_available() && !moe && !iq) {
            std::printf("Metal unavailable, GPU tests skipped\n");
            return 0;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        const auto* profile = find_host_profile([device.name containsString:@"M3 Ultra"] ? "studio" : "macbook");
        if (!ctx.init(&err, 0, profile->min_free_ram_bytes)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        g_ctx = &ctx;
        char dir[] = "/tmp/q4m13a.XXXXXX";
        if (!mkdtemp(dir)) return 1;
        g_tmpdir = dir;
        if (moe) benchmark(false);
        if (iq) benchmark(true);
        if (!moe && !iq) {
            run_test("grouped tiles and bitwise indexed matmul", grouping);
            run_test("selected softmax vs FP64", router);
            run_test("merged and separate grouped MoE vs FP64", [] { test_moe_merged(64); });
            run_test("paired decode vs separate experts", decode);
            run_test("MTP committed snapshot and tentative draft", snapshots);
            if (!g_bin.empty()) run_test("turn snapshot limits", limits);
        }
        for (const auto& path : g_tmpfiles) ::unlink(path.c_str());
        ::rmdir(dir);
        std::printf("test_slice13a: %s (%d checks)\n", g_failures ? "FAIL" : "PASS", g_checks);
        return g_failures ? 1 : 0;
    }
}
