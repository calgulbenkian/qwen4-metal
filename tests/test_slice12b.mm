// Synthetic GGUF and loopback client shared with the earlier suites.
#define SLICE7_MAIN test_slice7_main
#include "test_slice7.mm"
#include "synthetic_mtp.hpp"
#include "speculative.hpp"

namespace {
void inventory() {
    std::set<std::string> seen;
    auto check = [&](const auto& list, size_t count, uint64_t digest) {
        CHECK(list.size() == count);
        // FNV-1a of the newline-delimited inventory at ab2ae2c (order matters).
        uint64_t h = 14695981039346656037ull;
        for (const auto& k : list) {
            CHECK(seen.insert(k).second);
            if (g_ctx) CHECK(g_ctx->has_kernel(k));
            for (unsigned char c : k + "\n") h = (h ^ c) * 1099511628211ull;
        }
        if (digest) CHECK(h == digest);
    };
    check(metal_kernel_names(), 47, 0x9e6227824f4fe15aULL);
    check(metal_forward_kernel_names(), 24, 0x442c8f9272857c15ULL);
    check(metal_perf_kernel_names(), 22, 0xeb9ce74207a2b3b9ULL);
    check(metal_kv_kernel_names(), 5, 0xf7db9e9dc3197b8aULL);
    check(metal_opt_kernel_names(), 25, 0x07b73ec028756f27ULL);
    check(metal_spec_kernel_names(), 4, 0x15146812edfe44b0ULL);
    check(metal_s12b_kernel_names(), 10, 0);
}

void fused() {
    auto& ctx = *g_ctx;
    Rng rng(512);
    std::string err;
    const MetalGrid tg{256};
    for (uint32_t T : {1, 4, 17, 64}) for (uint32_t inject : {0, 1}) {
        constexpr uint32_t lr = 256, hc = 4, width = lr + hc;
        auto di = up_f32(rand_f32(rng, width * T, -16, 16));
        auto lo = zeros(lr * T), ref = zeros(lr * T), inj = zeros(hc * T), ri = zeros(hc * T);
        const MetalHcPostParams p{lr, hc, T, inject, 0.25f};
        CHECK_MSG(ctx.run_batch([&] {
            return mtl::slice_cols(ctx, di, width, 0, lr, T, ref, lr, 0, &err) &&
                   (!inject || (mtl::slice_cols(ctx, di, width, lr, hc, T, ri, hc, 0, &err) &&
                                mtl::scale(ctx, ri, p.inv_hc, hc * T, ri, &err))) &&
                   mtl::scale(ctx, ref, p.inv_hc, lr * T, ref, &err) && mtl::silu(ctx, ref, lr * T, ref, &err) &&
                   ctx.encode("kernel_hc_post_proj", {di, lo, inj}, &p, sizeof(p), {(width * T + 255) / 256}, tg, &err);
        }, &err), err);
        CHECK(max_abs_err(rd_f32(lo, lr * T), rd_f32(ref, lr * T)) <= 1e-6);
        CHECK(std::memcmp(inj.data(), ri.data(), ri.bytes()) == 0);
    }
    for (uint32_t T : {1, 3, 16}) {
        constexpr uint32_t D = 128, V = 32, stride = D * 2 + V;
        auto x = up_f32(rand_f32(rng, D * T, -2, 2)), w = up_f32(rand_f32(rng, D, 0, 2));
        auto z = up_f32(rand_f32(rng, D * T, -3, 3)), y = zeros(D * T), ref = zeros(D * T);
        const MetalRmsParams p{D, T, D, 1e-6f};
        CHECK_MSG(ctx.run_batch([&] {
            return mtl::rms_norm(ctx, x, w, D, D, T, p.eps, ref, &err) &&
                   mtl::sigmoid_mul(ctx, ref, z, D * T, ref, &err) &&
                   ctx.encode("kernel_rms_norm_sigmoid_mul", {x, w, z, y}, &p, sizeof(p), {T}, tg, &err);
        }, &err), err);
        CHECK(max_abs_err(rd_f32(y, D * T), rd_f32(ref, D * T)) <= 1e-6);
        auto qkv = up_f32(rand_f32(rng, stride * T, -.1f, .1f));
        auto beta = up_f32(rand_f32(rng, T, 0, 1)), g = up_f32(rand_f32(rng, T, -2, 0));
        const MetalGdnParams rp{1, 1, D, V, T, stride, 0, D, 2 * D, 1 / std::sqrt(float(D)), 0, 0};
        for (bool snap : {false, true}) {
            const auto init = rand_f32(rng, D * V, -1, 1);
            auto a = up_f32(init), b = up_f32(init), sa = zeros(D * V * T), sb = zeros(D * V * T);
            auto run = [&](const std::string& suffix, MetalBuffer& state, MetalBuffer& out, MetalBuffer& steps) {
                const MetalGrid grid{V / 4}, threads{128};
                if (snap) return ctx.encode("kernel_gdn_recurrence_snap" + suffix, {qkv, beta, g, state, out, steps},
                                            &rp, sizeof(rp), grid, threads, &err);
                return ctx.encode("kernel_gdn_recurrence" + suffix, {qkv, beta, g, state, out},
                                  &rp, sizeof(rp), grid, threads, &err);
            };
            CHECK_MSG(ctx.run_batch([&] { return run("", a, ref, sa) && run("_dk128", b, y, sb); }, &err), err);
            CHECK(same_bits(rd_f32(y, V * T), rd_f32(ref, V * T)));
            CHECK(std::memcmp(a.data(), b.data(), a.bytes()) == 0);
            CHECK(std::memcmp(sa.data(), sb.data(), sa.bytes()) == 0);
        }
    }
}

void sparse() {
    auto& ctx = *g_ctx;
    Rng rng(512);
    std::string err;
    const MetalGrid tg{256};
    for (uint32_t nb : {5, 37, 513, 32768}) {
        const uint32_t T = 8, budget = std::min(512u, nb / 2), pos = nb * 4 - 4;
        auto scores = rand_f32(rng, T * nb, -4, 0);
        std::fill_n(scores.begin(), nb, -1.0f);
        for (uint32_t i = nb; i < T * nb; i += 3) scores[i] = -2;
        scores[nb] = NAN;
        scores[nb + 1] = -INFINITY;
        scores[nb + 2] = INFINITY;
        scores[nb + 3] = -0.0f;
        auto sc = up_f32(scores), mask = zeros(T * nb), fm = zeros(T * nb);
        auto ids = zeros(T * budget), counts = zeros(T);
        const MetalSelectParams p{T, pos, 4, nb, budget, 1, 0, 0};
        CHECK_MSG(ctx.run_batch([&] {
            return ctx.encode("kernel_index_select", {sc, mask}, &p, sizeof(p), {T}, tg, &err) &&
                   ctx.encode("kernel_index_select_compact", {sc, ids, counts, fm}, &p, sizeof(p), {T}, tg, &err);
        }, &err), err);
        const auto legacy = rd_u32(mask, T * nb), selected = rd_u32(ids, T * budget), n = rd_u32(counts, T);
        const auto floats = rd_f32(fm, T * nb);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> want;
            bool equal = true;
            for (uint32_t i = 0; i < nb; ++i) {
                if (legacy[t * nb + i]) want.push_back(i);
                equal &= floats[t * nb + i] == float(legacy[t * nb + i]);
            }
            CHECK(equal && n[t] == want.size() && n[t] == budget);
            CHECK(want.size() == budget && std::equal(want.begin(), want.end(), selected.begin() + t * budget));
        }
    }
    for (auto type : {KvCacheType::F32, KvCacheType::F16, KvCacheType::NVFP4}) {
        for (uint32_t hd : {48, 256}) {
            constexpr uint32_t T = 24, nb = 6, budget = 2;
            const uint32_t N = T * hd;
            auto k = up_f32(rand_f32(rng, N, -1, 1)), v = up_f32(rand_f32(rng, N + T * 7, -2, 2));
            auto kc = zeros(N), vc = zeros(N), rk = zeros(N), rv = zeros(N);
            auto sc = up_f32(rand_f32(rng, T * nb, -4, 4)), mask = zeros(T * nb);
            auto ids = zeros(T * budget), counts = zeros(T), q = up_f32(rand_f32(rng, N, -1, 1));
            auto y = zeros(N), ref = zeros(N);
            const std::string suffix = type == KvCacheType::F16 ? "_f16" : type == KvCacheType::NVFP4 ? "_nvfp4" : "";
            const MetalSelectParams p{T, 0, 4, nb, budget, 0, 0, 0};
            const MetalAttnParams ap{1, 1, hd, T, 0, 4, budget, 1, hd, hd, 0, float(1.0 / std::sqrt(double(hd)))};
            const MetalKvPackParams pack{T, hd + 7, 3, 0, hd, 1, hd, uint32_t(mtl::qsa_kv_head_bytes(type, hd))};
            const uint32_t threads = type == KvCacheType::F16 ? N : N / 16;
            auto compare_pack = [&] {
                return mtl::kv_pack(ctx, type, k, hd, 0, 1, hd, T, rk, 0, &err) &&
                       mtl::kv_pack(ctx, type, v, hd + 7, 3, 1, hd, T, rv, 0, &err) &&
                       (suffix.empty() || ctx.encode("kernel_kv_pack_pair" + suffix, {k, v, kc, vc}, &pack, sizeof(pack),
                                                     {(threads + 255) / 256, 2}, tg, &err));
            };
            CHECK_MSG(ctx.run_batch([&] {
                return compare_pack() &&
                       ctx.encode("kernel_index_select", {sc, mask}, &p, sizeof(p), {T}, tg, &err) &&
                       ctx.encode("kernel_index_select_compact", {sc, ids, counts, mask}, &p, sizeof(p), {T}, tg, &err);
            }, &err), err);
            MetalAttnParams dense = ap;
            dense.nb = nb;
            CHECK_MSG(ctx.run_batch([&] {
                return ctx.encode("kernel_qsa_attn" + suffix, {q, rk, rv, mask, q, ref}, &dense, sizeof(dense), {1, T}, tg, &err) &&
                       ctx.encode("kernel_qsa_attn" + suffix + "_sparse",
                                  {q, suffix.empty() ? rk : kc, suffix.empty() ? rv : vc, ids, q, y, counts},
                                  &ap, sizeof(ap), {1, T}, tg, &err);
            }, &err), err);
            CHECK(same_bits(rd_f32(y, N), rd_f32(ref, N)));
            if (suffix.empty()) continue;
            for (int pass = 0; pass < 2; ++pass) {
                CHECK(!std::memcmp(kc.data(), rk.data(), rk.bytes()));
                CHECK(!std::memcmp(vc.data(), rv.data(), rv.bytes()));
                if (pass) break;
                auto* a = static_cast<float*>(k.data());
                std::fill_n(a, 16, 0.0f);
                std::fill_n(a + 16, 16, 1e-20f);
                a[32] = std::numeric_limits<float>::max();
                static_cast<float*>(v.data())[3] = INFINITY;
                CHECK_MSG(ctx.run_batch(compare_pack, &err), err);
            }
        }
    }
}


void sampling() {
    Rng rng(121);
    std::string err;
    for (int k : {1, 5, 40, 200}) for (bool ties : {false, true}) for (bool filter : {false, true}) {
        auto l = rand_f32(rng, 257, -6, 6);
        if (ties) std::fill(l.begin(), l.end(), 0.5f);
        SamplerParams p;
        p.top_k = k;
        p.temperature = .72f;
        p.top_p = filter ? .84f : 1;
        p.min_p = filter ? .23f : 0;
        std::vector<std::pair<int32_t, double>> got, ref;
        CHECK(sampler_candidates(l, p, &got, &err));
        SamplerParams full = p;
        full.top_k = 0;
        full.top_p = 1;
        full.min_p = 0;
        CHECK(sampler_candidates(l, full, &ref, &err));
        ref.resize(k);
        auto normalize = [&] {
            double sum = 0;
            for (auto& v : ref) sum += v.second;
            for (auto& v : ref) v.second /= sum;
        };
        normalize();
        double mass = 0;
        size_t n = 0;
        while (n < ref.size() && mass < p.top_p && ref[n].second >= p.min_p * ref[0].second)
            mass += ref[n++].second;
        ref.resize(n);
        normalize();
        CHECK(got.size() == ref.size());
        for (size_t i = 0; i < std::min(ref.size(), got.size()); ++i)
            CHECK(got[i].first == ref[i].first && std::abs(got[i].second - ref[i].second) < 1e-12);
        for (float bad : {-INFINITY, INFINITY, NAN}) {
            l.back() = bad;
            CHECK(!sampler_candidates(l, p, &got, &err));
        }
    }
}

void speculation() {
    SpecCostGuard guard;
    for (int i = 0; i < 6; ++i) guard.record_single(1);
    for (int i = 0; i < 5; ++i) CHECK(!guard.record_burst(4, 2));
    CHECK(guard.record_burst(4, 2));
    for (int i = 0; i < 8; ++i) {
        CHECK(guard.need_single());
        guard.record_single(1);
    }
    CHECK(!guard.need_single());
    for (int i = 0; i < 8; ++i) guard.record_burst(1, 2);
    CHECK(!guard.slow);
    struct Mock {
        uint32_t past = 8, kept = 0;
        uint32_t n_vocab() { return 2; }
        uint32_t max_ctx() { return 256; }
        uint32_t n_past() { return past; }
        bool has_mtp() { return true; }
        bool mtp_draft_ready() { return true; }
        bool mtp_draft_step(int32_t, uint32_t, bool, std::vector<float>* out, std::string*) {
            out->assign({0, 1});
            return true;
        }
        bool forward(std::span<const int32_t>, std::vector<float>* out, std::string*) {
            ++past;
            out->assign({0, 1});
            return true;
        }
        bool forward_verify(std::span<const int32_t> ids, std::vector<float>* out, std::string*) {
            out->clear();
            for (size_t i = 0; i < ids.size(); ++i) out->insert(out->end(), {0, 1});
            return true;
        }
        bool commit_verify(uint32_t keep, std::string*) {
            kept += keep;
            past += 1 + keep;
            return true;
        }
    };
    for (uint32_t stop : {1, 2, 7, 49}) {
        Mock engine;
        SpecStats stats;
        SamplerParams p;
        p.temperature = 0;
        Sampler smp(p);
        NgramDrafter ng;
        ng.observe(std::vector<int32_t>(8, 1));
        std::vector<float> l{0, 1};
        std::string err;
        uint64_t seed = 1;
        CHECK_MSG(spec_decode(engine, smp, ng, SpecConfig{0, 4}, &seed, &l, 60,
            [&](int32_t id, uint32_t i, uint32_t pos) {
                CHECK(id == 1 && pos == 8 + i);
                return i == stop ? SpecAction::Stop : SpecAction::Continue;
            }, &stats, &err), err);
        CHECK(engine.past == 8 + stop && stats.accepted == stats.verified_accepted);
        CHECK(stats.committed_accepted == engine.kept && stats.committed_accepted + stats.verify_steps <= stop);
        CHECK(stats.rejected == 0 && stats.accepted == stats.drafted);
        CHECK(stats.verify_ms > 0 && stats.draft_ms >= 0);
        if (stop <= 2) CHECK(stats.committed_accepted == stop - 1 && stats.accepted > stats.committed_accepted);
        if (stop == 49) CHECK(stats.single_ms > 0 && stats.bonus_tokens > 0);
    }
}

void pool() {
    ensure_synth_files();
    GGUFModel m;
    Qwen4HParams hp;
    std::string err;
    CHECK(m.open(g_unmerged_path, &err) && load_qwen4_hparams(m, &hp, &err));
    EngramTable table, serial;
    EngramIo io{s7io::open_ro, s7io::nocache, s7io::rec_pread, s7io::close_fd, true};
    CHECK(table.open(m, hp, &err, io));
    auto sync = default_engram_io();
    sync.thread_safe = false;
    CHECK(serial.open(m, hp, &err, sync));
    std::vector<uint32_t> rows(128);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = i % 47;
    std::vector<float> got(rows.size() * table.row_elems()), ref(got.size());
    CHECK(serial.gather_rows(rows, ref.data(), &err));
    EngramTable::GatherTicket t;
    s7io::reset();
    for (int i = 0; i < 8; ++i) {
        CHECK(table.submit_gather(rows, got.data(), &t, &err));
        CHECK(!table.submit_gather(rows, got.data(), &t, &err));
        CHECK(table.wait_gather(t, &err) && same_bits(got, ref));
        CHECK(!table.wait_gather(t, &err));
        CHECK(table.cache_bytes() == 0 && table.rows_read() == (i + 1) * rows.size());
    }
    CHECK(s7io::n_threads() <= kEngramMaxGatherThreads);
    s7io::reset();
    s7io::fail_at = 2;
    CHECK(table.submit_gather(rows, got.data(), &t, &err));
    CHECK(!table.wait_gather(t, &err) && s7_has(err, "pread"));
    s7io::reset();
    CHECK(table.submit_gather(rows, got.data(), &t, &err));
    table.close();
    CHECK(!table.is_open() && same_bits(got, ref) && s7io::calls == rows.size());
}

double loss(const float* row, size_t v, int32_t id) {
    const double peak = *std::max_element(row, row + v);
    double sum = 0;
    for (size_t i = 0; i < v; ++i) sum += std::exp(double(row[i]) - peak);
    return peak + std::log(sum) - double(row[id]);
}

void streaming() {
    ensure_synth_files();
    std::string err;
    const std::string text(47, 'x');
    const auto path = tmp_path("stream.txt");
    CHECK(write_file(path, {text.begin(), text.end()}));
    for (uint32_t ub : {3, 7, 16}) {
        Qwen4Engine engine;
        EngineOptions o;
        o.max_ctx = 64;
        o.max_ubatch = ub;
        CHECK_MSG(engine.load(g_merged_path, o, &err), err);
        Tokenizer tok;
        std::vector<int32_t> ids;
        CHECK(tok.load(engine.model(), &err) && tok.encode(text, &ids, &err, false));
        const size_t V = engine.n_vocab();
        const auto base = engine.allocated_bytes();
        double a = 0, b = 0;
        size_t next = 1;
        for (size_t start = 0; start + 1 < ids.size(); start += 9) {
            const size_t end = std::min(ids.size(), start + 24);
            auto in = std::span(ids).subspan(start, end - start - 1);
            std::vector<float> all;
            CHECK(engine.reset_state(&err) && engine.forward(in, &all, &err, true));
            CHECK(engine.reset_state(&err));
            const float* first = nullptr;
            size_t done = 0;
            auto score = [&](const float* data, uint32_t n, std::string*) {
                if (!first) first = data;
                CHECK(data == first && n == std::min<size_t>(ub, in.size() - done));
                CHECK(std::memcmp(all.data() + done * V, data, n * V * 4) == 0);
                for (size_t i = 0; i < n; ++i, ++done) {
                    const size_t target = start + done + 1;
                    if (target < next) continue;
                    a += loss(all.data() + done * V, V, ids[target]);
                    b += loss(data + i * V, V, ids[target]);
                }
                // At the last callback only the single bounded output remains.
                if (done == in.size()) {
                    auto capacity = zeros(std::min<size_t>(ub, in.size()) * V);
                    CHECK(engine.allocated_bytes() == base + capacity.charged_bytes());
                }
                return true;
            };
            CHECK_MSG(engine.forward_scored(in, score, &err), err);
            CHECK(done == in.size() && a == b && engine.allocated_bytes() == base);
            next = end;
            if (end == ids.size()) break;
        }
        std::string out, eo;
        const auto cmd = "'" + g_bin + "' --model '" + g_merged_path + "' --max-ctx 64 --ppl '" + path +
                         "' --ppl-ctx 24 --ppl-stride 9 --ubatch " + std::to_string(ub);
        CHECK_MSG(run_cmd(cmd, &out, &eo) == 0, eo);
        CHECK_MSG(s7_has(out, "scored=46 nll=" + std::to_string(a / 46)), out);
        CHECK(engine.reset_state(&err));
        int calls = 0;
        auto count = [&](const float*, uint32_t, std::string*) { ++calls; return true; };
        auto bad = ids;
        bad.back() = V;
        CHECK(!engine.forward_scored(bad, count, &err) && !calls && !engine.n_past());
        CHECK(!engine.forward_scored(ids, {}, &err));
        CHECK(!engine.forward_scored(ids, count, &err, [&] { return calls == 1; }));
        CHECK(engine.n_past() == ub && engine.allocated_bytes() == base && err == "prefill cancelled");
        CHECK(!engine.forward_state(ids, &err) && engine.reset_state(&err));
        CHECK(!engine.forward_scored(ids, [](const float*, uint32_t, std::string*) { return false; }, &err));
        CHECK(!engine.forward_state(ids, &err) && engine.reset_state(&err));
    }
    // Only the final target is outside the model's output vocabulary.
    auto sm = synth_model();
    Rng rng(17);
    for (const auto& name : {"token_embd.weight", "output.weight"})
        sm.mat(name, GGMLType::Q8_0, synth::kN, 120, rng, 1);
    auto small = sm.write("narrow_vocab", {});
    CHECK(write_file(path, {'a', 'z'}));
    std::string out, eo;
    CHECK(run_cmd("'" + g_bin + "' --model '" + small + "' --ppl '" + path + "'", &out, &eo) == 1);
    CHECK_MSG(s7_has(eo, "target token id") && !s7_has(out, "ppl: tokens"), eo);
    sm = synth_model();
    sm.v.at("output_hc_norm.weight")[0] = NAN;
    const auto nonfinite = sm.write("nonfinite", {});
    CHECK(run_cmd("'" + g_bin + "' --model '" + nonfinite + "' --ppl '" + path + "'", &out, &eo) == 1);
    CHECK_MSG(s7_has(eo, "non-finite logit") && !s7_has(out, "ppl: tokens"), eo);
}

constexpr uint64_t floor_bytes = 16ull << 30;
std::atomic<uint64_t> available{32ull << 30};
bool probe(uint64_t* out, std::string*) {
    *out = available.load();
    return true;
}

void admission() {
    s10_ensure_mtp();
    std::string err;
    GGUFModel model;
    CHECK(model.open(g_mtp_path, &err));
    for (auto type : {KvCacheType::F32, KvCacheType::F16, KvCacheType::NVFP4}) {
        EngineOptions o;
        o.max_ctx = 128;
        o.max_ubatch = 32;
        o.kv_cache = type;
        o.enable_mtp = true;
        o.spec_max_draft = 8;
        WorkingSetEstimate est;
        CHECK_MSG(estimate_working_set(model, o, &est, &err), err);
        Qwen4Engine e;
        o.max_gpu_bytes = est.resident_gpu_bytes - 1;
        CHECK(!e.load(g_mtp_path, o, &err) && !e.context().initialized());
        CHECK(s7_has(err, "resident_gpu_bytes") && s7_has(err, "max_gpu_bytes"));
        o.max_gpu_bytes = 0;
        CHECK_MSG(e.load(g_mtp_path, o, &err), err);
        CHECK(est.peak_gpu_bytes > est.resident_gpu_bytes && est.peak_gpu_bytes == e.working_set().peak_gpu_bytes);
        CHECK_MSG(e.allocated_bytes() <= est.resident_gpu_bytes &&
                      est.resident_gpu_bytes - e.allocated_bytes() <= (2ull << 20),
                  std::to_string(e.allocated_bytes()) + " vs " + std::to_string(est.resident_gpu_bytes));
        CHECK_MSG(e.spec_cache_bytes() <= est.spec_cache_bytes &&
                      est.spec_cache_bytes - e.spec_cache_bytes() <= (512ull << 10) &&
                      e.mtp_bytes() <= est.mtp_bytes &&
                      est.mtp_bytes - e.mtp_bytes() <= (512ull << 10),
                  "spec " + std::to_string(e.spec_cache_bytes()) + "/" + std::to_string(est.spec_cache_bytes) +
                      " mtp " + std::to_string(e.mtp_bytes()) + "/" + std::to_string(est.mtp_bytes));
        e.unload();
        CHECK(!e.spec_cache_bytes() && !e.working_set().resident_gpu_bytes);
        Qwen4Engine low;
        low.context().set_ram_probe(probe);
        o.min_free_ram_bytes = floor_bytes;
        available = floor_bytes + est.spec_cache_bytes + est.scratch_arena_bytes - 1;
        CHECK_MSG(!low.load(g_mtp_path, o, &err) && s7_has(err, "load_post_weights"), err);
        CHECK(!low.allocated_bytes());
        available = 32ull << 30;
    }
}

void overlap_mtp() {
    s10_ensure_mtp();
    std::string err;
    EngineOptions opt;
    opt.max_ubatch = 7;
    opt.max_ctx = 128;
    opt.spec_max_draft = 16;
    opt.enable_mtp = true;
    Qwen4Engine a, b;
    CHECK_MSG(a.load(g_mtp_path, opt, &err), err);
    opt.overlap_engram_prefetch = false;
    opt.mtp_sync_full_block = true;
    CHECK_MSG(b.load(g_mtp_path, opt, &err), err);
    auto ids = synth_prompt(41, 921);
    ids[6] = synth_model().eos;
    std::vector<float> x, y;
    CHECK(a.forward_state(ids, &err) && b.forward_state(ids, &err));
    CHECK(a.engram_prefetch_overlaps() == 6 && !b.engram_prefetch_overlaps());
    CHECK(a.forward(ids, &x, &err, true) && b.forward(ids, &y, &err, true) && same_bits(x, y));
    auto draft = [&](uint32_t j, bool first) {
        CHECK_MSG(a.mtp_draft_step(42, j, first, &x, &err) && b.mtp_draft_step(42, j, first, &y, &err), err);
        CHECK(same_bits(x, y));
    };
    for (uint32_t T : {1, 2, 3, 5, 16, 17}) {
        const auto before = a.engram_prefetch_overlaps();
        auto in = std::span(ids).first(T);
        if (T == 1) {
            CHECK(a.forward(in, &x, &err) && b.forward(in, &y, &err));
        } else {
            CHECK_MSG(a.forward_verify(in, &x, &err) && b.forward_verify(in, &y, &err), err);
            CHECK(!a.forward_scored(in, [](const float*, uint32_t, std::string*) { return true; }, &err));
            CHECK(a.commit_verify(T / 2, &err) && b.commit_verify(T / 2, &err));
        }
        CHECK(same_bits(x, y) && a.engram_prefetch_overlaps() == before + 1 && !b.engram_prefetch_overlaps());
        const uint32_t pos = a.n_past() - 1;
        draft(pos, true);
        const auto old = x;
        draft(pos + 1, false);
        CHECK(a.mtp_sync_prefix(pos + 1, &err) && b.mtp_sync_prefix(pos + 1, &err));
        draft(pos, true);
        CHECK(same_bits(old, x) && a.mtp_n_past() == b.mtp_n_past());
        EngineSnapshot s, r;
        CHECK(a.save_snapshot(&s, &err) && b.save_snapshot(&r, &err) && same_bits(s.data, r.data));
    }
}

void telemetry() {
    ensure_synth_files();
    std::string err;
    for (bool capped : {false, true}) {
        auto opt = s7_opts(g_unmerged_path, 512);
        opt.engine.max_ubatch = 16;
        opt.engine.spec_max_draft = 2;
        opt.engine.min_free_ram_bytes = floor_bytes;
        opt.ram_probe = probe;
        opt.lazy_load = false;
        if (capped) opt.turn_snap_max_host_bytes = opt.prefix_snap_max_host_bytes = 1;
        available = 32ull << 30;
        Server server(opt);
        CHECK_MSG(server.start(&err), err);
        const auto port = server.bound_port();
        auto health = [&] { return s7_http(port, "GET", "/health").json; };
        auto h = health();
        CHECK(jnum(h.find("host_available_ram_bytes")) == available.load());
        CHECK(jnum(h.find("host_free_unused_bytes")) + jnum(h.find("host_reclaimable_bytes")) == available.load());
        CHECK(jnum(h.find("spec_cache_bytes")) > 0 && jnum(h.find("spec_cache_bytes")) != UINT64_MAX);
        CHECK(jnum(h.find("turn_snap_max_host_bytes")) == opt.turn_snap_max_host_bytes);
        const std::string sys = R"({"role":"system","content":")" + std::string(80, 'a') + R"("},)";
        auto ask = [&](std::string messages, std::string status, std::string reason) {
            auto r = s7_http(port, "POST", "/v1/chat/completions", "{\"messages\":[" + messages + "]}");
            auto detail = [&](const char* key) { return jpath(r.json, {"usage", "prompt_tokens_details", key}); };
            CHECK_MSG(r.status == 200 && jstr(detail("snapshot_status")) == status, r.body);
            CHECK_MSG(jstr(detail("turn_snap_skip_reason")) == reason, r.body);
            CHECK(detail("turn_snap_saved") && detail("turn_snap_saved")->as_bool() == (reason == "none"));
        };
        const std::string one = R"({"role":"user","content":"one"})";
        const std::string two = R"({"role":"user","content":"two"})";
        g_s7_force.set({'z', synth_model().vocab.id("<|im_end|>")});
        if (!capped) available = floor_bytes + 65536;
        ask(sys + one, "full_prefill", capped ? "cap" : "ram");
        h = health();
        for (const std::string key : {"prefix_snap", "turn_snap"}) {
            CHECK(jnum(h.find(key + "_skips_cap")) == uint64_t(capped));
            CHECK(jnum(h.find(key + "_skips_ram")) == uint64_t(!capped));
            CHECK(jnum(h.find(key + "_hits")) == 0 && jnum(h.find(key + "_bytes")) == 0);
        }
        available = 32ull << 30;
        if (!capped) {
            ask(sys + one, "full_prefill", "none");
            ask(sys + two, "prefix_snap_hit", "none");
            ask(sys + two + R"(,{"role":"assistant","content":"different"},)" + one, "turn_snap_hit", "none");
            h = health();
            for (const std::string key : {"prefix_snap", "turn_snap"}) {
                CHECK(jnum(h.find(key + "_hits")) == 1 && jnum(h.find(key + "_skips_ram")) == 1);
                CHECK(jnum(h.find(key + "_bytes")) > 0 && jnum(h.find(key + "_tokens")) >= 64);
            }
            ask(one, "full_prefill", "ineligible");
            ask(one + R"(,{"role":"assistant","content":"<think>\n\n</think>\n\nz","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"ok"})",
                "live_extend", "none");
        }
        CHECK(s7_http(port, "POST", "/api/unload", "{}").status == 200);
        h = health();
        CHECK(!jnum(h.find("turn_snap_bytes")) && !jnum(h.find("prefix_snap_tokens")) && !jnum(h.find("spec_cache_bytes")));
        server.stop();
        g_s7_force.set({});
    }
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        g_bin = argc > 1 ? argv[1] : "";
        char dir[] = "/tmp/q4m12b.XXXXXX";
        if (!mkdtemp(dir)) return 1;
        g_tmpdir = dir;
        MetalContext ctx;
        std::string err;
        if (MetalContext::device_available()) {
            if (!ctx.init(&err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            g_ctx = &ctx;
        }
        run_test("pinned inventories and Slice 12B pipelines", inventory);
        run_test("bounded candidates vs full softmax", sampling);
        run_test("committed acceptance, phase costs and cooldown", speculation);
        run_test("persistent workers, errors and drain", pool);
        if (g_ctx) {
            run_test("HC post-projection, GDN norm and dk128", fused);
            run_test("radix selection, pair packing and sparse QSA", sparse);
            run_test("streamed FP64, strided CLI and cancellation", streaming);
            run_test("working set preflight and post-weight floor", admission);
            run_test("Engram overlap, MTP cache sync and rollback", overlap_mtp);
            run_test("loopback snapshot and RAM telemetry", telemetry);
        } else {
            std::printf("Metal unavailable, GPU and server tests skipped\n");
        }
        for (const auto& path : g_tmpfiles) ::unlink(path.c_str());
        ::rmdir(dir);
        std::printf("test_slice12b: %s (%d checks)\n", g_failures ? "FAIL" : "PASS", g_checks);
        return g_failures ? 1 : 0;
    }
}
