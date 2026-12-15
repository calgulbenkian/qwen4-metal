#define main test_slice3_main
#include "test_slice3.mm"
#undef main

#include <filesystem>
#include <chrono>
#include "json.hpp"
#include "profiles.hpp"

namespace {
constexpr GGMLType formats[] = {GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0,
                                GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::IQ4_XS};

void indexed() {
    Rng rng(141);
    auto& ctx = *g_ctx;
    std::string err;
    constexpr uint32_t E = 17, K = 3, T = 259, n = T*K, rows = 67;
    std::vector<uint32_t> routes(n);
    for (uint32_t i = 0; i < n; ++i) {
        // Hot, sparse, empty and invalid buckets in a single dispatch.
        routes[i] = i % 2 ? 0 : rng.u32(E - 2);
    }
    routes[1] = E;
    routes[n-1] = UINT32_MAX;
    routes[5] = E-2;
    auto ids = up_bytes(routes.data(), n*4);
    CHECK(metal_s14a_kernel_names().size() == std::size(formats));
    for (auto type : formats) {
        const std::string kernel = std::string("mul_mm_id_sg_") + metal_type_suffix(type);
        CHECK(ctx.has_kernel(kernel));
        const uint32_t in = type == GGMLType::F32 ? 544 : type == GGMLType::Q4_K ? 2048 : 512;
        const auto raw = make_weights(type, in, E*rows, rng, 3);
        const auto cpu = deq_rows(type, raw, in, E*rows);
        auto w = up_u8(raw);
        auto data = rand_f32(rng, n*in, -1, 1);
        data[13*in+7] = NAN;
        auto x = up_f32(data);
        for (bool bc : {false, true}) {
            auto y = zeros(n*rows + 1), chunked = zeros(n*rows), dense = zeros(n*rows);
            constexpr uint32_t split = 128;
            CHECK_MSG(ctx.run_batch([&] {
                return mtl::mul_mat_id(ctx, type, w, in, rows, E, ids, K, x, bc, T, y, &err) &&
                       mtl::mul_mat_id(ctx, type, w, in, rows, E, ids, K, x, bc, split, chunked, &err) &&
                       mtl::mul_mat_id(ctx, type, w, in, rows, E, {ids, split*K*4}, K,
                                       {x, split*(bc ? 1 : K)*in*4}, bc, T-split, {chunked, split*K*rows*4}, &err) &&
                       mtl::mul_mat(ctx, type, w, in, rows, x, bc ? T : n, dense, &err);
            }, &err), err);
            if (g_failures) return;
            const auto out = rd_f32(y, n*rows+1);
            CHECK(out.back() == 0);
            CHECK(!std::memcmp(y.data(), chunked.data(), n*rows*4));
            const auto expert_zero = rd_f32(dense, n*rows);
            double worst = 0;
            bool valid = true;
            for (uint32_t i = 0; i < n; ++i) {
                const auto xi = bc ? i / K : i;
                for (uint32_t r = 0; r < rows; ++r) {
                    const float value = out[i*rows+r];
                    if (routes[i] >= E || xi == 13) {
                        valid &= std::isnan(value);
                        continue;
                    }
                    const float* a = data.data() + xi*in;
                    const float* b = cpu.data() + (routes[i]*rows+r)*in;
                    double dot = 0;
                    for (uint32_t j = 0; j < in; ++j) dot += double(a[j])*b[j];
                    valid &= std::isfinite(value);
                    if (routes[i] == 0) valid &= value == expert_zero[xi*rows+r];
                    worst = std::max(worst, std::abs(dot-value));
                }
            }
            CHECK_MSG(valid && worst <= 1e-4, kernel + " worst=" + std::to_string(worst));
        }
    }
}

// Verify stable ordering and descriptor bounds on the partitioned path,
// including a partial final partition and the extra invalid-ID bucket.
void partitioned() {
    constexpr uint32_t n = 4099, E = 256;
    const uint32_t bound = mtl::moe_max_tiles(n, E);
    Rng rng(142);
    std::vector<uint32_t> routes(n);
    std::vector<std::vector<uint32_t>> buckets(E+1);
    for (uint32_t i = 0; i < n; ++i) {
        routes[i] = i % 5 ? rng.u32(E-1) : i % 2 ? UINT32_MAX : 0;
        buckets[std::min(routes[i], E)].push_back(i);
    }
    auto ids = up_bytes(routes.data(), n*4), pairs = zeros(n), tiles = zeros(4*bound), meta = zeros(1);
    const uint32_t prep[] = {n, E};
    std::string err;
    CHECK_MSG(g_ctx->run_batch([&] {
        return g_ctx->encode("kernel_moe_group_pairs", {ids, pairs, tiles, meta}, prep, sizeof(prep),
                             {1}, {256}, &err);
    }, &err), err);
    const auto perm = rd_u32(pairs, n);
    auto desc = static_cast<const mtl::MoeTileDesc*>(tiles.data());
    uint32_t off = 0, count = 0;
    for (uint32_t e = 0; e <= E; ++e) {
        const auto& bucket = buckets[e];
        CHECK(std::equal(bucket.begin(), bucket.end(), perm.begin()+off));
        for (size_t j = 0; j < bucket.size(); j += mtl::kMoeGroupTile) {
            CHECK(count < bound);
            if (count >= bound) return;
            const auto& d = desc[count++];
            CHECK(d.expert == (e == E ? UINT32_MAX : e) && d.start == off+j && d.offset == j &&
                  d.count == std::min<size_t>(mtl::kMoeGroupTile, bucket.size()-j));
        }
        off += bucket.size();
    }
    CHECK(rd_u32(meta, 1)[0] == count);
}

void coalescing() {
    ensure_synth_files();
    GGUFModel model;
    Qwen4HParams hp;
    EngramTable table;
    std::string err;
    CHECK_MSG(model.open(g_merged_path, &err) && load_qwen4_hparams(model, &hp, &err) &&
              table.open(model, hp, &err), err);
    if (g_failures) return;
    std::vector<uint32_t> rows(4096);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = i % 47;
    std::vector<float> ref(rows.size()*table.row_elems()), got(ref.size());
    CHECK(table.gather_rows(rows, ref.data(), &err));
    for (int pass = 1; pass <= 2; ++pass) {
        EngramTable::GatherTicket ticket;
        CHECK(table.submit_gather(rows, got.data(), &ticket, &err, true));
        CHECK(table.wait_gather(ticket, &err) && !std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float)));
        CHECK(table.rows_read() == rows.size()+47*pass);
        CHECK(!table.cache_bytes() && !table.cache_hits() && !table.cache_misses());
    }
}

// Rotate order and take the median wall time for the two projections
// against a single precomputed permutation. One untimed warmup each.
void benchmark() {
    constexpr uint32_t E = 256, K = 8, T = 512, n = K*T;
    const uint32_t bound = mtl::moe_max_tiles(n, E);
    Rng rng(143);
    std::vector<uint32_t> routes(n);
    for (auto& id : routes) id = rng.u32(E);
    auto ids = up_bytes(routes.data(), n*4), pairs = zeros(n), tiles = zeros(4*bound), meta = zeros(1);
    const uint32_t prep[] = {n, E};
    auto& ctx = *g_ctx;
    std::string err;
    CHECK_MSG(ctx.run_batch([&] {
        return ctx.encode("kernel_moe_group_pairs", {ids, pairs, tiles, meta}, prep, sizeof(prep),
                          {1}, {256}, &err);
    }, &err), err);
    for (auto type : {GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::IQ4_XS}) {
        for (bool gate : {true, false}) {
            const uint32_t in = gate ? 2048 : 512, out = gate ? 1024 : 2048;
            uint64_t rb = 0;
            CHECK(ggml_row_bytes(type, in, &rb));
            MetalMulMatParams p{rb, rb*out, in, out, T, in/16, E, K, uint32_t(gate), metal_mat_split(in)};
            auto w = up_u8(make_weights(type, in, out*E, rng, 3));
            auto x = up_f32(rand_f32(rng, in*(gate ? T : n), -1, 1)), y = zeros(n*out);
            std::vector<double> times[2];
            for (int pass = 0; pass <= 9; ++pass) for (int j = 0; j < 2; ++j) {
                const int mma = (pass+j)%2;
                std::string kernel = mma ? "mul_mm_id_sg_" : "mul_mm_id_grp_";
                kernel += metal_type_suffix(type);
                const uint32_t rows = mma ? mtl::kMoeSgRows : kMetalMmRowsPerTG / p.split;
                const auto start = std::chrono::steady_clock::now();
                CHECK_MSG(ctx.run_batch([&] {
                    return ctx.encode(kernel, {w,x,y,pairs,tiles,meta}, &p, sizeof(p), {out/rows,bound},
                                      {mma ? mtl::kMoeSgThreads : 128u}, &err);
                }, &err), err);
                if (g_failures) return;
                if (pass) times[mma].push_back(std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now()-start).count());
            }
            for (auto& v : times) std::sort(v.begin(), v.end());
            std::printf("%s %ux%u T=%u scalar %.1f us, MMA %.1f us, %.2fx\n", metal_type_suffix(type),
                        in, out, T, times[0][4], times[1][4], times[0][4]/times[1][4]);
        }
    }
}

void logits_cli() {
    namespace fs = std::filesystem;
    ensure_synth_files();
    std::string err;
    Qwen4Engine engine;
    CHECK_MSG(load_engine(engine, g_merged_path, &err), err);
    Tokenizer tok;
    std::vector<int32_t> ids;
    std::vector<float> logits;
    CHECK_MSG(tok.load(engine.model(), &err) && tok.encode("hello world", &ids, &err, true) &&
              engine.forward(ids, &logits, &err), err);
    if (g_failures) return;

    // Capture stdout in a pipe. The process runs in an otherwise empty directory.
    const auto cwd = fs::absolute(g_tmpdir) / "empty";
    fs::create_directory(cwd);
    std::string path = g_merged_path;
    auto cli = [&](std::string flags, int status) {
        const auto cmd = "cd '" + cwd.string() + "' && '" + fs::absolute(g_bin).string() + "' --model '" +
                         fs::absolute(path).string() + "' --max-ctx 64 " + flags + " 2>/dev/null";
        std::string out;
        FILE* f = popen(cmd.c_str(), "r");
        CHECK(f);
        if (!f) return out;
        char buf[4096];
        while (auto n = fread(buf, 1, sizeof(buf), f)) out.append(buf, n);
        int rc = pclose(f);
        CHECK_MSG(WIFEXITED(rc) && WEXITSTATUS(rc) == status, flags);
        CHECK(fs::is_empty(cwd));
        return out;
    };
    const std::string prompt = "--raw --prompt 'hello world' --max-tokens 0 --dump-next-logits ";
    for (auto k : {"0", "-1", "257", "x", ""}) CHECK(cli(prompt + k, 2).empty());
    for (auto mode : {"", "--serve", "--chat", "--ppl missing"}) {
        CHECK(cli(std::string("--dump-next-logits 1 ") + mode, 2).empty());
    }
    auto out = cli(prompt + "256", 0);
    auto spec = cli(prompt + "256 --spec-ngram 6", 0);
    CHECK(spec == out);
    auto generated = cli("--raw --prompt 'hello world' --max-tokens 6 --temp 0 --dump-next-logits 256", 0);
    CHECK(generated == out + greedy_text(g_merged_path, "hello world", 6) + "\n");
    // Force an exact tie over the entire vocabulary. The smaller IDs win.
    SynthModel flat = synth_model();
    auto& output = flat.m.at("output.weight").raw;
    std::fill(output.begin(), output.end(), 0);
    path = flat.write("tied_logits", {});
    json::Value tied;
    CHECK(json::parse(cli(prompt + "16", 0), &tied, &err));
    const auto* winners = tied.find("top_k");
    CHECK(winners && winners->size() == 16);
    if (winners) {
        size_t id = 0;
        for (const auto& item : winners->as_array()) {
            CHECK(item.find("id") && item.find("id")->as_number() == id);
            ++id;
        }
    }
    fs::remove(cwd);
    CHECK(!out.empty() && out.back() == '\n' && std::count(out.begin(), out.end(), '\n') == 1);
    json::Value root;
    CHECK_MSG(json::parse(out, &root, &err), err);
    if (g_failures) return;
    auto number = [](const json::Value& obj, const char* key) {
        auto v = obj.find(key);
        CHECK(v && v->is_number());
        return v ? v->as_number() : NAN;
    };
    CHECK(number(root, "vocab") == logits.size() && number(root, "n_prompt") == ids.size());
    auto top = root.find("top_k"), probes = root.find("probe_ids"), values = root.find("probe_logits");
    CHECK(top && top->size() == 256 && probes && probes->size() == 64 && values && values->size() == 64);
    if (g_failures) return;
    for (size_t i = 0; i < 64; ++i) {
        const auto id = i * (logits.size() / 64);
        CHECK(probes->as_array()[i].as_number() == id && values->as_array()[i].as_number() == logits[id]);
    }
    std::vector<size_t> order(logits.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return logits[a] > logits[b]; });
    double z = 0, sum = 0, ss = 0, entropy = 0, mass = 0;
    for (double v : logits) { z += std::exp(v); sum += v; ss += v*v; }
    for (double v : logits) {
        double p = std::exp(v) / z;
        entropy -= p * std::log(p);
    }
    for (size_t i = 0; i < top->size(); ++i) {
        auto& item = top->as_array()[i];
        double v = logits[order[i]], prob = number(item, "prob");
        CHECK(number(item, "id") == order[i] && number(item, "logit") == v);
        CHECK(std::abs(prob - std::exp(v) / z) < 1e-12);
        mass += prob;
    }
    CHECK(mass > 0 && mass <= 1.0 + 1e-12);
    CHECK(number(root, "logit_min") == logits[order.back()] && number(root, "logit_max") == logits[order.front()]);
    CHECK(std::abs(number(root, "logit_l2") - std::sqrt(ss)) < 1e-10);
    CHECK(std::abs(number(root, "logit_mean") - sum/logits.size()) < 1e-10);
    CHECK(std::abs(number(root, "logsumexp") - std::log(z)) < 1e-10);
    CHECK(std::abs(number(root, "entropy") - entropy) < 1e-10);
}

void admission() {
    ensure_synth_files();
    std::string err;
    GGUFModel model;
    CHECK_MSG(model.open(g_merged_path, &err), err);
    {
        EngineOptions opt;
        opt.max_ctx = 128;
        opt.max_ubatch = 1;
        opt.spec_max_draft = 16;
        WorkingSetEstimate est;
        CHECK_MSG(estimate_working_set(model, opt, &est, &err), err);
        opt.max_gpu_bytes = est.peak_gpu_bytes;
        Qwen4Engine engine;
        CHECK_MSG(engine.load(g_merged_path, opt, &err), err);
        std::vector<float> output;
        CHECK_MSG(engine.forward_verify(synth_prompt(17, 141), &output, &err), err);
        CHECK(!engine.context().arena_fallbacks());
    }
    Guardrails g;
    GuardrailOverrides overrides;
    for (uint64_t bytes : {0ull, (39ull << 29) + 1}) {
        overrides.max_gpu_bytes = bytes;
        CHECK(!resolve_guardrails("m1-32gb", overrides, &g, &err));
    }
    for (auto name : {"studio", "macbook", "m1-32gb"}) {
        const auto& profile = *find_host_profile(name);
        const bool m1 = profile.max_ubatch == 128;
        CHECK(m1 == (std::string(name) == "m1-32gb"));
        CHECK(profile.max_ubatch == (m1 ? 128u : 512u));
        if (m1) CHECK(profile.max_gpu_bytes == (39ull << 29));
        EngineOptions opt;
        opt.max_ctx = 131072;
        opt.max_ubatch = profile.max_ubatch;
        opt.spec_max_draft = 6;
        opt.kv_cache = mtl::KvCacheType::NVFP4;
        WorkingSetEstimate estimate;
        CHECK_MSG(estimate_working_set(model, opt, &estimate, &err), err);
        CHECK(estimate.peak_gpu_bytes < profile.max_gpu_bytes);
        // Exercise the all-row logits allocation and prefetch with the
        // estimator's peak as the actual hard allocation limit.
        opt.max_gpu_bytes = estimate.peak_gpu_bytes;
        Qwen4Engine engine;
        CHECK_MSG(engine.load(g_merged_path, opt, &err), err);
        CHECK(engine.allocated_bytes() <= estimate.resident_gpu_bytes);
        std::vector<float> output;
        CHECK_MSG(engine.forward(synth_prompt(opt.max_ubatch + 3, 14), &output, &err, true), err);
        CHECK(engine.context().batch_arena_uses() && !engine.context().arena_fallbacks());
    }
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) return 1;
        g_bin = argv[1];
        if (!MetalContext::device_available()) {
            std::puts("Metal unavailable, GPU tests skipped");
            return 0;
        }
        MetalContext ctx;
        std::string err;
        const bool bench = std::getenv("Q4M_BENCH_PREFILL") && std::string(std::getenv("Q4M_BENCH_PREFILL")) == "1";
        if (!ctx.init(&err, 0, bench ? find_host_profile("studio")->min_free_ram_bytes : 0)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        g_ctx = &ctx;
        char dir[] = "build/s14a.XXXXXX";
        if (!mkdtemp(dir)) return 1;
        g_tmpdir = dir;
        run_test("grouped expert MMA vs FP64", indexed);
        run_test("stable partitioned grouping", partitioned);
        run_test("coalesced Engram reads without a cache", coalescing);
        if (bench) run_test("grouped projection timings", benchmark);
        run_test("profile arena and peak admission", admission);
        run_test("stdout fidelity probe vs engine", logits_cli);
        for (const auto& path : g_tmpfiles) ::unlink(path.c_str());
        ::rmdir(dir);
        std::printf("test_slice14a: %s (%d checks)\n", g_failures ? "FAIL" : "PASS", g_checks);
        return g_failures ? 1 : 0;
    }
}
