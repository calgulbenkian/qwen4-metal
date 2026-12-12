// Reuse the synthetic GGUF, HTTP client and JavaScriptCore DOM harness.
#define SLICE7_MAIN test_slice7_main
#include "test_slice7.mm"
#include "synthetic_mtp.hpp"

namespace {
constexpr uint64_t floor_bytes = 16ull << 30;
std::atomic<uint64_t> available{UINT64_MAX};
bool probe(uint64_t* out, std::string*) {
    *out = available.load();
    return true;
}

void host_policy() {
    HostRamInfo info;
    std::string err;
    uint64_t bytes = 0;
    CHECK(!host_ram_info(nullptr, &err));
    CHECK_MSG(host_ram_info(&info, &err), err);
    CHECK(info.physical_bytes && info.available_bytes <= info.physical_bytes);
    CHECK(info.available_bytes == std::min(info.physical_bytes,
          info.free_unused_bytes + info.speculative_bytes + info.inactive_bytes));
    CHECK(host_available_ram_bytes(&bytes, &err) && bytes && bytes <= info.physical_bytes);
    Guardrails g;
    GuardrailOverrides ov;
    for (uint64_t value : std::vector<uint64_t>{0, 1, floor_bytes - 1, floor_bytes, floor_bytes + 1}) {
        ov.min_free_ram_bytes = value;
        CHECK(resolve_guardrails("studio", ov, &g, &err) == (value >= floor_bytes));
        if (value < floor_bytes) CHECK(s7_has(err, "studio") && s7_has(err, "min_free_ram_bytes"));
        for (auto profile : {"", "macbook", "m1-32gb"}) {
            CHECK(resolve_guardrails(profile, ov, &g, &err) && g.min_free_ram_bytes == value);
        }
    }
}

void allocations() {
    MetalContext ctx;
    ctx.set_ram_probe(probe);
    std::string err;
    CHECK(ctx.init(&err, 0, floor_bytes));
    MetalBuffer b;
    for (int delta : {-1, 0, 1}) {
        available = floor_bytes + delta;
        CHECK(ctx.check_host_ram_floor(0, "test", &err) == (delta >= 0));
        CHECK(ctx.alloc(1, &b, &err) == (delta == 1));
        available = floor_bytes + 256 + delta;
        CHECK(ctx.reserve_scratch_arena(1, &err) == (delta >= 0));
        CHECK(ctx.begin_batch(&err));
        available = floor_bytes + 512 + delta;
        CHECK(ctx.use_batch_arena(257, &err) == (delta >= 0));
        ctx.abort_batch();
    }
    available = UINT64_MAX;
    CHECK(ctx.begin_batch(&err));
    MetalBinding v;
    CHECK(ctx.alloc_arena_scratch(17, &v, &err));
    ctx.release_scratch_arena();
    CHECK(ctx.arena_mark() == 17 && ctx.scratch_arena_bytes() == 256);
    const MetalBuffer *first, *second, *third;
    CHECK(ctx.alloc_reusable_batch_scratch(0, 16, &first, &err));
    CHECK(ctx.alloc_reusable_batch_scratch(0, 32, &second, &err));
    CHECK(ctx.alloc_reusable_batch_scratch(0, 24, &third, &err));
    CHECK(first != second && second == third && first->bytes() == 16);
    ctx.abort_batch();
    CHECK(ctx.arena_mark() == 0);
    CHECK(ctx.begin_batch(&err) && ctx.alloc_arena_scratch(12, &v, &err));
    CHECK(ctx.end_batch_and_wait(&err) && ctx.arena_mark() == 0);
}

void qsa() {
    auto& ctx = *g_ctx;
    std::string err;
    Rng rng(12);
    CHECK(ctx.reserve_scratch_arena(8 << 20, &err));
    for (uint32_t budget : {2, 512}) {
        QsaFixture f;
        f.d = small_qsa(budget * 4);
        f.d.max_ctx = budget * 4 + 8;
        f.init(12, GGMLType::Q8_0, GGMLType::F32, 4);
        mtl::QsaCache a, b;
        CHECK(a.init(ctx, f.d, &err) && b.init(ctx, f.d, &err));
        const auto w = f.weights(false);
        const uint32_t n = f.d.n_embd;
        auto x = up_f32(rand_f32(rng, n * 16, -1, 1));
        auto y = zeros(n * 16), ref = zeros(n * 16), mask = zeros(16 * (budget + 2));
        // Fill the long prefix in bounded chunks. Then exercise all starting
        // alignments and the first block that exceeds the budget.
        uint32_t pos = 0;
        while (pos < f.d.max_ctx) {
            uint32_t count = pos < budget * 4 - 4 ? std::min(16u, budget * 4 - 4 - pos) : 1;
            const uint32_t nb = (pos + count) / 4;
            const auto base = ctx.allocated_bytes();
            CHECK_MSG(ctx.begin_batch(&err), err);
            CHECK_MSG(mtl::qsa_forward(ctx, f.d, w, x, count, pos, &a, y, &err), err);
            CHECK((ctx.allocated_bytes() == base) == (nb <= budget));
            CHECK_MSG(ctx.end_batch_and_wait(&err), err);
            CHECK(ctx.allocated_bytes() == base);
            CHECK_MSG(ctx.run_batch([&] {
                return mtl::qsa_forward(ctx, f.d, w, x, count, pos, &b, ref, &err, mask);
            }, &err), err);
            CHECK_MSG(same_bits(rd_f32(y, n * count), rd_f32(ref, n * count)), std::to_string(pos + count));
            CHECK(std::memcmp(a.idx_pool().data(), b.idx_pool().data(), a.idx_pool().bytes()) == 0);
            CHECK(std::memcmp(a.idx_tail().data(), b.idx_tail().data(), a.idx_tail().bytes()) == 0);
            pos += count;
        }
        if (budget != 2) continue;
        mtl::QsaCache layers[4];
        MetalBuffer outputs[4];
        for (int i = 0; i < 4; ++i) {
            CHECK(layers[i].init(ctx, f.d, &err));
            outputs[i] = zeros(n * 16);
        }
        const auto base = ctx.allocated_bytes();
        CHECK(ctx.begin_batch(&err));
        const MetalBuffer* slot = nullptr;
        for (int i = 0; i < 2; ++i) CHECK(ctx.alloc_reusable_batch_scratch(i, 16 * 4 * 4, &slot, &err));
        const auto pair = ctx.allocated_bytes() - base;
        ctx.abort_batch();
        CHECK(pair > 0 && ctx.begin_batch(&err));
        for (int i = 0; i < 4; ++i) {
            ctx.arena_rewind(0);
            CHECK_MSG(mtl::qsa_forward(ctx, f.d, w, x, 16, 0, &layers[i], outputs[i], &err), err);
            CHECK(ctx.allocated_bytes() == base + pair);
        }
        CHECK(ctx.end_batch_and_wait(&err) && ctx.allocated_bytes() == base);
        for (int i = 1; i < 4; ++i) CHECK(same_bits(rd_f32(outputs[0], n * 16), rd_f32(outputs[i], n * 16)));
    }
    ctx.release_scratch_arena();
}

void gdn() {
    auto& ctx = *g_ctx;
    std::string err;
    GdnFixture f;
    f.d = {256, 4, 8, 32, 16, 4};
    f.init(31, GGMLType::Q8_0, GGMLType::F16, GGMLType::Q4_0, 4);
    mtl::GdnState a, b;
    CHECK(a.init(ctx, f.d, &err) && b.init(ctx, f.d, &err));
    Rng rng(5);
    auto x = up_f32(rand_f32(rng, 3 * 256, -1, 1)), y = zeros(768), ref = zeros(768);
    auto ssm = zeros(2 * 8 * 32 * 16), conv = zeros(2 * 3 * f.d.conv_dim());
    mtl::GdnSnap snap{ssm, conv};
    CHECK(ctx.reserve_scratch_arena(1 << 20, &err));
    const auto base = ctx.allocated_bytes();
    CHECK(ctx.begin_batch(&err));
    CHECK_MSG(mtl::gdn_forward(ctx, f.d, f.weights(false), x, 3, &a, ref, &err), err);
    CHECK_MSG(mtl::gdn_forward(ctx, f.d, f.weights(false), x, 3, &b, y, &err, &snap), err);
    CHECK(ctx.allocated_bytes() == base);
    CHECK(ctx.end_batch_and_wait(&err));
    CHECK(same_bits(rd_f32(ref, 768), rd_f32(y, 768)));
    CHECK(std::memcmp(a.ssm().data(), b.ssm().data(), a.ssm().bytes()) == 0);
    ctx.release_scratch_arena();
}

void prefill() {
    s10_ensure_mtp();
    std::string err;
    const auto ids = synth_prompt(8, 42);
    EngineSnapshot ref;
    std::vector<float> logits, hidden, draft;
    for (int path = 0; path < 3; ++path) {
        EngineOptions o;
        o.enable_mtp = true;
        o.max_ctx = 64;
        o.max_ubatch = path == 1 ? 4 : 8;
        Qwen4Engine eng;
        CHECK_MSG(eng.load(g_mtp_path, o, &err), err);
        std::span<const int32_t> input(ids);
        EngineSnapshot state;
        std::vector<float> out, h, d;
        if (path == 2) {
            CHECK_MSG(eng.forward_state(input.first(4), &err), err);
            CHECK(eng.head_projections() == 0 && eng.mtp_base_hidden(&h));
            CHECK(eng.save_snapshot(&state, &err) && state.n_past == 4);
            input = input.last(4);
        }
        CHECK_MSG(eng.forward(input, &out, &err), err);
        CHECK(eng.head_projections() == 1 && eng.n_past() == 8);
        CHECK(eng.mtp_base_hidden(&h) && eng.mtp_n_past() == 7);
        CHECK_MSG(eng.save_snapshot(&state, &err), err);
        CHECK_MSG(eng.mtp_draft_step(ids[0], 7, true, &d, &err), err);
        if (!path) {
            ref = state;
            logits = out;
            hidden = h;
            draft = d;
        } else {
            CHECK(same_bits(logits, out));
            CHECK(same_bits(hidden, h));
            CHECK(same_bits(draft, d));
            CHECK(same_bits(state.data, ref.data) && state.history == ref.history && state.kv_bytes == ref.kv_bytes);
        }
        if (path != 1) continue;
        CHECK(eng.reset_state(&err));
        int checks = 0;
        CHECK(!eng.forward(ids, &out, &err, false, [&] { return ++checks == 2; }));
        CHECK(err == "prefill cancelled" && eng.n_past() == 4 && out.empty());
        CHECK(!eng.forward_state(ids, &err) && eng.reset_state(&err));
        CHECK(eng.forward(ids, &out, &err, true) && eng.head_projections() == 3);
    }
}

constexpr auto completions = "/v1/chat/completions";

void server_cases() {
    ensure_synth_files();
    std::string err;
    GGUFModel model;
    Tokenizer tok;
    CHECK(model.open(g_unmerged_path, &err) && tok.load(model, &err));
    const std::string raw = R"(<tool_call>{"name":"get_time","arguments":{}}</tool_call>)";
    std::vector<int32_t> forced;
    CHECK(tok.encode(raw, &forced, &err, true));
    const uint32_t length = forced.size();
    const int32_t stop = tok.token_id("<|im_end|>");
    forced.push_back(stop);
    g_s7_force.set(forced);
    auto opt = s7_opts(g_unmerged_path, 1024);
    opt.engine.max_ubatch = 16;
    std::atomic<uint16_t> port{0};
    std::atomic<uint64_t> previous{0};
    std::atomic<int> action{0}, boundaries{0};
    std::atomic<bool> accepted{false}, rejected{false};
    auto request_stop = [&] {
        auto h = s7_http(port, "GET", "/health");
        const auto id = jnum(h.json.find("generation_id"));
        auto send = [&](uint64_t target) {
            return s7_http(port, "POST", "/api/stop", "{\"generation_id\":" + std::to_string(target) + "}").body;
        };
        rejected = id > previous && send(previous ? previous.load() : id + 1) == R"({"ok":true,"stopping":false})";
        if (action != 3) accepted = send(id) == R"({"ok":true,"stopping":true})";
        previous = id;
        action = 0;
    };
    opt.on_prefill_step = [&] {
        if (action == 2 && ++boundaries == 2) request_stop();
    };
    opt.on_token_step = [&](uint32_t i) {
        if ((action == 1 || action == 3) && i + 1 == length) request_stop();
    };
    Server srv(opt);
    CHECK_MSG(srv.start(&err), err);
    port = srv.bound_port();
    auto post = [&](const std::string& body) { return s7_http(port, "POST", completions, body); };
    auto health = [&](const char* key) { return jnum(s7_http(port, "GET", "/health").json.find(key)); };
    auto req = [&](bool stream, uint32_t limit) {
        return post(R"({"messages":[{"role":"user","content":"time?"}],"tools":)" + s7_tools_json() +
                    ",\"stream\":" + (stream ? "true" : "false") + ",\"max_tokens\":" + std::to_string(limit) + "}");
    };
    for (bool stream : {false, true}) {
        for (int mode : {0, 1}) {
            action = mode;
            accepted = rejected = false;
            const auto result = req(stream, length + mode);
            CHECK_MSG(result.status == 200 && !s7_has(result.body, "tool_calls"), result.body);
            CHECK(s7_has(result.body, mode ? R"("finish_reason":"cancelled")" : R"("finish_reason":"length")"));
            CHECK(s7_has(result.body, "<tool_call>") && s7_has(result.body, "</tool_call>"));
            if (mode) CHECK(accepted && rejected);
            CHECK(health("generation_id") == 0);
        }
    }
    CHECK(s7_http(port, "POST", "/api/reset", "{}").status == 200);
    action = 2;
    accepted = rejected = false;
    auto interrupted = req(false, length + 1);
    CHECK(interrupted.status == 200 && accepted && rejected && boundaries == 2);
    CHECK(jstr(s7_choice(interrupted).find("finish_reason")) == "cancelled" && health("n_past") == 0);
    action = 3;
    rejected = false;
    auto retry = req(false, length + 1);
    CHECK(rejected && jstr(s7_choice(retry).find("finish_reason")) == "tool_calls");

    g_s7_force.set({stop});
    auto chat = [&] { return s7_http(port, "POST", "/api/chat", R"({"message":"hello"})"); };
    CHECK(chat().status == 200);
    auto before = health("n_past");
    CHECK(before > 0);
    CHECK(post(R"({"messages":[{"role":"user","content":")" + std::string(1200, 'x') + R"("}]})").status == 400);
    CHECK(post(R"({"messages":[{"role":"tool","content":"bad"}]})").status == 400);
    CHECK(chat().status == 200 && health("n_past") > before);
    const std::string a = R"({"id":"a","function":{"name":"f"}})";
    const std::string b = R"({"id":"b","function":{"name":"f"}})";
    const std::string one = R"(,{"role":"tool","tool_call_id":"a","content":"result"})";
    const std::string two = R"(,{"role":"tool","tool_call_id":"b","content":"result"})";
    auto history = [&](const std::string& calls, const std::string& replies) {
        return post(R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":null,"tool_calls":[)" +
                    calls + "]}" + replies + "]}").status;
    };
    CHECK(history(a, two) == 400);
    CHECK(history(a + "," + a, one + two) == 400);
    CHECK(history(a + "," + b, one + one) == 400);
    CHECK(history(a + "," + b, one) == 400);
    CHECK(history(a + "," + b, two + one) == 200);
    CHECK(history(R"({"function":{"name":"f"}})", "") == 400);
    CHECK(history(R"({"function":{"name":"f"}})", one) == 200);
    srv.stop();
}

void reload() {
    auto& sm = synth_model();
    std::string err;
    auto path = tmp_path("reload.gguf");
    const auto tensors = sm.tensors({});
    auto kvs = sm.kvs({});
    CHECK(write_file(path, build_gguf(kvs, tensors)));
    Server srv(s7_opts(path));
    CHECK_MSG(srv.start(&err), err);
    const auto port = srv.bound_port();
    auto ask = [&] {
        return s7_http(port, "POST", completions, R"({"messages":[{"role":"user","content":"x"}],"max_tokens":2})");
    };
    g_s7_force.set({'x', sm.vocab.id("<|im_end|>")});
    CHECK(s7_content(ask()) == "x");
    CHECK(s7_http(port, "POST", "/api/unload", "{}").status == 200);
    auto v = sm.vocab;
    std::swap(v.tokens['x'], v.tokens['y']);
    std::swap(v.tokens[v.id("<|im_end|>")], v.tokens[v.id("<|im_start|>")]);
    kvs = replace_kv(kvs, kv_arr_str("tokenizer.ggml.tokens", v.tokens));
    kvs = replace_kv(kvs, kv_u32("tokenizer.ggml.eos_token_id", v.id("<|im_end|>")));
    CHECK(write_file(path, build_gguf(kvs, tensors)));
    g_s7_force.set({'x', v.id("<|im_end|>")});
    auto result = ask();
    CHECK_MSG(s7_content(result) == "y" && jstr(s7_choice(result).find("finish_reason")) == "stop", result.body);
    srv.stop();
}

void snapshot_floor() {
    ensure_synth_files();
    auto opt = s7_opts(g_unmerged_path, 512);
    opt.engine.max_ubatch = 16;
    opt.engine.min_free_ram_bytes = floor_bytes;
    opt.ram_probe = probe;
    available = UINT64_MAX;
    std::string err;
    Server srv(opt);
    CHECK_MSG(srv.start(&err), err);
    const auto port = srv.bound_port();
    Qwen4Engine ref;
    ref.context().set_ram_probe(probe);
    Tokenizer tok;
    CHECK(ref.load(g_unmerged_path, opt.engine, &err) && tok.load(ref.model(), &err));
    // Force a different assistant token than in the extension to prevent live reuse.
    g_s7_force.set({'z', tok.token_id("<|im_end|>")});
    const std::string text(80, 'a');
    for (bool prefix : {true, false}) {
        const std::string role = prefix ? "system" : "user";
        std::string rendered;
        std::vector<int32_t> ids;
        CHECK(format_chat({{role, text}}, false, &rendered, &err, false));
        CHECK(tok.encode(rendered, &ids, &err, true) && ids.size() >= kPrefixMinTokens);
        CHECK(ref.reset_state(&err) && ref.forward_state(ids, &err));
        const uint64_t need = ref.snapshot_bytes();
        auto ask = [&](bool extend) {
            std::string prompt = "{\"messages\":[{\"role\":\"" + role + "\",\"content\":\"" + text + "\"}";
            if (prefix) prompt += extend ? R"(,{"role":"user","content":"two"})" : R"(,{"role":"user","content":"one"})";
            else if (extend) prompt += R"(,{"role":"assistant","content":"other"},{"role":"user","content":"more"})";
            return s7_http(port, "POST", completions, prompt + "]}");
        };
        for (int delta : {-1, 0, 1}) {
            CHECK(s7_http(port, "POST", "/api/reset", "{}").status == 200);
            available = floor_bytes + need + delta;
            CHECK(ask(false).status == 200);
            available = UINT64_MAX;
            const auto next = ask(true);
            CHECK_MSG(next.status == 200 && s7_cached(next) == (delta < 0 ? 0 : ids.size()), next.body);
        }
    }
    srv.stop();
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        g_bin = argc > 1 ? argv[1] : "";
        char dir[] = "/tmp/q4m12a.XXXXXX";
        if (!mkdtemp(dir)) return 1;
        g_tmpdir = dir;
        run_test("XNU queues and Studio floor", host_policy);
        run_test("handoff safety, failed reset and SSE EOF", test_s7_ui);
        MetalContext ctx;
        std::string err;
        if (MetalContext::device_available()) {
            if (!ctx.init(&err)) return 1;
            g_ctx = &ctx;
            run_test("allocation floor and scratch lifetimes", allocations);
            run_test("QSA selection boundaries and serial scratch", qsa);
            run_test("inline GDN snapshot params", gdn);
            run_test("generation IDs, incomplete tools and chat validation", server_cases);
            run_test("tokenizer and stop IDs on reload", reload);
            run_test("prefix and turn snapshot RAM boundaries", snapshot_floor);
            run_test("state-only prefill, MTP and cancellation", prefill);
        } else {
            std::printf("Metal unavailable, GPU and server tests skipped\n");
        }
        for (const auto& path : g_tmpfiles) ::unlink(path.c_str());
        ::rmdir(dir);
        std::printf("test_slice12a: %s (%d checks)\n", g_failures ? "FAIL" : "PASS", g_checks);
        return g_failures ? 1 : 0;
    }
}
