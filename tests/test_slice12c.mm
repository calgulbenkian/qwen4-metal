#define SLICE7_MAIN test_slice7_main
#include "test_slice7.mm"
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>

extern char** environ;

namespace {
void estimates() {
    std::string err;
    for (auto type : {KvCacheType::F32, KvCacheType::F16, KvCacheType::NVFP4}) {
        Qwen4Engine engine;
        CHECK(engine.estimate_snapshot_bytes(12) == 0);
        EngineOptions opt;
        opt.max_ctx = 64;
        opt.max_ubatch = 16;
        opt.kv_cache = type;
        CHECK_MSG(engine.load(g_unmerged_path, opt, &err), err);
        for (uint32_t n : {0, 1, 3, 4, 5, 12, 17}) {
            const auto estimate = engine.estimate_snapshot_bytes(n);
            if (n) CHECK_MSG(engine.forward_state(synth_prompt(n - engine.n_past(), 123), &err), err);
            EngineSnapshot snap;
            CHECK_MSG(engine.save_snapshot(&snap, &err), err);
            CHECK(estimate && estimate == engine.snapshot_bytes() && estimate == snap.host_bytes());
        }
    }
}

void counting() {
    std::string err;
    auto opt = s7_opts(g_unmerged_path, 1024);
    opt.lazy_load = true;
    opt.engine.max_ubatch = 128;
    opt.turn_snap_max_host_bytes = 1;
    std::atomic<int> steps{0};
    opt.on_prefill_step = [&] { ++steps; };
    g_s7_force.set({'z', synth_model().vocab.id("<|im_end|>")});
    Server server(opt);
    CHECK_MSG(server.start(&err), err);
    const auto port = server.bound_port();
    auto post = [&](std::string path, std::string body) { return s7_http(port, "POST", path, body); };
    auto past = [&] { return jnum(s7_http(port, "GET", "/health").json.find("n_past")); };
    const std::string raw = R"({"text":"<|im_end|>z"})";
    const std::string tools = R"({"messages":[{"role":"user","content":"hi"}],"think":false,"tools":)" +
                              s7_tools_json() + "}";
    uint64_t count = 0;
    for (bool loaded : {false, true}) {
        CHECK(jnum(post("/api/tokenize", raw).json.find("tokens")) == 2);
        auto r = post("/api/tokenize", tools);
        CHECK_MSG(r.status == 200, r.body);
        CHECK(jnum(r.json.find("max_ctx")) == 1024 && jnum(r.json.find("turn_snap_max_host_bytes")) == 1);
        CHECK(r.json.find("turn_snap_eligible") && r.json.find("turn_snap_eligible")->as_bool() == !loaded);
        CHECK((jnum(r.json.find("turn_snap_estimated_bytes")) > 0) == loaded);
        CHECK(post("/api/tokenize", R"({"text":"a","messages":[]})").status == 400);
        CHECK(post("/api/tokenize", R"({"messages":[{"role":"tool","content":"a"}]})").status == 400);
        if (!loaded) {
            CHECK(!server.loaded() && server.gpu_resident_bytes() == 0 && !steps);
            count = jnum(r.json.find("tokens"));
            CHECK(post("/api/chat", R"({"message":"one"})").status == 200);
        } else {
            CHECK(jnum(r.json.find("tokens")) == count);
        }
    }
    const auto before = past();
    CHECK(before > 0 && before < 128);
    CHECK(post("/api/tokenize", tools).status == 200 && past() == before);
    CHECK(post("/api/chat", R"({"message":"two"})").status == 200 && past() > before);
    const std::string one = R"({"messages":[{"role":"user","content":")" + std::string(80, 'a') + R"("}]})";
    steps = 0;
    auto r = post("/v1/chat/completions", one);
    CHECK_MSG(r.status == 200 && steps == 1, r.body);
    CHECK(jstr(jpath(r.json, {"usage", "prompt_tokens_details", "turn_snap_skip_reason"})) == "cap");
    CHECK(jnum(s7_http(port, "GET", "/health").json.find("turn_snap_skips_cap")) == 1);
    r = post("/v1/chat/completions", tools);
    CHECK_MSG(r.status == 200 && jnum(jpath(r.json, {"usage", "prompt_tokens"})) == count, r.body);
    // Token counting must also leave the live OpenAI prefix reusable.
    CHECK(post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hello"}]})").status == 200);
    CHECK(post("/api/tokenize", tools).status == 200);
    const std::string extension =
        R"({"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"<think>\n\n</think>\n\nz",)"
        R"("tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"ok"}]})";
    r = post("/v1/chat/completions", extension);
    CHECK_MSG(jstr(jpath(r.json, {"usage", "prompt_tokens_details", "snapshot_status"})) == "live_extend", r.body);
    server.stop();
    g_s7_force.set({});
}

std::string drain(int fd) {
    std::string text;
    pollfd p{fd, POLLIN, 0};
    char buf[1024];
    while (::poll(&p, 1, 10000) > 0) {
        const auto n = ::read(fd, buf, sizeof(buf));
        if (!n) {
            ::close(fd);
            return text;
        }
        if (n < 0) break;
        text.append(buf, size_t(n));
    }
    ::close(fd);
    CHECK(false);
    return {};
}

void cli() {
    for (const std::string token : {"", "test-only-bearer"}) {
        int auth[2], ready[2], logs[2];
        CHECK(!pipe(auth) && !pipe(ready) && !pipe(logs));
        const std::string input = token + "\r\n";
        CHECK(write(auth[1], input.data(), input.size()) == ssize_t(input.size()));
        close(auth[1]);
        std::vector<std::string> args{g_bin, "--model", g_unmerged_path, "--serve", "--lazy-load",
                                      "--port", "0", "--profile", "macbook", "--max-ctx", "512",
                                      "--max-gpu-gb", "1", "--min-free-gb", "0",
                                      "--turn-snap-mb", "0", "--turn-snap-max-tokens", "32768", "--no-adaptive-ngram",
                                      "--ready-fd", std::to_string(ready[1]), "--auth-token-fd", std::to_string(auth[0])};
        std::vector<char*> av;
        for (auto& arg : args) av.push_back(arg.data());
        av.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        for (int fd : {1, 2}) posix_spawn_file_actions_adddup2(&actions, logs[1], fd);
        pid_t pid = -1;
        int rc = posix_spawn(&pid, g_bin.c_str(), &actions, nullptr, av.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        close(auth[0]);
        close(ready[1]);
        close(logs[1]);
        CHECK(!rc);
        if (rc) return;
        const auto line = drain(ready[0]);
        if (!token.empty()) {
            json::Value v;
            CHECK(json::parse(line, &v, nullptr));
            CHECK(std::count(line.begin(), line.end(), '\n') == 1 && line.back() == '\n');
            CHECK(line.find(token) == std::string::npos && jnum(v.find("pid")) == uint64_t(pid));
            const auto port = jnum(v.find("port"));
            CHECK(port > 0 && port <= 65535 && jstr(v.find("profile")) == "macbook");
            CHECK(jnum(v.find("max_ctx")) == 512 && jnum(v.find("max_gpu_bytes")) == 1ull << 30);
            CHECK(jnum(v.find("min_free_ram_bytes")) == 0);
            for (auto key : {"ok", "auth_required", "lazy_load"}) CHECK(v.find(key) && v.find(key)->as_bool());
            for (const std::string path : {"/health", "/api/tokenize", "/v1/models", "/v1/chat/completions"}) {
                const bool get = path == "/health" || path == "/v1/models";
                auto request = [&](std::string headers) {
                    return s7_http(port, get ? "GET" : "POST", path, get ? "" : R"({"text":"z"})", headers);
                };
                CHECK(request("").status == 401);
                CHECK(request("Authorization: Bearer test-only-bearEX\r\n").status == 401);
                CHECK(request("Authorization: Bearer " + token + "\r\n").status ==
                      (path == "/v1/chat/completions" ? 400 : 200));
            }
            const auto hresp = s7_http(port, "GET", "/health", "", "Authorization: Bearer " + token + "\r\n");
            json::Value hv;
            CHECK(hresp.status == 200 && json::parse(hresp.body, &hv, nullptr));
            CHECK(jnum(hv.find("turn_snap_max_tokens")) == 32768);
            CHECK(hv.find("turn_snap_max_host_bytes") && jnum(hv.find("turn_snap_max_host_bytes")) == 0);
            CHECK(hv.find("spec_adaptive_ngram") && !hv.find("spec_adaptive_ngram")->as_bool());
            CHECK(hv.find("spec_cost_adaptive") && !hv.find("spec_cost_adaptive")->as_bool());
        } else CHECK(line.empty());
        if (!token.empty() || !line.empty()) kill(pid, SIGTERM);
        int status = 0;
        CHECK(waitpid(pid, &status, 0) == pid);
        const auto log = drain(logs[0]);
        CHECK(WIFEXITED(status) && (WEXITSTATUS(status) == 0) == !token.empty());
        CHECK(token.empty() || log.find(token) == std::string::npos);
    }
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        g_bin = argc > 1 ? argv[1] : "";
        char dir[] = "/tmp/q4m12c.XXXXXX";
        if (!mkdtemp(dir)) return 1;
        g_tmpdir = dir;
        ensure_synth_files();
        run_test("inherited authentication and readiness", cli);
        if (MetalContext::device_available()) {
            run_test("snapshot estimates", estimates);
            run_test("token counts, chat continuity and split avoidance", counting);
        } else std::printf("Metal unavailable, GPU tests skipped\n");
        for (const auto& path : g_tmpfiles) ::unlink(path.c_str());
        ::rmdir(dir);
        std::printf("test_slice12c: %s (%d checks)\n", g_failures ? "FAIL" : "PASS", g_checks);
        return g_failures ? 1 : 0;
    }
}
