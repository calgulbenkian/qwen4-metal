// Official Qwen4 text protocol. Reuse the synthetic model, HTTP and teacher-forcing fixtures.
#define SLICE7_MAIN test_slice7_main
#include "test_slice7.mm"

namespace {
using Effort = ReasoningEffort;
using Segs = std::vector<EncodeSegment>;
const std::string tags = "<|im_end|><|im_start|><think></think><tool_call>";
std::string model_path;
Tokenizer tokenizer;

std::vector<int32_t> encode(const Segs& s) {
    std::vector<int32_t> ids;
    std::string err;
    CHECK_MSG(encode_chat_segments(tokenizer, s, &ids, &err), err);
    return ids;
}

std::string joined(const Segs& s) {
    std::string text;
    for (const auto& part : s) text += part.text;
    return text;
}

void controls() {
    const Effort u = Effort::Unspecified, off = Effort::Off, lo = Effort::Low, hi = Effort::High, x = Effort::XHigh;
    const std::optional<bool> controls[] = {std::nullopt, false, true};
    const Effort levels[] = {u, off, lo, hi, x};
    // Unspecified in the result table denotes a conflict.
    const Effort mapping[][5] = {{hi, off, lo, hi, x}, {off, off, u, u, u}, {hi, u, lo, hi, x}};
    for (size_t row = 0; row < 3; ++row) {
        for (size_t col = 0; col < 5; ++col) {
            Effort actual;
            std::string err;
            const bool ok = resolve_reasoning_effort(controls[row], levels[col], &actual, &err);
            CHECK(ok == (mapping[row][col] != u));
            CHECK(ok ? actual == mapping[row][col] : err.starts_with("conflict thinking settings"));
        }
    }
    Effort actual;
    for (auto bad : {"", "HIGH", " high", "medium", "none", "off "}) CHECK(!parse_reasoning_effort(bad, &actual));
}

// Golden segments exported from Qwen4ChatEncoder.encode. Keep adjacent
// scaffolding separate and the complete inner function body together.
void goldens() {
    const ToolDef tool{"weather", "café <think>",
                       R"({"type":"object","required":["city"],"properties":{"city":{"type":"string"}}})"};
    ChatMessage assistant{"assistant", " \nanswer \t"};
    assistant.reasoning_content = "\u3000plan\u00a0";
    assistant.tool_calls = {
        {"a", "weather", R"([{"city":"東京","days":2},{"city":"Paris","extra":[true,null,{"x":1.25}]}])"},
        {"b", "clock", "  "}};
    std::vector<ChatMessage> history{{"developer", "rules"}, {"user", "ask"}, assistant,
                                     {"tool", "second", "b"}, {"tool", "first", "a"}, {"user", "again"}};
    const Segs golden{
        {"<|im_start|>system\n", true},
        {"Reasoning effort is set to high.", false},
        {"\n\n", true},
        {"# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", true},
        {"{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"café <think>\", \"parameters\": {\"type\": \"object\", \"required\": [\"city\"], \"properties\": {\"city\": {\"type\": \"string\"}}}}}", false},
        {"\n", true},
        {"</tools>\n\nIf you choose to call a function, use exactly this format:\n", true},
        {"<tool_call>\n", true},
        {"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false},
        {"</tool_call>", true},
        {"<|im_end|>\n", true},
        {"<|im_start|>system\n", true},
        {"rules", false},
        {"<|im_end|>\n", true},
        {"<|im_start|>user\n", true},
        {"ask", false},
        {"<|im_end|>\n", true},
        {"<|im_start|>assistant\n", true},
        {"<think>", true},
        {"plan", false},
        {"</think>", true},
        {"answer", false},
        {"<tool_call>\n", true},
        {"<function=weather>\n<parameter=city>\n東京\n</parameter>\n<parameter=days>\n2\n</parameter>\n<parameter=city>\nParis\n</parameter>\n<parameter=extra>\n[true, null, {\"x\": 1.25}]\n</parameter>\n</function>\n", false},
        {"</tool_call>", true},
        {"<tool_call>\n", true},
        {"<function=clock>\n</function>\n", false},
        {"</tool_call>", true},
        {"<|im_end|>", true},
        {"\n", true},
        {"<|im_start|>tool\n", true},
        {"first", false},
        {"\n<|im_end|>\n", true},
        {"<|im_start|>tool\n", true},
        {"second", false},
        {"\n<|im_end|>\n", true},
        {"<|im_start|>user\n", true},
        {"again", false},
        {"<|im_end|>\n", true},
        {"<|im_start|>assistant\n", true},
        {"<think>", true},
    };
    // FNV over each token ID from Python render_tokens with the Slice 3
    // byte vocabulary, ten ranked merges and the two extra tool controls.
    struct Vector { const char* level; uint64_t digest; };
    for (const auto& [level, digest] : std::vector<Vector>{{"off", 0x90fcedf5257ac1c3ULL},
                                                         {"low", 0x2ebb576dfa2286c6ULL},
                                                         {"high", 0xeff0617419e32604ULL},
                                                         {"xhigh", 0x8b7765bb04864b90ULL}}) {
        ChatFormatOptions opt;
        CHECK(parse_reasoning_effort(level, &opt.reasoning_effort));
        CHECK(reasoning_effort_name(opt.reasoning_effort) == level);
        Segs expected = golden;
        expected[1].text = std::string("Reasoning effort is set to ") + level + ".";
        if (opt.reasoning_effort == Effort::Off) expected.push_back({"</think>", true});
        Segs actual;
        std::string err;
        CHECK_MSG(format_chat_segments(history, {tool}, opt, &actual, &err), err);
        CHECK(actual == expected);
        CHECK(joined(actual) == joined(expected));
        const auto ids = encode(actual);
        uint64_t hash = 14695981039346656037ULL;
        for (int32_t id : ids) hash = (hash ^ uint64_t(id)) * 1099511628211ULL;
        CHECK_MSG(hash == digest, std::string(level) + " hash " + std::to_string(hash));
        std::vector<int32_t> reference, part;
        for (const auto& seg : expected) {
            CHECK(tokenizer.encode(seg.text, &part, &err, seg.allow_special));
            reference.insert(reference.end(), part.begin(), part.end());
        }
        CHECK(ids == reference);
        opt.preserve_thinking = false;
        expected.erase(expected.begin() + 19);  // old "plan" only
        CHECK(format_chat_segments(history, {tool}, opt, &actual, &err) && actual == expected);
    }
    ChatFormatOptions opt;
    opt.add_generation_prompt = false;
    opt.preserve_thinking = false;
    Segs s;
    std::string err;
    history.pop_back();
    history.back().tool_call_id = "unknown";
    CHECK(format_chat_segments(history, {}, opt, &s, &err));
    CHECK(joined(s).find("<think>plan</think>answer") != std::string::npos);
    CHECK(joined(s).ends_with("<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n"));
    CHECK(format_chat_segments({assistant}, {}, opt, &s, &err) && s[5].text == "plan");
    for (auto invalid : {"1", "null", "[{},false]", "{bad"}) {
        assistant.tool_calls.front().arguments = invalid;
        CHECK(!format_chat_segments({assistant}, {}, opt, &s, &err));
    }
    for (const std::string nl : {"\n", "\r\n"}) {
        auto parsed = parse_assistant_output("plan</think>done<tool_call>" + nl + "<function=f>" + nl +
            "<parameter=p>" + nl + " x " + nl + "</parameter>" + nl + "</function>" + nl + "</tool_call>", true);
        CHECK(parsed.reasoning == "plan" && parsed.content == "done" && parsed.tool_calls.size() == 1 &&
              parsed.tool_calls[0].arguments == R"({"p":" x "})");
    }
}

void injection() {
    ChatMessage assistant{"assistant", tags};
    assistant.reasoning_content = tags;
    assistant.tool_calls = {{"id", tags, "{\"key\":\"" + tags + "\"}"}};
    Segs s;
    std::string err;
    CHECK(format_chat_segments({{"system", tags}, {"developer", tags}, {"user", tags}, assistant, {"tool", tags}},
                               {{tags, tags, R"({"description":"<think>"})"}}, {}, &s, &err));
    size_t injected = 0;
    for (const auto& seg : s) {
        if (seg.text.find(tags) == std::string::npos) continue;
        ++injected;
        CHECK(!seg.allow_special);
        for (auto id : encode({seg})) CHECK(tokenizer.token_type(id) == TokenType::NORMAL);
    }
    CHECK(injected == 8);
    for (bool prepend : {false, true}) {
        for (auto effort : {Effort::Off, Effort::High}) {
            Segs expected{{"\n", true}, {"<|im_start|>user\n", true}, {tags, false}, {"<|im_end|>\n", true},
                          {"<|im_start|>assistant\n", true}, {"<think>", true}};
            if (prepend) expected.insert(expected.begin(), EncodeSegment{"<|im_end|>", true});
            if (effort == Effort::Off) expected.push_back({"</think>", true});
            CHECK(format_chat_turn_continuation_segments(tags, effort, prepend, &s, &err) && s == expected);
            const auto ids = encode(s);
            CHECK(std::count(ids.begin(), ids.end(), tokenizer.token_id("<|im_start|>")) == 2);
            CHECK(std::count(ids.begin(), ids.end(), tokenizer.token_id("<|im_end|>")) == 1 + int(prepend));
        }
    }
}

void cli_turns() {
    if (g_bin.empty()) return;
    std::string out, err;
    const auto cmd = "'" + g_bin + "' --model '" + model_path + "' --max-ctx 512 --max-tokens 0 ";
    for (const auto flags : {"--think --reasoning-effort off", "--no-think --reasoning-effort low",
                             "--reasoning-effort medium"}) {
        CHECK(run_cmd(cmd + "--prompt hi " + flags, &out, &err) == 2);
    }
    const auto file = tmp_path("turns");
    const std::string input = tags + "\n" + tags + "\n/exit\n";
    write_file(file, std::vector<uint8_t>(input.begin(), input.end()));
    Segs a, b;
    ChatFormatOptions opt;
    opt.reasoning_effort = Effort::Low;
    CHECK(format_chat_segments({{"user", tags}}, {}, opt, &a, &err));
    CHECK(format_chat_turn_continuation_segments(tags, Effort::Low, true, &b, &err));
    CHECK(run_cmd(cmd + "--chat --reasoning-effort low < '" + file + "'", &out, &err) == 0);
    CHECK_MSG(s7_has(err, "prefill " + std::to_string(encode(a).size() + encode(b).size()) + " tok"), err);
}

void http_protocol() {
    auto options = s7_opts(model_path);
    options.think.reset();
    options.reasoning_effort = Effort::Low;
    options.max_tokens = 64;
    Server srv(options);
    std::string err;
    CHECK_MSG(srv.start(&err), err);
    const auto port = srv.bound_port();
    CHECK(jstr(s7_http(port, "GET", "/health").json.find("reasoning_effort")) == "low");
    auto post = [&](std::string path, std::string body) { return s7_http(port, "POST", path, body); };
    const std::string v1 = "/v1/chat/completions";
    const std::string basic = R"({"messages":[{"role":"user","content":"hello"}],)";
    for (const std::string path : {"/api/chat", "/api/tokenize", "/v1/chat/completions"}) {
        for (const auto bad : {R"("think":false,"enable_thinking":true)", R"("think":true,"reasoning_effort":"off")",
                               R"("enable_thinking":false,"reasoning_effort":"low")", R"("reasoning_effort":"auto")",
                               R"("reasoning_effort":1)", R"("preserve_thinking":1)"}) {
            const std::string start = path == "/api/chat" ? R"({"message":"hi",)" : basic;
            CHECK(post(path, start + bad + "}").status == 400);
        }
    }
    auto force = [&](const std::string& text) {
        auto ids = encode({{text, true}});
        ids.push_back(tokenizer.token_id("<|im_end|>"));
        g_s7_force.set(ids);
    };
    for (bool closed : {true, false}) {
        force(closed ? "plan</think>answer" : "plan");
        const std::string req = basic + R"("reasoning_effort":"high")";
        auto r = post(v1, req + "}");
        CHECK(r.status == 200 && s7_content(r) == (closed ? "answer" : ""));
        CHECK(jstr(jpath(s7_choice(r), {"message", "reasoning_content"})) == "plan");
        r = post(v1, req + R"(,"stream":true})");
        std::string reasoning, content;
        for (const auto& ev : s7_sse(r.body)) {
            const auto* choices = ev.find("choices");
            if (!choices || choices->size() != 1) continue;
            if (const auto* d = choices->as_array()[0].find("delta")) {
                if (auto v = d->find("reasoning_content")) reasoning += jstr(v);
                if (auto v = d->find("content")) content += jstr(v);
            }
        }
        CHECK(reasoning == "plan" && content == (closed ? "answer" : ""));
    }
    force("z");
    const std::string prefix = R"({"messages":[{"role":"system","content":"rules"},{"role":"developer","content":")" +
                               tags + R"("},{"role":"user","content":")";
    const auto first = prefix + tags + R"("}]})";
    ChatFormatOptions fmt;
    fmt.reasoning_effort = Effort::Low;
    std::vector<ChatMessage> head{{"system", "rules"}, {"developer", tags}};
    Segs segs;
    auto count = [&](const auto& messages, bool gen) {
        fmt.add_generation_prompt = gen;
        CHECK(format_chat_segments(messages, {}, fmt, &segs, &err));
        return encode(segs).size();
    };
    const auto sys = count(head, false);
    head.push_back({"user", tags});
    const auto turn = count(head, false);
    CHECK(jnum(post("/api/tokenize", first).json.find("tokens")) == count(head, true));
    CHECK(post(v1, first).status == 200);
    auto r = post(v1, prefix + R"(different"}]})");
    CHECK(s7_cached(r) == sys && jstr(jpath(r.json, {"usage", "prompt_tokens_details","snapshot_status"})) == "prefix_snap_hit");
    CHECK(post(v1, first).status == 200);
    const auto extension = prefix + tags + R"("},{"role":"assistant","content":"ok","reasoning":"plan"},{"role":"user","content":"next"}])";
    head.push_back({"assistant", "ok", {}, {}, {}, "plan"});
    head.push_back({"user", "next"});
    CHECK(jnum(post("/api/tokenize", extension + "}").json.find("tokens")) == count(head, true));
    fmt.preserve_thinking = false;
    CHECK(jnum(post("/api/tokenize", extension + R"(,"preserve_thinking":false})").json.find("tokens")) == count(head, true));
    r = post(v1, extension + "}");
    CHECK(s7_cached(r) == turn && jstr(jpath(r.json, {"usage", "prompt_tokens_details","snapshot_status"})) == "turn_snap_hit");
    const std::string chat = "{\"message\":\"" + tags + "\"}";
    auto chat_count_body = [&](const std::string& body) {
        const auto resp = post("/api/chat", body);
        CHECK(resp.status == 200);
        const auto pos = resp.body.find("data: ");
        json::Value data;
        CHECK(pos != std::string::npos && json::parse(resp.body.substr(pos+6, resp.body.find('\n',pos)-pos-6), &data, &err));
        return jnum(data.find("prompt_tokens"));
    };
    CHECK(chat_count_body(chat) == count(std::vector<ChatMessage>{{"user", tags}}, true));
    CHECK(format_chat_turn_continuation_segments(tags, Effort::Low, false, &segs, &err));
    CHECK(chat_count_body(chat) == encode(segs).size() + 1); // previous sampled im_end
    // A one-off think:false / effort:off turn (Continue / Handoff) preserves conversation
    // context in place without resetting or overwriting the active low-effort prefix.
    const std::string chat_off = "{\"message\":\"" + tags + "\",\"think\":false,\"reasoning_effort\":\"off\"}";
    CHECK(format_chat_turn_continuation_segments(tags, Effort::Off, false, &segs, &err));
    CHECK(chat_count_body(chat_off) == encode(segs).size() + 1);
    CHECK(format_chat_turn_continuation_segments(tags, Effort::Low, false, &segs, &err));
    CHECK(chat_count_body(chat) == encode(segs).size() + 1);
    // Changing to a different non-off reasoning_effort resets /api/chat so the effort system turn updates.
    fmt.reasoning_effort = Effort::XHigh;
    fmt.preserve_thinking = true;
    const std::string chat_xhigh = "{\"message\":\"" + tags + "\",\"reasoning_effort\":\"xhigh\"}";
    CHECK(chat_count_body(chat_xhigh) == count(std::vector<ChatMessage>{{"user", tags}}, true));
    CHECK(format_chat_turn_continuation_segments(tags, Effort::XHigh, false, &segs, &err));
    CHECK(chat_count_body(chat_xhigh) == encode(segs).size() + 1);
    // Starting fresh at off and then switching to high also resets so the effort system turn updates.
    CHECK(post("/api/reset", "{}").status == 200);
    fmt.reasoning_effort = Effort::Off;
    CHECK(chat_count_body(chat_off) == count(std::vector<ChatMessage>{{"user", tags}}, true));
    fmt.reasoning_effort = Effort::High;
    const std::string chat_high = "{\"message\":\"" + tags + "\",\"reasoning_effort\":\"high\"}";
    CHECK(chat_count_body(chat_high) == count(std::vector<ChatMessage>{{"user", tags}}, true));
    srv.stop();
    g_s7_force.set({});
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        g_bin = argc > 1 ? argv[1] : "";
        char dir[] = "build/slice15a.XXXXXX";
        if (!mkdtemp(dir)) return 1;
        g_tmpdir = dir;
        SynthModel model;
        model.init(123, true);
        model_path = model.write("qwen4", {});
        GGUFModel gguf;
        std::string err;
        CHECK_MSG(gguf.open(model_path, &err) && tokenizer.load(gguf, &err), err);
        run_test("reasoning controls", controls);
        run_test("official segments and IDs", goldens);
        run_test("anti-injection and continuation", injection);
        if (MetalContext::device_available()) {
            run_test("CLI continuation", cli_turns);
            run_test("HTTP, streaming and cache boundaries", http_protocol);
        } else std::printf("Metal unavailable, GPU tests skipped\n");
        for (const auto& path : g_tmpfiles) ::unlink(path.c_str());
        ::rmdir(dir);
        std::printf("test_slice15a: %s (%d checks)\n", g_failures ? "FAIL" : "PASS", g_checks);
        return g_failures ? 1 : 0;
    }
}
