// Slice 7 suite (specs/SLICE-7-USABILITY-TOOLS-PREFILL.md §5):
//  1. host profiles (macbook / studio 32768, m1-32gb 4096, explicit wins);
//  2. Private Chat UI audit + the new controls (auto-reset banner, 80%
//     warning, Continue, Handoff + Apply to System & Reset), statically and
//     behaviorally (the page script runs under JavaScriptCore against a stub
//     DOM; no browser, no network);
//  3. format_chat_with_tools + parse_assistant_output;
//  4. engine host-RAM snapshots: bit-exact parity and fail-closed restores;
//  5. the live 127.0.0.1 server: /v1/models, OpenAI tools (non-streaming and
//     streaming), append-only and system-prefix reuse with cached_tokens,
//     snapshot release on /api/reset and /api/unload;
//  6. parallel EngramTable::gather_rows and the opt-in --engram-cache-mb.
//
// The synthetic 4-layer qwen4exp GGUF writer and its fixtures are reused
// verbatim from tests/test_slice3.mm (included below with its main()
// renamed, exactly like tests/test_slice5.mm). Self-contained: no network,
// no real weights.
// Usage: test_slice7 <path-to-qwen4-metal-binary>
#define main test_slice3_main
#include "test_slice3.mm"
#undef main

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <atomic>
#include <ctime>
#include <mutex>
#include <set>
#include <thread>

#include "engram.hpp"
#include "json.hpp"
#include "profiles.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include "ui_html.hpp"

namespace {

bool s7_has(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

std::string s7_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

size_t s7_count(const std::string& hay, const std::string& needle) {
    size_t n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + 1)) ++n;
    return n;
}

const json::Value* jpath(const json::Value& v, std::initializer_list<const char*> keys) {
    const json::Value* cur = &v;
    for (const char* k : keys) {
        if (!cur) return nullptr;
        cur = cur->find(k);
    }
    return cur;
}

std::string jstr(const json::Value* v) { return v && v->is_string() ? v->as_string() : std::string("<not a string>"); }

uint64_t jnum(const json::Value* v) {
    uint64_t u = 0;
    if (v && v->is_number() && v->as_u64(&u)) return u;
    return UINT64_MAX;
}

}  // namespace

// ===========================================================================
// 1. Host profiles
// ===========================================================================
static void test_s7_profiles() {
    constexpr uint64_t GiB = 1ull << 30;
    const HostProfile* mb = find_host_profile("macbook");
    const HostProfile* m1 = find_host_profile("m1-32gb");
    const HostProfile* st = find_host_profile("studio");
    CHECK(mb && m1 && st);
    if (!mb || !m1 || !st) return;
    // max_ctx raised on the 48 GB MacBook and the Studio; every other field unchanged.
    CHECK(mb->max_ctx == 32768 && st->max_ctx == 32768 && m1->max_ctx == 4096);
    CHECK(mb->max_gpu_bytes == 38 * GiB && mb->min_free_ram_bytes == 2 * GiB && mb->max_ubatch == 512 &&
          mb->idle_unload_sec == 0);
    CHECK(st->max_gpu_bytes == 38 * GiB && st->min_free_ram_bytes == 16 * GiB && st->max_ubatch == 512 &&
          st->idle_unload_sec == 120);
    CHECK(m1->max_gpu_bytes == 20937965568ull && m1->min_free_ram_bytes == 2 * GiB && m1->max_ubatch == 128 &&
          m1->idle_unload_sec == 300);
    Guardrails g;
    std::string err;
    for (const char* name : {"macbook", "studio"}) {
        CHECK(resolve_guardrails(name, {}, &g, &err) && g.max_ctx == 32768);
        GuardrailOverrides ov;
        ov.max_ctx = 8192;  // an explicit --max-ctx always wins
        CHECK(resolve_guardrails(name, ov, &g, &err) && g.max_ctx == 8192);
        ov.max_ctx = 65536;
        CHECK(resolve_guardrails(name, ov, &g, &err) && g.max_ctx == 65536);
    }
    CHECK(resolve_guardrails("m1-32gb", {}, &g, &err) && g.max_ctx == 4096);
    CHECK(resolve_guardrails("", {}, &g, &err) && g.max_ctx == 4096);  // no profile: historical default

    // The CLI reports the resolved value (before it loads anything), with
    // --max-ctx winning regardless of its position.
    CHECK_MSG(!g_bin.empty(), "test_slice7 needs the qwen4-metal binary path as argv[1]");
    if (g_bin.empty()) return;
    ensure_synth_files();
    std::string out, eo;
    const std::string base = "'" + g_bin + "' --model '" + g_unmerged_path + "' --prompt hi --raw --temp 0 --max-tokens 1";
    run_cmd(base + " --profile macbook", &out, &eo);
    CHECK_MSG(s7_has(eo, "profile: macbook") && s7_has(eo, "max_ctx 32768"), eo);
    run_cmd(base + " --max-ctx 777 --profile studio", &out, &eo);
    CHECK_MSG(s7_has(eo, "profile: studio") && s7_has(eo, "max_ctx 777"), eo);
    run_cmd(base + " --profile studio --max-ctx 778", &out, &eo);
    CHECK_MSG(s7_has(eo, "max_ctx 778"), eo);
    run_cmd(base + " --profile m1-32gb", &out, &eo);
    CHECK_MSG(s7_has(eo, "max_ctx 4096"), eo);
}

// ===========================================================================
// 2. Private Chat UI: audit + new UX controls
// ===========================================================================
static const char* kJscPath = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc";

// Stub DOM + fetch for running the page script outside a browser. Only what
// the page uses is modeled; every /api/chat request body is recorded.
static const char* kDomStub = R"JS(
var __out = [];
function __ok(cond, msg) { __out.push((cond ? 'ok ' : 'FAIL ') + msg); }
function Elem(tag, id) {
  this.tagName = tag; this.id = id || ''; this.children = []; this.parentNode = null; this._text = '';
  this._cls = new Set(); this.disabled = false; this.value = ''; this.checked = false; this.open = false;
  this.hidden = false; this.style = {}; this.listeners = {}; this.options = []; this.scrollTop = 0; this.scrollHeight = 0;
  var self = this;
  this.classList = {
    add: function (c) { self._cls.add(c); }, remove: function (c) { self._cls.delete(c); },
    contains: function (c) { return self._cls.has(c); }
  };
}
Object.defineProperty(Elem.prototype, 'className', {
  get: function () { return Array.from(this._cls).join(' '); },
  set: function (v) { this._cls = new Set(String(v).split(/\s+/).filter(function (x) { return x; })); }
});
Object.defineProperty(Elem.prototype, 'textContent', {
  get: function () { return this._text + this.children.map(function (c) { return c.textContent; }).join(''); },
  set: function (v) { this.children.forEach(function (c) { c.parentNode = null; }); this.children = []; this._text = String(v); }
});
Object.defineProperty(Elem.prototype, 'firstChild', { get: function () { return this.children[0] || null; } });
Elem.prototype.appendChild = function (c) {
  if (c.parentNode) c.parentNode.removeChild(c);
  c.parentNode = this; this.children.push(c);
  if (c.tagName === 'option') this.options.push(c);
  return c;
};
Elem.prototype.insertBefore = function (c, ref) {
  if (!ref) return this.appendChild(c);
  if (c.parentNode) c.parentNode.removeChild(c);
  var i = this.children.indexOf(ref);
  c.parentNode = this;
  if (i < 0) this.children.push(c); else this.children.splice(i, 0, c);
  return c;
};
Elem.prototype.removeChild = function (c) {
  var i = this.children.indexOf(c);
  if (i >= 0) this.children.splice(i, 1);
  c.parentNode = null; return c;
};
Elem.prototype.remove = function () { if (this.parentNode) this.parentNode.removeChild(this); };
Elem.prototype.addEventListener = function (type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); };
Elem.prototype.click = function () {
  if (this.disabled) return;
  (this.listeners.click || []).forEach(function (fn) { fn({ preventDefault: function () {} }); });
};
Elem.prototype.focus = function () {};
function __walk(e, f) { f(e); e.children.forEach(function (c) { __walk(c, f); }); }

var __els = {};
['log', 'input', 'send', 'stop', 'reset', 'unload', 'think', 'system', 'sys-wrap', 'max-tokens', 'hint', 'cont',
 'handoff', 'dot', 'pill', 'pill-model', 'pill-profile', 'pill-state', 't-prefill', 't-decode', 't-gpu', 't-rows',
 't-emb', 't-ctx', 't-idle'].forEach(function (id) { __els[id] = new Elem('div', id); });
var __empty = new Elem('div', 'empty');
__els.empty = __empty;
__els.log.appendChild(__empty);
__els.think.checked = true;
['512', '1024', '2048', '4096', '8192'].forEach(function (v) {
  var o = new Elem('option'); o.value = v; __els['max-tokens'].appendChild(o);
});
__els['max-tokens'].value = '4096';
var document = {
  getElementById: function (id) {
    if (id === 'empty') return __empty.parentNode ? __empty : null;
    return __els[id] || null;
  },
  createElement: function (tag) { return new Elem(tag); },
  addEventListener: function () {}
};
function TextDecoder() {}
TextDecoder.prototype.decode = function (v) { return v === undefined ? '' : String(v); };
var __pollFn = null;
function setTimeout(fn) { __pollFn = fn; return 1; }
function clearTimeout() {}
var __health = { ok: true, loaded: true, busy: false, model: 'synth.gguf', profile: 'custom', gpu_resident_bytes: 1048576,
  engram_rows_read: 0, engram_bytes_read: 0, n_past: 3300, max_ctx: 4096, max_tokens: 4096, idle_unload_sec: 0,
  idle_seconds: 0, last_prefill_tps: 0, last_decode_tps: 0 };
var __chatBodies = [], __chatQueue = [], __paths = [], __resetFail = false;
function __sse(events) {
  return events.map(function (e) { return 'event: ' + e[0] + '\ndata: ' + JSON.stringify(e[1]) + '\n\n'; }).join('');
}
function __resp(status, obj) {
  return { ok: status >= 200 && status < 300, status: status, json: function () { return Promise.resolve(obj); } };
}
function fetch(path, opts) {
  __paths.push(path);
  if (path === '/health') return Promise.resolve(__resp(200, JSON.parse(JSON.stringify(__health))));
  if (path === '/api/chat') {
    __chatBodies.push(JSON.parse(opts.body));
    var payload = __chatQueue.shift() || '';
    var sent = false;
    var r = __resp(200, null);
    r.body = { getReader: function () { return { read: function () {
      if (sent) return Promise.resolve({ done: true });
      sent = true; return Promise.resolve({ done: false, value: payload });
    } }; } };
    return Promise.resolve(r);
  }
  if (path === '/api/reset') return Promise.resolve(__resetFail ? __resp(500, { error: 'reset failed' }) : __resp(200, { ok: true }));
  return Promise.resolve(__resp(200, { ok: true }));
}
)JS";

// Drives the page through the new controls and reports ok / FAIL lines.
static const char* kUiDriver = R"JS(
async function __flush() { for (var i = 0; i < 200; ++i) await Promise.resolve(); }
function __turns() { return __els.log.children.filter(function (c) { return c.className === 'turn'; }); }
function __find(root, pred) { var hit = null; __walk(root, function (e) { if (!hit && pred(e)) hit = e; }); return hit; }
(async function () {
  var CTX_HINT = 'Context >= 80% full — use Handoff or Reset soon';
  var BANNER = 'Context limit reached: previous conversation history was cleared before this reply.';
  await __flush();
  // 80% warning on the first poll (3300 / 4096 = 80.6%).
  __ok(__els['t-ctx'].classList.contains('warn'), 'ctx amber at 80.6%');
  __ok(__els.hint.textContent === CTX_HINT, '80% hint shown: ' + __els.hint.textContent);
  __ok(__els.cont.disabled === true, 'Continue disabled before any turn');
  __ok(__els.handoff.disabled === false, 'Handoff enabled when n_past > 0');
  // Exact boundary: n_past * 5 >= max_ctx * 4.
  __health.n_past = 3276; __pollFn(); await __flush();
  __ok(!__els['t-ctx'].classList.contains('warn') && __els.hint.textContent === '', 'below 80% resets style + hint');
  __health.n_past = 3277; __pollFn(); await __flush();
  __ok(__els['t-ctx'].classList.contains('warn'), 'exactly 80% turns amber');
  // An error hint is never overwritten by the 80% hint.
  __resetFail = true; __els.reset.click(); await __flush();
  __ok(__els.hint.textContent === 'reset failed', 'error hint kept: ' + __els.hint.textContent);
  __resetFail = false;
  __health.n_past = 0; __pollFn(); await __flush();
  __ok(__els.handoff.disabled === true, 'Handoff disabled when n_past == 0');
  __health.n_past = 100; __pollFn(); await __flush();

  // auto_reset turn ending at the token limit; done does not repeat auto_reset.
  __chatQueue.push(__sse([
    ['status', { state: 'prefill', prompt_tokens: 5, n_past: 0, max_ctx: 4096, auto_reset: true, reloaded: false }],
    ['token', { text: 'plan</think>\n\nHello' }],
    ['done', { finish: 'length', prompt_tokens: 5, completion_tokens: 1, prefill_tps: 1, decode_tps: 1, n_past: 100,
               max_ctx: 4096, auto_reset: false }]]));
  __els.input.value = 'hi';
  __els.send.click(); await __flush();
  var t1 = __turns()[__turns().length - 1];
  var banner = __find(t1, function (e) { return e.className === 'cutoff' && e.textContent === BANNER; });
  __ok(banner !== null, 'auto_reset banner present after done');
  var meta = __find(t1, function (e) { return e.className === 'meta'; });
  __ok(meta && meta.textContent.indexOf(' • context reset') >= 0, 'meta carries context reset: ' + (meta && meta.textContent));
  var ans = __find(t1, function (e) { return e.className === 'answer'; });
  __ok(banner && meta && t1.children[0] && banner.parentNode === meta.parentNode &&
       banner.parentNode.children.indexOf(banner) < banner.parentNode.children.indexOf(meta), 'banner sits above meta');
  __ok(ans && ans.textContent === 'Hello', 'answer rendered via textContent');
  __ok(__els.cont.disabled === false, 'Continue enabled after finish length with room left');
  __ok(__chatBodies[0].message === 'hi' && __chatBodies[0].think === true && __chatBodies[0].max_tokens === 4096,
       'plain send body unchanged');

  // Continue: fixed prompt, thinking off, current max_tokens.
  __els['max-tokens'].value = '2048';
  __chatQueue.push(__sse([['done', { finish: 'stop', prompt_tokens: 9, completion_tokens: 2, prefill_tps: 1,
                                     decode_tps: 1, n_past: 120, max_ctx: 4096, auto_reset: false }]]));
  __els.cont.click(); await __flush();
  var b = __chatBodies[1];
  __ok(b && b.message === 'Continue directly from where you stopped without repeating.' && b.think === false &&
       b.max_tokens === 2048, 'Continue body: ' + JSON.stringify(b));
  __ok(__els.cont.disabled === true, 'Continue disabled after a stop finish');
  var t2 = __turns()[__turns().length - 1];
  __ok(__find(t2, function (e) { return e.className === 'cutoff'; }) === null, 'no stale banner on a normal turn');

  // Context full: Continue stays disabled when n_past == max_ctx.
  __chatQueue.push(__sse([['done', { finish: 'length', prompt_tokens: 1, completion_tokens: 1, prefill_tps: 1,
                                     decode_tps: 1, n_past: 4096, max_ctx: 4096, auto_reset: false }]]));
  __health.n_past = 4096;
  __els.input.value = 'more'; __els.send.click(); await __flush();
  __ok(__els.cont.disabled === true, 'Continue disabled when context is full');
  __health.n_past = 130; __pollFn(); await __flush();

  for (const [finish, reset, text] of [['length', false, 'partial'], ['cancelled', false, 'partial'],
                                        ['stop', true, 'reset'], ['stop', false, '<think>open']]) {
    __chatQueue.push(__sse([['token', { text: text }], ['done', { finish: finish, auto_reset: reset,
                              n_past: 10, max_ctx: 4096 }]]));
    __els.handoff.click(); await __flush();
    var t = __turns()[__turns().length - 1];
    __ok(!__find(t, function (e) { return e.className === 'apply'; }), 'unsafe handoff ' + finish + text);
  }
  __chatQueue.push(__sse([['token', { text: 'truncated' }]]));
  __els.handoff.click(); await __flush();
  __ok(__els.log.textContent.indexOf('stream ended unexpectedly before completion') >= 0, 'unexpected EOF');

  // Handoff: fixed prompt, thinking off, 1024 tokens, then Apply to System & Reset.
  __chatQueue.push(__sse([
    ['token', { text: '\n1) done: engine.cpp\n2) foo()\n3) next' }],
    ['done', { finish: 'stop', prompt_tokens: 40, completion_tokens: 9, prefill_tps: 1, decode_tps: 1, n_past: 180,
               max_ctx: 4096, auto_reset: false }]]));
  __els.handoff.click(); await __flush();
  var h = __chatBodies[__chatBodies.length - 1];
  __ok(h.message === 'Write a concise <=20-line Handoff Spec listing: 1) completed work and files, 2) exact ' +
       'symbol/function names, 3) next steps remaining. No extra prose.' && h.think === false && h.max_tokens === 1024,
       'Handoff body: ' + JSON.stringify(h));
  var t3 = __turns()[__turns().length - 1];
  var apply = __find(t3, function (e) { return e.tagName === 'button' && e.textContent === 'Apply to System & Reset'; });
  __ok(apply !== null && apply.parentNode && apply.parentNode.className === 'assistant', 'Apply button inside the assistant card');
  __resetFail = true;
  __els.system.value = 'keep me';
  if (apply) apply.click();
  await __flush();
  __ok(__els.system.value === 'keep me', 'reset failure preserves system');
  __resetFail = false;
  var resets = __paths.filter(function (p) { return p === '/api/reset'; }).length;
  if (apply) apply.click();
  await __flush();
  __ok(__els.system.value === '1) done: engine.cpp\n2) foo()\n3) next', 'system prompt = handoff spec: ' +
       JSON.stringify(__els.system.value));
  __ok(__els['sys-wrap'].open === true, 'system prompt panel opened');
  __ok(__paths.filter(function (p) { return p === '/api/reset'; }).length === resets + 1, '/api/reset called once');
  __ok(__turns().length === 0 && __els.log.textContent.indexOf('Conversation reset') >= 0, 'log cleared after reset');
  // The next message carries the handoff spec as the system prompt.
  __chatQueue.push(__sse([['done', { finish: 'stop', prompt_tokens: 3, completion_tokens: 0, prefill_tps: 1,
                                     decode_tps: 1, n_past: 50, max_ctx: 4096, auto_reset: false }]]));
  __els.input.value = 'go'; __els.send.click(); await __flush();
  __ok(__chatBodies[__chatBodies.length - 1].system === '1) done: engine.cpp\n2) foo()\n3) next', 'spec sent as system');
  // A non-handoff turn never gets an Apply button.
  __ok(__find(__turns()[0], function (e) { return e.tagName === 'button'; }) === null, 'no Apply on ordinary turns');
  print(__out.join('\n'));
  print('UI-DRIVER-DONE');
})();
)JS";

static void test_s7_ui() {
    const std::string html(private_chat_html());
    const std::string l = s7_lower(html);
    // Slice 4 audit invariants (re-checked here; test_slice4 runs the full list).
    for (const char* banned : {"://", "http:", "https:", "ws:", "wss:", "src=", "@import", "url(", "<iframe", "<img",
                               "sendbeacon", "websocket", "xmlhttprequest", "eventsource", "navigator.", "localstorage",
                               "sessionstorage", "indexeddb", "document.cookie"}) {
        CHECK_MSG(!s7_has(l, banned), std::string("UI contains banned token: ") + banned);
    }
    for (const char* sink : {"innerhtml", "outerhtml", "insertadjacenthtml", "document.write", "eval(", "new function",
                             "createcontextualfragment", "domparser", "srcdoc"}) {
        CHECK_MSG(!s7_has(l, sink), std::string("UI contains HTML sink: ") + sink);
    }
    CHECK(s7_count(l, "<script") == 1 && s7_count(l, "<style") == 1);
    CHECK(s7_has(html, "t.ans.textContent = parts.answer") && s7_has(html, "t.text += String(j.text"));
    // New controls and their exact wiring.
    for (const char* need : {
             "<button id=\"cont\" disabled", ">Continue<", "<button id=\"handoff\" disabled", ">Handoff<",
             "t.autoReset = Boolean(j.auto_reset);", "t.autoReset = Boolean(j.auto_reset) || t.autoReset;",
             "Context limit reached: previous conversation history was cleared before this reply.",
             "el('div', 'cutoff', RESET_BANNER)", "t.asst.insertBefore(t.resetNote, t.meta)", "' • context reset'",
             "h.max_ctx > 0 && h.n_past * 5 >= h.max_ctx * 4", "footer b#t-ctx.warn { color: var(--warn); }",
             "Context >= 80% full — use Handoff or Reset soon", "!busy && !hintErr",
             "!busy && lastFinish === 'length' && lastNPast < lastMaxCtx", "!busy && health && health.n_past > 0",
             "'Continue directly from where you stopped without repeating.'", "think: false",
             "maxTokens: 1024", "'Apply to System & Reset'", "sysBox.value = handoffAnswer", "sysWrap.open = true",
             "await resetConv()", "max_tokens: Number(maxTokSel.value)"}) {
        CHECK_MSG(s7_has(html, need), std::string("UI lacks: ") + need);
    }
    CHECK(s7_has(html, "'Write a concise <=20-line Handoff Spec listing: 1) completed work and files, ' +\n"
                       "    '2) exact symbol/function names, 3) next steps remaining. No extra prose.'"));

    // Behavior: run the page script under JavaScriptCore with a stub DOM.
    struct stat sb{};
    if (::stat(kJscPath, &sb) != 0) {
        std::printf("    (JavaScriptCore jsc not found; UI behavior run skipped, static checks only)\n");
        return;
    }
    const size_t s0 = html.find("<script>\n"), s1 = html.find("</script>");
    CHECK(s0 != std::string::npos && s1 != std::string::npos && s1 > s0);
    if (s0 == std::string::npos || s1 == std::string::npos) return;
    const std::string page_js = html.substr(s0 + 9, s1 - s0 - 9);
    const std::string path = tmp_path("ui_driver.js");
    const std::string js = std::string(kDomStub) + "\n" + page_js + "\n" + kUiDriver;
    CHECK(write_file(path, std::vector<uint8_t>(js.begin(), js.end())));
    std::string out, eo;
    const int rc = run_cmd(std::string("'") + kJscPath + "' '" + path + "'", &out, &eo);
    CHECK_MSG(rc == 0 && s7_has(out, "UI-DRIVER-DONE"), "jsc rc " + std::to_string(rc) + ": " + out + eo);
    size_t oks = 0;
    for (size_t p = 0; p < out.size();) {
        size_t e = out.find('\n', p);
        if (e == std::string::npos) e = out.size();
        const std::string line = out.substr(p, e - p);
        if (line.rfind("ok ", 0) == 0) ++oks;
        CHECK_MSG(line.rfind("FAIL", 0) != 0, line);
        p = e + 1;
    }
    CHECK_MSG(oks >= 25, "UI driver ran " + std::to_string(oks) + " checks: " + out);
    std::printf("    UI behavior under JavaScriptCore: %zu checks\n", oks);
}

// ===========================================================================
// 3. Tool-calling template + parser
// ===========================================================================
static const char* kSpecHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
static const char* kSpecTail =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
    "<args-json-object>}\n</tool_call>";

static std::vector<ToolDef> weather_tools() {
    ToolDef w;
    w.name = "get_weather";
    w.description = "Current weather";
    w.parameters_json = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}";
    ToolDef t;
    t.name = "get_time";
    t.parameters_json = "{}";
    return {w, t};
}

static void test_s7_tool_template() {
    std::string out, ref, err;
    // No tools and no tool messages: identical to format_chat for every shape.
    const std::vector<std::vector<ChatMessage>> plain = {
        {{"user", "hi"}},
        {{"system", "You are Cal."}, {"user", "hi"}},
        {{"user", "a"}, {"assistant", "<think>\nr\n</think>\n\nA"}, {"user", "b"}},
        {{"user", "a"}, {"assistant", "partial"}},
    };
    for (const auto& m : plain) {
        for (bool think : {true, false}) {
            for (bool gen : {true, false}) {
                CHECK(format_chat(m, think, &ref, &err, gen));
                CHECK(format_chat_with_tools(m, {}, think, &out, &err, gen));
                CHECK_MSG(out == ref, out + " vs " + ref);
            }
        }
    }
    const auto tools = weather_tools();
    const std::string tools_json =
        "\n{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Current weather\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}"
        "\n{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{}}}";
    const std::string spec = std::string(kSpecHead) + tools_json + kSpecTail;
    // System message merged ahead of the tool specification.
    ChatMessage asst{"assistant", ""};
    asst.tool_calls = {{"call_1", "get_weather", "{\"city\": \"Paris\"}"}, {"call_2", "get_time", ""}};
    ChatMessage r1{"tool", "sunny"};
    r1.tool_call_id = "call_1";
    ChatMessage r2{"tool", "12:00"};
    r2.tool_call_id = "call_2";
    r2.name = "get_time";
    std::vector<ChatMessage> conv = {{"system", "You are Cal."}, {"user", "Weather?"}, asst, r1, r2};
    CHECK(format_chat_with_tools(conv, tools, false, &out, &err));
    const std::string want =
        "<|im_start|>system\nYou are Cal.\n\n" + spec + "<|im_end|>\n" +
        "<|im_start|>user\nWeather?<|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\n12:00\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    CHECK_MSG(out == want, "\n--- got ---\n" + out + "\n--- want ---\n" + want);
    // No system message: the system block holds the specification alone;
    // assistant text precedes its calls; reasoning before the last user turn
    // is stripped; a later system message renders normally.
    ChatMessage a2{"assistant", "<think>\nplan\n</think>\n\nLet me check."};
    a2.tool_calls = {{"", "get_time", "{}"}};
    std::vector<ChatMessage> conv2 = {{"user", "Time?"}, a2, {"tool", "noon"}, {"system", "Be brief."}, {"user", "Thanks"}};
    CHECK(format_chat_with_tools(conv2, tools, true, &out, &err));
    const std::string want2 =
        "<|im_start|>system\n" + spec + "<|im_end|>\n" +
        "<|im_start|>user\nTime?<|im_end|>\n"
        "<|im_start|>assistant\nLet me check.\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nnoon\n</tool_response><|im_end|>\n"
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nThanks<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    CHECK_MSG(out == want2, "\n--- got ---\n" + out + "\n--- want ---\n" + want2);
    // Tool messages / calls without tools still render (tool_choice none).
    CHECK(format_chat_with_tools({{"user", "x"}, asst, r1}, {}, false, &out, &err, false));
    CHECK(out.rfind("<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<tool_call>", 0) == 0 &&
          s7_has(out, "<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n"));
    // Tools only (no messages, no generation prompt): the system block alone.
    CHECK(format_chat_with_tools({}, tools, false, &out, &err, false));
    CHECK(out == "<|im_start|>system\n" + spec + "<|im_end|>\n");
    // Fail closed.
    err.clear();
    CHECK(!format_chat_with_tools({{"function", "x"}}, tools, false, &out, &err) && s7_has(err, "unsupported role"));
    CHECK(!format_chat_with_tools({{"developer", "x"}}, {}, false, &out, &err));
    CHECK(!format_chat({{"tool", "x"}}, false, &out, &err));  // format_chat itself is unchanged
    ToolDef bad;
    bad.name = "";
    CHECK(!format_chat_with_tools({{"user", "x"}}, {bad}, false, &out, &err));
    bad.name = "f";
    bad.parameters_json = "[1]";
    CHECK(!format_chat_with_tools({{"user", "x"}}, {bad}, false, &out, &err));
    bad.parameters_json = "{oops";
    CHECK(!format_chat_with_tools({{"user", "x"}}, {bad}, false, &out, &err));
    ChatMessage u{"user", "x"};
    u.tool_calls = {{"", "f", "{}"}};
    CHECK(!format_chat_with_tools({u}, {}, false, &out, &err));
    ChatMessage badargs{"assistant", ""};
    badargs.tool_calls = {{"", "f", "{not json"}};
    CHECK(!format_chat_with_tools({{"user", "x"}, badargs}, {}, false, &out, &err));
    ChatMessage noname{"assistant", ""};
    noname.tool_calls = {{"", "", "{}"}};
    CHECK(!format_chat_with_tools({{"user", "x"}, noname}, {}, false, &out, &err));
}

static void test_s7_tool_parser() {
    // Plain text.
    ParsedAssistantOutput p = parse_assistant_output("\n\nHello world\n\n", false);
    CHECK(p.reasoning.empty() && !p.reasoning_open && p.tool_calls.empty() && p.content == "Hello world");
    CHECK(parse_assistant_output("  indented\nline 2  \n", false).content == "  indented\nline 2");
    // <think> + text, started inside (thinking prompt) and opened by the model.
    p = parse_assistant_output("I should greet.\n</think>\n\nHi there!", true);
    CHECK(p.reasoning == "I should greet." && p.content == "Hi there!" && p.body == "Hi there!" && p.tool_calls.empty());
    p = parse_assistant_output("\n<think>\nplan\n</think>\n\nanswer", false);
    CHECK(p.reasoning == "plan" && p.content == "answer");
    p = parse_assistant_output("still thinking <tool_call>{\"name\":\"f\"}</tool_call>", true);
    CHECK(p.reasoning_open && p.content.empty() && p.body.empty() && p.tool_calls.empty());
    // A call inside the reasoning is not a call.
    p = parse_assistant_output("<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call></think>\n\nok", true);
    CHECK(p.tool_calls.empty() && p.content == "ok");
    // Single JSON call (object arguments re-serialized compactly).
    p = parse_assistant_output(
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>", false);
    CHECK(p.tool_calls.size() == 1 && p.content.empty());
    if (p.tool_calls.size() == 1) {
        CHECK(p.tool_calls[0].name == "get_weather" && p.tool_calls[0].id.empty());
        CHECK_MSG(p.tool_calls[0].arguments == "{\"city\":\"Paris\",\"days\":3}", p.tool_calls[0].arguments);
    }
    // String arguments holding JSON are kept verbatim; absent / null become {}.
    p = parse_assistant_output("<tool_call>{\"name\":\"f\",\"arguments\":\"{\\\"a\\\": 1}\"}</tool_call>"
                               "<tool_call>{\"name\":\"g\"}</tool_call><tool_call>{\"name\":\"h\",\"arguments\":null}</tool_call>",
                               false);
    CHECK(p.tool_calls.size() == 3);
    if (p.tool_calls.size() == 3) {
        CHECK(p.tool_calls[0].arguments == "{\"a\": 1}" && p.tool_calls[1].arguments == "{}" &&
              p.tool_calls[2].arguments == "{}" && p.tool_calls[1].name == "g" && p.tool_calls[2].name == "h");
    }
    // Multiple calls with text around them; thinking prompt.
    p = parse_assistant_output("ok</think>\n\nLet me check.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n"
                               "<tool_call>\n{\"name\": \"b\", \"arguments\": {\"x\": [1, 2]}}\n</tool_call>\nDone.\n",
                               true);
    CHECK(p.reasoning == "ok" && p.tool_calls.size() == 2);
    if (p.tool_calls.size() == 2) CHECK(p.tool_calls[0].name == "a" && p.tool_calls[1].arguments == "{\"x\":[1,2]}");
    CHECK_MSG(p.content == "Let me check.\n\n\nDone.", p.content);
    // Qwen XML fallback.
    p = parse_assistant_output(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
        "<parameter=opts>\n{\"metric\": true}\n</parameter>\n<parameter=note>\nline1\nline2\n</parameter>\n</function>\n"
        "</tool_call>",
        false);
    CHECK(p.tool_calls.size() == 1 && p.content.empty());
    if (p.tool_calls.size() == 1) {
        CHECK(p.tool_calls[0].name == "get_weather");
        CHECK_MSG(p.tool_calls[0].arguments ==
                      "{\"city\":\"New York\",\"days\":3,\"opts\":{\"metric\":true},\"note\":\"line1\\nline2\"}",
                  p.tool_calls[0].arguments);
    }
    p = parse_assistant_output("<tool_call><function=noargs></function></tool_call>", false);
    CHECK(p.tool_calls.size() == 1 && p.tool_calls[0].arguments == "{}");
    // Hybrid JSON followed by stray Qwen XML closing tags (observed on real Qwen4 weights).
    p = parse_assistant_output(
        "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"Makefile\"}}\n</parameter>\n</function>\n</tool_call>",
        false);
    CHECK(p.tool_calls.size() == 1 && p.content.empty());
    if (p.tool_calls.size() == 1) {
        CHECK(p.tool_calls[0].name == "read_file" && p.tool_calls[0].arguments == "{\"path\":\"Makefile\"}");
    }
    // Malformed blocks stay verbatim in content (never dropped, never a crash).
    const std::vector<std::string> malformed = {
        "<tool_call>\n{\"name\": \"f\", \"arguments\": {bad}}\n</tool_call>",
        "<tool_call>{\"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"\"}</tool_call>",
        "<tool_call>{\"name\": \"f\", \"arguments\": [1]}</tool_call>",
        "<tool_call>{\"name\": \"f\", \"arguments\": \"not json\"}</tool_call>",
        "<tool_call>just words</tool_call>",
        "<tool_call><function=f><parameter=a>1</function></tool_call>",
        "<tool_call><function=f><parameter=a>1</parameter><parameter=a>2</parameter></function></tool_call>",
        "<tool_call><function=f>junk</function></tool_call>",
        "<tool_call><function=></function></tool_call>",
        "<tool_call>{\"name\": \"f\"}",
    };
    for (const std::string& m : malformed) {
        p = parse_assistant_output("before\n" + m + "\nafter", false);
        CHECK_MSG(p.tool_calls.empty() && p.content == "before\n" + m + "\nafter", m + " -> " + p.content);
    }
    // Valid and malformed mixed: only the valid one is extracted.
    p = parse_assistant_output("<tool_call>oops</tool_call>\n<tool_call>{\"name\":\"ok\",\"arguments\":{}}</tool_call>", false);
    CHECK(p.tool_calls.size() == 1 && p.tool_calls[0].name == "ok" && p.content == "<tool_call>oops</tool_call>");
    // A stray opener before a real block stays as text.
    p = parse_assistant_output("x <tool_call> y <tool_call>{\"name\":\"ok\"}</tool_call>", false);
    CHECK(p.tool_calls.size() == 1 && p.content == "x <tool_call> y");
    // Helpers.
    std::vector<ToolCall> calls;
    CHECK(extract_tool_calls("a<tool_call>{\"name\":\"z\"}</tool_call>b", &calls) == "ab" && calls.size() == 1);
    CHECK(trim_blank_lines(" \n \n  x \n\n") == "  x" && trim_blank_lines(" \n\t ").empty());
}

// ===========================================================================
// 4. Engine snapshots
// ===========================================================================
static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static void test_s7_snapshot() {
    ensure_synth_files();
    using namespace synth;
    const std::vector<int32_t> A = synth_prompt(12, 7001), B = synth_prompt(9, 7002), C = synth_prompt(7, 7003);
    const std::vector<int32_t> AB = cat(A, B);
    std::string err;
    // max_ubatch = |A|: forward(A + B) runs as the micro-batches A, B, so the
    // straight run and the restore run dispatch identical GPU work.
    Qwen4Engine ref;
    CHECK_MSG(load_engine(ref, g_unmerged_path, &err, 12, 64), err);
    std::vector<float> l_ref;
    CHECK_MSG(ref.forward(AB, &l_ref, &err), err);
    CHECK(ref.n_past() == 21);
    EngineSnapshot s_ref;
    CHECK_MSG(ref.save_snapshot(&s_ref, &err), err);

    Qwen4Engine eng;
    CHECK_MSG(load_engine(eng, g_unmerged_path, &err, 12, 64), err);
    const uint64_t gpu0 = eng.allocated_bytes();
    std::vector<float> l;
    CHECK_MSG(eng.forward(A, &l, &err), err);
    EngineSnapshot snap;
    CHECK_MSG(eng.save_snapshot(&snap, &err), err);
    CHECK(!snap.empty() && snap.n_past == 12 && snap.fingerprint == eng.state_fingerprint() && snap.fingerprint != 0);
    // Exactly rows [0, n_past) of the QSA caches (not max_ctx), whole GDN / PLE states.
    const uint64_t C_gdn = 2 * kNk * kDk + kNv * kDv;
    const uint64_t gdn = (kConvK - 1) * C_gdn + uint64_t(kNv) * kDv * kDk;
    const uint64_t ple = uint64_t(4 - 1) * 3 * kHD;
    auto qsa = [&](uint64_t np) { return 2 * np * kKv * kHdim + (np % kRatio) * kIdxD + (np / kRatio) * kIdxD; };
    CHECK_MSG(snap.data.size() == 3 * gdn + ple + qsa(12), std::to_string(snap.data.size()));
    CHECK(s_ref.data.size() == 3 * gdn + ple + qsa(21));
    CHECK(snap.history.size() == 2 && snap.history[0] == A[10] && snap.history[1] == A[11]);
    CHECK(snap.host_bytes() >= snap.data.size() * sizeof(float));
    CHECK(eng.snapshot_bytes() == snap.data.size() * sizeof(float) + snap.history.size() * sizeof(int32_t));
    CHECK_MSG(eng.allocated_bytes() == gpu0, "snapshot must not allocate GPU memory");
    CHECK_MSG(eng.reset_state(&err), err);
    CHECK(eng.n_past() == 0);
    CHECK_MSG(eng.restore_snapshot(snap, &err), err);
    CHECK(eng.n_past() == 12 && eng.allocated_bytes() == gpu0);
    CHECK_MSG(eng.forward(B, &l, &err), err);
    CHECK_MSG(same_bits(l, l_ref), "forward(A+B) vs forward(A) -> save -> reset -> restore -> forward(B) not bit-exact");
    CHECK(eng.n_past() == ref.n_past());
    EngineSnapshot s_eng;
    CHECK_MSG(eng.save_snapshot(&s_eng, &err), err);
    CHECK(s_eng.n_past == s_ref.n_past && s_eng.history == s_ref.history && same_bits(s_eng.data, s_ref.data) &&
          s_eng.fingerprint == s_ref.fingerprint);

    // Restoring over a longer, dirty sequence (stale QSA rows past n_past)
    // is still bit-exact, and works in an engine with a larger max_ctx (the
    // snapshot never held the unused tail).
    Qwen4Engine big;
    CHECK_MSG(load_engine(big, g_unmerged_path, &err, 12, 256), err);
    CHECK_MSG(big.forward(cat(AB, C), &l, &err), err);
    CHECK_MSG(big.restore_snapshot(snap, &err), err);
    CHECK_MSG(big.forward(B, &l, &err), err);
    CHECK_MSG(same_bits(l, l_ref), "restore over a dirty longer state not bit-exact");
    EngineSnapshot s_big;
    CHECK_MSG(big.save_snapshot(&s_big, &err), err);
    CHECK(same_bits(s_big.data, s_ref.data) && s_big.history == s_ref.history);

    // Default micro-batching (one chunk for A + B): restore == plain
    // continuation bit for bit, and both match the single chunk to the
    // Slice 3 chunking tolerance.
    Qwen4Engine one, two;
    CHECK_MSG(load_engine(one, g_unmerged_path, &err, 256, 64), err);
    CHECK_MSG(load_engine(two, g_unmerged_path, &err, 256, 64), err);
    std::vector<float> l_one, l_cont, l_rest;
    CHECK_MSG(one.forward(AB, &l_one, &err), err);
    CHECK_MSG(two.forward(A, &l, &err) && two.forward(B, &l_cont, &err), err);
    CHECK_MSG(two.reset_state(&err) && two.restore_snapshot(snap, &err) && two.forward(B, &l_rest, &err), err);
    CHECK_MSG(same_bits(l_rest, l_cont), "restore vs plain continuation not bit-exact");
    CHECK_MSG(max_abs_err(l_rest, l_one) <= 1e-4, "restore vs single-chunk " + errs(max_abs_err(l_rest, l_one)));
    std::printf("    snapshot: %zu floats (%.1f KiB) at n_past 12; single-chunk diff %.3g\n", snap.data.size(),
                static_cast<double>(snap.data.size() * 4) / 1024.0, max_abs_err(l_rest, l_one));

    // Fail closed.
    Qwen4Engine none;
    EngineSnapshot tmp;
    err.clear();
    CHECK(!none.save_snapshot(&tmp, &err) && s7_has(err, "not loaded"));
    CHECK(!none.restore_snapshot(snap, &err) && none.state_fingerprint() == 0);
    Qwen4Engine other;  // different model / layout (merged tensors)
    CHECK_MSG(load_engine(other, g_merged_path, &err, 12, 64), err);
    CHECK(other.state_fingerprint() != eng.state_fingerprint());
    CHECK_MSG(other.forward(C, &l, &err), err);
    err.clear();
    CHECK(!other.restore_snapshot(snap, &err) && s7_has(err, "different model"));
    CHECK(other.n_past() == 7);  // untouched
    Qwen4Engine small;  // same model, max_ctx 16 < n_past 21
    CHECK_MSG(load_engine(small, g_unmerged_path, &err, 12, 16), err);
    CHECK(small.state_fingerprint() == eng.state_fingerprint());  // max_ctx is not part of the layout identity
    err.clear();
    CHECK(!small.restore_snapshot(s_ref, &err) && s7_has(err, "exceeds max_ctx"));
    CHECK_MSG(small.restore_snapshot(snap, &err), err);  // n_past 12 fits
    EngineSnapshot bad = snap;
    bad.data.pop_back();
    CHECK(!eng.restore_snapshot(bad, &err));
    bad = snap;
    bad.history.pop_back();
    CHECK(!eng.restore_snapshot(bad, &err));
    bad = snap;
    bad.history[0] = -1;
    CHECK(!eng.restore_snapshot(bad, &err));
    bad = snap;
    bad.fingerprint ^= 1;
    CHECK(!eng.restore_snapshot(bad, &err));
    CHECK(!eng.restore_snapshot(EngineSnapshot(), &err));
    CHECK(eng.n_past() == 21);  // every refused restore left the state alone
    bad.clear();
    CHECK(bad.empty() && bad.host_bytes() == 0 && bad.data.capacity() == 0);
    eng.unload();
    err.clear();
    CHECK(!eng.restore_snapshot(snap, &err) && s7_has(err, "not loaded") && eng.allocated_bytes() == 0);
    CHECK(!eng.save_snapshot(&tmp, &err));
}

// ===========================================================================
// 5. Live server: /v1/models, tools, prefix reuse
// ===========================================================================
struct S7Resp {
    int status = 0;
    std::string head, body;
    json::Value json;
};

static S7Resp s7_http(uint16_t port, const std::string& method, const std::string& path,
                      const std::string& body = "", const std::string& headers = "") {
    S7Resp r;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return r;
    timeval tv{};
    tv.tv_sec = 30;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::string raw;
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
        if (!body.empty()) {
            req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += headers + "\r\n" + body;
        size_t off = 0;
        while (off < req.size()) {
            const ssize_t n = ::send(fd, req.data() + off, req.size() - off, 0);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
        char buf[8192];
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
        }
    }
    ::close(fd);
    const size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos || raw.compare(0, 9, "HTTP/1.1 ") != 0) return r;
    r.status = std::atoi(raw.c_str() + 9);
    r.head = raw.substr(0, he);
    r.body = raw.substr(he + 4);
    json::parse(r.body, &r.json, nullptr);
    return r;
}

// data: payloads of an OpenAI SSE stream ([DONE] excluded).
static std::vector<json::Value> s7_sse(const std::string& body) {
    std::vector<json::Value> out;
    for (size_t p = 0; p < body.size();) {
        size_t e = body.find("\n\n", p);
        if (e == std::string::npos) e = body.size();
        const std::string block = body.substr(p, e - p);
        p = e + 2;
        if (block.rfind("data: ", 0) != 0 || block == "data: [DONE]") continue;
        json::Value v;
        if (json::parse(block.substr(6), &v, nullptr)) out.push_back(v);
    }
    return out;
}

struct S7Log {
    std::mutex mu;
    std::string text;
    void add(const std::string& l) {
        std::lock_guard<std::mutex> lk(mu);
        text += l + "\n";
    }
    std::string get() {
        std::lock_guard<std::mutex> lk(mu);
        return text;
    }
};

// Teacher-forced assistant output (ServerOptions::force_token).
struct S7Force {
    std::mutex mu;
    std::vector<int32_t> ids;
    void set(std::vector<int32_t> v) {
        std::lock_guard<std::mutex> lk(mu);
        ids = std::move(v);
    }
    int32_t at(uint32_t step) {
        std::lock_guard<std::mutex> lk(mu);
        return step < ids.size() ? ids[step] : -1;
    }
};

static S7Log g_s7_log;
static S7Force g_s7_force;

static ServerOptions s7_opts(const std::string& model, uint32_t max_ctx = 2048) {
    ServerOptions o;
    o.model_path = model;
    o.port = 0;
    o.engine.max_ctx = max_ctx;
    o.think = false;
    o.max_tokens = 8;
    o.sampling.temperature = 0.0f;
    o.log = [](const std::string& l) { g_s7_log.add(l); };
    o.force_token = [](uint32_t step) { return g_s7_force.at(step); };
    return o;
}

static std::string s7_tools_json() {
    return "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Current weather\","
           "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}},"
           "{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{}}}]";
}

static std::string s7_content(const S7Resp& r) {
    return jstr(jpath(r.json.find("choices") && r.json.find("choices")->size() == 1 ? r.json.find("choices")->as_array()[0]
                                                                                    : json::Value(),
                      {"message", "content"}));
}

static uint64_t s7_cached(const S7Resp& r) { return jnum(jpath(r.json, {"usage", "prompt_tokens_details", "cached_tokens"})); }

static const json::Value& s7_choice(const S7Resp& r) {
    static const json::Value empty;
    const json::Value* ch = r.json.find("choices");
    return ch && ch->size() == 1 ? ch->as_array()[0] : empty;
}

static void test_s7_server() {
    ensure_synth_files();
    std::string err;
    GGUFModel gm;
    CHECK_MSG(gm.open(g_unmerged_path, &err), err);
    Tokenizer tok;
    CHECK_MSG(tok.load(gm, &err), err);
    const int32_t im_end = tok.token_id("<|im_end|>");
    auto forced = [&](const std::string& text) {
        std::vector<int32_t> ids;
        tok.encode(text, &ids, &err, true);
        ids.push_back(im_end);
        return ids;
    };
    auto n_tokens = [&](const std::string& text) {
        std::vector<int32_t> ids;
        tok.encode(text, &ids, &err, true);
        return static_cast<uint64_t>(ids.size());
    };

    Server srv(s7_opts(g_unmerged_path));
    CHECK_MSG(srv.start(&err), err);
    const uint16_t port = srv.bound_port();

    // ---- /v1/models ---------------------------------------------------------
    const uint64_t now = static_cast<uint64_t>(std::time(nullptr));
    S7Resp r = s7_http(port, "GET", "/v1/models");
    CHECK_MSG(r.status == 200 && s7_has(r.head, "Content-Type: application/json"), r.head);
    CHECK(jstr(r.json.find("object")) == "list");
    const json::Value* data = r.json.find("data");
    CHECK(data && data->is_array() && data->size() == 1);
    if (data && data->size() == 1) {
        const json::Value& m = data->as_array()[0];
        CHECK(jstr(m.find("id")) == "synth_separate.gguf" && jstr(m.find("object")) == "model" &&
              jstr(m.find("owned_by")) == "local");
        const uint64_t created = jnum(m.find("created"));
        CHECK_MSG(created + 120 >= now && created <= now + 1, std::to_string(created));
    }
    // Only GET is a route: other methods stay unknown (404, as Slice 4 pins).
    CHECK(s7_http(port, "POST", "/v1/models", "{}").status == 404);
    CHECK(s7_http(port, "DELETE", "/v1/models").status == 404);
    // /health exposes the (default: zero) Engram cache counters.
    r = s7_http(port, "GET", "/health");
    CHECK(jnum(r.json.find("engram_cache_bytes")) == 0 && jnum(r.json.find("engram_cache_hits")) == 0 &&
          jnum(r.json.find("engram_cache_misses")) == 0);

    // ---- tools: non-streaming ------------------------------------------------
    const std::string call_text =
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    auto tool_req = [&](const std::string& extra) {
        return "{\"messages\":[{\"role\":\"user\",\"content\":\"weather in paris?\"}],\"tools\":" + s7_tools_json() +
               ",\"think\":false,\"temperature\":0,\"max_tokens\":400" + extra + "}";
    };
    g_s7_force.set(forced(call_text));
    r = s7_http(port, "POST", "/v1/chat/completions", tool_req(",\"tool_choice\":\"auto\""));
    CHECK_MSG(r.status == 200, r.body);
    {
        const json::Value& c0 = s7_choice(r);
        CHECK_MSG(jstr(c0.find("finish_reason")) == "tool_calls", r.body);
        const json::Value* msg = c0.find("message");
        CHECK(msg && jstr(msg->find("role")) == "assistant" && msg->find("content") && msg->find("content")->is_null());
        const json::Value* calls = msg ? msg->find("tool_calls") : nullptr;
        CHECK(calls && calls->is_array() && calls->size() == 1);
        if (calls && calls->size() == 1) {
            const json::Value& tc = calls->as_array()[0];
            const std::string id = jstr(tc.find("id"));
            CHECK_MSG(id.rfind("call_q4m_", 0) == 0 && id.size() > 11 && id.compare(id.size() - 2, 2, "_0") == 0, id);
            CHECK(jstr(tc.find("type")) == "function" && jstr(jpath(tc, {"function", "name"})) == "get_weather");
            CHECK_MSG(jstr(jpath(tc, {"function", "arguments"})) == "{\"city\":\"Paris\"}", r.body);
        }
        CHECK(jnum(jpath(r.json, {"usage", "completion_tokens"})) == forced(call_text).size() - 1);
        CHECK(s7_cached(r) != UINT64_MAX);
    }
    // Text before the call, two calls, XML fallback, forced function choice.
    g_s7_force.set(forced("Checking.\n" + call_text +
                          "\n<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>"));
    r = s7_http(port, "POST", "/v1/chat/completions",
                tool_req(",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}"));
    std::string nonstream_args0, nonstream_args1;
    {
        const json::Value& c0 = s7_choice(r);
        CHECK_MSG(r.status == 200 && jstr(c0.find("finish_reason")) == "tool_calls", r.body);
        CHECK_MSG(jstr(jpath(c0, {"message", "content"})) == "Checking.", r.body);
        const json::Value* calls = jpath(c0, {"message", "tool_calls"});
        CHECK(calls && calls->size() == 2);
        if (calls && calls->size() == 2) {
            const std::string id0 = jstr(calls->as_array()[0].find("id")), id1 = jstr(calls->as_array()[1].find("id"));
            CHECK(id0 != id1 && id1.compare(id1.size() - 2, 2, "_1") == 0);
            nonstream_args0 = jstr(jpath(calls->as_array()[0], {"function", "arguments"}));
            nonstream_args1 = jstr(jpath(calls->as_array()[1], {"function", "arguments"}));
            CHECK(jstr(jpath(calls->as_array()[1], {"function", "name"})) == "get_time" &&
                  nonstream_args1 == "{\"tz\":\"UTC\"}");
        }
    }
    // tool_choice "none": no tools in the template, the reply is plain text.
    g_s7_force.set(forced(call_text));
    r = s7_http(port, "POST", "/v1/chat/completions", tool_req(",\"tool_choice\":\"none\""));
    CHECK(r.status == 200 && jstr(s7_choice(r).find("finish_reason")) == "stop" &&
          s7_content(r) == call_text && !jpath(s7_choice(r), {"message", "tool_calls"}));
    // Tools active but no call: finish stop, content without tool markup.
    g_s7_force.set(forced("Just text."));
    r = s7_http(port, "POST", "/v1/chat/completions", tool_req(""));
    CHECK(r.status == 200 && jstr(s7_choice(r).find("finish_reason")) == "stop" && s7_content(r) == "Just text.");
    // Thinking on: reasoning goes to reasoning_content.
    g_s7_force.set(forced("weighing it</think>\n\n" + call_text));
    r = s7_http(port, "POST", "/v1/chat/completions",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"weather?\"}],\"tools\":" + s7_tools_json() +
                    ",\"think\":true,\"temperature\":0,\"max_tokens\":120}");
    CHECK_MSG(r.status == 200 && jstr(s7_choice(r).find("finish_reason")) == "tool_calls" &&
                  jstr(jpath(s7_choice(r), {"message", "reasoning_content"})) == "weighing it",
              r.body);
    // Malformed call text stays in content.
    g_s7_force.set(forced("<tool_call>{\"name\": broken}</tool_call>"));
    r = s7_http(port, "POST", "/v1/chat/completions", tool_req(""));
    CHECK(r.status == 200 && jstr(s7_choice(r).find("finish_reason")) == "stop" &&
          s7_content(r) == "<tool_call>{\"name\": broken}</tool_call>");

    // ---- tools: streaming ------------------------------------------------------
    g_s7_force.set(forced("Checking.\n" + call_text +
                          "\n<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>"));
    r = s7_http(port, "POST", "/v1/chat/completions",
                tool_req(",\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
    CHECK_MSG(r.status == 200 && s7_has(r.head, "text/event-stream"), r.head);
    CHECK(r.body.size() >= 14 && r.body.compare(r.body.size() - 14, 14, "data: [DONE]\n\n") == 0);
    {
        const auto evs = s7_sse(r.body);
        std::string streamed;
        std::vector<json::Value> calls;
        std::string finish;
        bool role_first = false, usage_seen = false, markup_leaked = false;
        for (size_t k = 0; k < evs.size(); ++k) {
            const json::Value* ch = evs[k].find("choices");
            if (ch && ch->size() == 0) {  // include_usage chunk
                usage_seen = jnum(jpath(evs[k], {"usage", "prompt_tokens_details", "cached_tokens"})) != UINT64_MAX;
                continue;
            }
            if (!ch || ch->size() != 1) continue;
            const json::Value& c0 = ch->as_array()[0];
            const json::Value* d = c0.find("delta");
            if (k == 0) role_first = d && jstr(d->find("role")) == "assistant";
            if (d && d->find("content") && d->find("content")->is_string()) {
                streamed += d->find("content")->as_string();
                markup_leaked = markup_leaked || s7_has(d->find("content")->as_string(), "<tool");
            }
            if (d && d->find("tool_calls")) {
                for (const json::Value& tc : d->find("tool_calls")->as_array()) calls.push_back(tc);
            }
            if (c0.find("finish_reason") && c0.find("finish_reason")->is_string()) finish = c0.find("finish_reason")->as_string();
        }
        CHECK(role_first && usage_seen && !markup_leaked);
        CHECK_MSG(trim_blank_lines(streamed) == "Checking.", streamed);
        CHECK_MSG(finish == "tool_calls", finish);
        CHECK(calls.size() == 2);
        if (calls.size() == 2) {
            CHECK(jnum(calls[0].find("index")) == 0 && jnum(calls[1].find("index")) == 1);
            CHECK(jstr(calls[0].find("type")) == "function" && jstr(calls[0].find("id")).rfind("call_q4m_", 0) == 0);
            CHECK(jstr(jpath(calls[0], {"function", "name"})) == "get_weather" &&
                  jstr(jpath(calls[0], {"function", "arguments"})) == nonstream_args0);
            CHECK(jstr(jpath(calls[1], {"function", "arguments"})) == nonstream_args1);
        }
    }
    // Streaming with thinking: reasoning_content deltas, then content, no tool call.
    g_s7_force.set(forced("mull</think>\n\nPlain answer"));
    r = s7_http(port, "POST", "/v1/chat/completions",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"tools\":" + s7_tools_json() +
                    ",\"think\":true,\"stream\":true,\"temperature\":0,\"max_tokens\":60}");
    {
        std::string reasoning, content, finish;
        for (const json::Value& ev : s7_sse(r.body)) {
            const json::Value* ch = ev.find("choices");
            if (!ch || ch->size() != 1) continue;
            const json::Value& c0 = ch->as_array()[0];
            if (const json::Value* d = c0.find("delta")) {
                if (d->find("reasoning_content")) reasoning += jstr(d->find("reasoning_content"));
                if (d->find("content")) content += jstr(d->find("content"));
            }
            if (c0.find("finish_reason") && c0.find("finish_reason")->is_string()) finish = c0.find("finish_reason")->as_string();
        }
        CHECK_MSG(reasoning == "mull" && content == "Plain answer" && finish == "stop", reasoning + "|" + content + "|" + finish);
    }
    // Without tools, streaming is the raw token stream (Slice 4 behavior).
    g_s7_force.set(forced(call_text));
    r = s7_http(port, "POST", "/v1/chat/completions",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"stream\":true,\"temperature\":0,\"max_tokens\":120}");
    {
        std::string content;
        for (const json::Value& ev : s7_sse(r.body)) {
            const json::Value* ch = ev.find("choices");
            if (ch && ch->size() == 1 && jpath(ch->as_array()[0], {"delta", "content"})) {
                content += jstr(jpath(ch->as_array()[0], {"delta", "content"}));
            }
        }
        CHECK(content == call_text);
    }

    // ---- request schema: tool turns accepted, invalid schemas refused --------
    g_s7_force.set(forced("It is sunny."));
    const std::string hist =
        "[{\"role\":\"system\",\"content\":\"You are Cal.\"},{\"role\":\"user\",\"content\":\"weather?\"},"
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_9\",\"type\":\"function\","
        "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"}},"
        "{\"id\":\"call_10\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_9\",\"name\":\"get_weather\",\"content\":\"sunny\"},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_10\",\"content\":[{\"type\":\"text\",\"text\":\"warm\"}]}]";
    r = s7_http(port, "POST", "/v1/chat/completions",
                "{\"messages\":" + hist + ",\"tools\":" + s7_tools_json() + ",\"temperature\":0,\"max_tokens\":40}");
    CHECK_MSG(r.status == 200 && s7_content(r) == "It is sunny.", r.body);
    {
        // The server rendered exactly Qwen's tool template.
        ChatMessage a{"assistant", ""};
        a.tool_calls = {{"call_9", "get_weather", "{\"city\": \"Paris\"}"}, {"call_10", "get_weather", "{}"}};
        std::vector<ChatMessage> want = {{"system", "You are Cal."}, {"user", "weather?"}, a, {"tool", "sunny"}, {"tool", "warm"}};
        std::vector<ToolDef> defs = weather_tools();
        defs[1].description.clear();
        std::string text;
        CHECK(format_chat_with_tools(want, defs, false, &text, &err));
        CHECK_MSG(jnum(jpath(r.json, {"usage", "prompt_tokens"})) == n_tokens(text),
                  std::to_string(jnum(jpath(r.json, {"usage", "prompt_tokens"}))) + " vs " + std::to_string(n_tokens(text)));
    }
    const std::string u = "[{\"role\":\"user\",\"content\":\"x\"}]";
    for (const std::string& bad : std::vector<std::string>{
             "{\"messages\":" + u + ",\"tools\":{}}",
             "{\"messages\":" + u + ",\"tools\":[{\"function\":{\"name\":\"f\"}}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"retrieval\",\"function\":{\"name\":\"f\"}}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"\"}}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":7}}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"function\"}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":[1]}}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":1}}]}",
             "{\"messages\":" + u + ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}},"
                                    "{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}",
             "{\"messages\":" + u + ",\"tools\":" + s7_tools_json() + ",\"tool_choice\":\"sometimes\"}",
             "{\"messages\":" + u + ",\"tools\":" + s7_tools_json() + ",\"tool_choice\":5}",
             "{\"messages\":" + u + ",\"tools\":" + s7_tools_json() +
                 ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}}",
             "{\"messages\":" + u + ",\"tool_choice\":\"required\"}",
             "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"tool\",\"content\":\"y\"}]}",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null}]}",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"tool_calls\":[]}]}",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null,"
             "\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{oops\"}}]}]}",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null,"
             "\"tool_calls\":[{\"type\":\"function\",\"function\":{\"arguments\":\"{}\"}}]}]}",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":null,"
             "\"tool_calls\":[{\"function\":{\"name\":\"f\"}}]},{\"role\":\"tool\",\"tool_call_id\":3,\"content\":\"y\"}]}",
             "{\"messages\":" + u + ",\"stream\":true,\"stream_options\":7}",
             "{\"messages\":[{\"role\":\"function\",\"content\":\"x\"}]}"}) {
        const S7Resp br = s7_http(port, "POST", "/v1/chat/completions", bad);
        CHECK_MSG(br.status == 400, bad + " -> " + std::to_string(br.status) + " " + br.body);
    }
    srv.stop();
    g_s7_force.set({});

    // ---- prefix reuse: append-only extension ---------------------------------
    // Request 1 ends with a forced assistant text; request 2 replays it as an
    // unfinished assistant turn (rendered verbatim after the last user turn)
    // plus a tool result, so its tokens extend the engine's exact sequence.
    {
        Server s(s7_opts(g_unmerged_path));
        CHECK_MSG(s.start(&err), err);
        const uint16_t p = s.bound_port();
        const std::string said = "hello world";
        g_s7_force.set(forced(said));
        const std::string req1 = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"temperature\":0,\"max_tokens\":20}";
        S7Resp r1 = s7_http(p, "POST", "/v1/chat/completions", req1);
        CHECK_MSG(r1.status == 200 && s7_content(r1) == said && s7_cached(r1) == 0, r1.body);
        g_s7_force.set({});
        const std::string req2 =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"},{\"role\":\"assistant\",\"content\":\"<think>\\n\\n"
            "</think>\\n\\nhello world\",\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\","
            "\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"content\":\"noon\"}],\"temperature\":0,\"max_tokens\":6}";
        std::string p1;
        CHECK(format_chat({{"user", "hello"}}, false, &p1, &err));
        const uint64_t expect_cached = n_tokens(p1) + n_tokens(said);
        S7Resp r2 = s7_http(p, "POST", "/v1/chat/completions", req2);
        CHECK_MSG(r2.status == 200 && s7_cached(r2) == expect_cached,
                  "cached " + std::to_string(s7_cached(r2)) + " want " + std::to_string(expect_cached) + " " + r2.body);
        // Same reply as a cold server computing the whole prompt.
        Server cold(s7_opts(g_unmerged_path));
        CHECK_MSG(cold.start(&err), err);
        S7Resp rc = s7_http(cold.bound_port(), "POST", "/v1/chat/completions", req2);
        CHECK_MSG(rc.status == 200 && s7_cached(rc) == 0 && s7_content(rc) == s7_content(r2) &&
                      jnum(jpath(rc.json, {"usage", "prompt_tokens"})) == jnum(jpath(r2.json, {"usage", "prompt_tokens"})),
                  s7_content(rc) + " vs " + s7_content(r2));
        cold.stop();
        // A continuation of request 2 reuses everything request 2 left.
        S7Resp r3 = s7_http(p, "POST", "/v1/chat/completions", req2);
        CHECK(r3.status == 200 && s7_cached(r3) == 0);  // identical prompt is not an extension: fresh prefill
        CHECK(s7_content(r3) == s7_content(r2));
        // /api/chat modifies the engine: live_ids are invalidated.
        g_s7_force.set(forced(said));
        CHECK(s7_http(p, "POST", "/v1/chat/completions", req1).status == 200);
        g_s7_force.set({});
        CHECK(s7_http(p, "POST", "/api/chat", "{\"message\":\"hi\",\"max_tokens\":2,\"temperature\":0}").status == 200);
        S7Resp r4 = s7_http(p, "POST", "/v1/chat/completions", req2);
        CHECK_MSG(r4.status == 200 && s7_cached(r4) == 0 && s7_content(r4) == s7_content(rc), r4.body);
        // So does /api/reset.
        g_s7_force.set(forced(said));
        CHECK(s7_http(p, "POST", "/v1/chat/completions", req1).status == 200);
        g_s7_force.set({});
        CHECK(s7_http(p, "POST", "/api/reset", "{}").status == 200);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req2)) == 0);
        s.stop();
    }

    // ---- prefix reuse: system (+ tools) snapshot -----------------------------
    {
        Server s(s7_opts(g_unmerged_path));
        CHECK_MSG(s.start(&err), err);
        const uint16_t p = s.bound_port();
        std::string sys;
        for (int i = 0; i < 4; ++i) sys += "You are a meticulous local assistant; answer briefly and precisely. ";
        std::string sys_text;
        CHECK(format_chat({{"system", sys}}, false, &sys_text, &err, false));
        const uint64_t S = n_tokens(sys_text);
        CHECK_MSG(S >= kPrefixMinTokens && S <= kPrefixMaxTokens, std::to_string(S));
        auto req = [&](const std::string& system, const std::string& user) {
            return "{\"messages\":[{\"role\":\"system\",\"content\":\"" + system + "\"},{\"role\":\"user\",\"content\":\"" +
                   user + "\"}],\"temperature\":0,\"max_tokens\":5}";
        };
        const std::string log_before = g_s7_log.get();
        S7Resp a = s7_http(p, "POST", "/v1/chat/completions", req(sys, "hello"));
        CHECK_MSG(a.status == 200 && s7_cached(a) == 0, a.body);
        CHECK(s7_has(g_s7_log.get().substr(log_before.size()), "completions: prefix snapshot " + std::to_string(S) + " tok"));
        S7Resp b = s7_http(p, "POST", "/v1/chat/completions", req(sys, "world"));
        CHECK_MSG(b.status == 200 && s7_cached(b) == S, "cached " + std::to_string(s7_cached(b)) + " want " + std::to_string(S));
        CHECK(s7_has(g_s7_log.get(), "| cached " + std::to_string(S) + " |"));
        // Identical to a cold server's fresh prefill of the same prompt.
        Server cold(s7_opts(g_unmerged_path));
        CHECK_MSG(cold.start(&err), err);
        S7Resp bc = s7_http(cold.bound_port(), "POST", "/v1/chat/completions", req(sys, "world"));
        CHECK_MSG(bc.status == 200 && s7_cached(bc) == 0 && s7_content(bc) == s7_content(b),
                  s7_content(bc) + " vs " + s7_content(b));
        S7Resp ac = s7_http(cold.bound_port(), "POST", "/v1/chat/completions", req(sys, "hello"));
        CHECK(s7_cached(ac) == S && s7_content(ac) == s7_content(a));
        cold.stop();
        // Streaming reuses the snapshot too (usage via include_usage).
        S7Resp bs = s7_http(p, "POST", "/v1/chat/completions",
                            "{\"messages\":[{\"role\":\"system\",\"content\":\"" + sys +
                                "\"},{\"role\":\"user\",\"content\":\"again\"}],\"temperature\":0,\"max_tokens\":3,"
                                "\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
        uint64_t stream_cached = UINT64_MAX;
        for (const json::Value& ev : s7_sse(bs.body)) {
            if (const json::Value* c = jpath(ev, {"usage", "prompt_tokens_details", "cached_tokens"})) stream_cached = jnum(c);
        }
        CHECK(stream_cached == S);
        // A different system prompt replaces the single slot.
        const std::string sys2 = sys + "Use metric units always. ";
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys2, "x"))) == 0);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys, "x"))) == 0);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys, "y"))) == S);
        // A short system prompt (< 64 tokens) is never snapshotted.
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req("Be brief.", "x"))) == 0);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req("Be brief.", "y"))) == 0);
        // Tools alone form a reusable system block.
        std::string tools_text;
        std::vector<ToolDef> defs = weather_tools();
        CHECK(format_chat_with_tools({}, defs, false, &tools_text, &err, false));
        const uint64_t ST = n_tokens(tools_text);
        auto treq = [&](const std::string& user) {
            return "{\"messages\":[{\"role\":\"user\",\"content\":\"" + user + "\"}],\"tools\":" + s7_tools_json() +
                   ",\"temperature\":0,\"max_tokens\":3}";
        };
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", treq("one"))) == 0);
        CHECK_MSG(s7_cached(s7_http(p, "POST", "/v1/chat/completions", treq("two"))) == ST, std::to_string(ST));
        // /api/reset frees the snapshot.
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys, "x"))) == 0);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys, "y"))) == S);
        CHECK(s7_http(p, "POST", "/api/reset", "{}").status == 200);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys, "z"))) == 0);
        CHECK(s7_cached(s7_http(p, "POST", "/v1/chat/completions", req(sys, "w"))) == S);
        // /api/unload frees the snapshot and every GPU byte.
        S7Resp ul = s7_http(p, "POST", "/api/unload", "{}");
        CHECK(ul.status == 200 && jnum(ul.json.find("gpu_resident_bytes")) == 0 && s.gpu_resident_bytes() == 0);
        S7Resp h = s7_http(p, "GET", "/health");
        CHECK(h.json.find("loaded") && !h.json.find("loaded")->as_bool() && jnum(h.json.find("gpu_resident_bytes")) == 0);
        S7Resp after = s7_http(p, "POST", "/v1/chat/completions", req(sys, "w"));
        CHECK_MSG(after.status == 200 && s7_cached(after) == 0, after.body);  // reloaded, snapshot gone
        s.stop();
        CHECK(s.gpu_resident_bytes() == 0);
        // Operational log only: no prompt text.
        CHECK(!s7_has(g_s7_log.get(), "meticulous") && !s7_has(g_s7_log.get(), "weather"));
    }

    // ---- prefix reuse: multi-turn OpenAI tool loop (turn_snap) -----------------
    // Mirrors a real stateless agent loop (think=false + re-serialized tool_calls):
    // live_ids diverges at <think>\n\n</think>\n\n, yet turn_snap reuses the
    // full pre-assistant-boundary prompt (> system+tools) with cold-server parity.
    {
        Server s(s7_opts(g_unmerged_path));
        CHECK_MSG(s.start(&err), err);
        const uint16_t p = s.bound_port();
        const std::string sys = "You are a disciplined local coding agent; emit tool calls directly.";
        const std::string t1 =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"" + sys + "\"},"
            "{\"role\":\"user\",\"content\":\"Inspect the workspace and report the weather in London.\"}],"
            "\"tools\":" + s7_tools_json() + ",\"think\":false,\"temperature\":0,\"max_tokens\":8}";
        g_s7_force.set(forced("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"London\"}}\n</tool_call>"));
        S7Resp r1 = s7_http(p, "POST", "/v1/chat/completions", t1);
        g_s7_force.set({});
        CHECK_MSG(r1.status == 200 && s7_cached(r1) == 0, r1.body);
        std::string sys_txt, t1_body_txt;
        std::vector<ToolDef> defs = weather_tools();
        CHECK(format_chat_with_tools({{"system", sys}}, defs, false, &sys_txt, &err, false));
        CHECK(format_chat_with_tools(
            {{"system", sys}, {"user", "Inspect the workspace and report the weather in London."}},
            defs, false, &t1_body_txt, &err, false));
        const uint64_t S_sys = n_tokens(sys_txt);
        const uint64_t S_t1 = n_tokens(t1_body_txt);
        CHECK_MSG(S_t1 > S_sys && S_sys >= kPrefixMinTokens,
                  "S_t1=" + std::to_string(S_t1) + " S_sys=" + std::to_string(S_sys));

        // Turn 2 replays assistant tool_calls (compact JSON, no <think>) + tool result.
        const std::string t2 =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"" + sys + "\"},"
            "{\"role\":\"user\",\"content\":\"Inspect the workspace and report the weather in London.\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"London\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"name\":\"get_weather\",\"content\":\"12C cloudy\"}],"
            "\"tools\":" + s7_tools_json() + ",\"think\":false,\"temperature\":0,\"max_tokens\":6}";
        S7Resp r2 = s7_http(p, "POST", "/v1/chat/completions", t2);
        CHECK_MSG(r2.status == 200 && s7_cached(r2) == S_t1,
                  "turn2 cached=" + std::to_string(s7_cached(r2)) + " want S_t1=" + std::to_string(S_t1));

        // Turn 3 appends another tool exchange; turn_snap advances to Turn 2's full body.
        std::string t2_body_txt;
        {
            ChatMessage a1{"assistant", ""};
            a1.tool_calls.push_back({"call_1", "get_weather", "{\"city\":\"London\"}"});
            ChatMessage tr1{"tool", "12C cloudy"};
            tr1.tool_call_id = "call_1";
            tr1.name = "get_weather";
            CHECK(format_chat_with_tools(
                {{"system", sys}, {"user", "Inspect the workspace and report the weather in London."}, a1, tr1},
                defs, false, &t2_body_txt, &err, false));
        }
        const uint64_t S_t2 = n_tokens(t2_body_txt);
        const std::string t3 =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"" + sys + "\"},"
            "{\"role\":\"user\",\"content\":\"Inspect the workspace and report the weather in London.\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"London\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"name\":\"get_weather\",\"content\":\"12C cloudy\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_2\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"name\":\"get_weather\",\"content\":\"15C sunny\"}],"
            "\"tools\":" + s7_tools_json() + ",\"think\":false,\"temperature\":0,\"max_tokens\":6}";
        S7Resp r3 = s7_http(p, "POST", "/v1/chat/completions", t3);
        CHECK_MSG(r3.status == 200 && s7_cached(r3) == S_t2,
                  "turn3 cached=" + std::to_string(s7_cached(r3)) + " want S_t2=" + std::to_string(S_t2));

        // Cold server produces the exact same reply for Turn 3.
        Server cold(s7_opts(g_unmerged_path));
        CHECK_MSG(cold.start(&err), err);
        S7Resp r3c = s7_http(cold.bound_port(), "POST", "/v1/chat/completions", t3);
        CHECK_MSG(r3c.status == 200 && s7_cached(r3c) == 0 && s7_content(r3c) == s7_content(r3),
                  s7_content(r3c) + " vs " + s7_content(r3));
        cold.stop();

        // Switching to a brand-new task falls back cleanly to prefix_snap (S_sys).
        const std::string t_other =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"" + sys + "\"},"
            "{\"role\":\"user\",\"content\":\"New task: check Paris.\"}],"
            "\"tools\":" + s7_tools_json() + ",\"think\":false,\"temperature\":0,\"max_tokens\":6}";
        S7Resp ro = s7_http(p, "POST", "/v1/chat/completions", t_other);
        CHECK_MSG(ro.status == 200 && s7_cached(ro) == S_sys,
                  "task-switch cached=" + std::to_string(s7_cached(ro)) + " want S_sys=" + std::to_string(S_sys));

        // /api/chat clears turn_snap (keeps static prefix_snap): re-sending t3
        // after /api/chat must drop from S_t2 down to S_sys!
        CHECK(s7_http(p, "POST", "/v1/chat/completions", t2).status == 200);
        CHECK(s7_http(p, "POST", "/api/chat", "{\"message\":\"hi\",\"max_tokens\":2,\"temperature\":0}").status == 200);
        S7Resp r_after_chat = s7_http(p, "POST", "/v1/chat/completions", t3);
        CHECK_MSG(r_after_chat.status == 200 && s7_cached(r_after_chat) == S_sys,
                  "after /api/chat cached=" + std::to_string(s7_cached(r_after_chat)) + " want S_sys=" + std::to_string(S_sys));

        // /api/reset clears both turn_snap and prefix_snap: re-sending t3 gets 0.
        CHECK(s7_http(p, "POST", "/api/reset", "{}").status == 200);
        S7Resp r_after_reset = s7_http(p, "POST", "/v1/chat/completions", t3);
        CHECK_MSG(r_after_reset.status == 200 && s7_cached(r_after_reset) == 0,
                  "after /api/reset cached=" + std::to_string(s7_cached(r_after_reset)));

        // /api/unload clears both snapshots and frees all GPU bytes.
        CHECK(s7_http(p, "POST", "/api/unload", "{}").status == 200);
        S7Resp r_after_unload = s7_http(p, "POST", "/v1/chat/completions", t3);
        CHECK_MSG(r_after_unload.status == 200 && s7_cached(r_after_unload) == 0,
                  "after /api/unload cached=" + std::to_string(s7_cached(r_after_unload)));
        s.stop();

        // Byte-cap refusal: when turn_snap_max_host_bytes is below the snapshot
        // size, turn_snap is skipped before allocation and Turn 2 falls back to S_sys.
        ServerOptions cap_o = s7_opts(g_unmerged_path);
        cap_o.turn_snap_max_host_bytes = 1024;  // far smaller than state bytes
        Server sc(cap_o);
        CHECK_MSG(sc.start(&err), err);
        CHECK(s7_http(sc.bound_port(), "POST", "/v1/chat/completions", t1).status == 200);
        S7Resp r2_capped = s7_http(sc.bound_port(), "POST", "/v1/chat/completions", t2);
        CHECK_MSG(r2_capped.status == 200 && s7_cached(r2_capped) == S_sys,
                  "capped cached=" + std::to_string(s7_cached(r2_capped)) + " want S_sys=" + std::to_string(S_sys));
        sc.stop();
    }

    // ---- opt-in Engram cache through the server --------------------------------
    {
        ServerOptions o = s7_opts(g_unmerged_path);
        o.engine.engram_cache_bytes = 1ull << 20;
        Server s(o);
        CHECK_MSG(s.start(&err), err);
        const uint16_t p = s.bound_port();
        const std::string req1 = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"temperature\":0,\"max_tokens\":4}";
        CHECK(s7_http(p, "POST", "/v1/chat/completions", req1).status == 200);
        S7Resp h = s7_http(p, "GET", "/health");
        const uint64_t cb = jnum(h.json.find("engram_cache_bytes"));
        CHECK_MSG(cb > 0 && cb <= (1ull << 20), std::to_string(cb));
        CHECK(jnum(h.json.find("engram_cache_misses")) > 0);
        CHECK(s7_http(p, "POST", "/v1/chat/completions", req1).status == 200);  // same prompt again: cache hits
        h = s7_http(p, "GET", "/health");
        CHECK(jnum(h.json.find("engram_cache_hits")) > 0);
        CHECK(s7_has(g_s7_log.get(), "engram cache "));
        CHECK(s7_http(p, "POST", "/api/unload", "{}").status == 200);
        h = s7_http(p, "GET", "/health");
        CHECK(jnum(h.json.find("engram_cache_bytes")) == 0);
        s.stop();
    }
}

// ===========================================================================
// 6. Parallel Engram gathers + opt-in row cache
// ===========================================================================
namespace s7io {
std::mutex mu;
std::set<std::thread::id> threads;
std::atomic<uint64_t> calls{0};
std::atomic<int64_t> fail_at{-1};
int open_ro(const char* p) { return ::open(p, O_RDONLY | O_CLOEXEC); }
int nocache(int fd) { return ::fcntl(fd, F_NOCACHE, 1); }
ssize_t rec_pread(int fd, void* b, size_t n, off_t off) {
    const uint64_t k = calls.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(mu);
        threads.insert(std::this_thread::get_id());
    }
    if (fail_at.load() >= 0 && static_cast<int64_t>(k) == fail_at.load()) {
        errno = EIO;
        return -1;
    }
    return ::pread(fd, b, n, off);
}
int close_fd(int fd) { return ::close(fd); }
void reset() {
    std::lock_guard<std::mutex> lk(mu);
    threads.clear();
    calls = 0;
    fail_at = -1;
}
size_t n_threads() {
    std::lock_guard<std::mutex> lk(mu);
    return threads.size();
}
}  // namespace s7io

static void test_s7_engram() {
    ensure_synth_files();
    using namespace synth;
    std::string err;
    GGUFModel m;
    CHECK_MSG(m.open(g_unmerged_path, &err), err);
    Qwen4HParams hp;
    CHECK_MSG(load_qwen4_hparams(m, &hp, &err), err);
    std::vector<uint32_t> rows(256);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<uint32_t>((i * 7 + 3) % kRows);
    const size_t E = kRowElems;
    CHECK(default_engram_io().thread_safe);
    EngramIo plain{s7io::open_ro, s7io::nocache, s7io::rec_pread, s7io::close_fd};  // aggregate init: thread_safe = false
    CHECK(!plain.thread_safe);

    // Single-threaded reference (real syscalls, thread_safe off).
    EngramIo seq_io = default_engram_io();
    seq_io.thread_safe = false;
    EngramTable seq;
    CHECK_MSG(seq.open(m, hp, &err, seq_io), err);
    std::vector<float> want(rows.size() * E), got(rows.size() * E);
    CHECK_MSG(seq.gather_rows(rows, want.data(), &err), err);
    CHECK(seq.rows_read() == 256 && seq.bytes_read() == 256 * seq.row_bytes() && seq.row_bytes() == 34);

    // Multi-threaded through default_engram_io() on the real temp file.
    EngramTable par;
    CHECK_MSG(par.open(m, hp, &err), err);
    CHECK_MSG(par.gather_rows(rows, got.data(), &err), err);
    CHECK_MSG(same_bits(got, want), "parallel gather_rows differs from single-threaded");
    CHECK(par.rows_read() == 256 && par.bytes_read() == 256 * 34);
    CHECK(par.cache_bytes() == 0 && par.cache_hits() == 0 && par.cache_misses() == 0);

    // The fan-out really uses several threads (and one pread per row).
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    EngramIo rec = plain;
    rec.thread_safe = true;
    EngramTable rt;
    CHECK_MSG(rt.open(m, hp, &err, rec), err);
    s7io::reset();
    std::fill(got.begin(), got.end(), 0.0f);
    CHECK_MSG(rt.gather_rows(rows, got.data(), &err), err);
    CHECK(same_bits(got, want) && s7io::calls.load() == 256);
    const size_t expect_threads = std::min<size_t>(kEngramMaxGatherThreads, hw);
    CHECK_MSG(s7io::n_threads() == expect_threads,
              std::to_string(s7io::n_threads()) + " threads, expected " + std::to_string(expect_threads));
    std::printf("    parallel gather: 256 rows over %zu threads (hardware_concurrency %u)\n", s7io::n_threads(), hw);
    // Below the threshold (63 rows) or with thread_safe off: one thread.
    s7io::reset();
    CHECK(rt.gather_rows(std::span<const uint32_t>(rows.data(), kEngramParallelMinRows - 1), got.data(), &err));
    CHECK(s7io::n_threads() == 1 && s7io::calls.load() == kEngramParallelMinRows - 1);
    EngramTable st1;
    CHECK_MSG(st1.open(m, hp, &err, plain), err);
    s7io::reset();
    CHECK(st1.gather_rows(rows, got.data(), &err) && s7io::n_threads() == 1 && same_bits(got, want));
    // First error is returned after every worker joined; accounting stays exact.
    s7io::reset();
    s7io::fail_at = 100;
    const uint64_t before = rt.rows_read();
    err.clear();
    CHECK(!rt.gather_rows(rows, got.data(), &err) && s7_has(err, "pread failed"));
    CHECK(rt.rows_read() - before == s7io::calls.load() - 1);  // every successful read counted, the failed one not
    s7io::reset();
    CHECK(rt.gather_rows(rows, got.data(), &err) && same_bits(got, want));  // still usable
    // Out-of-range rows fail before any I/O.
    std::vector<uint32_t> bad_rows(rows);
    bad_rows[200] = kRows;
    s7io::reset();
    CHECK(!rt.gather_rows(bad_rows, got.data(), &err) && s7io::calls.load() == 0);

    // Opt-in cache (1 MiB): bounded, bit-exact, repeats served from RAM.
    for (bool threaded : {true, false}) {
        EngramIo cio = default_engram_io();
        cio.thread_safe = threaded;
        EngramTable c;
        CHECK_MSG(c.open(m, hp, &err, cio, 1ull << 20), err);
        CHECK_MSG(c.cache_bytes() > 0 && c.cache_bytes() <= (1ull << 20), std::to_string(c.cache_bytes()));
        std::fill(got.begin(), got.end(), 0.0f);
        CHECK_MSG(c.gather_rows(rows, got.data(), &err), err);
        CHECK_MSG(same_bits(got, want), "cached gather differs from uncached");
        CHECK_MSG(c.rows_read() == kRows && c.cache_misses() == kRows && c.cache_hits() == 256 - kRows,
                  "reads " + std::to_string(c.rows_read()) + " misses " + std::to_string(c.cache_misses()));
        std::fill(got.begin(), got.end(), 0.0f);
        CHECK(c.gather_rows(rows, got.data(), &err) && same_bits(got, want));
        CHECK_MSG(c.rows_read() == kRows && c.cache_hits() == 512 - kRows && c.cache_misses() == kRows,
                  "repeat reads " + std::to_string(c.rows_read()));
        c.close();
        CHECK(c.cache_bytes() == 0 && c.cache_hits() == 0);
    }
    // A cache too small for a single set allocates nothing; over the cap fails closed.
    EngramTable tiny;
    CHECK(tiny.open(m, hp, &err, default_engram_io(), 50) && tiny.cache_bytes() == 0);
    CHECK(tiny.gather_rows(rows, got.data(), &err) && same_bits(got, want) && tiny.rows_read() == 256);
    EngramTable huge;
    err.clear();
    CHECK(!huge.open(m, hp, &err, default_engram_io(), kEngramMaxCacheBytes + 1) && !huge.is_open());
    // A tight 2-way cache under conflict pressure stays bit-exact and bounded.
    EngramTable tight;
    const uint64_t budget = 3 * (2 * (34 + 4) + 1);  // 3 sets x 2 ways
    CHECK(tight.open(m, hp, &err, default_engram_io(), budget) && tight.cache_bytes() <= budget &&
          tight.cache_bytes() > 0);
    for (int rep = 0; rep < 3; ++rep) {
        std::fill(got.begin(), got.end(), 0.0f);
        CHECK(tight.gather_rows(rows, got.data(), &err) && same_bits(got, want));
    }
    CHECK(tight.cache_hits() + tight.cache_misses() == 3 * 256 && tight.rows_read() == tight.cache_misses());

    // Default (cache_bytes == 0): zero cache memory, every row hits disk.
    EngramTable d;
    CHECK_MSG(d.open(m, hp, &err), err);
    CHECK(d.gather_rows(rows, got.data(), &err) && d.gather_rows(rows, got.data(), &err));
    CHECK(d.cache_bytes() == 0 && d.cache_hits() == 0 && d.cache_misses() == 0 && d.rows_read() == 512);

    // Through the engine (--engram-cache-mb 1): identical logits, repeats hit,
    // freed on unload; the default engine allocates no cache.
    const auto prompt = synth_prompt(16, 4711);  // 16 tokens x 4 heads = 64 rows: the parallel path
    Qwen4Engine plain_eng, cache_eng;
    CHECK_MSG(load_engine(plain_eng, g_unmerged_path, &err), err);
    EngineOptions eo;
    eo.max_ctx = 64;
    eo.engram_cache_bytes = 1ull << 20;
    CHECK_MSG(cache_eng.load(g_unmerged_path, eo, &err), err);
    CHECK(plain_eng.engram_cache_bytes() == 0 && cache_eng.engram_cache_bytes() > 0 &&
          cache_eng.engram_cache_bytes() <= (1ull << 20));
    std::vector<float> la, lb, lc;
    CHECK_MSG(plain_eng.forward(prompt, &la, &err, true), err);
    CHECK_MSG(cache_eng.forward(prompt, &lb, &err, true), err);
    CHECK_MSG(same_bits(la, lb), "engine logits differ with the Engram cache on");
    CHECK(plain_eng.engram_rows_read() == 64 && plain_eng.engram_cache_hits() == 0);
    const uint64_t reads = cache_eng.engram_rows_read();
    CHECK(reads == cache_eng.engram_cache_misses() && reads <= 64);
    CHECK_MSG(cache_eng.reset_state(&err) && cache_eng.forward(prompt, &lc, &err, true), err);
    CHECK(same_bits(lc, la) && cache_eng.engram_rows_read() == reads && cache_eng.engram_cache_hits() >= 64);
    cache_eng.unload();
    CHECK(cache_eng.engram_cache_bytes() == 0 && cache_eng.allocated_bytes() == 0);
    EngineOptions over;
    over.max_ctx = 64;
    over.engram_cache_bytes = kEngramMaxCacheBytes + 1;
    Qwen4Engine refused;
    CHECK(!refused.load(g_unmerged_path, over, &err) && refused.allocated_bytes() == 0);

    // CLI flag: 0..4096, plumbed into the engine.
    if (!g_bin.empty()) {
        std::string out, eo2;
        const std::string base = "'" + g_bin + "' --model '" + g_unmerged_path + "' --prompt hi --raw --temp 0 --max-tokens 2";
        CHECK(run_cmd(base + " --engram-cache-mb 4097", &out, &eo2) == 2);
        CHECK(run_cmd(base + " --engram-cache-mb -1", &out, &eo2) == 2);
        CHECK(run_cmd(base + " --engram-cache-mb x", &out, &eo2) == 2);
        CHECK_MSG(run_cmd(base + " --engram-cache-mb 1", &out, &eo2) == 0 && s7_has(eo2, "stats: engram cache"), eo2);
        CHECK_MSG(run_cmd(base, &out, &eo2) == 0 && !s7_has(eo2, "stats: engram cache"), eo2);
        CHECK(run_cmd("'" + g_bin + "' --help", &out, &eo2) == 0 && s7_has(out, "--engram-cache-mb N"));
    }
}

#ifndef SLICE7_MAIN
#define SLICE7_MAIN main
#endif
int SLICE7_MAIN(int argc, char** argv) {
    @autoreleasepool {
        std::printf("test_slice7\n");
        g_bin = argc > 1 ? argv[1] : "";
        const char* tmp = std::getenv("TMPDIR");
        std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4m_slice7_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!::mkdtemp(buf.data())) {
            std::perror("mkdtemp");
            return 1;
        }
        g_tmpdir = buf.data();

        // Host-only checks.
        run_test("ui: audit + auto-reset/80%/Continue/Handoff (jsc)", test_s7_ui);
        run_test("tools: format_chat_with_tools template", test_s7_tool_template);
        run_test("tools: parse_assistant_output JSON/XML/malformed", test_s7_tool_parser);

        if (!MetalContext::device_available()) {
            std::printf("test_slice7: no Metal device (GPU checks skipped; %d host checks %s)\n", g_checks,
                        g_failures ? "FAILED" : "passed");
            for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
            ::rmdir(g_tmpdir.c_str());
            return g_failures ? 1 : 0;
        }
        run_test("profiles: macbook/studio 32768, m1 4096, explicit wins", test_s7_profiles);
        run_test("engine: snapshot save/restore bit-exact + fail closed", test_s7_snapshot);
        run_test("engram: parallel gather_rows + opt-in row cache", test_s7_engram);
        run_test("serve: /v1/models, tools, prefix reuse, cache", test_s7_server);

        for (const auto& p : g_tmpfiles) ::unlink(p.c_str());
        ::rmdir(g_tmpdir.c_str());
        if (g_failures) {
            std::printf("test_slice7: FAIL (%d of %d checks failed)\n", g_failures, g_checks);
            return 1;
        }
        std::printf("test_slice7: PASS (%d checks)\n", g_checks);
        return 0;
    }
}
