// 127.0.0.1-only HTTP/1.1 + SSE server. See server.hpp for the contract.
//
// Threading model:
//  * accept thread: poll()s the listening socket and a self-pipe (stop()),
//    hands each connection to its own short-lived std::thread (capped by
//    max_connections) and reaps finished ones. The reaper, never the
//    connection thread, closes a connection fd, so stop() can shutdown() any
//    live fd without racing fd reuse.
//  * watchdog thread: std::condition_variable wait_for(); unloads after
//    idle_unload_sec of no generation, woken immediately by stop() or by a
//    state change (load, generation end, unload).
//  * gen_mu_ serializes every engine / tokenizer / conversation access.
//    Chat endpoints, /api/reset and /api/unload take it with try_lock (409
//    when held); the watchdog uses try_lock too. GET /, GET /health and
//    POST /api/stop never touch it: /health reads an atomic snapshot that
//    gen_mu_ holders refresh.
//
// Objective-C note: this file is plain C++. The Metal work the engine does
// on these std::threads is wrapped in @autoreleasepool inside metal_ctx.mm /
// qwen4_model.mm; anything else autoreleased lands in the per-thread pool
// that the Objective-C runtime drains when each short-lived connection
// thread exits.
#include "server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <list>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "json.hpp"
#include "speculative.hpp"
#include "tokenizer.hpp"
#include "ui_html.hpp"

namespace q4m {

namespace {

using Clock = std::chrono::steady_clock;
using json::Value;

constexpr size_t kMaxHeadBytes = 16 * 1024;
constexpr const char* kCsp =
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
    "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'";

// Compare all bytes for equal-length credentials. Volatile loads prevent
// the optimizer from substituting an early-exit comparison.
bool ct_equal(std::string_view a, std::string_view b) {
    const volatile unsigned char* x = reinterpret_cast<const volatile unsigned char*>(a.data());
    const volatile unsigned char* y = reinterpret_cast<const volatile unsigned char*>(b.data());
    const size_t n = std::max(a.size(), b.size());
    unsigned diff = a.size() == b.size() ? 0u : 1u;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char cx = i < a.size() ? x[i] : 0u;
        const unsigned char cy = i < b.size() ? y[i] : 0u;
        diff |= unsigned(cx ^ cy);
    }
    return diff == 0;
}

std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string_view trim_ows(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

// Exact decimal port match ("08484" or "+8484" never match).
bool port_matches(std::string_view digits, uint16_t port) { return digits == std::to_string(port); }

double secs_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

double round3(double x) { return std::floor(x * 1000.0 + 0.5) / 1000.0; }

std::string basename_of(const std::string& path) {
    const size_t k = path.find_last_of('/');
    return k == std::string::npos ? path : path.substr(k + 1);
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Content Too Large";
        case 415: return "Unsupported Media Type";
        case 417: return "Expectation Failed";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        default: return "Error";
    }
}

// Headers on every response: no caching, no sniffing, no cross-origin
// embedding, no referrer, one request per connection. Never any CORS grant.
constexpr const char* kCommonHeaders =
    "Cache-Control: no-store\r\n"
    "X-Content-Type-Options: nosniff\r\n"
    "Cross-Origin-Resource-Policy: same-origin\r\n"
    "Referrer-Policy: no-referrer\r\n"
    "Connection: close\r\n";

std::string response_head(int code, std::string_view content_type, std::optional<size_t> content_length,
                          std::string_view extra = {}) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
    h += "Content-Type: ";
    h += content_type;
    h += "\r\n";
    if (content_length) h += "Content-Length: " + std::to_string(*content_length) + "\r\n";
    h += kCommonHeaders;
    h += extra;
    h += "\r\n";
    return h;
}

void set_cloexec(int fd) {
    const int fl = ::fcntl(fd, F_GETFD);
    if (fl >= 0) ::fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

void set_nonblocking(int fd, bool on) {
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) return;
    ::fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
}

void configure_client_socket(int fd, uint32_t timeout_ms) {
    set_cloexec(fd);
    set_nonblocking(fd, false);  // BSD accept() inherits O_NONBLOCK from the listener
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000) * 1000);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

// Blocking send of everything (SO_SNDTIMEO bounds each wait). False when the
// peer is gone or too slow; SO_NOSIGPIPE turns EPIPE into an error return.
bool send_all(int fd, std::string_view data) {
    const char* p = data.data();
    size_t left = data.size();
    while (left > 0) {
        const ssize_t n = ::send(fd, p, left, kSendFlags);
        if (n > 0) {
            p += n;
            left -= static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return false;  // EPIPE / ECONNRESET / EAGAIN (send timeout) / ...
    }
    return true;
}

// recv into *buf against an absolute deadline: 1 data, 0 peer closed,
// -1 deadline passed, -2 socket error.
int recv_some(int fd, Clock::time_point deadline, std::string* buf) {
    while (true) {
        const auto now = Clock::now();
        if (now >= deadline) return -1;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        pollfd p{fd, POLLIN, 0};
        const int r = ::poll(&p, 1, static_cast<int>(std::max<long long>(1, ms)));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -2;
        }
        if (r == 0) return -1;
        char tmp[8192];
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n > 0) {
            buf->append(tmp, static_cast<size_t>(n));
            return 1;
        }
        if (n == 0) return 0;
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        return -2;
    }
}

struct Request {
    std::string method, target, path, version;
    std::vector<std::pair<std::string, std::string>> headers;  // lower-cased names
    std::string body;

    const std::string* header(std::string_view name) const {
        for (const auto& h : headers) {
            if (h.first == name) return &h.second;
        }
        return nullptr;
    }
    size_t count(std::string_view name) const {
        size_t n = 0;
        for (const auto& h : headers) n += h.first == name ? 1 : 0;
        return n;
    }
};

bool is_tchar(char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
    return std::strchr("!#$%&'*+-.^_`|~", c) != nullptr && c != '\0';
}

// Parses the request line + header fields (head excludes the final CRLFCRLF).
bool parse_head(std::string_view head, Request* req, int* status, std::string* msg) {
    auto bad = [&](int code, const char* m) {
        *status = code;
        *msg = m;
        return false;
    };
    size_t eol = head.find("\r\n");
    const std::string_view line = head.substr(0, eol);
    const size_t s1 = line.find(' ');
    const size_t s2 = s1 == std::string_view::npos ? s1 : line.find(' ', s1 + 1);
    if (s1 == std::string_view::npos || s2 == std::string_view::npos || line.find(' ', s2 + 1) != std::string_view::npos) {
        return bad(400, "malformed request line");
    }
    req->method = std::string(line.substr(0, s1));
    req->target = std::string(line.substr(s1 + 1, s2 - s1 - 1));
    req->version = std::string(line.substr(s2 + 1));
    if (req->method.empty()) return bad(400, "malformed request line");
    for (char c : req->method) {
        if (c < 'A' || c > 'Z') return bad(400, "malformed request method");
    }
    if (req->version != "HTTP/1.1" && req->version != "HTTP/1.0") {
        if (req->version.rfind("HTTP/", 0) == 0) return bad(505, "only HTTP/1.0 and HTTP/1.1 are supported");
        return bad(400, "malformed request line");
    }
    if (req->target.empty() || req->target[0] != '/') return bad(400, "request target must be an origin-form path");
    for (char c : req->target) {
        const auto u = static_cast<unsigned char>(c);
        if (u <= 0x20 || u >= 0x7F) return bad(400, "invalid character in request target");
    }
    req->path = req->target.substr(0, req->target.find('?'));

    while (eol != std::string_view::npos) {
        const size_t start = eol + 2;
        eol = head.find("\r\n", start);
        const std::string_view h = head.substr(start, eol == std::string_view::npos ? std::string_view::npos : eol - start);
        if (h.empty()) return bad(400, "empty header line");
        if (h[0] == ' ' || h[0] == '\t') return bad(400, "obsolete header line folding");
        const size_t colon = h.find(':');
        if (colon == std::string_view::npos || colon == 0) return bad(400, "malformed header field");
        const std::string_view name = h.substr(0, colon);
        for (char c : name) {
            if (!is_tchar(c)) return bad(400, "invalid header field name");
        }
        const std::string_view value = trim_ows(h.substr(colon + 1));
        for (char c : value) {
            const auto u = static_cast<unsigned char>(c);
            if ((u < 0x20 && u != '\t') || u == 0x7F) return bad(400, "control character in header value");
        }
        req->headers.emplace_back(ascii_lower(name), std::string(value));
    }
    for (const char* uniq : {"host", "origin", "content-length", "content-type", "transfer-encoding", "expect"}) {
        if (req->count(uniq) > 1) return bad(400, "duplicate header field");
    }
    return true;
}

bool media_type_is_json(std::string_view ct) {
    const std::string l = ascii_lower(trim_ows(ct.substr(0, ct.find(';'))));
    return l == "application/json";
}

std::string sse_event(std::string_view event, const Value& data) {
    std::string s = "event: ";
    s += event;
    s += "\ndata: ";
    json::serialize_to(data, &s);
    s += "\n\n";
    return s;
}

std::string to_hex(std::string_view bytes) {
    static const char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(bytes.size() * 2);
    for (char c : bytes) {
        const auto u = static_cast<unsigned char>(c);
        s.push_back(kHex[u >> 4]);
        s.push_back(kHex[u & 0xF]);
    }
    return s;
}

std::string sse_data(const Value& data) {
    std::string s = "data: ";
    json::serialize_to(data, &s);
    s += "\n\n";
    return s;
}

// ---- request-field helpers (fail with a client-facing message) -----------
bool opt_bool(const Value& o, const char* key, bool* out, std::string* err) {
    const Value* v = o.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_bool()) {
        *err = std::string("'") + key + "' must be a boolean";
        return false;
    }
    *out = v->as_bool();
    return true;
}

bool opt_f32(const Value& o, const char* key, float* out, std::string* err) {
    const Value* v = o.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_number() || !std::isfinite(v->as_number()) || std::fabs(v->as_number()) > 1e6) {
        *err = std::string("'") + key + "' must be a finite number";
        return false;
    }
    *out = static_cast<float>(v->as_number());
    return true;
}

bool opt_u64(const Value& o, const char* key, uint64_t max, uint64_t* out, std::string* err) {
    const Value* v = o.find(key);
    if (!v || v->is_null()) return true;
    uint64_t u = 0;
    if (!v->is_number() || !v->as_u64(&u) || u > max) {
        *err = std::string("'") + key + "' must be an integer in [0, " + std::to_string(max) + "]";
        return false;
    }
    *out = u;
    return true;
}

bool parse_sampling(const Value& o, const SamplerParams& defaults, SamplerParams* sp, std::string* err) {
    *sp = defaults;
    if (!opt_f32(o, "temperature", &sp->temperature, err) || !opt_f32(o, "top_p", &sp->top_p, err) ||
        !opt_f32(o, "min_p", &sp->min_p, err)) {
        return false;
    }
    uint64_t k = static_cast<uint64_t>(std::max<int32_t>(0, sp->top_k));
    if (!opt_u64(o, "top_k", 0x7FFFFFFF, &k, err)) return false;
    sp->top_k = static_cast<int32_t>(k);
    if (!opt_u64(o, "seed", UINT64_MAX, &sp->seed, err)) return false;
    return sp->valid(err);
}

// Length of the longest proper suffix of `s` that is a prefix of `tag`
// (text that might still grow into `tag` and must be held back).
size_t partial_tag_suffix(std::string_view s, std::string_view tag) {
    for (size_t n = std::min(s.size(), tag.size() - 1); n > 0; --n) {
        if (s.substr(s.size() - n) == tag.substr(0, n)) return n;
    }
    return 0;
}

bool all_space(std::string_view s) {
    return std::all_of(s.begin(), s.end(), [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; });
}

// Streaming splitter for /v1/chat/completions with active tools: reasoning
// and ordinary answer text are released as soon as they cannot be the start
// of "</think>" / "<tool_call>"; from the first "<tool_call>" in the answer
// on, everything is buffered (tail()) for parsing at the end. The split
// mirrors parse_assistant_output(): a leading "<think>" opens reasoning when
// the prompt did not, newlines after "</think>" are dropped, and
// whitespace-only answer runs are held until real text follows them.
class ToolStreamer {
public:
    struct Delta {
        bool reasoning = false;
        std::string text;
    };

    ToolStreamer(bool started_inside_think, bool tools)
        : tools_(tools), in_think_(started_inside_think), maybe_open_think_(!started_inside_think) {}

    void push(std::string_view piece, std::vector<Delta>* out) {
        pending_.append(piece);
        process(out);
    }

    // End of generation: releases whatever is held (no tool call follows).
    void finish(std::vector<Delta>* out) {
        if (buffering_) return;
        if (in_think_) {
            emit(true, pending_, out);
        } else {
            emit(false, pending_, out);
        }
        pending_.clear();
        ws_hold_.clear();
    }

    bool buffering() const { return buffering_; }
    const std::string& tail() const { return tail_; }

private:
    void emit(bool reasoning, std::string_view text, std::vector<Delta>* out) {
        if (text.empty()) return;
        if (reasoning) {
            out->push_back(Delta{true, std::string(text)});
            return;
        }
        if (all_space(text)) {
            ws_hold_.append(text);
            return;
        }
        std::string t = ws_hold_;
        ws_hold_.clear();
        t.append(text);
        if (!content_started_) {
            // Leading whitespace-only lines are dropped (as trim_blank_lines does).
            size_t i = 0, line_start = 0;
            while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) {
                if (t[i] == '\n') line_start = i + 1;
                ++i;
            }
            t.erase(0, line_start);
            content_started_ = true;
        }
        out->push_back(Delta{false, std::move(t)});
    }

    void process(std::vector<Delta>* out) {
        static constexpr std::string_view kThinkOpen = "<think>", kThinkClose = "</think>", kCall = "<tool_call>";
        while (true) {
            if (buffering_) {
                tail_.append(pending_);
                pending_.clear();
                return;
            }
            if (maybe_open_think_) {
                size_t k = 0;
                while (k < pending_.size() && (pending_[k] == ' ' || pending_[k] == '\t' || pending_[k] == '\n' ||
                                               pending_[k] == '\r')) {
                    ++k;
                }
                if (k == pending_.size()) return;  // whitespace so far: a "<think>" may still follow
                const std::string_view rest = std::string_view(pending_).substr(k);
                if (rest.substr(0, kThinkOpen.size()) == kThinkOpen) {
                    pending_.erase(0, k + kThinkOpen.size());
                    in_think_ = true;
                    maybe_open_think_ = false;
                    continue;
                }
                if (rest.size() < kThinkOpen.size() && kThinkOpen.substr(0, rest.size()) == rest) return;
                maybe_open_think_ = false;
                continue;
            }
            if (in_think_) {
                const size_t e = pending_.find(kThinkClose);
                if (e != std::string::npos) {
                    emit(true, std::string_view(pending_).substr(0, e), out);
                    pending_.erase(0, e + kThinkClose.size());
                    in_think_ = false;
                    body_lead_ = true;
                    continue;
                }
                const size_t keep = partial_tag_suffix(pending_, kThinkClose);
                emit(true, std::string_view(pending_).substr(0, pending_.size() - keep), out);
                pending_.erase(0, pending_.size() - keep);
                return;
            }
            if (body_lead_) {
                const size_t nl = pending_.find_first_not_of('\n');
                pending_.erase(0, nl == std::string::npos ? pending_.size() : nl);
                if (pending_.empty()) return;
                body_lead_ = false;
            }
            if (!tools_) {
                emit(false, pending_, out);
                pending_.clear();
                return;
            }
            const size_t a = pending_.find(kCall);
            if (a != std::string::npos) {
                emit(false, std::string_view(pending_).substr(0, a), out);
                ws_hold_.clear();
                tail_ = pending_.substr(a);
                pending_.clear();
                buffering_ = true;
                return;
            }
            const size_t keep = partial_tag_suffix(pending_, kCall);
            emit(false, std::string_view(pending_).substr(0, pending_.size() - keep), out);
            pending_.erase(0, pending_.size() - keep);
            return;
        }
    }

    bool tools_;
    bool in_think_ = false;
    bool maybe_open_think_ = false;
    bool body_lead_ = false;
    bool buffering_ = false;
    bool content_started_ = false;
    std::string pending_, tail_, ws_hold_;
};

// How a prompt reaches the engine: ids[0, skip) are already there; for each
// (split, cb) in `splits` (strictly increasing in (skip, ids.size())),
// ids[from, split) are forwarded and cb() runs before continuing (prefix /
// turn snapshot capture).
struct Prefill {
    size_t skip = 0;
    std::vector<std::pair<size_t, std::function<void()>>> splits;
};

// Fields that select and shape the reply when tools are in play.
struct ToolRequest {
    std::vector<ToolDef> tools;   // as declared
    std::vector<ToolDef> active;  // offered to the template (after tool_choice)
};

// Parses OpenAI "tools" + "tool_choice" (fails closed with a client message).
bool parse_tools(const Value& body, ToolRequest* tr, std::string* err) {
    if (const Value* tv = body.find("tools"); tv && !tv->is_null()) {
        if (!tv->is_array()) {
            *err = "'tools' must be an array of function tools";
            return false;
        }
        for (const Value& t : tv->as_array()) {
            const Value* type = t.find("type");
            const Value* fn = t.find("function");
            if (!type || !type->is_string() || type->as_string() != "function" || !fn || !fn->is_object()) {
                *err = "each tool must be {\"type\": \"function\", \"function\": {...}}";
                return false;
            }
            const Value* name = fn->find("name");
            if (!name || !name->is_string() || name->as_string().empty()) {
                *err = "each tool function needs a non-empty string 'name'";
                return false;
            }
            ToolDef d;
            d.name = name->as_string();
            if (const Value* desc = fn->find("description"); desc && !desc->is_null()) {
                if (!desc->is_string()) {
                    *err = "tool function 'description' must be a string";
                    return false;
                }
                d.description = desc->as_string();
            }
            d.parameters_json = "{}";
            if (const Value* params = fn->find("parameters"); params && !params->is_null()) {
                if (!params->is_object()) {
                    *err = "tool function 'parameters' must be a JSON Schema object";
                    return false;
                }
                d.parameters_json = json::serialize(*params);
            }
            for (const ToolDef& prev : tr->tools) {
                if (prev.name == d.name) {
                    *err = "duplicate tool function name";
                    return false;
                }
            }
            tr->tools.push_back(std::move(d));
        }
    }
    std::string choice = "auto", forced;
    if (const Value* tc = body.find("tool_choice"); tc && !tc->is_null()) {
        if (tc->is_string()) {
            choice = tc->as_string();
            if (choice != "auto" && choice != "none" && choice != "required") {
                *err = "'tool_choice' must be \"auto\", \"none\", \"required\" or a function object";
                return false;
            }
        } else if (tc->is_object()) {
            const Value* type = tc->find("type");
            const Value* fn = tc->find("function");
            const Value* name = fn ? fn->find("name") : nullptr;
            if (!type || !type->is_string() || type->as_string() != "function" || !fn || !fn->is_object() || !name ||
                !name->is_string() || name->as_string().empty()) {
                *err = "'tool_choice' object must be {\"type\": \"function\", \"function\": {\"name\": ...}}";
                return false;
            }
            choice = "function";
            forced = name->as_string();
        } else {
            *err = "'tool_choice' must be a string or an object";
            return false;
        }
        if ((choice == "required" || choice == "function") && tr->tools.empty()) {
            *err = "'tool_choice' requires 'tools'";
            return false;
        }
    }
    if (choice == "none") {
        tr->active.clear();
    } else if (choice == "function") {
        for (const ToolDef& d : tr->tools) {
            if (d.name == forced) tr->active.push_back(d);
        }
        if (tr->active.empty()) {
            *err = "'tool_choice' names a function that is not in 'tools'";
            return false;
        }
    } else {
        tr->active = tr->tools;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Header validation helpers
// ---------------------------------------------------------------------------
bool http_host_allowed(std::string_view host, uint16_t port) {
    const std::string h = ascii_lower(trim_ows(host));
    for (const char* name : {"127.0.0.1", "localhost"}) {
        const std::string_view n(name);
        if (h == n) return true;
        if (h.size() > n.size() + 1 && h.compare(0, n.size(), n) == 0 && h[n.size()] == ':' &&
            port_matches(std::string_view(h).substr(n.size() + 1), port)) {
            return true;
        }
    }
    return false;
}

bool http_origin_allowed(std::string_view origin, uint16_t port) {
    const std::string o = ascii_lower(trim_ows(origin));
    for (const char* name : {"127.0.0.1", "localhost"}) {
        const std::string base = std::string("http://") + name;
        if (o == base + ":" + std::to_string(port)) return true;
        if (port == 80 && o == base) return true;  // browsers omit the default port
    }
    return false;
}

// ---------------------------------------------------------------------------
// Server::Impl
// ---------------------------------------------------------------------------
struct Server::Impl {
    explicit Impl(ServerOptions o) : opt(std::move(o)), model_name(basename_of(opt.model_path)) {
        eng.context().set_ram_probe(opt.ram_probe);
        // Speculative decoding sizes the engine's VerifyStepCache and loads
        // the MTP block; both stay off (0 bytes) unless requested.
        spec.ngram = opt.spec_ngram;
        spec.mtp = opt.spec_mtp;
        spec.adaptive_ngram = opt.spec_adaptive_ngram;
        spec.cost_adaptive = opt.spec_cost_adaptive;
        if (spec.enabled()) {
            opt.engine.spec_max_draft = std::max(opt.engine.spec_max_draft, std::max(spec.ngram, spec.mtp));
            if (spec.mtp > 0) opt.engine.enable_mtp = true;
            ng = std::make_unique<NgramDrafter>();
        }
    }

    ServerOptions opt;
    const std::string model_name;

    // Network.
    int listen_fd = -1, wake_r = -1, wake_w = -1;
    std::atomic<uint16_t> port{0};
    std::thread accept_thread, watchdog_thread;
    std::atomic<bool> running{false};
    std::atomic<bool> stopping{false};
    std::mutex lifecycle_mu;
    bool started = false, stopped = false;

    struct ConnSlot {
        int fd = -1;
        std::thread th;
        std::atomic<bool> done{false};
    };
    std::mutex conns_mu;
    std::list<std::unique_ptr<ConnSlot>> conns;

    // Engine + conversation (guarded by gen_mu).
    std::mutex gen_mu;
    Qwen4Engine eng;
    std::unique_ptr<Tokenizer> tok;
    std::vector<int32_t> stops;
    int32_t im_end = -1;
    struct Conv {
        bool fresh = true;
        int32_t last = -1;  // sampled but not fed (stop token or truncation); -1 if none
        std::string system;
        ReasoningEffort effort = ReasoningEffort::Unspecified;
        std::vector<int32_t> ngram_ring;

        void remember(std::span<const int32_t> tokens) {
            constexpr size_t limit = 8192;
            tokens = tokens.last(std::min(tokens.size(), limit));
            const size_t keep = std::min(ngram_ring.size(), limit - tokens.size());
            ngram_ring.erase(ngram_ring.begin(), ngram_ring.end() - keep);
            ngram_ring.insert(ngram_ring.end(), tokens.begin(), tokens.end());
        }
    } conv;
    uint64_t completion_seq = 0;

    // /v1/chat/completions prefix reuse (guarded by gen_mu).
    std::vector<int32_t> live_ids;  // exact token sequence in eng (empty = unknown / not reusable)
    struct PrefixSnap {
        std::vector<int32_t> tokens;  // exact token prefix stored in `snap`
        EngineSnapshot snap;
        bool valid() const { return !tokens.empty() && !snap.empty(); }
        void clear() {
            std::vector<int32_t>().swap(tokens);
            snap.clear();
        }
    } prefix_snap, turn_snap;
    std::atomic<uint64_t> start_ts{0};  // /v1/models "created"

    // Lock-free snapshot for /health and the watchdog.
    struct SnapshotStats {
        std::atomic<uint64_t> tokens{0}, bytes{0}, hits{0}, skips_cap{0}, skips_ram{0};
        void publish(const PrefixSnap& slot) {
            tokens.store(slot.tokens.size());
            bytes.store(slot.snap.host_bytes());
        }
        void report(Value& v, const std::string& prefix) const {
            v.set(prefix + "_tokens", tokens.load());
            v.set(prefix + "_bytes", bytes.load());
            v.set(prefix + "_hits", hits.load());
            v.set(prefix + "_skips_cap", skips_cap.load());
            v.set(prefix + "_skips_ram", skips_ram.load());
        }
    } prefix_stats, turn_stats;
    std::atomic<uint64_t> s_spec_bytes{0};
    std::atomic<bool> s_loaded{false};
    std::atomic<uint64_t> next_gen_id{0}, active_gen_id{0}, cancelled_gen_id{0};
    std::atomic<uint64_t> s_gpu{0}, s_rows{0}, s_bytes{0};
    std::atomic<uint64_t> s_cache_hits{0}, s_cache_misses{0}, s_cache_bytes{0};
    std::atomic<bool> s_ple_external{false};
    std::atomic<uint32_t> s_engram_type{0};  // GGMLType; meaningful only while s_loaded
    std::atomic<uint32_t> s_n_past{0};
    std::atomic<double> s_prefill_tps{0.0}, s_decode_tps{0.0};
    // Speculative decoding (guarded by gen_mu, counters published atomically).
    SpecConfig spec;
    std::unique_ptr<NgramDrafter> ng;
    std::atomic<uint64_t> s_spec_drafted{0}, s_spec_accepted{0};
    std::atomic<int64_t> last_activity_ns{0};
    std::mutex info_mu;
    std::string device;

    // Watchdog.
    std::mutex wd_mu;
    std::condition_variable wd_cv;
    uint64_t wd_kick = 0;
    bool wd_stop = false;

    // ---- utilities --------------------------------------------------------
    void log(const std::string& line) const {
        if (opt.log) {
            opt.log(line);
        } else {
            std::fprintf(stderr, "%s\n", line.c_str());
        }
    }

    void touch() { last_activity_ns.store(Clock::now().time_since_epoch().count()); }
    double idle_seconds() const {
        const auto then = Clock::time_point(Clock::duration(last_activity_ns.load()));
        return std::max(0.0, secs_since(then));
    }

    void kick_watchdog() {
        {
            std::lock_guard<std::mutex> lk(wd_mu);
            ++wd_kick;
        }
        wd_cv.notify_all();
    }

    // gen_mu held.
    void update_snapshot() {
        const bool ld = eng.loaded();
        prefix_stats.publish(prefix_snap);
        turn_stats.publish(turn_snap);
        s_spec_bytes.store(ld ? eng.spec_cache_bytes() : 0);
        s_loaded.store(ld);
        s_gpu.store(eng.allocated_bytes());
        s_rows.store(ld ? eng.engram_rows_read() : 0);
        s_bytes.store(ld ? eng.engram_bytes_read() : 0);
        s_n_past.store(ld ? eng.n_past() : 0);
        s_cache_hits.store(ld ? eng.engram_cache_hits() : 0);
        s_cache_misses.store(ld ? eng.engram_cache_misses() : 0);
        s_cache_bytes.store(ld ? eng.engram_cache_bytes() : 0);
        s_ple_external.store(ld && eng.external_ple());
        s_engram_type.store(ld ? static_cast<uint32_t>(eng.engram_type()) : 0);
    }

    // gen_mu held. The engine's sequence no longer matches live_ids; with
    // drop_prefix the host-RAM prefix / turn snapshots are freed as well.
    void invalidate_reuse(bool drop_prefix) {
        std::vector<int32_t>().swap(live_ids);
        if (drop_prefix) {
            prefix_snap.clear();
            turn_snap.clear();
        }
    }

    // gen_mu held. Loads engine + tokenizer if needed.
    bool ensure_loaded(std::string* err) {
        if (eng.loaded()) return true;
        invalidate_reuse(true);
        const auto t0 = Clock::now();
        if (!eng.load(opt.model_path, opt.engine, err)) {
            eng.unload();
            conv = Conv();
            update_snapshot();
            log("load: refused or failed: " + *err);
            return false;
        }
        {
            auto t = std::make_unique<Tokenizer>();
            if (!t->load(eng.model(), err)) {
                eng.unload();
                update_snapshot();
                log("load: tokenizer failed: " + *err);
                return false;
            }
            tok = std::move(t);
            stops.clear();
            im_end = tok->token_id("<|im_end|>");
            for (int32_t id : {tok->eos_id(), im_end, tok->token_id("<|endoftext|>")}) {
                if (id >= 0 && std::find(stops.begin(), stops.end(), id) == stops.end()) stops.push_back(id);
            }
        }
        {
            std::lock_guard<std::mutex> lk(info_mu);
            device = eng.context().device_name();
        }
        conv = Conv();
        update_snapshot();
        touch();
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "load: %s in %.2f s (gpu resident %.1f MB, max_ctx %u, ubatch %u, engram=%s%s, kv_cache %s)",
                      model_name.c_str(), secs_since(t0), static_cast<double>(eng.allocated_bytes()) / 1048576.0,
                      eng.max_ctx(), opt.engine.max_ubatch, ggml_type_name(eng.engram_type()),
                      eng.external_ple() ? " (external)" : "", kv_cache_type_name(opt.engine.kv_cache));
        log(buf);
        kick_watchdog();
        return true;
    }

    // gen_mu held.
    void unload_locked(const char* reason) {
        const bool was = eng.loaded();
        eng.unload();
        tok.reset();
        stops.clear();
        im_end = -1;
        invalidate_reuse(true);
        conv = Conv();
        update_snapshot();
        if (was) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "unload: %s (gpu resident now %.1f MB)", reason,
                          static_cast<double>(eng.allocated_bytes()) / 1048576.0);
            log(buf);
        }
        kick_watchdog();
    }

    bool is_cancelled(uint64_t gen_id) const {
        return cancelled_gen_id.load() == gen_id || stopping.load();
    }

    // Marks a generation in flight for the lifetime of the scope (gen_mu held
    // for at least as long).
    struct BusyScope {
        Impl& s;
        const uint64_t gen_id;
        explicit BusyScope(Impl& impl) : s(impl), gen_id(++s.next_gen_id) {
            s.active_gen_id.store(gen_id);
        }
        ~BusyScope() {
            s.touch();  // before clearing busy: the watchdog never sees a stale idle time
            s.update_snapshot();
            s.active_gen_id.store(0);
            s.kick_watchdog();
        }
    };

    // ---- watchdog ---------------------------------------------------------
    bool try_idle_unload() {
        std::unique_lock<std::mutex> g(gen_mu, std::try_to_lock);
        if (!g.owns_lock()) return false;
        if (!eng.loaded() || active_gen_id.load() != 0) return false;
        if (idle_seconds() < static_cast<double>(opt.idle_unload_sec)) return false;
        char reason[64];
        std::snprintf(reason, sizeof(reason), "idle for %u s", opt.idle_unload_sec);
        unload_locked(reason);
        return true;
    }

    void watchdog_loop() {
        std::unique_lock<std::mutex> lk(wd_mu);
        while (!wd_stop) {
            const uint64_t seen = wd_kick;
            auto woken = [&] { return wd_stop || wd_kick != seen; };
            if (opt.idle_unload_sec == 0) {
                wd_cv.wait(lk, [&] { return wd_stop; });
                break;
            }
            if (!s_loaded.load() || active_gen_id.load() != 0) {
                wd_cv.wait(lk, woken);  // a load / generation end / unload kicks us
                continue;
            }
            const double limit = static_cast<double>(opt.idle_unload_sec);
            const double idle = idle_seconds();
            if (idle < limit) {
                const auto wait = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(limit - idle));
                wd_cv.wait_for(lk, wait + std::chrono::milliseconds(1), woken);
                continue;
            }
            lk.unlock();
            const bool done = try_idle_unload();
            lk.lock();
            // gen_mu was briefly held by someone else (reset / unload): retry soon.
            if (!done && !wd_stop) wd_cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return wd_stop; });
        }
    }

    // ---- connections ------------------------------------------------------
    void reap(bool all) {
        std::list<std::unique_ptr<ConnSlot>> finished;
        {
            std::lock_guard<std::mutex> lk(conns_mu);
            for (auto it = conns.begin(); it != conns.end();) {
                if (all || (*it)->done.load()) {
                    finished.push_back(std::move(*it));
                    it = conns.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& c : finished) {
            if (c->th.joinable()) c->th.join();
            if (c->fd >= 0) ::close(c->fd);
        }
    }

    void accept_loop() {
        while (!stopping.load()) {
            pollfd fds[2] = {{listen_fd, POLLIN, 0}, {wake_r, POLLIN, 0}};
            const int r = ::poll(fds, 2, 1000);
            reap(false);
            if (r < 0) {
                if (errno == EINTR) continue;
                log("serve: poll failed; accept loop exiting");
                break;
            }
            if (fds[1].revents != 0 || stopping.load()) break;
            if (!(fds[0].revents & POLLIN)) continue;
            sockaddr_in peer{};
            socklen_t plen = sizeof(peer);
            const int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &plen);
            if (cfd < 0) continue;
            configure_client_socket(cfd, opt.io_timeout_ms);
            // Defense in depth: the listener is loopback-only, so any other peer is impossible.
            if (peer.sin_family != AF_INET || (ntohl(peer.sin_addr.s_addr) >> 24) != 127) {
                ::close(cfd);
                continue;
            }
            size_t active = 0;
            {
                std::lock_guard<std::mutex> lk(conns_mu);
                active = conns.size();
            }
            if (active >= opt.max_connections) {
                const std::string body = "{\"error\":\"too many concurrent connections\"}";
                send_all(cfd, response_head(503, "application/json", body.size()) + body);
                ::close(cfd);
                continue;
            }
            auto slot = std::make_unique<ConnSlot>();
            ConnSlot* raw = slot.get();
            raw->fd = cfd;
            {
                std::lock_guard<std::mutex> lk(conns_mu);
                conns.push_back(std::move(slot));
            }
            raw->th = std::thread([this, raw] {
                handle_connection(raw->fd);
                raw->done.store(true);  // the accept loop reaps (joins + closes) it
            });
        }
    }

    void lingering_close(int fd) {
        // Half-close, then drain what the client may still send so the kernel
        // does not reset the connection before our response is read.
        ::shutdown(fd, SHUT_WR);
        const auto deadline = Clock::now() + std::chrono::milliseconds(250);
        std::string sink;
        size_t drained = 0;
        while (drained < (1u << 20)) {
            sink.clear();
            if (recv_some(fd, deadline, &sink) != 1) break;
            drained += sink.size();
        }
    }

    void send_json(int fd, int code, const Value& v, std::string_view extra = {}) {
        const std::string body = json::serialize(v);
        send_all(fd, response_head(code, "application/json", body.size(), extra) + body);
    }

    void send_error(int fd, int code, const std::string& msg, std::string_view extra = {}) {
        Value v = Value::object();
        v.set("error", msg);
        send_json(fd, code, v, extra);
    }

    void handle_connection(int fd) {
        Request req;
        int status = 0;
        std::string msg;
        if (read_request(fd, &req, &status, &msg)) {
            dispatch(fd, req);
        } else if (status != 0) {
            send_error(fd, status, msg);
        }
        lingering_close(fd);
    }

    enum class Route { None, Ui, Health, Tokenize, Chat, Stop, Reset, Unload, Completions, Models };

    static Route route_of(const std::string& path, const char** method) {
        struct R {
            const char* path;
            const char* method;
            Route r;
        };
        static const R kRoutes[] = {
            {"/", "GET", Route::Ui},
            {"/health", "GET", Route::Health},
            {"/api/tokenize", "POST", Route::Tokenize},
            {"/api/chat", "POST", Route::Chat},
            {"/api/stop", "POST", Route::Stop},
            {"/api/reset", "POST", Route::Reset},
            {"/api/unload", "POST", Route::Unload},
            {"/v1/chat/completions", "POST", Route::Completions},
            {"/v1/models", "GET", Route::Models},
        };
        for (const R& r : kRoutes) {
            if (path == r.path) {
                *method = r.method;
                return r.r;
            }
        }
        return Route::None;
    }

    // Reads and validates one request. On false, *status != 0 means "answer
    // with this error"; 0 means the client vanished (nothing to send).
    bool read_request(int fd, Request* req, int* status, std::string* msg) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(opt.io_timeout_ms);
        std::string buf;
        size_t head_end = std::string::npos;
        while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > kMaxHeadBytes) {
                *status = 431;
                *msg = "request header section too large";
                return false;
            }
            const int r = recv_some(fd, deadline, &buf);
            if (r == 1) continue;
            if (r == -1 && !buf.empty()) {
                *status = 408;
                *msg = "request header timeout";
            }
            return false;
        }
        if (head_end > kMaxHeadBytes) {
            *status = 431;
            *msg = "request header section too large";
            return false;
        }
        if (!parse_head(std::string_view(buf).substr(0, head_end), req, status, msg)) return false;

        const uint16_t p = port.load();
        if (const std::string* host = req->header("host")) {
            if (!http_host_allowed(*host, p)) {
                *status = 403;
                *msg = "forbidden Host header (this server answers 127.0.0.1 / localhost only)";
                return false;
            }
        }
        if (const std::string* origin = req->header("origin")) {
            if (!http_origin_allowed(*origin, p)) {
                *status = 403;
                *msg = "forbidden Origin (cross-origin requests are refused)";
                return false;
            }
        }
        const char* method = nullptr;
        if (!opt.auth_token.empty()) {
            const auto* auth = req->header("authorization");
            if (!auth || req->count("authorization") != 1 || !ct_equal(*auth, "Bearer " + opt.auth_token)) {
                *status = 401;
                *msg = "unauthorized";
                return false;
            }
        }
        const Route route = route_of(req->path, &method);
        // /v1/models exists for GET only: any other method is an unknown
        // route (404), as it was before the listing existed (Slice 4 pins
        // POST /v1/models -> 404).
        if (route == Route::None || (route == Route::Models && req->method != method)) {
            *status = 404;
            *msg = "not found";
            return false;
        }
        if (req->method != method) {
            // 405 needs an Allow header; answer here and report "handled".
            send_error(fd, 405, "method not allowed", std::string("Allow: ") + method + "\r\n");
            *status = 0;
            return false;
        }
        if (req->header("transfer-encoding")) {
            *status = 501;
            *msg = "Transfer-Encoding is not supported; send Content-Length";
            return false;
        }
        size_t content_length = 0;
        if (const std::string* cl = req->header("content-length")) {
            if (cl->empty() || cl->size() > 19 ||
                !std::all_of(cl->begin(), cl->end(), [](char c) { return c >= '0' && c <= '9'; })) {
                *status = 400;
                *msg = "invalid Content-Length";
                return false;
            }
            const unsigned long long v = std::strtoull(cl->c_str(), nullptr, 10);
            if (v > opt.max_body_bytes) {
                *status = 413;
                *msg = "request body exceeds " + std::to_string(opt.max_body_bytes) + " bytes";
                return false;
            }
            content_length = static_cast<size_t>(v);
        }
        if (req->method == "GET" && content_length != 0) {
            *status = 400;
            *msg = "GET requests carry no body";
            return false;
        }
        if (content_length > 0) {
            const std::string* ct = req->header("content-type");
            if (!ct || !media_type_is_json(*ct)) {
                *status = 415;
                *msg = "request body must be Content-Type: application/json";
                return false;
            }
        }
        if (const std::string* ex = req->header("expect")) {
            if (ascii_lower(*ex) != "100-continue") {
                *status = 417;
                *msg = "unsupported Expect";
                return false;
            }
            if (content_length > 0 && buf.size() - (head_end + 4) < content_length &&
                !send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
                return false;
            }
        }
        std::string body = buf.substr(head_end + 4);
        while (body.size() < content_length) {
            const int r = recv_some(fd, deadline, &body);
            if (r == 1) continue;
            if (r == -1) {
                *status = 408;
                *msg = "request body timeout";
            }
            return false;
        }
        body.resize(content_length);  // one request per connection: ignore anything after the body
        req->body = std::move(body);
        return true;
    }

    bool body_object(int fd, const Request& req, bool allow_empty, Value* out) {
        if (req.body.empty()) {
            if (allow_empty) {
                *out = Value::object();
                return true;
            }
            send_error(fd, 400, "request body must be a JSON object");
            return false;
        }
        std::string err;
        if (!json::parse(req.body, out, &err)) {
            send_error(fd, 400, "invalid JSON: " + err);
            return false;
        }
        if (!out->is_object()) {
            send_error(fd, 400, "request body must be a JSON object");
            return false;
        }
        return true;
    }

    void dispatch(int fd, const Request& req) {
        const char* method = nullptr;
        const Route r = route_of(req.path, &method);
        Value body;
        switch (r) {
            case Route::Ui: {
                const std::string_view html = private_chat_html();
                const std::string extra = std::string("Content-Security-Policy: ") + kCsp + "\r\nX-Frame-Options: DENY\r\n";
                send_all(fd, response_head(200, "text/html; charset=utf-8", html.size(), extra) + std::string(html));
                return;
            }
            case Route::Health: send_json(fd, 200, health()); return;
            case Route::Models: {
                Value m = Value::object();
                m.set("id", model_name);
                m.set("object", "model");
                m.set("created", start_ts.load());
                m.set("owned_by", "local");
                Value data = Value::array();
                data.push(m);
                Value v = Value::object();
                v.set("object", "list");
                v.set("data", data);
                send_json(fd, 200, v);
                return;
            }
            case Route::Stop: {
                if (!body_object(fd, req, true, &body)) return;
                const uint64_t active_id = active_gen_id.load();
                const Value* requested = body.find("generation_id");
                uint64_t id = 0;
                const bool active = active_id != 0 && (!requested || (requested->as_u64(&id) && id == active_id));
                if (active) {
                    // A delayed stop must never overwrite a newer generation's cancellation.
                    uint64_t old = cancelled_gen_id.load();
                    while (old < active_id && !cancelled_gen_id.compare_exchange_weak(old, active_id)) {}
                }
                Value v = Value::object();
                v.set("ok", true);
                v.set("stopping", active);
                send_json(fd, 200, v);
                return;
            }
            case Route::Reset: {
                if (!body_object(fd, req, true, &body)) return;
                std::unique_lock<std::mutex> g(gen_mu, std::try_to_lock);
                if (!g.owns_lock()) return send_error(fd, 409, "a generation is in progress");
                std::string err;
                invalidate_reuse(true);  // /api/reset frees the prefix snapshot too
                if (eng.loaded() && !eng.reset_state(&err)) return send_error(fd, 500, "reset failed: " + err);
                conv = Conv();
                update_snapshot();
                Value v = Value::object();
                v.set("ok", true);
                v.set("n_past", 0);
                send_json(fd, 200, v);
                return;
            }
            case Route::Unload: {
                if (!body_object(fd, req, true, &body)) return;
                std::unique_lock<std::mutex> g(gen_mu, std::try_to_lock);
                if (!g.owns_lock()) return send_error(fd, 409, "a generation is in progress");
                unload_locked("explicit /api/unload");
                Value v = Value::object();
                v.set("ok", true);
                v.set("loaded", eng.loaded());
                v.set("gpu_resident_bytes", eng.allocated_bytes());
                send_json(fd, 200, v);
                return;
            }
            case Route::Tokenize:
                if (!body_object(fd, req, false, &body)) return;
                api_tokenize(fd, body);
                return;
            case Route::Chat:
                if (!body_object(fd, req, false, &body)) return;
                api_chat(fd, body);
                return;
            case Route::Completions:
                if (!body_object(fd, req, false, &body)) return;
                api_completions(fd, body);
                return;
            case Route::None: send_error(fd, 404, "not found"); return;
        }
    }

    Value health() {
        Value v = Value::object();
        v.set("ok", true);
        v.set("loaded", s_loaded.load());
        v.set("reasoning_effort", reasoning_effort_name(opt.reasoning_effort));
        const uint64_t active = active_gen_id.load();
        v.set("busy", active != 0);
        v.set("generation_id", active);
        v.set("model", model_name);
        {
            std::lock_guard<std::mutex> lk(info_mu);
            v.set("device", device);
        }
        v.set("profile", opt.profile.empty() ? std::string("custom") : opt.profile);
        HostRamInfo ram{};
        if (opt.ram_probe) {
            // The injectable probe supplies only the aggregate. Do not mix
            // synthetic headroom with unrelated machine page counts.
            std::string error;
            if (opt.ram_probe(&ram.available_bytes, &error)) ram.free_unused_bytes = ram.available_bytes;
            else ram = {};
        } else {
            host_ram_info(&ram, nullptr);
        }
        v.set("host_available_ram_bytes", ram.available_bytes);
        v.set("host_free_unused_bytes", ram.free_unused_bytes);
        v.set("host_reclaimable_bytes", ram.speculative_bytes + ram.inactive_bytes);
        v.set("spec_cache_bytes", s_spec_bytes.load());
        prefix_stats.report(v, "prefix_snap");
        turn_stats.report(v, "turn_snap");
        v.set("turn_snap_max_tokens", uint64_t(opt.turn_snap_max_tokens));
        v.set("turn_snap_max_host_bytes", opt.turn_snap_max_host_bytes);
        v.set("gpu_resident_bytes", s_gpu.load());
        v.set("max_gpu_bytes", opt.engine.max_gpu_bytes);
        v.set("min_free_ram_bytes", opt.engine.min_free_ram_bytes);
        v.set("engram_rows_read", s_rows.load());
        v.set("engram_bytes_read", s_bytes.load());
        v.set("engram_cache_hits", s_cache_hits.load());
        v.set("engram_cache_misses", s_cache_misses.load());
        v.set("engram_cache_bytes", s_cache_bytes.load());
        // Engram table format and source (--ple-gguf); "none" / false unloaded.
        const bool ld = s_loaded.load();
        v.set("engram_type", ld ? std::string(ggml_type_name(static_cast<GGMLType>(s_engram_type.load())))
                                : std::string("none"));
        v.set("ple_external", ld && s_ple_external.load());
        v.set("n_past", s_n_past.load());
        v.set("max_ctx", opt.engine.max_ctx);
        v.set("kv_cache", kv_cache_type_name(opt.engine.kv_cache));
        v.set("max_tokens", opt.max_tokens);
        v.set("idle_unload_sec", opt.idle_unload_sec);
        v.set("idle_seconds", active != 0 ? 0.0 : round3(idle_seconds()));
        v.set("lazy_load", opt.lazy_load);
        v.set("last_prefill_tps", round3(s_prefill_tps.load()));
        v.set("last_decode_tps", round3(s_decode_tps.load()));
        // Speculative decoding counters since start (0 when disabled).
        const uint64_t sd = s_spec_drafted.load(), sa = s_spec_accepted.load();
        v.set("spec_ngram", spec.ngram);
        v.set("spec_mtp", spec.mtp);
        v.set("spec_adaptive_ngram", spec.adaptive_ngram);
        v.set("spec_cost_adaptive", spec.cost_adaptive);
        v.set("spec_drafted", sd);
        v.set("spec_accepted", sa);
        v.set("spec_accept_rate", sd ? round3(100.0 * static_cast<double>(sa) / static_cast<double>(sd)) : 0.0);
        v.set("bind", "127.0.0.1");
        v.set("port", static_cast<unsigned>(port.load()));
        return v;
    }

    // ---- generation -------------------------------------------------------
    struct GenResult {
        int32_t last = -1;
        uint32_t prompt_tokens = 0;      // whole prompt (cached tokens included)
        uint32_t cached_tokens = 0;      // prompt tokens already in the engine (prefix reuse)
        uint32_t prefilled = 0;          // prompt tokens forwarded by this request
        uint64_t completion_tokens = 0;  // sampled non-stop tokens
        uint64_t fed = 0;                // decode forwards
        std::vector<int32_t> fed_ids;    // the tokens of those decode forwards, in order
        double prefill_s = 0, decode_s = 0;
        const char* finish = "length";   // stop | length | cancelled | disconnected
    };

    bool is_stop(int32_t id) const { return std::find(stops.begin(), stops.end(), id) != stops.end(); }

    // gen_mu held. Mirrors the CLI Generator::run loop token for token so the
    // server reproduces in-process / CLI greedy output byte for byte. `sink`
    // returns false once the client is gone.
    bool generate(const std::vector<int32_t>& ids, uint32_t max_tokens, const SamplerParams& sp, uint64_t gen_id,
                  const std::function<bool(const std::string&)>& sink, GenResult* res, std::string* err,
                  const Prefill& pf = Prefill()) {
        Sampler sampler(sp);
        res->last = -1;
        res->prompt_tokens = static_cast<uint32_t>(ids.size());
        res->cached_tokens = static_cast<uint32_t>(std::min(pf.skip, ids.size()));
        res->prefilled = res->prompt_tokens - res->cached_tokens;
        res->fed_ids.clear();
        std::vector<float> logits;
        const auto t0 = Clock::now();
        const std::span<const int32_t> all(ids);
        size_t from = res->cached_tokens;
        if (from >= all.size()) {
            *err = "internal: nothing to prefill";
            return false;
        }
        bool interrupted = false;
        auto cancel_check = [&] {
            if (opt.on_prefill_step) opt.on_prefill_step();
            interrupted = is_cancelled(gen_id);
            return interrupted;
        };
        auto cancel_prefill = [&] {
            res->finish = "cancelled";
            res->prefilled = 0;
            invalidate_reuse(false);
            conv = Conv();
            return eng.reset_state(err);
        };
        for (const auto& [split, cb] : pf.splits) {
            if (split > from && split < all.size()) {
                if (!eng.forward_state(all.subspan(from, split - from), err, cancel_check)) {
                    return interrupted && cancel_prefill();
                }
                if (is_cancelled(gen_id)) return cancel_prefill();
                if (cb) cb();
                from = split;
            }
        }
        if (!eng.forward(all.subspan(from), &logits, err, false, cancel_check)) {
            return interrupted && cancel_prefill();
        }
        if (is_cancelled(gen_id)) return cancel_prefill();
        res->prefill_s = secs_since(t0);
        Utf8Stream utf8;
        bool gone = false;
        const auto t1 = Clock::now();
        // Speculative path (identical token stream / engine state); the
        // force_token test hook keeps the plain loop.
        const bool spec_on = spec.enabled() && !opt.force_token;
        if (spec_on) {
            uint64_t req_spec_rng = sp.seed ^ 0xD1B54A32D192ED03ull;
            ng->reset();
            ng->observe(conv.ngram_ring);
            ng->observe(all);
            auto on_token = [&](int32_t id, uint32_t i, uint32_t np) -> SpecAction {
                if (is_cancelled(gen_id)) {
                    res->finish = "cancelled";
                    return SpecAction::Stop;
                }
                res->last = id;
                if (is_stop(id)) {
                    res->finish = "stop";
                    return SpecAction::Stop;
                }
                ++res->completion_tokens;
                std::string piece;
                if (!tok->decode_piece(id, &piece, err)) return SpecAction::Error;
                const std::string out = utf8.push(piece);
                if (!out.empty() && !sink(out)) {
                    gone = true;
                    res->finish = "disconnected";
                    return SpecAction::Stop;
                }
                if (opt.on_token_step) opt.on_token_step(i);
                if (is_cancelled(gen_id)) {
                    res->finish = "cancelled";
                    return SpecAction::Stop;
                }
                if (i + 1 == max_tokens || np >= eng.max_ctx()) {
                    res->finish = "length";
                    return SpecAction::Stop;
                }
                ++res->fed;
                res->fed_ids.push_back(id);
                res->last = -1;
                return SpecAction::Continue;
            };
            SpecStats st;
            const bool ok = spec_decode(eng, sampler, *ng, spec, &req_spec_rng, &logits, max_tokens, on_token, &st, err);
            s_spec_drafted.fetch_add(st.drafted);
            s_spec_accepted.fetch_add(st.accepted);
            if (!ok) return false;
        }
        for (uint32_t i = 0; !spec_on && i < max_tokens; ++i) {
            int32_t id = sampler.sample(logits, err);
            if (id < 0) return false;
            if (opt.force_token) {
                const int32_t forced = opt.force_token(i);
                if (forced >= 0) id = forced;
            }
            if (is_cancelled(gen_id)) {
                res->finish = "cancelled";
                break;
            }
            res->last = id;
            if (is_stop(id)) {
                res->finish = "stop";
                break;
            }
            ++res->completion_tokens;
            std::string piece;
            if (!tok->decode_piece(id, &piece, err)) return false;
            const std::string out = utf8.push(piece);
            if (!out.empty() && !sink(out)) {
                gone = true;
                res->finish = "disconnected";
                break;
            }
            if (opt.on_token_step) opt.on_token_step(i);
            if (is_cancelled(gen_id)) {
                res->finish = "cancelled";
                break;
            }
            if (i + 1 == max_tokens || eng.n_past() >= eng.max_ctx()) {
                res->finish = "length";
                break;
            }
            const int32_t one[1] = {id};
            if (!eng.forward(one, &logits, err)) return false;
            ++res->fed;
            res->fed_ids.push_back(id);
            res->last = -1;
        }
        if (!gone) {
            const std::string tail = utf8.finish();
            if (!tail.empty() && !sink(tail)) res->finish = "disconnected";
        }
        res->decode_s = secs_since(t1);
        const double ptps = res->prefill_s > 0 ? res->prefilled / res->prefill_s : 0.0;
        const double dtps = res->decode_s > 0 ? static_cast<double>(res->fed) / res->decode_s : 0.0;
        s_prefill_tps.store(ptps);
        s_decode_tps.store(dtps);
        return true;
    }

    void log_rates(const char* what, const GenResult& r) {
        char buf[512];
        // Counters only (never content): engram cache hits / misses are 0
        // unless --engram-cache-mb opted in.
        std::snprintf(buf, sizeof(buf),
                      "%s: prefill %u tok in %.3f s (%.2f tok/s) | cached %u | decode %llu tok in %.3f s (%.2f tok/s) | "
                      "ctx %u/%u | gpu resident %.1f MB | engram rows %llu | engram cache %llu hit / %llu miss | "
                      "finish %s",
                      what, r.prefilled, r.prefill_s, s_prefill_tps.load(), r.cached_tokens,
                      static_cast<unsigned long long>(r.fed), r.decode_s, s_decode_tps.load(), eng.n_past(),
                      eng.max_ctx(), static_cast<double>(eng.allocated_bytes()) / 1048576.0,
                      static_cast<unsigned long long>(eng.engram_rows_read()),
                      static_cast<unsigned long long>(eng.engram_cache_hits()),
                      static_cast<unsigned long long>(eng.engram_cache_misses()), r.finish);
        log(buf);
    }

    // Any explicit request controls override the server default as a group.
    bool chat_options(const Value& body, ChatFormatOptions* fmt, std::string* err) const {
        std::optional<bool> enabled;
        for (const char* key : {"think", "enable_thinking"}) {
            if (const auto* v = body.find(key); v && !v->is_null()) {
                if (!v->is_bool()) {
                    *err = std::string(key) + " must be a boolean";
                    return false;
                }
                if (enabled && *enabled != v->as_bool()) {
                    *err = "conflict thinking settings: think and enable_thinking disagree";
                    return false;
                }
                enabled = v->as_bool();
            }
        }
        auto effort = ReasoningEffort::Unspecified;
        if (const auto* v = body.find("reasoning_effort"); v && !v->is_null()) {
            if (!v->is_string() || !parse_reasoning_effort(v->as_string(), &effort)) {
                *err = "reasoning_effort must be off, low, high or xhigh";
                return false;
            }
        } else if (!enabled) {
            effort = opt.reasoning_effort;
        }
        return opt_bool(body, "preserve_thinking", &fmt->preserve_thinking, err) &&
               resolve_reasoning_effort(enabled, effort, &fmt->reasoning_effort, err);
    }

    bool encode_fresh(const std::string& system, const std::string& msg, const ChatFormatOptions& fmt,
                      std::vector<int32_t>* ids, std::string* err) {
        std::vector<ChatMessage> msgs;
        if (!system.empty()) msgs.push_back({"system", system});
        msgs.push_back({"user", msg});
        std::vector<EncodeSegment> segs;
        return format_chat_segments(msgs, {}, fmt, &segs, err) && encode_chat_segments(*tok, segs, ids, err);
    }

    bool encode_continue(const std::string& msg, ReasoningEffort effort, std::vector<int32_t>* ids, std::string* err) {
        std::vector<EncodeSegment> segs;
        if (!format_chat_turn_continuation_segments(msg, effort, conv.last < 0 || conv.last != im_end, &segs, err) ||
            !encode_chat_segments(*tok, segs, ids, err)) return false;
        if (conv.last >= 0) ids->insert(ids->begin(), conv.last);
        return true;
    }

    void api_chat(int fd, const Value& body) {
        std::string err;
        const Value* m = body.find("message");
        if (!m || !m->is_string() || m->as_string().empty()) return send_error(fd, 400, "'message' must be a non-empty string");
        const std::string& message = m->as_string();
        std::string system = opt.system;
        if (const Value* s = body.find("system"); s && !s->is_null()) {
            if (!s->is_string()) return send_error(fd, 400, "'system' must be a string");
            system = s->as_string();
        }
        ChatFormatOptions fmt;
        bool reset = false;
        uint64_t max_tokens = opt.max_tokens;
        SamplerParams sp;
        if (!chat_options(body, &fmt, &err) || !opt_bool(body, "reset", &reset, &err) ||
            !opt_u64(body, "max_tokens", 1u << 24, &max_tokens, &err) || !parse_sampling(body, opt.sampling, &sp, &err)) {
            return send_error(fd, 400, err);
        }

        std::unique_lock<std::mutex> g(gen_mu, std::try_to_lock);
        if (!g.owns_lock()) return send_error(fd, 409, "a generation is already in progress");
        BusyScope busy(*this);
        const bool reloaded = !eng.loaded();
        if (reloaded && !ensure_loaded(&err)) return send_error(fd, 503, "model load refused: " + err);
        // /api/chat owns the engine sequence from here on: the OpenAI
        // endpoint can no longer extend it in place (its static system prefix
        // snapshot stays valid; turn_snap is cleared).
        invalidate_reuse(false);
        turn_snap.clear();

        // Switching to a different non-off effort requires rebuilding the
        // leading "Reasoning effort is set to <level>." system turn. A turn
        // with effort == Off (including Continue / Handoff) suppresses
        // thinking in place via a closed <think></think> header without
        // wiping the active conversation or overwriting conv.effort.
        const bool effort_reset =
            !conv.fresh && fmt.reasoning_effort != ReasoningEffort::Off && conv.effort != fmt.reasoning_effort;
        if (reset || conv.fresh || conv.system != system || effort_reset) {
            if (!eng.reset_state(&err)) return send_error(fd, 500, "reset failed: " + err);
            conv = Conv();
            conv.system = system;
            conv.effort = fmt.reasoning_effort;
        }
        std::vector<int32_t> ids;
        if (!(conv.fresh ? encode_fresh(system, message, fmt, &ids, &err)
                         : encode_continue(message, fmt.reasoning_effort, &ids, &err))) {
            return send_error(fd, 400, "encode failed: " + err);
        }
        bool auto_reset = false;
        if (static_cast<uint64_t>(eng.n_past()) + ids.size() + 1 > eng.max_ctx()) {
            if (!conv.fresh) {
                if (!eng.reset_state(&err)) return send_error(fd, 500, "reset failed: " + err);
                conv = Conv();
                conv.system = system;
                conv.effort = fmt.reasoning_effort;
                auto_reset = true;
                log("chat: context full; conversation reset and turn retried");
                if (!encode_fresh(system, message, fmt, &ids, &err)) return send_error(fd, 400, "encode failed: " + err);
            }
            if (ids.size() + 1 > eng.max_ctx()) {
                update_snapshot();
                return send_error(fd, 400, "message (" + std::to_string(ids.size()) + " tokens) exceeds max_ctx (" +
                                               std::to_string(eng.max_ctx()) + ")");
            }
        }
        const uint32_t room = eng.max_ctx() - eng.n_past() - static_cast<uint32_t>(ids.size());
        const uint32_t budget = std::min<uint32_t>(static_cast<uint32_t>(max_tokens), room);

        static const std::string kSseHead = response_head(200, "text/event-stream; charset=utf-8", std::nullopt,
                                                          "X-Accel-Buffering: no\r\n");
        bool alive = send_all(fd, kSseHead);
        if (!alive) return;  // nothing generated; conversation state untouched
        Value st = Value::object();
        st.set("state", "prefill");
        st.set("prompt_tokens", static_cast<uint64_t>(ids.size()));
        st.set("n_past", eng.n_past());
        st.set("max_ctx", eng.max_ctx());
        st.set("auto_reset", auto_reset);
        st.set("reloaded", reloaded);
        alive = send_all(fd, sse_event("status", st));

        GenResult res;
        auto sink = [&](const std::string& text) {
            if (!alive) return false;
            Value t = Value::object();
            t.set("text", text);  // JSON-safe: invalid UTF-8 bytes appear as U+FFFD
            // Lossless bytes whenever the sanitized text differs from what the
            // model produced, so clients can reproduce the exact byte stream.
            if (!json::is_valid_utf8(text)) t.set("raw_hex", to_hex(text));
            alive = send_all(fd, sse_event("token", t));
            return alive;
        };
        if (!generate(ids, budget, sp, busy.gen_id, sink, &res, &err)) {
            std::string rerr;
            if (!eng.reset_state(&rerr)) unload_locked("engine reset failed after a generation error");
            conv = Conv();
            log("chat: generation failed (" + err + "); conversation reset");
            if (alive) {
                Value e = Value::object();
                e.set("error", "generation failed: " + err);
                send_all(fd, sse_event("error", e));
            }
            return;
        }
        if (res.prefilled != 0) {
            if (conv.fresh) conv.effort = fmt.reasoning_effort;
            conv.fresh = false;
            conv.last = res.last;
            conv.system = system;
            if (spec.enabled()) {
                conv.remember(ids);
                conv.remember(res.fed_ids);
            }
        }
        update_snapshot();
        log_rates("chat", res);
        if (alive) {
            Value d = Value::object();
            d.set("finish", res.finish);
            d.set("prompt_tokens", res.prompt_tokens);
            d.set("completion_tokens", res.completion_tokens);
            d.set("prefill_tps", round3(s_prefill_tps.load()));
            d.set("decode_tps", round3(s_decode_tps.load()));
            d.set("n_past", eng.n_past());
            d.set("max_ctx", eng.max_ctx());
            d.set("auto_reset", auto_reset);
            d.set("gpu_resident_bytes", eng.allocated_bytes());
            d.set("engram_rows_read", eng.engram_rows_read());
            d.set("engram_bytes_read", eng.engram_bytes_read());
            send_all(fd, sse_event("done", d));
        }
    }

    // Parses one OpenAI message (fails closed with a client-facing message).
    static bool parse_message(const Value& mv, ChatMessage* m, std::string* err) {
        const Value* role = mv.find("role");
        if (!role || !role->is_string()) {
            *err = "each message needs a string 'role'";
            return false;
        }
        const std::string& r = role->as_string();
        if (r != "system" && r != "developer" && r != "user" && r != "assistant" && r != "tool") {
            *err = "message role must be system, developer, user, assistant or tool";
            return false;
        }
        m->role = r == "developer" ? "system" : r;
        if (r == "assistant") {
            const auto* reasoning = mv.find("reasoning_content");
            if (!reasoning) reasoning = mv.find("reasoning");
            if (reasoning && !reasoning->is_null()) {
                if (!reasoning->is_string()) {
                    *err = "assistant reasoning must be a string";
                    return false;
                }
                m->reasoning_content = reasoning->as_string();
            }
        }
        if (const Value* tcs = mv.find("tool_calls"); tcs && !tcs->is_null()) {
            if (r != "assistant") {
                *err = "'tool_calls' is only valid on assistant messages";
                return false;
            }
            if (!tcs->is_array()) {
                *err = "'tool_calls' must be an array";
                return false;
            }
            for (const Value& tc : tcs->as_array()) {
                const Value* type = tc.find("type");
                const Value* fn = tc.find("function");
                const Value* name = fn ? fn->find("name") : nullptr;
                if ((type && (!type->is_string() || type->as_string() != "function")) || !fn || !fn->is_object() ||
                    !name || !name->is_string() || name->as_string().empty()) {
                    *err = "each tool call must be {\"type\": \"function\", \"function\": {\"name\": ..., \"arguments\": ...}}";
                    return false;
                }
                ToolCall call;
                call.name = name->as_string();
                if (const Value* id = tc.find("id"); id && !id->is_null()) {
                    if (!id->is_string()) {
                        *err = "tool call 'id' must be a string";
                        return false;
                    }
                    call.id = id->as_string();
                }
                const Value* args = fn->find("arguments");
                if (!args || args->is_null()) {
                    call.arguments = "{}";
                } else if (args->is_string()) {
                    call.arguments = args->as_string();  // formatter validates objects and arrays
                } else if (args->is_object() || args->is_array()) {
                    call.arguments = json::serialize(*args);
                } else {
                    *err = "tool call 'arguments' must be a JSON string";
                    return false;
                }
                m->tool_calls.push_back(std::move(call));
            }
        }
        const Value* content = mv.find("content");
        if (content && content->is_string()) {
            m->content = content->as_string();
        } else if (content && content->is_array()) {
            for (const Value& part : content->as_array()) {
                const Value* type = part.find("type");
                const Value* pt = part.find("text");
                if (!type || !type->is_string() || type->as_string() != "text" || !pt || !pt->is_string()) {
                    *err = "only text content parts are supported";
                    return false;
                }
                m->content_parts.push_back(pt->as_string());
            }
        } else if ((!content || content->is_null()) && !m->tool_calls.empty()) {
            m->content.clear();  // assistant tool-call turn without text
        } else {
            *err = "message 'content' must be a string or an array of text parts";
            return false;
        }
        if (r == "tool") {
            for (const char* key : {mv.find("tool_call_id") ? "tool_call_id" : "id", "name"}) {
                if (const Value* v = mv.find(key); v && !v->is_null()) {
                    if (!v->is_string()) {
                        *err = std::string("tool message '") + key + "' must be a string";
                        return false;
                    }
                    (key[0] == 'n' ? m->name : m->tool_call_id) = v->as_string();
                }
            }
        }
        return true;
    }

    // Only trusted role headers delimit checkpoints. Use cumulative token
    // offsets from the same encode pass as inference, including the tools.
    static size_t leading_system_tokens(const std::vector<EncodeSegment>& segs, const std::vector<size_t>& ends) {
        for (size_t i = 1; i < segs.size(); ++i) {
            if (segs[i].allow_special && segs[i].text.starts_with("<|im_start|>") &&
                segs[i].text != "<|im_start|>system\n") return ends[i - 1];
        }
        return 0;
    }

    static size_t prompt_body_tokens(const std::vector<EncodeSegment>& segs, const std::vector<size_t>& ends) {
        for (size_t i = segs.size(); i > 1; --i) {
            if (segs[i - 1].allow_special && segs[i - 1].text == "<|im_start|>assistant\n") return ends[i - 2];
        }
        return 0;
    }

    bool snapshot_fits(const char* what, uint64_t cap, SnapshotStats& stats, std::string* reason = nullptr) {
        const uint64_t bytes = eng.snapshot_bytes();
        if (!bytes) return false;
        if (bytes > cap) {
            ++stats.skips_cap;
            if (reason) *reason = "cap";
            return false;
        }
        std::string err;
        if (!eng.context().check_host_ram_floor(bytes, what, &err)) {
            ++stats.skips_ram;
            if (reason) *reason = "ram";
            return false;
        }
        return true;
    }

    // Local OpenAI-compatible endpoint: stateless semantics (every reply
    // equals a fresh prefill of the whole prompt), with exact-prefix KV / GDN
    // reuse underneath.
    struct CompletionInput {
        bool stream = false, tools_mode = false, include_usage = false;
        ChatFormatOptions fmt;
        uint64_t max_tokens = 0;
        SamplerParams sp;
        std::vector<EncodeSegment> segs;
    };

    bool render_completion(const Value& body, CompletionInput& input, std::string& err) {
        auto& [stream, tools_mode, include_usage, fmt, max_tokens, sp, segs] = input;
        std::vector<ChatMessage> msgs;
        ToolRequest tr;
        max_tokens = opt.max_tokens;
        auto invalid = [&](const std::string& reason) {
            err = reason;
            return false;
        };
        const Value* msgs_v = body.find("messages");
        if (!msgs_v || !msgs_v->is_array() || msgs_v->size() == 0) {
            return invalid("'messages' must be a non-empty array");
        }
        std::unordered_set<std::string> pending;
        size_t remaining = 0;
        for (const Value& mv : msgs_v->as_array()) {
            ChatMessage m;
            if (!parse_message(mv, &m, &err)) return false;
            if (m.role == "tool") {
                if (!remaining || (!pending.empty() && !pending.erase(m.tool_call_id))) {
                    return invalid("unexpected or duplicate tool_call_id");
                }
                --remaining;
            } else {
                if (remaining) return invalid("missing tool response");
                remaining = m.tool_calls.size();
                for (const auto& call : m.tool_calls) {
                    if (!call.id.empty() && !pending.insert(call.id).second) {
                        return invalid("duplicate tool call id");
                    }
                }
                if (!pending.empty() && pending.size() != remaining) {
                    return invalid("tool calls must either all supply ids or all omit them");
                }
            }
            msgs.push_back(std::move(m));
        }
        if (remaining) return invalid("missing tool response");
        if (!parse_tools(body, &tr, &err)) return false;
        tools_mode = !tr.active.empty();
        if (!opt_bool(body, "stream", &stream, &err) || !chat_options(body, &fmt, &err) ||
            !opt_u64(body, "max_tokens", 1u << 24, &max_tokens, &err) || !parse_sampling(body, opt.sampling, &sp, &err)) {
            return false;
        }
        if (const Value* so = body.find("stream_options"); so && !so->is_null()) {
            if (!so->is_object() || !opt_bool(*so, "include_usage", &include_usage, &err)) {
                return invalid(err.empty() ? std::string("'stream_options' must be an object") : err);
            }
        }

        return format_chat_segments(msgs, tr.active, fmt, &segs, &err);
    }

    void api_tokenize(int fd, const Value& body) {
        CompletionInput input;
        std::string err;
        if (const auto* raw = body.find("text")) {
            if (!raw->is_string() || body.find("messages") || body.find("tools")) {
                return send_error(fd, 400, "expected text or messages");
            }
            if (!chat_options(body, &input.fmt, &err)) return send_error(fd, 400, err);
            input.segs.push_back({raw->as_string(), true});  // explicit raw text, like CLI --raw
        } else if (!render_completion(body, input, err)) {
            return send_error(fd, 400, err);
        }
        std::unique_lock<std::mutex> g(gen_mu, std::try_to_lock);
        if (!g.owns_lock()) return send_error(fd, 409, "a generation is in progress");
        if (!tok) {
            GGUFModel metadata;
            auto t = std::make_unique<Tokenizer>();
            if (!metadata.open(opt.model_path, &err) || !t->load(metadata, &err)) {
                return send_error(fd, 503, "tokenizer load failed");
            }
            tok = std::move(t);
        }
        std::vector<int32_t> ids;
        if (!encode_chat_segments(*tok, input.segs, &ids, &err)) return send_error(fd, 400, "encode failed: " + err);
        const uint32_t n = static_cast<uint32_t>(ids.size());
        const uint64_t est = eng.estimate_snapshot_bytes(n), cap = opt.turn_snap_max_host_bytes;
        g.unlock();
        Value v = Value::object();
        v.set("ok", true);
        v.set("tokens", n);
        v.set("max_ctx", opt.engine.max_ctx);
        v.set("turn_snap_estimated_bytes", est);
        v.set("turn_snap_max_tokens", uint64_t(opt.turn_snap_max_tokens));
        v.set("turn_snap_max_host_bytes", cap);
        v.set("turn_snap_eligible", cap > 0 && n >= kPrefixMinTokens && n <= opt.turn_snap_max_tokens && est <= cap);
        send_json(fd, 200, v);
    }

    void api_completions(int fd, const Value& body) {
        std::string err;
        CompletionInput input;
        if (!render_completion(body, input, err)) return send_error(fd, 400, err);
        const auto& [stream, tools_mode, include_usage, fmt, max_tokens, sp, segs] = input;
        const bool think = fmt.reasoning_effort != ReasoningEffort::Off;
        std::unique_lock<std::mutex> g(gen_mu, std::try_to_lock);
        if (!g.owns_lock()) return send_error(fd, 409, "a generation is already in progress");
        BusyScope busy(*this);
        if (!eng.loaded() && !ensure_loaded(&err)) return send_error(fd, 503, "model load refused: " + err);
        std::vector<int32_t> ids;
        std::vector<size_t> ends;
        if (!encode_chat_segments(*tok, segs, &ids, &err, &ends)) return send_error(fd, 400, "encode failed: " + err);
        if (ids.empty() || ids.size() + 1 > eng.max_ctx()) {
            return send_error(fd, 400, "prompt (" + std::to_string(ids.size()) + " tokens) exceeds max_ctx (" +
                                           std::to_string(eng.max_ctx()) + ")");
        }

        conv = Conv();  // Only a valid request takes over the chat sequence.
        // Prefix reuse. The reply always equals a fresh prefill of `ids`:
        // only tokens whose exact sequence is already in the engine (or in a
        // host-RAM snapshot) are skipped.
        Prefill pf;
        std::string snapshot_status = "full_prefill", turn_reason = "ineligible";
        bool turn_saved = false;
        size_t sys_split = 0;
        const size_t turn_end = prompt_body_tokens(segs, ends);
        if (!live_ids.empty() && eng.n_past() == live_ids.size() && ids.size() > live_ids.size() &&
            std::equal(live_ids.begin(), live_ids.end(), ids.begin())) {
            snapshot_status = "live_extend";
            pf.skip = live_ids.size();  // Fast Path 1: exact append-only extension
        } else {
            invalidate_reuse(false);
            // Fast Path 2: longest matching host-RAM snapshot (turn_snap for
            // multi-turn extensions where turn_end strictly grows, prefix_snap
            // for system+tools across tasks).
            auto try_snap = [&](PrefixSnap& s, const char* label, bool require_longer_body) -> bool {
                const size_t n = s.tokens.size();
                const bool len_ok = require_longer_body ? (turn_end > n) : (ids.size() > n);
                if (!s.valid() || !len_ok || !std::equal(s.tokens.begin(), s.tokens.end(), ids.begin())) {
                    return false;
                }
                std::string rerr;
                if (eng.restore_snapshot(s.snap, &rerr)) {
                    const bool turn = &s == &turn_snap;
                    ++(turn ? turn_stats : prefix_stats).hits;
                    snapshot_status = turn ? "turn_snap_hit" : "prefix_snap_hit";
                    pf.skip = n;
                    return true;
                }
                log(std::string("completions: ") + label + " restore refused (" + rerr + "); full prefill");
                s.clear();
                return false;
            };
            const bool turn_longer = turn_snap.valid() &&
                                     (!prefix_snap.valid() || turn_snap.tokens.size() >= prefix_snap.tokens.size());
            if (turn_longer) {
                if (!try_snap(turn_snap, "turn snapshot", true)) try_snap(prefix_snap, "prefix snapshot", false);
            } else {
                if (!try_snap(prefix_snap, "prefix snapshot", false)) try_snap(turn_snap, "turn snapshot", true);
            }
            if (pf.skip == 0) {
                if (!eng.reset_state(&err)) return send_error(fd, 500, "reset failed: " + err);
                const size_t sys = leading_system_tokens(segs, ends);
                if (sys >= kPrefixMinTokens && sys <= kPrefixMaxTokens && sys < ids.size()) {
                    sys_split = sys;
                    pf.splits.emplace_back(sys, [this, &ids, sys] {
                        if (!snapshot_fits("prefix snapshot", opt.prefix_snap_max_host_bytes, prefix_stats)) return;
                        prefix_snap.clear();  // single slot: drop the old one before copying the new one
                        EngineSnapshot next_snap;
                        std::string serr;
                        if (!eng.save_snapshot(&next_snap, &serr)) {
                            log("completions: prefix snapshot skipped (" + serr + ")");
                            return;
                        }
                        if (opt.prefix_snap_max_host_bytes > 0 &&
                            next_snap.host_bytes() > opt.prefix_snap_max_host_bytes) {
                            ++prefix_stats.skips_cap;
                            log("completions: prefix snapshot skipped (exceeds host byte cap)");
                            return;
                        }
                        prefix_snap.snap = std::move(next_snap);
                        prefix_snap.tokens.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(sys));
                        char buf[160];
                        std::snprintf(buf, sizeof(buf), "completions: prefix snapshot %zu tok (%.1f MB host RAM)", sys,
                                      static_cast<double>(prefix_snap.snap.host_bytes()) / 1048576.0);
                        log(buf);
                    });
                }
            }
        }
        // Pre-assistant-boundary checkpoint for multi-turn / tool loops (so
        // tool_call re-serialization and <think> stripping never force full
        // re-prefill). Pre-checks exact byte size against both the byte cap
        // and min_free_ram_bytes headroom BEFORE allocating any host memory.
        if (opt.turn_snap_max_host_bytes > 0 && turn_end >= kPrefixMinTokens && turn_end <= opt.turn_snap_max_tokens &&
            turn_end > pf.skip && turn_end > sys_split && turn_end < ids.size()) {
            if (eng.estimate_snapshot_bytes(static_cast<uint32_t>(turn_end)) > opt.turn_snap_max_host_bytes) {
                ++turn_stats.skips_cap;
                turn_reason = "cap";
            } else {
                pf.splits.emplace_back(turn_end, [this, &ids, turn_end, &turn_reason, &turn_saved] {
                    if (!snapshot_fits("turn snapshot", opt.turn_snap_max_host_bytes, turn_stats, &turn_reason)) return;
                    EngineSnapshot next_snap;
                    std::string serr;
                    if (!eng.save_snapshot(&next_snap, &serr)) return;
                    if (next_snap.host_bytes() > opt.turn_snap_max_host_bytes) {
                        ++turn_stats.skips_cap;
                        turn_reason = "cap";
                        return;
                    }
                    turn_saved = true;
                    turn_reason = "none";
                    turn_snap.snap = std::move(next_snap);
                    turn_snap.tokens.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(turn_end));
                });
            }
        }

        const uint32_t budget =
            std::min<uint32_t>(static_cast<uint32_t>(max_tokens), eng.max_ctx() - static_cast<uint32_t>(ids.size()));
        const uint64_t seq = ++completion_seq;
        const std::string id = "chatcmpl-q4m-" + std::to_string(seq);
        const uint64_t created = static_cast<uint64_t>(std::time(nullptr));

        auto chunk = [&](const Value& delta, const Value& finish) {
            Value c = Value::object();
            c.set("id", id);
            c.set("object", "chat.completion.chunk");
            c.set("created", created);
            c.set("model", model_name);
            Value choice = Value::object();
            choice.set("index", 0);
            choice.set("delta", delta);
            choice.set("finish_reason", finish);
            Value choices = Value::array();
            choices.push(choice);
            c.set("choices", choices);
            return sse_data(c);
        };
        auto tool_call_json = [&](const ToolCall& tc, size_t i) {
            Value fn = Value::object();
            fn.set("name", tc.name);
            fn.set("arguments", tc.arguments);
            Value v = Value::object();
            v.set("id", "call_q4m_" + std::to_string(seq) + "_" + std::to_string(i));
            v.set("type", "function");
            v.set("function", fn);
            return v;
        };

        bool alive = true;
        std::string content;
        if (stream) {
            alive = send_all(fd, response_head(200, "text/event-stream; charset=utf-8", std::nullopt,
                                               "X-Accel-Buffering: no\r\n"));
            Value d = Value::object();
            d.set("role", "assistant");
            d.set("content", "");
            if (alive) alive = send_all(fd, chunk(d, nullptr));
            if (!alive) return;
        }
        GenResult res;
        ToolStreamer splitter(think, tools_mode);
        std::vector<ToolStreamer::Delta> deltas;
        auto send_deltas = [&]() {
            for (const ToolStreamer::Delta& dl : deltas) {
                if (!alive) break;
                Value d = Value::object();
                d.set(dl.reasoning ? "reasoning_content" : "content", dl.text);
                alive = send_all(fd, chunk(d, nullptr));
            }
            deltas.clear();
            return alive;
        };
        auto sink = [&](const std::string& piece) {
            if (!stream) {
                content += piece;
                return true;
            }
            if (!alive) return false;
            if (tools_mode || think) {
                splitter.push(piece, &deltas);
                return send_deltas();
            }
            Value d = Value::object();
            d.set("content", piece);
            alive = send_all(fd, chunk(d, nullptr));
            return alive;
        };
        if (!generate(ids, budget, sp, busy.gen_id, sink, &res, &err, pf)) {
            invalidate_reuse(false);
            turn_snap.clear();
            std::string rerr;
            if (!eng.reset_state(&rerr)) unload_locked("engine reset failed after a generation error");
            log("completions: generation failed (" + err + ")");
            if (!stream) return send_error(fd, 500, "generation failed: " + err);
            if (alive) {
                Value e = Value::object();
                Value inner = Value::object();
                inner.set("message", "generation failed: " + err);
                e.set("error", inner);
                send_all(fd, sse_data(e) + "data: [DONE]\n\n");
            }
            return;
        }
        // An interrupted prefill has already reset the engine.
        if (res.prefilled && eng.n_past() == ids.size() + res.fed_ids.size()) {
            live_ids = ids;
            live_ids.insert(live_ids.end(), res.fed_ids.begin(), res.fed_ids.end());
        } else {
            invalidate_reuse(false);
        }
        update_snapshot();
        log_rates("completions", res);
        const char* finish = res.finish;
        const bool parse_calls = tools_mode && std::strcmp(res.finish, "stop") == 0;
        Value usage = Value::object();
        usage.set("prompt_tokens", res.prompt_tokens);
        usage.set("completion_tokens", res.completion_tokens);
        usage.set("total_tokens", static_cast<uint64_t>(res.prompt_tokens) + res.completion_tokens);
        Value details = Value::object();
        details.set("cached_tokens", res.cached_tokens);
        details.set("snapshot_status", snapshot_status);
        details.set("turn_snap_saved", turn_saved);
        details.set("turn_snap_skip_reason", turn_reason);
        usage.set("prompt_tokens_details", details);
        if (stream) {
            if (!alive) return;
            if (tools_mode || think) {
                if (splitter.buffering()) {
                    std::vector<ToolCall> calls;
                    const std::string rest = parse_calls ? trim_blank_lines(extract_tool_calls(splitter.tail(), &calls))
                                                         : splitter.tail();
                    if (!rest.empty()) {
                        Value d = Value::object();
                        d.set("content", rest);
                        alive = send_all(fd, chunk(d, nullptr));
                    }
                    for (size_t i = 0; i < calls.size() && alive; ++i) {
                        Value call = tool_call_json(calls[i], i);
                        call.set("index", static_cast<uint64_t>(i));
                        Value arr = Value::array();
                        arr.push(call);
                        Value d = Value::object();
                        d.set("tool_calls", arr);
                        alive = send_all(fd, chunk(d, nullptr));
                    }
                    if (!calls.empty()) finish = "tool_calls";
                } else {
                    splitter.finish(&deltas);
                    send_deltas();
                }
                if (!alive) return;
            }
            std::string tail = chunk(Value::object(), finish);
            if (include_usage) {
                Value c = Value::object();
                c.set("id", id);
                c.set("object", "chat.completion.chunk");
                c.set("created", created);
                c.set("model", model_name);
                c.set("choices", Value::array());
                c.set("usage", usage);
                tail += sse_data(c);
            }
            send_all(fd, tail + "data: [DONE]\n\n");
            return;
        }
        Value msg = Value::object();
        msg.set("role", "assistant");
        if (parse_calls || (!tools_mode && think)) {
            const ParsedAssistantOutput po = parse_assistant_output(content, think);
            if (parse_calls && !po.tool_calls.empty()) {
                msg.set("content", po.content.empty() ? Value(nullptr) : Value(po.content));
                if (!po.reasoning.empty()) msg.set("reasoning_content", po.reasoning);
                Value calls = Value::array();
                for (size_t i = 0; i < po.tool_calls.size(); ++i) calls.push(tool_call_json(po.tool_calls[i], i));
                msg.set("tool_calls", calls);
                finish = "tool_calls";
            } else {
                msg.set("content", tools_mode ? po.content : trim_blank_lines(po.body));
                if (!po.reasoning.empty()) msg.set("reasoning_content", po.reasoning);
            }
        } else {
            msg.set("content", content);  // byte-identical to Slice 4
        }
        Value choice = Value::object();
        choice.set("index", 0);
        choice.set("message", msg);
        choice.set("finish_reason", finish);
        Value choices = Value::array();
        choices.push(choice);
        Value out = Value::object();
        out.set("id", id);
        out.set("object", "chat.completion");
        out.set("created", created);
        out.set("model", model_name);
        out.set("choices", choices);
        out.set("usage", usage);
        send_json(fd, 200, out);
    }

    // ---- lifecycle --------------------------------------------------------
    bool notify_ready() {
        if (opt.ready_fd < 0) return true;
        Value v = Value::object();
        v.set("ok", true);
        v.set("pid", ::getpid());
        v.set("port", static_cast<unsigned>(port.load()));
        v.set("profile", opt.profile.empty() ? std::string("custom") : opt.profile);
        v.set("max_gpu_bytes", opt.engine.max_gpu_bytes);
        v.set("min_free_ram_bytes", opt.engine.min_free_ram_bytes);
        v.set("max_ctx", opt.engine.max_ctx);
        v.set("lazy_load", opt.lazy_load);
        v.set("auth_required", !opt.auth_token.empty());
        const std::string line = json::serialize(v) + "\n";
        size_t pos = 0;
        while (pos < line.size()) {
            const ssize_t n = ::write(opt.ready_fd, line.data() + pos, line.size() - pos);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            pos += size_t(n);
        }
        ::close(std::exchange(opt.ready_fd, -1));
        return true;
    }

    void close_fds() {
        for (int* fd : {&listen_fd, &wake_r, &wake_w, &opt.ready_fd}) {
            if (*fd >= 0) ::close(*fd);
            *fd = -1;
        }
    }

    bool start(std::string* err) {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (started) {
            *err = "server: already started";
            return false;
        }
        if (!resolve_reasoning_effort(opt.think, opt.reasoning_effort, &opt.reasoning_effort, err)) return false;
        started = true;
        start_ts.store(static_cast<uint64_t>(std::time(nullptr)));
        if (opt.ready_fd >= 0 && ::fcntl(opt.ready_fd, F_GETFD) < 0) {
            *err = "server: invalid ready fd";
            return false;
        }
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            *err = std::string("server: socket failed: ") + std::strerror(errno);
            return false;
        }
        set_cloexec(listen_fd);
        const int one = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        ::setsockopt(listen_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(opt.port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // 127.0.0.1 only, by construction
        if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            *err = "server: bind 127.0.0.1:" + std::to_string(opt.port) + " failed: " + std::strerror(errno);
            close_fds();
            return false;
        }
        if (::listen(listen_fd, 64) != 0) {
            *err = std::string("server: listen failed: ") + std::strerror(errno);
            close_fds();
            return false;
        }
        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&bound), &blen) != 0 ||
            bound.sin_addr.s_addr != htonl(INADDR_LOOPBACK)) {
            *err = "server: listener is not bound to 127.0.0.1";
            close_fds();
            return false;
        }
        port.store(ntohs(bound.sin_port));
        if (!notify_ready()) {
            *err = "server: readiness write failed";
            close_fds();
            return false;
        }
        set_nonblocking(listen_fd, true);
        int pfd[2];
        if (::pipe(pfd) != 0) {
            *err = std::string("server: pipe failed: ") + std::strerror(errno);
            close_fds();
            return false;
        }
        wake_r = pfd[0];
        wake_w = pfd[1];
        set_cloexec(wake_r);
        set_cloexec(wake_w);
        set_nonblocking(wake_w, true);

        if (!opt.lazy_load) {
            std::lock_guard<std::mutex> g(gen_mu);
            if (!ensure_loaded(err)) {
                close_fds();
                return false;
            }
        }
        touch();
        running.store(true);
        watchdog_thread = std::thread([this] { watchdog_loop(); });
        accept_thread = std::thread([this] { accept_loop(); });
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "serve: listening on 127.0.0.1:%u (profile %s, idle-unload %u s, %s, max_ctx %u, kv_cache %s)",
                      static_cast<unsigned>(port.load()), opt.profile.empty() ? "custom" : opt.profile.c_str(),
                      opt.idle_unload_sec, opt.lazy_load ? "lazy-load" : "eager-load", opt.engine.max_ctx,
                      kv_cache_type_name(opt.engine.kv_cache));
        log(buf);
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(lifecycle_mu);
            if (!started || stopped) return;
            stopped = true;
            if (!running.load()) return;  // start() failed and already cleaned up
        }
        stopping.store(true);
        {
            std::lock_guard<std::mutex> lk(wd_mu);
            wd_stop = true;
        }
        wd_cv.notify_all();
        if (wake_w >= 0) {
            const char x = 'x';
            (void)!::write(wake_w, &x, 1);
        }
        if (accept_thread.joinable()) accept_thread.join();
        {
            // Unblock every connection thread (recv / send return at once).
            std::lock_guard<std::mutex> lk(conns_mu);
            for (auto& c : conns) {
                if (!c->done.load()) ::shutdown(c->fd, SHUT_RDWR);
            }
        }
        reap(true);
        if (watchdog_thread.joinable()) watchdog_thread.join();
        {
            std::lock_guard<std::mutex> g(gen_mu);
            unload_locked("shutdown");
        }
        close_fds();
        running.store(false);
        log("serve: stopped");
    }
};

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------
Server::Server(ServerOptions opt) : impl_(std::make_unique<Impl>(std::move(opt))) {}
Server::~Server() { impl_->stop(); }
bool Server::start(std::string* err) {
    std::string local;
    return impl_->start(err ? err : &local);
}
void Server::stop() { impl_->stop(); }
uint16_t Server::bound_port() const { return impl_->port.load(); }
bool Server::running() const { return impl_->running.load(); }
bool Server::loaded() const { return impl_->s_loaded.load(); }
bool Server::busy() const { return impl_->active_gen_id.load() != 0; }
uint64_t Server::gpu_resident_bytes() const { return impl_->s_gpu.load(); }

}  // namespace q4m
