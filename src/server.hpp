// 127.0.0.1-only local HTTP/1.1 + SSE inference server with idle auto-unload.
//
// Contract: specs/SLICE-4-PRIVATE-SURFACE.md §3.
//  * Binds INADDR_LOOPBACK only (hardcoded; there is no host option).
//    Port 0 selects an OS ephemeral port, reported by bound_port().
//  * One request per connection (Connection: close). Every socket has
//    SO_NOSIGPIPE plus receive/send timeouts, and request reads run against
//    an overall deadline, so a slow or vanished client cannot hang a thread
//    or kill the process.
//  * DNS-rebinding / CSRF defenses fail closed: a Host header (when present)
//    must be 127.0.0.1[:port] or localhost[:port]; an Origin header (when
//    present) must be http://127.0.0.1:<port> or http://localhost:<port>;
//    a POST body must be application/json. No CORS headers are ever sent.
//  * Prompts, system prompts and replies live only in RAM. The log callback
//    receives operational lines only (listen, load, unload, rates, counts).
//  * Single-flight generation: a second /api/chat or /v1/chat/completions
//    while one runs gets 409. GET /, GET /health and POST /api/stop never
//    wait for a generation (health reads an atomic snapshot, never the
//    engine). /health exposes generation_id (zero when idle). /api/stop
//    accepts an optional generation_id to target only that generation.
//  * /api/chat SSE: event status {state, prompt_tokens, n_past, max_ctx,
//    auto_reset, reloaded}; event token {text[, raw_hex]}; event done
//    {finish: stop|length|cancelled|disconnected, prompt_tokens,
//    completion_tokens, prefill_tps, decode_tps, n_past, ...}; event error
//    {error}. `text` is always valid UTF-8 (invalid bytes become U+FFFD);
//    when that substitution happened, `raw_hex` carries the exact bytes, so
//    the concatenated stream is byte-identical to in-process generation.
//  * A watchdog thread (condition_variable; wakes at once on stop()) unloads
//    the engine after idle_unload_sec without a generation and clears the
//    in-RAM conversation; the next chat request reloads it (503 when the
//    guardrails refuse, leaving zero GPU bytes allocated).
//  * GET /v1/models lists the one local model (OpenAI list format).
//  * POST /v1/chat/completions (specs/SLICE-7-USABILITY-TOOLS-PREFILL.md §3.3)
//    accepts OpenAI "tools" / "tool_choice", role "tool" messages (each run
//    must follow an assistant message with tool_calls) and assistant
//    messages with "content": null plus "tool_calls". With active tools and a normal stop the
//    reply is parsed: reasoning goes to "reasoning_content", <tool_call>
//    blocks become message.tool_calls (ids "call_q4m_<seq>_<i>") with
//    finish_reason "tool_calls"; streaming sends text live until a
//    <tool_call> starts, then structured delta.tool_calls. Without tools, thinking replies split reasoning
//    from content. With effort off, reply bytes are unchanged.
//  * Prefix reuse: the engine's exact token sequence (live_ids) is extended
//    in place when a request appends to it; otherwise the longest matching
//    host-RAM snapshot is restored — either the pre-assistant-boundary turn
//    checkpoint (turn_snap, up to turn_snap_max_tokens / kTurnSnapMaxHostBytes)
//    for multi-turn OpenAI / tool-calling loops, or the static leading
//    system (+ tools) block (prefix_snap, 64..4096 tokens) across tasks.
//    usage.prompt_tokens_details.cached_tokens reports the reused tokens.
//    /api/chat invalidates live_ids and turn_snap; /api/reset, /api/unload,
//    and idle unload free all snapshots.
//  * Speculative decoding (specs/SLICE-10-SPECULATIVE.md §3.4): with
//    spec_ngram / spec_mtp > 0 every generation runs q4m::spec_decode (the
//    same tokens as the plain loop; greedy is byte-identical), except when
//    the force_token test hook is set. /health reports spec_ngram, spec_mtp,
//    spec_drafted, spec_accepted and spec_accept_rate (counters only).
//
// Pure C++20 header (no Objective-C).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "qwen4_model.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

namespace q4m {

inline constexpr size_t kTurnSnapMaxTokens = 16384;
inline constexpr size_t kTurnSnapMaxTokensLimit = 32768;

struct ServerOptions {
    std::string model_path;
    std::string profile;            // reported by /health ("" -> "custom")
    EngineOptions engine;           // max_ctx, max_ubatch, max_gpu_bytes, min_free_ram_bytes
    uint16_t port = 8484;           // 0 = OS-assigned ephemeral port
    uint32_t idle_unload_sec = 0;   // 0 = never idle-unload
    bool lazy_load = false;         // true: start with 0 GPU bytes, load on first chat

    // Request defaults (each request may override).
    std::optional<bool> think;
    ReasoningEffort reasoning_effort = ReasoningEffort::Unspecified;
    uint32_t max_tokens = 4096;
    SamplerParams sampling;
    std::string system;             // default system prompt for /api/chat
    // Speculative decoding (0 = off, the default): N-gram draft length
    // (0..16) and MTP draft length (0..8; needs an MTP GGUF). The engine
    // options are raised to match (spec_max_draft, enable_mtp).
    uint32_t spec_ngram = 0;
    uint32_t spec_mtp = 0;
    bool spec_adaptive_ngram = true;
    bool spec_cost_adaptive = true;

    // Optional inherited control pipes. The server owns ready_fd once started.
    std::string auth_token;  // empty disables bearer authentication
    int ready_fd = -1;

    // Hardening knobs.
    size_t max_body_bytes = 1u << 20;   // larger bodies get 413
    uint32_t io_timeout_ms = 15000;     // per-socket recv/send timeout and request-read deadline
    uint32_t max_connections = 32;      // more concurrent connections get 503
    uint64_t prefix_snap_max_host_bytes = 512ULL << 20;
    size_t turn_snap_max_tokens = kTurnSnapMaxTokens;
    uint64_t turn_snap_max_host_bytes = 512ULL << 20;  // host-RAM cap on turn_snap (0 disables turn_snap)

    // Operational log sink (never receives prompt or reply text). Empty:
    // lines go to stderr.
    std::function<void(const std::string&)> log;

    // Optional diagnostics for allocation policy and prefill boundaries.
    MetalContext::RamProbe ram_probe = nullptr;
    std::function<void()> on_prefill_step;

    // Diagnostics / test hook: called on the generation thread after each
    // streamed token, before the cancellation check. Receives only the
    // 0-based step index, never content.
    std::function<void(uint32_t step)> on_token_step;

    // Diagnostics / test hook (teacher forcing): called on the generation
    // thread at every decode step after sampling, with only the 0-based step
    // index; a return value >= 0 replaces the sampled token id (it is then
    // decoded, streamed and fed exactly like a sampled token). Lets tests
    // drive exact assistant text (e.g. <tool_call> blocks) through the real
    // engine / tokenizer / parser path. Empty (the default) = never forced.
    std::function<int32_t(uint32_t step)> force_token;
};

// /v1/chat/completions prefix reuse (specs/SLICE-7 §3.3): a leading system
// (+ tools) block of kPrefixMinTokens..kPrefixMaxTokens tokens is
// snapshotted to host RAM on a fresh prefill and restored by later requests
// that share it.
inline constexpr size_t kPrefixMinTokens = 64;
inline constexpr size_t kPrefixMaxTokens = 4096;
inline constexpr uint64_t kTurnSnapMaxHostBytes = 512ULL << 20;

// Request-header validation (exposed for tests).
// Host: "127.0.0.1", "127.0.0.1:<port>", "localhost", "localhost:<port>"
// (hostname case-insensitive, port must equal `port`).
bool http_host_allowed(std::string_view host, uint16_t port);
// Origin: exactly "http://127.0.0.1:<port>" or "http://localhost:<port>"
// (scheme / hostname case-insensitive).
bool http_origin_allowed(std::string_view origin, uint16_t port);

class Server {
public:
    explicit Server(ServerOptions opt);
    ~Server();  // stop()s
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Binds 127.0.0.1:port, loads the model unless lazy_load, then starts the
    // accept and watchdog threads. False (with *err) on bind / load failure.
    bool start(std::string* err);

    // Idempotent: cancels any generation, closes the listener and every
    // client connection, joins all threads and unloads the engine.
    void stop();

    uint16_t bound_port() const;
    bool running() const;

    // Snapshot values (never block on a generation).
    bool loaded() const;
    bool busy() const;
    uint64_t gpu_resident_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4m
