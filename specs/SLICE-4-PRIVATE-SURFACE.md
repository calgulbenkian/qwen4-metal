# SLICE-4-PRIVATE-SURFACE — `127.0.0.1` Local HTTP/SSE Server, Embedded Private Chat Web UI, Host Profiles & Idle Auto-Unload

- **Repository**: `calgulbenkian/qwen4-metal`
- **Branch**: `feature/s4-private-surface` (branched from `origin/main` `63c652e`)
- **Orchestrator**: `gemini-4-neon` (`google`, Fable role)
- **Builder**: `claude-opus-5-5` (`claude`, `claude-longtail`, effort `high`)
- **Reviewer**: `grok-4.7` (`grok`, effort `xhigh`), adversarial cross-family review

## Objective

Turn `qwen4-metal` into a complete, zero-dependency, strictly private local inference surface (`127.0.0.1` only, zero outbound network, zero prompt/chat disk writes) with host-specific RAM guardrails and automatic idle GPU unload for all three Apple Silicon hosts:
1. **Host Guardrail Profiles** (`src/profiles.hpp`, `src/profiles.cpp`):
   - `macbook` (48 GB M4 Pro): `max_gpu_bytes = 38 GiB`, `min_free_ram_bytes = 6 GiB`, `max_ctx = 8192`, `max_ubatch = 256`, `idle_unload_sec = 0`.
   - `m1-32gb` (2021 16" M1 Max 32 GB + 4 TB NVMe): `max_gpu_bytes = 19.5 GiB` (`20937965568` bytes), `min_free_ram_bytes = 6 GiB`, `max_ctx = 4096`, `max_ubatch = 128`, `idle_unload_sec = 300`.
   - `studio` (Mac Studio M3 Ultra 96 GB coexisting with Ollama): `max_gpu_bytes = 38 GiB`, `min_free_ram_bytes = 42 GiB`, `max_ctx = 8192`, `max_ubatch = 256`, `idle_unload_sec = 120`.
   - Unknown profile names fail closed. Explicit CLI flags (`--max-gpu-gb`, `--min-free-gb`, `--max-ctx`, `--ubatch`, `--idle-unload-sec`) ALWAYS override profile defaults regardless of argument order.
2. **Self-Contained RFC 8259 JSON Codec** (`src/json.hpp`, `src/json.cpp`):
   - Zero third-party dependencies.
   - Strict parser (objects, arrays, strings including `\uXXXX` and UTF-16 surrogate pairs, numbers, booleans, null; rejects malformed syntax, trailing tokens, unescaped control chars, nesting depth > 64, oversized inputs > 16 MiB).
   - Safe writer / escaper (properly escapes `"`, `\`, and `0x00..0x1F`; preserves valid UTF-8).
3. **Zero-Dependency `127.0.0.1`-Only Local HTTP/1.1 + SSE Server** (`src/server.hpp`, `src/server.cpp`):
   - Pure POSIX sockets (`INADDR_LOOPBACK` hardcoded — NEVER binds `0.0.0.0` or non-loopback; no `--host` flag; `SO_NOSIGPIPE` / `SIGPIPE` safe; port `0` selects an OS ephemeral port exposed via `bound_port()`).
   - **DNS-rebinding & CSRF defenses (fail closed)**:
     - Every request MUST have a valid `Host` header (when present) matching `127.0.0.1`, `127.0.0.1:<port>`, `localhost`, or `localhost:<port>` (case-insensitive hostname); otherwise `403 Forbidden`.
     - Every `POST` request with an `Origin` header MUST match `http://127.0.0.1:<port>` or `http://localhost:<port>`; otherwise `403 Forbidden`. Never emit `Access-Control-Allow-Origin: *`.
     - `GET /` emits `Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; form-action 'self'; frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`.
   - **Zero-prompt-logging privacy invariant**:
     - Prompt text, system prompts, and generated replies live strictly in RAM and are NEVER written to disk, stdout, or stderr (only operational startup/load/unload/telemetry messages may go to stderr).
   - **Idle Auto-Unload Watchdog & Lazy Reload**:
     - Dedicated watchdog `std::thread` using `std::condition_variable` (no busy spinning; joins cleanly on `stop()`).
     - When `idle_unload_sec > 0`, model is loaded, and no generation is active for `>= idle_unload_sec`: unloads `Qwen4Engine` (`allocated_bytes() == 0`) and resets in-RAM conversation turn state.
     - Supports both eager load at startup (default) and `--lazy-load` (starts with 0 GPU bytes).
     - After idle-unload, explicit `/api/unload`, or `--lazy-load`, the next `/api/chat` or `/v1/chat/completions` automatically reloads the model (re-enforcing `min_free_ram_bytes` & `max_gpu_bytes`). If reload fails (e.g., host RAM floor violated), responds cleanly with HTTP `503 Service Unavailable` JSON `{"error": "..."}` and leaves `allocated_bytes() == 0`.
   - **Concurrency & Cancellation**:
     - Single-flight generation lock: concurrent `POST /api/chat` or `POST /v1/chat/completions` returns `409 Conflict` JSON. `GET /`, `GET /health`, and `POST /api/stop` NEVER block waiting for an in-flight generation to finish!
     - `POST /api/stop` sets an atomic cancellation flag observed between decode tokens; dropped client sockets also abort generation cleanly without hanging or leaking GPU memory.
   - **HTTP Endpoints**:
     - `GET /` -> embedded Private Chat Web UI (`200 OK`, `text/html; charset=utf-8`).
     - `GET /health` -> `200 OK`, JSON: `ok`, `loaded`, `busy`, `model`, `device`, `profile`, `gpu_resident_bytes`, `max_gpu_bytes`, `min_free_ram_bytes`, `engram_rows_read`, `engram_bytes_read`, `n_past`, `max_ctx`, `idle_unload_sec`, `idle_seconds`.
     - `POST /api/chat` -> JSON `{message, system?, think?, max_tokens?, temperature?, top_p?, min_p?, top_k?, seed?, reset?}` -> `text/event-stream` SSE (`event: status`, `event: token`, `event: done`, `event: error`), UTF-8 boundary safe via `Utf8Stream`, stateful multi-turn KV/GDN/PLE continuation with auto-reset-and-retry on context full (matching `--chat`).
     - `POST /api/stop` -> signals active generation to stop; `200 OK` JSON `{"ok":true,"stopping":bool}`.
     - `POST /api/reset` -> `409 Conflict` if busy; otherwise resets engine & conversation state; `200 OK` JSON `{"ok":true,"n_past":0}`.
     - `POST /api/unload` -> `409 Conflict` if busy; otherwise unloads engine (`allocated_bytes() == 0`) and clears turn state; `200 OK` JSON `{"ok":true,"loaded":false,"gpu_resident_bytes":0}`.
     - `POST /v1/chat/completions` -> minimal local OpenAI-compatible stateless endpoint (`messages`, `stream?`, `max_tokens?`, `temperature?`, `top_p?`, `seed?`, `think?`); resets engine state per call, formats full `messages` via `format_chat`, returns either JSON `chat.completion` (`stream: false`) or SSE `chat.completion.chunk` ending in `data: [DONE]\n\n` (`stream: true`).
4. **Embedded Single-Page Private Chat Web UI** (`src/ui_html.hpp`, `src/ui_html.cpp`):
   - 100% self-contained inline HTML/CSS/JS; **zero external URLs** (no `http://`, `https://`, `ws://`, `wss://`, CDN links, or `<script src>`).
   - Clean, responsive dark workstation UI with:
     - Header status pill (model basename, profile, Loaded MB / Unloaded idle state, `127.0.0.1 only • Zero logging`).
     - Streaming SSE token display with collapsible `<think>...</think>` reasoning drawer + clean final answer rendering.
     - Thinking toggle, collapsible System prompt input, Send (`Cmd/Ctrl+Enter` or `Enter`), Stop (`Esc`), Reset conversation, and Unload GPU buttons.
     - Live telemetry footer (`prefill tok/s`, `decode tok/s`, `GPU resident MB`, `NVMe Engram rows & MB`, `ctx n_past / max_ctx`, idle countdown).
5. **CLI Integration** (`src/main.mm`):
   - Add `--serve`, `--port N` (default `8484`), `--profile <macbook|m1-32gb|studio>`, `--idle-unload-sec N`, `--lazy-load`.
   - `--profile` applies to `--prompt`, `--chat`, and `--serve`, with explicit CLI flags overriding profile defaults in any order.
   - Clean `SIGINT` / `SIGTERM` shutdown in `--serve` mode (stops server, joins watchdog, releases GPU memory, exits `0`).
   - Preserve 100% backward compatibility with `--version`, `--inspect`, `--prompt`, and `--chat`.
6. **Exhaustive Unit & Loopback Integration Tests** (`tests/test_slice4.mm` wired into `Makefile`):
   - Host-only tests: profiles & override precedence, strict JSON parser/writer (including surrogate pairs, deep nesting, malformed refusal), embedded HTML zero-external-URL audit, `Host`/`Origin` security validation helpers.
   - Live loopback integration tests against synthetic merged `qwen4exp` GGUF on ephemeral port `0`:
     - `GET /` headers (strict CSP, `nosniff`, `no-store`) and HTML body.
     - `GET /health` schema and live counters.
     - `POST /api/chat` SSE greedy output matches in-process greedy byte-for-byte, multi-turn KV continuation, and `POST /api/reset` reproduces turn 1 identically.
     - `POST /api/unload` drops `gpu_resident_bytes` to `0`, and next `POST /api/chat` auto-reloads cleanly.
     - Idle auto-unload watchdog (`idle_unload_sec = 1`): unloads to `0` GPU bytes after idle timeout, then reloads cleanly on next request.
     - RAM-floor refusal on lazy reload (`min_free_ram_bytes = huge`, `lazy_load = true`): starts cleanly, returns `503` with `min_free_ram_bytes` error on `/api/chat`, leaves `gpu_resident_bytes == 0`.
     - Security rejections: `Origin: https://evil.example` -> `403`, `Host: evil.example` -> `403`, oversized body -> `413`, bad JSON -> `400`, unknown route -> `404`, wrong method -> `405`.
     - Concurrent `/api/chat` returns `409 Conflict` while `/health` still responds immediately, and `/api/stop` cancels an active generation cleanly.
     - `POST /v1/chat/completions` both `stream: false` and `stream: true` (`data: [DONE]`).
     - Zero-prompt-logging verification (canary prompt text never appears in server stderr/log output).

## Owned files

- `src/profiles.hpp`, `src/profiles.cpp` (new: host profiles & override resolution)
- `src/json.hpp`, `src/json.cpp` (new: zero-dependency RFC 8259 JSON parser & writer)
- `src/ui_html.hpp`, `src/ui_html.cpp` (new: embedded self-contained Private Chat Web UI)
- `src/server.hpp`, `src/server.cpp` (new: `127.0.0.1`-only POSIX HTTP/1.1 + SSE server, idle watchdog, endpoints)
- `src/main.mm` (wire `--serve`, `--port`, `--profile`, `--idle-unload-sec`, `--lazy-load`, signal handling)
- `tests/test_slice4.mm` (new: exhaustive host + loopback integration tests)
- `Makefile` (compile new sources into `qwen4-metal` & `test_slice4`, run `test_slice4` in `make test`; extend `check-headers` to check all new `.hpp` files are pure C++; keep `check-no-mmap`, `test_smoke`, `test_slice1`, `test_slice2`, `test_slice3` green)

## NEVER

- Never modify `ARCHITECTURE.md`, `AGENTS.md`, `README.md`, `LICENSE`, `.github/workflows/ci.yml`, `src/gguf.*`, `src/dequant.*`, `src/engram.*`, `src/tokenizer.*`, `src/metal_ctx.*`, `src/metal_shaders.*`, `src/metal_ops.*`, `src/qwen4_model.*`, `src/sampler.*`, `tests/test_smoke.mm`, `tests/test_slice1.cpp`, `tests/test_slice2.mm`, or `tests/test_slice3.mm`.
- Never bind any non-loopback address (`0.0.0.0`, `INADDR_ANY`, `::`); bind ONLY `127.0.0.1` (`INADDR_LOOPBACK`).
- Never include external URLs, CDN links, telemetry, or analytics in the embedded UI or server.
- Never write prompt text, system messages, or generated replies to disk, stdout, or stderr in server mode.
- Never add third-party dependencies, Xcode CLI tools, or `cmake`.

## Named red-team failure classes

1. Binding `0.0.0.0` / `INADDR_ANY` or accepting DNS-rebinding `Host` / cross-origin `Origin` headers (browser tab on another site driving Mike's local GPU).
2. Deadlock or race between idle-unload watchdog, active streaming generation, `/api/stop`, `/api/reset`, `/api/unload`, and `GET /health` (or `/health` blocking behind a long prefill).
3. `SIGPIPE` crashing the server when a browser tab closes mid-SSE stream.
4. Cancelled or disconnected mid-turn generation leaving stale/corrupted KV turn state without syncing or resetting cleanly on the next turn.
5. Prompt text or assistant output leaking into stderr logs or temporary files.
6. CLI flag precedence bugs where `--max-ctx 4096 --profile studio` overwrites the user's explicit `--max-ctx` with the profile default.
7. Partial HTTP header/body reads (`recv()` returning fewer bytes than `Content-Length`, slow-loris / missing socket timeouts hanging the server thread forever).
8. `idle_unload_sec` watchdog failing to wake immediately on `stop()` (e.g., sleeping 120s instead of `cv.wait_for`), causing tests or `Ctrl-C` to hang.
9. Embedded HTML accidentally containing an `http://` or `https://` string or XSS vulnerability (inserting raw model tokens via `innerHTML` instead of `textContent`!).

## Verification bar
```sh
make clean && make && make test
```
All targets (`check-no-mmap`, `check-headers`, `test_smoke`, `test_slice1`, `test_slice2`, `test_slice3`, `test_slice4`) must exit `0` with zero warnings under `-Wall -Wextra -Werror`.
