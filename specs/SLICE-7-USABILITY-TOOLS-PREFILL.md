# SLICE 7 — Usability, OpenAI Tools, Prefix Reuse & Parallel Engram I/O

Binding specification for PR #7 (`feature/s7-usability-tools-prefill`, branching from `main` @ `2890d9a`).
All prior invariants hold: zero external C/C++/Metal libraries, stock `/usr/bin/clang++` `-std=c++20 -O3 -Wall -Wextra -Werror`, zero `mmap` (`check-no-mmap`), plain C++20 headers (`check-headers`), loopback-only `127.0.0.1` server, zero prompt/reply logging, and all existing tests passing.

---

## 1. Host Profiles & Documentation Fixes

1. **`src/profiles.cpp`:**
   - Update default `max_ctx` on `macbook` (48 GB M4 Pro) from `8192` to `32768` (verified `+1.08 GB` GPU RAM, `22.45 GB` resident, zero decode slowdown).
   - Update default `max_ctx` on `studio` (96 GB M3 Ultra) from `8192` to `32768`.
   - Keep `m1-32gb` at `4096` (it scales up in Slice 8 with FP16/NVFP4 KV cache).
   - Keep all other profile fields (`max_gpu_bytes`, `min_free_ram_bytes`, `max_ubatch`, `idle_unload_sec`) unchanged.
   - Update ONLY the corresponding `8192 -> 32768` assertions in `tests/test_slice4.mm` (lines 734, 738, 759) and `tests/test_slice5.mm` (lines 991, 995).
2. **`README.md` & `ARCHITECTURE.md`:**
   - Fix Layer numbering consistency: explicitly note that PLE / Engram attaches at **`blk.1` (`il == 1`, 0-indexed)** (corresponding to Hugging Face's 1-indexed `ple_layer_ids = [2]`), matching `hp.ple_layers` in `src/qwen4_model.mm`.
   - Explicitly document in `README.md` that `qwen4-metal` currently runs **text-only single-token decode** (Vision and MTP are omitted in standard `i1-Q4_K_M`/`i1-IQ4_XS` GGUFs and not yet wired), and clarify that O(1) flat memory applies to the 30 Gated DeltaNet layers while the 10 QSA layers scale linearly with context length.
   - Pin Section 2.5 in `ARCHITECTURE.md` to explicitly state partial `rotary_dim = 64` for the QSA indexer (matching `d.idx_rope_dim = std::min(hp.rope_dim, hp.indexer_head_dim)` in `src/qwen4_model.mm`).

---

## 2. Private Web UI Usability & Anti-Silent-Reset Guards (`src/ui_html.cpp`)

All changes MUST continue to pass every single check in `test_ui_audit()` (`tests/test_slice4.mm`): zero `"://"`, zero external URLs, zero `navigator.*`, zero HTML-injection sinks (`innerHTML`, `eval`, etc.), pure `textContent`, single `<script>` and `<style>` blocks.

1. **Persistent `auto_reset` warning banner:**
   - Track `t.autoReset = Boolean(j.auto_reset)` on both `status` and `done` events.
   - Whenever `t.autoReset` is true, display a persistent `.cutoff` warning banner above `t.meta` reading:
     `"Context limit reached: previous conversation history was cleared before this reply."`
   - Never overwrite or lose the `auto_reset` warning when `done` arrives; also include ` • context reset` in `t.meta`.
2. **80% Context warning indicator:**
   - In `renderHealth(h)`, when `h.max_ctx > 0 && h.n_past * 5 >= h.max_ctx * 4`, style `#t-ctx` with amber warning color (`var(--warn)`) and display a clear hint in `#hint` (when not busy and no error hint is set): `"Context >= 80% full — use Handoff or Reset soon"`. Reset styling when `< 80%`.
3. **1-Click `Continue` button:**
   - Add a `Continue` button in the composer row (`id="cont"`, initially `disabled`).
   - Enable it when `!busy` and the most recent completed turn ended with `finish === 'length'` and `n_past < max_ctx`.
   - Clicking `Continue` sends `"Continue directly from where you stopped without repeating."` with `think: false` (so continuation puts 100% of tokens into output instead of burning another `<think>` block) using the current `max_tokens`.
4. **1-Click `Handoff` workflow (zero clipboard / zero `navigator.` needed):**
   - Add a `Handoff` button in the composer row (`id="handoff"`, enabled when `!busy && health && health.n_past > 0`).
   - Clicking `Handoff` sends a crisp handoff prompt (`"Write a concise <=20-line Handoff Spec listing: 1) completed work and files, 2) exact symbol/function names, 3) next steps remaining. No extra prose."`) with `think: false` and `max_tokens: 1024`.
   - On completion of a handoff turn, attach an `"Apply to System & Reset"` button directly inside that turn's assistant card; clicking it populates `#system` (`sysBox.value = handoffAnswer`), opens `#sys-wrap`, and calls `resetConv()` (resetting KV context cleanly to `0 / max_ctx` with the handoff spec loaded in the System prompt!).

---

## 3. OpenAI-Compatible Tool Calling, `/v1/models`, & Prefix Reuse

### 3.1 ChatML & Tool-Calling (`src/tokenizer.hpp`, `src/tokenizer.cpp`)
- Keep existing `format_chat(const std::vector<ChatMessage>&, bool, std::string*, std::string*, bool = true)` signature and behavior **100% unchanged** for all existing Slice 1–5 callers/tests!
- Add structs (plain C++20 in `tokenizer.hpp`):
  ```cpp
  struct ToolCall {
      std::string id;         // e.g. "call_q4m_1"
      std::string name;
      std::string arguments;  // JSON string
  };
  struct ToolDef {
      std::string name;
      std::string description;
      std::string parameters_json;  // canonical JSON object string, e.g. "{}"
  };
  ```
- Extend `ChatMessage` backward-compatibly with defaulted trailing members:
  ```cpp
  struct ChatMessage {
      std::string role;          // "system" | "user" | "assistant" | "tool"
      std::string content;
      std::string tool_call_id;  // optional (role == "tool")
      std::string name;          // optional (role == "tool")
      std::vector<ToolCall> tool_calls;  // optional (role == "assistant")
  };
  ```
- Add `format_chat_with_tools(const std::vector<ChatMessage>& messages, const std::vector<ToolDef>& tools, bool enable_thinking, std::string* out, std::string* err, bool add_generation_prompt = true)`:
  - When `tools` is non-empty, inject Qwen's canonical tool-calling specification into the `<|im_start|>system\n...<|im_end|>\n` block (appending after user system content if a `system` message is present, or creating a `system` block first if absent):
    ```
    # Tools

    You may call one or more functions to assist with the user query.

    You are provided with function signatures within <tools></tools> XML tags:
    <tools>
    {"type":"function","function":{"name":"...","description":"...","parameters":...}}
    </tools>

    For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>
    ```
  - For `role == "assistant"` with non-empty `tool_calls`, render any text content (with prior `<think>` stripped before `last_user`, same as `format_chat`) followed by each tool call wrapped in `<tool_call>\n{"name":...,"arguments":...}\n</tool_call>`.
  - For `role == "tool"`, wrap in `<tool_response>\n{content}\n</tool_response>` inside a `<|im_start|>user\n...<|im_end|>\n` turn, **merging consecutive `role == "tool"` messages into one `<|im_start|>user` block** separated by `\n`, matching Qwen's official Jinja template.
  - Reject unknown roles (fail closed).
- Add `ParsedAssistantOutput parse_assistant_output(std::string_view raw, bool started_inside_think)`:
  - Splits optional `<think>...</think>` reasoning into `reasoning` and post-reasoning text into `body`.
  - Extracts every `<tool_call>...</tool_call>` block in `body`:
    1. Primary JSON format: `{"name": "...", "arguments": <object or json-string>}` (parsed via `json::parse`!). If `arguments` is a JSON object, serialize it canonically to `tc.arguments`; if it is a JSON string, keep it (validating JSON if possible).
    2. Fallback Qwen XML format: `<function=NAME> ... <parameter=KEY>VALUE</parameter> ... </function>`, serialized as a clean JSON object string for `tc.arguments`.
    3. Any malformed `<tool_call>...</tool_call>` block is left intact in `content` rather than dropped or crashing.
  - Non-tool-call text outside valid `<tool_call>` blocks stays in `content` (trimmed of extra leading/trailing blank lines).

### 3.2 Engine State Snapshots (`src/qwen4_model.hpp`, `src/qwen4_model.mm`, `src/metal_ops.hpp`, `src/metal_ops.mm`)
- Add host-RAM snapshot support (`EngineSnapshot`, opaque or plain-C++20 struct in `qwen4_model.hpp`) with:
  - `bool save_snapshot(EngineSnapshot* out, std::string* err) const;`
  - `bool restore_snapshot(const EngineSnapshot& snap, std::string* err);`
  - Captures exact host-RAM copies of:
    - All 30 GDN layers' `ssm` and `conv` state buffers
    - All PLE layers' rolling `conv` state buffers
    - All 10 QSA layers' `k`, `v`, `idx_raw`, and `idx_pool` buffers **only for `[0, n_past)`** (and `nb = n_past / ratio` pooled blocks), NOT the unused tail up to `max_ctx`!
    - `n_past`, `history` (last `ngram_size - 1` tokens), and model/layout fingerprint (fails closed if restored into a different or unloaded engine, or if `snap.n_past > max_ctx`).
  - Zero GPU memory overhead; `EngineSnapshot::clear()` frees all host memory; `Qwen4Engine::unload()` does not leak anything.
  - Must produce **bit-exact** logits on `forward(A) -> save -> reset -> restore -> forward(B)` vs `forward(A + B)`.

### 3.3 Server Endpoints & Prefix Reuse (`src/server.hpp`, `src/server.cpp`)
- **`GET /v1/models`:** Return `200 application/json` OpenAI-standard model list:
  `{"object":"list","data":[{"id":"<model_name>","object":"model","created":<start_ts>,"owned_by":"local"}]}`.
- **`POST /v1/chat/completions` OpenAI tools support:**
  - Parse optional `"tools"` array (validate each entry has `"type": "function"` and `"function"` with non-empty string `"name"`; fail closed with 400 on invalid schema).
  - Parse optional `"tool_choice"` (`"auto"`, `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}`; when `"none"`, pass empty tools list to template).
  - Accept `"role": "tool"` messages (with optional `"tool_call_id"`, `"name"`), and `"role": "assistant"` messages with `"content": null` when `"tool_calls"` array is present!
  - Non-streaming (`stream: false`):
    - When `tools` were active and `parse_assistant_output` extracts >= 1 valid `ToolCall`: set `choices[0].message.tool_calls` (with unique IDs `"call_q4m_<seq>_<i>"`, `"type": "function"`, `"function": {"name": ..., "arguments": ...}`), set `choices[0].message.content` to remaining text (or `null` if empty), and set `choices[0].finish_reason` to `"tool_calls"`.
    - When `reasoning` is non-empty and `tools` were active (or always optional?), keep existing non-tool behavior 100% compatible with `test_slice4`! (CRITICAL: do NOT alter `choices[0].message.content` when `tools` is absent so every Slice 4 `/v1/chat/completions` byte-exact test stays 100% green!)
  - Streaming (`stream: true`):
    - When `tools` is absent: exact existing token-by-token streaming (zero latency change).
    - When `tools` is present: stream ordinary text deltas live until `<tool_call>` begins; buffer once `<tool_call>` is seen, emit structured `delta.tool_calls` chunks (`[{"index": i, "id": ..., "type": "function", "function": {"name": ..., "arguments": ...}}]`) on completion, and set final chunk `finish_reason: "tool_calls"` (or `"stop"`/`"length"` if no valid tool call parsed).
- **Smart KV + GDN Prefix Reuse on `/v1/chat/completions`:**
  - Maintain `live_ids` (exact token sequence currently in `eng`) and a single-slot host-RAM `prefix_snap` (capped at `prefix_tokens <= 4096` and cleared immediately on `unload()` or `/api/reset`!).
  - **Fast Path 1 (Exact Append-Only Extension — 0 extra RAM):** If `live_ids` is non-empty, `eng.loaded()`, `ids.size() > live_ids.size()`, and `ids[0..live_ids.size()-1] == live_ids`, skip `eng.reset_state()` and forward ONLY `ids[live_ids.size()..]`! (`prefix_cached_tokens = live_ids.size()`).
  - **Fast Path 2 (System+Tools Prefix Snapshot Restore):** Otherwise, if `prefix_snap` is valid, `ids.size() > prefix_snap.tokens.size()`, and `ids[0..S-1] == prefix_snap.tokens`, call `eng.restore_snapshot(prefix_snap)` and forward ONLY `ids[S..]`! (`prefix_cached_tokens = S`).
  - **Snapshot Capture:** On a fresh `/v1/chat/completions` prefill (`prefix_cached_tokens == 0`), if the prompt has a leading system block whose token length `S` satisfies `64 <= S <= 4096` and `S < ids.size()`, prefill `ids[0..S)` first, save `prefix_snap` (replacing any prior single slot), and then forward `ids[S..)`!
  - Include `"prompt_tokens_details": {"cached_tokens": <prefix_cached_tokens>}` inside `usage` (OpenAI-standard field!) and log `cached <N>` in `log_rates`.
  - Keep `/api/chat` and `/v1/chat/completions` mutually coherent (`live_ids` invalidated whenever `/api/chat`, `/api/reset`, `/api/unload`, or an error modifies engine state; `/api/chat` still passes all Slice 4 tests untouched).

---

## 4. Parallel NVMe Engram Prefill & Opt-In Hot-Row Cache (`src/engram.hpp`, `src/engram.cpp`, `src/qwen4_model.*`, `src/main.mm`)

1. **Multi-threaded `EngramTable::gather_rows()`:**
   - Add `bool thread_safe = false;` to `EngramIo` (`default_engram_io()` sets `thread_safe = true`; custom test `EngramIo` structs in `test_slice1.cpp` aggregate-initialize `thread_safe = false`, keeping all Slice 1 mock I/O tests 100% deterministic and single-threaded!).
   - When `io_.thread_safe && rows.size() >= 64` (i.e., multi-token prefill of `>= 4` tokens × `16` heads) and cache is off (or cache misses >= 64):
     - Spawn/dispatch up to `min(8u, hardware_concurrency)` worker threads, partitioning the miss indices evenly. Each worker uses its own stack/local raw `row_buf` (`row_bytes_` bytes), calls `pread_exact`, `dequant_row`, and applies `scale_` directly into its disjoint `dst + i * row_elems_` slice.
     - First error is captured atomically and returned cleanly after joining all workers.
     - Output is bit-exact identical to single-threaded `gather_rows()`, `rows_read_` and `bytes_read_` accurately count actual disk reads, and `check-no-mmap` passes (`_pread` + `_fcntl`, zero `_mmap`).
2. **Opt-in `--engram-cache-mb N` (default `0`, strict zero-RAM Engram by default):**
   - Add CLI flag `--engram-cache-mb N` (`0..4096`, default `0`) in `src/main.mm`, plumbed through `EngineOptions::engram_cache_bytes` -> `EngramTable::open(..., cache_bytes)`.
   - When `cache_bytes == 0`: zero cache memory allocated; 100% direct `F_NOCACHE` `pread()`.
   - When `cache_bytes > 0`: allocate a bounded fixed-capacity direct-mapped or 2-way associative raw-row cache (strictly `<= cache_bytes` total memory including tags, freed on `close()` / `unload()`), storing quantized raw bytes per row (`row_bytes_`) keyed by `uint32_t row_id`.
   - Expose `cache_hits()`, `cache_misses()`, `cache_bytes()` on `EngramTable` and `Qwen4Engine`, and include `"engram_cache_hits"`, `"engram_cache_misses"`, `"engram_cache_bytes"` in `/health` (and log hits/misses only as counters, never content).

---

## 5. Tests (`tests/test_slice7.mm` wired into `Makefile`)

Add `tests/test_slice7.mm` (reusing `tests/test_slice3.mm` synthetic fixtures cleanly just like `test_slice5.mm`, wired into `make test`) testing:
1. **Profiles:** `macbook` & `studio` default `max_ctx == 32768`; `m1-32gb == 4096`; explicit `--max-ctx` override wins.
2. **UI Audit + New UX Controls:** `auto_reset` banner present and preserved on `done`, 80% warning logic, `Continue` & `Handoff` + `Apply to System & Reset` elements present, and zero regressions on `test_ui_audit()`.
3. **Tool-Calling Template & Parser:**
   - `format_chat_with_tools` renders `<tools>`, assistant `tool_calls`, and merged consecutive `role == "tool"` `<tool_response>` blocks; rejects invalid roles.
   - `parse_assistant_output` handles: plain text, `<think>` + text, single & multiple JSON `<tool_call>` blocks, XML `<function=...><parameter=...>` fallback, and preserves malformed `<tool_call>` safely in `content`.
4. **Engine Snapshot Bit-Exact Parity:**
   - Synthetic 4-layer model: `forward(A + B)` matches `forward(A) -> save_snapshot -> reset -> restore_snapshot -> forward(B)` bit-for-bit on logits, `n_past`, and history; fail-closed on unloaded engine or mismatched snapshot.
5. **Live HTTP Server Tests (`/v1/models`, `/v1/chat/completions` tools + prefix reuse):**
   - `GET /v1/models` returns 200 with model id.
   - `/v1/chat/completions` accepts `tools`, `tool_choice`, `role: "tool"`, and returns valid `tool_calls` + `finish_reason: "tool_calls"` (both non-streaming and `stream: true`) when tested with synthetic model / tool-call formatting.
   - Append-only prefix reuse (`cached_tokens > 0`, exact same logits/text as uncached!) AND system-prefix snapshot restore (`cached_tokens == S`, exact same logits/text as fresh prefill!), and snapshot cleared on `/api/unload` (`gpu_resident_bytes == 0`).
6. **Parallel Engram Prefill & Opt-In Cache:**
   - Multi-threaded `gather_rows` (with `rows.size() == 256` on a real temp file via `default_engram_io()`) matches single-threaded `gather_rows` bit-for-bit; `rows_read` & `bytes_read` exact.
   - Opt-in `--engram-cache-mb 1`: repeat rows hit cache (`cache_hits > 0`, `rows_read` stops growing on repeats), total cache memory `<= 1 MiB`, output bit-exact identical to uncached, and cache freed on `close()` / `unload()`.
   - Default `cache_bytes == 0`: `cache_bytes() == 0`, `cache_hits() == 0`, every row hits disk.

---

## 6. NEVER List (do NOT modify)

- `src/dequant.hpp`, `src/dequant.cpp`
- `src/gguf.hpp`, `src/gguf.cpp`
- `src/metal_shaders.hpp`, `src/metal_shaders.cpp`
- `src/json.hpp`, `src/json.cpp`
- `src/sampler.hpp`, `src/sampler.cpp`
- `tests/test_smoke.mm`, `tests/test_slice1.cpp`, `tests/test_slice2.mm`, `tests/test_slice3.mm` (and `tests/test_slice5.mm` except lines 991 & 995 profile `max_ctx` assertions)
- Any model weights or anything outside `/Users/caloustemain/qwen4-metal`
