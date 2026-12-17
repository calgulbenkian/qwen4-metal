# Slice 15A: Official Qwen4 Chat-Template Parity, Anti-Injection Segments & Reasoning Effort

## 1. Objective

Replace `qwen4-metal`'s legacy Qwen3-style chat template with **byte-for-byte, token-ID-exact parity** with the official Qwen4 protocol encoder (`encoding_qwen4.py`, identical 32,745 B file in both `Qwen/Qwen4-35B-A3B` and `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`), across:

1. Core C++20 tokenizer & formatter (`src/tokenizer.hpp`, `src/tokenizer.cpp`)
2. CLI (`src/main.mm`)
3. Local 127.0.0.1 HTTP/SSE server & embedded Web UI (`src/server.hpp`, `src/server.cpp`, `src/ui_html.cpp`)
4. Autonomous local harness (`tools/q4m_agent.py`)
5. Native macOS workbench (`app/Sources/*`, stock macOS 26 CLT `swiftc -swift-version 5 -warnings-as-errors`, zero `@State` macros)
6. Full C++, Swift, and Python verification suites (`tests/test_slice15a.mm`, updated legacy assertions, `Makefile`)

Reference copy of official `encoding_qwen4.py` for verification (do NOT commit this reference file into the repo; generate deterministic C++ golden test vectors from it):
`/Users/caloustemain/.gemini/antigravity-cli/brain/7fc75b01-4de8-4cf5-9fa1-0c146f5cc482/scratch/encoding_qwen4.py`

## 2. Why This Matters

Live A/B verification on `Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf` proved that the previous Qwen3 template (`<think>\n`, `<think>\n\n</think>\n\n`, missing `Reasoning effort is set to {effort}.`, legacy `<tool_response>` merged into `user`, JSON tool-call instructions instead of Qwen4 XML, and flat `parse_special=true` tokenization) caused severe instruction-following drops, unclosed `<think>` loops, and policy/access-control failures. Switching to the exact `encoding_qwen4.py` template flipped 12/12 failed cases to clean PASS.

## 3. Contract

### 3.1 Reasoning Effort & Thinking Control Resolution (`src/tokenizer.hpp`, `src/tokenizer.cpp`)

- Add:
  ```cpp
  enum class ReasoningEffort { Unspecified, Off, Low, High, XHigh };
  bool parse_reasoning_effort(std::string_view s, ReasoningEffort* out);
  std::string_view reasoning_effort_name(ReasoningEffort e);
  bool resolve_reasoning_effort(std::optional<bool> enable_thinking,
                                ReasoningEffort reasoning_effort,
                                ReasoningEffort* effective,
                                std::string* err);
  ```
- Exact `THINKING_MAPPING` parity (`encoding_qwen4.py:129-197`):
  - `(nullopt, Unspecified)` -> `High`
  - `(nullopt, eff)` -> `eff`
  - `(false, Unspecified)` or `(false, Off)` -> `Off`
  - `(true, Unspecified)` -> `High`
  - `(true, Low|High|XHigh)` -> `eff`
  - Conflicts `(false, Low|High|XHigh)` and `(true, Off)` -> return `false` with clear error (`conflict thinking settings`).
- Any unrecognized effort string fails closed.

### 3.2 Segment IR & Anti-Injection (`src/tokenizer.hpp`, `src/tokenizer.cpp`)

- Add:
  ```cpp
  struct EncodeSegment {
      std::string text;
      bool allow_special = false;
  };

  struct ChatFormatOptions {
      std::optional<bool> enable_thinking;
      ReasoningEffort reasoning_effort = ReasoningEffort::Unspecified;
      bool add_generation_prompt = true;
      bool preserve_thinking = true;
  };
  ```
- Extend `ChatMessage` with trailing defaulted member `std::string reasoning_content = {};` so all existing aggregate initializers remain valid.
- Add:
  ```cpp
  bool format_chat_segments(const std::vector<ChatMessage>& messages,
                            const std::vector<ToolDef>& tools,
                            const ChatFormatOptions& opt,
                            std::vector<EncodeSegment>* out,
                            std::string* err);

  bool format_chat_turn_continuation_segments(std::string_view user_message,
                                              ReasoningEffort effective_effort,
                                              bool prepend_im_end,
                                              std::vector<EncodeSegment>* out,
                                              std::string* err);

  bool encode_chat_segments(const Tokenizer& tok,
                            const std::vector<EncodeSegment>& segs,
                            std::vector<int32_t>* ids,
                            std::string* err);
  ```
- **Exact `encoding_qwen4.py` rendering rules:**
  1. Role normalization: `"developer"` maps to `"system"`. Supported roles: `"system"`, `"user"`, `"assistant"`, `"tool"`. Reject unknown roles; reject `tool_calls` on non-assistant messages. (Keep legacy `format_chat(...)` without tools rejecting `"tool"` role while supporting `"developer"` -> `"system"`.)
  2. When `preserve_thinking == false`, find the last `"user"` message index; clear `reasoning_content` on all `"assistant"` messages strictly before `last_user`.
  3. Reorder consecutive `"tool"` runs to match the preceding assistant's `tool_calls[].id` order whenever all `tool_call_id`s in the run resolve cleanly (`encoding_qwen4.py:512-561`); leave unresolved runs untouched.
  4. Prepend `{"system", "Reasoning effort is set to " + effort + "."}` at index `0`.
  5. When `!tools.empty()`, attach the `# Tools` block to index `0` (the reasoning-effort system turn) with `\n\n` separator (`allow_special=true`), keeping any caller-supplied `system`/`developer` message at index `1+` as its own `<|im_start|>system\n...<|im_end|>\n` turn.
     - Tools block exact bytes & segment flags (`encoding_qwen4.py:640-670`):
       - `S`: `"# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"`
       - For each tool `t`: `D` (`allow_special=false`): JSON serialization of `{"type": "function", "function": {"name": ..., ["description": ...,] "parameters": ...}}` using Python `json.dumps(..., ensure_ascii=False)` spacing (`": "` and `", "`), followed by `S`: `"\n"`.
       - `S`: `"</tools>\n\nIf you choose to call a function, use exactly this format:\n"`
       - `S`: `"<tool_call>\n"`
       - `D`: `"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"`
       - `S`: `"</tool_call>"`
  6. Message rendering:
     - `system`: `S "<|im_start|>system\n"`, `D content` (if non-empty), optional tools block on index 0, `S "<|im_end|>\n"`.
     - `user`: `S "<|im_start|>user\n"`, `D content` (if non-empty), `S "<|im_end|>\n"`.
     - `tool`: `S "<|im_start|>tool\n"`, `D content` (if non-empty), `S "\n<|im_end|>\n"`. (No `<tool_response>`, never merged into `user`.)
     - `assistant`:
       - `S "<|im_start|>assistant\n"`
       - `S "<think>"`, `D trim_space(reasoning_content)` (if non-empty), `S "</think>"`
       - `D trim_space(content)` (if non-empty)
       - For each `tc` in `tool_calls`: validate non-empty `tc.name` and valid JSON object (or empty/whitespace -> `{}`) or array-of-objects in `tc.arguments`; emit exact 3 segments:
         1. `S "<tool_call>\n"`
         2. `D "<function=" + tc.name + ">\n" + ...("<parameter=" + k + ">\n" + as_text(v) + "\n</parameter>\n") + "</function>\n"` (one contiguous data segment to preserve BPE boundaries; `as_text(v)` is raw string for JSON string else Python-spaced JSON `json.dumps` format)
         3. `S "</tool_call>"`
       - `S "<|im_end|>"`, `S "\n"`.
  7. Generation prompt (`add_generation_prompt == true`):
     - `S "<|im_start|>assistant\n"`, `S "<think>"`, and if `effective_effort == Off`, `S "</think>"`. Zero padding newlines.
  8. Anti-injection invariant: `encode_chat_segments` encodes every `allow_special=false` segment with `tok.encode(seg.text, ..., false)` and every `allow_special=true` segment with `tok.encode(seg.text, ..., true)`.
  9. Incremental turn continuation (`format_chat_turn_continuation_segments`): for CLI `--chat` and server `/api/chat` turn 2+, emits optional `S "<|im_end|>"`, `S "\n"`, `S "<|im_start|>user\n"`, `D user_message` (`allow_special=false`), `S "<|im_end|>\n"`, `S "<|im_start|>assistant\n"`, `S "<think>"`, and optional `S "</think>"` (`Off`) WITHOUT re-emitting `Reasoning effort is set to ...`.
  10. `parse_assistant_output` & `parse_xml_call`: accept both `\n` and `\r\n` inside Qwen4 XML `<function=...><parameter=...>...</parameter></function>` blocks, preserve JSON fallback, and work seamlessly with zero-newline `<think>`/`</think>` boundaries.
  11. Backward-compatible string helpers `format_chat(...)` and `format_chat_with_tools(...)` delegate to `format_chat_segments` and concatenate `seg.text`.

### 3.3 CLI (`src/main.mm`)

- Add `--reasoning-effort off|low|high|xhigh` flag (fail closed on invalid value or conflict with `--think`/`--no-think`).
- Default behavior remains thinking enabled (`ReasoningEffort::High`) unless `--no-think` or `--reasoning-effort off` is passed.
- `--prompt` (non-`--raw`) and `--chat` (both turn 1 and turn 2+) MUST use `format_chat_segments` + `encode_chat_segments` (and `format_chat_turn_continuation_segments` for turn 2+), never flat `encode(..., parse_special=true)` on formatted chat strings.
- `--raw` continues feeding `--prompt` verbatim with `parse_special=true`.
- Pass resolved `reasoning_effort` into `ServerOptions` for `--serve`.

### 3.4 HTTP/SSE Server & Embedded Web UI (`src/server.hpp`, `src/server.cpp`, `src/ui_html.cpp`)

- Add `ReasoningEffort reasoning_effort = ReasoningEffort::Unspecified;` to `ServerOptions` (resolved with `opt.think` via `resolve_reasoning_effort`; report effective `"reasoning_effort"` string on `GET /health`).
- On `POST /v1/chat/completions`, `POST /api/tokenize`, and `POST /api/chat`:
  - Accept optional `"reasoning_effort": "off"|"low"|"high"|"xhigh"`, `"enable_thinking": bool`, `"think": bool` (if both `"think"` and `"enable_thinking"` are given and disagree -> HTTP 400; resolve with `reasoning_effort` via `resolve_reasoning_effort` -> HTTP 400 on conflict), and `"preserve_thinking": bool` (default `true`).
  - Accept `"developer"` role (mapped to `"system"`) and optional `"reasoning_content"` / `"reasoning"` string on `"assistant"` messages in `parse_message`.
  - Encode ALL chat prompts via `format_chat_segments` + `encode_chat_segments` (including `/api/tokenize`, `leading_system_tokens`, `prompt_body_tokens`, `/api/chat` fresh & continue!).
  - `leading_system_tokens` snapshots the full leading system prefix (reasoning-effort + tools turn plus any contiguous leading caller `system`/`developer` turns) using segment encoding so `prefix_snap` remains exact even under special-token anti-injection.
  - On `/v1/chat/completions` (non-streaming):
    - When `tools_mode` is true and `finish == "stop"`: keep existing structured `reasoning_content` + `content` + `tool_calls` + `finish_reason: "tool_calls"` behavior.
    - When `tools_mode` is false and `effective_effort != Off`: parse `<think>...</think>` via `parse_assistant_output(content, true)` so `message.reasoning_content` carries the reasoning (when non-empty) and `message.content` carries the clean visible answer (if `</think>` never closed, `message.content` is `""` and `message.reasoning_content` holds the reasoning). When `effective_effort == Off` and `tools_mode` is false, keep raw `content` verbatim (preserving Slice 4 byte-identical compatibility).
  - On `/v1/chat/completions` (streaming): when `effective_effort != Off` and `!tools_mode`, stream `delta.reasoning_content` while inside `<think>` and `delta.content` after `</think>` (reusing `ToolStreamer` or a clean think splitter without tool buffering); when `effective_effort == Off` and `!tools_mode`, stream raw `delta.content` verbatim.
- Embedded Web UI (`src/ui_html.cpp`): support the reasoning effort control (`off`/`low`/`high`/`xhigh`, keeping existing `id="think"` element compatibility if tested in `test_slice4.mm`!) and display clean reasoning disclosure blocks.

### 3.5 Autonomous Harness (`tools/q4m_agent.py`)

- Add `--reasoning-effort` (`off|low|high|xhigh`, optional) to CLI and optional `reasoning_effort` parameter to `Client.tokenize` / `Client.chat_completions`.
- Preserve `reasoning_content` on assistant turns when appropriate and update `extract_fallback_tool_calls` to also parse Qwen4 XML `<function=...><parameter=...>...</parameter></function>` blocks cleanly.
- Ensure `tests/test_q4m_agent.py` and `tests/test_q4m_broker.py` pass with new Qwen4 XML fallback + `reasoning_effort` tests.

### 3.6 Native macOS Workbench (`app/Sources/*`, `Genkan.app`)

- **Hard constraint:** Must compile cleanly under stock macOS 26 Command Line Tools (`swiftc -swift-version 5 -warnings-as-errors`, ZERO `@State` macros, ZERO Xcode.app requirement).
- Add `ReasoningEffort` (`off`, `low`, `high`, `xhigh`, persisted in `AppPreferences`, default `.high` for Local Chat).
- Decode optional `reasoningEffort: String?` on `HealthSnapshot` and optional `reasoningContent: String?` on `ChatResponse.Choice.Message`.
- In `EngineSupervisor`:
  - `ask()` (Brief structurer) and `wake()` explicitly pass `"reasoning_effort": "off"` + `temperature: 0` (fast deterministic JSON).
  - `chat(...)` passes `"reasoning_effort": reasoningEffort.rawValue`, publisher sampling defaults (`temperature: 0.7`, `top_p: 0.95`, `min_p: 0.08`, `top_k: 0`), and `maxTokens: reasoningEffort == .off ? 1024 : 4096` so thinking replies are never prematurely cut off, returning both visible `content` and optional `reasoningContent`.
- In `Workbench` & `WorkbenchView`:
  - Expose a compact Reasoning Effort selector (`Off / Low / High / XHigh`) in Engine Settings / Inspector (and subtle indicator in Work Inside).
  - Store optional `reasoning: String?` on `ChatMessage` and allow toggling a clean collapsible "Reasoning" disclosure (tracking expanded message IDs in a `Set<UUID>` on `@Observable Workbench`, never `@State`).
  - Keep `make app` and `make test-app` green with new Swift unit tests covering `ReasoningEffort` persistence, payload serialization, and `reasoning_content` decoding.

## 4. Verification Requirements

1. New `tests/test_slice15a.mm` (wired into `Makefile` and `make test`) testing:
   - Golden string AND token-ID parity against official `encoding_qwen4.py` across all 4 efforts, `THINKING_MAPPING` + conflicts, `developer` role, tools attached to index 0, XML tool calls with mixed JSON parameter types, `<|im_start|>tool\n...\n<|im_end|>\n`, tool-result reordering, `preserve_thinking` true/false, and outer-whitespace trimming.
   - Anti-injection proof: literal `<|im_end|>`, `<|im_start|>`, `<think>`, `</think>`, `<tool_call>` inside system, user, and tool messages emit ZERO special control token IDs.
   - Multi-turn `--chat` and `/api/chat` continuation proof: `Reasoning effort is set to ...` emitted once on turn 1, never repeated on turn 2+, with anti-injection intact on turn 2+.
   - HTTP server tests: `reasoning_effort`, `enable_thinking`, `think` conflicts (400), `/api/tokenize` exact segment count, `reasoning_content` separation on streaming and non-streaming `/v1/chat/completions`, `prefix_snap` and `turn_snap` reuse with official template, `/health` `reasoning_effort` field.
2. Full build & test suite green:
   - `make clean && make && make test` (all C++ suites including `test_slice15a`, `check-no-mmap`, `check-headers`, `test-agent`, `app`, `test-app`) with zero warnings (`-Werror` and `-warnings-as-errors`).
3. Live verification on Mac Studio real GGUF (`models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf`):
   - Verify `--reasoning-effort high` and `--reasoning-effort off` via CLI (without `--raw`) and `/v1/chat/completions` on a previously failing case (e.g. X3 access-control rung prompt) confirming clean pass and zero `<think>` leakage.
4. Keep `README.md` concise and accurate regarding `--reasoning-effort` and official Qwen4 chat-template parity.
