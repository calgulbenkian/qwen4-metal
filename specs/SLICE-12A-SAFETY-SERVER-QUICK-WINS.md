# Slice 12A: Safety Guardrails, Server Correctness & Quick Metal Wins

**Base commit:** `705cec3` (`main`)
**Branch:** `feature/s12a-safety-server-quick-wins`
**Scope:** Ranks 1, 2, 4, and 5 plus server and Web UI correctness fixes from the holistic audit.

## 0. Hard Invariants (Never Violate)

1. Zero external runtime dependencies: stock Apple Command Line Tools (`clang++ -std=c++20 -O3 -Wall -Wextra -Werror`, Metal, Foundation) and Python 3 stdlib only.
2. Zero `mmap` anywhere in production objects or the final `build/qwen4-metal` binary (`check-no-mmap` extended to cover every production object and `build/qwen4-metal`).
3. Zero resident Engram RAM (`F_NOCACHE` + `pread` unchanged; default `engram_cache_bytes == 0`).
4. Strictly `127.0.0.1` loopback binding, zero prompt/reply disk logging, zero disturbance to Studio Ollama.
5. Zero regressions across all existing test suites (`test_smoke`, `test_slice1`..`test_slice10`, `test_q4m_agent.py`, `check-no-mmap`, `check-headers`) plus a new `test_slice12a` suite.

---

## 1. Host RAM Accounting, Studio Floor & Complete Allocation Enforcement (Rank 1)

### 1.1 Fix XNU `vm_statistics64` double-counting (`src/metal_ctx.hpp`, `src/metal_ctx.mm`)

- Per macOS SDK `mach/vm_statistics.h`, `vm_statistics64.free_count` already includes `speculative_count`, and `purgeable_count` overlaps pages on the active, inactive, and wired queues.
- Add `struct HostRamInfo` to `src/metal_ctx.hpp`:
  ```cpp
  struct HostRamInfo {
      uint64_t physical_bytes = 0;
      uint64_t free_unused_bytes = 0;   // (free_count - speculative_count) * page
      uint64_t speculative_bytes = 0;   // speculative_count * page (subset of free_count)
      uint64_t inactive_bytes = 0;      // inactive_count * page
      uint64_t purgeable_bytes = 0;     // purgeable_count * page (diagnostic only; overlaps queues)
      uint64_t available_bytes = 0;     // conservative non-overlapping: (free_count + inactive_count) * page, <= physical_bytes
  };
  bool host_ram_info(HostRamInfo* out, std::string* err);
  ```
- Implement `host_ram_info()` using checked 64-bit arithmetic (`checked_add_u64` / `checked_mul_u64`), querying physical RAM via `sysctl` (`HW_MEMSIZE`) or `NSProcessInfo.physicalMemory` and clamping `available_bytes` to `<= physical_bytes` when `physical_bytes > 0`.
- `host_available_ram_bytes(uint64_t* out, std::string* err)` delegates to `host_ram_info()` and returns `info.available_bytes`. It must NEVER add `speculative_count` or `purgeable_count` on top of `free_count + inactive_count`.

### 1.2 Enforce Studio's 16 GiB Floor (`src/profiles.cpp`)

- In `resolve_guardrails(profile_name, overrides, out, err)`:
  - When `profile_name == "studio"`, if `overrides.min_free_ram_bytes` is set and `*overrides.min_free_ram_bytes < p->min_free_ram_bytes` (16 GiB), fail closed (`return false`) with an explicit error mentioning `"studio"` and `"min_free_ram_bytes"` (protecting resident Ollama).
  - Raising `min_free_ram_bytes` above 16 GiB on `"studio"` remains valid.
  - Lowering `min_free_ram_bytes` on `"macbook"`, `"m1-32gb"`, or custom (`""`) remains valid.
- Update `tests/test_slice4.mm` lines 763-771 to verify Studio refuses overrides below 16 GiB, accepts overrides >= 16 GiB, and `macbook` still accepts arbitrary overrides.
- Update `tests/test_slice5.mm` lines 1010-1027 to assert the corrected `(free_count + inactive_count) * page` formula and `host_ram_info()`.

### 1.3 Close Post-Load & Snapshot Host-Floor Gaps (`src/metal_ctx.hpp`, `src/metal_ctx.mm`, `src/server.cpp`)

- Expose `bool MetalContext::check_host_ram_floor(uint64_t extra_bytes, const char* what, std::string* err) const` wrapping `check_ram_floor(impl_->min_free_ram_bytes, extra_bytes, what, err)`.
- Check `check_ram_floor(impl_->min_free_ram_bytes, bytes, ...)` in:
  1. `MetalContext::init()` (existing)
  2. `MetalContext::upload_tensor()` (existing)
  3. `MetalContext::alloc()` (covers KV caches, GDN/PLE state, MTP, speculative `VerifyStepCache`, `lbuf`)
  4. `MetalContext::reserve_scratch_arena()`
  5. `MetalContext::alloc_arena_scratch()` whenever allocating a new oversized `batch_arena`
- In `MetalContext::drop_batch()`, reset `arena_cursor_ = 0`. In `MetalContext::release_scratch_arena()`, refuse if `impl_ && impl_->in_batch` (do not leak an active `batch_arena` or rewind cursor mid-batch).
- In `Server::Impl` (`src/server.cpp`), before saving BOTH `prefix_snap` AND `turn_snap`, query `eng.snapshot_bytes()` and verify `eng.context().check_host_ram_floor(need_bytes, ..., &rerr)` BEFORE allocating host snapshot memory. For `prefix_snap`, also honor a sensible host cap if `opt.turn_snap_max_host_bytes > 0` or at least enforce `check_host_ram_floor` via the engine context (so injectable `RamProbe` works consistently for both snapshots).
- Extend `Makefile` `check-no-mmap` to inspect ALL production objects (`$(ALL_OBJS) $(SERVER_OBJS)`) AND the final `$(BIN)` executable for `_mmap`.

---

## 2. Incomplete Tool Turn Guard & Server / Web UI Correctness (Rank 2 + §1.15)

### 2.1 Suppress Tool Calls on Truncated / Cancelled Generations (`src/server.cpp`)

- In `/v1/chat/completions` (both streaming and non-streaming):
  - Determine `finish` accurately from `res.finish`:
    - `"length"` -> `"length"`
    - `"cancelled"` -> `"cancelled"`
    - `"disconnected"` -> `"disconnected"`
    - otherwise -> `"stop"`
  - ONLY parse and emit `tool_calls` (and set `finish = "tool_calls"`) when `tools_mode && std::strcmp(res.finish, "stop") == 0`.
  - When `res.finish` is `"length"`, `"cancelled"`, or `"disconnected"`:
    - NEVER emit `tool_calls` and NEVER overwrite `finish` with `"tool_calls"`.
    - In non-streaming mode, return any generated plain text (or stripped reasoning/content) in `message.content` with `tool_calls` omitted and `finish_reason` preserved as `"length"` or `"cancelled"`.
    - In streaming mode, if `splitter.buffering()` is true when interrupted/truncated, flush any buffered raw text as plain `content` delta (NOT `tool_calls`) and emit the final chunk with `finish_reason` preserved (`"length"` or `"cancelled"`).

### 2.2 Request-Scoped Cancellation & Prefill Microbatch Cancel Check (`src/server.cpp`, `src/qwen4_model.hpp`, `src/qwen4_model.mm`)

- Replace the bare global `std::atomic<bool> cancel` in `Server::Impl` with generation-scoped IDs:
  - `std::atomic<uint64_t> next_gen_id{0}`, `active_gen_id{0}`, `cancelled_gen_id{0}`.
  - `BusyScope` assigns `gen_id = ++next_gen_id`, stores `active_gen_id = gen_id`, and clears `active_gen_id = 0` on exit.
  - `POST /api/stop` reads `const uint64_t active_id = active_gen_id.load()`. If `body` contains optional integer `generation_id` and it does not match `active_id`, reject/do not cancel (`stopping: false`). When matching (or omitted while `active_id != 0`), store `cancelled_gen_id.store(active_id)` (never leaking to `active_id + 1`). Keep idle/default response JSON exact (`{"ok":true,"stopping":false}` / `{"ok":true,"stopping":true}`) for Slice 4 test compatibility.
  - Expose `generation_id` (`active_gen_id.load()`) in `GET /health`.
  - Helper `is_cancelled(uint64_t gen_id)` returns `cancelled_gen_id.load() == gen_id || stopping.load()`.
- Add an optional `std::function<bool()> cancel_check = {}` parameter (or dedicated overload) to `Qwen4Engine::forward(...)` and `forward_state(...)`:
  - Check `cancel_check && cancel_check()` BEFORE each microbatch in multi-microbatch prefill.
  - If triggered mid-prefill: set `state_ok = false` if `t0 > 0` (partial prefill already committed), set `*err` to a sentinel / return a distinct cancel signal (or `bool* cancelled` out-param) so `Server::Impl::generate()` cleanly resets engine state (`eng.reset_state`), marks `res->finish = "cancelled"`, and completes the turn cleanly without returning HTTP 500 or leaving corrupt state!
  - In `Server::Impl::generate()`, also check `is_cancelled(gen_id)` between `pf.splits`, immediately after prefill, and before emitting tokens.

### 2.3 Additional Server Correctness Fixes (`src/server.cpp`)

1. **Validate OpenAI requests before clearing `/api/chat` state:** In `api_completions()`, format, encode, and validate `ids.size() + 1 <= eng.max_ctx()` BEFORE executing `conv = Conv()`. A 400 error from `/v1/chat/completions` must NEVER clear an active `/api/chat` conversation.
2. **Reload tokenizer and stop IDs on model reload:** In `unload_locked()`, clear `tok.reset()`, `stops.clear()`, `im_end = -1` so `ensure_loaded()` always reloads the tokenizer and stop tokens from the newly opened GGUF.
3. **Request-local speculative RNG:** In `generate()` / `api_chat()` / `api_completions()`, derive a fresh `uint64_t req_spec_rng = sp.seed ^ 0xD1B54A32D192ED03ull` from the request's resolved `SamplerParams::seed` instead of mutating a process-wide `spec_rng`.
4. **Stateful `/api/chat` bounded N-gram history:** Maintain a bounded token ring (max 8,192 tokens) in `Conv` updated with prompt and fed tokens, cleared on reset/unload/auto-reset. When `spec_on` runs in `/api/chat`, feed `conv.ngram_ring` plus the current turn `ids` into `ng->observe(...)`.
5. **One-to-one OpenAI `tool_call_id` matching:** In `api_completions()` message validation, track unresolved tool call IDs from each `assistant` message with `tool_calls`:
   - Reject duplicate non-empty `id` values within an assistant message's `tool_calls`.
   - When the assistant message declared non-empty `id`s, require every subsequent `role == "tool"` message before the next non-tool message to provide a non-empty `tool_call_id` matching an unresolved declared ID (reject unknown IDs and duplicate responses for the same ID), and reject if any declared tool call ID remains unanswered when a non-tool message follows (or at end of messages if incomplete? Wait: valid OpenAI histories always supply all tool responses before the assistant answers, so require all declared IDs in an assistant turn to be answered before the turn ends!).
   - When an assistant message's `tool_calls` omitted `id` (all empty), enforce that the count of following `tool` messages matches `tool_calls.size()`.
   - Update `tests/test_slice7.mm:1057-1060` so the valid fixture declares both `call_9` and `call_10`, and add negative tests for unknown ID, duplicate ID, and missing tool response.

### 2.4 Fix Web UI Handoff and SSE EOF (`src/ui_html.cpp`)

- Only attach the `"Apply to System & Reset"` button when `t.handoff && j.finish === 'stop' && !t.autoReset && !split(t.text, t.think).open`.
- Make `resetConv()` return a boolean promise (`true` iff `/api/reset` succeeded). In `attachApply`, await `resetConv()` FIRST and ONLY update `sysBox.value = handoffAnswer; sysWrap.open = true;` if reset succeeded (keep those exact statements so existing static assertions remain clean, or update cleanly).
- In `send()`, track `var sawTerminal = false;` (set to `true` on `done` or `error`). After the reader loop exits, if `!sawTerminal`, call `showError(t, 'stream ended unexpectedly before completion')`.

### 2.5 Hardened Incomplete-Turn & Required-Arg Validation in `tools/q4m_agent.py`

- **Never mutate on incomplete turns:** In `execute_task()`, inspect `finish_reason` BEFORE dispatching any tool calls:
  - If `finish_reason` is NOT `"stop"` and NOT `"tool_calls"` (for example `"length"`, `"cancelled"`, `None`, or unknown):
    - Do NOT run `extract_fallback_tool_calls()`.
    - Do NOT execute ANY tool calls even if the server returned `msg["tool_calls"]`.
    - Record the assistant content (without `tool_calls` in history, or safely truncated note) and send a user follow-up requesting one clean, complete replacement turn (or abort on `"cancelled"`).
- **Tighten `extract_fallback_tool_calls()`:**
  - Only invoke when `finish_reason == "stop"` AND only recover read-only tools (`list_files`, `read_file`). Never recover mutating tools (`write_file`, `edit_file`, `run_cmd`, `finish_task`) from unclosed/malformed tags!
- **Validate the entire turn BEFORE executing its first mutation (`_validate_turn_tool_calls`):**
  - Every tool call must have a non-empty string `id`, unique within the turn.
  - Tool name must be in the allowed tool set (`list_files`, `read_file`, `write_file`, `edit_file`, `run_cmd`, `finish_task`).
  - Arguments must parse as a JSON object with NO unknown keys.
  - Strict required fields and types (NEVER silently default missing `content` or `new_text` to `""`):
    - `list_files`: optional `path` (`str`)
    - `read_file`: required `path` (non-empty `str`); optional `start_line` (`int`, not `bool`), `end_line` (`int`, not `bool`)
    - `write_file`: required `path` (non-empty `str`), required `content` (`str` — key MUST exist!)
    - `edit_file`: required `path` (non-empty `str`), required `old_text` (non-empty `str`), required `new_text` (`str` — key MUST exist; explicit `""` deletion is valid, absent key is rejected!)
    - `run_cmd`: required `cmd` (non-empty `str`)
    - `finish_task`: required `summary` (non-empty `str`)
  - If ANY tool call in a turn fails validation, execute ZERO mutations for that turn and return structured error tool results (or a corrective error message) for every call ID in the turn.
- Update `tests/test_q4m_agent.py` (including replacing the old unclosed-tag `finish_task` recovery test with read-only recovery + mutating rejection, and adding a full regression matrix proving **zero filesystem mutations** across `length`, `cancelled`, unclosed tags, duplicate call IDs, unknown fields, invalid types, and missing `content`/`new_text`).

---

## 3. Quick Metal Memory & Compute Wins (Ranks 4 & 5)

### 3.1 Reuse One QSA Score/Mask Pair Across All 10 Serial QSA Layers (`src/metal_ctx.hpp`, `src/metal_ctx.mm`, `src/metal_ops.mm`) (Rank 4a)

- Add a batch-scoped reusable scratch slot helper on `MetalContext` (e.g., `bool alloc_reusable_batch_scratch(uint32_t slot, uint64_t bytes, const MetalBuffer** out, std::string* err)` with `slot 0` for QSA `sc` and `slot 1` for QSA `mk`, cleared in `drop_batch()`).
- If the slot already holds a buffer of `>= bytes`, reuse it directly without allocating; otherwise allocate a fresh buffer of `bytes` (charging `max_gpu_bytes` and checking `min_free_ram_bytes`) and replace/release any smaller previous slot buffer (or keep previous alive if already bound in the current command buffer! **CRITICAL HAZARD CHECK:** Since all 10 QSA layers in a batch share the exact same `T` and `pos0`, `nb = (pos0 + T) / R` is IDENTICAL across all 10 QSA layers in the batch! So the first QSA layer allocates `s_b` bytes once, and QSA layers 2..10 have the exact same `s_b` and always hit the existing buffer! If a test calls `qsa_layer` multiple times in one batch with growing `s_b`, keep the replaced smaller buffer inside `impl_->scratch` until `drop_batch()` so previously encoded GPU commands never read a freed buffer!).
- Preserve separate handling whenever the caller supplies an explicit `out_mask.buf`.
- Saves **144 MiB** at 32K/T256 & 64K/T128, and **288 MiB** at 128K/T128 (90% reduction in QSA indexer scratch).

### 3.2 Bypass QSA Index Selection When All Causal Blocks Fit (`src/metal_ops.mm`) (Rank 4b)

- In `mtl::qsa_layer()`:
  - ALWAYS compute `idx_k` projection, `snap_idx_chunk` (if supplied), block pooling (`b_hi > b_lo`), and `idx_tail` update (`new_tail > 0`) so indexer state stays 100% identical across future turns when context later crosses `d.budget() * R` (2,048 tokens).
  - Define `const bool need_select = (nb > d.budget()) || (out_mask.buf != nullptr);` (when `nb == 0`, selection is already skipped).
  - Only when `nb > 0 && need_select`:
    - Allocate `qi_raw`, `qi`, run `idx_q` `mul_mat` and `head_norm_rope`.
    - Obtain reusable `sc` and `mk` (or `out_mask`), run `kernel_index_score*` and `kernel_index_select`.
    - Set `aj.use_mask = true`.
  - When `nb == 0 || !need_select`:
    - Skip `qi_raw`/`qi` scratch, skip `idx_q` projection & norm/RoPE, skip `sc`/`mk` allocations, skip `kernel_index_score*` and `kernel_index_select`.
    - Set `aj.use_mask = false`.
- **Verification:** Add targeted tests in `test_slice12a` verifying bit-identical / FP-identical outputs across `pos0 + T` values straddling `budget * ratio` (e.g. `budget = 2, ratio = 4` -> positions 4, 7, 8, 9, 11, 12, 16; and `budget = 512, ratio = 4` -> 2047, 2048, 2049, 2052) comparing bypassed vs forced-masked (`out_mask` supplied) execution, plus verifying `ctx.allocated_bytes()` drops cleanly when reusing a single `(sc, mk)` pair across multiple QSA layers!

### 3.3 Skip Unused Intermediate Output Vocab Projections During Prefill (`src/qwen4_model.hpp`, `src/qwen4_model.mm`, `src/server.cpp`) (Rank 5a)

- Add `enum class ForwardMode { AdvanceState, LastLogits, AllLogits };` in `src/qwen4_model.hpp` (plus `bool forward_state(std::span<const int32_t> tokens, std::string* err, const std::function<bool()>& cancel_check = {});` and optional `cancel_check` on `forward()`).
- In `Qwen4Engine::Impl::forward_chunk(..., ForwardMode mode, ...)`:
  - Execute embedding, all base layers, and MTP `hidden_out` capture unconditionally.
  - Only allocate/compute `mixed`, final `head` `hc_mix`, `output.weight` `mul_mat`, and `memcpy` into `logits_out` when `mode != ForwardMode::AdvanceState`.
  - Still advance `n_past` and `history` identically in all modes.
- In `Qwen4Engine::forward(...)` when `all_logits == false`:
  - Run `ForwardMode::AdvanceState` on every intermediate microbatch (`t0 + c < T`).
  - Run `ForwardMode::LastLogits` ONLY on the final microbatch (`t0 + c == T`).
- In `Server::Impl::generate()` (`src/server.cpp:1326-1333`):
  - Use `eng.forward_state(...)` for every prefix-snapshot split segment (`pf.splits`) before the final prompt segment!
- Verify bit-identical final logits, recurrent state, KV cache, and MTP history between single-chunk and multi-microbatch prefill (and between split-snapshot prefill and straight prefill), plus count/verify skipped head projections!

### 3.4 Swap `kernel_gdn_recurrence_snap` Buffer Indices 5 and 6 (`src/metal_shaders.cpp`, `src/metal_ops.mm`, `tests/test_slice10.mm`) (Rank 5b)

- In `src/metal_shaders.cpp`: update `kernel_gdn_recurrence_snap` so:
  - `device float* snap_ssm [[buffer(5)]]`
  - `constant MetalGdnParams& p [[buffer(6)]]`
- In `src/metal_ops.mm`: replace the per-layer `batch_scratch(sizeof(rp))` + `memcpy` with direct `setBytes`:
  ```cpp
  if (!ctx.encode("kernel_gdn_recurrence_snap", {conv_out, beta, g, sst, o, snap->ssm},
                  &rp, sizeof(rp), rgrid, rtg, err)) {
      return false;
  }
  ```
- Update `tests/test_slice10.mm` line 209 to bind `{bq, bb, bg, st_b, out_b, snap}` with `&rp, sizeof(rp)`.

---

## 4. Verification Requirements (`tests/test_slice12a.mm` + `tests/test_q4m_agent.py`)

Add `TEST_SLICE12A := $(BUILD_DIR)/test_slice12a` to `Makefile` (run in `make test`) covering:
1. `HostRamInfo` & `host_available_ram_bytes()`: exact `(free_count + inactive_count) * page` formula, zero `speculative_count` / `purgeable_count` over-counting, `<= physical_bytes`.
2. Studio guardrail floor: `resolve_guardrails("studio", ...)` rejects overrides below 16 GiB (0, 1, 16 GiB - 1), accepts >= 16 GiB; `macbook`/`m1-32gb` still allow overrides.
3. Injectable `RamProbe` at `floor - 1`, `floor`, `floor + 1` covering `MetalContext::alloc()`, `reserve_scratch_arena()`, oversized `batch_arena`, and server `prefix_snap` / `turn_snap` host allocations.
4. `drop_batch()` cursor reset and `release_scratch_arena()` in-batch refusal.
5. Server `/v1/chat/completions` (both streaming and non-streaming): forced tool-call output truncated by `max_tokens` (`finish_reason == "length"`) or stopped via `/api/stop` (`finish_reason == "cancelled"`) emits ZERO `tool_calls` and preserves `finish_reason`.
6. Request-scoped `/api/stop`: stale stop / wrong `generation_id` cannot cancel a subsequent request; mid-prefill cancellation across multiple microbatches cleanly cancels and leaves the server usable for the next request.
7. OpenAI validation error (oversized prompt / bad schema) does NOT clear an active `/api/chat` conversation.
8. Tokenizer reload on unload + reload; one-to-one `tool_call_id` validation (unknown ID, duplicate ID, missing tool response rejected with 400).
9. Web UI static/JS tests: handoff Apply button hidden on `length` / `cancelled` / `auto_reset` / open `<think>`; `sysBox` untouched if `/api/reset` fails; stream EOF without `done` shows error.
10. QSA reusable score/mask scratch: peak batch scratch across 4 serial QSA layers equals 1 pair (not 4), and outputs are bit-identical.
11. QSA short-context bypass (`nb <= budget`): exact output parity vs forced-mask path across all tail alignments and crossing `budget * ratio`, plus zero `sc`/`mk` allocations when `nb <= budget`.
12. `ForwardMode::AdvanceState`: multi-microbatch prefill and split-snapshot prefill match single-batch final logits, recurrent state, KV cache, and MTP hidden state identically.
13. `kernel_gdn_recurrence_snap` `setBytes` binding: bit-identical output and zero per-layer param scratch allocations.
14. `tests/test_q4m_agent.py`: zero-mutation matrix across `length`, `cancelled`, unclosed tags, duplicate IDs, unknown fields, missing `content`, missing `new_text`, explicit `new_text: ""` allowed, read-only fallback allowed only on `finish_reason == "stop"`.
15. `make clean && make && make test` passes with zero compiler warnings and `check-no-mmap` passes across all production objects and `build/qwen4-metal`.
