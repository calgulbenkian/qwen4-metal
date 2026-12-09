# MILESTONE 2 — `q4m-agent`: Co-Designed Local Autonomous Harness

Binding specification for PR #8 (`feature/m2-q4m-agent-harness`, branching from `main` @ `eefad24`).

## 1. Purpose
Automate the optimal `qwen4-metal` operating playbook (Plan with `think: true` -> Build 1 deliverable per task with `think: false` -> execute sandboxed file/command tools -> verify tests -> auto-compact at 75% context) in a zero-dependency, Python 3.9+ stdlib-only local CLI harness (`tools/q4m_agent.py`) co-designed with Slice 7's `/v1/chat/completions` tool calling and prefix snapshot cache.

## 2. Constraints & Safety
1. **Zero third-party dependencies:** Python 3.9+ standard library only (`urllib.request`, `json`, `subprocess`, `pathlib`, `argparse`, `os`, `re`, `time`).
2. **Loopback-only by default:** Refuses any `--base-url` whose host is not `127.0.0.1` or `localhost` unless `--allow-remote` is explicitly passed.
3. **Strict workspace sandbox:** `list_files`, `read_file`, and `write_file` resolve realpaths and fail closed on any path escaping `--workspace` (including `..` and symlink traversal) or touching `.git/`.
4. **Bounded outputs:** `read_file` caps reads at `250` lines / `12,000` chars per call; `run_cmd` enforces `--cmd-timeout` (default `60 s`) and caps output to `4,000` chars (preserving head + tail so test tracebacks remain visible).
5. **Engine co-design (`src/server.hpp`, `src/server.cpp`):** Live multi-turn dogfooding on M4 Pro revealed that stateless OpenAI tool loops break naive append-only `live_ids` matching at the assistant boundary (`<think>\n\n</think>\n\n` omission + compact JSON re-serialization), causing every turn to fall back to the static system+tools snapshot (`13.5%` cache rate). Milestone 2 adds a bounded single-slot host-RAM **pre-assistant-boundary checkpoint** (`turn_snap`, capped at `kTurnSnapMaxTokens = 16384` and `kTurnSnapMaxHostBytes = 512 MiB`, gated on `min_free_ram_bytes` headroom, freed by `/api/chat`, `/api/reset`, `/api/unload`, and idle unload) so multi-turn agent loops reuse the entire prior prompt up to `<|im_start|>assistant\n` with 0-diff stateless parity and 0 MB extra GPU RAM. Unit tests live in `tests/test_slice7.mm` (multi-turn `turn_snap` parity + cache hit + invalidation) and `tests/test_q4m_agent.py` (wired into `make test-agent` and CI).

## 3. Co-Designed Workflow
1. **Health & Repo Survey:** Reads `GET /health` to learn live `max_ctx`; scans workspace tree (`<= 200` files, skipping `.git`, `build`, `__pycache__`, `.pytest_cache`, `models`).
2. **Phase 1 (Plan — `think: true`):** Produces a JSON task list (`tasks`: `id`, `title`, `files`, `verify_cmd`, `acceptance`) and writes `PLAN.md` in the workspace.
3. **Phase 2..N (Build & Verify — `think: false` + OpenAI `tools`):**
   - Uses a constant system prompt + tool schema (`>= 120` tokens) across every task so Slice 7's single-slot host-RAM `prefix_snap` restores in milliseconds instead of re-prefilling.
   - Within each task, `think: false` preserves exact append-only prefix reuse across tool turns.
   - Tools: `list_files`, `read_file`, `write_file`, `run_cmd`, `finish_task`.
   - Before accepting `finish_task`, the harness independently runs the task's `verify_cmd` (if present); non-zero exit returns the failure output to the model for repair.
   - Auto-Continue on `finish_reason == "length"`.
   - Auto-Compaction when `usage.total_tokens >= compact_ratio * max_ctx` (default `0.75`): requests a concise `<= 20`-line Handoff Spec (`think: false`, `max_tokens: 1024`), compacts history to `[system, handoff + task]`, and resumes cleanly.
4. **Telemetry:** Emits structured JSON summary (`tasks_total`, `tasks_completed`, `total_turns`, `total_tool_calls`, `total_prompt_tokens`, `total_cached_tokens`, `cache_hit_ratio`, `compactions`, `elapsed_s`, `final_verify_ok`).
