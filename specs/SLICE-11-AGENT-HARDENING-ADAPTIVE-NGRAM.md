# Slice 11 — Agent Harness Hardening & Adaptive N-Gram Speculation

## 1. Motivation (Observed in Live M4 Pro Dogfooding)

Running `q4m-agent` against a live `qwen4-metal --profile macbook --kv-cache nvfp4 --spec-ngram 8 --serve` instance on a 48 GiB M4 Pro MacBook Pro exposed two distinct operational bottlenecks:

1. **Unconditional `--spec-ngram 8` slows low-overlap greenfield coding (~20.8 tok/s at 27.9% accept vs. ~36–38 tok/s baseline):** `NgramDrafter::draft()` unconditionally triggers a `1 + K` (`T = 9`) verification batch on every 3-token match (including common Python tokens such as `self.` or `\n    `). On low-overlap generation, repeated zero-accept verify batches activate ~3–4x more MoE experts per token than single-token decode without recovering tokens.
2. **Agent harness repair friction and repetition loops (`0/4` tasks completed in 49 turns):**
   - Without a targeted `edit_file` tool, fixing a one-line bug inside a 360-line file required regenerating the entire file (~3,500 tokens) via `write_file`.
   - Under low temperature (`0.1`) with `think=False`, the model repeated `run_cmd` (`exit=0`) 7–8 times in a row without creating missing target files or calling `finish_task`.
   - Planners emitted bare `python` and `pytest` commands that fail (`exit 127`) or miss `~/.local/bin` on stock macOS shells.
   - `run_cmd` logs hid the executed command string and summary output, making live diagnosis opaque.
   - `finish_task` checked `verify_cmd` without confirming that target `files` actually existed on disk, and `final_verify` failures had no bounded integration-repair pass.

## 2. Design & Invariants

### 2.1 Lossless Adaptive N-Gram Controller (`src/speculative.hpp`)
- Add `bool adaptive_ngram = true` to `SpecConfig` with a non-explicit default constructor `constexpr SpecConfig() noexcept = default` plus `explicit constexpr SpecConfig(uint32_t ng, uint32_t m = 0, bool adapt = true)` (zero `-Wmissing-field-initializers` warnings under `-Wall -Wextra -Werror`, no accidental `int` conversion).
- Inside `spec_decode()`, when `cfg.adaptive_ngram` is enabled and `cfg.ngram > 0`:
  - Track `ng_k` (starts at `cfg.ngram`, floor `min(cfg.ngram, 2)`), `ng_miss_streak`, and `ng_cooldown`.
  - When `ng_cooldown > 0`: skip `ng.draft()` (falling through to MTP if enabled, else single-token `eng.forward()`), decrementing `ng_cooldown` by `1 + vr.accepted` on an MTP burst or `1` on a single-token step so cooldown counts emitted tokens consistently. Every emitted token is still pushed into `ng` so history stays exact.
  - When `ng_cooldown == 0`: require `min_match = (ng_miss_streak >= 2 ? 4 : 3)` and draft up to `min(ng_k, kmax)` tokens.
  - After N-gram verification (`!from_mtp`):
    - Hit (`vr.accepted >= 2 || vr.accepted == dr.tokens.size()`): `ng_miss_streak = 0`, `ng_k = min(cfg.ngram, ng_k + 2)` (keeps high-overlap code edits pinned at full `cfg.ngram`).
    - Marginal (`vr.accepted == 1`): `ng_miss_streak = 0`, `ng_k = min(ng_k, max(floor_k, cfg.ngram / 2))`.
    - Miss (`vr.accepted == 0`): `++ng_miss_streak`, `ng_k = max(floor_k, ng_k / 2)`, and if `ng_miss_streak >= 3`, `ng_cooldown = 4 << min(ng_miss_streak - 3, 2)` (4, 8, 16 tokens).
- **Exactness invariant:** Every accepted or fallback token goes through the exact same verification / sampling path; greedy output and final engine state remain bit-for-bit identical to non-speculative decoding, and stochastic output preserves exact target distribution. Zero heap allocations.

### 2.2 Hardened `tools/q4m_agent.py` (Stdlib-Only Python)
- **`edit_file(path, old_text, new_text)` tool:** Exact unique-match search-and-replace confined by `WorkspaceSandbox.resolve_path(..., for_write=True)` (blocks traversal, symlink escape, hard-linked files via `st_nlink > 1`, workspace root overwrite, and case-insensitive `.git/` access; opens with `O_NOFOLLOW`, decodes strict UTF-8, writes atomically via `O_CREAT|O_EXCL|O_NOFOLLOW` temp file + `os.replace`). Fails closed on missing file, empty `old_text`, non-string `new_text`, zero matches, or ambiguous (>1) matches.
- **Duplicate-call & `run_cmd`-spiral loop breaker:**
  - Tracks canonical signatures of read/list/run calls since the last file modification (via `write_file`, `edit_file`, or detected workspace file changes during `run_cmd`). Exact duplicate calls are blocked with structured recovery instructions instead of re-executed, incrementing `telemetry.loop_breaks` and bumping temperature (`max(next_temp, 0.3)`) for the next turn.
  - Tracks consecutive read-only `run_cmd` calls without a file edit; at `>= 3` (or after an exact-matched passing `verify_cmd` when all target files exist), injects explicit guidance inside the tool response (preserving OpenAI message ordering and `turn_snap` prefix reuse) and bumps temperature (`max(next_temp, 0.25)`).
- **Environment & shell command hygiene (zero command-string rewriting):**
  - `WorkspaceSandbox.run_cmd()` appends (never prepends) `~/.local/bin` and a private `0700` fallback shim directory (`python` -> `sys.executable`, `pytest` -> `sys.executable -m pytest`) to the end of `PATH`, so existing system/venv binaries always win and bare `python`/`pytest` (including `VAR=1 pytest`, `env python`, `python&&pytest`) work natively without mutating command strings, quotes, or heredocs.
  - Planner prompt mandates `python3` / `python3 -m pytest` and runtime behavioral checks (not import-only checks); `extract_plan_tasks()` safely wraps string `"files"` values into a single-element list.
- **Target-file enforcement & bounded repair pass:**
  - `finish_task` (and prose-turn fallback) rejects completion if any required path in `task["files"]` does not exist inside the workspace.
  - If `final_verify` fails, `Q4MAgent.run()` executes one bounded integration repair task (`--repair-steps`, default `4`, `0` disables) with the exact failing output before re-checking `final_verify`.
- **Transparent 1-line tool logs:** Every `write_file`, `edit_file`, `run_cmd`, and loop-break prints concise action + exit/summary output on stderr (never logging secrets).

## 3. Acceptance & Verification
- `make clean && make && make test` passes with zero compiler warnings (`-Wall -Wextra -Werror`) and all prior 12,945+ C++ checks plus new adaptive N-gram parity/backoff tests in `tests/test_slice10.mm` and new harness unit tests in `tests/test_q4m_agent.py`.
- Live end-to-end dogfood on M4 Pro MacBook Pro (`~/q4m-test-redteam`, `nvfp4` + `--spec-ngram 8`) completes all tasks cleanly, passes `final_verify` (`python3 -m pytest -q`), and recovers decode throughput on greenfield code without hurting code-edit speculative speed.
