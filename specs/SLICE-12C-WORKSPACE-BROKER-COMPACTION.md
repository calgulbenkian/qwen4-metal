# Slice 12C: Hardened Workspace Broker, Predictive Compaction, Server Control Hooks & `--events-jsonl` Protocol

**Base commit:** `039b815` (`main`, post-Slice 12B)
**Branch:** `feature/s12c-workspace-broker-predictive-compaction`
**Scope:** Ranks 7 and 9 from the holistic audit plus the lightweight local server control hooks (`POST /api/tokenize`, `--ready-fd`, `--auth-token-fd`, pre-split snapshot size estimation) required by both the hardened agent broker and the upcoming Slice 12D native SwiftUI app.

## 0. Hard Invariants (Never Violate)

1. Zero external runtime dependencies: stock Apple Command Line Tools (`clang++ -std=c++20 -O3 -Wall -Wextra -Werror`, Metal, Foundation) and Python 3 standard library only.
2. Zero `mmap` anywhere (`check-no-mmap` must pass across all production objects and `build/qwen4-metal`), zero resident Engram RAM by default (`engram_cache_bytes == 0`), strictly `127.0.0.1` loopback, zero prompt/reply disk logging, zero disturbance to Studio Ollama.
3. All 7 existing Metal kernel inventory lists untouched. All existing test suites (`test_smoke`, `test_slice1`..`test_slice10`, `test_slice12a`, `test_slice12b`, `test_q4m_agent.py`, `check-no-mmap`, `check-headers`) must pass with zero regressions, plus new `test_slice12c` and expanded Python broker/harness tests.

---

## 1. Local Server Control Hooks (`src/server.hpp`, `src/server.cpp`, `src/main.mm`, `src/qwen4_model.hpp`, `src/qwen4_model.mm`)

### 1.1 Pre-Split Snapshot Size Estimation (`Qwen4Engine::estimate_snapshot_bytes`)

- Add `uint64_t Qwen4Engine::estimate_snapshot_bytes(uint32_t n_tokens) const` returning the exact host byte count `save_snapshot()` would occupy at `n_past == n_tokens` (0 when unloaded).
- In `Server::Impl::api_completions()`, BEFORE pushing `turn_end` onto `pf.splits`, check `eng.estimate_snapshot_bytes(turn_end) > opt.turn_snap_max_host_bytes`. When exceeded, do NOT introduce an unnecessary prefill split boundary; instead increment `++turn_stats.skips_cap`, set `turn_reason = "cap"`, and prefill straight through!

### 1.2 Bounded Local Token Counting (`POST /api/tokenize`)

- Add `POST /api/tokenize` on `127.0.0.1` (same Host/Origin and auth checks as `/api/*`):
  - Accepts JSON object with either:
    - `{"text": "..."}` (encodes raw text using `tok->encode(..., parse_special=true)`), OR
    - `{"messages": [...], "tools": [...], "think": false}` (formats with `format_chat` / `format_chat_with_tools` using the exact same validation & rendering as `/v1/chat/completions`, then encodes!).
  - NEVER runs a forward pass and NEVER clears or mutates `/api/chat` `conv` or `live_ids`!
  - If the model is currently unloaded, lazily loads ONLY the tokenizer from `opt.model_path` (lightweight GGUF metadata read, NO GPU weight load!) or uses the loaded tokenizer when `tok` is present.
  - Returns HTTP 200 JSON:
    ```json
    {
      "ok": true,
      "tokens": 1234,
      "max_ctx": 32768,
      "turn_snap_estimated_bytes": 115343360,
      "turn_snap_max_host_bytes": 536870912,
      "turn_snap_eligible": true
    }
    ```
    (`turn_snap_estimated_bytes` is `eng.estimate_snapshot_bytes(tokens)` when loaded, or `0` when unloaded; `turn_snap_eligible` is `opt.turn_snap_max_host_bytes > 0 && tokens >= kPrefixMinTokens && tokens <= kTurnSnapMaxTokens && (est == 0 || est <= opt.turn_snap_max_host_bytes)`).

### 1.3 Inherited Readiness Pipe (`--ready-fd`) & Ephemeral Bearer Auth (`--auth-token-fd`)

- In `ServerOptions` (`src/server.hpp`) and CLI (`src/main.mm`):
  - `std::string auth_token;` (populated by `--auth-token-fd <fd>`, reading up to 4096 bytes from the inherited fd, trimming trailing `\r\n`, and closing the fd; fails closed if fd unreadable or empty; NEVER passed as a CLI string value).
  - `int ready_fd = -1;` (populated by `--ready-fd <fd>`).
- **Bearer auth enforcement (`src/server.cpp`):**
  - When `opt.auth_token` is non-empty, EVERY request to `/health`, `/api/*`, and `/v1/*` (and `/` if desired, or all API/health routes plus `/`) MUST include `Authorization: Bearer <token>` verified via constant-time byte comparison (`ct_equal`). Missing or invalid token returns HTTP `401 Unauthorized` (`{"error":"unauthorized"}`).
  - When `opt.auth_token` is empty (default), existing unauthenticated loopback behavior is 100% unchanged.
- **Structured readiness pipe (`src/server.cpp` / `src/main.mm`):**
  - When `opt.ready_fd >= 0`, immediately after `listen()` binds `127.0.0.1:<bound_port>` (works with `--port 0`!), write one single JSON line:
    `{"ok":true,"pid":<pid>,"port":<bound_port>,"profile":"<profile>","max_gpu_bytes":<u64>,"min_free_ram_bytes":<u64>,"max_ctx":<u32>,"lazy_load":<bool>,"auth_required":<bool>}\n`
    to `ready_fd` and close `ready_fd`.
  - Never print secrets (`auth_token`) to logs, stderr, or `ready_fd`.

---

## 2. Typed Workspace Broker (`tools/q4m_broker.py`) (Rank 7a)

Create a zero-dependency Python stdlib module `tools/q4m_broker.py` implementing `WorkspaceBroker`:

### 2.1 Descriptor-Relative Filesystem Sandbox (`dir_fd` + `O_NOFOLLOW`)

- Open canonical workspace root once with `os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)` (closed cleanly via context manager / `close()`).
- Traverse every relative path component step-by-step using `dir_fd` and `O_NOFOLLOW`:
  - Reject absolute paths, `..`, NUL bytes, empty components, `.git` at any depth, and ANY symlink anywhere along the path (both parent dirs and leaf).
  - For reads (`read_file`): open leaf with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `fstat(fd)` to verify `S_ISREG(st.st_mode)` (rejects FIFOs/sockets/devices without ever blocking!), reject binary files cleanly (NUL byte detection in bounded read), and stream line-by-line enforcing both line-range (`start_line..end_line`) AND hard byte cap (`max_read_bytes`, default 64 KiB) **while reading** (never slurping an oversized file into memory first!). Compute a deterministic revision token (`sha256:<16-hex>`) for regular files up to a safe cap (default 4 MiB) and return `revision` + `workspace_revision`.
  - For writes (`write_file`):
    - Reject hard-linked existing targets (`st_nlink > 1`), non-regular files, and symlinks via `dir_fd` + `O_NOFOLLOW`.
    - Preserve existing file permission mode (`stat.S_IMODE(st.st_mode)`) when overwriting an existing file (preserving executable bits!), and use restrictive `0o600` (or `0o644` masked by umask) when creating a new file.
    - Detect identical content no-op writes (`unchanged: true`, do not bump workspace revision as false progress!).
    - Write atomically via a temporary file opened in the target parent `dir_fd` (`O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY`), `fsync`, and `os.replace(tmp, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)`.
    - Re-check parent directory identity and return updated `revision`, `workspace_revision`, `lines_added`, `lines_removed`, `unchanged`.
  - For edits (`edit_file`):
    - Require `old_text != new_text` (reject no-op edits with clear error).
    - Open via `dir_fd` + `O_NOFOLLOW | O_NONBLOCK`, `fstat` for `S_ISREG` and `st_nlink == 1`, enforce size limit before reading, compute current `revision`.
    - If `expected_revision` is provided OR the file was previously read in this broker session and changed externally (stale revision), fail closed with `"stale_revision"` and return the current revision so the model must re-read before editing!
    - Detect **overlapping** matches as well as non-overlapping matches (search with `pos = text.find(old_text, pos + 1)` — e.g., `"aba"` inside `"ababa"` has 2 overlapping matches and MUST be rejected as ambiguous!).
    - Commit atomically through parent `dir_fd`, preserving existing permissions, and update per-file revision records and `workspace_revision`.
  - Track per-file revisions and monotonic `workspace_revision` inside the broker (eliminating redundant double full-tree `workspace_fingerprint()` scans on every broker-mediated write/edit!).
  - Maintain a read cache keyed by `(norm_path, start_line, end_line, file_revision)` so identical unchanged reads can be flagged cleanly without repeated disk work.

### 2.2 Typed Verification Command Broker (Arbitrary `shell=True` OFF by Default)

- Define locally trusted verification profiles (`VerifyCommand(id, argv, description, timeout_s)`):
  - Built-in safe verification IDs (resolved to fixed executables + `argv` arrays, `shell=False`!):
    - `pytest`: `[sys.executable, "-m", "pytest", "-q"]`
    - `unittest`: `[sys.executable, "-m", "unittest", "discover", "-v"]`
    - `python_compile`: `[sys.executable, "-m", "compileall", "-q", "."]`
    - `make_test`: `["make", "test"]`
  - Support registering explicit local argv commands from CLI (`--verify-cmd-spec id=cmd...` or parsing trusted operator-supplied `--final-verify` via `shlex.split` into a fixed argv list, NEVER executing model-supplied arbitrary shell strings by default!).
- **Process execution contract (`run_verify(verify_id)`):**
  - `shell=False` with fixed executable and `argv` array.
  - Minimal sanitized environment: ONLY `PATH`, `HOME` (or workspace/safe temp), `TMPDIR`, `LANG`, `LC_ALL`, `PYTHONUNBUFFERED` (plus optional safe venv `PATH` entry if `sys.executable` lives in a venv — NEVER inheriting parent API keys, SSH sockets, tokens, or arbitrary env vars!).
  - `stdin=subprocess.DEVNULL`, `start_new_session=True` (own process group).
  - Bounded streaming output reader (reads stdout/stderr incrementally in chunks and stops retaining once byte cap — e.g. 64 KiB — is reached, preventing OOM from noisy child output).
  - On timeout or cooperative cancellation: send `SIGTERM` to the entire process group (`os.killpg`), wait briefly, escalate to `SIGKILL` if needed.
  - Record exact `tested_revision = workspace_revision` alongside `exit_code`, normalized `failure_signature` (hashed/normalized error summary), `duration_ms`, and `passed: exit_code == 0`.
- **Legacy opt-in (`--allow-unsafe-shell`):**
  - Arbitrary `run_cmd` (`shell=True`) is **DISABLED by default**! The model's default tool schema exposes `list_files`, `read_file`, `write_file`, `edit_file`, `run_verify`, and `finish_task`.
  - Passing `--allow-unsafe-shell` explicitly opts into exposing `run_cmd` (still using minimal env, process-group kill, bounded streaming output, and post-cmd revision refresh) for trusted manual workflows.

---

## 3. Verified Task State Machine, Predictive Compaction & `--events-jsonl` (`tools/q4m_agent.py`) (Ranks 7b & 9)

### 3.1 Controller-Owned Verified Task State Machine & Bounded Repair

- **Strict plan validation (`validate_plan_tasks`):**
  - Enforce 1..8 tasks, unique non-empty task IDs, acyclic `depends_on` references, non-empty authorized `files` scope per task (or explicit workspace scope when none listed), and explicit `verify_id` mapped to a registered broker verification ID (defaulting to the operator's registered verification ID when the model omits one — NEVER silently creating a verify-less task that bypasses verification!).
  - Do NOT execute downstream tasks whose `depends_on` predecessor failed!
- **Authoritative `TaskStateRecord`:**
  - Tracks goal, constraints, task statuses, modified files + revisions, last verification evidence per `verify_id` (strictly bound to `tested_revision == workspace_revision`), and active normalized failure signatures.
  - `finish_task` succeeds ONLY when:
    1. Every required target file in `task["files"]` exists (and for modify tasks, was actually written/edited or verified clean), AND
    2. When a `verify_id` is configured, that verification has PASSED on the **current** `workspace_revision` (any edit after a pass invalidates the pass and requires re-running `run_verify`!).
  - A plain prose turn can NEVER complete a task without verified evidence.
  - Loop breaker: track `(tool, canonical_args)` AND normalized failure signatures across compactions; on first duplicate, return a specific deterministic explanation of missing evidence BEFORE ever considering any temperature adjustment.
- **Bounded repair:**
  - Maximum 1 bounded repair phase per final verification failure, capped by `--repair-steps`, `--repair-max-cmds`, `--repair-timeout-s`, and repeated identical failure signature detection (refusing to repeat the same failing verify without a workspace revision change).
  - After repair passes, re-run final verification on the final workspace revision and reconcile original task outcomes from that evidence.

### 3.2 Predictive Tokenizer-Based Compaction & Revision-Aware Prefix Reuse

- Query `GET /health` at startup (fail closed or use conservative fallback `4096`, NEVER assuming `32768` on failed health discovery!) to capture real `max_ctx`, `kv_cache`, and `turn_snap_max_host_bytes`.
- Before EVERY builder model call:
  - Call `POST /api/tokenize` with the exact outgoing `messages`, `tools`, and `think=False` (falling back to conservative `len(text) // 2` only if the server returns 404 on a legacy server).
  - Compute `projected = prompt_tokens + reserved_completion_tokens + safety_margin`.
  - Also observe `turn_snap_eligible` from `/api/tokenize` and `usage.prompt_tokens_details.turn_snap_skip_reason` from the prior turn.
  - Trigger predictive compaction BEFORE sending the request whenever `projected >= int(max_ctx * compact_ratio)` OR `prompt_tokens + reserved_completion_tokens + safety_margin >= max_ctx` OR `turn_snap_eligible` turns false due to snapshot byte cap while the task still has remaining turns!
- **Deterministic compaction:**
  - Build the compacted user message deterministically from the controller's authoritative `TaskStateRecord` (goal, plan progress, active task, modified files + exact revisions, verified outcomes, current failure signature, remaining budget) plus an optional short model summary when room permits.
  - Keep `BUILDER_SYSTEM_PROMPT` and tool definitions 100% unchanged across builder calls (maximizing `prefix_snap` hits!), and preserve recent duplicate-call signatures across compaction!

### 3.3 Privacy Hygiene & Versioned `--events-jsonl` Control Protocol

- Add CLI flags to `tools/q4m_agent.py`:
  - `--goal-stdin`: read goal UTF-8 text from stdin instead of `--goal` argv (avoids exposing private goals in `ps`).
  - `--no-disk-artifacts`: do NOT write `PLAN.md` or report files to disk (zero automatic disk persistence for Slice 12D SwiftUI app!).
  - `--auth-token-fd <fd>`: read bearer token from inherited fd and attach `Authorization: Bearer <token>` on all loopback HTTP calls to `qwen4-metal` (never log the token).
  - `--events-jsonl`: emit versioned (`"v": 1`) JSONL events to stdout (`run_id`, monotonic `seq`, `elapsed_ms`, `type`, `task_id`, `revision`, `data`) covering `run.started`, `plan.ready`, `task.started`, `model.finished`, `tool.started`, `tool.finished`, `change.applied`, `verification.finished`, `context.compacted`, `approval.required`, and exactly one terminal `run.finished` (`status`: `"verified"` | `"failed"` | `"cancelled"` | `"interrupted"`). Strictly cap event payload size and emit ZERO raw prompts, responses, source code, command output, or absolute host paths in telemetry!
  - `--control-fd <fd>`: non-blocking JSON-line control channel accepting `{"cmd":"cancel"}` (cooperative cancellation across turns and running verification process groups!) and `{"cmd":"approve","id":"..."}` / `{"cmd":"decline","id":"..."}` (for `--require-approval` mode!).
  - `--verify-cmd <id>=<argv-json>` (repeatable) and `--allow-unsafe-shell` (explicit opt-in; default OFF).
- Update `README.md` to accurately document the typed Workspace Broker boundary (no overstated "sandboxed shell" claim) and narrow the greedy parity note per audit §1.15.

---

## 4. Verification Requirements (`tests/test_slice12c.mm` + `tests/test_q4m_broker.py` + `tests/test_q4m_agent.py`)

1. Add `TEST_SLICE12C := $(BUILD_DIR)/test_slice12c` to `Makefile` (run in `make test`) testing:
   - `Qwen4Engine::estimate_snapshot_bytes()` matches `snapshot_bytes()` across F32/F16/NVFP4 KV caches, and `Server` skips creating a `turn_snap` prefill split when `estimate_snapshot_bytes(turn_end) > turn_snap_max_host_bytes` while accurately incrementing `turn_snap_skips_cap`.
   - `POST /api/tokenize` (raw text + OpenAI messages/tools, both loaded and unloaded without triggering GPU weight load, exact token parity with `/v1/chat/completions`, does NOT clear active `/api/chat` conversation).
   - `--auth-token-fd`: missing/wrong Bearer token rejected with HTTP `401`, valid token accepted across `/health`, `/api/*`, `/v1/*`; token never logged.
   - `--ready-fd` with `--port 0`: writes one valid JSON readiness line with exact PID, ephemeral port, profile, memory caps, `max_ctx`, `lazy_load`, and `auth_required`, then closes cleanly.
2. Add `tests/test_q4m_broker.py` (wired into `Makefile` `test-agent`) testing:
   - `dir_fd` + `O_NOFOLLOW` traversal blocking `..`, absolute paths, `.git`, in-workspace symlinks, parent-dir symlinks, hardlinks (`st_nlink > 1`), FIFOs (non-blocking instant reject!), binary files, and oversized streaming reads (byte cap enforced during read).
   - `write_file` preserving executable bits (`0o755`), atomic temp-file replacement, no-op identical writes not bumping `workspace_revision`.
   - `edit_file` rejecting overlapping matches (`"aba"` in `"ababa"`), no-op edits (`old_text == new_text`), and stale `expected_revision` after external modification.
   - `run_verify` executing fixed argv with `shell=False`, minimal sanitized env (parent secret `Q4M_SECRET_TEST` NOT leaked to child!), process-group kill on timeout/cancel, bounded streaming output cap, and revision-bound pass/invalidation.
3. Expand `tests/test_q4m_agent.py` (all existing scenarios updated cleanly for default broker + explicit `--allow-unsafe-shell` opt-in) testing:
   - Default mode refuses arbitrary `run_cmd` (not in tool list); `run_verify` + revision-bound `finish_task` rejects claiming completion after an unverified post-test edit!
   - Dependent tasks skipped after upstream failure; bounded repair reconciles task status.
   - Predictive compaction triggers via `/api/tokenize` BEFORE overflowing a 4,096-token M1-like context when a large tool result is appended, preserving deterministic `TaskStateRecord` facts and duplicate-call history!
   - `--goal-stdin`, `--no-disk-artifacts` (zero `PLAN.md` or report files created), `--auth-token-fd`, `--events-jsonl` (monotonic `seq`, single terminal `run.finished`, zero prompt/code leakage), and `--control-fd` cooperative cancel (`status == "cancelled"`).
4. `make clean && make -j8 && make test` exits 0 with ZERO compiler warnings and `check-no-mmap` passes across all production objects and `build/qwen4-metal`.
