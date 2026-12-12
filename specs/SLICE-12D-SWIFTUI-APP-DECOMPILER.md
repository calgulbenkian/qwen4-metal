# Slice 12D: Native Zero-Dependency SwiftUI Workbench (`Qwen4 Metal.app`) & 10-Stage Local-to-Frontier Prompt Decompiler

**Base commit:** `218291c` (`main`, post-Slice 12C)
**Branch:** `feature/s12d-swiftui-app-prompt-decompiler`
**Scope:** Rank 10 UI/UX, Process Lifecycle, Prompt Structurer, and 10-Stage Fail-Closed Local-to-Frontier Decompiler from the holistic audit.

## 0. Hard Invariants (Never Violate)

1. Zero external dependencies: compiled with stock Apple `/usr/bin/swiftc -swift-version 5 -target arm64-apple-macosx14.0 -O` (SwiftUI, AppKit, Foundation, Security — NO Xcode project requirement, NO SwiftPM packages, NO third-party frameworks).
2. Zero outbound network traffic: pinned exclusively to numeric `127.0.0.1` (`connectionProxyDictionary = [:]`, redirect delegate refuses all redirects). Frontier transfer is **manual copy/paste only**.
3. Keep the C++ `build/qwen4-metal` executable 100% independent (all 7 Metal kernel lists, `check-no-mmap`, `check-headers`, and all C++/Python test suites stay green with zero regressions).
4. Zero privacy persistence: disable macOS window state restoration (`isRestorable = false`), no autosaved documents, no OSLog/stderr logging of prompts, replies, paths, or bearer tokens, no command-line goal arguments (`--goal-stdin` only), no automatic `PLAN.md` or report disk writes (`--no-disk-artifacts` always passed).
5. Studio Ollama safety: auto-detect host RAM (`sysctl hw.memsize`) so Studio (`>= 65 GiB`) defaults to `studio` (16 GiB floor, 120s idle unload, never lowers below 16 GiB, never touches Ollama); M4 Pro (`37..64 GiB`) defaults to `macbook`; M1 Max (`<= 36 GiB`) defaults to `m1-32gb` (4K default, conservative speculation).

---

## 1. Unified Non-AI Native UI Design (`app/Sources/Theme.swift`, `WorkbenchView.swift`, `MainApp.swift`)

Adopt the audit's unified design combining the best elements of the v2 bookmark-sourced concepts:
- **Shell:** Snow Country's native macOS `NavigationSplitView` + collapsible `.inspector(...)` + quiet single-line Cedar footer + lightweight `MenuBarExtra`.
- **Primary Document:** Kelp & Linen's editable structured Brief document that adapts cleanly across states:
  - `Draft` -> Editable brief (Primary toolbar action: `Structure Locally`)
  - `Ready` -> Reviewed plan, boundaries, and trusted verification IDs (`Run Locally`)
  - `Running` -> Plain-language current operation, event timeline, latest changes (`Stop`)
  - `WaitingApproval` -> One specific pending action with explicit consequences (`Approve` / `Decline`)
  - `Reviewing` -> Full non-ellipsized scrollable diff & revision-bound verification evidence (`Accept Summary`)
  - `Exporting` -> Low Tide Airlock review surface showing the exact selectable read-only outgoing UTF-8 packet (`Copy Reviewed Packet`, disabled until zero unresolved findings)
  - `Importing` -> Untrusted Frontier response parser & local plan compiler (`Review Local Plan`, NEVER "Paste & Run")
  - `Complete` -> Verified outcomes and remaining exceptions (`New Brief`)
- **Signature UX Rule:** Always distinguish visually and structurally between: (1) what the user asked for (immutable original request), (2) what local Qwen4 inferred (marked `Inferred` / editable), (3) exact UTF-8 bytes leaving the Mac (read-only export preview), and (4) exact bytes changing on disk (diff/file revisions).
- **Anti-AI Craft Rules:**
  - Native 13pt SF Pro body baseline (`Font.system(size: 13)`), SF Mono for source/diffs/aligned telemetry numbers.
  - State-exclusive primary toolbar button (NEVER show `Stop` and `Run` simultaneously).
  - Default appearance **Snow Country** (clean light neutral surfaces, >= 4.9:1 contrast on semantic accents, zero neon gradients, zero glass blobs, zero decorative gradient strips), plus optional user-selectable **Cedar Dark** and **Tottori Slate** themes.
  - Design explicit, clear failure banners for all required failure states: memory refusal (503), engine unavailable/stopped, interrupted/cancelled run, stale workspace revision, failed verification, declined approval, unresolved export findings, and expired/lost placeholder mappings.
  - All hardware values in the inspector and menu bar come strictly from live `/health` (never hardcoded profile guesses like "10 min auto-sleep").

---

## 2. Typed Prompt Structurer (`app/Sources/Models.swift`, `app/Sources/Decompiler.swift`)

- `BriefDocument` fields (each fact carries `FactProvenance`: `userProvided`, `locallyObserved`, `inferred`, `confirmed`):
  - `originalRequest` (immutable user input)
  - `objective` (editable)
  - `deliverables` (`[String]`)
  - `workspacePath` (locally chosen folder)
  - `allowedPaths` (`[String]`), `forbiddenActions` (`[String]`)
  - `knownFacts` (`[BriefFact]`), `assumptions` (`[BriefFact]`), `openQuestions` (`[String]`)
  - `acceptanceCriteria` (`[String]`)
  - `verifyIDs` (`[String]`, mapped only to locally trusted broker verification IDs)
  - `budget` (`maxTurns`, `maxCommands`, `timeoutSeconds`)
  - `exportPolicy` (allowed export categories; credentials always excluded)
- `PromptStructurer`:
  - Deterministic first pass extracts explicit paths, deliverables, and constraints with zero LLM calls (supports instant manual brief mode).
  - Optional 1-shot local Qwen4 structured JSON extraction (with at most 1 schema-repair retry) that may improve wording/decomposition and surface `assumptions` / `openQuestions`, but CANNOT expand filesystem scope, enable network/shell, or weaken memory/budget limits.

---

## 3. 10-Stage Fail-Closed Local-to-Frontier Decompiler (`app/Sources/Decompiler.swift`)

Implement all 10 stages cleanly in pure Swift (fully testable without a GUI!):

1. **Stage 1 — Private Source Boundary (`DecompileJob`):**
   - In-memory job with random 128-bit `jobID`, canonical workspace path, selected source excerpts + file revisions, policy version (`"v1"`), ephemeral private placeholder map (`PlaceholderMap`), and approved packet records. Starts with zero export authorization. Map is cleared/dropped when job ends.
2. **Stage 2 — Deterministic Classification (`DeterministicScanner`):**
   - Normalizes copies via Unicode NFKC + percent-decoding + JSON string unescaping while tracking original UTF-8 byte offsets.
   - Detects and classifies:
     - Credentials & secrets (`BEGIN .* PRIVATE KEY`, `Bearer <tok>`, `sk-...`, `ghp_...`, `gho_...`, `github_pat_...`, `AKIA[0-9A-Z]{16}`, `xox[baprs]-...`, `AIza...`, `password/secret/api_key/token` assignments, URL `user:pass@`, high-entropy key tokens) -> **EXCLUDED** (`⟦REDACTED_SECRET_XX⟧`, non-reversible!).
     - Absolute paths & home directories (`/Users/...`, `/home/...`, `/Volumes/...`, `/private/...`, `~/...`, Windows `C:\...`) -> `⟦WORKSPACE_XX⟧` / `⟦FILE_XX⟧`.
     - Private IPv4/IPv6 (`10.x`, `172.16-31.x`, `192.168.x`, `127.x`, `fe80::`, `fc00::`/`fd00::`), internal hostnames (`.local`, `.internal`, `.lan`, `.corp`, configured local hostnames), and emails -> `⟦SERVICE_XX⟧` / `⟦EMAIL_XX⟧`.
     - User-supplied private names/companies/customers/projects -> `⟦PERSON_XX⟧` / `⟦ENTITY_XX⟧`.
   - Resolves overlapping spans conservatively (widest/strictest category wins, secret > entity/path). Flags suspicious/unparsed escape sequences or ambiguous encodings as unresolved findings.
3. **Stage 3 — Local Model-Assisted Semantic Review (`applySemanticFindings`):**
   - Operates ONLY on already deterministically filtered text.
   - Local Qwen4 returns candidate spans `(startUTF8, endUTF8, category, reason)`.
   - **Invariant:** Semantic review may ONLY ADD or TIGHTEN restrictions; it can NEVER remove or weaken any deterministic redaction! Deterministic-only mode works cleanly if local model is unavailable.
4. **Stage 4 — Job-Scoped Reversible Typed Placeholders (`PlaceholderMap`):**
   - Assigns consistent job-scoped aliases (`⟦WORKSPACE_01⟧`, `⟦FILE_01⟧`, `⟦SERVICE_01⟧`, `⟦PERSON_01⟧`, `⟦ENTITY_01⟧`, `⟦EMAIL_01⟧`) with metadata (`kind`, `originalValue`, `allowedFields`, `sourceRevision`, `jobID`).
   - Fresh job generates fresh numbering/scope (zero cross-job stable pseudonyms).
   - Secret aliases store NO reversible expansion (`originalValue = nil`, `reversible = false`) so secrets can NEVER expand into source, prompts, commands, or telemetry.
5. **Stage 5 — Minimal Modular Packet Compiler (`compilePacket`):**
   - Supports packet kinds (`architectureDecision`, `algorithmAnalysis`, `interfaceDesign`, `implementationProposal`, `testDesign`, `independentReview`).
   - Compiles strictly from allowlisted fields: `schema_version`, `job_id`, `packet_id`, `packet_kind`, `question`, `minimal_context`, `public_interfaces`, `invariants`, `acceptance_criteria`, and `expected_response_schema`.
   - Never dumps full chat history or unselected files.
6. **Stage 6 — Final UTF-8 & Multi-Packet Composition Validator (`validateExport`):**
   - Rescans the exact rendered outgoing UTF-8 string (and combined multi-packet payload when exporting multiple packets together!).
   - Verifies every `⟦...⟧` placeholder exists in the active job's `PlaceholderMap`, rejects unknown/conflicting aliases, checks for any leaked raw private values (including values split/recombined across packet boundaries!), and invalidates approval on any edit.
   - Status reads `"No unresolved findings under this policy"` ONLY when zero unresolved findings remain (never an absolute "safe to share" guarantee).
7. **Stage 7 — Human-Controlled Manual Clipboard Transfer (`PasteboardController`):**
   - Copies ONLY validated export UTF-8 bytes; marks pasteboard item with `org.nspasteboard.TransientType` and `org.nspasteboard.AutoGeneratedType` (local-only / transient hints) and displays an explicit note that external clipboard managers may retain copied text.
   - Tracks `NSPasteboard.general.changeCount` so `clearIfOwned()` ONLY clears the pasteboard if `changeCount` still matches what the app wrote.
8. **Stage 8 — Untrusted Frontier Proposal Parser (`parseAndValidateImport`):**
   - Enforces hard payload byte cap (e.g. 256 KiB) and runs a **strict duplicate-key JSON scanner** before decoding (rejecting duplicate keys, trailing garbage, malformed JSON, unknown `schema_version`, foreign/expired `job_id` or `packet_id`, and unknown operation types!).
   - **Never uses broad string replacement** on imported text!
   - Typed placeholders (`⟦FILE_XX⟧`) resolve ONLY inside validated `target_file` fields against the live job's `PlaceholderMap` + allowed workspace scope; secret placeholders are rejected if referenced in executable operations; raw shell commands or permission-expanding fields are rejected outright!
   - Prose/markdown comments stay advisory-only with zero execution authority.
9. **Stage 9 — Local Plan Compilation (`compileLocalPlan`):**
   - Converts validated imported operations into a reviewed local `CompiledLocalPlan` bound to current workspace file revisions (failing closed with `"stale_revision"` if any referenced file changed since packet creation!), mapping verification references ONLY to locally trusted `verify_id`s, ready for user review before invoking `q4m_agent.py` via the hardened Slice 12C broker (NEVER feeding raw Frontier JSON to `--plan-json`!).
10. **Stage 10 — Canary & Adversarial Validation Suite (`app/Tests/AppTests.swift`):**
    - Automated tests covering every single failure mode listed in audit §4.5 Stage 10!

---

## 4. App-Owned Subprocess Supervision & Lifecycle (`app/Sources/EngineSupervisor.swift`)

- **Owned `qwen4-metal` lifecycle:**
  - Launches ONE owned `qwen4-metal` executable by absolute path with explicit args: `--model <path>`, `--profile <profile>`, `--port 0`, `--lazy-load`, `--serve`, `--ready-fd <fd>`, `--auth-token-fd <fd>` (and optional `--kv-cache`, `--max-ctx`, `--max-gpu-gb`, `--min-free-gb`, enforcing Studio >= 16 GiB in Swift too!).
  - Generates a 32-byte cryptographically random hex bearer token via `SecRandomCopyBytes`, writes it to the auth pipe, and closes the write end immediately (never in argv/env/logs).
  - Reads the single JSON readiness line from the readiness pipe off `@MainActor`, verifies `pid == process.processIdentifier`, negotiated `port > 0`, `profile`, `max_ctx`, `auth_required == true`.
  - Continuously drains stdout and stderr off `@MainActor` (never deadlocking pipes, never logging prompts/secrets).
  - Configures `URLSession` with `connectionProxyDictionary = [:]`, `URLCache = nil`, `HTTPCookieStorage = nil`, custom `URLSessionTaskDelegate` refusing ALL HTTP redirects, strictly validating numeric `127.0.0.1:<port>` host, attaching `Authorization: Bearer <token>`.
  - Serializes requests through an actor/coordinator; surfaces HTTP 409 as busy and HTTP 503 as memory/model admission refusal.
  - **Profile / memory-cap changes ALWAYS stop and recreate the owned engine subprocess** (because `MetalContext` guardrails lock at first init!).
  - Unload (`POST /api/unload`) and quit (`SIGTERM` -> bounded wait -> `SIGKILL`) operate strictly on the owned child `Process` PID (never `pkill`!).
- **Owned `q4m_agent.py` lifecycle:**
  - Spawns `/usr/bin/python3 <abs_path>/tools/q4m_agent.py` with `--workspace <dir>`, `--goal-stdin`, `--base-url http://127.0.0.1:<port>`, `--events-jsonl`, `--no-disk-artifacts`, `--auth-token-fd <fd>`, `--control-fd <fd>`, optional `--require-approval`, and locally registered `--verify-cmd` specs.
  - Writes goal UTF-8 to stdin and closes stdin.
  - Streams `v: 1` JSONL events from stdout off `@MainActor`, updating `@MainActor` UI state cleanly; classifies unexpected EOF without `run.finished` as `"interrupted"`.
  - Stop button writes `{"cmd":"cancel"}\n` to `control-fd` AND calls `POST /api/stop` with active `generation_id`. Approve/Decline buttons write `{"cmd":"approve"|"decline","id":"..."}\n`.

---

## 5. Build, Bundle & Automated Verification (`app/build_app.sh`, `Makefile`, `app/Tests/AppTests.swift`)

- Add `app/build_app.sh` (executable, zero dependencies) building `build/Qwen4 Metal.app` (`Contents/MacOS/Qwen4Metal`, `Contents/Info.plist`) with stock `/usr/bin/swiftc -swift-version 5 -target arm64-apple-macosx14.0 -O`.
- Add `app`, `test-app` targets to `Makefile` (wire `test-app` into `make test` so GitHub Actions `macos-15` CI compiles BOTH `Qwen4 Metal.app` AND runs the full Swift `test-app` suite on every PR!).
- `app/Tests/AppTests.swift` must test:
  1. Host profile auto-detection (32 GiB -> `m1-32gb`, 48 GiB -> `macbook`, 96 GiB -> `studio`) and Studio 16 GiB floor enforcement.
  2. Prompt Structurer deterministic extraction + schema validation (cannot expand scope or drop forbidden actions).
  3. Complete Stage 10 Decompiler regression suite: Unicode NFKC & confusables, percent-encoded & JSON-escaped paths/secrets, overlapping spans, alias consistency within job & fresh aliases across jobs, secret non-reversibility, semantic review tighten-only invariant (attempting to remove a deterministic finding is ignored), cross-packet fragment split leak detection, strict duplicate-key JSON rejection on Frontier import, unknown/expired/cross-job/oversized/out-of-scope/permission-expanding import rejection, prompt-injection inside imported prose/comments having zero execution authority, stale file-revision rejection, model-unavailable deterministic fallback, and zero canary value leakage!
  4. Live integration test against real `build/qwen4-metal` (synthetic GGUF) + `tools/q4m_agent.py`: verifies `--ready-fd` + `--auth-token-fd` + `--port 0` startup, 401 without token, authenticated `/health` and `/api/tokenize`, clean engine recreation on profile switch, agent `--events-jsonl` + `--control-fd` cancellation, unexpected EOF -> `"interrupted"` classification, and clean child teardown with zero leaked processes or disk artifacts!
  5. `make clean && make -j8 && make app && make test` exits 0 with ZERO C++ warnings and ZERO Swift warnings.
