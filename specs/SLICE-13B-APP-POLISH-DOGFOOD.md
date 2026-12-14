# Slice 13B: `Qwen4 Metal.app` Zero-Friction Launch, Icon/Signing Polish, Default Sandbox, and Live 56.8B Dogfooding

**Target repository:** `calgulbenkian/qwen4-metal` (`/Users/caloustemain/qwen4-metal`)  
**Branch:** `feature/s13b-app-polish-dogfood` (branched from `main` @ `d0ce114`)  
**Scope:** Native SwiftUI workbench ergonomics, zero-dependency app icon + ad-hoc codesigning, default-on Seatbelt `--sandbox` for local runs, and live end-to-end dogfooding against the real 56.8B `Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf` checkpoint.

---

## 0. Hard Invariants (Non-Negotiable)

1. **Stock CLT Swift 5 only:** Builds with `/usr/bin/swiftc -swift-version 5 -target arm64-apple-macosx14.0 -O -warnings-as-errors` on stock macOS Command Line Tools (including macOS 26 CLT-only hosts with no Xcode.app — do NOT use `@State` or any macro requiring `SwiftUIMacros`; keep UI state on `@Observable Workbench`).
2. **Zero external runtime dependencies and zero outbound network:** No third-party packages, no telemetry, no remote API calls.
3. **Strict privacy persistence boundary:** Never persist prompts, briefs, workspace paths, file contents, diffs, redaction maps, packets, or conversation history to disk or `UserDefaults`. Only three non-sensitive preferences (`lastModelPath`, `appearanceTheme`, `sandboxEnabled`) may live in a dedicated `UserDefaults` suite (`local.q4m.workbench.prefs`), verified by canary tests.
4. **Host safety:** Studio's locked 16 GiB RAM floor remains non-overridable; Studio Ollama (`127.0.0.1:11434`) is never touched; clean `shutdown()` leaves zero orphan `qwen4-metal` or `q4m_agent.py` processes.

---

## 1. Zero-Friction Startup: Auto-Discover Local GGUFs + Non-Sensitive Preferences

1. **`ModelDiscovery` (`app/Sources/Models.swift` or `app/Sources/ModelDiscovery.swift`, compiled into both app and `test_app`):**
   - Pure Swift function `ModelDiscovery.discover(profile: HostProfileSpec, searchDirs: [String]) -> [String]`.
   - Default search directories: `~/qwen4-metal/models`, `~/models`, `~/qwen4-benchmarks`, and `<bundle>/../models` (or repo sibling `models`).
   - Collects canonical regular `.gguf` files (rejects symlinks resolving to non-regular files or directories; deduplicates by canonical path).
   - Filters out standalone auxiliary PLE tables (`-ple-`, `ple-`, `_ple_` case-insensitively in filename) so a PLE-only GGUF is never picked as a primary model.
   - Ranks candidates by host profile:
     - `m1-32gb` (<= 36 GiB): `IQ4_XS` first, then non-MTP `Q4_K_M`, then MTP `Q4_K_M`, then alphabetical.
     - `macbook` (48 GiB) / `studio` (96 GiB): non-MTP `Q4_K_M` first, then MTP `Q4_K_M`, then `IQ4_XS`, then alphabetical.
2. **`AppPreferences` (dedicated `UserDefaults` suite `local.q4m.workbench.prefs`):**
   - Stores ONLY three keys:
     - `lastModelPath`: canonical path to an existing regular `.gguf` file (validated on read; ignored if missing or non-`.gguf`).
     - `appearanceTheme`: `AppAppearanceTheme.rawValue`.
     - `sandboxEnabled`: `Bool` (default `true`).
   - Explicitly tested with canary strings to verify zero prompt/brief/workspace/packet leakage into the suite.
3. **`Workbench` startup & Inspector UI (`app/Sources/Workbench.swift`, `app/Sources/WorkbenchView.swift`):**
   - On initialization (unless disabled for headless unit tests), loads saved theme + `sandboxEnabled`, discovers local GGUFs, picks valid `lastModelPath` or first discovered GGUF, and starts the lazy-loaded `EngineSupervisor` automatically if a model is found (`--lazy-load` consumes zero weight RAM until first generation).
   - Inspector shows detected GGUFs in a quick picker (alongside "Choose Model…"), displays the Seatbelt sandbox toggle (`Seatbelt sandbox (no network, workspace writes only)`, default On), and displays active `turnSnapMaxTokens` when reported by `/health`.
   - Updating theme, model, or sandbox preference saves only that preference to `AppPreferences`.

---

## 2. Default-On Seatbelt Sandbox in `EngineSupervisor.run()`

1. Extend `EngineSupervisor.run(...)` with `sandbox: Bool = true`.
2. When `sandbox` is `true`, append `--sandbox` to the `q4m_agent.py` invocation arguments.
3. Extend `HealthSnapshot` with optional `turnSnapMaxTokens: Int?` (optional so older servers still decode cleanly) and `AgentEvent.Payload` with optional `sandbox: Bool?`.
4. Add unit test coverage in `app/Tests/AppTests.swift` verifying `--sandbox` is passed when enabled, omitted when disabled, and that sandboxed runs fail closed on forbidden outside writes/network attempts.

---

## 3. Custom Geometric App Icon + Ad-Hoc Code Signing (`app/build_app.sh`)

1. Add a zero-dependency Swift script `app/make_icon.swift` using Apple `CoreGraphics` + `ImageIO` + `/usr/bin/iconutil` to render `AppIcon.icns` into `build/Qwen4 Metal.app/Contents/Resources/AppIcon.icns` during `make app`:
   - Clean geometric design in Mike's Snow Country (`#F4F2EE`), Kelp (`#1F5E5B`), Low Tide (`#4E6E75`), and Ink (`#182226`) palette: rounded square tile with three chamfered stacked planes evoking Apple Metal, hybrid recurrent/attention layers, and a private local vault.
   - Generates all standard macOS iconset PNG sizes (`16, 32, 64, 128, 256, 512, 1024`, 1x/2x) cleanly without external tools.
2. Add `<key>CFBundleIconFile</key><string>AppIcon</string>` to `Info.plist`.
3. Ad-hoc sign the finished bundle (`codesign --force --deep -s - "build/Qwen4 Metal.app"`) and verify with `codesign --verify --deep --strict "build/Qwen4 Metal.app"` inside `app/build_app.sh`.

---

## 4. Live 56.8B End-to-End Dogfooding (Studio M3 Ultra)

Exercise the actual built `Qwen4 Metal.app` binaries and Swift runtime against `/Users/caloustemain/qwen4-metal/models/Qwen4-35B-A3B-OBLITERATED.i1-Q4_K_M.gguf` and a temporary scratch workspace (never committed to repo):
1. `EngineSupervisor.start()` with the bundled `Qwen4 Metal.app/Contents/MacOS/qwen4-metal` (lazy load, Studio 16 GiB floor, `--kv-cache nvfp4` or default), `health()`, and `tokenize()`.
2. Live `PromptStructurer.refine()` calling `engine.ask()` — verify real Qwen4 JSON output parses reliably (fix prompt/JSON extraction edge cases if Qwen4 wraps JSON in markdown code fences or prose!).
3. Live 10-stage `DecompileJob.compilePacket(..., review: semantic)` calling `engine.ask()` — verify semantic span review parses cleanly against real Qwen4 output (strip/parse fenced JSON arrays safely without weakening fail-closed validation!) and passes `ExportValidator.validateExport()`.
4. Paste a valid Frontier response JSON through `FrontierImportValidator.parseAndValidateImport()` + `compileLocalPlan()`, then execute `EngineSupervisor.run(..., sandbox: true)` on a scratch Python workspace (`python_syntax` verification, live approval handling, diff update, verified completion).
5. Call `engine.shutdown()` and confirm zero leftover `qwen4-metal` / `q4m_agent.py` processes and Studio Ollama idle (`{"models":[]}`).

Any real-world parsing, timeout, or UX friction uncovered during live dogfooding MUST be fixed and covered by unit tests in `app/Tests/AppTests.swift`!

---

## 5. Verification Gate

- `make clean && make -j8 && make app && make test-app && make test` passes with zero warnings (all C++, Swift, Python, `check-no-mmap`, `check-headers`, and `codesign --verify --deep --strict` checks green).
- Live 56.8B dogfooding log summary included in commit message.
