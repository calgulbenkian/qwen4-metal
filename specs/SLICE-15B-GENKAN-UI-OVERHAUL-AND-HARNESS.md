# Slice 15B: Genkan.app UI/UX Overhaul & Native macOS Visual/Screen-Control Harness

## 1. Objective

Turn `Genkan.app` from a rough developer prototype into a calm, native macOS 26 (Tahoe) desktop application that feels effortless on first launch, and ship reusable zero-dependency macOS UI tooling (`make ui-ctl` and `make snap-app`) so every future UI change can be driven interactively via macOS Accessibility and visually verified via per-window Retina PNG snapshots.

All changes remain strictly Swift/AppKit/SwiftUI (`app/`, `tools/mac_ui_ctl.swift`, `Makefile`, `specs/`). The C++ Metal inference engine (`src/`) already supports OpenAI SSE streaming on `/v1/chat/completions` (`stream: true`, emitting `choices[0].delta.reasoning_content` and `choices[0].delta.content`) and requires zero engine edits.

## 2. Hard Invariants (Non-Negotiable)

1. **Stock macOS Command Line Tools only:** Every Swift binary (`Genkan.app`, `test_app`, `genkan_snap`, `mac_ui_ctl`) MUST compile cleanly via `/usr/bin/swiftc -swift-version 5 -target arm64-apple-macosx14.0 -O -warnings-as-errors` with ZERO Xcode.app and ZERO third-party packages.
2. **ZERO `@State` macros:** Stock macOS 26 CLT omits `SwiftUIMacros.StateMacro`. Do not use `@State` anywhere in `app/Sources/` or `app/Tests/` (keep view state on `@Observable Workbench`, plain value structs, or AppKit `NSViewRepresentable` coordinators).
3. **Zero security or privacy regressions:**
   - All existing `AppTests` security invariants remain intact (127.0.0.1 loopback only, Seatbelt honesty across every surface, fail-closed `FrontierImportValidator`, zero private canary persistence to `UserDefaults`, SHA-256 scope checks, no secret recovery).
   - Never contact Mac Studio Ollama (`127.0.0.1:11434`).
   - `make test` (all 16 C++ suites, `check-no-mmap`, `check-headers`, `test-agent`, `app`, `test-app`) MUST pass with zero warnings.

## 3. Diagnosed UI/UX Defects to Eliminate

Every item below was observed directly on macOS 26.6.2 (Tahoe) screenshots of `d865e47`:

1. **Broken macOS 26 Tahoe Toolbar Chrome:**
   - Top-left rendered a Liquid Glass pill around `GenkanMark + Text("Genkan")` that clipped the final `n` (`Genka`) right next to macOS's native window title (`Genkan Genkan`).
   - Top-right nested a custom `Capsule()` and a custom bordered button inside macOS 26's unified glass toolbar pill (double-border clash), and collapsed completely into a `>>` overflow chevron at `940x680` (above `minWidth: 920`).
2. **Catastrophic Inspector Overflow:**
   - Opening SwiftUI `.inspector(isPresented:)` at `1200x800` shoved both the left sidebar and the right Inspector halfway off the window edges, slicing labels in half (`Inside Your M`, `Reasoning effor`, `Rest Mc`). Even when settled, `"Rest Model (Free RAM)"` wrapped onto two lines and engine pickers truncated (`Adaptive N-gr...`, `0 MiB (Zero-R...`).
3. **Raw Unrendered Markdown, No Streaming, Flat Thinking, Cramped Composer:**
   - Assistant messages dumped raw `###`, `**bold**`, triple-backtick fences, and `| table |` syntax.
   - `EngineSupervisor.swift` hardcoded `"stream": false` so users stared at a spinner until generation finished.
   - The `Reasoning` disclosure blended unstyled straight into the answer body.
   - The composer was a single-line `TextField` (no multiline drafting / `Shift+Return`) with a dead non-interactive `Reasoning · High` caption outside its left edge.
4. **Raw Swift Enums, Colliding Controls, Escaped Diff Quoting, Folder-Locked Scrubber:**
   - Cloud Threshold displayed raw enum identifiers (`implementationProposal`) in pickers and checkboxes, and blocked text-only scrubbing when no folder was attached.
   - Structured Folder Brief jammed a Picker + 3 Steppers on one horizontal row (`text · UTF-8 readab...`), and sidebar buttons wrapped unevenly (`Hide / Brief` next to `Change...`).
   - Step Check diff wrapped every normal code line in Swift `debugDescription` quotes and clipped lines at the right border.
5. **Redundant Navigation & Empty Sidebar Void:**
   - Left sidebar duplicated the toolbar's `Work Inside` / `Cloud Threshold` tabs and left ~75% of the sidebar blank while offering no quick engine/RAM status or direct Settings action.

## 4. Target UI/UX Design

### 4.1 Window Architecture & Native macOS 26 Tahoe Chrome

- Replace brittle SwiftUI `.inspector(isPresented:)` with a deterministic, clean detail layout inside `NavigationSplitView`:
  - **Left Sidebar (`navigationSplitViewColumnWidth(min: 212, ideal: 228, max: 256)`):**
    - Crisp Genkan brand header (`GenkanMark` + `Genkan` + subtle `玄関`), never inside a clipped toolbar capsule.
    - `+ New Session` action button (`⌘N`).
    - **Attached Folder** card: shows folder path or `"No folder attached"`, scope/Seatbelt status, and clean full-width stacked or single-line actions (`Open Folder…` / `Change Folder…`, `Folder Brief` / `Hide Brief`, `Detach`) so NO button ever wraps onto two lines.
    - **Local Engine** quick card: shows active model basename, live `Ready` / `Resting` / `Waking` dot, compact RAM meter (`20.3 GiB · 0 GiB lookup`), and a single clean `Rest Model` / `Wake Model` button.
    - Clean bottom footer: `"Powered by qwen4-metal"` + clickable `Settings…` button (`SettingsLink` on macOS 14+ or `NSApp.sendAction(Selector(("showSettingsWindow:")), ...)`).
  - **Window Toolbar (zero custom glass clashes, zero duplicate title):**
    - `.navigationTitle("")` so macOS does not paint a duplicate `Genkan` title next to custom chrome.
    - `.principal`: Clean native segmented `Picker` (`Work Inside` / `Cloud Threshold`, `.pickerStyle(.segmented)`) that fits comfortably with generous breathing room and is the single primary mode switch (sidebar no longer repeats those two mode rows).
    - `.primaryAction`: Two compact, native toolbar items that NEVER collapse into `>>` even at `920px`:
      1. Compact status button (`lock.shield.fill` / `exclamationmark.shield.fill` + short label `Quiet`, `Sealed`, or `Seatbelt OFF`) with `.help(model.sealedPillText)` opening the Sealed Room details popover (which shows the full path, Seatbelt bullets, and `sealedPopoverTitle`/`sealedPopoverLead`).
      2. Native `Inspector` toggle button (`Label("Inspector", systemImage: "sidebar.trailing")`, `.help("Toggle Inspector (⌥⌘I)")`).
  - **Detail Content + Deterministic Right Inspector:**
    - `HStack(spacing: 0)` containing:
      - Primary canvas (`.frame(minWidth: 420, maxWidth: .infinity, maxHeight: .infinity)`)
      - When `model.inspecting` is true: hairline `Divider()` + `inspectorView.frame(width: 284)` (at `940px` window width: `212 + 440 + 284 = 936px`, fitting with ZERO horizontal clipping!).
    - Inside `inspectorView`:
      - Stack label-above-control (`VStack(alignment: .leading, spacing: 4)`) for every `Picker` in `Advanced engine details` (with `.labelsHidden()` on the `Picker` and `.frame(maxWidth: .infinity)`), so `Adaptive N-gram (6)`, `0 MiB (Zero-RAM)`, `4-bit NVFP4`, `Profile default` NEVER truncate!
      - Put `Rest Model` / `Wake Model` and `Choose…` on clean single-line buttons (`"Rest Model"` + subtitle showing memory freed, or stacked cleanly) so zero buttons wrap awkwardly.
    - Window `minWidth: 920, minHeight: 620`, `defaultSize(width: 1200, height: 800)`.

### 4.2 First-Class Local Chat Experience (`Work Inside`)

- **Real Token-by-Token SSE Streaming:**
  - Add `EngineSupervisor.chatStream(messages:reasoningEffort:onDelta:)` posting `"stream": true` to `/v1/chat/completions` via `URLSession.bytes(for:)` and parsing OpenAI SSE lines (`data: {...}` -> `choices[0].delta.reasoning_content` and `choices[0].delta.content`, stopping on `data: [DONE]`, propagating `{"error":{"message":...}}`).
  - Keep `EngineSupervisor.chat(...)` and `EngineSupervisor.chatPayload(...)` (defaulting `stream: Bool = false`) intact so existing `AppTests` pass untouched.
  - Add pure helper `EngineSupervisor.parseSSELine(_:)` for thorough unit testing of reasoning deltas, content deltas, `[DONE]`, keepalives, malformed chunks, and server error frames.
  - In `Workbench.sendChat()`: append the assistant placeholder message immediately (`isStreaming: true`), stream reasoning and answer text incrementally into that message on `@MainActor`, show live streaming indicator (`Thinking…` / `Generating…`), and finalize `isStreaming = false` + `stateSaved` on completion. Cancellation (`Stop`) cancels the active stream task, notifies `/api/stop`, preserves any partial output cleanly (or drops empty placeholder), and resets `chatBusy = false`.
- **Native Markdown Renderer (`app/Sources/MarkdownView.swift`):**
  - Zero third-party dependencies, zero `@State` macros.
  - `MarkdownParser.parse(_ text: String) -> [MarkdownBlock]` supporting:
    - Headings (`#` through `####`) with clear scale and top/bottom rhythm
    - Paragraphs with inline formatting (`**bold**`, `*italic*`, `` `code` ``, `[text](url)` rendered cleanly via `AttributedString(markdown:options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))` with safe fallback to plain text)
    - Unordered (`-`, `*`) and ordered (`1.`) lists with crisp hanging indentation
    - Blockquotes (`>`) with subtle left accent bar
    - Fenced code blocks (```` ```lang ... ``` ````) inside a tinted rounded monospace container (`GenkanPalette.washi` on Light / elevated charcoal on Dark) with language badge, horizontal scrolling, text selection, and a working **Copy** button!
    - Markdown pipe tables (`| h1 | h2 |` + separator + rows) rendered as clean aligned grid tables with header tint and hairline borders!
  - Every assistant message header includes a subtle **Copy** icon/button to copy the full reply text.
- **Styled Collapsible Reasoning Card:**
  - Render `msg.reasoning` inside a dedicated subtle rounded card (`GenkanPalette.washi` fill + `GenkanPalette.kumiko` border + left `GenkanPalette.seiji` accent bar), clearly separated from the answer body below.
  - Header shows disclosure chevron, `"Thinking"` (or `"Thinking…"` while streaming), and a quiet word count (`"84 words"`).
- **Modern Multiline Composer Card:**
  - Elevated rounded card at the bottom of the chat canvas (centered to `readingMaxWidth = 780` with generous padding).
  - AppKit-backed `MultilinePromptEditor` (`NSViewRepresentable` wrapping `NSTextView` inside `NSScrollView`):
    - Smoothly auto-grows from 1 line up to ~140px then scrolls vertically.
    - `Return` sends the message (when non-empty and ready); `Shift+Return` inserts a newline; standard macOS paste, undo/redo, selection, and placeholder text work natively.
  - Inline bottom control strip inside the composer card:
    - Left: Interactive **Reasoning Effort Menu** (`Reasoning: High ⌄` picking `Off`, `Low`, `High`, `XHigh` right from the composer!) + when a folder is attached, a compact `Folder Brief` toggle pill; when no folder is attached, a subtle `Attach Folder` button.
    - Right: Status hint if resting/waking/no model + primary `Send` button (or vermilion `Stop` button while streaming).
- **Calm Empty State:**
  - Clean centered header (`GenkanMark`, `"Ready inside your Mac"`, concise plain-English subtitle explaining 100% offline local Qwen4 on Apple Silicon) + 3 clickable starter prompt chips (or quick actions: `Open Folder…`, `Scrub a Prompt for Cloud`) that actually feel helpful and uncluttered.

### 4.3 Plain, Human-Readable Workflows (Structured Brief, Cloud Threshold, Step Check Diff)

- **Zero Raw Swift Identifiers:**
  - Add `PacketKind.displayName`:
    - `.architectureDecision` -> `"Architecture Decision"`
    - `.algorithmAnalysis` -> `"Algorithm Analysis"`
    - `.interfaceDesign` -> `"Interface Design"`
    - `.implementationProposal` -> `"Implementation Proposal"`
    - `.testDesign` -> `"Test Design"`
    - `.independentReview` -> `"Independent Review"`
  - Use `kind.displayName` in EVERY Picker and Toggle across the app (keep `kind.rawValue` unchanged on the JSON wire format for `Decompiler` / `AppTests` parity!).
- **Structured Folder Brief Layout Fix:**
  - Split the cramped horizontal `Trusted check` + 3 `Stepper` row into:
    - Row 1: Full-width `Trusted check` picker so `"text · UTF-8 readability"` and `"python_syntax · Python syntax check"` never truncate even at `920px`.
    - Row 2: Clean 3-column evenly spaced `HStack` / grid for `Turns`, `Checks`, and `Timeout (s)` steppers.
  - Format `Export policy` checkboxes in a clean 2-column `LazyVGrid` using `kind.displayName`.
- **Cloud Threshold Upgrade (Text-Only Scrubbing + Clean Layout):**
  - Support **text-only scrubbing** when `brief.workspacePath.isEmpty`:
    - Add `allowEmptyWorkspace: Bool = false` to `DecompileJob.init(brief:scanner:allowEmptyWorkspace:)` (default `false` preserves all existing `AppTests` `guard brief.workspacePath.hasPrefix("/")` behavior!). When `allowEmptyWorkspace == true` and `brief.workspacePath.isEmpty`, `workspace = ""` and `local.files = [:]`, while all secret, email, person, company, host, IP, and path redactions work identically.
    - `FrontierImportValidator.compileLocalPlan` and `Workbench.reviewImport()` continue to require a real canonical attached folder (fail-closed!).
    - In `WorkbenchView`, remove the hard gate requiring a folder before `Scrub & Preview` works; show a clear badge (`Text-only scrub` vs `Folder: ~/path`), and keep `"Import Cloud JSON Plan"` cleanly explaining that importing file edits requires an attached folder.
  - Improve labels and visual polish:
    - `Scrub & Preview` (primary button), `Private Terms to Redact` section, `Use local Qwen4 to catch subtle private names` with crisp high-contrast `.toggleStyle(.checkbox)`, `Copy Clean Prompt`, `Clear Clipboard`, `Import Cloud JSON Plan`.
    - Keep `ThresholdReceipt.summary(...)` (`"Left at the step: ..."`) and `Workbench` computed strings compatible with `AppTests`.
- **Step Check Diff Viewer Upgrade:**
  - Add `Workbench.formatDiffLine(_ raw: String) -> String` (and clean rendering in `GenkanDiffView`):
    - Do NOT wrap normal lines in Swift `debugDescription` quotes (`"..."`).
    - Still surface invisible control anomalies clearly (e.g., render `\r` as `␍`, `\0` as `␀`, trailing spaces or missing final newline as subtle markers) so diff security visibility is preserved without making normal code unreadable!
    - Add a `Wrap lines` toggle on `GenkanDiffView` (default ON for readability, toggleable OFF for horizontal scroll) plus crisp line prefixes and high-contrast Light/Dark colors.

## 5. Native macOS Visual & Screen-Control Tooling

### 5.1 `tools/mac_ui_ctl.swift` (`make ui-ctl` -> `build/mac_ui_ctl`)

Zero-dependency native Swift CLI compiled with stock `swiftc` using `AppKit`, `ApplicationServices` (`AXUIElement`), `CoreGraphics` (`CGEvent`), and `/usr/sbin/screencapture`. Must support:

- `permissions` — prints `AXIsProcessTrusted` and `CGPreflightScreenCaptureAccess` status cleanly (exits 0 with clear report).
- `windows [--app <name>]` — lists visible windows (`wid`, `pid`, `owner`, `title`, `x`, `y`, `w`, `h`) as JSON.
- `tree --app <name> [--max-depth N]` — dumps Accessibility tree (`role`, `subrole`, `title`, `description`, `identifier`, `value`, `enabled`, `frame`) as JSON.
- `check-bounds --app <name>` — verifies:
  1. Window exists and is visible.
  2. Every visible interactive AX element (`AXButton`, `AXPopUpButton`, `AXTextField`, `AXTextArea`, `AXCheckBox`, `AXRadioButton`, `AXSegmentedControl`, `AXMenuButton`) with non-zero frame lies within `[win.minX - 2, win.maxX + 2]` horizontally and `[win.minY - 2, win.maxY + 2]` vertically (catching offscreen sidebar/Inspector clipping!).
  3. Zero toolbar overflow chevron buttons (`_NSOverflowMenuButton` / `AXMenuButton` with identifier/description indicating toolbar overflow) exist inside `AXToolbar`.
  4. Exits `0` with PASS summary on clean layout, or `1` listing every exact offending element and frame!
- `click --app <name> (--label <text> | --id <identifier> | --xy <x> <y>)` — activates app and invokes `AXPress` on matching AX element (or synthetic mouse click at window-relative `x,y`).
- `type --app <name> --text <string>` — focuses target/active field and types string via `CGEvent` keyboard events.
- `key --app <name> --combo <combo>` — sends keyboard shortcuts (`cmd+1`, `cmd+2`, `cmd+n`, `cmd+opt+i`, `return`, `shift+return`, `escape`).
- `resize --app <name> --width <W> --height <H>` — resizes main window via `AXSize` and verifies resulting bounds.
- `shot --app <name> --out <path.png>` — captures crisp per-window Retina PNG via `/usr/sbin/screencapture -x -o -l <wid> <path.png>`.

### 5.2 `app/Tests/SnapApp.swift` (`make snap-app` -> `build/genkan_snap`)

Zero-dependency SwiftUI visual regression & bounds verification runner compiled against `app/Sources/` (excluding `MainApp.swift`) with stock `swiftc -swift-version 5 -warnings-as-errors`, using an ephemeral `AppPreferences` suite cleaned up on exit:

- Loads `app/Resources/Fonts/*.ttf` via `CTFontManagerRegisterFontsForURL`.
- Opens the real macOS `Window("Genkan", id: "brief")` hosting `WorkbenchView` and steps through 7 deterministic scenarios, running BOTH `screencapture -x -o -l <wid>` AND an in-process Accessibility bounds & toolbar-overflow audit on EVERY state:
  1. `01_empty_light.png` (`1200x800`, Yukiguni Washi Light, no folder, model ready)
  2. `02_chat_markdown_light.png` (`1200x800`, Light, folder attached, multi-turn chat with Markdown headings, bold/code, fenced C++ code block, pipe table, Thinking card expanded, multiline composer)
  3. `03_brief_drawer_narrow.png` (`940x680`, Light, Structured Folder Brief + details open — proves zero toolbar overflow and zero cramped picker truncation)
  4. `04_threshold_light.png` (`1200x800`, Light, Cloud Threshold with real compiled clean packet, visible `⟦TOKEN⟧` chips, receipt banner, and token inspector legend — including testing text-only scrub!)
  5. `05_inspector_dark.png` (`1200x800`, Yakisugi Cedar Dark, Inspector open + Advanced Engine expanded — proves zero horizontal clipping and zero truncated pickers)
  6. `06_step_check_light.png` (`1200x800`, Light, Step Check approval diff with clean readable lines)
  7. `07_inspector_narrow_dark.png` (`940x680`, Dark, Inspector open — proves zero offscreen clipping even at near-minimum width)
- Outputs all PNGs to `GENKAN_SNAP_OUT` (default `build/snaps`) and prints a PASS/FAIL summary table; exits non-zero if any screenshot capture fails or any AX bounds/overflow assertion fails.

### 5.3 Makefile Targets

Add clean `.PHONY` targets in `Makefile`:
- `ui-ctl`: compiles `tools/mac_ui_ctl.swift` -> `build/mac_ui_ctl` (with `-swift-version 5 -target arm64-apple-macosx14.0 -O -warnings-as-errors`).
- `snap-app`: builds `build/genkan_snap` and runs it to generate `build/snaps/*.png` + AX bounds audit (kept separate from headless CI `make test` because GitHub Actions macOS runners lack Screen Recording/Accessibility permissions, while compiling `build/genkan_snap` and `build/mac_ui_ctl` cleanly in `app/build_app.sh` or `test-app` compile check ensures they never bitrot!).

## 6. Acceptance Criteria

1. `make clean && make && make test` passes 100% (all 16 C++ suites, `check-no-mmap`, `check-headers`, `test-agent`, `app`, `test-app`) with zero warnings and zero `@State` macros.
2. `make ui-ctl` and `make snap-app` compile cleanly with `-warnings-as-errors` and pass ALL 7 visual + AX bounds/overflow checks with 0 violations.
3. Live interactive walkthrough using `build/mac_ui_ctl` against `/Users/caloustemain/qwen4-metal/build/Genkan.app` succeeds (launch, `check-bounds`, click Inspector open/close, switch `Work Inside` <-> `Cloud Threshold` via `cmd+2` / `cmd+1`, resize `940x680` -> `1200x800`, capture live PNGs, quit cleanly).
4. Visual inspection of every captured PNG confirms:
   - Zero `Genkan Genkan` double title and zero clipped toolbar text.
   - Zero glass-inside-glass toolbar clutter and zero `>>` overflow chevron at `940px`.
   - Zero horizontal sidebar or Inspector clipping in both Light and Dark modes at `1200x800` and `940x680`.
   - Crisp rendered Markdown (headings, bold, inline code, code blocks with Copy button, tables) and clean Thinking card.
   - Multiline composer with inline clickable Reasoning Effort menu.
   - Human-readable labels everywhere (zero raw camelCase enum identifiers like `implementationProposal`).
   - Readable Step Check diffs without `debugDescription` quote clutter.
   - Working text-only Cloud Threshold scrubbing without forcing a folder first.
