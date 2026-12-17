import SwiftUI
import CoreText

@main
@MainActor
struct SnapApp: App {
    private let suite: String
    private let model: Workbench

    init() {
        let fonts = URL(fileURLWithPath: "app/Resources/Fonts", isDirectory: true)
        for file in (try? FileManager.default.contentsOfDirectory(at: fonts, includingPropertiesForKeys: nil)) ?? []
            where file.pathExtension == "ttf" {
            CTFontManagerRegisterFontsForURL(file as CFURL, .process, nil)
        }
        suite = "local.q4m.snapshot." + UUID().uuidString
        model = Workbench(preferences: AppPreferences(suite: suite), autoStart: false)
    }

    var body: some Scene {
        Window("Genkan", id: "brief") {
            WorkbenchView(model: model)
                .frame(minWidth: 920, minHeight: 620)
                .task { await run() }
        }
        .defaultSize(width: 1200, height: 800)
    }

    private func run() async {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        let path = ProcessInfo.processInfo.environment["GENKAN_SNAP_OUT"] ?? "build/snaps"
        let output = URL(fileURLWithPath: path, isDirectory: true)
        let names = ["01_empty_light", "02_chat_markdown_light", "03_brief_drawer_narrow",
                     "04_threshold_light", "05_inspector_dark", "06_step_check_light", "07_inspector_narrow_dark"]
        var passed = 0
        for (index, name) in names.enumerated() {
            do {
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                try await prepare(index + 1)
                try await Task.sleep(nanoseconds: 300_000_000)
                guard let window = NSApp.windows.first(where: { $0.isVisible && $0.canBecomeMain }) else {
                    throw UIError("No visible workbench")
                }
                window.isRestorable = false
                window.setFrameAutosaveName("")
                let narrow = [3, 7].contains(index + 1)
                let size = narrow ? CGSize(width: 940, height: 680) : CGSize(width: 1200, height: 800)
                window.setFrame(CGRect(origin: window.frame.origin, size: size), display: true)
                window.center()
                window.makeKeyAndOrderFront(nil)
                window.makeFirstResponder(nil)
                try await Task.sleep(nanoseconds: 650_000_000)
                guard let info = WindowInfo.visible().first(where: { $0.wid == window.windowNumber && $0.pid == getpid() })
                else { throw UIError("Window missing from WindowServer") }
                let png = output.appendingPathComponent(name + ".png").path
                // Serve our own AX requests on the main run loop while the client walks the tree.
                let result = try await Task.detached {
                    try info.capture(png)
                    let result = try WindowAudit(info).check()
                    guard info.bounds.size == size else { throw UIError("Unexpected window size \(info.bounds.size)") }
                    return result
                }.value
                print("PASS  \(name)  \(result)")
                passed += 1
            } catch {
                print("FAIL  \(name)  \(error)")
            }
            fflush(stdout)
        }
        model.clearPrivateState()
        UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        print("Genkan captures and AX bounds: \(passed)/\(names.count) passed")
        exit(passed == names.count ? 0 : 1)
    }

    private func prepare(_ state: Int) async throws {
        model.stage = .draft
        model.reset()
        model.configuration.model = "/Models/Qwen4-Q4_K_M.gguf"
        model.health = Self.ready
        model.theme = [5, 7].contains(state) ? .cedarDark : .snowCountry
        model.inspecting = [5, 7].contains(state)
        model.showAdvancedEngine = model.inspecting
        if [2, 3, 6].contains(state) {
            model.brief.workspacePath = FileManager.default.homeDirectoryForCurrentUser.path + "/Projects/Orchard"
        }
        switch state {
        case 2:
            let reply = ChatMessage(role: .assistant, text: """
            ### Keep the count in bounds
            Use **one comparison** with `std::min` to cap the batch size.

            ```cpp
            size_t batch(size_t available, size_t limit) {
                return std::min(available, limit);
            }
            ```

            | Available | Limit | Batch |
            | --- | --- | --- |
            | 18 | 32 | 18 |
            | 48 | 32 | 32 |
            """, stateSaved: true, reasoning: "Check both sides of the limit and keep the input types consistent.")
            model.messages = [
                ChatMessage(role: .user, text: "Use C++ for the examples."),
                ChatMessage(role: .assistant, text: "I’ll use standard C++."),
                ChatMessage(role: .user, text: "How can I limit each batch? Show two examples.", folderLabel: model.workspaceShortPath),
                reply
            ]
            model.expandedReasoning.insert(reply.id)
            model.chatDraft = "Add a test for an empty batch.\nKeep the function signature unchanged."
        case 3:
            model.prepareFolderTask(from: "Update orchard.py to skip empty batches.")
            model.brief.verifyIDs = ["python_syntax"]
            model.showBriefDetails = true
        case 4:
            model.switchMode(.threshold)
            model.people = "Mira Chen"
            model.entities = "Orchard Labs"
            model.hosts = "batch.internal"
            model.fields.question = "Review the retry policy for Mira Chen at Orchard Labs. How should batch.internal handle timeouts?"
            try await Task.sleep(nanoseconds: 250_000_000)
            model.preview()
            while model.processing { await Task.yield() }
            guard model.clean, model.job?.workspace == "", model.activeTokens.count == 3 else {
                throw UIError("Text-only preview failed")
            }
            model.selectedToken = model.activeTokens.first
        case 6:
            model.plan = CompiledLocalPlan(workspace: model.brief.workspacePath,
                files: ["orchard.py": FileRevision(bytes: nil, digest: "missing")], verifyID: "python_syntax")
            model.pending = try AgentEvent.parse(Data(#"{"v":1,"seq":1,"elapsed_ms":84,"revision":1,"run_id":"demo","type":"approval.required","data":{"id":"demo","tool":"run_verify"}}"#.utf8))
            model.stage = .waitingApproval
            model.diff = """
            --- orchard.py
            +++ orchard.py
            - def next_batch(rows, limit):
            -     return rows[:limit]
            + def next_batch(rows, limit):
            +     if limit <= 0:
            +         return []
            +     return rows[:limit]
            """
        default: break
        }
    }

    private static let ready = HealthSnapshot(
        reasoningEffort: "high", loaded: true, busy: false, generationId: 0, profile: "studio", device: "Apple Silicon",
        kvCache: "nvfp4", bind: "127.0.0.1", port: 0, maxCtx: 32768, nPast: 256, idleUnloadSec: 600,
        idleSeconds: 0, lastDecodeTps: 24, lastPrefillTps: 96, hostAvailableRamBytes: 48 << 30,
        hostFreeUnusedBytes: 32 << 30, hostReclaimableBytes: 16 << 30, gpuResidentBytes: 21796959027,
        maxGpuBytes: 38 << 30, minFreeRamBytes: 16 << 30, specCacheBytes: 0, engramCacheBytes: 0,
        prefixSnapBytes: 0, prefixSnapTokens: 0, prefixSnapHits: 0, prefixSnapSkipsCap: 0, prefixSnapSkipsRam: 0,
        specNgram: 6, specMtp: 0, specAdaptiveNgram: true, turnSnapMaxTokens: 16384, turnSnapBytes: 0,
        turnSnapTokens: 0, turnSnapHits: 0, turnSnapSkipsCap: 0, turnSnapSkipsRam: 0, turnSnapMaxHostBytes: 0)
}
