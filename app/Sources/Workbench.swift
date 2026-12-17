import SwiftUI

@MainActor
@Observable
final class Workbench {
    let engine = EngineSupervisor()
    let pasteboard = PasteboardController()
    private let preferences: AppPreferences
    private(set) var detectedModels = [String]()
    var theme: AppAppearanceTheme {
        didSet { preferences.appearanceTheme = theme }
    }
    var sandboxEnabled: Bool {
        didSet { preferences.sandboxEnabled = sandboxEnabled }
    }
    var inspecting = false
    var mode = GenkanMode.inside
    var stage = WorkbenchStage.draft
    var failure: FailureBanner? {
        didSet { failureDetail = nil }
    }
    var failureDetail: String?
    var health: HealthSnapshot?
    var configuration: EngineConfiguration
    private var poller: Task<Void, Never>?
    var starting = false
    var waking = false
    var resting = false
    var processing = false
    var chatBusy = false
    private var chatTask: Task<Void, Never>?
    private var stopTask: Task<Void, Never>?
    var wrapDiff = true
    var inFlight: Bool { stage == .running || stage == .waitingApproval || chatBusy }
    var locked: Bool { inFlight || processing || starting || waking || resting }

    // Work Inside — calm private chat + collapsible structured folder brief
    var reasoningEffort: ReasoningEffort {
        didSet { preferences.reasoningEffort = reasoningEffort }
    }
    var expandedReasoning = Set<UUID>()
    var messages = [ChatMessage]()
    var chatDraft = ""
    var showStructuredBrief = false
    var showBriefDetails = false
    // Keep view disclosure/popover flags on @Observable Workbench for CLT compatibility:
    // macOS 26 stock Command Line Tools (without Xcode.app) omit SwiftUIMacros.StateMacro.
    var showSealedPopover = false
    var showOptionalThresholdFields = false
    var showAdvancedEngine = false

    // Structured local folder brief & Seatbelt execution state
    var request = ""
    var brief = BriefDocument(originalRequest: "", objective: "", workspacePath: "")
    var refine = false
    var events = [AgentEvent]()
    var pending: AgentEvent?
    var plan: CompiledLocalPlan?
    var runSandboxed: Bool?
    var diff = ""
    var outcome = ""

    // Cloud Threshold — two-pane scrubber & safe round-trip import
    var job: DecompileJob?
    var packet: Packet?
    var kind = PacketKind.implementationProposal
    var fields = PacketFields(question: "")
    var people = ""
    var entities = ""
    var hosts = ""
    var semantic = false
    var incoming = ""
    var advisory = ""
    var clean = false
    var copied = false
    var selectedToken: String?
    var clipboardNotice: String?
    private(set) var previewRevision: UInt64 = 0
    private var previewTask: Task<Void, Never>?

    init(preferences: AppPreferences = AppPreferences(), autoStart: Bool = true,
         searchDirs: [String] = ModelDiscovery.defaultSearchDirs,
         executable: String = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/qwen4-metal").path) {
        self.preferences = preferences
        configuration = EngineConfiguration(executable: executable, model: "", maxContext: preferences.maxContext,
                                            kvCache: preferences.kvCache, specNgram: preferences.specNgram,
                                            specMtp: preferences.specMtp, engramCacheMB: preferences.engramCacheMB,
                                            turnSnapMaxTokens: preferences.turnSnapMaxTokens,
                                            pleGguf: preferences.pleGgufPath, ubatch: preferences.ubatch)
        reasoningEffort = preferences.reasoningEffort
        theme = preferences.appearanceTheme
        sandboxEnabled = preferences.sandboxEnabled
        guard autoStart else { return }
        detectedModels = ModelDiscovery.discover(profile: configuration.profile, searchDirs: searchDirs)
        if let path = preferences.lastModelPath ?? detectedModels.first {
            setModel(path, save: false)
        }
        startPolling()
    }

    func startPolling() {
        guard poller == nil else { return }
        poller = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                await self.refresh()
                try? await Task.sleep(nanoseconds: 2_000_000_000)
            }
        }
    }

    func stopPolling() {
        poller?.cancel()
        poller = nil
    }

    // MARK: - Derived Genkan Presentation State

    var effectiveRunSandboxed: Bool { runSandboxed ?? sandboxEnabled }

    var isWakingForRequest: Bool { waking || (chatBusy && health?.loaded != true) }

    var markState: GenkanMarkState {
        guard let h = health, h.loaded else { return .asleep }
        if mode == .threshold, clean, packet != nil { return .passthrough }
        return .sealed
    }

    static func shortPath(_ rawPath: String) -> String {
        guard !rawPath.isEmpty else { return "" }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if rawPath == home { return "~" }
        if rawPath.hasPrefix(home + "/") {
            return "~" + rawPath.dropFirst(home.count)
        }
        return rawPath
    }

    var workspaceShortPath: String {
        Self.shortPath(brief.workspacePath)
    }

    var sealedPillText: String {
        if brief.workspacePath.isEmpty {
            return "Quiet chat · No folder open"
        }
        return sandboxEnabled
            ? "\(workspaceShortPath) · Sealed · No outside network"
            : "\(workspaceShortPath) · Seatbelt OFF"
    }

    var sealedPopoverTitle: String {
        if brief.workspacePath.isEmpty { return "Quiet Chat · No Folder Open" }
        return sandboxEnabled ? "Sealed Room · macOS Seatbelt Active" : "Seatbelt Sandbox Turned Off"
    }

    var sealedPopoverLead: String {
        if brief.workspacePath.isEmpty {
            return "Genkan is answering privately over 127.0.0.1 with zero folder write access and zero internet."
        }
        if sandboxEnabled {
            return "Enforced by /usr/bin/sandbox-exec on every verified folder check:"
        }
        return "Seatbelt isolation is disabled in Settings or Inspector:"
    }

    var sealedPopoverBullets: [String] {
        guard !brief.workspacePath.isEmpty else { return [] }
        if sandboxEnabled {
            return [
                "One folder only: writes limited strictly to \(workspaceShortPath).",
                "Outside network cut off: kernel blocks all sockets.",
                "Doors shut: ~/.ssh, ~/.aws, ~/.gnupg, and Keychains unreadable."
            ]
        }
        return [
            "Verification commands run without /usr/bin/sandbox-exec.",
            "Child process network sockets and credential paths are not kernel-blocked.",
            "File writes still require your Step Check approval and SHA-256 scope checks."
        ]
    }

    var folderSubtitle: String {
        if brief.workspacePath.isEmpty { return "Private offline chat inside Mac" }
        let fileCount = brief.normalizedAllowedPaths.count
        let verify = brief.verifyIDs.first ?? "text"
        if fileCount == 0 {
            return sandboxEnabled ? "Sealed folder · Select files in Brief" : "Seatbelt OFF · Select files in Brief"
        }
        return sandboxEnabled
            ? "\(fileCount) \(fileCount == 1 ? "file" : "files") in scope · \(verify)"
            : "\(fileCount) \(fileCount == 1 ? "file" : "files") in scope · \(verify) · Seatbelt OFF"
    }

    func failureBannerText(_ failure: FailureBanner) -> String {
        if let detail = failureDetail, !detail.isEmpty { return detail }
        switch failure {
        case .stale:
            return "Folder changed on disk. Refresh before stepping forward."
        case .unresolved:
            return "Paused at the threshold: unresolved or ambiguous spans found. Revise before copying out."
        default:
            return failure.rawValue
        }
    }

    var footerIsolationText: String {
        sandboxEnabled ? "Loopback 127.0.0.1 · Seatbelt on" : "Loopback engine · Seatbelt OFF"
    }

    var checkName: String {
        switch plan?.verifyID {
        case "python_syntax": return "Python syntax check"
        case "text": return "UTF-8 readability check"
        default: return "local check"
        }
    }

    var stepCheckHeadline: String {
        if let event = pending {
            let paths = plan?.files.keys.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) } ?? []
            let index = event.data.fileIndex ?? -1
            if event.data.tool == "run_verify" {
                return "Step check · Run \(checkName)?"
            } else if paths.indices.contains(index) {
                return "Step check · Edit \(paths[index])?"
            }
            return "Step check · Confirm local action?"
        }
        if stage == .running {
            return effectiveRunSandboxed ? "Working inside sealed folder" : "Working in folder (Seatbelt OFF)"
        }
        return outcome == "verified" ? "Verified inside folder" : "Folder run summary"
    }

    var stepCheckBadge: String {
        if stage == .waitingApproval { return "Waiting for you" }
        if stage == .running { return effectiveRunSandboxed ? "Seatbelt active" : "Seatbelt OFF" }
        if outcome == "verified" { return effectiveRunSandboxed ? "Verified (Seatbelt)" : "Verified (Seatbelt OFF)" }
        return outcome.isEmpty ? "Finished" : outcome
    }

    var stepCheckSummaryText: String {
        if outcome == "verified" && failure == nil {
            return effectiveRunSandboxed
                ? "Verified inside Seatbelt. All requested checks passed."
                : "Verified with Seatbelt OFF. All requested checks passed."
        }
        return "Run finished with status: \(outcome.isEmpty ? "incomplete" : outcome). Review any partial changes below."
    }

    var stepCheckApprovalNotice: String {
        if pending?.data.tool == "run_verify" {
            return effectiveRunSandboxed
                ? "This check runs inside Seatbelt. Changes already written to disk will remain."
                : "Seatbelt is OFF for this check. Changes already written to disk will remain."
        }
        return effectiveRunSandboxed
            ? "Disk writes cannot be undone automatically. Approving applies this exact change and runs your local check inside Seatbelt."
            : "Disk writes cannot be undone automatically. Seatbelt is OFF for this run; approving applies this exact change on disk."
    }

    var footerMemorySummary: String {
        if starting { return "Starting local engine…" }
        if resting { return "Resting model and freeing RAM…" }
        if isWakingForRequest { return "Waking Qwen4 inside your Mac…" }
        guard let h = health else {
            return configuration.model.isEmpty
                ? "No local GGUF model selected"
                : "Engine resting · 0 GiB RAM"
        }
        if !h.loaded {
            return "\(h.profileDisplay) · Model resting · 0 GiB RAM · Wakes on next message"
        }
        let lookup = h.engramCacheBytes == 0 ? "0 GiB lookup" : "\(h.engramCacheBytes.gbClean) lookup"
        let saved = h.turnSnapBytes > 0 ? " · State saved" : ""
        return "\(h.profileDisplay) · Qwen4 ready · \(h.gpuResidentBytes.gbClean) RAM (\(lookup))\(saved)"
    }

    var menuBarLabel: String {
        if starting { return "Starting…" }
        if resting { return "Resting…" }
        if isWakingForRequest { return "Waking…" }
        guard let h = health, h.loaded else { return "0 GiB" }
        return h.gpuResidentBytes.gbClean
    }

    var activeTokens: [String] {
        guard let packet = packet else { return [] }
        let regex = try! NSRegularExpression(pattern: #"⟦[^⟦⟧]+⟧"#)
        let source = packet.fields.joined(separator: "\n")
        var seen = Set<String>()
        var ordered = [String]()
        for match in regex.matches(in: source, range: NSRange(source.startIndex..., in: source)) {
            if let r = Range(match.range, in: source) {
                let tok = String(source[r])
                if seen.insert(tok).inserted { ordered.append(tok) }
            }
        }
        return ordered
    }

    var thresholdReceipt: ThresholdReceipt {
        guard let job = job else {
            return ThresholdReceipt(paths: 0, hosts: 0, people: 0, companies: 0, emails: 0, secrets: 0)
        }
        let keys = activeTokens.isEmpty ? Array(job.map.entries.keys) : activeTokens
        var paths = 0, hostsCount = 0, peopleCount = 0, companiesCount = 0, emailsCount = 0, secretsCount = 0
        for key in keys {
            guard let entry = job.map.entries[key] else { continue }
            switch entry.kind {
            case .file, .workspace: paths += 1
            case .service: hostsCount += 1
            case .person: peopleCount += 1
            case .entity: companiesCount += 1
            case .email: emailsCount += 1
            case .secret: secretsCount += 1
            }
        }
        return ThresholdReceipt(paths: paths, hosts: hostsCount, people: peopleCount,
                                companies: companiesCount, emails: emailsCount, secrets: secretsCount)
    }

    func inspectToken(_ alias: String) -> (kind: String, detail: String)? {
        guard let entry = job?.map.entries[alias] else { return nil }
        switch entry.kind {
        case .file: return ("Local file", entry.originalValue ?? "(stays inside)")
        case .workspace: return ("Folder path", entry.originalValue ?? "(stays inside)")
        case .service: return ("Internal host", entry.originalValue ?? "(stays inside)")
        case .person: return ("Person name", entry.originalValue ?? "(stays inside)")
        case .entity: return ("Company / project", entry.originalValue ?? "(stays inside)")
        case .email: return ("Email address", entry.originalValue ?? "(stays inside)")
        case .secret: return ("Secret stripped", "Never stored in reverse map")
        }
    }

    // MARK: - Mode Switching & Model Control

    func switchMode(_ next: GenkanMode) {
        guard !inFlight else { return }
        mode = next
        if next == .threshold {
            syncThresholdFieldsFromBrief(overwrite: false)
        }
    }

    private func syncThresholdFieldsFromBrief(overwrite: Bool) {
        if overwrite || fields.question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if !brief.objective.isEmpty {
                fields.question = brief.objective
            } else if !request.isEmpty {
                fields.question = request
            } else if let lastUser = messages.last(where: { $0.role == .user }) {
                fields.question = lastUser.text
            }
        }
        let deliv = brief.thresholdDeliverables
        if (overwrite || fields.minimalContext.isEmpty) && !deliv.isEmpty {
            fields.minimalContext = "Deliverables:\n" + deliv
        } else if overwrite {
            fields.minimalContext = ""
        }
        let inv = brief.workspacePath.isEmpty ? "" : brief.thresholdInvariants
        if (overwrite || fields.invariants.isEmpty) && !inv.isEmpty {
            fields.invariants = inv
        } else if overwrite {
            fields.invariants = ""
        }
        if (overwrite || fields.acceptanceCriteria.isEmpty) && !brief.normalizedAcceptanceCriteria.isEmpty {
            fields.acceptanceCriteria = brief.normalizedAcceptanceCriteria.joined(separator: "\n")
        } else if overwrite {
            fields.acceptanceCriteria = ""
        }
        if !brief.exportPolicy.contains(kind),
           let first = PacketKind.allCases.first(where: brief.exportPolicy.contains) {
            kind = first
        }
    }

    func setModel(_ path: String, save: Bool = true) {
        guard !locked else { return }
        guard let model = ModelDiscovery.canonicalModel(path) else { failure = .model; return }
        if !detectedModels.contains(model) { detectedModels.append(model) }
        configuration.model = model
        if save { preferences.lastModelPath = model }
        restart()
    }

    // Apply a preset in one transaction so hybrid mode only restarts once.
    func updateEngine(_ change: (inout EngineConfiguration) -> Void) {
        guard !locked else { return }
        var next = configuration
        change(&next)
        guard next != configuration else { return }
        preferences.kvCache = next.kvCache ?? "nvfp4"
        preferences.specNgram = next.specNgram
        preferences.specMtp = next.specMtp
        preferences.engramCacheMB = next.engramCacheMB
        preferences.turnSnapMaxTokens = next.turnSnapMaxTokens
        preferences.maxContext = next.maxContext
        preferences.pleGgufPath = next.pleGguf
        preferences.ubatch = next.ubatch
        configuration = next
        restart()
    }

    func choosePle() {
        guard !locked else { return }
        let panel = NSOpenPanel()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard let path = ModelDiscovery.canonicalPleModel(url.path) else { failure = .ple; return }
        updateEngine { $0.pleGguf = path }
    }

    func restModel() {
        guard !locked, health != nil else { return }
        resting = true
        failure = nil
        Task {
            defer { resting = false }
            do {
                try await engine.unload()
                await refresh()
            } catch {
                failure = error as? FailureBanner ?? .unavailable
            }
        }
    }

    func wakeModel() {
        guard !locked else { return }
        if health == nil {
            restart()
            return
        }
        guard health?.loaded == false else { return }
        waking = true
        failure = nil
        Task {
            defer { waking = false }
            do {
                try await engine.wake()
                await refresh()
            } catch {
                failure = error as? FailureBanner ?? .unavailable
            }
        }
    }

    func invalidatePacketPreview() {
        previewRevision &+= 1
        previewTask?.cancel()
        previewTask = nil
        if mode == .threshold { processing = false }
        guard packet != nil || clean || copied || selectedToken != nil else { return }
        pasteboard.clearIfOwned()
        packet = nil
        clean = false
        copied = false
        selectedToken = nil
        clipboardNotice = nil
    }

    func clearPrivateState() {
        previewRevision &+= 1
        previewTask?.cancel()
        previewTask = nil
        if mode == .threshold { processing = false }
        pasteboard.clearIfOwned()
        job?.end()
        job = nil
        packet = nil
        clean = false
        copied = false
        incoming = ""
        advisory = ""
        plan = nil
        selectedToken = nil
        clipboardNotice = nil
    }

    private func clearFolderExecutionState() {
        clearPrivateState()
        events = []
        pending = nil
        diff = ""
        outcome = ""
        runSandboxed = nil
    }

    func reset() {
        guard !locked else { return }
        clearFolderExecutionState()
        stage = .draft
        mode = .inside
        failure = nil
        messages = []
        expandedReasoning.removeAll()
        chatDraft = ""
        showStructuredBrief = false
        showBriefDetails = false
        showSealedPopover = false
        showOptionalThresholdFields = false
        showAdvancedEngine = false
        request = ""
        fields = PacketFields(question: "")
        brief = BriefDocument(originalRequest: "", objective: "", workspacePath: "")
        people = ""
        entities = ""
        hosts = ""
    }

    func detachFolder() {
        guard !locked else { return }
        clearFolderExecutionState()
        brief = BriefDocument(originalRequest: "", objective: "", workspacePath: "")
        request = ""
        fields = PacketFields(question: "")
        stage = .draft
        showStructuredBrief = false
        showBriefDetails = false
        showSealedPopover = false
        showOptionalThresholdFields = false
        showAdvancedEngine = false
    }

    @discardableResult
    func setWorkspace(_ rawPath: String) -> Bool {
        guard !locked else { return false }
        guard let path = try? canonicalWorkspace(rawPath) else { failure = .scope; return false }
        if path != brief.workspacePath {
            clearFolderExecutionState()
            brief = BriefDocument(originalRequest: "", objective: "", workspacePath: path)
            request = ""
            fields = PacketFields(question: "")
            stage = .draft
            showBriefDetails = false
        }
        failure = nil
        return true
    }

    func select(model: Bool) {
        guard !locked else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = !model
        panel.canChooseFiles = model
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if model {
            setModel(url.path)
        } else {
            _ = setWorkspace(url.path)
        }
    }

    func restart() {
        guard !configuration.model.isEmpty, !locked else { return }
        starting = true
        health = nil
        if stage == .draft || stage == .ready { failure = nil }
        Task {
            defer { starting = false }
            do {
                try await engine.start(configuration)
                health = try await engine.health()
            } catch { failure = error as? FailureBanner ?? .unavailable }
        }
    }

    func refresh() async {
        guard !starting, !configuration.model.isEmpty else { return }
        if health == nil {
            guard await engine.isRunning else { return }
        }
        do {
            health = try await engine.health()
            if failure == .unavailable { failure = nil }
        } catch {
            if !starting {
                health = nil
                failure = .unavailable
            }
        }
    }

    // MARK: - Work Inside: Direct Local Chat

    static func boundedChatHistory(system: String, messages: [ChatMessage], maxContext: Int,
                                   replyReserve: Int = 1024,
                                   countTokens: (String) async -> Int) async -> [EngineSupervisor.ChatTurn]? {
        guard !messages.isEmpty else { return nil }
        let budget = max(256, maxContext - replyReserve - 256)
        let systemTokens = await countTokens(system) + 16
        var window = Array(messages.suffix(12))
        var msgTokens = [Int]()
        msgTokens.reserveCapacity(window.count)
        for m in window {
            var count = await countTokens(m.text) + 16
            if let reasoning = m.reasoning { count += await countTokens(reasoning) }
            msgTokens.append(count)
        }
        var total = systemTokens + msgTokens.reduce(0, +)
        while total > budget && window.count > 1 {
            // Drop oldest complete user+assistant turn together when possible, keeping newest prompt intact.
            let dropCount = (window.count > 2 && window[0].role == .user && window[1].role == .assistant) ? 2 : 1
            for _ in 0..<dropCount {
                total -= msgTokens.removeFirst()
                window.removeFirst()
            }
        }
        guard total <= budget else { return nil }
        return [(role: "system", content: system, reasoning: nil)] + window.map {
            (role: $0.role == .user ? "user" : "assistant", content: $0.text, reasoning: $0.reasoning)
        }
    }

    func sendChat() {
        let text = chatDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !locked else { return }
        guard health != nil else { failure = .unavailable; return }
        let label = brief.workspacePath.isEmpty ? "Inside Mac" : workspaceShortPath
        let userMessage = ChatMessage(role: .user, text: text, folderLabel: label)
        messages.append(userMessage)
        chatDraft = ""
        failure = nil
        chatBusy = true
        let folderGuidance = sandboxEnabled
            ? "The user has attached folder \(workspaceShortPath) with Seatbelt sandbox enabled. Answer clearly; if they want verified file edits inside Seatbelt, remind them they can open Structured Brief and run a Step Check."
            : "The user has attached folder \(workspaceShortPath) (Seatbelt sandbox is currently OFF). Answer clearly; if they want verified file edits, remind them they can open Structured Brief and run a Step Check."
        let system = brief.workspacePath.isEmpty
            ? "You are Genkan, a private local AI running completely offline on the user's Mac via qwen4-metal. Answer clearly, concisely, and honestly."
            : "You are Genkan, a private local AI running completely offline on the user's Mac via qwen4-metal. \(folderGuidance)"
        let maxCtx = health?.maxCtx ?? (configuration.maxContext ?? configuration.profile.context)
        let effort = reasoningEffort
        let snapshot = messages
        var reply = ChatMessage(role: .assistant, text: "", folderLabel: "Local Qwen4")
        reply.isStreaming = true
        let index = messages.count
        messages.append(reply)
        chatTask = Task {
            defer {
                messages[index].isStreaming = false
                if messages[index].text.isEmpty && messages[index].reasoning?.isEmpty != false {
                    messages.removeLast()
                    if failure == .badRequest {
                        messages.removeLast()
                        if chatDraft.isEmpty { chatDraft = text }
                    }
                }
                chatBusy = false
                chatTask = nil
                stopTask = nil
            }
            let history = await Self.boundedChatHistory(system: system, messages: snapshot, maxContext: maxCtx,
                                                        replyReserve: min(effort.maxTokens, maxCtx / 2)) { [engine] chunk in
                if Task.isCancelled { return 0 }
                if let exact = try? await engine.tokenize(chunk) { return exact }
                return max(1, (chunk.utf8.count + 2) / 3)
            }
            do {
                try Task.checkCancellation()
                guard let history else { throw FailureBanner.badRequest }
                try await engine.chatStream(messages: history, reasoningEffort: effort) { reasoning, content in
                    guard !Task.isCancelled else { return }
                    if !reasoning.isEmpty {
                        if self.messages[index].reasoning == nil { self.messages[index].reasoning = "" }
                        self.messages[index].reasoning?.append(reasoning)
                    }
                    self.messages[index].text.append(content)
                }
                await refresh()
                try Task.checkCancellation()
                messages[index].stateSaved = (health?.turnSnapBytes ?? 0) > 0
            } catch {
                if Task.isCancelled {
                    await stopTask?.value
                } else {
                    await engine.waitUntilIdle()
                    await refresh()
                    if let streamError = error as? EngineSupervisor.StreamFailure {
                        failure = .interrupted
                        let detail = streamError.message.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !detail.isEmpty { failureDetail = detail }
                    } else {
                        failure = error as? FailureBanner ?? .interrupted
                    }
                }
            }
        }
    }

    func prepareFolderTask(from prompt: String? = nil) {
        guard !locked else { return }
        let seed = (prompt ?? chatDraft).trimmingCharacters(in: .whitespacesAndNewlines)
        if !seed.isEmpty { request = seed }
        else if request.isEmpty, let last = messages.last(where: { $0.role == .user }) { request = last.text }
        showStructuredBrief = true
        if !request.isEmpty, !brief.workspacePath.isEmpty {
            structure()
        }
    }

    // MARK: - Structured Brief, Cloud Threshold & Seatbelt Agent

    func structure() {
        guard !locked else { return }
        let workspace = brief.workspacePath
        clearFolderExecutionState()
        let doc = PromptStructurer.manual(request, workspace: workspace)
        brief = doc
        failure = nil
        stage = .ready
        showBriefDetails = !doc.knownFacts.isEmpty || !doc.assumptions.isEmpty
        guard refine else { return }
        processing = true
        Task {
            defer { processing = false }
            let refined = await PromptStructurer.refine(doc) { [engine] in try await engine.ask($0) }
            guard brief.workspacePath == workspace else { return }
            brief = refined
            if !refined.assumptions.isEmpty || !refined.knownFacts.isEmpty || !refined.openQuestions.isEmpty {
                showBriefDetails = true
            }
            if brief.objectiveSource != .inferred { failure = .offline }
        }
    }

    func export() {
        guard !locked else { return }
        clearPrivateState()
        stage = .exporting
        mode = .threshold
        fields = PacketFields(question: "")
        syncThresholdFieldsFromBrief(overwrite: true)
        failure = nil
    }

    static func lines(_ text: String) -> [String] {
        text.components(separatedBy: .newlines).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    private func jobMatchesBrief(_ existing: DecompileJob, workspace: String) -> Bool {
        let cleanAllowed = Set(brief.normalizedAllowedPaths)
        let cleanTrusted = Set(brief.verifyIDs).intersection(Verification.commands.keys)
        return existing.active &&
            existing.workspace == workspace &&
            Set(existing.scanner.files.keys) == cleanAllowed &&
            existing.policy == brief.exportPolicy &&
            existing.trusted == cleanTrusted
    }

    func preview() {
        previewRevision &+= 1
        previewTask?.cancel()
        let rev = previewRevision
        packet = nil
        clean = false
        copied = false
        selectedToken = nil
        clipboardNotice = nil
        failure = nil
        processing = true
        previewTask = Task {
            defer {
                if previewRevision == rev {
                    processing = false
                    previewTask = nil
                }
            }
            do {
                let scanner = DeterministicScanner(people: Self.lines(people), entities: Self.lines(entities), hosts: Self.lines(hosts))
                let boundary: DecompileJob
                let canon = brief.workspacePath.isEmpty ? "" : try canonicalWorkspace(brief.workspacePath)
                if let existing = job, jobMatchesBrief(existing, workspace: canon),
                   existing.scanner.people == scanner.people,
                   existing.scanner.entities == scanner.entities,
                   existing.scanner.hosts == scanner.hosts {
                    boundary = existing
                } else {
                    job?.end()
                    let fresh = try DecompileJob(brief: brief, scanner: scanner, allowEmptyWorkspace: true)
                    job = fresh
                    boundary = fresh
                }
                let review: (String) async throws -> [SemanticFinding] = { [engine] text in
                    try await SemanticFinding.review(text) { try await engine.ask($0) }
                }
                let result = try await boundary.compilePacket(kind, fields: fields, review: semantic ? review : nil)
                guard previewRevision == rev else { return }
                packet = result
                clean = ExportValidator.validateExport([result], job: boundary).clean
                if !clean { failure = .unresolved }
            } catch {
                guard previewRevision == rev else { return }
                failure = error as? FailureBanner ?? .unresolved
            }
        }
    }

    func copy() {
        guard let packet = packet, let job = job else { failure = .expired; return }
        do {
            try pasteboard.copy([packet], job: job)
            copied = true
            clipboardNotice = "Copied transient clean prompt"
        } catch { failure = error as? FailureBanner ?? .clipboard }
    }

    func clearClipboard() {
        let cleared = pasteboard.clearIfOwned()
        copied = false
        clipboardNotice = cleared ? "Clipboard cleared" : "Clipboard already changed"
    }

    func reviewImport() {
        guard !locked else { return }
        guard let job = job else { failure = .expired; return }
        do {
            guard !brief.workspacePath.isEmpty else { throw FailureBanner.scope }
            let canon = try canonicalWorkspace(brief.workspacePath)
            guard canon == job.workspace else { throw FailureBanner.scope }
            guard jobMatchesBrief(job, workspace: canon) else { throw FailureBanner.expired }
            let proposal = try FrontierImportValidator.parseAndValidateImport(Data(incoming.utf8), job: job)
            let compiled = try FrontierImportValidator.compileLocalPlan(proposal, job: job)
            invalidatePacketPreview()
            events = []
            pending = nil
            diff = ""
            outcome = ""
            runSandboxed = nil
            plan = compiled
            advisory = proposal.comments
            failure = nil
            stage = .ready
            mode = .inside
            showStructuredBrief = true
        } catch { failure = error as? FailureBanner ?? .invalid }
    }

    func run() {
        guard !locked else { return }
        failure = nil
        do {
            let currentWorkspace = try canonicalWorkspace(brief.workspacePath)
            if let existing = plan {
                guard try canonicalWorkspace(existing.workspace) == currentWorkspace else {
                    plan = nil
                    throw FailureBanner.scope
                }
            } else {
                let files = try FileRevision.capture(brief.normalizedAllowedPaths, root: currentWorkspace)
                guard let id = brief.verifyIDs.first, Verification.commands[id] != nil else { throw FailureBanner.invalid }
                plan = CompiledLocalPlan(workspace: currentWorkspace, files: files, verifyID: id)
            }
            guard let plan = plan, let script = Bundle.main.path(forResource: "q4m_agent", ofType: "py") else {
                throw FailureBanner.unavailable
            }
            try plan.checkCurrent()
            let useSandbox = sandboxEnabled
            runSandboxed = useSandbox
            mode = .inside
            stage = .running
            events = []
            outcome = ""
            diff = ""
            Task {
                do {
                    outcome = try await engine.run(script: script, goal: brief.goal, plan: plan, budget: brief.budget,
                                                   sandbox: useSandbox) { event in
                        self.events.append(event)
                        if event.type == "approval.required" {
                            self.pending = event
                            self.stage = .waitingApproval
                        }
                        if event.type == "change.applied" { self.updateDiff(plan) }
                    }
                    switch outcome {
                    case "verified": failure = nil
                    case "interrupted": failure = .interrupted
                    case "cancelled": failure = .cancelled
                    case "stale_revision": failure = .stale
                    case "memory": failure = .memory
                    case "busy": failure = .busy
                    default: if failure == nil { failure = .verification }
                    }
                } catch { failure = error as? FailureBanner ?? .interrupted }
                pending = nil
                updateDiff(plan)
                stage = .reviewing
                await refresh()
            }
        } catch {
            failure = error as? FailureBanner ?? .scope
            stage = .error
        }
    }

    static func formatDiffLine(_ raw: String) -> String {
        var result = ""
        for scalar in raw.unicodeScalars {
            switch scalar.value {
            case 0...31: result.unicodeScalars.append(UnicodeScalar(0x2400 + scalar.value)!)
            case 127: result.append("␡")
            default:
                switch scalar.properties.generalCategory {
                case .format, .control, .lineSeparator, .paragraphSeparator:
                    result += String(format: "⟨U+%04X⟩", scalar.value)
                default: result.unicodeScalars.append(scalar)
                }
            }
        }
        let trailing = result.reversed().prefix { $0 == " " }.count
        return String(result.dropLast(trailing)) + String(repeating: "·", count: trailing)
    }

    // A full replace hunk avoids eliding repeated lines. Escape controls so
    // carriage returns and missing final newlines remain visible.
    func updateDiff(_ plan: CompiledLocalPlan) {
        func lines(_ data: Data?, _ sign: String) -> String {
            guard let data, !data.isEmpty else { return "" }
            // Split bytes so Swift's single CRLF grapheme never hides a carriage return.
            var rows = data.split(separator: 10, omittingEmptySubsequences: false)
            if data.last == 10 { rows.removeLast() }
            let body = rows.map { sign + Self.formatDiffLine(String(decoding: $0, as: UTF8.self)) }
            return body.joined(separator: "\n") + (data.last == 10 ? "" : "\n⤷ No final newline")
        }
        diff = plan.files.keys.sorted().map { path in
            let safePath = Self.formatDiffLine(path)
            let old = plan.files[path]!
            guard let new = try? FileRevision.read(path, root: plan.workspace) else {
                failure = .stale
                return "\(safePath) • Unreadable"
            }
            if old == new { return "\(safePath) • Unchanged • \(old.digest)" }
            return "--- \(safePath)  \(old.digest)\n+++ \(safePath)  \(new.digest)\n" +
                lines(old.bytes, "- ") + "\n" + lines(new.bytes, "+ ")
        }.joined(separator: "\n\n")
    }

    func answer(_ approve: Bool) {
        guard let id = pending?.data.id else { return }
        pending = nil
        stage = .running
        if !approve { failure = .declined }
        Task {
            do { try await engine.decide(id: id, approve: approve) }
            catch { failure = .interrupted }
        }
    }

    func stop() {
        pending = nil
        if let chatTask {
            guard stopTask == nil else { return }
            chatTask.cancel()
            stopTask = Task {
                await engine.stop()
                await engine.waitUntilIdle()
                await refresh()
            }
            return
        }
        if stage == .waitingApproval { stage = .running }
        Task { await engine.stop() }
    }
}
