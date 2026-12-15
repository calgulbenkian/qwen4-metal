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
    var failure: FailureBanner?
    var health: HealthSnapshot?
    var configuration: EngineConfiguration
    var starting = false
    var waking = false
    var processing = false
    var chatBusy = false
    var inFlight: Bool { stage == .running || stage == .waitingApproval || chatBusy }
    var locked: Bool { inFlight || processing || starting || waking }

    // Work Inside — calm private chat + collapsible structured folder brief
    var messages = [ChatMessage]()
    var chatDraft = ""
    var showStructuredBrief = false

    // Structured local folder brief & Seatbelt execution state
    var request = ""
    var brief = BriefDocument(originalRequest: "", objective: "", workspacePath: "")
    var refine = false
    var events = [AgentEvent]()
    var pending: AgentEvent?
    var plan: CompiledLocalPlan?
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

    init(preferences: AppPreferences = AppPreferences(), autoStart: Bool = true,
         searchDirs: [String] = ModelDiscovery.defaultSearchDirs,
         executable: String = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/qwen4-metal").path) {
        self.preferences = preferences
        configuration = EngineConfiguration(executable: executable, model: "", maxContext: preferences.maxContext,
                                            kvCache: preferences.kvCache, specNgram: preferences.specNgram,
                                            specMtp: preferences.specMtp, engramCacheMB: preferences.engramCacheMB,
                                            turnSnapMaxTokens: preferences.turnSnapMaxTokens,
                                            pleGguf: preferences.pleGgufPath, ubatch: preferences.ubatch)
        theme = preferences.appearanceTheme
        sandboxEnabled = preferences.sandboxEnabled
        guard autoStart else { return }
        detectedModels = ModelDiscovery.discover(profile: configuration.profile, searchDirs: searchDirs)
        if let path = preferences.lastModelPath ?? detectedModels.first {
            setModel(path, save: false)
        }
    }

    // MARK: - Derived Genkan Presentation State

    var markState: GenkanMarkState {
        guard let h = health, h.loaded else { return .asleep }
        if mode == .threshold, clean, packet != nil { return .passthrough }
        return .sealed
    }

    var workspaceShortPath: String {
        guard !brief.workspacePath.isEmpty else { return "" }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if brief.workspacePath == home { return "~" }
        if brief.workspacePath.hasPrefix(home + "/") {
            return "~" + brief.workspacePath.dropFirst(home.count)
        }
        return brief.workspacePath
    }

    var sealedPillText: String {
        if brief.workspacePath.isEmpty {
            return "Quiet chat · No folder open"
        }
        return sandboxEnabled
            ? "\(workspaceShortPath) · Sealed · No outside network"
            : "\(workspaceShortPath) · Seatbelt OFF"
    }

    var footerMemorySummary: String {
        if starting { return "Starting local engine…" }
        if waking { return "Waking Qwen4 inside your Mac…" }
        guard let h = health else {
            return configuration.model.isEmpty
                ? "No local GGUF model selected"
                : "Engine resting · 0 GB RAM"
        }
        if !h.loaded {
            return "\(h.profileDisplay) · Model resting · 0 GB RAM · Wakes on next message"
        }
        let lookup = h.engramCacheBytes == 0 ? "0 GB lookup" : "\(h.engramCacheBytes.gbClean) lookup"
        let saved = h.turnSnapBytes > 0 ? " · State saved" : ""
        return "\(h.profileDisplay) · Qwen4 ready · \(h.gpuResidentBytes.gbClean) RAM (\(lookup))\(saved)"
    }

    var menuBarLabel: String {
        if starting { return "Starting…" }
        if waking { return "Waking…" }
        guard let h = health, h.loaded else { return "0 GB" }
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
            if fields.question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                if !brief.objective.isEmpty {
                    fields.question = brief.objective
                } else if !request.isEmpty {
                    fields.question = request
                } else if let lastUser = messages.last(where: { $0.role == .user }) {
                    fields.question = lastUser.text
                }
            }
            if fields.acceptanceCriteria.isEmpty && !brief.acceptanceCriteria.isEmpty {
                fields.acceptanceCriteria = brief.acceptanceCriteria.joined(separator: "\n")
            }
            if !brief.exportPolicy.contains(kind),
               let first = PacketKind.allCases.first(where: brief.exportPolicy.contains) {
                kind = first
            }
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
        Task {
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

    func clearPrivateState() {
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

    func reset() {
        clearPrivateState()
        stage = .draft
        mode = .inside
        failure = nil
        messages = []
        chatDraft = ""
        showStructuredBrief = false
        request = ""
        fields = PacketFields(question: "")
        brief = BriefDocument(originalRequest: "", objective: "", workspacePath: "")
        events = []
        pending = nil
        diff = ""
        outcome = ""
        people = ""
        entities = ""
        hosts = ""
    }

    func detachFolder() {
        guard !locked else { return }
        clearPrivateState()
        brief.workspacePath = ""
        brief.allowedPaths = []
        stage = .draft
        showStructuredBrief = false
    }

    func select(model: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = !model
        panel.canChooseFiles = model
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if model {
            setModel(url.path)
        } else {
            guard let path = try? canonicalWorkspace(url.path) else { failure = .scope; return }
            brief.workspacePath = path
            brief.allowedPaths.removeAll()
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
        guard health != nil, !starting else { return }
        do { health = try await engine.health() }
        catch {
            if !starting {
                health = nil
                failure = .unavailable
            }
        }
    }

    // MARK: - Work Inside: Direct Local Chat

    func sendChat() {
        let text = chatDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !locked else { return }
        guard health != nil else { failure = .unavailable; return }
        let label = brief.workspacePath.isEmpty ? "Inside Mac" : workspaceShortPath
        messages.append(ChatMessage(role: .user, text: text, folderLabel: label))
        chatDraft = ""
        failure = nil
        chatBusy = true
        let system = brief.workspacePath.isEmpty
            ? "You are Genkan, a private local AI running completely offline on the user's Mac via qwen4-metal. Answer clearly, concisely, and honestly."
            : "You are Genkan, a private local AI running completely offline on the user's Mac via qwen4-metal. The user has attached folder \(workspaceShortPath). Answer clearly; if they want verified file edits inside Seatbelt, remind them they can open Structured Brief and run a Step Check."
        let history = [(role: "system", content: system)] + messages.suffix(12).map {
            (role: $0.role == .user ? "user" : "assistant", content: $0.text)
        }
        Task {
            defer { chatBusy = false }
            do {
                let reply = try await engine.chat(messages: history)
                messages.append(ChatMessage(role: .assistant, text: reply.trimmingCharacters(in: .whitespacesAndNewlines),
                                            folderLabel: "Local Qwen4"))
                await refresh()
            } catch {
                failure = error as? FailureBanner ?? .unavailable
            }
        }
    }

    func prepareFolderTask(from prompt: String? = nil) {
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
        let doc = PromptStructurer.manual(request, workspace: brief.workspacePath)
        brief = doc
        failure = nil
        stage = .ready
        guard refine else { return }
        processing = true
        Task {
            brief = await PromptStructurer.refine(doc) { [engine] in try await engine.ask($0) }
            if brief.objectiveSource != .inferred { failure = .offline }
            processing = false
        }
    }

    func export() {
        clearPrivateState()
        if !brief.exportPolicy.contains(kind), let first = PacketKind.allCases.first(where: brief.exportPolicy.contains) {
            kind = first
        }
        stage = .exporting
        mode = .threshold
        fields = PacketFields(question: brief.objective, acceptanceCriteria: brief.acceptanceCriteria.joined(separator: "\n"))
        failure = nil
    }

    static func lines(_ text: String) -> [String] {
        text.components(separatedBy: .newlines).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    func preview() {
        packet = nil
        clean = false
        copied = false
        selectedToken = nil
        clipboardNotice = nil
        failure = nil
        processing = true
        Task {
            defer { processing = false }
            do {
                let scanner = DeterministicScanner(people: Self.lines(people), entities: Self.lines(entities), hosts: Self.lines(hosts))
                let boundary: DecompileJob
                let canon = try canonicalWorkspace(brief.workspacePath)
                if let existing = job, existing.active,
                   existing.workspace == canon,
                   existing.scanner.people == scanner.people,
                   existing.scanner.entities == scanner.entities,
                   existing.scanner.hosts == scanner.hosts {
                    boundary = existing
                } else {
                    job?.end()
                    let fresh = try DecompileJob(brief: brief, scanner: scanner)
                    job = fresh
                    boundary = fresh
                }
                let review: (String) async throws -> [SemanticFinding] = { [engine] text in
                    try await SemanticFinding.review(text) { try await engine.ask($0) }
                }
                let result = try await boundary.compilePacket(kind, fields: fields, review: semantic ? review : nil)
                packet = result
                clean = ExportValidator.validateExport([result], job: boundary).clean
                if !clean { failure = .unresolved }
            } catch { failure = error as? FailureBanner ?? .unresolved }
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
        pasteboard.clearIfOwned()
        copied = false
        clipboardNotice = "Clipboard cleared"
    }

    func reviewImport() {
        guard let job = job else { failure = .expired; return }
        do {
            let proposal = try FrontierImportValidator.parseAndValidateImport(Data(incoming.utf8), job: job)
            plan = try FrontierImportValidator.compileLocalPlan(proposal, job: job)
            advisory = proposal.comments
            failure = nil
            stage = .ready
            mode = .inside
            showStructuredBrief = true
        } catch { failure = error as? FailureBanner ?? .invalid }
    }

    func run() {
        failure = nil
        do {
            if plan == nil {
                let files = try FileRevision.capture(brief.allowedPaths, root: brief.workspacePath)
                guard let id = brief.verifyIDs.first, Verification.commands[id] != nil else { throw FailureBanner.invalid }
                plan = CompiledLocalPlan(workspace: brief.workspacePath, files: files, verifyID: id)
            }
            guard let plan = plan, let script = Bundle.main.path(forResource: "q4m_agent", ofType: "py") else {
                throw FailureBanner.unavailable
            }
            try plan.checkCurrent()
            mode = .inside
            stage = .running
            events = []
            outcome = ""
            diff = ""
            Task {
                do {
                    outcome = try await engine.run(script: script, goal: brief.goal, plan: plan, budget: brief.budget,
                                                   sandbox: sandboxEnabled) { event in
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
            }
        } catch {
            failure = error as? FailureBanner ?? .scope
            stage = .error
        }
    }

    // A full replace hunk avoids eliding repeated lines. Escape controls so
    // carriage returns and missing final newlines remain visible.
    func updateDiff(_ plan: CompiledLocalPlan) {
        func lines(_ data: Data?, _ sign: String) -> String {
            guard let data = data else { return "" }
            return String(decoding: data, as: UTF8.self).components(separatedBy: "\n")
                .map { sign + $0.debugDescription }.joined(separator: "\n")
        }
        diff = plan.files.keys.sorted().map { path in
            let old = plan.files[path]!
            guard let new = try? FileRevision.read(path, root: plan.workspace) else {
                failure = .stale
                return "\(path) • Unreadable"
            }
            if old == new { return "\(path) • Unchanged • \(old.digest)" }
            return "--- \(path)  \(old.digest)\n+++ \(path)  \(new.digest)\n" +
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
        if stage == .waitingApproval { stage = .running }
        Task { await engine.stop() }
    }
}
