import SwiftUI

@MainActor
@Observable
final class Workbench {
    let engine = EngineSupervisor()
    let pasteboard = PasteboardController()
    var theme = AppAppearanceTheme.snowCountry
    var inspecting = true
    var stage = WorkbenchStage.draft
    var failure: FailureBanner?
    var health: HealthSnapshot?
    var configuration = EngineConfiguration(
        executable: Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/qwen4-metal").path, model: "")
    var starting = false
    var processing = false
    var inFlight: Bool { stage == .running || stage == .waitingApproval }
    var locked: Bool { inFlight || processing || starting }
    var request = ""
    var brief = BriefDocument(originalRequest: "", objective: "", workspacePath: "")
    var refine = false
    var events = [AgentEvent]()
    var pending: AgentEvent?
    var plan: CompiledLocalPlan?
    var diff = ""
    var outcome = ""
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
    }

    func reset() {
        clearPrivateState()
        stage = .draft
        failure = nil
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

    func select(model: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = !model
        panel.canChooseFiles = model
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard let path = try? canonicalWorkspace(url.path) else { failure = .scope; return }
        if model {
            configuration.model = path
            restart()
        } else {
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
                    let prompt = """
                    Report additional private UTF-8 spans. Return only a JSON array of objects with
                    startUTF8, endUTF8 (exclusive), category (ENTITY, PERSON, SERVICE or SECRET), reason.
                    Offsets begin at the first byte after this line.
                    \(text)
                    """
                    let reply = try await engine.ask(prompt)
                    return try JSONDecoder().decode([SemanticFinding].self, from: Data(reply.utf8))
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
        } catch { failure = error as? FailureBanner ?? .clipboard }
    }

    func reviewImport() {
        guard let job = job else { failure = .expired; return }
        do {
            let proposal = try FrontierImportValidator.parseAndValidateImport(Data(incoming.utf8), job: job)
            plan = try FrontierImportValidator.compileLocalPlan(proposal, job: job)
            advisory = proposal.comments
            failure = nil
            stage = .ready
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
            stage = .running
            events = []
            outcome = ""
            diff = ""
            Task {
                do {
                    outcome = try await engine.run(script: script, goal: brief.goal, plan: plan, budget: brief.budget) { event in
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
        stage = .running
        Task { await engine.stop() }
    }
}
