import SwiftUI

struct WorkbenchView: View {
    @Bindable var model: Workbench

    var body: some View {
        NavigationSplitView {
            sidebar.navigationSplitViewColumnWidth(min: 185, ideal: 205, max: 260)
        } detail: {
            VStack(spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        Text(model.stage.rawValue).font(.title.bold()).foregroundStyle(model.theme.ink)
                        if let failure = model.failure {
                            Label(failure == .stale ? "Workspace revision changed. Rebuild the brief before running." : failure.rawValue,
                                  systemImage: "exclamationmark.triangle.fill")
                                .foregroundStyle(model.theme.warningInk)
                                .padding(12).frame(maxWidth: .infinity, alignment: .leading)
                                .background(model.theme.warningFill, in: RoundedRectangle(cornerRadius: 6))
                        }
                        if model.processing { ProgressView("Processing locally…") }
                        if model.stage != .draft {
                            GroupBox("Original request · User provided") {
                                Text(verbatim: model.brief.originalRequest).textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading).padding(6)
                            }
                        }
                        document
                    }
                    .frame(maxWidth: 850, alignment: .leading).padding(26)
                }.background(model.theme.paper)
                Divider()
                HStack {
                    Image(systemName: "lock.shield")
                    Text("Local only")
                    Spacer()
                    Text(model.health.map { "\($0.profile)  ·  \($0.loaded ? "Loaded" : "Unloaded")" } ?? "Engine stopped")
                    if let h = model.health { Text("\(h.nPast) / \(h.maxCtx) tokens").font(.code) }
                }
                .foregroundStyle(model.theme.ink).lineLimit(1).padding(.horizontal, 16).frame(height: 30)
            }
            .inspector(isPresented: $model.inspecting) {
                inspector.inspectorColumnWidth(min: 224, ideal: 260, max: 340)
            }
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    primary
                    Button { model.inspecting.toggle() } label: { Image(systemName: "sidebar.right") }.help("Toggle inspector")
                }
            }
        }
        .font(.workbench)
        .preferredColorScheme(model.theme.scheme)
        .task {
            while !Task.isCancelled {
                await model.refresh()
                try? await Task.sleep(nanoseconds: 2_000_000_000)
            }
        }
    }

    private var sidebar: some View {
        List {
            Section("Workbench") {
                Label("Local brief", systemImage: "doc.text").foregroundStyle(model.theme.ink)
                Button("New Brief", action: model.reset).disabled(model.locked || model.stage == .draft)
                Button("Prepare export", action: model.export)
                    .disabled(model.locked || model.stage != .ready || model.plan != nil || model.brief.exportPolicy.isEmpty)
                if model.stage == .importing || model.stage == .exporting || (model.stage == .ready && model.plan != nil) {
                    Button("Return to brief") {
                        model.clearPrivateState()
                        model.stage = .ready
                        model.failure = nil
                    }.disabled(model.locked)
                }
            }
            Section("Workspace") {
                Text(model.brief.workspacePath.isEmpty ? "No folder selected" : model.brief.workspacePath)
                    .font(.code).textSelection(.enabled)
                Button("Choose Folder…") { model.select(model: false) }
                    .disabled(model.locked || model.stage != .draft)
            }
            Section("Appearance") {
                Picker("Theme", selection: $model.theme) {
                    ForEach(AppAppearanceTheme.allCases, id: \.self) { Text($0.rawValue) }
                }.labelsHidden()
            }
        }
        .listStyle(.sidebar)
    }

    @ViewBuilder private var primary: some View {
        switch model.stage {
        case .draft:
            Button("Structure Locally", action: model.structure)
                .disabled(model.request.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.brief.workspacePath.isEmpty)
        case .ready:
            Button("Run Locally", action: model.run)
                .disabled(model.locked || model.health == nil || model.brief.allowedPaths.isEmpty || model.brief.objective.isEmpty)
        case .running:
            Button("Stop", role: .destructive, action: model.stop)
        case .waitingApproval:
            Button("Decline") { model.answer(false) }
            Button("Approve") { model.answer(true) }
        case .reviewing:
            Button("Accept Summary") { model.stage = .complete }
        case .exporting:
            Button("Copy Reviewed Packet", action: model.copy).disabled(!model.clean || model.processing)
        case .importing:
            Button("Review Local Plan", action: model.reviewImport).disabled(model.incoming.isEmpty)
        case .complete, .error:
            Button("New Brief", action: model.reset)
        }
    }

    @ViewBuilder private var document: some View {
        switch model.stage {
        case .draft:
            Text("What would you like to change?").font(.headline)
            TextEditor(text: $model.request).frame(minHeight: 185).padding(8).background(.background)
            Toggle("Refine once with local Qwen4", isOn: $model.refine)
            Text("Choose a workspace and structure your request. Manual mode works offline.").foregroundStyle(.secondary)
        case .ready:
            if let plan = model.plan {
                Text("Proposed local scope").font(.headline)
                Text("Only the original local brief will guide the agent. Review these targets before running.")
                Text(plan.files.keys.sorted().map { "\($0)   \(plan.files[$0]!.digest)" }.joined(separator: "\n"))
                    .font(.code).textSelection(.enabled)
                Text("Trusted verification · \(plan.verifyID)")
                GroupBox("Advisory comments · Untrusted") { Text(verbatim: model.advisory).textSelection(.enabled) }
                Text(verbatim: model.brief.goal).textSelection(.enabled)
            } else { editor.disabled(model.processing) }
        case .running, .waitingApproval, .reviewing, .complete:
            activity
        case .exporting: airlock
        case .importing:
            Text("Untrusted response · JSON only, up to 256 KiB").font(.headline)
            TextEditor(text: $model.incoming).font(.code).frame(minHeight: 260)
            Text("Review compiles file references and a verification ID locally. No commands or comments are executed.")
            Button("Clear my clipboard") { model.pasteboard.clearIfOwned() }
        case .error:
            Text("No new operation will start from this brief.")
        }
    }

    private func rows(_ label: String, _ binding: Binding<[String]>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label).fontWeight(.medium)
            TextField(label, text: Binding(get: { binding.wrappedValue.joined(separator: "\n") },
                                       set: { binding.wrappedValue = $0.components(separatedBy: "\n") }),
                      axis: .vertical).lineLimit(1...10).textFieldStyle(.roundedBorder)
        }
    }

    @ViewBuilder private var editor: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Objective · \(model.brief.objectiveSource == .inferred ? "Inferred" : "User provided")").font(.headline)
            TextField("Objective", text: $model.brief.objective, axis: .vertical).textFieldStyle(.roundedBorder)
            rows(model.brief.objectiveSource == .inferred ? "Deliverables · Inferred" : "Deliverables", $model.brief.deliverables)
            rows("Acceptance criteria", $model.brief.acceptanceCriteria)
            ForEach(model.brief.knownFacts.indices, id: \.self) { i in
                Text("User provided · " + model.brief.knownFacts[i].text).font(.code)
            }
            ForEach(model.brief.assumptions.indices, id: \.self) { i in
                HStack {
                    Text("Inferred")
                    TextField("Assumption", text: $model.brief.assumptions[i].text)
                    Button(model.brief.assumptions[i].provenance == .confirmed ? "Confirmed" : "Confirm") {
                        model.brief.assumptions[i].provenance = .confirmed
                    }
                }
            }
            rows(model.brief.objectiveSource == .inferred ? "Open questions · Inferred" : "Open questions", $model.brief.openQuestions)
        }
        Divider()
        VStack(alignment: .leading, spacing: 12) {
            Text("Boundaries").font(.headline)
            DisclosureGroup("Allowed export categories") {
                ForEach(PacketKind.allCases, id: \.self) { kind in
                    Toggle(kind.rawValue, isOn: Binding(get: { model.brief.exportPolicy.contains(kind) }, set: { enabled in
                        if enabled { model.brief.exportPolicy.insert(kind) } else { model.brief.exportPolicy.remove(kind) }
                    }))
                }
                Text("Credentials are always excluded.")
            }
            Text("Relative files only, one per line. Shell and network access are disabled.")
            rows("Allowed files", $model.brief.allowedPaths).font(.code)
            rows("Forbidden actions", $model.brief.forbiddenActions)
            Picker("Trusted verification", selection: Binding(get: { model.brief.verifyIDs.first ?? "text" },
                                                               set: { model.brief.verifyIDs = [$0] })) {
                Text("text · UTF-8 readability").tag("text")
                Text("python_syntax · Compile without execution").tag("python_syntax")
            }
            Stepper("Turns · \(model.brief.budget.maxTurns)", value: $model.brief.budget.maxTurns, in: 1...24)
            Stepper("Checks · \(model.brief.budget.maxCommands)", value: $model.brief.budget.maxCommands, in: 1...12)
            Stepper("Timeout · \(model.brief.budget.timeoutSeconds) s", value: $model.brief.budget.timeoutSeconds,
                    in: 30...600, step: 30)
        }
    }

    @ViewBuilder private var airlock: some View {
        if let packet = model.packet {
            Text("Exact outgoing packet · \(packet.bytes.count) UTF-8 bytes").font(.headline)
            Text(packet.semanticReviewed ? "Deterministic and local semantic review" : "Deterministic review only")
                .foregroundStyle(.secondary)
            SourcePane(text: packet.text)
            if model.clean { Text("No unresolved findings under this policy").foregroundStyle(model.theme.ink) }
            Text(PasteboardController.warning)
            HStack {
                Button("Revise selection") { model.clearPrivateState(); model.failure = nil }
                if model.copied {
                    Button("Clear my clipboard") { model.pasteboard.clearIfOwned() }
                    Button("Import response…") { model.stage = .importing }
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 12) {
                Text("Select only what the recipient needs. Include a reviewed relative file name for a change proposal.")
                Picker("Packet", selection: $model.kind) {
                    ForEach(PacketKind.allCases.filter(model.brief.exportPolicy.contains), id: \.self) { Text($0.rawValue) }
                }
                TextField("Question", text: $model.fields.question, axis: .vertical)
                TextField("Minimal context or selected excerpt", text: $model.fields.minimalContext, axis: .vertical)
                TextField("Public interfaces", text: $model.fields.publicInterfaces, axis: .vertical)
                TextField("Invariants", text: $model.fields.invariants, axis: .vertical)
                TextField("Acceptance criteria", text: $model.fields.acceptanceCriteria, axis: .vertical)
                Text("Private terms · One per line").font(.headline)
                TextField("People", text: $model.people, axis: .vertical)
                TextField("Companies, customers and projects", text: $model.entities, axis: .vertical)
                TextField("Internal hosts", text: $model.hosts, axis: .vertical)
                Toggle("Ask local Qwen4 to flag additional spans", isOn: $model.semantic)
                Button("Inspect filtered packet", action: model.preview)
            }.textFieldStyle(.roundedBorder).disabled(model.processing)
        }
    }

    @ViewBuilder private var activity: some View {
        if let plan = model.plan {
            Text("Verification · " + plan.verifyID).font(.code)
        }
        if let event = model.pending {
            let paths = model.plan?.files.keys.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) } ?? []
            let index = event.data.fileIndex ?? -1
            Text("Approval requested").font(.headline)
            if event.data.tool == "run_verify" {
                Text("Run \(model.plan?.verifyID ?? "") on the reviewed files. This check reads local content.")
            } else if paths.indices.contains(index) {
                Text("\(event.data.tool == "write_file" ? "Create or replace" : "Edit") \(paths[index]) on disk immediately. There is no automatic undo.")
            }
            Button("Stop run", role: .destructive, action: model.stop)
        } else if model.inFlight {
            Text(model.events.last?.descriptionText ?? "Starting local agent…").font(.headline)
        } else {
            Text("Result · \(model.outcome.isEmpty ? "Incomplete" : model.outcome)").font(.headline)
            Text(model.outcome == "verified" && model.failure == nil ? "No remaining exceptions reported." :
                "Review incomplete or failed checks before relying on these changes.")
        }
        Text("Timeline and verification").font(.headline)
        ForEach(model.events, id: \.seq) { event in
            HStack {
                Text("r\(event.revision)  \(event.elapsedMs) ms").font(.code).foregroundStyle(.secondary)
                Text(event.descriptionText)
            }
        }
        if !model.diff.isEmpty {
            Text("Disk changes · Complete lines and SHA-256 revisions").font(.headline)
            SourcePane(text: model.diff)
        }
    }

    private func setting<T>(_ key: WritableKeyPath<EngineConfiguration, T>) -> Binding<T> {
        Binding(get: { model.configuration[keyPath: key] },
                set: { value in model.updateEngine { $0[keyPath: key] = value } })
    }

    private func tokenPicker(_ label: String, _ key: WritableKeyPath<EngineConfiguration, Int?>,
                             _ values: [Int], fallback: String = "Profile default") -> some View {
        Picker(label, selection: setting(key)) {
            Text(fallback).tag(Int?.none)
            ForEach(values, id: \.self) { n in
                Text(n % 1024 == 0 ? "\(n / 1024)K" : String(n)).tag(Optional(n))
            }
            if let n = model.configuration[keyPath: key], !values.contains(n) {
                Text(String(n)).tag(Optional(n))
            }
        }
    }

    private struct DraftMode: Hashable {
        let ngram, mtp: Int
        static let off = DraftMode(ngram: 0, mtp: 0)
        static let adaptive = DraftMode(ngram: 6, mtp: 0)
        static let hybrid = DraftMode(ngram: 6, mtp: 2)
    }

    @ViewBuilder private var inferenceControls: some View {
        Picker("KV cache", selection: setting(\.kvCache)) {
            Text("4-bit NVFP4").tag(Optional("nvfp4"))
            Text("FP16").tag(Optional("f16"))
            Text("FP32").tag(Optional("f32"))
        }
        tokenPicker("Context window", \.maxContext, [32768, 65536, 131072])
        tokenPicker("Prefill batch", \.ubatch, [128, 256, 512, 1024])
        let selected = DraftMode(ngram: model.configuration.specNgram, mtp: model.configuration.specMtp)
        Picker("Speculative decode", selection: Binding(get: { selected }, set: { mode in
            model.updateEngine {
                $0.specNgram = mode.ngram
                $0.specMtp = mode.mtp
            }
        })) {
            Text("Off").tag(DraftMode.off)
            Text("Adaptive N-gram (6)").tag(DraftMode.adaptive)
            Text("Hybrid N-gram 6 + MTP 2").tag(DraftMode.hybrid)
            if ![DraftMode.off, .adaptive, .hybrid].contains(selected) {
                Text("N-gram \(selected.ngram) + MTP \(selected.mtp)").tag(selected)
            }
        }
        if model.configuration.specMtp > 0 {
            Text("MTP is disabled when the GGUF has no MTP layer.").font(.caption)
        }
        Picker("Engram SSD cache", selection: setting(\.engramCacheMB)) {
            Text("0 MiB (Zero-RAM)").tag(0)
            Text("64 MiB").tag(64)
            Text("256 MiB").tag(256)
            if ![0, 64, 256].contains(model.configuration.engramCacheMB) {
                Text("\(model.configuration.engramCacheMB) MiB").tag(model.configuration.engramCacheMB)
            }
        }
        tokenPicker("Turn checkpoint cap", \.turnSnapMaxTokens, [8192, 32768], fallback: "Default (16K)")
        VStack(alignment: .leading) {
            Text("External Engram GGUF")
            Text(model.configuration.pleGguf.map { ($0 as NSString).lastPathComponent } ?? "Model built-in")
                .lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
            HStack {
                Button("Choose…", action: model.choosePle)
                Button("Clear") { model.updateEngine { $0.pleGguf = nil } }
                    .disabled(model.configuration.pleGguf == nil)
            }
        }
    }

    private var inspector: some View {
        Form {
            Section("Local engine") {
                if !model.detectedModels.isEmpty {
                    Picker("Detected models", selection: Binding(get: { model.configuration.model },
                                                               set: { model.setModel($0) })) {
                        ForEach(model.detectedModels, id: \.self) { path in
                            Text((path as NSString).lastPathComponent).tag(path).help(path)
                        }
                    }
                }
                Button("Choose Model…") { model.select(model: true) }
                Toggle("Seatbelt sandbox (no network, workspace writes only)", isOn: $model.sandboxEnabled)
                Picker("Profile", selection: $model.configuration.profile) {
                    ForEach(HostProfileSpec.allCases, id: \.self) { Text($0.rawValue) }
                }.onChange(of: model.configuration.profile) { _, profile in
                    if profile == .m1 && (model.configuration.maxGPU ?? 0) > 19 { model.configuration.maxGPU = nil }
                    model.restart()
                }
                Picker("GPU limit", selection: $model.configuration.maxGPU) {
                    Text("Profile default").tag(Int?.none)
                    ForEach(model.configuration.profile == .m1 ? [8, 16] : [8, 16, 24, 32, 38], id: \.self) { Text("\($0) GiB").tag(Optional($0)) }
                }.onChange(of: model.configuration.maxGPU) { _, _ in model.restart() }
                inferenceControls
                if model.health != nil {
                    Button("Unload") {
                        Task {
                            do { try await model.engine.unload(); await model.refresh() }
                            catch { model.failure = error as? FailureBanner ?? .unavailable }
                        }
                    }
                } else if !model.configuration.model.isEmpty { Button("Restart", action: model.restart) }
            }.disabled(model.locked)
            if let h = model.health {
                Section("Live memory") {
                    LabeledContent("Available", value: h.hostAvailableRamBytes.gib)
                    LabeledContent("Unused", value: h.hostFreeUnusedBytes.gib)
                    LabeledContent("Reclaimable", value: h.hostReclaimableBytes.gib)
                    LabeledContent("Floor", value: h.minFreeRamBytes.gib)
                    LabeledContent("Resident", value: h.gpuResidentBytes.gib)
                    LabeledContent("GPU cap", value: h.maxGpuBytes.gib)
                }.font(.code)
                Section("Live context") {
                    LabeledContent("KV", value: h.kvCache)
                    if let mode = h.speculativeMode { LabeledContent("Speculative", value: mode) }
                    LabeledContent("Prefix", value: h.prefixSnapBytes.gib)
                    LabeledContent("Turn", value: h.turnSnapBytes.gib)
                    LabeledContent("Turn cap", value: h.turnSnapMaxHostBytes.gib)
                    if let limit = h.turnSnapMaxTokens {
                        LabeledContent("Turn token cap", value: String(limit))
                    }
                    LabeledContent("Unload", value: h.idleUnloadSec == 0 ? "Off" : "\(h.idleUnloadSec) s")
                    LabeledContent("Decode", value: String(format: "%.1f t/s", h.lastDecodeTps))
                }.font(.code)
            }
        }.formStyle(.grouped)
    }
}

extension AgentEvent {
    var descriptionText: String {
        switch type {
        case "run.started": return "Agent started"
        case "plan.ready": return "Local plan validated"
        case "task.started": return "Working on the brief"
        case "model.finished": return "Local model completed turn \(data.turn ?? 0)"
        case "tool.started": return "Starting \(data.tool ?? "operation")"
        case "tool.finished": return "Finished \(data.tool ?? "operation")"
        case "change.applied": return "Saved a file change"
        case "verification.finished":
            return "Check \(data.passed == true ? "passed" : "failed") on r\(data.testedRevision ?? revision) · exit \(data.exitCode ?? -1)"
        case "approval.required": return "Requested approval"
        case "context.compacted": return "Condensed local context"
        case "run.finished": return "Run \(data.status ?? "finished")"
        default: return "Processing locally"
        }
    }
}
