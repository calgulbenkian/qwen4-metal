import SwiftUI

struct WorkbenchView: View {
    @Bindable var model: Workbench

    private var attached: Bool { !model.brief.workspacePath.isEmpty }
    private var loaded: Bool { model.health?.loaded == true }

    var body: some View {
        NavigationSplitView {
            sidebar.navigationSplitViewColumnWidth(min: 212, ideal: 228, max: 256)
        } detail: {
            HStack(spacing: 0) {
                Group {
                    if model.mode == .inside { workInsideView }
                    else { cloudThresholdView }
                }
                .frame(minWidth: 420, maxWidth: .infinity, maxHeight: .infinity)
                .background(GenkanPalette.shiro)
                if model.inspecting {
                    Divider()
                    inspectorView.frame(width: 284)
                }
            }
            .navigationTitle("")
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Picker("Mode", selection: Binding(get: { model.mode }, set: model.switchMode)) {
                        ForEach(GenkanMode.allCases, id: \.self) { mode in Text(mode.rawValue).tag(mode) }
                    }
                    .labelsHidden().pickerStyle(.segmented).fixedSize()
                    .disabled(model.inFlight)
                }
                ToolbarItem(placement: .primaryAction) { sealedRoomButton }
                ToolbarItem(placement: .primaryAction) {
                    Button { model.inspecting.toggle() } label: {
                        Label("Inspector", systemImage: "sidebar.trailing")
                    }
                    .accessibilityIdentifier("Inspector")
                    .help("Toggle Inspector (⌥⌘I)")
                }
            }
        }
        .font(.gkBody)
        .preferredColorScheme(model.theme.colorScheme)
    }

    private var sealedRoomButton: some View {
        let warning = attached && !model.sandboxEnabled
        return Button {
            model.showSealedPopover.toggle()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: warning ? "exclamationmark.shield.fill" : "lock.shield.fill")
                Text(warning ? "Seatbelt OFF" : attached ? "Sealed" : "Quiet")
            }
            .fixedSize()
            .foregroundStyle(warning ? GenkanPalette.kitsune : GenkanPalette.seiji)
        }
        .help(model.sealedPillText)
        .popover(isPresented: $model.showSealedPopover, arrowEdge: .bottom) { sealedPopoverContent }
    }

    private var sealedPopoverContent: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(model.sealedPopoverTitle)
                .font(.gkHeading)
                .foregroundStyle(GenkanPalette.sumi)

            if attached {
                Text(verbatim: model.brief.workspacePath).font(.gkCode).textSelection(.enabled)
            }
            Text(model.sealedPopoverLead)
                .font(.system(size: 12))
                .foregroundStyle(GenkanPalette.nezumi)

            if !model.sealedPopoverBullets.isEmpty {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(model.sealedPopoverBullets, id: \.self) { bullet in
                        Text("• \(bullet)")
                    }
                }
                .font(.system(size: 12))
                .foregroundStyle(model.sandboxEnabled ? GenkanPalette.sumi : GenkanPalette.kitsune)
            }

            Divider().overlay(GenkanPalette.kumiko)

            HStack {
                Button(model.brief.workspacePath.isEmpty ? "Open Folder…" : "Change Folder…") {
                    model.showSealedPopover = false
                    model.select(model: false)
                }
                .buttonStyle(GenkanSecondaryButtonStyle())
                .disabled(model.locked)

                if !model.brief.workspacePath.isEmpty {
                    Button("Detach Folder") {
                        model.showSealedPopover = false
                        model.detachFolder()
                    }
                    .buttonStyle(GenkanSecondaryButtonStyle())
                    .disabled(model.locked)
                }
            }
        }
        .padding(16)
        .frame(width: 320)
        .background(GenkanPalette.shiro)
    }

    // MARK: - Quiet Sidebar

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 7) {
                GenkanMark(state: model.markState, size: 28)
                Text("Genkan").font(.gkDisplay(21)).foregroundStyle(GenkanPalette.aizome)
                Text("玄関").font(.system(size: 14)).foregroundStyle(GenkanPalette.nezumi)
            }
            .padding(.horizontal, 4)
            Button { model.reset() } label: {
                HStack {
                    Label("New Session", systemImage: "plus")
                    Spacer()
                    Text("⌘N").font(.gkCode)
                }
            }
            .buttonStyle(GenkanPrimaryButtonStyle())
            .disabled(model.locked)
            ScrollView {
                VStack(spacing: 14) {
                    sidebarCard("Attached Folder", icon: "folder") {
                        Text(attached ? model.workspaceShortPath : "No folder attached")
                            .font(.gkControl).lineLimit(2).truncationMode(.middle)
                            .help(model.brief.workspacePath)
                        Text(attached ? scopeSummary : "Chat has no file access.")
                            .font(.gkFooter)
                            .foregroundStyle(attached && !model.sandboxEnabled ? GenkanPalette.kitsune : GenkanPalette.nezumi)
                        sidebarAction(attached ? "Change Folder…" : "Open Folder…") { model.select(model: false) }
                        if attached {
                            sidebarAction(model.showStructuredBrief && model.mode == .inside ? "Hide Brief" : "Folder Brief") {
                                let hide = model.showStructuredBrief && model.mode == .inside
                                model.switchMode(.inside)
                                model.showStructuredBrief = !hide
                            }
                            sidebarAction("Detach") { model.detachFolder() }
                        }
                    }
                    sidebarCard("Local Engine", icon: "cpu") {
                        HStack(spacing: 6) {
                            Circle().fill(loaded ? GenkanPalette.matu : GenkanPalette.kitsune).frame(width: 7, height: 7)
                            Text(engineStatus).font(.gkControl)
                        }
                        if !model.configuration.model.isEmpty {
                            Text(verbatim: (model.configuration.model as NSString).lastPathComponent)
                                .font(.gkFooter).fixedSize(horizontal: false, vertical: true).help(model.configuration.model)
                            ramBarView
                            let cache = model.health?.engramCacheBytes ?? 0
                            Text("\(loaded ? model.health!.gpuResidentBytes.gbClean : "0 GiB") · \(cache == 0 ? "0 GiB" : cache.gbClean) lookup")
                                .font(.gkFooter).foregroundStyle(GenkanPalette.nezumi)
                            sidebarAction(loaded ? "Rest Model" : "Wake Model") {
                                if loaded { model.restModel() } else { model.wakeModel() }
                            }
                        } else {
                            sidebarAction("Choose Model…") { model.select(model: true) }
                        }
                    }
                }.padding(1)
            }
            SettingsLink { Label("Settings…", systemImage: "gearshape") }
                .buttonStyle(.plain).font(.gkControl)
            Text("Powered by qwen4-metal").font(.gkFooter).foregroundStyle(GenkanPalette.nezumi)
        }
        .padding(14)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .background(GenkanPalette.washi)
    }

    private var scopeSummary: String {
        let count = model.plan?.files.count ?? model.brief.normalizedAllowedPaths.count
        let scope = count == 0 ? "No files selected" : "\(count) \(count == 1 ? "file" : "files") in scope"
        let sandboxed = model.plan == nil ? model.sandboxEnabled : model.effectiveRunSandboxed
        return (sandboxed ? "Sealed" : "Seatbelt OFF") + " · " + scope
    }

    private var engineStatus: String {
        if model.starting { return "Starting…" }
        if model.configuration.model.isEmpty { return "No model selected" }
        if model.isWakingForRequest { return "Waking…" }
        if model.resting { return "Resting…" }
        if model.health == nil { return "Offline" }
        return loaded ? "Ready" : "Resting"
    }

    private func sidebarCard<Content: View>(_ title: String, icon: String,
                                            @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            Label(title, systemImage: icon).font(.gkControl.weight(.semibold)).foregroundStyle(GenkanPalette.aizome)
            content()
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(GenkanPalette.kumiko))
    }

    private func sidebarAction(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) { Text(title).frame(maxWidth: .infinity) }
            .buttonStyle(GenkanSecondaryButtonStyle()).disabled(model.locked)
    }

    // MARK: - Mode 1: Work Inside

    private var workInsideView: some View {
        VStack(spacing: 0) {
            GeometryReader { geometry in
                ScrollViewReader { proxy in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 13) {
                            if let failure = model.failure { failureBannerView(failure) }
                            if model.processing { ProgressView("Preparing brief…").controlSize(.small) }
                            if [.running, .waitingApproval, .reviewing, .complete].contains(model.stage) {
                                folderActivityCard
                            }
                            if model.showStructuredBrief && !model.inFlight { structuredBriefDrawer }
                            if model.messages.isEmpty && !model.showStructuredBrief && model.stage == .draft {
                                workInsideEmptyState.frame(minHeight: max(0, geometry.size.height - 64))
                            }
                            ForEach(model.messages) { msg in chatBubble(msg) }
                        }
                        .frame(maxWidth: GenkanMetrics.readingMaxWidth, alignment: .leading)
                        .padding(.horizontal, 20).padding(.vertical, 14)
                        .frame(maxWidth: .infinity)
                    }
                    .onChange(of: model.messages.last) { _, last in
                        if let last, last.isStreaming { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }
            if !model.inFlight || model.chatBusy { chatComposerBar }
        }
    }

    private var workInsideEmptyState: some View {
        VStack(spacing: 14) {
            GenkanMark(state: model.markState, size: 48)
            Text(model.configuration.model.isEmpty ? "Choose a local model" : "Ready inside your Mac")
                .font(.system(size: 26, weight: .semibold)).foregroundStyle(GenkanPalette.aizome)
            Text("Qwen4 runs entirely offline on Apple Silicon.\nYour conversation stays on this Mac.")
                .font(.system(size: 14)).lineSpacing(3).multilineTextAlignment(.center)
                .foregroundStyle(GenkanPalette.nezumi)
            VStack(spacing: 6) {
                starter("Summarize my notes", "text.alignleft") {
                    model.chatDraft = "Summarize these notes and list the next steps:\n"
                }
                starter(attached ? "Prepare a folder brief" : "Open a folder…", "folder") {
                    if attached { model.prepareFolderTask() } else { model.select(model: false) }
                }
                starter("Scrub a prompt for cloud", "lock.shield") { model.switchMode(.threshold) }
            }
            .frame(maxWidth: 280).padding(.top, 12).disabled(model.locked)
        }
        .frame(maxWidth: .infinity)
    }

    private func starter(_ title: String, _ icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon).frame(width: 18).foregroundStyle(GenkanPalette.seiji)
                Text(title).font(.gkBody)
                Spacer()
                Image(systemName: "arrow.up.right").font(.caption).foregroundStyle(GenkanPalette.nezumi)
            }
            .padding(.horizontal, 14).padding(.vertical, 10)
            .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: 10))
        }
        .buttonStyle(.plain)
    }

    private func chatBubble(_ msg: ChatMessage) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                if msg.role == .assistant { GenkanMark(state: model.markState, size: 17) }
                Text(msg.role == .user ? "You" : "Genkan").font(.gkControl.weight(.semibold))
                if msg.isStreaming {
                    ProgressView().controlSize(.mini)
                    Text(msg.text.isEmpty && model.reasoningEffort != .off ? "Thinking…" : "Generating…")
                        .font(.gkFooter)
                }
                Spacer()
                Text(msg.role == .user ? msg.folderLabel ?? "" : msg.stateSaved ? "Local Qwen4 · State saved" : "Local Qwen4")
                    .font(.gkFooter).lineLimit(1).truncationMode(.middle).foregroundStyle(GenkanPalette.nezumi)
                if msg.role == .assistant { CopyTextButton(text: msg.text, compact: true) }
            }
            if let reasoning = msg.reasoning, !reasoning.isEmpty {
                DisclosureGroup(isExpanded: Binding(
                    get: { model.expandedReasoning.contains(msg.id) },
                    set: { expanded in
                        if expanded { model.expandedReasoning.insert(msg.id) }
                        else { model.expandedReasoning.remove(msg.id) }
                    }
                )) {
                    Text(verbatim: reasoning).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 6)
                } label: {
                    let count = reasoning.split(whereSeparator: \.isWhitespace).count
                    HStack {
                        Text(msg.isStreaming && msg.text.isEmpty ? "Thinking…" : "Thinking").font(.gkControl)
                        Text("\(count) \(count == 1 ? "word" : "words")").font(.gkFooter)
                    }
                }
                .foregroundStyle(GenkanPalette.nezumi)
                .padding(12)
                .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(GenkanPalette.kumiko))
                .overlay(alignment: .leading) { Capsule().fill(GenkanPalette.seiji).frame(width: 3).padding(.vertical, 5) }
            }
            if msg.role == .assistant {
                MarkdownView(text: msg.text)
            } else {
                Text(verbatim: msg.text).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, msg.role == .user ? 14 : 3)
        .padding(.vertical, msg.role == .user ? 10 : 1)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(msg.role == .user ? GenkanPalette.shoji : Color.clear, in: RoundedRectangle(cornerRadius: 12))
        .id(msg.id)
    }

    private var chatComposerBar: some View {
        VStack(alignment: .leading, spacing: 12) {
            ZStack(alignment: .topLeading) {
                if model.chatDraft.isEmpty {
                    Text("Message Genkan…").font(.system(size: 15)).foregroundStyle(GenkanPalette.nezumi)
                        .padding(.leading, 5).padding(.top, 3).allowsHitTesting(false)
                }
                MultilinePromptEditor(text: $model.chatDraft) {
                    if model.health != nil { model.sendChat() }
                }
            }
            HStack(spacing: 10) {
                Menu {
                    Picker("Reasoning", selection: $model.reasoningEffort) {
                        ForEach(ReasoningEffort.allCases, id: \.self) { Text($0.label).tag($0) }
                    }.pickerStyle(.inline)
                } label: {
                    Text("Reasoning: \(model.reasoningEffort.label)")
                }
                .menuStyle(.borderlessButton).fixedSize().disabled(model.locked)
                Button {
                    if !attached { model.select(model: false) }
                    else if model.stage == .draft && !model.showStructuredBrief { model.prepareFolderTask() }
                    else { model.showStructuredBrief.toggle() }
                } label: {
                    Label(attached ? "Folder Brief" : "Attach Folder", systemImage: attached ? "doc.text" : "paperclip")
                        .padding(.horizontal, 9).padding(.vertical, 5)
                        .background(model.showStructuredBrief ? GenkanPalette.seijiMist : GenkanPalette.washi, in: Capsule())
                }
                .buttonStyle(.plain).disabled(model.locked)
                Spacer(minLength: 0)
                if !loaded {
                    ViewThatFits(in: .horizontal) {
                        Text(model.health == nil || model.isWakingForRequest ? engineStatus : "Wakes on send")
                            .font(.gkFooter).foregroundStyle(GenkanPalette.nezumi).fixedSize()
                        Color.clear.frame(width: 0, height: 0)
                    }
                }
                if model.chatBusy {
                    Button("Stop") { model.stop() }.buttonStyle(GenkanStopButtonStyle())
                } else {
                    Button("Send") { model.sendChat() }
                        .buttonStyle(GenkanPrimaryButtonStyle())
                        .disabled(model.locked || model.chatDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.health == nil)
                }
            }
            .font(.gkControl)
        }
        .padding(14)
        .frame(maxWidth: GenkanMetrics.readingMaxWidth)
        .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(GenkanPalette.kumiko))
        .shadow(color: .black.opacity(0.07), radius: 8, y: 2)
        .padding(.horizontal, 16).padding(.bottom, 18).padding(.top, 6)
        .frame(maxWidth: .infinity)
    }

    // MARK: - Collapsible Structured Brief Drawer (Power-User Guardrails)

    private var structuredBriefDrawer: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Structured Folder Brief")
                        .font(.gkHeading)
                        .foregroundStyle(GenkanPalette.sumi)
                    Text(model.sandboxEnabled
                         ? "Optional multi-step guardrails for verified edits inside Seatbelt."
                         : "Optional multi-step guardrails for verified folder edits (Seatbelt OFF).")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                Spacer()
                Button("Hide") { model.showStructuredBrief = false }
                    .buttonStyle(GenkanSecondaryButtonStyle())
            }

            if let plan = model.plan {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Verified scope brought inside (\(plan.verifyID))")
                        .font(.gkControl.weight(.semibold))
                        .foregroundStyle(GenkanPalette.matu)
                    Text(plan.files.keys.sorted().map { "\($0)  ·  \(plan.files[$0]!.digest.prefix(12))" }.joined(separator: "\n"))
                        .font(.gkCode)
                        .foregroundStyle(GenkanPalette.sumi)
                        .textSelection(.enabled)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(GenkanPalette.kumiko, lineWidth: 1))

                    if !model.advisory.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Outside notes (advisory only · never run)")
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(GenkanPalette.kitsune)
                            Text(verbatim: model.advisory)
                                .font(.system(size: 12.5))
                                .foregroundStyle(GenkanPalette.kitsune)
                                .textSelection(.enabled)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(GenkanPalette.kitsuneTint, in: RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(GenkanPalette.kumiko, lineWidth: 1))
                    }

                    HStack(spacing: 8) {
                        Button("Run Inside Folder") { model.run() }
                            .buttonStyle(GenkanPrimaryButtonStyle())
                            .disabled(model.locked || model.health == nil)
                        Button("Clear Plan") {
                            model.clearPrivateState()
                            model.stage = .ready
                        }
                        .buttonStyle(GenkanSecondaryButtonStyle())
                        .disabled(model.locked)
                    }
                }
            } else if model.stage == .draft {
                VStack(alignment: .leading, spacing: 8) {
                    TextField("Describe the exact change inside your folder…", text: $model.request, axis: .vertical)
                        .lineLimit(2...5)
                        .textFieldStyle(.roundedBorder)
                    HStack {
                        Toggle("Refine once with local Qwen4", isOn: $model.refine)
                            .font(.system(size: 12))
                        Spacer()
                        if model.brief.workspacePath.isEmpty {
                            Button("Open Folder…") { model.select(model: false) }
                                .buttonStyle(GenkanSecondaryButtonStyle())
                        }
                        Button("Prepare Brief") { model.structure() }
                            .buttonStyle(GenkanPrimaryButtonStyle())
                            .disabled(model.request.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.brief.workspacePath.isEmpty)
                    }
                }
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    TextField("Objective", text: $model.brief.objective, axis: .vertical)
                        .textFieldStyle(.roundedBorder)
                    briefLinesField("Allowed relative files (one per line)", $model.brief.allowedPaths, mono: true)
                    Picker("Trusted check", selection: Binding(
                        get: { model.brief.verifyIDs.first ?? "text" },
                        set: { model.brief.verifyIDs = [$0] }
                    )) {
                        Text("text · UTF-8 readability").tag("text")
                        Text("python_syntax · Python syntax check").tag("python_syntax")
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    HStack(spacing: 12) {
                        Stepper("Turns: \(model.brief.budget.maxTurns)", value: $model.brief.budget.maxTurns, in: 1...24)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Stepper("Checks: \(model.brief.budget.maxCommands)", value: $model.brief.budget.maxCommands, in: 1...12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Stepper("Timeout (s): \(model.brief.budget.timeoutSeconds)", value: $model.brief.budget.timeoutSeconds, in: 30...600, step: 30)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .font(.system(size: 12))

                    DisclosureGroup(
                        model.brief.normalizedAssumptionTexts.isEmpty
                            ? "Deliverables, facts, assumptions & export policy"
                            : "Deliverables, facts & assumptions (\(model.brief.normalizedAssumptionTexts.count) active) & export policy",
                        isExpanded: $model.showBriefDetails
                    ) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Export policy").font(.gkControl)
                            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), alignment: .leading), count: 2), spacing: 8) {
                                ForEach(PacketKind.allCases, id: \.self) { kind in
                                    Toggle(kind.displayName, isOn: Binding(
                                        get: { model.brief.exportPolicy.contains(kind) },
                                        set: { enabled in
                                            if enabled { model.brief.exportPolicy.insert(kind) }
                                            else { model.brief.exportPolicy.remove(kind) }
                                        }
                                    ))
                                    .font(.system(size: 12))
                                }
                            }.toggleStyle(.checkbox).padding(.bottom, 6)
                            briefLinesField("Deliverables", $model.brief.deliverables, mono: false)
                            briefFactsField("Known facts (sent to agent)", $model.brief.knownFacts)
                            briefFactsField("Assumptions (sent to agent; edit or clear before running)", $model.brief.assumptions)
                            briefLinesField("Acceptance criteria", $model.brief.acceptanceCriteria, mono: false)
                            briefLinesField("Forbidden actions", $model.brief.forbiddenActions, mono: false)
                            if !model.brief.openQuestions.isEmpty {
                                briefLinesField("Open questions (advisory only; not sent to agent)", $model.brief.openQuestions, mono: false)
                            }
                        }
                        .padding(.top, 6)
                    }
                    .font(.system(size: 12))

                    HStack(spacing: 8) {
                        Button("Run Inside Folder") { model.run() }
                            .buttonStyle(GenkanPrimaryButtonStyle())
                            .disabled(model.locked || model.health == nil || model.brief.normalizedAllowedPaths.isEmpty || model.brief.objective.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        Button("Cloud Threshold") { model.export() }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.locked || model.brief.exportPolicy.isEmpty)
                        Button("Edit Prompt") { model.stage = .draft }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.locked)
                    }
                }
                .disabled(model.processing || model.inFlight)
                .onChange(of: model.brief.normalizedAllowedPaths) { _, _ in
                    if model.job != nil { model.clearPrivateState() }
                }
                .onChange(of: model.brief.verifyIDs) { _, _ in
                    if model.job != nil { model.clearPrivateState() }
                }
                .onChange(of: model.brief.exportPolicy) { _, _ in
                    if model.job != nil { model.clearPrivateState() }
                }
            }
        }
        .padding(14)
        .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusPane))
        .overlay(RoundedRectangle(cornerRadius: GenkanMetrics.radiusPane).stroke(GenkanPalette.kumiko, lineWidth: 1))
    }

    private func briefLinesField(_ label: String, _ binding: Binding<[String]>, mono: Bool) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(GenkanPalette.nezumi)
            TextField(label, text: Binding(
                get: { binding.wrappedValue.joined(separator: "\n") },
                set: { binding.wrappedValue = $0.isEmpty ? [] : $0.components(separatedBy: "\n") }
            ), prompt: Text("Enter details"), axis: .vertical)
            .lineLimit(1...5)
            .font(mono ? .gkCode : .gkBody)
            .textFieldStyle(.roundedBorder)
        }
    }

    private func briefFactsField(_ label: String, _ binding: Binding<[BriefFact]>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(GenkanPalette.nezumi)
            TextField(label, text: Binding(
                get: { binding.wrappedValue.map(\.text).joined(separator: "\n") },
                set: { raw in
                    let existing = Dictionary(binding.wrappedValue.map { ($0.text.trimmingCharacters(in: .whitespaces), $0.provenance) },
                                              uniquingKeysWith: { first, _ in first })
                    binding.wrappedValue = raw.isEmpty ? [] : raw.components(separatedBy: "\n").map { line in
                        let trimmed = line.trimmingCharacters(in: .whitespaces)
                        return BriefFact(text: line, provenance: existing[trimmed] ?? .confirmed)
                    }
                }
            ), prompt: Text("Enter details"), axis: .vertical)
            .lineLimit(1...5)
            .font(.gkBody)
            .textFieldStyle(.roundedBorder)
        }
    }

    // MARK: - Step Check Approval & Diff Card

    private var folderActivityCard: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(model.stepCheckHeadline)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(GenkanPalette.sumi)
                Spacer()
                Text(model.stepCheckBadge)
                    .font(.gkCode.weight(.semibold))
                    .foregroundStyle(stepCheckBadgeColor)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(GenkanPalette.washi)

            Rectangle().fill(GenkanPalette.kumiko).frame(height: 1)

            VStack(alignment: .leading, spacing: 10) {
                if let event = model.pending {
                    let paths = model.plan?.files.keys.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) } ?? []
                    let index = event.data.fileIndex ?? -1
                    let targetFolder = Workbench.shortPath(model.plan?.workspace ?? model.brief.workspacePath)
                    if event.data.tool == "run_verify" {
                        Text(model.effectiveRunSandboxed
                             ? "Run \(model.checkName) on your reviewed files inside Seatbelt."
                             : "Run \(model.checkName) on your reviewed files (Seatbelt OFF).")
                            .font(.gkBody)
                            .foregroundStyle(GenkanPalette.sumi)
                    } else if paths.indices.contains(index) {
                        Text("\(event.data.tool == "write_file" ? "Create or replace" : "Edit") \(paths[index]) on disk inside \(targetFolder).")
                            .font(.gkBody)
                            .foregroundStyle(GenkanPalette.sumi)
                    }
                } else if model.inFlight {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text(model.events.last?.descriptionText
                             ?? (model.effectiveRunSandboxed ? "Working inside your sealed folder…" : "Working in folder (Seatbelt OFF)…"))
                            .font(.gkBody)
                            .foregroundStyle(GenkanPalette.sumi)
                    }
                } else {
                    Text(model.stepCheckSummaryText)
                        .font(.gkBody)
                        .foregroundStyle(GenkanPalette.sumi)
                }

                if !model.diff.isEmpty {
                    GenkanDiffView(diff: model.diff, wrap: $model.wrapDiff)
                }

                if !model.events.isEmpty {
                    DisclosureGroup("Step timeline (\(model.events.count) events)") {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(model.events, id: \.seq) { ev in
                                HStack(spacing: 10) {
                                    Text("r\(ev.revision) · \(ev.elapsedMs) ms")
                                        .font(.gkCode)
                                        .foregroundStyle(GenkanPalette.nezumi)
                                    Text(ev.descriptionText)
                                        .font(.system(size: 12))
                                        .foregroundStyle(GenkanPalette.sumi)
                                }
                            }
                        }
                        .padding(.top, 4)
                    }
                    .font(.system(size: 12))
                    .foregroundStyle(GenkanPalette.nezumi)
                }
            }
            .padding(12)
            .background(GenkanPalette.shiro)

            Rectangle().fill(GenkanPalette.kumiko).frame(height: 1)

            HStack(spacing: 8) {
                if model.stage == .waitingApproval {
                    Button(model.pending?.data.tool == "run_verify" ? "Run Check" : "Approve Write") { model.answer(true) }
                        .buttonStyle(GenkanPrimaryButtonStyle())
                    Button(model.pending?.data.tool == "run_verify" ? "Decline Check" : "Leave Untouched") { model.answer(false) }
                        .buttonStyle(GenkanSecondaryButtonStyle())
                    Spacer()
                    Button("Stop") { model.stop() }
                        .buttonStyle(GenkanStopButtonStyle())
                } else if model.stage == .running {
                    Spacer()
                    Button("Stop") { model.stop() }
                        .buttonStyle(GenkanStopButtonStyle())
                } else {
                    Button("Done") { model.stage = .complete }
                        .buttonStyle(GenkanPrimaryButtonStyle())
                        .disabled(model.stage == .complete)
                    Button("New Session") { model.reset() }
                        .buttonStyle(GenkanSecondaryButtonStyle())
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .background(GenkanPalette.washi)

            if model.stage == .waitingApproval {
                Rectangle().fill(GenkanPalette.kumiko).frame(height: 1)
                Text(model.stepCheckApprovalNotice)
                    .font(.system(size: 11.5))
                    .foregroundStyle(GenkanPalette.nezumi)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(GenkanPalette.shiro)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: GenkanMetrics.radiusPane))
        .overlay(RoundedRectangle(cornerRadius: GenkanMetrics.radiusPane).stroke(GenkanPalette.kumiko, lineWidth: 1))
    }

    private var stepCheckBadgeColor: Color {
        if model.stage == .waitingApproval { return GenkanPalette.kitsune }
        if model.stage == .running { return model.effectiveRunSandboxed ? GenkanPalette.seiji : GenkanPalette.kitsune }
        if model.outcome == "verified" { return model.effectiveRunSandboxed ? GenkanPalette.matu : GenkanPalette.kitsune }
        return GenkanPalette.nezumi
    }

    // MARK: - Mode 2: Cloud Threshold (Two-Pane Physical Air Gap)

    private var cloudThresholdView: some View {
        GeometryReader { geometry in
            if geometry.size.width >= 680 {
                HStack(spacing: 0) {
                    ScrollView { privateDraft }.background(GenkanPalette.shoji)
                    Divider()
                    ScrollView { cleanPreview }
                }
            } else {
                ScrollView {
                    VStack(spacing: 0) {
                        privateDraft.background(GenkanPalette.shoji)
                        cleanPreview
                    }
                }
            }
        }
        .onChange(of: model.fields) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.kind) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.people) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.entities) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.hosts) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.semantic) { _, _ in model.invalidatePacketPreview() }
    }

    private var privateDraft: some View {
        VStack(alignment: .leading, spacing: 15) {
            Text("Inside your Mac").font(.gkTitle)
            Label(attached ? "Folder: \(model.workspaceShortPath)" : "Text-only scrub",
                  systemImage: attached ? "folder" : "text.alignleft")
                .font(.gkControl).foregroundStyle(GenkanPalette.seiji)
                .padding(.horizontal, 9).padding(.vertical, 5)
                .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 6))
            Group {
                HStack {
                    Text("Packet type")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(GenkanPalette.nezumi)
                    Spacer()
                    Picker("Packet", selection: $model.kind) {
                        ForEach(PacketKind.allCases.filter(model.brief.exportPolicy.contains), id: \.self) { kind in
                            Text(kind.displayName).tag(kind)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 220)
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text("Prompt draft")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(GenkanPalette.sumi)
                    TextEditor(text: $model.fields.question)
                        .font(.gkBody)
                        .scrollContentBackground(.hidden)
                        .padding(8)
                        .frame(minHeight: 118, maxHeight: 170)
                        .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
                        .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
                }

                DisclosureGroup("Optional context, interfaces & invariants", isExpanded: $model.showOptionalThresholdFields) {
                    VStack(alignment: .leading, spacing: 8) {
                        thresholdField("Minimal context or excerpt", $model.fields.minimalContext)
                        thresholdField("Public interfaces", $model.fields.publicInterfaces)
                        thresholdField("Invariants", $model.fields.invariants)
                        thresholdField("Acceptance criteria", $model.fields.acceptanceCriteria)
                    }
                    .padding(.top, 6)
                }
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(GenkanPalette.nezumi)

                VStack(alignment: .leading, spacing: 7) {
                    Text("Private Terms to Redact")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(GenkanPalette.sumi)
                    privateTermRow("People", $model.people)
                    privateTermRow("Companies", $model.entities)
                    privateTermRow("Hosts", $model.hosts)
                }

                Toggle("Use local Qwen4 to catch subtle private names", isOn: $model.semantic)
                    .toggleStyle(.checkbox)
                    .padding(8).frame(maxWidth: .infinity, alignment: .leading)
                    .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 6))
                    .font(.system(size: 12))
                    .foregroundStyle(GenkanPalette.sumi)
            }
            .disabled(model.processing)

            HStack(spacing: 8) {
                Button(model.processing ? "Inspecting…" : "Scrub & Preview") {
                    model.preview()
                }
                .buttonStyle(GenkanPrimaryButtonStyle())
                .disabled(model.processing || model.fields.question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                if model.packet != nil {
                    Button("Revise") {
                        model.clearPrivateState()
                        model.failure = nil
                    }
                    .buttonStyle(GenkanSecondaryButtonStyle())
                    .disabled(model.processing)
                }
            }

            tokenInspectorLegend
        }
        .padding(22)
    }

    private var cleanPreview: some View {
        VStack(alignment: .leading, spacing: 13) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Clean prompt")
                        .font(.gkTitle)
                        .foregroundStyle(GenkanPalette.sumi)
                    Text("Review before copying. Nothing is sent automatically.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                Spacer()
                Text(thresholdStatusBadge)
                    .font(.gkCode.weight(.semibold))
                    .foregroundStyle(thresholdStatusColor)
            }

            if let failure = model.failure, model.mode == .threshold {
                failureBannerView(failure)
            }

            if let packet = model.packet {
                Text(verbatim: packet.fields.filter { !$0.isEmpty }.joined(separator: "\n\n"))
                    .font(.gkBody).lineSpacing(4).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(14)
                    .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: 8))
                DisclosureGroup("Review exact JSON for clipboard") { SourcePane(text: packet.text, maxHeight: 220) }
                    .font(.gkControl)
                if !model.activeTokens.isEmpty {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 182), alignment: .leading)], spacing: 6) {
                        ForEach(model.activeTokens, id: \.self) { tok in
                            let secret = tok.contains("SECRET")
                            Button { model.selectedToken = tok } label: {
                                Text(tok).font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(secret ? GenkanPalette.shu : GenkanPalette.seiji)
                                    .padding(5)
                                    .background(secret ? GenkanPalette.shuTint : GenkanPalette.seijiMist,
                                                in: RoundedRectangle(cornerRadius: 5))
                                    .overlay(RoundedRectangle(cornerRadius: 5)
                                        .stroke(model.selectedToken == tok ? GenkanPalette.seiji : .clear))
                            }.buttonStyle(.plain)
                        }
                    }
                }

                // Plain-English Receipt
                Text(model.clean
                     ? "✓ " + model.thresholdReceipt.summary(semanticReviewed: packet.semanticReviewed)
                     : "Paused at the threshold: unresolved or ambiguous spans found. Revise before copying out.")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(model.clean ? GenkanPalette.matu : GenkanPalette.shu)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        model.clean ? GenkanPalette.matuTint : GenkanPalette.shuTint,
                        in: RoundedRectangle(cornerRadius: 6)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(model.clean ? Color.clear : GenkanPalette.shu, lineWidth: 1)
                    )

                HStack(spacing: 8) {
                    Button("Copy Clean Prompt") { model.copy() }
                        .buttonStyle(GenkanPrimaryButtonStyle())
                        .disabled(!model.clean || model.processing)

                    if model.copied {
                        Button("Clear Clipboard") { model.clearClipboard() }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                    }

                }
                if let notice = model.clipboardNotice {
                    Text(notice).font(.gkFooter).foregroundStyle(GenkanPalette.matu)
                }
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    Text("No packet inspected yet.")
                        .font(.gkControl.weight(.semibold))
                        .foregroundStyle(GenkanPalette.sumi)
                    Text("Draft your question, list any private names or hosts, then choose Scrub & Preview. Check the replacements before you copy.")
                        .font(.system(size: 12.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                .padding(16)
                .frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
                .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
            }

            Text(PasteboardController.warning)
                .font(.system(size: 11))
                .foregroundStyle(GenkanPalette.nezumi)

            Rectangle().fill(GenkanPalette.kumiko).frame(height: 1)
                .padding(.vertical, 4)

            VStack(alignment: .leading, spacing: 8) {
                Text("Import Cloud JSON Plan")
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(GenkanPalette.sumi)
                if !attached {
                    Text("Attach a folder and select files in the brief before importing file edits.")
                        .font(.gkBody).foregroundStyle(GenkanPalette.nezumi)
                } else {
                    Text("Paste strict JSON from Claude, GPT, or Gemini (up to 256 KiB). Genkan verifies SHA-256 file targets and holds prose as advisory notes only.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)

                    TextEditor(text: $model.incoming)
                        .font(.gkCode)
                        .scrollContentBackground(.hidden)
                        .padding(8)
                        .frame(minHeight: 96, maxHeight: 160)
                        .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: 7))
                        .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))

                    HStack(spacing: 10) {
                        Button("Check & Bring Inside") { model.reviewImport() }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.incoming.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.job == nil)
                        if !model.copied && model.packet != nil {
                            Text("Copy the clean prompt above first to arm round-trip import.")
                                .font(.system(size: 11))
                                .foregroundStyle(GenkanPalette.nezumi)
                        }
                    }
                }
            }
        }
        .padding(22)
    }

    private var thresholdStatusBadge: String {
        guard model.packet != nil else { return "Draft" }
        return model.clean ? "Ready" : "Paused · Review needed"
    }

    private var thresholdStatusColor: Color {
        guard model.packet != nil else { return GenkanPalette.nezumi }
        return model.clean ? GenkanPalette.matu : GenkanPalette.shu
    }

    private var tokenInspectorLegend: some View {
        Group {
            if let tok = model.selectedToken, let info = model.inspectToken(tok) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(tok)
                        .font(.gkCode.weight(.semibold))
                        .foregroundStyle(tok.contains("SECRET") ? GenkanPalette.shu : GenkanPalette.seiji)
                    Text(verbatim: info.detail)
                        .font(.gkCode)
                        .foregroundStyle(GenkanPalette.sumi)
                    Text("(\(info.kind))")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
            } else {
                Text("Click any ⟦TOKEN⟧ to see what stayed inside your Mac.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(GenkanPalette.nezumi)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
    }

    private func thresholdField(_ label: String, _ binding: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.system(size: 11.5))
                .foregroundStyle(GenkanPalette.nezumi)
            TextField(label, text: binding, axis: .vertical)
                .lineLimit(1...4)
                .textFieldStyle(.roundedBorder)
        }
    }

    private func privateTermRow(_ label: String, _ binding: Binding<String>) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Text(label)
                .font(.system(size: 12))
                .foregroundStyle(GenkanPalette.nezumi)
                .frame(width: 74, alignment: .leading)
                .padding(.top, 4)
            TextField("One per line", text: binding, axis: .vertical)
                .lineLimit(1...3)
                .font(.gkCode)
                .textFieldStyle(.roundedBorder)
        }
    }

    // MARK: - Failure Banner

    private func failureBannerView(_ failure: FailureBanner) -> some View {
        let isSevere = failure == .unresolved || failure == .unauthorized || failure == .memory
        let fg = isSevere ? GenkanPalette.shu : GenkanPalette.kitsune
        let bg = isSevere ? GenkanPalette.shuTint : GenkanPalette.kitsuneTint
        let message: String
        switch failure {
        case .stale:
            message = "Folder changed on disk. Refresh before stepping forward."
        case .unresolved:
            message = "Paused at the threshold: unresolved or ambiguous spans found. Revise before copying out."
        default:
            message = failure.rawValue
        }
        return HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
            Text(message)
                .font(.system(size: 12.5, weight: .medium))
            Spacer()
        }
        .foregroundStyle(fg)
        .padding(11)
        .background(bg, in: RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(isSevere ? GenkanPalette.shu : GenkanPalette.kumiko, lineWidth: 1))
    }

    // MARK: - Collapsed Right Inspector (Plain RAM Card + Advanced Engine Details)

    private func setting<T>(_ key: WritableKeyPath<EngineConfiguration, T>) -> Binding<T> {
        Binding(get: { model.configuration[keyPath: key] },
                set: { value in model.updateEngine { $0[keyPath: key] = value } })
    }

    private func tokenPicker(_ label: String, _ key: WritableKeyPath<EngineConfiguration, Int?>,
                             _ values: [Int]) -> some View {
        Picker(label, selection: setting(key)) {
            Text("Profile default").tag(Int?.none)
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

    private func engineField<Content: View>(_ label: String, @ViewBuilder control: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label).font(.gkFooter).foregroundStyle(GenkanPalette.nezumi)
            control().labelsHidden().frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var inspectorView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("Inside Your Mac").font(.gkHeading).foregroundStyle(GenkanPalette.sumi)
                Picker("Reasoning effort", selection: $model.reasoningEffort) {
                    ForEach(ReasoningEffort.allCases, id: \.self) { level in
                        Text(level.label).tag(level)
                    }
                }
                .controlSize(.small)
                .disabled(model.locked)

                // Plain-English RAM & Model Card
                VStack(alignment: .leading, spacing: 6) {
                    Text(model.configuration.model.isEmpty ? "No GGUF model found" : (model.configuration.model as NSString).lastPathComponent)
                        .font(.gkCode.weight(.semibold)).foregroundStyle(GenkanPalette.sumi)
                        .fixedSize(horizontal: false, vertical: true)
                    if model.detectedModels.count > 1 {
                        Menu("Switch model") {
                            ForEach(model.detectedModels, id: \.self) { path in
                                Button((path as NSString).lastPathComponent) { model.setModel(path) }
                            }
                        }
                        .disabled(model.locked)
                    }

                    ramBarView

                    inspectorKV("Memory inside", model.health?.loaded == true ? model.health!.gpuResidentBytes.gbClean : "0 GiB")
                    inspectorKV("Lookup table RAM", model.health.map { $0.engramCacheBytes == 0 ? "0 GiB" : $0.engramCacheBytes.gbClean } ?? "0 GiB",
                                valueColor: GenkanPalette.matu)
                    if let h = model.health {
                        inspectorKV("Free for other apps", h.hostAvailableRamBytes.gbClean)
                    }

                    HStack(spacing: 6) {
                        if model.health?.loaded == true {
                            Button { model.restModel() } label: {
                                Text("Rest Model").frame(maxWidth: .infinity)
                            }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.locked)
                        } else if !model.configuration.model.isEmpty {
                            Button { model.wakeModel() } label: {
                                Text(model.waking ? "Waking…" : "Wake Model").frame(maxWidth: .infinity)
                            }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.locked)
                        }
                        Button("Choose…") { model.select(model: true) }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.locked)
                    }
                    .padding(.top, 2)
                }
                .padding(10)
                .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))

                // Seatbelt Sealed Room Card
                VStack(alignment: .leading, spacing: 6) {
                    Toggle("Seatbelt sealed room", isOn: $model.sandboxEnabled)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(GenkanPalette.sumi)
                        .disabled(model.locked)
                    Text(model.sandboxEnabled
                         ? "Blocks network and credential access during local checks."
                         : "Seatbelt OFF. Local checks can access the network and credentials.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))

                // Advanced Engine Details (All Slice 14A Controls + Live Telemetry)
                DisclosureGroup("Advanced engine details", isExpanded: $model.showAdvancedEngine) {
                    VStack(alignment: .leading, spacing: 8) {
                        engineField("KV cache") {
                            Picker("KV cache", selection: setting(\.kvCache)) {
                                Text("4-bit NVFP4").tag(Optional("nvfp4"))
                                Text("FP16").tag(Optional("f16"))
                                Text("FP32").tag(Optional("f32"))
                            }
                        }

                        let selected = DraftMode(ngram: model.configuration.specNgram, mtp: model.configuration.specMtp)
                        engineField("Speculative decode") {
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
                        }

                        if model.configuration.specMtp > 0 {
                            Text("MTP disables automatically if the GGUF has no MTP layer.")
                                .font(.caption)
                                .foregroundStyle(GenkanPalette.nezumi)
                        }

                        engineField("Engram SSD cache") {
                            Picker("Engram SSD cache", selection: setting(\.engramCacheMB)) {
                                Text("0 MiB (Zero-RAM)").tag(0)
                                Text("64 MiB").tag(64)
                                Text("256 MiB").tag(256)
                                if ![0, 64, 256].contains(model.configuration.engramCacheMB) {
                                    Text("\(model.configuration.engramCacheMB) MiB").tag(model.configuration.engramCacheMB)
                                }
                            }
                        }

                        engineField("Turn checkpoint cap") {
                            tokenPicker("Turn checkpoint cap", \.turnSnapMaxTokens, [8192, 32768])
                        }

                        DisclosureGroup("Limits, profile & telemetry") {
                            VStack(alignment: .leading, spacing: 10) {
                                engineField("Profile") {
                                    Picker("Profile", selection: $model.configuration.profile) {
                                        ForEach(HostProfileSpec.allCases, id: \.self) { Text($0.rawValue) }
                                    }
                                }
                                .onChange(of: model.configuration.profile) { _, profile in
                                    if profile == .m1 && (model.configuration.maxGPU ?? 0) > 19 { model.configuration.maxGPU = nil }
                                    model.restart()
                                }

                                engineField("GPU limit") {
                                    Picker("GPU limit", selection: $model.configuration.maxGPU) {
                                        Text("Profile default").tag(Int?.none)
                                        ForEach(model.configuration.profile == .m1 ? [8, 16] : [8, 16, 24, 32, 38], id: \.self) {
                                            Text("\($0) GiB").tag(Optional($0))
                                        }
                                    }
                                }
                                .onChange(of: model.configuration.maxGPU) { _, _ in model.restart() }

                                engineField("Context window") {
                                    tokenPicker("Context window", \.maxContext, [32768, 65536, 131072])
                                }
                                engineField("Prefill batch") {
                                    tokenPicker("Prefill batch", \.ubatch, [128, 256, 512, 1024])
                                }

                                VStack(alignment: .leading, spacing: 4) {
                                    Text("External Engram GGUF")
                                        .font(.system(size: 11.5, weight: .medium))
                                    Text(model.configuration.pleGguf.map { ($0 as NSString).lastPathComponent } ?? "Model built-in")
                                        .font(.gkCode)
                                        .foregroundStyle(GenkanPalette.nezumi)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    HStack(spacing: 6) {
                                        Button("Choose…", action: model.choosePle)
                                            .buttonStyle(GenkanSecondaryButtonStyle())
                                        Button("Clear") { model.updateEngine { $0.pleGguf = nil } }
                                            .buttonStyle(GenkanSecondaryButtonStyle())
                                            .disabled(model.configuration.pleGguf == nil)
                                    }
                                }

                                if let h = model.health {
                                    Divider().overlay(GenkanPalette.kumiko)
                                    inspectorKV("Bind address", h.bind)
                                    inspectorKV("Context used", "\(h.nPast) / \(h.maxCtx)")
                                    inspectorKV("KV format", h.kvCache)
                                    if let mode = h.speculativeMode { inspectorKV("Speculative", mode) }
                                    inspectorKV("Turn snap", h.turnSnapBytes.gib)
                                    inspectorKV("Prefix snap", h.prefixSnapBytes.gib)
                                    inspectorKV("GPU cap", h.maxGpuBytes.gib)
                                    inspectorKV("Floor RAM", h.minFreeRamBytes.gib)
                                    inspectorKV("Decode", String(format: "%.1f tok/s", h.lastDecodeTps))
                                    inspectorKV("Idle unload", h.idleUnloadSec == 0 ? "Off" : "\(h.idleUnloadSec) s")
                                }
                            }
                            .padding(.top, 8)
                        }
                    }
                    .disabled(model.locked)
                    .padding(.top, 8)
                }
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(GenkanPalette.sumi)
            }
            .padding(16)
        }
        .background(GenkanPalette.washi)
    }

    private var ramBarView: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let modelBytes = Double(model.health?.loaded == true ? (model.health?.gpuResidentBytes ?? 0) : 0)
            let freeBytes = Double(model.health?.hostAvailableRamBytes ?? 1)
            let floorBytes = Double(model.health?.minFreeRamBytes ?? 0)
            let total = max(modelBytes + freeBytes + floorBytes, 1)
            HStack(spacing: 0) {
                Rectangle().fill(GenkanPalette.aizome).frame(width: w * (modelBytes / total))
                Rectangle().fill(GenkanPalette.seijiMist).frame(width: w * (freeBytes / total))
                Rectangle().fill(GenkanPalette.kitsune).frame(width: max(0, w * (floorBytes / total)))
            }
        }
        .frame(height: 8)
        .background(GenkanPalette.kumiko)
        .clipShape(Capsule())
    }

    private func inspectorKV(_ key: String, _ value: String, valueColor: Color = GenkanPalette.sumi) -> some View {
        HStack {
            Text(key)
                .font(.system(size: 11.5))
                .foregroundStyle(GenkanPalette.nezumi)
            Spacer(minLength: 8)
            Text(value)
                .font(.gkCode.weight(.medium))
                .foregroundStyle(valueColor)
                .lineLimit(1)
        }
    }
}

extension AgentEvent {
    var descriptionText: String {
        switch type {
        case "run.started":
            return data.sandbox == true ? "Agent started inside sealed folder" : "Agent started in folder (Seatbelt OFF)"
        case "plan.ready": return "Local plan validated"
        case "task.started": return "Working on the brief"
        case "model.finished": return "Local Qwen4 completed turn \(data.turn ?? 0)"
        case "tool.started": return "Starting \(data.tool ?? "operation")"
        case "tool.finished": return "Finished \(data.tool ?? "operation")"
        case "change.applied": return "Saved file change"
        case "verification.finished":
            return "Check \(data.passed == true ? "passed" : "failed") on r\(data.testedRevision ?? revision) · exit \(data.exitCode ?? -1)"
        case "approval.required": return "Waiting for Step Check approval"
        case "context.compacted": return "State compacted cleanly"
        case "run.finished": return "Run \(data.status ?? "finished")"
        default: return "Working inside your Mac"
        }
    }
}
