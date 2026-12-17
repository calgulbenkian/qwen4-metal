import SwiftUI

struct WorkbenchView: View {
    @Bindable var model: Workbench

    var body: some View {
        NavigationSplitView {
            sidebar.navigationSplitViewColumnWidth(min: 200, ideal: 214, max: 256)
        } detail: {
            VStack(spacing: 0) {
                ZStack {
                    GenkanPalette.shiro.ignoresSafeArea()
                    if model.mode == .inside {
                        workInsideView
                    } else {
                        cloudThresholdView
                    }
                }
                Rectangle().fill(GenkanPalette.kumiko).frame(height: GenkanMetrics.hairlineWidth)
                footerBar
            }
            .inspector(isPresented: $model.inspecting) {
                inspectorView.inspectorColumnWidth(min: 268, ideal: 288, max: 350)
            }
            .toolbar {
                ToolbarItem(placement: .navigation) {
                    HStack(spacing: 8) {
                        GenkanMark(state: model.markState, size: 19)
                        Text("Genkan")
                            .font(.gkDisplay(15.5))
                            .foregroundStyle(GenkanPalette.sumi)
                    }
                    .padding(.leading, 4)
                }
                ToolbarItem(placement: .principal) {
                    modeSegmentedControl
                }
                ToolbarItemGroup(placement: .primaryAction) {
                    sealedRoomPill
                    Button {
                        model.inspecting.toggle()
                    } label: {
                        Text("Inspector")
                            .font(.gkControl)
                    }
                    .buttonStyle(GenkanSecondaryButtonStyle())
                    .help("Toggle Inspector (⌘⌥I)")
                }
            }
        }
        .font(.gkBody)
        .preferredColorScheme(model.theme.colorScheme)
    }

    // MARK: - Top Bar Controls

    private var modeSegmentedControl: some View {
        HStack(spacing: 2) {
            ForEach(GenkanMode.allCases, id: \.self) { tab in
                let active = model.mode == tab
                Button {
                    model.switchMode(tab)
                } label: {
                    Text(tab.rawValue)
                        .font(.system(size: 12.5, weight: active ? .semibold : .medium))
                        .foregroundStyle(active ? GenkanPalette.sumi : GenkanPalette.nezumi)
                        .padding(.horizontal, 13)
                        .padding(.vertical, 4)
                        .background(
                            active ? GenkanPalette.shiro : Color.clear,
                            in: RoundedRectangle(cornerRadius: 5)
                        )
                }
                .buttonStyle(.plain)
                .disabled(model.inFlight && !active)
            }
        }
        .padding(2)
        .background(GenkanPalette.segTrack, in: RoundedRectangle(cornerRadius: 7))
        .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
    }

    private var sealedRoomPill: some View {
        let hasFolder = !model.brief.workspacePath.isEmpty
        let pillBg: Color = !hasFolder
            ? GenkanPalette.shiro
            : (model.sandboxEnabled ? GenkanPalette.matuTint : GenkanPalette.kitsuneTint)
        let pillFg: Color = !hasFolder
            ? GenkanPalette.nezumi
            : (model.sandboxEnabled ? GenkanPalette.matu : GenkanPalette.kitsune)

        return Button {
            model.showSealedPopover.toggle()
        } label: {
            Text(model.sealedPillText)
                .font(.system(size: 11.5, weight: hasFolder ? .semibold : .medium))
                .foregroundStyle(pillFg)
                .lineLimit(1)
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(pillBg, in: Capsule())
                .overlay(Capsule().stroke(GenkanPalette.kumiko, lineWidth: 1))
        }
        .buttonStyle(.plain)
        .popover(isPresented: $model.showSealedPopover, arrowEdge: .bottom) {
            sealedPopoverContent
        }
    }

    private var sealedPopoverContent: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(model.sealedPopoverTitle)
                .font(.gkHeading)
                .foregroundStyle(GenkanPalette.sumi)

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
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Room")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(GenkanPalette.nezumi)
                    .padding(.horizontal, 8)
                    .padding(.bottom, 2)

                sidebarRow("Work Inside", shortcut: "⌘1", active: model.mode == .inside) {
                    model.switchMode(.inside)
                }
                .disabled(model.inFlight && model.mode != .inside)

                sidebarRow("Cloud Threshold", shortcut: "⌘2", active: model.mode == .threshold) {
                    model.switchMode(.threshold)
                }
                .disabled(model.inFlight && model.mode != .threshold)

                sidebarRow("New Session", shortcut: "⌘N", active: false) {
                    model.reset()
                }
                .disabled(model.locked)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Open Folder")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(GenkanPalette.nezumi)
                    .padding(.horizontal, 8)

                VStack(alignment: .leading, spacing: 6) {
                    Text(model.brief.workspacePath.isEmpty ? "No folder selected" : model.workspaceShortPath)
                        .font(.gkCode.weight(.semibold))
                        .foregroundStyle(GenkanPalette.sumi)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)

                    Text(model.folderSubtitle)
                        .font(.system(size: 11))
                        .foregroundStyle(GenkanPalette.nezumi)

                    HStack(spacing: 6) {
                        Button(model.brief.workspacePath.isEmpty ? "Open Folder…" : "Change…") {
                            model.select(model: false)
                        }
                        .buttonStyle(GenkanSecondaryButtonStyle())
                        .disabled(model.locked)

                        if !model.brief.workspacePath.isEmpty {
                            Button(model.showStructuredBrief ? "Hide Brief" : "Brief") {
                                model.switchMode(.inside)
                                model.showStructuredBrief.toggle()
                            }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.inFlight && model.mode != .inside)
                        }
                    }
                    .padding(.top, 2)
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
            }

            Spacer()

            VStack(alignment: .leading, spacing: 2) {
                Text("Powered by qwen4-metal")
                    .font(.gkFooter)
                    .foregroundStyle(GenkanPalette.nezumi)
                Text("Appearance in Settings (⌘,).")
                    .font(.system(size: 11))
                    .foregroundStyle(GenkanPalette.nezumi)
            }
            .padding(.horizontal, 6)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 14)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(GenkanPalette.washi)
    }

    private func sidebarRow(_ title: String, shortcut: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack {
                Text(title)
                    .font(.system(size: 12.5, weight: active ? .semibold : .regular))
                    .foregroundStyle(active ? GenkanPalette.aizome : GenkanPalette.sumi)
                Spacer()
                Text(shortcut)
                    .font(.gkCode)
                    .foregroundStyle(GenkanPalette.nezumi)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 7)
            .background(
                active ? GenkanPalette.shoji : Color.clear,
                in: RoundedRectangle(cornerRadius: 6)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Mode 1: Work Inside

    private var workInsideView: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        if let failure = model.failure {
                            failureBannerView(failure)
                        }

                        if model.processing {
                            HStack(spacing: 10) {
                                ProgressView().controlSize(.small)
                                Text("Working quietly inside your Mac…")
                                    .font(.gkControl)
                                    .foregroundStyle(GenkanPalette.nezumi)
                            }
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(GenkanPalette.washi, in: RoundedRectangle(cornerRadius: 7))
                            .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
                        }

                        if model.showStructuredBrief || model.plan != nil {
                            structuredBriefDrawer
                        }

                        if model.stage == .running || model.stage == .waitingApproval || model.stage == .reviewing || model.stage == .complete {
                            folderActivityCard
                        }

                        if model.messages.isEmpty && !model.showStructuredBrief && model.stage == .draft {
                            workInsideEmptyState
                        } else {
                            ForEach(model.messages) { msg in
                                chatBubble(msg)
                            }
                            if model.chatBusy {
                                HStack(spacing: 8) {
                                    ProgressView().controlSize(.small)
                                    Text("Genkan is thinking inside your Mac…")
                                        .font(.system(size: 12.5))
                                        .foregroundStyle(GenkanPalette.nezumi)
                                }
                                .padding(.vertical, 4)
                                .id("chat-busy")
                            }
                        }
                    }
                    .frame(maxWidth: GenkanMetrics.readingMaxWidth, alignment: .leading)
                    .padding(.horizontal, 32)
                    .padding(.vertical, 24)
                    .frame(maxWidth: .infinity)
                }
                .onChange(of: model.messages.count) { _, _ in
                    if let last = model.messages.last {
                        withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }

            Rectangle().fill(GenkanPalette.kumiko).frame(height: GenkanMetrics.hairlineWidth)
            chatComposerBar
        }
    }

    private var workInsideEmptyState: some View {
        VStack(spacing: 14) {
            GenkanMark(state: model.markState, size: 40)
            Text("Quiet inside. Ready on your Mac.")
                .font(.gkDisplay(24))
                .foregroundStyle(GenkanPalette.aizome)
            Text(model.sandboxEnabled
                 ? "Ask anything completely offline over 127.0.0.1, or open a folder to run verified Seatbelt edits with plain diffs."
                 : "Ask anything completely offline over 127.0.0.1, or open a folder to run verified folder edits (Seatbelt OFF) with plain diffs.")
                .font(.gkBody)
                .foregroundStyle(GenkanPalette.nezumi)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 480)

            HStack(spacing: 10) {
                Button(model.brief.workspacePath.isEmpty ? "Open Folder…" : "Open Structured Brief") {
                    if model.brief.workspacePath.isEmpty {
                        model.select(model: false)
                    } else {
                        model.showStructuredBrief = true
                    }
                }
                .buttonStyle(GenkanSecondaryButtonStyle())
                .disabled(model.locked)

                Button("Step to Cloud Threshold →") {
                    model.switchMode(.threshold)
                }
                .buttonStyle(GenkanSecondaryButtonStyle())
            }
            .padding(.top, 4)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 56)
    }

    private func chatBubble(_ msg: ChatMessage) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(msg.role == .user ? "You" : "Genkan · Local Qwen4")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(GenkanPalette.sumi)
                Spacer()
                Text(msg.role == .user
                     ? (msg.folderLabel ?? "Inside Mac")
                     : (msg.stateSaved ? "State saved · 127.0.0.1" : "Inside only · 127.0.0.1"))
                    .font(.gkCode)
                    .foregroundStyle(GenkanPalette.nezumi)
            }
            if let reasoning = msg.reasoning, !reasoning.isEmpty {
                DisclosureGroup("Reasoning", isExpanded: Binding(
                    get: { model.expandedReasoning.contains(msg.id) },
                    set: { expanded in
                        if expanded { model.expandedReasoning.insert(msg.id) }
                        else { model.expandedReasoning.remove(msg.id) }
                    }
                )) {
                    Text(verbatim: reasoning).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(.gkControl)
                .foregroundStyle(GenkanPalette.nezumi)
            }
            Text(verbatim: msg.text)
                .font(.gkBody)
                .foregroundStyle(GenkanPalette.sumi)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(msg.role == .user ? 14 : 4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            msg.role == .user ? GenkanPalette.shoji : Color.clear,
            in: RoundedRectangle(cornerRadius: GenkanMetrics.radiusPane)
        )
        .overlay(
            RoundedRectangle(cornerRadius: GenkanMetrics.radiusPane)
                .stroke(msg.role == .user ? GenkanPalette.kumiko : Color.clear, lineWidth: 1)
        )
        .id(msg.id)
    }

    private var chatComposerBar: some View {
        HStack(spacing: 10) {
            Text("Reasoning · \(model.reasoningEffort.label)")
                .font(.caption)
                .foregroundStyle(GenkanPalette.nezumi)
            TextField(
                model.brief.workspacePath.isEmpty
                    ? "Ask anything privately inside your Mac (zero internet)…"
                    : "Ask Genkan inside your Mac, or describe a change in \(model.workspaceShortPath)…",
                text: $model.chatDraft
            )
            .textFieldStyle(.plain)
            .font(.gkBody)
            .foregroundStyle(GenkanPalette.sumi)
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))
            .onSubmit { model.sendChat() }
            .disabled(model.locked)

            if !model.brief.workspacePath.isEmpty && !model.chatDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Button("Folder Task") {
                    model.prepareFolderTask(from: model.chatDraft)
                }
                .buttonStyle(GenkanSecondaryButtonStyle())
                .disabled(model.locked)
            }

            if model.chatBusy {
                Button("Stop") { model.stop() }
                    .buttonStyle(GenkanStopButtonStyle())
            } else {
                Button("Send Inside") { model.sendChat() }
                    .buttonStyle(GenkanPrimaryButtonStyle())
                    .disabled(model.locked || model.chatDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.health == nil)
            }
        }
        .frame(maxWidth: GenkanMetrics.readingMaxWidth)
        .padding(.horizontal, 24)
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity)
        .background(GenkanPalette.washi)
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
                    HStack(spacing: 16) {
                        Picker("Trusted check", selection: Binding(
                            get: { model.brief.verifyIDs.first ?? "text" },
                            set: { model.brief.verifyIDs = [$0] }
                        )) {
                            Text("text · UTF-8 readability").tag("text")
                            Text("python_syntax · Compile only").tag("python_syntax")
                        }
                        .frame(maxWidth: 260)

                        Stepper("Turns: \(model.brief.budget.maxTurns)", value: $model.brief.budget.maxTurns, in: 1...24)
                            .font(.system(size: 12))
                        Stepper("Checks: \(model.brief.budget.maxCommands)", value: $model.brief.budget.maxCommands, in: 1...12)
                            .font(.system(size: 12))
                        Stepper("Timeout: \(model.brief.budget.timeoutSeconds) s", value: $model.brief.budget.timeoutSeconds, in: 30...600, step: 30)
                            .font(.system(size: 12))
                    }

                    DisclosureGroup(
                        model.brief.normalizedAssumptionTexts.isEmpty
                            ? "Deliverables, facts, assumptions & export policy"
                            : "Deliverables, facts & assumptions (\(model.brief.normalizedAssumptionTexts.count) active) & export policy",
                        isExpanded: $model.showBriefDetails
                    ) {
                        VStack(alignment: .leading, spacing: 8) {
                            briefLinesField("Deliverables", $model.brief.deliverables, mono: false)
                            briefFactsField("Known facts (sent to agent)", $model.brief.knownFacts)
                            briefFactsField("Assumptions (sent to agent; edit or clear before running)", $model.brief.assumptions)
                            briefLinesField("Acceptance criteria", $model.brief.acceptanceCriteria, mono: false)
                            briefLinesField("Forbidden actions", $model.brief.forbiddenActions, mono: false)
                            if !model.brief.openQuestions.isEmpty {
                                briefLinesField("Open questions (advisory only; not sent to agent)", $model.brief.openQuestions, mono: false)
                            }
                            ForEach(PacketKind.allCases, id: \.self) { kind in
                                Toggle(kind.rawValue, isOn: Binding(
                                    get: { model.brief.exportPolicy.contains(kind) },
                                    set: { enabled in
                                        if enabled { model.brief.exportPolicy.insert(kind) }
                                        else { model.brief.exportPolicy.remove(kind) }
                                    }
                                ))
                                .font(.system(size: 12))
                            }
                        }
                        .padding(.top, 6)
                    }
                    .font(.system(size: 12))

                    HStack(spacing: 8) {
                        Button("Run Inside Folder") { model.run() }
                            .buttonStyle(GenkanPrimaryButtonStyle())
                            .disabled(model.locked || model.health == nil || model.brief.normalizedAllowedPaths.isEmpty || model.brief.objective.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        Button("Take to Cloud Threshold →") { model.export() }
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
            ), axis: .vertical)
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
            ), axis: .vertical)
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
                             ? "Run local check \(model.plan?.verifyID ?? "") on your reviewed files inside Seatbelt."
                             : "Run local check \(model.plan?.verifyID ?? "") on your reviewed files (Seatbelt OFF).")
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
                    GenkanDiffView(diff: model.diff)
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
                    Button("Approve Write") { model.answer(true) }
                        .buttonStyle(GenkanPrimaryButtonStyle())
                    Button("Leave Untouched") { model.answer(false) }
                        .buttonStyle(GenkanSecondaryButtonStyle())
                    Button("Take to Cloud Threshold →") { model.switchMode(.threshold) }
                        .buttonStyle(GenkanSecondaryButtonStyle())
                        .disabled(model.inFlight)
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
        HStack(spacing: 0) {
            // LEFT PANE: Inside your Mac (Shoji Mist / Deep Hinoki)
            ScrollView {
                VStack(alignment: .leading, spacing: 13) {
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Inside your Mac")
                                .font(.gkDisplay(16))
                                .foregroundStyle(GenkanPalette.sumi)
                            Text("Real files, names, and secrets stay on this side of the step.")
                                .font(.system(size: 11.5))
                                .foregroundStyle(GenkanPalette.nezumi)
                        }
                        Spacer()
                        if model.brief.workspacePath.isEmpty {
                            Button("Open Folder…") { model.select(model: false) }
                                .buttonStyle(GenkanSecondaryButtonStyle())
                        } else {
                            Text(model.workspaceShortPath)
                                .font(.gkCode)
                                .foregroundStyle(GenkanPalette.nezumi)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }

                    if model.brief.workspacePath.isEmpty {
                        Text("Choose a local folder first so file paths bind safely to SHA-256 revisions before crossing the step.")
                            .font(.system(size: 12))
                            .foregroundStyle(GenkanPalette.kitsune)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(GenkanPalette.kitsuneTint, in: RoundedRectangle(cornerRadius: 6))
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(GenkanPalette.kumiko, lineWidth: 1))
                    }

                    Group {
                        HStack {
                            Text("Packet type")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(GenkanPalette.nezumi)
                            Spacer()
                            Picker("Packet", selection: $model.kind) {
                                ForEach(PacketKind.allCases.filter(model.brief.exportPolicy.contains), id: \.self) { kind in
                                    Text(kind.rawValue).tag(kind)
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
                            Text("Leave behind at the step (one per line)")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(GenkanPalette.sumi)
                            privateTermRow("People", $model.people)
                            privateTermRow("Companies", $model.entities)
                            privateTermRow("Hosts", $model.hosts)
                        }

                        Toggle("Also ask local Qwen4 to catch subtle private names", isOn: $model.semantic)
                            .font(.system(size: 12))
                            .foregroundStyle(GenkanPalette.sumi)
                    }
                    .disabled(model.processing)

                    HStack(spacing: 8) {
                        Button(model.processing ? "Inspecting…" : "Inspect at the Step") {
                            model.preview()
                        }
                        .buttonStyle(GenkanPrimaryButtonStyle())
                        .disabled(model.processing || model.brief.workspacePath.isEmpty || model.fields.question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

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
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(GenkanPalette.shoji)

            Rectangle().fill(GenkanPalette.kumiko).frame(width: GenkanMetrics.hairlineWidth)

            // RIGHT PANE: Clean for the outside (Pure Shiro / Kuro Timber)
            ScrollView {
                VStack(alignment: .leading, spacing: 13) {
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Clean for the outside")
                                .font(.gkDisplay(16))
                                .foregroundStyle(GenkanPalette.sumi)
                            Text("Manual copy only. Nothing crosses until you carry it out.")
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
                        SourcePane(text: packet.text, maxHeight: 220)

                        if !model.activeTokens.isEmpty {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("Tokens left at the step (click to inspect)")
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(GenkanPalette.nezumi)
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 6) {
                                        ForEach(model.activeTokens, id: \.self) { tok in
                                            let isSecret = tok.contains("SECRET")
                                            let selected = model.selectedToken == tok
                                            Button {
                                                model.selectedToken = tok
                                            } label: {
                                                Text(tok)
                                                    .font(.gkCode.weight(.semibold))
                                                    .foregroundStyle(isSecret ? GenkanPalette.shu : GenkanPalette.seiji)
                                                    .padding(.horizontal, 7)
                                                    .padding(.vertical, 3)
                                                    .background(
                                                        isSecret ? GenkanPalette.shuTint : GenkanPalette.seijiMist,
                                                        in: RoundedRectangle(cornerRadius: 4)
                                                    )
                                                    .overlay(
                                                        RoundedRectangle(cornerRadius: 4)
                                                            .stroke(selected ? (isSecret ? GenkanPalette.shu : GenkanPalette.seiji) : Color.clear, lineWidth: 1)
                                                    )
                                            }
                                            .buttonStyle(.plain)
                                        }
                                    }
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

                            if let notice = model.clipboardNotice {
                                Text(notice)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(GenkanPalette.matu)
                            }
                        }
                    } else {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("No packet inspected yet.")
                                .font(.gkControl.weight(.semibold))
                                .foregroundStyle(GenkanPalette.sumi)
                            Text("Draft your question on the left, list any private names or hosts, and click Inspect at the Step. Every private string becomes a ⟦TOKEN⟧ before anything is eligible to copy.")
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
                        Text("Bring a cloud reply back to the step")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(GenkanPalette.sumi)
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
                .padding(22)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(GenkanPalette.shiro)
        }
        .onChange(of: model.fields) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.kind) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.people) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.entities) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.hosts) { _, _ in model.invalidatePacketPreview() }
        .onChange(of: model.semantic) { _, _ in model.invalidatePacketPreview() }
    }

    private var thresholdStatusBadge: String {
        guard model.packet != nil else { return "Waiting to inspect" }
        return model.clean ? "Clean at the step" : "Paused · Review needed"
    }

    private var thresholdStatusColor: Color {
        guard model.packet != nil else { return GenkanPalette.nezumi }
        return model.clean ? GenkanPalette.matu : GenkanPalette.shu
    }

    private var tokenInspectorLegend: some View {
        Group {
            if let tok = model.selectedToken, let info = model.inspectToken(tok) {
                HStack(spacing: 6) {
                    Text(tok)
                        .font(.gkCode.weight(.semibold))
                        .foregroundStyle(tok.contains("SECRET") ? GenkanPalette.shu : GenkanPalette.seiji)
                    Text("→")
                        .foregroundStyle(GenkanPalette.nezumi)
                    Text(verbatim: info.detail)
                        .font(.gkCode)
                        .foregroundStyle(GenkanPalette.sumi)
                    Text("(\(info.kind))")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
            } else {
                Text("Click any ⟦TOKEN⟧ on the right to see what stayed inside your Mac.")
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

    // MARK: - Quiet 30px Single-Line Hardware Footer

    private var footerBar: some View {
        HStack(spacing: 12) {
            Text(model.footerIsolationText)
                .font(.gkFooter)
                .foregroundStyle(model.sandboxEnabled ? GenkanPalette.nezumi : GenkanPalette.kitsune)
            Spacer()
            Text(model.footerMemorySummary)
                .font(.gkFooter)
                .foregroundStyle(GenkanPalette.nezumi)
                .lineLimit(1)
            Spacer()
            if model.health?.loaded == true {
                Button("Rest Model") { model.restModel() }
                    .buttonStyle(.plain)
                    .font(.gkFooter.weight(.semibold))
                    .foregroundStyle(GenkanPalette.seiji)
                    .disabled(model.locked)
            } else if !model.configuration.model.isEmpty {
                Button(model.waking ? "Waking…" : "Wake Model") { model.wakeModel() }
                    .buttonStyle(.plain)
                    .font(.gkFooter.weight(.semibold))
                    .foregroundStyle(GenkanPalette.seiji)
                    .disabled(model.locked)
            }
        }
        .padding(.horizontal, 14)
        .frame(height: GenkanMetrics.footerHeight)
        .background(GenkanPalette.washi)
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

    private var inspectorView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Inside Your Mac")
                        .font(.gkDisplay(14.5))
                        .foregroundStyle(GenkanPalette.sumi)
                    Text("Strict flat RAM guardrails on Apple Silicon.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }

                Picker("Reasoning effort", selection: $model.reasoningEffort) {
                    ForEach(ReasoningEffort.allCases, id: \.self) { level in
                        Text(level.label).tag(level)
                    }
                }
                .controlSize(.small)
                .disabled(model.locked)

                // Plain-English RAM & Model Card
                VStack(alignment: .leading, spacing: 8) {
                    Text("Active model file")
                        .font(.system(size: 11))
                        .foregroundStyle(GenkanPalette.nezumi)
                    if !model.detectedModels.isEmpty {
                        Picker("Model", selection: Binding(
                            get: { model.configuration.model },
                            set: { model.setModel($0) }
                        )) {
                            ForEach(model.detectedModels, id: \.self) { path in
                                Text((path as NSString).lastPathComponent).tag(path)
                            }
                        }
                        .labelsHidden()
                        .disabled(model.locked)
                    } else {
                        Text(model.configuration.model.isEmpty ? "No GGUF model found" : (model.configuration.model as NSString).lastPathComponent)
                            .font(.gkCode.weight(.semibold))
                            .foregroundStyle(GenkanPalette.sumi)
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
                            Button("Rest Model (Free RAM)") { model.restModel() }
                                .buttonStyle(GenkanSecondaryButtonStyle())
                                .frame(maxWidth: .infinity)
                                .disabled(model.locked)
                        } else if !model.configuration.model.isEmpty {
                            Button(model.waking ? "Waking…" : "Wake Model") { model.wakeModel() }
                                .buttonStyle(GenkanSecondaryButtonStyle())
                                .frame(maxWidth: .infinity)
                                .disabled(model.locked)
                        }
                        Button("Choose…") { model.select(model: true) }
                            .buttonStyle(GenkanSecondaryButtonStyle())
                            .disabled(model.locked)
                    }
                    .padding(.top, 2)
                }
                .padding(12)
                .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))

                // Seatbelt Sealed Room Card
                VStack(alignment: .leading, spacing: 6) {
                    Toggle("Seatbelt sealed room", isOn: $model.sandboxEnabled)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(GenkanPalette.sumi)
                        .disabled(model.locked)
                    Text("Cuts off network and hides SSH, AWS, and Keychain during local checks.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                .padding(12)
                .background(GenkanPalette.shiro, in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(GenkanPalette.kumiko, lineWidth: 1))

                // Advanced Engine Details (All Slice 14A Controls + Live Telemetry)
                DisclosureGroup("Advanced engine details", isExpanded: $model.showAdvancedEngine) {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("Profile", selection: $model.configuration.profile) {
                            ForEach(HostProfileSpec.allCases, id: \.self) { Text($0.rawValue) }
                        }
                        .onChange(of: model.configuration.profile) { _, profile in
                            if profile == .m1 && (model.configuration.maxGPU ?? 0) > 19 { model.configuration.maxGPU = nil }
                            model.restart()
                        }

                        Picker("GPU limit", selection: $model.configuration.maxGPU) {
                            Text("Profile default").tag(Int?.none)
                            ForEach(model.configuration.profile == .m1 ? [8, 16] : [8, 16, 24, 32, 38], id: \.self) {
                                Text("\($0) GiB").tag(Optional($0))
                            }
                        }
                        .onChange(of: model.configuration.maxGPU) { _, _ in model.restart() }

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
                            Text("MTP disables automatically if the GGUF has no MTP layer.")
                                .font(.caption)
                                .foregroundStyle(GenkanPalette.nezumi)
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
