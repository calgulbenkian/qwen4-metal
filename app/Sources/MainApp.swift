import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let workbench = Workbench()
    func applicationShouldSaveApplicationState(_ sender: NSApplication) -> Bool { false }
    func applicationShouldRestoreApplicationState(_ sender: NSApplication) -> Bool { false }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        workbench.stopPolling()
        workbench.clearPrivateState()
        Task {
            await workbench.engine.shutdown()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

struct PrivateWindow: NSViewRepresentable {
    final class Attachment: NSView {
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            window?.isRestorable = false
            window?.setFrameAutosaveName("")
        }
    }
    func makeNSView(context: Context) -> Attachment { Attachment() }
    func updateNSView(_ view: Attachment, context: Context) {}
}

@main
@MainActor
struct GenkanApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
        Window("Genkan", id: "brief") {
            WorkbenchView(model: delegate.workbench)
                .background(PrivateWindow())
                .frame(minWidth: 920, minHeight: 620)
        }
        .defaultSize(width: 1200, height: 800)
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About Genkan") {
                    openWindow(id: "about")
                    NSApp.activate(ignoringOtherApps: true)
                }
            }
            CommandGroup(replacing: .newItem) {
                Button("New Session") { delegate.workbench.reset() }
                    .keyboardShortcut("n", modifiers: .command)
                    .disabled(delegate.workbench.locked)
                Button("Open Folder…") { delegate.workbench.select(model: false) }
                    .keyboardShortcut("o", modifiers: .command)
                    .disabled(delegate.workbench.locked)
                Divider()
                Button("Work Inside") { delegate.workbench.switchMode(.inside) }
                    .keyboardShortcut("1", modifiers: .command)
                    .disabled(delegate.workbench.inFlight)
                Button("Cloud Threshold") { delegate.workbench.switchMode(.threshold) }
                    .keyboardShortcut("2", modifiers: .command)
                    .disabled(delegate.workbench.inFlight)
                Divider()
                Button(delegate.workbench.inspecting ? "Hide Inspector" : "Show Inspector") {
                    delegate.workbench.inspecting.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])
            }
        }

        Window("About Genkan", id: "about") {
            GenkanAboutView(model: delegate.workbench)
                .background(PrivateWindow())
        }
        .windowResizability(.contentSize)
        .defaultSize(width: 420, height: 320)

        Settings {
            GenkanSettingsView(model: delegate.workbench)
        }

        MenuBarExtra {
            GenkanMenuBarPopover(model: delegate.workbench) {
                openWindow(id: "brief")
                NSApp.activate(ignoringOtherApps: true)
            }
        } label: {
            HStack(spacing: 5) {
                Image(nsImage: GenkanMenuBarIcon.templateImage(state: delegate.workbench.markState))
                Text(delegate.workbench.menuBarLabel)
                    .font(.gkFooter)
            }
        }
        .menuBarExtraStyle(.window)
    }
}

private struct GenkanMenuBarPopover: View {
    @Bindable var model: Workbench
    let openMainWindow: () -> Void

    private var statusText: String {
        if model.starting { return "Starting…" }
        if model.resting { return "Resting…" }
        if model.isWakingForRequest { return "Waking…" }
        if model.inFlight { return "Working inside" }
        guard let h = model.health else { return "Engine off" }
        return h.loaded ? "Ready inside" : "Resting"
    }

    private var statusColor: Color {
        if model.inFlight { return GenkanPalette.seiji }
        if model.health?.loaded == true { return GenkanPalette.matu }
        return GenkanPalette.nezumi
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                HStack(spacing: 7) {
                    GenkanMark(state: model.markState, size: 17)
                    Text("Genkan")
                        .font(.gkDisplay(15))
                        .foregroundStyle(GenkanPalette.sumi)
                    Text("玄関")
                        .font(.custom("Hiragino Mincho ProN", size: 12))
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                Spacer()
                Text(statusText)
                    .font(.gkCode.weight(.semibold))
                    .foregroundStyle(statusColor)
            }

            Divider().overlay(GenkanPalette.kumiko)

            VStack(spacing: 6) {
                row("Model", model.configuration.model.isEmpty
                    ? "Not selected"
                    : (model.configuration.model as NSString).lastPathComponent)
                row("Memory inside", model.health?.loaded == true ? model.health!.gpuResidentBytes.gbClean : "0 GiB")
                row("Lookup table RAM", model.health.map { $0.engramCacheBytes == 0 ? "0 GiB (SSD)" : $0.engramCacheBytes.gbClean } ?? "0 GiB (SSD)",
                    valueColor: GenkanPalette.matu)
                row("Engine bind", "127.0.0.1 only")
                row("Folder Seatbelt", model.sandboxEnabled ? "Active" : "OFF",
                    valueColor: model.sandboxEnabled ? GenkanPalette.matu : GenkanPalette.kitsune)
                if let h = model.health {
                    row("Free on Mac", h.hostAvailableRamBytes.gbClean)
                }
            }

            Divider().overlay(GenkanPalette.kumiko)

            VStack(spacing: 7) {
                if model.inFlight {
                    Button { model.stop() } label: {
                        Text("Stop Active Run").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(GenkanStopButtonStyle())
                } else if model.health?.loaded == true {
                    Button { model.restModel() } label: {
                        Text("Rest Model (Free \(model.health!.gpuResidentBytes.gbClean))")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(GenkanPrimaryButtonStyle())
                    .disabled(model.locked)
                } else if !model.configuration.model.isEmpty {
                    Button { model.wakeModel() } label: {
                        Text(model.waking ? "Waking Qwen4…" : "Wake Model")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(GenkanPrimaryButtonStyle())
                    .disabled(model.locked)
                }

                Button(action: openMainWindow) {
                    Text("Open Genkan").frame(maxWidth: .infinity)
                }
                .buttonStyle(GenkanSecondaryButtonStyle())
            }

            HStack {
                Text("Powered by qwen4-metal")
                    .font(.gkFooter)
                    .foregroundStyle(GenkanPalette.nezumi)
                Spacer()
                Button("Quit Genkan") { NSApp.terminate(nil) }
                    .buttonStyle(.plain)
                    .font(.gkFooter.weight(.medium))
                    .foregroundStyle(GenkanPalette.nezumi)
            }
            .padding(.top, 2)
        }
        .padding(16)
        .frame(width: 304)
        .background(GenkanPalette.shiro)
        .preferredColorScheme(model.theme.colorScheme)
    }

    private func row(_ key: String, _ value: String, valueColor: Color = GenkanPalette.sumi) -> some View {
        HStack {
            Text(key)
                .font(.system(size: 12))
                .foregroundStyle(GenkanPalette.nezumi)
            Spacer(minLength: 10)
            Text(value)
                .font(.gkCode)
                .foregroundStyle(valueColor)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }
}

private struct GenkanSettingsView: View {
    @Bindable var model: Workbench

    var body: some View {
        Form {
            Section("Appearance") {
                Picker("Surface", selection: $model.theme) {
                    ForEach(AppAppearanceTheme.allCases, id: \.self) { option in
                        Text(option.displayName).tag(option)
                    }
                }
                .pickerStyle(.radioGroup)
                Text("Yukiguni Washi by day, Yakisugi Cedar by night: one coherent material language.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Section("Sealed Room") {
                Toggle("Seatbelt sandbox (no network, folder writes only)", isOn: $model.sandboxEnabled)
                    .disabled(model.locked)
            }
            Section("Local Model") {
                Picker("Reasoning effort", selection: $model.reasoningEffort) {
                    ForEach(ReasoningEffort.allCases, id: \.self) { level in
                        Text(level.label).tag(level)
                    }
                }
                .controlSize(.small)
                .disabled(model.locked)
                if !model.detectedModels.isEmpty {
                    Picker("Detected GGUF", selection: Binding(
                        get: { model.configuration.model },
                        set: { model.setModel($0) }
                    )) {
                        ForEach(model.detectedModels, id: \.self) { path in
                            Text((path as NSString).lastPathComponent).tag(path)
                        }
                    }
                    .disabled(model.locked)
                }
                Button("Choose Local GGUF…") { model.select(model: true) }
                    .disabled(model.locked)
            }
        }
        .formStyle(.grouped)
        .frame(width: 460, height: 310)
        .preferredColorScheme(model.theme.colorScheme)
    }
}

private struct GenkanAboutView: View {
    @Bindable var model: Workbench

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 14) {
                GenkanMark(state: .sealed, size: 42)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 10) {
                        Text("Genkan")
                            .font(.gkKigumi(28))
                            .foregroundStyle(GenkanPalette.sumi)
                        GenkanHanko(size: 24)
                    }
                    Text("玄関 · Version 1.0")
                        .font(.gkCode)
                        .foregroundStyle(GenkanPalette.nezumi)
                }
                Spacer()
            }

            Text("Leave the outside at the step.")
                .font(.gkDisplay(16))
                .foregroundStyle(GenkanPalette.aizome)

            Text("Your Mac is the room inside. Nothing crosses the threshold unless you carry it across. Built natively in SwiftUI with zero third-party packages and strict 127.0.0.1 loopback isolation.")
                .font(.gkBody)
                .foregroundStyle(GenkanPalette.nezumi)
                .fixedSize(horizontal: false, vertical: true)

            Divider().overlay(GenkanPalette.kumiko)

            VStack(alignment: .leading, spacing: 4) {
                Text("Powered by qwen4-metal")
                    .font(.gkCode.weight(.semibold))
                    .foregroundStyle(GenkanPalette.sumi)
                Text("Custom Genkan Kamachi display typeface · Yukiguni Washi & Yakisugi Cedar")
                    .font(.gkFooter)
                    .foregroundStyle(GenkanPalette.nezumi)
            }
        }
        .padding(24)
        .frame(width: 420)
        .background(GenkanPalette.washi)
        .preferredColorScheme(model.theme.colorScheme)
    }
}
