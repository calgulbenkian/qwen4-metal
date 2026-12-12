import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let workbench = Workbench()
    func applicationShouldSaveApplicationState(_ sender: NSApplication) -> Bool { false }
    func applicationShouldRestoreApplicationState(_ sender: NSApplication) -> Bool { false }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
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
struct QwenWorkbenchApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
        Window("Qwen4 Metal", id: "brief") {
            WorkbenchView(model: delegate.workbench)
                .background(PrivateWindow())
                .frame(minWidth: 840, minHeight: 610)
        }
        .defaultSize(width: 1170, height: 800)
        .commands { CommandGroup(replacing: .newItem) {} }

        MenuBarExtra("Qwen4 Metal", systemImage: "square.stack.3d.up") {
            Text(delegate.workbench.stage.rawValue)
            if let health = delegate.workbench.health {
                Text("\(health.profile) · \(health.hostAvailableRamBytes.gib) available")
            }
            Button("Show Workbench") {
                openWindow(id: "brief")
                NSApp.activate(ignoringOtherApps: true)
            }
            if delegate.workbench.inFlight {
                Button("Stop") { delegate.workbench.stop() }
            }
            Divider()
            Button("Quit Qwen4 Metal") { NSApp.terminate(nil) }
        }
    }
}

extension UInt64 {
    var gib: String { String(format: "%.2f GiB", Double(self) / 1073741824) }
}
