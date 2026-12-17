import AppKit
import ApplicationServices

struct WindowInfo: Codable {
    let wid: CGWindowID
    let pid: pid_t
    let owner, title: String
    let x, y, w, h: CGFloat
    var bounds: CGRect { CGRect(x: x, y: y, width: w, height: h) }

    static func visible() -> [Self] {
        let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        return (list as? [[String: Any]] ?? []).compactMap { row in
            guard row[kCGWindowLayer as String] as? Int == 0,
                  let wid = row[kCGWindowNumber as String] as? CGWindowID,
                  let pid = row[kCGWindowOwnerPID as String] as? pid_t,
                  let rect = row[kCGWindowBounds as String] as? [String: CGFloat],
                  let x = rect["X"], let y = rect["Y"], let w = rect["Width"], let h = rect["Height"],
                  w > 0, h > 0, (row[kCGWindowAlpha as String] as? Double ?? 1) > 0 else { return nil }
            return Self(wid: wid, pid: pid, owner: row[kCGWindowOwnerName as String] as? String ?? "",
                        title: row[kCGWindowName as String] as? String ?? "", x: x, y: y, w: w, h: h)
        }
    }

    func capture(_ path: String) throws {
        // WindowServer occasionally returns no image just after a resize or an
        // appearance change. Retry only the same visible window at the same size.
        for attempt in 0..<3 {
            if attempt > 0 {
                Thread.sleep(forTimeInterval: 0.5)
                guard Self.visible().contains(where: { $0.wid == wid && $0.pid == pid && $0.bounds == bounds }) else { break }
            }
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
            process.arguments = ["-x", "-o", "-l", String(wid), path]
            try process.run()
            process.waitUntilExit()
            if process.terminationStatus == 0, let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
               let image = NSBitmapImageRep(data: data), CGFloat(image.pixelsWide) >= w,
               CGFloat(image.pixelsHigh) >= h { return }
        }
        throw UIError("Window capture failed for \(wid) at \(path)")
    }
}

struct UIError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

extension AXUIElement {
    func attr(_ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(self, name as CFString, &value) == .success else { return nil }
        return value
    }

    var rect: CGRect {
        var origin = CGPoint.zero, size = CGSize.zero
        guard let p = attr("AXPosition"), let s = attr("AXSize"),
              CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID(),
              AXValueGetValue(p as! AXValue, .cgPoint, &origin),
              AXValueGetValue(s as! AXValue, .cgSize, &size) else { return .zero }
        return CGRect(origin: origin, size: size)
    }
}

struct WindowAudit {
    static let interactive: Set<String> = ["AXButton", "AXPopUpButton", "AXTextField", "AXTextArea",
        "AXCheckBox", "AXRadioButton", "AXSegmentedControl", "AXMenuButton"]
    let window: WindowInfo
    let root: AXUIElement

    init(_ window: WindowInfo) throws {
        self.window = window
        let app = AXUIElementCreateApplication(window.pid)
        let windows = app.attr("AXWindows") as? [AXUIElement] ?? []
        guard let match = windows.first(where: { element in
            let r = element.rect
            return abs(r.minX - window.x) <= 2 && abs(r.minY - window.y) <= 2 &&
                abs(r.width - window.w) <= 2 && abs(r.height - window.h) <= 2
        }) else { throw UIError("No matching visible AX window for \(window.wid). Check Accessibility permission.") }
        root = match
    }

    struct Node {
        let element: AXUIElement
        let role, subrole, title, description, identifier: String
        let frame: CGRect
        let visible, toolbar: Bool

        var detail: String { "\(role) \(identifier) \(title) \(description) \(frame)" }
        var overflow: Bool {
            let names = [identifier, description, title, subrole].joined(separator: " ").lowercased()
            return toolbar && (names.contains("_nsoverflowmenubutton") ||
                (["AXButton", "AXMenuButton"].contains(role) &&
                 ["overflow", "more toolbar", "additional toolbar", "show more items"].contains { names.contains($0) }))
        }
    }

    // Only scrolling viewports can legitimately hide controls beyond the window.
    // Never clip to the window or sidebar itself before testing their bounds.
    func walk(depth: Int = 64, visit: (Node, Int) -> Void) {
        func read(_ element: AXUIElement, _ level: Int, _ viewport: CGRect?, _ toolbar: Bool) {
            func string(_ key: String) -> String { element.attr(key) as? String ?? "" }
            let role = string("AXRole"), frame = element.rect
            let inToolbar = toolbar || role == "AXToolbar"
            let visible = !frame.isEmpty && (viewport?.intersects(frame) ?? true)
            let node = Node(element: element, role: role, subrole: string("AXSubrole"), title: string("AXTitle"),
                            description: string("AXDescription"), identifier: string("AXIdentifier"),
                            frame: frame, visible: visible, toolbar: inToolbar)
            visit(node, level)
            guard level < depth else { return }
            var clip = viewport
            if role == "AXScrollArea", !frame.isEmpty { clip = viewport?.intersection(frame) ?? frame }
            for child in element.attr("AXChildren") as? [AXUIElement] ?? [] {
                read(child, level + 1, clip, inToolbar)
            }
        }
        read(root, 0, nil, false)
    }

    func check() throws -> String {
        var violations = [String]()
        var count = 0
        let bounds = window.bounds.insetBy(dx: -2, dy: -2)
        walk { node, _ in
            if node.overflow { violations.append("Toolbar overflow \(node.detail)") }
            guard node.visible, Self.interactive.contains(node.role) else { return }
            count += 1
            if !bounds.contains(node.frame) { violations.append("Outside window \(node.detail)") }
        }
        if count == 0 { violations.append("No visible AX controls to audit") }
        let summary = "\(Int(window.w))×\(Int(window.h)) · \(count) controls · \(violations.count) violations"
        guard violations.isEmpty else {
            throw UIError(([summary, "Window \(window.bounds)"] + violations).joined(separator: "\n"))
        }
        return summary
    }
}
