import AppKit
import ApplicationServices
import CoreGraphics

@main
struct MacUIControl {
    static let args = Array(CommandLine.arguments.dropFirst())
    static func option(_ flag: String, offset: Int = 1) -> String? {
        guard let i = args.firstIndex(of: flag), args.indices.contains(i + offset) else { return nil }
        return args[i + offset]
    }

    static func json(_ value: Any) throws {
        let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    }

    static func main() {
        do { try run() }
        catch {
            FileHandle.standardError.write(Data("FAIL \(error)\n".utf8))
            exit(1)
        }
    }

    static func run() throws {
        let command = args.first ?? ""
        if command == "permissions" {
            print("AXIsProcessTrusted: \(AXIsProcessTrusted())")
            print("CGPreflightScreenCaptureAccess: \(CGPreflightScreenCaptureAccess())")
            return
        }
        let name = option("--app")
        let windows = WindowInfo.visible().filter { name == nil || $0.owner.caseInsensitiveCompare(name!) == .orderedSame }
        if command == "windows" {
            try json(JSONSerialization.jsonObject(with: JSONEncoder().encode(windows)))
            return
        }
        guard let name else { throw UIError("Use permissions, windows, or tree/check-bounds/click/type/key/resize/shot --app <name>") }
        guard let win = windows.first, let app = NSRunningApplication(processIdentifier: win.pid) else {
            throw UIError("No visible window for \(name)")
        }
        if command == "shot", let path = option("--out") {
            try win.capture(path)
            print(path)
            return
        }
        guard AXIsProcessTrusted() else { throw UIError("Accessibility permission required") }
        let audit = try WindowAudit(win)
        if command == "check-bounds" {
            print("PASS \(try audit.check())")
            return
        }
        if command == "tree" {
            var rows = [[String: Any]]()
            audit.walk(depth: Int(option("--max-depth") ?? "") ?? 64) { node, level in
                let r = node.frame
                let value = node.element.attr("AXValue")
                let row: [String: Any] = ["depth": level, "role": node.role, "subrole": node.subrole,
                    "title": node.title, "description": node.description, "identifier": node.identifier,
                    "value": value as? String ?? (value as? NSNumber)?.stringValue ?? "",
                    "enabled": node.element.attr("AXEnabled") as? Bool ?? false, "visible": node.visible,
                    "frame": ["x": r.minX, "y": r.minY, "w": r.width, "h": r.height]]
                rows.append(row)
            }
            try json(rows)
            return
        }
        app.activate(options: [])
        for _ in 0..<20 where !app.isActive { usleep(25000) }
        guard app.isActive else { throw UIError("Could not activate \(name)") }
        switch command {
        case "resize":
            guard let w = Double(option("--width") ?? ""), let h = Double(option("--height") ?? ""),
                  w.isFinite, h.isFinite, w > 0, h > 0 else { throw UIError("Specify --width W --height H") }
            var size = CGSize(width: w, height: h)
            guard let value = AXValueCreate(.cgSize, &size),
                  AXUIElementSetAttributeValue(audit.root, kAXSizeAttribute as CFString, value) == .success else {
                throw UIError("AXSize rejected")
            }
            for _ in 0..<25 {
                usleep(40000)
                if let current = WindowInfo.visible().first(where: { $0.wid == win.wid }),
                   current.bounds.size == size, audit.root.rect.size == size {
                    print("PASS resize \(size)")
                    return
                }
            }
            throw UIError("Actual size \(audit.root.rect.size), requested \(size)")
        case "click":
            if let x = Double(option("--xy") ?? ""), let y = Double(option("--xy", offset: 2) ?? "") {
                let point = CGPoint(x: win.x + x, y: win.y + y)
                guard win.bounds.contains(point) else { throw UIError("Click outside window") }
                for type in [CGEventType.leftMouseDown, .leftMouseUp] {
                    guard let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: point,
                                              mouseButton: .left) else { throw UIError("Mouse event failed") }
                    event.setIntegerValueField(.mouseEventClickState, value: 1)
                    event.setIntegerValueField(.mouseEventWindowUnderMousePointer, value: Int64(win.wid))
                    event.setIntegerValueField(.mouseEventWindowUnderMousePointerThatCanHandleThisEvent, value: Int64(win.wid))
                    event.postToPid(win.pid)
                }
                // Direct PID delivery bypasses WindowServer's focus handling.
                audit.walk { node, _ in
                    if node.visible, node.frame.contains(point), ["AXTextArea", "AXTextField"].contains(node.role) {
                        AXUIElementSetAttributeValue(node.element, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                    }
                }
            } else {
                let id = option("--id"), label = option("--label")
                var target: AXUIElement?
                audit.walk { node, _ in
                    guard target == nil, node.visible else { return }
                    if let id, !id.isEmpty, id == node.identifier { target = node.element }
                    if let label, !label.isEmpty, [node.title, node.description].contains(label) { target = node.element }
                }
                guard let target, AXUIElementPerformAction(target, kAXPressAction as CFString) == .success else {
                    throw UIError("No pressable match for \(id ?? label ?? "--label, --id or --xy")")
                }
            }
        case "key":
            var keys = (option("--combo") ?? "").lowercased().components(separatedBy: "+")
            let codes: [String: CGKeyCode] = ["1": 18, "2": 19, "n": 45, "i": 34, "return": 36,
                                              "escape": 53, "q": 12, "z": 6, "a": 0, "tab": 48]
            guard let code = codes[keys.removeLast()] else { throw UIError("Unknown --combo") }
            var flags = CGEventFlags()
            for modifier in keys {
                switch modifier {
                case "cmd": flags.insert(.maskCommand)
                case "opt": flags.insert(.maskAlternate)
                case "shift": flags.insert(.maskShift)
                default: throw UIError("Unknown modifier \(modifier)")
                }
            }
            try keyboard(win.pid, code, flags)
        case "type":
            guard let input = option("--text") else { throw UIError("Missing --text") }
            var fields = [AXUIElement]()
            audit.walk { node, _ in
                if node.visible, ["AXTextArea", "AXTextField"].contains(node.role) { fields.append(node.element) }
            }
            if !fields.contains(where: { $0.attr("AXFocused") as? Bool == true }) {
                guard fields.count == 1,
                      AXUIElementSetAttributeValue(fields[0], kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success
                else { throw UIError("Click the target text field before typing") }
            }
            for character in input {
                try keyboard(win.pid, 0, [], Array(String(character).utf16))
            }
        default: throw UIError("Unknown command or missing arguments for \(command)")
        }
    }

    static func keyboard(_ pid: pid_t, _ code: CGKeyCode, _ flags: CGEventFlags, _ units: [UInt16] = []) throws {
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down) else {
                throw UIError("Keyboard event failed")
            }
            event.flags = flags
            if !units.isEmpty { event.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units) }
            event.postToPid(pid)
        }
        usleep(10000)
    }
}
