import Foundation

enum AliasKind: String, Codable {
    case workspace = "WORKSPACE", file = "FILE", service = "SERVICE", person = "PERSON"
    case entity = "ENTITY", email = "EMAIL", secret = "REDACTED_SECRET"
}

struct Placeholder {
    let kind: AliasKind
    let originalValue: String?
    let allowedFields: Set<String>
    let sourceRevision: String?
    let jobID: String
    var reversible: Bool { originalValue != nil }
}

final class PlaceholderMap {
    let jobID: String
    private(set) var entries = [String: Placeholder]()
    private var lookup = [AliasKind: [Data: String]]()
    private var counter: UInt64

    init(jobID: String) {
        self.jobID = jobID
        counter = UInt64(jobID.prefix(12), radix: 16) ?? 0
    }

    func alias(_ kind: AliasKind, _ value: String, revision: String? = nil) -> String {
        // All secrets collapse to one opaque marker. Even equality isn't disclosed.
        let original = kind == .secret ? nil : value
        let key = Data((original ?? "").utf8)
        if let existing = lookup[kind]?[key] { return existing }
        counter += 1
        let name = "⟦\(kind.rawValue)_\(counter)⟧"
        entries[name] = Placeholder(kind: kind, originalValue: original,
                                    allowedFields: kind == .file && revision != nil ? ["target_file"] : [],
                                    sourceRevision: revision, jobID: jobID)
        lookup[kind, default: [:]][key] = name
        return name
    }

    func clear() {
        entries.removeAll()
        lookup.removeAll()
    }
}

struct Finding {
    var range: Range<Int>
    var kind: AliasKind
}

struct FilteredText {
    let text: String
    let unresolved: Bool
}

// A byte in a decoded view points to the entire range of source bytes that
// produced it. Expansions (ligatures) and contractions (%xx) are both covered.
private struct ScanView {
    var bytes: [UInt8]
    var origins: [Range<Int>]
    var ambiguous = false

    init(_ source: String) {
        bytes = Array(source.utf8)
        origins = bytes.indices.map { $0..<$0+1 }
    }

    var text: String { String(decoding: bytes, as: UTF8.self) }

    mutating func normalize() {
        guard !bytes.allSatisfy({ $0 < 128 }) else { return }
        var output = [UInt8]()
        var offsets = [Range<Int>]()
        var i = 0
        for c in text {
            let raw = String(c)
            let end = i + raw.utf8.count
            let folded = raw.precomposedStringWithCompatibilityMapping
            let span = origins[i].lowerBound..<origins[end-1].upperBound
            output += folded.utf8
            offsets += Array(repeating: span, count: folded.utf8.count)
            i = end
        }
        bytes = output
        origins = offsets
    }

    mutating func decode() -> Bool {
        var output = [UInt8]()
        var offsets = [Range<Int>]()
        var i = 0
        var changed = false
        while i < bytes.count {
            var end = i + 1
            var decoded: [UInt8]?
            if bytes[i] == 37 {
                if i + 2 < bytes.count,
                   let b = UInt8(String(decoding: bytes[i+1...i+2], as: UTF8.self), radix: 16) {
                    decoded = [b]
                    end = i + 3
                } else if end < bytes.count && bytes[end] > 32 && bytes[end] != 34 { ambiguous = true }
            } else if bytes[i] == 92 {
                let unicode = end < bytes.count && bytes[end] == 117
                let length = unicode ? 6 : 2
                if i + length <= bytes.count {
                    for n in [length, 12] where i + n <= bytes.count && (n == length || unicode) {
                        let quoted = Data([34] + bytes[i..<i+n] + [34])
                        if let s = try? JSONDecoder().decode(String.self, from: quoted) {
                            decoded = Array(s.utf8)
                            end = i + n
                            break
                        }
                    }
                }
                if decoded == nil { ambiguous = true }
            }
            if let decoded = decoded {
                changed = true
                output += decoded
                offsets += Array(repeating: origins[i].lowerBound..<origins[end-1].upperBound, count: decoded.count)
            } else {
                output.append(bytes[i])
                offsets.append(origins[i])
            }
            i = end
        }
        guard String(bytes: output, encoding: .utf8) != nil else { ambiguous = true; return false }
        bytes = output
        origins = offsets
        return changed
    }
}

struct DeterministicScanner {
    var people: [String] = []
    var entities: [String] = []
    var hosts: [String] = []
    var workspace = ""
    var files: [String: FileRevision] = [:]

    private static let rules: [(AliasKind, String)] = [
        (.secret, #"(?<!-)BEGIN [^\r\n]*?PRIVATE KEY[\s\S]*?(?:END [^\r\n]*?PRIVATE KEY|\z)"#),
        (.secret, #"-----BEGIN [^-\r\n]*PRIVATE KEY-----[\s\S]*?(?:-----END [^-\r\n]*PRIVATE KEY-----|\z)"#),
        (.secret, #"\bBearer\s+[^\s"',;]+"#),
        (.secret, #"(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AIza)[a-z0-9_+./=-]+|AKIA[A-Z0-9]{16}"#),
        (.secret, #"(?:password|passwd|secret|api[_ -]?key|token)["']?\s*[:=]\s*(?:"(?:\\.|[^"])*"|'[^']*'|[^\s,;}]+)"#),
        (.secret, #"\b[a-z][a-z0-9+.-]*://[^/\s@]+:[^\s@]+@"#),
        (.email, #"(?<![\p{L}\d._%+-])[\p{L}\d._%+-]+@[\p{L}\d.-]+\.[\p{L}]{2,}"#),
        (.service, #"(?<!\d)(?:10|127|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}(?!\d)"#),
        (.service, #"(?<![a-f\d:])(?:fe[89ab][a-f\d]|f[cd][a-f\d]{2}):[a-f\d:.%]+|::1\b"#),
        (.service, #"(?<![\p{L}\d_.-])[\p{L}\d_.-]+\.(?:local|internal|lan|corp)\b"#),
        (.file, #"(?<=["'])(?:[a-z]:[\\/]|~/|/)[^"'\r\n]+"#),
        (.file, #"(?:[a-z]:[\\/]|~/|(?<![\p{L}\d:/])/)[^\s"'<>|,;)\]}]+"#)
    ]

    private static let compiled = rules.map { ($0.0, try! NSRegularExpression(pattern: $0.1, options: .caseInsensitive)) }
    private static let token = try! NSRegularExpression(pattern: #"[A-Za-z0-9+/_=-]{24,}"#)
    private static let suspicious = try! NSRegularExpression(pattern: #"[\p{Cf}\x00-\x08\x0b\x0e-\x1f]|\p{Latin}[\p{Cyrillic}\p{Greek}]|[\p{Cyrillic}\p{Greek}]\p{Latin}"#)

    static func merge(_ spans: [Finding]) -> [Finding] {
        var result = [Finding]()
        for item in spans.sorted(by: { $0.range.lowerBound < $1.range.lowerBound }) {
            if let previous = result.last, previous.range.overlaps(item.range) {
                let end = max(item.range.upperBound, previous.range.upperBound)
                var kind = previous.range.count >= item.range.count ? previous.kind : item.kind
                if previous.kind == .secret || item.kind == .secret { kind = .secret }
                result[result.count-1] = Finding(range: previous.range.lowerBound..<end, kind: kind)
            } else { result.append(item) }
        }
        return result
    }

    func scan(_ input: String) -> (spans: [Finding], unresolved: Bool) {
        var view = ScanView(input)
        var findings = [Finding]()
        var literals = [(AliasKind, String)]()
        for (kind, list) in [(AliasKind.person, people), (.entity, entities), (.service, hosts),
                             (.workspace, [workspace]), (.file, Array(files.keys))] {
            for value in list where !value.isEmpty {
                literals.append((kind, value.precomposedStringWithCompatibilityMapping))
            }
        }
        for depth in 0...3 {
            view.normalize()
            let text = view.text
            let whole = NSRange(text.startIndex..., in: text)
            func record(_ range: Range<String.Index>, _ kind: AliasKind) {
                let a = text.utf8.distance(from: text.startIndex, to: range.lowerBound)
                let b = text.utf8.distance(from: text.startIndex, to: range.upperBound)
                guard a < b else { return }
                findings.append(Finding(range: view.origins[a].lowerBound..<view.origins[b-1].upperBound, kind: kind))
            }
            for (kind, value) in literals {
                var start = text.startIndex
                while let r = text.range(of: value, options: .caseInsensitive, range: start..<text.endIndex), !r.isEmpty {
                    record(r, kind)
                    start = r.upperBound
                }
            }
            for (kind, regex) in Self.compiled {
                for m in regex.matches(in: text, range: whole) {
                    if let r = Range(m.range, in: text) { record(r, kind) }
                    else { view.ambiguous = true }
                }
            }
            for m in Self.token.matches(in: text, range: whole) {
                guard let r = Range(m.range, in: text) else { view.ambiguous = true; continue }
                let token = text[r]
                // A complete path (especially a temporary workspace) has high
                // aggregate entropy. Inspect its components for keys instead.
                var candidate = token
                if !workspace.isEmpty && (token == workspace || token.hasPrefix(workspace + "/")) {
                    candidate = token.dropFirst(workspace.count)
                }
                let parts = candidate.hasPrefix("/") ? candidate.split(separator: "/") : [candidate]
                for part in parts where part.utf8.count >= 24 {
                    let n = Double(part.utf8.count)
                    let entropy = Dictionary(grouping: part.utf8, by: { $0 }).values.reduce(0.0) { h, group in
                        let p = Double(group.count) / n
                        return h - p * log2(p)
                    }
                    if entropy >= 4.1 || (entropy >= 3.25 && part.allSatisfy(\.isHexDigit)) {
                        record(r, .secret)
                        break
                    }
                }
            }
            if text.contains("⟦") || text.contains("⟧") || Self.suspicious.firstMatch(in: text, range: whole) != nil {
                view.ambiguous = true
            }
            if !view.decode() { break }
            if depth == 3 { view.ambiguous = true }
        }
        let merged = Self.merge(findings)
        // Native Windows separators need not be valid JSON escapes. Accept
        // them only if the entire ambiguous input disappears inside a path.
        if view.ambiguous, merged.count == 1, let span = merged.first, span.kind == .file,
           span.range == 0..<input.utf8.count, input.range(of: #"^[A-Za-z]:\\"#, options: .regularExpression) != nil {
            return (merged, false)
        }
        return (merged, view.ambiguous)
    }

    func render(_ input: String, spans: [Finding], map: PlaceholderMap) -> String {
        let bytes = Array(input.utf8)
        var output = ""
        var cursor = 0
        for span in Self.merge(spans) {
            output += String(decoding: bytes[cursor..<span.range.lowerBound], as: UTF8.self)
            var value = String(decoding: bytes[span.range], as: UTF8.self)
            if span.kind == .file, !workspace.isEmpty, value.hasPrefix(workspace + "/") {
                value = String(value.dropFirst(workspace.count + 1))
            }
            output += map.alias(span.kind, value, revision: files[value]?.digest)
            cursor = span.range.upperBound
        }
        return output + String(decoding: bytes[cursor...], as: UTF8.self)
    }

    func filter(_ input: String, map: PlaceholderMap) -> FilteredText {
        let result = scan(input)
        return FilteredText(text: render(input, spans: result.spans, map: map), unresolved: result.unresolved)
    }
}
