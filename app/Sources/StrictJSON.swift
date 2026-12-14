import Foundation

// JSONDecoder accepts some non-JSON syntax and collapses repeated keys.
// Walk the entire grammar first, comparing decoded keys at each nesting level.
struct StrictJSON {
    private let bytes: [UInt8]
    private var cursor = 0
    private var next: UInt8? { cursor < bytes.count ? bytes[cursor] : nil }

    // Only local model responses may use a single, complete Markdown fence.
    // Never search for a valid fragment inside malformed or multi-value output.
    static func modelReply(_ reply: String) throws -> Data {
        guard reply.utf8.count <= 256 * 1024 else { throw FailureBanner.invalid }
        var text = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("```") {
            let lines = text.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
            guard lines.count >= 3, ["```", "```json"].contains(lines[0].lowercased()),
                  lines.last == "```" else { throw FailureBanner.invalid }
            text = lines.dropFirst().dropLast().joined(separator: "\n")
        }
        let data = Data(text.utf8)
        try check(data)
        return data
    }

    static func check(_ data: Data) throws {
        guard data.count <= 256 * 1024, String(data: data, encoding: .utf8) != nil else { throw FailureBanner.invalid }
        var parser = Self(bytes: Array(data))
        try parser.value(depth: 0)
        parser.space()
        guard parser.next == nil else { throw FailureBanner.invalid }
    }

    private mutating func space() {
        while let b = next, [9, 10, 13, 32].contains(b) { cursor += 1 }
    }

    private mutating func eat(_ b: UInt8) -> Bool {
        guard next == b else { return false }
        cursor += 1
        return true
    }

    private mutating func string() throws -> String {
        let start = cursor
        guard eat(34) else { throw FailureBanner.invalid }
        while next != nil {
            if eat(34) {
                return try JSONDecoder().decode(String.self, from: Data(bytes[start..<cursor]))
            }
            if eat(92), next == nil { throw FailureBanner.invalid }
            cursor += 1
        }
        throw FailureBanner.invalid
    }

    private mutating func value(depth: Int) throws {
        guard depth < 32 else { throw FailureBanner.invalid }
        space()
        let object = eat(123)
        if object || eat(91) {
            let end: UInt8 = object ? 125 : 93
            space()
            if eat(end) { return }
            var keys = Set<String>()
            repeat {
                space()
                if object {
                    guard keys.insert(try string()).inserted else { throw FailureBanner.invalid }
                    space()
                    guard eat(58) else { throw FailureBanner.invalid }
                }
                try value(depth: depth + 1)
                space()
            } while eat(44)
            guard eat(end) else { throw FailureBanner.invalid }
        } else if next == 34 {
            _ = try string()
        } else {
            let start = cursor
            while let b = next, ![9, 10, 13, 32, 44, 93, 125].contains(b) { cursor += 1 }
            let atom = String(decoding: bytes[start..<cursor], as: UTF8.self)
            guard atom.range(of: #"^(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[Ee][+-]?\d+)?)$"#,
                             options: .regularExpression) != nil else { throw FailureBanner.invalid }
        }
    }
}

extension Dictionary where Key == String, Value == Any {
    func requireKeys(_ required: Set<String>, optional: Set<String> = []) throws {
        guard required.isSubset(of: keys), Set(keys).isSubset(of: required.union(optional)) else {
            throw FailureBanner.invalid
        }
    }
}
