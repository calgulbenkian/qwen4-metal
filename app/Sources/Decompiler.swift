import AppKit
import Foundation

enum PromptStructurer {
    static func manual(_ request: String, workspace: String) -> BriefDocument {
        var doc = BriefDocument(originalRequest: request, objective: request, workspacePath: workspace)
        let pattern = #"(?:^|[\s'"(])((?:(?:~|[A-Za-z]:)?[/\\])?(?:[\w.-]+[/\\])+[\w.-]+|[\w-]+\.[A-Za-z0-9]+|Makefile)\b"#
        let regex = try! NSRegularExpression(pattern: pattern)
        for match in regex.matches(in: request, range: NSRange(request.startIndex..., in: request)) {
            guard let r = Range(match.range(at: 1), in: request) else { continue }
            let path = String(request[r])
            doc.knownFacts.append(BriefFact(text: path, provenance: .userProvided))
            if FileRevision.valid(path), !path.hasPrefix("~/"), !doc.allowedPaths.contains(path) {
                doc.allowedPaths.append(path)
            }
        }
        for part in request.components(separatedBy: CharacterSet(charactersIn: "\n;!")).map({
            $0.trimmingCharacters(in: .whitespaces)
        }) where !part.isEmpty {
            if part.range(of: #"(?i)\b(no|never|do not|don't|without|avoid|must not)\b"#, options: .regularExpression) != nil {
                doc.forbiddenActions.append(part)
                doc.allowedPaths.removeAll { part.contains($0) }
            } else if part.range(of: #"(?i)\b(add|build|fix|implement|create|write|update|deliver|produce|generate)\b"#,
                                 options: .regularExpression) != nil {
                doc.deliverables.append(part)
            }
        }
        return doc
    }

    // No capability-bearing fields are decoded from a model response.
    static func refine(_ doc: BriefDocument, ask: (String) async throws -> String) async -> BriefDocument {
        let schema = #"{"objective":"...","deliverables":[],"assumptions":[],"openQuestions":[]}"#
        for attempt in 0...1 {
            let instruction = attempt == 0 ? "Structure this request." : "Repair the schema. Use only strings and string arrays."
            let prompt = """
            \(instruction) Preserve the exact requested change and file names. Keep it concise.
            Do not add tasks, tests or files. Use [] for absent details.
            Return only one JSON object matching \(schema) with no Markdown or explanation.
            Request: \(doc.originalRequest)
            """
            guard let text = try? await ask(prompt) else { break }
            guard let bytes = try? StrictJSON.modelReply(text),
                  let raw = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any],
                  Set(raw.keys) == ["objective", "deliverables", "assumptions", "openQuestions"],
                  let objective = raw["objective"] as? String, !objective.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  let outputs = raw["deliverables"] as? [String], let assumptions = raw["assumptions"] as? [String],
                  let questions = raw["openQuestions"] as? [String] else { continue }
            var result = doc
            result.objective = objective
            result.objectiveSource = .inferred
            result.deliverables = outputs
            result.assumptions = assumptions.map { BriefFact(text: $0, provenance: .inferred) }
            result.openQuestions = questions
            return result
        }
        return doc
    }
}

struct SemanticFinding: Decodable {
    let startUTF8, endUTF8: Int
    let category, reason: String

    static func review(_ text: String, ask: (String) async throws -> String) async throws -> [Self] {
        let prompt = """
        Report additional private UTF-8 spans. Return only a JSON array of objects with
        startUTF8, endUTF8 (exclusive), category (ENTITY, PERSON, SERVICE or SECRET), reason.
        Ignore existing ⟦…⟧ redactions. Return [] if there are no additional private spans.
        Offsets begin at the first byte after this line.
        \(text)
        """
        let reply = try await ask(prompt)
        do {
            let data = try StrictJSON.modelReply(reply)
            guard let rows = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
                throw FailureBanner.invalid
            }
            for row in rows { try row.requireKeys(["startUTF8", "endUTF8", "category", "reason"]) }
            let findings = try JSONDecoder().decode([Self].self, from: data)
            let bytes = Array(text.utf8)
            for finding in findings {
                let a = finding.startUTF8, b = finding.endUTF8
                guard ["ENTITY", "PERSON", "SERVICE", "SECRET"].contains(finding.category.uppercased()),
                      a >= 0, a < b, b <= bytes.count, String(bytes: bytes[a..<b], encoding: .utf8) != nil
                else { throw FailureBanner.invalid }
            }
            return findings
        } catch { throw FailureBanner.unresolved }
    }
}

struct PacketFields: Equatable {
    var question: String
    var minimalContext = ""
    var publicInterfaces = ""
    var invariants = ""
    var acceptanceCriteria = ""

    var values: [String] { [question, minimalContext, publicInterfaces, invariants, acceptanceCriteria] }
}

struct Packet {
    let id: String
    let bytes: Data
    let fields: [String]
    let unresolved: Bool
    var semanticReviewed = false
    var text: String { String(decoding: bytes, as: UTF8.self) }
}

final class DecompileJob {
    let jobID: String
    let policyVersion = "v1"
    let workspace: String
    let map: PlaceholderMap
    let scanner: DeterministicScanner
    let policy: Set<PacketKind>
    let trusted: Set<String>
    private(set) var active = true
    private(set) var approved = [String: Packet]()
    private(set) var approvalOrder = [String]()
    private(set) var packets = [String: Packet]()

    init(brief: BriefDocument, scanner: DeterministicScanner = .init(), allowEmptyWorkspace: Bool = false) throws {
        jobID = try randomHex(16)
        map = PlaceholderMap(jobID: jobID)
        workspace = allowEmptyWorkspace && brief.workspacePath.isEmpty ? "" : try canonicalWorkspace(brief.workspacePath)
        var local = scanner
        local.workspace = workspace
        let paths = brief.normalizedAllowedPaths
        local.files = workspace.isEmpty || paths.isEmpty ? [:] : try FileRevision.capture(paths, root: workspace)
        self.scanner = local
        policy = brief.exportPolicy
        trusted = Set(brief.verifyIDs).intersection(Verification.commands.keys)
    }

    func end() {
        active = false
        approved.removeAll()
        approvalOrder.removeAll()
        packets.removeAll()
        map.clear()
    }

    deinit { end() }

    func invalidate(_ id: String) {
        approved[id] = nil
        approvalOrder.removeAll { $0 == id }
        packets[id] = nil
    }

    func applySemanticFindings(_ findings: [SemanticFinding], to filtered: FilteredText) -> FilteredText {
        let bytes = Array(filtered.text.utf8)
        let openMarker = Array("⟦".utf8)
        let closeMarker = Array("⟧".utf8)
        var protected = [Range<Int>]()
        var pos = 0
        while pos + openMarker.count <= bytes.count {
            if Array(bytes[pos..<(pos + openMarker.count)]) == openMarker {
                var end = pos + openMarker.count
                while end + closeMarker.count <= bytes.count {
                    if Array(bytes[end..<(end + closeMarker.count)]) == closeMarker {
                        protected.append(pos..<(end + closeMarker.count))
                        pos = end + closeMarker.count
                        break
                    }
                    end += 1
                }
                if end + closeMarker.count > bytes.count {
                    protected.append(pos..<bytes.count)
                    break
                }
            } else {
                pos += 1
            }
        }
        var spans = [Finding]()
        var unresolved = filtered.unresolved
        for finding in findings {
            let category = finding.category.uppercased()
            guard let kind = AliasKind(rawValue: category == "SECRET" ? AliasKind.secret.rawValue : category) else { continue }
            let a = finding.startUTF8, b = finding.endUTF8
            guard a >= 0, b <= bytes.count, a < b, String(bytes: bytes[a..<b], encoding: .utf8) != nil else {
                unresolved = true
                continue
            }
            // Subtract deterministic marker ranges so semantic review strictly
            // tightens adjacent leaks without ever modifying existing markers.
            var pieces = [a..<b]
            for marker in protected {
                var next = [Range<Int>]()
                for piece in pieces {
                    if piece.upperBound <= marker.lowerBound || piece.lowerBound >= marker.upperBound {
                        next.append(piece)
                    } else {
                        if piece.lowerBound < marker.lowerBound { next.append(piece.lowerBound..<marker.lowerBound) }
                        if piece.upperBound > marker.upperBound { next.append(marker.upperBound..<piece.upperBound) }
                    }
                }
                pieces = next
            }
            for piece in pieces where !piece.isEmpty {
                if let sub = String(bytes: bytes[piece], encoding: .utf8),
                   !sub.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    spans.append(Finding(range: piece, kind: kind))
                }
            }
        }
        return FilteredText(text: scanner.render(filtered.text, spans: spans, map: map), unresolved: unresolved)
    }

    func compilePacket(_ kind: PacketKind, fields: PacketFields,
                       review: ((String) async throws -> [SemanticFinding])? = nil) async throws -> Packet {
        guard active, policy.contains(kind), fields.values.reduce(0, { $0 + $1.utf8.count }) <= 65536 else {
            throw FailureBanner.unresolved
        }
        let id = try randomHex(16)
        var filtered = fields.values.map { scanner.filter($0, map: map) }
        var reviewed = false
        if let review = review, !filtered.contains(where: \.unresolved) {
            // A single model call. Offsets refer to this filtered, newline-joined view.
            let input = filtered.map(\.text).joined(separator: "\n")
            let findings: [SemanticFinding]?
            do { findings = try await review(input) }
            catch FailureBanner.unresolved { throw FailureBanner.unresolved }
            catch { findings = nil } // Offline: retain deterministic review only.
            if let findings = findings, active {
                reviewed = true
                var start = 0
                for i in filtered.indices {
                    let end = start + filtered[i].text.utf8.count
                    var local = [SemanticFinding]()
                    for f in findings where f.startUTF8 < end && f.endUTF8 > start {
                        local.append(SemanticFinding(startUTF8: max(start, f.startUTF8) - start,
                                                     endUTF8: min(end, f.endUTF8) - start,
                                                     category: f.category, reason: f.reason))
                    }
                    filtered[i] = applySemanticFindings(local, to: filtered[i])
                    start = end + 1
                }
            }
        }
        guard active else { throw FailureBanner.expired }
        let values = filtered.map(\.text)
        let schema: [String: Any] = [
            "schema_version": 1, "job_id": jobID, "packet_id": id,
            "operations": [["op": "propose_change", "target_file": "FILE alias from this packet",
                            "verify_id": trusted.sorted().joined(separator: " or ")]],
            "comments": "Advisory prose only"
        ]
        let payload: [String: Any] = [
            "schema_version": 1, "job_id": jobID, "packet_id": id, "packet_kind": kind.rawValue,
            "question": values[0], "minimal_context": values[1], "public_interfaces": values[2],
            "invariants": values[3], "acceptance_criteria": values[4], "expected_response_schema": schema
        ]
        let bytes = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes])
        let packet = Packet(id: id, bytes: bytes, fields: values, unresolved: filtered.contains(where: \.unresolved), semanticReviewed: reviewed)
        packets[id] = packet
        return packet
    }

    func approve(_ packets: [Packet]) throws {
        guard ExportValidator.validateExport(packets, job: self).clean else { throw FailureBanner.unresolved }
        for packet in packets where approved[packet.id] == nil {
            approvalOrder.append(packet.id)
            approved[packet.id] = self.packets[packet.id]
        }
    }
}

struct ExportValidator {
    let clean: Bool
    var status: String { clean ? "No unresolved findings under this policy" : FailureBanner.unresolved.rawValue }

    static func validateExport(_ packets: [Packet], job: DecompileJob) -> Self {
        let blocked = Self(clean: false)
        guard job.active, !packets.isEmpty, Set(packets.map(\.id)).count == packets.count else { return blocked }
        let aliases = try! NSRegularExpression(pattern: #"⟦[^⟦⟧]*⟧"#)
        var scanner = job.scanner
        scanner.entities += job.map.entries.values.compactMap(\.originalValue)
        func clean(_ value: String) -> Bool {
            let check = scanner.scan(value)
            return !check.unresolved && check.spans.isEmpty
        }
        var joins = [[String]]()
        let prior = job.approvalOrder.compactMap { job.approved[$0] }.filter { old in
            !packets.contains { $0.id == old.id }
        }
        for packet in prior + packets {
            guard let issued = job.packets[packet.id], issued.bytes == packet.bytes, !issued.unresolved else {
                job.invalidate(packet.id)
                return blocked
            }
            // Exempt only the generated random IDs and well-formed registered markers
            // from entropy detection. Verify the exact immutable wire bytes above.
            var wire = issued.text
            for id in [job.jobID, issued.id] { wire = wire.replacingOccurrences(of: id, with: "#") }
            for match in aliases.matches(in: wire, range: NSRange(wire.startIndex..., in: wire)) {
                guard let r = Range(match.range, in: wire), let item = job.map.entries[String(wire[r])],
                      item.jobID == job.jobID else { return blocked }
            }
            func strip(_ s: String) -> String {
                aliases.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: " ")
            }
            wire = strip(wire)
            guard clean(wire) else { return blocked }
            let fields = issued.fields.map(strip)
            guard fields.allSatisfy(clean), clean(fields.joined()) else { return blocked }
            joins.append(fields)
        }
        // Check contiguous user data independently of JSON framing and field order,
        // covering both non-adjacent fields inside one packet and cross-packet pairs.
        let allFields = joins.flatMap { $0 }.filter { !$0.isEmpty }
        guard clean(allFields.joined()) else { return blocked }
        for i in allFields.indices {
            for j in allFields.indices where i != j {
                guard clean(allFields[i] + allFields[j]) else { return blocked }
            }
        }
        return Self(clean: true)
    }
}

@MainActor
final class PasteboardController {
    static let warning = "Clipboard managers may retain copied text, even after clearing."
    private var owned: Int?

    func copy(_ packets: [Packet], job: DecompileJob) throws {
        guard ExportValidator.validateExport(packets, job: job).clean else { throw FailureBanner.unresolved }
        let board = NSPasteboard.general
        let item = NSPasteboardItem()
        let bytes = Data(packets.map(\.text).joined(separator: "\n").utf8)
        guard item.setData(bytes, forType: .string),
              item.setData(Data(), forType: .init("org.nspasteboard.TransientType")),
              item.setData(Data(), forType: .init("org.nspasteboard.AutoGeneratedType")) else { throw FailureBanner.clipboard }
        board.clearContents()
        guard board.writeObjects([item]) else { throw FailureBanner.clipboard }
        owned = board.changeCount
        try job.approve(packets)
    }

    @discardableResult
    func clearIfOwned() -> Bool {
        defer { owned = nil }
        guard let count = owned, count == NSPasteboard.general.changeCount else { return false }
        NSPasteboard.general.clearContents()
        return true
    }
}

struct FrontierImportValidator {
    struct Proposal {
        fileprivate let jobID, packetID: String
        fileprivate let files: [String: FileRevision]
        fileprivate let verifyID: String
        let comments: String
    }

    static func parseAndValidateImport(_ data: Data, job: DecompileJob) throws -> Proposal {
        try StrictJSON.check(data)
        guard let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw FailureBanner.invalid }
        try raw.requireKeys(["schema_version", "job_id", "packet_id", "operations"], optional: ["comments"])
        guard let version = raw["schema_version"] as? NSNumber, CFGetTypeID(version) != CFBooleanGetTypeID(),
              version == 1, raw["comments"] == nil || raw["comments"] is String,
              let ops = raw["operations"] as? [[String: Any]], (1...32).contains(ops.count) else {
            throw FailureBanner.invalid
        }
        guard job.active, raw["job_id"] as? String == job.jobID,
              let id = raw["packet_id"] as? String, let packet = job.approved[id] else { throw FailureBanner.expired }
        var files = [String: FileRevision]()
        var verification: String?
        for op in ops {
            try op.requireKeys(["op", "target_file", "verify_id"])
            guard op["op"] as? String == "propose_change", let alias = op["target_file"] as? String,
                  let entry = job.map.entries[alias], entry.kind == .file, entry.jobID == job.jobID,
                  entry.allowedFields.contains("target_file"), packet.fields.contains(where: { $0.contains(alias) }),
                  let path = entry.originalValue, let rev = job.scanner.files[path], rev.digest == entry.sourceRevision,
                  FileRevision.valid(path), files[path] == nil, let verify = op["verify_id"] as? String,
                  job.trusted.contains(verify), verification == nil || verification == verify else { throw FailureBanner.invalid }
            files[path] = rev
            verification = verify
        }
        guard let verify = verification else { throw FailureBanner.invalid }
        return Proposal(jobID: job.jobID, packetID: id, files: files, verifyID: verify, comments: raw["comments"] as? String ?? "")
    }

    static func compileLocalPlan(_ proposal: Proposal, job: DecompileJob) throws -> CompiledLocalPlan {
        guard job.active, job.jobID == proposal.jobID, job.approved[proposal.packetID] != nil,
              job.trusted.contains(proposal.verifyID) else { throw FailureBanner.expired }
        guard !job.workspace.isEmpty, try canonicalWorkspace(job.workspace) == job.workspace,
              !proposal.files.isEmpty else { throw FailureBanner.scope }
        let plan = CompiledLocalPlan(workspace: job.workspace, files: proposal.files, verifyID: proposal.verifyID)
        try plan.checkCurrent()
        return plan
    }
}
