import Foundation
import Security

enum FactProvenance: String, Codable { case userProvided, locallyObserved, inferred, confirmed }

struct BriefFact: Codable {
    var text: String
    var provenance: FactProvenance
}

struct Budget: Codable, Equatable {
    var maxTurns = 8
    var maxCommands = 4
    var timeoutSeconds = 180
}

enum PacketKind: String, CaseIterable, Codable {
    case architectureDecision, algorithmAnalysis, interfaceDesign, implementationProposal, testDesign, independentReview

    var displayName: String {
        switch self {
        case .architectureDecision: return "Architecture Decision"
        case .algorithmAnalysis: return "Algorithm Analysis"
        case .interfaceDesign: return "Interface Design"
        case .implementationProposal: return "Implementation Proposal"
        case .testDesign: return "Test Design"
        case .independentReview: return "Independent Review"
        }
    }
}

struct BriefDocument {
    let originalRequest: String
    var objective: String
    var objectiveSource: FactProvenance = .userProvided
    var deliverables: [String] = []
    var workspacePath: String
    var allowedPaths: [String] = []
    var forbiddenActions = ["Shell", "Network", "Outside selected files"]
    var knownFacts: [BriefFact] = []
    var assumptions: [BriefFact] = []
    var openQuestions: [String] = []
    var acceptanceCriteria: [String] = []
    var verifyIDs = ["text"]
    var budget = Budget()
    var exportPolicy = Set(PacketKind.allCases)

    var normalizedAllowedPaths: [String] {
        allowedPaths.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var normalizedDeliverables: [String] {
        deliverables.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var normalizedForbiddenActions: [String] {
        forbiddenActions.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var normalizedAcceptanceCriteria: [String] {
        acceptanceCriteria.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var normalizedKnownFactTexts: [String] {
        knownFacts.map { $0.text.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var normalizedAssumptionTexts: [String] {
        assumptions.map { $0.text.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var normalizedOpenQuestions: [String] {
        openQuestions.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    var goal: String {
        var lines: [String] = [objective]
        lines.append("Deliverables: " + normalizedDeliverables.joined(separator: ", "))
        lines.append("Forbidden: " + normalizedForbiddenActions.joined(separator: ", "))
        lines.append("Facts: " + normalizedKnownFactTexts.joined(separator: ", "))
        lines.append("Assumptions: " + normalizedAssumptionTexts.joined(separator: ", "))
        lines.append("Acceptance: " + normalizedAcceptanceCriteria.joined(separator: ", "))
        return lines.joined(separator: "\n")
    }

    var thresholdInvariants: String {
        var parts = [String]()
        if !normalizedForbiddenActions.isEmpty { parts.append("Forbidden: " + normalizedForbiddenActions.joined(separator: ", ")) }
        if !normalizedKnownFactTexts.isEmpty { parts.append("Facts: " + normalizedKnownFactTexts.joined(separator: ", ")) }
        if !normalizedAssumptionTexts.isEmpty { parts.append("Assumptions: " + normalizedAssumptionTexts.joined(separator: ", ")) }
        if !normalizedOpenQuestions.isEmpty { parts.append("Open questions: " + normalizedOpenQuestions.joined(separator: ", ")) }
        parts.append("Execution budget: \(budget.maxTurns) turns, \(budget.maxCommands) checks, \(budget.timeoutSeconds)s command timeout")
        return parts.joined(separator: "\n")
    }

    var thresholdDeliverables: String {
        normalizedDeliverables.joined(separator: "\n")
    }
}

enum HostProfileSpec: String, CaseIterable, Codable {
    case m1 = "m1-32gb", macbook, studio

    static func detect(bytes: UInt64) -> Self {
        switch bytes >> 30 {
        case 0...36: return .m1
        case 37...64: return .macbook
        default: return .studio
        }
    }

    static var current: Self {
        var bytes: UInt64 = 0
        var size = MemoryLayout.size(ofValue: bytes)
        guard sysctlbyname("hw.memsize", &bytes, &size, nil, 0) == 0 else { return .studio }
        return detect(bytes: bytes)
    }

    var context: Int { self == .m1 ? 4096 : 32768 }

    func minimumFreeGB(_ requested: Int?, host: Self = .current) -> Int {
        max(requested ?? 2, self == .studio || host == .studio ? 16 : 0)
    }
}

enum ReasoningEffort: String, CaseIterable {
    case off, low, high, xhigh
    var label: String { self == .xhigh ? "XHigh" : rawValue.capitalized }
    var maxTokens: Int { self == .off ? 1024 : 4096 }
}

struct HealthSnapshot: Decodable {
    let reasoningEffort: String?
    let loaded, busy: Bool
    let generationId: UInt64
    let profile, device, kvCache, bind: String
    let port, maxCtx, nPast, idleUnloadSec: Int
    let idleSeconds, lastDecodeTps, lastPrefillTps: Double
    let hostAvailableRamBytes, hostFreeUnusedBytes, hostReclaimableBytes: UInt64
    let gpuResidentBytes, maxGpuBytes, minFreeRamBytes, specCacheBytes, engramCacheBytes: UInt64
    let prefixSnapBytes, prefixSnapTokens, prefixSnapHits, prefixSnapSkipsCap, prefixSnapSkipsRam: UInt64
    let specNgram, specMtp: Int?
    let specAdaptiveNgram: Bool?
    var speculativeMode: String? {
        guard specNgram != nil || specMtp != nil else { return nil }
        var modes = [String]()
        if let n = specNgram, n > 0 { modes.append((specAdaptiveNgram == true ? "Adaptive " : "") + "N-gram \(n)") }
        if let m = specMtp, m > 0 { modes.append("MTP \(m)") }
        return modes.isEmpty ? "Off" : modes.joined(separator: " + ")
    }
    let turnSnapMaxTokens: Int?
    let turnSnapBytes, turnSnapTokens, turnSnapHits, turnSnapSkipsCap, turnSnapSkipsRam, turnSnapMaxHostBytes: UInt64
}

struct AgentEvent: Decodable {
    struct Payload: Decodable {
        let id, tool, status: String?
        let passed, accepted, sandbox: Bool?
        let turn, testedRevision, exitCode, count, tasks, fileIndex: Int?
    }
    let v, seq, elapsedMs, revision: Int
    let runId, type: String
    let taskId: String?
    let data: Payload

    static func parse(_ line: Data) throws -> AgentEvent {
        guard line.count <= 1024 else { throw FailureBanner.interrupted }
        let event = try JSONDecoder.wire.decode(Self.self, from: line)
        guard event.v == 1, event.seq > 0, !event.runId.isEmpty else { throw FailureBanner.interrupted }
        return event
    }
}

extension JSONDecoder {
    static var wire: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }
}

func randomHex(_ count: Int) throws -> String {
    var bytes = [UInt8](repeating: 0, count: count)
    guard SecRandomCopyBytes(kSecRandomDefault, count, &bytes) == errSecSuccess else { throw FailureBanner.unavailable }
    return bytes.map { String(format: "%02x", $0) }.joined()
}

enum AppAppearanceTheme: String, CaseIterable {
    case snowCountry = "Snow Country", cedarDark = "Cedar Dark", tottoriSlate = "Tottori Slate"
}

enum GenkanMode: String, CaseIterable {
    case inside = "Work Inside"
    case threshold = "Cloud Threshold"
}

enum GenkanMarkState: Equatable {
    case sealed, asleep, passthrough
}

struct ChatMessage: Identifiable, Equatable {
    enum Role: String { case user, assistant }
    let id: UUID
    let role: Role
    var text: String
    let timestamp: Date
    let folderLabel: String?
    var stateSaved: Bool
    var reasoning: String?
    var isStreaming = false

    init(id: UUID = UUID(), role: Role, text: String, timestamp: Date = Date(),
         folderLabel: String? = nil, stateSaved: Bool = false, reasoning: String? = nil) {
        self.id = id
        self.role = role
        self.text = text
        self.timestamp = timestamp
        self.folderLabel = folderLabel
        self.stateSaved = stateSaved
        self.reasoning = reasoning
    }
}

struct ThresholdReceipt: Equatable {
    let paths: Int
    let hosts: Int
    let people: Int
    let companies: Int
    let emails: Int
    let secrets: Int

    var total: Int { paths + hosts + people + companies + emails + secrets }

    func summary(semanticReviewed: Bool) -> String {
        var parts = [String]()
        if paths > 0 { parts.append("\(paths) \(paths == 1 ? "path" : "paths")") }
        if hosts > 0 { parts.append("\(hosts) \(hosts == 1 ? "host" : "hosts")") }
        if people > 0 { parts.append("\(people) \(people == 1 ? "person" : "people")") }
        if companies > 0 { parts.append("\(companies) \(companies == 1 ? "company" : "companies")") }
        if emails > 0 { parts.append("\(emails) \(emails == 1 ? "email" : "emails")") }
        let items = parts.isEmpty ? "0 private names" : parts.joined(separator: ", ")
        let secretPart = secrets > 0
            ? "\(secrets) \(secrets == 1 ? "secret" : "secrets") stripped"
            : "0 secrets"
        let mode = semanticReviewed ? "Deterministic + local Qwen4" : "Deterministic"
        return "Left at the step: \(items) · \(secretPart) · \(mode)"
    }
}

extension HealthSnapshot {
    var profileDisplay: String {
        switch profile {
        case "m1-32gb": return "32 GiB Mac"
        case "macbook": return "MacBook Pro"
        case "studio": return "Mac Studio"
        default: return profile
        }
    }
}

extension UInt64 {
    var gib: String { String(format: "%.2f GiB", Double(self) / 1073741824) }
    var gbClean: String { String(format: "%.1f GiB", Double(self) / 1073741824) }
}

enum WorkbenchStage: String {
    case draft = "Draft", ready = "Ready", running = "Running", waitingApproval = "Waiting for approval"
    case reviewing = "Reviewing", exporting = "Exporting", importing = "Importing", complete = "Complete", error = "Error"
}

enum FailureBanner: String, Error {
    case unauthorized = "Engine authentication refused."
    case badRequest = "Request rejected by local engine (check prompt length or format)."
    case memory = "Model admission refused (503). Check free RAM and model compatibility."
    case unavailable = "Engine unavailable or stopped. Start a local engine."
    case busy = "Engine busy (409). Wait for the current operation."
    case interrupted = "Run interrupted. Review any partial changes."
    case cancelled = "Run cancelled. Applied changes remain on disk."
    case stale = "stale_revision"
    case verification = "Verification failed or incomplete. Review changes before continuing."
    case declined = "Approval declined. The requested action was blocked."
    case unresolved = "Unresolved export findings. Revise the selection and recheck."
    case expired = "Packet or placeholder mapping expired. Create a new packet."
    case invalid = "Invalid or unauthorized proposal. Check the schema, targets and verification IDs."
    case ple = "Choose an existing Engram GGUF file."
    case model = "Choose an existing primary GGUF model."
    case scope = "Choose a workspace and explicit relative UTF-8 files within it."
    case clipboard = "Clipboard transfer failed. Review the packet again."
    case offline = "Local refinement unavailable. Kept the deterministic brief."
}
