import Foundation
import Darwin

struct EngineConfiguration: Equatable {
    let executable: String
    var model: String
    var profile = HostProfileSpec.current
    var maxContext: Int?
    var maxGPU: Int?
    var minFree: Int?
    var kvCache: String? = "nvfp4"
    var specNgram = 6
    var specMtp = 0
    var engramCacheMB = 0
    var turnSnapMaxTokens: Int?
    var pleGguf: String?
    var ubatch: Int?

    static let cacheTypes = ["nvfp4", "f16", "f32"]

    var floor: Int { profile.minimumFreeGB(minFree) }

    var arguments: [String] {
        var args = ["--model", model, "--profile", profile.rawValue, "--port", "0", "--lazy-load",
                    "--serve", "--ready-fd", "4", "--auth-token-fd", "3", "--min-free-gb", String(floor)]
        if let value = maxContext { args += ["--max-ctx", String(value)] }
        if let value = maxGPU, profile != .m1 || (1...19).contains(value) { args += ["--max-gpu-gb", String(value)] }
        if let value = kvCache { args += ["--kv-cache", Self.cacheTypes.contains(value) ? value : "nvfp4"] }
        if specNgram > 0 { args += ["--spec-ngram", String(min(16, specNgram))] }
        if specMtp > 0 { args += ["--spec-mtp", String(min(8, specMtp))] }
        if engramCacheMB > 0 { args += ["--engram-cache-mb", String(min(4096, engramCacheMB))] }
        if let cap = turnSnapMaxTokens, (64...32768).contains(cap) { args += ["--turn-snap-max-tokens", String(cap)] }
        if let path = pleGguf.flatMap(ModelDiscovery.canonicalPleModel) { args += ["--ple-gguf", path] }
        if let n = ubatch, (1...65536).contains(n) { args += ["--ubatch", String(n)] }
        return args
    }
}

struct Ready: Decodable {
    let ok, authRequired, lazyLoad: Bool
    let profile: String
    let pid: pid_t
    let port, maxCtx: Int
    let minFreeRamBytes, maxGpuBytes: UInt64
}

private final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

// Process.run closes non-standard descriptors. Explicit spawn actions give the
// child only stdin/out/err, authentication (3) and readiness or control (4).
private final class Child {
    let pid: pid_t
    let input = Pipe(), output = Pipe(), auxiliary = Pipe()
    private var reaped = false

    init(path: String, args: [String], token: String, agent: Bool) throws {
        guard path.hasPrefix("/") else { throw FailureBanner.unavailable }
        let auth = Pipe(), errors = Pipe()
        let handles = [input.fileHandleForReading, output.fileHandleForWriting, errors.fileHandleForWriting,
                       auth.fileHandleForReading, agent ? auxiliary.fileHandleForReading : auxiliary.fileHandleForWriting]
        var actions: posix_spawn_file_actions_t?
        var attr: posix_spawnattr_t?
        guard posix_spawn_file_actions_init(&actions) == 0 else { throw FailureBanner.unavailable }
        defer { posix_spawn_file_actions_destroy(&actions) }
        guard posix_spawnattr_init(&attr) == 0 else { throw FailureBanner.unavailable }
        defer { posix_spawnattr_destroy(&attr) }
        guard posix_spawnattr_setflags(&attr, Int16(POSIX_SPAWN_CLOEXEC_DEFAULT)) == 0 else { throw FailureBanner.unavailable }
        var copies = [Int32]()
        defer { for fd in copies { close(fd) } }
        for (index, handle) in handles.enumerated() {
            let fd = fcntl(handle.fileDescriptor, F_DUPFD_CLOEXEC, 5)
            guard fd >= 0 else { throw FailureBanner.unavailable }
            copies.append(fd)
            guard posix_spawn_file_actions_adddup2(&actions, fd, Int32(index)) == 0 else { throw FailureBanner.unavailable }
        }
        var argv = ([path] + args).map { strdup($0) } + [nil]
        let environment: [String] = ["PATH=/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL=en_US.UTF-8"]
        var env = environment.map { strdup($0) } + [nil]
        defer { for p in argv + env { free(p) } }
        var child: pid_t = 0
        guard posix_spawn(&child, path, &actions, &attr, &argv, &env) == 0, child > 0 else {
            throw FailureBanner.unavailable
        }
        pid = child
        for handle in handles { try? handle.close() }
        Self.drain(errors.fileHandleForReading)
        if !agent {
            Self.drain(output.fileHandleForReading)
            try? input.fileHandleForWriting.close()
        }
        do {
            try Self.send(Data((token + "\n").utf8), to: auth.fileHandleForWriting)
            try auth.fileHandleForWriting.close()
        } catch { terminate(); throw FailureBanner.unavailable }
    }

    static func send(_ data: Data, to handle: FileHandle) throws {
        _ = fcntl(handle.fileDescriptor, F_SETNOSIGPIPE, 1)
        try handle.write(contentsOf: data)
    }

    private static func drain(_ file: FileHandle) {
        DispatchQueue.global(qos: .utility).async {
            while let chunk = try? file.read(upToCount: 65536), !chunk.isEmpty {}
            try? file.close()
        }
    }

    func readiness() throws -> Ready {
        let file = auxiliary.fileHandleForReading
        defer { try? file.close() }
        let limit = 4096
        let deadline = Date().addingTimeInterval(15.0)
        var buffer = Data()
        while buffer.count <= limit {
            let remainingMs = Int32(max(0, deadline.timeIntervalSinceNow * 1000.0))
            if remainingMs == 0 { break }
            var descriptor = pollfd(fd: file.fileDescriptor, events: Int16(POLLIN), revents: 0)
            let rc = poll(&descriptor, 1, remainingMs)
            if rc < 0 && errno == EINTR { continue }
            guard rc > 0 else { break }
            let want = limit + 1 - buffer.count
            guard let chunk = try file.read(upToCount: want) else { break }
            if chunk.isEmpty { break }
            buffer.append(chunk)
            if buffer.contains(10) { break }
        }
        guard !buffer.isEmpty, buffer.count <= limit, buffer.last == 10,
              buffer.filter({ $0 == 10 }).count == 1 else { throw FailureBanner.unavailable }
        return try JSONDecoder.wire.decode(Ready.self, from: buffer)
    }

    var running: Bool {
        guard !reaped else { return false }
        var status: Int32 = 0
        let rc = waitpid(pid, &status, WNOHANG)
        reaped = rc == pid || (rc < 0 && errno == ECHILD)
        return !reaped
    }

    func terminate() {
        guard running else { return }
        kill(pid, SIGTERM)
        for _ in 0..<100 {
            if !running { return }
            usleep(20000)
        }
        if running {
            kill(pid, SIGKILL)
            var status: Int32 = 0
            while waitpid(pid, &status, 0) == -1 && errno == EINTR {}
            reaped = true
        }
    }

    deinit { terminate() }
}

actor EngineSupervisor {
    private var engine: Child?
    private var agent: Child?
    private var config: EngineConfiguration?
    private var ready: Ready?
    private var token = ""
    private var session: URLSession?
    private var generating = false

    var agentPID: pid_t? { agent?.pid }
    var isRunning: Bool { engine?.running == true }

    @discardableResult
    func start(_ settings: EngineConfiguration) throws -> Ready {
        if settings == config, let current = ready, engine?.running == true { return current }
        shutdown()
        guard settings.model.hasPrefix("/"), (0...65536).contains(settings.floor) else { throw FailureBanner.unavailable }
        let secret = try randomHex(32)
        let child = try Child(path: settings.executable, args: settings.arguments, token: secret, agent: false)
        guard let response = try? child.readiness(), response.ok, response.pid == child.pid,
              (1...65535).contains(response.port), response.profile == settings.profile.rawValue,
              response.authRequired, response.lazyLoad, response.maxCtx == (settings.maxContext ?? settings.profile.context),
              response.minFreeRamBytes == UInt64(settings.floor) << 30, child.running else {
            child.terminate()
            throw FailureBanner.unavailable
        }
        let options = URLSessionConfiguration.ephemeral
        options.connectionProxyDictionary = [:]
        options.urlCache = nil
        options.httpCookieStorage = nil
        options.urlCredentialStorage = nil
        options.httpShouldSetCookies = false
        options.requestCachePolicy = .reloadIgnoringLocalCacheData
        session = URLSession(configuration: options, delegate: NoRedirect(), delegateQueue: nil)
        engine = child
        config = settings
        ready = response
        token = secret
        return response
    }

    func shutdown() {
        session?.invalidateAndCancel()
        session = nil
        agent?.terminate()
        agent = nil
        engine?.terminate()
        engine = nil
        ready = nil
        config = nil
        token = ""
        generating = false
    }

    private enum Route: String {
        case health = "/health", tokenize = "/api/tokenize", unload = "/api/unload"
        case stop = "/api/stop", chat = "/v1/chat/completions"
    }

    private func prepare(_ route: Route, _ payload: [String: Any]?, authenticate: Bool = true) throws -> (URLSession, URLRequest) {
        guard let endpoint = ready, engine?.running == true, let client = session,
              let url = URL(string: "http://127.0.0.1:\(endpoint.port)\(route.rawValue)"),
              url.host == "127.0.0.1", url.port == endpoint.port else { throw FailureBanner.unavailable }
        var req = URLRequest(url: url, timeoutInterval: route == .chat ? 180 : 10)
        if authenticate { req.setValue("Bearer " + token, forHTTPHeaderField: "Authorization") }
        if let payload = payload {
            req.httpMethod = "POST"
            req.httpBody = try JSONSerialization.data(withJSONObject: payload)
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        return (client, req)
    }

    private func request(_ route: Route, _ payload: [String: Any]? = nil, authenticate: Bool = true) async throws -> Data {
        let (client, req) = try prepare(route, payload, authenticate: authenticate)
        guard let (bytes, response) = try? await client.data(for: req) else { throw FailureBanner.unavailable }
        try validate(response, request: req, client: client)
        return bytes
    }

    private func validate(_ response: URLResponse, request: URLRequest, client: URLSession) throws {
        guard client === session, response.url == request.url,
              let http = response as? HTTPURLResponse else { throw FailureBanner.unavailable }
        switch http.statusCode {
        case 200: return
        case 400: throw FailureBanner.badRequest
        case 409: throw FailureBanner.busy
        case 503: throw FailureBanner.memory
        case 401: throw FailureBanner.unauthorized
        default: throw FailureBanner.unavailable
        }
    }

    func health(authenticate: Bool = true) async throws -> HealthSnapshot {
        let data = try await request(.health, authenticate: authenticate)
        let snapshot = try JSONDecoder.wire.decode(HealthSnapshot.self, from: data)
        guard snapshot.port == ready?.port, snapshot.bind == "127.0.0.1" else { throw FailureBanner.unavailable }
        return snapshot
    }

    func tokenize(_ text: String) async throws -> Int {
        struct Count: Decodable { let tokens: Int }
        return try JSONDecoder().decode(Count.self, from: await request(.tokenize, ["text": text])).tokens
    }

    func unload() async throws {
        guard agent == nil, !generating else { throw FailureBanner.busy }
        _ = try await request(.unload, [:])
    }

    struct ChatResponse: Decodable {
        struct Choice: Decodable {
            struct Message: Decodable {
                let content: String
                let reasoningContent: String?
            }
            let message: Message
        }
        let choices: [Choice]
    }

    typealias ChatTurn = (role: String, content: String, reasoning: String?)

    static func chatPayload(messages: [ChatTurn], reasoningEffort: ReasoningEffort, stream: Bool = false) -> [String: Any] {
        let turns = messages.map { turn in
            var message = ["role": turn.role, "content": turn.content]
            if turn.role == "assistant" { message["reasoning_content"] = turn.reasoning }
            return message
        }
        return ["messages": turns, "stream": stream, "reasoning_effort": reasoningEffort.rawValue,
                "max_tokens": reasoningEffort.maxTokens, "temperature": 0.7, "top_p": 0.95, "min_p": 0.08, "top_k": 0]
    }

    enum StreamEvent: Equatable {
        case delta(reasoning: String, content: String)
        case done
        case error(String)
    }

    static func parseSSELine(_ line: String) throws -> StreamEvent? {
        guard line.hasPrefix("data:") else { return nil }
        let data = line.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
        if data == "[DONE]" { return .done }
        if data.isEmpty { return nil }
        struct Frame: Decodable {
            struct Choice: Decodable {
                struct Delta: Decodable { let reasoningContent, content: String? }
                let delta: Delta
            }
            struct Problem: Decodable { let message: String }
            let choices: [Choice]?
            let error: Problem?
        }
        guard let frame = try? JSONDecoder.wire.decode(Frame.self, from: Data(data.utf8)) else {
            throw FailureBanner.invalid
        }
        if let error = frame.error { return .error(error.message) }
        guard let choices = frame.choices else { throw FailureBanner.invalid }
        guard let delta = choices.first?.delta else { return nil } // Usage frame
        let reasoning = delta.reasoningContent ?? "", content = delta.content ?? ""
        return reasoning.isEmpty && content.isEmpty ? nil : .delta(reasoning: reasoning, content: content)
    }

    struct StreamFailure: Error { let message: String }

    func chatStream(messages: [ChatTurn], reasoningEffort: ReasoningEffort,
                    onDelta: @MainActor (String, String) -> Void) async throws {
        guard !generating, agent == nil else { throw FailureBanner.busy }
        let payload = Self.chatPayload(messages: messages, reasoningEffort: reasoningEffort, stream: true)
        let (client, req) = try prepare(.chat, payload)
        generating = true
        defer { if client === session { generating = false } }
        do {
            try Task.checkCancellation()
            let (bytes, response) = try await client.bytes(for: req)
            defer { bytes.task.cancel() }
            try validate(response, request: req, client: client)
            for try await line in bytes.lines {
                try Task.checkCancellation()
                guard client === session else { throw FailureBanner.unavailable }
                switch try Self.parseSSELine(line) {
                case .delta(let reasoning, let content): await onDelta(reasoning, content)
                case .error(let message): throw StreamFailure(message: message)
                case .done: return
                case nil: continue
                }
            }
            throw FailureBanner.interrupted
        } catch {
            if !Task.isCancelled { await stopActiveGeneration(expectedSession: client) }
            throw error
        }
    }

    func ask(_ prompt: String) async throws -> String {
        try await complete(["messages": [["role": "user", "content": prompt]], "stream": false,
                            "reasoning_effort": "off", "max_tokens": 1024, "temperature": 0]).content
    }

    func chat(messages: [ChatTurn], reasoningEffort: ReasoningEffort) async throws -> ChatResponse.Choice.Message {
        try await complete(Self.chatPayload(messages: messages, reasoningEffort: reasoningEffort))
    }

    func wake() async throws {
        _ = try await complete(["messages": [["role": "user", "content": "."]], "stream": false,
                                "reasoning_effort": "off", "max_tokens": 1, "temperature": 0])
    }

    private func complete(_ payload: [String: Any]) async throws -> ChatResponse.Choice.Message {
        guard !generating, agent == nil else { throw FailureBanner.busy }
        generating = true
        let current = session
        defer { if current === session { generating = false } }
        let bytes: Data
        do {
            bytes = try await request(.chat, payload)
        } catch {
            await stopActiveGeneration(expectedSession: current)
            throw error
        }
        guard let reply = try JSONDecoder.wire.decode(ChatResponse.self, from: bytes).choices.first else {
            throw FailureBanner.invalid
        }
        return reply.message
    }

    func waitUntilIdle(timeoutSeconds: Double = 5.0) async {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline {
            guard let h = try? await health() else { return }
            if !h.busy { return }
            try? await Task.sleep(nanoseconds: 150_000_000)
        }
    }

    func decide(id: String, approve: Bool) throws {
        guard let child = agent else { throw FailureBanner.interrupted }
        let data = try JSONSerialization.data(withJSONObject: ["cmd": approve ? "approve" : "decline", "id": id])
        try Child.send(data + Data([10]), to: child.auxiliary.fileHandleForWriting)
    }

    private func stopActiveGeneration(expectedSession: URLSession?) async {
        guard expectedSession === session else { return }
        if let h = try? await health(), expectedSession === session, h.busy, h.generationId > 0 {
            _ = try? await request(.stop, ["generation_id": h.generationId])
        }
    }

    func stop() async {
        let current = session
        if let child = agent {
            try? Child.send(Data("{\"cmd\":\"cancel\"}\n".utf8), to: child.auxiliary.fileHandleForWriting)
        }
        await stopActiveGeneration(expectedSession: current)
    }

    func run(script: String, goal: String, plan: CompiledLocalPlan, budget: Budget,
             requireApproval: Bool = true, sandbox: Bool = true,
             receive: @escaping @MainActor (AgentEvent) -> Void) async throws -> String {
        guard let endpoint = ready, engine?.running == true, script.hasPrefix("/") else { throw FailureBanner.unavailable }
        guard agent == nil, !generating else { throw FailureBanner.busy }
        guard let command = Verification.commands[plan.verifyID], !plan.files.isEmpty,
              budget.maxCommands > 0, budget.maxTurns > 0, budget.timeoutSeconds > 0 else { throw FailureBanner.invalid }
        try plan.checkCurrent()
        let spec = String(decoding: try JSONEncoder().encode(command), as: UTF8.self)
        var args = ["-B", "-E", "-s", script, "--workspace", plan.workspace, "--goal-stdin", "--workbench-brief",
                    "--base-url", "http://127.0.0.1:\(endpoint.port)", "--events-jsonl", "--no-disk-artifacts",
                    "--auth-token-fd", "3", "--control-fd", "4", "--quiet", "--verify-cmd", plan.verifyID + "=" + spec,
                    "--max-steps-per-task", String(budget.maxTurns), "--cmd-timeout", String(budget.timeoutSeconds)]
        if sandbox { args.append("--sandbox") }
        if requireApproval { args.append("--require-approval") }
        let envelope: [String: Any] = ["goal": goal, "revisions": plan.files.mapValues(\.digest),
                                       "commands": budget.maxCommands, "seconds": budget.timeoutSeconds]
        let data = try JSONSerialization.data(withJSONObject: envelope, options: .sortedKeys)
        let child = try Child(path: "/usr/bin/python3", args: args, token: token, agent: true)
        let currentSession = session
        agent = child
        let input = child.input.fileHandleForWriting
        DispatchQueue.global().async {
            try? Child.send(data, to: input)
            try? input.close()
        }
        let output = child.output.fileHandleForReading
        var runID: String?
        var seq = 0
        var finalStatus = "interrupted"
        do {
            for try await line in output.bytes.lines {
                let event = try AgentEvent.parse(Data(line.utf8))
                guard event.seq == seq + 1, runID == nil || runID == event.runId else {
                    finalStatus = "interrupted"
                    break
                }
                runID = event.runId
                seq = event.seq
                await receive(event)
                if event.type == "run.finished" {
                    finalStatus = event.data.status ?? "interrupted"
                    break
                }
            }
        } catch {
            finalStatus = "interrupted"
        }
        child.terminate()
        if finalStatus != "verified" {
            await stopActiveGeneration(expectedSession: currentSession)
        }
        if child === agent { agent = nil }
        return finalStatus
    }
}
