import Foundation
import CoreFoundation

enum ModelDiscovery {
    static var defaultSearchDirs: [String] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let parent = Bundle.main.bundleURL.deletingLastPathComponent()
        var dirs = ["qwen4-metal/models", "models", "qwen4-benchmarks"].map { home.appendingPathComponent($0).path }
        dirs.append(parent.appendingPathComponent("models").path)
        if parent.lastPathComponent == "build" {
            dirs.append(parent.deletingLastPathComponent().appendingPathComponent("models").path)
        }
        // Optional search locations can be symlinks to unresponsive external
        // volumes. Don't follow directory links during synchronous app launch.
        // Explicitly chosen GGUF files still go through canonicalModel.
        return dirs.filter(isStartupDirectory)
    }

    static func isStartupDirectory(_ path: String) -> Bool {
        var info = stat()
        return lstat(path, &info) == 0 && info.st_mode & S_IFMT == S_IFDIR
    }

    static func canonicalModel(_ path: String) -> String? {
        func primary(_ path: String) -> Bool {
            let name = (path as NSString).lastPathComponent.lowercased()
            return name.hasSuffix(".gguf") && !name.hasPrefix("ple-") &&
                !name.contains("-ple-") && !name.contains("_ple_")
        }
        guard primary(path), let resolved = canonicalPleModel(path), primary(resolved) else { return nil }
        return resolved
    }

    static func canonicalPleModel(_ path: String) -> String? {
        guard path.lowercased().hasSuffix(".gguf"), let resolved = try? canonicalWorkspace(path),
              resolved.lowercased().hasSuffix(".gguf") else { return nil }
        var info = stat()
        guard lstat(resolved, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
        return resolved
    }

    static func discover(profile: HostProfileSpec, searchDirs: [String] = defaultSearchDirs) -> [String] {
        var paths = Set<String>()
        for dir in searchDirs {
            let folder = (dir as NSString).expandingTildeInPath
            guard let entries = try? FileManager.default.contentsOfDirectory(atPath: folder) else { continue }
            for name in entries {
                if let path = canonicalModel((folder as NSString).appendingPathComponent(name)) {
                    paths.insert(path)
                }
            }
        }
        func rank(_ path: String) -> (Int, String, String) {
            let name = (path as NSString).lastPathComponent.lowercased()
            let priority: Int
            if name.contains("iq4_xs") {
                priority = profile == .m1 ? 0 : 2
            } else if name.contains("q4_k_m") {
                priority = (profile == .m1 ? 1 : 0) + (name.contains("mtp") ? 1 : 0)
            } else {
                priority = 3
            }
            return (priority, name, path)
        }
        return paths.sorted { rank($0) < rank($1) }
    }
}

struct AppPreferences {
    static let suiteName = "local.q4m.workbench.prefs"
    private let defaults: UserDefaults
    private let suite: String

    init(suite: String = suiteName) {
        self.suite = suite
        defaults = UserDefaults(suiteName: suite)!
    }

    // Read only our domain, excluding global defaults and launch arguments.
    private var saved: [String: Any] { defaults.persistentDomain(forName: suite) ?? [:] }

    var lastModelPath: String? {
        get { (saved["lastModelPath"] as? String).flatMap(ModelDiscovery.canonicalModel) }
        nonmutating set {
            if let path = newValue.flatMap(ModelDiscovery.canonicalModel) {
                defaults.set(path, forKey: "lastModelPath")
            } else {
                defaults.removeObject(forKey: "lastModelPath")
            }
        }
    }

    private func integer(_ key: String) -> Int? {
        guard let value = saved[key] as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID() else { return nil }
        return value as? Int
    }

    private func valid(_ value: Int?, _ range: ClosedRange<Int>) -> Int? {
        value.flatMap { range.contains($0) ? $0 : nil }
    }

    private func cacheType(_ value: String?) -> String {
        guard let value, EngineConfiguration.cacheTypes.contains(value) else { return "nvfp4" }
        return value
    }

    var kvCache: String {
        get { cacheType(saved["kvCache"] as? String) }
        nonmutating set { defaults.set(cacheType(newValue), forKey: "kvCache") }
    }

    var specNgram: Int {
        get { min(16, max(0, integer("specNgram") ?? 6)) }
        nonmutating set { defaults.set(min(16, max(0, newValue)), forKey: "specNgram") }
    }

    var specMtp: Int {
        get { min(8, max(0, integer("specMtp") ?? 0)) }
        nonmutating set { defaults.set(min(8, max(0, newValue)), forKey: "specMtp") }
    }

    var engramCacheMB: Int {
        get { min(4096, max(0, integer("engramCacheMB") ?? 0)) }
        nonmutating set { defaults.set(min(4096, max(0, newValue)), forKey: "engramCacheMB") }
    }

    var turnSnapMaxTokens: Int? {
        get { valid(integer("turnSnapMaxTokens"), 64...32768) }
        nonmutating set { defaults.set(valid(newValue, 64...32768), forKey: "turnSnapMaxTokens") }
    }

    var maxContext: Int? {
        get { valid(integer("maxContext"), 4096...131072) }
        nonmutating set { defaults.set(valid(newValue, 4096...131072), forKey: "maxContext") }
    }

    var ubatch: Int? {
        get { valid(integer("ubatch"), 1...65536) }
        nonmutating set { defaults.set(valid(newValue, 1...65536), forKey: "ubatch") }
    }

    var pleGgufPath: String? {
        get { (saved["pleGgufPath"] as? String).flatMap(ModelDiscovery.canonicalPleModel) }
        nonmutating set { defaults.set(newValue.flatMap(ModelDiscovery.canonicalPleModel), forKey: "pleGgufPath") }
    }

    var reasoningEffort: ReasoningEffort {
        get { (saved["reasoningEffort"] as? String).flatMap(ReasoningEffort.init(rawValue:)) ?? .high }
        nonmutating set { defaults.set(newValue.rawValue, forKey: "reasoningEffort") }
    }

    var appearanceTheme: AppAppearanceTheme {
        get { (saved["appearanceTheme"] as? String).flatMap(AppAppearanceTheme.init(rawValue:)) ?? .snowCountry }
        nonmutating set { defaults.set(newValue.rawValue, forKey: "appearanceTheme") }
    }

    var sandboxEnabled: Bool {
        get {
            guard let value = saved["sandboxEnabled"] as? NSNumber, CFGetTypeID(value) == CFBooleanGetTypeID() else {
                return true
            }
            return value.boolValue
        }
        nonmutating set { defaults.set(newValue, forKey: "sandboxEnabled") }
    }
}
