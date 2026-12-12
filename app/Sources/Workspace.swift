import Foundation
import CommonCrypto

func canonicalWorkspace(_ path: String) throws -> String {
    guard path.hasPrefix("/"), !path.contains("\0"), let ptr = realpath(path, nil) else { throw FailureBanner.scope }
    defer { free(ptr) }
    return String(cString: ptr)
}

struct FileRevision: Equatable {
    let bytes: Data?
    let digest: String

    static func valid(_ path: String) -> Bool {
        !path.isEmpty && !path.contains("\0") && !path.contains("\\") &&
            !path.components(separatedBy: "/").contains { ["", ".", "..", ".git"].contains($0.lowercased()) }
    }

    // O_NOFOLLOW_ANY rejects symlinks even in intermediate directories.
    static func read(_ path: String, root: String) throws -> Self {
        guard valid(path), root.hasPrefix("/") else { throw FailureBanner.scope }
        let fd = open(root + "/" + path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW_ANY | O_NONBLOCK)
        if fd < 0, errno == ENOENT { return Self(bytes: nil, digest: "missing") }
        guard fd >= 0 else { throw FailureBanner.scope }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? file.close() }
        var info = stat()
        let limit = 4 << 20
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1,
              info.st_size <= limit else { throw FailureBanner.scope }
        let data = try file.read(upToCount: limit + 1) ?? Data()
        guard data.count == info.st_size, !data.contains(0), String(data: data, encoding: .utf8) != nil else {
            throw FailureBanner.scope
        }
        var hash = [UInt8](repeating: 0, count: Int(CC_SHA256_DIGEST_LENGTH))
        _ = data.withUnsafeBytes { CC_SHA256($0.baseAddress, CC_LONG(data.count), &hash) }
        return Self(bytes: data, digest: hash.map { String(format: "%02x", $0) }.joined())
    }

    static func capture(_ files: [String], root: String) throws -> [String: Self] {
        guard (1...32).contains(files.count), Set(files).count == files.count,
              (try? URL(fileURLWithPath: root).resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        else { throw FailureBanner.scope }
        var result = [String: Self]()
        for path in files { result[path] = try read(path, root: root) }
        return result
    }
}

struct CompiledLocalPlan {
    let workspace: String
    let files: [String: FileRevision]
    let verifyID: String

    func checkCurrent() throws {
        for (path, revision) in files {
            guard (try? FileRevision.read(path, root: workspace)) == revision else { throw FailureBanner.stale }
        }
    }
}

// Fixed, read-only checks. Neither executes project code. The broker supplies
// the reviewed file list separately from the model's tool arguments.
enum Verification {
    static let commands = [
        "text": ["/usr/bin/python3", "-I", "-B", "-S", "-c",
                 "import sys; [open(p, encoding='utf8').read() for p in sys.argv[1:]]"],
        "python_syntax": ["/usr/bin/python3", "-I", "-B", "-S", "-c",
                          "import sys; [compile(open(p, 'rb').read(), p, 'exec') for p in sys.argv[1:]]"]
    ]
}
