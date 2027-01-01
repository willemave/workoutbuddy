import Foundation
import CryptoKit

public struct CompressedAsset: Codable, Sendable, Equatable {
    public let encoding: String
    public let url: URL
    public let sha256: String
    public let bytes: Int64
    public init(encoding: String, url: URL, sha256: String, bytes: Int64) {
        self.encoding = encoding; self.url = url; self.sha256 = sha256; self.bytes = bytes
    }
}
public struct AssetFile: Codable, Sendable {
    public let name: String
    public let url: URL
    public let sha256: String
    public let bytes: Int64
    public var compressed: CompressedAsset?
    public var transferBytes: Int64 { compressed?.bytes ?? bytes }
    public init(name: String, url: URL, sha256: String, bytes: Int64, compressed: CompressedAsset? = nil) {
        self.name = name; self.url = url; self.sha256 = sha256; self.bytes = bytes; self.compressed = compressed
    }
}
public struct ModelManifest: Codable, Sendable {
    public typealias File = AssetFile
    public let id: String
    public let revision: String
    public let digest: String?
    public let files: [AssetFile]
}
public struct BGEModelManifest: Codable, Sendable {
    public let revision: String
    public let checkpoint: String
    public let digest: String
    public let files: [AssetFile]
    public init(revision: String, checkpoint: String, digest: String, files: [AssetFile]) {
        self.revision = revision; self.checkpoint = checkpoint; self.digest = digest; self.files = files
    }
    public static func relativePath(for fileName: String) -> String? {
        switch fileName {
        case "Manifest.json": "WorkoutBGE.mlpackage/Manifest.json"
        case "model.mlmodel": "WorkoutBGE.mlpackage/Data/com.apple.CoreML/model.mlmodel"
        case "weight.bin": "WorkoutBGE.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
        default: nil
        }
    }
}
public struct ReleasePin: Codable, Sendable {
    public let schemaVersion: Int
    public let url: URL
    public let sha256: String
    public let bytes: Int64
}
public struct AssetRelease: Codable, Sendable {
    public let schemaVersion: Int
    public let catalog: CatalogManifest
    public let database: AssetFile
    public let rules: AssetFile
    public let model: ModelManifest
    public var bgeModel: BGEModelManifest?

    public internal(set) var weeklyCatalog, searchAdapter, scoreAdapter, motions: [AssetFile]?
    var groups: [(String, [AssetFile])] {
        [("WeeklyCatalog", weeklyCatalog), ("Search", searchAdapter), ("Score", scoreAdapter), ("Motions", motions)]
            .compactMap { name, files in files.map { (name, $0) } }
    }
    public static func decode(_ data: Data, pin: ReleasePin) throws -> Self {
        guard [1,2].contains(pin.schemaVersion), pin.bytes == data.count, pin.bytes < 1_000_000,
              validHash(pin.sha256), hash(data) == pin.sha256,
              pin.url.scheme == "https", pin.url.user == nil, pin.url.password == nil,
              pin.url.query == nil, pin.url.fragment == nil,
              pin.url.path == "/ios/releases/\(pin.sha256)/manifest.json" else {
            throw AssetError.invalid("Invalid release pin or manifest checksum")
        }
        let release = try JSONDecoder().decode(Self.self, from: data)
        guard release.schemaVersion == pin.schemaVersion, release.catalog.schemaVersion == 1,
              release.database.name == "exercise_catalog.sqlite", release.rules.name == "generation_rules.json",
              release.database.sha256 == release.catalog.catalogSHA256,
              release.rules.sha256 == release.catalog.rulesSHA256,
              release.catalog.exerciseCount > 0, release.catalog.eligibleCount > 0,
              release.model.digest.map(validHash) == true,
              release.model.revision.range(of: "^[0-9a-f]{40}$", options: .regularExpression) != nil,
              !release.model.files.isEmpty, release.model.files.count < 100 else {
            throw AssetError.invalid("Unsupported release contract")
        }
        let names = release.model.files.map(\.name)
        guard Set(names).count == names.count,
              Set(["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"]).isSubset(of: Set(names)),
              names.contains(where: { $0.hasSuffix(".safetensors") }) else {
            throw AssetError.invalid("Incomplete model")
        }
        if let bge = release.bgeModel {
            let bgeNames = bge.files.map(\.name)
            guard bge.revision.range(of: "^[0-9a-f]{40}$", options: .regularExpression) != nil,
                  validHash(bge.checkpoint), validHash(bge.digest),
                  bge.files.count == 3,
                  Set(bgeNames) == Set(["Manifest.json", "model.mlmodel", "weight.bin"]) else {
                throw AssetError.invalid("Incomplete BGE embedder model")
            }
        }
        guard release.schemaVersion == 2 || release.groups.isEmpty else { throw AssetError.invalid("Unexpected content") }
        for (folder, files) in release.groups {
            let required: Set<String>
            switch folder {
            case "WeeklyCatalog": required = ["manifest.json","exercise.json","source.json","exercise.bin","source.bin","tokenizer.json","tokenizer_config.json","config.json"]
            case "Motions": required = files.count == 1 ? ["MotionsPack.bin"] : ["MotionsPack.bin","Athlete.bin"]
            default: required = ["head.json","adapter_config.json","adapters.safetensors"]
            }
            guard Set(files.map(\.name)) == required, files.count == required.count,
                  files.allSatisfy({ $0.bytes <= 64 << 20 }) else { throw AssetError.invalid("Invalid content group") }
        }
        let allFiles = [release.database, release.rules] + release.model.files + (release.bgeModel?.files ?? []) + release.groups.flatMap(\.1)
        for file in allFiles {
            guard file.name.range(of: "^[A-Za-z0-9][A-Za-z0-9_.-]*$", options: .regularExpression) != nil,
                  !file.name.contains(".."), validHash(file.sha256), file.bytes > 0, file.bytes <= 5 * 1024 * 1024 * 1024,
                  file.url.scheme == "https", file.url.host == pin.url.host, file.url.port == pin.url.port,
                  file.url.user == nil, file.url.password == nil, file.url.query == nil, file.url.fragment == nil,
                  file.url.path == "/ios/artifacts/\(file.sha256)/\(file.name)" else {
                throw AssetError.invalid("Unsafe release asset")
            }
            if let compressed = file.compressed {
                guard compressed.encoding == "zlib", validHash(compressed.sha256),
                      compressed.bytes > 0, compressed.bytes < file.bytes,
                      compressed.url.scheme == "https", compressed.url.host == pin.url.host, compressed.url.port == pin.url.port,
                      compressed.url.user == nil, compressed.url.password == nil, compressed.url.query == nil, compressed.url.fragment == nil,
                      compressed.url.path == "/ios/artifacts/\(compressed.sha256)/\(file.name).zlib" else {
                    throw AssetError.invalid("Unsafe compressed release asset")
                }
            }
        }
        return release
    }
    public var totalBytes: Int64 { ([database, rules] + model.files + (bgeModel?.files ?? []) + groups.flatMap(\.1)).reduce(0) { $0 + $1.bytes } }
    public var transferBytes: Int64 { ([database, rules] + model.files + (bgeModel?.files ?? []) + groups.flatMap(\.1)).reduce(0) { $0 + $1.transferBytes } }
}
public enum AssetError: Error, LocalizedError, Sendable {
    case invalid(String)
    case downloadRequired(Int64)
    case diskSpace
    public var errorDescription: String? {
        switch self {
        case .invalid(let message): message
        case .downloadRequired: "Download the exercise library and local AI to get started."
        case .diskSpace: "There is not enough free storage to install this release. Free some space and retry."
        }
    }
}
func validHash(_ value: String) -> Bool { value.range(of: "^[0-9a-f]{64}$", options: .regularExpression) != nil }
func hash(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
func fileHash(_ url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while let data = try handle.read(upToCount: 1_048_576), !data.isEmpty { hasher.update(data: data) }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}
