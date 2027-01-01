import Foundation
import CryptoKit

public struct SignedReleasePointer: Decodable, Sendable {
    public static let origin = "https://workoutbuddy-images.willemsavenue.com"
    public static let channel = URL(string: origin + "/ios/channels/v2/latest.json")!
    public let sequence: Int
    public let pin: ReleasePin
    public let base: String

    public static func verify(_ data: Data, key: Data) throws -> Self {
        struct Envelope: Decodable { let payload, signature: Data }
        let decoder = JSONDecoder()
        let envelope = try decoder.decode(Envelope.self, from: data)
        let publicKey = try Curve25519.Signing.PublicKey(rawRepresentation: key)
        guard publicKey.isValidSignature(envelope.signature, for: envelope.payload) else {
            throw AssetError.invalid("Invalid workout update signature")
        }
        let pointer = try decoder.decode(Self.self, from: envelope.payload)
        let pin = pointer.pin
        guard pointer.sequence > 0, validHash(pointer.base), pin.schemaVersion == 2,
              validHash(pin.sha256), (1..<1_000_000).contains(pin.bytes),
              pin.url.absoluteString == origin + "/ios/releases/\(pin.sha256)/manifest.json" else {
            throw AssetError.invalid("Invalid workout channel")
        }
        return pointer
    }
}

public struct ContentAssets: Sendable {
    public let digest: String
    public let catalog, search, score: URL?
    public let motions: [String: ExerciseMotion]?
    public let workoutDemos: WorkoutDemos?
    public let athlete: AthleteMesh?
    public var changesPlanner: Bool { catalog != nil || search != nil || score != nil }

    public func athlete(for motion: ExerciseMotion, avatar: AthleteAvatar = .male) -> AthleteMesh? {
        // A legacy pack can also display the bundled warm-ups on their own rig.
        guard avatar == .male else { return nil }
        return athlete?.rigVersion == motion.rigVersion ? athlete : nil
    }

    // The MLX loader expects the exact projection names and shapes used in this build.
    private static func layout(_ folder: URL) throws -> [String: Tensor] {
        let data = try Data(contentsOf: folder.appending(path: "adapters.safetensors"))
        let invalid = AssetError.invalid("Invalid adapter layout")
        guard data.count >= 8 else { throw invalid }
        let size = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard size <= 1_048_576, size <= data.count - 8 else { throw invalid }
        let offset = 8 + Int(size)
        let entries = try JSONDecoder().decode([String: Tensor?].self, from: data[8..<offset])
        let tensors = entries.compactMapValues { $0 }
        var end = 0
        for tensor in tensors.values.sorted(by: { ($0.data_offsets.first ?? -1) < ($1.data_offsets.first ?? -1) }) {
            guard tensor.dtype == "F32", tensor.shape.count == 2,
                  tensor.shape.allSatisfy({ (1...65536).contains($0) }),
                  tensor.data_offsets == [end, end + tensor.shape[0] * tensor.shape[1] * 4] else { throw invalid }
            end = tensor.data_offsets[1]
        }
        guard end == data.count - offset else { throw invalid }
        for i in stride(from: offset, to: data.count, by: 4) {
            guard data.withUnsafeBytes({ $0.loadUnaligned(fromByteOffset: i, as: Float.self).isFinite }) else { throw invalid }
        }
        return tensors
    }
    private struct Tensor: Decodable, Equatable {
        let dtype: String
        let shape, data_offsets: [Int]
        static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.dtype == rhs.dtype && lhs.shape == rhs.shape
        }
    }

    public func validateMotionIDs(in catalogIDs: Set<String>) throws {
        let allowed = catalogIDs.union(ExerciseMotion.warmupVariants.values)
        guard Set((motions ?? ExerciseMotion.library).keys).isSubset(of: allowed) else {
            throw AssetError.invalid("Unknown exercise in motion pack")
        }
    }

    public static func validate(_ release: AssetRelease, at directory: URL, bundled: URL?, catalog: CatalogRepository) async throws {
        let content = try ContentAssets(release, at: directory, bundled: bundled)
        try await content.validateMotionIDs(in: catalog.allIDs())
    }

    init(_ release: AssetRelease, at directory: URL, bundled: URL?) throws {
        digest = directory.lastPathComponent
        catalog = release.weeklyCatalog.map { _ in directory.appending(path: "WeeklyCatalog") }
        search = release.searchAdapter.map { _ in directory.appending(path: "Search") }
        score = release.scoreAdapter.map { _ in directory.appending(path: "Score") }
        let invalid = AssetError.invalid("Workout update is incompatible with this build")
        struct Head: Decodable {
            let revision, adapterSHA256, configSHA256: String
            let weights: [Float]
            let bias: Float
            let searchOnly: Bool?
        }
        for folder in [search, score].compactMap({ $0 }) {
            let head = try JSONDecoder().decode(Head.self, from: Data(contentsOf: folder.appending(path: "head.json")))
            let reference = folder == score ? WeeklyAssets.directory.appending(path: "Score") : WeeklyAssets.directory
            guard try Self.layout(folder) == Self.layout(reference),
                  try fileHash(reference.appending(path: "adapter_config.json")) == head.configSHA256,
                  head.revision == release.model.revision, head.weights.count == 1024, head.weights.allSatisfy(\.isFinite),
                  head.bias.isFinite, folder != score || head.searchOnly != true,
                  try fileHash(folder.appending(path: "adapter_config.json")) == head.configSHA256,
                  try fileHash(folder.appending(path: "adapters.safetensors")) == head.adapterSHA256 else { throw invalid }
        }
        struct Index: Decodable {
            let revision, checkpoint, head, catalogVersion, prefix: String
            let files: [String:String]
            let dimensions, length: Int
        }
        func index(_ url: URL) throws -> Index {
            try JSONDecoder().decode(Index.self, from: Data(contentsOf: url.appending(path: "manifest.json")))
        }
        if let catalog {
            let table = try index(catalog)
            guard table.catalogVersion == release.catalog.catalogVersion, table.dimensions == 384, table.length == 256,
                  table.files.count == 7 else { throw invalid }
            for file in release.weeklyCatalog ?? [] where file.name != "manifest.json" {
                guard table.files[file.name] == file.sha256 else { throw invalid }
            }
            if let bundled {
                let frozen = try index(bundled)
                guard table.checkpoint == frozen.checkpoint, table.revision == frozen.revision,
                      table.prefix == frozen.prefix else { throw invalid }
                for key in ["config.json","tokenizer.json","tokenizer_config.json"] {
                    guard table.files[key] == frozen.files[key] else { throw invalid }
                }
            }
        }
        if let folder = catalog ?? bundled {
            guard try index(folder).head == fileHash((search ?? WeeklyAssets.directory).appending(path: "head.json")) else { throw invalid }
        }
        let tracks = directory.appending(path: "Motions")
        athlete = try release.motions?.first { $0.name == "Athlete.bin" }.map {
            let mesh = try AthleteMesh(data: Data(contentsOf: tracks.appending(path: $0.name)))
            for buffer in [mesh.vertices, mesh.normals, mesh.colors, mesh.weights] {
                guard buffer.withUnsafeBytes({ $0.bindMemory(to: Float.self).allSatisfy { abs($0) < 16 } })
                else { throw invalid }
            }
            guard mesh.weights.withUnsafeBytes({ raw in
                raw.bindMemory(to: SIMD4<Float>.self).allSatisfy { $0.min() >= 0 && abs($0.sum() - 1) < 0.001 }
            }) else { throw invalid }
            return mesh
        }
        if release.motions != nil {
            motions = try ExerciseMotion.installed(ExerciseMotion.load(from: tracks), athlete: athlete)
        } else {
            motions = nil
        }
        workoutDemos = motions.map(WorkoutDemos.init)
    }
}
