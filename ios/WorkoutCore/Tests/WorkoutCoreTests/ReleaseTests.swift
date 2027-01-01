import Compression
import Foundation
import Testing
@testable import WorkoutCore

private actor TestTransport: AssetTransport {
    let data: [URL: Data]
    var calls: [(URL, Int64)] = []
    var failCall: Int?
    var failError: URLError.Code = .networkConnectionLost
    var badRange = false
    let wholeResponse: Bool
    init(data: [URL: Data], failCall: Int? = nil, failError: URLError.Code = .networkConnectionLost, badRange: Bool = false, wholeResponse: Bool = false) {
        self.data = data; self.failCall = failCall; self.failError = failError; self.badRange = badRange; self.wholeResponse = wholeResponse
    }
    func download(_ url: URL, offset: Int64, end: Int64, cellular: Bool) async throws -> AssetResponse {
        calls.append((url, offset))
        if calls.count == failCall { throw URLError(failError) }
        guard let bytes = data[url] else { throw AssetError.invalid("Unexpected test URL: \(url)") }
        let temporary = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        if wholeResponse {
            try bytes.write(to: temporary)
            return AssetResponse(temporary: temporary, status: 200, contentRange: nil)
        }
        try bytes.subdata(in: Int(offset)..<Int(end + 1)).write(to: temporary)
        return AssetResponse(temporary: temporary, status: 206,
                             contentRange: badRange ? "bytes 0-0/1" : "bytes \(offset)-\(end)/\(bytes.count)")
    }
    func count() -> Int { calls.count }
    func offsets() -> [Int64] { calls.map(\.1) }
    func urls() -> [URL] { calls.map(\.0) }
}
private func temporaryRoot() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}
private func asset(_ name: String, _ data: Data) -> AssetFile {
    AssetFile(name: name, url: URL(string: "https://assets.example/ios/artifacts/\(hash(data))/\(name)")!, sha256: hash(data), bytes: Int64(data.count))
}
private func fixtures(rulesSuffix: String = "", corruptCatalogVersion: Bool = false) throws -> (ReleasePin, Data, [URL: Data]) {
    let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let resources = repo.appending(path: "ios/WorkoutBuddy/Resources")
    let dbData = try Data(contentsOf: resources.appending(path: "exercise_catalog.sqlite"))
    var rules = try JSONDecoder().decode(GenerationRules.self, from: Data(contentsOf: resources.appending(path: "generation_rules.json")))
    rules.version += rulesSuffix
    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
    let rulesData = try encoder.encode(rules)
    var catalog = try JSONDecoder().decode(CatalogManifest.self, from: Data(contentsOf: resources.appending(path: "catalog_manifest.json")))
    catalog.rulesVersion = rules.version; catalog.rulesSHA256 = hash(rulesData)
    if corruptCatalogVersion { catalog.catalogVersion = "unknown" }
    let database = asset("exercise_catalog.sqlite", dbData), rulesFile = asset("generation_rules.json", rulesData)
    var objects = [database.url: dbData, rulesFile.url: rulesData]
    let files = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE", "model.safetensors"].map { name in
        let data = Data(name.utf8), file = asset(name, Data(name.utf8)); objects[file.url] = data; return file
    }
    let model = ModelManifest(id: "test/model", revision: String(repeating: "a", count: 40), digest: String(repeating: "b", count: 64), files: files)
    let release = AssetRelease(schemaVersion: 1, catalog: catalog, database: database, rules: rulesFile, model: model)
    let data = try encoder.encode(release), sha = hash(data)
    return (ReleasePin(schemaVersion: 1, url: URL(string: "https://assets.example/ios/releases/\(sha)/manifest.json")!, sha256: sha, bytes: Int64(data.count)), data, objects)
}

@Test func chunkDownloadResumesAfterInterruptionAndRejectsCorruption() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let bytes = Data(repeating: 42, count: 9 * 1024 * 1024), file = asset("model.safetensors", Data(repeating: 42, count: 9 * 1024 * 1024))
    let transport = TestTransport(data: [file.url: bytes], failCall: 2)
    let downloader = AssetDownloader(transport: transport), destination = root.appending(path: file.name)
    await #expect(throws: URLError.self) { try await downloader.install(file, at: destination, cellular: false) { _ in } }
    #expect(!FileManager.default.fileExists(atPath: destination.path))
    try await downloader.install(file, at: destination, cellular: false) { _ in }
    #expect(await transport.offsets() == [0, 8 * 1024 * 1024, 8 * 1024 * 1024])
    #expect(try await downloader.valid(file, at: destination))
    try Data("bad".utf8).write(to: destination)
    #expect(try await !downloader.valid(file, at: destination))
    try await downloader.install(file, at: destination, cellular: false) { _ in }
    #expect(try await downloader.valid(file, at: destination))
}
@Test func wrongRangesNeverActivateFiles() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let data = Data("bytes".utf8), file = asset("config.json", Data("bytes".utf8))
    let downloader = AssetDownloader(transport: TestTransport(data: [file.url: data], badRange: true))
    await #expect(throws: AssetError.self) { try await downloader.install(file, at: root.appending(path: file.name), cellular: false) { _ in } }
    #expect(!FileManager.default.fileExists(atPath: root.appending(path: file.name).path))
}
@Test func releaseActivationIsCompleteOfflineAndPreservesHistory() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let history = root.appending(path: "history.sqlite"); try Data("personal state".utf8).write(to: history)
    let (pin, manifest, objects) = try fixtures()
    let transport = TestTransport(data: objects), assets = root.appending(path: "Assets")
    let installer = ReleaseInstaller(root: assets, transport: transport)
    await #expect(throws: AssetError.self) { try await installer.install(pin: pin, manifestData: manifest, allowDownload: false) { _ in } }
    #expect(await transport.count() == 0)
    let installed = try await installer.install(pin: pin, manifestData: manifest, allowDownload: true) { _ in }
    #expect(FileManager.default.fileExists(atPath: installed.modelDirectory.appending(path: "verified").path))
    let calls = await transport.count()
    _ = try await installer.install(pin: pin, manifestData: manifest, allowDownload: false) { _ in Issue.record("Warm launch unexpectedly ran full verification") }
    #expect(await transport.count() == calls)
    #expect(try Data(contentsOf: history) == Data("personal state".utf8))
    let receipt = try Data(contentsOf: assets.appending(path: "installed-release.json"))
    // A same-size replacement invalidates the warm receipt, even when the pin still matches.
    let weights = installed.modelDirectory.appending(path: "model.safetensors")
    let original = try Data(contentsOf: weights)
    try Data(repeating: 0, count: original.count).write(to: weights, options: .atomic)
    await #expect(throws: AssetError.self) { try await installer.install(pin: pin, manifestData: manifest, allowDownload: false) { _ in } }
    try original.write(to: weights, options: .atomic)
    let (badPin, badManifest, _) = try fixtures(corruptCatalogVersion: true)
    await #expect(throws: WorkoutError.self) { try await installer.install(pin: badPin, manifestData: badManifest, allowDownload: true) { _ in } }
    #expect(try Data(contentsOf: assets.appending(path: "installed-release.json")) == receipt)
}
@Test func catalogOnlyUpgradeReusesModelWithoutNetwork() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let (pin, manifest, objects) = try fixtures()
    let (nextPin, nextManifest, nextObjects) = try fixtures(rulesSuffix: ".next")
    let transport = TestTransport(data: objects.merging(nextObjects) { _, new in new })
    let installer = ReleaseInstaller(root: root, transport: transport)
    let first = try await installer.install(pin: pin, manifestData: manifest, allowDownload: true) { _ in }
    let calls = await transport.count()
    let next = try await installer.install(pin: nextPin, manifestData: nextManifest, allowDownload: true) { _ in }
    #expect(first.modelDirectory == next.modelDirectory)
    #expect(!FileManager.default.fileExists(atPath: first.databaseURL.path))
    #expect(FileManager.default.fileExists(atPath: next.databaseURL.path))
    let requested = await transport.urls().dropFirst(calls)
    #expect(Set(requested) == Set([next.manifest.database.url, next.manifest.rules.url]))
}
@Test func badReleasePinIsRejectedBeforeNetwork() throws {
    let (pin, manifest, _) = try fixtures()
    var data = manifest; data.append(0)
    #expect(throws: AssetError.self) { try AssetRelease.decode(data, pin: pin) }
}

@Test func corruptRemoteBytesAreDiscardedWithoutActivation() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let file = asset("config.json", Data("good".utf8)), destination = root.appending(path: "config.json")
    let downloader = AssetDownloader(transport: TestTransport(data: [file.url: Data("evil".utf8)]))
    await #expect(throws: AssetError.self) { try await downloader.install(file, at: destination, cellular: false) { _ in } }
    #expect(!FileManager.default.fileExists(atPath: destination.path))
    #expect(!FileManager.default.fileExists(atPath: destination.appendingPathExtension("partial").path))
}


@Test func fullResponseWorksOnlyAtOffsetZero() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let data = Data(repeating: 7, count: 9 * 1024 * 1024), file = asset("model.safetensors", Data(repeating: 7, count: 9 * 1024 * 1024))
    let whole = AssetDownloader(transport: TestTransport(data: [file.url: data], wholeResponse: true))
    let fresh = root.appending(path: "fresh/model.safetensors")
    try await whole.install(file, at: fresh, cellular: false) { _ in }
    #expect(try await whole.valid(file, at: fresh))
    let resumed = root.appending(path: "resumed/model.safetensors")
    let partial = AssetDownloader(transport: TestTransport(data: [file.url: data], failCall: 2))
    await #expect(throws: URLError.self) { try await partial.install(file, at: resumed, cellular: false) { _ in } }
    await #expect(throws: AssetError.self) { try await whole.install(file, at: resumed, cellular: false) { _ in } }
    #expect(!FileManager.default.fileExists(atPath: resumed.path))
}

@Test func cancelledTransportMapsToCancellationErrorAndPreservesPartial() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    let bytes = Data(repeating: 9, count: 9 * 1024 * 1024), file = asset("model.safetensors", Data(repeating: 9, count: 9 * 1024 * 1024))
    let transport = TestTransport(data: [file.url: bytes], failCall: 2, failError: .cancelled)
    let downloader = AssetDownloader(transport: transport), destination = root.appending(path: file.name)
    await #expect(throws: CancellationError.self) { try await downloader.install(file, at: destination, cellular: false) { _ in } }
    #expect(FileManager.default.fileExists(atPath: destination.appendingPathExtension("partial").path))
    try await downloader.install(file, at: destination, cellular: false) { _ in }
    #expect(await transport.offsets() == [0, 8 * 1024 * 1024, 8 * 1024 * 1024])
    #expect(try await downloader.valid(file, at: destination))
}

import CryptoKit

@Test(arguments: [ContentRequest.initialMotions, .update])
func signedContentActivationAndRollback(request: ContentRequest) async throws {
    let root = try temporaryRoot()
    defer { try? FileManager.default.removeItem(at: root) }
    let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../../..").standardizedFileURL
    let bundled = ios.appending(path: "WeeklyAssets/WeeklyCatalog")
    let base = try Data(contentsOf: ios.appending(path: "WorkoutBuddy/Resources/release_manifest.json"))
    let origin = SignedReleasePointer.origin
    let signer = Curve25519.Signing.PrivateKey()
    let key = signer.publicKey.rawRepresentation
    func fixture(sequence: Int, mismatch: Bool = false, motionsOnly: Bool = false) throws -> (Data, [URL:Data]) {
        var manifest = try #require(JSONSerialization.jsonObject(with: base) as? [String:Any])
        manifest["schemaVersion"] = 2
        var objects = [URL:Data]()
        func file(_ url: URL) throws -> [String:Any] {
            var data = try Data(contentsOf: url)
            let name = url.lastPathComponent
            if motionsOnly && name == "MotionsPack.bin" {
                // Force a second range request without changing any exercise.
                let length = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) }
                let padding: UInt32 = 8 << 20
                var padded = (length + padding).littleEndian
                data.removeLast(32)
                data.replaceSubrange(8..<12, with: withUnsafeBytes(of: &padded) { Data($0) })
                data.insert(contentsOf: Data(repeating: 32, count: Int(padding)), at: 12)
                data += Data(SHA256.hash(data: data))
            }
            if mismatch && name == "manifest.json" {
                var metadata = try #require(JSONSerialization.jsonObject(with: data) as? [String:Any])
                metadata["revision"] = "other"
                data = try JSONSerialization.data(withJSONObject: metadata)
            }
            let remote = URL(string: origin + "/ios/artifacts/\(hash(data))/\(name)")!
            objects[remote] = data
            return ["name": name, "url": remote.absoluteString, "sha256": hash(data), "bytes": data.count]
        }
        manifest["weeklyCatalog"] = try ["exercise.bin","source.bin","exercise.json","source.json","manifest.json","config.json","tokenizer.json","tokenizer_config.json"].map { try file(bundled.appending(path: $0)) }
        let weights = WeeklyAssets.directory
        for (role, dir) in [("searchAdapter", weights), ("scoreAdapter",weights.appending(path:"Score"))] {
            manifest[role] = try ["head.json","adapters.safetensors","adapter_config.json"].map { try file(dir.appending(path:$0)) }
        }
        let pack = try file(ios.appending(path:"WorkoutCore/Sources/WorkoutCore/Resources/MotionsPack.bin"))
        let athlete = try file(ios.appending(path:"WorkoutBuddy/Resources/Athlete.bin"))
        manifest["motions"] = motionsOnly ? [pack] : [pack, athlete]
        if motionsOnly {
            for role in ["weeklyCatalog", "searchAdapter", "scoreAdapter"] {
                manifest.removeValue(forKey: role)
            }
        }
        let data = try JSONSerialization.data(withJSONObject: manifest, options: .sortedKeys)
        let url = URL(string: origin + "/ios/releases/\(hash(data))/manifest.json")!
        objects[url] = data
        let pin: [String:Any] = ["url":url.absoluteString,"schemaVersion":2,"bytes":data.count,"sha256":hash(data)]
        let payload = try JSONSerialization.data(withJSONObject: ["pin":pin, "sequence":sequence, "base":hash(base)])
        let signed = try JSONEncoder().encode(["payload":payload,"signature":signer.signature(for:payload)])
        return (signed, objects)
    }
    let (signed, objects) = try fixture(sequence: 3)
    let transport = TestTransport(data: objects)
    let installer = ReleaseInstaller(root: root, transport: transport)
    func stage(_ envelope: Data, _ previous: Data?, _ service: ReleaseInstaller) async throws -> ContentAssets {
        try await service.stage(envelope, previous: previous, base: base, bundled: bundled, key: key,
                                cellular: false, request: .update) { _ in }
    }
    let receipt = root.appending(path: "active.json")
    await #expect(throws: AssetError.self) {
        try await installer.stage(signed, previous: nil, base: base, bundled: bundled, key: key,
                                  cellular: false, request: .initialMotions) { _ in }
    }
    #expect(!FileManager.default.fileExists(atPath: receipt.path))
    #expect(await transport.count() == 1)

    let (motionEnvelope, motionFiles) = try fixture(sequence: 1, motionsOnly: true)
    let interrupted = TestTransport(data: motionFiles, failCall: 3)
    let partial = ReleaseInstaller(root: root, transport: interrupted)
    await #expect(throws: URLError.self) {
        try await partial.stage(motionEnvelope, previous: nil, base: base, bundled: bundled,
                                key: key, cellular: false, request: request) { _ in }
    }
    let next = TestTransport(data: motionFiles)
    let motionService = ReleaseInstaller(root: root, transport: next)
    let inactive = try await motionService.content(base: base, bundled: bundled, key: key,
                                                   cellular: false, request: .restore) { _ in }
    #expect(inactive == nil)
    let first = try await motionService.stage(motionEnvelope, previous: nil, base: base, bundled: bundled,
                                              key: key, cellular: false, request: request) { _ in }
    #expect(first.motions?["spider-curl"] != nil)
    #expect(!first.changesPlanner)
    let pack = try #require(motionFiles.first { $0.key.lastPathComponent == "MotionsPack.bin" })
    let remaining = stride(from: 8 << 20, to: Int64(pack.value.count), by: 8 << 20)
    #expect(await next.offsets() == [0] + remaining)
    #expect(throws: AssetError.self) { try first.validateMotionIDs(in: []) }
    let reopened = ReleaseInstaller(root: root, transport: TestTransport(data: [:]))
    let restored = try await reopened.content(base: base, bundled: bundled, key: key,
                                               cellular: false, request: .restore) { _ in }
    #expect(restored?.digest == first.digest)
    let skipped = try await reopened.content(base: base, bundled: bundled, key: key,
                                              cellular: false, request: .initialMotions) { _ in }
    #expect(skipped == nil)
    #expect(try Data(contentsOf: receipt) == motionEnvelope)
    let result = try await stage(signed, motionEnvelope, installer)
    #expect(result.motions?["burpee"] != nil && result.athlete != nil)
    #expect(result.catalog != nil && result.score != nil && result.search != nil)
    let calls = await transport.count()
    #expect(calls == 3)
    _ = try await stage(signed, signed, installer)
    #expect(await transport.count() == calls)
    let offline = try await installer.content(base: base, bundled: bundled, key: key, cellular: false, request: .restore) { _ in }
    #expect(offline?.digest == result.digest)
    _ = try await stage(signed, Data("broken receipt".utf8), installer)
    let earlier = try fixture(sequence: 2).0
    await #expect(throws: AssetError.self) { try await stage(earlier, signed, installer) }
    var tampered = try JSONDecoder().decode([String:Data].self, from: signed)
    tampered["payload"]?.append(32)
    #expect(throws: AssetError.self) { try SignedReleasePointer.verify(JSONEncoder().encode(tampered), key: key) }
    let (wrong, files) = try fixture(sequence: 4, mismatch: true)
    let changed = try #require(files.keys.first { $0.path.contains("/artifacts/") && $0.lastPathComponent == "manifest.json" })
    var corrupt = files
    corrupt[changed] = Data(repeating: 0, count: files[changed]!.count)
    for candidate in [corrupt, files] {
        let service = ReleaseInstaller(root: root, transport: TestTransport(data: candidate))
        await #expect(throws: AssetError.self) { try await stage(wrong, signed, service) }
        #expect(try Data(contentsOf: root.appending(path:"active.json")) == signed)
    }
    try Data().write(to: result.search!.appending(path:"head.json"))
    await #expect(throws: AssetError.self) {
        try await installer.content(base: base, bundled: bundled, key: key, cellular: false, request: .restore) { _ in }
    }
    let upgraded = try await installer.content(base: base + Data([32]), bundled: bundled,
        key: key, cellular: false, request: .restore) { _ in }
    #expect(upgraded == nil)
    #expect(!FileManager.default.fileExists(atPath: root.appending(path: "active.json").path))
    #expect(!FileManager.default.fileExists(atPath: root.appending(path: result.digest).path))
    let initial = ReleaseInstaller(root: root, transport: TestTransport(data: corrupt))
    await #expect(throws: AssetError.self) { try await stage(wrong, nil, initial) }
    let failed = try SignedReleasePointer.verify(wrong, key: key)
    #expect(!FileManager.default.fileExists(atPath: root.appending(path: failed.pin.sha256).path))
    #expect(ExerciseMotion.library["burpee"] != nil)
}

private func compressZlib(_ raw: Data) throws -> Data {
    var out = Data()
    let filter = try OutputFilter(.compress, using: .zlib) { chunk in
        if let chunk { out.append(chunk) }
    }
    try filter.write(raw)
    try filter.finalize()
    return out
}

@Test func compressedDownloadTransfersZlibResumesAndRejectsCorruption() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    // Highly compressible payload with varied structure so raw deflate shrinks drastically
    let raw = Data((0..<120_000).map { UInt8(($0 / 13) & 0x7f) })
    let compressedData = try compressZlib(raw)
    #expect(compressedData.count < raw.count / 4)
    let rawURL = URL(string: "https://assets.example/ios/artifacts/\(hash(raw))/tokenizer.json")!
    let compURL = URL(string: "https://assets.example/ios/artifacts/\(hash(compressedData))/tokenizer.json.zlib")!
    let comp = CompressedAsset(encoding: "zlib", url: compURL, sha256: hash(compressedData), bytes: Int64(compressedData.count))
    let file = AssetFile(name: "tokenizer.json", url: rawURL, sha256: hash(raw), bytes: Int64(raw.count), compressed: comp)
    #expect(file.transferBytes == Int64(compressedData.count))

    // Transport ONLY serves the compressed URL; fetching the raw URL would throw!
    let transport = TestTransport(data: [compURL: compressedData])
    let downloader = AssetDownloader(transport: transport)
    let destination = root.appending(path: "tokenizer.json")
    try await downloader.install(file, at: destination, cellular: false) { _ in }
    #expect(await transport.urls() == [compURL])
    #expect(try Data(contentsOf: destination) == raw)
    #expect(try await downloader.valid(file, at: destination))
    #expect(!FileManager.default.fileExists(atPath: destination.appendingPathExtension("partial.zlib").path))

    // Corrupt compressed stream fails cleanly and leaves no activated file.
    var tampered = compressedData
    tampered[tampered.count / 2] ^= 0xff
    let badComp = CompressedAsset(encoding: "zlib", url: URL(string: "https://assets.example/ios/artifacts/\(hash(tampered))/tokenizer.json.zlib")!, sha256: hash(tampered), bytes: Int64(tampered.count))
    let badFile = AssetFile(name: "tokenizer.json", url: rawURL, sha256: hash(raw), bytes: Int64(raw.count), compressed: badComp)
    let badDest = root.appending(path: "bad.json")
    await #expect(throws: Error.self) {
        try await AssetDownloader(transport: TestTransport(data: [badComp.url: tampered])).install(badFile, at: badDest, cellular: false) { _ in }
    }
    #expect(!FileManager.default.fileExists(atPath: badDest.path))

    // Zip-bomb / oversized decompressed stream fails fast before writing full output.
    let bigRaw = Data(repeating: 65, count: raw.count + 4096)
    let bigCompData = try compressZlib(bigRaw)
    let bombComp = CompressedAsset(encoding: "zlib", url: URL(string: "https://assets.example/ios/artifacts/\(hash(bigCompData))/tokenizer.json.zlib")!, sha256: hash(bigCompData), bytes: Int64(bigCompData.count))
    let bombFile = AssetFile(name: "tokenizer.json", url: rawURL, sha256: hash(raw), bytes: Int64(raw.count), compressed: bombComp)
    let bombDest = root.appending(path: "bomb.json")
    await #expect(throws: AssetError.self) {
        try await AssetDownloader(transport: TestTransport(data: [bombComp.url: bigCompData])).install(bombFile, at: bombDest, cellular: false) { _ in }
    }
    #expect(!FileManager.default.fileExists(atPath: bombDest.path))
}

@Test func bgeModelInstallsToModelsDirectoryAndSurvivesCatalogOnlyUpgrade() async throws {
    let root = try temporaryRoot(); defer { try? FileManager.default.removeItem(at: root) }
    func buildFixture(rulesSuffix: String) throws -> (ReleasePin, Data, [URL: Data]) {
        let (pin, baseData, baseObjects) = try fixtures(rulesSuffix: rulesSuffix)
        var release = try AssetRelease.decode(baseData, pin: pin)
        var objects = baseObjects
        var bgeFiles: [AssetFile] = []
        for (name, payload) in [
            ("Manifest.json", Data("{\"fileFormatVersion\":\"1.0.0\"}".utf8)),
            ("model.mlmodel", Data(repeating: 11, count: 16_384)),
            ("weight.bin", Data(repeating: 22, count: 32_768)),
        ] {
            let rawFile = asset(name, payload)
            let compBytes = try compressZlib(payload)
            let compURL = URL(string: "https://assets.example/ios/artifacts/\(hash(compBytes))/\(name).zlib")!
            let comp = compBytes.count < payload.count ? CompressedAsset(encoding: "zlib", url: compURL, sha256: hash(compBytes), bytes: Int64(compBytes.count)) : nil
            if let comp { objects[comp.url] = compBytes } else { objects[rawFile.url] = payload }
            bgeFiles.append(AssetFile(name: name, url: rawFile.url, sha256: rawFile.sha256, bytes: rawFile.bytes, compressed: comp))
        }
        release.bgeModel = BGEModelManifest(
            revision: String(repeating: "c", count: 40),
            checkpoint: String(repeating: "d", count: 64),
            digest: String(repeating: "e", count: 64),
            files: bgeFiles
        )
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(release), sha = hash(data)
        let newPin = ReleasePin(schemaVersion: 1, url: URL(string: "https://assets.example/ios/releases/\(sha)/manifest.json")!, sha256: sha, bytes: Int64(data.count))
        return (newPin, data, objects)
    }

    let (pin1, data1, obj1) = try buildFixture(rulesSuffix: "")
    let (pin2, data2, obj2) = try buildFixture(rulesSuffix: ".v2")
    let transport = TestTransport(data: obj1.merging(obj2) { _, new in new })
    let installer = ReleaseInstaller(root: root, transport: transport)

    let first = try await installer.install(pin: pin1, manifestData: data1, allowDownload: true) { _ in }
    let bgeDir = try #require(first.bgeModelDirectory)
    #expect(FileManager.default.fileExists(atPath: bgeDir.appending(path: "verified").path))
    #expect(FileManager.default.fileExists(atPath: bgeDir.appending(path: "WorkoutBGE.mlpackage/Manifest.json").path))
    #expect(FileManager.default.fileExists(atPath: bgeDir.appending(path: "WorkoutBGE.mlpackage/Data/com.apple.CoreML/model.mlmodel").path))
    #expect(FileManager.default.fileExists(atPath: bgeDir.appending(path: "WorkoutBGE.mlpackage/Data/com.apple.CoreML/weights/weight.bin").path))

    // Warm offline launch uses receipt with zero network calls.
    let callsAfterFirst = await transport.count()
    _ = try await installer.install(pin: pin1, manifestData: data1, allowDownload: false) { _ in Issue.record("Unexpected warm verification") }
    #expect(await transport.count() == callsAfterFirst)

    // Catalog-only upgrade reuses BOTH Qwen and BGE without re-downloading either model!
    let next = try await installer.install(pin: pin2, manifestData: data2, allowDownload: true) { _ in }
    #expect(next.bgeModelDirectory == bgeDir)
    #expect(next.modelDirectory == first.modelDirectory)
    let upgradeURLs = Set(await transport.urls().dropFirst(callsAfterFirst))
    #expect(upgradeURLs == Set([next.manifest.database.url, next.manifest.rules.url]))
}

@Test func anonymousFeedbackContract() throws {
    let data = try FeedbackExporter.encode([
        .init(kind: .strength, rejected: "push-up", replacement: "floor-press"),
        .init(kind: .hiit, rejected: "jump-squat", replacement: "step-jack"),
        .init(kind: .strength, rejected: "private text", replacement: "push-up"),
        .init(kind: .strength, rejected: "floor-press", replacement: "floor-press")
    ], excluded: ["jump-squat"], catalog: ["push-up","floor-press","jump-squat","step-jack"])
    #expect(String(decoding: data, as: UTF8.self) == #"{"corrections":[{"action":"swap","kind":"strength","rejected":"push-up","replacement":"floor-press"},{"action":"exclude","kind":"hiit","rejected":"jump-squat","replacement":"step-jack"}],"schemaVersion":1}"#)
    if let path = ProcessInfo.processInfo.environment["FEEDBACK_FIXTURE"] {
        let envelope = try #require(ProcessInfo.processInfo.environment["POINTER_FIXTURE"])
        let key = try #require(Data(base64Encoded: ProcessInfo.processInfo.environment["POINTER_PUBLIC"] ?? ""))
        let pointer = try SignedReleasePointer.verify(Data(envelope.utf8), key: key)
        #expect(pointer.sequence == 7)
        try data.write(to: URL(fileURLWithPath: path), options: .withoutOverwriting)
    }
}
