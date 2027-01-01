import Foundation

public struct InstalledRelease: Sendable {
    public let manifest: AssetRelease
    public let databaseURL: URL
    public let rules: [String: GenerationRule]
    public let modelDirectory: URL
    public let bgeModelDirectory: URL?

    /// Effective rule set for the running app: merges any release-pinned rules over `WorkoutCore`'s
    /// bundled demo-backed rules so Release builds unlock all bundled 3D exercises without an R2 bump.
    public var effectiveRules: [String: GenerationRule] {
        GenerationRules.effectiveRules(overlay: rules)
    }
}
/// Setup progress for the UI, which words each step. Byte counts cover only files this run downloads; both are 0 while checking.
public struct InstallProgress: Sendable {
    public enum Part: Sendable { case library, onDeviceAI }
    public enum Step: Sendable { case startup, checking(Part), downloading(Part) }
    public let step: Step
    public let downloadedBytes: Int64
    public let totalBytes: Int64
    public init(_ step: Step, downloadedBytes: Int64 = 0, totalBytes: Int64 = 0) {
        self.step = step; self.downloadedBytes = downloadedBytes; self.totalBytes = totalBytes
    }
}
public actor ReleaseInstaller {
    private let root: URL
    private let downloader: AssetDownloader
    private var busy = false
    public init(root: URL, transport: any AssetTransport = HTTPAssetTransport()) {
        self.root = root; self.downloader = AssetDownloader(transport: transport)
    }
    public func install(pin: ReleasePin, manifestData: Data, allowDownload: Bool, cellular: Bool = false,
                        progress: @Sendable @escaping (InstallProgress) async -> Void) async throws -> InstalledRelease {
        guard !busy else { throw AssetError.invalid("An asset installation is already running") }
        busy = true; defer { busy = false }
        let manifest = try AssetRelease.decode(manifestData, pin: pin)
        let manager = FileManager.default
        try manager.createDirectory(at: root, withIntermediateDirectories: true)
        var location = root
        var values = URLResourceValues(); values.isExcludedFromBackup = true
        try location.setResourceValues(values)
        let catalogDirectory = root.appending(path: "Releases/\(pin.sha256)")
        let modelDirectory = root.appending(path: "Models/\(manifest.model.digest!)")
        let bgeModelDirectory = manifest.bgeModel.map { root.appending(path: "Models/BGE-\($0.digest)") }
        var entries: [(AssetFile, URL, InstallProgress.Part)] =
            [(manifest.database, catalogDirectory.appending(path: manifest.database.name), .library),
             (manifest.rules, catalogDirectory.appending(path: manifest.rules.name), .library)]
            + manifest.model.files.map { ($0, modelDirectory.appending(path: $0.name), .onDeviceAI) }
        if let bge = manifest.bgeModel, let bgeModelDirectory {
            for file in bge.files {
                guard let relative = BGEModelManifest.relativePath(for: file.name) else {
                    throw AssetError.invalid("Unexpected BGE embedder file: \(file.name)")
                }
                entries.append((file, bgeModelDirectory.appending(path: relative), .onDeviceAI))
            }
        }
        for (folder, files) in manifest.groups {
            entries += files.map { ($0, catalogDirectory.appending(path: folder).appending(path: $0.name), .library) }
        }
        let databaseURL = catalogDirectory.appending(path: manifest.database.name)
        let rulesURL = catalogDirectory.appending(path: manifest.rules.name)
        let markerURL = modelDirectory.appending(path: "verified")
        let bgeMarkerURL = bgeModelDirectory?.appending(path: "verified")
        let receiptURL = root.appending(path: "installed-release.json")
        func fileStamps() throws -> [FileStamp] {
            try entries.map { file, url, _ in
                let attributes = try manager.attributesOfItem(atPath: url.path)
                guard attributes[.type] as? FileAttributeType == .typeRegular,
                      let size = attributes[.size] as? NSNumber, size.int64Value == file.bytes,
                      let inode = attributes[.systemFileNumber] as? NSNumber,
                      let modified = attributes[.modificationDate] as? Date else {
                    throw AssetError.invalid("Installed asset metadata differs")
                }
                return FileStamp(inode: inode.uint64Value, modified: modified)
            }
        }
        func readRules() throws -> GenerationRules {
            let rules = try JSONDecoder().decode(GenerationRules.self, from: Data(contentsOf: rulesURL))
            guard rules.version == manifest.catalog.rulesVersion, rules.rules.count == manifest.catalog.eligibleCount,
                  Set(rules.rules.map(\.exerciseID)).count == rules.rules.count else {
                throw AssetError.invalid("Generation rules do not match this catalog")
            }
            return rules
        }
        try Task.checkCancellation()
        if let receipt = try? JSONDecoder().decode(Receipt.self, from: Data(contentsOf: receiptURL)),
           receipt.release == pin.sha256, receipt.model == manifest.model.digest,
           receipt.bgeModel == manifest.bgeModel?.digest,
           let saved = receipt.files, (try? fileStamps()) == saved,
           (try? Data(contentsOf: markerURL)) == Data(receipt.model.utf8),
           (manifest.bgeModel == nil || bgeMarkerURL.flatMap({ try? Data(contentsOf: $0) }) == manifest.bgeModel.map({ Data($0.digest.utf8) })),
           let rules = try? readRules() {
            return InstalledRelease(manifest: manifest, databaseURL: databaseURL, rules: rules.byExerciseID,
                                    modelDirectory: modelDirectory, bgeModelDirectory: bgeModelDirectory)
        }
        var missing: [(AssetFile, URL, InstallProgress.Part)] = []
        for (file, destination, part) in entries {
            try Task.checkCancellation()
            await progress(InstallProgress(.checking(part)))
            if try await !downloader.valid(file, at: destination) {
                missing.append((file, destination, part))
            }
        }
        let remaining = missing.reduce(0) { $0 + $1.0.transferBytes }
        if !missing.isEmpty {
            guard allowDownload else { throw AssetError.downloadRequired(remaining) }
            // Peak disk budget: uncompressed outputs + compressed staging + SQLite/CoreML compile headroom.
            let diskNeeded = missing.reduce(Int64(0)) { $0 + $1.0.bytes + ($1.0.compressed?.bytes ?? 0) }
            let compileHeadroom: Int64 = manifest.bgeModel != nil ? 72 * 1024 * 1024 : 0
            let required = diskNeeded + compileHeadroom + 28 * 1024 * 1024
            if let available = try root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage,
               available < required { throw AssetError.diskSpace }
            var finishedBytes: Int64 = 0
            for (file, destination, part) in missing {
                let before = finishedBytes
                try await downloader.install(file, at: destination, cellular: cellular) { bytes in
                    await progress(InstallProgress(.downloading(part), downloadedBytes: before + bytes, totalBytes: remaining))
                }
                finishedBytes += file.transferBytes
            }
        }
        await progress(InstallProgress(.checking(.library)))
        let catalog = try CatalogRepository(url: databaseURL)
        try await catalog.validateIntegrity(expectedCount: manifest.catalog.exerciseCount, version: manifest.catalog.catalogVersion)
        let rules = try readRules()
        guard try await catalog.containsAll(ids: rules.rules.map(\.exerciseID)) else {
            throw AssetError.invalid("Generation rule references a missing exercise")
        }
        try Task.checkCancellation()
        if manifest.schemaVersion == 2 {
            try await ContentAssets.validate(manifest, at: catalogDirectory, bundled: nil, catalog: catalog)
        }
        try Data(manifest.model.digest!.utf8).write(to: modelDirectory.appending(path: "verified"), options: .atomic)
        if let bge = manifest.bgeModel, let bgeMarkerURL {
            try Data(bge.digest.utf8).write(to: bgeMarkerURL, options: .atomic)
        }
        try manifestData.write(to: catalogDirectory.appending(path: "manifest.json"), options: .atomic)
        // Receipt is last. No partially verified release becomes active; personal history is elsewhere.
        let receipt = Receipt(release: pin.sha256, model: manifest.model.digest!, bgeModel: manifest.bgeModel?.digest, files: try fileStamps())
        try JSONEncoder().encode(receipt).write(to: receiptURL, options: .atomic)
        prune("Releases", keeping: [receipt.release])
        var keepModels = [receipt.model]
        if let bgeDigest = receipt.bgeModel { keepModels.append("BGE-\(bgeDigest)") }
        prune("Models", keeping: keepModels)
        return InstalledRelease(manifest: manifest, databaseURL: databaseURL, rules: rules.byExerciseID,
                                modelDirectory: modelDirectory, bgeModelDirectory: bgeModelDirectory)
    }
    private struct FileStamp: Codable, Equatable {
        let inode: UInt64
        let modified: Date
    }
    private struct Receipt: Codable {
        let release: String
        let model: String
        let bgeModel: String?
        let files: [FileStamp]?
    }
    private func prune(_ folder: String, keeping: [String]) {
        // Only our SHA directories are eligible; never traverse history or arbitrary folders.
        let directory = root.appending(path: folder)
        for url in (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [] {
            let name = url.lastPathComponent
            let managed = validHash(name) || (name.hasPrefix("BGE-") && validHash(String(name.dropFirst(4))))
            if managed && !keeping.contains(name) {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }
}

public enum ContentRequest: Sendable {
    case restore, initialMotions, update
}

// Updates never replace the build-pinned database or Qwen installation.
extension ReleaseInstaller {
    public func content(base: Data, bundled: URL, key: Data, cellular: Bool,
                        request: ContentRequest, validate: @Sendable (ContentAssets) async throws -> Void) async throws -> ContentAssets? {
        guard !busy else { throw AssetError.invalid("Already checking workout content") }
        busy = true
        defer { busy = false }
        let active = root.appending(path: "active.json")
        let manager = FileManager.default
        let saved = manager.fileExists(atPath: active.path) ? try Data(contentsOf: active) : nil
        if request == .initialMotions && saved != nil { return nil }
        if request == .restore {
            guard let saved else {
                prune("", keeping: [])
                return nil
            }
            let receipt = try SignedReleasePointer.verify(saved, key: key)
            guard receipt.base == hash(base) else {
                try manager.removeItem(at: active)
                prune("", keeping: [])
                return nil
            }
        }
        func fetch(_ url: URL, limit: Int) async throws -> Data {
            var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
            request.allowsCellularAccess = cellular
            request.allowsExpensiveNetworkAccess = cellular
            let (stream, response) = try await URLSession.shared.bytes(for: request)
            guard response.url == url, (response as? HTTPURLResponse)?.statusCode == 200 else {
                throw AssetError.invalid("Workout channel unavailable")
            }
            var result = Data()
            for try await byte in stream {
                guard result.count < limit else { throw AssetError.invalid("Oversized update") }
                result.append(byte)
            }
            return result
        }
        let envelope: Data
        if request != .restore { envelope = try await fetch(SignedReleasePointer.channel, limit: 8192) }
        else if let saved { envelope = saved }
        else { return nil }
        let result = try await stage(envelope, previous: saved, base: base, bundled: bundled, key: key,
                                    cellular: cellular, request: request, validate: validate)
        if request == .restore { prune("", keeping: [result.digest]) }
        return result
    }

    func stage(_ envelope: Data, previous: Data?, base: Data, bundled: URL, key: Data, cellular: Bool,
               request: ContentRequest, validate: @Sendable (ContentAssets) async throws -> Void) async throws -> ContentAssets {
        let update = request != .restore
        let pointer = try SignedReleasePointer.verify(envelope, key: key)
        let pin = pointer.pin
        guard pointer.base == hash(base) else { throw AssetError.invalid("Update requires a different app build") }
        let old = previous.flatMap { try? SignedReleasePointer.verify($0, key: key) }
        if let old {
            guard pointer.sequence > old.sequence || (pointer.sequence == old.sequence && pin.sha256 == old.pin.sha256)
            else { throw AssetError.invalid("Outdated workout release") }
        }
        let dir = root.appending(path: pin.sha256)
        var activated = false
        defer {
            if update && !activated && old?.pin.sha256 != pin.sha256 {
                try? FileManager.default.removeItem(at: dir)
            }
        }
        let manifest = dir.appending(path: "manifest.json")
        if update {
            let file = AssetFile(name: "manifest.json", url: pin.url, sha256: pin.sha256, bytes: pin.bytes)
            try await downloader.install(file, at: manifest, cellular: cellular) { _ in }
        }
        let data = try Data(contentsOf: manifest)
        let release = try AssetRelease.decode(data, pin: pin)
        if request == .initialMotions {
            guard release.motions != nil, release.groups.count == 1 else {
                throw AssetError.invalid("Use Settings to install a combined workout update")
            }
        }
        let original = try JSONSerialization.jsonObject(with: base) as? NSDictionary
        let candidate = try JSONSerialization.jsonObject(with: data) as? NSDictionary
        for field in ["database","rules","catalog","model"] {
            guard let value = original?[field] as? NSDictionary, value.isEqual(candidate?[field]) else {
                throw AssetError.invalid("Content updates cannot replace base assets")
            }
        }
        if original?["bgeModel"] != nil || candidate?["bgeModel"] != nil {
            guard let originalBGE = original?["bgeModel"] as? NSDictionary,
                  let candidateBGE = candidate?["bgeModel"] as? NSDictionary,
                  originalBGE.isEqual(candidateBGE) else {
                throw AssetError.invalid("Content updates cannot replace base assets")
            }
        }
        for (folder, files) in release.groups {
            for file in files {
                let relative = folder + "/" + file.name
                let url = dir.appending(path: relative)
                if try await downloader.valid(file, at: url) { continue }
                guard update else { throw AssetError.invalid("Installed workout file changed") }
                let space = try root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
                if let available = space.volumeAvailableCapacityForImportantUsage,
                   available < file.bytes + (file.compressed?.bytes ?? 0) {
                    throw AssetError.diskSpace
                }
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                var sources = [URL]()
                if let old { sources.append(root.appending(path: old.pin.sha256).appending(path: relative)) }
                switch folder {
                case "WeeklyCatalog": sources.append(bundled.appending(path: file.name))
                case "Score": sources.append(WeeklyAssets.directory.appending(path: "Score/" + file.name))
                case "Search": sources.append(WeeklyAssets.directory.appending(path: file.name))
                default:
                    let bundle = file.name == "Athlete.bin" ? Bundle.main : Bundle.module
                    if let path = bundle.resourceURL { sources.append(path.appending(path: file.name)) }
                }
                for source in sources where source != url {
                    if try await downloader.valid(file, at: source) {
                        let temporary = dir.appending(path: UUID().uuidString)
                        defer { try? FileManager.default.removeItem(at: temporary) }
                        try FileManager.default.copyItem(at: source, to: temporary)
                        guard rename(temporary.path, url.path) == 0 else {
                            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                        }
                        break
                    }
                }
                let checkpoint = try motionCheckpoint(file)
                try await downloader.install(file, at: url, cellular: cellular, checkpoint: checkpoint) { _ in }
            }
        }
        let assets = try ContentAssets(release, at: dir, bundled: bundled)
        try await validate(assets)
        try Task.checkCancellation()
        if update {
            try envelope.write(to: root.appending(path: "active.json"), options: .atomic)
            prune("Incoming", keeping: [])
        }
        activated = true
        return assets
    }

    // Keep at most one unfinished library separate from active snapshots.
    // Settings and the next launch can resume only the same signed file.
    private func motionCheckpoint(_ file: AssetFile) throws -> URL? {
        guard file.name == "MotionsPack.bin" else { return nil }
        let folder = root.appending(path: "Incoming/\(file.sha256)")
        prune("Incoming", keeping: [file.sha256])
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder.appending(path: "MotionsPack.bin.partial")
    }
}
