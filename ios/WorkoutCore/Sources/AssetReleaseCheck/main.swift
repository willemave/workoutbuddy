import Foundation
import WorkoutCore

struct Plan: Decodable {
    struct Object: Decodable { let url: URL; let path: String; let bytes: Int64 }
    let pin: ReleasePin
    let manifest: Object
    let objects: [Object]
}
struct StagedTransport: AssetTransport {
    let objects: [URL: Plan.Object]
    func download(_ url: URL, offset: Int64, end: Int64, cellular: Bool) async throws -> AssetResponse {
        guard let object = objects[url], offset >= 0, end < object.bytes else { throw AssetError.invalid("Missing staged asset") }
        let source = try FileHandle(forReadingFrom: URL(fileURLWithPath: object.path))
        defer { try? source.close() }
        try source.seek(toOffset: UInt64(offset))
        guard let bytes = try source.read(upToCount: Int(end - offset + 1)), bytes.count == Int(end - offset + 1) else {
            throw AssetError.invalid("Truncated staged asset")
        }
        let temporary = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try bytes.write(to: temporary)
        return AssetResponse(temporary: temporary, status: 206, contentRange: "bytes \(offset)-\(end)/\(object.bytes)")
    }
}
@main struct AssetReleaseCheck {
    static func main() async {
        do { try await verify() }
        catch {
            FileHandle.standardError.write(Data("Release check failed. \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    private static func verify() async throws {
        guard CommandLine.arguments.count == 3 else { throw AssetError.invalid("Usage: AssetReleaseCheck publication.json validation-directory") }
        let plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
        let root = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
        let objects = Dictionary(plan.objects.map { ($0.url, $0) }, uniquingKeysWith: { first, _ in first })
        let installer = ReleaseInstaller(root: root, transport: StagedTransport(objects: objects))
        let installed = try await installer.install(pin: plan.pin, manifestData: Data(contentsOf: URL(fileURLWithPath: plan.manifest.path)), allowDownload: true) { _ in }
        if plan.pin.schemaVersion == 2 {
            let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../../..").standardizedFileURL
            let bundled = ios.appending(path: "WeeklyAssets/WeeklyCatalog")
            let catalog = try CatalogRepository(url: installed.databaseURL)
            try await ContentAssets.validate(installed.manifest, at: installed.databaseURL.deletingLastPathComponent(),
                                             bundled: bundled, catalog: catalog)
        }
        print("Verified staged release \(plan.pin.sha256): \(installed.manifest.catalog.exerciseCount) exercises, complete model, offline activation.")
        _ = try await installer.install(pin: plan.pin, manifestData: Data(contentsOf: URL(fileURLWithPath: plan.manifest.path)), allowDownload: false) { _ in }
    }
}
