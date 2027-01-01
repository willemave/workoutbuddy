import Compression
import Foundation

public struct AssetResponse: Sendable {
    public let temporary: URL
    public let status: Int
    public let contentRange: String?
    public init(temporary: URL, status: Int, contentRange: String?) {
        self.temporary = temporary; self.status = status; self.contentRange = contentRange
    }
}
public protocol AssetTransport: Sendable {
    func download(_ url: URL, offset: Int64, end: Int64, cellular: Bool) async throws -> AssetResponse
}
public struct HTTPAssetTransport: AssetTransport {
    public init() {}
    public func download(_ url: URL, offset: Int64, end: Int64, cellular: Bool) async throws -> AssetResponse {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 120)
        request.setValue("bytes=\(offset)-\(end)", forHTTPHeaderField: "Range")
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        request.setValue("WorkoutBuddy-Assets/1.0", forHTTPHeaderField: "User-Agent")
        request.allowsCellularAccess = cellular
        request.allowsExpensiveNetworkAccess = cellular
        let (temporary, response) = try await URLSession.shared.download(for: request)
        guard let http = response as? HTTPURLResponse, http.url?.scheme == "https", http.url?.host == url.host else {
            try? FileManager.default.removeItem(at: temporary)
            throw AssetError.invalid("Unexpected asset server response")
        }
        return AssetResponse(temporary: temporary, status: http.statusCode, contentRange: http.value(forHTTPHeaderField: "Content-Range"))
    }
}

/// Verified files are immutable. Partial files are checkpoints and never passed to SQLite/MLX.
public actor AssetDownloader {
    private let transport: any AssetTransport
    public init(transport: any AssetTransport = HTTPAssetTransport()) { self.transport = transport }
    public func valid(_ file: AssetFile, at url: URL) throws -> Bool {
        guard FileManager.default.fileExists(atPath: url.path) else { return false }
        return try size(url) == file.bytes && fileHash(url) == file.sha256
    }
    public func install(_ file: AssetFile, at url: URL, cellular: Bool, checkpoint: URL? = nil,
                        progress: @Sendable (Int64) async -> Void) async throws {
        if try valid(file, at: url) { await progress(file.transferBytes); return }
        let manager = FileManager.default
        try manager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let partial = checkpoint ?? url.appendingPathExtension("partial")
        if let compressed = file.compressed {
            guard compressed.encoding == "zlib" else {
                throw AssetError.invalid("Unsupported asset compression encoding: \(compressed.encoding)")
            }
            let compressedPartial = partial.appendingPathExtension("zlib")
            try await downloadRaw(url: compressed.url, expectedBytes: compressed.bytes,
                                  expectedSHA256: compressed.sha256, to: compressedPartial,
                                  cellular: cellular, progress: progress)
            try Task.checkCancellation()
            do {
                try decompressZlib(from: compressedPartial, to: partial, maxBytes: file.bytes)
                guard try valid(file, at: partial) else {
                    throw AssetError.invalid("Download checksum failed. Retry to fetch a clean copy.")
                }
            } catch is CancellationError {
                try? manager.removeItem(at: partial)
                throw CancellationError()
            } catch {
                try? manager.removeItem(at: partial)
                try? manager.removeItem(at: compressedPartial)
                throw error
            }
            try? manager.removeItem(at: compressedPartial)
        } else {
            try await downloadRaw(url: file.url, expectedBytes: file.bytes,
                                  expectedSHA256: file.sha256, to: partial,
                                  cellular: cellular, progress: progress)
        }
        try Task.checkCancellation()
        if manager.fileExists(atPath: url.path) { try manager.removeItem(at: url) }
        try manager.moveItem(at: partial, to: url)
    }

    private func downloadRaw(url: URL, expectedBytes: Int64, expectedSHA256: String,
                             to partial: URL, cellular: Bool,
                             progress: @Sendable (Int64) async -> Void) async throws {
        let manager = FileManager.default
        if !manager.fileExists(atPath: partial.path) { try Data().write(to: partial) }
        var offset = try size(partial)
        if offset > expectedBytes { try manager.removeItem(at: partial); try Data().write(to: partial); offset = 0 }
        await progress(offset)
        while offset < expectedBytes {
            try Task.checkCancellation()
            let end = min(offset + 8 * 1024 * 1024 - 1, expectedBytes - 1)
            let response: AssetResponse
            do {
                response = try await transport.download(url, offset: offset, end: end, cellular: cellular)
            } catch let error as URLError where error.code == .cancelled {
                throw CancellationError()
            }
            defer { try? manager.removeItem(at: response.temporary) }
            let count = try size(response.temporary)
            if response.status == 200, offset == 0, count == expectedBytes {
                try manager.removeItem(at: partial)
                try manager.moveItem(at: response.temporary, to: partial)
                offset = count
            } else {
                guard response.status == 206, count == end - offset + 1,
                      response.contentRange == "bytes \(offset)-\(end)/\(expectedBytes)" else {
                    throw AssetError.invalid("The asset host did not return the requested download range. Retry when connected.")
                }
                try Task.checkCancellation()
                let input = try FileHandle(forReadingFrom: response.temporary)
                defer { try? input.close() }
                let output = try FileHandle(forWritingTo: partial)
                defer { try? output.close() }
                try output.seekToEnd()
                while let data = try input.read(upToCount: 1_048_576), !data.isEmpty { try output.write(contentsOf: data) }
                try output.synchronize()
                offset += count
            }
            await progress(offset)
        }
        guard try size(partial) == expectedBytes && fileHash(partial) == expectedSHA256 else {
            try? manager.removeItem(at: partial)
            throw AssetError.invalid("Download checksum failed. Retry to fetch a clean copy.")
        }
    }

    private func decompressZlib(from source: URL, to destination: URL, maxBytes: Int64) throws {
        let manager = FileManager.default
        if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
        try Data().write(to: destination)
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        let output = try FileHandle(forWritingTo: destination)
        defer { try? output.close() }
        var written: Int64 = 0
        var writeFailure: Error?
        let filter = try OutputFilter(.decompress, using: .zlib) { chunk in
            guard writeFailure == nil, let chunk, !chunk.isEmpty else { return }
            written += Int64(chunk.count)
            if written > maxBytes {
                writeFailure = AssetError.invalid("Decompressed asset exceeded expected size.")
                return
            }
            do {
                try output.write(contentsOf: chunk)
            } catch {
                writeFailure = error
            }
        }
        while let data = try input.read(upToCount: 1_048_576), !data.isEmpty {
            try Task.checkCancellation()
            try filter.write(data)
            if let writeFailure { throw writeFailure }
        }
        try filter.finalize()
        if let writeFailure { throw writeFailure }
        try output.synchronize()
    }

    private func size(_ url: URL) throws -> Int64 {
        (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value ?? 0
    }
}
