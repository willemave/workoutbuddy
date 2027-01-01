import Foundation
import Synchronization
import zlib

enum MotionStorage: Sendable {
    case original([Float])
    case compressed(MotionSamples)
}

/// A WBMP 2 record is a zlib stream of unsigned Float32 bit differences.
/// Store the byte planes separately so adjacent samples compress together.
final class MotionSamples: Sendable {
    static let stride = 76
    private let compressed: Data
    private let count: Int
    private static let recent = Mutex<[(track: MotionSamples, samples: [Float])]>([])

    init(compressed: Data, count: Int) throws {
        self.compressed = compressed
        self.count = count
        guard let samples = expand(), Self.valid(samples) else { throw CocoaError(.fileReadCorruptFile) }
    }

    static func maximumBytes(_ raw: Int) -> Int { Int(compressBound(UInt(raw))) }

    static func valid(_ samples: [Float]) -> Bool {
        samples.allSatisfy { abs($0) <= 16 }
            && Swift.stride(from: stride - 1, to: samples.count, by: stride).allSatisfy { samples[$0] > 0 }
    }

    // Playback normally uses one clip. Keep the previous few available
    // when a view transitions or a user scrubs between exercises.
    func values() -> [Float] {
        if let hit = Self.recent.withLock({ $0.last { $0.track === self }?.samples }) { return hit }
        guard let samples = expand() else { preconditionFailure("Validated immutable track failed to expand") }
        Self.recent.withLock { cache in
            if cache.count == 4 { cache.removeFirst() }
            cache.append((self, samples))
        }
        return samples
    }

    private func expand() -> [Float]? {
        let words = count * Self.stride
        var bytes = [UInt8](repeating: 0, count: 4 * words)
        var read = UInt(compressed.count)
        var written = UInt(bytes.count)
        let status = compressed.withUnsafeBytes { source in
            uncompress2(&bytes, &written, source.bindMemory(to: UInt8.self).baseAddress, &read)
        }
        guard status == Z_OK, written == bytes.count, read == compressed.count else { return nil }
        var samples = [Float](repeating: 0, count: words)
        var i = 0
        for channel in 0..<Self.stride {
            var bits: UInt32 = 0
            for frame in 0..<count {
                let low = UInt32(bytes[i]) | UInt32(bytes[words + i]) << 8
                let high = UInt32(bytes[2 * words + i]) | UInt32(bytes[3 * words + i]) << 8
                bits &+= low | (high << 16)
                samples[frame * Self.stride + channel] = Float(bitPattern: bits)
                i += 1
            }
        }
        return samples
    }
}
