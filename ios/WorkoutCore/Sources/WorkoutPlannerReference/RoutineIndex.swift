import Accelerate
import CryptoKit
import Foundation
import WorkoutCore

public struct WeeklyIndexIdentity: Codable, Sendable, Equatable {
    public let bankSHA256, weightsSHA256, encoderSHA256: String
}

public enum ReferenceIndexAssets {
    public static var directory: URL { Bundle.module.resourceURL!.appending(path: "Weekly") }
    public static func indexIdentity() throws -> WeeklyIndexIdentity {
        func digest(_ name: String) throws -> String {
            let data = try Data(contentsOf: directory.appending(path: name))
            return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        return try WeeklyIndexIdentity(bankSHA256: digest("routines.json"), weightsSHA256: digest("vectors-v1.bin"),
                                       encoderSHA256: digest("encoder.json"))
    }
    public static func cards() throws -> [RoutineCard] {
        try JSONDecoder().decode([RoutineCard].self, from: Data(contentsOf: directory.appending(path: "routines.json")))
    }
}

/// A corpus-trained latent semantic projection. Query and card vectors share a
/// vocabulary, IDF weighting and quantized projection across Apple platforms.
public actor RoutineIndex {
    public static let shared = RoutineIndex()
    private struct Encoder: Decodable {
        let version, dimension: Int
        let bankSHA256, weightsSHA256: String
        let vocabulary: [String]
    }
    private var lookup: [String: Int] = [:]
    private var projection: [Float] = []
    private var entries: [(RoutineCard, [Float])] = []
    private var dimension = 0

    private func load() throws {
        guard entries.isEmpty else { return }
        let dir = ReferenceIndexAssets.directory
        let encoder = try JSONDecoder().decode(Encoder.self, from: Data(contentsOf: dir.appending(path: "encoder.json")))
        let bank = try Data(contentsOf: dir.appending(path: "routines.json"))
        let cards = try JSONDecoder().decode([RoutineCard].self, from: bank)
        let binary = try Data(contentsOf: dir.appending(path: "vectors-v1.bin"))
        func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
        guard encoder.version == 1, encoder.dimension == 96,
              digest(bank) == encoder.bankSHA256, digest(binary) == encoder.weightsSHA256,
              Set(encoder.vocabulary).count == encoder.vocabulary.count else { throw WorkoutError.invalidProposal }
        let d = encoder.dimension
        let count = encoder.vocabulary.count * d
        guard binary.count == count * 2 + cards.count * d * 4 else { throw WorkoutError.invalidProposal }
        projection = binary.withUnsafeBytes { bytes in
            (0..<count).map { Float(Float16(bitPattern: bytes.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))) }
        }
        entries = binary.withUnsafeBytes { bytes in
            cards.enumerated().map { i, card in
                let offset = count * 2 + i * d * 4
                return (card, (0..<d).map { bytes.loadUnaligned(fromByteOffset: offset + $0 * 4, as: Float.self) })
            }
        }
        dimension = d
        lookup = Dictionary(uniqueKeysWithValues: encoder.vocabulary.enumerated().map { ($0.element, $0.offset) })
    }

    private func vector(_ text: String) -> [Float]? {
        let words = text.lowercased().utf8.split { !(48...57).contains($0) && !(97...122).contains($0) }
            .map { String(decoding: $0, as: UTF8.self) }
        let terms = words + zip(words, words.dropFirst()).map { $0 + " " + $1 }
        let counts = terms.reduce(into: [String: Int]()) { $0[$1, default: 0] += 1 }
        var values = [Float](repeating: 0, count: dimension)
        for term in counts.keys.sorted() {
            guard let row = lookup[term], let count = counts[term] else { continue }
            let weight = 1 + log(Float(count))
            for k in values.indices { values[k] += weight * projection[row * dimension + k] }
        }
        let norm = sqrt(vDSP.dot(values, values))
        guard norm.isFinite, norm > 0 else { return nil }
        return vDSP.divide(values, norm)
    }

    public func search(_ query: String, kind: WorkoutKind, excludingUnavailable available: Set<String>?,
                limit: Int) throws -> [(RoutineCard, Double)] {
        try load()
        guard let q = vector(query) else { return [] }
        return entries.compactMap { card, vec -> (RoutineCard, Double)? in
            guard card.kind == kind, available.map({ ids in card.moves.allSatisfy { ids.contains($0.id) } }) ?? true
            else { return nil }
            return (card, Double(vDSP.dot(q, vec)))
        }.sorted { a, b in a.1 == b.1 ? a.0.id < b.0.id : a.1 > b.1 }.prefix(limit).map { $0 }
    }
}

extension RoutineIndex: WeeklyRoutineSearching {
    public func search(_ query: String, day: SearchDay, context: String, excludingUnavailable available: Set<String>?,
                       limit: Int) throws -> [(RoutineCard, Double)] {
        try search(query, kind: day.kind, excludingUnavailable: available, limit: limit)
    }
}
