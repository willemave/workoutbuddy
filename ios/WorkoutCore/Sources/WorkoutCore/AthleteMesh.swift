import Foundation

/// Selectable 3D demonstration athlete sharing the WBAT v2 rig.
public enum AthleteAvatar: String, CaseIterable, Codable, Sendable, Identifiable {
    case male, female
    public var id: String { rawValue }
    public var resourceName: String {
        switch self {
        case .male: "Athlete"
        case .female: "AthleteFemale"
        }
    }
}

/// Packed little-endian arrays shared by SceneKit and offline verification.
public struct AthleteMesh: Sendable {
    public let vertices, normals, colors, weights, bones, indices: Data
    public let rigVersion: AthleteRig.Version

    public init(data: Data) throws {
        let invalid = CocoaError(.fileReadCorruptFile)
        guard data.count >= 16, data.prefix(4) == Data("WBAT".utf8) else { throw invalid }
        func field(_ offset: Int) -> Int {
            data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) }
        }
        let count = field(8), elements = field(12)
        guard let version = AthleteRig.Version(rawValue: field(4)),
              (1...65535).contains(count), elements > 0, elements % 3 == 0,
              data.count == 16 + count * 60 + elements * 2 else { throw invalid }
        rigVersion = version
        var offset = data.startIndex + 16
        func take(_ length: Int) -> Data {
            defer { offset += length }
            return data.subdata(in: offset..<(offset + length))
        }
        vertices = take(count * 12)
        normals = take(count * 12)
        colors = take(count * 12)
        weights = take(count * 16)
        bones = take(count * 8)
        indices = take(elements * 2)
        func valid(_ buffer: Data, below bound: Int) -> Bool {
            buffer.withUnsafeBytes { $0.bindMemory(to: UInt16.self).allSatisfy { $0 < bound } }
        }
        let boneCount = version == .original ? 23 : AthleteRig.bind.count
        guard valid(bones, below: boneCount), valid(indices, below: count) else { throw invalid }
    }
}
