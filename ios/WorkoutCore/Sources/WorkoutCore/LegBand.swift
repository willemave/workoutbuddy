import Foundation
import simd

/// The two ends of a loop follow the taper of the legs. The spans between
/// them stretch as the legs separate.
public enum LegBand: Sendable {
    case thigh, calf, ankle

    private typealias Point = SIMD3<Float>
    public static let steps = 28
    public static let columns = 2 * (steps + 1)

    // Measured WBAT 2 sections, in metres down the thigh or shin. The
    // upper loop also changes shape as the knee flexes.
    private typealias Section = (length: Float, width: Float, depth: Float, offset: Float,
                                 shift: Float, flatten: Float)
    private var profile: [Section] {
        switch self {
        case .thigh: [
            (0.325, 0.0691, 0.0724, 0.0065, 0.0245, 0.0111),
            (0.303, 0.0699, 0.073, 0.0068, 0.0200, 0.0100),
            (0.281, 0.0715, 0.0751, 0.0066, 0.0082, 0.004)
        ]
        case .calf: [
            (0.133, 0.0606, 0.0617, -0.0145, 0, 0),
            (0.113, 0.0582, 0.0592, -0.0115, 0, 0),
            (0.093, 0.054, 0.054, -0.0055, 0, 0)
        ]
        case .ankle: [
            (0.357, 0.0351, 0.0382, -0.0011, 0, 0),
            (0.347, 0.0356, 0.0393, -0.0015, 0, 0),
            (0.337, 0.0359, 0.0399, -0.002, 0, 0)
        ]
        }
    }

    public static let frameCount = 6

    public static let normals: [SIMD3<Float>] = (0..<columns).map { i in
        // The thigh widens toward the hip. Continue the wrap past a half
        // turn so a diagonal band leaves the leg on its inside surface.
        let extra = Float.pi / 12
        let angle = (Float.pi + 2 * extra) * Float(i % (steps + 1)) / Float(steps) - extra
        let side: Float = i <= steps ? 1 : -1
        return side * Point(sin(angle), 0, cos(angle))
    }

    public func transforms(_ rig: [simd_float4x4]) -> [simd_float4x4] {
        let legs = [14, 5].map { hip in
            if self != .thigh { return (basis: rig[hip + 1], flex: Float.zero) }
            let angle = acos(simd_clamp(simd_dot(rig[hip][1], rig[hip + 1][1]), -1, 1))
            let flex = simd_smoothstep(Float(62), 157, angle * 180 / .pi)
            return (basis: rig[hip], flex: flex)
        }
        var frames = [simd_float4x4]()
        for ring in profile {
            let centers = legs.map { leg in
                leg.basis * SIMD4(0, -ring.length, ring.offset + ring.shift * leg.flex, 1)
            }
            let across = centers[0] - centers[1]
            for (i, leg) in legs.enumerated() {
                let width = ring.width + 0.0008 * leg.flex
                let depth = ring.depth - ring.flatten * leg.flex * leg.flex
                let x = leg.basis[0], z = leg.basis[2]
                // Orient the arc in the direction of tension in unit-circle space.
                let angle = atan2(simd_dot(across, z) / depth, simd_dot(across, x) / width)
                let side = x * (width * cos(angle)) + z * (depth * sin(angle))
                let front = z * (depth * cos(angle)) - x * (width * sin(angle))
                frames.append(simd_float4x4(side, leg.basis[1], front, centers[i]))
            }
        }
        return frames
    }

    public static func points(_ frames: [simd_float4x4]) -> [SIMD3<Float>] {
        (0..<frameCount / 2).flatMap { ring in
            normals.enumerated().map { column, normal in
                let frame = frames[ring * 2 + column / (steps + 1)]
                let p = frame * SIMD4(normal, 1)
                return Point(p.x, p.y, p.z)
            }
        }
    }
}

public extension ExerciseMotion.Prop {
    var legBand: LegBand? {
        switch self {
        case .thighBand, .bandedHipDumbbell: .thigh
        case .calfBand: .calf
        case .ankleBand: .ankle
        default: nil
        }
    }
}
