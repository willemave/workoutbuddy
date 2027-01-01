import Foundation
import simd

/// The visible end of a 15 m rope looped around a low anchor.
public struct BattleRope: Sendable {
    public typealias Point = SIMD3<Float>
    public static let radius: Float = 0.019
    public static let halfGrip: Float = 0.098
    public static let segments = 56
    public static let spacing: Float = 0.09
    public let hand, axis: Point
    public var butt: Point { hand - Self.halfGrip * axis }
    public private(set) var path: [Point]

    // 11.2 kg over 15 m (Marín et al.). Nominal tension from Dipierro
    // and Valdinoci. Use the long-wave limit c² = T/μ, in SI units.
    private static let speedSquared: Float = 40 / (11.2 / 15)
    fileprivate static let delay = Double(spacing / sqrt(speedSquared))

    fileprivate init?(side: AthletePose.Side, inverted: Bool) {
        guard let thumb = side.gripAxis, simd_length_squared(thumb) > 0.5 else { return nil }
        axis = simd_normalize(Point(thumb)) * (inverted ? -1 : 1)
        hand = Point(side.fingers)
        path = [hand + Self.halfGrip * axis]
        path.reserveCapacity(Self.segments + 1)
    }

    fileprivate mutating func advance(to anchor: Point, past: Point) {
        let distance = Float(path.count) * Self.spacing
        let last = path[path.count - 1]
        // Approximate the drop of the airborne wave by g(s/c)²/2. As the
        // wave reaches the floor it continues horizontally towards the post.
        let drop = 0.5 * 9.80665 * distance * distance / Self.speedSquared
        let x = past.x + (anchor.x - past.x) * (distance / 7.5)
        let y = max(Self.radius, past.y - drop)
        // The stiff end flexes gradually out of the hand.
        let bend = distance * exp(-distance / 0.15)
        let point = SIMD2(x + bend * axis.x, max(Self.radius, y + bend * axis.y))
        var transverse = point - SIMD2(last.x, last.y)
        // Limit the transverse speed to the propagation speed. Keep the
        // segment length fixed even during a hard downward strike.
        let ratio = simd_length_squared(transverse) / (Self.spacing * Self.spacing)
        transverse /= sqrt(sqrt(1 + ratio * ratio))
        let advance = sqrt(max(0, Self.spacing * Self.spacing - simd_length_squared(transverse)))
        path.append(last + Point(transverse.x, transverse.y, anchor.z > 0 ? advance : -advance))
    }
}

extension ExerciseMotion {
    /// Sample the hands at the wave's departure time. This also works when
    /// the user scrubs backwards, pauses or crosses an alternating rep.
    public func battleRopes(at progress: Double, mirrored: Bool = false) -> [BattleRope] {
        guard prop == .battleRopes || prop == .invertedRopes else { return [] }
        let current = pose(at: progress, mirrored: mirrored)
        guard let fixed = current.weight, abs(fixed.z) > 5 else { return [] }
        var ropes = current.sides.compactMap { BattleRope(side: $0, inverted: prop == .invertedRopes) }
        guard ropes.count == 2 else { return [] }
        let anchor = SIMD3<Float>(fixed)
        for sample in 1...BattleRope.segments {
            let phase = progress - Double(sample) * BattleRope.delay / duration
            let cycle = floor(phase)
            let flip = alternating && cycle.truncatingRemainder(dividingBy: 2) != 0
            let past = pose(at: phase - cycle, mirrored: mirrored != flip)
            for i in ropes.indices {
                let hand = past.sides[i]
                guard let thumb = hand.gripAxis else { return [] }
                let grip = SIMD3<Float>(thumb) * (prop == .invertedRopes ? -1 : 1)
                let end = SIMD3<Float>(hand.fingers) + BattleRope.halfGrip * grip
                ropes[i].advance(to: anchor, past: end)
            }
        }
        return ropes
    }
}
