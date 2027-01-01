import Foundation
import simd

#if !MOTION_CHECK
/// Workout tracks in the current pack. Warm-up variants have separate playback rules.
public struct WorkoutDemos: Sendable, Equatable {
    struct Track: Sendable, Equatable {
        let equipment: [String]
        let exclusionTags: Set<String>
        let paired: Bool

        init(_ motion: ExerciseMotion) {
            equipment = motion.demoEquipment
            paired = motion.usesPair
            var tags: Set<String> = motion.surface == .mat ? ["floor-work"] : []
            // One ID can mean a standing lift in the catalog and a kneeling one in the demo.
            // At the authored stops, joint centres sit above the planted skin or clothing.
            for stop in motion.stops {
                let pose = motion.pose(at: stop)
                if Self.isAirborne(pose) { tags.insert("impact") }
                for side in pose.sides {
                    if side.knee.y <= 0.065 && side.hip.y > 0.15 {
                        tags.formUnion(["kneeling", "knee-flexion", "floor-work"])
                    }
                    if min(side.hip.y, side.shoulder.y) <= 0.135 || min(side.elbow.y, side.wrist.y) <= 0.05 {
                        tags.insert("floor-work")
                    }
                    // A forearm plank rests the elbow on the mat too.
                    if max(side.wrist.y, side.fingers.y) <= 0.05 && side.elbow.y - side.wrist.y > 0.10 {
                        tags.insert("wrist-loading")
                    }
                }
            }
            exclusionTags = tags
        }

        private static func isAirborne(_ pose: AthletePose) -> Bool {
            switch pose.surface {
            case .floor, .mat, .step, .box, .tallBox: break
            default: return false
            }
            // The shoe landmarks sit 80 and 36 mm above a flat tread. Require both
            // soles to clear the floor and any step by 2 cm, with no other support.
            let platform = Double(pose.surface.platformSize?.y ?? 0)
            return pose.sides.allSatisfy { side in
                let sole = min(side.ankle.y - 0.080, side.toe.y - 0.036)
                return sole > 0.02 && abs(sole - platform) > 0.02 &&
                    min(side.knee.y, side.hip.y, side.shoulder.y, side.elbow.y, side.wrist.y, side.fingers.y) > 0.15
            }
        }
    }

    public static let bundled = WorkoutDemos(ExerciseMotion.library)
    let tracks: [String: Track]
    let prepTracks: [String: Track]
    public var count: Int { tracks.count }

    public init(_ motions: [String: ExerciseMotion]) {
        let baseTracks = motions.compactMapValues { $0.warmupOnly ? nil : Track($0) }
        tracks = baseTracks
        var prep = baseTracks
        for (id, alias) in ExerciseMotion.warmupVariants {
            if let motion = motions[alias] {
                prep[id] = Track(motion)
            }
        }
        prepTracks = prep
    }

    /// Mirror the actual 3D demo equipment and exclusion tags of warm-up tracks before WarmupGenerator runs.
    public func preparationPreferences(for preferences: TrainingPreferences) -> TrainingPreferences {
        var next = preferences
        // "Support rail" represents a wall or chair for balance cues, not gym gear in user preferences.
        let available = next.equipment.union(["Bodyweight", "Support rail"])
        for (key, track) in prepTracks {
            let demoGear = track.equipment.map(RoutineCardMetadata.equipmentName)
            if !available.isSuperset(of: demoGear)
                || !next.excludedTags.isDisjoint(with: track.exclusionTags)
                || (next.lowImpactOnly && track.exclusionTags.contains("impact")) {
                next.excludedExerciseIDs.insert(key)
            }
        }
        return next
    }

    /// Exercises with a demo in the current pack.
    public var exerciseIDs: Set<String> { Set(tracks.keys) }

    /// Keep the plan, timer and weight logger on the same variant as the player.
    public func exercise(_ source: Exercise) throws -> Exercise {
        guard let track = tracks[source.id] else { throw WorkoutError.noCandidates }
        var exercise = source
        exercise.equipment = track.equipment
        return exercise
    }

    public func availableIDs(for equipment: Set<String>, excluding tags: Set<String> = [],
                             lowImpactOnly: Bool = false) -> Set<String> {
        let allowed = equipment.union(["Bodyweight"])
        let excluded = lowImpactOnly ? tags.union(["impact"]) : tags
        return Set(tracks.compactMap { id, track in
            guard track.exclusionTags.isDisjoint(with: excluded),
                  track.equipment.allSatisfy({ allowed.contains(RoutineCardMetadata.equipmentName($0)) }) else { return nil }
            return id
        })
    }
}
#endif

extension ExerciseMotion.Surface {
    public var chairBack: (center: SIMD3<Float>, size: SIMD3<Float>)? {
        guard self == .chair else { return nil }
        return ([0, 0.746, -0.208], [0.45, 0.24, 0.046])
    }

    /// Centred on the floor origin. The rendered tread and the collision
    /// volume must meet at the same height.
    public var platformSize: SIMD3<Float>? {
        switch self {
        case .step: [0.92, 0.18, 0.432]
        case .box: [0.61, 0.30, 0.50]
        case .tallBox: [0.54, 0.45, 0.45]
        case .chair: [0.47, 0.44, 0.43]
        case .crossBench: ExerciseMotion.Bench.flat.crossSize
        default: nil
        }
    }
}

extension ExerciseMotion {
    /// Equipment visible in this demo. A catalog entry can also describe other variants.
    public var demoEquipment: [String] {
        var gear: [String] = switch prop {
        case .none: []
        case .single, .freeDumbbell, .hipDumbbell, .pair, .shared, .shortBar, .chopTrace: ["Dumbbell"]
        case .bandedHipDumbbell: ["Dumbbell", "Resistance Band"]
        case .bell, .rack, .turnover, .hanging, .swing, .horns: ["Kettlebell"]
        case .straps, .palmStraps, .heelStraps, .toeStraps, .rearCradle: ["TRX"]
        case .medicineBall, .freeMedicineBall, .rollingBall: ["Medicine Ball"]
        case .slamBall: ["Slam Ball"]
        case .thighBand, .calfBand, .ankleBand, .resistanceTube, .splitTube, .handBand: ["Resistance Band"]
        case .barbell: ["Barbell"]
        case .battleRopes, .invertedRopes: ["Battle Ropes"]
        case .jumpRope: ["Jump Rope"]
        }
        switch surface {
        case .floor, .mat:
            if gear.isEmpty { gear.append("Bodyweight") }
            if surface == .mat { gear.append("Mat") }
        case .bench, .incline, .reclined, .crossBench, .sealBench, .declineBench, .feetUpBoard, .headUpBoard:
            gear.append("Bench")
        case .step: gear.append("Step")
        case .box, .tallBox: gear.append("Box")
        case .chair: gear.append("Chair")
        case .wall: gear.append("Wall")
        case .pullUpBar: gear.append("Pull-up Bar")
        case .bike: gear.append("Bike")
        case .airBike: gear.append("Air Bike")
        case .rower: gear.append("Rower")
        }
        if supported { gear.append("Support rail") }
        return gear
    }

    public enum JumpRope {
        public static let gripX: Float = 0.351
        public static let halfGrip: Float = 0.09
        public static let gripRadius: Float = 0.016
        public static let radius: Float = 0.00425

        // Steady rotating string, neglecting air drag and the weight of the cord.
        // Integrate dx/dθ at midpoints with r = depth cos θ. Tension is chosen
        // so the 2.455 m cord meets the handles 882 mm apart.
        public static let path: [SIMD3<Float>] = {
            let depth: Float = 1.09
            let k: Float = 4.13778
            let step = Float.pi / 80
            var x: Float = 0
            var half = [SIMD3<Float>]()
            for i in 1...40 {
                let angle = Float(i) * step
                let sine = sin(angle - step / 2)
                x += depth * step / sqrt(k * (2 + k * sine * sine))
                half.append([x, depth * cos(angle), 0])
            }
            let left = half.reversed().map { SIMD3<Float>(-$0.x, $0.y, 0) }
            return left + [[0, depth, 0]] + half
        }()
    }

    public func jumpRopeTransform(for pose: AthletePose) -> simd_float4x4? {
        // The track stores the cord direction for direct seeks and slow playback.
        guard prop == .jumpRope, let direction = pose.weight else { return nil }
        let y = SIMD3<Float>(0, Float(direction.y), Float(direction.z))
        guard simd_length_squared(y) > 0.5 else { return nil }
        let radial = simd_normalize(y)
        let center = SIMD3<Float>((pose.sides[0].fingers + pose.sides[1].fingers) / 2)
        return simd_float4x4([1, 0, 0, 0], SIMD4(radial, 0), [0, -radial.z, radial.y, 0], SIMD4(center, 1))
    }

    public enum PullUpBar {
        public static let center = SIMD3<Float>(0, 2.30, 0)
        public static let radius: Float = 0.016
        public static let halfSpan: Float = 0.54
        public static let postSize: Float = 0.066
        public static let postZ: Float = -0.36
        public static let baseDepth: Float = 1.16
        public static let sides = [-halfSpan - postSize / 2, halfSpan + postSize / 2]
    }

    public static let medicineBallRadius: Float = 0.115
    public static let wallZ: Float = 0.45
    public static let targetRadius: Float = 0.224
    /// One coaching stop marks the instant of impact, even between playback frames.
    public var wallTarget: SIMD3<Float>? {
        guard surface == .wall, prop == .freeMedicineBall else { return nil }
        return stops.compactMap { pose(at: $0).weight.map { SIMD3<Float>($0) } }.max { $0.z < $1.z }
    }

    public var wallSize: SIMD2<Float> {
        if let target = wallTarget { return [1.02, max(1.95, target.y + Self.targetRadius + 0.066)] }
        // Leave room above the knuckles for the fingers. Keep one size through the loop.
        let reachesUp = stops.contains { stop in
            pose(at: stop).sides.contains { $0.fingers.y + 0.16 > 1.8 }
        }
        return reachesUp ? [1.16, 2.2] : [1.02, 1.8]
    }

    public enum Rower {
        public static let angle: Float = 42 * .pi / 180
        public static let normal = SIMD3<Float>(0, cos(angle), -sin(angle))
        public static let foot = SIMD3<Float>(0.112, 0.214, 0)
        public static let seatHeight: Float = 0.36
        public static let feet: [Float] = [-1.16, 0.73]
        public static let hub = SIMD3<Float>(0, 0.48, 0.73)
        public static let guide = SIMD3<Float>(0, 0.717, 0.392)

        public static func handle(_ pose: AthletePose) -> SIMD3<Float> {
            SIMD3<Float>((pose.sides[0].fingers + pose.sides[1].fingers) * 0.5)
        }
    }

    public enum Bike {
        public static let feet: [Float] = [-0.474, 0.63]
        public static let saddle = SIMD3<Float>(0, 0.902, -0.255)
        public static let padding = SIMD3<Float>(0.082, 0.042, 0.063)
        public static let hub = SIMD3<Float>(0, 0.30, 0)
        public static let pivot = SIMD3<Float>(0, 0.48, 0.63)
        public static let handle = SIMD3<Float>(0, 0.795, -0.26)

        public struct Pedal {
            public let center, normal: SIMD3<Float>
            public let pitch, phase: Float

            public init(_ side: AthletePose.Side) {
                let foot = SIMD3<Float>(side.toe - side.ankle)
                pitch = atan2(-foot.y, foot.z) - atan2(0.044, 0.16)
                normal = [0, cos(pitch), sin(pitch)]
                let forward = SIMD3<Float>(0, -normal.z, normal.y)
                center = SIMD3<Float>(side.toe) - 0.049 * normal - 0.03 * forward
                phase = atan2(center.z, center.y - hub.y)
            }
        }

        public struct Drive {
            public let angle: Float
            public let pin, end: SIMD3<Float>

            public init(_ side: AthletePose.Side, phase: Float) {
                let offset = SIMD3<Float>(side.fingers) - pivot
                angle = atan2(offset.z, offset.y) - atan2(handle.z, handle.y)
                pin = hub + 0.042 * SIMD3(0, -sin(phase), cos(phase))
                end = pivot - 0.18 * SIMD3(0, cos(angle), sin(angle))
            }
        }
    }

    public struct BenchPad: Sendable {
        public static let cornerRadius: Float = 0.021
        public let center, size: SIMD3<Float>
        public let slope: Float
        public var rotation: simd_quatf { .init(angle: -slope, axis: [1, 0, 0]) }

        /// Gap to the rounded cushion in pad space. Negative inside the vinyl.
        func rimClearance(_ local: SIMD3<Float>) -> Float {
            let core = size / 2 - Self.cornerRadius
            return simd_length(simd_max(.zero, simd_abs(local) - core)) - Self.cornerRadius
        }
    }

    public struct Bench: Sendable {
        public static let flat = Bench(back: .init(center: [0, 0.398, -0.38], size: [0.34, 0.085, 1.17], slope: 0))
        public static let board: Bench = {
            let slope = Float.pi / 12
            let center = SIMD3<Float>(0, 0.48 - 0.04 * cos(slope), 0.04 * sin(slope))
            let pad = BenchPad(center: center, size: [0.34, 0.08, 1.60], slope: slope)
            return Bench(back: pad, bar: FootBar(pad: pad))
        }()

        /// Work feet uphill under the rollers or head uphill holding the exposed axle.
        public struct FootBar: Sendable {
            public let base, center: SIMD3<Float>
            public let rollerRadius: Float = 0.06
            public let rollerHalfSpan: Float = 0.167
            public let gripRadius: Float = 0.016
            public let halfSpan: Float = 0.32

            fileprivate init(pad: BenchPad) {
                base = pad.center + pad.rotation.act([0, pad.size.y / 2, 0.679])
                center = base + pad.rotation.act([0, 0.2106, 0])
            }

            public func rollerGap(_ point: SIMD3<Float>) -> Float {
                let p = point - center
                return max(abs(p.x) - rollerHalfSpan, simd_length(SIMD2(p.y, p.z)) - rollerRadius)
            }
        }
        fileprivate var crossSize: SIMD3<Float> { [back.size.z, back.center.y + back.size.y / 2, back.size.x] }

        /// The transverse bench is centred at the origin and turned 90°.
        /// Keep the volume below the cushion reserved for its frame.
        func crossClearance(_ point: SIMD3<Float>) -> Float {
            back.rimClearance([-point.z, max(0, point.y - back.center.y), point.x])
        }

        public let back: BenchPad
        public var seat: BenchPad?
        public var bar: FootBar?
        public var pads: [BenchPad] { [back, seat].compactMap { $0 } }
        public var feet: [SIMD3<Float>] {
            let span = back.size.z * 0.36
            let front = seat?.center.z ?? (back.center.z + span)
            return [[0, 0, back.center.z - span], [0, 0, front]]
        }
    }

    public var bench: Bench? {
        switch surface {
        case .bench:
            return .flat
        case .feetUpBoard, .headUpBoard:
            return .board
        case .sealBench, .declineBench:
            // The hands and dumbbells must clear the floor at full extension.
            let slope: Float = surface == .sealBench ? 0 : -.pi / 18
            return Bench(back: .init(center: [0, 0.7675, 0], size: [0.286, 0.085, 1.19], slope: slope))
        case .incline:
            return Bench(back: .init(center: [0, 0.612, 0], size: [0.286, 0.085, 0.88], slope: 37.5 * .pi / 180))
        case .reclined:
            return Bench(
                back: .init(center: [0, 0.72943, -0.40192], size: [0.29, 0.08, 0.92], slope: -.pi / 4),
                seat: .init(center: [0, 0.3555, 0.071], size: [0.32, 0.08, 0.302], slope: 0)
            )
        case .floor, .mat, .wall, .rower, .bike, .airBike, .step, .box, .tallBox, .chair, .crossBench,
             .pullUpBar: return nil
        }
    }

    // Flat-to-flat heights determine where a floor pickup meets the mat.
    // Standard hex heads get deeper with size but keep a 128 mm grip.
    public struct BarShape: Equatable, Sendable {
        // IWF 28 mm shaft, 50 mm sleeves and one 450 x 35 mm bumper at each collar.
        public static let olympic = BarShape(halfGrip: 0.675, depth: 0.035, halfHeight: 0.225 * cos(.pi / 72), facets: 72)
        public static let sleeveEnd: Float = 1.1
        public static let sleeveRadius: Float = 0.025
        public static let collar: Float = 0.655
        public static let shaftRadius: Float = 0.014

        public let halfGrip, depth, halfHeight: Float
        public let facets: Int
        public var plateCenter: Float { halfGrip + depth / 2 }
        public var radius: Float { halfHeight / cos(.pi / Float(facets)) }

        public func orientation(for hand: AthletePose.Side) -> simd_quatf {
            let axis = SIMD3<Float>(hand.gripAxis ?? [0, 0, 1])
            return simd_quatf(from: [0, 1, 0], to: simd_normalize(axis))
        }
    }

    public var barShape: BarShape {
        if prop == .barbell { return .olympic }
        if prop == .shortBar { return .init(halfGrip: 0.116, depth: 0.043, halfHeight: 0.056, facets: 12) }
        if prop == .shared || prop == .chopTrace {
            return .init(halfGrip: 0.1435, depth: 0.075, halfHeight: 0.084, facets: 12)
        }
        switch pairSize {
        case .compact: return .init(halfGrip: 0.064, depth: 0.084, halfHeight: 0.0575, facets: 6)
        case .regular: return .init(halfGrip: 0.064, depth: 0.100, halfHeight: 0.070, facets: 6)
        case .large: return .init(halfGrip: 0.064, depth: 0.131, halfHeight: 0.084, facets: 6)
        case nil: return .init(halfGrip: 0.1195, depth: 0.075, halfHeight: 0.084, facets: 12)
        }
    }

    public func barTransforms(for pose: AthletePose) -> [simd_float4x4] {
        func transform(_ center: AthletePose.Point, _ rotation: simd_quatf) -> simd_float4x4 {
            var matrix = simd_float4x4(rotation)
            matrix.columns.3 = SIMD4(SIMD3<Float>(center), 1)
            return matrix
        }
        switch prop {
        case .single, .pair:
            return pose.sides.compactMap { side in
                guard side.hand == .handle else { return nil }
                return transform(side.fingers, barShape.orientation(for: side))
            }
        case .freeDumbbell, .hipDumbbell, .bandedHipDumbbell:
            guard let center = pose.weight else { return [] }
            // At rest the shaft runs across the hips or floor. Both thumbs
            // point inwards on pickup, so reverse one grip to keep the ends still.
            let axis: SIMD3<Float>
            if let index = pose.sides.firstIndex(where: { $0.hand == .handle }) {
                guard let grip = pose.sides[index].gripAxis else { return [] }
                axis = simd_normalize(SIMD3<Float>(index == 0 ? -grip : grip))
            } else {
                axis = [-1, 0, 0]
            }
            let rotation = simd_quatf(from: [0, 1, 0], to: axis)
                * simd_quatf(angle: .pi / Float(barShape.facets), axis: [0, 1, 0])
            return [transform(center, rotation)]
        case .shared, .shortBar, .chopTrace, .barbell:
            guard let center = pose.weight else { return [] }
            let axis = SIMD3<Float>(pose.sides[1].fingers - pose.sides[0].fingers)
            return [transform(center, simd_quatf(from: [0, 1, 0], to: simd_normalize(axis)))]
        case .none, .bell, .rack, .turnover, .hanging, .swing, .horns, .straps, .palmStraps, .heelStraps, .toeStraps, .rearCradle,
             .medicineBall, .freeMedicineBall, .rollingBall, .slamBall, .battleRopes, .invertedRopes, .thighBand, .calfBand, .ankleBand,
             .resistanceTube, .splitTube, .handBand, .jumpRope:
            return []
        }
    }
}

extension ExerciseMotion.Prop {
    public var strapLoop: ExerciseMotion.StrapLoop? {
        switch self {
        case .palmStraps: .palm
        case .heelStraps: .heel
        case .toeStraps: .instep
        case .rearCradle: .rearInstep
        default: nil
        }
    }
}

extension ExerciseMotion {
    /// The grip runs under the sole for foot support. For open palms,
    /// it hangs above the hand and the fabric carries the load.
    public enum StrapLoop: Sendable {
        case heel, instep, rearInstep, palm

        public var grip: SIMD3<Float> {
            switch self {
            case .palm: [0, 0.1313, -0.054]
            case .heel: [0, -0.098, 0.103]
            case .instep, .rearInstep: [0, -0.098, 0.035]
            }
        }

        public var across: SIMD3<Float> {
            switch self {
            case .palm: [0, 0, 1]
            case .heel: [0, 1, 0]
            case .instep, .rearInstep: [0, -0.39, 1]
            }
        }

        public var path: [SIMD3<Float>] {
            var points = [grip - [0.072, 0, 0]]
            for index in 0...18 {
                let angle = Float(index) * .pi / 18
                let x = -0.05 * cos(angle)
                switch self {
                case .heel: points.append([x, -0.051, -0.02 - 0.044 * sin(angle)])
                case .instep, .rearInstep: points.append([x, -0.041 + 0.0605 * sin(angle), 0.086])
                case .palm:
                    let u = -cos(angle)
                    points.append([0.054 * u, 0.004 - 0.039 * pow(1 - u * u, 0.24), grip.z])
                }
            }
            points.append(grip + [0.072, 0, 0])
            return points
        }

        fileprivate func placements(_ rig: [simd_float4x4]) -> [simd_float4x4] {
            switch self {
            case .heel, .instep: return [rig[7], rig[16]]
            case .rearInstep: return [rig[7]]
            case .palm:
                // Hand bones point out along opposite X axes. In both loops
                // local Z points to the fingertips and Y away from the palm.
                let left = rig[13].columns, right = rig[22].columns
                return [simd_float4x4(left.2, left.1, -left.0, left.3),
                        simd_float4x4(-right.2, right.1, right.0, right.3)]
            }
        }
    }

    public struct HandBand: Sendable {
        public typealias Point = SIMD3<Float>
        public struct Grip: Sendable {
            public let tail, exit: Point
        }
        public static let radius: Float = 0.016
        public static let width: Float = 0.026
        public static let thickness: Float = 0.005
        public let grips: [Grip]
        public let basis: simd_float3x3
        public var center: Point { (grips[0].exit + grips[1].exit) / 2 }
        public var span: Float { simd_distance(grips[0].exit, grips[1].exit) }
    }

    public func handBand(for pose: AthletePose) -> HandBand? {
        guard prop == .handBand else { return nil }
        // The folded band leaves each closed grip beside the thumb. Connecting
        // the wrists directly would run the band through both forearms.
        var grips = [HandBand.Grip]()
        for side in pose.sides {
            guard let axis = side.gripAxis else { return nil }
            let center = SIMD3<Float>(side.fingers)
            let direction = simd_normalize(SIMD3<Float>(axis))
            grips.append(.init(tail: center - 0.061 * direction, exit: center + 0.068 * direction))
        }
        let across = simd_normalize(grips[1].exit - grips[0].exit)
        let normal = simd_normalize(simd_cross(across, SIMD3<Float>(pose.chest - pose.pelvis)))
        let basis = simd_float3x3(across, simd_cross(normal, across), normal)
        return HandBand(grips: grips, basis: basis)
    }

    public struct ResistanceTube: Sendable {
        public typealias Point = SIMD3<Float>
        public struct End: Sendable {
            public let exit, inward: Point
            public let handle: Suspension.Handle
        }
        public static let radius: Float = 0.0055
        fileprivate static let halfSole: Float = 0.0468
        fileprivate static let exitOffset: Float = 0.053
        public static let bendLength = exitOffset - halfSole
        public static let connectorLength: Float = 0.035
        public static let connectorRadius: Float = 0.009
        public let ends: [End]
        public let floorSpan: (start: Point, end: Point)?
    }

    public func resistanceTube(for pose: AthletePose) -> ResistanceTube? {
        guard prop.usesTube else { return nil }
        typealias Point = SIMD3<Float>
        let split = prop == .splitTube
        var ends = [ResistanceTube.End]()
        for (i, hand) in pose.sides.enumerated() {
            let foot = pose.sides[split ? 0 : i]
            let ankle = Point(foot.ankle)
            let forward = simd_normalize((Point(foot.toe) - ankle) * [1, 0, 1])
            let outward = simd_cross(Point(0, 1, 0), forward) * (i == 0 ? -1 : 1)
            // The rubber flattens under the midsole and turns just outside its edge.
            let mid = Point(ankle.x, ResistanceTube.radius, ankle.z) + 0.08 * forward
            let exit = mid + ResistanceTube.exitOffset * outward
            let handle = Suspension.Handle(center: Point(hand.fingers),
                axis: simd_normalize(Point(hand.gripAxis ?? [1, 0, 0])), towards: exit)
            ends.append(.init(exit: exit, inward: -outward, handle: handle))
        }
        func innerEdge(_ end: ResistanceTube.End) -> Point {
            end.exit + (ResistanceTube.exitOffset + ResistanceTube.halfSole) * end.inward
        }
        return .init(ends: ends, floorSpan: split ? nil : (innerEdge(ends[0]), innerEdge(ends[1])))
    }

    public struct Suspension: Sendable {
        public typealias Point = SIMD3<Float>
        public struct Handle: Sendable {
            public static let forkHeight: Float = 0.16
            public static let halfWidth: Float = 0.072
            public static let cordRadius: Float = 0.006
            public static let cuffLength: Float = 0.045
            public let center, axis, fork: Point
            public let loopTransform: simd_float4x4?

            init(center: Point, axis: Point, towards anchor: Point, loopTransform: simd_float4x4? = nil) {
                self.center = center
                self.axis = axis
                self.fork = center + Self.forkHeight * simd_normalize(anchor - center)
                self.loopTransform = loopTransform
            }
        }
        public let anchor, junction: Point
        public let handles: [Handle]

        public static let handleRadius: Float = 0.017
        public let loop: StrapLoop?
    }

    public func suspension(for pose: AthletePose, rig: [simd_float4x4]? = nil) -> Suspension? {
        guard prop == .straps || prop.strapLoop != nil, let fixed = pose.weight else { return nil }
        typealias Point = SIMD3<Float>
        let anchor = Point(fixed)
        let grips: [(center: Point, axis: Point, loopTransform: simd_float4x4?)]
        if let loop = prop.strapLoop {
            grips = loop.placements(rig ?? AthleteRig.transforms(pose)).map { loopTransform in
                let point = loopTransform * SIMD4(loop.grip, 1)
                let axis = loopTransform.columns.0
                return (Point(point.x, point.y, point.z), Point(axis.x, axis.y, axis.z), loopTransform)
            }
        } else {
            grips = pose.sides.map { hand in
                (Point(hand.fingers), simd_normalize(Point(hand.gripAxis ?? [1, 0, 0])), nil)
            }
        }
        // The short anchor strap follows the resultant pull of both handles.
        let middle = grips.reduce(Point.zero) { $0 + $1.center } / Float(grips.count)
        let junction = anchor + 0.43 * simd_normalize(middle - anchor)
        let handles = grips.map { center, axis, loopTransform in
            Suspension.Handle(center: center, axis: axis, towards: junction, loopTransform: loopTransform)
        }
        return Suspension(anchor: anchor, junction: junction, handles: handles, loop: prop.strapLoop)
    }

    // The renderer and the offline camera fitter use the same handle path
    // and body envelope. A two-handed lift needs room between the horns.
    public struct Kettlebell: Sendable {
        public let center: SIMD3<Float>
        public let radii: SIMD3<Float>
        private let horn: [SIMD3<Float>]
        public var handle: [SIMD3<Float>] { horn.reversed().map { $0 * [-1,1,1] } + horn }
        public static let handleRadius: Float = 0.016
        public static let hornGrip = SIMD3<Float>(0.122, -0.061, 0)
        public static let standard = Self(center: [0,-0.158,0], radii: [0.09,0.081,0.09],
                                        horn: [[0.095,0,0], [0.058,-0.131,0]])
        public static let wide = Self(center: [0,-0.169,0], radii: [0.111,0.098,0.107],
                                    horn: [[0.102,0,0], [0.116,-0.005,0], [0.122,-0.02,0],
                                           [0.122,-0.103,0], [0.113,-0.122,0], [0.078,-0.147,0]])
    }
    public var bellShape: Kettlebell { prop.usesWideBell ? .wide : .standard }

    // Rebuild a rigid handle basis after interpolating the grip and weight landmarks.
    private static func orientedBell(grip: AthletePose.Point, across: AthletePose.Point,
                                     center: AthletePose.Point) -> simd_float4x4? {
        let up = SIMD3<Float>(grip - center)
        let forward = simd_cross(SIMD3<Float>(across), up)
        guard simd_length_squared(forward) > 0.0001 else { return nil }
        let vertical = simd_normalize(up)
        let normal = simd_normalize(forward)
        return simd_float4x4(SIMD4(simd_cross(vertical, normal), 0), SIMD4(vertical, 0),
                             SIMD4(normal, 0), SIMD4(SIMD3<Float>(grip), 1))
    }

    public func kettlebells(for pose: AthletePose) -> [simd_float4x4] {
        typealias Point = SIMD3<Float>
        if prop.usesWideBell, let weight = pose.weight {
            if prop == .horns {
                let left = pose.sides[0].fingers, right = pose.sides[1].fingers
                let middle = (left + right) / 2
                guard var bell = Self.orientedBell(grip: middle, across: right - left, center: weight) else { return [] }
                // Both hands grasp the sides of the handle below its top bar.
                bell.columns.3 -= Kettlebell.hornGrip.y * bell.columns.1
                return [bell]
            }
            var bell = matrix_identity_float4x4
            var grip = weight
            if prop == .swing {
                // The hands fix the pivot. The weight landmark tracks the
                // centre of the bell as it trails the handle and then floats.
                grip = (pose.sides[0].fingers + pose.sides[1].fingers) / 2
                let axis = Point(weight - grip)
                let angle = atan2(-axis.z, -axis.y)
                bell = simd_float4x4(simd_quatf(angle: angle, axis: [1, 0, 0]))
            }
            bell.columns.3 = SIMD4(Point(grip), 1)
            return [bell]
        }
        guard prop == .bell || prop == .rack || prop == .turnover else { return [] }
        return pose.sides.enumerated().compactMap { index, arm in
            guard arm.hand == .handle else { return nil }
            var bell = matrix_identity_float4x4
            bell.columns.3 = SIMD4(Point(arm.fingers), 1)
            if prop == .bell, let grip = arm.gripAxis {
                // A hanging bell stays upright. Align its handle with the
                // grip, including the neutral grip alongside the thigh.
                let axis = Point(Float(grip.x), 0, Float(grip.z))
                if simd_length_squared(axis) > 0.0001 {
                    let handle = simd_normalize(axis)
                    bell.columns.0 = SIMD4(handle, 0)
                    bell.columns.2 = SIMD4(-handle.z, 0, handle.x, 0)
                }
            } else if prop == .turnover {
                guard let center = pose.weight, let axis = arm.gripAxis else { return nil }
                return Self.orientedBell(grip: arm.fingers, across: axis, center: center)
            } else if prop == .rack, let axis = arm.gripAxis {
                // Rotate about the handle until the bell rests against the outside
                // of this athlete's forearm, with the wrist still straight.
                let up = simd_normalize(Point(arm.wrist - arm.elbow))
                // The articulated rig points the axis toward the thumb.
                // The opposite hand therefore turns about the opposite axis.
                let direction = index == 0 && rigVersion == .articulated ? -axis : axis
                let outside = simd_normalize(simd_cross(Point(direction), up))
                let handle = simd_cross(up, outside)
                let angle: Float = 47 * .pi / 180
                let vertical = cos(angle) * up - sin(angle) * outside
                bell.columns.0 = SIMD4(handle, 0)
                bell.columns.1 = SIMD4(vertical, 0)
                bell.columns.2 = SIMD4(simd_cross(handle, vertical), 0)
            }
            return bell
        }
    }
}
