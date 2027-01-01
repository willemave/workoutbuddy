import Foundation
import simd

/// Coordinates in metres. Y is up and the athlete faces positive Z.
public struct AthletePose: Sendable {
    public typealias Point = SIMD3<Double>
    public struct Side: Sendable {
        public let hip, knee, ankle, toe, shoulder, elbow, wrist, fingers: Point
        public var shoeAxis: Point?
        public var gripAxis: Point?
    }
    public let pelvis, chest, head: Point
    public let sides: [Side]
    public let weight: Point?
}

public struct ExerciseMotion: Decodable, Sendable {
    public enum Movement: Equatable, Decodable, Sendable {
        case pushUp, lunge, chop, squat, squatReach, row
        case strength(StrengthMove)
        case cardio(CardioMove)

        public init(from decoder: Decoder) throws {
            let value = try decoder.singleValueContainer()
            switch try value.decode(String.self) {
            case "pushUp": self = .pushUp
            case "lunge": self = .lunge
            case "chop": self = .chop
            case "squat": self = .squat
            case "squatReach": self = .squatReach
            case "row": self = .row
            default: throw DecodingError.dataCorruptedError(in: value, debugDescription: "Unknown card family")
            }
        }
    }
    public let movement: Movement
    private let range, middle: Double

    static let measured: [String: ExerciseMotion] = {
        let url = URL(fileURLWithPath: "scripts/motion/reference/Motions.json")
        do {
            return try JSONDecoder().decode([String: ExerciseMotion].self, from: Data(contentsOf: url))
        } catch {
            assertionFailure("Invalid motion pack: \(error)")
            return [:]
        }
    }()

    public static let library = measured.merging(Dictionary(uniqueKeysWithValues: StrengthMove.allCases.map {
        ($0.rawValue, ExerciseMotion(movement: .strength($0), range: 0, middle: 0))
    })) { card, _ in card }.merging(Dictionary(uniqueKeysWithValues: CardioMove.allCases.map {
        ($0.rawValue, ExerciseMotion(movement: .cardio($0), range: 0, middle: 0))
    })) { card, _ in card }

    public var alternating: Bool {
        if case let .strength(move) = movement { return move.alternating }
        if let cardio { return cardio.alternating }
        return movement == .lunge || movement == .chop
    }

    public var cues: [String] {
        switch movement {
        case .cardio(let move): move.cues
        case .strength(let move): move.cues
        case .row: ["Hold the weights by your sides", "Hinge and let the weights hang", "Pull toward your ribs", "Lower before standing"]
        case .pushUp: ["Brace from head to heels", "Lower as one unit", "Keep elbows angled back", "Press the floor away"]
        case .lunge: ["Stand tall", "Step one foot back", "Lower the back knee", "Push through the front foot"]
        case .chop: ["Hold one weight in both hands", "Load beside one hip", "Pivot and sweep diagonally", "Control the return"]
        case .squat, .squatReach: ["Stand with feet planted", "Sit your hips back", "Track knees over toes", "Drive up through both feet"]
        }
    }

    /// Four teachable poses in a full rep. The chop also needs a return after panel four.
    public var stops: [Double] {
        switch movement {
        case .cardio(let move): move.stops
        case .strength(let move): move.stops
        case .row: [0, 0.28, 0.5, 1]
        case .chop: [0, 0.24, 0.54, 0.68]
        case .lunge: [0, 0.32, 0.53, 0.91]
        case .pushUp: [0, 0.36, 0.56, 1]
        case .squat, .squatReach: [0, 0.26, 0.54, 1]
        }
    }

    typealias Point = AthletePose.Point
    private static let upAxis = Point(0, 1, 0)
    private static let forward = Point(0, 0, 1)

    /// Two-link inverse kinematics with a preferred bending direction.
    func joint(from a: Point, to b: Point, bend: Point, upper: Double, lower: Double) -> Point {
        let distance = simd_distance(a, b)
        let axis = (b - a) / distance
        let along = (upper * upper - lower * lower + distance * distance) / (2 * distance)
        let offset = sqrt(max(0, upper * upper - along * along))
        return a + axis * along + simd_normalize(bend - axis * simd_dot(axis, bend)) * offset
    }

    public func pose(at progress: Double, mirrored: Bool = false) -> AthletePose {
        let time = min(1, max(0, progress))
        let side = mirrored ? -1.0 : 1.0
        let up = Self.upAxis, forward = Self.forward
        let ticks = stops
        func ease(_ start: Double, _ end: Double) -> Double {
            let x = min(1, max(0, (time - start) / (end - start)))
            return x * x * (3 - 2 * x)
        }
        let rise = ease(ticks[2], 1)
        let cycle = ease(0, ticks[2]) - rise
        var pelvis = up * 0.93
        var spine = up
        var turn = 0.0
        var step = 0.0
        var sweep = 0.0
        var weight: Point?
        switch movement {
        case .cardio(let move): return cardioPose(move, time: time, side: side)
        case .strength(let move):
            return strengthPose(move, time: time, side: side)
        case .row:
            let hinge = ease(0, ticks[1]) - ease(0.72, 1)
            let lean = range * hinge
            pelvis = Point(0, 0.925 - 0.15 * hinge, -0.25 * hinge)
            spine = Point(0, cos(lean), sin(lean))
        case .pushUp:
            // Compensate for the source camera's elevation at full extension.
            let angle = (range + 0.018) * (1 - cycle) + (0.017 - middle * 0.2) * cycle
            spine = Point(0, sin(angle), cos(angle))
            pelvis = Point(0, 0.17, -0.70) + spine * 0.86
        case .lunge:
            step = ease(0, 0.33) - ease(0.7, 1)
            let depth = ease(0.07, ticks[2]) - ease(ticks[2], 0.96)
            let drive = ease(0.53, 0.72) - ease(0.72, 1)
            pelvis = Point(-side * 0.039 * depth, 0.93 - 0.44 * depth, -0.36 * step + 0.065 * drive)
            spine = simd_normalize(up + forward * (middle * 0.4 * depth))
        case .chop:
            let load = ease(0, ticks[1])
            sweep = ease(ticks[1], ticks[3]) - ease(ticks[3], 1)
            let low = load * (1 - ease(ticks[1], ticks[3]))
            pelvis = Point(-side * 0.08 * low, 0.875 - 0.265 * low, -0.165 * low)
            turn = side * (-0.67 * low + 0.98 * sweep)
            spine = simd_normalize(up + Point(-side * 0.26, 0, 0.43) * low)
            let reach = Point(sin(turn), 0, cos(turn))
            let angle = -0.92 - 0.03 * low + (range * 0.84) * sweep
            weight = pelvis + spine * 0.52 + (reach * cos(angle) + up * sin(angle)) * (0.46 + 0.04 * middle)
        case .squat, .squatReach:
            let depth = (0.25 + 0.32 * range) * cycle
            pelvis = Point(0, 0.925 - depth, -0.64 * depth)
            spine = simd_normalize(up + forward * ((0.4 + middle) * cycle))
        }
        let chest = pelvis + spine * 0.52
        let across = Point(cos(turn), 0, -sin(turn))
        let sides = [-1.0, 1.0].map { sign -> AthletePose.Side in
            let hipYaw = turn * 0.4
            let hip = pelvis + Point(cos(hipYaw), 0, -sin(hipYaw)) * (sign * 0.105)
            let shoulder = chest + across * (sign * 0.185)
            let width = movement == .chop ? 0.295 : (movement == .lunge ? 0.115 : 0.19)
            var ankle = Point(sign * width, 0.08, 0)
            var toe = Point(sign * width, 0.036, 0.16)
            let wrist, fingers, knee: Point
            if movement == .pushUp {
                ankle = hip - spine * 0.86
                toe = ankle + Point(0, -0.134, 0.098)
                knee = hip - spine * 0.43
                wrist = Point(sign * 0.245, 0.047, 0.469)
                fingers = wrist + Point(0, -0.012, 0.069)
            } else {
                if movement == .lunge && sign == side {
                    let length = step * (0.7 + 0.2 * range)
                    let lift = 0.085 * sin(.pi * step)
                    ankle += Point(0, 0.10 * step + lift, -length)
                    toe += Point(0, lift, -length - 0.08 * step)
                } else if movement == .chop && sign == -side {
                    let tilt = 0.268 + 0.72 * sweep
                    let yaw = side * 0.7 * sweep
                    let sole = Point(sin(yaw) * cos(tilt), -sin(tilt), cos(yaw) * cos(tilt))
                    ankle = toe - sole * 0.166
                }
                let outward = movement == .chop ? 0.65 : (movement == .lunge ? 0.025 : 0.13)
                knee = joint(from: hip, to: ankle, bend: forward + Point(sign * outward, 0, 0), upper: 0.43, lower: 0.43)
                if let weight {
                    fingers = weight + across * (sign * 0.052)
                    wrist = fingers - simd_normalize(fingers - shoulder) * 0.07
                } else if movement == .row {
                    let pull = ease(ticks[1], ticks[2]) - ease(ticks[2], 0.72)
                    wrist = shoulder + Point(0.15 * sign, -0.55 + (0.56 - 0.45 * middle) * pull, -0.19 * pull)
                    fingers = wrist - up * 0.066
                } else if movement == .squatReach {
                    wrist = shoulder + forward * 0.562
                    fingers = wrist + forward * 0.07
                } else {
                    wrist = chest + Point(sign * 0.065, -0.035, movement == .lunge ? 0.385 : 0.24)
                    fingers = wrist + Point(-sign * 0.04, 0.075, 0.016)
                }
            }
            let bend: Point
            switch movement {
            case .row: bend = Point(sign * 0.2, 0, -1)
            case .pushUp: bend = Point(sign * 0.69, 0, -1)
            default: bend = Point(sign * 0.32, -1, -0.22)
            }
            let elbow = joint(from: shoulder, to: wrist, bend: bend, upper: 0.30, lower: 0.28)
            return .init(hip: hip, knee: knee, ankle: ankle, toe: toe, shoulder: shoulder,
                         elbow: elbow, wrist: wrist, fingers: fingers, gripAxis: movement == .row ? forward*sign : (movement == .chop ? -across*sign : nil))
        }
        return AthletePose(pelvis: pelvis, chest: chest, head: chest + spine * 0.218, sides: sides, weight: weight)
    }
}
