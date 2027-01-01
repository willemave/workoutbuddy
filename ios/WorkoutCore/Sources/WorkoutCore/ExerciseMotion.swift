import CryptoKit
import Foundation
import simd

/// Coordinates in metres. Y is up and the athlete faces positive Z.
public struct AthletePose: Sendable {
    public typealias Point = SIMD3<Double>
    public struct Side: Sendable {
        enum Hand: Equatable, Sendable {
            case open(AthleteRig.Version), wall, relaxed, handle, releasing(Float, toOpenPalm: Bool), barbell, fist, ball(cup: Float)

            static let releaseDistance: Float = 0.15
            var holdsHandle: Bool { self == .handle || self == .barbell }
        }
        public let hip, knee, ankle, toe, shoulder, elbow, wrist, fingers: Point
        public var shoeAxis: Point?
        public var gripAxis: Point?
        let hand: Hand
    }
    public let pelvis, chest, head: Point
    public let sides: [Side]
    public let weight: Point?
    let surface: ExerciseMotion.Surface
    enum Bend: Sendable {
        case forward(Float)
        case lateral(Float)
    }
    let spineBend: Bend
    let headTurn: Float
    let headOnMat: Bool
    fileprivate let oppositeView: Bool
    public var railX: Float { oppositeView ? 0.485 : -0.485 }
    fileprivate let target: SIMD3<Float>
    fileprivate let distance: Float
}

public struct ExerciseMotion: Sendable {
    public enum Prop: String, Decodable, Sendable {
        case none, single, pair, shared, shortBar, bell, rack, turnover, hanging, swing, horns, chopTrace, straps, palmStraps, heelStraps,
             toeStraps, rearCradle, medicineBall, freeMedicineBall, battleRopes, invertedRopes, thighBand, calfBand, ankleBand, barbell,
             freeDumbbell, hipDumbbell, bandedHipDumbbell, resistanceTube, splitTube, jumpRope, handBand, rollingBall, slamBall

        public var usesWideBell: Bool { self == .hanging || self == .swing || self == .horns }
        public var restsOnHips: Bool { self == .hipDumbbell || self == .bandedHipDumbbell }
        public var usesTube: Bool { self == .resistanceTube || self == .splitTube }
        public var usesBall: Bool {
            self == .medicineBall || self == .freeMedicineBall || self == .rollingBall || self == .slamBall
        }
    }
    public enum Surface: String, Decodable, Sendable {
        case floor, mat, bench, incline, reclined, wall, rower, bike, airBike, step, box, tallBox, chair, crossBench
        case sealBench, declineBench, feetUpBoard, headUpBoard, pullUpBar

        public var usesPedals: Bool { self == .bike || self == .airBike }
        public var usesBoard: Bool { self == .feetUpBoard || self == .headUpBoard }
    }
    public enum PairSize: String, Decodable, Sendable {
        case compact, regular, large
    }
    public static let matSize = (width: CGFloat(0.83), length: CGFloat(2.12))
    private enum SideSet: String, Decodable, Sendable { case reps, hold }

    private struct Entry: Decodable, Sendable {
        let id: String
        let stops: [Double]
        let cues: [String]
        let alternating, hasMirror: Bool
        let prop: Prop
        let surface: Surface
        let matOffset, azimuth, rearMargin: Float
        let stepLength: Float?
        let count: Int
        let duration: Double
        let rigVersion: AthleteRig.Version?
        let fists: Bool?
        let spineBend, lateralBend: [Float]?
        let headTurn: [Float]?
        let headOnMat: Bool?
        let elevation: Float?
        let supported: Bool?
        let sideSet: SideSet?
        let warmupFor: String?
        let relaxedHands: Bool?
        let pairedBells: Bool?
        let pairSize: PairSize?
        let viewSlopes: [SIMD2<Float>]?
    }
    private let entry: Entry
    private let storage: MotionStorage
    private let playbackCue: String?
    // Three central landmarks, ten per side, weight, camera target and distance.
    private static let stride = MotionSamples.stride
    public var id: String { entry.id }
    public var rigVersion: AthleteRig.Version { entry.rigVersion ?? .original }
    public var duration: Double { entry.duration }
    public var cues: [String] { entry.cues }
    public var stops: [Double] { entry.stops }
    public var alternating: Bool { entry.alternating }
    public var hasMirroredTrack: Bool { entry.hasMirror }
    public var switchesHalfway: Bool { entry.sideSet != nil }
    public var prop: Prop { entry.prop }
    var pairSize: PairSize? { entry.pairSize }
    public var surface: Surface { entry.surface }
    public var matOffset: Float { entry.matOffset }
    public var stepLength: Float? { entry.stepLength }

    public func lane(at progress: Double) -> (step: Float, phase: Float)? {
        guard let step = stepLength else { return nil }
        // The lane repeats every step. A fixed-hand carry stores both steps in one loop.
        let phase = alternating ? progress : (2 * progress).truncatingRemainder(dividingBy: 1)
        return (step, Float(phase))
    }

    public var supported: Bool { entry.supported == true }
    public var warmupOnly: Bool { entry.warmupFor != nil }
    public var usesPair: Bool { prop == .pair || entry.pairedBells == true }

    public static let library: [String: ExerciseMotion] = {
        do { return try load(from: Bundle.module.resourceURL ?? Bundle.module.bundleURL) }
        catch {
            assertionFailure("Invalid motion pack: \(error)")
            return [:]
        }
    }()

    // A warm-up can teach a shorter range than the workout with the same catalog ID.
    public static let warmupVariants = Dictionary(uniqueKeysWithValues: library.values.compactMap { motion in
        motion.entry.warmupFor.map { ($0, motion.id) }
    })

    static func installed(_ downloads: [String: ExerciseMotion], athlete: AthleteMesh? = nil) throws -> [String: ExerciseMotion] {
        let invalid = CocoaError(.fileReadCorruptFile)
        // A downloaded pack may predate exercises shipped with this app.
        var result = library
        for (id, motion) in downloads {
            guard motion.id == id else { throw invalid }
            if let athlete, athlete.rigVersion != motion.rigVersion { throw invalid }
            // Older warm-ups used the catalog ID before a separate workout demo existed.
            // Retain the bundled pair, including on installs with just the starter warm-up.
            if motion.entry.warmupFor == id, let warmup = warmupVariants[id], warmup != id {
                continue
            }
            guard motion.entry.warmupFor == library[id]?.entry.warmupFor else { throw invalid }
            // A legacy pair may predate corrections to the exercise itself,
            // including the support surface and which side moves.
            if motion.rigVersion == .original, athlete == nil || library[id]?.rigVersion == .articulated {
                guard result[id] != nil else { throw invalid }
                continue
            }
            result[id] = motion
        }
        return result
    }

    public static func load(from directory: URL) throws -> [String: ExerciseMotion] {
        try decode(Data(contentsOf: directory.appending(path: "MotionsPack.bin"), options: .mappedIfSafe))
    }

    static func decode(_ data: Data) throws -> [String: ExerciseMotion] {
        let invalid = CocoaError(.fileReadCorruptFile)
        guard data.count >= 44, data.count <= 64 << 20, Data(SHA256.hash(data: data.dropLast(32))) == data.suffix(32), data.prefix(4) == Data("WBMP".utf8) else { throw invalid }
        func field(_ offset: Int) -> Int {
            data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) }
        }
        var offset = 12 + field(8)
        let version = field(4)
        guard version == 1 || version == 2, offset <= data.count - 32, offset % 4 == 0 else { throw invalid }
        var decodedBytes = 0
        let entries = try JSONDecoder().decode([Entry].self, from: data.dropFirst(12).prefix(offset - 12))
        var result = [String: ExerciseMotion]()
        var warmups = Set<String>()
        for item in entries {
            guard item.rigVersion == entries.first?.rigVersion,
                  !item.id.isEmpty, result[item.id] == nil, (2...3601).contains(item.count), (0.25...120).contains(item.duration),
                  item.cues.count == 4, item.cues.allSatisfy({ !$0.isEmpty }),
                  item.stops.count == 4, item.stops.first == 0, item.stops[3] <= 1,
                  zip(item.stops,item.stops.dropFirst()).allSatisfy(<),
                  abs(item.azimuth) <= 360, abs(item.matOffset) <= 2, (0...5).contains(item.rearMargin)
            else { throw invalid }
            if item.lateralBend != nil {
                guard item.spineBend == nil, item.rigVersion == .articulated else { throw invalid }
            }
            for angles in [item.spineBend, item.lateralBend, item.headTurn].compactMap({ $0 }) {
                guard angles.count == item.count, angles.allSatisfy({ abs($0) <= 1.4 }) else { throw invalid }
            }
            if let elevation = item.elevation {
                guard (0...60).contains(elevation) else { throw invalid }
            }
            if let id = item.warmupFor {
                guard !id.isEmpty, warmups.insert(id).inserted else { throw invalid }
            }
            if let step = item.stepLength {
                // Mirroring a one-bell walk would put the weight in the other hand at heel strike.
                let singleCarry = (item.prop == .bell || item.prop == .rack) && item.pairedBells != true
                guard item.surface == .floor, (0.25...1.5).contains(step),
                      item.alternating != singleCarry, item.hasMirror == item.alternating else { throw invalid }
            }
            switch item.prop {
            case .pair: break
            case .single, .hipDumbbell, .bandedHipDumbbell:
                // A fixed dumbbell setup needs one continuous track.
                guard !item.alternating, item.pairSize != nil else { throw invalid }
            case .freeDumbbell:
                guard item.rigVersion == .articulated, item.alternating == item.hasMirror,
                      item.pairSize != nil else { throw invalid }
            default:
                guard item.pairSize == nil else { throw invalid }
            }
            if item.prop.legBand != nil || item.prop.restsOnHips || item.prop == .barbell ||
                item.prop.strapLoop != nil || item.prop == .freeMedicineBall {
                guard item.rigVersion == .articulated else { throw invalid }
            }
            if item.prop == .rearCradle, item.hasMirror || item.alternating { throw invalid }
            if item.prop == .slamBall {
                guard item.rigVersion == .articulated, item.surface == .floor else { throw invalid }
            }
            if item.prop == .rollingBall {
                guard item.rigVersion == .articulated, item.surface == .mat,
                      item.alternating, item.hasMirror else { throw invalid }
            }
            if item.prop == .handBand {
                guard item.rigVersion == .articulated,
                      item.surface == .floor || item.surface == .mat || item.surface == .chair else { throw invalid }
            }
            if item.surface == .pullUpBar {
                guard item.rigVersion == .articulated, item.prop == .none else { throw invalid }
            }
            if item.prop.usesTube || item.prop == .jumpRope {
                guard item.rigVersion == .articulated, item.surface == .floor,
                      !item.hasMirror, !item.alternating else { throw invalid }
            }
            if item.prop == .turnover, item.alternating || item.pairedBells == true { throw invalid }
            if item.sideSet != nil {
                guard item.warmupFor != nil, !item.alternating, item.hasMirror else { throw invalid }
            }
            if let slopes = item.viewSlopes {
                guard slopes.count == orbitAngles.count,
                      slopes.allSatisfy({ $0.min() > 0 && $0.max() < 1 }) else { throw invalid }
            }
            let frameBytes = stride * item.count * 4
            let storage: MotionStorage
            if version == 1 {
                let length = frameBytes * (item.hasMirror ? 2 : 1)
                guard offset + length <= data.count - 32 else { throw invalid }
                var samples = [Float](repeating: 0, count: length / 4)
                let start = data.startIndex + offset
                _ = samples.withUnsafeMutableBytes {
                    data.copyBytes(to: $0, from: start..<(start + length))
                }
                guard MotionSamples.valid(samples) else { throw invalid }
                storage = .original(samples)
                offset += length
            } else {
                decodedBytes += frameBytes
                guard decodedBytes <= 512 << 20, offset + 4 <= data.count - 32 else { throw invalid }
                let length = field(offset)
                offset += 4
                guard length > 0, length <= MotionSamples.maximumBytes(frameBytes),
                      offset + length <= data.count - 32 else { throw invalid }
                let start = data.startIndex + offset
                let bytes = data.subdata(in: start..<(start + length))
                storage = .compressed(try MotionSamples(compressed: bytes, count: item.count))
                offset += length
            }
            // Four flashes per step are unreadable at running cadence. Hold the
            // key position's cue for fast cycles and keep all four for scrubbing.
            let boundaries = item.stops.dropFirst() + [1]
            let rapid = zip(item.stops, boundaries).contains { ($1 - $0) * item.duration < 0.8 }
            result[item.id] = ExerciseMotion(entry: item, storage: storage, playbackCue: rapid ? item.cues[2] : nil)
        }
        guard !result.isEmpty, offset == data.count - 32 else { throw invalid }
        return result
    }

    public typealias Playhead = (progress: Double, mirrored: Bool)

    public func playhead(after elapsed: TimeInterval, from start: Playhead = (0, false)) -> Playhead {
        // A paused seek to the final tick belongs to this side until time advances.
        guard elapsed > 0 else { return start }
        let cycles = start.progress + elapsed / duration
        let switchSides = alternating && cycles.truncatingRemainder(dividingBy: 2) >= 1
        return (cycles.truncatingRemainder(dividingBy: 1), start.mirrored != switchSides)
    }

    // Keep the full rep on one side. Allow three seconds to change stance
    // without adding time to the warm-up or cutting a rep in half.
    public func timedSet(elapsed: TimeInterval, seconds: Int) -> (position: Playhead, switching: Bool)? {
        guard let sideSet = entry.sideSet, seconds > 0 else { return nil }
        let half = Double(seconds) / 2
        let change = min(1.5, half / 4)
        let work = half - change
        let second = elapsed >= half
        let local = second ? elapsed - half - change : elapsed
        let time = max(0, min(local, work))
        let progress: Double
        switch sideSet {
        case .reps:
            let reps = max(1, (work / duration).rounded())
            progress = (time / work * reps).truncatingRemainder(dividingBy: 1)
        case .hold:
            // Preserve the authored approach and release. Extend only the hold.
            let edge = min(duration, work) / 2
            progress = (min(time, edge) + max(0, time - (work - edge))) / (2 * edge)
        }
        return ((progress, second), abs(elapsed - half) < change)
    }

    public func teachingIndex(at progress: Double) -> Int {
        stops.lastIndex { $0 <= progress + 1e-9 } ?? 0
    }

    public func cue(at progress: Double, playing: Bool) -> String {
        if playing, let playbackCue { return playbackCue }
        return cues[teachingIndex(at: progress)]
    }

    public func pose(at progress: Double, mirrored: Bool = false) -> AthletePose {
        let reflected = mirrored && entry.hasMirror
        let t = max(0, min(1, progress)) * Double(entry.count - 1)
        let frame = min(Int(t), entry.count - 2)
        let base: Int, samples: [Float], reflect: Bool
        switch storage {
        case let .original(track):
            samples = track
            base = (frame + (reflected ? entry.count : 0)) * Self.stride
            reflect = false
        case let .compressed(track):
            samples = track.values()
            base = frame * Self.stride
            reflect = reflected
        }
        let fraction = t - Double(frame)
        func value(_ index: Int, sign: Double = 1) -> Double {
            let a = sign * Double(samples[base + index])
            let b = sign * Double(samples[base + Self.stride + index])
            return a + fraction * (b - a)
        }
        typealias Point = AthletePose.Point
        func point(_ index: Int) -> Point {
            guard reflect else { return Point(value(3*index), value(3*index+1), value(3*index+2)) }
            // Mirror before interpolation, as in an explicit WBMP 1 track.
            // The two shoe axes always point toward positive X.
            var joint = index
            if (3...22).contains(index) { joint += index < 13 ? 10 : -10 }
            let sign = index == 11 || index == 21 ? -1.0 : 1.0
            return Point(value(3*joint, sign: -sign), value(3*joint+1, sign: sign), value(3*joint+2, sign: sign))
        }
        func optional(_ index: Int) -> Point? {
            let p = point(index)
            return p == .zero ? nil : p
        }
        func side(_ i: Int) -> AthletePose.Side {
            let hand: AthletePose.Side.Hand
            switch prop {
            case .none, .thighBand, .calfBand, .ankleBand, .heelStraps, .toeStraps, .rearCradle:
                if surface == .wall { hand = .wall }
                else if surface == .rower || surface.usesPedals || surface == .headUpBoard || surface == .pullUpBar {
                    hand = .handle
                }
                else if entry.fists == true { hand = .fist }
                else if entry.relaxedHands == true { hand = .relaxed }
                else { hand = .open(rigVersion) }
            case .palmStraps: hand = .open(rigVersion)
            case .medicineBall: hand = .ball(cup: 1)
            case .rollingBall, .freeMedicineBall, .slamBall:
                // A cupped palm landmark is 147.46 mm from the centre of a 230 mm ball.
                let gap = Float(simd_distance(point(i+7), point(23)))
                if prop == .rollingBall {
                    // Only the hand reaching for the ball leaves its support on the mat.
                    hand = gap < 0.235 ? .ball(cup: 1 - simd_smoothstep(0.1476, 0.235, gap)) : .open(rigVersion)
                } else {
                    // Leave the fingers curved to receive or pick up the ball.
                    hand = .ball(cup: 1 - 0.65 * simd_smoothstep(0.1476, 0.302, gap))
                }
            case .hipDumbbell, .bandedHipDumbbell: hand = .relaxed
            case .barbell: hand = .barbell
            case .freeDumbbell:
                // While carried the grip and handle share the exact same samples.
                let gap = Float(simd_distance(point(i+7), point(23)))
                let plant = entry.relaxedHands == false
                if gap == 0 {
                    hand = .handle
                } else if gap < AthletePose.Side.Hand.releaseDistance {
                    hand = .releasing(gap, toOpenPalm: plant)
                } else {
                    hand = plant ? .open(rigVersion) : .relaxed
                }
            case .single, .bell, .rack, .turnover:
                let both = prop != .single && entry.pairedBells == true
                if both || (i == 3) == reflected {
                    hand = .handle
                } else if entry.fists == true {
                    hand = .fist
                } else {
                    // Existing one-arm lifts omit this setting. A get-up needs the free palm open on the mat.
                    hand = entry.relaxedHands == false ? .open(rigVersion) : .relaxed
                }
            case .pair, .shared, .shortBar, .hanging, .swing, .horns, .chopTrace, .straps,
                 .battleRopes, .invertedRopes, .resistanceTube, .splitTube, .handBand, .jumpRope: hand = .handle
            }
            return .init(hip: point(i), knee: point(i+1), ankle: point(i+2), toe: point(i+3),
                  shoulder: point(i+4), elbow: point(i+5), wrist: point(i+6), fingers: point(i+7),
                  shoeAxis: optional(i+8), gripAxis: optional(i+9), hand: hand)
        }
        func angle(_ samples: [Float]?) -> Float {
            guard let samples else { return 0 }
            return samples[frame] + Float(fraction) * (samples[frame+1] - samples[frame])
        }
        let direction: Float = reflected ? -1 : 1
        let bend: AthletePose.Bend
        if let lateral = entry.lateralBend {
            bend = .lateral(angle(lateral) * direction)
        } else {
            bend = .forward(angle(entry.spineBend))
        }
        return AthletePose(pelvis: point(0), chest: point(1), head: point(2), sides: [side(3), side(13)],
                           weight: optional(23), surface: surface, spineBend: bend,
                           headTurn: angle(entry.headTurn) * direction,
                           headOnMat: entry.headOnMat == true,
                           oppositeView: reflected && switchesHalfway,
                           target: SIMD3<Float>(Point(value(72), value(73), value(74))), distance: Float(value(75)))
    }

    public static let orbitLimit = 75.0
    static let orbitAngles = Array(Swift.stride(from: -orbitLimit, through: orbitLimit, by: 15.0))

    // Each slope encloses the full rep on both sides. The lens only changes
    // when the user turns the camera or the layout changes.
    public func verticalFieldOfView(aspect: Double, orbit: Double) -> Double {
        guard let slopes = entry.viewSlopes, aspect > 0 else { return 37 }
        let angle = min(Self.orbitLimit, max(-Self.orbitLimit, orbit))
        let position = (angle + Self.orbitLimit) * Double(slopes.count - 1) / (2 * Self.orbitLimit)
        let index = min(Int(position), slopes.count - 2)
        let fraction = Float(position - Double(index))
        let slope = slopes[index] + fraction * (slopes[index + 1] - slopes[index])
        return atan(max(Double(slope.x) / aspect, Double(slope.y))) * 360 / .pi
    }

    public func camera(for pose: AthletePose, orbit: Double) -> (target: SIMD3<Float>, eye: SIMD3<Float>) {
        let azimuth = pose.oppositeView ? -entry.azimuth : entry.azimuth
        let yaw = (azimuth + Float(orbit)) * .pi / 180
        let z = cos(yaw)
        let margin = entry.rearMargin * max(0,-z) + (entry.rearMargin > 0 ? 0.21 * (abs(z) - abs(cos(entry.azimuth * .pi / 180))) : 0)
        let height = entry.elevation.map { tan($0 * .pi / 180) } ?? 0.21
        return (pose.target, pose.target + SIMD3(sin(yaw),height,z) * (pose.distance + margin))
    }
}
