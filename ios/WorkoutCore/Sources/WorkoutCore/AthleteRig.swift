import simd

/// Absolute bone transforms in metres, matching the athlete's bind pose.
/// Flat transforms keep planted contacts independent of the spine chain.
public enum AthleteRig {
    public typealias Point = SIMD3<Float>
    public enum Version: Int, Decodable, Sendable { case original = 1, articulated = 2 }

    // First segment, bisector and longitudinal axis of each elbow and knee.
    static let hinges = [(10, 27, 0), (5, 28, 1), (19, 33, 0), (14, 34, 1)]

    public static let bind: [Point] = {
        var points: [Point] = [[0,0.93,0], [0,1.08,0], [0,1.29,0], [0,1.50,0], [0,1.668,0]]
        for sign: Float in [-1, 1] {
            points += [[sign * 0.105,0.93,0], [sign * 0.105,0.505,0],
                       [sign * 0.105,0.08,0], [sign * 0.105,0.036,0.16],
                       [sign * 0.08,1.45,0], [sign * 0.185,1.45,0],
                       [sign * 0.485,1.45,0], [sign * 0.765,1.45,0], [sign * 0.835,1.45,0]]
        }
        // WBAT 2 appends controls so earlier meshes keep their original bone indices.
        for sign: Float in [-1, 1] {
            points += [[sign * 0.8495,1.4335,0], [sign * 0.8825,1.4335,0],
                       [sign * 0.9025,1.4335,0], [sign * 0.793,1.439,0.028],
                       [sign * 0.485,1.45,0], [sign * 0.105,0.505,0]]
        }
        for (_, pivot, _) in hinges {
            points += [points[pivot], points[pivot]]
        }
        for wrist in [12, 21] {
            points += [points[wrist], points[wrist]]
        }
        for (first, sign) in [(23, Float(-1)), (29, Float(1))] {
            for _ in 0..<3 {
                points += [points[first + 1], points[first + 2]]
            }
            points.append(Point(sign * 0.81791, 1.43321, 0.04885))
        }
        points.append(points[0])
        points += [points[10], points[19]] // Underarms
        points += [points[10], points[19]] // Biceps
        points += [points[0], points[5], points[14]] // Shorts
        return points
    }()

    /// A linear blend of two opposing bones collapses the joint cross section.
    /// Follow the bisector of the long axes without blending in the wrist twist.
    private static func fold(_ proximal: simd_float4x4, _ distal: simd_float4x4, axis: Int) -> simd_float4x4 {
        let a = proximal[axis], b = distal[axis]
        let start = Point(a.x, a.y, a.z)
        let middle = simd_normalize(start + Point(b.x, b.y, b.z))
        var pose = simd_float4x4(simd_quatf(from: start, to: middle) * simd_quatf(proximal))
        pose.columns.3 = distal.columns.3
        return pose
    }

    /// Settle the palm heel and finger pads together. Wrist landmarks sit
    /// 47 mm above the mat, but the heel of the open hand is 37.5 mm thick.
    private static func plantPalm(_ palm: Int, sign: Float, surface: ExerciseMotion.Surface,
                                  bones: inout [simd_float4x4]) -> Float {
        let wrist = palm - 1
        let wall = surface == .wall
        let normal: Point = wall ? [0,0,-1] : [0,1,0]
        let point = bones[wrist][3]
        var gap = wall ? ExerciseMotion.wallZ - point.z : point.y
        if let size = surface.platformSize, abs(point.x) < size.x / 2, abs(point.z) < size.z / 2 {
            gap -= size.y
        }
        let clearance = max(0, gap - 0.047)
        let facing = simd_dot(bones[palm][1], SIMD4(normal, 0))
        let contact = simd_smoothstep(0.65, 0.94, facing) * (1 - simd_smoothstep(0, 0.1, clearance))
        guard contact > 0 else { return 0 }

        let axis = bones[palm][0]
        let forward = simd_normalize(Point(axis.x, axis.y, axis.z) - normal * simd_dot(axis, SIMD4(normal, 0)))
        let lateral = simd_cross(forward, normal)
        let x = simd_normalize(forward - sign * 0.079 * normal)
        let flat = simd_float3x3(columns: (x, simd_cross(lateral, x), lateral))
        let turn = simd_slerp(simd_quatf(bones[palm]), simd_quatf(flat), contact)
        var heel = bones[wrist][3]
        heel += contact * (0.0375 + clearance - gap) * SIMD4(normal, 0)
        bones[wrist] = simd_float4x4(turn)
        bones[wrist][3] = heel
        bones[palm] = bones[wrist]
        bones[palm][3] = bones[wrist] * SIMD4(sign * 0.07, 0, 0, 1)
        return contact
    }

    private static func digits(_ hand: AthletePose.Side.Hand, palm: Int, sign: Float,
                               surface: ExerciseMotion.Surface, bones: inout [simd_float4x4]) {
        // The three hinges flex about the centres of the phalanges. The thumb
        // opposes them rather than bending through the transverse bar.
        let flexion: SIMD3<Float>
        let opposition: Float
        var thumbRoll: Float?
        let relaxed: SIMD3<Float> = [0.25, 0.33, 0.19]
        switch hand {
        case .open(.original): flexion = .zero; opposition = 0
        case .open(.articulated), .wall:
            let contact = plantPalm(palm, sign: sign, surface: surface, bones: &bones)
            var grip: Float = 0
            if contact > 0, let size = surface.platformSize {
                // The middle knuckles clear the front edge on a dip. Keep
                // both hands flat when the fingers still have support.
                let wrist = bones[palm - 1][3]
                let edge = size.z / 2 - wrist.z
                if wrist.y > size.y, abs(wrist.x) < size.x / 2, edge > 0 {
                    let knuckle = sign * 0.1175 * bones[palm][0].z - 0.044 * abs(bones[palm][2].z)
                    grip = simd_smoothstep(0.0005, 0.003, knuckle - edge)
                }
            }
            flexion = contact * simd_mix([0.205, -0.185, 0], [0.196, 1.23, 0.15], SIMD3(repeating: grip))
            opposition = 0
        case .relaxed: flexion = relaxed; opposition = 0
        case .fist: flexion = [76, 98, 61] * (Float.pi / 180); opposition = 1
        case .ball(let cup):
            flexion = [0.602, 0.169, 0.055] * cup
            opposition = 0.110 * cup
            thumbRoll = 0.443 * cup
        case .barbell:
            // Close the knuckles farther round a 28 mm shaft than a dumbbell.
            bones[palm].columns.3 = bones[palm] * SIMD4(-sign * 0.00045, 0.0458, 0, 1)
            flexion = [1.285, 1.20, 0.743]
            opposition = 1
        case .handle, .releasing:
            // The landmark lies on the handle axis. Fit the palm and pads
            // around the 32–34 mm grip, leaving the wrist where it was solved.
            let gap: Float
            let released: SIMD3<Float>
            if case let .releasing(distance, open) = hand {
                gap = distance
                released = open ? .zero : relaxed
            } else {
                gap = 0
                released = relaxed
            }
            // Uncurl past the shaft first. Keep the thumb between the plates
            // until the fingertips can pass over the handle.
            let remaining = max(0, 1 - gap / 0.08)
            let opening = 1 - remaining * remaining * remaining
            let clear = simd_smoothstep(0.09, AthletePose.Side.Hand.releaseDistance, gap)
            let offset = SIMD3(-sign * 0.0025, 0.047 + 0.007 * opening, 0) * (1 - clear)
            bones[palm].columns.3 = bones[palm] * SIMD4(offset, 1)
            let reach = simd_mix([1.096, 1.196, 0.691], [0.10, 0.13, 0.10], SIMD3(repeating: opening))
            flexion = simd_mix(reach, released, SIMD3(repeating: clear))
            opposition = 1 - clear
        }
        var parent = palm
        for i in 0..<3 {
            let rotation = simd_quatf(angle: -sign * flexion[i], axis: [0,0,1])
            var segment = bones[parent] * simd_float4x4(rotation)
            segment.columns.3 = bones[parent] * SIMD4(bind[bones.count] - bind[parent], 1)
            parent = bones.count
            bones.append(segment)
        }
        let sweep = simd_quatf(angle: -sign * 0.548 * opposition, axis: [0,0,1])
        let roll = simd_quatf(angle: thumbRoll ?? 1.027 * opposition, axis: [1,0,0])
        var thumb = bones[palm] * simd_float4x4(sweep * roll)
        let base = bind[bones.count] - bind[palm] + Point(-sign * 0.005, 0.003, 0.011) * opposition
        thumb.columns.3 = bones[palm] * SIMD4(base, 1)
        bones.append(thumb)
    }

    /// A fist closes on the palm. The shorter digits bend sooner and
    /// converge on the middle finger. Around a bar the knuckles stay parallel.
    private static func closeFingers(_ hand: AthletePose.Side.Hand, palm: Int, first: Int, sign: Float,
                                     bones: inout [simd_float4x4]) {
        let knuckle = bones[first], middle = bones[first + 1], tip = bones[first + 2]
        let across = bones[palm][2]
        // Shift of the two hinges and inward travel of each pad, in metres.
        let offsets: [SIMD4<Float>] = [
            [-0.004, -0.007, -0.004, -0.0085], // index
            [-0.002, -0.004,  0.0045, 0.0092], // ring
            [-0.012, -0.020,  0.0155, 0.019]   // little
        ]
        for (index, offset) in offsets.enumerated() {
            var proximal = middle, distal = tip
            if hand == .fist {
                let shift = (knuckle[0] - middle[0]) * (sign * offset.x)
                proximal.columns.3 += shift + across * offset.z
                distal.columns.3 += shift + (middle[0] - tip[0]) * (sign * offset.y) + across * offset.w
            } else if case .ball(let cup) = hand {
                // Cup the outer digits to fit a 230 mm sphere.
                let curl: SIMD3<Float> = [0.245, -0.006, 0.354]
                let bend = simd_float4x4(simd_quatf(angle: -sign * curl[index] * cup, axis: [0,0,1]))
                proximal = middle * bend
                distal = tip * bend
                distal.columns.3 = proximal * SIMD4(bind[first + 2] - bind[first + 1], 1)
            }
            bones += [proximal, distal]
        }
        // Preserve the thumb web while the tip rests across the index
        // and middle fingers (Morgan & Carrier, J Exp Biol 216, fig. 1).
        var thumb = bones[first + 3]
        if hand == .fist {
            let sweep = simd_quatf(angle: sign * 33 * .pi / 180, axis: [0,0,1])
            let yaw = simd_quatf(angle: sign * 96 * .pi / 180, axis: [0,1,0])
            thumb = bones[palm] * simd_float4x4(yaw * sweep)
            thumb.columns.3 = bones[palm] * SIMD4(-sign * 0.020, -0.077, 0.043, 1)
        } else {
            thumb.columns.3 = thumb * SIMD4(bind[bones.count] - bind[first + 3], 1)
        }
        bones.append(thumb)
    }

    // Turn the inner sleeve partway with the arm. Anchor the fabric at
    // the lower ribs, letting a lowered arm press it in and back.
    private static func underarm(chest: simd_float4x4, arm: simd_float4x4, sign: Float) -> simd_float4x4 {
        let rotation = simd_slerp(simd_quatf(chest), simd_quatf(arm), 0.54)
        var panel = simd_float4x4(rotation)
        let outward = simd_dot(arm[0], chest[0])
        let down = -sign * simd_dot(arm[0], chest[1])
        let forward = sign * simd_dot(arm[0], chest[2])
        let pressure = (1 - simd_smoothstep(-0.215, 0.20, outward)) * simd_smoothstep(-0.12, 0.49, down)
        let anchor = 0.04 * panel[0] + (0.17 * sign) * panel[1]
        let stretch = 0.086 - simd_dot(anchor, chest[0])
        // A shrug closes the gap between the cuff and the rib cage.
        let rise = max(0, simd_dot(arm[3] - chest[3], chest[1]) - 0.16)
        let inset = stretch + 0.108 * pressure + 0.04 * forward * forward + 0.32 * rise * max(0, down)
        panel.columns.3 = arm[3] - (sign * inset) * chest[0] - (0.2 * forward * pressure) * chest[2]
        return panel
    }

    // The seat presses flat against a support. Once the hips clear its
    // edge the shorts should look the same as in a standing squat.
    private static func seatClearance(_ pelvis: Point, surface: ExerciseMotion.Surface) -> Float {
        if let size = surface.platformSize {
            return min(pelvis.y, max(pelvis.y - size.y, abs(pelvis.z) - size.z / 2))
        }
        switch surface {
        case .bench:
            let pad = ExerciseMotion.Bench.flat.back
            let offset = pelvis - pad.center
            return min(pelvis.y, max(offset.y - pad.size.y / 2, abs(offset.z) - pad.size.z / 2))
        case .feetUpBoard, .headUpBoard:
            let pad = ExerciseMotion.Bench.board.back
            return pad.rotation.inverse.act(pelvis - pad.center).y - pad.size.y / 2
        case .wall:
            return min(pelvis.y, ExerciseMotion.wallZ - pelvis.z)
        case .reclined, .rower, .bike, .airBike:
            return 0
        default:
            return pelvis.y
        }
    }

    public static func transforms(_ pose: AthletePose) -> [simd_float4x4] {
        let pelvis = Point(pose.pelvis), chest = Point(pose.chest)
        let up = simd_normalize(chest - pelvis)
        let hips = simd_normalize(Point(pose.sides[1].hip - pose.sides[0].hip))
        let shoulders = simd_normalize(Point(pose.sides[1].shoulder - pose.sides[0].shoulder))
        var result = [simd_float4x4]()
        result.reserveCapacity(bind.count)
        func bone(_ origin: Point, right: Point, vertical: Point, alongArm: Bool = false) {
            let z = simd_normalize(simd_cross(right, vertical))
            let x = alongArm ? simd_normalize(right) : simd_normalize(simd_cross(vertical, z))
            let y = simd_cross(z, x)
            result.append(simd_float4x4(SIMD4(x,0), SIMD4(y,0), SIMD4(z,0), SIMD4(origin,1)))
        }
        // The 52 cm spinal arc shortens its end-to-end chord as the back
        // rounds. The hands, knees and shoulder endpoints remain independent.
        let front = simd_normalize(simd_cross(hips, up))
        let (bend, direction) = switch pose.spineBend {
        case .forward(let angle): (angle, front)
        case .lateral(let angle): (angle, simd_cross(up, front))
        }
        func spine(_ length: Float, across: Point) {
            guard abs(bend) > 0.001 else {
                bone(pelvis + length * up, right: across, vertical: up)
                return
            }
            let angle = bend * (length / 0.52 - 0.5)
            let rise = sin(angle) + sin(bend / 2)
            let depth = cos(bend / 2) - cos(angle)
            let p = pelvis + (0.52 / bend) * (rise * up + depth * direction)
            bone(p, right: across, vertical: cos(angle) * up + sin(angle) * direction)
        }
        spine(0, across: hips)
        spine(0.15, across: hips + shoulders)
        spine(0.36, across: shoulders)
        let upper = cos(bend / 2) * up + sin(bend / 2) * direction
        let neck = chest + 0.05 * upper
        let gaze = pose.headOnMat ? Point(0,0,-1) : simd_normalize(Point(pose.head) - neck)
        // Keep the eyes on the target while the shoulders rotate.
        let face = simd_quatf(angle: pose.headTurn, axis: gaze).act(shoulders)
        bone(neck, right: shoulders + face, vertical: upper + gaze)
        bone(Point(pose.head), right: face, vertical: gaze)
        for (index, limb) in pose.sides.enumerated() {
            let sign: Float = index == 0 ? -1 : 1
            let hip = Point(limb.hip), knee = Point(limb.knee)
            let ankle = Point(limb.ankle), toe = Point(limb.toe)
            let shoulder = Point(limb.shoulder), elbow = Point(limb.elbow)
            let wrist = Point(limb.wrist), hand = Point(limb.fingers)
            let hinge = simd_cross(hip - knee, knee - ankle)
            let kneeAxis = simd_length(hinge) < 0.0001 ? hips : hinge
            bone(hip, right: kneeAxis, vertical: hip - knee)
            bone(knee, right: kneeAxis, vertical: knee - ankle)
            let direction = simd_normalize(toe - ankle)
            let lateral = limb.shoeAxis.map { Point($0) } ?? simd_normalize(simd_cross(Point(0,1,0), direction))
            let sole = simd_cross(direction, lateral) - 0.275 * direction
            bone(ankle, right: lateral, vertical: sole)
            // Let the toe roll off the floor as the shoe lifts. A foot resting
            // on its outside edge or instep does not bend onto the ball.
            var clearance = max(0, toe.y - 0.036)
            if let size = pose.surface.platformSize {
                // Distance to the finite tread keeps the sole rolling
                // continuously as the toe travels over the edge.
                let dx = max(0, abs(toe.x) - size.x / 2)
                let dz = max(0, abs(toe.z) - size.z / 2)
                clearance = min(clearance, simd_length(Point(dx, clearance - size.y, dz)))
            }
            // A tucked foot can pass through vertical before the toe has
            // unrolled. Broaden that transition over the first 5 cm of lift.
            // A pointed foot (shin aligned with the shoe) rests on the instep.
            let alignment = simd_dot(simd_normalize(ankle - knee), direction)
            let tucked = 1 - simd_smoothstep(0.07, 0.27, alignment)
            let release = min(0.5, 10 * clearance) * tucked
            let onSole = simd_smoothstep(-release, 0.18, sole.y) * (1 - abs(lateral.y))
            // A gentle release keeps the tread level during the last millimetres of contact.
            let rollOff = clearance * clearance / (0.01 + clearance)
            let contact = pose.surface.usesPedals ? 0 : onSole * exp(-rollOff / 0.08)
            // The strap fixes the ball of the foot to the stretcher while the heel lifts.
            let toeUp = pose.surface == .rower ? ExerciseMotion.Rower.normal
                : simd_mix(sole, Point(0,1,0), Point(repeating: contact))
            bone(toe, right: lateral, vertical: toeUp)

            // Use Ludewig et al.'s clavicular and scapular excursions to move
            // the shoulder cap without displacing a planted hand or a weight.
            let arm = simd_normalize(elbow - shoulder) * sign
            let elevation = acos(simd_clamp(-sign * simd_dot(upper, arm), -1, 1))
            let lift = simd_smoothstep(Float(0), Float.pi * 0.85, elevation)
            let radians = lift * .pi / 180
            let anterior = simd_normalize(simd_cross(shoulders, upper))
            let collar = simd_quatf(angle: sign * radians * 16, axis: upper)
                * simd_quatf(angle: sign * radians * 6, axis: anterior)
            let cap = simd_quatf(angle: sign * radians * 2, axis: upper)
                * simd_quatf(angle: sign * radians * 39, axis: anterior)
                * simd_quatf(angle: -radians * 21, axis: shoulders)
            let clavicle = shoulders * (sign * 0.08)
            let pivot = shoulders * (sign * 0.028)
            let center = chest + collar.act(clavicle) + cap.act(pivot) - pivot
            bone(center, right: cap.act(shoulders), vertical: cap.act(upper))

            let forearm = simd_normalize(wrist - elbow) * sign
            let sleeve = simd_quatf(from: shoulders, to: arm).act(upper)
            bone(shoulder, right: arm, vertical: sleeve, alongArm: true)
            let forearmNormal = simd_quatf(from: arm, to: forearm).act(sleeve)
            bone(elbow, right: forearm, vertical: forearmNormal, alongArm: true)

            // Pronation changes the grip independently of elbow flexion.
            let palm = (hand - wrist) * sign
            let swing = simd_quatf(from: Point(1,0,0), to: simd_normalize(palm))
            let normal = limb.gripAxis.map { simd_cross(Point($0), palm) } ?? swing.act([0,1,0])
            bone(wrist, right: palm, vertical: normal, alongArm: true)
            if limb.hand.holdsHandle, let axis = limb.gripAxis {
                bone(hand, right: simd_cross(normal, Point(axis)), vertical: normal, alongArm: true)
            } else {
                bone(hand, right: palm, vertical: normal, alongArm: true)
            }
        }
        for (index, limb) in pose.sides.enumerated() {
            let sign: Float = index == 0 ? -1 : 1
            let hip = index == 0 ? 5 : 14
            digits(limb.hand, palm: hip + 8, sign: sign, surface: pose.surface, bones: &result)
            result.append(fold(result[hip+5], result[hip+6], axis: 0))
            result.append(fold(result[hip], result[hip+1], axis: 1))
        }
        // In deep flexion the crease spreads beyond the middle ring. Turn
        // each flank towards the bisector gradually to avoid a snap at 90°.
        for (proximal, pivot, axis) in hinges {
            let cosine = simd_dot(result[proximal][axis], result[proximal + 1][axis])
            let angle = acos(simd_clamp(cosine, -1, 1)) * 180 / Float.pi
            let weight = simd_smoothstep(Float(60), 170, angle)
            let bend = simd_quatf(result[pivot])
            for index in [proximal, proximal + 1] {
                var ring = simd_float4x4(simd_slerp(simd_quatf(result[index]), bend, weight))
                ring.columns.3 = result[pivot].columns.3
                result.append(ring)
            }
        }
        // Extend the palm's roll up the forearm without transmitting its
        // bend. Keep the heel of the hand on the ground as the wrist folds.
        for (side, wrist) in [(0, 12), (1, 21)] {
            let distal = result[wrist]
            let a = distal[0], b = result[wrist - 1][0]
            let roll = simd_quatf(from: Point(a.x, a.y, a.z), to: Point(b.x, b.y, b.z))
            var proximal = simd_float4x4(roll * simd_quatf(distal))
            proximal.columns.3 = SIMD4(Point(pose.sides[side].wrist), 1)
            var middle = fold(proximal, distal, axis: 0)
            middle.columns.3 = proximal.columns.3
            result += [proximal, middle]
        }
        for (side, limb) in pose.sides.enumerated() {
            closeFingers(limb.hand, palm: side == 0 ? 13 : 22, first: side == 0 ? 23 : 29,
                         sign: side == 0 ? -1 : 1, bones: &result)
        }
        // Both panels regain depth off a support. The lower one also
        // restores the length lost to linear skinning in hip flexion.
        var volume = result[0]
        let gap = seatClearance(pelvis, surface: pose.surface)
        volume.columns.3 -= 0.024 * simd_smoothstep(Float(0.171), 0.30, gap) * volume[2]
        var seat = volume
        let flexion = 1 - 0.5 * simd_dot(seat[1], result[5][1] + result[14][1])
        let clearance = simd_smoothstep(Float(0.108), 0.245, pose.surface.usesBoard ? gap : pelvis.y)
        seat.columns.3 -= 0.063 * clearance * flexion * seat[1]
        result.append(seat)
        result.append(underarm(chest: result[2], arm: result[10], sign: -1))
        result.append(underarm(chest: result[2], arm: result[19], sign: 1))
        // Project the forearm across the humerus so the bulge follows the
        // bend. In deep flexion it moves toward the shoulder to clear the crease.
        for (index, sign) in [(10, Float(-1)), (19, Float(1))] {
            var muscle = result[index]
            let upper = muscle[0], lower = result[index + 1][0]
            let cosine = simd_dot(upper, lower)
            let contraction = 1 - simd_smoothstep(-0.12, 0.97, cosine)
            let compression = 1 - simd_smoothstep(-0.84, -0.44, cosine)
            let bulge = (0.024 + 0.004 * compression) * (lower - cosine * upper)
            muscle.columns.3 += (sign * contraction) * (bulge - (0.045 * compression) * upper)
            result.append(muscle)
        }
        result.append(volume)

        // In a seated hip switch the thigh rotates inside the shorts.
        // Let the fabric slip around its axis without moving the knee.
        for hip in [5, 14] {
            let leg = result[hip]
            let twist = atan2(simd_dot(volume[0], leg[2]) - simd_dot(volume[2], leg[0]),
                              simd_dot(volume[0], leg[0]) + simd_dot(volume[2], leg[2]))
            let slip = -0.10 * twist * simd_smoothstep(0.7, 1.75, abs(twist))
            result.append(leg * simd_float4x4(simd_quatf(angle: slip, axis: [0, 1, 0])))
        }
        return result
    }
}
