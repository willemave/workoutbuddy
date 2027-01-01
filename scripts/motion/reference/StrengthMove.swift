import simd

public enum StrengthMove: String, CaseIterable, Sendable {
    case altRow = "alternating-dumbbell-row"
    case arnold = "arnold-press"
    case curl = "biceps-curl"
    case bicycle = "bicycle-crunch"
    case bird = "bird-dog"
    case narrowRow = "close-grip-dumbbell-row"
    case closePush = "close-grip-push-up"
    case closeSquat = "close-stance-single-dumbbell-squat"
    case curtsy = "curtsy-lunge"
    case bench = "dumbbell-chest-press"
    case press = "dumbbell-shoulder-press"
    case dbSquat = "dumbbell-squat"
    case floor = "floor-press"
    case frog = "frog-squat"
    case goblet = "goblet-squat"
    case hammer = "hammer-curl"
    case release = "hand-release-push-up"
    case deadlift = "kettlebell-deadlift"
    case kbPress = "kettlebell-overhead-press"
    case kbRow = "kettlebell-row"
    case kbSquat = "kettlebell-squat"
    case lateral = "lateral-lunge"
    case pike = "pike-push-up"
    case upDown = "plank-up-down"
    case rearRow = "rear-delt-row"
    case renegade = "renegade-row"
    case kneeLunge = "reverse-lunge-to-knee-raise"
    case angel = "reverse-snow-angel"
    case tap = "shoulder-tap"
    case raise = "side-arm-raise"
    case sideLunge = "side-lunge"
    case dip = "side-plank-dip"
    case singleDeadlift = "single-leg-deadlift"
    case singleHinge = "single-leg-hinge"
    case standing = "standing-elbow-to-knee"
    case stagger = "staggered-push-up"
    case triceps = "triceps-push-up"

    var cues: [String] {
        switch self {
        case .altRow: ["Hinge with both weights", "Pull one elbow back", "Keep the hips square", "Lower and switch arms"]
        case .arnold: ["Palms face you", "Open the elbows", "Press overhead", "Rotate back in"]
        case .curl: ["Palms forward", "Keep elbows tucked", "Curl toward shoulders", "Lower under control"]
        case .bicycle: ["Lift the shoulders", "Extend one leg", "Turn to the bent knee", "Return and alternate"]
        case .bird: ["Hands under shoulders", "Reach opposite limbs", "Stay level", "Return to all fours"]
        case .narrowRow: ["Hinge with palms facing", "Draw elbows in", "Pull to the waist", "Lower together"]
        case .closePush: ["Hands inside shoulders", "Brace the trunk", "Keep elbows close", "Press back up"]
        case .closeSquat: ["Hold one weight close", "Bend knees and hips", "Keep heels planted", "Stand tall"]
        case .curtsy: ["Stand tall", "Step back and across", "Bend both knees", "Drive through front foot"]
        case .bench: ["Plant both feet", "Lower the weights", "Keep wrists over elbows", "Press over chest"]
        case .press: ["Start at shoulders", "Drive both arms up", "Keep ribs down", "Return to shoulders"]
        case .dbSquat: ["Weights at sides", "Sit back", "Knees follow toes", "Push through both feet"]
        case .floor: ["Lie with knees bent", "Lower the bell", "Upper arm meets mat", "Press to the ceiling"]
        case .frog: ["Take a wide stance", "Open the knees", "Reach between feet", "Lift the hips"]
        case .goblet: ["Hold the bell at chest", "Sit between heels", "Stay tall", "Drive up"]
        case .hammer: ["Palms face thighs", "Keep a neutral grip", "Lift without swinging", "Lower slowly"]
        case .release: ["Brace in plank", "Lower together", "Lift palms briefly", "Replant and press"]
        case .deadlift: ["Stand over the bell", "Push hips back", "Bell between feet", "Stand through the hips"]
        case .kbPress: ["Rack one bell", "Brace and press", "Reach overhead", "Lower to rack"]
        case .kbRow: ["Hinge with one bell", "Draw elbow back", "Pull beside ribs", "Lower without twisting"]
        case .kbSquat: ["Rack the kettlebell", "Sit down", "Keep the chest lifted", "Push through feet"]
        case .lateral: ["Start tall", "Step wide", "Sit into the stepping leg", "Push to center"]
        case .pike: ["Lift hips high", "Bend the elbows", "Lower head between hands", "Press the floor away"]
        case .upDown: ["Start on hands", "Lower to one elbow", "Both forearms down", "Press up one arm at a time"]
        case .rearRow: ["Hold the hinge", "Open the elbows", "Squeeze upper back", "Return slowly"]
        case .renegade: ["Brace on dumbbells", "Pull one weight", "Keep hips steady", "Set it down"]
        case .kneeLunge: ["Hold weights at sides", "Step back and lower", "Push through front heel", "Drive rear knee up"]
        case .angel: ["Lie face down", "Sweep arms out", "Reach toward hips", "Sweep overhead"]
        case .tap: ["Brace in plank", "Shift onto one hand", "Touch opposite shoulder", "Return and switch"]
        case .raise: ["Stand tall", "Raise arms out", "Stop at shoulder height", "Lower slowly"]
        case .sideLunge: ["Set feet wide", "Shift to one side", "Keep far leg long", "Push back to center"]
        case .dip: ["Stack over forearm", "Lower the hips", "Hover above the mat", "Lift back into line"]
        case .singleDeadlift: ["Balance on one leg", "Send free leg back", "Reach toward ankle", "Return upright"]
        case .singleHinge: ["Soften stance knee", "Hinge over one hip", "Keep pelvis level", "Come back to standing"]
        case .standing: ["Stand with elbows wide", "Lift one knee", "Turn opposite elbow toward it", "Return tall"]
        case .stagger: ["Offset the hands", "Lower evenly", "Keep hips square", "Push away"]
        case .triceps: ["Hands under shoulders", "Bend elbows back", "Keep arms beside ribs", "Press to plank"]
        }
    }

    var alternating: Bool {
        switch self {
        case .altRow, .bicycle, .bird, .curtsy, .lateral, .sideLunge, .renegade, .tap, .standing, .kneeLunge, .upDown: true
        default: false
        }
    }

    var stops: [Double] {
        switch self {
        case .kneeLunge: [0, 0.34, 0.57, 0.78]
        case .upDown: [0, 0.24, 0.5, 0.8]
        default: [0, 0.25, 0.5, 1]
        }
    }

    public var onMat: Bool {
        switch self {
        case .bicycle, .bird, .floor, .closePush, .release, .pike, .upDown, .renegade, .angel, .tap, .dip, .stagger, .triceps: true
        default: false
        }
    }

    public enum Load: Sendable { case none, pair, shared, bell, rack, hanging }
    public var load: Load {
        switch self {
        case .altRow, .arnold, .curl, .narrowRow, .bench, .press, .dbSquat, .hammer, .rearRow, .renegade, .kneeLunge: .pair
        case .closeSquat: .shared
        case .deadlift, .goblet: .hanging
        case .kbPress, .kbSquat, .floor: .rack
        case .kbRow: .bell
        default: .none
        }
    }
}

private typealias Vector = AthletePose.Point
private let up = Vector(0,1,0)
private let front = Vector(0,0,1)
private let right = Vector(1,0,0)

extension ExerciseMotion {
    func strengthPose(_ move: StrengthMove, time: Double, side: Double) -> AthletePose {
        func ramp(_ start: Double, _ end: Double) -> Double {
            let t = min(1, max(0, (time - start)/(end - start)))
            return t*t*(3 - 2*t)
        }
        let rep = ramp(0,0.5) - ramp(0.5,1)
        let step = ramp(0,0.32) - ramp(0.68,1)
        let lunge = ramp(0,0.34) - ramp(0.34,0.64)
        let drive = ramp(0.57,0.78) - ramp(0.78,1)
        let down = ramp(0,0.4) - ramp(0.6,1)
        var root = up * 0.925
        var spine = up
        var across = right
        var width = 0.17
        var weight: Vector?
        var lean = 0.0
        switch move {
        case .dbSquat, .closeSquat, .frog, .goblet, .kbSquat:
            if move == .closeSquat { width = 0.09 }
            if move == .frog { width = 0.32 }
            if move == .goblet { width = 0.24 }
            let depth = (move == .frog ? 0.46 : 0.37) * rep
            root = Vector(0, min(0.925,0.93 - abs(width-0.105)*0.15) - depth, -0.65*depth)
            lean = (move == .frog ? 0.96 : 0.46)*rep
        case .curtsy, .kneeLunge:
            width = 0.12
            let dip = move == .curtsy ? rep : lunge
            root = Vector(-side*0.08*(dip + drive),0.925 - 0.39*dip,-0.32*dip)
            lean = 0.18*dip
        case .lateral, .sideLunge:
            let spread = move == .lateral ? step : 1
            width = 0.14 + spread*0.37
            let shift = 0.32*rep
            root.x = side*(shift + (move == .lateral ? spread*0.37 : 0))
            root.z = -0.22*rep
            root.y = 0.08 + sqrt(0.85*0.85 - pow(width-0.105+shift,2) - root.z*root.z)
            lean = rep*0.55
        case .singleHinge, .singleDeadlift:
            width = 0.12
            root = Vector(-side*0.06*rep,0.925-0.08*rep,-0.19*rep)
            lean = rep*(move == .singleDeadlift ? 1.4 : 1.23)
        case .deadlift:
            width = 0.26
            root = Vector(0,0.91-0.24*rep,-0.31*rep)
            lean = 1.30*rep
        case .kbRow, .altRow, .narrowRow, .rearRow:
            root = Vector(0,0.79,-0.24)
            lean = 1.1
        case .standing:
            root.x = -side*0.07*rep
            lean = 0.44*rep
            across = Vector(cos(rep*0.57),0,-side*sin(rep*0.57))
        case .bench, .floor, .bicycle:
            root = Vector(0,move == .bench ? 0.57 : 0.124,0)
            lean = -.pi/2 + (move == .bicycle ? 0.34 : 0)
            if move == .bicycle { across = Vector(cos(0.48*rep),-side*sin(0.48*rep),0) }
        case .angel:
            root = Vector(0,0.132,0)
            lean = .pi/2
        case .bird:
            root = Vector(0,0.484,0)
            lean = .pi/2
        case .dip:
            let angle = 0.38 + 0.27*rep
            spine = Vector(0,sin(angle),cos(angle))
            across = Vector(0,cos(angle),-sin(angle))
            root = Vector(0,0.348,0.46) - spine*0.52 + across*0.185
        case .pike:
            root = Vector(0,0.86-0.115*rep,-0.07-rep*0.08)
            lean = 2.12+0.39*rep
        case .closePush, .release, .stagger, .triceps, .upDown, .tap, .renegade:
            let angle: Double
            switch move {
            case .upDown: angle = 0.305 - 0.18*step
            case .tap: angle = 0.31
            case .renegade: angle = 0.355
            case .release: angle = 0.32 - 0.355*down
            default: angle = 0.31 - 0.31*rep
            }
            lean = .pi/2-angle
            root = Vector(0,0.17,-0.70) + Vector(0,sin(angle),cos(angle))*0.86
        default: break
        }
        if move != .dip { spine = Vector(0,cos(lean),sin(lean)) }
        let chest = root + spine*0.52
        if move.load == .shared || move == .goblet { weight = chest + Vector(0,-0.065,0.30) }
        if move == .deadlift { weight = chest + Vector(0,-0.567,0.245*(1-rep)) }
        let sides = [-1.0,1.0].map { sign -> AthletePose.Side in
            let active = sign == side
            let out = right*sign
            let hip = root + (move == .dip ? across : right)*(0.105*sign)
            let shoulder = chest + across*(0.185*sign)
            var ankle = out*width + up*0.08
            var foot = Vector(0,-0.044,0.16)
            var knee: Vector?
            var kneeBend = front + out*0.15
            switch move {
            case .lateral, .sideLunge:
                if move == .lateral { ankle.x += side*step*0.37 }
                kneeBend = front + out*0.28
            case .curtsy, .kneeLunge:
                if active {
                    let back = move == .curtsy ? step : lunge
                    ankle += Vector(move == .curtsy ? -sign*0.39*back : 0,0.09*back+0.055*sin(.pi*back),-0.74*back)
                    foot = simd_normalize(Vector(0,-0.044-0.09*back,0.16-0.064*back))*0.166
                    if move == .kneeLunge {
                        ankle += Vector(0,0.45*drive,0.38*drive)
                    }
                }
            case .standing where active:
                ankle += Vector(0,0.53*rep,0.38*rep)
            case .singleDeadlift where active, .singleHinge where active:
                ankle = hip - spine*(0.845-0.06*rep)
                kneeBend = Vector(0,-sin(lean),cos(lean))
                foot = Vector(0,-0.044,0.16)
            case .bench, .floor, .bicycle:
                ankle.z = move == .bench ? 0.60 : 0.57
                kneeBend = up
                if move == .bicycle {
                    ankle = Vector(sign*0.13,0.45,0.48 + (active ? -0.35 : 0.30)*rep)
                    foot = Vector(0,0.16,0.044)
                }
            case .angel:
                ankle = hip - front*0.85 + up*0.004
                foot = Vector(0,-0.09,-0.14)
                kneeBend = -up
            case .bird:
                let lift = active ? rep : 0
                knee = hip + Vector(0,-cos(lift*1.55),-sin(lift*1.55))*0.43
                let shin = simd_normalize(Vector(0,0.043*(1-lift),-1))
                ankle = hip + Vector(0,-cos(lift*1.55),-sin(lift*1.55))*0.43 + shin*0.43
                foot = Vector(0,-0.03,-0.163)
            case .dip:
                ankle = Vector(0,0.0525+(sign+1)*0.065,-0.81)
                foot = Vector(0.16,0,0.044)
                kneeBend = right
            case .pike:
                ankle = Vector(sign*0.13,0.13,-0.51)
                foot = Vector(0,-0.094,0.137)
            case .closePush, .release, .stagger, .triceps, .upDown, .tap, .renegade:
                ankle = hip - spine*0.86
                knee = hip - spine*0.43
                foot = Vector(0,-0.134,0.098)
            default: break
            }
            let kneePoint = knee ?? joint(from: hip, to: ankle, bend: kneeBend, upper: 0.43, lower: 0.43)
            var wrist = shoulder + Vector(sign*0.144,-0.55,0.08)
            var bend = out*0.3 - front
            let curlAngle = 0.34 + (move == .hammer ? 1.71 : 2.13)*rep
            var palm: Vector?
            var elbow: Vector?
            switch move {
            case .curl, .hammer:
                let forearm = Vector(0,-cos(curlAngle),sin(curlAngle))
                let arm = simd_normalize(out*(move == .hammer ? 0.58 : 0.17) - up + front*(move == .hammer ? 0.16 : 0.34)) * 0.30
                elbow = shoulder + arm
                wrist = shoulder + arm + forearm*0.28
            case .raise, .angel:
                let angle = move == .raise ? 1.5*rep+0.07 : 0.15 + 2.78*rep
                let direction = out*sin(angle) + (move == .raise ? -up : front)*cos(angle)
                wrist = shoulder + direction*0.578
                bend = move == .raise ? -front : up
            case .kbPress where active, .press, .arnold:
                let angle = -0.37 + 1.86*rep
                let opening = move == .arnold ? 1.26*(1-ramp(0,0.36)+ramp(0.64,1)) : 0
                let axis = out*cos(opening) + front*sin(opening)
                let rack = move == .kbPress ? 1-rep : 0
                let upper = move == .kbPress ? front*cos(1.49-2.30*rack) + up*sin(1.49-2.30*rack) : axis*cos(angle) + up*sin(angle)
                elbow = shoulder + upper*0.30
                wrist = shoulder + upper*0.30 + up*0.28
            case .floor where active, .bench:
                let angle = 1.51 - (move == .floor ? 1.73 : 1.95)*rep
                let upper = (out*0.8 + front*0.6)*cos(angle) + up*sin(angle)
                elbow = shoulder + upper*0.3
                wrist = shoulder + upper*0.3 + up*0.28
            case .floor:
                wrist = shoulder + Vector(sign*0.13,-0.055,0.55)
                bend = up
            case .kbRow where active, .altRow, .narrowRow, .rearRow:
                let pull = move == .altRow && !active ? 0 : rep
                let wide = move == .rearRow
                wrist = shoulder + Vector(sign*(wide ? 0.145+0.21*pull : 0.15),-0.554+0.36*pull,-0.21*pull)
                bend = out*(wide ? 1.8 : 0.3) - front
                palm = -up
            case .closePush, .release, .stagger, .triceps, .upDown, .tap, .renegade, .pike, .bird:
                var x = 0.235
                if move == .closePush { x = 0.118 }
                if move == .triceps { x = 0.185 }
                wrist = Vector(sign*x,0.047,0.47)
                bend = out*0.57 - front
                palm = Vector(0,-0.012,0.069)
                if move == .stagger { wrist.z += sign*0.08 + 0.06 }
                if move == .triceps || move == .closePush { bend = out*0.21 - front }
                if move == .release { wrist.y += down*0.055*(ramp(0.4,0.5)-ramp(0.5,0.6)) }
                if move == .pike { wrist.z = 0.21; bend = out*0.85 + up*0.85 - front*0.35 }
                if move == .upDown {
                    let lower = active ? ramp(0,0.25)-ramp(0.75,1) : ramp(0.25,0.5)-ramp(0.5,0.75)
                    wrist.z += 0.477*lower
                    wrist.y += 0.085*sin(.pi*lower)
                    bend = out*0.12 - front*(1-lower) - up*lower
                }
                if move == .tap && active {
                    wrist += Vector(-sign*0.34,0.415,0.095)*rep
                    palm = simd_normalize(Vector(-sign*rep,-0.17,1-rep))
                }
                if move == .renegade {
                    wrist.x += active ? sign*0.09*rep : 0
                    wrist.y = 0.154 + (active ? 0.37*rep : 0)
                    wrist.z -= active ? 0.28*rep : 0
                    palm = -up
                }
                if move == .bird {
                    wrist = Vector(sign*0.185,0.047,0.52)
                    if !active {
                        let angle = rep*1.56
                        wrist = shoulder + Vector(0,-cos(angle),sin(angle))*(0.437+0.133*rep*rep)
                        palm = Vector(0,-0.012*(1-rep),0.069)
                    }
                }
            case .dip:
                wrist = sign < 0 ? Vector(0.28,0.048,0.46) : shoulder + across*0.573
                if sign < 0 { elbow = Vector(0,0.048,0.46) }
                bend = front
                palm = sign < 0 ? right : across
            case .bicycle, .standing:
                wrist = shoulder + spine*0.17 - across*(sign*0.068)
                bend = across*sign + (active ? -spine : front)*rep
                palm = spine
            case .frog:
                wrist = shoulder + Vector(-sign*0.13,-0.52,0.19-0.09*rep)
                bend = -out*0.75 - front
            case .kbSquat where active, .lateral, .sideLunge, .curtsy:
                wrist = chest + Vector(sign*(move == .kbSquat ? 0.21 : 0.06),-0.04,0.31)
                bend = out*0.24-up
                palm = up
            default: break
            }
            if let weight {
                let grip = weight + right*(sign*0.052)
                wrist = grip - simd_normalize(grip-shoulder)*0.07
                bend = out*0.12 - up
            }
            let elbowPoint = elbow ?? joint(from: shoulder, to: wrist, bend: bend, upper: 0.30, lower: 0.28)
            var fingers = wrist + simd_normalize(palm ?? (wrist-elbowPoint))*0.07
            if let weight { fingers = weight + right*(sign*0.052) }
            let shoeAxis: Vector?
            switch move {
            case .angel, .bird, .bicycle: shoeAxis = right
            case .dip: shoeAxis = up
            default: shoeAxis = nil
            }
            let grip: Vector?
            switch move {
            case .curl: grip = out
            case .hammer: grip = Vector(0,sin(curlAngle),cos(curlAngle))*sign
            case .arnold:
                let roll = Double.pi*(1-rep)
                grip = -out*cos(roll) - front*sin(roll)
            case .press, .bench, .kbRow, .deadlift, .goblet, .closeSquat: grip = -out
            case .kbSquat, .kbPress, .floor:
                let forearm = simd_normalize(wrist-elbowPoint)
                let tilt = Self.rackTilt + (1-forearm.y)*0.12
                grip = active ? -out*cos(tilt) - forearm*sin(tilt) : nil
            case .dbSquat, .kneeLunge, .altRow, .narrowRow, .rearRow, .renegade: grip = front*sign
            default: grip = nil
            }
            return .init(hip: hip, knee: kneePoint, ankle: ankle, toe: ankle+foot,
                         shoulder: shoulder, elbow: elbowPoint, wrist: wrist, fingers: fingers, shoeAxis: shoeAxis, gripAxis: grip)
        }
        return AthletePose(pelvis: root, chest: chest, head: chest+spine*0.218, sides: sides, weight: weight)
    }
}

extension ExerciseMotion {
    public static let rackTilt = 1.1

    public var variant: StrengthMove? {
        if case let .strength(move) = movement { return move }
        return nil
    }

    public func camera(for pose: AthletePose, orbit: Double) -> (target: SIMD3<Float>, eye: SIMD3<Float>) {
        typealias Point = SIMD3<Float>
        if let cardio { return cardio.camera(orbit: orbit) }
        let prone = movement == .pushUp || variant?.onMat == true
        var azimuth = prone ? 74.0 : 58.0
        var target = Point(0,prone ? 0.40 : 0.5 * Float(pose.head.y + 0.12),
                           prone ? 0.10 : Float(pose.pelvis.z) * 0.72)
        var distance: Float = prone ? 2.95 : max(2.78, target.y * 3.72)
        switch variant {
        case .bench, .floor, .bird, .dip, .angel, .bicycle, .pike:
            target = Point(0,variant == .bench ? 0.65 : 0.49,0)
            distance = variant == .bird ? 3.62 : 3.58
        case .arnold, .press, .kbPress:
            target.y = 1.05
            distance = 3.96
            azimuth = 30
        case .sideLunge, .lateral:
            azimuth = 16
            distance = 3.31
            target.x = Float(pose.pelvis.x)*0.51
        case .frog, .goblet, .closeSquat, .raise, .standing, .curl, .hammer:
            azimuth = 30
            distance = max(2.88,distance)
        default: break
        }
        if movement == .chop { azimuth = -19; distance = 4.05 }
        let yaw = Float((azimuth + orbit) * .pi / 180)
        if movement == .lunge || variant == .kneeLunge || variant == .curtsy {
            distance += 0.52 * max(0,-cos(yaw)) + 0.21 * abs(cos(yaw))
        }
        return (target,target + Point(sin(yaw),0.21,cos(yaw)) * distance)
    }
}
