import simd

public enum CardioMove: String, CaseIterable, Sendable {
    case cross = "cross-punch"
    case double = "double-punch"
    case quick = "fast-feet"
    case kick = "front-kick"
    case high = "high-knee"
    case march = "high-knee-march"
    case jump = "jump-squat"
    case jack = "jumping-jack"
    case drive = "knee-drive"
    case shuffle = "lateral-shuffle"
    case climb = "mountain-climber"
    case overhead = "overhead-punch"
    case pivot = "pivot-punch"
    case jab = "punch"
    case sideKick = "side-kick"
    case step = "side-step"
    case skate = "skater"
    case skateStep = "skater-step"
    case reach = "squat-to-overhead-reach"
    case stepJack = "step-jack"
    case touch = "step-touch"

    var cues: [String] {
        switch self {
        case .cross: ["Guard your chin", "Turn through hips", "Reach across center", "Bring the hand home"]
        case .double: ["Hands at guard", "Punch once", "Reset and punch again", "Switch sides"]
        case .quick: ["Soft knees", "Quick light steps", "Pump the arms", "Stay low"]
        case .kick: ["Balance tall", "Chamber the knee", "Extend the heel", "Rebend and lower"]
        case .high: ["Start softly", "Drive one knee", "Spring from the other foot", "Land under hips"]
        case .march: ["Stand tall", "Lift one knee", "Swing the opposite arm", "Step down lightly"]
        case .jump: ["Set your stance", "Load the hips", "Jump straight up", "Land softly and stand"]
        case .jack: ["Feet together", "Jump apart", "Reach overhead", "Spring back in"]
        case .drive: ["Reach up", "Shift over one foot", "Pull hands to knee", "Extend again"]
        case .shuffle: ["Start low", "Lead sideways", "Bring the other foot across", "Shuffle back"]
        case .climb: ["Hands under shoulders", "Lift one foot", "Drive knee under chest", "Extend and switch"]
        case .overhead: ["Set your guard", "Rotate and reach", "Punch above shoulder", "Return to guard"]
        case .pivot: ["Soft knees", "Turn on the ball of foot", "Follow with the fist", "Reset your stance"]
        case .jab: ["Guard up", "Send one fist forward", "Keep free hand high", "Retract smoothly"]
        case .sideKick: ["Find your balance", "Lift the knee sideways", "Lead with heel", "Fold then stand"]
        case .step: ["Start tall", "Step out", "Shift your weight", "Return to center"]
        case .skate: ["Load one hip", "Bound sideways", "Land on one foot", "Spring back"]
        case .skateStep: ["Soft knees", "Step across", "Trail the free leg behind", "Return under control"]
        case .reach: ["Feet planted", "Sit down", "Stand and reach high", "Lower your arms"]
        case .stepJack: ["Arms at sides", "Step one foot out", "Reach both hands overhead", "Return and switch"]
        case .touch: ["Stand tall", "Lead to the side", "Tap the free foot in", "Step back"]
        }
    }

    var alternating: Bool {
        switch self {
        case .jump, .jack, .reach, .quick: false
        default: true
        }
    }

    var stops: [Double] {
        switch self {
        case .jump, .reach: [0,0.25,0.54,0.81]
        case .double: [0,0.24,0.74,1]
        case .quick: [0,0.125,0.375,1]
        default: [0,0.25,0.5,1]
        }
    }

    func camera(orbit: Double) -> (SIMD3<Float>, SIMD3<Float>) {
        var yaw = 32.0
        var height: Float = 0.92
        var distance: Float = 3.52
        switch self {
        case .climb: yaw = 75; height = 0.42; distance = 3.18
        case .jump, .reach, .jack, .stepJack, .drive, .overhead:
            height = 1.09
            distance = 4
        case .skate, .skateStep, .touch, .step, .shuffle, .sideKick:
            yaw = 16
            distance = 3.87
        case .high, .kick, .march: yaw = 57
        default: break
        }
        let angle = Float((yaw+orbit)*Double.pi/180)
        let target = SIMD3<Float>(0,height,0)
        return (target, target + SIMD3<Float>(sin(angle),0.21,cos(angle))*distance)
    }
}

private typealias V = AthletePose.Point
private let vertical = V(0,1,0)
private let lateral = V(1,0,0)
private let forwardAxis = V(0,0,1)

extension ExerciseMotion {
    public var cardio: CardioMove? {
        if case let .cardio(move) = movement { return move }
        return nil
    }

    func cardioPose(_ move: CardioMove, time: Double, side: Double) -> AthletePose {
        func ramp(_ a: Double, _ b: Double) -> Double {
            let t = min(1,max(0,(time-a)/(b-a)))
            return t*t*(3-2*t)
        }
        let cycle = ramp(0,0.5)-ramp(0.5,1)
        let step = ramp(0,0.33)-ramp(0.67,1)
        let extensionPhase = ramp(0.34,0.5)-ramp(0.5,0.66)
        let launch = ramp(0.33,0.54)-ramp(0.54,0.75)
        let bounce = sin(.pi*step)
        let squat = ramp(0,0.25)-ramp(0.25,0.43)
        let reach = ramp(0.25,0.54)-ramp(0.54,1)
        let strike = move == .double ? pow(sin(2 * .pi*time),2) : cycle
        var root = V(0,0.91,0)
        var spine = vertical
        var yaw = 0.0
        var lift = 0.0
        var width = 0.15
        switch move {
        case .cross, .double, .jab, .pivot, .overhead:
            let rotation = move == .pivot ? 1.1 : (move == .cross ? 0.88 : 0.48)
            yaw = -side*rotation*strike
            root = V(-0.045*side*strike,0.87,0.06*strike)
        case .kick, .sideKick, .march, .drive, .high:
            if move == .high { lift = 0.108*extensionPhase }
            root += V(-side*0.092*step,lift-0.024*step,0)
            let lean = move == .sideKick ? V(-side*0.58,0,0) : V(0,0,move == .kick ? -0.20 : 0.085)
            spine = simd_normalize(vertical+lean*step)
        case .quick:
            root.y = 0.83 + 0.025*pow(sin(time*4 * .pi),2)
            spine = simd_normalize(vertical+forwardAxis*0.19)
        case .jump, .reach:
            lift = move == .jump ? 0.19*launch : 0
            let load = squat + (move == .jump ? 0.57*(ramp(0.73,0.81)-ramp(0.81,1)) : 0)
            root += V(0,lift-0.34*load,-0.25*load)
            spine = simd_normalize(vertical+forwardAxis*load*0.58)
        case .jack:
            width = 0.105+0.30*step
            lift = 0.095*bounce
            root.y = 0.92-0.065*step+lift
        case .stepJack, .step, .touch, .shuffle, .skate, .skateStep:
            let skating = move == .skate || move == .skateStep
            let shift = skating ? 0.48 : (move == .stepJack ? 0.205 : 0.36)
            lift = move == .skate ? 0.101*bounce : 0
            root.x = side*shift*cycle
            root.y = 0.86+lift-(skating ? 0.19 : 0.052)*cycle
            if move == .shuffle { root.y -= 0.075 }
            if skating {
                root.z = -0.14*cycle
                spine = simd_normalize(vertical + V(side*0.2,0,0.73)*cycle)
            }
        case .climb:
            spine = simd_normalize(V(0,0.313,1))
            root = V(0,0.17,-0.70) + spine*0.86
        }
        let across = V(cos(yaw),0,-sin(yaw))
        let shoulderAxis = simd_normalize(across - spine*simd_dot(across,spine))
        let hips = V(cos(yaw*0.52),0,-sin(yaw*0.52))
        let chest = root + spine*0.52
        let sides = [-1.0,1.0].map { sign -> AthletePose.Side in
            let out = lateral*sign
            let active = sign == side
            let hip = root + hips*(sign*0.105)
            let shoulder = chest + shoulderAxis*(sign*0.185)
            var ankle = out*width + vertical*(0.08+lift)
            var foot = V(0,-0.044,0.16)
            var bend = forwardAxis + out*0.13
            var fixedKnee: V?
            let fast = sin(4 * .pi*time)*sign
            switch move {
            case .cross, .double, .jab, .pivot, .overhead:
                if active {
                    let angle = yaw*0.77
                    let tilt = 0.268+0.45*strike
                    let toe = ankle+foot
                    foot = V(sin(angle)*cos(tilt),-sin(tilt),cos(angle)*cos(tilt))*0.166
                    ankle = toe-foot
                    bend = V(sin(angle),0,cos(angle))
                }
            case .kick, .sideKick, .march, .drive, .high:
                if active {
                    let direction = move == .sideKick ? out : forwardAxis
                    let swing = (move == .march ? 1.32 : 1.57)*step
                    let extend = (move == .kick || move == .sideKick) ? 1.47*extensionPhase : 0
                    let thigh = direction*sin(swing) - vertical*cos(swing)
                    let shin = direction*sin(extend) - vertical*cos(extend)
                    let knee = hip + thigh*0.43
                    let target = knee + shin*0.43
                    let blend = ramp(0,0.18)-ramp(0.82,1)
                    ankle += (target-ankle)*blend
                    ankle.y += 0.06*bounce
                    bend = direction + forwardAxis*0.075
                    foot = simd_normalize(V(sign*0.07*extend,-0.044+0.10*extend,0.16))*0.166
                }
            case .quick:
                ankle.y += 0.09*pow(max(0,fast),2)
            case .stepJack, .step, .touch, .shuffle, .skateStep, .skate:
                if active {
                    ankle.x += sign*0.43*step
                    ankle.y += 0.082*bounce
                } else if move == .touch || move == .shuffle {
                    ankle.x += side*0.47*extensionPhase
                    ankle.y += 0.074*sin(.pi*extensionPhase)
                } else if move == .skate || move == .skateStep {
                    // The low-impact step transfers only after the leading shoe lands.
                    let transfer = move == .skate ? cycle : extensionPhase
                    ankle += V(side*0.68,move == .skate ? 0.22 : 0.088,-0.48)*transfer
                    foot = simd_normalize(V(0,-0.044-0.082*transfer,0.16-0.046*transfer))*0.166
                }
            case .climb:
                ankle = hip - spine*0.86
                foot = V(0,-0.134,0.098)
                if active {
                    // A straight leg has no preferred knee plane. Sweep the thigh
                    // forward explicitly so it cannot flip as the heel passes the hip.
                    let angle = atan(0.313) + 2.06*cycle
                    let outward = 0.73*pow(sin(.pi*cycle),2)
                    let thigh = V(sign*sin(outward),-sin(angle)*cos(outward),-cos(angle)*cos(outward))
                    let knee = hip + thigh*0.43
                    fixedKnee = knee
                    let heel = 0.17 + 0.015*cycle
                    let rise = heel-knee.y
                    ankle = knee + V(0,rise,-sqrt(max(0,0.43*0.43-rise*rise)))
                } else { fixedKnee = hip-spine*0.43 }
            default: break
            }
            let knee = fixedKnee ?? joint(from: hip,to: ankle,bend: bend,upper: 0.43,lower: 0.43)
            var wrist = shoulder + V(sign*0.03,-0.08,0.24)
            var armBend = out*0.34 - vertical - forwardAxis*0.1
            var hand: V?
            switch move {
            case .cross, .double, .jab, .pivot, .overhead:
                let guardHand = V(-sign*0.055,0.068,0.20)
                var arm = guardHand
                if active {
                    let target = move == .overhead ? V(-sign*0.08,0.53,0.19) : V(move == .jab ? 0 : -sign*0.22,0.025,move == .jab ? 0.566 : 0.525)
                    arm += (target-guardHand)*strike
                }
                wrist = shoulder + arm
            case .jump, .reach, .jack, .stepJack:
                let open = (move == .jack || move == .stepJack) ? cycle : reach
                let angle = 0.10+2.83*open
                let axis = (move == .jump || move == .reach) ? forwardAxis : out
                let swing = axis*sin(angle)-vertical*cos(angle)
                let clearance = axis == out ? 0 : 0.26*(1-open)
                wrist = shoulder + simd_normalize(swing + out*clearance)*0.572
                armBend = axis == out ? -forwardAxis : out
            case .drive:
                wrist = shoulder + V(0,0.51-0.76*cycle,0.22)
            case .quick, .high, .march, .step, .touch, .shuffle:
                let pump = move == .quick ? fast : sign*side*cycle
                wrist = shoulder + V(sign*0.07,-0.22-0.26*pump,0.27-0.29*pump)
                armBend = out*0.38 - forwardAxis - vertical
            case .skate, .skateStep:
                wrist = shoulder + V(active ? sign*0.20*cycle : -sign*0.36*cycle,-0.27,active ? 0.16-0.48*cycle : 0.16+0.20*cycle)
                armBend = out*0.4 - forwardAxis
            case .climb:
                wrist = V(sign*0.245,0.047,0.47)
                armBend = out*0.6 - forwardAxis
                hand = V(0,-0.012,0.069)
            default: break
            }
            let elbow = joint(from: shoulder,to: wrist,bend: armBend,upper: 0.30,lower: 0.28)
            let fingers = wrist + simd_normalize(hand ?? (wrist-elbow))*0.07
            return .init(hip: hip,knee: knee,ankle: ankle,toe: ankle+foot,shoulder: shoulder,
                         elbow: elbow,wrist: wrist,fingers: fingers)
        }
        return AthletePose(pelvis: root,chest: chest,head: chest+spine*0.218,sides: sides,weight: nil)
    }
}
