import Foundation

/// Normalized coaching metadata for a single eligible exercise, combining rule-bank
/// semantics with 3D motion-pack properties (equipment, exclusion tags, paired implements).
struct HybridMovement: Sendable {
    let id: String
    let family: String
    let pattern: String
    let rule: UnifiedRule
    let gear: Set<String>
    let demoGear: Set<String>
    let demands: Set<String>
    let floor: Bool
    let impact: Bool
    let paired: Bool
    let noise: Bool
    let coordination: Bool
    let oneLeg: Bool
    let lunge: Bool
    let press: Bool
    let row: Bool
    let leg: Bool
    let grip: Bool
    let axial: Bool
    let strainedRow: Bool
    let ballistic: Bool
    let includesPress: Bool
    let kneeBend: Bool
    let hipExtension: Bool
    let slow: Bool

    init(_ rule: UnifiedRule, track: WorkoutDemos.Track?) {
        self.rule = rule
        id = rule.exerciseID
        // Both tax the lower back in extension even if one also uses an arm pull.
        family = rule.family == "superman" ? "back-extension" : rule.family
        pattern = rule.pattern
        let tags = Set(rule.exclusionTags).union(track?.exclusionTags ?? [])
        gear = Set(rule.requiredEquipment).subtracting(["Bodyweight", "Mat", "Support rail"])
        let trackGear = track?.equipment ?? rule.requiredEquipment
        demoGear = Set(trackGear.map(RoutineCardMetadata.equipmentName)).subtracting(["Support rail"])
        demands = Set(rule.hiitDemands)
        slow = ["hold", "isometric", "seated", "balance", "pulse"].contains(where: rule.exerciseID.contains)
        paired = track?.paired ?? false
        floor = tags.contains("floor-work")
        impact = rule.impact == "high" || tags.contains("impact")
        noise = impact || !gear.isDisjoint(with: ["Battle Ropes", "Slam Ball", "Jump Rope"])
            || ["slam", "throw", "stomp", "burpee", "running-in-place", "sprint"].contains(where: rule.exerciseID.contains)
        coordination = rule.skillPoints == 2 || pattern == "combination"
            || ["snatch", "clean", "tuck-jump", "plyo", "burpee", "swing", "get-up"].contains(where: rule.exerciseID.contains)
        lunge = id.contains("lunge") || pattern == "lunge" || id.contains("split-squat")
        kneeBend = lunge || id.contains("squat") || id.contains("step-up")
        oneLeg = lunge || ["single-leg", "step-up", "step-down", "pistol", "curtsy", "arabesque",
                            "one-leg"].contains(where: rule.exerciseID.contains)
        leg = ["squat", "lunge", "hinge"].contains(pattern)
        press = pattern == "push" && ["push-up", "bench-press", "overhead-press", "dip", "floor-press",
                                      "chest-press", "shoulder-press", "push-press"].contains(family)
        row = pattern == "pull" && ["row", "pull-up", "inverted-row", "pulldown", "chin-up"].contains(family)
        let parts = Set(rule.exerciseID.split(separator: "-"))
        includesPress = press || (pattern == "combination"
            && (id.contains("push-up") || (parts.contains("press") && !id.contains("hip-press"))))
        hipExtension = pattern == "hinge"
            && ["deadlift", "glute-bridge", "good-morning", "hip-thrust", "bridge"].contains(family)
        let joined = pattern == "combination" && rule.isWeighted
        let joinedRow = joined && parts.contains("row") && !parts.contains("upright")
        let joinedPull = joined && !parts.isDisjoint(with: ["row", "deadlift", "hinge", "snatch", "clean", "swing"])
        strainedRow = (row || joinedRow) && rule.isWeighted && !floor && gear.isDisjoint(with: ["Bench", "Chair"])
        ballistic = ["snatch", "swing", "slam", "clean", "throw", "jerk"].contains(where: rule.exerciseID.contains)
        grip = joinedPull || (row && (rule.isWeighted || gear.contains("Pull-up Bar")))
            || (rule.isWeighted && pattern == "hinge")
        axial = rule.isWeighted && !floor && gear.isDisjoint(with: ["Bench", "Chair"])
            && (leg || row || gear.contains("Barbell"))
    }

    // Score a muscle emphasis within the required role. A hamstring curl cannot satisfy an arms request.
    func matches(_ emphasis: CoachingDirective.Emphasis) -> Bool {
        switch emphasis {
        case .armsShoulders:
            rule.focus.contains("upper-body") && ["bicep", "tricep", "shoulder", "overhead-press",
                                                  "lateral-raise", "delt", "hammer-curl"].contains(where: family.contains)
        case .chest:
            ["chest", "push-up", "floor-press", "bench-press", "dip"].contains(where: family.contains)
        case .back:
            row || family == "reverse-snow-angel" || family == "pullover"
        case .glutesHinge:
            pattern == "hinge" || family.contains("glute")
        case .quadsSquat:
            pattern == "squat" || pattern == "lunge"
        case .unilateral:
            oneLeg || id.contains("single-arm")
        }
    }

    var rhythmic: Bool {
        guard !floor, !slow else { return false }
        return leg || impact || pattern == "locomotion" || rule.focus.contains("cardio")
            || demands.contains("legs") || demands.contains("rhythm")
    }

    func allowed(by profile: HybridProfile) -> Bool {
        !(profile.avoidNoise && noise)
            && !(profile.avoidFloor && floor)
            && !(profile.avoidLunges && lunge)
            && !(profile.singleTool && paired)
    }

    func canFollow(_ prev: HybridMovement, in kind: WorkoutKind, bank: UnifiedRuleBank) -> Bool {
        switch kind {
        case .hiit:
            return demands.isDisjoint(with: prev.demands) && !(impact && prev.impact) && !(grip && prev.grip)
        case .strength:
            if (includesPress && prev.includesPress)
                || (strainedRow && prev.rule.isWeighted && prev.leg)
                || (prev.strainedRow && rule.isWeighted && leg) {
                return false
            }
            return !bank.strengthClash(prev.id, id)
                && !(prev.floor && !floor)
                && !(prev.pattern == "core" && pattern != "core")
                && !(prev.grip && grip)
                && !(prev.axial && axial && (prev.row || row || (prev.gear.contains("Barbell") && gear.contains("Barbell"))))
        case .zone2:
            return false
        }
    }
}

enum HybridRole: Sendable {
    case leg, knee, squat, hinge, single, push, pull, press, row, upper, lower, linked, core, variety
    case tempo, challenge, punch, kick, jump, implement, recovery, finish

    func accepts(_ move: HybridMovement) -> Bool {
        switch self {
        case .leg: move.leg
        case .knee: move.pattern == "squat" || move.pattern == "lunge"
        case .squat: move.pattern == "squat"
        case .hinge: move.hipExtension
        case .single: move.leg && move.oneLeg
        case .push: move.pattern == "push"
        case .pull: move.pattern == "pull"
        case .press: move.press
        case .row: move.row
        case .upper: move.rule.focus.contains("upper-body") && !move.leg
        case .lower: move.rule.focus.contains("lower-body") && !move.press && !move.row
        case .linked: move.pattern == "combination" && !move.impact
        case .core: move.pattern == "core"
        case .variety: move.pattern != "core"
        case .tempo: !move.floor
        case .challenge: move.coordination && !move.floor
        case .punch: ["punch", "double-punch", "overhead-punch", "pivot-punch", "cross-punch"].contains(move.id)
        case .kick:
            // Knee Drive alone ends in flexion. Only use tracks with a full strike.
            ["front-kick", "side-kick", "knee-drive-to-kick", "leg-kick-to-knee-drive",
             "prisoner-squat-front-kick", "front-kick-squat", "reverse-lunge-to-front-kick"].contains(move.id)
        case .jump: move.impact && !move.floor
        case .implement: !move.gear.isEmpty && !move.floor
        case .recovery: !move.impact && !move.coordination && !move.floor && !move.ballistic
        case .finish: !move.coordination && !move.impact && !move.ballistic
        }
    }
}

extension HybridFormat {
    func roles(_ count: Int, first: Bool, kind: WorkoutKind, emphasis: Set<CoachingDirective.Emphasis>) -> [HybridRole] {
        if kind == .hiit {
            var slots = Array(repeating: HybridRole.tempo, count: count)
            slots[count - 1] = .finish
            if count > 3 { slots[count - 2] = .recovery }
            switch self {
            case .skill: slots[0] = .challenge
            case .power: slots[0] = .jump; slots[2] = .jump
            case .boxing: slots[0] = .punch; slots[2] = .punch
            case .kicks: slots[0] = .kick; slots[2] = .kick
            case .tool: slots[0] = .implement
            default: break
            }
            return slots
        }
        let slots: [HybridRole]
        switch self {
        case .upper: slots = first ? [.press, .pull, .upper, .upper, .upper] : [.row, .push, .upper, .upper, .upper]
        case .lower:
            let posterior = emphasis.contains(.glutesHinge) || (!first && !emphasis.contains(.quadsSquat))
            slots = posterior ? [.hinge, .squat, .lower, .single, .lower] : [.squat, .hinge, .lower, .single, .lower]
        case .press: slots = [.press, .leg, .push, .pull, .variety]
        case .row: slots = [.row, .leg, .pull, .push, .variety]
        case .opposing: slots = first ? [.press, .row, .leg, .upper, .variety] : [.row, .press, .leg, .upper, .variety]
        case .unilateral: slots = [.single, first ? .push : .pull, .single, .upper, .variety]
        case .bilateral: slots = [.squat, .push, .hinge, .pull, .variety]
        case .combination: slots = [.leg, .linked, first ? .pull : .push, .upper, .variety]
        case .simple: slots = first ? [.leg, .push, .pull, .leg, .upper] : [.press, .leg, .pull, .upper, .leg]
        case .trunk: slots = [.leg, .push, .pull, .variety, .upper]
        default: slots = first ? [.leg, .push, .pull, .linked, .variety] : [.press, .leg, .pull, .linked, .variety]
        }
        // A ten-minute day has two lifts. Reserving one for core breaks pairs and leaves
        // no accessory with which to balance the lead.
        if count == 2 { return Array(slots.prefix(2)) }
        let coreCount = self == .trunk ? 2 : 1
        return Array(slots.prefix(count - coreCount)) + Array(repeating: .core, count: coreCount)
    }
}
