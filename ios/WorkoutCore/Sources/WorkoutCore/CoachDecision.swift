import Foundation

/// The on-device reader interprets a note. The planner still owns eligibility and timing.
public struct CoachDecision: Sendable, Equatable {
    enum Strength: String, CaseIterable, Sendable {
        case whole, opposing, unilateral, bilateral, combination, simple, upper, lower, trunk

        var format: HybridFormat? {
            switch self {
            case .whole: nil
            case .opposing: .opposing
            case .unilateral: .unilateral
            case .bilateral: .bilateral
            case .combination: .combination
            case .simple: .simple
            case .upper: .upper
            case .lower: .lower
            case .trunk: .trunk
            }
        }
    }

    enum Circuit: String, CaseIterable, Sendable {
        case aerobic, skill, easy, combat, power

        var format: HybridFormat? {
            switch self {
            case .aerobic: nil
            case .skill: .skill
            case .easy: .easy
            case .combat: .boxing
            case .power: .power
            }
        }
    }

    enum Style: String, CaseIterable, Sendable { case any, athletic, boxing, kicks, airBike = "air_bike" }
    enum Cardio: String, CaseIterable, Sendable { case any, bike, jog, row, walk }
    enum Flow: String, CaseIterable, Sendable {
        case standard, antagonist = "antagonist_superset", singleTool = "single_tool_flow"
    }
    enum Target: String, CaseIterable, Sendable {
        case chest, upperBack = "upper_back", lats, shoulders, biceps, triceps, core
        case glutes, quads, hamstrings, calves, unilateral, fullBody = "full_body"

        var region: Fatigue? {
            switch self {
            case .chest, .upperBack, .lats, .shoulders, .biceps, .triceps: .upper
            case .glutes, .quads, .hamstrings, .calves: .lower
            case .core: .core
            case .unilateral, .fullBody: nil
            }
        }
    }
    enum Fatigue: String, CaseIterable, Sendable {
        case lower = "lower_body_sore", upper = "upper_body_sore", core = "core_sore"

        var focus: String {
            switch self {
            case .lower: "lower-body"
            case .upper: "upper-body"
            case .core: "core"
            }
        }
    }
    enum Gear: String, CaseIterable, Sendable {
        case dumbbell, kettlebell, trx, bench, medicineBall = "medicine_ball", ropes = "battle_ropes"
        case band = "resistance_band", step = "box_step", barbell, airBike = "air_bike"
        case slamBall = "slam_ball", bike, rower, pullUpBar = "pull_up_bar", jumpRope = "jump_rope"
    }
    enum Equipment: Sendable, Equatable {
        case flexible(preferred: Set<Gear>, excluded: Set<Gear>)
        case exclusive(Set<Gear>)
        case bodyweight
    }

    let ranking: HybridPlanner.Ranking
    let effort: CoachingDirective.Effort
    let cardio: Cardio
    let avoid: Set<CoachingDirective.Avoid>
    let lowImpact: Bool
    let equipment: Equipment

    public static let outputCount = 96

    public init(logits: [Float], labels: [String]) throws {
        guard logits.count == Self.outputCount, labels.count == logits.count,
              Set(labels).count == labels.count, logits.allSatisfy(\.isFinite)
        else { throw WorkoutError.invalidProposal }

        var scores = Dictionary(uniqueKeysWithValues: zip(labels, logits))
        func take(_ label: String) throws -> Float {
            guard let score = scores.removeValue(forKey: label) else { throw WorkoutError.invalidProposal }
            return score
        }
        func winner<T: CaseIterable & RawRepresentable>(_ group: String) throws -> T where T.RawValue == String {
            var best: T?
            var high = -Float.infinity
            for candidate in T.allCases {
                let score = try take("\(group).\(candidate.rawValue)")
                if score > high {
                    high = score
                    best = candidate
                }
            }
            guard let best else { throw WorkoutError.invalidProposal }
            return best
        }

        effort = try winner("effort")
        cardio = try winner("zone2_style")
        ranking = try HybridPlanner.Ranking(
            scope: winner("scope"), variety: winner("variety_vs_repeat"), complexity: winner("movement_complexity"),
            strength: winner("strength_format"), circuit: winner("hiit_format"), style: winner("hiit_style"),
            flow: winner("session_flow"),
            emphasis: Set(Target.allCases.filter { try take("emphasis.\($0.rawValue)") > 0 }),
            fatigue: Set(Fatigue.allCases.filter { try take("fatigue_reduce.\($0.rawValue)") > 0 })
        )

        // Only the seven movement flags use a cutoff other than 0.5.
        let cutoff = log(0.45 / 0.55)
        lowImpact = try Double(take("safety_avoid.low-impact")) > cutoff
        avoid = try Set(CoachingDirective.Avoid.allCases.filter { item in
            let name = item == .lowerBack ? "lower-back" : item.rawValue
            return try Double(take("safety_avoid.\(name)")) > cutoff
        })

        // Each tool has three competing scores. A tie leaves it neutral.
        var preferred = Set<Gear>()
        var excluded = Set<Gear>()
        for gear in Gear.allCases {
            let prefer = try take("gear_prefer.\(gear.rawValue)")
            let exclude = try take("gear_exclude.\(gear.rawValue)")
            if prefer > max(0, exclude) { preferred.insert(gear) }
            if exclude > max(0, prefer) { excluded.insert(gear) }
        }
        let exclusive = try take("gear_mode.exclusive_only") > 0
        let bodyweight = try take("gear_mode.bodyweight_only") > 0
        switch (exclusive, bodyweight) {
        case (false, false): equipment = .flexible(preferred: preferred, excluded: excluded)
        case (true, false) where !preferred.isEmpty: equipment = .exclusive(preferred)
        case (false, true) where preferred.isEmpty: equipment = .bodyweight
        default: throw WorkoutError.invalidProposal
        }
    }
}

extension CoachDecision.Gear {
    var catalogName: String {
        switch self {
        case .dumbbell: "Dumbbell"
        case .kettlebell: "Kettlebell"
        case .trx: "TRX"
        case .bench: "Bench"
        case .medicineBall: "Medicine Ball"
        case .ropes: "Battle Ropes"
        case .band: "Resistance Band"
        case .step: "Box / Step"
        case .barbell: "Barbell"
        case .airBike: "Air Bike"
        case .slamBall: "Slam Ball"
        case .bike: "Bike"
        case .rower: "Rower"
        case .pullUpBar: "Pull-up Bar"
        case .jumpRope: "Jump Rope"
        }
    }
}

/// Inputs to the shared week planner, after the reader has interpreted the note.
struct PlannerIntent: Sendable {
    let preferences: TrainingPreferences
    let directive: CoachingDirective
    let ranking: HybridPlanner.Ranking?
    let trace: String
}

extension CoachDecision {
    /// The app shows its own translated message; this English text is for logs and tools.
    public struct UnavailableEquipment: LocalizedError {
        public let missing: Set<String>
        public var errorDescription: String? {
            "Your current workout limits don’t allow \(missing.sorted().joined(separator: ", ")). Update it or relax the equipment limit."
        }
    }

    func resolve(using saved: TrainingPreferences, scopeHint: HybridScope = .mixed,
                 toolLimit: HybridNoteParser.ToolLimit? = nil) throws -> PlannerIntent {
        var ranking = self.ranking
        if ranking.scope == .mixed { ranking.scope = scopeHint }
        var preferences = saved
        preferences.lowImpactOnly = saved.lowImpactOnly || lowImpact
        var requested: Set<String>
        var limit: Set<String>?
        switch equipment {
        case let .flexible(preferred, excluded):
            requested = Set(preferred.map(\.catalogName))
            preferences.equipment.subtract(excluded.map(\.catalogName))
        case let .exclusive(gear):
            requested = Set(gear.map(\.catalogName))
            // A request to remove a tool and keep the rest can be misread as "only" that tool.
            if case let .keepOthers(removed) = toolLimit, requested.isSubset(of: removed) {
                requested = []
            } else {
                limit = requested
                preferences.equipment.formIntersection(requested)
            }
        case .bodyweight:
            requested = []
            preferences.equipment = []
        }
        if case let .only(tool) = toolLimit { limit = [tool] }
        if let limit {
            preferences.equipment.formIntersection(limit)
            if ranking.scope == .steady { preferences.equipment.remove("Air Bike") }
            guard !preferences.equipment.isEmpty else { throw UnavailableEquipment(missing: limit) }
            requested = limit
        }
        preferences.equipment.insert("Bodyweight")
        let steady = ranking.scope.includes(.zone2)
        let intervals = ranking.scope.includes(.hiit)
        if intervals && ranking.style == .airBike { requested.insert("Air Bike") }
        let preferred = requested.intersection(preferences.equipment)
        let zone: CoachingDirective.Zone2Style
        switch steady ? cardio : .any {
        case .any:
            switch steady ? preferred.intersection(["Bike", "Rower"]) : [] {
            case ["Bike"]: zone = .bike
            case ["Rower"]: zone = .row
            default: zone = .any
            }
        case .bike: zone = .bike
        case .row: zone = .row
        case .walk: zone = .walk
        case .jog: zone = .jog
        }
        let directive = CoachingDirective(
            effort: effort, avoid: Array(avoid), zone2: zone, lowImpact: lowImpact,
            preferredEquipment: preferred
        )
        return PlannerIntent(preferences: preferences, directive: directive, ranking: ranking, trace: "head1")
    }
}
