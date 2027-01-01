import Foundation

// MARK: - Unified Grounded Rules Bank (74 Moves / 68 3D Demos)

public struct UnifiedRule: Decodable, Sendable {
    public let exerciseID: String
    public let kinds: [WorkoutKind]
    public let pattern: String
    public let family: String
    public let skillLevel: String
    public let impact: String
    public let requiredEquipment: [String]
    public internal(set) var exclusionTags: [String]
    public let focus: [String]
    public let hasDemo: Bool
    public let hiitDemands: [String]
    public let hiitFloorFinishOnly: Bool
    public internal(set) var coachTargets: [String]? = nil

    public var isWeighted: Bool {
        requiredEquipment.contains("Dumbbell")
            || requiredEquipment.contains("Kettlebell")
            || requiredEquipment.contains("Barbell")
            || requiredEquipment.contains("Medicine Ball")
            || requiredEquipment.contains("Slam Ball")
            || requiredEquipment.contains("Sandbag")
    }
    public var skillPoints: Int {
        switch skillLevel {
        case "advanced": 2
        case "intermediate": 1
        default: 0
        }
    }
}

public struct UnifiedRuleBank: Sendable {
    private struct FilePayload: Decodable {
        let version: String
        let zone2IDs: [String]
        let moves: [UnifiedRule]
    }

    public let version: String
    public let zone2IDs: Set<String>
    public let moves: [String: UnifiedRule]

    static let loadedStrengthIDs: Set<String> = [
        "kettlebell-squat", "goblet-squat", "close-stance-single-dumbbell-squat",
        "offset-squat", "dumbbell-squat", "kettlebell-deadlift",
        "bent-over-row", "kettlebell-row", "close-grip-dumbbell-row",
        "alternating-dumbbell-row", "rear-delt-row", "renegade-row",
        "single-leg-deadlift", "single-leg-hinge"
    ]

    public static func bundled() throws -> UnifiedRuleBank {
        guard let url = Bundle.module.url(forResource: "UnifiedRules", withExtension: "json") else {
            throw WorkoutError.noCandidates
        }
        return try UnifiedRuleBank(data: Data(contentsOf: url))
    }

    public init(version: String, zone2IDs: Set<String>, moves: [String: UnifiedRule]) {
        self.version = version
        self.zone2IDs = zone2IDs
        self.moves = moves
    }

    public init(data: Data) throws {
        let payload = try JSONDecoder().decode(FilePayload.self, from: data)
        self.version = payload.version
        self.zone2IDs = Set(payload.zone2IDs)
        self.moves = Dictionary(uniqueKeysWithValues: payload.moves.map { ($0.exerciseID, $0) })
    }

    /// Extend the bank only for installed workout tracks. Tags from either source can restrict a move.
    public func augmented(
        with generationRules: [String: GenerationRule],
        demos: WorkoutDemos = .bundled
    ) -> UnifiedRuleBank {
        guard !generationRules.isEmpty, demos.count > 0 else { return self }
        let warmupOnlyIDs: Set<String> = {
            guard let url = Bundle.module.url(forResource: "DayRules", withExtension: "json"),
                  let data = try? Data(contentsOf: url),
                  let dayRules = try? JSONDecoder().decode([GenerationRule].self, from: data) else { return [] }
            return Set(dayRules.filter { $0.kinds.isEmpty }.map(\.exerciseID))
        }()
        var expanded = moves
        for (id, rule) in generationRules {
            if var original = expanded[id] {
                original.exclusionTags = Set(original.exclusionTags + rule.exclusionTags).sorted()
                original.coachTargets = rule.coachTargets ?? original.coachTargets
                expanded[id] = original
                continue
            }
            guard let track = demos.tracks[id],
                  !warmupOnlyIDs.contains(id),
                  !rule.kinds.isEmpty,
                  !rule.requiredEquipment.isEmpty,
                  let pattern = rule.pattern, !pattern.isEmpty,
                  let family = rule.family, !family.isEmpty,
                  let focus = rule.focus, !focus.isEmpty else { continue }
            let tags = track.exclusionTags.union(rule.exclusionTags)
            // The catalog may label a chair as a bench or a dumbbell as a kettlebell.
            let equipment = RoutineCardMetadata.requiredEquipment(cardGear: track.equipment, moveIDs: [], rules: [:])
            let effectiveEquipment = equipment.isEmpty ? ["Bodyweight"] : equipment.sorted()
            var normalizedRule = rule
            normalizedRule.requiredEquipment = effectiveEquipment
            normalizedRule.exclusionTags = tags.sorted()
            let hiitAllowed = Self.isHIITAppropriate(rule: normalizedRule, pattern: pattern, family: family, focus: focus)
            let effectiveKinds = normalizedRule.kinds.filter { $0 != .hiit || hiitAllowed }
            guard !effectiveKinds.isEmpty else { continue }
            let floorFinishOnly = effectiveKinds.contains(.hiit) && tags.contains("floor-work") && pattern == "core"
            let hiitDemands = Self.derivedHIITDemands(kinds: effectiveKinds, rule: normalizedRule, pattern: pattern, focus: focus, tags: tags, floorFinishOnly: floorFinishOnly)
            expanded[id] = UnifiedRule(
                exerciseID: id,
                kinds: effectiveKinds,
                pattern: pattern,
                family: family,
                skillLevel: rule.skillLevel ?? "basic",
                impact: rule.impact,
                requiredEquipment: effectiveEquipment,
                exclusionTags: tags.sorted(),
                focus: focus,
                hasDemo: true,
                hiitDemands: hiitDemands,
                hiitFloorFinishOnly: floorFinishOnly,
                coachTargets: rule.coachTargets
            )
        }
        return UnifiedRuleBank(version: version, zone2IDs: zone2IDs, moves: expanded)
    }

    /// Filters out slow bench/isolation strength lifts when promoting extra demo-backed rules to HIIT intervals.
    private static func isHIITAppropriate(
        rule: GenerationRule,
        pattern: String,
        family: String,
        focus: [String]
    ) -> Bool {
        guard rule.kinds.contains(.hiit) else { return false }
        let eq = Set(rule.requiredEquipment)
        // Bench, Barbell, and slow isolation strength moves belong in Strength, not rapid HIIT stations.
        if eq.contains("Bench") || eq.contains("Barbell") || eq.contains("Pull-up Bar") { return false }
        let blockedFamilies: Set<String> = [
            "biceps-curl", "chest-press", "chest-fly", "bench-press", "floor-press",
            "shoulder-press", "overhead-press", "lateral-raise", "triceps-extension",
            "triceps-press", "triceps-kickback", "skull-crusher", "front-raise",
            "rear-delt-fly", "shrug", "calf-raise", "pullover"
        ]
        if blockedFamilies.contains(family) { return false }
        let id = rule.exerciseID
        if id.contains("bench-press") || id.contains("curl") || id.contains("triceps-extension")
            || id.contains("triceps-press") || id.contains("kickback") || id.contains("chest-fly")
            || id.contains("chest-press") || id.contains("pullover") {
            return false
        }
        if !eq.isDisjoint(with: ["Battle Ropes", "Slam Ball", "Jump Rope"]) {
            return true
        }
        if rule.impact == "high" || focus.contains("cardio") || pattern == "conditioning" || pattern == "locomotion" {
            return true
        }
        if pattern == "core" && eq.isSubset(of: ["Bodyweight", "Mat", "Medicine Ball", "Slam Ball"]) {
            return true
        }
        if ["squat", "lunge", "hinge", "push"].contains(pattern)
            && eq.isSubset(of: ["Bodyweight", "Mat", "Medicine Ball", "Slam Ball", "Kettlebell", "Box / Step", "Resistance Band"]) {
            return true
        }
        if pattern == "combination" && (eq.isSubset(of: ["Bodyweight", "Mat", "Medicine Ball", "Slam Ball", "Kettlebell", "Box / Step", "Battle Ropes"]) || focus.contains("cardio")) {
            return true
        }
        return false
    }

    private static func derivedHIITDemands(
        kinds: [WorkoutKind],
        rule: GenerationRule,
        pattern: String,
        focus: [String],
        tags: Set<String>,
        floorFinishOnly: Bool
    ) -> [String] {
        guard kinds.contains(.hiit), !floorFinishOnly else { return [] }
        var demands = Set<String>()
        if rule.impact == "high" {
            demands.insert("peak")
            demands.insert("legs")
        }
        if tags.contains("wrist-loading") {
            demands.insert("support")
        }
        if pattern == "locomotion" {
            demands.insert("rhythm")
        }
        if ["squat", "lunge", "hinge"].contains(pattern) || focus.contains("lower-body") {
            demands.insert("legs")
        }
        if ["push", "pull"].contains(pattern) || focus.contains("upper-body") {
            demands.insert("arms")
        }
        if pattern == "core" || focus.contains("core") {
            demands.insert("core")
        }
        if demands.isEmpty {
            demands.insert("conditioning")
        }
        return demands.sorted()
    }

    public var allMoveIDs: Set<String> { Set(moves.keys) }

    public var asGenerationRules: [String: GenerationRule] {
        var out: [String: GenerationRule] = [:]
        for (id, m) in moves {
            out[id] = GenerationRule(
                exerciseID: m.exerciseID,
                kinds: m.kinds,
                requiredEquipment: m.requiredEquipment,
                cue: "",
                impact: m.impact,
                exclusionTags: m.exclusionTags,
                skillLevel: m.skillLevel,
                dose: nil,
                family: m.family,
                pattern: m.pattern,
                focus: m.focus,
                coachTargets: m.coachTargets
            )
        }
        return out
    }

    public func strengthClash(_ a: String, _ b: String) -> Bool {
        Self.loadedStrengthIDs.contains(a) && Self.loadedStrengthIDs.contains(b)
    }

    public func intervalClash(_ a: String, _ b: String) -> Bool {
        guard let ma = moves[a], let mb = moves[b] else { return false }
        return !Set(ma.hiitDemands).isDisjoint(with: mb.hiitDemands)
    }

    public func isMoveEligible(
        _ move: UnifiedRule,
        kind: WorkoutKind,
        preferences: TrainingPreferences,
        directive: CoachingDirective,
        availableIDs: Set<String>? = nil
    ) -> Bool {
        guard move.kinds.contains(kind) else { return false }
        if let availableIDs, !availableIDs.contains(move.exerciseID) { return false }
        switch kind {
        case .strength:
            guard move.hasDemo && move.impact != "high" && move.pattern != "conditioning" && move.pattern != "locomotion" else { return false }
        case .hiit:
            guard move.hasDemo && (!move.hiitDemands.isEmpty || move.hiitFloorFinishOnly) else { return false }
        case .zone2:
            guard zone2IDs.contains(move.exerciseID) else { return false }
        }
        let effective = directive.effectivePreferences(from: preferences, for: kind)
        let gear = effective.equipment.union(["Bodyweight"])
        let allowedSubset = directive.exclusiveAllowedGear(for: kind)
        guard !effective.excludedExerciseIDs.contains(move.exerciseID) else { return false }
        guard effective.excludedTags.isDisjoint(with: move.exclusionTags) else { return false }
        if effective.lowImpactOnly && move.impact == "high" { return false }
        if directive.excludesLunges && move.pattern == "lunge" { return false }
        guard gear.isSuperset(of: move.requiredEquipment) else { return false }
        if let allowedSubset, !allowedSubset.isSuperset(of: move.requiredEquipment) { return false }
        return true
    }

    public func eligible(
        kind: WorkoutKind,
        preferences: TrainingPreferences,
        directive: CoachingDirective,
        availableIDs: Set<String>? = nil
    ) -> [UnifiedRule] {
        var out: [UnifiedRule] = []
        for move in moves.values where isMoveEligible(move, kind: kind, preferences: preferences,
                                                      directive: directive, availableIDs: availableIDs) {
            out.append(move)
        }
        return out.sorted { $0.exerciseID < $1.exerciseID }
    }
}

// MARK: - Numeric Progression Signals (Real WorkoutLog.actuals Semantics)

public struct HistorySignals: Sendable {
    public let anchors: [String: String]
    public let recentIDs: Set<String>
    public let historyEffort: CoachingDirective.Effort?
    public let missedAny: Bool

    public static func extract(
        from logs: [WorkoutLog],
        beforeWeekOf referenceDate: Date,
        calendar: Calendar = WeeklyPlanner.calendar()
    ) -> HistorySignals {
        let dayNames = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        let refStart = calendar.dateInterval(of: .weekOfYear, for: referenceDate)?.start ?? referenceDate

        var recentIDs = Set<String>()
        struct StrengthEntry {
            let weekKey: Int
            let dayName: String
            let leadID: String
            let completed: Bool
            let minReps: Int
            let effort: Int
        }
        var strengthLogs: [StrengthEntry] = []

        for log in logs.prefix(18) {
            for item in log.session.items { recentIDs.insert(item.exercise.id) }
            guard log.session.kind == .strength, let lead = log.session.items.first else { continue }
            let logDate = log.session.scheduledAt
            guard logDate < refStart else { continue }

            let comps = calendar.dateComponents([.yearForWeekOfYear, .weekOfYear, .weekday], from: logDate)
            let weekKey = (comps.yearForWeekOfYear ?? 0) * 100 + (comps.weekOfYear ?? 0)
            let dayIdx = max(0, min(6, (comps.weekday ?? 2) - 1))
            let dayName = dayNames[dayIdx]

            let leadActual = log.actuals.first { $0.id == lead.id }
                ?? log.actuals.first { $0.exerciseID == lead.exercise.id }
                ?? log.actuals.first
            let targetSets = lead.prescribedSets ?? 4
            let loggedSets = leadActual?.sets ?? []
            let minReps = loggedSets.map(\.reps).min() ?? 0
            let anyIncomplete: Bool
            if log.actuals.isEmpty {
                anyIncomplete = loggedSets.count < targetSets
            } else {
                anyIncomplete = log.actuals.contains { !$0.completed }
            }
            strengthLogs.append(StrengthEntry(
                weekKey: weekKey, dayName: dayName, leadID: lead.exercise.id,
                completed: !anyIncomplete, minReps: minReps, effort: log.effort
            ))
        }

        var anchors: [String: String] = [:]
        var rpes: [Int] = []
        var missedAny = false
        var easyAll = true
        if let latestWeek = strengthLogs.map(\.weekKey).max() {
            for entry in strengthLogs where entry.weekKey == latestWeek {
                rpes.append(entry.effort)
                if !entry.completed {
                    missedAny = true
                    easyAll = false
                } else {
                    anchors[entry.dayName] = entry.leadID
                    if !(entry.effort <= 5 && entry.minReps >= 10) {
                        easyAll = false
                    }
                }
            }
        }

        let historyEffort: CoachingDirective.Effort?
        if rpes.isEmpty {
            historyEffort = nil
        } else if missedAny || rpes.contains(where: { $0 >= 9 }) {
            historyEffort = .easier
        } else if easyAll && (rpes.max() ?? 10) <= 5 {
            historyEffort = .harder
        } else {
            historyEffort = .std
        }
        return HistorySignals(anchors: anchors, recentIDs: recentIDs,
                              historyEffort: historyEffort, missedAny: missedAny)
    }
}
