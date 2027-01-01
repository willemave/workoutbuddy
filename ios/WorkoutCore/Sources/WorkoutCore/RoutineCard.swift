import Foundation

public enum StrengthPriority: String, Codable, Sendable {
    case lower, push, pull
}

public struct RoutineCard: Codable, Sendable, Identifiable {
    public struct Move: Codable, Sendable {
        public let id: String
        public let label: String
        public init(id: String, label: String) { self.id = id; self.label = label }
    }
    public let id: String
    public let title: String
    public let kind: WorkoutKind
    public let gear: [String]
    public let minutes: Int
    public let source: String
    public let moves: [Move]
    public let priority: StrengthPriority?
    public let isProgram: Bool?
    public init(id: String, title: String, kind: WorkoutKind, gear: [String], minutes: Int, source: String, moves: [Move], isProgram: Bool? = nil,
                priority: StrengthPriority? = nil) {
        self.priority = priority
        self.isProgram = isProgram
        self.id = id; self.title = title; self.kind = kind; self.gear = gear
        self.minutes = minutes; self.source = source; self.moves = moves
    }
    var descriptionForModel: String {
        let duration = minutes > 0 ? "\(minutes)m" : "adjustable"
        let sequence = moves.map(\.label).joined(separator: " > ")
        // Keep long source sessions inside Qwen's week-scoring context window.
        // Only the prompt is abbreviated; the app renders every occurrence.
        let preview = sequence.count > 500
            ? "\(sequence.prefix(370)) … (\(moves.count) steps) … \(sequence.suffix(90))"
            : sequence
        return "\(title.prefix(140)) | \(duration) | \(gear.joined(separator: ", ").prefix(100)) | " + preview
    }
}

public enum BodyRegion: String, Codable, Sendable, Equatable {
    case lower, upper, core, full
}

public struct CardClassificationSummary: Sendable, Equatable {
    public let gear: [String]
    public let hasHighImpact: Bool
    public let hasFloorWork: Bool
    public let zone2Eligible: Bool
    public let primaryZone2: Bool
    public let region: BodyRegion
}

public enum RoutineCardMetadata {
    public static let primaryZone2IDs: Set<String> = [
        "cycling", "rowing", "walking", "jog", "jog-in-place",
    ]
    private static let hiitTitleTokens: Set<String> = [
        "hiit", "tabata", "emom", "amrap", "cardio", "interval", "intervals", "conditioning", "metcon",
    ]
    private static let recoveryTitleTokens: Set<String> = [
        "stretch", "stretching", "mobility", "yoga", "pilates", "cooldown",
    ]
    private static let gearAliases: [String: String] = {
        var map = Dictionary(uniqueKeysWithValues: EquipmentParser.options.map { ($0.lowercased(), $0) })
        let extras: [String: String] = [
            "no equipment": "Bodyweight",
            "doorway": "Wall",
            "dumbbells": "Dumbbell",
            "kettlebells": "Kettlebell",
            "adjustable bench": "Bench", "incline bench": "Bench", "decline bench": "Bench",
            "band": "Resistance Band", "bands": "Resistance Band",
            "resistance bands": "Resistance Band", "glute resistance band": "Resistance Band",
            "mini resistance band": "Resistance Band", "glute band": "Resistance Band",
            "barbells": "Barbell",
            "stationary bike": "Bike", "bike erg": "Bike",
            "assault bike": "Air Bike", "fan bike": "Air Bike",
            "row erg": "Rower", "rowing machine": "Rower",
            "trx / suspension trainer": "TRX",
            "med ball": "Medicine Ball", "wall ball": "Medicine Ball",
            "battle rope": "Battle Ropes",
            "speed rope": "Jump Rope",
            "pullup bar": "Pull-up Bar", "pull up bar": "Pull-up Bar",
            "step block": "Box / Step", "raised platform box": "Box / Step", "box": "Box / Step", "plyo box": "Box / Step", "step": "Box / Step",
            "prowler": "Sled",
            "slider": "Sliders",
        ]
        for (k, v) in extras { map[k] = v }
        return map
    }()

    static func equipmentName(_ name: String) -> String {
        gearAliases[name.lowercased()] ?? name
    }

    public static func requiredEquipment(cardGear: [String], moveIDs: [String], rules: [String: GenerationRule]) -> Set<String> {
        var required = Set<String>()
        for raw in cardGear {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            required.insert(equipmentName(trimmed))
        }
        for id in moveIDs {
            if let rule = rules[id] {
                required.formUnion(rule.requiredEquipment)
            }
        }
        required.remove("Bodyweight")
        return required
    }

    public static func isZone2Eligible(_ exerciseID: String, rules: [String: GenerationRule]) -> Bool {
        primaryZone2IDs.contains(exerciseID) || (rules[exerciseID]?.kinds.contains(.zone2) ?? false)
    }

    private static let highImpactNameTokens: Set<String> = [
        "jump", "jumps", "jumping", "plyo", "plyometric", "burpee", "burpees", "hop", "hops", "hopping", "sprint", "sprints", "tuck",
    ]

    public static func isSwapEligible(exerciseID: String, title: String = "", cardGear: [String] = [],
                                      kind: WorkoutKind, rules: [String: GenerationRule],
                                      equipment: Set<String>, lowImpactOnly: Bool,
                                      excludedTags: Set<String> = []) -> Bool {
        let allowedGear = equipment.union(["Bodyweight"])
        if kind == .zone2 {
            guard isZone2Eligible(exerciseID, rules: rules) else { return false }
            let cs = summary(for: [exerciseID], rules: rules)
            let gearOK = Set(cs.gear).isSubset(of: allowedGear)
            let impactOK = !lowImpactOnly || (!cs.hasHighImpact && exerciseID != "jog" && exerciseID != "jog-in-place")
            let tagsOK = rules[exerciseID].map { excludedTags.isDisjoint(with: $0.exclusionTags) } ?? true
            return gearOK && impactOK && tagsOK
        }
        let required = requiredEquipment(cardGear: cardGear, moveIDs: [exerciseID], rules: rules)
        guard required.isSubset(of: allowedGear) else { return false }
        if let rule = rules[exerciseID] {
            guard rule.kinds.contains(kind),
                  !lowImpactOnly || rule.impact != "high",
                  excludedTags.isDisjoint(with: rule.exclusionTags) else { return false }
            return true
        }
        if lowImpactOnly {
            let tokens = Set((exerciseID + " " + title).lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init))
            if !tokens.isDisjoint(with: highImpactNameTokens) { return false }
        }
        return true
    }

    public static func zone2EligibleIDs(rules: [String: GenerationRule]) -> Set<String> {
        var ids = Set(rules.values.filter { $0.kinds.contains(.zone2) }.map(\.exerciseID))
        ids.formUnion(primaryZone2IDs)
        return ids
    }

    public static func matchesKind(title: String, moveIDs: [String], kind: WorkoutKind,
                                   rules: [String: GenerationRule]) -> Bool {
        guard !moveIDs.isEmpty else { return false }
        if kind == .zone2 {
            return moveIDs.allSatisfy { isZone2Eligible($0, rules: rules) }
        }
        let lowered = title.lowercased()
        let tokens = Set(lowered.split { !$0.isLetter && !$0.isNumber }.map(String.init))
        switch kind {
        case .zone2:
            return true
        case .strength:
            let isNoRepeat = tokens.contains("norepeat") || tokens.contains("norepeats")
                || lowered.contains("no-repeat") || lowered.contains("no repeat") || lowered.contains("no–repeat")
            return tokens.isDisjoint(with: hiitTitleTokens)
                && tokens.isDisjoint(with: recoveryTitleTokens)
                && !isNoRepeat
        case .hiit:
            let soundsLikeRecovery = !tokens.isDisjoint(with: recoveryTitleTokens)
            let mentionsConditioning = !tokens.isDisjoint(with: hiitTitleTokens)
            return !soundsLikeRecovery || mentionsConditioning
        }
    }

    public static func matchesKind(_ card: RoutineCard, for kind: WorkoutKind,
                                   rules: [String: GenerationRule]) -> Bool {
        matchesKind(title: card.title, moveIDs: card.moves.map(\.id), kind: kind, rules: rules)
    }

    public static func summary(for moveIDs: [String], rules: [String: GenerationRule]) -> CardClassificationSummary {
        var gearSet = Set<String>()
        var hasHighImpact = false
        var hasFloorWork = false
        var upper = 0, lower = 0, core = 0
        var allZone2 = !moveIDs.isEmpty
        var allPrimaryZone2 = !moveIDs.isEmpty
        for id in moveIDs {
            if !primaryZone2IDs.contains(id) { allPrimaryZone2 = false }
            if !isZone2Eligible(id, rules: rules) { allZone2 = false }
            guard let rule = rules[id] else {
                if id == "cycling" {
                    gearSet.insert("Bike")
                } else if id.hasPrefix("air-bike") {
                    gearSet.insert("Air Bike")
                } else if id == "rowing" {
                    gearSet.insert("Rower")
                } else if id == "walking" || id == "jog" || id == "jog-in-place" {
                    gearSet.insert("Bodyweight")
                }
                continue
            }
            gearSet.formUnion(rule.requiredEquipment)
            if rule.impact == "high" { hasHighImpact = true }
            if rule.exclusionTags.contains("floor-work") { hasFloorWork = true }
            for f in rule.focus ?? [] {
                switch f {
                case "upper-body": upper += 1
                case "lower-body": lower += 1
                case "core": core += 1
                default: break
                }
            }
        }
        let gear = gearSet.sorted()
        let n = Double(max(1, moveIDs.count))
        let region: BodyRegion
        if Double(lower) >= 0.5 * n && Double(upper) <= 0.25 * n {
            region = .lower
        } else if Double(upper) >= 0.5 * n && Double(lower) <= 0.25 * n {
            region = .upper
        } else if Double(core) >= 0.5 * n && Double(upper) <= 0.25 * n && Double(lower) <= 0.25 * n {
            region = .core
        } else {
            region = .full
        }
        return CardClassificationSummary(gear: gear, hasHighImpact: hasHighImpact, hasFloorWork: hasFloorWork,
                                         zone2Eligible: allZone2, primaryZone2: allPrimaryZone2, region: region)
    }

    public static func summary(for card: RoutineCard, rules: [String: GenerationRule]) -> CardClassificationSummary {
        summary(for: card.moves.map(\.id), rules: rules)
    }

    public static func hybridDescription(for card: RoutineCard, minutes: Int, summary cs: CardClassificationSummary) -> String {
        let resolvedMinutes = card.minutes > 0 ? card.minutes : minutes
        let duration = resolvedMinutes > 0 ? "\(resolvedMinutes)m" : "adjustable"
        let gear: String
        if !cs.gear.isEmpty {
            gear = cs.gear.joined(separator: ", ")
        } else if !card.gear.isEmpty {
            gear = card.gear.joined(separator: ", ")
        } else {
            gear = "Bodyweight"
        }
        let impact = cs.hasHighImpact ? "high-impact" : "low-impact"
        let posture = cs.hasFloorWork ? "floor" : "standing"
        let tag = cs.primaryZone2 ? "steady-cardio" : (cs.zone2Eligible ? "indoor-step-cardio" : cs.region.rawValue)
        let isAssembled = card.id.hasPrefix("assembled-") && card.moves.count >= 2 && !cs.zone2Eligible
        let origin = isAssembled ? "assembled-4" : "routine"
        let sequence = card.moves.map(\.label).joined(separator: " > ")
        let preview = sequence.count > 420
            ? "\(sequence.prefix(310)) … (\(card.moves.count) steps) … \(sequence.suffix(75))"
            : sequence
        return "\(card.title.prefix(130)) | \(duration) | [\(gear); \(impact); \(posture); \(tag); \(origin)] | \(preview)"
    }

    public static func hybridDescription(for card: RoutineCard, minutes: Int, rules: [String: GenerationRule]) -> String {
        hybridDescription(for: card, minutes: minutes, summary: summary(for: card, rules: rules))
    }
}

public enum WeeklyAssets {
    public static var directory: URL { Bundle.module.resourceURL!.appending(path: "Weekly") }
    public static var decisionDirectory: URL { directory.appending(path: "Decision") }
}
