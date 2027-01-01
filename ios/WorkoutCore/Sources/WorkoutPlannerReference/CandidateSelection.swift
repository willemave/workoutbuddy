import Foundation
import WorkoutCore

extension WorkoutTools {
    /// Historical daily selector used by the JSON comparison experiments.
    public func candidates(kind: WorkoutKind, preferences: TrainingPreferences, dayKey: String,
                           history: [WorkoutLog] = []) async throws -> [(Exercise, GenerationRule)] {
        CandidateSelection.select(try await searchExercises(kind: kind, preferences: preferences),
                                  kind: kind, context: preferences.context, seed: dayKey, history: history, rules: rules.rules)
    }
}

public enum CandidateSelection {
    public static let limit = 24

    private static func stableHash(_ text: String) -> UInt64 {
        text.utf8.reduce(UInt64(14695981039346656037)) { ($0 ^ UInt64($1)) &* 1099511628211 }
    }
    private static func dayNumber(_ seed: String) -> UInt64 {
        let parts = seed.split(separator: "-").compactMap { Int($0) }
        if parts.count == 3, (1...12).contains(parts[1]), (1...31).contains(parts[2]) {
            var calendar = Calendar(identifier: .gregorian); calendar.timeZone = TimeZone(secondsFromGMT: 0)!
            if let date = calendar.date(from: DateComponents(year: parts[0], month: parts[1], day: parts[2])) {
                return UInt64(max(0, Int(date.timeIntervalSince1970 / 86400)))
            }
        }
        return stableHash(seed)
    }

    public static func select(_ eligible: [(Exercise, GenerationRule)], kind: WorkoutKind, context: String, seed: String,
                              history: [WorkoutLog], rules: [GenerationRule]) -> [(Exercise, GenerationRule)] {
        let words = Set(context.lowercased().split(whereSeparator: { !$0.isLetter }).map(String.init))
        let beginner = !words.isDisjoint(with: ["beginner", "beginners", "novice"])
        let expert = !words.isDisjoint(with: ["advanced", "expert", "technical"])
        // Coverage rotation must respect experience just as the ranked slots do.
        // Nil preserves compatibility with the original rules, which had no skill metadata.
        let eligible = eligible.filter {
            (!beginner || $0.1.skillLevel == nil || $0.1.skillLevel == "basic")
                && (expert || $0.1.skillLevel != "advanced") && $0.1.skillLevel != "unclear"
        }
        guard !eligible.isEmpty else { return [] }
        let lookup = Dictionary(rules.map { ($0.exerciseID, $0.family ?? $0.exerciseID) }, uniquingKeysWith: { first, _ in first })
        let recentIDs = Set(history.prefix(14).flatMap { $0.actuals.filter(\.completed).map(\.exerciseID) })
        let recentFamilies = Set(recentIDs.compactMap { lookup[$0] })
        var focus = Set<String>()
        if !words.isDisjoint(with: ["upper", "arms", "chest", "back", "shoulders"]) { focus.insert("upper-body") }
        if !words.isDisjoint(with: ["lower", "legs", "glutes"]) { focus.insert("lower-body") }
        if !words.isDisjoint(with: ["core", "abs", "abdominal"]) { focus.insert("core") }
        let goalText = " " + context.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).joined(separator: " ") + " "
        let equipmentNames = EquipmentParser.options.map {
            " " + $0.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).joined(separator: " ") + " "
        }
        let requestedIDs = Set(eligible.filter {
            let name = " " + $0.0.name.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).joined(separator: " ") + " "
            return goalText.contains(name) && !equipmentNames.contains(where: { $0.contains(name) })
        }.map { $0.0.id })
        let resistanceEquipment: Set<String> = ["Dumbbell", "Kettlebell", "Barbell", "Resistance Band", "TRX",
            "Medicine Ball", "Slam Ball", "Battle Ropes", "Sandbag", "Landmine", "Sled"]
        let primaryStrengthFamilies: Set<String> = ["row", "pull-up", "push-up", "chest-press", "bench-press",
            "floor-press", "overhead-press", "shoulder-press", "suspension-chest-press", "dip", "deadlift",
            "good-morning", "hip-thrust", "glute-bridge", "squat", "lunge", "split-squat", "reverse-lunge",
            "side-lunge", "lateral-lunge", "step-up"]
        func computeScore(_ row: (Exercise, GenerationRule)) -> Int {
            let target = Set(row.1.focus ?? [])
            let name = row.0.name.lowercased()
            let explicitName = requestedIDs.contains(row.0.id) ? 60 + name.split(separator: " ").count : 0
            let skill = beginner ? (row.1.skillLevel == "basic" ? 25 : row.1.skillLevel == "advanced" ? -50 : 0)
                : (!expert && row.1.skillLevel == "advanced" ? -20 : row.1.skillLevel == "basic" ? 5 : 0)
            // Eligibility already verifies availability. Prefer usable resistance over
            // easy unloaded variants without displacing explicit requests or hard filters.
            let matchesFocus = focus.isEmpty || !focus.isDisjoint(with: target)
            let primaryFamily = primaryStrengthFamilies.contains(row.1.family ?? "")
            let usefulResistance = primaryFamily
                || ["squat", "lunge", "hinge", "carry", "conditioning", "locomotion"].contains(row.1.pattern ?? "")
                || (row.1.pattern == "combination" && !target.isDisjoint(with: ["lower-body", "full-body"]))
                || (focus == ["core"] && row.1.pattern == "core")
            let resistance = usefulResistance && !resistanceEquipment.isDisjoint(with: row.1.requiredEquipment)
                ? (kind == .strength ? 12 : kind == .hiit ? 8 : 0) : 0
            let primary = kind == .strength && primaryFamily && matchesFocus && focus != ["core"] ? 8 : 0
            let directCore = focus == ["core"] && row.1.pattern == "core" ? 10 : 0
            return explicitName + skill + resistance + primary + directCore + (!focus.isEmpty && matchesFocus ? 25 : 0)
                - (recentIDs.contains(row.0.id) ? 8 : 0)
                - (recentFamilies.contains(row.1.family ?? row.0.id) ? 4 : 0)
        }
        let scores = Dictionary(eligible.map { ($0.0.id, computeScore($0)) }, uniquingKeysWith: { first, _ in first })
        let ties = Dictionary(eligible.map { ($0.0.id, stableHash(seed + "|" + $0.0.id)) }, uniquingKeysWith: { first, _ in first })
        func score(_ row: (Exercise, GenerationRule)) -> Int { scores[row.0.id] ?? 0 }
        // Twelve rotating slots guarantee every eligible ID remains reachable, even when
        // a large family or focus would otherwise dominate ranking. No random hash starvation.
        // A fixed permutation keeps exhaustive rotation while avoiding alphabetic
        // clusters such as twelve overhead or twelve dumbbell-curl variants.
        let coverageHashes = Dictionary(eligible.map { ($0.0.id, stableHash("coverage-v4|" + $0.0.id)) },
                                        uniquingKeysWith: { first, _ in first })
        let sorted = eligible.sorted {
            let a = coverageHashes[$0.0.id]!, b = coverageHashes[$1.0.id]!
            return a != b ? a < b : $0.0.id < $1.0.id
        }
        let offset = Int((dayNumber(seed) % UInt64(sorted.count)) * 12 % UInt64(sorted.count))
        let rotated = Array(sorted[offset...] + sorted[..<offset])
        let coverage = Array(rotated.prefix(min(12, sorted.count)))
        var pool = eligible.sorted {
            let a = score($0), b = score($1)
            return a != b ? a > b : ties[$0.0.id]! < ties[$1.0.id]!
        }
        var selected: [(Exercise, GenerationRule)] = []
        var families = Set<String>()
        if kind == .strength {
            let wanted: [Set<String>]
            if focus == ["upper-body"] { wanted = [["push"], ["pull"]] }
            else if focus == ["lower-body"] { wanted = [["squat", "lunge"], ["hinge"]] }
            else if focus == ["core"] { wanted = [] }
            else { wanted = [["squat", "lunge"], ["push"], ["pull"], ["hinge"]] }
            for group in wanted {
                if let index = pool.firstIndex(where: {
                    group.contains($0.1.pattern ?? "") && !families.contains($0.1.family ?? $0.0.id)
                    && (!group.isDisjoint(with: ["push", "pull"])
                        ? !Set($0.1.focus ?? []).isDisjoint(with: ["upper-body", "full-body"])
                        : !Set($0.1.focus ?? []).isDisjoint(with: ["lower-body", "full-body"]))
                    && (!beginner || $0.1.skillLevel == nil || $0.1.skillLevel == "basic")
                }) {
                    let row = pool.remove(at: index)
                    selected.append(row); families.insert(row.1.family ?? row.0.id)
                }
            }
        }
        while selected.count < min(12, eligible.count), !pool.isEmpty {
            let familyCounts = Dictionary(selected.map { ($0.1.family ?? $0.0.id, 1) }, uniquingKeysWith: +)
            let patternCounts = Dictionary(selected.map { ($0.1.pattern ?? "", 1) }, uniquingKeysWith: +)
            // Look beyond the highest tied score before repeating a family. Explicit
            // named requests remain authoritative, and sparse pools can still fill.
            var available = pool.indices.filter {
                familyCounts[pool[$0].1.family ?? pool[$0].0.id, default: 0] < 2 || requestedIDs.contains(pool[$0].0.id)
            }
            if available.isEmpty { available = Array(pool.indices) }
            if kind == .hiit && selected.filter({ !resistanceEquipment.isDisjoint(with: $0.1.requiredEquipment) }).count >= 6 {
                let mixed = available.filter {
                    resistanceEquipment.isDisjoint(with: pool[$0].1.requiredEquipment) || requestedIDs.contains(pool[$0].0.id)
                }
                if !mixed.isEmpty { available = mixed }
            }
            func effectiveScore(_ index: Int) -> Int {
                let row = pool[index]
                let repeatPenalty = requestedIDs.contains(row.0.id) ? 0 : 16 * familyCounts[row.1.family ?? row.0.id, default: 0]
                return score(row) - repeatPenalty - 3 * patternCounts[row.1.pattern ?? "", default: 0]
            }
            let index = available.max {
                let a = effectiveScore($0), b = effectiveScore($1)
                return a != b ? a < b : ties[pool[$0].0.id]! > ties[pool[$1].0.id]!
            }!
            let row = pool.remove(at: index)
            selected.append(row); families.insert(row.1.family ?? row.0.id)
        }
        var ids = Set(selected.map { $0.0.id })
        for row in coverage + pool where selected.count < limit {
            if ids.insert(row.0.id).inserted { selected.append(row) }
        }
        return selected
    }
}
