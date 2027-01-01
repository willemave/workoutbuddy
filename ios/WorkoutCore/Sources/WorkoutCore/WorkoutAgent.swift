import Foundation

public struct GenerationRules: Codable, Sendable {
    public var version: String
    public var rules: [GenerationRule]
    public var byExerciseID: [String: GenerationRule] {
        Dictionary(uniqueKeysWithValues: rules.map { ($0.exerciseID, $0) })
    }

    /// Demo-backed generation rules bundled directly inside `WorkoutCore` so Release builds
    /// stay synced with the bundled 3D motion pack instead of being capped by legacy R2 pins.
    public static func bundled() throws -> GenerationRules {
        guard let url = Bundle.module.url(forResource: "BundledGenerationRules", withExtension: "json") else {
            throw WorkoutError.noCandidates
        }
        return try JSONDecoder().decode(GenerationRules.self, from: Data(contentsOf: url))
    }

    /// Merges optional remote/installed rules over the bundled demo-backed rules while keeping
    /// the bundled definitions authoritative for overlapping IDs and retaining stricter safety tags.
    public static func effectiveRules(overlay: [String: GenerationRule] = [:]) -> [String: GenerationRule] {
        let base = (try? bundled().byExerciseID) ?? [:]
        guard !overlay.isEmpty else { return base }
        return base.merging(overlay) { bundledRule, remoteRule in
            var merged = bundledRule
            merged.exclusionTags = Array(Set(bundledRule.exclusionTags).union(remoteRule.exclusionTags)).sorted()
            if remoteRule.impact == "high" { merged.impact = "high" }
            return merged
        }
    }
}
public struct CatalogManifest: Codable, Sendable {
    public var schemaVersion: Int
    public var catalogVersion: String
    public var rulesVersion: String
    public var exerciseCount: Int
    public var eligibleCount: Int
    public var catalogSHA256: String
    public var rulesSHA256: String
}

public struct WorkoutProposal: Codable, Sendable {
    public let choices: [Int]
    public let reason: String
    public static func parse(_ text: String, candidateCount: Int, requiredCount: Int) throws -> WorkoutProposal {
        var json = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if json.hasPrefix("```json\n"), json.hasSuffix("```") { json = String(json.dropFirst(8).dropLast(3)) }
        guard text.utf8.count <= 8000 else { throw WorkoutError.invalidProposal }
        let data = Data(json.utf8)
        let proposal: WorkoutProposal
        if let choices = try? JSONDecoder().decode([Int].self, from: data) {
            proposal = WorkoutProposal(choices: choices, reason: "Selected on device from your eligible movements.")
        } else if let strings = try? JSONDecoder().decode([String].self, from: data) {
            let choices = strings.compactMap(Int.init)
            guard choices.count == strings.count,
                  zip(strings, choices).allSatisfy({ $0.0 == String($0.1) }) else { throw WorkoutError.invalidProposal }
            proposal = WorkoutProposal(choices: choices, reason: "Selected on device from your eligible movements.")
        } else if let object = try? JSONDecoder().decode(Self.self, from: data) {
            proposal = object
        } else { throw WorkoutError.invalidProposal }
        guard proposal.choices.count == requiredCount,
              Set(proposal.choices).count == requiredCount,
              proposal.choices.allSatisfy({ (0..<candidateCount).contains($0) }),
              proposal.reason.count <= 300 else { throw WorkoutError.invalidProposal }
        return proposal
    }
}

public actor WorkoutAgent {
    let catalog: CatalogRepository
    let history: HistoryRepository
    let manifest: CatalogManifest
    let rules: [String: GenerationRule]
    var busy = false

    public init(catalog: CatalogRepository, history: HistoryRepository, manifest: CatalogManifest,
                rules: [String: GenerationRule] = [:]) {
        self.catalog = catalog
        self.history = history
        self.manifest = manifest
        self.rules = rules
    }

    static let guidancePlannerVersion = 5
    public static let strengthWorkSeconds = 40
    public static let strengthRestSeconds = 90
    public static let strengthSwitchSeconds = 60
    public static let strengthMaxSets = 4

    private static func strengthMinSets(minutes: Int) -> Int {
        minutes >= 20 ? 2 : 1
    }

    public static func strengthMoveSeconds(sets: Int, isFirst: Bool) -> Int {
        guard sets > 0 else { return 0 }
        return sets * strengthWorkSeconds
            + max(0, sets - 1) * strengthRestSeconds
            + (isFirst ? 0 : strengthSwitchSeconds)
    }

    private static func strengthBaseWork(moveCount: Int, minutes: Int) -> Int {
        guard moveCount > 0 else { return 0 }
        let minSets = strengthMinSets(minutes: minutes)
        return strengthMoveSeconds(sets: minSets, isFirst: true)
            + max(0, moveCount - 1) * strengthMoveSeconds(sets: minSets, isFirst: false)
    }

    private static func timingBudget(kind: WorkoutKind, minutes: Int) -> (warmup: Int, cooldown: Int, work: Int) {
        let warmup: Int
        let cooldown: Int
        switch kind {
        case .hiit:
            warmup = minutes >= 20 ? 180 : 120
            cooldown = 120
        case .strength, .zone2:
            warmup = 180
            cooldown = 120
        }
        return (warmup, cooldown, max(0, minutes * 60 - warmup - cooldown))
    }

    public static func maxMoveCount(kind: WorkoutKind, minutes: Int,
                                    hiitWorkSeconds: Int = TrainingPreferences.defaultHIITWorkSeconds,
                                    hiitRestSeconds: Int = TrainingPreferences.defaultHIITRestSeconds) -> Int {
        let budget = timingBudget(kind: kind, minutes: minutes)
        switch kind {
        case .strength:
            let minSets = strengthMinSets(minutes: minutes)
            let firstMove = strengthMoveSeconds(sets: minSets, isFirst: true)
            let extraMove = strengthMoveSeconds(sets: minSets, isFirst: false)
            guard budget.work >= firstMove else { return 1 }
            return 1 + (budget.work - firstMove) / extraMove
        case .hiit: return max(1, budget.work / max(1, hiitWorkSeconds + hiitRestSeconds))
        case .zone2: return 1
        }
    }

    public static func minimumRenderedSeconds(moveCount: Int, kind: WorkoutKind, minutes: Int,
                                              hiitWorkSeconds: Int = TrainingPreferences.defaultHIITWorkSeconds,
                                              hiitRestSeconds: Int = TrainingPreferences.defaultHIITRestSeconds) -> Int {
        guard moveCount > 0, minutes > 0 else { return .max }
        let budget = timingBudget(kind: kind, minutes: minutes)
        switch kind {
        case .strength:
            return budget.warmup + budget.cooldown + strengthBaseWork(moveCount: moveCount, minutes: minutes)
        case .hiit:
            let interval = max(1, hiitWorkSeconds + hiitRestSeconds)
            let rounds = max(1, budget.work / (moveCount * interval))
            return budget.warmup + budget.cooldown + rounds * moveCount * interval
        case .zone2:
            return budget.warmup + budget.cooldown + moveCount * budget.work
        }
    }

    public static func fitsTargetDuration(moveCount: Int, kind: WorkoutKind, minutes: Int,
                                          hiitWorkSeconds: Int = TrainingPreferences.defaultHIITWorkSeconds,
                                          hiitRestSeconds: Int = TrainingPreferences.defaultHIITRestSeconds) -> Bool {
        minimumRenderedSeconds(moveCount: moveCount, kind: kind, minutes: minutes,
                               hiitWorkSeconds: hiitWorkSeconds, hiitRestSeconds: hiitRestSeconds) <= minutes * 60
    }

    package static func render(manifest: CatalogManifest, date: Date, preferences: TrainingPreferences, now: Date, kind: WorkoutKind, minutes: Int,
                movements: [(Exercise, String)], method: String, reason initialReason: String) -> WorkoutSession {
        let calendar = WeeklyPlanner.calendar()
        let key = WeeklyPlanner.dayKey(date, calendar: calendar)
        let count = movements.count
        let hiitInterval = max(1, preferences.hiitWorkSeconds + preferences.hiitRestSeconds)
        let budget = timingBudget(kind: kind, minutes: minutes)
        let warmup = budget.warmup
        let cooldown = budget.cooldown
        let work = budget.work
        var reason = initialReason
        let initialSets = kind == .strength ? strengthMinSets(minutes: minutes) : 1
        var sets = Array(repeating: initialSets, count: count)
        if kind == .strength, count > 0 {
            // Estimate 10 reps at 4s each, 90s rest between sets, and 60s to switch lifts.
            // Start at minSets per lift and add sets within the target, capped at strengthMaxSets.
            var remaining = work - strengthBaseWork(moveCount: count, minutes: minutes)
            let additionalSetCost = strengthWorkSeconds + strengthRestSeconds
            var index = 0
            while remaining >= additionalSetCost && sets.contains(where: { $0 < strengthMaxSets }) {
                if sets[index] < strengthMaxSets { sets[index] += 1; remaining -= additionalSetCost }
                index = (index + 1) % count
            }
            if remaining > 0 { reason += " Target: \(minutes) min; strength duration is estimated from prescribed sets, rest, and transitions." }
        }
        let intervalRounds = (kind == .hiit && count > 0) ? max(1, work / (count * hiitInterval)) : 0
        var seen = Set<String>()
        let items = movements.enumerated().map { index, movement in
            let (exercise, cue) = movement
            let seconds: Int
            switch kind {
            case .strength: seconds = strengthMoveSeconds(sets: sets[index], isFirst: index == 0)
            case .hiit: seconds = intervalRounds * hiitInterval
            case .zone2: seconds = work
            }
            return WorkoutItem(occurrenceID: seen.insert(exercise.id).inserted ? nil : "\(exercise.id)#\(index)", exercise: exercise, seconds: seconds, instruction: cue,
                               workSeconds: kind == .hiit ? preferences.hiitWorkSeconds : nil,
                               restSeconds: kind == .hiit ? preferences.hiitRestSeconds : nil,
                               prescribedSets: kind == .strength ? sets[index] : nil)
        }
        return WorkoutSession(id: UUID(), createdAt: now, scheduledAt: date, kind: kind,
                              dayKey: key, timeZoneID: calendar.timeZone.identifier,
                              catalogVersion: manifest.catalogVersion, rulesVersion: manifest.rulesVersion,
                              preferences: preferences, items: items, warmupSeconds: warmup,
                              cooldownSeconds: cooldown, generationMethod: method, rationale: reason)
    }
}
