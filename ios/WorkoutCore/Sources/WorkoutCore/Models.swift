import Foundation

public enum WorkoutKind: String, Codable, CaseIterable, Sendable, Identifiable {
    case strength, hiit, zone2
    public var id: String { rawValue }
    public var title: String { switch self { case .strength: "Strength"; case .hiit: "HIIT"; case .zone2: "Zone 2" } }
    public var symbol: String { switch self { case .strength: "dumbbell.fill"; case .hiit: "bolt.heart.fill"; case .zone2: "figure.walk" } }
}

public struct Exercise: Codable, Sendable, Identifiable, Hashable {
    public var id: String
    public var name: String
    public var description: String
    public var imageURL: URL
    public var imageAlt: String
    public var equipment: [String]
    public var sourceURL: URL?
}

public struct GenerationRule: Codable, Sendable, Equatable {
    public var exerciseID: String
    public var kinds: [WorkoutKind]
    public var requiredEquipment: [String]
    public var cue: String
    public var impact: String
    public var exclusionTags: [String]
    public var skillLevel: String? = nil
    public var dose: String? = nil
    public var family: String? = nil
    public var pattern: String? = nil
    public var focus: [String]? = nil
    public var coachTargets: [String]? = nil
}

public struct TrainingPreferences: Codable, Sendable, Equatable {
    // Calendar weekday: Sunday=1, Monday=2. Absence means rest.
    public var weekdays: [Int: WorkoutKind] = [2: .strength, 3: .zone2, 4: .hiit, 6: .strength, 7: .zone2]
    public var setupComplete = false
    public var equipmentNarration = ""
    public var strengthDays: Int { count(for: .strength) }
    public var hiitDays: Int { count(for: .hiit) }
    public var zone2Days: Int { count(for: .zone2) }
    public var weeklyMinutes = 150
    public var equipment: Set<String> = ["Bodyweight", "Mat"]
    public var excludedExerciseIDs: Set<String> = []
    public var includeWarmup = true
    public var warmupStyle: WarmupStyle = .standard
    public var activeWarmupStyle: WarmupStyle? { includeWarmup ? warmupStyle : nil }
    public var lowImpactOnly = true
    public var excludedTags: Set<String> = []
    public var context = "General fitness" {
        didSet { originalContext = nil }
    }
    public var originalContext: String?
    public var displayContext: String { originalContext ?? context }
    public static let defaultHIITWorkSeconds = 40
    public static let defaultHIITRestSeconds = 20
    public static let defaultHIITMinutes = 20
    public static let defaultSessionMinutes = 30

    // HIIT interval plan used when a HIIT day is generated: seconds on, seconds rest.
    public var hiitWorkSeconds = defaultHIITWorkSeconds
    public var hiitRestSeconds = defaultHIITRestSeconds
    // Optional per-day minutes (weekday -> minutes). Empty means weeklyMinutes is auto-allocated
    // with HIIT capped at 20 min when non-HIIT days can absorb the remaining minutes.
    // When set, it covers every training day and sums to weeklyMinutes.
    public var dayMinutes: [Int: Int] = [:]
    public init() {}
    private enum CodingKeys: String, CodingKey {
        case weekdays, setupComplete, equipmentNarration, weeklyMinutes, equipment
        case includeWarmup, warmupStyle, excludedExerciseIDs, lowImpactOnly, excludedTags, context, originalContext, hiitWorkSeconds, hiitRestSeconds, dayMinutes
    }
    public init(from decoder: Decoder) throws {
        self.init()
        let values = try decoder.container(keyedBy: CodingKeys.self)
        weekdays = try values.decodeIfPresent([Int: WorkoutKind].self, forKey: .weekdays) ?? weekdays
        setupComplete = try values.decodeIfPresent(Bool.self, forKey: .setupComplete) ?? setupComplete
        equipmentNarration = try values.decodeIfPresent(String.self, forKey: .equipmentNarration) ?? equipmentNarration
        weeklyMinutes = try values.decodeIfPresent(Int.self, forKey: .weeklyMinutes) ?? weeklyMinutes
        equipment = try values.decodeIfPresent(Set<String>.self, forKey: .equipment) ?? equipment
        excludedExerciseIDs = try values.decodeIfPresent(Set<String>.self, forKey: .excludedExerciseIDs) ?? excludedExerciseIDs
        includeWarmup = try values.decodeIfPresent(Bool.self, forKey: .includeWarmup) ?? true
        warmupStyle = try values.decodeIfPresent(WarmupStyle.self, forKey: .warmupStyle) ?? .standard
        lowImpactOnly = try values.decodeIfPresent(Bool.self, forKey: .lowImpactOnly) ?? lowImpactOnly
        excludedTags = try values.decodeIfPresent(Set<String>.self, forKey: .excludedTags) ?? excludedTags
        context = try values.decodeIfPresent(String.self, forKey: .context) ?? context
        originalContext = try values.decodeIfPresent(String.self, forKey: .originalContext)
        hiitWorkSeconds = try values.decodeIfPresent(Int.self, forKey: .hiitWorkSeconds) ?? hiitWorkSeconds
        hiitRestSeconds = try values.decodeIfPresent(Int.self, forKey: .hiitRestSeconds) ?? hiitRestSeconds
        dayMinutes = try values.decodeIfPresent([Int: Int].self, forKey: .dayMinutes) ?? dayMinutes
    }
    public var workoutDays: Int { weekdays.count }
    public func count(for kind: WorkoutKind) -> Int {
        weekdays.values.filter { $0 == kind }.count
    }
    public func validate() throws {
        guard weekdays.keys.allSatisfy({ (1...7).contains($0) }),
              (1...7).contains(workoutDays),
              weeklyMinutes >= workoutDays * 10, weeklyMinutes <= workoutDays * 90,
              context.count <= 1000, (originalContext?.count ?? 0) <= 240, equipmentNarration.count <= 2000,
              (10...180).contains(hiitWorkSeconds), (5...180).contains(hiitRestSeconds),
              dayMinutes.values.allSatisfy({ (10...90).contains($0) }),
              dayMinutes.isEmpty || (Set(dayMinutes.keys) == Set(weekdays.keys) && dayMinutes.values.reduce(0, +) == weeklyMinutes) else {
            throw WorkoutError.invalidPreferences
        }
    }

    /// Minutes planned for a calendar weekday, or nil for a rest day.
    public func plannedMinutes(weekday: Int) -> Int? {
        guard weekdays[weekday] != nil else { return nil }
        if let minutes = dayMinutes[weekday] { return minutes }
        return autoSplitMinutes()[weekday]
    }
    private func autoSplitMinutes() -> [Int: Int] {
        let ordered = [2, 3, 4, 5, 6, 7, 1].filter { weekdays[$0] != nil }
        guard !ordered.isEmpty else { return [:] }
        var result: [Int: Int] = [:]
        let base = weeklyMinutes / ordered.count
        let rem = weeklyMinutes % ordered.count
        for (index, day) in ordered.enumerated() {
            result[day] = base + (index < rem ? 1 : 0)
        }
        let hiitDays = ordered.filter { weekdays[$0] == .hiit }
        guard !hiitDays.isEmpty, hiitDays.count < ordered.count else { return result }
        var spare = 0
        for day in hiitDays {
            let current = result[day] ?? 0
            if current > Self.defaultHIITMinutes {
                spare += current - Self.defaultHIITMinutes
                result[day] = Self.defaultHIITMinutes
            }
        }
        guard spare > 0 else { return result }
        func distribute(_ pool: inout Int, across days: [Int]) {
            guard pool > 0, !days.isEmpty else { return }
            var active = days
            while pool > 0 && !active.isEmpty {
                let share = max(1, pool / active.count)
                var nextActive: [Int] = []
                for day in active where pool > 0 {
                    let room = 90 - (result[day] ?? 0)
                    guard room > 0 else { continue }
                    let add = min(room, min(share, pool))
                    result[day, default: 0] += add
                    pool -= add
                    if (result[day] ?? 0) < 90 { nextActive.append(day) }
                }
                active = nextActive
            }
        }
        // Spare minutes from capping HIIT flow to Zone 2 first, then Strength, then back to HIIT only if non-HIIT days hit 90.
        distribute(&spare, across: ordered.filter { weekdays[$0] == .zone2 })
        distribute(&spare, across: ordered.filter { weekdays[$0] == .strength })
        distribute(&spare, across: hiitDays)
        return result
    }
    /// Sets one training day's minutes (10–90). The other days keep their current minutes.
    public mutating func setMinutes(_ minutes: Int, forWeekday weekday: Int) {
        guard weekdays[weekday] != nil else { return }
        if dayMinutes.isEmpty {
            dayMinutes = Dictionary(uniqueKeysWithValues: weekdays.keys.compactMap { day in plannedMinutes(weekday: day).map { (day, $0) } })
        }
        dayMinutes[weekday] = min(90, max(10, minutes))
        weeklyMinutes = dayMinutes.values.reduce(0, +)
    }
    /// Changes a day's type (nil = rest) and keeps per-day minutes consistent.
    public mutating func setWorkoutKind(_ kind: WorkoutKind?, forWeekday weekday: Int) {
        let wasTraining = weekdays[weekday] != nil
        weekdays[weekday] = kind
        guard !dayMinutes.isEmpty else { return }
        if kind == nil {
            dayMinutes[weekday] = nil
        } else if !wasTraining {
            dayMinutes[weekday] = kind == .hiit ? Self.defaultHIITMinutes : Self.defaultSessionMinutes
        }
        weeklyMinutes = dayMinutes.values.reduce(0, +)
    }
    /// Tap behavior: up to the next multiple of 10; after 60, back to 10.
    public static func nextTapMinutes(_ minutes: Int) -> Int {
        minutes >= 60 ? 10 : (minutes / 10 + 1) * 10
    }
}

public struct WorkoutItem: Codable, Sendable, Identifiable, Equatable {
    public var occurrenceID: String? = nil
    public var id: String { occurrenceID ?? exercise.id }
    public var exercise: Exercise
    public var seconds: Int
    public var instruction: String
    public var workSeconds: Int?
    public var restSeconds: Int?
    public var prescribedSets: Int?
}

public struct SessionConstraints: Codable, Sendable, Equatable {
    // Edits respect the selected session’s tools. Only allowedEquipment carries across the week.
    var sessionEquipment: Set<String>?
    var quietWarmup = false
    public var excludedTags: Set<String>
    public var allowedEquipment: Set<String>?
    public var excludingLunges: Bool
    public var lowImpact: Bool
    public var excludedExerciseIDs: Set<String>

    public init(
        excludedTags: Set<String> = [],
        allowedEquipment: Set<String>? = nil,
        excludingLunges: Bool = false,
        lowImpact: Bool = false,
        excludedExerciseIDs: Set<String> = []
    ) {
        self.excludedTags = excludedTags
        self.allowedEquipment = allowedEquipment
        self.excludingLunges = excludingLunges
        self.lowImpact = lowImpact
        self.excludedExerciseIDs = excludedExerciseIDs
    }

    private enum CodingKeys: String, CodingKey {
        case excludedTags, allowedEquipment, excludingLunges, lowImpact, excludedExerciseIDs, quietWarmup, sessionEquipment
    }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        excludedTags = try c.decodeIfPresent(Set<String>.self, forKey: .excludedTags) ?? []
        allowedEquipment = try c.decodeIfPresent(Set<String>.self, forKey: .allowedEquipment)
        sessionEquipment = try c.decodeIfPresent(Set<String>.self, forKey: .sessionEquipment)
        quietWarmup = try c.decodeIfPresent(Bool.self, forKey: .quietWarmup) ?? false
        excludingLunges = try c.decodeIfPresent(Bool.self, forKey: .excludingLunges) ?? false
        lowImpact = try c.decodeIfPresent(Bool.self, forKey: .lowImpact) ?? false
        excludedExerciseIDs = try c.decodeIfPresent(Set<String>.self, forKey: .excludedExerciseIDs) ?? []
    }

    public var isEmpty: Bool {
        !quietWarmup && excludedTags.isEmpty && allowedEquipment == nil && sessionEquipment == nil
            && !excludingLunges && !lowImpact && excludedExerciseIDs.isEmpty
    }
}

public struct WorkoutSession: Codable, Sendable, Identifiable, Equatable {
    public var id: UUID
    public var createdAt: Date
    public var scheduledAt: Date
    public var kind: WorkoutKind
    public var dayKey: String
    public var timeZoneID: String
    public var catalogVersion: String
    public var rulesVersion: String
    public var weeklyCatalogSHA256: String? = nil
    public var sourceRoutineID: String? = nil
    public var assetReleaseSHA256: String? = nil
    public var plannerVersion: Int? = nil
    var openingPair: OpeningPair? = nil
    public var preferences: TrainingPreferences
    public var constraints: SessionConstraints? = nil
    public var coachingNote: String? = nil
    public var originalCoachingNote: String? = nil
    public var items: [WorkoutItem]
    public var targetMinutes: Int? = nil
    var strengthEffort: StrengthEffort? = nil
    public var warmup: WarmupBlock? = nil
    public var warmupSeconds: Int
    public var cooldownSeconds: Int
    public var generationMethod: String
    public var rationale: String
    public var totalSeconds: Int { (warmup?.totalSeconds ?? warmupSeconds) + cooldownSeconds + items.reduce(0) { $0 + $1.seconds } }

    /// Preferences narrowed by any active per-session directive constraints (without mutating saved `preferences`).
    public var effectivePreferences: TrainingPreferences { effectivePreferences(from: preferences) }

    func effectivePreferences(from preferences: TrainingPreferences) -> TrainingPreferences {
        guard let constraints, !constraints.isEmpty else { return preferences }
        var next = preferences
        next.excludedTags.formUnion(constraints.excludedTags)
        next.excludedExerciseIDs.formUnion(constraints.excludedExerciseIDs)
        for allowed in [constraints.allowedEquipment, constraints.sessionEquipment].compactMap({ $0 }) {
            next.equipment.formIntersection(allowed)
            next.equipment.insert("Bodyweight")
        }
        if constraints.lowImpact {
            next.lowImpactOnly = true
        }
        return next
    }
}

extension WorkoutSession {
    // Derive coaching from the current draft. Swapping one slot keeps its
    // individual identity, and undo restores the challenge without a migration.
    public var hasPunchChallenge: Bool {
        guard kind == .hiit, sourceRoutineID == "program-hiit-coach-punch-test",
              items.count == 12 else { return false }
        return [3, 7, 11].allSatisfy { items[$0].exercise.id == "double-punch" }
    }

    public var usesSingleDumbbell: Bool {
        sourceRoutineID == "program-hiit-coach-one-bell" &&
        items.map(\.exercise.id) == ["close-stance-single-dumbbell-squat", "wood-chop", "high-knee-march", "cross-punch"]
    }

    public func ladderReps(at index: Int) -> [Int]? {
        guard kind == .strength, (plannerVersion ?? 0) >= 4, sourceRoutineID?.hasPrefix("program-") == true,
              items.count >= 2, items.indices.contains(index), index >= items.count - 2,
              items.suffix(2).allSatisfy({ $0.prescribedSets == 3 }),
              items.suffix(2).map(\.exercise.id) == ["push-up", "bodyweight-squat"] else { return nil }
        return index == items.count - 2 ? [8, 6, 4] : [4, 6, 8]
    }
}

public struct StrengthSet: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID = UUID()
    public var reps: Int
    public var weight: Double
    public init(reps: Int = 8, weight: Double = 0) { self.reps = reps; self.weight = weight }
}

public struct ExerciseActual: Codable, Sendable, Equatable, Identifiable {
    public var occurrenceID: String? = nil
    public var id: String { occurrenceID ?? exerciseID }
    public var exerciseID: String
    public var completed: Bool
    public var notes: String
    public var sets: [StrengthSet]
    public init(exerciseID: String, occurrenceID: String? = nil, completed: Bool = false, notes: String = "", sets: [StrengthSet] = []) {
        self.exerciseID = exerciseID; self.occurrenceID = occurrenceID; self.completed = completed; self.notes = notes; self.sets = sets
    }
}

public struct WorkoutLog: Codable, Sendable, Identifiable, Equatable {
    public var id: UUID { session.id }
    public var session: WorkoutSession
    public var finishedAt: Date
    public var actualMinutes: Int
    public var effort: Int
    public var actuals: [ExerciseActual]
    public var rawNote: String
    public var summary: String
    public var weightUnit: String
    public var summaryProvenance: String
    public init(session: WorkoutSession, finishedAt: Date = .now, actualMinutes: Int, effort: Int,
                actuals: [ExerciseActual], rawNote: String, summary: String, weightUnit: String = "kg", summaryProvenance: String = "User text") {
        self.session = session; self.finishedAt = finishedAt; self.actualMinutes = actualMinutes
        self.effort = effort; self.actuals = actuals; self.rawNote = rawNote; self.summary = summary
        self.weightUnit = weightUnit; self.summaryProvenance = summaryProvenance
    }
    public func validate() throws {
        guard (1...180).contains(actualMinutes), (1...10).contains(effort),
              rawNote.count <= 4000, summary.count <= 4000,
              actuals.count == session.items.count,
              Set(actuals.map(\.id)) == Set(session.items.map(\.id)),
              actuals.allSatisfy({ actual in session.items.contains { $0.id == actual.id && $0.exercise.id == actual.exerciseID } }),
              actuals.contains(where: \.completed), ["kg", "lb"].contains(weightUnit),
              actuals.allSatisfy({ actual in
                  actual.notes.count <= 500 && actual.sets.count <= 20 &&
                  (actual.completed || actual.sets.isEmpty) &&
                  (session.kind != .strength || !actual.completed || !actual.sets.isEmpty) &&
                  actual.sets.allSatisfy { (1...200).contains($0.reps) && $0.weight.isFinite && (0...1000).contains($0.weight) }
              }) else {
            throw WorkoutError.invalidLog
        }
    }
}

public enum WorkoutError: Error, LocalizedError, Sendable {
    case database(String), invalidPreferences, invalidLog, invalidProposal, noCandidates, weekComplete, draftUnavailable, modelUnavailable, modelTimedOut, modelContextTooLong, invalidStrengthSet, busy
    public var errorDescription: String? {
        switch self {
        case .database(let message): "Storage error: \(message)"
        case .invalidPreferences: "Choose 1–7 workout days, an average of 10–90 minutes per day, and HIIT intervals of 10–180 s on and 5–180 s rest."
        case .invalidLog: "Mark at least one exercise complete and enter valid minutes and effort."
        case .invalidProposal: "The model's workout did not pass validation."
        case .noCandidates: "The planner couldn’t find a workout for this day in the exercise catalog. Try again."
        case .weekComplete: "Your planned sessions or minute target are complete for this week. Adjust your plan to add more."
        case .draftUnavailable: "This workout has changed. Open the current workout from your week."
        case .modelUnavailable: "Weekly planning requires the on-device model. Check that the app’s model download is complete."
        case .modelContextTooLong: "The local model input is too long. Please shorten your note or training goal."
        case .modelTimedOut: "The local model took too long or returned an incomplete response. Please try again."
        case .invalidStrengthSet: "For each completed strength exercise, add the sets you did and enter reps and weight. Use 0 for bodyweight."
        case .busy: "Another generation is still finishing. Please try again shortly."
        }
    }
}
