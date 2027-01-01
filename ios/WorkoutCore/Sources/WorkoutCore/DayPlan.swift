import Foundation

public enum WarmupPhase: String, Codable, Sendable { case raise, mobilize, prime }

public enum WarmupStyle: String, Codable, CaseIterable, Sendable, Identifiable {
    case standard
    case backFriendly
    case hipFlexor
    case hipPreWorkout

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .standard: "Standard"
        case .backFriendly: "Back-Friendly Reset"
        case .hipFlexor: "Hip Flexor & Mobility"
        case .hipPreWorkout: "Hip Pre-Workout"
        }
    }

    public var subtitle: String {
        switch self {
        case .standard: "Full body, with jumps"
        case .backFriendly: "Gentle, for a sore lower back"
        case .hipFlexor: "Opens and strengthens the hips"
        case .hipPreWorkout: "Hips first, no jumps"
        }
    }

    public var targetMinutes: Int {
        switch self {
        case .hipFlexor: 6
        case .standard, .backFriendly, .hipPreWorkout: 5
        }
    }
}

public struct WarmupStep: Identifiable, Codable, Equatable, Sendable {
    public let id: Int
    public let phase: WarmupPhase
    public let exercise: Exercise
    public let seconds: Int
    public let cue: String
}

public struct WarmupBlock: Codable, Equatable, Sendable {
    public let style: WarmupStyle
    public let steps: [WarmupStep]
    public var totalSeconds: Int { steps.reduce(0) { $0 + $1.seconds } }
    public static var builtInExerciseIDs: Set<String> { Set(DayPlan.builtInMobilityExercises.keys) }

    public init(style: WarmupStyle = .standard, steps: [WarmupStep]) {
        self.style = style
        self.steps = steps
    }

    private enum CodingKeys: String, CodingKey { case style, steps }
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        style = try container.decodeIfPresent(WarmupStyle.self, forKey: .style) ?? .standard
        steps = try container.decode([WarmupStep].self, forKey: .steps)
    }
}

enum WarmupGenerator {
    static func make(style: WarmupStyle = .standard, includesSquat: Bool = false, available: [String: Exercise], rules: [String: GenerationRule] = [:]) -> WarmupBlock? {
        var steps = [WarmupStep]()
        let fallback = ["high-knee-march", "march-in-place", "step-touch", "leg-swing", "bent-knee-hip-flexor-lift", "standing-elbow-to-knee", "side-arm-raise", "bodyweight-squat", "step-jack"]
        func add(_ phase: WarmupPhase, _ seconds: Int, _ choices: [String], _ cue: String) {
            let options = (choices + fallback).compactMap { available[$0] }
            guard let exercise = options.first(where: { candidate in
                !steps.contains { $0.exercise.id == candidate.id }
            }) ?? options.first else { return }
            let resolvedCue = exercise.id == choices.first ? cue : (rules[exercise.id]?.cue ?? cue)
            steps.append(WarmupStep(id: steps.count, phase: phase, exercise: exercise, seconds: seconds, cue: resolvedCue))
        }

        switch style {
        case .standard:
            add(.raise, 120, ["air-bike-ride","cycling","rowing","jumping-jack","step-jack","high-knee-march","step-touch"],
                "Start easy. Pick up the pace for the last 30 seconds.")
            add(.mobilize, 40, ["hand-walkout","bird-dog","standing-elbow-to-knee","march-in-place"], "Move slowly through a comfortable range.")
            add(.mobilize, 40, includesSquat ? ["glute-bridge","bodyweight-squat","lateral-lunge","single-leg-hinge","front-kick"] :
                    ["bodyweight-squat","glute-bridge","lateral-lunge","single-leg-hinge","front-kick"], "Move smoothly through your hips.")
            add(.mobilize, 40, ["push-up","shoulder-tap","reverse-snow-angel","side-arm-raise","punch"], "Keep an easy rhythm. Rest as needed.")
            add(.prime, 30, ["high-knee","high-knee-march","step-touch"], "Quicken your tempo while staying light.")
            add(.prime, 30, ["burpee","squat-to-overhead-reach","step-jack","cross-punch"], "Finish with a few easy reps. Save energy for the workout.")

        case .backFriendly:
            add(.raise, 60, ["high-knee-march", "march-in-place", "step-touch"],
                "March easily in place with soft landings to warm up your hips.")
            add(.mobilize, 45, ["cat-camel", "leg-swing", "standing-elbow-to-knee"],
                "Move slowly through a small, comfortable range. Stop short of pain.")
            add(.mobilize, 45, ["supported-90-90-hip-switch", "half-kneeling-hip-flexor-stretch", "leg-swing", "glute-bridge"],
                "Hands behind you for support, feet on the floor. Rotate both knees gently side to side.")
            add(.mobilize, 50, ["glute-bridge", "glute-bridge-march", "single-leg-hinge", "bodyweight-squat"],
                "Press through your heels and squeeze your glutes without overarching your back.")
            add(.prime, 50, ["bird-dog", "dead-bug", "bent-knee-hip-flexor-lift", "standing-elbow-to-knee"],
                "Brace lightly and extend opposite arm and leg while keeping hips level.")
            add(.prime, 50, ["dead-bug", "bodyweight-clamshell", "bent-knee-hip-flexor-lift", "march-in-place"],
                "Keep your low back gently neutral and move one leg in a short, controlled range.")

        case .hipFlexor:
            add(.raise, 60, ["high-knee-march", "march-in-place", "step-touch"],
                "Lift one knee at a time at a slow, steady pace with tall posture.")
            add(.mobilize, 60, ["supported-90-90-hip-switch", "leg-swing", "half-kneeling-hip-flexor-stretch"],
                "Lean back onto your hands, feet on the floor, and rock your hips smoothly through a comfortable 90/90 arc.")
            add(.mobilize, 60, ["half-kneeling-hip-flexor-stretch", "reverse-lunge", "lateral-lunge", "leg-swing"],
                "Half-kneeling, 30s per side. Tuck your pelvis under and keep ribs down without overarching.")
            add(.prime, 60, ["bent-knee-hip-flexor-lift", "high-knee-march", "standing-elbow-to-knee"],
                "Controlled bent-knee lifts, 6–10 slow reps per side. Stay tall and skip straight-leg raises if your back feels tight.")
            add(.prime, 60, ["bodyweight-clamshell", "glute-bridge", "side-step"],
                "30s per side. Keep your pelvis stacked and open the top knee with control.")
            add(.prime, 60, ["glute-bridge-march", "glute-bridge", "single-leg-hinge", "dead-bug"],
                "Hold a low bridge and lift one foot an inch at a time with zero hip drop.")

        case .hipPreWorkout:
            add(.raise, 90, ["high-knee-march", "step-touch", "march-in-place"],
                "Start easy and pick up the pace for the last 30 seconds while staying light.")
            add(.mobilize, 45, ["leg-swing", "high-knee-march", "step-touch"],
                "Hold a wall or chair for balance. Swing one leg gently forward and back without arching.")
            add(.mobilize, 45, ["half-kneeling-hip-flexor-stretch", "lateral-lunge", "reverse-lunge", "supported-90-90-hip-switch"],
                "Shallow supported lunge—stay tall and skip deep twists if your back feels tight.")
            add(.mobilize, 40, ["glute-bridge", "glute-bridge-march", "bodyweight-clamshell"],
                "Drive through your heels to wake up your glutes without hyperextending.")
            add(.prime, 40, ["bird-dog", "dead-bug", "bent-knee-hip-flexor-lift", "standing-elbow-to-knee"],
                "Brace your trunk and move slowly with square hips.")
            add(.prime, 40, includesSquat ? ["single-leg-hinge", "bodyweight-squat", "glute-bridge"] : ["bodyweight-squat", "single-leg-hinge", "glute-bridge"],
                "Easy, controlled rehearsal reps to prime your hips for the first set.")
        }
        return steps.count == 6 ? WarmupBlock(style: style, steps: steps) : nil
    }
}

struct DayPlan {
    let rules: [String: GenerationRule]
    let ids: Set<String>
    let bank: UnifiedRuleBank?
    let demos: WorkoutDemos?

    init(rules: [String: GenerationRule], demos: WorkoutDemos? = nil) throws {
        // Build 8 pins just 20 rules. Keep the reviewed constraints for additions and unified rules available offline.
        guard let url = Bundle.module.url(forResource: "DayRules", withExtension: "json") else { throw WorkoutError.noCandidates }
        let additions = try JSONDecoder().decode([GenerationRule].self, from: Data(contentsOf: url))
        let unified = (try? UnifiedRuleBank.bundled().asGenerationRules) ?? [:]
        let augmentedBank = demos.flatMap { try? UnifiedRuleBank.bundled().augmented(with: rules, demos: $0) }
        self.demos = demos
        self.bank = augmentedBank
        var allIDs = Set(additions.map(\.exerciseID)).union(unified.keys)
        if let augmentedBank {
            allIDs.formUnion(augmentedBank.moves.keys)
        }
        ids = allIDs
        var combined = unified
        for item in additions { combined[item.exerciseID] = item }
        self.rules = rules.merging(combined) { current, local in
            var rule = current
            rule.exclusionTags = Array(Set(current.exclusionTags + local.exclusionTags)).sorted()
            if local.kinds.isEmpty {
                // Explicit warm-up-only mobility rules never leak into main Strength/HIIT pools or inherit band/load requirements.
                rule.kinds = []
                rule.requiredEquipment = local.requiredEquipment
                rule.cue = local.cue
            } else {
                rule.requiredEquipment = Array(Set(current.requiredEquipment + local.requiredEquipment)).sorted()
            }
            if local.impact == "high" { rule.impact = "high" }
            rule.pattern = current.pattern ?? local.pattern
            rule.family = current.family ?? local.family
            rule.focus = current.focus ?? local.focus
            rule.skillLevel = current.skillLevel ?? local.skillLevel
            return rule
        }
    }

    private func allowed(_ id: String, _ prefs: TrainingPreferences, excludingLunges: Bool = false) -> Bool {
        guard let rule = rules[id] else { return false }
        if excludingLunges && rule.pattern == "lunge" { return false }
        return !prefs.excludedExerciseIDs.contains(id) && prefs.excludedTags.isDisjoint(with: rule.exclusionTags)
            && (!prefs.lowImpactOnly || rule.impact != "high")
            && prefs.equipment.union(["Bodyweight"]).isSuperset(of: rule.requiredEquipment)
    }

    private static let emptyImageURL = URL(filePath: "/")

    /// Distinct gentle mobility drills whose catalog counterparts depict different, higher-load forms.
    static let builtInMobilityExercises: [String: Exercise] = [
        "supported-90-90-hip-switch": Exercise(
            id: "supported-90-90-hip-switch",
            name: "Supported 90/90 Hip Switch",
            description: "Sit with hands behind you for support, feet planted, and knees bent, then gently rock both knees side to side.",
            imageURL: emptyImageURL,
            imageAlt: "Supported 90/90 Hip Switch",
            equipment: ["Bodyweight"],
            sourceURL: nil
        ),
        "half-kneeling-hip-flexor-stretch": Exercise(
            id: "half-kneeling-hip-flexor-stretch",
            name: "Half-Kneeling Hip Flexor Stretch",
            description: "In a shallow half-kneeling stance, tuck your pelvis under and keep ribs down as you shift gently forward.",
            imageURL: emptyImageURL,
            imageAlt: "Half-Kneeling Hip Flexor Stretch",
            equipment: ["Bodyweight"],
            sourceURL: nil
        ),
        "bent-knee-hip-flexor-lift": Exercise(
            id: "bent-knee-hip-flexor-lift",
            name: "Bent-Knee Hip Flexor Lift",
            description: "Stand tall or hold a chair and lift one bent knee slowly toward hip height with a neutral spine.",
            imageURL: emptyImageURL,
            imageAlt: "Bent-Knee Hip Flexor Lift",
            equipment: ["Bodyweight"],
            sourceURL: nil
        ),
        "bodyweight-clamshell": Exercise(
            id: "bodyweight-clamshell",
            name: "Clamshell",
            description: "Lie on your side with knees bent and hips stacked, then open the top knee with control without rolling back.",
            imageURL: emptyImageURL,
            imageAlt: "Clamshell",
            equipment: ["Bodyweight"],
            sourceURL: nil
        ),
    ]

    private func availableExercises(from exercises: [String: Exercise], prefs: TrainingPreferences, excludingLunges: Bool = false) -> [String: Exercise] {
        var combined = Self.builtInMobilityExercises
        for (id, exercise) in exercises { combined[id] = exercise }
        var available: [String: Exercise] = [:]
        for (id, var exercise) in combined where allowed(id, prefs, excludingLunges: excludingLunges) {
            guard let rule = rules[id] else { continue }
            exercise.equipment = rule.requiredEquipment
            available[id] = exercise
        }
        return available
    }

    func attach(_ session: inout WorkoutSession, enabled: Bool, style: WarmupStyle? = nil, exercises: [String: Exercise]) {
        guard session.kind != .zone2 else { return }
        let selected = style ?? session.warmup?.style ?? session.preferences.warmupStyle
        session.warmup = enabled ? warmup(style: selected, preferences: session.preferences, session: session, exercises: exercises) : nil
        session.warmupSeconds = session.warmup?.totalSeconds ?? 0
    }

    func warmup(style: WarmupStyle, preferences: TrainingPreferences,
                session: WorkoutSession?, exercises: [String: Exercise]) -> WarmupBlock? {
        var base = session?.effectivePreferences(from: preferences) ?? preferences
        // A quiet session shouldn't start with a fan or a trip to a cardio machine.
        if session?.constraints?.quietWarmup == true {
            base.equipment.formIntersection(["Bodyweight", "Mat"])
        }
        let effective = demos?.preparationPreferences(for: base) ?? base
        let available = availableExercises(from: exercises, prefs: effective,
                                           excludingLunges: session?.constraints?.excludingLunges ?? false)
        let includesSquat = session?.items.contains { $0.exercise.id.contains("squat") } ?? false
        return WarmupGenerator.make(style: style, includesSquat: includesSquat, available: available, rules: rules)
    }

    private func extend(_ items: inout [WorkoutItem], count: Int, kind: WorkoutKind, dayKey: String,
                        coachingNote: String? = nil, effort: StrengthEffort? = nil,
                        prefs: TrainingPreferences, exercises: [String: Exercise], excludingLunges: Bool = false) {
        guard items.count < count else { return }
        let existingIDs = Set(items.map(\.exercise.id))
        let demoAllowedIDs = demos?.availableIDs(
            for: prefs.equipment, excluding: prefs.excludedTags, lowImpactOnly: prefs.lowImpactOnly
        )

        func rulePattern(_ id: String) -> String? {
            bank?.moves[id]?.pattern ?? rules[id]?.pattern
        }
        func ruleFamily(_ id: String) -> String? {
            bank?.moves[id]?.family ?? rules[id]?.family
        }
        func ruleIsWeighted(_ id: String) -> Bool {
            if let move = bank?.moves[id] { return move.isWeighted }
            let eq = rules[id]?.requiredEquipment ?? []
            return !Set(eq).isDisjoint(with: ["Dumbbell", "Kettlebell", "Barbell", "Medicine Ball", "Slam Ball", "Sandbag"])
        }
        func ruleKinds(_ id: String) -> [WorkoutKind] {
            bank?.moves[id]?.kinds ?? rules[id]?.kinds ?? []
        }
        func isEligible(_ id: String) -> Bool {
            guard !existingIDs.contains(id), exercises[id] != nil else { return false }
            if let demoAllowedIDs, !demoAllowedIDs.contains(id) { return false }
            guard ruleKinds(id).contains(kind) else { return false }
            if let move = bank?.moves[id] {
                if excludingLunges && move.pattern == "lunge" { return false }
                guard !prefs.excludedExerciseIDs.contains(id),
                      prefs.excludedTags.isDisjoint(with: move.exclusionTags),
                      !prefs.lowImpactOnly || move.impact != "high",
                      prefs.equipment.union(["Bodyweight"]).isSuperset(of: move.requiredEquipment) else { return false }
                if let rule = rules[id] {
                    guard prefs.excludedTags.isDisjoint(with: rule.exclusionTags),
                          !prefs.lowImpactOnly || rule.impact != "high" else { return false }
                }
                return true
            }
            return allowed(id, prefs, excludingLunges: excludingLunges)
        }

        var candidates: [String]
        if let bank, demos != nil {
            candidates = bank.moves.keys.filter(isEligible).sorted()
            var rng = WeekGenerator(seed: "\(dayKey)|\(kind.rawValue)|\(items.first?.exercise.id ?? "")")
            candidates.shuffle(using: &rng)
        } else {
            let legacyPrefix = kind == .strength
                ? ["bent-over-row","kettlebell-row","reverse-snow-angel","push-up","bodyweight-squat",
                   "glute-bridge","reverse-lunge","dumbbell-shoulder-press","bird-dog","standing-elbow-to-knee",
                   "biceps-curl","lateral-lunge","shoulder-tap","side-plank-dip","bicycle-crunch"]
                : ["step-touch","punch","high-knee-march","step-jack","cross-punch","squat-to-overhead-reach"]
            let extra = rules.keys.filter { !legacyPrefix.contains($0) }.sorted()
            candidates = (legacyPrefix + extra).filter(isEligible)
        }

        if effort == .easier {
            // Stable partition: unweighted bodyweight/mat moves first so easier extensions stay light.
            let light = candidates.filter { !ruleIsWeighted($0) }
            let heavy = candidates.filter { ruleIsWeighted($0) }
            candidates = light + heavy
        } else {
            let noteText = [
                CoachingDirective.isGeneralRequest(prefs.context) ? nil : prefs.context,
                coachingNote
            ].compactMap { $0 }.joined(separator: ". ")
            let preferredGear = CoachingDirective()
                .enriched(from: noteText, ownedEquipment: prefs.equipment)
                .preferredEquipment
            if !preferredGear.isEmpty {
                let matching = candidates.filter { id in
                    let eq = Set(bank?.moves[id]?.requiredEquipment ?? rules[id]?.requiredEquipment ?? [])
                    return !eq.isDisjoint(with: preferredGear)
                }
                let others = candidates.filter { id in
                    let eq = Set(bank?.moves[id]?.requiredEquipment ?? rules[id]?.requiredEquipment ?? [])
                    return eq.isDisjoint(with: preferredGear)
                }
                candidates = matching + others
            }
        }

        let loaded = UnifiedRuleBank.loadedStrengthIDs
        func isLoaded(_ id: String) -> Bool {
            loaded.contains(id) || ruleIsWeighted(id)
        }

        // Three passes: (1) unique pattern + unique family, (2) unique family, (3) any remaining eligible move.
        let passes: [(uniquePattern: Bool, uniqueFamily: Bool, avoidBackToBackLoad: Bool)] = [
            (true, true, true),
            (false, true, true),
            (false, false, false)
        ]
        for pass in passes where items.count < count {
            for id in candidates where items.count < count {
                guard var exercise = exercises[id],
                      !items.contains(where: { $0.exercise.id == id }) else { continue }
                let pattern = rulePattern(id)
                let family = ruleFamily(id)
                if pass.uniquePattern, let pattern,
                   items.contains(where: { rulePattern($0.exercise.id) == pattern }) { continue }
                if pass.uniqueFamily, let family,
                   items.contains(where: { ruleFamily($0.exercise.id) == family }) { continue }
                let core = items.firstIndex { rulePattern($0.exercise.id) == "core" }
                let index = kind == .strength && pattern != "core" ? core ?? items.count : items.count
                if pass.avoidBackToBackLoad && kind == .strength && isLoaded(id) {
                    if index > 0 && isLoaded(items[index - 1].exercise.id) { continue }
                    if index < items.count && isLoaded(items[index].exercise.id) { continue }
                }
                if let demos, let demoExercise = try? demos.exercise(exercise) {
                    exercise = demoExercise
                } else if let rule = rules[id] {
                    // Catalog metadata can describe a different variant (e.g. a banded bridge).
                    exercise.equipment = rule.requiredEquipment
                }
                let cue = rules[id]?.cue ?? ""
                items.insert(WorkoutItem(exercise: exercise, seconds: 0, instruction: cue), at: index)
            }
        }
    }

    func scale(_ session: inout WorkoutSession, minutes: Int, exercises: [String: Exercise], explicit: Bool) throws {
        let prefs = session.effectivePreferences
        let excludingLunges = session.constraints?.excludingLunges ?? false
        let target = minutes * 60
        var count = WorkoutAgent.stationCount(session.kind, minutes: minutes)
        guard !session.items.isEmpty else { throw WorkoutError.noCandidates }
        switch session.kind {
        case .zone2:
            if explicit {
                session.items = Array(session.items.prefix(1))
                session.items[0].seconds = max(60, target - session.warmupSeconds - session.cooldownSeconds)
            }
            return
        case .hiit:
            let interval = prefs.hiitWorkSeconds + prefs.hiitRestSeconds
            let stations = (target - session.cooldownSeconds) / interval
            guard stations > 0 else { throw WorkoutError.invalidPreferences }
            if !explicit || session.hasPunchChallenge || session.usesSingleDumbbell { count = session.items.count }
            count = min(count, stations)
            session.items = Array(session.items.prefix(count))
            extend(&session.items, count: count, kind: .hiit, dayKey: session.dayKey, coachingNote: session.coachingNote,
                   prefs: prefs, exercises: exercises, excludingLunges: excludingLunges)
            let rounds = stations / session.items.count
            for i in session.items.indices {
                session.items[i].workSeconds = prefs.hiitWorkSeconds
                session.items[i].restSeconds = prefs.hiitRestSeconds
                session.items[i].seconds = (rounds + (i < stations % session.items.count ? 1 : 0)) * interval
            }
        case .strength:
            session.items = Array(session.items.prefix(count))
            extend(&session.items, count: count, kind: .strength, dayKey: session.dayKey, coachingNote: session.coachingNote,
                   effort: session.strengthEffort, prefs: prefs, exercises: exercises, excludingLunges: excludingLunges)
            guard !explicit || session.items.count == count else { throw WorkoutError.noCandidates }
            count = session.items.count
            // Allocate whole sets first, then distribute the remaining rest time across the lifts.
            let low = minutes < 25 ? 2 : 3
            let high = minutes < 25 ? 3 : 4
            let transitions = (count - 1) * WorkoutAgent.strengthSwitchSeconds
            // Five-minute increments add sets, including across a change in move count.
            let ideal: Int
            switch minutes {
            case ..<40: ideal = 2 + minutes * 2 / 5
            case 40..<50: ideal = 17 + (minutes - 40) * 2 / 5
            default: ideal = minutes * 2 / 5
            }
            var sets = min(high * count, max(low * count, ideal))
            // Keep at least a minute between sets when adding volume. Avoid padding a light day.
            let work = WorkoutAgent.strengthWorkSeconds
            if session.strengthEffort == .harder, sets < high * count,
               (sets + 1) * work + (sets + 1 - count) * 60 + transitions <= target {
                sets += 1
            } else if session.strengthEffort == .easier, sets > low * count,
                      (sets - 1) * work + (sets - 1 - count) * 135 + transitions >= target {
                sets -= 1
            }
            session.cooldownSeconds = 0
            // A very restricted pool should yield a shorter estimate, not minutes of invented rest.
            let rest = min((sets - count) * 135, target - sets * WorkoutAgent.strengthWorkSeconds - transitions)
            let breaks = sets - count
            var used = 0
            for i in session.items.indices {
                let n = sets / count + (i < sets % count ? 1 : 0)
                let recovery = rest * (used + n - 1) / breaks - rest * used / breaks
                used += n - 1
                session.items[i].prescribedSets = n
                session.items[i].seconds = n * WorkoutAgent.strengthWorkSeconds + recovery + (i == 0 ? 0 : WorkoutAgent.strengthSwitchSeconds)
            }
        }
    }
}

extension WorkoutAgent {
    static func stationCount(_ kind: WorkoutKind, minutes: Int) -> Int {
        switch kind {
        case .strength: minutes < 15 ? 2 : minutes < 25 ? 3 : minutes < 40 ? 4 : minutes < 55 ? 5 : 6
        case .hiit: min(8, 2 + minutes / 5)
        case .zone2: 1
        }
    }

    public func customize(_ draft: WorkoutSession, minutes: Int? = nil, includeWarmup: Bool? = nil, warmupStyle: WarmupStyle? = nil,
                          demos: WorkoutDemos = .bundled) async throws -> WorkoutSession {
        let pool = try DayPlan(rules: rules, demos: demos)
        let exercises = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: pool.ids).map { ($0.id, $0) })
        var next = draft
        if let minutes {
            let range = draft.kind == .hiit ? 10...40 : 15...60
            guard range.contains(minutes), minutes.isMultiple(of: 5) else { throw WorkoutError.invalidPreferences }
            try pool.scale(&next, minutes: minutes, exercises: exercises, explicit: true)
            next.targetMinutes = minutes
            next.renewIDAfterResize()
        }
        let targetWarmup: WarmupStyle??
        if includeWarmup == false {
            targetWarmup = .some(nil)
        } else if let warmupStyle {
            targetWarmup = .some(warmupStyle)
        } else if includeWarmup == true {
            targetWarmup = .some(next.warmup?.style ?? next.effectivePreferences.warmupStyle)
        } else if minutes != nil, let existing = next.warmup?.style {
            targetWarmup = .some(existing)
        } else {
            targetWarmup = nil
        }
        if draft.kind != .zone2, let resolved = targetWarmup {
            pool.attach(&next, enabled: resolved != nil, style: resolved, exercises: exercises)
            if resolved != nil && next.warmup == nil { throw WorkoutError.noCandidates }
        }
        try await history.commitCustomization(next, replacing: draft)
        return next
    }

    public func standaloneWarmup(style: WarmupStyle, preferences: TrainingPreferences,
                                 session: WorkoutSession? = nil,
                                 demos: WorkoutDemos = .bundled) async throws -> WarmupBlock {
        let pool = try DayPlan(rules: rules, demos: demos)
        let exercises = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: pool.ids).map { ($0.id, $0) })
        guard let block = pool.warmup(style: style, preferences: preferences, session: session, exercises: exercises) else {
            throw WorkoutError.noCandidates
        }
        return block
    }
}
