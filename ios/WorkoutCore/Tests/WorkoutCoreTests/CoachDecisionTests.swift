import Foundation
import Testing
@testable import WorkoutCore

private func decisionLabels() throws -> [String] {
    let url = WeeklyAssets.decisionDirectory.appending(path: "labels.json")
    return try JSONDecoder().decode([String].self, from: Data(contentsOf: url))
}

private func readDecision(_ values: [String: Float]) throws -> CoachDecision {
    let labels = try decisionLabels()
    try #require(Set(values.keys).isSubset(of: labels))
    let defaults: Set<String> = ["variety_vs_repeat.balanced", "movement_complexity.standard"]
    let scores = labels.map { values[$0] ?? (defaults.contains($0) ? 0 : -1) }
    return try CoachDecision(logits: scores, labels: labels)
}

private actor Reader: WeeklyDecisionModel, CoachDecisionReading {
    let output: CoachDecision
    private(set) var notes: [String] = []

    init(_ scores: [String: Float] = [:]) throws {
        output = try readDecision(scores)
    }

    nonisolated var weeklyComposer: WeeklyComposer { .coach(self) }
    var usesStateAnnotatedScoring: Bool { true }

    func coachDecision(for note: String) -> CoachDecision {
        notes.append(note)
        return output
    }

    func searchAction(_ prompt: String) throws -> String { throw WorkoutError.modelUnavailable }
    func preferenceScore(_ prompt: String) throws -> Float { throw WorkoutError.modelUnavailable }
}

private func testWeek(_ prefs: TrainingPreferences) throws -> [Date] {
    let calendar = WeeklyPlanner.calendar()
    let start = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))
    return WeeklyPlanner.days(containing: start).filter { prefs.weekdays[calendar.component(.weekday, from: $0)] != nil }
}

@Test func coachDecisionReadsSevenMovementFlagsAndCompetingGearScores() throws {
    let labels = try decisionLabels()
    let safety = labels.filter { $0.hasPrefix("safety_avoid.") }
    #expect(safety.count == 7)
    let flags = Dictionary(uniqueKeysWithValues: safety.map { ($0, Float(-0.20)) })
    let decision = try readDecision(flags.merging([
        "gear_prefer.kettlebell": 0.3, "gear_exclude.kettlebell": 0.4,
        "gear_prefer.dumbbell": 0.3, "gear_exclude.dumbbell": 0.3,
        "gear_prefer.bench": 0.4, "gear_exclude.bench": -0.1,
        "effort.easier": 0.1, "effort.harder": 0.2, "emphasis.hamstrings": -0.1
    ]) { _, new in new })
    #expect(decision.avoid == Set(CoachingDirective.Avoid.allCases))
    #expect(decision.lowImpact)
    #expect(decision.effort == .harder)
    #expect(decision.equipment == .flexible(preferred: [.bench], excluded: [.kettlebell]))
    #expect(decision.ranking.emphasis.isEmpty)
    let clear = try readDecision(flags.mapValues { _ in -0.21 })
    #expect(clear.avoid.isEmpty && !clear.lowImpact)
}

@Test func coachDecisionRejectsInvalidLabelsScoresAndEquipment() throws {
    let labels = try decisionLabels()
    var scores = [Float](repeating: 0, count: labels.count)
    #expect(throws: WorkoutError.self) { try CoachDecision(logits: scores, labels: labels.dropLast() + ["scope.unknown"]) }
    #expect(throws: WorkoutError.self) { try CoachDecision(logits: scores, labels: labels.dropLast() + ["scope.mixed"]) }
    scores[0] = .nan
    #expect(throws: WorkoutError.self) { try CoachDecision(logits: scores, labels: labels) }
    #expect(throws: WorkoutError.self) { try readDecision(["gear_mode.exclusive_only": 1]) }
    #expect(throws: WorkoutError.self) { try readDecision(["gear_mode.bodyweight_only": 1, "gear_prefer.bench": 1]) }
    let strict = try readDecision(["gear_mode.exclusive_only": 1, "gear_prefer.bench": 1])
    #expect(throws: CoachDecision.UnavailableEquipment.self) { try strict.resolve(using: standardHybridPrefs()) }
}

@Test func coachDecisionPersistsLimitsAcrossReloadResizeAndReplacement() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = standardHybridPrefs()
    prefs.context = "I like dumbbells"
    prefs.equipment.formUnion(["Air Bike", "Bench"])
    try await f.history.savePreferences(prefs)
    let dates = try testWeek(prefs)
    let model = try Reader(["gear_exclude.dumbbell": 1, "safety_avoid.lower-back": -0.20, "zone2_style.row": 1])
    let note = "Keep the load off my back and row for cardio"
    let result = try await f.agent.generateWeek(dates: dates, fixed: [], preferences: prefs, model: model,
                                               now: dates[0], index: BundledDemoIndex(), weekNote: note)
    #expect(result.decision.usedDynamicComposer)
    #expect(await model.notes == [prefs.context + ". " + note])
    #expect(try await f.history.replaceDrafts(result.sessions, expected: [:], preferences: prefs))
    let saved = try await f.history.drafts()
    #expect(saved.count == dates.count)
    let cardio = try #require(saved.first { $0.kind == .zone2 })
    #expect(cardio.items.map(\.exercise.id) == ["rowing"])
    #expect(!cardio.effectivePreferences.equipment.contains("Air Bike"))
    let hiit = try #require(saved.first { $0.kind == .hiit })
    #expect(hiit.effectivePreferences.equipment.contains("Air Bike"))
    let lift = try #require(saved.first { $0.kind == .strength })
    let longer = try await f.agent.customize(lift, minutes: 45, warmupStyle: .standard, demos: .bundled)
    let replacement = try await f.agent.generateWeek(
        dates: [lift.scheduledAt], fixed: saved.filter { $0.id != lift.id }, preferences: prefs, model: model,
        now: dates[0], index: BundledDemoIndex(), seedSalt: "change")
    #expect(await model.notes == Array(repeating: prefs.context + ". " + note, count: 2))
    #expect(replacement.sessions.count == 1)
    for session in saved + [longer] + replacement.sessions {
        #expect(session.plannerVersion == 7)
        #expect(session.preferences == prefs)
        #expect(!session.effectivePreferences.equipment.contains("Dumbbell"))
        #expect(session.effectivePreferences.excludedTags.contains("lower-back-loading"))
        let exercises = session.items.map(\.exercise) + (session.warmup?.steps.map(\.exercise) ?? [])
        #expect(exercises.allSatisfy { !$0.equipment.contains("Dumbbell") })
        #expect(exercises.allSatisfy { f.rules[$0.id]?.exclusionTags.contains("lower-back-loading") != true })
    }
    let rollback = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: HybridTestModel(),
        now: dates[0], index: BundledDemoIndex())
    let rolledBack = try #require(rollback.sessions.first { $0.kind == .hiit })
    #expect(rolledBack.effectivePreferences.equipment.contains("Air Bike"))
    #expect(!rolledBack.effectivePreferences.equipment.contains("Dumbbell"))
    let legacyVersion = WeeklyComposer.search.plannerVersion
    #expect(try await f.history.needsWeeklyUpdate(longer, preferences: prefs, catalogSHA256: longer.weeklyCatalogSHA256 ?? "", plannerVersion: legacyVersion))
    try await f.history.openDraft(longer.id)
    #expect(try await !f.history.needsWeeklyUpdate(longer, preferences: prefs, catalogSHA256: longer.weeklyCatalogSHA256 ?? "", plannerVersion: legacyVersion))
}

private func fullKit() -> TrainingPreferences {
    var prefs = standardHybridPrefs()
    prefs.equipment.formUnion(CoachDecision.Gear.allCases.map(\.catalogName))
    return prefs
}

private func plan(_ agent: WorkoutAgent, _ prefs: TrainingPreferences, note: String,
                  scores: [String: Float], seed: String? = nil) async throws -> [WorkoutSession] {
    let days = try testWeek(prefs)
    let generated = try await agent.generateWeek(
        dates: days, fixed: [], preferences: prefs, model: Reader(scores), now: days[0],
        index: BundledDemoIndex(), weekNote: note, seedSalt: seed)
    try #require(generated.sessions.count == days.count)
    return generated.sessions
}

@Test func coachDecisionHonorsDatedLiftsOverWholeWeekFormat() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let sessions = try await plan(f.agent, fullKit(), note: "Monday upper body, Friday lower body",
                                  scores: ["strength_format.upper": 1])
    let lifts = sessions.filter { $0.kind == .strength }
    try #require(lifts.count == 2)
    for (lift, region) in zip(lifts, ["upper-body", "lower-body"]) {
        let matches = lift.items.count { f.bank.moves[$0.exercise.id]?.focus.contains(region) == true }
        #expect(matches * 2 >= lift.items.count)
    }
}

@Test func coachDecisionKeepsSoreRegionsOutOfPositiveFocus() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = fullKit()
    let baseline = try await plan(f.agent, prefs, note: "", scores: [:], seed: "trial-0")
    let recovery = try await plan(f.agent, prefs,
        note: "My upper body is still sore. Can you back off there and give me extra glutes work?",
        scores: ["fatigue_reduce.upper_body_sore": 1, "emphasis.glutes": 1], seed: "trial-0")
    func count(_ sessions: [WorkoutSession], _ region: String) -> Int {
        sessions.flatMap(\.items).count { f.bank.moves[$0.exercise.id]?.focus.contains(region) == true }
    }
    #expect(count(recovery, "upper-body") < count(baseline, "upper-body"))
    #expect(count(recovery, "lower-body") > count(baseline, "lower-body"))
    #expect(recovery.allSatisfy { $0.effectivePreferences.excludedTags == prefs.excludedTags })
}

@Test func coachDecisionDoesNotChangeLiftingForCardioEffort() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = standardHybridPrefs()
    func lifts(_ sessions: [WorkoutSession]) -> [[WorkoutItem]] {
        sessions.filter { $0.kind == .strength }.map(\.items)
    }
    let neutral = try await plan(f.agent, prefs, note: "", scores: [:])
    for (note, scope) in [("Make my HIIT workouts harder", "mixed"), ("Push it on Zone 2", "steady"),
                          ("Only push my cardio pace. Keep lifting as is.", "steady"),
                          ("More effort for my high intensity session only, with the same lifting and steady days.", "mixed"),
                          ("Harder HIIT, leave my strength days unchanged.", "mixed"),
                          ("My interval workout has issues with the pace. Increase it.", "mixed")] {
        let harder = try await plan(f.agent, prefs, note: note, scores: ["scope." + scope: 1, "effort.harder": 1])
        #expect(lifts(harder) == lifts(neutral))
    }
    let extra = try await plan(f.agent, prefs, note: "I want more sets", scores: [:])
    let delegated = try await plan(f.agent, prefs, note: "You decide whether to crank up the effort.", scores: [:])
    #expect(lifts(delegated) == lifts(neutral))
    let extraSets = lifts(extra).flatMap { $0 }.compactMap(\.prescribedSets).reduce(0, +)
    let normalSets = lifts(neutral).flatMap { $0 }.compactMap(\.prescribedSets).reduce(0, +)
    #expect(extraSets > normalSets)
}

@Test func coachDecisionDoesNotAddAnUnrequestedToolWhenDumbbellsFit() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = fullKit()
    prefs.equipment.formUnion(["Chair", "Wall"])
    let sessions = try await plan(f.agent, prefs,
        note: "Upper body dumbbell strength and quiet no-jump HIIT, easy on shoulders",
        scores: ["hiit_format.easy": 1,
                 "fatigue_reduce.upper_body_sore": 1, "gear_prefer.dumbbell": 1])
    let lifts = sessions.filter { $0.kind == .strength }
    let gear = Set(lifts.flatMap(\.items).flatMap(\.exercise.equipment))
    #expect(gear.contains("Dumbbell"))
    #expect(gear.isSubset(of: ["Bodyweight", "Mat", "Dumbbell"]))
    #expect(lifts.allSatisfy { $0.effectivePreferences.equipment.contains("Bench") })
    #expect(!sessions.flatMap(\.items).flatMap(\.exercise.equipment).contains("Air Bike"))
    let prep = sessions.compactMap(\.warmup).flatMap(\.steps)
    #expect(!prep.isEmpty)
    #expect(prep.allSatisfy { Set($0.exercise.equipment).isSubset(of: ["Bodyweight", "Mat"]) })
}

@Test func coachDecisionKeepsTheUndeliveredToolBarred() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = fullKit()
    prefs.context = "Neither the bench nor the barbell has arrived."
    let sessions = try await plan(f.agent, prefs, note: "My bench has been delivered. Can we try it while we wait on the barbell?",
                                  scores: ["gear_prefer.barbell": 1], seed: "trial-0")
    #expect(sessions.allSatisfy { !$0.effectivePreferences.equipment.contains("Barbell") })
    #expect(sessions.allSatisfy { $0.effectivePreferences.equipment.contains("Bench") })
    #expect(!sessions.flatMap(\.items).flatMap(\.exercise.equipment).contains("Barbell"))
}

@Test func coachDecisionKeepsOtherDaysOnTheirUsualRecoveryAfterHardWeek() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = fullKit()
    let calendar = WeeklyPlanner.calendar()
    let days = try testWeek(prefs)
    let priorDates = try days.map { date in try #require(calendar.date(byAdding: .day, value: -7, to: date)) }
    let prior = try await f.agent.generateWeek(dates: priorDates, fixed: [], preferences: prefs, model: Reader(),
                                             now: priorDates[0], index: BundledDemoIndex())
    try await f.history.savePreferences(prefs)
    try #require(try await f.history.replaceDrafts(prior.sessions, expected: [:], preferences: prefs))
    for session in prior.sessions {
        let actuals = session.items.map {
            ExerciseActual(exerciseID: $0.exercise.id, occurrenceID: $0.id, completed: true,
                           sets: Array(repeating: StrengthSet(reps: 10), count: $0.prescribedSets ?? 0))
        }
        try await f.history.saveWorkoutLog(WorkoutLog(session: session, finishedAt: session.scheduledAt.addingTimeInterval(1800),
            actualMinutes: session.totalSeconds / 60, effort: 9, actuals: actuals, rawNote: "", summary: ""))
    }
    let neutral = try await plan(f.agent, prefs, note: "", scores: [:])
    let change = try await plan(f.agent, prefs, note: "Give me more sets on strength days",
                                scores: ["scope.strength": 1, "effort.harder": 1])
    let baselineCardio = neutral.filter { $0.kind != .strength }.map(\.items)
    let newCardio = change.filter { $0.kind != .strength }.map(\.items)
    #expect(newCardio == baselineCardio)
    #expect(neutral.filter { $0.kind == .strength }.allSatisfy { $0.strengthEffort == .easier })
    #expect(change.filter { $0.kind == .strength }.allSatisfy { $0.strengthEffort == .harder })

    try #require(try await f.history.replaceDrafts(neutral, expected: [:], preferences: prefs))
    let repeatWeek = try await f.agent.generateWeek(
        dates: days, fixed: [], preferences: prefs, model: Reader(["variety_vs_repeat.repeat_familiar": 1]),
        now: days[0], index: BundledDemoIndex(), avoidRoutineIDs: Set(neutral.compactMap(\.sourceRoutineID)),
        weekNote: "Repeat the familiar movements from last week", seedSalt: "rebuild",
        priorAvoidMoveIDs: Dictionary(uniqueKeysWithValues: neutral.map { ($0.dayKey, Set($0.items.map(\.exercise.id))) }))
    func lifts(_ week: [WorkoutSession]) -> [[String]] {
        week.filter { $0.kind == .strength }.map { $0.items.map(\.exercise.id) }
    }
    #expect(lifts(repeatWeek.sessions) == lifts(prior.sessions))
}

@Test func coachDecisionAlternatesOpposingSetsAndReturnsToTheUnfinishedLift() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = standardHybridPrefs()
    try await f.history.savePreferences(prefs)
    let sessions = try await plan(f.agent, prefs, note: "Superset my presses with rows",
                                  scores: ["session_flow.antagonist_superset": 1], seed: "trial-0")
    #expect(try await f.history.replaceDrafts(sessions, expected: [:], preferences: prefs))
    let saved = try await f.history.drafts()
    let lift = try #require(saved.first { $0.openingPair != nil })
    try #require(lift.items.count >= 3)
    #expect(lift.ladderReps(at: 0) == nil)
    var uneven = lift
    uneven.items[0].prescribedSets = 3
    uneven.items[1].prescribedSets = 2
    var logged: [String: [StrengthSet]] = [:]
    for (index, partner) in [(0, 1), (1, 0), (0, 1), (1, 0), (0, nil)] {
        logged[uneven.items[index].id, default: []].append(StrengthSet())
        let order = uneven.strengthOrder(at: index, logged: logged, skippedIndex: nil)
        #expect(order.partner == partner)
        #expect(order.following == (partner ?? 2))
    }
    for skipped in [0, 1] {
        let remaining = 1 - skipped
        let order = uneven.strengthOrder(at: remaining, logged: [:], skippedIndex: skipped)
        #expect(order.partner == nil)
        #expect(order.following == 2)
    }
    var swapped = lift
    swapped.items.swapAt(1, 2)
    #expect(swapped.strengthOrder(at: 0, logged: [:], skippedIndex: nil).partner == nil)
    var stale = lift
    stale.id = UUID()
    #expect(stale.strengthOrder(at: 0, logged: [:], skippedIndex: nil).partner == nil)
    let longer = try await f.agent.customize(lift, minutes: 45)
    #expect(longer.strengthOrder(at: 0, logged: [:], skippedIndex: nil).partner == 1)
}

@Test func coachDecisionKeepsMovementRestrictionsWhenEditingADraft() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let note = "Keep the load off my back. No split stances. One dumbbell for strength."
    let scores: [String: Float] = [
        "scope.strength": 1, "safety_avoid.lunge": 1,
        "gear_prefer.dumbbell": 1, "session_flow.single_tool_flow": 1
    ]
    let prefs = fullKit()
    try await f.history.savePreferences(prefs)
    let generated = try await plan(f.agent, prefs, note: note, scores: scores)
    try #require(try await f.history.replaceDrafts(generated, expected: [:], preferences: prefs))
    let sessions = try await f.history.drafts()
    let lift = try #require(sessions.first { $0.kind == .strength })
    let longer = try await f.agent.customize(lift, minutes: 55, warmupStyle: .standard, demos: .bundled)
    let other = try #require(sessions.first { $0.kind == .zone2 })
    #expect(other.effectivePreferences.equipment.contains("Bike"))
    #expect(longer.items.count > lift.items.count)
    for session in [lift, longer] {
        let effective = session.effectivePreferences
        #expect(effective.excludedTags.contains("lower-back-loading"))
        #expect(effective.equipment.isSubset(of: ["Bodyweight", "Mat", "Dumbbell"]))
        #expect(effective.excludedExerciseIDs.contains("curtsy-lunge-to-squat"))
        #expect(effective.excludedExerciseIDs.contains("reverse-lunge-to-front-kick"))
        let tracks = WorkoutDemos.bundled.tracks
        let paired = Set(tracks.keys.filter { tracks[$0]?.paired == true })
        #expect(!paired.isEmpty)
        #expect(paired.intersection(f.bank.moves.keys).isSubset(of: effective.excludedExerciseIDs))
        #expect(session.items.allSatisfy { tracks[$0.exercise.id]?.paired == false })
    }
}

@Test func coachDecisionRespectsLowerBackLimitsWithoutBlockingBackTraining() {
    for note in ["Avoid loading my lower back", "No lower-back loading", "My lower back is sore", "Keep pressure off my back"] {
        #expect(SafetyRestrictionGuard.avoidTags(in: note, includeLowerBack: true).contains(.lowerBack))
    }
    for note in ["More upper back work", "Legs sore. Train my back", "Can I go back to lifting?", "My lower back is fine"] {
        #expect(!SafetyRestrictionGuard.avoidTags(in: note, includeLowerBack: true).contains(.lowerBack))
    }
}

@Test func coachDecisionDeclinesImpossibleEquipmentInsteadOfSavingAnUnrelatedPlan() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = fullKit()
    prefs.equipment.remove("Dumbbell")
    await #expect(throws: CoachDecision.UnavailableEquipment.self) {
        try await plan(f.agent, prefs, note: "Dumbbells only", scores: [:])
    }
    await #expect(throws: CoachDecision.UnavailableEquipment.self) {
        try await plan(f.agent, prefs, note: "My bench is broken", scores: ["gear_mode.exclusive_only": 1, "gear_prefer.bench": 1])
    }
    await #expect(throws: CoachDecision.UnavailableEquipment.self) {
        try await plan(f.agent, prefs, note: "Use only the air bike for Zone 2", scores: ["scope.steady": 1, "gear_prefer.air_bike": 1])
    }
    let flexible = try await plan(f.agent, prefs, note: "Dumbbells only if available", scores: ["gear_prefer.dumbbell": 1])
    #expect(!flexible.flatMap(\.items).flatMap(\.exercise.equipment).contains("Dumbbell"))
    let strict = try await plan(f.agent, prefs, note: "Kettlebell only", scores: [:])
    #expect(strict.allSatisfy { $0.effectivePreferences.equipment == ["Bodyweight", "Kettlebell"] })
    #expect(strict.flatMap(\.items).contains { $0.exercise.equipment.contains("Kettlebell") })
}

@Test(arguments: [
    "Nothing apart from my kettlebell today.",
    "No other equipment besides the kettlebell.",
    "An empty room except for the kettlebell.",
    "Take out everything except the kettlebell."
])
func coachDecisionKeepsTheExceptionToAnEquipmentLimit(_ note: String) async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let sessions = try await plan(f.agent, fullKit(), note: note,
                                  scores: ["gear_mode.exclusive_only": 1, "gear_prefer.kettlebell": 1])
    #expect(sessions.allSatisfy { $0.effectivePreferences.equipment == ["Bodyweight", "Kettlebell"] })
    #expect(sessions.flatMap(\.items).contains { $0.exercise.equipment.contains("Kettlebell") })
}

@Test func coachDecisionDistinguishesOnlyFromAnEquipmentRequest() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = fullKit()
    let limited = try await plan(f.agent, prefs, note: "Someone else has the only kettlebell and I can't use it.",
                                 scores: ["gear_exclude.kettlebell": 1])
    #expect(limited.allSatisfy { !$0.effectivePreferences.equipment.contains("Kettlebell") })
    let standing = try await plan(f.agent, prefs, note: "Standing or seated on chairs only, no floor.",
                                  scores: ["safety_avoid.floor-work": 1])
    #expect(standing.allSatisfy { $0.effectivePreferences.excludedTags.contains("floor-work") })
    #expect(standing.allSatisfy { $0.effectivePreferences.equipment.contains("Dumbbell") })
}

@Test func coachDecisionKeepsOtherToolsWhenOneIsRemoved() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = fullKit()
    let sessions = try await plan(f.agent, prefs, note: "Take out the resistance bands but leave the rest.",
                                  scores: ["gear_mode.exclusive_only": 1, "gear_prefer.resistance_band": 1])
    #expect(sessions.allSatisfy { !$0.effectivePreferences.equipment.contains("Resistance Band") })
    #expect(sessions.allSatisfy { $0.effectivePreferences.equipment.contains("Dumbbell") })
    await #expect(throws: CoachDecision.UnavailableEquipment.self) {
        try await plan(f.agent, prefs, note: "My kettlebell is broken. Nothing apart from my kettlebell.",
                       scores: ["gear_mode.exclusive_only": 1, "gear_prefer.kettlebell": 1])
    }
    let without = try await plan(f.agent, prefs, note: "I have everything except the kettlebell.", scores: [:])
    #expect(without.allSatisfy { !$0.effectivePreferences.equipment.contains("Kettlebell") })
}

@Test func planningNoteRejectsMissingOrOversizeTranslations() async throws {
    let source = Locale.Language(identifier: "es")
    let text = "Sin saltos"
    await #expect(throws: PlanningNote.Failure.tooLong) {
        try await PlanningNote.prepare(text, source: source) { _ in String(repeating: "a", count: 241) }
    }
    await #expect(throws: PlanningNote.Failure.unavailable) {
        try await PlanningNote.prepare(text, source: source) { _ in "  " }
    }
    await #expect(throws: PlanningNote.Failure.needsDownload) {
        try await PlanningNote.prepare(text, source: source) { _ in throw PlanningNote.Failure.needsDownload }
    }
    await #expect(throws: PlanningNote.Failure.unsupported) {
        try await PlanningNote.prepare(text, source: .init(identifier: "zz"))
    }
    let english = String(repeating: "a", count: 240)
    let boundary = try await PlanningNote.prepare(english, source: .init(identifier: "en-US")) { _ in
        throw PlanningNote.Failure.unavailable
    }
    #expect(boundary.english == english)
    let legacy = try JSONDecoder().decode(TrainingPreferences.self, from: Data(#"{"context":"No jumps"}"#.utf8))
    #expect(legacy.displayContext == "No jumps")
}

@Test func planningNoteKeepsBothOriginalsAndResetsOnlyWeeklyGuidance() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let source = Locale.Language(identifier: "es")
    let standing = try await PlanningNote.prepare("Sin saltos", source: source) { _ in "No jumps" }
    let weekly = try await PlanningNote.prepare("Sin mancuernas", source: source) { _ in "No dumbbells" }
    var prefs = standardHybridPrefs()
    standing.apply(to: &prefs)
    try await f.history.savePreferences(prefs)
    let dates = try testWeek(prefs)
    let model = try Reader()
    func generate(_ note: PlanningNote?) async throws -> [WorkoutSession] {
        try await f.agent.generateWeek(dates: dates, fixed: [], preferences: prefs, model: model,
                                       now: dates[0], index: BundledDemoIndex(), weekNote: note?.english,
                                       originalWeekNote: note?.original).sessions
    }
    let sessions = try await generate(weekly)
    #expect(try await f.history.replaceDrafts(sessions, expected: [:], preferences: prefs))
    let saved = try await f.history.drafts()
    #expect(saved.count == dates.count)
    let carried = try await generate(nil)
    #expect(await model.notes == Array(repeating: "No jumps. No dumbbells", count: 2))
    for session in saved + carried {
        #expect(session.preferences.displayContext == standing.original)
        #expect(session.coachingNote == weekly.english)
        #expect(session.originalCoachingNote == weekly.original)
        #expect(!session.effectivePreferences.equipment.contains("Dumbbell"))
    }
    let reset = try await PlanningNote.prepare(" ", source: source) { _ in throw PlanningNote.Failure.unavailable }
    let cleared = try await generate(reset)
    #expect(cleared.allSatisfy { $0.coachingNote == nil && $0.originalCoachingNote == nil })
    #expect(await model.notes.last == "No jumps")
}
