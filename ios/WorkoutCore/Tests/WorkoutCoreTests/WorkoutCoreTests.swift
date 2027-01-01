import Foundation
import Testing
@testable import WorkoutCore
import WorkoutPlannerReference

private struct FakeModel: TextModel {
    let text: String
    func respond(to prompt: String) async throws -> String { text }
}
private struct CancelledModel: TextModel {
    func respond(to prompt: String) async throws -> String { throw CancellationError() }
}
private struct Fixture {
    let root: URL
    let catalog: CatalogRepository
    let history: HistoryRepository
    let tools: WorkoutTools
    let agent: DailyReferencePlanner
    let manifest: CatalogManifest
    let rulesByID: [String: GenerationRule]
    let date = ISO8601DateFormatter().date(from: "2026-11-14T12:00:00Z")!
    init() throws {
        let resources = ProcessInfo.processInfo.environment["WORKOUTBUDDY_TEST_RESOURCES"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appending(path: "WorkoutBuddy/Resources")
        root = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        catalog = try CatalogRepository(url: resources.appending(path: "exercise_catalog.sqlite"))
        history = try HistoryRepository(url: root.appending(path: "history.sqlite"))
        let rules = try JSONDecoder().decode(GenerationRules.self, from: Data(contentsOf: resources.appending(path: "generation_rules.json")))
        rulesByID = rules.byExerciseID
        manifest = try JSONDecoder().decode(CatalogManifest.self, from: Data(contentsOf: resources.appending(path: "catalog_manifest.json")))
        tools = WorkoutTools(catalog: catalog, history: history, rules: rules)
        agent = DailyReferencePlanner(tools: tools, manifest: manifest)
    }
    func preferences(kind: WorkoutKind = .strength) -> TrainingPreferences {
        var prefs = TrainingPreferences()
        prefs.weekdays = [WeeklyPlanner.calendar().component(.weekday, from: date): kind]
        prefs.weeklyMinutes = 30
        return prefs
    }
}

@Test func bundledCatalogAndLiteralFTS() async throws {
    let f = try Fixture()
    #expect(try await f.catalog.count() == 3279)
    let hits = try await f.catalog.search("squat")
    #expect(!hits.isEmpty)
    #expect(hits.allSatisfy { $0.name.lowercased().contains("squat") })
    #expect(try await f.catalog.search("\" OR * -").count <= 40)
    #expect(try await f.catalog.search("🦾").count == 40)
    #expect(try await f.catalog.exercise(id: "' OR 1=1 --") == nil)
}

@Test func budgetIsExactAndDSTUsesCalendarDays() throws {
    var prefs = TrainingPreferences(); prefs.weeklyMinutes = 153
    let cal = WeeklyPlanner.calendar(timeZone: TimeZone(identifier: "America/Los_Angeles")!)
    let date = ISO8601DateFormatter().date(from: "2026-11-01T12:00:00Z")!
    let days = WeeklyPlanner.days(containing: date, calendar: cal)
    #expect(Set(days.map { WeeklyPlanner.dayKey($0, calendar: cal) }).count == 7)
    let minutes = try days.filter { prefs.weekdays[cal.component(.weekday, from: $0)] != nil }.map { try WeeklyPlanner.minutes(for: $0, preferences: prefs, calendar: cal) }
    #expect(minutes.reduce(0,+) == 153)
    prefs.weekdays = [:]
    #expect(throws: WorkoutError.self) { try prefs.validate() }
}

@Test func modelCannotInventOrDuplicateExercises() throws {
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("{\"choices\":[99],\"reason\":\"bad\"}", candidateCount: 2, requiredCount: 1) }
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("{\"choices\":[0,0],\"reason\":\"bad\"}", candidateCount: 2, requiredCount: 2) }
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("save_workout_log(sql: DROP TABLE logs)", candidateCount: 2, requiredCount: 1) }
}

@Test func plannerValidatesAndLabelsFallback() async throws {
    let f = try Fixture()
    let prefs = f.preferences()
    let session = try await f.agent.generate(for: f.date, preferences: prefs, model: FakeModel(text: "not json"))
    #expect(session.totalSeconds <= 1800)
    #expect(session.items.enumerated().allSatisfy { index, item in
        item.seconds == WorkoutAgent.strengthMoveSeconds(sets: item.prescribedSets!, isFirst: index == 0)
    })
    #expect(session.items.map(\.prescribedSets) == [3, 3, 3, 3])
    #expect(session.totalSeconds == 1680)
    #expect(session.items.count == 4)
    #expect(session.generationMethod.contains("AI unavailable"))
    #expect(session.preferences == prefs)
    let valid = try await f.agent.generate(for: f.date, preferences: prefs, model: FakeModel(text: "{\"choices\":[0,1,2,3],\"reason\":\"A balanced session\"}"))
    #expect(valid.generationMethod.contains("Qwen3"))
    #expect(valid.rationale.hasPrefix("A balanced session"))
}

@Test func equipmentAndExclusionsAreHardConstraints() async throws {
    let f = try Fixture()
    var prefs = f.preferences(kind: .zone2)
    let candidates = try await f.tools.searchExercises(kind: .zone2, preferences: prefs)
    #expect(!candidates.contains { $0.0.id == "cycling" })
    prefs.equipment.insert("Bike")
    #expect(try await f.tools.searchExercises(kind: .zone2, preferences: prefs).contains { $0.0.id == "cycling" })
    prefs.excludedExerciseIDs = Set(try await f.tools.searchExercises(kind: .zone2, preferences: prefs).map { $0.0.id })
    await #expect(throws: WorkoutError.self) { try await f.agent.generate(for: f.date, preferences: prefs, model: nil) }
    prefs = f.preferences(); prefs.excludedTags = ["kneeling", "floor-work", "knee-flexion", "wrist-loading"]
    #expect(try await f.tools.searchExercises(kind: .strength, preferences: prefs).allSatisfy { Set($0.1.exclusionTags).isDisjoint(with: prefs.excludedTags) })
}

@Test func cancellationDoesNotBecomeFallback() async throws {
    let f = try Fixture()
    await #expect(throws: CancellationError.self) {
        try await f.agent.generate(for: f.date, preferences: f.preferences(), model: CancelledModel())
    }
}

@Test func saveLogIsAtomicIdempotentAndSurvivesReopen() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(), model: nil)
    try await f.history.saveDraft(session)
    let actuals = session.items.map { ExerciseActual(exerciseID: $0.id, completed: true, sets: [StrengthSet(reps: 8, weight: 10)]) }
    let note = "  Felt fine 💪\nSkipped lunges — knee felt off.  "
    let log = WorkoutLog(session: session, actualMinutes: 27, effort: 6, actuals: actuals, rawNote: note, summary: "")
    try await f.history.saveWorkoutLog(log)
    try await f.history.saveWorkoutLog(log)
    #expect(try await f.history.drafts().isEmpty)
    #expect(try await f.history.recent().count == 1)
    let reopened = try HistoryRepository(url: f.root.appending(path: "history.sqlite"))
    #expect(try await reopened.recent().first == log)
    #expect(try await reopened.recent().first?.rawNote == note)
    await #expect(throws: WorkoutError.self) { try await f.agent.generate(for: f.date, preferences: f.preferences(), model: nil) }
    let export = try await reopened.exportJSON()
    #expect(export.contains("Felt fine"))
}

@Test func invalidActualsCannotCompleteDraft() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(), model: nil)
    try await f.history.saveDraft(session)
    let invalid = WorkoutLog(session: session, actualMinutes: 20, effort: 4, actuals: [], rawNote: "", summary: "")
    await #expect(throws: WorkoutError.self) { try await f.history.saveWorkoutLog(invalid) }
    #expect(try await f.history.drafts().count == 1)
    #expect(try await f.history.recent().isEmpty)
}

@Test func timerPersistsAndCoversAllIntervals() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .hiit), model: nil)
    #expect(!session.items.isEmpty && session.items.count <= 4)
    let phases = IntervalTimeline.phases(for: session)
    #expect(phases.reduce(0) { $0 + $1.seconds } == session.totalSeconds)
    #expect(IntervalTimeline.current(phases, elapsed: Double(session.totalSeconds)) == nil)
    var state = IntervalTimerState(); state.start(at: f.date)
    state.pause(at: f.date.addingTimeInterval(90))
    #expect(state.elapsed(at: f.date.addingTimeInterval(900)) == 90)
    state.start(at: f.date.addingTimeInterval(900))
    #expect(state.elapsed(at: f.date.addingTimeInterval(910)) == 100)
    try await f.history.saveDraft(session)
    try await f.history.saveTimer(state, for: session.id)
    #expect(try await f.history.timer(for: session.id).elapsedBeforeStart == 90)
}

@Test(arguments: [
    ("Show me kettlebell swings.", "kettlebell swings"),
    ("I\u{2019}d like some squats with dumbbells, please", "squats dumbbells"),
    ("Pull-up bar.", "Pull-up bar"),
    ("kettlebell swing's", "kettlebell swings"),
    ("dead bug", "dead bug"),
    ("Show me some exercises", "Show me some exercises"),
    ("", "")
]) func spokenSearchKeepsOnlySearchTerms(speech: String, query: String) {
    #expect(SpokenSearch.query(from: speech) == query)
}

@Test func equipmentSuggestionsMatchWordsAndBodyweightWorks() async throws {
    #expect(EquipmentParser.suggestions(from: "my husband has an automatic wallet") == ["Bodyweight"])
    #expect(EquipmentParser.suggestions(from: "Dumbbells and a rowing machine") == ["Bodyweight", "Dumbbell", "Rower"])
    #expect(EquipmentParser.suggestions(from: "I have an air bike") == ["Bodyweight", "Air Bike"])
    #expect(EquipmentParser.suggestions(from: "air bike, air bike, fan bikes, and air-bike") == ["Bodyweight", "Air Bike"])
    #expect(EquipmentParser.suggestions(from: "airbike") == ["Bodyweight", "Air Bike"])
    #expect(EquipmentParser.suggestions(from: "assault bike and stationary bike") == ["Bodyweight", "Air Bike", "Bike"])
    let f = try Fixture()
    var prefs = f.preferences(); prefs.equipment = ["Bodyweight"]
    #expect(try await f.tools.searchExercises(kind: .strength, preferences: prefs).count >= 3)
    #expect(try await f.tools.searchExercises(kind: .zone2, preferences: prefs).count >= 1)
}

@Test func hiitRotatesAndEveryWorkIntervalHasRecovery() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .hiit), model: nil)
    let phases = IntervalTimeline.phases(for: session)
    #expect(phases[1].title.contains(session.items[0].exercise.name))
    #expect(phases[3].title.contains(session.items[1].exercise.name))
    #expect(phases.reduce(0) { $0 + $1.seconds } == session.totalSeconds)
    #expect(session.totalSeconds <= 1800)
    for index in phases.indices where !phases[index].recovery {
        #expect(phases[index].seconds >= 20)
        #expect(phases[index + 1].recovery)
    }
}

@Test func shortStrengthSessionDoesNotExceedTarget() async throws {
    let f = try Fixture()
    var prefs = f.preferences(); prefs.weeklyMinutes = 10
    let session = try await f.agent.generate(for: f.date, preferences: prefs, model: nil)
    #expect(session.totalSeconds <= 600)
    #expect(session.items.allSatisfy { (1...WorkoutAgent.strengthMaxSets).contains($0.prescribedSets ?? 0) })
}

@Test func searchPaginationDoesNotDropOrDuplicateRows() async throws {
    let f = try Fixture()
    let first = try await f.catalog.search("squat")
    let second = try await f.catalog.search("squat", offset: 40)
    #expect(first.count == 40 && second.count == 40)
    #expect(Set(first.map(\.id)).isDisjoint(with: Set(second.map(\.id))))
}

@Test func libraryFindsTheExactMoveAndItsRenderedEquipment() async throws {
    let catalog = try Fixture().catalog
    let demos = WorkoutDemos.bundled
    let byName = try await catalog.search(" rowing ", demos: demos, limit: 1)
    #expect(byName.first?.id == "rowing")
    #expect(byName.first?.equipment == ["Rower"])
    let byMachine = try await catalog.search("Rower", demos: demos)
    #expect(byMachine.contains { $0.id == "rowing" })
    let ids: Set<String> = ["rowing", "air-bike-ride", "cycling", "split-squat", "glute-bridge", "incline-row", "jog"]
    let installed = WorkoutDemos(ExerciseMotion.library.filter { ids.contains($0.key) })
    let bodyweight = try await catalog.search("bodyweight", demos: installed)
    #expect(Set(bodyweight.map(\.id)) == ["glute-bridge", "jog"])
    let rows = try await catalog.search("Dumbbell", demos: installed, limit: 1)
    let next = try await catalog.search("dumbbell", demos: installed, limit: 1, offset: 1)
    #expect((rows + next).map(\.id) == ["incline-row", "split-squat"])
    #expect(rows.first?.equipment == ["Dumbbell", "Bench"])
    #expect(next.first?.equipment == ["Dumbbell"])
}

@Test func librarySearchOnlyReturnsInstalledWorkouts() async throws {
    let catalog = try Fixture().catalog
    let demos = WorkoutDemos(ExerciseMotion.library.filter { $0.key == "dead-bug" || $0.value.warmupOnly })
    for query in ["", "dead bug", "Bodyweight"] {
        let results = try await catalog.search(query, demos: demos)
        #expect(results.map(\.id) == ["dead-bug"])
        #expect(try await catalog.search(query, demos: WorkoutDemos([:])).isEmpty)
    }
    #expect(try await catalog.search("squat", demos: demos).isEmpty)
    #expect(try await catalog.search("bodyweight clamshell", demos: demos).isEmpty)
    #expect(try await catalog.exercise(id: "bodyweight-squat") != nil)
}

@Test func workoutDemosRespectInstalledTracksAndTheirEquipment() async throws {
    let ids: Set<String> = ["bodyweight-squat", "wood-chop", "step-up", "box-step-up", "lunge"]
    let demos = WorkoutDemos(ExerciseMotion.library.filter { ids.contains($0.key) || $0.value.warmupOnly })
    #expect(demos.availableIDs(for: ["Bodyweight"]) == ["bodyweight-squat"])
    #expect(demos.availableIDs(for: ["Dumbbell"]) == ["bodyweight-squat", "wood-chop"])
    #expect(demos.availableIDs(for: ["TRX"]) == ["bodyweight-squat", "lunge"])
    #expect(demos.availableIDs(for: ["Box / Step"]) == ["bodyweight-squat", "step-up", "box-step-up"])
    let platforms = try await Fixture().catalog.search("Box / Step", demos: demos)
    #expect(Set(platforms.map(\.id)) == ["box-step-up", "step-up"])
}

@Test func installedDemosRespectFloorKneeAndWristRestrictions() {
    // The catalog omits kneeling from this extension. Frog Jump uses planted hands without a mat.
    let ids: Set<String> = ["overhead-triceps-extension", "frog-jump", "single-arm-chest-press",
                            "plank", "bodyweight-squat", "cat-camel", "knee-to-elbow"]
    let demos = WorkoutDemos(ExerciseMotion.library.filter { ids.contains($0.key) })
    let gear: Set<String> = ["Dumbbell", "Mat"]
    #expect(demos.availableIDs(for: gear) == ids)
    #expect(demos.availableIDs(for: gear, excluding: ["floor-work"]) == ["bodyweight-squat"])
    #expect(demos.availableIDs(for: gear, excluding: ["kneeling"]) ==
            ids.subtracting(["overhead-triceps-extension", "cat-camel"]))
    #expect(demos.availableIDs(for: gear, excluding: ["wrist-loading"]) ==
            ids.subtracting(["frog-jump", "cat-camel", "knee-to-elbow"]))
}

@Test func lowImpactSkipsAirborneDemosButKeepsGroundedVariations() {
    // Squat Twist has two hops and no generation rule. A step onto the box stays supported.
    let grounded: Set<String> = ["squat-and-twist", "squat-with-rotation", "box-step-up", "step-up",
                                 "calf-raise", "plank", "cycling"]
    let flights: Set<String> = ["squat-twist", "box-jump", "box-toe-tap", "jumping-jack"]
    let ids = grounded.union(flights)
    let demos = WorkoutDemos(ExerciseMotion.library.filter { ids.contains($0.key) })
    let gear = Set(EquipmentParser.options)
    #expect(demos.availableIDs(for: gear, lowImpactOnly: false) == ids)
    #expect(demos.availableIDs(for: gear, lowImpactOnly: true) == grounded)
}

@Test func libraryFiltersBeforeRankingPages() async throws {
    let f = try Fixture()
    for query in ["", "squat"] {
        let source = try await f.catalog.search(query, limit: 80)
        try #require(source.count == 80)
        let expected = [source[10].id, source[41].id, source[72].id]
        let ids = Set(expected + ["absent-id"])
        let first = try await f.catalog.search(query, restrictedTo: ids, limit: 2)
        let second = try await f.catalog.search(query, restrictedTo: ids, limit: 2, offset: 2)
        #expect(first.map(\.id) == Array(expected.prefix(2)))
        #expect(second.map(\.id) == [expected[2]])
        #expect(try await f.catalog.search(query, restrictedTo: []).isEmpty)
    }
    #expect(try await f.catalog.search("squat", restrictedTo: ["push-up"]).isEmpty)
}

@Test func preferencesDecodeMissingFutureFieldsAndDeletionClearsState() async throws {
    let preferences = try JSONDecoder().decode(TrainingPreferences.self, from: Data("{}".utf8))
    #expect(preferences.weeklyMinutes == 150)
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(), model: nil)
    try await f.history.saveDraft(session)
    try await f.history.savePreferences(preferences)
    try await f.history.saveTimer(IntervalTimerState(), for: session.id)
    let backup = try await f.history.recoveryExport()
    #expect(String(decoding: backup, as: UTF8.self).contains(session.id.uuidString))
    try await f.history.deletePersonalData()
    #expect(try await f.history.drafts().isEmpty)
    #expect(try await f.history.recent().isEmpty)
}

@Test func compactModelChoicesKeepAllValidation() throws {
    let proposal = try WorkoutProposal.parse("[2,0,1]", candidateCount: 3, requiredCount: 3)
    #expect(proposal.choices == [2,0,1])
    #expect(try WorkoutProposal.parse("[\"2\",\"0\",\"1\"]", candidateCount: 3, requiredCount: 3).choices == [2,0,1])
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("[\"0\",\"NaN\"]", candidateCount: 3, requiredCount: 2) }
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("[\"0\",\"0\"]", candidateCount: 3, requiredCount: 2) }
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("[0,0]", candidateCount: 3, requiredCount: 2) }
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("[0,999]", candidateCount: 3, requiredCount: 2) }
    #expect(throws: WorkoutError.self) { try WorkoutProposal.parse("[0,1", candidateCount: 3, requiredCount: 2) }
}

@Test func hiitDefaultsToFortyOnTwentyRestWithCrispWarmupAndNoCooldownPadding() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .hiit), model: nil)
    #expect(session.warmupSeconds == 180)
    #expect(session.cooldownSeconds == 120)
    #expect(session.items.allSatisfy { $0.workSeconds == 40 && $0.restSeconds == 20 })
    let phases = IntervalTimeline.phases(for: session)
    #expect(phases.first?.kind == .warmup)
    #expect(phases.last?.kind == .cooldown)
    #expect(phases.filter { $0.kind == .work }.count == IntervalTimeline.rounds(for: session) * session.items.count)
    #expect(phases.filter { $0.kind == .work }.allSatisfy { $0.seconds == 40 && $0.round != nil && $0.itemIndex != nil })
    #expect(phases.reduce(0) { $0 + $1.seconds } == session.totalSeconds)
    #expect(session.totalSeconds == WorkoutAgent.minimumRenderedSeconds(moveCount: session.items.count, kind: .hiit, minutes: 30))
}

@Test func customHiitIntervalsAndShortSessionsStillHaveWork() async throws {
    let f = try Fixture()
    var prefs = f.preferences(kind: .hiit)
    prefs.weeklyMinutes = 10
    prefs.hiitWorkSeconds = 120; prefs.hiitRestSeconds = 120
    let session = try await f.agent.generate(for: f.date, preferences: prefs, model: nil)
    let phases = IntervalTimeline.phases(for: session)
    #expect(session.warmupSeconds == 120)
    #expect(session.cooldownSeconds == 120)
    #expect(phases.contains { $0.kind == .work })
    #expect(phases.reduce(0) { $0 + $1.seconds } == session.totalSeconds)
    #expect(session.totalSeconds == 480) // 120 warmup + 240 single work/rest + 120 cooldown (no fake cooldown padding)
    prefs.hiitWorkSeconds = 5
    #expect(throws: WorkoutError.self) { try prefs.validate() }
}

@Test func zone2HasSteadyTimelineAndSkipAdvances() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .zone2), model: nil)
    let phases = IntervalTimeline.phases(for: session)
    #expect(phases.map(\.kind) == [.warmup, .steady, .cooldown])
    #expect(phases.reduce(0) { $0 + $1.seconds } == session.totalSeconds)
    var state = IntervalTimerState(); state.start(at: f.date)
    let position = try #require(IntervalTimeline.position(phases, elapsed: state.elapsed(at: f.date.addingTimeInterval(10))))
    state.advance(by: position.remaining)
    #expect(IntervalTimeline.position(phases, elapsed: state.elapsed(at: f.date.addingTimeInterval(10)))?.index == 1)
    #expect(IntervalTimeline.starts(phases) == [0, phases[0].seconds, phases[0].seconds + phases[1].seconds])
}

@Test func fullCatalogRetrievalIsBoundedDeterministicAndReachable() async throws {
    let f = try Fixture()
    var prefs = f.preferences(); prefs.equipment = Set(EquipmentParser.options); prefs.lowImpactOnly = false
    prefs.context = "Advanced exerciser with experience in technical movements."
    for kind in WorkoutKind.allCases {
        let eligible = try await f.tools.searchExercises(kind: kind, preferences: prefs)
        var seen = Set<String>()
        let cal = WeeklyPlanner.calendar(timeZone: TimeZone(secondsFromGMT: 0)!)
        for day in 0..<365 {
            let date = cal.date(byAdding: .day, value: day, to: f.date)!
            let key = WeeklyPlanner.dayKey(date, calendar: cal)
            let rows = try await f.tools.candidates(kind: kind, preferences: prefs, dayKey: key)
            #expect(rows.count <= CandidateSelection.limit)
            #expect(Set(rows.map { $0.0.id }).count == rows.count)
            seen.formUnion(rows.map { $0.0.id })
            if day == 0 {
                let repeated = try await f.tools.candidates(kind: kind, preferences: prefs, dayKey: key)
                #expect(rows.map { $0.0.id } == repeated.map { $0.0.id })
            }
        }
        #expect(seen == Set(eligible.map { $0.0.id }))
        if kind == .strength { #expect(eligible.allSatisfy { $0.1.dose == nil || ["reps", "reps-per-side"].contains($0.1.dose!) }) }
    }
}

@Test func expandedGearAndEligibilityRespectHardFilters() async throws {
    let f = try Fixture()
    var prefs = f.preferences(); prefs.equipment = ["Bodyweight"]
    prefs.excludedTags = ["floor-work", "wrist-loading", "impact"]
    let rows = try await f.tools.searchExercises(kind: .hiit, preferences: prefs)
    #expect(rows.allSatisfy { Set($0.1.requiredEquipment).isSubset(of: prefs.equipment) && Set($0.1.exclusionTags).isDisjoint(with: prefs.excludedTags) && $0.1.impact == "low" })
    #expect(EquipmentParser.suggestions(from: "medicine ball, battle ropes and agility ladder").isSuperset(of: ["Medicine Ball", "Battle Ropes", "Agility Ladder"]))
}

@Test func retrievalUsesCompletedHistoryWithoutRemovingCatalogReachability() async throws {
    let f = try Fixture()
    var prefs = f.preferences(); prefs.equipment = Set(EquipmentParser.options); prefs.lowImpactOnly = false
    let session = try await f.agent.generate(for: f.date, preferences: prefs, model: nil)
    let log = WorkoutLog(session: session, actualMinutes: 30, effort: 5,
                         actuals: session.items.map { ExerciseActual(exerciseID: $0.id, completed: true, sets: [StrengthSet(reps: 8, weight: 0)]) },
                         rawNote: "Completed these movements.", summary: "")
    let key = WeeklyPlanner.dayKey(f.date)
    let before = try await f.tools.candidates(kind: .strength, preferences: prefs, dayKey: key)
    let after = try await f.tools.candidates(kind: .strength, preferences: prefs, dayKey: key, history: [log])
    let recent = Set(session.items.map(\.id))
    #expect(after.prefix(4).filter { recent.contains($0.0.id) }.count < before.prefix(4).filter { recent.contains($0.0.id) }.count)
}

@Test func noEquipmentStillAllowsBodyweightMovements() async throws {
    let f = try Fixture(); var prefs = f.preferences(); prefs.equipment = []
    let rows = try await f.tools.searchExercises(kind: .strength, preferences: prefs)
    #expect(rows.count >= 3)
    #expect(rows.allSatisfy { Set($0.1.requiredEquipment).isSubset(of: ["Bodyweight"]) })
}

@Test func beginnerCoverageSlotsDoNotReintroduceAdvancedExercises() async throws {
    let f = try Fixture(); var prefs = f.preferences()
    prefs.equipment = Set(EquipmentParser.options); prefs.lowImpactOnly = false
    prefs.context = "I am a beginner. Give me a full body workout."
    for kind in [WorkoutKind.hiit, .strength] {
        for day in 0..<30 {
            let rows = try await f.tools.candidates(kind: kind, preferences: prefs, dayKey: "beginner-check-\(day)")
            #expect(!rows.isEmpty)
            #expect(rows.allSatisfy { $0.1.skillLevel == nil || $0.1.skillLevel == "basic" })
        }
    }
}

@Test func defaultExperienceNeverReceivesAdvancedCoverageCandidates() async throws {
    let f = try Fixture(); var prefs = f.preferences()
    prefs.equipment = Set(EquipmentParser.options); prefs.lowImpactOnly = false
    for kind in [WorkoutKind.hiit, .strength] {
        for day in 0..<30 {
            let rows = try await f.tools.candidates(kind: kind, preferences: prefs, dayKey: "default-check-\(day)")
            #expect(!rows.isEmpty)
            #expect(rows.allSatisfy { $0.1.skillLevel != "advanced" && $0.1.skillLevel != "unclear" })
        }
    }
}

@Test func weightedStrengthShortlistsIncludeUsefulPrimaryMovements() async throws {
    let f = try Fixture(); var prefs = f.preferences()
    prefs.equipment = ["Bodyweight", "Dumbbell", "Bench", "Mat"]
    prefs.context = "Intermediate full-body strength using my dumbbells and bench."
    for day in 0..<20 {
        let rows = try await f.tools.candidates(kind: .strength, preferences: prefs, dayKey: "weighted-v4-\(day)")
        let ranked = Array(rows.prefix(12))
        #expect(ranked.contains { $0.1.family == "row" && $0.1.requiredEquipment.contains("Dumbbell") })
        #expect(ranked.contains { ["squat", "lunge", "hinge"].contains($0.1.pattern ?? "") && $0.1.requiredEquipment.contains("Dumbbell") })
        #expect(ranked.contains { $0.1.pattern == "push" && ($0.1.focus ?? []).contains("upper-body") })
    }
}

@Test func upperBodyPatternSlotsDoNotSelectLegCurls() async throws {
    let f = try Fixture(); var prefs = f.preferences()
    prefs.equipment = ["Bodyweight", "Dumbbell", "Bench", "Mat"]
    prefs.context = "Intermediate upper-body strength."
    for day in 0..<20 {
        let rows = try await f.tools.candidates(kind: .strength, preferences: prefs, dayKey: "upper-v4-\(day)")
        #expect(rows.prefix(2).allSatisfy { !Set($0.1.focus ?? []).isDisjoint(with: ["upper-body", "full-body"]) })
        #expect(Set(rows.prefix(2).compactMap { $0.1.pattern }) == ["push", "pull"])
    }
}

@Test func rankedCandidatesKeepFamiliesDiverseAcrossScoreGroups() async throws {
    let f = try Fixture()
    let gearSets: [Set<String>] = [["Bodyweight", "Wall", "Mat"], ["Bodyweight", "Dumbbell", "Bench", "Mat"],
                                 ["Bodyweight", "Kettlebell", "Mat"], ["Bodyweight", "Battle Ropes", "Mat"]]
    for gear in gearSets {
        for kind in [WorkoutKind.strength, .hiit] {
            var prefs = f.preferences(kind: kind); prefs.equipment = gear
            prefs.context = "Beginner full-body workout."
            for day in 0..<8 {
                let rows = try await f.tools.candidates(kind: kind, preferences: prefs, dayKey: "diversity-v4-\(day)")
                let counts = Dictionary(rows.prefix(12).map { ($0.1.family ?? $0.0.id, 1) }, uniquingKeysWith: +)
                #expect(counts.values.max() ?? 0 <= 2)
                if kind == .hiit {
                    let weighted = rows.prefix(12).filter { !Set($0.1.requiredEquipment).isDisjoint(with: ["Dumbbell", "Kettlebell", "Battle Ropes"]) }
                    #expect(weighted.count <= 6)
                    #expect(rows.prefix(12).contains { $0.1.pattern == "conditioning" || $0.1.pattern == "locomotion" })
                }
            }
        }
    }
}

@Test func explicitNamedVariantsCanOverrideRankedFamilyCap() async throws {
    let f = try Fixture(); var prefs = f.preferences()
    prefs.equipment = Set(EquipmentParser.options); prefs.lowImpactOnly = false
    let eligible = try await f.tools.searchExercises(kind: .strength, preferences: prefs)
    let named = Array(eligible.filter { $0.1.family == "squat" && $0.1.skillLevel == "basic" }.prefix(3))
    #expect(named.count == 3)
    prefs.context = "Please use these movements: " + named.map { $0.0.name }.joined(separator: ", ")
    let rows = try await f.tools.candidates(kind: .strength, preferences: prefs, dayKey: "explicit-variants-v4")
    #expect(Set(named.map { $0.0.id }).isSubset(of: Set(rows.map { $0.0.id })))
}

@Test func equipmentMentionDoesNotActAsExplicitExerciseRequest() async throws {
    let f = try Fixture(); var prefs = f.preferences(kind: .hiit)
    prefs.equipment = Set(EquipmentParser.options); prefs.lowImpactOnly = false
    var eligible = try await f.tools.searchExercises(kind: .hiit, preferences: prefs)
    // Inject the ambiguous short name so the test does not depend on its eligibility today.
    eligible[0].0.name = "Slam"
    let rules = eligible.map { $0.1 }
    for day in 0..<10 {
        let plain = CandidateSelection.select(eligible, kind: .hiit, context: "Beginner full-body circuit.", seed: "gear-name-\(day)", history: [], rules: rules)
        let gear = CandidateSelection.select(eligible, kind: .hiit, context: "Beginner full-body circuit. Equipment: Slam Ball.", seed: "gear-name-\(day)", history: [], rules: rules)
        #expect(plain.map { $0.0.id } == gear.map { $0.0.id })
    }
}

@Test func perDayMinutesOverrideTheEvenSplit() throws {
    var prefs = TrainingPreferences()                 // Balanced: 5 days, 150 min -> S30, Z35, H20, S30, Z35
    #expect(prefs.plannedMinutes(weekday: 2) == 30)
    #expect(prefs.plannedMinutes(weekday: 3) == 35)
    #expect(prefs.plannedMinutes(weekday: 4) == 20)
    #expect(prefs.plannedMinutes(weekday: 5) == nil)
    prefs.setMinutes(45, forWeekday: 2)
    #expect(prefs.plannedMinutes(weekday: 2) == 45)
    #expect(prefs.plannedMinutes(weekday: 3) == 35)
    #expect(prefs.plannedMinutes(weekday: 4) == 20)
    #expect(prefs.weeklyMinutes == 165)
    try prefs.validate()
    prefs.setMinutes(200, forWeekday: 3)
    #expect(prefs.plannedMinutes(weekday: 3) == 90)
    prefs.setWorkoutKind(nil, forWeekday: 3)
    #expect(prefs.plannedMinutes(weekday: 3) == nil)
    #expect(prefs.weeklyMinutes == 130)
    try prefs.validate()
    // Adding a rest day as HIIT defaults to 20 min; cycling an existing training day preserves its minutes.
    prefs.setWorkoutKind(.hiit, forWeekday: 5)
    #expect(prefs.plannedMinutes(weekday: 5) == 20)
    prefs.setWorkoutKind(.hiit, forWeekday: 2)
    #expect(prefs.plannedMinutes(weekday: 2) == 45)
    try prefs.validate()
    let cal = WeeklyPlanner.calendar()
    let monday = WeeklyPlanner.days(containing: .now, calendar: cal)[0]
    #expect(try WeeklyPlanner.minutes(for: monday, preferences: prefs, calendar: cal) == 45)
    #expect(try JSONDecoder().decode(TrainingPreferences.self, from: JSONEncoder().encode(prefs)) == prefs)
    #expect([10, 40, 43, 55, 60, 75].map(TrainingPreferences.nextTapMinutes) == [20, 50, 50, 60, 10, 10])
    prefs.dayMinutes[2] = 5
    #expect(throws: WorkoutError.self) { try prefs.validate() }
}

private actor WeeklyScript: WeeklyDecisionModel {
    var actions: [String]
    var prompts: [String] = []
    let failScore: Bool
    init(_ actions: [String], failScore: Bool = false) { self.actions = actions; self.failScore = failScore }
    func searchAction(_ prompt: String) throws -> String {
        prompts.append(prompt)
        guard !actions.isEmpty else { throw WorkoutError.invalidProposal }
        return actions.removeFirst()
    }
    func preferenceScore(_ prompt: String) -> Float {
        if failScore { return .nan }
        if prompt.hasPrefix("Score WEEK") { return prompt.contains("Steady bike ride") ? 10 : 0 }
        return prompt.contains("Brisk steady walk") ? 1 : 0
    }
}

@Test func weeklyLoopKeepsCandidatesAndScoresWholePlans() async throws {
    let model = WeeklyScript([#"{"search":{"Mon":"walking","Fri":"walking"}}"#,
                              #"{"search":{"Fri":"cycling a bike"}}"#, #"{"finish":true}"#])
    let days = [SearchDay("Mon", .zone2, 30), SearchDay("Fri", .zone2, 30)]
    let decision = try await WeeklySelection.choose(context: "I want to walk and cycle this week.", days: days, seed: "week", model: model, index: RoutineIndex.shared)
    #expect(decision.searchActions.count == 3)
    #expect(decision.poolSizes == ["Mon": 3, "Fri": 3])
    #expect(decision.dailyWinners.values.allSatisfy { $0 == "steady-walking" })
    #expect(decision.weekOptions[0] == ["steady-walking", "steady-walking"])
    #expect(decision.winners.values.contains { $0.id == "steady-cycling" })
    #expect(Set(decision.weekOptions).count == decision.weekOptions.count)
    #expect(await model.prompts.last?.contains("Latest query: Steady bike ride") == true)
}

@Test func weeklyActionsAndScoresAreValidated() async throws {
    let day = [SearchDay("Mon", .zone2, 20)]
    for action in [#"{"finish":true}"#, #"{"search":{"Tue":"cycle"}}"#, #"{"search":{"Mon":""}}"#, "bad"] {
        await #expect(throws: WorkoutError.self) {
            try await WeeklySelection.choose(context: "", days: day, seed: "a", model: WeeklyScript([action]), index: RoutineIndex.shared)
        }
    }
    let scoring = WeeklyScript([#"{"search":{"Mon":"walk"}}"#, #"{"finish":true}"#], failScore: true)
    await #expect(throws: WorkoutError.self) {
        try await WeeklySelection.choose(context: "", days: day, seed: "a", model: scoring, index: RoutineIndex.shared)
    }
}

@Test func weeklyWritesProtectStartedSessionsAndRollbackOtherDays() async throws {
    let f = try Fixture()
    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit]; prefs.weeklyMinutes = 60
    let dates = WeeklyPlanner.days(containing: f.date)
    let model = WeeklyScript([#"{"search":{"Mon":"dumbbell strength","Wed":"gentle cardio intervals"}}"#, #"{"finish":true}"#])
    let planner = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest)
    let week = try await planner.generateWeek(dates: [dates[0],dates[2]], fixed: [], preferences: prefs, model: model, index: RoutineIndex.shared)
    #expect(week.sessions.allSatisfy { $0.sourceRoutineID != nil && !$0.items.isEmpty })
    let first = week.sessions[0]
    try await f.history.savePreferences(prefs)
    try await f.history.saveDraft(first)
    try await f.history.openDraft(first.id)
    #expect(try await !f.history.replaceDrafts(week.sessions.reversed(), expected: [first.dayKey: first], preferences: prefs))
    #expect(try await f.history.drafts().map(\.id) == [first.id])
    var newer = prefs; newer.context = "Updated while running"
    try await f.history.savePreferences(newer)
    #expect(try await !f.history.replaceDrafts([week.sessions[1]], expected: [:], preferences: prefs))
}

@Test func weeklyLoopRetriesMalformedInitialAndKeepsUsefulResultsOnBadFollowup() async throws {
    let model = WeeklyScript(["{}", #"{"search":{"Tue":"walking outside"}}"#, "bad"])
    let decision = try await WeeklySelection.choose(context: "Walk", days: [SearchDay("Tue", .zone2, 30)], seed: "1", model: model, index: RoutineIndex.shared)
    #expect(decision.winners.count == 1)
    #expect(decision.searchActions.count == 3)
    #expect(decision.stopReason.contains("invalid follow-up"))
    #expect(decision.retrieval.count == 1)
}

@Test func fixedBatchHasSameBudgetWithoutSeeingCards() async throws {
    let model = WeeklyScript([#"{"search":{"Tue":"walk"}}"#, #"{"search":{"Tue":"bike"}}"#, #"{"search":{"Tue":"row"}}"#])
    let result = try await WeeklySelection.choose(context: "Easy cardio", days: [SearchDay("Tue", .zone2, 25)], seed: "fixed",
                                                  model: model, index: RoutineIndex.shared, feedback: .queriesOnly)
    #expect(result.retrieval.count == 3 && result.stopReason == "round budget")
    #expect(await model.prompts.dropFirst().allSatisfy { !$0.contains("Brisk steady walk") })
    #expect(Set(result.shortlists["Tue"] ?? []).count == 3)
}

@Test func invalidBatchRecoveryUsesRequestAndStillRunsBothHeads() async throws {
    let model = WeeklyScript(["{}", "{}", #"{"finish":true}"#])
    let chosen = try await WeeklySelection.choose(context: "Request: A steady walk", days: [SearchDay("Fri", .zone2, 25)], seed: "x", model: model, index: RoutineIndex.shared)
    #expect(chosen.usedRequestQuery)
    #expect(chosen.retrieval.first?.query.contains("A steady walk") == true)
    #expect(chosen.winners["Fri"] != nil && !chosen.weekScores.isEmpty)
}

@Test func changedFixedNeighborInvalidatesTheWholeWrite() async throws {
    let f = try Fixture()
    let prefs = f.preferences()
    try await f.history.savePreferences(prefs)
    let new = try await f.agent.generate(for: f.date, preferences: prefs, model: nil)
    #expect(try await !f.history.replaceDrafts([new], expected: [:], preferences: prefs, fixed: ["2026-11-11":UUID()]))
    #expect(try await f.history.drafts().isEmpty)
}

@Test func emptyVectorSearchCanRecoverOnTheNextRound() async throws {
    let model = WeeklyScript([#"{"search":{"Tue":"zzzzzz"}}"#, #"{"search":{"Tue":"walking outdoors"}}"#, #"{"finish":true}"#])
    let decision = try await WeeklySelection.choose(context: "Walking", days: [SearchDay("Tue", .zone2, 25)], seed: "retry", model: model, index: RoutineIndex.shared)
    #expect(decision.retrieval.first?.newIDs == [])
    #expect(decision.retrieval.last?.newIDs.isEmpty == false)
    #expect(!decision.usedRequestQuery && decision.winners.count == 1)
}

@Test func portableEncoderReconstructsOfflineCardVectors() async throws {
    let cards = try ReferenceIndexAssets.cards()
    for kind in WorkoutKind.allCases {
        let card = try #require(cards.first { $0.kind == kind })
        let words = [card.title, card.title, card.kind.rawValue] + card.gear + card.moves.map(\.label)
        let hits = try await RoutineIndex.shared.search(words.joined(separator: " "), kind: kind,
                                                        excludingUnavailable: nil, limit: cards.count)
        let own = try #require(hits.first { $0.0.id == card.id })
        #expect(abs(own.1 - 1) < 0.00001)
    }
}

@Test func repeatedSourceMovementsLogIndependentlyAndRetainCatalogIdentity() async throws {
    let f = try Fixture()
    let move = try #require(try await f.catalog.allExercises().first)
    let session = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: TrainingPreferences(), now: f.date,
        kind: .strength, minutes: 20, movements: [(move, "Right side"), (move, "Left side")],
        method: "test", reason: "repeat")
    #expect(session.items.map(\.instruction) == ["Right side","Left side"])
    #expect(Set(session.items.map(\.id)).count == 2)
    #expect(session.items[0].id == move.id)
    let actuals = session.items.enumerated().map { i, item in
        ExerciseActual(exerciseID: item.exercise.id, occurrenceID: item.occurrenceID, completed: true,
                       sets: [StrengthSet(reps: 6 + i)])
    }
    let log = WorkoutLog(session: session, actualMinutes: 20, effort: 5, actuals: actuals, rawNote: "", summary: "")
    try await f.history.saveDraft(session)
    try await f.history.saveWorkoutLog(log)
    let saved = try #require(try await f.history.recent(limit: 1).first)
    #expect(saved.actuals.map(\.id) == session.items.map(\.id))
    #expect(saved.actuals.map(\.exerciseID) == [move.id, move.id])
    #expect(saved.actuals.map { $0.sets[0].reps } == [6,7])
}

@Test func olderPlannerSettingsDecodeAndRoundTripWithCurrentPreferences() throws {
    var expected = TrainingPreferences()
    expected.setupComplete = true
    expected.context = "Quiet strength sessions"
    expected.equipment = ["Dumbbell", "Mat"]
    let data = try JSONEncoder().encode(expected)
    var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    #expect(object["weeklySearchEnabled"] == nil)
    for oldValue in [nil, false, true] as [Bool?] {
        object["weeklySearchEnabled"] = oldValue
        let legacy = try JSONSerialization.data(withJSONObject: object)
        #expect(try JSONDecoder().decode(TrainingPreferences.self, from: legacy) == expected)
    }
}

@Test func weeklyUpgradeReplacesOnlyUnstartedLegacyDrafts() async throws {
    let f = try Fixture()
    let prefs = f.preferences()
    try await f.history.savePreferences(prefs)
    var legacy = try await f.agent.generate(for: f.date, preferences: prefs, model: nil)
    try await f.history.saveDraft(legacy)
    #expect(try await f.history.needsWeeklyUpdate(legacy, preferences: prefs, catalogSHA256: "current"))
    let stored = legacy
    legacy.sourceRoutineID = "older-pilot-routine"
    #expect(try await f.history.needsWeeklyUpdate(legacy, preferences: prefs, catalogSHA256: "current"))

    var updated = legacy
    updated.id = UUID()
    updated.weeklyCatalogSHA256 = "current"
    #expect(try await f.history.replaceDrafts([updated], expected: [legacy.dayKey: stored], preferences: prefs))
    #expect(try await !f.history.needsWeeklyUpdate(updated, preferences: prefs, catalogSHA256: "current"))
    // Only unstarted drafts refresh when switching planner versions.
    #expect(try await f.history.needsWeeklyUpdate(updated, preferences: prefs, catalogSHA256: "current", plannerVersion: WeeklyComposer.search.plannerVersion))
    updated.plannerVersion = WeeklyComposer.search.plannerVersion - 1
    #expect(try await f.history.needsWeeklyUpdate(updated, preferences: prefs, catalogSHA256: "current", plannerVersion: WeeklyComposer.search.plannerVersion))
    updated.plannerVersion = WeeklyComposer.search.plannerVersion
    #expect(try await !f.history.needsWeeklyUpdate(updated, preferences: prefs, catalogSHA256: "current", plannerVersion: WeeklyComposer.search.plannerVersion))
    try await f.history.openDraft(updated.id)
    #expect(try await !f.history.needsWeeklyUpdate(updated, preferences: prefs, catalogSHA256: "newer", plannerVersion: WeeklyComposer.search.plannerVersion + 1))
    #expect(try await f.history.drafts().map(\.id) == [updated.id])
    #expect(try await f.history.hasStarted(updated.id))
}

@Test func restDayChangesAndRolloverKeepStartedDrafts() async throws {
    let f = try Fixture()
    var preferences = f.preferences()
    try await f.history.savePreferences(preferences)
    let draft = try await f.agent.generate(for: f.date, preferences: preferences, model: nil)
    try await f.history.saveDraft(draft)
    preferences.weekdays = [2: .strength]
    try await f.history.savePreferences(preferences)
    #expect(try await f.history.drafts().isEmpty)

    try await f.history.savePreferences(f.preferences())
    try await f.history.saveDraft(draft)
    var next = draft
    next.id = UUID()
    next.scheduledAt = WeeklyPlanner.calendar().date(byAdding: .day, value: 7, to: f.date)!
    next.dayKey = WeeklyPlanner.dayKey(next.scheduledAt)
    try await f.history.saveDraft(next)
    try await f.history.reconcileWeek(containing: next.scheduledAt)
    #expect(try await f.history.drafts().map(\.id) == [next.id])
    try await f.history.openDraft(next.id)
    try await f.history.savePreferences(preferences)
    try await f.history.reconcileWeek(containing: next.scheduledAt.addingTimeInterval(14 * 86400))
    #expect(try await f.history.drafts().map(\.id) == [next.id])
}

private actor StateAwareScript: WeeklyDecisionModel {
    var actions: [String]
    var scoredPrompts: [String] = []
    var usesStateAnnotatedScoring: Bool { true }
    init(_ actions: [String]) { self.actions = actions }
    func searchAction(_ prompt: String) throws -> String {
        guard !actions.isEmpty else { throw WorkoutError.invalidProposal }
        return actions.removeFirst()
    }
    func preferenceScore(_ prompt: String) -> Float {
        scoredPrompts.append(prompt)
        // Prefer fresh candidates and complementary regions/modalities unless explicit repeat note is present.
        var score: Float = 0
        if prompt.contains("Candidate history: not done in last 6 weeks") { score += 5 }
        if prompt.contains("note: \"Loved") { score += 10 }
        if prompt.contains("Candidate week overlap: different ") { score += 4 }
        if prompt.contains("Candidate week overlap: exact same workout") { score -= 4 }
        return score
    }
}

@Test func stateAnnotatedScoringProjectsHistoryOverlapAndHybridTags() async throws {
    let f = try Fixture()
    let rulesByID = f.rulesByID

    // 1. Primary steady cardio IDs are Zone 2 eligible; Air Bike IDs are excluded from primary Zone 2 and map to Air Bike gear.
    let z2 = RoutineCardMetadata.zone2EligibleIDs(rules: rulesByID)
    #expect(!RoutineCardMetadata.primaryZone2IDs.contains("air-bike") && !RoutineCardMetadata.primaryZone2IDs.contains("air-bike-ride"))
    #expect(!z2.contains("air-bike") && !z2.contains("air-bike-interval") && !z2.contains("air-bike-intervals"))
    #expect(z2.contains("cycling"))
    #expect(z2.contains("rowing"))
    let airBikeCard = RoutineCard(id: "activity-air-bike-ride", title: "Air Bike Ride", kind: .hiit, gear: [], minutes: 20, source: "catalog activity", moves: [.init(id: "air-bike-ride", label: "Air Bike Ride")])
    #expect(RoutineCardMetadata.summary(for: airBikeCard, rules: [:]).gear == ["Air Bike"])
    let bikeCard = RoutineCard(id: "activity-cycling", title: "Cycling", kind: .zone2, gear: [], minutes: 30, source: "catalog activity", moves: [.init(id: "cycling", label: "Cycling")])
    let bikeDesc = RoutineCardMetadata.hybridDescription(for: bikeCard, minutes: 30, rules: rulesByID)
    #expect(bikeDesc.contains("[Bike; low-impact; standing; steady-cardio; routine]"))

    // 2. Factual candidate history status (silent vs positive note vs absent, plus DST-safe UTC distance).
    let silentHistory = [CompletedSessionSummary(date: "2027-02-01", kind: .zone2, sourceRoutineID: "activity-cycling", title: "Cycling", moves: ["Cycling"], note: "")]
    #expect(WeeklySelection.candidateHistoryStatus(card: bikeCard, kind: .zone2, history: silentHistory, referenceDate: "2027-02-08") == "done 7d ago (no note)")
    #expect(WeeklySelection.dayDistance(from: "2026-10-31", to: "2026-11-02") == 2)
    let notedHistory = [CompletedSessionSummary(date: "2027-02-01", kind: .zone2, sourceRoutineID: "activity-cycling", title: "Cycling", moves: ["Cycling"], note: "Loved Cycling, keep next week")]
    #expect(WeeklySelection.candidateHistoryStatus(card: bikeCard, kind: .zone2, history: notedHistory, referenceDate: "2027-02-08") == "done 7d ago (note: \"Loved Cycling, keep next week\")")
    let walkCard = RoutineCard(id: "activity-walking", title: "Walking", kind: .zone2, gear: ["Bodyweight"], minutes: 30, source: "catalog activity", moves: [.init(id: "walking", label: "Walking")])
    #expect(WeeklySelection.candidateHistoryStatus(card: walkCard, kind: .zone2, history: silentHistory, referenceDate: "2027-02-08") == "not done in last 6 weeks")

    // 3. Factual week overlap projection (different vs exact repeat).
    let plannedMon = [PlannedDaySummary(day: "Mon", kind: .zone2, id: "activity-cycling", title: "Cycling", region: .full)]
    #expect(WeeklySelection.candidateWeekOverlap(card: bikeCard, kind: .zone2, region: .full, scheduled: plannedMon) == "exact same workout already scheduled on Mon")
    #expect(WeeklySelection.candidateWeekOverlap(card: walkCard, kind: .zone2, region: .lower, scheduled: plannedMon) == "different cardio modality from Mon (Cycling)")

    // 4. End-to-end sequential state-annotated selection updates overlap across days.
    let model = StateAwareScript([#"{"search":{"Mon":"walking","Fri":"cycling"}}"#, #"{"finish":true}"#])
    let days = [SearchDay("Mon", .zone2, 45), SearchDay("Fri", .zone2, 20)]
    let ctx = WeeklyContext(request: "Generate me something good for this next week.", equipment: ["Bodyweight", "Bike"], narration: nil, lowImpact: false, avoid: [], recent: [], fixed: [])
    let state = WeeklyScoringState(weeklyContext: ctx, rules: rulesByID, history: [], fixedScheduled: [], referenceDate: "2027-02-08")
    let decision = try await WeeklySelection.choose(context: ctx.rendered, days: days, seed: "state-test", model: model, index: RoutineIndex.shared, scoringState: state)
    let prompts = await model.scoredPrompts
    #expect(prompts.contains { $0.contains("Candidate history: not done in last 6 weeks") })
    #expect(prompts.contains { $0.contains("Candidate week overlap: exact same workout already scheduled on Mon") })
    #expect(prompts.contains { $0.contains("Candidate week overlap: different cardio modality from Mon") })
    #expect(decision.winners["Mon"]?.id != decision.winners["Fri"]?.id)
    #expect(decision.weekOptions.count == 1)
}

@Test func durationAndKindEnforcementRejectsUnsuitableCandidates() async throws {
    let f = try Fixture()
    // Even with an empty or minimal pinned rules map, primary steady-cardio IDs remain Zone 2 eligible.
    let minimalZ2 = RoutineCardMetadata.zone2EligibleIDs(rules: [:])
    #expect(minimalZ2.contains("walking") && minimalZ2.contains("rowing") && minimalZ2.contains("cycling") && !minimalZ2.contains("air-bike-ride"))
    #expect(!RoutineCardMetadata.matchesKind(title: "Full Body Move", moveIDs: ["full-body-move"], kind: .zone2, rules: [:]))
    #expect(RoutineCardMetadata.matchesKind(title: "Walking", moveIDs: ["walking"], kind: .zone2, rules: [:]))
    #expect(!RoutineCardMetadata.matchesKind(title: "100-Minute Extreme Full-Body HIIT Challenge", moveIDs: ["burpee", "air-squat"], kind: .strength, rules: [:]))
    #expect(!RoutineCardMetadata.matchesKind(title: "Kettlebell MetCon Conditioning Circuit", moveIDs: ["burpee", "air-squat"], kind: .strength, rules: [:]))
    #expect(!RoutineCardMetadata.matchesKind(title: "30-Minute Full Body Pilates Flow", moveIDs: ["air-squat", "push-up"], kind: .strength, rules: [:]))
    #expect(!RoutineCardMetadata.matchesKind(title: "21-Minute Full-Body Cardio and Strength HIIT", moveIDs: ["burpee", "air-squat"], kind: .strength, rules: [:]))
    #expect(!RoutineCardMetadata.matchesKind(title: "30-Minute No-Repeat Full Body Dumbbell Strength", moveIDs: ["squat", "row"], kind: .strength, rules: [:]))
    #expect(RoutineCardMetadata.matchesKind(title: "20-Minute Full Body Dumbbell Strength Training", moveIDs: ["squat", "row"], kind: .strength, rules: [:]))
    #expect(RoutineCardMetadata.requiredEquipment(cardGear: ["dumbbells", "no equipment", "TRX / suspension trainer", "bike", "pull-up bar"], moveIDs: [], rules: [:]) == ["Dumbbell", "TRX", "Bike", "Pull-up Bar"])
    #expect(WorkoutAgent.strengthMoveSeconds(sets: 0, isFirst: false) == 0)
    #expect(WorkoutAgent.maxMoveCount(kind: .strength, minutes: 20) == 4)
    #expect(WorkoutAgent.maxMoveCount(kind: .strength, minutes: 30) == 6)
    #expect(WorkoutAgent.maxMoveCount(kind: .strength, minutes: 45) == 10)
    #expect(!RoutineCardMetadata.matchesKind(title: "Full Body Bodyweight Strength and Stretch Workout", moveIDs: ["air-squat", "push-up"], kind: .hiit, rules: [:]))

    // Duration guard matches WorkoutAgent.render math directly across Strength, HIIT, and Zone 2.
    let move = try #require(try await f.catalog.allExercises().first)
    var prefs = f.preferences(); prefs.hiitWorkSeconds = 40; prefs.hiitRestSeconds = 20
    for (kind, minutes, count) in [
        (WorkoutKind.strength, 30, 104), (WorkoutKind.strength, 30, 7), (WorkoutKind.strength, 30, 6), (WorkoutKind.strength, 30, 4),
        (WorkoutKind.hiit, 25, 58), (WorkoutKind.hiit, 25, 12),
        (WorkoutKind.zone2, 30, 2), (WorkoutKind.zone2, 30, 1),
    ] {
        let rendered = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
                                           kind: kind, minutes: minutes, movements: Array(repeating: (move, move.name), count: count),
                                           method: "test", reason: "check")
        let fits = WorkoutAgent.fitsTargetDuration(moveCount: count, kind: kind, minutes: minutes,
                                                   hiitWorkSeconds: prefs.hiitWorkSeconds, hiitRestSeconds: prefs.hiitRestSeconds)
        #expect(fits == (rendered.totalSeconds <= minutes * 60))
    }
    #expect(!WorkoutAgent.fitsTargetDuration(moveCount: 104, kind: .strength, minutes: 30))
    #expect(!WorkoutAgent.fitsTargetDuration(moveCount: 7, kind: .strength, minutes: 30))
    #expect(WorkoutAgent.fitsTargetDuration(moveCount: 6, kind: .strength, minutes: 30))
    #expect(!WorkoutAgent.fitsTargetDuration(moveCount: 58, kind: .hiit, minutes: 25, hiitWorkSeconds: 40, hiitRestSeconds: 20))
    #expect(!WorkoutAgent.fitsTargetDuration(moveCount: 2, kind: .zone2, minutes: 30))
}

@Test func intervalTimelineTracksActuallyReachedMoves() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .hiit), model: nil)
    #expect(session.warmupSeconds == 180)
    // Ending 30 seconds into warm-up must mark 0 moves complete.
    #expect(IntervalTimeline.reachedItemIDs(for: session, elapsed: 30).isEmpty)
    // Advancing just past warm-up (e.g., Skip at 300.001s) marks the first work move reached.
    #expect(IntervalTimeline.reachedItemIDs(for: session, elapsed: Double(session.warmupSeconds) + 0.001) == [session.items[0].id])
    // Completing the full session marks all moves.
    #expect(IntervalTimeline.reachedItemIDs(for: session, elapsed: Double(session.totalSeconds)) == Set(session.items.map(\.id)))

    let z2 = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .zone2), model: nil)
    #expect(IntervalTimeline.reachedItemIDs(for: z2, elapsed: 30).isEmpty)
    #expect(IntervalTimeline.reachedItemIDs(for: z2, elapsed: Double(z2.warmupSeconds) + 0.001) == Set(z2.items.map(\.id)))

    // Skipping warm-up advances timeline position without inflating active elapsed time, and survives persistence/legacy decode.
    var timer = IntervalTimerState()
    timer.start(at: f.date)
    let afterWarmupSkip = f.date.addingTimeInterval(9)
    let pos = try #require(IntervalTimeline.position(IntervalTimeline.phases(for: session), elapsed: timer.elapsed(at: afterWarmupSkip)))
    timer.advance(by: pos.remaining + 0.001)
    let endAt = afterWarmupSkip.addingTimeInterval(4)
    let positionAtEnd = min(timer.elapsed(at: endAt), Double(session.totalSeconds))
    #expect(IntervalTimeline.reachedItemIDs(for: session, elapsed: positionAtEnd) == [session.items[0].id])
    #expect(abs(timer.activeElapsed(at: endAt, cappedAt: Double(session.totalSeconds)) - 13) < 0.01)
    timer.pause(at: endAt)
    try await f.history.saveDraft(session)
    try await f.history.saveTimer(timer, for: session.id)
    let restored = try await f.history.timer(for: session.id)
    #expect(abs(restored.activeElapsed(cappedAt: Double(session.totalSeconds)) - 13) < 0.01)

    // Pausing, advancing while paused, resuming, and sitting past the finished cap keep active time exact.
    var resumed = restored
    resumed.advance(by: 60)
    resumed.start(at: endAt.addingTimeInterval(100))
    let wellPastFinish = endAt.addingTimeInterval(100 + Double(session.totalSeconds) + 600)
    let expectedMaxActive = Double(session.totalSeconds) - restored.skippedSeconds - 60
    #expect(abs(resumed.activeElapsed(at: wellPastFinish, cappedAt: Double(session.totalSeconds)) - expectedMaxActive) < 0.01)

    let legacy = try JSONDecoder().decode(IntervalTimerState.self, from: Data(#"{"elapsedBeforeStart":90}"#.utf8))
    #expect(legacy.elapsedBeforeStart == 90 && legacy.skippedSeconds == 0 && legacy.activeElapsed() == 90)
}

@Test func corpusCandidatesPreserveRealCosineAndSkipAssembledPinningByDefault() async throws {
    let realA = RoutineCard(id: "real-a", title: "Real A", kind: .hiit, gear: ["Bodyweight"], minutes: 20, source: "yt", moves: [.init(id: "burpee", label: "Burpee"), .init(id: "air-squat", label: "Air Squat")])
    let realB = RoutineCard(id: "real-b", title: "Real B", kind: .hiit, gear: ["Bodyweight"], minutes: 20, source: "yt", moves: [.init(id: "march-in-place", label: "March In Place"), .init(id: "step-touch", label: "Step Touch")])
    let exercises = ["burpee", "air-squat", "march-in-place", "step-touch"].map { WeeklyExerciseHit(id: $0, title: $0, gear: ["Bodyweight"]) }
    let candidates = WeeklyCorpusCandidates(cards: [realA, realB], exercises: exercises, cardScores: [0.87, 0.72])
    let model = StateAwareScript([]) // Must NOT call searchAction to assemble when real cards exist!
    let result = try await candidates.rank(query: "burpee hiit", day: SearchDay("Wed", .hiit, 20), context: "Request: HIIT", model: model, available: nil, limit: 8)
    #expect(result.assembled == nil)
    #expect(result.hits.map(\.0.id) == ["real-a", "real-b"])
    #expect(abs(result.hits[0].1 - 0.87) < 1e-6)
    #expect(abs(result.hits[1].1 - 0.72) < 1e-6)
}

private actor CaptureModel: WeeklyDecisionModel {
    let stateAnnotated: Bool
    var actions: [String]
    var searchPrompts: [String] = []
    var scoredPrompts: [String] = []
    var usesStateAnnotatedScoring: Bool { stateAnnotated }
    init(stateAnnotated: Bool, actions: [String]) {
        self.stateAnnotated = stateAnnotated
        self.actions = actions
    }
    func searchAction(_ prompt: String) throws -> String {
        searchPrompts.append(prompt)
        guard !actions.isEmpty else { throw WorkoutError.invalidProposal }
        return actions.removeFirst()
    }
    func preferenceScore(_ prompt: String) -> Float {
        scoredPrompts.append(prompt)
        return 0
    }
}

private struct FixedSearchIndex: WeeklyRoutineSearching {
    let cards: [RoutineCard]
    var installedDemos: WorkoutDemos?
    var catalogIdentity: String? { "fixed-test-catalog" }
    func search(_ query: String, day: SearchDay, context: String, excludingUnavailable available: Set<String>?,
                limit: Int) async throws -> [(RoutineCard, Double)] {
        cards.prefix(limit).enumerated().map { idx, card in (card, 0.9 - Double(idx) * 0.05) }
    }
}

@Test func weeklySearchUsesTheDemoEquipmentForANewDraft() async throws {
    let f = try Fixture()
    let jog = RoutineCard(id: "activity-jog", title: "Jog", kind: .zone2, gear: ["Bodyweight"], minutes: 30, source: "test",
                          moves: [.init(id: "jog", label: "Jog")])
    let planner = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest, rules: f.rulesByID)
    let prefs = f.preferences(kind: .zone2)
    let index = FixedSearchIndex(cards: [jog], installedDemos: .bundled)
    let model = CaptureModel(stateAnnotated: true, actions: [#"{"search":{"Sat":"jog"}}"#, #"{"finish":true}"#])
    let result = try await planner.generateWeek(dates: [f.date], fixed: [], preferences: prefs, model: model, now: f.date, index: index)
    let draft = try #require(result.sessions.first)
    #expect(draft.items.map(\.exercise.id) == ["jog"])
    #expect(draft.items.first?.exercise.equipment == ["Bodyweight"])
}

@Test func weekRebuildAvoidsPriorRoutinesAppliesNoteAndStampsPlannerVersion() async throws {
    let f = try Fixture()
    let moves = Array(try await f.catalog.allExercises().prefix(4))
    let cardA = RoutineCard(id: "routine-a", title: "Routine A", kind: .strength, gear: ["Bodyweight"], minutes: 30, source: "test",
                            moves: moves.prefix(2).map { .init(id: $0.id, label: $0.name) })
    let cardB = RoutineCard(id: "routine-b", title: "Routine B", kind: .strength, gear: ["Bodyweight"], minutes: 30, source: "test",
                            moves: moves.suffix(2).map { .init(id: $0.id, label: $0.name) })
    let index = FixedSearchIndex(cards: [cardA, cardB])
    var prefs = f.preferences(kind: .strength)
    prefs.weekdays = [2: .strength]
    prefs.context = "Build strength cleanly"
    let monday = WeeklyPlanner.days(containing: f.date)[0]
    let weeklyAgent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest, rules: f.rulesByID)

    // State-annotated mode avoids routine-a, sanitizes multi-line weekNote inline, keeps preferences intact, and stamps plannerVersion.
    let stateModel = CaptureModel(stateAnnotated: true, actions: [#"{"search":{"Mon":"strength"}}"#, #"{"finish":true}"#])
    let (sessions, _) = try await weeklyAgent.generateWeek(
        dates: [monday], fixed: [], preferences: prefs, model: stateModel, now: f.date, index: index,
        avoidRoutineIDs: ["routine-a"], weekNote: "Lighter legs\nthis   week", seedSalt: "r1"
    )
    let session = try #require(sessions.first)
    #expect(session.sourceRoutineID == "routine-b")
    #expect(session.plannerVersion == WeeklyComposer.search.plannerVersion)
    #expect(session.preferences == prefs)
    let firstPrompt = try #require(await stateModel.searchPrompts.first)
    let requestLine = try #require(firstPrompt.components(separatedBy: "\n").first { $0.hasPrefix("Request: ") })
    #expect(requestLine.contains("Build strength cleanly. This week: Lighter legs this week"))

    // When every eligible routine is in avoidRoutineIDs, selection falls back instead of failing.
    let fallbackModel = CaptureModel(stateAnnotated: true, actions: [#"{"search":{"Mon":"strength"}}"#, #"{"finish":true}"#])
    let (fallbackSessions, _) = try await weeklyAgent.generateWeek(
        dates: [monday], fixed: [], preferences: prefs, model: fallbackModel, now: f.date, index: index,
        avoidRoutineIDs: ["routine-a", "routine-b"], seedSalt: "r2"
    )
    #expect(fallbackSessions.first?.sourceRoutineID == "routine-a")

    // Legacy (non-state-annotated) mode also respects avoidRoutineIDs.
    let legacyModel = CaptureModel(stateAnnotated: false, actions: [#"{"search":{"Mon":"strength"}}"#, #"{"finish":true}"#])
    let (legacySessions, _) = try await weeklyAgent.generateWeek(
        dates: [monday], fixed: [], preferences: prefs, model: legacyModel, now: f.date, index: index,
        avoidRoutineIDs: ["routine-a"], seedSalt: "r3"
    )
    #expect(legacySessions.first?.sourceRoutineID == "routine-b")
}

@Test func replaceDraftItemSwapsOneExercisePreservesRestAndRejectsStartedDraft() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(kind: .strength), model: nil)
    try await f.history.saveDraft(session)
    let first = try #require(session.items.first)
    let second = try #require(session.items.dropFirst().first)
    let candidateA = try await f.catalog.exercise(id: "push-up")
    let candidateB = try await f.catalog.exercise(id: "reverse-lunge")
    let replacement = try #require(candidateA ?? candidateB)
    let fallbackBirdDog = try await f.catalog.exercise(id: "bird-dog")
    let replacementExercise = replacement.id == first.exercise.id
        ? try #require(fallbackBirdDog)
        : replacement

    let result = try await f.history.replaceDraftItem(
        sessionID: session.id, itemID: first.id, with: replacementExercise, instruction: "Controlled reps"
    )
    #expect(result.itemID == result.session.items[0].id)
    #expect(result.session.items.count == session.items.count)
    #expect(result.session.items[0].exercise.id == replacementExercise.id)
    #expect(result.session.items[0].instruction == "Controlled reps")
    #expect(result.session.items[0].prescribedSets == first.prescribedSets)
    #expect(result.session.items[0].seconds == first.seconds)
    #expect(result.session.items[1] == second)
    #expect(result.session.totalSeconds == session.totalSeconds)

    let ids = try await f.catalog.allIDs()
    let feedback = try await f.history.trainingFeedback(catalog: ids)
    #expect(String(decoding: feedback, as: UTF8.self).contains(#""action":"swap""#))
    _ = try await f.history.replaceDraftItem(sessionID: session.id, itemID: result.itemID, with: first.exercise, instruction: first.instruction)
    let undone = try await f.history.trainingFeedback(catalog: ids)
    #expect(String(decoding: undone, as: UTF8.self) == #"{"corrections":[],"schemaVersion":1}"#)
    _ = try await f.history.replaceDraftItem(sessionID: session.id, itemID: first.id, with: replacementExercise, instruction: "Controlled reps")
    // Duplicate exercise in another slot gets a disambiguated occurrenceID and remains loggable.
    let dup = try await f.history.replaceDraftItem(
        sessionID: session.id, itemID: result.itemID, with: second.exercise, instruction: "Duplicate slot"
    )
    #expect(dup.session.items[0].occurrenceID == "\(second.exercise.id)#0")
    #expect(dup.itemID != second.id)

    let persisted = try #require(try await f.history.drafts().first { $0.id == session.id })
    #expect(persisted == dup.session)

    var excluding = session.preferences
    excluding.excludedExerciseIDs.insert(first.exercise.id)
    try await f.history.savePreferences(excluding)
    try await f.history.discardDraft(id: session.id)
    let avoided = try await f.history.trainingFeedback(catalog: ids)
    #expect(String(decoding: avoided, as: UTF8.self).contains(#""action":"exclude""#))
    try await f.history.savePreferences(session.preferences)
    try await f.history.saveDraft(dup.session)

    // Zone 2 swap updates sourceRoutineID to the swapped-in activity.
    let z2Date = WeeklyPlanner.days(containing: f.date)[2]
    var z2Prefs = f.preferences(kind: .zone2)
    z2Prefs.weekdays = [WeeklyPlanner.calendar().component(.weekday, from: z2Date): .zone2]
    z2Prefs.equipment = ["Bodyweight", "Bike"]
    let z2Session = try await f.agent.generate(for: z2Date, preferences: z2Prefs, model: nil)
    try await f.history.saveDraft(z2Session)
    let z2First = try #require(z2Session.items.first)
    let z2TargetID = z2First.exercise.id == "cycling" ? "walking" : "cycling"
    let z2Target = try #require(try await f.catalog.exercise(id: z2TargetID))
    let z2Swap = try await f.history.replaceDraftItem(
        sessionID: z2Session.id, itemID: z2First.id, with: z2Target, instruction: "Easy pace"
    )
    #expect(z2Swap.session.sourceRoutineID == "activity-\(z2TargetID)")

    // Swap eligibility enforces low-impact and equipment rules even without a rules entry.
    #expect(!RoutineCardMetadata.isSwapEligible(
        exerciseID: "jump-squat", title: "Jump Squat", cardGear: ["Bodyweight"],
        kind: .hiit, rules: [:], equipment: ["Bodyweight"], lowImpactOnly: true
    ))
    #expect(!RoutineCardMetadata.isSwapEligible(
        exerciseID: "weighted-squat", title: "Weighted Squat", cardGear: ["Dumbbell"],
        kind: .strength, rules: [:], equipment: ["Bodyweight"], lowImpactOnly: true
    ))

    try await f.history.openDraft(session.id)
    await #expect(throws: WorkoutError.self) {
        _ = try await f.history.replaceDraftItem(
            sessionID: session.id, itemID: dup.itemID, with: first.exercise, instruction: first.instruction
        )
    }
}

@Test func customIntervalPhasesBuildTabataEMOMAndNoPrepCleanly() {
    let tabata = IntervalTimeline.customPhases(workSeconds: 20, restSeconds: 10, rounds: 8, prepSeconds: 5)
    #expect(tabata.count == 16) // 1 prep + 8 work + 7 rest (no trailing rest)
    #expect(tabata.first?.kind == .warmup)
    #expect(tabata.first?.seconds == 5)
    #expect(tabata.last?.kind == .work)
    #expect(tabata.last?.round == 8)
    #expect(tabata.reduce(0) { $0 + $1.seconds } == 5 + 8 * 20 + 7 * 10)

    let emom = IntervalTimeline.customPhases(workSeconds: 60, restSeconds: 0, rounds: 10, prepSeconds: 0)
    #expect(emom.count == 10)
    #expect(emom.allSatisfy { $0.kind == .work && $0.seconds == 60 })
    #expect(emom.map(\.round) == Array(1...10))
}

@Test func strengthProgressionRequiresCompleteManageableSets() async throws {
    let f = try Fixture()
    let session = try await f.agent.generate(for: f.date, preferences: f.preferences(), model: nil)
    var item = try #require(session.items.first)
    item.prescribedSets = 2
    func cue(_ reps: [Int], effort: Int, weight: Double = 10, previousSets: Int = 2) -> String {
        var prior = session
        prior.items[0].prescribedSets = previousSets
        let sets = reps.map { StrengthSet(reps: $0, weight: weight) }
        let actual = ExerciseActual(exerciseID: item.exercise.id, completed: true, sets: sets)
        let log = WorkoutLog(session: prior, actualMinutes: 30, effort: effort,
                             actuals: [actual], rawNote: "", summary: "")
        return WorkoutAgent.strengthCue(for: item, recent: [log], first: false)
    }
    #expect(cue([12, 11], effort: 6).contains("one rep"))
    #expect(cue([12, 12], effort: 6).contains("weight increase"))
    #expect(cue([12, 12], effort: 6, weight: 0).contains("lowering"))
    #expect(cue([12, 12], effort: 9).contains("comfortable"))
    #expect(cue([12], effort: 5).contains("comfortable"))
    #expect(cue([12, 12], effort: 5, previousSets: 4).contains("comfortable"))

    var prior = session
    prior.items[0] = item
    let skipped = ExerciseActual(exerciseID: item.exercise.id, completed: false, sets: [])
    let complete = ExerciseActual(exerciseID: item.exercise.id, completed: true,
                                  sets: Array(repeating: StrengthSet(reps: 12, weight: 10), count: 2))
    let logs = [skipped, complete].map {
        WorkoutLog(session: prior, actualMinutes: 30, effort: 5, actuals: [$0], rawNote: "", summary: "")
    }
    #expect(WorkoutAgent.strengthCue(for: item, recent: logs, first: false).contains("Aim for"))
}

@Test func presetRotationRespectsFixedDaysHistoryAndSpecificRequests() {
    func card(_ id: String) -> RoutineCard {
        RoutineCard(id: id, title: id, kind: .strength, gear: ["Dumbbell"], minutes: 30,
                    source: "test", moves: [.init(id: "dumbbell-squat", label: "Squat")], isProgram: true)
    }
    let duplicate = RoutineCard(id: "duplicate", title: "Two squats", kind: .strength, gear: [], minutes: 30,
                                source: "test", moves: Array(repeating: .init(id: "squat", label: "Squat"), count: 2))
    let cards = ["recent", "fixed", "fresh"].map(card) + [duplicate]
    let history = CompletedSessionSummary(date: "2026-12-01", kind: .strength,
                                          sourceRoutineID: "recent", title: "", moves: [], note: "")
    let fixed = PlannedDaySummary(day: "Mon", kind: .strength, id: "fixed", title: "", region: .full)
    func choices(_ request: String, minutes: Int = 30) -> [String] {
        let context = WeeklyContext(request: request, equipment: ["Dumbbell"], narration: nil, lowImpact: true,
                                    avoid: [], recent: [], fixed: [])
        let state = WeeklyScoringState(weeklyContext: context, rules: [:], history: [history])
        return state.rotation(cards, day: SearchDay("Fri", .strength, minutes), scheduled: [fixed]).map(\.id)
    }
    #expect(choices("Balanced") == ["fresh"])
    #expect(choices("Balanced", minutes: 80) == ["fresh"])
    #expect(choices("Balanced. This week: repeat Monday") == ["recent", "fixed", "fresh"])
}

@Test func hiitAutoSplitCapsHIITPreservesStrengthAndSumsExactly() throws {
    func sum(_ prefs: TrainingPreferences) -> Int {
        prefs.weekdays.keys.compactMap { prefs.plannedMinutes(weekday: $0) }.reduce(0, +)
    }
    // Balanced (5d, 150m): S30 / Z35 / H20 / S30 / Z35
    let balanced = TrainingPreferences()
    #expect(sum(balanced) == 150)
    #expect(balanced.plannedMinutes(weekday: 2) == 30)
    #expect(balanced.plannedMinutes(weekday: 3) == 35)
    #expect(balanced.plannedMinutes(weekday: 4) == 20)
    #expect(balanced.plannedMinutes(weekday: 6) == 30)
    #expect(balanced.plannedMinutes(weekday: 7) == 35)

    // Strength preset (6d, 180m): S30 / H20 / Z35 / S30 / S30 / Z35
    var strength = TrainingPreferences()
    strength.weekdays = [2: .strength, 3: .hiit, 4: .zone2, 5: .strength, 7: .strength, 1: .zone2]
    strength.weeklyMinutes = 180
    #expect(sum(strength) == 180)
    #expect(strength.plannedMinutes(weekday: 3) == 20)
    #expect(strength.plannedMinutes(weekday: 2) == 30)
    #expect(strength.plannedMinutes(weekday: 4) == 35)
    #expect(strength.plannedMinutes(weekday: 1) == 35)

    // Endurance preset (6d, 180m): two HIIT days at 20m, spare 20m goes to three Zone 2 days, Strength stays 30m.
    var endurance = TrainingPreferences()
    endurance.weekdays = [2: .zone2, 3: .hiit, 4: .strength, 5: .zone2, 7: .zone2, 1: .hiit]
    endurance.weeklyMinutes = 180
    #expect(sum(endurance) == 180)
    #expect(endurance.plannedMinutes(weekday: 3) == 20)
    #expect(endurance.plannedMinutes(weekday: 1) == 20)
    #expect(endurance.plannedMinutes(weekday: 4) == 30)
    #expect(endurance.plannedMinutes(weekday: 2) == 37)
    #expect(endurance.plannedMinutes(weekday: 5) == 37)
    #expect(endurance.plannedMinutes(weekday: 7) == 36)

    // Weekly average < 20m keeps even split without raising HIIT above average.
    var shortWeek = TrainingPreferences()
    shortWeek.weeklyMinutes = 75
    #expect(sum(shortWeek) == 75)
    #expect(shortWeek.plannedMinutes(weekday: 4) == 15)

    // All-HIIT week uses even split.
    var allHIIT = TrainingPreferences()
    allHIIT.weekdays = [2: .hiit, 4: .hiit]
    allHIIT.weeklyMinutes = 60
    #expect(allHIIT.plannedMinutes(weekday: 2) == 30)
    #expect(allHIIT.plannedMinutes(weekday: 4) == 30)

    // Zone 2 maxed out at 90 spills spare back to HIIT cleanly without exceeding 90.
    var maxed = TrainingPreferences()
    maxed.weekdays = [2: .zone2, 4: .hiit]
    maxed.weeklyMinutes = 160
    #expect(sum(maxed) == 160)
    #expect(maxed.plannedMinutes(weekday: 2) == 90)
    #expect(maxed.plannedMinutes(weekday: 4) == 70)

    // Without Zone 2 days, Strength absorbs spare HIIT minutes.
    var strengthAndHIIT = TrainingPreferences()
    strengthAndHIIT.weekdays = [2: .strength, 4: .hiit]
    strengthAndHIIT.weeklyMinutes = 80
    #expect(sum(strengthAndHIIT) == 80)
    #expect(strengthAndHIIT.plannedMinutes(weekday: 2) == 60)
    #expect(strengthAndHIIT.plannedMinutes(weekday: 4) == 20)

    // Average just over 20 (101m across 5d) caps HIIT remainder at 20 and passes 1m to Zone 2.
    var justOver = TrainingPreferences()
    justOver.weekdays = [2: .hiit, 3: .zone2, 4: .strength, 6: .strength, 7: .zone2]
    justOver.weeklyMinutes = 101
    #expect(sum(justOver) == 101)
    #expect(justOver.plannedMinutes(weekday: 2) == 20)
    #expect(justOver.plannedMinutes(weekday: 3) == 21)

    // Legacy saved prefs keep 45/15 while missing keys decode to 40/20.
    let legacy = try JSONDecoder().decode(TrainingPreferences.self, from: Data(#"{"hiitWorkSeconds":45,"hiitRestSeconds":15}"#.utf8))
    #expect(legacy.hiitWorkSeconds == 45 && legacy.hiitRestSeconds == 15)
    let fresh = try JSONDecoder().decode(TrainingPreferences.self, from: Data("{}".utf8))
    #expect(fresh.hiitWorkSeconds == 40 && fresh.hiitRestSeconds == 20)
}

@Test func hiitRenderMatchesMinimumRenderedSecondsAndEveryValidPrefsFitsOneMove() async throws {
    let f = try Fixture()
    let move = try #require(try await f.catalog.allExercises().first)
    var prefs = f.preferences(kind: .hiit)
    prefs.hiitWorkSeconds = 40; prefs.hiitRestSeconds = 20

    // Unpadded HIIT rendering matches minimumRenderedSeconds and phase sum across move counts.
    for (minutes, count) in [(20, 4), (20, 7), (20, 11), (20, 15), (15, 5), (15, 11), (30, 11)] {
        let rendered = WorkoutAgent.render(
            manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
            kind: .hiit, minutes: minutes, movements: Array(repeating: (move, move.name), count: count),
            method: "test", reason: "check"
        )
        let expected = WorkoutAgent.minimumRenderedSeconds(
            moveCount: count, kind: .hiit, minutes: minutes,
            hiitWorkSeconds: prefs.hiitWorkSeconds, hiitRestSeconds: prefs.hiitRestSeconds
        )
        let phases = IntervalTimeline.phases(for: rendered)
        #expect(rendered.totalSeconds == expected)
        #expect(rendered.totalSeconds <= minutes * 60)
        #expect(rendered.cooldownSeconds == 120)
        #expect(phases.reduce(0) { $0 + $1.seconds } == rendered.totalSeconds)
        #expect(phases.filter { $0.kind == .work }.count == IntervalTimeline.rounds(for: rendered) * count)
    }

    // Every valid boundary preference combination fits at least one HIIT move.
    for minutes in [10, 15, 19, 20, 30, 90] {
        for (work, rest) in [(10, 5), (40, 20), (45, 15), (180, 180)] {
            #expect(WorkoutAgent.maxMoveCount(kind: .hiit, minutes: minutes, hiitWorkSeconds: work, hiitRestSeconds: rest) >= 1)
            #expect(WorkoutAgent.fitsTargetDuration(moveCount: 1, kind: .hiit, minutes: minutes, hiitWorkSeconds: work, hiitRestSeconds: rest))
        }
    }

    // Draft from an older plannerVersion requires weekly update (only when unstarted).
    var oldDraft = try await f.agent.generate(for: f.date, preferences: prefs, model: nil)
    oldDraft.weeklyCatalogSHA256 = "cat"
    oldDraft.plannerVersion = WeeklyComposer.search.plannerVersion - 1
    try await f.history.saveDraft(oldDraft)
    #expect(try await f.history.needsWeeklyUpdate(oldDraft, preferences: prefs, catalogSHA256: "cat", plannerVersion: WeeklyComposer.search.plannerVersion))
    try await f.history.openDraft(oldDraft.id)
    #expect(try await !f.history.needsWeeklyUpdate(oldDraft, preferences: prefs, catalogSHA256: "cat", plannerVersion: WeeklyComposer.search.plannerVersion))

    // WeeklySelection prefers well-filled HIIT cards (>= 80% of target) over under-filled ones on a 20m day.
    let allMoves = Array(try await f.catalog.allExercises().prefix(10))
    let underFilled = RoutineCard(id: "hiit-8", title: "8-Move HIIT Circuit", kind: .hiit, gear: ["Bodyweight"], minutes: 20, source: "test",
                                  moves: allMoves.prefix(8).map { .init(id: $0.id, label: $0.name) })
    let wellFilled = RoutineCard(id: "hiit-5", title: "5-Move HIIT Circuit", kind: .hiit, gear: ["Bodyweight"], minutes: 20, source: "test",
                                 moves: allMoves.prefix(5).map { .init(id: $0.id, label: $0.name) })
    let index = FixedSearchIndex(cards: [underFilled, wellFilled])
    let model = CaptureModel(stateAnnotated: true, actions: [#"{"search":{"Wed":"hiit circuit"}}"#, #"{"finish":true}"#])
    var hiitPrefs = TrainingPreferences()
    hiitPrefs.weekdays = [4: .hiit]
    hiitPrefs.weeklyMinutes = 20
    let weeklyAgent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest, rules: f.rulesByID)
    let wed = WeeklyPlanner.days(containing: f.date)[2]
    let (chosen, _) = try await weeklyAgent.generateWeek(dates: [wed], fixed: [], preferences: hiitPrefs, model: model, now: f.date, index: index)
    #expect(chosen.first?.sourceRoutineID == "hiit-5")
    #expect(chosen.first?.totalSeconds == 1200 + 300)
}

@Test func weeklyStrengthPriorityKeepsAnchorsAndRotatesPrograms() throws {
    var preferences = TrainingPreferences()
    preferences.weekdays = [2: .strength, 5: .strength, 7: .strength]
    let week = WeeklyPlanner.days(containing: Date(timeIntervalSince1970: 1_800_000_000))
    let slots = WorkoutAgent.strengthSlots(week: week, preferences: preferences, recent: [])
    #expect(week.compactMap { slots[WeeklyPlanner.dayKey($0)]?.priority } == [.lower, .push, .pull])

    var day = SearchDay("Sat", .strength, 30)
    day.strengthSlot = StrengthSlot(priority: .pull, anchor: "row")
    func card(_ id: String, _ lead: String, _ priority: StrengthPriority) -> RoutineCard {
        RoutineCard(id: id, title: id, kind: .strength, gear: ["Dumbbell"], minutes: 30, source: "",
                    moves: [.init(id: lead, label: lead), .init(id: id, label: id)], isProgram: true, priority: priority)
    }
    let cards = [card("lower", "squat", .lower), card("first", "row", .pull),
                 card("second", "row", .pull), card("third", "pull", .pull), card("fourth", "pull", .pull)]
    let context = WeeklyContext(request: "Strength", equipment: ["Dumbbell"], narration: nil, lowImpact: true,
                                avoid: [], recent: [], fixed: [])
    let previous = CompletedSessionSummary(date: "2027-01-02", kind: .strength, sourceRoutineID: "first", title: "", moves: [], note: "")
    let state = WeeklyScoringState(weeklyContext: context, rules: [:], history: [previous])
    #expect(state.rotation(cards, day: day, scheduled: []).map(\.id) == ["second"])
    #expect(state.rotation([cards[0]], day: day, scheduled: []).map(\.id) == ["lower"])

    let push = [card("bird-dog", "push-up", .push), card("dumbbell-squat", "dumbbell-shoulder-press", .push)]
    let ranked = WeeklyScoringState(weeklyContext: context, rules: try DayPlan(rules: [:]).rules)
    day.strengthSlot = StrengthSlot(priority: .push, anchor: "push-up")
    day.effort = .harder
    #expect(ranked.rotation(push, day: day, scheduled: []).map(\.id) == ["dumbbell-squat"])
    day.strengthSlot = StrengthSlot(priority: .push, anchor: "dumbbell-shoulder-press")
    day.effort = .easier
    #expect(ranked.rotation(push, day: day, scheduled: []).map(\.id) == ["bird-dog"])

    let mixed = ["dumbbell-shoulder-press", "reverse-lunge", "push-up", "bird-dog"]
    let options = [3, 4].map { length in
        RoutineCard(id: String(length), title: "Press", kind: .strength, gear: ["Dumbbell"], minutes: 30,
                    source: "", moves: mixed.prefix(length).map { .init(id: $0, label: $0) },
                    isProgram: true, priority: .push)
    }
    #expect(ranked.rotation(options, day: day, scheduled: []).map(\.id) == ["4"])
}

@Test func coachingSurvivesDraftRoundTripAndDropsOnSwap() async throws {
    let f = try Fixture()
    func draft(_ ids: [String], _ kind: WorkoutKind, _ source: String) async throws -> WorkoutSession {
        var moves: [(Exercise, String)] = []
        for id in ids {
            let exercise = try await f.catalog.exercise(id: id)
            moves.append((try #require(exercise), id))
        }
        var session = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: f.preferences(kind: kind),
                                          now: f.date, kind: kind, minutes: kind == .strength ? 30 : 20,
                                          movements: moves, method: "test", reason: "test")
        session.sourceRoutineID = source
        session.plannerVersion = WeeklyComposer.search.plannerVersion
        return try JSONDecoder().decode(WorkoutSession.self, from: JSONEncoder().encode(session))
    }

    var lift = try await draft(["bent-over-row", "reverse-lunge", "push-up", "bodyweight-squat"], .strength, "program-strength-row")
    #expect(lift.ladderReps(at: 2) == [8, 6, 4])
    #expect(lift.ladderReps(at: 3) == [4, 6, 8])
    lift.plannerVersion = 5
    #expect(lift.ladderReps(at: 3) == [4, 6, 8])
    lift.plannerVersion = 3
    #expect(lift.ladderReps(at: 2) == nil)
    lift.plannerVersion = WeeklyComposer.search.plannerVersion
    lift.items[2].exercise = lift.items[0].exercise
    #expect(lift.ladderReps(at: 3) == nil)

    let ids = ["high-knee-march", "cross-punch", "squat", "double-punch",
               "step-jack", "standing-elbow-to-knee", "skater-step", "double-punch",
               "knee-drive", "pivot-punch", "squat-to-overhead-reach", "double-punch"]
    var circuit = try await draft(ids, .hiit, "program-hiit-coach-punch-test")
    #expect(circuit.hasPunchChallenge)
    #expect(Set(circuit.items.map(\.id)).count == 12)
    let phases = IntervalTimeline.phases(for: circuit)
    #expect(phases.reduce(0) { $0 + $1.seconds } == 17 * 60)
    #expect(phases.filter { $0.kind == .work }.compactMap(\.itemIndex) == Array(0..<12))
    circuit.items[7].exercise = circuit.items[0].exercise
    #expect(!circuit.hasPunchChallenge)
}

@Test func guidedWarmupEligibilityAndLegacyPayloads() async throws {
    let f = try Fixture()
    let pool = try DayPlan(rules: [:])
    let exercises = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: pool.ids).map { ($0.id, $0) })
    let legacy = try JSONDecoder().decode(TrainingPreferences.self, from: Data("{}".utf8))
    #expect(legacy.includeWarmup)
    var draft = try await f.agent.generate(for: f.date, preferences: f.preferences(), model: nil)
    let old = try JSONDecoder().decode(WorkoutSession.self, from: JSONEncoder().encode(draft))
    #expect(old.warmup == nil && old.targetMinutes == nil)
    #expect(old.totalSeconds == draft.totalSeconds)
    let original = draft.items
    for kind in [WorkoutKind.strength, .hiit] {
        draft.kind = kind
        for low in [true, false] {
            for mask in 0..<8 {
                let machines = [("Air Bike","air-bike-ride"), ("Bike","cycling"), ("Rower","rowing")]
                let gear = machines.enumerated().filter { mask & (1 << $0.offset) != 0 }.map(\.element)
                draft.preferences.equipment = Set(gear.map { $0.0 })
                draft.preferences.lowImpactOnly = low
                draft.preferences.excludedExerciseIDs = []
                pool.attach(&draft, enabled: true, exercises: exercises)
                let steps = try #require(draft.warmup?.steps)
                #expect(steps.map(\.seconds) == [120,40,40,40,30,30])
                #expect(steps[0].exercise.id == (gear.first?.1 ?? (low ? "step-jack" : "jumping-jack")))
                #expect(steps[1].exercise.id == "hand-walkout")
                #expect(steps.suffix(2).map { $0.exercise.id } == (low ? ["high-knee-march","squat-to-overhead-reach"] : ["high-knee","burpee"]))
                let enabled = draft.totalSeconds
                for step in steps {
                    draft.preferences.excludedExerciseIDs = [step.exercise.id]
                    pool.attach(&draft, enabled: true, exercises: exercises)
                    let alternate = try #require(draft.warmup)
                    #expect(alternate.totalSeconds == 300)
                    #expect(alternate.steps.allSatisfy { $0.exercise.id != step.exercise.id && (!low || pool.rules[$0.exercise.id]?.impact == "low") })
                }
                pool.attach(&draft, enabled: false, exercises: exercises)
                #expect(draft.items == original && draft.warmupSeconds == 0 && draft.warmup == nil)
                #expect(draft.totalSeconds == enabled - 300)
            }
        }
    }
    draft.preferences.excludedTags = ["floor-work"]
    pool.attach(&draft, enabled: true, exercises: exercises)
    let safe = try #require(draft.warmup)
    #expect(safe.steps.allSatisfy { pool.rules[$0.exercise.id]?.exclusionTags.contains("floor-work") == false })
    draft.preferences.excludedExerciseIDs = pool.ids
    pool.attach(&draft, enabled: true, exercises: exercises)
    #expect(draft.warmup == nil && draft.warmupSeconds == 0)
}

@Test func singleDayScalingPersistsAndLocksStartedSessions() async throws {
    for kind in WorkoutKind.allCases {
        let f = try Fixture()
        var prefs = f.preferences(kind: kind)
        prefs.hiitWorkSeconds = 35
        prefs.hiitRestSeconds = 15
        prefs.excludedExerciseIDs = ["glute-bridge"]
        try await f.history.savePreferences(prefs)
        let agent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest)
        let ids = kind == .zone2 ? ["walking"] : ["reverse-lunge","push-up","reverse-snow-angel","bird-dog"]
        let catalog = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: Set(ids)).map { ($0.id, $0) })
        var day = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
            kind: kind, minutes: 30, movements: try ids.map { (try #require(catalog[$0]), "") }, method: "test", reason: "")
        day.plannerVersion = WeeklyComposer.search.plannerVersion
        day.weeklyCatalogSHA256 = "test"
        var other = day
        other.id = UUID()
        other.dayKey = "2026-11-15"
        try await f.history.saveDraft(other)
        try await f.history.saveDraft(day)
        if kind != .zone2 {
            let snapshot = day
            day = try await agent.customize(day, includeWarmup: true)
            #expect(day.items == snapshot.items)
            await #expect(throws: WorkoutError.self) { try await agent.customize(snapshot, minutes: 30) }
        }
        var priorSets = 0
        for minutes in stride(from: kind == .hiit ? 10 : 15, through: kind == .hiit ? 40 : 60, by: 5) {
            day = try await agent.customize(day, minutes: minutes)
            let main = day.totalSeconds - (day.warmup?.totalSeconds ?? 0)
            if kind != .zone2 {
                let timeline = IntervalTimeline.phases(for: day)
                #expect(timeline.compactMap(\.warmupStepIndex) == Array(0..<6))
                var clock = IntervalTimerState()
                clock.elapsedBeforeStart = 13
                let block = try #require(day.warmup)
                clock.skipWarmup(block, at: f.date)
                #expect(clock.activeElapsed(at: f.date) == 13)
                #expect(clock.isRunning)
                let later = f.date.addingTimeInterval(2)
                clock.skipWarmup(block, at: later)
                #expect(clock.elapsed(at: later) == 302)
                #expect(IntervalTimeline.current(timeline, elapsed: clock.elapsed(at: f.date))?.0.kind == (kind == .hiit ? .work : nil))
            }
            #expect(day.targetMinutes == minutes)
            #expect(try await !f.history.needsWeeklyUpdate(day, preferences: prefs, catalogSHA256: "test", plannerVersion: WeeklyComposer.search.plannerVersion))
            #expect(day.items.allSatisfy { $0.exercise.id != "glute-bridge" })
            if kind == .strength {
                #expect(main == minutes * 60)
                let totalSets = day.items.reduce(0) { $0 + ($1.prescribedSets ?? 0) }
                #expect(totalSets > priorSets)
                priorSets = totalSets
                #expect(day.items.count == (minutes < 25 ? 3 : minutes < 40 ? 4 : minutes < 55 ? 5 : 6))
                #expect(day.items.allSatisfy { (minutes < 25 ? 2...3 : 3...4).contains($0.prescribedSets ?? 0) })
                #expect(Set(day.items.map(\.id)).count == day.items.count)
            } else {
                let phases = IntervalTimeline.phases(for: day)
                #expect(phases.reduce(0) { $0 + $1.seconds } == day.totalSeconds)
                if kind == .hiit {
                    #expect((0..<50).contains(minutes * 60 - main))
                    #expect(phases.filter { $0.kind == .warmup }.count == 6)
                    #expect(day.items.allSatisfy { $0.workSeconds == 35 && $0.restSeconds == 15 })
                } else {
                    #expect(day.warmupSeconds == 180 && day.cooldownSeconds == 120)
                    #expect(day.items.first?.seconds == (minutes - 5) * 60 && day.warmup == nil)
                    #expect(day.totalSeconds == minutes * 60)
                }
            }
        }
        let locked = day
        try await f.history.openDraft(locked.id)
        await #expect(throws: WorkoutError.self) { try await agent.customize(locked, minutes: 15) }
        let drafts = try await f.history.drafts()
        #expect(drafts.count == 2 && drafts.contains(other) && drafts.contains(locked))
    }
}

@Test func durationSurvivesWeeklyRefreshAndPreservesCoreFinish() async throws {
    let f = try Fixture()
    var prefs = f.preferences()
    prefs.weekdays = [2: .strength]
    prefs.equipment.insert("Dumbbell")
    try await f.history.savePreferences(prefs)
    let planner = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest)
    let monday = WeeklyPlanner.days(containing: f.date)[0]
    let card = RoutineCard(id: "program-refresh", title: "Strength", kind: .strength, gear: ["Dumbbell"],
                           minutes: 30, source: "test", moves: ["dumbbell-squat","push-up","reverse-lunge","bird-dog"].map {
        .init(id: $0, label: $0)
    })
    func generate(_ note: String? = nil) async throws -> WorkoutSession {
        let model = CaptureModel(stateAnnotated: true, actions: [#"{"search":{"Mon":"strength"}}"#, #"{"finish":true}"#])
        let result = try await planner.generateWeek(dates: [monday], fixed: [], preferences: prefs, model: model,
                                                    now: f.date, index: FixedSearchIndex(cards: [card]), weekNote: note)
        return try #require(result.sessions.first)
    }
    let initial = try await generate("easier strength")
    try await f.history.saveDraft(initial)
    let expanded = try await planner.customize(initial, minutes: 60)
    let refreshed = try await generate()
    for session in [expanded, refreshed] {
        #expect(session.strengthEffort == .easier)
        #expect(session.targetMinutes == 60)
        #expect(session.totalSeconds == 3900)
        #expect(session.items.count == 6)
        #expect(session.items.first?.id == "dumbbell-squat")
        #expect(session.items.last?.id == "bird-dog")
        #expect(session.items[1].id != "bent-over-row")
        #expect(session.items.filter { $0.exercise.equipment.contains("Dumbbell") }.count == 1)
    }
    _ = try await planner.customize(expanded, includeWarmup: false)
    let swapped = try await generate()
    #expect(swapped.targetMinutes == 60)
    #expect(swapped.strengthEffort == .easier)
    #expect(swapped.warmup == nil)
    #expect(try await generate("upper body").strengthEffort == nil)
    #expect(swapped.totalSeconds == 3600)
    let current = try #require(try await f.history.drafts().first)
    _ = try await planner.customize(current, minutes: 45)
    prefs.hiitWorkSeconds = prefs.hiitWorkSeconds == 30 ? 40 : 30
    try await f.history.savePreferences(prefs)
    let unrelatedEdit = try await generate()
    #expect(unrelatedEdit.targetMinutes == 45)
    prefs.weeklyMinutes = 60
    prefs.dayMinutes = [2: 60]
    try await f.history.savePreferences(prefs)
    let edited = try await generate()
    #expect(edited.targetMinutes == nil)
    #expect(edited.totalSeconds == 3900)
    #expect(edited.items.count == 6)
}

@Test func dailyRulesKeepStricterRestrictionsAndProgramLadder() async throws {
    let f = try Fixture()
    var strict = try #require(f.rulesByID["hand-walkout"])
    strict.exclusionTags = ["no-inversions"]
    let pool = try DayPlan(rules: [strict.exerciseID: strict])
    let exercises = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: pool.ids).map { ($0.id, $0) })
    var prefs = f.preferences()
    prefs.excludedTags = ["no-inversions"]
    let ids = ["bent-over-row","reverse-lunge","push-up","bodyweight-squat"]
    var session = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
        kind: .strength, minutes: 30, movements: try ids.map { (try #require(exercises[$0]), "") }, method: "test", reason: "")
    session.sourceRoutineID = "program-strength-row"
    session.plannerVersion = WeeklyComposer.search.plannerVersion
    try pool.scale(&session, minutes: 30, exercises: exercises, explicit: false)
    pool.attach(&session, enabled: true, exercises: exercises)
    let block = try #require(session.warmup)
    #expect(!block.steps.contains { $0.exercise.id == strict.exerciseID })
    #expect(session.ladderReps(at: 2) == [8,6,4])
    #expect(session.ladderReps(at: 3) == [4,6,8])
}

@Test func bodyweightExtensionsUseTheProgramEquipment() async throws {
    let f = try Fixture()
    let pool = try DayPlan(rules: [:])
    let exercises = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: pool.ids).map { ($0.id, $0) })
    var prefs = f.preferences()
    prefs.equipment = ["Bodyweight"]
    let ids = ["reverse-snow-angel", "push-up", "bodyweight-squat", "reverse-lunge"]
    var day = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
        kind: .strength, minutes: 30, movements: try ids.map { (try #require(exercises[$0]), "") }, method: "test", reason: "")
    try pool.scale(&day, minutes: 45, exercises: exercises, explicit: true)
    let bridge = try #require(day.items.first { $0.exercise.id == "glute-bridge" })
    #expect(bridge.exercise.equipment == ["Bodyweight"])
    pool.attach(&day, enabled: true, exercises: exercises)
    let prep = try #require(day.warmup?.steps.first { $0.exercise.id == "glute-bridge" })
    #expect(prep.exercise.equipment == ["Bodyweight"])
    try await f.history.savePreferences(prefs)
    try await f.history.saveDraft(day)
    let planner = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest)
    let toggled = try await planner.customize(day, includeWarmup: false)
    #expect(toggled.id == day.id)
    #expect(try await !f.history.replaceDrafts([day], expected: [day.dayKey: day], preferences: prefs))
    #expect(try await f.history.drafts() == [toggled])
}

@Test func standaloneEffortNotesKeepOtherRequestsInSearch() {
    #expect(StrengthEffort(note: "Make my strength workouts harder!") == .harder)
    for phrase in ["heavy", "tough", "make them harder", "strength should be much harder"] {
        #expect(StrengthEffort(note: phrase) == .harder)
    }
    for phrase in ["light recovery week", "easier than last week", "go gentle"] {
        #expect(StrengthEffort(note: phrase) == .easier)
    }
    #expect(StrengthEffort(note: "easier recovery week") == .easier)
    for focus in ["lighter legs this week", "not harder", "harder HIIT", "easy and hard", "no lunges", ""] {
        #expect(StrengthEffort(note: focus) == nil)
    }
}

@Test func effortChangesSetsWithinBudgetAndSurvivesResize() async throws {
    let f = try Fixture()
    let prefs = f.preferences()
    try await f.history.savePreferences(prefs)
    let agent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest)
    let ids = ["reverse-lunge", "push-up", "reverse-snow-angel", "bird-dog"]
    let pool = try DayPlan(rules: [:])
    let catalog = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: pool.ids.union(ids)).map { ($0.id, $0) })
    var draft = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
        kind: .strength, minutes: 30, movements: try ids.map { (try #require(catalog[$0]), "") }, method: "test", reason: "")
    for minutes in stride(from: 15, through: 60, by: 5) {
        var totals = [Int]()
        for effort: StrengthEffort? in [.easier, nil, .harder] {
            var copy = draft
            copy.strengthEffort = effort
            try pool.scale(&copy, minutes: minutes, exercises: catalog, explicit: true)
            #expect(copy.totalSeconds == minutes * 60 + draft.warmupSeconds)
            totals.append(copy.items.reduce(0) { $0 + ($1.prescribedSets ?? 0) })
        }
        #expect(totals == totals.sorted())
        if minutes == 30 { #expect(totals == [13, 14, 15]) }
    }
    draft.strengthEffort = .harder
    try await f.history.saveDraft(draft)
    let saved = try #require(try await f.history.drafts().first)
    let resized = try await agent.customize(saved, minutes: 45)
    #expect(resized.targetMinutes == 45)
    #expect(resized.items.compactMap(\.prescribedSets).reduce(0, +) == 20)
}

@Test func standaloneWarmupRespectsCurrentSettingsAndSessionNote() async throws {
    let f = try Fixture()
    let agent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest, rules: f.rulesByID)
    var preferences = f.preferences()
    preferences.equipment = ["Bodyweight", "Air Bike", "Bike", "Rower"]
    let movement = try #require(try await f.catalog.exercise(id: "bodyweight-squat"))
    var session = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: preferences, now: f.date,
        kind: .strength, minutes: 30, movements: [(movement, "")], method: "test", reason: "")
    preferences.excludedExerciseIDs = ["glute-bridge"]
    let restricted: Set<String> = [
        "cat-camel", "supported-90-90-hip-switch", "bird-dog", "push-up", "hand-walkout", "burpee",
        "half-kneeling-hip-flexor-stretch", "lateral-lunge", "reverse-lunge",
        "air-bike-ride", "cycling", "rowing", "glute-bridge"
    ]
    session.constraints = CoachingDirective().mergingIndependentSafety(from: "My knees hurt").sessionConstraints(for: .strength)
    let gentle = try await agent.standaloneWarmup(style: .backFriendly, preferences: preferences, session: session)
    let kneeling: Set<String> = ["cat-camel", "half-kneeling-hip-flexor-stretch", "bird-dog"]
    #expect(kneeling.isDisjoint(with: gentle.steps.map(\.exercise.id)))

    session.constraints = CoachingDirective(gear: .bodyweight, avoid: [.wristLoading, .lunge]).sessionConstraints(for: .strength)
    for style in WarmupStyle.allCases {
        let block = try await agent.standaloneWarmup(style: style, preferences: preferences, session: session)
        let ids = Set(block.steps.map(\.exercise.id))
        #expect(ids.isDisjoint(with: restricted), "\(style) included \(ids.intersection(restricted))")
        #expect(block.totalSeconds == style.targetMinutes * 60)
    }
}

@Test func mobilityWarmupsRespectEachSupportRestriction() async throws {
    let f = try Fixture()
    let agent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest, rules: f.rulesByID)
    var prefs = f.preferences()
    prefs.equipment = ["Bodyweight", "Mat"]
    for (tag, unsupported) in [
        ("floor-work", ["half-kneeling-hip-flexor-stretch", "cat-camel", "supported-90-90-hip-switch", "bodyweight-clamshell", "dead-bug", "glute-bridge", "glute-bridge-march", "bird-dog"]),
        ("wrist-loading", ["supported-90-90-hip-switch", "cat-camel", "bird-dog", "push-up", "hand-walkout"]),
    ] {
        prefs.excludedTags = [tag]
        for style in WarmupStyle.allCases {
            let warmup = try await agent.standaloneWarmup(style: style, preferences: prefs)
            #expect(warmup.steps.count == 6)
            let ids = Set(warmup.steps.map(\.exercise.id))
            #expect(ids.isDisjoint(with: unsupported), "\(style) included \(ids.intersection(unsupported)) with \(tag) excluded")
        }
    }
}

@Test func warmupPresetsRespectRestrictionsPersistAcrossResizeAndDecodeLegacy() async throws {
    let f = try Fixture()
    var prefs = f.preferences()
    prefs.equipment = ["Bodyweight", "Mat", "Dumbbell"]
    prefs.lowImpactOnly = true
    try await f.history.savePreferences(prefs)
    let agent = WorkoutAgent(catalog: f.catalog, history: f.history, manifest: f.manifest, rules: f.rulesByID)

    // 1. All four styles build 6 distinct steps with expected totals under real generation_rules.json;
    //    bodyweight clamshell works without a Resistance Band, and back/hip presets avoid harsh moves.
    let harsh: Set<String> = ["burpee", "hand-walkout", "high-knee", "jumping-jack"]
    for style in WarmupStyle.allCases {
        let block = try await agent.standaloneWarmup(style: style, preferences: prefs)
        #expect(block.style == style)
        #expect(block.steps.count == 6)
        #expect(Set(block.steps.map(\.exercise.id)).count == 6)
        #expect(block.totalSeconds == style.targetMinutes * 60)
        if style != .standard {
            #expect(harsh.isDisjoint(with: Set(block.steps.map(\.exercise.id))))
        }
        if style == .hipFlexor {
            #expect(block.steps.contains { $0.exercise.id == "bodyweight-clamshell" })
        }
        let phases = IntervalTimeline.warmupPhases(for: block)
        #expect(phases.count == 6)
        #expect(phases.map(\.id) == Array(0..<6))
        #expect(phases.reduce(0) { $0 + $1.seconds } == block.totalSeconds)
    }

    // 2. Combined restrictions never leak prohibited mobility drills or contradictory floor/kneeling cues.
    var standingPrefs = prefs
    standingPrefs.excludedTags = ["floor-work", "kneeling", "knee-flexion", "wrist-loading", "shoulder-elevation"]
    let pool = try DayPlan(rules: f.rulesByID)
    for style in WarmupStyle.allCases {
        let block = try await agent.standaloneWarmup(style: style, preferences: standingPrefs)
        #expect(block.steps.count == 6)
        for step in block.steps {
            let tags = Set(pool.rules[step.exercise.id]?.exclusionTags ?? [])
            #expect(tags.isDisjoint(with: standingPrefs.excludedTags), "Prohibited move \(step.exercise.id) leaked into \(style.rawValue)")
            let lowerCue = step.cue.lowercased()
            #expect(!lowerCue.contains("half-kneeling") && !lowerCue.contains("on the floor") && !lowerCue.contains("low bridge"),
                    "Fallback move \(step.exercise.id) kept contradictory cue: \(step.cue)")
        }
    }

    // 3. Customizing warmupStyle persists across resizing minutes, toggles off -> direct non-standard on,
    //    rejects started drafts, and warm-up-only rules never leak into Strength/HIIT workout items.
    let catalog = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: pool.ids).map { ($0.id, $0) })
    let ids = ["reverse-lunge", "push-up", "reverse-snow-angel", "bird-dog"]
    var draft = WorkoutAgent.render(manifest: f.manifest, date: f.date, preferences: prefs, now: f.date,
        kind: .strength, minutes: 30, movements: try ids.map { (try #require(catalog[$0]), "") }, method: "test", reason: "")
    pool.attach(&draft, enabled: true, exercises: catalog)
    try await f.history.saveDraft(draft)
    let saved = try #require(try await f.history.drafts().first)
    let hipFlow = try await agent.customize(saved, warmupStyle: .hipFlexor)
    #expect(hipFlow.warmup?.style == .hipFlexor)
    #expect(hipFlow.warmupSeconds == 360)
    let resized = try await agent.customize(hipFlow, minutes: 45)
    #expect(resized.warmup?.style == .hipFlexor)
    #expect(resized.warmupSeconds == 360)
    let warmupOnly: Set<String> = ["cat-camel", "dead-bug", "supported-90-90-hip-switch", "half-kneeling-hip-flexor-stretch", "bent-knee-hip-flexor-lift", "bodyweight-clamshell", "glute-bridge-march", "leg-swing", "march-in-place"]
    #expect(warmupOnly.isDisjoint(with: Set(resized.items.map(\.exercise.id))))
    let mismatched: Set<String> = ["hip-opener", "hip-flexor-lift", "seated-windshield-wiper"]
    #expect(mismatched.isDisjoint(with: Set(hipFlow.warmup?.steps.map(\.exercise.id) ?? [])))
    #expect(WarmupBlock.builtInExerciseIDs == [
        "supported-90-90-hip-switch",
        "half-kneeling-hip-flexor-stretch",
        "bent-knee-hip-flexor-lift",
        "bodyweight-clamshell",
    ])
    let turnedOff = try await agent.customize(resized, includeWarmup: false)
    #expect(turnedOff.warmup == nil && turnedOff.warmupSeconds == 0)
    let backReset = try await agent.customize(turnedOff, warmupStyle: .backFriendly)
    #expect(backReset.warmup?.style == .backFriendly && backReset.warmupSeconds == 300)
    try await f.history.openDraft(backReset.id)
    do {
        _ = try await agent.customize(backReset, warmupStyle: .hipFlexor)
        Issue.record("Expected draftUnavailable for started draft")
    } catch WorkoutError.draftUnavailable {
    }

    // 4. Legacy JSON without warmupStyle / WarmupBlock.style decodes safely as .standard.
    let legacyPrefs = try JSONDecoder().decode(TrainingPreferences.self, from: Data("{}".utf8))
    #expect(legacyPrefs.includeWarmup == true && legacyPrefs.warmupStyle == .standard)
    let legacyStep = try #require(hipFlow.warmup?.steps.first)
    let legacyStepsData = try JSONEncoder().encode([legacyStep])
    let legacyBlockJSON = Data("{\"steps\":\(String(decoding: legacyStepsData, as: UTF8.self))}".utf8)
    let decodedBlock = try JSONDecoder().decode(WarmupBlock.self, from: legacyBlockJSON)
    #expect(decodedBlock.style == .standard && decodedBlock.steps.count == 1)
}
