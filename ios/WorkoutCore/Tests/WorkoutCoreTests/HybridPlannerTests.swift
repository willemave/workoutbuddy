import Foundation
import Testing
import WorkoutPlannerReference
@testable import WorkoutCore

actor HybridTestModel: ScriptedDirectiveProvider {
    let directive: String
    private(set) var calls = 0

    init(directive: String = #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#) {
        self.directive = directive
    }

    var usesStateAnnotatedScoring: Bool { true }

    func composeIntentDirective(_ prompt: String) async throws -> String {
        calls += 1
        return directive
    }

    func searchAction(_ prompt: String) async throws -> String { #"{"finish":true}"# }
    func preferenceScore(_ prompt: String) async throws -> Float { 0 }
}

struct BundledDemoIndex: WeeklyRoutineSearching {
    var catalogIdentity: String? { RoutineIndex.shared.catalogIdentity }
    var installedDemos: WorkoutDemos? { .bundled }

    func search(_ query: String, day: SearchDay, context: String, excludingUnavailable available: Set<String>?, limit: Int) async throws -> [(RoutineCard, Double)] {
        try await RoutineIndex.shared.search(query, day: day, context: context, excludingUnavailable: available, limit: limit)
    }
}

func makeHybridFixture() throws -> (
    agent: WorkoutAgent,
    history: HistoryRepository,
    catalog: CatalogRepository,
    bank: UnifiedRuleBank,
    rules: [String: GenerationRule],
    cleanup: () -> Void
) {
    let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appending(path: "WorkoutBuddy/Resources")
    let decoder = JSONDecoder()
    let manifest = try decoder.decode(CatalogManifest.self, from: Data(contentsOf: root.appending(path: "catalog_manifest.json")))
    let catalog = try CatalogRepository(url: root.appending(path: "exercise_catalog.sqlite"))
    let rules = GenerationRules.effectiveRules()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules, demos: .bundled)
    let temp = FileManager.default.temporaryDirectory.appending(path: "hybrid-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    let history = try HistoryRepository(url: temp.appending(path: "history.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)
    return (agent, history, catalog, bank, rules, { try? FileManager.default.removeItem(at: temp) })
}

func standardHybridPrefs() -> TrainingPreferences {
    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit, 6: .strength, 1: .zone2]
    prefs.dayMinutes = [2: 30, 4: 20, 6: 30, 1: 30]
    prefs.weeklyMinutes = 110
    prefs.equipment = ["Bodyweight", "Dumbbell", "Kettlebell", "Mat", "Bike", "Rower"]
    prefs.lowImpactOnly = false
    prefs.includeWarmup = true
    return prefs
}

@Test func hybridRotatesAccessoriesWhileKeepingLeadLiftsStableAcrossSixWeeks() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = standardHybridPrefs()
    try await f.history.savePreferences(prefs)
    let model = HybridTestModel()
    let index = BundledDemoIndex()
    let calendar = WeeklyPlanner.calendar()
    let start = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))

    var monLeads = [String]()
    var friLeads = [String]()
    var accessoryFamilies = Set<String>()
    var previousWeekAccessories: Set<String> = []

    for week in 0..<6 {
        let now = try #require(calendar.date(byAdding: .weekOfYear, value: week, to: start))
        let dates = WeeklyPlanner.days(containing: now).filter {
            prefs.weekdays[calendar.component(.weekday, from: $0)] != nil
        }
        let (sessions, decision) = try await f.agent.generateWeek(
            dates: dates, fixed: [], preferences: prefs, model: model, now: now, index: index
        )
        #expect(decision.usedDynamicComposer)
        #expect(sessions.count == 4)

        let strengths = sessions.filter { $0.kind == .strength }.sorted { $0.dayKey < $1.dayKey }
        #expect(strengths.count == 2)
        monLeads.append(try #require(strengths[0].items.first?.exercise.id))
        friLeads.append(try #require(strengths[1].items.first?.exercise.id))

        let weekAccessories = Set(strengths.flatMap { $0.items.dropFirst().map(\.exercise.id) })
        if week > 0 {
            // Accessories rotate rather than repeating verbatim week over week.
            #expect(weekAccessories != previousWeekAccessories)
        }
        previousWeekAccessories = weekAccessories
        for id in weekAccessories {
            if let family = f.bank.moves[id]?.family {
                accessoryFamilies.insert(family)
            }
        }

        // Save drafts and complete all sessions so subsequent weeks see realistic history.
        #expect(try await f.history.replaceDrafts(sessions, expected: [:], preferences: prefs))
        for session in sessions {
            let actuals = session.items.map { item in
                ExerciseActual(
                    exerciseID: item.exercise.id,
                    occurrenceID: item.id,
                    completed: true,
                    sets: (0..<(item.prescribedSets ?? 0)).map { _ in StrengthSet(reps: 8) }
                )
            }
            let log = WorkoutLog(
                session: session,
                finishedAt: session.scheduledAt.addingTimeInterval(Double(session.totalSeconds)),
                actualMinutes: max(1, session.totalSeconds / 60),
                effort: 7,
                actuals: actuals,
                rawNote: "",
                summary: ""
            )
            try await f.history.saveWorkoutLog(log)
        }
    }

    // Both lead progression lifts stay anchored across all 6 weeks.
    #expect(Set(monLeads).count == 1, Comment(rawValue: "Monday lead drifted: \(monLeads)"))
    #expect(Set(friLeads).count == 1, Comment(rawValue: "Friday lead drifted: \(friLeads)"))
    // Broad secondary accessory family rotation across 6 weeks.
    #expect(accessoryFamilies.count >= 14, Comment(rawValue: "Too few accessory families: \(accessoryFamilies.count)"))
}

@Test func hybridCompoundNegationListAndOmittedWarmupPersistAcrossCustomizeAndSwap() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let prefs = standardHybridPrefs()
    try await f.history.savePreferences(prefs)
    let model = HybridTestModel()
    let index = BundledDemoIndex()
    let calendar = WeeklyPlanner.calendar()
    let anchor = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))
    let dates = WeeklyPlanner.days(containing: anchor).filter {
        prefs.weekdays[calendar.component(.weekday, from: $0)] != nil
    }

    let note = "For strength, avoid push-ups, goblet squats and kettlebell rows."
    let (sessions, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor, index: index, weekNote: note
    )
    #expect(sessions.count == 4)

    for session in sessions {
        let allIDs = session.items.map(\.exercise.id) + (session.warmup?.steps.map(\.exercise.id) ?? [])
        for id in allIDs {
            #expect(!id.contains("push-up"), Comment(rawValue: "Leaked push-up \(id) in \(session.kind)"))
            #expect(!id.contains("squat"), Comment(rawValue: "Leaked squat \(id) in \(session.kind)"))
            #expect(id != "kettlebell-row", Comment(rawValue: "Leaked kettlebell-row in \(session.kind)"))
        }
        // Kettlebells as a tool are NOT banned when only "kettlebell rows" were skipped.
        #expect(session.effectivePreferences.equipment.contains("Kettlebell"))
    }

    // Constraints survive resize + warm-up change + blank-note single-day swap.
    #expect(try await f.history.replaceDrafts(sessions, expected: [:], preferences: prefs))
    let monday = try #require(sessions.first { $0.kind == .strength })
    let resized = try await f.agent.customize(monday, minutes: 45, warmupStyle: .standard, demos: .bundled)
    let resizedIDs = resized.items.map(\.exercise.id) + (resized.warmup?.steps.map(\.exercise.id) ?? [])
    #expect(resizedIDs.allSatisfy { !$0.contains("push-up") && !$0.contains("squat") && $0 != "kettlebell-row" })

    // Blank-note single-day swap (`weekNote: nil`) also preserves omitted exercises and warm-up exclusions.
    let others = sessions.filter { $0.id != monday.id }
    let (swapped, _) = try await f.agent.generateWeek(
        dates: [monday.scheduledAt], fixed: others, preferences: prefs, model: model, now: anchor,
        index: index, weekNote: nil, seedSalt: "swap-1"
    )
    let swappedIDs = swapped[0].items.map(\.exercise.id) + (swapped[0].warmup?.steps.map(\.exercise.id) ?? [])
    #expect(swappedIDs.allSatisfy { !$0.contains("push-up") && !$0.contains("squat") && $0 != "kettlebell-row" })

    // Backward compatibility: legacy SessionConstraints JSON without excludedExerciseIDs decodes cleanly.
    let legacyJSON = #"{"excludedTags":["floor-work"],"excludingLunges":true,"lowImpact":false}"#
    let decoded = try JSONDecoder().decode(SessionConstraints.self, from: Data(legacyJSON.utf8))
    #expect(decoded.excludedTags == ["floor-work"])
    #expect(decoded.excludingLunges)
    #expect(decoded.excludedExerciseIDs.isEmpty)
}

@Test func hybridWristProtectionCatchesNegativePhrasingWithoutOverRestrictingPermissiveControls() {
    let days = [SearchDay("Mon", .strength, 30), SearchDay("Wed", .hiit, 20), SearchDay("Fri", .strength, 30)]
    let negatives = [
        "Nothing with weight on my hands, please.",
        "No weight bearing through the wrists.",
        "Stay off my palms for these sessions.",
        "I need my hands off the mat this week.",
        "Please spare both wrists during this training week.",
        "Don't make me lean on my hands.",
        "No pushups. Also steer clear of wrist pressure.",
        "Dumbbells please, but wrists need a break."
    ]
    for note in negatives {
        let parser = HybridNoteParser(note, days: days)
        #expect(parser.avoidWristSupport, Comment(rawValue: "Missed negative wrist phrasing: \(note)"))
    }

    let permissive = [
        "I have wrist wraps for this training week.",
        "Wrist wraps on, ready to lift.",
        "I like dumbbells in my hands.",
        "Include presses with palms facing in.",
        "No jumping. Dumbbells in hand.",
        "Please add a single dumbbell in each hand.",
        "I want hand weights for floor drills.",
        "Make this a gentle week and include some palm-up curls."
    ]
    for note in permissive {
        let parser = HybridNoteParser(note, days: days)
        #expect(!parser.avoidWristSupport, Comment(rawValue: "False positive on permissive control: \(note)"))
    }
}

@Test func hybridBodyweightOnlyNeverLeaksMatIntoWarmups() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = standardHybridPrefs()
    prefs.equipment = ["Bodyweight"]
    try await f.history.savePreferences(prefs)
    let model = HybridTestModel()
    let index = BundledDemoIndex()
    let calendar = WeeklyPlanner.calendar()
    let anchor = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))
    let dates = WeeklyPlanner.days(containing: anchor).filter {
        prefs.weekdays[calendar.component(.weekday, from: $0)] != nil
    }

    let (sessions, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor, index: index
    )
    for session in sessions where session.kind != .zone2 {
        let warmup = try #require(session.warmup)
        for step in warmup.steps {
            let gear = WorkoutDemos.bundled.prepTracks[step.exercise.id]?.equipment ?? step.exercise.equipment
            #expect(!gear.contains("Mat"), Comment(rawValue: "Mat leaked into Bodyweight-only warmup: \(step.exercise.id)"))
        }
    }

    for style in WarmupStyle.allCases {
        let block = try await f.agent.standaloneWarmup(style: style, preferences: prefs)
        #expect(block.steps.count == 6)
        let ids = block.steps.map(\.exercise.id)
        for step in block.steps {
            let gear = WorkoutDemos.bundled.prepTracks[step.exercise.id]?.equipment ?? step.exercise.equipment
            #expect(!gear.contains("Mat"), Comment(rawValue: "Mat leaked into standalone \(style): \(step.exercise.id)"))
        }
        // Support-rail balance drills remain available for Bodyweight-only users.
        if style == .hipFlexor {
            #expect(ids.contains("bent-knee-hip-flexor-lift"), Comment(rawValue: "Missing primary hipFlexor drill: \(ids)"))
        }
        if style == .hipPreWorkout {
            #expect(ids.contains("leg-swing"), Comment(rawValue: "Missing primary hipPreWorkout drill: \(ids)"))
        }
    }
}

@Test func hybridDatedCardioIndependentDaysAndLiteralOrderShortcut() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = standardHybridPrefs()
    prefs.weekdays = [2: .strength, 3: .zone2, 4: .hiit, 6: .strength, 1: .zone2]
    prefs.dayMinutes = [2: 30, 3: 30, 4: 20, 6: 30, 1: 30]
    prefs.weeklyMinutes = 140
    try await f.history.savePreferences(prefs)
    let calendar = WeeklyPlanner.calendar()
    let anchor = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))
    let dates = WeeklyPlanner.days(containing: anchor).filter {
        prefs.weekdays[calendar.component(.weekday, from: $0)] != nil
    }
    let index = BundledDemoIndex()

    // 1. Dated multi-day Zone 2 assigns each day independently without disturbing Strength days.
    let baseModel = HybridTestModel()
    let (baseSessions, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: baseModel, now: anchor, index: index
    )
    let cardioModel = HybridTestModel()
    let (cardioSessions, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: cardioModel, now: anchor, index: index,
        weekNote: "Bike on Tuesday and rower on Sunday"
    )
    let tue = try #require(cardioSessions.first { calendar.component(.weekday, from: $0.scheduledAt) == 3 })
    let sun = try #require(cardioSessions.first { calendar.component(.weekday, from: $0.scheduledAt) == 1 })
    #expect(tue.items.map(\.exercise.id) == ["cycling"])
    #expect(sun.items.map(\.exercise.id) == ["rowing"])
    // Pure multi-day dated cardio short-circuits intent inference.
    #expect(await cardioModel.calls == 0)
    // Unrelated Strength days stay identical.
    #expect(
        baseSessions.filter { $0.kind == .strength }.map { $0.items.map(\.exercise.id) }
            == cardioSessions.filter { $0.kind == .strength }.map { $0.items.map(\.exercise.id) }
    )

    // 2. Literal order resolves directly without calling composeIntentDirective.
    let literalModel = HybridTestModel()
    let (literalSessions, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: literalModel, now: anchor, index: index,
        weekNote: "Include goblet squats and kettlebell rows"
    )
    #expect(await literalModel.calls == 0)
    let allStrengthIDs = Set(literalSessions.filter { $0.kind == .strength }.flatMap { $0.items.map(\.exercise.id) })
    #expect(allStrengthIDs.contains("goblet-squat"))
    #expect(allStrengthIDs.contains("kettlebell-row"))
}

@Test func hybridRepeatLastWeekRepairsLegacyOrderingAndClockBoundariesHold() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    var prefs = standardHybridPrefs()
    try await f.history.savePreferences(prefs)
    let index = BundledDemoIndex()
    let calendar = WeeklyPlanner.calendar()
    let week1 = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))
    let week2 = try #require(calendar.date(byAdding: .weekOfYear, value: 1, to: week1))

    // Log a Week 1 Strength session with a legacy floor-before-standing order violation.
    let legacyIDs = ["glute-bridge", "goblet-squat", "kettlebell-row", "dead-bug"]
    let exMap = Dictionary(uniqueKeysWithValues: try await f.catalog.exercises(ids: Set(legacyIDs)).map { ($0.id, $0) })
    let mon1 = WeeklyPlanner.days(containing: week1)[0]
    let legacySession = WorkoutAgent.render(
        manifest: try JSONDecoder().decode(CatalogManifest.self, from: Data(contentsOf: URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "WorkoutBuddy/Resources/catalog_manifest.json"))),
        date: mon1, preferences: prefs, now: week1, kind: .strength, minutes: 30,
        movements: try legacyIDs.map { (try #require(exMap[$0]), "") }, method: "legacy", reason: "Legacy"
    )
    try await f.history.saveDraft(legacySession)
    try await f.history.saveWorkoutLog(WorkoutLog(
        session: legacySession, finishedAt: mon1.addingTimeInterval(1800), actualMinutes: 30, effort: 7,
        actuals: legacySession.items.map { ExerciseActual(exerciseID: $0.exercise.id, occurrenceID: $0.id, completed: true, sets: [StrengthSet(reps: 8)]) },
        rawNote: "", summary: ""
    ))

    let week2Dates = WeeklyPlanner.days(containing: week2).filter {
        prefs.weekdays[calendar.component(.weekday, from: $0)] != nil
    }
    let model = HybridTestModel()
    let (repeated, _) = try await f.agent.generateWeek(
        dates: week2Dates, fixed: [], preferences: prefs, model: model, now: week2, index: index,
        weekNote: "Repeat last week's workouts"
    )
    let mon2 = try #require(repeated.first { calendar.component(.weekday, from: $0.scheduledAt) == 2 })
    let mon2IDs = mon2.items.map(\.exercise.id)
    // Must not keep the illegal floor-first -> standing-second sequence, yet retains familiar moves.
    #expect(mon2IDs != legacyIDs)
    #expect(Set(mon2IDs).intersection(legacyIDs).count >= 2)
    let moves = HybridPlanner.movementCatalog(bank: f.bank, demos: .bundled)
    let mon2Moves = try mon2IDs.map { try #require(moves[$0]) }
    for i in 1..<mon2Moves.count {
        #expect(mon2Moves[i].canFollow(mon2Moves[i - 1], in: .strength, bank: f.bank))
    }

    // Short rest (<= 15s) forbids floor HIIT stations; long work (> 60s) forbids floor/impact/ballistic/coordination/slow.
    prefs.hiitWorkSeconds = 75
    prefs.hiitRestSeconds = 15
    prefs.dayMinutes = [2: 10, 4: 10, 6: 30, 1: 30]
    prefs.weeklyMinutes = 80
    try await f.history.savePreferences(prefs)
    let (clockSessions, _) = try await f.agent.generateWeek(
        dates: week2Dates, fixed: [], preferences: prefs, model: model, now: week2, index: index
    )
    let shortStrength = try #require(clockSessions.first { calendar.component(.weekday, from: $0.scheduledAt) == 2 })
    #expect(shortStrength.items.count == 2)
    #expect(shortStrength.items.allSatisfy { moves[$0.exercise.id]?.pattern != "core" })

    let longHIIT = try #require(clockSessions.first { $0.kind == .hiit })
    for item in longHIIT.items {
        let m = try #require(moves[item.exercise.id])
        #expect(!m.floor && !m.impact && !m.slow && !m.coordination && !m.ballistic,
                Comment(rawValue: "Long-work HIIT picked unsuitable move \(m.id)"))
    }
}

@Test func hybridScopeKeepsMultiSectionNotesMixedWhilePreservingUpperHIIT() {
    let days = [SearchDay("Mon", .strength, 30), SearchDay("Wed", .hiit, 20), SearchDay("Sun", .zone2, 30)]
    let multi = HybridNoteParser("Upper body with bench and dumbbells, quiet HIIT, rowing on Sundays", days: days)
    #expect(multi.scope == .mixed)

    let hiitOnly = HybridNoteParser("Upper body HIIT", days: days)
    #expect(hiitOnly.scope == .interval)

    let strengthOnly = HybridNoteParser("Upper body strength, rowing on Sundays", days: days)
    #expect(strengthOnly.scope == .strength)
}

@Test func hybridReviewRegressionsCommaNegationWordBoundsGearSwapAndBuild19Upgrade() async throws {
    let f = try makeHybridFixture()
    defer { f.cleanup() }
    let moves = HybridPlanner.movementCatalog(bank: f.bank, demos: .bundled)
    let days = [SearchDay("Mon", .strength, 30), SearchDay("Wed", .hiit, 20), SearchDay("Fri", .strength, 30), SearchDay("Sun", .zone2, 30)]
    var prefs = standardHybridPrefs()
    prefs.equipment.insert("TRX")
    prefs.equipment.insert("Bench")

    // 1. Positive instructions after a comma must not inherit earlier negation.
    let kbAfterNoJump = HybridNoteParser("No jumping, kettlebell strength", days: days)
    #expect(!kbAfterNoJump.mentions(in: moves).barredTools.contains("Kettlebell"))
    #expect(kbAfterNoJump.positive.contains("kettlebell strength"))

    let dbOnlyAfterNoBench = HybridNoteParser("No bench, dumbbells only", days: days)
    let dbMentions = dbOnlyAfterNoBench.mentions(in: moves)
    #expect(dbMentions.barredTools.contains("Bench"))
    #expect(!dbMentions.barredTools.contains("Dumbbell"))

    let boxingAfterNoJump = HybridNoteParser("No jumping, boxing intervals", days: days)
    #expect(!boxingAfterNoJump.avoid("boxing"))
    let boxingProfile = HybridProfile(parts: boxingAfterNoJump, mentions: boxingAfterNoJump.mentions(in: moves), days: days, directive: CoachingDirective(), preferences: prefs)
    #expect(boxingProfile.circuit == .boxing)

    let squatAfterAvoidLunge = HybridNoteParser("Avoid lunges, goblet squats please", days: days)
    let squatMentions = squatAfterAvoidLunge.mentions(in: moves)
    #expect(squatMentions.ids.contains("goblet-squat"))
    #expect(!squatMentions.excluded.contains("goblet-squat"))

    // 2. Word-bounded cues: rowing != row, floor presses != no floor work, kickbacks != kicks, pressure != press, absolutely != abs.
    let lowerRowing = HybridNoteParser("Lower body strength, rowing on Sundays", days: days)
    let lowerRowingProfile = HybridProfile(parts: lowerRowing, mentions: lowerRowing.mentions(in: moves), days: days, directive: CoachingDirective(), preferences: prefs)
    #expect(lowerRowingProfile.strength == .lower)

    let floorPress = HybridNoteParser("Avoid floor presses", days: days)
    #expect(!floorPress.standing)

    let kickbacks = HybridNoteParser("Include tricep kickbacks", days: days)
    let kickbackProfile = HybridProfile(parts: kickbacks, mentions: kickbacks.mentions(in: moves), days: days, directive: CoachingDirective(), preferences: prefs)
    #expect(kickbackProfile.circuit != .kicks)

    let pressure = HybridNoteParser("Take pressure off my knees", days: days)
    let pressureProfile = HybridProfile(parts: pressure, mentions: pressure.mentions(in: moves), days: days, directive: CoachingDirective(), preferences: prefs)
    #expect(pressureProfile.strength != .press)

    let absWord = HybridNoteParser("Absolutely love dumbbells", days: days)
    let absProfile = HybridProfile(parts: absWord, mentions: absWord.mentions(in: moves), days: days, directive: CoachingDirective(), preferences: prefs)
    #expect(absProfile.strength != .trunk)

    // 3. "No kettlebells" narrows out Kettlebell without falsely narrowing to Dumbbell-only on blank-note swap,
    //    AND Build 19 (plannerVersion 5) drafts keep their coachingNote & safety constraints across upgrade.
    try await f.history.savePreferences(prefs)
    let calendar = WeeklyPlanner.calendar()
    let anchor = try #require(calendar.date(from: DateComponents(year: 2026, month: 11, day: 23, hour: 12)))
    let dates = WeeklyPlanner.days(containing: anchor).filter {
        prefs.weekdays[calendar.component(.weekday, from: $0)] != nil
    }
    let model = HybridTestModel()
    let index = BundledDemoIndex()

    let (noKBWeek, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor, index: index,
        weekNote: "No kettlebells this week"
    )
    // Simulate a Build 19 (plannerVersion 5) saved draft upgrading to Build 20 (plannerVersion 6).
    let legacyVersioned = noKBWeek.map { session in
        var copy = session
        copy.plannerVersion = 5
        return copy
    }
    #expect(try await f.history.replaceDrafts(legacyVersioned, expected: [:], preferences: prefs))

    let (upgraded, _) = try await f.agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor, index: index,
        weekNote: nil, seedSalt: "upgrade-v6"
    )
    for session in upgraded {
        #expect(session.coachingNote == "No kettlebells this week")
        #expect(!session.effectivePreferences.equipment.contains("Kettlebell"))
        // Non-Kettlebell equipment (TRX, Bike, Rower) must stay available rather than collapsing to Dumbbell-only.
        #expect(session.effectivePreferences.equipment.contains("TRX"))
        #expect(session.effectivePreferences.equipment.contains("Rower"))
    }
}
