import Foundation
import Testing
import WorkoutPlannerReference
@testable import WorkoutCore

private actor ScriptedIntentModel: ScriptedDirectiveProvider {
    let directive: String
    let intentError: Error?
    private(set) var capturedPrompts: [String] = []

    init(directive: String, intentError: Error? = nil) {
        self.directive = directive
        self.intentError = intentError
    }

    var usesStateAnnotatedScoring: Bool { true }

    func composeIntentDirective(_ prompt: String) async throws -> String {
        capturedPrompts.append(prompt)
        if let intentError { throw intentError }
        return directive
    }

    func searchAction(_ prompt: String) async throws -> String {
        if !prompt.contains("Round 1.") { return #"{"finish":true}"# }
        return #"{"search":{"Mon":"full body strength","Wed":"low impact hiit","Fri":"full body strength","Sun":"steady cardio"}}"#
    }

    func preferenceScore(_ prompt: String) async throws -> Float { 0 }
}

private func bundledCatalog() throws -> (CatalogRepository, CatalogManifest, [String: GenerationRule]) {
    let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appending(path: "WorkoutBuddy/Resources")
    let decoder = JSONDecoder()
    let manifest = try decoder.decode(CatalogManifest.self, from: Data(contentsOf: root.appending(path: "catalog_manifest.json")))
    let catalog = try CatalogRepository(url: root.appending(path: "exercise_catalog.sqlite"))
    let rules = try decoder.decode(GenerationRules.self, from: Data(contentsOf: root.appending(path: "generation_rules.json"))).byExerciseID
    return (catalog, manifest, rules)
}

@Test func coachingDirectiveFailsClosedOnEmptyOrMalformedJSON() {
    let days: Set<String> = ["Mon", "Wed", "Fri"]
    #expect(CoachingDirective.parse("{}", scheduledDays: days) == nil)
    #expect(CoachingDirective.parse(#"{"e":"auto"}"#, scheduledDays: days) == nil)
    #expect(CoachingDirective.parse(#"{"e":"auto","f":[],"g":"any","a":["bogus"],"h":"any","z":"any","d":{}}"#, scheduledDays: days) == nil)
    #expect(CoachingDirective.parse(#"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":" pedal","d":{}}"#, scheduledDays: days) == nil)
    #expect(CoachingDirective.parse(#"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{"Mon":"std"}}"#, scheduledDays: days) == nil)

    let valid = CoachingDirective.parse(
        #"{"e":"easier","f":["upper"],"g":"dumbbell","a":["knee-flexion","floor-work"],"h":"boxing","z":"any","d":{"Mon":"upper","Tue":"lower"}}"#,
        scheduledDays: days
    )
    #expect(valid != nil)
    #expect(valid?.effort == .easier)
    #expect(valid?.focus == [.upper])
    #expect(valid?.gear == .dumbbell)
    #expect(valid?.avoid == [.floorWork, .kneeFlexion])
    #expect(valid?.hiit == .boxing)
    #expect(valid?.dayFocus == ["Mon": .upper]) // Tue filtered out because not scheduled
}

@Test func bundledUnifiedRulesAndDecisionManifestAreValid() throws {
    let bank = try UnifiedRuleBank.bundled()
    #expect(bank.moves.count == 74)
    #expect(bank.moves.values.filter(\.hasDemo).count == 68)

    let decisionDir = WeeklyAssets.decisionDirectory
    let manifestData = try Data(contentsOf: decisionDir.appending(path: "manifest.json"))
    let json = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any]
    #expect(json?["role"] as? String == "coach_decision")
    #expect(json?["candidate"] as? String == "jointmix16-2")
    #expect(FileManager.default.fileExists(atPath: decisionDir.appending(path: "adapters.safetensors").path))
    #expect(FileManager.default.fileExists(atPath: decisionDir.appending(path: "adapter_config.json").path))
}

@Test func crossDayGearAndSafetyTagsEnforcedAcrossAllDaysAndWarmups() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules)
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "history.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit, 6: .strength, 1: .zone2]
    prefs.dayMinutes = [2: 30, 4: 20, 6: 30, 1: 30]
    prefs.weeklyMinutes = 110
    prefs.equipment = ["Bodyweight", "Dumbbell", "Kettlebell", "Mat", "Bike", "Rower"]
    prefs.lowImpactOnly = true
    prefs.includeWarmup = true
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let week = WeeklyPlanner.days(containing: anchor)
    let dates = week.filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }

    // 1. Exclusive dumbbell cap must keep Kettlebell, Bike, and Rower out of ALL days + warm-ups
    let dbModel = ScriptedIntentModel(directive: #"{"e":"harder","f":[],"g":"dumbbell","a":[],"h":"any","z":"any","d":{}}"#)
    let (dbSessions, dbDecision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: dbModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "Dumbbells only this week, make it harder"
    )
    #expect(dbDecision.usedDynamicComposer)
    #expect(dbSessions.count == 4)
    let allowedDB: Set<String> = ["Bodyweight", "Mat", "Dumbbell"]
    for session in dbSessions {
        for item in session.items {
            let eq = Set(bank.moves[item.exercise.id]?.requiredEquipment ?? item.exercise.equipment)
            #expect(allowedDB.isSuperset(of: eq), Comment(rawValue: "Disallowed gear on \(session.kind.rawValue) \(item.exercise.id): \(eq.sorted())"))
        }
        if session.kind != .zone2 {
            let warmup = try #require(session.warmup)
            #expect(warmup.steps.count == 6)
            for step in warmup.steps {
                let eq = Set(bank.moves[step.exercise.id]?.requiredEquipment ?? step.exercise.equipment)
                #expect(allowedDB.isSuperset(of: eq), Comment(rawValue: "Disallowed warmup gear on \(step.exercise.id): \(eq.sorted())"))
            }
        }
    }

    // 2. Bodyweight-only ("zero gear") + knee-flexion + floor-work enforced across Strength, HIIT, Zone 2, AND warm-ups
    let safeModel = ScriptedIntentModel(
        directive: #"{"e":"easier","f":[],"g":"bodyweight","a":["floor-work","knee-flexion"],"h":"boxing","z":"any","d":{}}"#
    )
    let (safeSessions, safeDecision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: safeModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "Zero gear, knees barking, stay off the floor, boxing HIIT"
    )
    #expect(safeDecision.usedDynamicComposer)
    let allowedBW: Set<String> = ["Bodyweight", "Mat"]
    let forbiddenTags: Set<String> = ["floor-work", "knee-flexion"]
    for session in safeSessions {
        for item in session.items {
            let m = try #require(bank.moves[item.exercise.id])
            #expect(allowedBW.isSuperset(of: m.requiredEquipment), Comment(rawValue: "Weighted leak on \(session.kind.rawValue) \(m.exerciseID)"))
            #expect(forbiddenTags.isDisjoint(with: m.exclusionTags), Comment(rawValue: "Tag leak on \(session.kind.rawValue) \(m.exerciseID): \(m.exclusionTags)"))
        }
        if session.kind != .zone2 {
            let warmup = try #require(session.warmup)
            #expect(warmup.steps.count == 6)
            for step in warmup.steps {
                let tags = Set(bank.moves[step.exercise.id]?.exclusionTags ?? [])
                let eq = Set(bank.moves[step.exercise.id]?.requiredEquipment ?? step.exercise.equipment)
                #expect(allowedBW.isSuperset(of: eq), Comment(rawValue: "Warmup gear leak: \(step.exercise.id)"))
                #expect(forbiddenTags.isDisjoint(with: tags), Comment(rawValue: "Warmup tag leak: \(step.exercise.id) \(tags)"))
            }
        }
    }
}

@Test func numericHistoryRespectsCompletedSingleSetVsPartialFailureAndSpareCapacity() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let calendar = WeeklyPlanner.calendar()
    let week2Anchor = Date(timeIntervalSince1970: 1795809600) // one week after 1795204800
    let week2Dates = WeeklyPlanner.days(containing: week2Anchor).filter {
        let wd = calendar.component(.weekday, from: $0)
        return wd == 2 || wd == 5
    }
    let week1Mon = calendar.date(byAdding: .day, value: -7, to: week2Dates[0])!
    let allExercises = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: ["goblet-squat", "push-up"]).map { ($0.id, $0) })
    let goblet = try #require(allExercises["goblet-squat"])
    let pushUp = try #require(allExercises["push-up"])

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 5: .strength]
    prefs.dayMinutes = [2: 30, 5: 30]
    prefs.weeklyMinutes = 60
    prefs.equipment = ["Bodyweight", "Dumbbell", "Kettlebell", "Mat"]
    prefs.lowImpactOnly = true

    func makeLog(completed: Bool, setsCount: Int, reps: Int, effort: Int) -> WorkoutLog {
        let leadItem = WorkoutItem(exercise: goblet, seconds: 420, instruction: "", prescribedSets: 4)
        let secondItem = WorkoutItem(exercise: pushUp, seconds: 420, instruction: "", prescribedSets: 3)
        let session = WorkoutSession(
            id: UUID(), createdAt: week1Mon, scheduledAt: week1Mon, kind: .strength,
            dayKey: WeeklyPlanner.dayKey(week1Mon, calendar: calendar),
            timeZoneID: calendar.timeZone.identifier,
            catalogVersion: manifest.catalogVersion, rulesVersion: manifest.rulesVersion,
            preferences: prefs, items: [leadItem, secondItem], warmupSeconds: 0, cooldownSeconds: 0,
            generationMethod: "Qwen composer · on device", rationale: "Test"
        )
        let leadSets = completed ? (0..<setsCount).map { _ in StrengthSet(reps: reps, weight: 16) } : []
        let leadActual = ExerciseActual(exerciseID: goblet.id, completed: completed, sets: leadSets)
        let secondActual = ExerciseActual(exerciseID: pushUp.id, completed: true, sets: [StrengthSet(reps: reps, weight: 0)])
        return WorkoutLog(session: session, finishedAt: week1Mon, actualMinutes: 30,
                          effort: effort, actuals: [leadActual, secondActual], rawNote: "", summary: "")
    }

    func runCase(log: WorkoutLog, directiveJSON: String) async throws -> [WorkoutSession] {
        let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temp) }
        let history = try HistoryRepository(url: temp.appending(path: "h.sqlite"))
        try await history.savePreferences(prefs)
        _ = try await history.replaceDrafts([log.session], expected: [:], preferences: prefs)
        try await history.saveWorkoutLog(log)
        let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)
        let model = ScriptedIntentModel(directive: directiveJSON)
        let (sessions, decision) = try await agent.generateWeek(
            dates: week2Dates, fixed: [], preferences: prefs, model: model, now: week2Anchor, index: RoutineIndex.shared
        )
        #expect(decision.usedDynamicComposer)
        return sessions
    }

    let autoDir = #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#
    let stdDir = #"{"e":"std","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#

    // 1. Single summary set with completed=true stays 14 sets (NOT deload) and keeps anchor
    let summarySessions = try await runCase(log: makeLog(completed: true, setsCount: 1, reps: 8, effort: 5), directiveJSON: autoDir)
    #expect(summarySessions[0].items.compactMap(\.prescribedSets).reduce(0, +) == 14)
    #expect(summarySessions[0].items.first?.exercise.id == "goblet-squat")

    // 2. Partial failure (completed=false) deloads to 13 sets
    let failSessions = try await runCase(log: makeLog(completed: false, setsCount: 1, reps: 6, effort: 8), directiveJSON: autoDir)
    #expect(failSessions[0].items.compactMap(\.prescribedSets).reduce(0, +) == 13)

    // 3. Spare capacity (completed=true, reps>=10, RPE<=5) steps up to 15 sets
    let spareSessions = try await runCase(log: makeLog(completed: true, setsCount: 4, reps: 12, effort: 4), directiveJSON: autoDir)
    #expect(spareSessions[0].items.compactMap(\.prescribedSets).reduce(0, +) == 15)

    // 4. Explicit e="std" overrides spare history and holds at 14 sets
    let holdSessions = try await runCase(log: makeLog(completed: true, setsCount: 4, reps: 12, effort: 4), directiveJSON: stdDir)
    #expect(holdSessions[0].items.compactMap(\.prescribedSets).reduce(0, +) == 14)
}

@Test func malformedDirectiveDoesNotSilentlyCoerceToAutoAndFallsBackCleanly() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "h.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 5: .strength]
    prefs.weeklyMinutes = 60
    prefs.equipment = ["Bodyweight", "Dumbbell", "Mat"]
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter {
        let wd = WeeklyPlanner.calendar().component(.weekday, from: $0)
        return wd == 2 || wd == 5
    }
    let badModel = ScriptedIntentModel(directive: "{}")
    let (sessions, decision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: badModel, now: anchor, index: RoutineIndex.shared
    )
    #expect(!decision.usedDynamicComposer)
    #expect(sessions.count == 2)
}

@Test func independentSafetyGuardrailProtectsWristsEvenIfModelMisclassifies() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled()
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "h.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit, 6: .strength]
    prefs.dayMinutes = [2: 30, 4: 20, 6: 30]
    prefs.weeklyMinutes = 80
    prefs.equipment = ["Bodyweight", "Dumbbell", "Mat"]
    prefs.lowImpactOnly = true
    prefs.includeWarmup = true
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }

    // Simulate a model misclassifying wrist pain as shoulder-elevation only
    let misclassified = ScriptedIntentModel(
        directive: #"{"e":"auto","f":[],"g":"any","a":["shoulder-elevation"],"h":"any","z":"any","d":{}}"#
    )
    let (sessions, decision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: misclassified, now: anchor,
        index: RoutineIndex.shared,
        weekNote: "Gripping weights is fine but my wrists can't take me leaning on them"
    )
    #expect(decision.usedDynamicComposer)
    for s in sessions {
        for item in s.items {
            #expect(!(bank.moves[item.exercise.id]?.exclusionTags.contains("wrist-loading") ?? false),
                    Comment(rawValue: "Wrist-loading leaked in workout: \(item.exercise.id)"))
        }
        let warmup = try #require(s.warmup)
        #expect(warmup.steps.count == 6)
        for step in warmup.steps {
            #expect(!(bank.moves[step.exercise.id]?.exclusionTags.contains("wrist-loading") ?? false),
                    Comment(rawValue: "Wrist-loading leaked in warmup: \(step.exercise.id)"))
        }
    }
}

@Test func safetyGuardrailAvoidsFalsePositivesAcrossMultiClausePositiveNotes() {
    #expect(SafetyRestrictionGuard.avoidTags(in: "Skip lunges, hit chest and shoulders hard") == [.lunge])
    #expect(SafetyRestrictionGuard.avoidTags(in: "Legs are sore, focus on shoulders") == [])
    #expect(SafetyRestrictionGuard.avoidTags(in: "No weights, build shoulders") == [])
    #expect(SafetyRestrictionGuard.avoidTags(in: "No gear, high knee marches") == [])
    #expect(SafetyRestrictionGuard.avoidTags(in: "Beginner friendly fitness. Hit shoulders") == [])
    #expect(SafetyRestrictionGuard.avoidTags(in: "Whatever coaches say, hit badass shoulders") == [])

    // True positives still trigger deterministically
    #expect(SafetyRestrictionGuard.avoidTags(in: "Gripping weights is fine but my wrists can't take me leaning on them") == [.wristLoading])
    #expect(SafetyRestrictionGuard.avoidTags(in: "My knees have been barking all week") == [.kneeFlexion])
    #expect(SafetyRestrictionGuard.avoidTags(in: "Right shoulder hurts, nothing overhead") == [.shoulderElevation])
    #expect(SafetyRestrictionGuard.avoidTags(in: "Stay off the floor and skip lunges") == [.floorWork, .lunge])
}

@Test func customizeResizeAndWarmupTogglePreserveSessionConstraints() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled()
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "history.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit]
    prefs.dayMinutes = [2: 30, 4: 20]
    prefs.weeklyMinutes = 50
    prefs.equipment = ["Bodyweight", "Dumbbell", "Kettlebell", "Mat", "Bike"]
    prefs.lowImpactOnly = true
    prefs.includeWarmup = true
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }

    let model = ScriptedIntentModel(
        directive: #"{"e":"easier","f":[],"g":"bodyweight","a":["knee-flexion","floor-work","lunge"],"h":"any","z":"any","d":{}}"#
    )
    let (sessions, decision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor,
        index: RoutineIndex.shared, weekNote: "Hotel room, no gear, knees hurt, stay standing, skip lunges"
    )
    #expect(decision.usedDynamicComposer)
    #expect(try await history.replaceDrafts(sessions, expected: [:], preferences: prefs))

    let strengthDraft = try #require(sessions.first { $0.kind == .strength })
    #expect(strengthDraft.preferences == prefs)
    #expect(strengthDraft.constraints != nil)

    // Resize 30m -> 45m (forces DayPlan.extend) and toggle warm-up off then back on: restrictions must hold!
    let resized = try await agent.customize(strengthDraft, minutes: 45)
    let noWarmup = try await agent.customize(resized, includeWarmup: false)
    let rewarmed = try await agent.customize(noWarmup, includeWarmup: true)

    let allowedBW: Set<String> = ["Bodyweight", "Mat"]
    let forbidden: Set<String> = ["knee-flexion", "floor-work"]
    #expect(rewarmed.items.count >= 4)
    for item in rewarmed.items {
        let m = bank.moves[item.exercise.id]
        let eq = Set(m?.requiredEquipment ?? item.exercise.equipment)
        let tags = Set(m?.exclusionTags ?? [])
        #expect(allowedBW.isSuperset(of: eq), Comment(rawValue: "Resize gear leak: \(item.exercise.id) \(eq)"))
        #expect(forbidden.isDisjoint(with: tags), Comment(rawValue: "Resize tag leak: \(item.exercise.id) \(tags)"))
        #expect(m?.pattern != "lunge", Comment(rawValue: "Resize lunge leak: \(item.exercise.id)"))
    }
    let warmup = try #require(rewarmed.warmup)
    #expect(warmup.steps.count == 6)
    for step in warmup.steps {
        let m = bank.moves[step.exercise.id]
        let eq = Set(m?.requiredEquipment ?? step.exercise.equipment)
        let tags = Set(m?.exclusionTags ?? [])
        #expect(allowedBW.isSuperset(of: eq), Comment(rawValue: "Rewarm gear leak: \(step.exercise.id) \(eq)"))
        #expect(forbidden.isDisjoint(with: tags), Comment(rawValue: "Rewarm tag leak: \(step.exercise.id) \(tags)"))
        #expect(m?.pattern != "lunge", Comment(rawValue: "Rewarm lunge leak: \(step.exercise.id)"))
    }
}

@Test func intentTimeoutFallsBackCleanlyAndRebuildRotatesMoves() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "history.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 7: .zone2]
    prefs.dayMinutes = [2: 30, 7: 30]
    prefs.weeklyMinutes = 60
    prefs.equipment = ["Bodyweight", "Dumbbell", "Mat", "Bike", "Rower"]
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }

    // 1. Timeout on intent generation falls back to vetted weekly planner rather than aborting the week.
    let timeoutModel = ScriptedIntentModel(directive: "", intentError: WorkoutError.modelTimedOut)
    let (fallbackSessions, fallbackDecision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: timeoutModel, now: anchor, index: RoutineIndex.shared
    )
    #expect(!fallbackDecision.usedDynamicComposer)
    #expect(fallbackSessions.count == 2)

    // 2. Rebuilding with seedSalt + saved draft rotates moves on Strength and Zone 2.
    let autoModel = ScriptedIntentModel(directive: #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#)
    let (firstSessions, _) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: autoModel, now: anchor, index: RoutineIndex.shared
    )
    #expect(try await history.replaceDrafts(firstSessions, expected: [:], preferences: prefs))
    let (swappedSessions, swapDecision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: autoModel, now: anchor,
        index: RoutineIndex.shared, avoidRoutineIDs: Set(firstSessions.compactMap(\.sourceRoutineID)), seedSalt: "r1"
    )
    #expect(swapDecision.usedDynamicComposer)
    #expect(swappedSessions[0].items.map(\.exercise.id) != firstSessions[0].items.map(\.exercise.id))
    #expect(swappedSessions[1].items.map(\.exercise.id) != firstSessions[1].items.map(\.exercise.id))
}

@Test func decliningRepsDoNotTriggerHarderProgression() throws {
    let calendar = WeeklyPlanner.calendar()
    let week2 = Date(timeIntervalSince1970: 1795809600)
    let week1Mon = calendar.date(byAdding: .day, value: -7, to: WeeklyPlanner.days(containing: week2)[0])!
    let ex = Exercise(id: "goblet-squat", name: "Goblet Squat", description: "", imageURL: URL(string: "https://example.com/goblet.png")!, imageAlt: "", equipment: ["Dumbbell"])
    let item = WorkoutItem(exercise: ex, seconds: 420, instruction: "", prescribedSets: 4)
    let session = WorkoutSession(
        id: UUID(), createdAt: week1Mon, scheduledAt: week1Mon, kind: .strength,
        dayKey: WeeklyPlanner.dayKey(week1Mon, calendar: calendar), timeZoneID: calendar.timeZone.identifier,
        catalogVersion: "1", rulesVersion: "1", preferences: TrainingPreferences(), items: [item],
        warmupSeconds: 0, cooldownSeconds: 0, generationMethod: "test", rationale: "test"
    )
    let actual = ExerciseActual(exerciseID: ex.id, completed: true, sets: [
        StrengthSet(reps: 12, weight: 16), StrengthSet(reps: 7, weight: 16),
        StrengthSet(reps: 6, weight: 16), StrengthSet(reps: 5, weight: 16),
    ])
    let log = WorkoutLog(session: session, finishedAt: week1Mon, actualMinutes: 30, effort: 5, actuals: [actual], rawNote: "", summary: "")
    let signals = HistorySignals.extract(from: [log], beforeWeekOf: week2, calendar: calendar)
    #expect(signals.historyEffort == CoachingDirective.Effort.std)
}

@Test func nonemptyRequestFailsClosedOnTimeoutMalformedOrImpossibleComposition() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "history.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit]
    prefs.dayMinutes = [2: 30, 4: 20]
    prefs.weeklyMinutes = 50
    prefs.equipment = ["Bodyweight", "Dumbbell", "Mat", "Bike"]
    prefs.includeWarmup = true
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }

    // 1. Forced timeout on non-empty wrist/zero-gear note MUST fail closed (never fall back to unconstrained RoutineIndex).
    let timeoutModel = ScriptedIntentModel(directive: "", intentError: WorkoutError.modelTimedOut)
    var timedOut = false
    do {
        _ = try await agent.generateWeek(
            dates: dates, fixed: [], preferences: prefs, model: timeoutModel, now: anchor,
            index: RoutineIndex.shared, weekNote: "My wrists hurt and I have zero gear"
        )
    } catch WorkoutError.modelTimedOut {
        timedOut = true
    }
    #expect(timedOut)

    // 2. Malformed directive on non-empty request MUST fail closed (invalidProposal).
    let badModel = ScriptedIntentModel(directive: "{}")
    var rejectedBad = false
    do {
        _ = try await agent.generateWeek(
            dates: dates, fixed: [], preferences: prefs, model: badModel, now: anchor,
            index: RoutineIndex.shared, weekNote: "Hotel room, zero gear"
        )
    } catch WorkoutError.invalidProposal {
        rejectedBad = true
    }
    #expect(rejectedBad)

    // 3. Impossible composition on non-empty request MUST fail closed (noCandidates).
    var impossiblePrefs = prefs
    impossiblePrefs.excludedExerciseIDs = try await catalog.allIDs()
    let okModel = ScriptedIntentModel(directive: #"{"e":"easier","f":[],"g":"bodyweight","a":["wrist-loading"],"h":"any","z":"any","d":{}}"#)
    var rejectedImpossible = false
    do {
        _ = try await agent.generateWeek(
            dates: dates, fixed: [], preferences: impossiblePrefs, model: okModel, now: anchor,
            index: RoutineIndex.shared, weekNote: "No wrists, bodyweight only"
        )
    } catch WorkoutError.noCandidates {
        rejectedImpossible = true
    }
    #expect(rejectedImpossible)
}

@Test func blankNoteSwapWorkoutPreservesPriorSessionConstraints() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules)
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "history.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit, 6: .strength]
    prefs.dayMinutes = [2: 30, 4: 20, 6: 30]
    prefs.weeklyMinutes = 80
    prefs.equipment = ["Bodyweight", "Dumbbell", "Kettlebell", "Mat", "Bike"]
    prefs.lowImpactOnly = true
    prefs.includeWarmup = true
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }

    // Initial week with wrist-loading + bodyweight-only restrictions
    let restrictedModel = ScriptedIntentModel(
        directive: #"{"e":"easier","f":[],"g":"bodyweight","a":["wrist-loading"],"h":"any","z":"any","d":{}}"#
    )
    let (initial, _) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: restrictedModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "Zero gear and my wrists can't take leaning on them"
    )
    #expect(try await history.replaceDrafts(initial, expected: [:], preferences: prefs))

    // Blank-note Swap workout: model returns unconstrained auto/any/[] because note is blank,
    // yet prior wrist-loading + bodyweight constraints MUST carry over to both workouts AND warm-ups!
    let neutralModel = ScriptedIntentModel(
        directive: #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#
    )
    let (swapped, decision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: neutralModel, now: anchor,
        index: RoutineIndex.shared, avoidRoutineIDs: Set(initial.compactMap(\.sourceRoutineID)),
        weekNote: nil, seedSalt: "r1"
    )
    #expect(decision.usedDynamicComposer)
    let allowedBW: Set<String> = ["Bodyweight", "Mat"]
    for s in swapped {
        #expect(s.constraints?.excludedTags.contains("wrist-loading") == true)
        #expect(s.constraints?.allowedEquipment == allowedBW)
        for item in s.items {
            let m = try #require(bank.moves[item.exercise.id])
            #expect(!m.exclusionTags.contains("wrist-loading"), Comment(rawValue: "Wrist leak after blank swap: \(m.exerciseID)"))
            #expect(allowedBW.isSuperset(of: m.requiredEquipment), Comment(rawValue: "Gear leak after blank swap: \(m.exerciseID)"))
        }
        let warmup = try #require(s.warmup)
        #expect(warmup.steps.count == 6)
        for step in warmup.steps {
            let tags = Set(bank.moves[step.exercise.id]?.exclusionTags ?? [])
            let eq = Set(bank.moves[step.exercise.id]?.requiredEquipment ?? step.exercise.equipment)
            #expect(!tags.contains("wrist-loading"), Comment(rawValue: "Warmup wrist leak after blank swap: \(step.exercise.id)"))
            #expect(allowedBW.isSuperset(of: eq), Comment(rawValue: "Warmup gear leak after blank swap: \(step.exercise.id)"))
        }
    }
}

@Test func augmentedRuleBankExpandsBreadthAndKeepsHIITCoherent() throws {
    let (_, _, rules) = try bundledCatalog()
    let base = try UnifiedRuleBank.bundled()
    let expanded = base.augmented(with: rules)
    #expect(expanded.moves.count > 200)
    // Curated warm-up-only rules must never leak into main workout pools
    #expect(expanded.moves["cat-camel"] == nil)
    // Slow bench presses and isolation curls promoted from generation_rules must stay out of HIIT
    if let incline = expanded.moves["incline-dumbbell-bench-press"] {
        #expect(incline.kinds.contains(.strength))
        #expect(!incline.kinds.contains(.hiit))
    }
    if let trxCurl = expanded.moves["trx-biceps-curl"] {
        #expect(trxCurl.kinds.contains(.strength))
        #expect(!trxCurl.kinds.contains(.hiit))
    }
    // 3D demo surface/prop invariants must propagate to promoted moves
    if let kneelingTri = expanded.moves["overhead-triceps-extension"] {
        #expect(kneelingTri.exclusionTags.contains("floor-work"))
        #expect(kneelingTri.exclusionTags.contains("kneeling"))
        #expect(kneelingTri.exclusionTags.contains("knee-flexion"))
    }
    if let rearFly = expanded.moves["rear-delt-fly"] {
        #expect(rearFly.requiredEquipment.contains("Bench"))
    }
    if let medTwist = expanded.moves["russian-twist"] {
        #expect(medTwist.requiredEquipment.contains("Medicine Ball"))
    }
    if let splitLunge = expanded.moves["split-lunge"] {
        #expect(splitLunge.requiredEquipment.contains("Dumbbell"))
    }
    // High-impact plyometric squats must never be eligible for Strength
    var openPrefs = TrainingPreferences()
    openPrefs.lowImpactOnly = false
    openPrefs.equipment = ["Bodyweight", "Mat", "Dumbbell", "Kettlebell", "Bench", "TRX", "Medicine Ball"]
    let strengthPool = expanded.eligible(kind: .strength, preferences: openPrefs, directive: CoachingDirective())
    #expect(strengthPool.allSatisfy { $0.impact != "high" })
}

@Test func expandedPlannerRespectsTheDisplayedVariation() throws {
    let (_, _, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules)
    let installed = WorkoutDemos(ExerciseMotion.library.filter { $0.key == "frog-jump" || $0.value.warmupOnly })
    let starter = try UnifiedRuleBank.bundled().augmented(with: rules, demos: installed)
    #expect(starter.moves["frog-jump"] != nil)
    #expect(starter.moves["push-press"] == nil)
    let push = try #require(bank.moves["push-press"])
    let slam = try #require(bank.moves["medicine-ball-slam"])
    let seated = try #require(bank.moves["dumbbell-triceps-extension"])
    #expect(push.requiredEquipment == ["Dumbbell"])
    #expect(slam.requiredEquipment == ["Slam Ball"])
    #expect(Set(seated.requiredEquipment) == ["Dumbbell", "Chair"])

    var prefs = TrainingPreferences()
    prefs.equipment = Set(EquipmentParser.options)
    prefs.lowImpactOnly = false
    let frog = try #require(bank.moves["frog-jump"])
    let curl = try #require(bank.moves["concentration-curl"])
    #expect(bank.isMoveEligible(frog, kind: .hiit, preferences: prefs, directive: CoachingDirective()))
    #expect(!bank.isMoveEligible(frog, kind: .hiit, preferences: prefs, directive: CoachingDirective(avoid: [.floorWork])))
    #expect(!bank.isMoveEligible(frog, kind: .hiit, preferences: prefs, directive: CoachingDirective(avoid: [.wristLoading])))
    #expect(bank.isMoveEligible(curl, kind: .strength, preferences: prefs, directive: CoachingDirective()))
    #expect(!bank.isMoveEligible(curl, kind: .strength, preferences: prefs, directive: CoachingDirective(avoid: [.kneeFlexion])))
}

@Test func coachingDirectiveEnrichedHandlesQuietEmphasisGearAndPruning() throws {
    let owned: Set<String> = ["Bodyweight", "Mat", "Dumbbell", "Bench", "TRX", "Medicine Ball", "Bike", "Rower"]

    let misfiredQuiet = CoachingDirective(hiit: .athletic)
        .mergingIndependentSafety(from: "Quiet apartment workout, no jumping")
        .enriched(from: "Quiet apartment workout, no jumping", ownedEquipment: owned)
    #expect(misfiredQuiet.lowImpact)
    #expect(misfiredQuiet.hiit == .any)
    #expect(misfiredQuiet.sessionConstraints(for: .hiit)?.lowImpact == true)

    let spurious = CoachingDirective(zone2: .row, dayFocus: ["Mon": .upper, "Fri": .lower])
        .enriched(from: "Make Sunday cardio steady rowing", ownedEquipment: owned)
    #expect(spurious.dayFocus.isEmpty)
    let realSplit = CoachingDirective(dayFocus: ["Mon": .upper, "Fri": .lower])
        .enriched(from: "Monday upper body, Friday lower body", ownedEquipment: owned)
    #expect(realSplit.dayFocus == ["Mon": .upper, "Fri": .lower])

    let harder = CoachingDirective(effort: .harder, focus: [.push])
        .enriched(from: "Push me harder on strength this week", ownedEquipment: owned)
    #expect(harder.focus.isEmpty)

    let arms = CoachingDirective().enriched(from: "Hit arms and shoulders hard — curls and lateral raises", ownedEquipment: owned)
    #expect(arms.focus.contains(.upper))
    #expect(arms.emphasis.contains(.armsShoulders))

    let glutes = CoachingDirective(focus: [.lower]).enriched(from: "Focus on glutes, hamstrings, and hip hinges", ownedEquipment: owned)
    #expect(glutes.emphasis.contains(.glutesHinge))

    let benchDB = CoachingDirective(focus: [.upper], gear: .dumbbell)
        .enriched(from: "Use my bench and dumbbells for upper body", ownedEquipment: owned)
    #expect(benchDB.preferredEquipment.contains("Bench"))
    #expect(benchDB.exclusiveAllowedGear(for: .strength)?.contains("Bench") == true)

    // Plural weekdays preserved; negated multi-gear does not boost kettlebells
    let pluralSplit = CoachingDirective(dayFocus: ["Mon": .upper, "Fri": .lower])
        .enriched(from: "Mondays upper body, Fridays lower body", ownedEquipment: owned)
    #expect(pluralSplit.dayFocus == ["Mon": .upper, "Fri": .lower])

    let negatedGear = CoachingDirective()
        .enriched(from: "No dumbbells or kettlebells this week", ownedEquipment: owned.union(["Kettlebell"]))
    #expect(!negatedGear.preferredEquipment.contains("Dumbbell"))
    #expect(!negatedGear.preferredEquipment.contains("Kettlebell"))

    // Bodyweight + Bench prior constraint preserves bodyweight cap on blank-note swap
    let bwBench = CoachingDirective(gear: .bodyweight, preferredEquipment: ["Bench"])
    let overlay = try #require(bwBench.sessionConstraints(for: .strength))
    let mergedBW = CoachingDirective().mergingPriorConstraints(overlay)
    #expect(mergedBW.gear == .bodyweight)
    #expect(mergedBW.preferredEquipment.contains("Bench"))

    // Long standing preference does not truncate week note in IntentPrompt.render
    let longStanding = String(repeating: "Upper body dumbbell strength ", count: 8)
    let rendered = IntentPrompt.render(
        request: longStanding,
        weekNote: "My wrists hurt, no floor work",
        equipment: owned,
        lowImpact: false,
        days: [SearchDay("Mon", .strength, 30)]
    )
    #expect(rendered.contains("My wrists hurt, no floor work"))
}

@Test func quietApartmentNoteBlocksHighImpactInWorkoutsAndWarmupsAndPersists() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules)
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "quiet.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit]
    prefs.dayMinutes = [2: 30, 4: 20]
    prefs.weeklyMinutes = 50
    prefs.equipment = ["Bodyweight", "Dumbbell", "Mat"]
    prefs.lowImpactOnly = false
    prefs.includeWarmup = true
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }
    let model = ScriptedIntentModel(directive: #"{"e":"auto","f":[],"g":"any","a":[],"h":"athletic","z":"any","d":{}}"#)
    let (sessions, _) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor,
        index: RoutineIndex.shared, weekNote: "Quiet apartment workout, no jumping or loud landings"
    )
    for s in sessions {
        #expect(s.constraints?.lowImpact == true)
        #expect(s.effectivePreferences.lowImpactOnly)
        for item in s.items {
            #expect(bank.moves[item.exercise.id]?.impact != "high", Comment(rawValue: "High impact workout leak: \(item.exercise.id)"))
        }
        for step in s.warmup?.steps ?? [] {
            #expect(bank.moves[step.exercise.id]?.impact != "high", Comment(rawValue: "High impact warmup leak: \(step.exercise.id)"))
        }
    }
}

@Test func singleDayRefreshCarriesCoachingNoteAvoidsPingPongAndExplicitEmptyNoteClearsIt() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules)
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "refresh.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 1: .zone2]
    prefs.dayMinutes = [2: 30, 1: 30]
    prefs.weeklyMinutes = 60
    prefs.equipment = ["Bodyweight", "Dumbbell", "Kettlebell", "Mat", "Bike", "Rower", "Air Bike"]
    prefs.lowImpactOnly = false
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let week = WeeklyPlanner.days(containing: anchor)
    let mon = week[0]
    let sun = week[6]

    let upperModel = ScriptedIntentModel(directive: #"{"e":"auto","f":["upper"],"g":"any","a":[],"h":"any","z":"any","d":{}}"#)
    let (initial, _) = try await agent.generateWeek(
        dates: [mon, sun], fixed: [], preferences: prefs, model: upperModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "Focus on upper body strength"
    )
    #expect(try await history.replaceDrafts(initial, expected: [:], preferences: prefs))
    var currentByDay = Dictionary(uniqueKeysWithValues: initial.map { ($0.dayKey, $0) })

    let monKey = WeeklyPlanner.dayKey(mon)
    let sunKey = WeeklyPlanner.dayKey(sun)
    let (monRefreshed, _) = try await agent.generateWeek(
        dates: [mon], fixed: [currentByDay[sunKey]!], preferences: prefs, model: upperModel, now: anchor,
        index: RoutineIndex.shared, weekNote: nil, seedSalt: "r1",
        priorAvoidMoveIDs: [monKey: Set(currentByDay[monKey]!.items.map(\.exercise.id))]
    )
    #expect(monRefreshed[0].coachingNote == "Focus on upper body strength")
    let prompts = await upperModel.capturedPrompts
    #expect(prompts.last?.contains("Focus on upper body strength") == true)
    let upperCount = monRefreshed[0].items.filter { bank.moves[$0.exercise.id]?.focus.contains("upper-body") == true }.count
    #expect(upperCount >= 3)

    let neutralModel = ScriptedIntentModel(directive: #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#)
    let (cleared, _) = try await agent.generateWeek(
        dates: [mon, sun], fixed: [], preferences: prefs, model: neutralModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "", seedSalt: "r2"
    )
    #expect(cleared.allSatisfy { $0.coachingNote == nil })

    #expect(try await history.replaceDrafts(cleared, expected: currentByDay, preferences: prefs))
    currentByDay = Dictionary(uniqueKeysWithValues: cleared.map { ($0.dayKey, $0) })
    var seenZ2: [String] = [currentByDay[sunKey]!.items[0].exercise.id]
    var z2Prior: Set<String> = Set(seenZ2)
    for r in 1...5 {
        let (nextSun, _) = try await agent.generateWeek(
            dates: [sun], fixed: [currentByDay[monKey]!], preferences: prefs, model: neutralModel, now: anchor,
            index: RoutineIndex.shared, weekNote: nil, seedSalt: "z\(r)",
            priorAvoidMoveIDs: [sunKey: z2Prior]
        )
        #expect(try await history.replaceDrafts(nextSun, expected: currentByDay, preferences: prefs, fixed: [monKey: currentByDay[monKey]!.id]))
        currentByDay[sunKey] = nextSun[0]
        let id = nextSun[0].items[0].exercise.id
        seenZ2.append(id)
        z2Prior.insert(id)
    }
    #expect(Set(seenZ2).count >= 5, Comment(rawValue: "Zone 2 failed to rotate broadly: \(seenZ2)"))
}

@Test func standingSettingsContextDrivesPlansAndSurvivesBlankRebuild() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let bank = try UnifiedRuleBank.bundled().augmented(with: rules)
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "standing.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength, 4: .hiit, 1: .zone2]
    prefs.dayMinutes = [2: 30, 4: 20, 1: 30]
    prefs.weeklyMinutes = 80
    prefs.equipment = ["Bodyweight", "Dumbbell", "Bench", "Mat", "Rower"]
    prefs.lowImpactOnly = false
    prefs.context = "Upper body with bench and dumbbells, quiet HIIT, rowing on Sundays"
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }
    let model = ScriptedIntentModel(directive: #"{"e":"auto","f":["upper"],"g":"dumbbell","a":[],"h":"any","z":"row","d":{}}"#)

    let (sessions, decision) = try await agent.generateWeek(
        dates: dates, fixed: [], preferences: prefs, model: model, now: anchor,
        index: RoutineIndex.shared, weekNote: ""
    )
    #expect(decision.usedDynamicComposer)
    let prompts = await model.capturedPrompts
    #expect(prompts.last?.contains("Upper body with bench and dumbbells") == true)
    let str = try #require(sessions.first { $0.kind == .strength })
    let hiit = try #require(sessions.first { $0.kind == .hiit })
    let z2 = try #require(sessions.first { $0.kind == .zone2 })
    #expect(str.items.contains { (bank.moves[$0.exercise.id]?.requiredEquipment ?? []).contains("Bench") })
    #expect(hiit.items.allSatisfy { bank.moves[$0.exercise.id]?.impact != "high" })
    #expect(z2.items.map(\.exercise.id) == ["rowing"])

    // Refreshing an explicit rowing Zone 2 day MUST stay on rowing rather than drifting to another machine
    #expect(try await history.replaceDrafts(sessions, expected: [:], preferences: prefs))
    let sunDate = try #require(dates.first { WeeklyPlanner.calendar().component(.weekday, from: $0) == 1 })
    let sunKey = WeeklyPlanner.dayKey(sunDate)
    let fixed = sessions.filter { $0.dayKey != sunKey }
    let (z2Refreshed, _) = try await agent.generateWeek(
        dates: [sunDate], fixed: fixed, preferences: prefs, model: model, now: anchor,
        index: RoutineIndex.shared, weekNote: nil, seedSalt: "r1",
        priorAvoidMoveIDs: [sunKey: ["rowing"]]
    )
    #expect(z2Refreshed[0].items.map(\.exercise.id) == ["rowing"])
}

@Test func explicitBlankRebuildClearsStickyStrengthEffortAndDoesNotFuseClauses() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "sticky.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.weekdays = [2: .strength]
    prefs.dayMinutes = [2: 30]
    prefs.weeklyMinutes = 30
    prefs.equipment = ["Bodyweight", "Dumbbell", "Mat"]
    prefs.context = "Upper body shoulders"
    try await history.savePreferences(prefs)

    let anchor = Date(timeIntervalSince1970: 1795204800)
    let mon = WeeklyPlanner.days(containing: anchor)[0]

    // Build harder week with "No floor work" — must NOT fuse "shoulders" + "no" into shoulder-elevation!
    let harderModel = ScriptedIntentModel(directive: #"{"e":"harder","f":["upper"],"g":"any","a":["floor-work"],"h":"any","z":"any","d":{}}"#)
    let (hard, _) = try await agent.generateWeek(
        dates: [mon], fixed: [], preferences: prefs, model: harderModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "No floor work, harder strength"
    )
    #expect(hard[0].strengthEffort == .harder)
    #expect(hard[0].constraints?.excludedTags.contains("floor-work") == true)
    #expect(hard[0].constraints?.excludedTags.contains("shoulder-elevation") != true)
    #expect(try await history.replaceDrafts(hard, expected: [:], preferences: prefs))

    // Explicit blank Rebuild Week (`weekNote: ""`) MUST clear sticky `.harder` strengthEffort
    let autoModel = ScriptedIntentModel(directive: #"{"e":"auto","f":["upper"],"g":"any","a":[],"h":"any","z":"any","d":{}}"#)
    let (reset, _) = try await agent.generateWeek(
        dates: [mon], fixed: [], preferences: prefs, model: autoModel, now: anchor,
        index: RoutineIndex.shared, weekNote: "", seedSalt: "r1"
    )
    #expect(reset[0].strengthEffort == nil)
    #expect(reset[0].coachingNote == nil)
}

@Test func intentPromptFiltersToCoreModelGearAndAugmentedBankMaps1274DemoProps() throws {
    let all19: Set<String> = [
        "Bodyweight", "Mat", "Dumbbell", "Kettlebell", "Bench", "TRX",
        "Medicine Ball", "Slam Ball", "Battle Ropes", "Resistance Band",
        "Barbell", "Box / Step", "Jump Rope", "Pull-up Bar", "Wall",
        "Chair", "Bike", "Rower", "Air Bike"
    ]
    let rendered = IntentPrompt.render(
        request: "Balanced",
        weekNote: "Steady cycling on my bike for Zone 2",
        equipment: all19,
        lowImpact: false,
        days: [SearchDay("Mon", .strength, 30), SearchDay("Sun", .zone2, 30)]
    )
    #expect(rendered.contains("Gear: Air Bike,Bike,Bodyweight,Dumbbell,Kettlebell,Mat,Rower |"))
    #expect(!rendered.contains("Battle Ropes"))
    #expect(!rendered.contains("Box / Step"))

    let nonCoreOnly = IntentPrompt.render(
        request: "Balanced",
        weekNote: "Use my battle ropes",
        equipment: ["Battle Ropes", "TRX"],
        lowImpact: false,
        days: [SearchDay("Wed", .hiit, 20)]
    )
    #expect(nonCoreOnly.contains("Gear: Bodyweight |"))

    let (_, _, rules) = try bundledCatalog()
    let augmented = try UnifiedRuleBank.bundled().augmented(with: rules)
    #expect(augmented.moves.count >= 900)
    // Verify 3D-rig prop/surface mismatches are reflected in requiredEquipment
    #expect(try #require(augmented.moves["squat-to-leg-abduction"]).requiredEquipment.contains("Resistance Band"))
    #expect(try #require(augmented.moves["butterfly-bridge"]).requiredEquipment.contains("Resistance Band"))
    #expect(try #require(augmented.moves["bridge"]).requiredEquipment.contains("TRX"))
    #expect(try #require(augmented.moves["glute-bridge-wide-bridge"]).requiredEquipment.contains("Dumbbell"))
    #expect(try #require(augmented.moves["chest-pass"]).requiredEquipment.contains("Wall"))
    #expect(try #require(augmented.moves["ab-curl"]).requiredEquipment.contains("Dumbbell"))
    #expect(try #require(augmented.moves["barbell-back-squat"]).requiredEquipment.contains("Barbell"))
}

@Test func durationSliderExtendUsesExpandedDemoBankVariesAcrossDaysAndRespectsConstraints() async throws {
    let (catalog, manifest, rules) = try bundledCatalog()
    let demos = WorkoutDemos.bundled
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }
    let history = try HistoryRepository(url: temp.appending(path: "slider.sqlite"))
    let agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rules)

    var prefs = TrainingPreferences()
    prefs.equipment = ["Bodyweight", "Mat", "Dumbbell", "Kettlebell", "Bench", "TRX", "Battle Ropes", "Resistance Band"]
    prefs.weekdays = [2: .strength, 4: .hiit]
    prefs.dayMinutes = [2: 30, 4: 20]
    prefs.weeklyMinutes = 50
    try await history.savePreferences(prefs)

    let baseIDs = ["bodyweight-squat", "push-up", "bent-over-row", "bird-dog"]
    let baseEx = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: Set(baseIDs)).map { ($0.id, $0) })
    let anchor = Date(timeIntervalSince1970: 1795204800)

    // 1. Extending 30m -> 45m -> 60m across 6 distinct days must vary beyond a fixed prefix, stay 100% 3D, and keep move #5 stable.
    var addedStrength = Set<String>()
    for offset in 0..<6 {
        let dayDate = anchor.addingTimeInterval(Double(offset) * 86400)
        var draft = WorkoutAgent.render(
            manifest: manifest, date: dayDate, preferences: prefs, now: dayDate,
            kind: .strength, minutes: 30,
            movements: try baseIDs.map { (try #require(baseEx[$0]), "") },
            method: "test", reason: "Full-body strength"
        )
        draft.plannerVersion = WeeklyComposer.search.plannerVersion
        try await history.saveDraft(draft)
        let mid = try await agent.customize(draft, minutes: 45, demos: demos)
        #expect(mid.items.count == 5)
        let addedMid = try #require(mid.items.map(\.exercise.id).first { !baseIDs.contains($0) })
        let full = try await agent.customize(mid, minutes: 60, demos: demos)
        #expect(full.items.count == 6)
        #expect(full.items.map(\.exercise.id).contains(addedMid))
        #expect(full.items.last?.exercise.id == "bird-dog")
        for item in full.items {
            #expect(demos.tracks[item.exercise.id] != nil, Comment(rawValue: "Missing 3D demo: \(item.exercise.id)"))
            if !baseIDs.contains(item.exercise.id) {
                addedStrength.insert(item.exercise.id)
            }
        }
    }
    #expect(addedStrength.count >= 6, Comment(rawValue: "Expected varied Strength extensions across 6 days, got \(addedStrength)"))

    // 2. Coaching note equipment preference ("Use my TRX") boosts TRX demo-backed moves on extension.
    let trxDate = anchor.addingTimeInterval(10 * 86400)
    var trxDraft = WorkoutAgent.render(
        manifest: manifest, date: trxDate, preferences: prefs, now: trxDate,
        kind: .strength, minutes: 30,
        movements: try baseIDs.map { (try #require(baseEx[$0]), "") },
        method: "test", reason: "Full-body strength"
    )
    trxDraft.coachingNote = "Use my TRX straps"
    trxDraft.plannerVersion = WeeklyComposer.search.plannerVersion
    try await history.saveDraft(trxDraft)
    let trxExtended = try await agent.customize(trxDraft, minutes: 60, demos: demos)
    let trxAdded = trxExtended.items.filter { !baseIDs.contains($0.exercise.id) }
    #expect(trxAdded.contains { $0.exercise.equipment.contains("TRX") })

    // 3. Low-impact + no-floor SessionConstraints strictly filter HIIT slider extensions (20m -> 40m).
    let hiitBaseIDs = ["step-touch", "punch", "high-knee-march", "cross-punch", "step-jack", "squat-to-overhead-reach"]
    let hiitBaseEx = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: Set(hiitBaseIDs)).map { ($0.id, $0) })
    let hiitDate = anchor.addingTimeInterval(12 * 86400)
    var hiitDraft = WorkoutAgent.render(
        manifest: manifest, date: hiitDate, preferences: prefs, now: hiitDate,
        kind: .hiit, minutes: 20,
        movements: try hiitBaseIDs.map { (try #require(hiitBaseEx[$0]), "") },
        method: "test", reason: "Standing intervals"
    )
    hiitDraft.constraints = SessionConstraints(excludedTags: ["floor-work"], allowedEquipment: nil, excludingLunges: false, lowImpact: true)
    hiitDraft.plannerVersion = WeeklyComposer.search.plannerVersion
    try await history.saveDraft(hiitDraft)
    let hiitExtended = try await agent.customize(hiitDraft, minutes: 40, demos: demos)
    #expect(hiitExtended.items.count == 8)
    for item in hiitExtended.items {
        let track = try #require(demos.tracks[item.exercise.id])
        #expect(!track.exclusionTags.contains("floor-work"), Comment(rawValue: "Floor leak in HIIT slider: \(item.exercise.id)"))
        #expect(!track.exclusionTags.contains("impact"), Comment(rawValue: "Airborne leak in HIIT slider: \(item.exercise.id)"))
    }
}

@Test func bundledGenerationRulesUnlockAllDemoMovesEvenOverLegacy20RulePin() async throws {
    let (catalog, _, _) = try bundledCatalog()
    let bundled = try GenerationRules.bundled()
    #expect(bundled.rules.count >= 1000)

    let catalogIDs = try await catalog.allIDs()
    let missingFromCatalog = bundled.rules.map(\.exerciseID).filter { !catalogIDs.contains($0) }
    #expect(missingFromCatalog.isEmpty, Comment(rawValue: "Bundled rules missing from SQLite catalog: \(missingFromCatalog)"))

    // Simulate legacy 20-rule R2 pin with an extra safety tag and high-impact override on one rule.
    let legacyOverlay: [String: GenerationRule] = [
        "bodyweight-squat": GenerationRule(
            exerciseID: "bodyweight-squat",
            kinds: [.strength],
            requiredEquipment: ["Bodyweight"],
            cue: "old cue",
            impact: "high",
            exclusionTags: ["legacy-extra-tag"],
            skillLevel: "basic",
            family: "squat",
            pattern: "squat",
            focus: ["lower-body"]
        )
    ]
    let effective = GenerationRules.effectiveRules(overlay: legacyOverlay)
    #expect(effective.count >= 1000)
    let squat = try #require(effective["bodyweight-squat"])
    #expect(squat.exclusionTags.contains("legacy-extra-tag"))
    #expect(squat.impact == "high")
    #expect(squat.cue != "old cue")

    let augmented = try UnifiedRuleBank.bundled().augmented(with: effective, demos: .bundled)
    #expect(augmented.moves.count >= 980)
    #expect(augmented.moves["battle-rope-alternating-wave"] != nil)
    #expect(augmented.moves["barbell-back-squat"] != nil)
}
