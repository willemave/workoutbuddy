import CryptoKit
import Foundation
import WorkoutCore
import WorkoutPlannerReference

// JSON-lines transport for the Mac experiment. Only the retrieval server lives outside the app's planner.
private func emit<T: Encodable>(_ message: T) throws {
    var data = try JSONEncoder().encode(message)
    data.append(10)
    try FileHandle.standardOutput.write(contentsOf: data)
}

private struct Query: Encodable {
    let event = "search"
    let day: SearchDay
    let query: String
    let limit: Int
}
private struct AssemblyLog: Encodable {
    let event = "assembly"
    let day, query: String
    let raw: [String]
    let selected: RoutineCard?
    let assembledScore, sourceScore: Float?
}

private struct ScoreEvent: Encodable {
    let event = "score"
    let prompt: String
    let value: Float
}
private struct TracedModel: WeeklyDecisionModel {
    let model: LocalModel
    var usesStateAnnotatedScoring: Bool { get async { await model.usesStateAnnotatedScoring } }
    nonisolated var weeklyComposer: WeeklyComposer { model.weeklyComposer }
    func searchAction(_ prompt: String) async throws -> String { try await model.searchAction(prompt) }
    func preferenceScore(_ prompt: String) async throws -> Float {
        let value = try await model.preferenceScore(prompt)
        try emit(ScoreEvent(prompt: prompt, value: value))
        return value
    }
}

// Record the app provider's returned candidates without changing their contents or order.
private struct RecordedSearch: WeeklyRoutineSearching {
    let provider: BGEWeeklySearch
    var catalogIdentity: String? { provider.catalogIdentity }
    var installedDemos: WorkoutDemos? { provider.installedDemos }
    func finishRetrieval() async { await provider.finishRetrieval() }
    private struct Pool: Encodable {
        let event = "pool"
        let day, query: String
        let cards: [RoutineCard]
    }
    func search(_ query: String, day: SearchDay, context: String, excludingUnavailable available: Set<String>?,
                limit: Int) async throws -> [(RoutineCard, Double)] {
        let hits = try await provider.search(query, day: day, context: context, excludingUnavailable: available, limit: limit)
        try emit(Pool(day: day.day, query: query, cards: hits.map { $0.0 }))
        return hits
    }
}

private struct CorpusSearch: WeeklyRoutineSearching {
    let model: LocalModel

    func search(_ query: String, day: SearchDay, context: String, excludingUnavailable available: Set<String>?,
                limit: Int) async throws -> [(RoutineCard, Double)] {
        try emit(Query(day: day, query: query, limit: limit))
        guard let line = readLine() else { throw WorkoutError.noCandidates }
        let reply = try JSONDecoder().decode(WeeklyCorpusCandidates.self, from: Data(line.utf8))
        let result = try await reply.rank(query: query, day: day, context: context, model: model, available: available, limit: limit)
        try emit(AssemblyLog(day: day.day, query: query, raw: result.raw, selected: result.assembled,
                             assembledScore: result.assemblyScore, sourceScore: result.sourceScore))
        return result.hits
    }
}

enum CorpusSmoke {
    private struct Trial: Decodable {
        let id, week, method: String
        let weekNote: String?
        let historyGroup: String?
        let priorLogs: [WorkoutLog]?
        let preferences: TrainingPreferences
    }
    private struct Start: Encodable { let event = "start"; let id, method, week: String }
    private struct Result: Encodable {
        let event = "week"
        let id: String
        let sessions: [WorkoutSession]
        let rounds: [RetrievalRound]
        let actions: [String]
        let shortlists: [String:[String]]
        let daily: [String:String]
        let options: [[String]]
        let scores: [Float]
        let stop: String
        let recovery: Bool
        let historyDaysRead: [String]
        let elapsed: Double
    }
    static func run(_ args: [String]) async throws {
        let resources = URL(fileURLWithPath: args[0])
        func decode<T: Decodable>(_ file: String, _ type: T.Type) throws -> T {
            try JSONDecoder().decode(type, from: Data(contentsOf: resources.appending(path: file)))
        }
        let catalog = try CatalogRepository(url: resources.appending(path: "exercise_catalog.sqlite"))
        let catalogManifest = try decode("catalog_manifest.json", CatalogManifest.self)
        let rulesByID = try decode("generation_rules.json", GenerationRules.self).byExerciseID
        let weights = args.count == 5 ? URL(fileURLWithPath: args[4]) : WeeklyAssets.directory
        let model = LocalModel(root: URL(fileURLWithPath: args[1]), manifest: try decode("model_manifest.json", ModelManifest.self), weeklyWeights: weights)
        let trials = try JSONDecoder().decode([Trial].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
        let bge = args.count >= 4 ? BGEWeeklyCatalog(resources: URL(fileURLWithPath: args[3])) : nil
        let tmp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let formatter = ISO8601DateFormatter()
        var groups: [String: Int] = [:]
        for (index, trial) in trials.enumerated() {
            guard let anchor = formatter.date(from: trial.week + "T12:00:00Z") else { throw WorkoutError.invalidPreferences }
            let prefs = trial.preferences
            let dates = WeeklyPlanner.days(containing: anchor).filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }
            let historyIndex: Int
            if let group = trial.historyGroup {
                historyIndex = groups[group] ?? index
                groups[group] = historyIndex
            } else {
                historyIndex = index
            }
            let history = try HistoryRepository(url: tmp.appending(path: "\(historyIndex).sqlite"))
            for log in trial.priorLogs ?? [] {
                guard trial.historyGroup == nil, log.finishedAt < anchor else { throw WorkoutError.invalidLog }
                try await history.saveDraft(log.session)
                try await history.saveWorkoutLog(log)
            }
            let historyDays = try await history.recent(limit: 5).map { $0.session.dayKey }
            try await history.savePreferences(trial.preferences)
            let agent = WorkoutAgent(catalog: catalog, history: history, manifest: catalogManifest, rules: rulesByID)
            try emit(Start(id: trial.id, method: trial.method, week: trial.week))
            let provider: any WeeklyRoutineSearching
            if trial.method == "app-bge" {
                guard let bge else { throw WorkoutError.modelUnavailable }
                let start = WeeklyPlanner.days(containing: anchor)[0]
                provider = RecordedSearch(provider: BGEWeeklySearch(catalog: bge, model: model,
                    catalogVersion: catalogManifest.catalogVersion, weekSeed: WeeklyPlanner.dayKey(start),
                    rules: rulesByID, demos: .bundled,
                    equipment: prefs.equipment, lowImpactOnly: prefs.lowImpactOnly,
                    hiitWorkSeconds: prefs.hiitWorkSeconds, hiitRestSeconds: prefs.hiitRestSeconds,
                    excluded: prefs.excludedExerciseIDs.union(prefs.excludedTags)))
            } else if trial.method == "pilot" {
                provider = RoutineIndex.shared
            } else {
                provider = CorpusSearch(model: model)
            }
            let started = Date()
            do {
                let (sessions,d) = try await agent.generateWeek(dates: dates, fixed: [], preferences: prefs, model: TracedModel(model: model), now: anchor, index: provider, weekNote: trial.weekNote)
                guard try await history.replaceDrafts(sessions, expected: [:], preferences: prefs),
                      try await history.drafts().sorted(by: { $0.dayKey < $1.dayKey }) == sessions
                else { throw WorkoutError.invalidProposal }
                if trial.historyGroup != nil {
                    // Simulation only. No user account or personal log is opened.
                    for session in sessions {
                        let minutes = max(1, Int((Double(session.totalSeconds) / 60).rounded()))
                        let actuals = session.items.map { item in
                            ExerciseActual(exerciseID: item.exercise.id, occurrenceID: item.occurrenceID, completed: true,
                                sets: (0..<(item.prescribedSets ?? 0)).map { _ in StrengthSet(reps: 8, weight: 0) })
                        }
                        try await history.saveWorkoutLog(WorkoutLog(session: session,
                            finishedAt: session.scheduledAt.addingTimeInterval(Double(session.totalSeconds)),
                            actualMinutes: minutes, effort: 5, actuals: actuals, rawNote: "", summary: ""))
                    }
                }
                try emit(Result(id: trial.id, sessions: sessions, rounds: d.retrieval, actions: d.searchActions,
                    shortlists: d.shortlists, daily: d.dailyWinners, options: d.weekOptions, scores: d.weekScores,
                    stop: d.stopReason, recovery: d.usedRequestQuery, historyDaysRead: historyDays, elapsed: Date().timeIntervalSince(started)))
            } catch {
                try emit(["event":"failure", "id":trial.id, "error":String(describing: error)])
            }
        }
    }
}
