#if DEBUG || os(macOS)
import Darwin
import Foundation
import WorkoutCore

/// Whole-process physical footprint, including live Core ML and MLX allocations charged to this task.
private struct Footprint {
    let current: UInt64, lifetimePeak: UInt64
    static func read() throws -> Self {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS, info.ledger_phys_footprint_peak > 0 else { throw WorkoutError.database("No task memory measurement") }
        return Self(current: info.phys_footprint, lifetimePeak: UInt64(info.ledger_phys_footprint_peak))
    }
}

enum WeeklyBenchmark {
    struct Measurement: Encodable {
        let seconds: Double
        let baselineBytes, sampledPeakBytes, lifetimePeakBeforeBytes, lifetimePeakAfterBytes, afterScoringBytes, afterReleaseBytes: UInt64
        let sampleCount: Int
        let queryRecovery: Bool
        let queries: [RetrievalRound]
        let sessions: [WorkoutSession]
    }
    struct Receipt: Encodable {
        let machine, os, indexSHA256, releaseSHA256, qwenRevision: String
        let runs: [Measurement]
    }

    static func run(releaseResources: URL, bgeResources: URL, installedAssets: URL, output: URL) async throws {
        let pin = try JSONDecoder().decode(ReleasePin.self, from: Data(contentsOf: releaseResources.appending(path: "release_pin.json")))
        let manifestData = try Data(contentsOf: releaseResources.appending(path: "release_manifest.json"))
        let installed = try await ReleaseInstaller(root: installedAssets).install(pin: pin, manifestData: manifestData, allowDownload: false) { _ in }
        let manifest = installed.manifest.model, metadata = installed.manifest.catalog
        let catalog = try CatalogRepository(url: installed.databaseURL)
        let rulesByID = installed.effectiveRules
        let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temp) }
        let qwen = LocalModel(root: temp, manifest: manifest, installedDirectory: installed.modelDirectory)
        var prefs = TrainingPreferences()
        prefs.weekdays = [2: .strength, 4: .hiit, 7: .zone2]
        prefs.dayMinutes = [2: 30, 4: 25, 7: 35]
        prefs.weeklyMinutes = 90; prefs.hiitWorkSeconds = 40; prefs.hiitRestSeconds = 20
        prefs.equipment = ["Bodyweight", "Mat", "Dumbbell", "Bike"]
        prefs.context = "Monday I like controlled dumbbell strength, especially rows and presses. Wednesday I want quiet standing intervals in my apartment, no jumps. Saturday I want a relaxed steady ride on my exercise bike."
        guard let anchor = ISO8601DateFormatter().date(from: "2026-11-23T12:00:00Z") else { throw WorkoutError.invalidPreferences }
        let week = WeeklyPlanner.days(containing: anchor)
        let dates = week.filter { prefs.weekdays[WeeklyPlanner.calendar().component(.weekday, from: $0)] != nil }
        let bge = BGEWeeklyCatalog(resources: bgeResources, bgeModelDirectory: installed.bgeModelDirectory)
        let search = BGEWeeklySearch(catalog: bge, model: qwen, catalogVersion: metadata.catalogVersion,
                                     weekSeed: WeeklyPlanner.dayKey(week[0]),
                                     rules: rulesByID, demos: .bundled,
                                     equipment: prefs.equipment, lowImpactOnly: prefs.lowImpactOnly,
                                     hiitWorkSeconds: prefs.hiitWorkSeconds, hiitRestSeconds: prefs.hiitRestSeconds,
                                     excluded: prefs.excludedExerciseIDs.union(prefs.excludedTags))
        var runs = [Measurement]()
        for i in 0..<2 {
            let history = try HistoryRepository(url: temp.appending(path: "\(i).sqlite"))
            try await history.savePreferences(prefs)
            let agent = WorkoutAgent(catalog: catalog, history: history, manifest: metadata, rules: rulesByID)
            let before = try Footprint.read()
            let sampler = Task.detached(priority: .utility) {
                var high = before.current, count = 0
                while !Task.isCancelled {
                    if let value = try? Footprint.read() { high = max(high, value.current); count += 1 }
                    try? await Task.sleep(for: .milliseconds(20))
                }
                return (high, count)
            }
            defer { sampler.cancel() }
            let start = ProcessInfo.processInfo.systemUptime
            let result = try await agent.generateWeek(dates: dates, fixed: [], preferences: prefs, model: qwen, now: anchor, index: search)
            guard try await history.replaceDrafts(result.sessions, expected: [:], preferences: prefs) else { throw WorkoutError.invalidProposal }
            let seconds = ProcessInfo.processInfo.systemUptime - start
            let after = try Footprint.read()
            sampler.cancel()
            let (high, count) = await sampler.value
            guard await qwen.hasWeeklyWeightsLoaded(), await !bge.isLoaded,
                  try await history.drafts().sorted(by: { $0.dayKey < $1.dayKey }) == result.sessions,
                  result.sessions.count == dates.count,
                  result.sessions.allSatisfy({ $0.weeklyCatalogSHA256 == bge.identity && $0.plannerVersion == qwen.weeklyComposer.plannerVersion })
            else { throw WorkoutError.invalidProposal }
            await qwen.releaseMemory()
            let released = try Footprint.read()
            guard await !qwen.hasWeeklyWeightsLoaded() else { throw WorkoutError.invalidProposal }
            runs.append(Measurement(seconds: seconds, baselineBytes: before.current, sampledPeakBytes: max(after.current, high),
                lifetimePeakBeforeBytes: before.lifetimePeak, lifetimePeakAfterBytes: after.lifetimePeak,
                afterScoringBytes: after.current, afterReleaseBytes: released.current, sampleCount: count, queryRecovery: result.decision.usedRequestQuery,
                queries: result.decision.retrieval, sessions: result.sessions))
            var uts = utsname(); uname(&uts)
            let machine = withUnsafeBytes(of: &uts.machine) { String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self) }
            let receipt = Receipt(machine: machine, os: ProcessInfo.processInfo.operatingSystemVersionString,
                                  indexSHA256: bge.identity, releaseSHA256: pin.sha256, qwenRevision: manifest.revision, runs: runs)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(receipt).write(to: output, options: .atomic)
        }
    }
}
#endif
