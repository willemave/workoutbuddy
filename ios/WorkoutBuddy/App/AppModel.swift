import SwiftUI
import CryptoKit
import WorkoutCore

@MainActor @Observable final class AppModel {
    static let athleteAvatarDefaultsKey = "athleteAvatar"
    var preferences = TrainingPreferences()
    var athleteAvatar: AthleteAvatar = AthleteAvatar(rawValue: UserDefaults.standard.string(forKey: AppModel.athleteAvatarDefaultsKey) ?? "") ?? .male {
        didSet {
            UserDefaults.standard.set(athleteAvatar.rawValue, forKey: Self.athleteAvatarDefaultsKey)
        }
    }
    var drafts: [WorkoutSession] = []
    var logs: [WorkoutLog] = []
    private var draftsByDay: [String: WorkoutSession] = [:]
    private(set) var logsByDay: [String: WorkoutLog] = [:]
    var error: String?
    var isReady = false
    var startupFailure: String?
    var assetFailure: String?
    var startupProgress = InstallProgress(.startup)
    var requiredDownloadBytes: Int64 = 0
    var isStarting = false
    /// History is open, so first-run setup can run while assets download.
    var historyLoaded = false
    /// Set when the user starts the download while the launch file check is still running.
    private var downloadPending = false
    var allowCellularDownloads = false
    private var startupTask: Task<Void, Never>?
    private var releaseSHA: String?
    var recoveryURL: URL?
    var generationFailures: [String: String] = [:]
    var modelInstalled = false
    private var lastCalendar = WeeklyPlanner.calendar()
    private(set) var today = WeeklyPlanner.calendar().startOfDay(for: .now)
    var selectedDate = WeeklyPlanner.calendar().startOfDay(for: .now)
    private(set) var catalog: CatalogRepository?
    private(set) var history: HistoryRepository?
    private(set) var agent: WorkoutAgent?
    private(set) var localModel: LocalModel?
    private(set) var content: ContentAssets?
    private(set) var contentRequest: ContentRequest?
    private let downloadsMotions = Bundle.main.object(forInfoDictionaryKey: "WorkoutDownloadMotions") as? String == "YES"
    private var contentBlocksPlanning: Bool { contentRequest == .update || contentRequest == .restore }
    var contentStatus: String?
    var motions: [String:ExerciseMotion] { content?.motions ?? ExerciseMotion.library }
    var workoutDemos: WorkoutDemos { content?.workoutDemos ?? .bundled }
    func warmupMotion(for id: String) -> ExerciseMotion? {
        motions[ExerciseMotion.warmupVariants[id] ?? id]
    }
    func workoutMotion(for id: String) -> ExerciseMotion? {
        guard let motion = motions[id], !motion.warmupOnly else { return nil }
        return motion
    }
    var contentLabel: String { (content?.digest ?? releaseSHA).map { String($0.prefix(8)) } ?? String(localized: "Bundled", comment: "Installed workout content version") }
    private var installedBase: InstalledRelease?
    private(set) var bgeCatalog = BGEWeeklyCatalog(resources: Bundle.main.bundleURL)
    private var catalogVersion = ""
    private var generationRules: [String: GenerationRule] = [:]
    private var stateRoot: URL?
    private struct RebuildState {
        var weekKey = ""
        var dayKeys: Set<String> = []
        var avoidRoutineIDs: Set<String> = []
        var recentAvoidMoveIDs: [String: Set<String>] = [:]
        var weekNote: PlanningNote?
        var counter = 0
        var token = 0

        mutating func syncWeek(_ currentWeekKey: String) {
            guard weekKey != currentWeekKey else { return }
            self = RebuildState(weekKey: currentWeekKey)
        }
        mutating func clearRequest() {
            dayKeys.removeAll()
            weekNote = nil
        }
        mutating func recordAvoided(_ routineIDs: [String]) {
            guard !routineIDs.isEmpty else { return }
            let batch = Set(routineIDs)
            if batch.isSubset(of: avoidRoutineIDs) {
                avoidRoutineIDs = batch
            } else {
                avoidRoutineIDs.formUnion(batch)
            }
        }
        mutating func recordAvoidedMoves(forDayKey dayKey: String, moveIDs: [String]) {
            guard !moveIDs.isEmpty else { return }
            var set = recentAvoidMoveIDs[dayKey] ?? []
            if set.count >= 24 { set.removeAll() }
            set.formUnion(moveIDs)
            recentAvoidMoveIDs[dayKey] = set
        }
    }

    private(set) var activeDayKeys: Set<String> = []
    private(set) var startedDraftIDs: Set<UUID> = []
    /// Per-day standalone warm-up override for Rest, Logged, and Started days (`nil` entry = follow Settings; `.some(nil)` = Off).
    private(set) var dailyWarmupOverrides: [String: WarmupStyle?] = [:]
    private(set) var standaloneWarmupCache: [WarmupStyle: WarmupBlock] = [:]
    struct RebuildUndo: Equatable {
        let dayKey: String
        let dayName: String
        let previous: WorkoutSession
        let replacementID: UUID
    }
    private(set) var rebuildUndo: RebuildUndo?
    private var pendingRebuildUndo: (dayKey: String, dayName: String, previous: WorkoutSession, token: Int)?
    private var readyRebuildUndo: RebuildUndo?
    private var undoDismissTask: Task<Void, Never>?
    private var generationTask: Task<Void, Never>?
    private var needsAnotherGenerationPass = false
    private var isPreparingRebuild = false
    private(set) var isSwappingExercise = false
    private var rebuildState = RebuildState()

    func clearRebuildUndo() {
        undoDismissTask?.cancel()
        undoDismissTask = nil
        pendingRebuildUndo = nil
        readyRebuildUndo = nil
        rebuildUndo = nil
    }

    private func publishReadyRebuildUndo() {
        guard let undo = readyRebuildUndo else { return }
        readyRebuildUndo = nil
        guard draftsByDay[undo.dayKey]?.id == undo.replacementID,
              !startedDraftIDs.contains(undo.replacementID),
              logsByDay[undo.dayKey] == nil,
              undo.previous.preferences == preferences else { return }
        let replacementID = undo.replacementID
        rebuildUndo = undo
        undoDismissTask?.cancel()
        undoDismissTask = Task {
            try? await Task.sleep(for: .seconds(5))
            guard !Task.isCancelled, self.rebuildUndo?.replacementID == replacementID else { return }
            self.rebuildUndo = nil
            self.undoDismissTask = nil
        }
    }

    func start(allowDownload: Bool = false) async {
        guard !isReady, !isStarting else { return }
        isStarting = true
        defer {
            isStarting = false; startupTask = nil
            if downloadPending, !isReady, startupFailure == nil {
                downloadPending = false
                beginAssetDownload()
            }
        }
        startupFailure = nil; assetFailure = nil; requiredDownloadBytes = 0
        startupProgress = InstallProgress(.startup)
        var openedHistory = false
        do {
            let bundle = Bundle.main
            func resource(_ name: String, _ ext: String) throws -> URL {
                guard let url = bundle.url(forResource: name, withExtension: ext) else {
                    throw AssetError.invalid("Missing \(name). Publish the iOS asset release before building this app.")
                }
                return url
            }
            var testing = false
            #if DEBUG
            testing = ProcessInfo.processInfo.arguments.contains("--uitesting")
            #endif
            var root = URL.applicationSupportDirectory.appending(path: testing ? "WorkoutBuddyUITests" : "WorkoutBuddy")
            #if DEBUG
            if testing, ProcessInfo.processInfo.arguments.contains("--reset-test-state") {
                try? FileManager.default.removeItem(at: root)
                athleteAvatar = .male
                for key in ["standaloneWorkSeconds", "standaloneRestSeconds", "standaloneRounds", "standalonePrepSeconds", "intervalSounds", Self.athleteAvatarDefaultsKey] {
                    UserDefaults.standard.removeObject(forKey: key)
                }
            }
            #endif
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication])
            var values = URLResourceValues(); values.isExcludedFromBackup = true
            try root.setResourceValues(values)
            stateRoot = root
            // History opens before networking so exports remain available during asset failures.
            let history = try HistoryRepository(url: root.appending(path: "history.sqlite"))
            self.history = history
            try await history.reconcileWeek(containing: today)
            try await reload()
            openedHistory = true
            historyLoaded = true
            let decoder = JSONDecoder()
            let manifest: CatalogManifest
            let dbURL: URL
            let rulesByID: [String: GenerationRule]
            let modelManifest: ModelManifest
            var modelDirectory: URL?
            var bgeModelDirectory: URL?
            #if DEBUG
            if testing {
                manifest = try decoder.decode(CatalogManifest.self, from: Data(contentsOf: resource("catalog_manifest", "json")))
                let catalogData = try Data(contentsOf: resource("exercise_catalog", "sqlite"))
                let rulesData = try Data(contentsOf: resource("generation_rules", "json"))
                func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
                guard digest(catalogData) == manifest.catalogSHA256, digest(rulesData) == manifest.rulesSHA256 else {
                    throw AssetError.invalid("Test fixture checksums do not match")
                }
                // Simulator updates can unlink a hard-linked bundle resource while SQLite has it open.
                dbURL = root.appending(path: "exercise_catalog.sqlite")
                try catalogData.write(to: dbURL, options: .atomic)
                rulesByID = try decoder.decode(GenerationRules.self, from: rulesData).byExerciseID
                modelManifest = try decoder.decode(ModelManifest.self, from: Data(contentsOf: resource("model_manifest", "json")))
            } else {
                let installed = try await installRelease(root: root, allowDownload: allowDownload)
                manifest = installed.manifest.catalog; dbURL = installed.databaseURL; rulesByID = installed.effectiveRules
                modelManifest = installed.manifest.model; modelDirectory = installed.modelDirectory; bgeModelDirectory = installed.bgeModelDirectory
            }
            #else
            let installed = try await installRelease(root: root, allowDownload: allowDownload)
            manifest = installed.manifest.catalog; dbURL = installed.databaseURL; rulesByID = installed.effectiveRules
            modelManifest = installed.manifest.model; modelDirectory = installed.modelDirectory; bgeModelDirectory = installed.bgeModelDirectory
            #endif
            let catalog = try CatalogRepository(url: dbURL)
            self.catalogVersion = manifest.catalogVersion
            self.generationRules = rulesByID
            self.catalog = catalog
            self.bgeCatalog = BGEWeeklyCatalog(resources: Bundle.main.bundleURL, bgeModelDirectory: bgeModelDirectory)
            self.localModel = LocalModel(root: root, manifest: modelManifest, installedDirectory: modelDirectory)
            if !testing { await checkContent(.restore) }
            self.agent = WorkoutAgent(catalog: catalog, history: history, manifest: manifest, rules: rulesByID)
            modelInstalled = await localModel!.isInstalled()
            if testing { selectedDate = WeeklyPlanner.days(containing: today)[5] }
            isReady = true
            ensureWeekWorkouts()
        } catch AssetError.downloadRequired(let bytes) {
            requiredDownloadBytes = bytes
        } catch is CancellationError {
            if allowDownload {
                assetFailure = String(localized: "Download paused. Resume when you’re ready; completed chunks are saved.")
            }
        } catch let network as URLError where network.networkUnavailableReason == .cellular || network.networkUnavailableReason == .expensive {
            assetFailure = String(localized: "Join Wi-Fi or enable cellular downloads, then resume.")
        } catch {
            if openedHistory { assetFailure = error.userMessage }
            else { startupFailure = error.userMessage }
        }
    }
    private func installRelease(root: URL, allowDownload: Bool) async throws -> InstalledRelease {
        guard let pinURL = Bundle.main.url(forResource: "release_pin", withExtension: "json"),
              let manifestURL = Bundle.main.url(forResource: "release_manifest", withExtension: "json") else {
            throw AssetError.invalid("This build has no published asset release. Run ios/scripts/release.sh before distributing it.")
        }
        let pin = try JSONDecoder().decode(ReleasePin.self, from: Data(contentsOf: pinURL))
        let installer = ReleaseInstaller(root: root.appending(path: "Assets"))
        let installed = try await installer.install(pin: pin, manifestData: Data(contentsOf: manifestURL),
                                                    allowDownload: allowDownload, cellular: allowCellularDownloads) { progress in
            await MainActor.run { self.startupProgress = progress }
        }
        installedBase = installed
        releaseSHA = pin.sha256
        return installed
    }
    func checkContent(_ request: ContentRequest = .update) async {
        guard contentRequest == nil else { return }
        if request == .initialMotions {
            guard downloadsMotions, isReady, content == nil else { return }
        } else if generationTask != nil || isPreparingRebuild || isSwappingExercise {
            contentStatus = String(localized: "Finish building your plan before checking for updates.")
            return
        }
        guard let raw = Bundle.main.object(forInfoDictionaryKey: "WorkoutContentPublicKey") as? String,
              let key = Data(base64Encoded: raw), key.count == 32 else {
            if request == .update { contentStatus = String(localized: "Workout updates aren’t configured for this build.") }
            return
        }
        guard let installedBase, let stateRoot, let catalog,
              let url = Bundle.main.url(forResource: "release_manifest", withExtension: "json") else { return }
        contentRequest = request
        defer {
            contentRequest = nil
            if request != .initialMotions && needsAnotherGenerationPass { ensureWeekWorkouts() }
        }
        do {
            let resources = Bundle.main.bundleURL
            let installer = ReleaseInstaller(root: stateRoot.appending(path: "Content"))
            let version = catalogVersion
            let result = try await installer.content(base: Data(contentsOf: url),
                bundled: resources.appending(path: "WeeklyCatalog"), key: key,
                cellular: allowCellularDownloads, request: request) { candidate in
                    let ids = try await catalog.allIDs()
                    try candidate.validateMotionIDs(in: ids.union(WarmupBlock.builtInExerciseIDs))
                    try await BGEWeeklyCatalog(resources: resources, content: candidate,
                                               bgeModelDirectory: installedBase.bgeModelDirectory).verify(version: version, ids: ids)
                }
            guard let result, self.catalog === catalog else { return }
            guard result.digest != content?.digest else { contentStatus = String(localized: "Up to date."); return }
            // A first motion download can finish during generation. Leave the active
            // inference session and the release stamped on its plan alone.
            if downloadsMotions, !result.changesPlanner, content?.changesPlanner != true {
                content = result
                standaloneWarmupCache.removeAll()
                if request != .restore { contentStatus = String(localized: "3D demos installed.") }
                return
            }
            guard generationTask == nil, !isPreparingRebuild, !isSwappingExercise else {
                contentStatus = String(localized: "Update saved. Reopen the app to use it.")
                return
            }
            content = result
            standaloneWarmupCache.removeAll()
            releaseSHA = result.digest
            bgeCatalog = BGEWeeklyCatalog(resources: resources, content: result,
                                          bgeModelDirectory: installedBase.bgeModelDirectory)
            localModel = LocalModel(root: stateRoot, manifest: installedBase.manifest.model,
                                    installedDirectory: installedBase.modelDirectory, content: result)
            if request == .update { contentStatus = String(localized: "Updated. Your current plan stays the same.") }
        } catch {
            switch request {
            case .initialMotions: contentStatus = String(localized: "Using offline demos. Check for updates to download the full library.")
            case .restore: contentStatus = String(localized: "Using bundled workouts. Check for updates to repair.")
            case .update: contentStatus = String(localized: "Update failed. Your current workouts are unchanged.")
            }
        }
    }

    func beginAssetDownload() {
        guard !isReady, startupTask == nil else { return }
        guard !isStarting else { downloadPending = true; return }
        startupTask = Task { await start(allowDownload: true) }
    }
    var canPauseAssetDownload: Bool { startupTask != nil }
    func pauseAssetDownload() { downloadPending = false; startupTask?.cancel() }
    func reload() async throws {
        guard let history else { return }
        let previousPreferences = preferences
        (preferences, drafts, logs) = try await history.snapshot()
        if preferences != previousPreferences {
            standaloneWarmupCache.removeAll()
        }
        draftsByDay = Dictionary(uniqueKeysWithValues: drafts.map { ($0.dayKey, $0) })
        logsByDay = Dictionary(uniqueKeysWithValues: logs.map { ($0.session.dayKey, $0) })
        var started = Set<UUID>()
        for draft in drafts {
            if (try? await history.hasStarted(draft.id)) == true {
                started.insert(draft.id)
            }
        }
        startedDraftIDs = started
    }

    func dailyWarmupStyle(forDayKey dayKey: String) -> WarmupStyle? {
        dailyWarmupStyle(forDayKey: dayKey, fallback: preferences.activeWarmupStyle)
    }

    func dailyWarmupStyle(forDayKey dayKey: String, fallback: WarmupStyle?) -> WarmupStyle? {
        if let override = dailyWarmupOverrides[dayKey] { return override }
        return fallback
    }

    func setDailyWarmupStyle(_ style: WarmupStyle?, forDayKey dayKey: String) {
        dailyWarmupOverrides[dayKey] = style
    }

    func cachedStandaloneWarmup(for style: WarmupStyle) -> WarmupBlock? {
        standaloneWarmupCache[style]
    }

    @discardableResult
    func loadStandaloneWarmup(style: WarmupStyle) async -> WarmupBlock? {
        let session = selectedLog?.session ?? selectedDraft
        if session == nil, let cached = standaloneWarmupCache[style] { return cached }
        guard let agent else { return nil }
        let snapshot = preferences
        let day = selectedDate
        func stillSelected() -> Bool {
            self.agent === agent && preferences == snapshot && selectedDate == day
                && (selectedLog?.session ?? selectedDraft) == session
        }
        do {
            let block = try await agent.standaloneWarmup(style: style, preferences: snapshot, session: session, demos: workoutDemos)
            guard stillSelected() else { return nil }
            if session == nil { standaloneWarmupCache[style] = block }
            return block
        } catch {
            if stillSelected() { self.error = error.userMessage }
            return nil
        }
    }

    func openDraft(_ id: UUID) async throws {
        guard let history else { throw WorkoutError.draftUnavailable }
        clearRebuildUndo()
        try await history.openDraft(id)
        startedDraftIDs.insert(id)
    }
    func savePreferences(_ value: TrainingPreferences) async -> Bool {
        do {
            try await history?.savePreferences(value)
            if value.includeWarmup != preferences.includeWarmup || value.warmupStyle != preferences.warmupStyle {
                dailyWarmupOverrides.removeAll()
            }
            if value != preferences {
                clearRebuildUndo()
                generationTask?.cancel()
                rebuildState = RebuildState()
            }
            try await reload()
            generationFailures = [:]
            ensureWeekWorkouts()       // rebuilds unstarted workouts that used the old settings
            return true
        } catch { self.error = error.userMessage; return false }
    }
    // The history snapshot includes a rest-day draft only when it has already started.
    func draft(forDayKey key: String) -> WorkoutSession? { draftsByDay[key] }
    var selectedDraft: WorkoutSession? { draftsByDay[WeeklyPlanner.dayKey(selectedDate)] }
    var selectedLog: WorkoutLog? { logsByDay[WeeklyPlanner.dayKey(selectedDate)] }
    var selectedKind: WorkoutKind? { preferences.weekdays[WeeklyPlanner.calendar().component(.weekday, from: selectedDate)] }
    var selectedMinutes: Int { (try? WeeklyPlanner.minutes(for: selectedDate, preferences: preferences)) ?? 0 }
    var selectedFailure: String? { generationFailures[WeeklyPlanner.dayKey(selectedDate)] }
    var isBuildingWeek: Bool { isPreparingRebuild || !activeDayKeys.isEmpty }
    var isRebuildingSelectedDay: Bool { activeDayKeys.contains(WeeklyPlanner.dayKey(selectedDate)) }

    func refreshDay(now: Date = .now) async {
        let calendar = WeeklyPlanner.calendar()
        let day = calendar.startOfDay(for: now)
        guard day != today || calendar != lastCalendar else { ensureWeekWorkouts(); return }
        let previousWeek = WeeklyPlanner.days(containing: today, calendar: lastCalendar)[0]
        let previousWeekKey = WeeklyPlanner.dayKey(previousWeek, calendar: lastCalendar)
        let selectedKey = WeeklyPlanner.dayKey(selectedDate, calendar: lastCalendar)
        let wasToday = lastCalendar.isDate(selectedDate, inSameDayAs: today)
        let week = WeeklyPlanner.days(containing: day, calendar: calendar)
        selectedDate = wasToday ? day : week.first { WeeklyPlanner.dayKey($0, calendar: calendar) == selectedKey } ?? day
        today = day
        lastCalendar = calendar
        if previousWeekKey != WeeklyPlanner.dayKey(week[0], calendar: calendar) {
            clearRebuildUndo()
            dailyWarmupOverrides.removeAll()
            generationFailures.removeAll()
            rebuildState = RebuildState()
            await cancelGeneration()
            do {
                try await history?.reconcileWeek(containing: today)
                try await reload()
            } catch { self.error = error.userMessage; return }
        }
        ensureWeekWorkouts()
    }

    private func currentWeekKey() -> String {
        WeeklyPlanner.dayKey(WeeklyPlanner.days(containing: today)[0])
    }

    private func unstartedWeekDays() async -> [(key: String, draft: WorkoutSession?)] {
        guard let history else { return [] }
        let calendar = WeeklyPlanner.calendar()
        var results: [(key: String, draft: WorkoutSession?)] = []
        for date in WeeklyPlanner.days(containing: today, calendar: calendar) {
            let key = WeeklyPlanner.dayKey(date, calendar: calendar)
            guard preferences.weekdays[calendar.component(.weekday, from: date)] != nil,
                  logsByDay[key] == nil else { continue }
            let draft = draftsByDay[key]
            if let draft, (try? await history.hasStarted(draft.id)) == true { continue }
            results.append((key, draft))
        }
        return results
    }

    func unstartedWeekDaysCount() async -> Int {
        await unstartedWeekDays().count
    }

    private func cancelGeneration() async {
        while let task = generationTask {
            needsAnotherGenerationPass = false
            task.cancel()
            await task.value
        }
    }

    func ensureWeekWorkouts() {
        guard isReady, preferences.setupComplete, agent != nil else { return }
        if contentBlocksPlanning || generationTask != nil { needsAnotherGenerationPass = true; return }
        generationTask = Task {
            repeat {
                needsAnotherGenerationPass = false
                await buildPendingWeek()
            } while needsAnotherGenerationPass && !Task.isCancelled
            await bgeCatalog.unload()
            await localModel?.releaseMemory()
            generationTask = nil
            // A request that arrived while a cancelled pass was winding down.
            if needsAnotherGenerationPass {
                needsAnotherGenerationPass = false
                ensureWeekWorkouts()
            } else {
                publishReadyRebuildUndo()
            }
        }
    }
    func retryGeneration() {
        generationFailures.removeAll()
        ensureWeekWorkouts()
    }
    var canCustomizeDay: Bool { !isSwappingExercise && !isPreparingRebuild && !isBuildingWeek && !contentBlocksPlanning && generationTask == nil }

    func customize(_ draft: WorkoutSession, minutes: Int? = nil, includeWarmup: Bool? = nil, warmupStyle: WarmupStyle? = nil) async {
        guard canCustomizeDay, selectedDraft == draft, draft.preferences == preferences, let agent else { return }
        clearRebuildUndo()
        rebuildState.dayKeys.remove(draft.dayKey)
        isSwappingExercise = true
        defer { isSwappingExercise = false }
        do {
            _ = try await agent.customize(draft, minutes: minutes, includeWarmup: includeWarmup, warmupStyle: warmupStyle, demos: workoutDemos)
            try await reload()
        } catch { self.error = error.userMessage }
    }

    /// Keep the existing draft and its target until the replacement commits.
    func rebuild(_ session: WorkoutSession) async {
        guard !isSwappingExercise, !isPreparingRebuild, selectedKind != nil, selectedDraft?.id == session.id else { return }
        clearRebuildUndo()
        isPreparingRebuild = true
        defer { isPreparingRebuild = false }
        await cancelGeneration()
        guard selectedKind != nil,
              selectedDraft?.id == session.id,
              session.preferences == preferences,
              !startedDraftIDs.contains(session.id) else { return }
        rebuildState.syncWeek(currentWeekKey())
        rebuildState.clearRequest()
        if let routineID = session.sourceRoutineID { rebuildState.recordAvoided([routineID]) }
        rebuildState.recordAvoidedMoves(forDayKey: session.dayKey, moveIDs: session.items.map(\.exercise.id))
        rebuildState.counter += 1
        rebuildState.token += 1
        let sessionCalendar = WeeklyPlanner.calendar(timeZone: TimeZone(identifier: session.timeZoneID) ?? .current)
        let dayName = session.scheduledAt.formatted(Date.FormatStyle(calendar: sessionCalendar, timeZone: sessionCalendar.timeZone).weekday(.wide))
        pendingRebuildUndo = (dayKey: session.dayKey, dayName: dayName, previous: session, token: rebuildState.token)
        generationFailures[session.dayKey] = nil
        rebuildState.dayKeys = [session.dayKey]
        ensureWeekWorkouts()
    }

    /// Restores the draft replaced by the most recent single-day rebuild while the undo window is open.
    func undoRebuild() async {
        guard canCustomizeDay else { return }
        guard let undo = rebuildUndo,
              let history,
              let current = draftsByDay[undo.dayKey],
              current.id == undo.replacementID,
              !startedDraftIDs.contains(current.id),
              logsByDay[undo.dayKey] == nil,
              undo.previous.preferences == preferences else {
            clearRebuildUndo()
            return
        }
        isSwappingExercise = true
        defer { isSwappingExercise = false }
        clearRebuildUndo()
        do {
            let restored = try await history.replaceDrafts(
                [undo.previous],
                expected: [undo.dayKey: current],
                preferences: preferences
            )
            if restored { try await reload() }
        } catch {
            self.error = error.userMessage
        }
    }
    enum ExerciseSwapResult {
        case swapped(exercise: Exercise, itemID: String)
        case noAlternative
        case unavailable
        case failed
    }
    func canSwapExercise(sessionID: UUID) -> Bool {
        guard !isBuildingWeek, generationTask == nil,
              let session = drafts.first(where: { $0.id == sessionID }) else { return false }
        return logsByDay[session.dayKey] == nil
    }
    func isUnstartedDraft(sessionID: UUID) async -> Bool {
        guard canSwapExercise(sessionID: sessionID), let history else { return false }
        return (try? await history.hasStarted(sessionID)) == false
    }
    /// Replaces a single exercise inside an unstarted draft with a compliant alternative.
    func swapExercise(sessionID: UUID, itemID: String, anchorExerciseID: String, avoiding previousIDs: Set<String>) async -> ExerciseSwapResult {
        guard !isSwappingExercise, !isBuildingWeek, generationTask == nil,
              let history, let catalog,
              let session = drafts.first(where: { $0.id == sessionID }),
              logsByDay[session.dayKey] == nil,
              session.items.contains(where: { $0.id == itemID }) else { return .unavailable }
        isSwappingExercise = true
        defer { isSwappingExercise = false }
        do {
            if try await history.hasStarted(sessionID) { return .unavailable }
        } catch {
            self.error = error.userMessage
            return .failed
        }
        let baseExcluded = session.effectivePreferences.excludedExerciseIDs.union(session.items.map(\.exercise.id))
        let firstExcluded = baseExcluded.union(previousIDs)
        var replacementID = await pickReplacementExerciseID(for: anchorExerciseID, session: session, excluding: firstExcluded)
        if replacementID == nil && !previousIDs.isEmpty {
            replacementID = await pickReplacementExerciseID(for: anchorExerciseID, session: session, excluding: baseExcluded)
        }
        guard let replacementID else { return .noAlternative }
        do {
            guard let source = try await catalog.exercise(id: replacementID) else { return .noAlternative }
            let replacement = try workoutDemos.exercise(source)
            return await applySwap(sessionID: sessionID, itemID: itemID, replacement: replacement, history: history)
        } catch {
            self.error = error.userMessage
            return .failed
        }
    }
    /// Restores a previously swapped exercise slot inside an unstarted draft.
    func restoreExercise(sessionID: UUID, itemID: String, to exercise: Exercise) async -> ExerciseSwapResult {
        guard !isSwappingExercise, !isBuildingWeek, generationTask == nil,
              let history,
              let session = drafts.first(where: { $0.id == sessionID }),
              logsByDay[session.dayKey] == nil,
              session.items.contains(where: { $0.id == itemID }) else { return .unavailable }
        isSwappingExercise = true
        defer { isSwappingExercise = false }
        do {
            if try await history.hasStarted(sessionID) { return .unavailable }
        } catch {
            self.error = error.userMessage
            return .failed
        }
        return await applySwap(sessionID: sessionID, itemID: itemID, replacement: exercise, history: history)
    }
    private func applySwap(sessionID: UUID, itemID: String, replacement: Exercise, history: HistoryRepository) async -> ExerciseSwapResult {
        guard !isBuildingWeek, generationTask == nil else { return .unavailable }
        clearRebuildUndo()
        do {
            let instruction = generationRules[replacement.id]?.cue ?? replacement.name
            let updated = try await history.replaceDraftItem(sessionID: sessionID, itemID: itemID, with: replacement, instruction: instruction)
            try await reload()
            return .swapped(exercise: replacement, itemID: updated.itemID)
        } catch WorkoutError.draftUnavailable {
            return .unavailable
        } catch {
            self.error = error.userMessage
            return .failed
        }
    }
    private func pickReplacementExerciseID(for exerciseID: String, session: WorkoutSession, excluding excluded: Set<String>) async -> String? {
        let effective = session.effectivePreferences
        let excludingLunges = session.constraints?.excludingLunges ?? false
        var swapRules = generationRules
        if let unified = try? UnifiedRuleBank.bundled().asGenerationRules {
            swapRules = swapRules.merging(unified) { current, local in current }
        }
        let demoIDs = workoutDemos.availableIDs(for: effective.equipment, excluding: effective.excludedTags,
                                                lowImpactOnly: effective.lowImpactOnly)
        var blocked = excluded.union(effective.excludedExerciseIDs)
        if excludingLunges {
            for (id, rule) in swapRules where rule.pattern == "lunge" { blocked.insert(id) }
        }
        if let hit = (try? await bgeCatalog.similarExercises(
            to: exerciseID, kind: session.kind, version: catalogVersion, rules: swapRules, demoIDs: demoIDs,
            equipment: effective.equipment, lowImpactOnly: effective.lowImpactOnly,
            excludedTags: effective.excludedTags, excluding: blocked, limit: 1
        ))?.first {
            return hit
        }
        let pool: [String] = session.kind == .zone2
            ? Array(RoutineCardMetadata.zone2EligibleIDs(rules: swapRules))
            : Array(swapRules.keys)
        return pool
            .filter { id in
                demoIDs.contains(id) && !blocked.contains(id) && RoutineCardMetadata.isSwapEligible(
                    exerciseID: id, kind: session.kind, rules: swapRules,
                    equipment: effective.equipment, lowImpactOnly: effective.lowImpactOnly,
                    excludedTags: effective.excludedTags
                )
            }
            .sorted()
            .first
    }
    /// Atomically replaces all unstarted, unlogged days in the current week with fresh workouts.
    func rebuildWeek(note: PlanningNote) async {
        guard !isSwappingExercise, !isPreparingRebuild else { return }
        clearRebuildUndo()
        isPreparingRebuild = true
        defer { isPreparingRebuild = false }
        await cancelGeneration()
        rebuildState.syncWeek(currentWeekKey())
        let targets = await unstartedWeekDays()
        guard !targets.isEmpty else { return }
        rebuildState.recordAvoided(targets.compactMap { $0.draft?.sourceRoutineID })
        for target in targets {
            if let draft = target.draft {
                rebuildState.recordAvoidedMoves(forDayKey: target.key, moveIDs: draft.items.map(\.exercise.id))
            }
        }
        rebuildState.dayKeys = Set(targets.map(\.key))
        rebuildState.weekNote = note
        rebuildState.counter += 1
        rebuildState.token += 1
        generationFailures.removeAll()
        ensureWeekWorkouts()
    }

    private var weeklyModel: (any WeeklyDecisionModel)? {
        #if DEBUG && targetEnvironment(simulator)
        ProcessInfo.processInfo.arguments.contains("--uitesting") ? WeeklyUIFixture() : nil
        #else
        localModel
        #endif
    }

    private func daysToBuild() async -> [Date] {
        guard let history else { return [] }
        let calendar = WeeklyPlanner.calendar()
        var pending: [Date] = []
        for date in WeeklyPlanner.days(containing: today, calendar: calendar) {
            let key = WeeklyPlanner.dayKey(date, calendar: calendar)
            guard preferences.weekdays[calendar.component(.weekday, from: date)] != nil,
                  generationFailures[key] == nil,
                  logsByDay[key] == nil else { continue }
            guard let draft = draftsByDay[key] else { pending.append(date); continue }
            if rebuildState.dayKeys.contains(key), (try? await history.hasStarted(draft.id)) != true {
                pending.append(date)
                continue
            }
            if (try? await history.needsWeeklyUpdate(draft, preferences: preferences,
                                                     catalogSHA256: draft.weeklyCatalogSHA256 ?? bgeCatalog.identity,
                                                     plannerVersion: weeklyModel?.weeklyComposer.plannerVersion)) == true {
                pending.append(date)
            }
        }
        return pending
    }
    private func buildPendingWeek() async {
        // A day may be started or logged while Qwen is running. Replan once with the new fixed days.
        for attempt in 1...2 {
            rebuildState.syncWeek(currentWeekKey())
            let snapshot = preferences
            let requestToken = rebuildState.token
            let dates = await daysToBuild()
            if dates.isEmpty && generationFailures.isEmpty && rebuildState.token == requestToken {
                rebuildState.clearRequest()
                if pendingRebuildUndo?.token == requestToken { pendingRebuildUndo = nil }
            }
            guard !Task.isCancelled, !dates.isEmpty, snapshot == preferences else {
                if pendingRebuildUndo?.token == requestToken { pendingRebuildUndo = nil }
                return
            }
            activeDayKeys = Set(dates.map { WeeklyPlanner.dayKey($0) })
            defer { activeDayKeys.removeAll() }
            do {
                if try await buildWeek(dates, preferences: snapshot, requestToken: requestToken) { return }
                if attempt == 2 {
                    if pendingRebuildUndo?.token == requestToken { pendingRebuildUndo = nil }
                    for date in await daysToBuild() {
                        generationFailures[WeeklyPlanner.dayKey(date)] = String(localized: "Your week changed while planning. Try again.")
                    }
                }
            } catch is CancellationError {
                if pendingRebuildUndo?.token == requestToken { pendingRebuildUndo = nil }
                return
            }
            catch {
                if pendingRebuildUndo?.token == requestToken { pendingRebuildUndo = nil }
                if snapshot == preferences && !Task.isCancelled {
                    for key in activeDayKeys { generationFailures[key] = error.userMessage }
                }
                return
            }
        }
    }

    private func buildWeek(_ dates: [Date], preferences snapshot: TrainingPreferences, requestToken: Int) async throws -> Bool {
        guard let history, let agent else { throw WorkoutError.modelUnavailable }
        let week = WeeklyPlanner.days(containing: dates[0])
        let weekKeys = Set(week.map { WeeklyPlanner.dayKey($0) })
        let fixed = (drafts + logs.map(\.session)).filter { weekKeys.contains($0.dayKey) && !activeDayKeys.contains($0.dayKey) }
        let expected = Dictionary(uniqueKeysWithValues: drafts.map { ($0.dayKey, $0) })
        guard let inference = weeklyModel else {
            #if DEBUG && targetEnvironment(simulator)
            throw AssetError.invalid("Run WorkoutBuddy on a physical device for on-device weekly planning.")
            #else
            throw WorkoutError.modelUnavailable
            #endif
        }
        let salt = rebuildState.counter > 0 ? "r\(rebuildState.counter)" : nil
        let seed = WeeklyPlanner.weekSeed(weekStartKey: WeeklyPlanner.dayKey(week[0]), salt: salt)
        let index = BGEWeeklySearch(catalog: bgeCatalog, model: inference, catalogVersion: catalogVersion,
                                    weekSeed: seed, rules: generationRules, demos: workoutDemos,
                                    equipment: snapshot.equipment, lowImpactOnly: snapshot.lowImpactOnly,
                                    hiitWorkSeconds: snapshot.hiitWorkSeconds, hiitRestSeconds: snapshot.hiitRestSeconds,
                                    excluded: snapshot.excludedExerciseIDs.union(snapshot.excludedTags))
        let generated = try await agent.generateWeek(dates: dates, fixed: fixed, preferences: snapshot,
                                                     model: inference, index: index,
                                                     avoidRoutineIDs: rebuildState.avoidRoutineIDs,
                                                     weekNote: rebuildState.weekNote?.english,
                                                     originalWeekNote: rebuildState.weekNote?.original,
                                                     seedSalt: salt,
                                                     priorAvoidMoveIDs: rebuildState.recentAvoidMoveIDs)
        var sessions = generated.sessions
        for i in sessions.indices { sessions[i].assetReleaseSHA256 = releaseSHA }
        try Task.checkCancellation()
        guard WeeklyPlanner.dayKey(week[0]) == currentWeekKey() else { return false }
        let saved = try await history.replaceDrafts(sessions, expected: expected, preferences: snapshot,
                                             fixed: Dictionary(uniqueKeysWithValues: fixed.map { ($0.dayKey, $0.id) }))
        var candidateUndo: RebuildUndo?
        if saved && rebuildState.token == requestToken {
            rebuildState.clearRequest()
            if let pending = pendingRebuildUndo, pending.token == requestToken {
                pendingRebuildUndo = nil
                if sessions.count == 1, let replacement = sessions.first,
                   replacement.dayKey == pending.dayKey,
                   replacement.id != pending.previous.id,
                   pending.previous.preferences == snapshot {
                    candidateUndo = RebuildUndo(
                        dayKey: pending.dayKey,
                        dayName: pending.dayName,
                        previous: pending.previous,
                        replacementID: replacement.id
                    )
                }
            }
        }
        try await reload()
        if let candidateUndo {
            readyRebuildUndo = candidateUndo
        }
        return saved
    }

    func releaseInferenceMemory(underPressure: Bool = false) {
        if underPressure {
            for key in activeDayKeys { generationFailures[key] = String(localized: "Planning paused because memory was low. Try again.") }
        }
        needsAnotherGenerationPass = false
        generationTask?.cancel()
        Task { await localModel?.releaseMemory(); await bgeCatalog.unload() }
    }
    func saveLog(_ log: WorkoutLog) async -> Bool {
        clearRebuildUndo()
        do { try await history?.saveWorkoutLog(log); try await reload(); return true }
        catch { self.error = error.userMessage; return false }
    }
    func deletePersonalData() async {
        clearRebuildUndo()
        dailyWarmupOverrides.removeAll()
        standaloneWarmupCache.removeAll()
        athleteAvatar = .male
        UserDefaults.standard.removeObject(forKey: Self.athleteAvatarDefaultsKey)
        await cancelGeneration()
        rebuildState = RebuildState()
        do {
            if let history { try await history.deletePersonalData() }
            else if let stateRoot {
                for name in ["history.sqlite", "history.sqlite-wal", "history.sqlite-shm"] {
                    let file = stateRoot.appending(path: name)
                    if FileManager.default.fileExists(atPath: file.path) { try FileManager.default.removeItem(at: file) }
                }
            }
            for name in ["WorkoutBuddy-Journal.json", "WorkoutBuddy-Recovery.json"] {
                let url = URL.temporaryDirectory.appending(path: name)
                if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
            }
            recoveryURL = nil
            try await reload()
            if !isReady { await start() }
        } catch { self.error = error.userMessage }
    }
    func exportRecovery() async {
        do {
            guard let data = try await history?.recoveryExport() else { throw WorkoutError.database("History is not readable") }
            let url = URL.temporaryDirectory.appending(path: "WorkoutBuddy-Recovery.json")
            try data.write(to: url, options: [.atomic, .completeFileProtection])
            recoveryURL = url
        } catch { self.error = error.userMessage }
    }
}

#if DEBUG && targetEnvironment(simulator)
/// Exercise the real planner and persistence without MLX on the simulator.
private struct WeeklyUIFixture: WeeklyDecisionModel, CoachDecisionReading {
    let usesStateAnnotatedScoring = true

    var weeklyComposer: WeeklyComposer {
        ProcessInfo.processInfo.arguments.contains("--superset-test") ? .coach(self) : .search
    }

    func coachDecision(for note: String) throws -> CoachDecision {
        let url = WeeklyAssets.decisionDirectory.appending(path: "labels.json")
        let labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: url))
        let active: Set<String> = ["session_flow.antagonist_superset", "variety_vs_repeat.balanced",
                                   "movement_complexity.standard"]
        return try CoachDecision(logits: labels.map { active.contains($0) ? 1 : -1 }, labels: labels)
    }

    private var conditioning: String? {
        guard ProcessInfo.processInfo.arguments.contains("--coaching-test") else { return nil }
        return ProcessInfo.processInfo.arguments.contains("--motion-test") ? "One dumbbell flow" : "Low impact punch challenge"
    }

    func searchAction(_ prompt: String) throws -> String {
        if !prompt.contains("Round 1.") { return #"{"finish":true}"# }
        guard let schedule = prompt.components(separatedBy: "\n").first(where: { $0.hasPrefix("Schedule: ") }) else {
            throw WorkoutError.invalidProposal
        }
        let days = schedule.dropFirst("Schedule: ".count).components(separatedBy: ", ")
        // Ask for the fixture before retrieval trims the candidates available to the scorer.
        let queries = Dictionary(uniqueKeysWithValues: days.map { day in
            (String(day.prefix(3)), day.contains(" hiit ") ? conditioning ?? day : day)
        })
        return String(decoding: try JSONEncoder().encode(["search": queries]), as: UTF8.self)
    }
    func preferenceScore(_ prompt: String) -> Float {
        guard let conditioning else { return 0 }
        let candidate = prompt.components(separatedBy: "\n").last ?? ""
        return candidate.contains("Row and bodyweight finish") || candidate.contains(conditioning) ? 1 : 0
    }
}
#endif
