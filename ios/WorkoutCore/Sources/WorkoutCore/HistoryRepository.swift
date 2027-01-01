import Foundation

public actor HistoryRepository {
    private let db: SQLiteConnection
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    public init(url: URL) throws {
        let connection = try SQLiteConnection(url: url, readOnly: false)
        let version = Int(try connection.rows("PRAGMA user_version").first?["user_version"] ?? "0") ?? 0
        guard version <= 1 else { throw WorkoutError.database("Newer history schema; update the app") }
        if version == 0 {
            try connection.transaction {
                try connection.execute("CREATE TABLE preferences (id INTEGER PRIMARY KEY CHECK(id=1), json TEXT NOT NULL)")
                try connection.execute("CREATE TABLE drafts (id TEXT PRIMARY KEY, day_key TEXT NOT NULL UNIQUE, created REAL NOT NULL, json TEXT NOT NULL)")
                try connection.execute("CREATE TABLE logs (id TEXT PRIMARY KEY, day_key TEXT NOT NULL UNIQUE, finished REAL NOT NULL, json TEXT NOT NULL)")
                try connection.execute("CREATE TABLE timers (id TEXT PRIMARY KEY REFERENCES drafts(id) ON DELETE CASCADE, json TEXT NOT NULL)")
                try connection.execute("PRAGMA user_version=1")
            }
        }
        try connection.execute("CREATE INDEX IF NOT EXISTS idx_logs_finished ON logs(finished DESC)")
        try connection.execute("CREATE TABLE IF NOT EXISTS swaps (session TEXT, slot INTEGER, kind TEXT, rejected TEXT, replacement TEXT, PRIMARY KEY(session, slot))")
        db = connection
    }
    public func snapshot() throws -> (TrainingPreferences, [WorkoutSession], [WorkoutLog]) {
        var snapshot: (TrainingPreferences, [WorkoutSession], [WorkoutLog])?
        try db.transaction(readOnly: true) {
            let prefs = try preferences()
            let visible = try drafts().filter { draft in
                let calendar = WeeklyPlanner.calendar(timeZone: TimeZone(identifier: draft.timeZoneID) ?? .current)
                if prefs.weekdays[calendar.component(.weekday, from: draft.scheduledAt)] != nil { return true }
                return try hasStarted(draft.id)
            }
            snapshot = try (prefs, visible, recent(limit: 1000))
        }
        guard let snapshot else { throw WorkoutError.database("Could not read workout history") }
        return snapshot
    }
    public func preferences() throws -> TrainingPreferences {
        guard let json = try db.rows("SELECT json FROM preferences WHERE id=1").first?["json"] else { return TrainingPreferences() }
        let preferences = try decode(TrainingPreferences.self, json)
        try preferences.validate()
        return preferences
    }
    public func savePreferences(_ preferences: TrainingPreferences) throws {
        try preferences.validate()
        try db.transaction {
            try pruneUnstarted(preferences, before: "")
            try db.execute("INSERT INTO preferences(id,json) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET json=excluded.json", [try encode(preferences)])
        }
    }

    public func reconcileWeek(containing date: Date) throws {
        let startKey = WeeklyPlanner.dayKey(WeeklyPlanner.days(containing: date)[0])
        try db.transaction { try pruneUnstarted(preferences(), before: startKey) }
    }

    private func pruneUnstarted(_ preferences: TrainingPreferences, before startKey: String) throws {
        let rows = try db.rows("SELECT id, day_key, CAST(strftime('%w', day_key) AS INTEGER) + 1 AS weekday FROM drafts")
        for row in rows {
            guard let key = row["day_key"], let weekday = row["weekday"].flatMap(Int.init),
                  let id = row["id"].flatMap(UUID.init(uuidString:)) else { throw WorkoutError.database("Invalid draft date or ID") }
            if key < startKey || preferences.weekdays[weekday] == nil {
                if try !hasStarted(id) { try discardDraft(id: id) }
            }
        }
    }
    public func saveDraft(_ session: WorkoutSession) throws {
        guard try db.rows("SELECT id FROM logs WHERE id=?", [session.id.uuidString]).isEmpty else { throw WorkoutError.invalidProposal }
        try db.execute("INSERT INTO drafts(id,day_key,created,json) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET json=excluded.json",
                       [session.id.uuidString, session.dayKey, String(session.createdAt.timeIntervalSince1970), try encode(session)])
    }
    /// Compare-and-swap the complete batch. A preference edit, log or started timer
    /// during model inference invalidates the plan without discarding any drafts.
    public func replaceDrafts(_ sessions: [WorkoutSession], expected: [String: WorkoutSession],
                              preferences snapshot: TrainingPreferences, fixed: [String: UUID] = [:]) throws -> Bool {
        var saved = false
        try db.transaction {
            try Task.checkCancellation()
            guard try preferences() == snapshot, !sessions.isEmpty,
                  Set(sessions.map(\.dayKey)).count == sessions.count else { return }
            for (key, id) in fixed {
                let rows = try db.rows("SELECT id FROM drafts WHERE day_key=? UNION ALL SELECT id FROM logs WHERE day_key=?", [key, key])
                guard rows.count == 1, rows.first?["id"] == id.uuidString else { return }
            }
            for session in sessions {
                guard session.preferences == snapshot,
                      try db.rows("SELECT id FROM logs WHERE day_key=?", [session.dayKey]).isEmpty else { return }
                // A warm-up edit keeps the draft ID. Compare the full snapshot before replacing it.
                let json = try db.rows("SELECT json FROM drafts WHERE day_key=?", [session.dayKey]).first?["json"]
                let stored = try json.map { try decode(WorkoutSession.self, $0) }
                guard stored == expected[session.dayKey] else { return }
                if let stored, try hasStarted(stored.id) { return }
            }
            for session in sessions {
                if let id = expected[session.dayKey]?.id { try discardDraft(id: id) }
                try saveDraft(session)
            }
            saved = true
        }
        return saved
    }
    public func hasStarted(_ id: UUID) throws -> Bool {
        let state = try timer(for: id)
        return state.isRunning || state.elapsedBeforeStart > 0
    }
    public func needsWeeklyUpdate(_ draft: WorkoutSession, preferences: TrainingPreferences, catalogSHA256: String,
                                  plannerVersion: Int? = nil) throws -> Bool {
        let versionChanged = plannerVersion != nil && draft.plannerVersion != plannerVersion
        guard draft.preferences != preferences || draft.weeklyCatalogSHA256 != catalogSHA256 || versionChanged else { return false }
        return try !hasStarted(draft.id)
    }
    public func openDraft(_ id: UUID) throws {
        try db.transaction {
            guard !(try db.rows("SELECT id FROM drafts WHERE id=?", [id.uuidString])).isEmpty else {
                throw WorkoutError.draftUnavailable
            }
            var state = try timer(for: id)
            if state.elapsedBeforeStart == 0 && !state.isRunning {
                state.start(); try saveTimer(state, for: id)
            }
        }
    }
    /// Atomically replaces a single exercise in an unstarted, unlogged draft while preserving timing and other items.
    public func replaceDraftItem(sessionID: UUID, itemID: String, with exercise: Exercise,
                                 instruction: String) throws -> (session: WorkoutSession, itemID: String) {
        var updated: (WorkoutSession, String)?
        try db.transaction {
            let key = sessionID.uuidString
            guard try db.rows("SELECT id FROM logs WHERE id=?", [key]).isEmpty,
                  try !hasStarted(sessionID),
                  let json = try db.rows("SELECT json FROM drafts WHERE id=?", [key]).first?["json"] else {
                throw WorkoutError.draftUnavailable
            }
            var session = try decode(WorkoutSession.self, json)
            guard try db.rows("SELECT id FROM logs WHERE day_key=?", [session.dayKey]).isEmpty,
                  let index = session.items.firstIndex(where: { $0.id == itemID }) else {
                throw WorkoutError.draftUnavailable
            }
            let hasDuplicate = session.items.enumerated().contains { $0.offset != index && $0.element.exercise.id == exercise.id }
            // Preserve the original across repeated swaps. Undo cancels the correction.
            try db.execute("""
                INSERT INTO swaps VALUES(?,?,?,?,?) ON CONFLICT(session,slot)
                DO UPDATE SET replacement=excluded.replacement
                """, [key, String(index), session.kind.rawValue, session.items[index].exercise.id, exercise.id])
            try db.execute("DELETE FROM swaps WHERE session=? AND rejected=replacement", [key])
            session.items[index].exercise = exercise
            session.items[index].instruction = instruction
            session.items[index].occurrenceID = hasDuplicate ? "\(exercise.id)#\(index)" : nil
            if session.kind == .zone2 && session.items.count == 1 {
                session.sourceRoutineID = "activity-\(exercise.id)"
            }
            try db.execute("UPDATE drafts SET json=? WHERE id=?", [try encode(session), key])
            updated = (session, session.items[index].id)
        }
        guard let result = updated else { throw WorkoutError.draftUnavailable }
        return result
    }
    public func drafts() throws -> [WorkoutSession] {
        try db.rows("SELECT json FROM drafts ORDER BY created DESC").map { try decode(WorkoutSession.self, $0["json"]!) }
    }
    public func discardDraft(id: UUID) throws { try db.execute("DELETE FROM drafts WHERE id=?", [id.uuidString]) }
    public func recent(limit: Int = 100) throws -> [WorkoutLog] {
        try db.rows("SELECT json FROM logs ORDER BY finished DESC LIMIT ?", [String(min(max(limit, 1), 1000))])
            .map { try decode(WorkoutLog.self, $0["json"]!) }
    }
    // Completion is the only write tool; called by the explicit Save log action.
    // A retry with the same session ID is idempotent and cannot replace a saved log.
    public func saveWorkoutLog(_ log: WorkoutLog) throws {
        try log.validate()
        try db.transaction {
            let id = log.id.uuidString
            if try db.rows("SELECT id FROM logs WHERE id=?", [id]).isEmpty {
                guard let json = try db.rows("SELECT json FROM drafts WHERE id=?", [id]).first?["json"],
                      try decode(WorkoutSession.self, json) == log.session else { throw WorkoutError.invalidLog }
                try db.execute("INSERT INTO logs(id,day_key,finished,json) VALUES(?,?,?,?)", [id, log.session.dayKey, String(log.finishedAt.timeIntervalSince1970), try encode(log)])
            }
            try db.execute("DELETE FROM drafts WHERE id=?", [id])
        }
    }
    public func timer(for id: UUID) throws -> IntervalTimerState {
        guard let json = try db.rows("SELECT json FROM timers WHERE id=?", [id.uuidString]).first?["json"] else { return IntervalTimerState() }
        return try decode(IntervalTimerState.self, json)
    }
    public func saveTimer(_ timer: IntervalTimerState, for id: UUID) throws {
        try db.execute("INSERT INTO timers(id,json) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET json=excluded.json", [id.uuidString, try encode(timer)])
    }
    public func trainingFeedback(catalog: Set<String>) throws -> Data {
        let rows = try db.rows("""
            SELECT DISTINCT kind,rejected,replacement FROM swaps
            ORDER BY kind,rejected,replacement
            """)
        let swaps = try rows.map { row -> FeedbackExporter.Swap in
            guard let kind = WorkoutKind(rawValue: row["kind"] ?? ""),
                  let old = row["rejected"], let new = row["replacement"] else { throw WorkoutError.invalidLog }
            return .init(kind: kind, rejected: old, replacement: new)
        }
        return try FeedbackExporter.encode(swaps, excluded: preferences().excludedExerciseIDs, catalog: catalog)
    }
    public func deletePersonalData() throws {
        try db.transaction {
            try db.execute("DELETE FROM drafts")
            try db.execute("DELETE FROM swaps")
            try db.execute("DELETE FROM logs")
            try db.execute("DELETE FROM preferences")
        }
        try db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        try db.execute("VACUUM")
        try db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    }
    public func recoveryExport() throws -> Data {
        let tables = ["preferences", "drafts", "logs", "timers"]
        var payload: [String: [[String: String]]] = [:]
        for table in tables { payload[table] = try db.rows("SELECT * FROM " + table) }
        return try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
    }
    public func exportJSON() throws -> String {
        try encode(db.rows("SELECT json FROM logs ORDER BY finished DESC").map { try decode(WorkoutLog.self, $0["json"]!) })
    }
    private func encode<T: Encodable>(_ value: T) throws -> String { String(decoding: try encoder.encode(value), as: UTF8.self) }
    private func decode<T: Decodable>(_ type: T.Type, _ value: String) throws -> T { try decoder.decode(type, from: Data(value.utf8)) }
}

extension HistoryRepository {
    func commitCustomization(_ next: WorkoutSession, replacing draft: WorkoutSession) throws {
        try db.transaction {
            try Task.checkCancellation()
            guard try preferences() == draft.preferences, try !hasStarted(draft.id),
                  try db.rows("SELECT id FROM logs WHERE day_key=?", [draft.dayKey]).isEmpty,
                  let json = try db.rows("SELECT json FROM drafts WHERE id=?", [draft.id.uuidString]).first?["json"],
                  try decode(WorkoutSession.self, json) == draft else { throw WorkoutError.draftUnavailable }
            if next.id != draft.id { try discardDraft(id: draft.id) }
            try saveDraft(next)
        }
    }
}
