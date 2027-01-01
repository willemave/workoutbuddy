import Foundation
import CSQLite

// Confined to the owning repository actor; never shared across executors.
final class SQLiteConnection {
    private var handle: OpaquePointer?
    init(url: URL, readOnly: Bool) throws {
        let flags = readOnly ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE
        guard sqlite3_open_v2(url.path, &handle, flags | SQLITE_OPEN_FULLMUTEX, nil) == SQLITE_OK else {
            let message = handle.map { String(cString: sqlite3_errmsg($0)) } ?? "Cannot open database"
            sqlite3_close(handle); handle = nil
            throw WorkoutError.database(message)
        }
        sqlite3_busy_timeout(handle, 3000)
        if !readOnly { try execute("PRAGMA foreign_keys=ON"); try execute("PRAGMA journal_mode=WAL"); try execute("PRAGMA secure_delete=ON") }
    }
    deinit { sqlite3_close(handle) }
    func execute(_ sql: String, _ bindings: [String] = []) throws {
        _ = try rows(sql, bindings)
    }
    func rows(_ sql: String, _ bindings: [String] = []) throws -> [[String: String]] {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(handle, sql, -1, &statement, nil) == SQLITE_OK else { throw failure() }
        defer { sqlite3_finalize(statement) }
        guard Int(sqlite3_bind_parameter_count(statement)) == bindings.count else { throw WorkoutError.database("Binding count mismatch") }
        for (index, value) in bindings.enumerated() {
            let result = value.withCString { sqlite3_bind_text(statement, Int32(index + 1), $0, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self)) }
            guard result == SQLITE_OK else { throw failure() }
        }
        var result: [[String: String]] = []
        while true {
            let status = sqlite3_step(statement)
            if status == SQLITE_DONE { return result }
            guard status == SQLITE_ROW else { throw failure() }
            var row: [String: String] = [:]
            for index in 0..<sqlite3_column_count(statement) {
                if let value = sqlite3_column_text(statement, index) {
                    row[String(cString: sqlite3_column_name(statement, index))] = String(cString: value)
                }
            }
            result.append(row)
        }
    }
    func transaction(readOnly: Bool = false, _ work: () throws -> Void) throws {
        try execute(readOnly ? "BEGIN DEFERRED" : "BEGIN IMMEDIATE")
        do { try work(); try execute("COMMIT") }
        catch { try? execute("ROLLBACK"); throw error }
    }
    private func failure() -> WorkoutError { .database(String(cString: sqlite3_errmsg(handle))) }
}
