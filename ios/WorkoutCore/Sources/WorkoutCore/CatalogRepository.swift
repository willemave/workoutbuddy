import Foundation

public actor CatalogRepository {
    private let db: SQLiteConnection
    private let decoder = JSONDecoder()
    private var cachedIDs: Set<String>?
    public init(url: URL) throws {
        db = try SQLiteConnection(url: url, readOnly: true)
        guard try db.rows("SELECT value FROM catalog_metadata WHERE key='schema_version'").first?["value"] == "2" else {
            throw WorkoutError.database("Unsupported catalog version")
        }
    }
    public func validateIntegrity(expectedCount: Int, version: String) throws {
        guard try db.rows("PRAGMA quick_check").first?.values.first == "ok",
              try count() == expectedCount,
              try db.rows("SELECT value FROM catalog_metadata WHERE key='data_version'").first?["value"] == version else {
            throw WorkoutError.database("Downloaded catalog failed compatibility checks")
        }
        // Validate the projected fields on activation, including exercises outside the rule set.
        let fields = try db.rows("SELECT id, display_name, image_url, equipment_json FROM exercise_catalog")
        guard fields.count == expectedCount else { throw WorkoutError.database("Incomplete exercise catalog") }
        for row in fields { _ = try decode(row) }
        _ = try search("squat", limit: 1)
    }
    public func count() throws -> Int { Int(try db.rows("SELECT count(*) AS n FROM exercises").first?["n"] ?? "0") ?? 0 }
    /// Library results use the installed variant's equipment, even when the source describes a different version.
    public func search(_ query: String, demos: WorkoutDemos, limit: Int = 40, offset: Int = 0) throws -> [Exercise] {
        let term = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if let gear = EquipmentParser.options.first(where: { $0.caseInsensitiveCompare(term) == .orderedSame }) {
            let matches = Set(demos.tracks.compactMap { id, track in
                track.equipment.contains { RoutineCardMetadata.equipmentName($0) == gear } ? id : nil
            })
            return try search("", restrictedTo: matches, limit: limit, offset: offset).map(demos.exercise)
        }
        return try search(query, restrictedTo: Set(demos.tracks.keys), limit: limit, offset: offset).map(demos.exercise)
    }

    public func search(_ query: String, restrictedTo ids: Set<String>? = nil,
                       limit: Int = 40, offset: Int = 0) throws -> [Exercise] {
        let term = query.prefix(200).trimmingCharacters(in: .whitespacesAndNewlines)
        let tokens = term.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).prefix(12)
        let fts = tokens.map { "\"\($0)\"*" }.joined(separator: " AND ")
        var sql = "SELECT c.* FROM exercise_catalog c"
        var predicates: [String] = []
        var arguments: [String] = []
        if !fts.isEmpty {
            sql += " JOIN exercise_fts f ON c.rowid=f.rowid"
            predicates.append("exercise_fts MATCH ?")
            arguments.append(fts)
        }
        if let ids {
            guard !ids.isEmpty else { return [] }
            // Filter before LIMIT so an entire page of other exercises cannot hide a demo.
            predicates.append("c.id IN (SELECT value FROM json_each(?))")
            arguments.append(String(decoding: try JSONEncoder().encode(ids), as: UTF8.self))
        }
        if !predicates.isEmpty { sql += " WHERE " + predicates.joined(separator: " AND ") }
        if fts.isEmpty {
            sql += " ORDER BY c.display_name, c.rowid"
        } else {
            sql += " ORDER BY (c.display_name = ? COLLATE NOCASE) DESC, bm25(exercise_fts,8,6,5,1,2,2,2,1), c.id"
            arguments.append(term)
        }
        arguments += [String(min(max(limit, 1), 100)), String(max(0, offset))]
        let rows = try db.rows(sql + " LIMIT ? OFFSET ?", arguments)
        return try rows.map(decode)
    }
    public func allIDs() throws -> Set<String> {
        if let cachedIDs { return cachedIDs }
        let ids = Set(try db.rows("SELECT id FROM exercise_catalog").compactMap { $0["id"] })
        cachedIDs = ids
        return ids
    }
    func containsAll(ids: [String]) throws -> Bool {
        let json = String(decoding: try JSONEncoder().encode(ids), as: UTF8.self)
        let rows = try db.rows("SELECT count(*) AS n FROM exercise_catalog WHERE id IN (SELECT value FROM json_each(?))", [json])
        return rows.first?["n"] == String(ids.count)
    }
    public func exercises(ids: Set<String>) throws -> [Exercise] {
        guard !ids.isEmpty else { return [] }
        let placeholders = Array(repeating: "?", count: ids.count).joined(separator: ",")
        return try db.rows("SELECT * FROM exercise_catalog WHERE id IN (\(placeholders))", Array(ids)).map(decode)
    }
    public func allExercises() throws -> [Exercise] {
        try db.rows("SELECT * FROM exercise_catalog ORDER BY id").map(decode)
    }
    public func exercise(id: String) throws -> Exercise? {
        try db.rows("SELECT * FROM exercise_catalog WHERE id=?", [id]).first.map(decode)
    }
    private func decode(_ row: [String: String]) throws -> Exercise {
        guard let id = row["id"], let name = row["display_name"],
              let image = row["image_url"].flatMap(URL.init(string:)), image.scheme == "https",
              let equipmentJSON = row["equipment_json"]?.data(using: .utf8) else {
            throw WorkoutError.database("Malformed exercise")
        }
        return Exercise(id: id, name: name, description: row["description"] ?? "", imageURL: image,
                        imageAlt: row["image_alt"] ?? name,
                        equipment: try decoder.decode([String].self, from: equipmentJSON),
                        sourceURL: row["source_url"].flatMap(URL.init(string:)))
    }
}
