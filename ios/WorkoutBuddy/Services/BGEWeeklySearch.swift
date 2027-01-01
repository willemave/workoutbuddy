import Accelerate
import CoreML
import CryptoKit
import Foundation
import Tokenizers
import WorkoutCore

/// Immutable release companion. The digest covers row order, model identity and both vector tables.
actor BGEWeeklyCatalog {
    nonisolated let identity: String
    private let directory: URL
    private let search: URL
    private struct Manifest: Decodable {
        let revision, checkpoint, prefix, head, catalogVersion: String
        let dimensions, length, exercises, sources: Int
        let files: [String: String]
    }
    private struct Source: Decodable {
        let id, title, source: String
        let minutes: Int
        let gear: [String]
        let moves: [RoutineCard.Move]
        let programKind: WorkoutKind?
        let priority: StrengthPriority?
    }
    private struct CatalogTables {
        let manifest: Manifest
        let exercises: [WeeklyExerciseHit]
        let exercisesByID: [String: WeeklyExerciseHit]
        let indexByID: [String: Int]
        let ids: Set<String>
        let sources: [Source]
        let exerciseVectors, sourceVectors: Data
    }
    private struct Loaded {
        let tables: CatalogTables
        let model: MLModel
        let tokenizer: any Tokenizer
        var manifest: Manifest { tables.manifest }
        var exercises: [WeeklyExerciseHit] { tables.exercises }
        var exercisesByID: [String: WeeklyExerciseHit] { tables.exercisesByID }
        var ids: Set<String> { tables.ids }
        var sources: [Source] { tables.sources }
        var exerciseVectors: Data { tables.exerciseVectors }
        var sourceVectors: Data { tables.sourceVectors }
    }
    private struct SourceTraits {
        let equipment: Set<String>
        let highImpact, strength, hiit: Bool
        let exclusionTags: Set<String>
        init(_ source: Source, rules: [String: GenerationRule], exercises: [String: WeeklyExerciseHit]) {
            let ids = source.moves.map(\.id)
            equipment = RoutineCardMetadata.requiredEquipment(cardGear: source.gear, moveIDs: ids, rules: rules)
            exclusionTags = Set(ids.flatMap { rules[$0]?.exclusionTags ?? [] })
                .union(ids.flatMap { exercises[$0]?.exclusionTags ?? [] })
            highImpact = ids.contains { rules[$0]?.impact == "high" || exercises[$0]?.highImpact == true }
            strength = RoutineCardMetadata.matchesKind(title: source.title, moveIDs: ids, kind: .strength, rules: rules)
            hiit = source.programKind != .strength && RoutineCardMetadata.matchesKind(title: source.title, moveIDs: ids, kind: .hiit, rules: rules)
        }
    }
    private var sourceTraits: (rules: [String: GenerationRule], values: [SourceTraits?])?
    private let root: URL
    private let bgeModelDirectory: URL?
    private var tables: CatalogTables?
    private var loaded: Loaded?
    init(resources: URL, content: ContentAssets? = nil, bgeModelDirectory: URL? = nil) {
        root = resources
        self.bgeModelDirectory = bgeModelDirectory
        directory = content?.catalog ?? resources.appending(path: "WeeklyCatalog")
        search = content?.search ?? WeeklyAssets.directory
        let data = try? Data(contentsOf: directory.appending(path: "manifest.json"))
        identity = data.map { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() } ?? ""
    }
    func verify(version: String, ids: Set<String>) async throws {
        guard try await load(version: version).tables.ids == ids else { throw AssetError.invalid("Exercise index mismatch") }
        unload()
    }
    var isLoaded: Bool { loaded != nil || tables != nil }
    func unload() { loaded = nil; tables = nil; sourceTraits = nil }

    private func checked(_ url: URL, _ expected: String?) throws -> Data {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        guard hash == expected else { throw AssetError.invalid("BGE checksum failed: " + url.lastPathComponent) }
        return data
    }

    private func traits(for rules: [String: GenerationRule], in db: CatalogTables) -> [SourceTraits?] {
        if let sourceTraits, sourceTraits.rules == rules { return sourceTraits.values }
        let values = db.sources.map { source -> SourceTraits? in
            guard let first = source.moves.first, source.moves.contains(where: { $0.id != first.id }) else { return nil }
            return SourceTraits(source, rules: rules, exercises: db.exercisesByID)
        }
        sourceTraits = (rules, values)
        return values
    }

    private func loadTables(version: String) throws -> CatalogTables {
        if let existing = tables ?? loaded?.tables {
            guard existing.manifest.catalogVersion == version else { throw AssetError.invalid("BGE catalog version mismatch") }
            return existing
        }
        let dir = directory
        let decoder = JSONDecoder()
        let manifest = try decoder.decode(Manifest.self, from: checked(dir.appending(path: "manifest.json"), identity))
        guard manifest.dimensions == 384, manifest.length == 256, manifest.catalogVersion == version else {
            throw AssetError.invalid("Unsupported weekly catalog or encoder")
        }
        _ = try checked(search.appending(path: "head.json"), manifest.head)
        func asset(_ name: String) throws -> Data { try checked(dir.appending(path: name), manifest.files[name]) }
        let exercises = try decoder.decode([WeeklyExerciseHit].self, from: asset("exercise.json"))
        let sources = try decoder.decode([Source].self, from: asset("source.json"))
        let ids = Set(exercises.map(\.id))
        let ev = try asset("exercise.bin"), sv = try asset("source.bin")
        guard ids.count == manifest.exercises, exercises.count == manifest.exercises,
              sources.count == manifest.sources, Set(sources.map(\.id)).count == sources.count,
              sources.allSatisfy({ $0.moves.allSatisfy { ids.contains($0.id) } }),
              ev.count == exercises.count * 384 * 4, sv.count == sources.count * 384 * 4,
              [ev, sv].allSatisfy({ data in
                  data.withUnsafeBytes { $0.bindMemory(to: Float.self).allSatisfy(\.isFinite) }
              }) else {
            throw AssetError.invalid("Weekly catalog rows differ from the vector index")
        }
        let exercisesByID = Dictionary(uniqueKeysWithValues: exercises.map { ($0.id, $0) })
        let indexByID = Dictionary(uniqueKeysWithValues: exercises.enumerated().map { ($0.element.id, $0.offset) })
        let result = CatalogTables(manifest: manifest, exercises: exercises, exercisesByID: exercisesByID,
                                   indexByID: indexByID, ids: ids, sources: sources, exerciseVectors: ev, sourceVectors: sv)
        tables = result
        return result
    }

    private func load(version: String) async throws -> Loaded {
        if let loaded {
            guard loaded.manifest.catalogVersion == version else { throw AssetError.invalid("BGE catalog version mismatch") }
            return loaded
        }
        let tables = try loadTables(version: version)
        let dir = directory
        for name in ["tokenizer.json", "tokenizer_config.json", "config.json"] { _ = try checked(dir.appending(path: name), tables.manifest.files[name]) }
        let tokenizer = try await AutoTokenizer.from(modelFolder: dir)
        try Task.checkCancellation()
        if let loaded { return loaded }
        let config = MLModelConfiguration()
        #if targetEnvironment(simulator)
        config.computeUnits = .cpuOnly
        #else
        config.computeUnits = .cpuAndNeuralEngine
        #endif
        let model = try await loadCoreMLModel(configuration: config)
        guard let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String],
              metadata["bge_revision"] == tables.manifest.revision, metadata["checkpoint_sha256"] == tables.manifest.checkpoint else {
            throw AssetError.invalid("BGE encoder and catalog use different checkpoints")
        }
        let result = Loaded(tables: tables, model: model, tokenizer: tokenizer)
        loaded = result
        return result
    }

    private func loadCoreMLModel(configuration: MLModelConfiguration) async throws -> MLModel {
        let manager = FileManager.default
        let bundled = root.appending(path: "WorkoutBGE.mlmodelc")
        if manager.fileExists(atPath: bundled.path) {
            return try MLModel(contentsOf: bundled, configuration: configuration)
        }
        guard let bgeModelDirectory else {
            throw AssetError.invalid("BGE embedder is not installed")
        }
        let cached = bgeModelDirectory.appending(path: "WorkoutBGE.mlmodelc")
        if manager.fileExists(atPath: cached.path) {
            if let model = try? MLModel(contentsOf: cached, configuration: configuration) {
                return model
            }
            // Recompile cleanly if an OS upgrade invalidated the cached .mlmodelc.
            try? manager.removeItem(at: cached)
        }
        let package = bgeModelDirectory.appending(path: "WorkoutBGE.mlpackage")
        guard manager.fileExists(atPath: package.path) else {
            throw AssetError.invalid("Missing downloaded WorkoutBGE.mlpackage")
        }
        let compiledTemp = try await MLModel.compileModel(at: package)
        defer { try? manager.removeItem(at: compiledTemp) }
        try Task.checkCancellation()
        // Re-check cache after suspension so concurrent callers reuse a finished compilation.
        if manager.fileExists(atPath: cached.path),
           let model = try? MLModel(contentsOf: cached, configuration: configuration) {
            return model
        }
        if manager.fileExists(atPath: cached.path) { try? manager.removeItem(at: cached) }
        try manager.moveItem(at: compiledTemp, to: cached)
        return try MLModel(contentsOf: cached, configuration: configuration)
    }

    private func embedding(_ text: String, in db: Loaded) throws -> [Float] {
        let length = db.manifest.length
        var ids = db.tokenizer.encode(text: db.manifest.prefix + text)
        if ids.count > length { ids = Array(ids.prefix(length - 1)) + ids.suffix(1) }
        let tokens = try MLMultiArray(shape: [1, NSNumber(value: length)], dataType: .int32)
        let mask = try MLMultiArray(shape: [1, NSNumber(value: length)], dataType: .int32)
        let tokensData = tokens.dataPointer.assumingMemoryBound(to: Int32.self)
        let maskData = mask.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<length {
            tokensData[i] = i < ids.count ? Int32(ids[i]) : 0
            maskData[i] = i < ids.count ? 1 : 0
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["input_ids": tokens, "attention_mask": mask])
        let output = try db.model.prediction(from: input)
        guard let array = output.featureValue(for: "embedding")?.multiArrayValue, array.count == 384 else {
            throw AssetError.invalid("Unexpected weekly query vector")
        }
        let v: [Float]
        if array.dataType == .float32, array.shape.last?.intValue == 384, array.strides.last?.intValue == 1 {
            v = Array(UnsafeBufferPointer(start: array.dataPointer.assumingMemoryBound(to: Float.self), count: 384))
        } else {
            v = (0..<384).map { array[$0].floatValue }
        }
        guard v.allSatisfy(\.isFinite), abs(vDSP.dot(v,v) - 1) < 0.01 else { throw AssetError.invalid("Invalid BGE query norm") }
        return v
    }

    private func rankedScores(_ query: [Float], vectors: Data) -> [(index: Int, score: Double)] {
        let count = vectors.count / (query.count * 4)
        var scores = [Float](repeating: 0, count: count)
        vectors.withUnsafeBytes { bytes in
            vDSP_mmul(bytes.bindMemory(to: Float.self).baseAddress!, 1, query, 1, &scores, 1,
                      vDSP_Length(count), 1, vDSP_Length(query.count))
        }
        let sorted = scores.indices.sorted { scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1] }
        return sorted.map { ($0, Double(scores[$0])) }
    }

    #if os(macOS)
    struct Probe: Encodable {
        let query: String
        let vector: [Float]
        let exercises, sources: [String]
    }
    func probe(_ query: String, version: String) async throws -> Probe {
        let db = try await load(version: version)
        let v = try embedding(query, in: db)
        return Probe(query: query, vector: v,
            exercises: rankedScores(v, vectors: db.exerciseVectors).prefix(20).map { db.exercises[$0.index].id },
            sources: rankedScores(v, vectors: db.sourceVectors).prefix(20).map { db.sources[$0.index].id })
    }
    #endif

    /// Fast offline replacement lookup using precomputed BGE exercise vectors (no Core ML or Qwen load).
    func similarExercises(to exerciseID: String, kind: WorkoutKind, version: String,
                          rules: [String: GenerationRule], demoIDs: Set<String>, equipment: Set<String>,
                          lowImpactOnly: Bool, excludedTags: Set<String> = [],
                          excluding excluded: Set<String>, limit: Int = 24) throws -> [String] {
        let db = try loadTables(version: version)
        let allowedGear = equipment.union(["Bodyweight"])
        var eligible = Set<String>()
        var pool = Set(rules.keys)
        if kind == .zone2 {
            pool.formUnion(RoutineCardMetadata.zone2EligibleIDs(rules: rules))
        } else {
            let sourceTraits = traits(for: rules, in: db)
            for (idx, source) in db.sources.enumerated() {
                guard let trait = sourceTraits[idx],
                      source.programKind == nil || source.programKind == kind,
                      kind == .strength ? trait.strength : trait.hiit,
                      trait.equipment.isSubset(of: allowedGear),
                      !lowImpactOnly || !trait.highImpact else { continue }
                pool.formUnion(source.moves.map(\.id))
            }
        }
        pool.formIntersection(demoIDs)
        for id in pool.subtracting(excluded) {
            guard id != "workout-instruction", id != "non-exercise-noise",
                  let hit = db.exercisesByID[id],
                  !lowImpactOnly || hit.highImpact != true,
                  excludedTags.isDisjoint(with: hit.exclusionTags ?? []),
                  RoutineCardMetadata.isSwapEligible(
                    exerciseID: id, title: hit.title, cardGear: hit.gear, kind: kind,
                    rules: rules, equipment: equipment, lowImpactOnly: lowImpactOnly, excludedTags: excludedTags
                  ) else { continue }
            eligible.insert(id)
        }
        guard !eligible.isEmpty else { return [] }
        if let sourceIdx = db.indexByID[exerciseID] {
            let dim = db.manifest.dimensions
            let start = sourceIdx * dim * 4
            let query: [Float] = db.exerciseVectors.withUnsafeBytes { raw in
                Array(UnsafeBufferPointer(start: raw.baseAddress!.advanced(by: start).assumingMemoryBound(to: Float.self), count: dim))
            }
            return rankedScores(query, vectors: db.exerciseVectors).lazy
                .map { db.exercises[$0.index].id }
                .filter { eligible.contains($0) }
                .prefix(limit)
                .map { $0 }
        }
        return Array(eligible.sorted().prefix(limit))
    }

    #if DEBUG && targetEnvironment(simulator)
    private func lexicalRankedScores(_ query: String, titles: [String]) -> [(index: Int, score: Double)] {
        let needle = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let queryTokens = Set(needle.split { !$0.isLetter && !$0.isNumber }.map(String.init))
        var scores = [Double](repeating: 0, count: titles.count)
        for (i, rawTitle) in titles.enumerated() {
            let hay = rawTitle.lowercased()
            if hay == needle {
                scores[i] = 1.0
            } else if !needle.isEmpty && hay.contains(needle) {
                scores[i] = 0.85
            } else if !queryTokens.isEmpty {
                let hayTokens = Set(hay.split { !$0.isLetter && !$0.isNumber }.map(String.init))
                let overlap = queryTokens.intersection(hayTokens).count
                scores[i] = overlap > 0 ? 0.8 * Double(overlap) / Double(queryTokens.count) : 0
            }
        }
        return scores.indices.sorted { scores[$0] == scores[$1] ? $0 < $1 : scores[$0] > scores[$1] }
            .map { ($0, scores[$0]) }
    }
    #endif

    func candidates(query: String, day: SearchDay, limit: Int, weekSeed: String,
                    version: String, available: Set<String>?, demoIDs: Set<String>,
                    rules: [String: GenerationRule],
                    equipment: Set<String>? = nil, lowImpactOnly: Bool = false,
                    excluded: Set<String> = [],
                    hiitWorkSeconds: Int = TrainingPreferences.defaultHIITWorkSeconds,
                    hiitRestSeconds: Int = TrainingPreferences.defaultHIITRestSeconds) async throws -> WeeklyCorpusCandidates {
        let tables: CatalogTables
        let er: [(index: Int, score: Double)]
        let sr: [(index: Int, score: Double)]
        #if DEBUG && targetEnvironment(simulator)
        let usesOfflineUIFixture = ProcessInfo.processInfo.arguments.contains("--uitesting")
            && bgeModelDirectory == nil
            && !FileManager.default.fileExists(atPath: root.appending(path: "WorkoutBGE.mlmodelc").path)
        if usesOfflineUIFixture {
            tables = try loadTables(version: version)
            if let available, available != tables.ids { throw AssetError.invalid("Installed exercises differ from BGE index") }
            er = lexicalRankedScores(query, titles: tables.exercises.map(\.title))
            sr = lexicalRankedScores(query, titles: tables.sources.map(\.title))
        } else {
            let db = try await load(version: version)
            tables = db.tables
            if let available, available != tables.ids { throw AssetError.invalid("Installed exercises differ from BGE index") }
            let vector = try embedding(query, in: db)
            try Task.checkCancellation()
            er = rankedScores(vector, vectors: tables.exerciseVectors)
            sr = rankedScores(vector, vectors: tables.sourceVectors)
        }
        #else
        let db = try await load(version: version)
        tables = db.tables
        if let available, available != tables.ids { throw AssetError.invalid("Installed exercises differ from BGE index") }
        let vector = try embedding(query, in: db)
        try Task.checkCancellation()
        er = rankedScores(vector, vectors: tables.exerciseVectors)
        sr = rankedScores(vector, vectors: tables.sourceVectors)
        #endif
        func allowed(_ id: String) -> Bool { demoIDs.contains(id) && !excluded.contains(id) }
        func allowed(_ hit: WeeklyExerciseHit) -> Bool {
            guard allowed(hit.id), excluded.isDisjoint(with: hit.exclusionTags ?? []),
                  !lowImpactOnly || hit.highImpact != true else { return false }
            return RoutineCardMetadata.isSwapEligible(exerciseID: hit.id, title: hit.title,
                cardGear: hit.gear, kind: day.kind, rules: rules, equipment: equipment ?? Set(hit.gear),
                lowImpactOnly: lowImpactOnly, excludedTags: excluded)
        }
        lazy var direct = er.lazy.compactMap { row -> (WeeklyExerciseHit, Double)? in
            let hit = tables.exercises[row.index]
            guard hit.id != "workout-instruction" && hit.id != "non-exercise-noise", allowed(hit) else { return nil }
            return (hit, row.score)
        }
        lazy var candidates = Array(direct.prefix(24))
        var cards: [RoutineCard] = []
        var cardScores: [Double] = []
        if day.kind == .zone2 {
            let cap = min(limit, 8)
            let z2Hits = Array(candidates.prefix(cap))
            let floor = (z2Hits.first?.1 ?? 0) - 0.08
            for (index, (hit, sim)) in z2Hits.enumerated() where index == 0 || sim >= floor {
                cards.append(RoutineCard(id: "activity-" + hit.id, title: hit.title, kind: day.kind, gear: hit.gear,
                    minutes: day.minutes, source: "catalog activity", moves: [.init(id: hit.id, label: hit.title)]))
                cardScores.append(sim)
            }
        } else {
            let allowedGear = (equipment ?? []).union(["Bodyweight"])
            let traits = traits(for: rules, in: tables)
            // Reserve the first results for the requested lift before the per-day cap.
            // Eligibility below is identical for preferred cards and fallbacks.
            var ranked = sr
            if let priority = day.priority {
                ranked = sr.filter { tables.sources[$0.index].priority == priority }
                       + sr.filter { tables.sources[$0.index].priority != priority }
            }
            for row in ranked {
                let source = tables.sources[row.index]
                guard let trait = traits[row.index],
                      source.programKind == nil || source.programKind == day.kind,
                      day.kind == .strength ? trait.strength : trait.hiit,
                      equipment == nil || trait.equipment.isSubset(of: allowedGear),
                      !lowImpactOnly || !trait.highImpact,
                      excluded.isDisjoint(with: trait.exclusionTags),
                      source.moves.allSatisfy({ allowed($0.id) }),
                      WorkoutAgent.fitsTargetDuration(moveCount: source.moves.count, kind: day.kind, minutes: day.minutes,
                                                      hiitWorkSeconds: hiitWorkSeconds, hiitRestSeconds: hiitRestSeconds)
                else { continue }
                cards.append(RoutineCard(id: source.id, title: source.title, kind: day.kind, gear: source.gear,
                    minutes: source.minutes, source: source.source, moves: source.moves,
                    isProgram: source.programKind != nil, priority: source.priority))
                cardScores.append(row.score)
                if cards.count == limit { break }
            }
        }
        // Only build the fallback exercise assembly menu when retrieval produced zero real cards.
        var menu: [WeeklyExerciseHit] = []
        if cards.isEmpty {
            var pool = Array(candidates.prefix(6).map(\.0))
            var seen = Set(pool.map(\.id))
            var singles = 0
            for row in sr.prefix(24) {
                let moves = tables.sources[row.index].moves
                if let id = moves.first?.id, moves.allSatisfy({ $0.id == id }), seen.insert(id).inserted,
                   let hit = tables.exercisesByID[id], allowed(hit) {
                    pool.append(hit); singles += 1
                    if singles == 4 { break }
                }
            }
            for (hit, _) in candidates where seen.insert(hit.id).inserted { pool.append(hit) }
            var rng = WeekGenerator(seed: weekSeed + "|" + day.day + "|" + query)
            menu = Array(pool.prefix(4)) + pool.dropFirst(4).shuffled(using: &rng).prefix(8)
            menu.shuffle(using: &rng)
        }
        return WeeklyCorpusCandidates(cards: cards, exercises: menu, cardScores: cardScores)
    }
}

struct BGEWeeklySearch: WeeklyRoutineSearching {
    let catalog: BGEWeeklyCatalog
    let model: any WeeklyDecisionModel
    let catalogVersion, weekSeed: String
    let rules: [String: GenerationRule]
    let demos: WorkoutDemos
    let equipment: Set<String>
    let lowImpactOnly: Bool
    let hiitWorkSeconds: Int
    let hiitRestSeconds: Int
    var excluded: Set<String> = []
    var catalogIdentity: String? { catalog.identity }
    var installedDemos: WorkoutDemos? { demos }
    func finishRetrieval() async { await catalog.unload() }
    func search(_ query: String, day: SearchDay, context: String, excludingUnavailable available: Set<String>?,
                limit: Int) async throws -> [(RoutineCard, Double)] {
        let demoIDs = demos.availableIDs(for: equipment, excluding: excluded, lowImpactOnly: lowImpactOnly)
        let candidates = try await catalog.candidates(query: query, day: day, limit: limit, weekSeed: weekSeed,
                                                      version: catalogVersion, available: available, demoIDs: demoIDs,
                                                      rules: rules, equipment: equipment, lowImpactOnly: lowImpactOnly,
                                                      excluded: excluded, hiitWorkSeconds: hiitWorkSeconds, hiitRestSeconds: hiitRestSeconds)
        try Task.checkCancellation()
        return try await candidates.rank(query: query, day: day, context: context, model: model,
                                         available: available, limit: limit,
                                         hiitWorkSeconds: hiitWorkSeconds, hiitRestSeconds: hiitRestSeconds).hits
    }
}
