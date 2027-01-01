import Foundation
import CryptoKit
import WorkoutCore
#if os(macOS)
import WorkoutPlannerReference
#endif
#if !targetEnvironment(simulator)
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
#endif

actor LocalModel: WeeklyDecisionModel, CoachDecisionReading {
    private let directory: URL
    private let manifest: ModelManifest
    private let weeklyWeights: URL
    private let scoreWeights: URL?
    private let decisionWeights: URL
    private var busy = false
    private var unloadAfterUse = false
    enum AdapterRole: Hashable { case search, score, decision }
    #if !targetEnvironment(simulator)
    private static let embeddingKey = "language_model.model.embed_tokens"
    private enum Head: Sendable {
        case weekly(WeeklyHead)
        case decision(DecisionHead)
    }

    private struct LoadedAdapter: Sendable {
        let role: AdapterRole
        let container: LoRAContainer
        let head: Head
    }
    private var container: ModelContainer?
    private var verifiedAdapters: [AdapterRole: LoadedAdapter] = [:]
    private var loadedAdapter: LoadedAdapter?

    private struct WeeklyHead: Decodable, Sendable {
        let revision, adapterSHA256, configSHA256: String
        let weights: [Float]
        let searchOnly: Bool?
        let bias: Float
    }

    private struct DecisionHead: Sendable {
        let labels: [String]
        let weights, bias: [Float]

        init(directory: URL) throws {
            let arrays = try MLX.loadArrays(url: directory.appending(path: "head.safetensors"))
            let outputs = CoachDecision.outputCount
            guard arrays.count == 2,
                  let weight = arrays["projection.weight"], weight.shape == [outputs, 1024], weight.dtype == .float32,
                  let intercept = arrays["projection.bias"], intercept.shape == [outputs], intercept.dtype == .float32
            else { throw WorkoutError.modelUnavailable }
            weights = weight.asArray(Float.self)
            bias = intercept.asArray(Float.self)
            labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: directory.appending(path: "labels.json")))
            guard labels.count == outputs, Set(labels).count == outputs,
                  weights.allSatisfy(\.isFinite), bias.allSatisfy(\.isFinite)
            else { throw WorkoutError.modelUnavailable }
        }
    }

    private func hasDedicatedScoreAdapter() -> Bool {
        guard let scoreWeights else { return false }
        return FileManager.default.fileExists(atPath: scoreWeights.appending(path: "head.json").path)
    }


    private func prepare(_ target: AdapterRole) throws -> (LoRAContainer, Head) {
        switch target {
        case .decision:
            struct DecisionManifest: Decodable {
                let role, candidate, revision: String
                let files: [String: String]
            }
            let assets = decisionWeights
            let url = assets.appending(path: "manifest.json")
            // Pin the ordered labels, pooling config, adapter and projection as one release.
            let pin = WeeklyAssets.directory.appending(path: "decision.sha256")
            guard try hash(url) == String(contentsOf: pin, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
            else { throw WorkoutError.modelUnavailable }
            let meta = try JSONDecoder().decode(DecisionManifest.self, from: Data(contentsOf: url))
            guard meta.role == "coach_decision", meta.candidate == "jointmix16-2", meta.revision == manifest.revision,
                  Set(meta.files.keys) == ["adapter_config.json", "adapters.safetensors", "head.safetensors", "labels.json"]
            else { throw WorkoutError.modelUnavailable }
            for (file, expected) in meta.files {
                guard try hash(assets.appending(path: file)) == expected else { throw WorkoutError.modelUnavailable }
            }
            let adapter = try LoRAContainer.from(directory: assets)
            let parameters = adapter.parameters.flattened()
            guard adapter.configuration.numLayers == 16, parameters.count == 144,
                  parameters.allSatisfy({ $0.1.dtype == .bfloat16 })
            else { throw WorkoutError.modelUnavailable }
            return (adapter, .decision(try DecisionHead(directory: assets)))
        case .search, .score:
            let assets = (target == .score ? scoreWeights : nil) ?? weeklyWeights
            let head = try JSONDecoder().decode(WeeklyHead.self, from: Data(contentsOf: assets.appending(path: "head.json")))
            guard head.searchOnly != true || (target == .search && hasDedicatedScoreAdapter()),
                  head.revision == manifest.revision, head.weights.count == 1024, head.weights.allSatisfy(\.isFinite), head.bias.isFinite,
                  try hash(assets.appending(path: "adapters.safetensors")) == head.adapterSHA256,
                  try hash(assets.appending(path: "adapter_config.json")) == head.configSHA256 else { throw WorkoutError.modelUnavailable }
            return (try LoRAContainer.from(directory: assets), .weekly(head))
        }
    }

    private func load(role: AdapterRole?) async throws -> ModelContainer {
        let target: AdapterRole? = (role == .score && !hasDedicatedScoreAdapter()) ? .search : role
        if let container, loadedAdapter?.role == target { return container }

        // Validate a replacement before unloading the current adapter.
        let cached = target.flatMap { verifiedAdapters[$0] }
        let prepared = try cached == nil ? target.map(prepare) : nil

        let base: ModelContainer
        if let existing = container {
            base = existing
        } else {
            GPU.set(cacheLimit: 20 * 1024 * 1024)
            base = try await LLMModelFactory.shared.loadContainer(configuration: .init(directory: directory, extraEOSTokens: ["<|im_end|>"]))
            container = base
            loadedAdapter = nil
        }
        if let previous = loadedAdapter {
            await base.perform { context in previous.container.unload(from: context.model) }
            loadedAdapter = nil
        }
        guard let target else { return base }

        do {
            if let cached {
                try await base.perform { context in try cached.container.load(into: context.model) }
                loadedAdapter = cached
                return base
            }
            guard let (adapter, head) = prepared else { throw WorkoutError.modelUnavailable }
            let verified = try await base.perform { context in
                try adapter.load(into: context.model)
                let expected = Dictionary(uniqueKeysWithValues: adapter.parameters.flattened())
                let actual = context.model.parameters().flattened().filter { $0.0.hasSuffix(".lora_a") || $0.0.hasSuffix(".lora_b") }
                guard !expected.isEmpty, expected.count == actual.count,
                      actual.allSatisfy({ key, value in
                          expected[key].map {
                              $0.shape == value.shape
                              && $0.dtype == value.dtype
                              && (target != .decision || value.dtype == .bfloat16)
                              && arrayEqual($0, value).item(Bool.self)
                          } ?? false
                      })
                else { throw WorkoutError.modelUnavailable }
                return LoadedAdapter(role: target, container: adapter, head: head)
            }
            verifiedAdapters[target] = verified
            loadedAdapter = verified
        } catch {
            // Never retain a partially mutated base container after a failed load or verification.
            verifiedAdapters.removeAll()
            container = nil
            loadedAdapter = nil
            GPU.clearCache()
            throw error
        }
        return base
    }
    #endif
    init(root: URL, manifest: ModelManifest, installedDirectory: URL? = nil,
         weeklyWeights: URL = WeeklyAssets.directory, scoreWeights: URL? = nil,
         decisionWeights: URL = WeeklyAssets.decisionDirectory,
         useDefaultScoreDirectory: Bool = true, content: ContentAssets? = nil) {
        self.weeklyWeights = content?.search ?? weeklyWeights
        self.scoreWeights = content?.score ?? scoreWeights ?? (useDefaultScoreDirectory ? weeklyWeights.appending(path: "Score") : nil)
        self.decisionWeights = decisionWeights
        self.manifest = manifest
        self.directory = installedDirectory ?? root.appending(path: "Models/\(manifest.revision)")
    }
    var usesStateAnnotatedScoring: Bool {
        #if targetEnvironment(simulator)
        false
        #else
        hasDedicatedScoreAdapter()
        #endif
    }
    nonisolated var weeklyComposer: WeeklyComposer {
        #if targetEnvironment(simulator)
        .search
        #else
        .coach(self)
        #endif
    }
    func isInstalled() -> Bool {
        FileManager.default.fileExists(atPath: directory.appending(path: "verified").path)
    }
    #if os(macOS)
    func install(progress: @Sendable @escaping (String) async -> Void) async throws {
        guard !busy else { throw WorkoutError.busy }
        busy = true; defer { busy = false }
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        var location = directory
        var values = URLResourceValues(); values.isExcludedFromBackup = true
        try location.setResourceValues(values)
        for (index, file) in manifest.files.enumerated() {
            try Task.checkCancellation()
            await progress("Checking file \(index + 1) of \(manifest.files.count)…")
            let destination = directory.appending(path: file.name)
            if manager.fileExists(atPath: destination.path), try hash(destination) == file.sha256 { continue }
            await progress("Downloading file \(index + 1) of \(manifest.files.count)…")
            var request = URLRequest(url: file.url)
            request.timeoutInterval = 300
            let (temporary, response) = try await URLSession.shared.download(for: request)
            defer { try? manager.removeItem(at: temporary) }
            guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                  (try temporary.resourceValues(forKeys: [.fileSizeKey]).fileSize) == Int(file.bytes),
                  try hash(temporary) == file.sha256 else { throw WorkoutError.database("Model download failed integrity verification") }
            try Task.checkCancellation()
            if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
            try manager.moveItem(at: temporary, to: destination)
        }
        try Data(manifest.revision.utf8).write(to: directory.appending(path: "verified"), options: .atomic)
    }
    #endif
    func releaseMemory() {
        guard !busy else { unloadAfterUse = true; return }
        #if !targetEnvironment(simulator)
        verifiedAdapters.removeAll()
        container = nil
        loadedAdapter = nil
        GPU.clearCache()
        #endif
        unloadAfterUse = false
    }
    func hasWeeklyWeightsLoaded() -> Bool {
        #if targetEnvironment(simulator)
        false
        #else
        container != nil && loadedAdapter != nil
        #endif
    }
    func searchAction(_ prompt: String) async throws -> String {
        try await generateText(prompt, role: .search, maxTokens: 384)
    }
    private func generateText(_ prompt: String, role: AdapterRole?, maxTokens: Int) async throws -> String {
        guard !busy else { throw WorkoutError.busy }
        busy = true; defer { busy = false; if unloadAfterUse { releaseMemory() } }
        guard isInstalled() else { throw WorkoutError.modelUnavailable }
        #if targetEnvironment(simulator)
        throw WorkoutError.modelUnavailable
        #else
        let active = try await load(role: role)
        try Task.checkCancellation()
        let deadline = Date().addingTimeInterval(25)
        let result = try await active.perform { context in
            let input = try await context.processor.prepare(input: UserInput(prompt: prompt, additionalContext: ["enable_thinking": false]))
            guard input.text.tokens.size + maxTokens <= 4096 else { throw WorkoutError.modelContextTooLong }
            // This pinned API allows cooperative cancellation/deadline checks for every token.
            let generated: GenerateResult = try MLXLMCommon.generate(input: input, parameters: .init(maxTokens: maxTokens, maxKVSize: 4096, temperature: 0, topP: 0.8), context: context) { _ in
                Task.isCancelled || Date() >= deadline ? .stop : .more
            }
            return (text: generated.output, count: generated.tokens.count)
        }
        try Task.checkCancellation()
        guard Date() < deadline, result.count < maxTokens else { throw WorkoutError.modelTimedOut }
        return result.text
        #endif
    }
    func preferenceScore(_ prompt: String) async throws -> Float {
        guard !busy else { throw WorkoutError.busy }
        busy = true; defer { busy = false; if unloadAfterUse { releaseMemory() } }
        try Task.checkCancellation()
        guard isInstalled() else { throw WorkoutError.modelUnavailable }
        #if targetEnvironment(simulator)
        throw WorkoutError.modelUnavailable
        #else
        let active = try await load(role: .score)
        guard case let .weekly(head) = loadedAdapter?.head else { throw WorkoutError.modelUnavailable }
        let score = try await active.perform { context in
            let input = try await context.processor.prepare(input: UserInput(prompt: prompt, additionalContext: ["enable_thinking": false]))
            let tokens = input.text.tokens
            guard tokens.size > 0, tokens.size <= 4096 else { throw WorkoutError.modelContextTooLong }
            let key = Self.embeddingKey
            guard let embedding = context.model.namedModules().first(where: { $0.0 == key })?.1 as? Embedding
            else { throw WorkoutError.modelUnavailable }
            let projection = WeeklyProjection(original: embedding, weights: head.weights, bias: head.bias)
            context.model.update(modules: .unflattened([(key, projection as Module)]))
            defer { context.model.update(modules: .unflattened([(key, projection.lookup as Module)])) }
            let output = context.model(tokens.reshaped(1, -1), cache: nil)
            guard output.size == 1 else { throw WorkoutError.modelUnavailable }
            return output.item(Float.self)
        }
        try Task.checkCancellation()
        guard score.isFinite else { throw WorkoutError.invalidProposal }
        return score
        #endif
    }
    func coachDecision(for note: String) async throws -> CoachDecision {
        let result = try await decisionScores(for: note)
        return try CoachDecision(logits: result.logits, labels: result.labels)
    }

    func decisionScores(for note: String) async throws -> (logits: [Float], labels: [String]) {
        guard !busy else { throw WorkoutError.busy }
        busy = true
        defer {
            busy = false
            if unloadAfterUse { releaseMemory() }
        }
        try Task.checkCancellation()
        guard isInstalled() else { throw WorkoutError.modelUnavailable }
        #if targetEnvironment(simulator)
        throw WorkoutError.modelUnavailable
        #else
        let active = try await load(role: .decision)
        try Task.checkCancellation()
        guard case let .decision(head) = loadedAdapter?.head else { throw WorkoutError.modelUnavailable }
        let logits = try await active.perform { context in
            let prompt = note.isEmpty ? "Plan a balanced week for me." : note
            let input = try await context.processor.prepare(input: UserInput(prompt: prompt, additionalContext: ["enable_thinking": false]))
            try Task.checkCancellation()
            let tokens = input.text.tokens
            guard tokens.size <= 4096 else { throw WorkoutError.modelContextTooLong }
            let ids = tokens.asArray(Int32.self)
            let key = Self.embeddingKey
            guard ids.count >= 13, ids.starts(with: [248045, 846, 198]),
                  ids.suffix(DecisionProjection.suffix.count).elementsEqual(DecisionProjection.suffix),
                  let embedding = context.model.namedModules().first(where: { $0.0 == key })?.1 as? Embedding
            else { throw WorkoutError.modelUnavailable }
            let projection = DecisionProjection(original: embedding, weights: head.weights, bias: head.bias)
            context.model.update(modules: .unflattened([(key, projection as Module)]))
            defer { context.model.update(modules: .unflattened([(key, embedding as Module)])) }
            let output = context.model(tokens.reshaped(1, -1), cache: nil)
            guard output.shape == [CoachDecision.outputCount], output.dtype == .float32
            else { throw WorkoutError.modelUnavailable }
            return output.asArray(Float.self)
        }
        try Task.checkCancellation()
        return (logits, head.labels)
        #endif
    }

    #if os(macOS)
    /// Checks exact native tokenization against the offline trainer in ModelSmoke.
    func auditTokenDigest(_ prompt: String, useScoreAdapter: Bool = true) async throws -> String {
        try await auditTokenDigest(prompt, role: useScoreAdapter ? .score : .search)
    }
    func auditTokenDigest(_ prompt: String, role: AdapterRole) async throws -> String {
        guard !busy else { throw WorkoutError.busy }
        busy = true; defer { busy = false; if unloadAfterUse { releaseMemory() } }
        let active = try await load(role: role)
        return try await active.perform { context in
            let input = try await context.processor.prepare(input: UserInput(prompt: prompt, additionalContext: ["enable_thinking": false]))
            let ids = input.text.tokens.asArray(Int32.self)
            return ids.withUnsafeBytes { SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined() }
        }
    }
    #endif
    private func hash(_ url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1_048_576), !chunk.isEmpty { hasher.update(data: chunk) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

#if !targetEnvironment(simulator)
// Qwen ties its output to the token embedding. Only replace the output operation.
private final class DecisionProjection: Embedding {
    static let suffix: [Int32] = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
    private let lookup: Embedding
    private let weights, bias: MLXArray

    init(original: Embedding, weights: [Float], bias: [Float]) {
        lookup = original
        self.weights = MLXArray(weights).reshaped(CoachDecision.outputCount, -1)
        self.bias = MLXArray(bias)
        super.init(weight: original.weight)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray { lookup(x) }
    override func asLinear(_ x: MLXArray) -> MLXArray {
        // The training run pooled the fixed chat suffix after the note, in FP32.
        let count = Self.suffix.count
        let features = x[0, (x.dim(1) - count)...].asType(.float32).sum(axis: 0) / count
        return (weights * features).sum(axis: 1) + bias
    }
}

private final class WeeklyProjection: Embedding {
    let lookup: Embedding
    let preferenceWeights: MLXArray
    let bias: Float
    init(original: Embedding, weights: [Float], bias: Float) {
        lookup = original; preferenceWeights = MLXArray(weights); self.bias = bias
        super.init(weight: original.weight)
    }
    override func callAsFunction(_ x: MLXArray) -> MLXArray { lookup(x) }
    override func asLinear(_ x: MLXArray) -> MLXArray {
        (x[0, -1].asType(.float32) * preferenceWeights).sum() + bias
    }
}
#endif

#if os(macOS)
extension LocalModel: TextModel {
    func respond(to prompt: String) async throws -> String {
        return try await generateText(prompt, role: nil, maxTokens: 220)
    }
}
#endif
