import AVFoundation
import Speech
import WorkoutCore

/// Turns audio into text on this device. DictationTranscriber is used instead of SpeechTranscriber because it
/// honors the word hints below: without them "dead bug" becomes "dead bog" and "HIIT" becomes "hit".
struct SpeechRecognition {
    enum Failure: Error { case unavailable }

    /// Workout words in the app's language. Other languages get the app's own names for gear and moves, plus the
    /// loanwords people say in every language.
    static let hints: [String] = AppLanguage.isEnglish ? englishHints : localizedHints

    private static let englishHints = [
        "HIIT", "Zone 2", "TRX", "low impact", "triceps", "biceps", "hamstrings", "glutes", "obliques", "Battle Ropes", "Sliders"
    ] + (EquipmentParser.options.filter { !["TRX", "Battle Ropes", "Sliders"].contains($0) } + [
        "dead bug", "deadlift", "Romanian deadlift", "squat", "goblet squat", "burpee", "bird dog", "glute bridge", "hip thrust",
        "kettlebell swing", "lunge", "mountain climber", "plank", "push-up", "Russian twist", "skater", "sit-up", "step-up"
    ]).flatMap { [$0, $0 + "s"] }

    private static var localizedHints: [String] {
        let catalog = CatalogLocalization.shared
        return ["HIIT", "Zone 2", "TRX", "EMOM", "Tabata"] + EquipmentParser.options.map(catalog.equipment)
    }

    #if targetEnvironment(simulator)
    /// DictationTranscriber has no model in the simulator, so it uses the older recognizer with the Mac's microphone.
    /// The simulator's local US English model fails to load; Canadian English has none, so its audio goes to Apple's servers.
    /// Other app languages use their own locale. This is never compiled for a device.
    private let punctuated: Bool
    private let recognizer: SFSpeechRecognizer

    init(punctuated: Bool) async throws {
        let status = await withCheckedContinuation { done in
            SFSpeechRecognizer.requestAuthorization { @Sendable in done.resume(returning: $0) }
        }
        guard status == .authorized, let recognizer = SFSpeechRecognizer(locale: AppLanguage.isEnglish ? Locale(identifier: "en_CA") : AppLanguage.speechLocale),
              recognizer.isAvailable else { throw Failure.unavailable }
        self.punctuated = punctuated
        self.recognizer = recognizer
    }

    func installModelIfNeeded() async throws {}

    func transcribe(_ audio: AsyncStream<AVReadOnlyAudioPCMBuffer>, onText: @escaping @MainActor (String) -> Void) async throws {
        // Only the feed task touches it once recognition starts.
        nonisolated(unsafe) let request = SFSpeechAudioBufferRecognitionRequest()
        request.contextualStrings = Self.hints
        request.addsPunctuation = punctuated
        let (texts, continuation) = AsyncThrowingStream.makeStream(of: String.self)
        let task = recognizer.recognitionTask(with: request) { @Sendable result, error in
            if let result {
                continuation.yield(result.bestTranscription.formattedString)
                if result.isFinal { continuation.finish() }
            }
            if let error { continuation.finish(throwing: error) }
        }
        defer { task.cancel() }
        let feed = Task {
            for await buffer in audio { request.append(AVAudioPCMBuffer(copying: buffer)) }
            request.endAudio()
        }
        defer { feed.cancel() }
        for try await text in texts { await onText(text) }
    }
    #else
    let transcriber: DictationTranscriber

    /// Listens in the app's language, so what is heard matches the language notes are translated from.
    /// A language with no dictation model is unavailable rather than heard as English.
    init(punctuated: Bool) async throws {
        var locale = await DictationTranscriber.supportedLocale(equivalentTo: AppLanguage.speechLocale)
        if locale == nil, AppLanguage.isEnglish {
            locale = await DictationTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en_US"))
        }
        guard let locale else { throw Failure.unavailable }
        transcriber = DictationTranscriber(locale: locale, contentHints: [.shortForm],
                                           transcriptionOptions: punctuated ? [.punctuation] : [],
                                           reportingOptions: [.volatileResults], attributeOptions: [])
    }

    /// iOS shares its speech model between apps, so this is usually already on the phone.
    func installModelIfNeeded() async throws {
        guard let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) else { return }
        try await request.downloadAndInstall()
    }

    /// Calls `onText` with everything heard so far each time it changes. Returns when `audio` ends and the last words are final.
    func transcribe(_ audio: AsyncStream<AVReadOnlyAudioPCMBuffer>, onText: @escaping @MainActor (String) -> Void) async throws {
        // The analyzer never finishes when no audio arrives, such as after a second tap right behind the first.
        guard let first = await audio.first(where: { _ in true }) else { return }
        let context = AnalysisContext()
        context.contextualStrings[.general] = Self.hints
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        try await analyzer.setContext(context)
        let transcriber = transcriber
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                var settled = ""
                for try await result in transcriber.results {
                    let phrase = String(result.text.characters)
                    let text = Self.join(settled, phrase)
                    if result.isFinal { settled = text }
                    await onText(text)
                }
            }
            group.addTask {
                let converter = try await AnalyzerInputConverter.converter(compatibleWith: [transcriber])
                let (inputs, continuation) = AsyncStream.makeStream(of: AnalyzerInput.self)
                try await analyzer.start(inputSequence: inputs)
                for input in try converter.convert(AVAudioPCMBuffer(copying: first), at: nil) { continuation.yield(input) }
                for await buffer in audio {
                    for input in try converter.convert(AVAudioPCMBuffer(copying: buffer), at: nil) { continuation.yield(input) }
                }
                for input in try converter.flush() { continuation.yield(input) }
                continuation.finish()
                try await analyzer.finalizeAndFinishThroughEndOfInput()
            }
            do { try await group.waitForAll() } catch {
                await analyzer.cancelAndFinishNow()
                throw error
            }
        }
    }

    private static func join(_ first: String, _ second: String) -> String {
        [first, second].map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }.joined(separator: " ")
    }
    #endif
}
