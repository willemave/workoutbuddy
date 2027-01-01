import AVFoundation
import Combine
import Observation
import UIKit

/// One microphone take: ask for access, listen, write text as it is heard, and stop on a tap or after a pause.
@MainActor @Observable final class VoiceDictation {
    enum Problem: Error {
        case microphoneOff, notReady, nothingHeard, interrupted

        var message: String {
            switch self {
            case .microphoneOff: String(localized: "Microphone access is off for WorkoutBuddy.")
            case .notReady: String(localized: "Voice isn't ready. Connect to the internet and try again.")
            case .nothingHeard: String(localized: "Didn't hear anything. Tap the mic and try again.")
            case .interrupted: String(localized: "Listening stopped. Tap the mic to continue.")
            }
        }
    }
    enum State: Equatable { case idle, preparing, listening, finishing, failed(Problem) }

    private(set) var state = State.idle
    @ObservationIgnored private let microphone = Microphone()
    @ObservationIgnored private var take: Task<Void, Never>?
    @ObservationIgnored private var silence: Task<Void, Never>?
    @ObservationIgnored private var interruption: AnyCancellable?

    var isActive: Bool {
        switch state {
        case .preparing, .listening, .finishing: true
        case .idle, .failed: false
        }
    }

    /// `pause` is how long to wait after the last word. `onFinish` runs once, however the take ends.
    func start(punctuated: Bool, pause: Duration, onText: @escaping (String) -> Void, onFinish: @escaping () -> Void) {
        guard !isActive else { return }
        state = .preparing
        take = Task {
            var heard = false
            var problem: Problem?
            do {
                try await listen(punctuated: punctuated) { text in
                    guard !Task.isCancelled, !text.isEmpty else { return }
                    heard = true
                    onText(text)
                    if self.state == .listening { self.stopAfter(pause) }
                }
                if !heard { problem = .nothingHeard }
            } catch let error as Problem {
                problem = error
            } catch {
                problem = heard ? .interrupted : .notReady
            }
            guard !Task.isCancelled else { return }
            silence?.cancel()
            interruption = nil
            microphone.stop()
            state = problem.map(State.failed) ?? .idle
            onFinish()
        }
    }

    /// Ends the take and keeps the words heard so far.
    func stop() {
        switch state {
        case .preparing: cancel()
        case .listening:
            state = .finishing
            silence?.cancel()
            microphone.stop()
        case .idle, .finishing, .failed: break
        }
    }

    /// Turns the microphone off at once, for a screen that is going away or handing off to the keyboard.
    func cancel() {
        take?.cancel()
        take = nil
        silence?.cancel()
        silence = nil
        interruption = nil
        microphone.stop()
        state = .idle
    }

    private func stopAfter(_ delay: Duration) {
        silence?.cancel()
        silence = Task { [weak self] in
            try? await Task.sleep(for: delay)
            if !Task.isCancelled { self?.stop() }
        }
    }

    #if targetEnvironment(simulator)
    /// UI tests pass one phrase per take: `--spoken "squat|dead bug"`.
    private static var script: [String] = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--spoken"), arguments.indices.contains(index + 1) else { return [] }
        return arguments[index + 1].components(separatedBy: "|")
    }()

    private func playScript(onText: @escaping @MainActor (String) -> Void) async throws {
        let words = Self.script.removeFirst().split(separator: " ")
        state = .listening
        stopAfter(.seconds(8))
        for count in words.indices {
            try await Task.sleep(for: .milliseconds(150))
            onText(words[...count].joined(separator: " "))
        }
        while state == .listening { try await Task.sleep(for: .milliseconds(50)) }
    }
    #endif

    private func listen(punctuated: Bool, onText: @escaping @MainActor (String) -> Void) async throws {
        #if targetEnvironment(simulator)
        if !Self.script.isEmpty { return try await playScript(onText: onText) }
        #endif
        guard await AVAudioApplication.requestRecordPermission() else { throw Problem.microphoneOff }
        let recognition = try await SpeechRecognition(punctuated: punctuated)
        try await recognition.installModelIfNeeded()
        try Task.checkCancellation()
        // A finished timer releases the shared audio session a moment later, which would cut this take off.
        IntervalSounds.shared.stop()
        let audio = try microphone.start()
        // A phone call, or a headset change that stopped the engine.
        interruption = NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)
            .merge(with: NotificationCenter.default.publisher(for: .AVAudioEngineConfigurationChange, object: microphone.engine))
            .receive(on: DispatchQueue.main).sink { [weak self] _ in
                guard let self, !microphone.engine.isRunning else { return }
                stop()
            }
        state = .listening
        stopAfter(.seconds(8))
        try await recognition.transcribe(audio, onText: onText)
    }
}

/// The recording engine and its hold on the shared audio session.
@MainActor private final class Microphone {
    let engine = AVAudioEngine()
    private var audio: AsyncStream<AVReadOnlyAudioPCMBuffer>.Continuation?

    func start() throws -> AsyncStream<AVReadOnlyAudioPCMBuffer> {
        let (stream, continuation) = AsyncStream.makeStream(of: AVReadOnlyAudioPCMBuffer.self)
        audio = continuation
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .default)
        try session.setActive(true)
        try engine.inputNode.installAudioTap(onBus: 0, bufferSize: 4096, format: nil) { buffer, _ in continuation.yield(buffer) }
        engine.prepare()
        try engine.start()
        return stream
    }

    /// Ends the audio stream and lets music from other apps resume.
    func stop() {
        guard let audio else { return }
        self.audio = nil
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        audio.finish()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}
