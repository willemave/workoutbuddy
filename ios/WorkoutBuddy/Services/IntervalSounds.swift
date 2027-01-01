import AVFoundation
import Combine
import WorkoutCore

/// Plays interval cues: three short beeps before each phase change and a bell when the
/// next phase starts. All cues for the rest of the session are scheduled up front on one
/// AVAudioPlayerNode, so they stay on time with the screen locked (needs the `audio`
/// background mode). The session mixes with other audio, so music keeps playing.
@MainActor final class IntervalSounds {
    static let shared = IntervalSounds()

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1)!
    private var attached = false
    private lazy var beep = tone([(880, 1.0)], duration: 0.14, decay: 22)
    private lazy var bell = tone([(1320, 0.55), (660, 0.5), (1980, 0.18)], duration: 0.9, decay: 4.5)

    private var activePlan: (phases: [TimerPhase], anchor: Date)?
    private var interrupted = false
    private var observers = Set<AnyCancellable>()

    private init() {
        let center = NotificationCenter.default
        center.publisher(for: AVAudioSession.interruptionNotification)
            .receive(on: DispatchQueue.main).sink { [weak self] notification in
                guard let self, let raw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                      let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
                interrupted = type == .began
                if type == .ended { restoreCues() }
            }.store(in: &observers)
        center.publisher(for: .AVAudioEngineConfigurationChange, object: engine)
            .receive(on: DispatchQueue.main).sink { [weak self] _ in self?.restoreCues() }
            .store(in: &observers)
    }

    private func restoreCues() {
        guard !interrupted, let plan = activePlan else { return }
        play(phases: plan.phases, elapsed: max(0, Date.now.timeIntervalSince(plan.anchor)))
    }

    /// Replaces any scheduled cues with the cues after `elapsed` seconds.
    func schedule(phases: [TimerPhase], elapsed: TimeInterval) {
        activePlan = (phases, Date.now.addingTimeInterval(-elapsed))
        // A new workout or a foreground resume can arrive without an interruption-ended notification.
        interrupted = false
        play(phases: phases, elapsed: elapsed)
    }

    private func play(phases: [TimerPhase], elapsed: TimeInterval) {
        let remaining = Self.cues(for: phases).filter { $0.time >= elapsed }
        guard !remaining.isEmpty else { stop(); return }
        if attached { player.stop() }
        do {
            try prepare()
        } catch {
            return
        }
        let rate = format.sampleRate
        for cue in remaining {
            let frame = AVAudioFramePosition((cue.time - elapsed) * rate)
            player.scheduleBuffer(cue.isBell ? bell : beep, at: AVAudioTime(sampleTime: frame, atRate: rate), options: [], completionHandler: nil)
        }
        player.play()
    }

    /// Stops cues and releases the audio session so other apps return to full volume.
    func stop() {
        let wasActive = activePlan != nil || engine.isRunning
        activePlan = nil
        if attached { player.stop() }
        if engine.isRunning { engine.stop() }
        if wasActive {
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    /// Cue times in seconds from the session start.
    nonisolated static func cues(for phases: [TimerPhase]) -> [(time: TimeInterval, isBell: Bool)] {
        var cues: [(time: TimeInterval, isBell: Bool)] = []
        var boundary = 0.0
        for (index, phase) in phases.enumerated() {
            if index > 0 { addSwitch(at: boundary, previousLength: phases[index - 1].seconds, to: &cues) }
            boundary += Double(phase.seconds)
        }
        if let last = phases.last {
            addSwitch(at: boundary, previousLength: last.seconds, to: &cues)
            // Strength continues into set logging after the final guided step.
            if last.warmupStepIndex == nil { cues.append((boundary + 0.5, true)) }
        }
        return cues.sorted { $0.time < $1.time }
    }
    nonisolated private static func addSwitch(at boundary: TimeInterval, previousLength: Int, to cues: inout [(time: TimeInterval, isBell: Bool)]) {
        if previousLength >= 4 { for second in 1...3 { cues.append((boundary - Double(second), false)) } }
        cues.append((boundary, true))
    }

    private func prepare() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
        try session.setActive(true)
        if !attached {
            engine.attach(player)
            attached = true
        }
        if !engine.isRunning {
            // Route changes can invalidate the connection even while the player remains attached.
            engine.connect(player, to: engine.mainMixerNode, format: format)
            try engine.start()
        }
    }

    private func tone(_ partials: [(Double, Float)], duration: Double, decay: Double) -> AVAudioPCMBuffer {
        let frames = AVAudioFrameCount(duration * format.sampleRate)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        buffer.frameLength = frames
        let samples = buffer.floatChannelData![0]
        for frame in 0..<Int(frames) {
            let time = Double(frame) / format.sampleRate
            let envelope = Float(min(1, time / 0.004) * exp(-decay * time))
            var value: Float = 0
            for (frequency, amplitude) in partials { value += amplitude * Float(sin(2 * .pi * frequency * time)) }
            samples[frame] = 0.5 * envelope * value
        }
        return buffer
    }
}
