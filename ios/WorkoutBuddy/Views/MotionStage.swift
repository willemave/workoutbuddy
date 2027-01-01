import SwiftUI
import UIKit
import WorkoutCore

/// Directional pan recognizer that fails immediately on vertical drags so enclosing ScrollViews
/// always receive vertical scrolls — even when a touch starts directly on a playing 3D demo or scrubber.
struct HorizontalPanGesture: UIGestureRecognizerRepresentable {
    let onChanged: (CGPoint, CGPoint) -> Void
    let onEnded: (CGPoint, CGPoint) -> Void
    let onCancelled: () -> Void

    func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator { Coordinator() }

    func makeUIGestureRecognizer(context: Context) -> UIPanGestureRecognizer {
        let recognizer = UIPanGestureRecognizer()
        recognizer.maximumNumberOfTouches = 1
        recognizer.delegate = context.coordinator
        return recognizer
    }

    func handleUIGestureRecognizerAction(_ recognizer: UIPanGestureRecognizer, context: Context) {
        let translation = recognizer.translation(in: recognizer.view)
        let location = context.converter.location(in: .local)
        switch recognizer.state {
        case .began, .changed:
            onChanged(translation, location)
        case .ended:
            onEnded(translation, location)
        case .cancelled, .failed:
            onCancelled()
        default:
            break
        }
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
            guard let pan = gestureRecognizer as? UIPanGestureRecognizer else { return false }
            let v = pan.velocity(in: pan.view)
            let dx: CGFloat
            let dy: CGFloat
            if hypot(v.x, v.y) > 1 {
                dx = abs(v.x)
                dy = abs(v.y)
            } else {
                let t = pan.translation(in: pan.view)
                dx = abs(t.x)
                dy = abs(t.y)
            }
            return dx > dy * 1.2
        }
    }
}

/// A push or cover can make two scroll views visible during a transition.
/// Give the frontmost visible demonstration the scene and playback clock.
@MainActor @Observable final class DemoPlayback {
    private var order: [UUID] = []
    var current: UUID? { order.last }

    func setVisible(_ id: UUID, _ visible: Bool) {
        guard visible ? current != id : order.contains(id) else { return }
        order.removeAll { $0 == id }
        if visible { order.append(id) }
    }
}

struct MotionStage: View {
    struct WarmupClock {
        let timer: IntervalTimerState
        let start: TimeInterval
        let seconds: Int

        init(_ timer: IntervalTimerState, block: WarmupBlock, index: Int) {
            self.timer = timer
            start = Double(block.steps.prefix(index).reduce(0) { $0 + $1.seconds })
            seconds = block.steps[index].seconds
        }
    }

    @Environment(AppModel.self) private var model
    @Environment(DemoPlayback.self) private var playback
    @State private var stageID = UUID()
    @State private var presented = false
    @State private var initialized = false
    let motion: ExerciseMotion
    let exercise: Exercise
    /// What sits under the stage: nothing, the coaching cue, or the scrubber and cue.
    enum Chrome { case none, cue, scrubber }
    var chrome = Chrome.none
    var cueColor = Theme.dim
    var height: CGFloat = 190
    /// Take all the height the parent offers (the split layout's stage rail) instead of `height`.
    var fills = false
    /// Move name printed between the scrubber and the cue, for the stage rail.
    var title: String?
    @Environment(\.stageScale) private var stageScale
    private var scaledHeight: CGFloat { height * stageScale }
    var warmup: WarmupClock?
    var suspended = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var visible = false
    @State private var paused = false
    @State private var start: ContinuousClock.Instant?
    @State private var parked: ExerciseMotion.Playhead = (0, false)
    @State private var angle = 0.0
    @State private var drag = 0.0
    private let limit = ExerciseMotion.orbitLimit

    private var active: Bool { presented && visible && scenePhase == .active && playback.current == stageID }
    private var timed: Bool { motion.switchesHalfway && warmup != nil }
    private var timerPaused: Bool { timed && warmup?.timer.isRunning == false }
    private var playing: Bool { active && !paused && !timerPaused && !suspended }

    private var frame: (position: ExerciseMotion.Playhead, switching: Bool) {
        if let warmup,
           let set = motion.timedSet(elapsed: warmup.timer.elapsed() - warmup.start, seconds: warmup.seconds) {
            if paused { return ((parked.progress, set.position.mirrored), set.switching) }
            return set
        }
        guard let start else { return (parked, false) }
        return (motion.playhead(after: start.duration(to: .now) / .seconds(1), from: parked), false)
    }

    var body: some View {
        // Keep the side-change cue on the timer even with Reduce Motion enabled.
        TimelineView(.animation(minimumInterval: paused ? 0.25 : 1 / 60,
                                paused: !active || timerPaused || suspended || (paused && !timed))) { _ in
            let ((fraction, mirrored), switching) = frame
            VStack(alignment: .leading, spacing: 0) {
                stage(fraction, mirrored: mirrored, switching: switching)
                if chrome == .scrubber { scrubber(fraction, mirrored: mirrored) }
                if let title {
                    Text(title).textCase(.uppercase).font(Theme.display(32)).foregroundStyle(Theme.paper)
                        .lineLimit(2).minimumScaleFactor(0.6).padding(.bottom, 4)
                }
                if chrome != .none {
                    Text(CatalogLocalization.shared.cue(motion.cue(at: fraction, playing: playing))).font(Theme.mono(12)).foregroundStyle(cueColor)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, chrome == .cue ? 10 : 0)
                }
            }
        }
        .onScrollVisibilityChange(threshold: 0.1) { shown in
            visible = shown
            syncPlayback()
        }
        .onAppear {
            if !initialized {
                paused = reduceMotion
                initialized = true
            }
            presented = true
            syncPlayback()
        }
        .onDisappear {
            presented = false
            drag = 0
            syncPlayback()
        }
        .onChange(of: reduceMotion) { _, enabled in
            if enabled { seek(0) } else { paused = false }
        }
        .onChange(of: playing) { syncClock() }
    }

    // Navigation may preserve the previous visible and playing values across a push.
    private func syncPlayback() {
        playback.setVisible(stageID, presented && visible)
        syncClock()
    }

    private func syncClock() {
        if timed { return }
        if playing {
            if start == nil { start = .now }
        } else if start != nil {
            parked = frame.position
            start = nil
        }
    }

    private func togglePlayback() {
        guard !timerPaused else { return }
        if !paused && timed { parked = frame.position }
        paused.toggle()
    }

    private func stage(_ progress: Double, mirrored: Bool, switching: Bool) -> some View {
        ZStack {
            Theme.stage
            if active {
                GeometryReader { proxy in
                    AthleteScene(motion: motion, progress: progress, mirrored: mirrored,
                                 orbit: min(limit, max(-limit, angle + drag)), aspect: proxy.size.width / max(1, proxy.size.height),
                                 avatar: model.athleteAvatar)
                        .id(model.content?.digest)
                        .id(motion.rigVersion)
                        .id(model.athleteAvatar)
                }
                .transition(.identity)
            }
            if switching {
                Theme.stage
                Display("Switch sides", size: 28, color: Theme.amber)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
        .frame(height: fills ? nil : scaledHeight)
        .frame(maxHeight: fills ? .infinity : nil)
        .background(Theme.stage, in: RoundedRectangle(cornerRadius: Theme.cardRadius))
        .overlay(alignment: .topTrailing) {
            if paused { Image(systemName: "play.fill").font(.footnote).padding(12).foregroundStyle(Theme.paper) }
        }
        .contentShape(Rectangle())
        .onTapGesture(perform: togglePlayback)
        .gesture(HorizontalPanGesture(
            onChanged: { translation, _ in
                drag = translation.x * 0.5
            },
            onEnded: { translation, _ in
                angle = min(limit, max(-limit, angle + translation.x * 0.5))
                drag = 0
            },
            onCancelled: {
                drag = 0
            }
        ))
        .accessibilityElement()
        .accessibilityLabel("\(exercise.displayName) demonstration")
        .accessibilityValue(switching ? "Switch sides" : (playing ? "Playing" : "Paused"))
        .accessibilityHint(timerPaused ? "Resume the timer to play." : "Tap to play or pause. Drag horizontally to rotate.")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { togglePlayback() }
        .accessibilityIdentifier("motionStage")
        .onChange(of: switching) { _, change in
            if change { AccessibilityNotification.Announcement(String(localized: "Switch sides")).post() }
        }
    }

    private func seek(_ position: Double, mirrored: Bool = false) {
        paused = true
        start = nil
        parked = (position, mirrored)
    }

    private func scrub(at x: CGFloat, length: CGFloat, mirrored: Bool) {
        let fraction = min(1, max(0, (x - 6) / length))
        let tick = motion.stops.first { abs($0 - fraction) * length < 14 }
        seek(tick ?? fraction, mirrored: mirrored)
    }

    private func scrubber(_ progress: Double, mirrored: Bool) -> some View {
        GeometryReader { proxy in
            let length = max(1, proxy.size.width - 12)
            ZStack(alignment: .leading) {
                Rectangle().fill(Theme.line).frame(height: 2)
                Rectangle().fill(Theme.paper).frame(width: length * progress, height: 2)
                ForEach(motion.stops, id: \.self) { tick in
                    Rectangle().fill(Theme.paper).frame(width: 2, height: 9).offset(x: length * tick - 1)
                }
                Circle().fill(Theme.paper).frame(width: 12, height: 12).offset(x: length * progress - 6)
            }
            .padding(.horizontal, 6).frame(height: 44)
            .contentShape(Rectangle())
            .onTapGesture { point in scrub(at: point.x, length: length, mirrored: mirrored) }
            .gesture(HorizontalPanGesture(
                onChanged: { _, location in
                    scrub(at: location.x, length: length, mirrored: mirrored)
                },
                onEnded: { _, location in
                    scrub(at: location.x, length: length, mirrored: mirrored)
                },
                onCancelled: {}
            ))
        }
        .frame(height: 44)
        .accessibilityElement()
        .accessibilityLabel("Teaching position")
        .accessibilityValue(paused ? CatalogLocalization.shared.cue(motion.cue(at: progress, playing: false)) : String(localized: "Playing"))
        .accessibilityAdjustableAction { direction in
            let index = motion.teachingIndex(at: progress)
            seek(motion.stops[min(3, max(0, index + (direction == .increment ? 1 : -1)))], mirrored: mirrored)
        }
        .accessibilityIdentifier("motionScrubber")
    }
}
