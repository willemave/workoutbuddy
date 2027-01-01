import SwiftUI
import WorkoutCore

// MARK: - Today sections

/// Bar of every phase, proportional to time. Work is tall and orange, rest is short.
struct PhaseTimelineBar: View {
    let phases: [TimerPhase]
    var height: CGFloat = 26
    var body: some View {
        GeometryReader { geometry in
            let total = CGFloat(max(1, phases.reduce(0) { $0 + $1.seconds }))
            HStack(alignment: .bottom, spacing: 0) {
                ForEach(phases) { phase in
                    Rectangle().fill(color(phase.kind))
                        .frame(width: geometry.size.width * CGFloat(phase.seconds) / total, height: height * scale(phase.kind))
                }
            }
            .frame(width: geometry.size.width, height: height, alignment: .bottomLeading)
        }
        .frame(height: height)
        .accessibilityHidden(true)
    }
    private func color(_ kind: PhaseKind) -> Color {
        switch kind {
        case .work: Theme.orange
        case .steady: Theme.amber
        case .rest: Color(white: 0.17)
        case .warmup, .cooldown: Color(white: 0.24)
        }
    }
    private func scale(_ kind: PhaseKind) -> CGFloat {
        switch kind {
        case .work, .steady: 1
        case .rest: 0.55
        case .warmup, .cooldown: 0.4
        }
    }
}

struct HIITPlanSection: View {
    let session: WorkoutSession
    @Binding var expanded: PlanSelection?
    var body: some View {
        let phases = IntervalTimeline.phases(for: session)
        let intervals = phases.filter { $0.kind == .work }.count
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                stat("\(session.items.first?.workSeconds ?? TrainingPreferences.defaultHIITWorkSeconds)", unit: String(localized: "s", comment: "Unit suffix for seconds"), label: "On")
                stat("\(session.items.first?.restSeconds ?? TrainingPreferences.defaultHIITRestSeconds)", unit: String(localized: "s", comment: "Unit suffix for seconds"), label: "Rest")
                if !intervals.isMultiple(of: max(1, session.items.count)) {
                    stat("\(intervals)", label: "Intervals")
                } else if session.hasPunchChallenge {
                    stat("×\(intervals / 4)", label: "Blocks")
                } else {
                    stat("×\(IntervalTimeline.rounds(for: session))", label: "Rounds")
                }
                stat(session.totalSeconds.clockLabel, label: "Total")
            }
            .padding(.vertical, 12)
            .overlay(alignment: .top) { Rectangle().fill(Theme.rule).frame(height: 3) }
            .overlay(alignment: .bottom) { Rectangle().fill(Theme.rule).frame(height: 2) }
            PhaseTimelineBar(phases: phases).padding(.top, 16)
            HStack {
                if session.warmupSeconds > 0 {
                    Mono("Warm-up \(session.warmupSeconds.clockLabel)", size: 10, bold: false, color: Theme.dim)
                    Spacer()
                }
                let extra = intervals % max(1, session.items.count)
                Mono(extra == 0 ? "\(intervals) intervals" : "Last round · \(extra) moves", size: 10, bold: false, color: Theme.dim)
                Spacer()
                Mono("Cool-down \(session.cooldownSeconds.clockLabel)", size: 10, bold: false, color: Theme.dim)
            }.padding(.top, 6)
            if let warmup = session.warmup {
                WarmupPlanRow(block: warmup, expanded: $expanded, numberSize: 24, numberWidth: 38, titleSize: 24)
                    .padding(.top, 12)
            }
            if session.hasPunchChallenge {
                Text("Count clean punch pairs at the end of each block. Try to match your first count.")
                    .font(Theme.mono(13)).foregroundStyle(Theme.paper).padding(.top, 16)
            } else {
                Mono(session.usesSingleDumbbell ? "One light dumbbell · rest between moves" : "Each round",
                     size: 10, color: Theme.dim).padding(.top, session.warmup == nil ? 18 : 12).padding(.bottom, 2)
            }
            ForEach(session.items.indices, id: \.self) { index in
                let item = session.items[index]
                if session.hasPunchChallenge && index.isMultiple(of: 4) {
                    Mono("Block \(index / 4 + 1)", size: 12, color: Theme.amber)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 16)
                }
                PlanExerciseRow(sessionID: session.id, kind: session.kind, item: item, slot: index, expanded: $expanded) {
                    Text(String(format: "%02d", index + 1)).font(Theme.rowNumber(24)).foregroundStyle(Theme.muted).frame(width: 38, alignment: .leading)
                    Text(item.exercise.displayName).textCase(.uppercase)
                        .font(Theme.display(24))
                        .foregroundStyle(Theme.paper)
                    Spacer()
                    Mono(item.exercise.displayEquipment.first ?? String(localized: "Bodyweight"), size: 10, bold: false, color: Theme.muted)
                }
            }
        }
        .accessibilityElement(children: .contain)
    }
    private func stat(_ value: String, unit: String = "", label: LocalizedStringKey) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .lastTextBaseline, spacing: 1) {
                Text(value).font(Theme.display(36)).lineLimit(1).minimumScaleFactor(0.6)
                if !unit.isEmpty { Text(unit).font(Theme.display(20)) }
            }
            Mono(label, size: 9, bold: false, color: Theme.dim)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct Zone2PlanSection: View {
    let session: WorkoutSession
    @Binding var expanded: PlanSelection?
    var body: some View {
        let phases = IntervalTimeline.phases(for: session)
        VStack(alignment: .leading, spacing: 0) {
            Rectangle().fill(Theme.rule).frame(height: 3)
            row(String(localized: "Warm-up"), detail: String(localized: "Easy movement"), seconds: session.warmupSeconds, color: Theme.dim)
            ForEach(session.items.indices, id: \.self) { index in
                let item = session.items[index]
                PlanExerciseRow(sessionID: session.id, kind: session.kind, item: item, slot: index, expanded: $expanded, verticalPadding: 8) {
                    rowContent(item.exercise.displayName, detail: String(localized: "Steady · you can talk in full sentences"), seconds: item.seconds, color: Theme.amber)
                }
            }
            row(String(localized: "Cool-down"), detail: String(localized: "Ease off"), seconds: session.cooldownSeconds, color: Theme.dim)
            PhaseTimelineBar(phases: phases, height: 18).padding(.top, 16)
        }
    }
    private func row(_ title: String, detail: String, seconds: Int, color: Color) -> some View {
        HStack(alignment: .center, spacing: 10) {
            rowContent(title, detail: detail, seconds: seconds, color: color)
            Color.clear.frame(width: Theme.chevronColumnWidth, height: 1)
                .accessibilityHidden(true)
        }
        .padding(.vertical, 8)
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
    }
    @ViewBuilder private func rowContent(_ title: String, detail: String, seconds: Int, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).textCase(.uppercase).font(Theme.display(24)).foregroundStyle(color == Theme.amber ? Theme.amber : Theme.paper)
            Mono(detail, size: 10, bold: false, color: Theme.dim)
        }
        Spacer()
        Text(seconds.clockLabel)
            .font(Theme.display(24))
            .foregroundStyle(Theme.paper)
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
    }
}

// MARK: - Timer

/// Simple interval timer. The plan is built ahead of time; tap Start and listen for the cues.
/// Work is a full orange screen; rest, warm-up and cool-down are black.
struct IntervalTimerView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.isShortScreen) private var isShortScreen
    @Environment(\.isSplitLayout) private var isSplitLayout
    @Environment(\.stageScale) private var stageScale
    let session: WorkoutSession
    private let phases: [TimerPhase]
    private let total: Int
    private let rounds: Int
    private let punchBlocks: Int
    @State private var timelineFinished = false
    @State private var timer = IntervalTimerState()
    @State private var loaded = false
    @State private var saving = false
    @State private var closing = false
    @State private var showDone = false
    @State private var doneElapsedSeconds = 0
    @State private var doneReachedIDs: Set<String> = []
    @State private var fit = StageFit()
    @AppStorage("intervalSounds") private var soundsOn = true

    init(session: WorkoutSession) {
        self.session = session
        self.phases = IntervalTimeline.phases(for: session)
        self.total = phases.reduce(0) { $0 + $1.seconds }
        self.rounds = IntervalTimeline.rounds(for: session)
        self.punchBlocks = (phases.filter { $0.kind == .work }.count + 3) / 4
    }

    var body: some View {
        TimelineView(.animation(minimumInterval: 0.25, paused: !timer.isRunning || showDone || timelineFinished)) { context in
            let elapsed = timer.isRunning && !timelineFinished ? timer.elapsed(at: max(context.date, .now)) : timer.elapsed()
            if !loaded {
                ProgressView().tint(Theme.paper)
            } else if let position = IntervalTimeline.position(phases, elapsed: elapsed) {
                running(position, elapsed: elapsed)
            } else if session.kind == .strength {
                StrengthSessionView(session: session, preparationSeconds: timer.activeElapsed(cappedAt: Double(total)))
                    .task {
                        timelineFinished = true
                        // Let the handoff bell ring before releasing the audio session.
                        try? await Task.sleep(for: .seconds(1))
                        if !Task.isCancelled { IntervalSounds.shared.stop() }
                    }
            } else {
                finished.onAppear {
                    timelineFinished = true
                    if timer.isRunning {
                        var paused = timer
                        paused.pause()
                        timer = paused
                        let history = model.history
                        let sessionID = session.id
                        Task { try? await history?.saveTimer(paused, for: sessionID) }
                    }
                }
            }
        }
        .toolbar(.hidden, for: .navigationBar)
        .navigationDestination(isPresented: $showDone) {
            DoneView(session: session, elapsedSeconds: doneElapsedSeconds, initialCompleted: doneReachedIDs)
        }
        .task { await load() }
        .onChange(of: soundsOn) { _, _ in reschedule() }
        .onChange(of: showDone) { _, _ in reschedule() }
        .onChange(of: scenePhase) { _, phase in if phase == .active { reschedule() } }
        .onDisappear {
            IntervalSounds.shared.stop()
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    // MARK: Running

    @ViewBuilder private func running(_ position: TimerPosition, elapsed: TimeInterval) -> some View {
        let phase = phases[position.index]
        let isWork = phase.kind == .work
        let foreground = isWork ? Theme.ink : Theme.paper
        let background = isWork ? Theme.orange : Theme.ink
        let demo = demo(position, phase: phase)
        Group {
            // Stay in two columns for the whole workout; phases without a demo leave the stage area empty.
            if isSplitLayout {
                StageSplit {
                    VStack(alignment: .leading, spacing: 0) {
                        header(phase, foreground: foreground)
                        ScrollView {
                            VStack(alignment: .leading, spacing: 0) {
                                clock(position, phase: phase, elapsed: elapsed, foreground: foreground)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .clipped()
                        controls(foreground: foreground, background: background)
                    }
                } trailing: {
                    VStack(alignment: .leading, spacing: 0) {
                        if let demo {
                            stage(demo, fills: true, cueColor: isWork ? foreground : Theme.dim)
                            VStack(alignment: .leading, spacing: 0) { moveInfo(position, phase: phase, foreground: foreground) }.padding(.top, 14)
                        } else {
                            // Cool-down and steady have no demo: the text sits in the middle of the rail, not under an empty stage.
                            Spacer(minLength: 0)
                            VStack(alignment: .leading, spacing: 0) { moveInfo(position, phase: phase, foreground: foreground) }
                            Spacer(minLength: 0)
                        }
                    }
                    .padding(.top, 14)
                    .padding(.bottom, 12)
                }
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    header(phase, foreground: foreground)
                    // Work on a full-height iPhone shows the move under the clock; elsewhere the name comes first.
                    let stageFirst = isWork && !isShortScreen
                    ScrollView {
                        VStack(alignment: .leading, spacing: 0) {
                            VStack(alignment: .leading, spacing: 0) {
                                clock(position, phase: phase, elapsed: elapsed, foreground: foreground)
                            }
                            .measuredHeight { fit.clock = $0 }
                            if stageFirst, let demo { stage(demo, fills: false, cueColor: foreground).padding(.bottom, 14) }
                            VStack(alignment: .leading, spacing: 0) { moveInfo(position, phase: phase, foreground: foreground) }
                                .measuredHeight { fit.info = $0 }
                            if !stageFirst, let demo { stage(demo, fills: false, cueColor: foreground).padding(.top, 10) }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.bottom, 20)
                    }
                    .visibleHeight { fit.viewport = $0 }
                    .clipped()
                    .safeAreaInset(edge: .bottom, spacing: 0) {
                        controls(foreground: foreground, background: background).background(background)
                    }
                }
                .padding(.horizontal, 22).readableWidth()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(background.ignoresSafeArea())
        .preferredColorScheme(isWork ? .light : .dark)
        .sensoryFeedback(.impact(weight: .heavy), trigger: position.index)
        .animation(.easeOut(duration: 0.15), value: position.index)
    }

    private func header(_ phase: TimerPhase, foreground: Color) -> some View {
        HStack {
            Button { closeTimer() } label: { RingIcon(systemName: "xmark", size: 30, color: foreground) }
                .buttonStyle(.plain).accessibilityLabel("Close timer").disabled(closing || saving)
            Spacer()
            if phase.warmupStepIndex != nil {
                Button { skipWarmup() } label: {
                    Mono("Skip warm-up", size: 12, color: Theme.orange)
                        .frame(minHeight: 44).contentShape(Rectangle())
                }
                .buttonStyle(.plain).accessibilityIdentifier("skipWarmup").disabled(saving || closing)
            } else {
                Button { openDone() } label: { Mono("End workout", size: 12, color: foreground).frame(minHeight: 44).contentShape(Rectangle()) }
                    .buttonStyle(.plain).accessibilityIdentifier("endWorkout").disabled(!loaded || saving || closing)
            }
        }.padding(.top, 8).padding(.bottom, 6)
    }

    @ViewBuilder private func clock(_ position: TimerPosition, phase: TimerPhase, elapsed: TimeInterval, foreground: Color) -> some View {
        let guided = phase.warmupStepIndex != nil
        let remaining = Int(position.remaining.rounded(.up))
        let left = max(0, Int((Double(total) - elapsed).rounded(.up)))
        let isPaused = loaded && !timer.isRunning
        TopRule(color: phase.kind == .work ? Theme.ink : Theme.rule) {
            Mono(topLabel(phase), size: 12, color: foreground)
        } trailing: {
            Mono("\(left.clockLabel) left", size: 12, color: foreground)
        }
        Display(isPaused ? String(localized: "Paused") : title(phase), size: guided ? (isShortScreen ? 24 : 30) : 38, color: isPaused ? foreground : phase.titleColor)
            .padding(.top, guided && isShortScreen ? 6 : 10)
            .accessibilityIdentifier("timerPhaseTitle")
        let font = guided ? (isShortScreen ? 66 : 82) : countdownSize(phase)
        Text(remaining.clockLabel)
            .font(Theme.displayFixed(font)).foregroundStyle(foreground)
            .opacity(isPaused ? 0.5 : 1)
            .lineLimit(1).minimumScaleFactor(0.35).monospacedDigit()
            .accessibilityLabel(isPaused ? "\(remaining) seconds left in \(title(phase)), paused" : "\(remaining) seconds left in \(title(phase))")
            .accessibilityIdentifier("timerCountdown")
            .measuredHeight { fit.countdown = $0; fit.countdownFont = font }
        if phase.kind == .work || phase.kind == .steady {
            PhaseProgressBar(fraction: position.phaseElapsed / Double(max(1, phase.seconds)), color: foreground)
                .padding(.top, 8).padding(.bottom, 14)
        } else if remaining <= 3 {
            CountdownBoxes(remaining: remaining).padding(.top, 10).padding(.bottom, 14)
        } else {
            Spacer().frame(height: guided && isShortScreen ? 6 : 12)
        }
    }

    /// Work on a narrow screen shrinks the clock with the space left, so a two-line move name still fits above the controls.
    private func countdownSize(_ phase: TimerPhase) -> CGFloat {
        guard phase.kind == .work, !isSplitLayout else { return isShortScreen ? 96 : 124 }
        return fit.countdownFont(range: isShortScreen ? 56...76 : 84...124, gaps: 34)
    }

    private func controls(foreground: Color, background: Color) -> some View {
        TimerTransportControls(
            soundsOn: $soundsOn,
            isRunning: timer.isRunning,
            enabled: loaded && !saving,
            foreground: foreground,
            background: background,
            pauseID: "pauseTimer",
            resumeID: "resumeTimer",
            skipID: nil,
            onTogglePause: togglePause,
            onSkip: skip
        )
        .padding(.top, 14)
        .padding(.bottom, 12)
    }

    /// The move the stage plays: the current work move, the current warm-up step, or during rest the move coming up.
    private struct Demo {
        let motion: ExerciseMotion
        let exercise: Exercise
        var warmup: MotionStage.WarmupClock?
        let id: String
        /// Height on a narrow screen until the free height is measured; the split layout's rail fills its column instead.
        let height: CGFloat
    }

    private func demo(_ position: TimerPosition, phase: TimerPhase) -> Demo? {
        if let i = phase.warmupStepIndex, let block = session.warmup {
            let step = block.steps[i]
            guard let motion = model.warmupMotion(for: step.exercise.id) else { return nil }
            return Demo(motion: motion, exercise: step.exercise, warmup: .init(timer, block: block, index: i), id: "warmup-\(i)",
                        height: isShortScreen ? 156 : 170)
        }
        let itemIndex: Int?
        switch phase.kind {
        case .work: itemIndex = phase.itemIndex
        case .rest, .warmup: itemIndex = upcomingMove(after: position)?.itemIndex
        case .cooldown, .steady: itemIndex = nil
        }
        guard let itemIndex else { return nil }
        let exercise = session.items[itemIndex].exercise
        guard let motion = model.workoutMotion(for: exercise.id) else { return nil }
        let height: CGFloat = phase.kind == .work ? (isShortScreen ? 120 : 170) : 136
        return Demo(motion: motion, exercise: exercise, id: exercise.id, height: height)
    }

    private func stage(_ demo: Demo, fills: Bool, cueColor: Color) -> some View {
        // Warm-up steps print their own cue beside the stage.
        MotionStage(motion: demo.motion, exercise: demo.exercise, chrome: fills && demo.warmup == nil ? .cue : .none,
                    cueColor: cueColor, height: fit.height(fallback: demo.height, gaps: 34, scale: stageScale),
                    fills: fills, warmup: demo.warmup)
            .id(demo.id)
    }

    private func upcomingMove(after position: TimerPosition) -> TimerPhase? {
        phases[(position.index + 1)...].first { $0.kind == .work || $0.kind == .steady }
    }

    private func topLabel(_ phase: TimerPhase) -> String {
        switch phase.kind {
        case .work, .rest:
            if session.hasPunchChallenge {
                String(localized: "Block \(((phase.round ?? 1) - 1) * 3 + (phase.itemIndex ?? 0) / 4 + 1) / \(punchBlocks)")
            } else {
                String(localized: "Round \(phase.round ?? 1) / \(rounds)")
            }
        case .warmup:
            if let i = phase.warmupStepIndex, let block = session.warmup {
                String(localized: "Step \(i + 1)/\(block.steps.count)")
            } else { String(localized: "Warm-up") }
        case .cooldown: String(localized: "Cool-down")
        case .steady: String(localized: "Zone 2")
        }
    }
    private func title(_ phase: TimerPhase) -> String {
        switch phase.kind {
        case .work: String(localized: "Work", comment: "Interval phase: effort time (noun)")
        case .rest: String(localized: "Rest", comment: "Interval phase: recovery time (noun)")
        case .warmup: String(localized: "Warm-up")
        case .cooldown: String(localized: "Cool-down")
        case .steady: String(localized: "Steady")
        }
    }

    @ViewBuilder private func moveInfo(_ position: TimerPosition, phase: TimerPhase, foreground: Color) -> some View {
        switch phase.kind {
        case .work:
            let index = phase.itemIndex ?? 0
            let item = session.items[index]
            if session.hasPunchChallenge && index % 4 == 3 {
                Mono(index == 3 && phase.round == 1 ? "Count clean pairs" : "Match your first count", size: 12, color: foreground)
                    .accessibilityIdentifier("punchCue")
            } else if session.usesSingleDumbbell {
                Mono([String(localized: "Hold one light dumbbell"), String(localized: "Alternate sides · stay controlled"),
                      String(localized: "Set the weight down"), String(localized: "Keep hands free")][index], size: 12, color: foreground)
            } else {
                Mono("Move \(index + 1) of \(session.items.count) · \(item.exercise.displayEquipment.first ?? String(localized: "Bodyweight"))", size: 12, color: foreground)
            }
            Text(item.exercise.displayName).textCase(.uppercase).font(Theme.display(isShortScreen ? 32 : 40)).foregroundStyle(foreground)
                .lineLimit(isShortScreen ? 1 : 2).minimumScaleFactor(0.5).padding(.top, 4)
                .accessibilityIdentifier("workExercise")
            HStack(spacing: 6) {
                ForEach(session.items.indices, id: \.self) { other in
                    Rectangle().fill(foreground.opacity(other < index ? 1 : (other == index ? 0.55 : 0.18))).frame(height: 8)
                }
            }.padding(.top, 10)
        case .rest, .warmup:
            if let i = phase.warmupStepIndex, let block = session.warmup {
                let step = block.steps[i]
                Text(step.exercise.displayName).textCase(.uppercase).font(Theme.display(isShortScreen ? 28 : 34)).foregroundStyle(Theme.paper)
                    .lineLimit(1).minimumScaleFactor(0.75)
                    .accessibilityIdentifier("warmupExercise")
                Text(CatalogLocalization.shared.cue(step.cue)).font(Theme.mono(isShortScreen ? 12 : 13)).foregroundStyle(Theme.paper)
                    .lineLimit(isShortScreen ? 3 : nil)
                    .padding(.vertical, isShortScreen ? 4 : 6)
            } else if let next = upcomingMove(after: position), let itemIndex = next.itemIndex {
                let timing = next.kind == .work ? String(localized: "\(next.seconds) s on") : next.seconds.clockLabel
                upNext(timing)
                let exercise = session.items[itemIndex].exercise
                Text(exercise.displayName).textCase(.uppercase).font(Theme.display(isShortScreen ? 26 : 30)).foregroundStyle(Theme.paper)
                    .lineLimit(2).minimumScaleFactor(0.7).padding(.top, 2)
                    .accessibilityIdentifier("upNextExercise")
            } else {
                upNext(nil)
                Display("Cool-down", size: isShortScreen ? 26 : 30, color: Theme.amber).padding(.top, 2)
            }
        case .steady:
            let item = session.items[phase.itemIndex ?? 0]
            Mono("Conversational pace · you can talk", size: 12, color: Theme.dim)
            Text(item.exercise.displayName).textCase(.uppercase).font(Theme.display(44)).foregroundStyle(Theme.paper)
                .lineLimit(2).minimumScaleFactor(0.6).padding(.top, 4)
        case .cooldown:
            Mono("Last part", size: 12, color: Theme.dim)
            Display("Easy movement", size: 44).padding(.top, 4)
        }
    }

    /// Rest is for getting ready, so what is coming reads first.
    private func upNext(_ timing: String?) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Display("Up next", size: isShortScreen ? 34 : 42, color: Theme.orange)
            if let timing { Mono(timing, size: 13, color: Theme.paper) }
        }
        .accessibilityElement(children: .combine)
    }

    // MARK: Finished

    private var finished: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Button { dismiss() } label: { RingIcon(systemName: "xmark", size: 30) }
                        .buttonStyle(.plain).accessibilityLabel("Close timer")
                    Spacer()
                }.padding(.top, 8).padding(.bottom, 10)
                TopRule {
                    Mono("\(session.kind.localizedTitle) · Complete", size: 12)
                } trailing: {
                    Mono(Int(max(0, Double(total) - timer.skippedSeconds).rounded()).clockLabel, size: 12)
                }
                Display("Done", size: 96, color: Theme.green).padding(.top, 24)
                Mono("All intervals complete. Log it while it's fresh.", size: 12, bold: false, color: Theme.dim).padding(.top, 8)
                Spacer()
            }.padding(.horizontal, 22).readableWidth()
            BottomCTA(title: "Log workout", symbol: "checkmark", enabled: loaded && !saving, identifier: "logWorkout") { openDone() }
        }
        .nightBoardScreen()
        .preferredColorScheme(.dark)
        .task {
            UIApplication.shared.isIdleTimerDisabled = false
            try? await Task.sleep(for: .seconds(2))   // let the final bells ring out
            if !Task.isCancelled, timelineFinished { IntervalSounds.shared.stop() }
        }
    }

    // MARK: Actions

    private func closeTimer() {
        guard !closing, !saving else { return }
        closing = true
        UIApplication.shared.isIdleTimerDisabled = false
        IntervalSounds.shared.stop()
        guard timer.isRunning && !timelineFinished else {
            dismiss()
            return
        }
        var paused = timer
        paused.pause()
        timer = paused
        saving = true
        let history = model.history
        let sessionID = session.id
        Task {
            defer { saving = false }
            do {
                try await history?.saveTimer(paused, for: sessionID)
            } catch {
                model.error = error.userMessage
            }
            dismiss()
        }
    }

    private func load() async {
        guard !loaded else { return }
        do { timer = try await model.history?.timer(for: session.id) ?? IntervalTimerState() }
        catch { model.error = error.userMessage }
        if !timer.isRunning && timer.elapsed() == 0 {
            var value = timer
            value.start()
            await persist(value)
        } else {
            reschedule()
        }
        loaded = true
    }
    private func openDone() {
        let now = Date.now
        let position = min(timer.elapsed(at: now), Double(total))
        doneElapsedSeconds = Int(timer.activeElapsed(at: now, cappedAt: Double(total)).rounded())
        doneReachedIDs = IntervalTimeline.reachedItemIDs(for: session, elapsed: position)
        if timer.isRunning {
            var paused = timer
            paused.pause(at: now)
            Task { await persist(paused) }
        }
        showDone = true
    }
    private func togglePause() {
        var value = timer
        if value.isRunning { value.pause() } else { value.start() }
        Task { await persist(value) }
    }
    private func skipWarmup() {
        guard let block = session.warmup else { return }
        var value = timer
        value.skipWarmup(block)
        Task { await persist(value) }
    }
    private func skip() {
        let now = Date.now
        let currentElapsed = timer.elapsed(at: now)
        guard let position = IntervalTimeline.position(phases, elapsed: currentElapsed) else { return }
        var value = timer
        if session.kind == .strength && position.index == phases.count - 1 {
            skipWarmup()
            return
        }
        if position.index + 1 < phases.count {
            value.advance(by: position.remaining + 0.001)
        } else {
            value.pause(at: now)
            value.advance(by: max(0, Double(total) - currentElapsed))
            value.elapsedBeforeStart = max(value.elapsedBeforeStart, Double(total))
            timelineFinished = true
            IntervalSounds.shared.stop()
        }
        Task { await persist(value) }
    }
    private func persist(_ value: IntervalTimerState) async {
        guard !saving else { return }
        saving = true
        defer { saving = false }
        do {
            try await model.history?.saveTimer(value, for: session.id)
            timer = value
            if !closing { reschedule() }
        } catch { model.error = error.userMessage }
    }
    private func reschedule() {
        if timelineFinished && session.kind == .strength { return }
        let elapsed = timer.elapsed()
        let active = !showDone && !timelineFinished && timer.isRunning && elapsed < Double(total)
        UIApplication.shared.isIdleTimerDisabled = active
        if active, soundsOn {
            IntervalSounds.shared.schedule(phases: phases, elapsed: elapsed)
        } else if showDone || !timelineFinished {
            IntervalSounds.shared.stop()
        }
    }
}

// MARK: - Shared timer widgets

private extension TimerPhase {
    var titleColor: Color {
        switch kind {
        case .work: Theme.ink
        case .rest: Theme.green
        case .warmup, .cooldown, .steady: Theme.amber
        }
    }
}

private struct TimerTransportControls: View {
    @Binding var soundsOn: Bool
    let isRunning: Bool
    let enabled: Bool
    let foreground: Color
    let background: Color
    let pauseID: String
    let resumeID: String
    let skipID: String?
    let onTogglePause: () -> Void
    let onSkip: () -> Void

    var body: some View {
        HStack(spacing: 30) {
            Button { soundsOn.toggle() } label: {
                RingIcon(systemName: soundsOn ? "speaker.wave.2.fill" : "speaker.slash.fill", size: 56, color: foreground)
            }
            .accessibilityLabel(soundsOn ? "Turn sounds off" : "Turn sounds on")

            Button(action: onTogglePause) {
                ZStack {
                    Circle().fill(foreground)
                    Image(systemName: isRunning ? "pause.fill" : "play.fill")
                        .font(.system(size: 32, weight: .black))
                        .foregroundStyle(background)
                }
                .frame(width: 84, height: 84)
            }
            .accessibilityLabel(isRunning ? "Pause" : "Resume")
            .accessibilityIdentifier(isRunning ? pauseID : resumeID)
            .disabled(!enabled)

            let skipButton = Button(action: onSkip) {
                RingIcon(systemName: "forward.end.fill", size: 56, color: foreground)
            }
            .accessibilityLabel("Skip to next interval")
            .disabled(!enabled)
            if let skipID {
                skipButton.accessibilityIdentifier(skipID)
            } else {
                skipButton
            }
        }
        .buttonStyle(.plain)
        .frame(maxWidth: .infinity)
    }
}

private struct PhaseProgressBar: View {
    let fraction: Double
    let color: Color
    var body: some View {
        GeometryReader { geometry in
            let clamped = min(1, max(0, fraction))
            ZStack(alignment: .leading) {
                Rectangle().fill(color.opacity(0.2))
                Rectangle().fill(color).frame(width: geometry.size.width * clamped)
            }
        }.frame(height: 10)
    }
}

private struct CountdownBoxes: View {
    let remaining: Int
    var body: some View {
        HStack(spacing: 10) {
            ForEach([3, 2, 1], id: \.self) { number in
                let lit = remaining == number
                Text("\(number)").font(Theme.display(34))
                    .foregroundStyle(lit ? Theme.ink : Theme.muted)
                    .frame(maxWidth: .infinity, minHeight: 52)
                    .background { if lit { Rectangle().fill(Theme.paper) } else { Rectangle().stroke(Theme.line, lineWidth: 2) } }
            }
        }
        .accessibilityHidden(true)
    }
}

// MARK: - Standalone Interval Timer

/// Free-form Night Board interval timer launched from Today's top bar, independent of planned workouts or logs.
struct StandaloneIntervalTimerView: View {
    private struct Preset: Identifiable {
        let id: String
        let name: String
        let detail: String
        let work: Int
        let rest: Int
        let rounds: Int
    }

    private struct RunPlan {
        let phases: [TimerPhase]
        let total: Int
        let rounds: Int
        let workSeconds: Int
        let restSeconds: Int
    }

    private enum Mode {
        case setup
        case active(RunPlan)
    }

    private static let workRange = 5...300
    private static let restRange = 0...300
    private static let roundsRange = 1...50
    private static let prepRange = 0...30

    private static let presets: [Preset] = [
        Preset(id: "tabata", name: "Tabata", detail: String(localized: "20s / 10s · ×8"), work: 20, rest: 10, rounds: 8),
        Preset(id: "45-15", name: "45 / 15", detail: String(localized: "45s / 15s · ×10"), work: 45, rest: 15, rounds: 10),
        Preset(id: "30-30", name: "30 / 30", detail: String(localized: "30s / 30s · ×10"), work: 30, rest: 30, rounds: 10),
        Preset(id: "emom", name: "EMOM", detail: "1:00 · ×10", work: 60, rest: 0, rounds: 10),
    ]

    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.isShortScreen) private var isShortScreen
    @AppStorage("standaloneWorkSeconds") private var workSeconds = 45
    @AppStorage("standaloneRestSeconds") private var restSeconds = 15
    @AppStorage("standaloneRounds") private var rounds = 10
    @AppStorage("standalonePrepSeconds") private var prepSeconds = 5
    @AppStorage("intervalSounds") private var soundsOn = true

    @State private var mode: Mode = .setup
    @State private var timer = IntervalTimerState()
    @State private var timelineFinished = false

    private var clampedWork: Int { Self.clamp(workSeconds, to: Self.workRange) }
    private var clampedRest: Int { Self.clamp(restSeconds, to: Self.restRange) }
    private var clampedRounds: Int { Self.clamp(rounds, to: Self.roundsRange) }
    private var clampedPrep: Int { Self.clamp(prepSeconds, to: Self.prepRange) }

    private static func clamp(_ value: Int, to range: ClosedRange<Int>) -> Int {
        min(range.upperBound, max(range.lowerBound, value))
    }

    private var setupPhases: [TimerPhase] {
        IntervalTimeline.customPhases(workSeconds: clampedWork, restSeconds: clampedRest, rounds: clampedRounds, prepSeconds: clampedPrep)
    }

    private var setupTotal: Int {
        setupPhases.reduce(0) { $0 + $1.seconds }
    }

    var body: some View {
        Group {
            switch mode {
            case .setup:
                setupView
            case .active(let plan):
                TimelineView(.animation(minimumInterval: 0.25, paused: !timer.isRunning || timelineFinished)) { context in
                    let elapsed = timer.isRunning && !timelineFinished ? timer.elapsed(at: max(context.date, .now)) : timer.elapsed()
                    if let position = IntervalTimeline.position(plan.phases, elapsed: elapsed) {
                        runningView(plan, position: position, elapsed: elapsed)
                    } else {
                        finishedView(plan).onAppear { timelineFinished = true }
                    }
                }
            }
        }
        .onChange(of: soundsOn) { _, _ in reschedule() }
        .onChange(of: scenePhase) { _, phase in if phase == .active, !timelineFinished { reschedule() } }
        .onDisappear {
            IntervalSounds.shared.stop()
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    // MARK: Setup

    private var setupView: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        Button { dismiss() } label: { RingIcon(systemName: "xmark", size: 30) }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Close interval timer")
                            .accessibilityIdentifier("closeStandaloneTimer")
                        Spacer()
                        Button { soundsOn.toggle() } label: {
                            RingIcon(systemName: soundsOn ? "speaker.wave.2.fill" : "speaker.slash.fill", size: 30, color: soundsOn ? Theme.paper : Theme.dim)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(soundsOn ? "Turn sounds off" : "Turn sounds on")
                    }
                    .padding(.top, 8)
                    .padding(.bottom, 10)

                    TopRule("Interval timer", "Total \(setupTotal.clockLabel)")

                    HStack(alignment: .lastTextBaseline, spacing: 10) {
                        Display(setupTotal.clockLabel, size: 64)
                            .monospacedDigit()
                            .accessibilityIdentifier("standaloneSetupTotal")
                        Spacer(minLength: 4)
                        Mono("\(clampedRounds) rounds", size: 12, color: Theme.orange)
                    }
                    .padding(.top, 10)

                    Mono(summaryLine(work: clampedWork, rest: clampedRest, rounds: clampedRounds, prep: clampedPrep),
                         size: 11, bold: false, color: Theme.muted)
                        .padding(.top, 2)

                    PhaseTimelineBar(phases: setupPhases, height: 24)
                        .padding(.top, 14)

                    Mono("Presets", size: 10, color: Theme.dim)
                        .padding(.top, 20)
                        .padding(.bottom, 8)

                    let presetColumns = Array(repeating: GridItem(.flexible(), spacing: 8), count: typeSize.isAccessibilitySize ? 1 : 2)
                    LazyVGrid(columns: presetColumns, spacing: 8) {
                        ForEach(Self.presets) { preset in
                            let selected = clampedWork == preset.work && clampedRest == preset.rest && clampedRounds == preset.rounds
                            Button {
                                workSeconds = preset.work
                                restSeconds = preset.rest
                                rounds = preset.rounds
                            } label: {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(preset.name).textCase(.uppercase)
                                        .font(Theme.display(22))
                                        .foregroundStyle(selected ? Theme.ink : Theme.paper)
                                    Mono(preset.detail, size: 10, bold: false, color: selected ? Theme.ink.opacity(0.75) : Theme.dim)
                                }
                                .frame(maxWidth: .infinity, minHeight: 58, alignment: .leading)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(selected ? Theme.paper : Theme.stage)
                                .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
                                .overlay {
                                    if !selected {
                                        RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1.5)
                                    }
                                }
                                .contentShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
                            }
                            .buttonStyle(.plain)
                            .accessibilityAddTraits(selected ? .isSelected : [])
                            .accessibilityIdentifier("timerPreset-\(preset.id)")
                        }
                    }

                    VStack(spacing: 0) {
                        Rectangle().fill(Theme.rule).frame(height: 2).padding(.top, 20)
                        stepperRow(String(localized: "Work", comment: "Interval phase: effort time (noun)"), color: Theme.orange, storage: $workSeconds, range: Self.workRange, step: 5, format: Self.durationLabel)
                        stepperRow(String(localized: "Rest", comment: "Interval phase: recovery time (noun)"), color: Theme.green, storage: $restSeconds, range: Self.restRange, step: 5, format: Self.durationLabel)
                        stepperRow(String(localized: "Rounds"), color: Theme.paper, storage: $rounds, range: Self.roundsRange, step: 1, format: { String(Int($0)) })
                        stepperRow(String(localized: "Get ready"), color: Theme.amber, storage: $prepSeconds, range: Self.prepRange, step: 5, format: Self.durationLabel)
                    }
                    .padding(.bottom, 24)
                }
                .padding(.horizontal, 22)
                .readableWidth()
            }
            .clipped()

            BottomCTA(title: "Start", symbol: "play.fill", identifier: "startStandaloneTimer") {
                startRun()
            }
        }
        .nightBoardScreen()
        .preferredColorScheme(.dark)
    }

    @ViewBuilder private func stepperRow(_ title: String, color: Color, storage: Binding<Int>,
                                         range: ClosedRange<Int>, step: Double,
                                         format: @escaping (Double) -> String) -> some View {
        let doubleBinding = Binding<Double>(
            get: { Double(Self.clamp(storage.wrappedValue, to: range)) },
            set: { storage.wrappedValue = Self.clamp(Int($0.rounded()), to: range) }
        )
        let stepper = ValueStepper(value: doubleBinding, step: step,
                                   range: Double(range.lowerBound)...Double(range.upperBound),
                                   format: format, label: title)
        Group {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 6) {
                    Mono(title, size: 12, color: color)
                    stepper
                }
            } else {
                HStack {
                    Mono(title, size: 12, color: color)
                    Spacer()
                    stepper
                }
            }
        }
        .padding(.vertical, 10)
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
    }

    // MARK: Running

    @ViewBuilder private func runningView(_ plan: RunPlan, position: TimerPosition, elapsed: TimeInterval) -> some View {
        let phase = plan.phases[position.index]
        let isWork = phase.kind == .work
        let isPaused = !timer.isRunning
        let foreground = isWork ? Theme.ink : Theme.paper
        let background = isWork ? Theme.orange : Theme.ink
        let remaining = Int(position.remaining.rounded(.up))
        let left = max(0, Int((Double(plan.total) - elapsed).rounded(.up)))

        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Button { dismiss() } label: { RingIcon(systemName: "xmark", size: 30, color: foreground) }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Close interval timer")
                Spacer()
                Button { resetToSetup() } label: {
                    Mono("Reset", size: 12, color: foreground)
                        .frame(minWidth: 44, minHeight: 44, alignment: .trailing)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("resetStandaloneTimer")
            }
            .padding(.top, 8)
            .padding(.bottom, 6)

            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    TopRule(color: isWork ? Theme.ink : Theme.rule) {
                        Mono(phase.kind == .warmup ? "Interval timer" : "Round \(phase.round ?? 1) / \(plan.rounds)", size: 12, color: foreground)
                    } trailing: {
                        Mono("\(left.clockLabel) left", size: 12, color: foreground)
                    }

                    Display(isPaused ? String(localized: "Paused") : phaseTitle(phase), size: 38, color: isPaused ? foreground : phase.titleColor)
                        .padding(.top, 10)
                        .accessibilityIdentifier("standalonePhaseTitle")

                    Text(remaining.clockLabel)
                        .font(Theme.displayFixed(isShortScreen ? 96 : 124))
                        .foregroundStyle(foreground)
                        .opacity(isPaused ? 0.5 : 1)
                        .lineLimit(1)
                        .minimumScaleFactor(0.35)
                        .monospacedDigit()
                        .accessibilityLabel(isPaused ? "\(remaining) seconds left in \(phaseTitle(phase)), paused" : "\(remaining) seconds left in \(phaseTitle(phase))")
                        .accessibilityIdentifier("standaloneCountdown")

                    if isWork {
                        PhaseProgressBar(fraction: position.phaseElapsed / Double(max(1, phase.seconds)), color: foreground)
                            .padding(.top, 8)
                            .padding(.bottom, 16)
                    } else if remaining <= 3 {
                        CountdownBoxes(remaining: remaining)
                            .padding(.top, 10)
                            .padding(.bottom, 16)
                    } else {
                        Spacer().frame(height: 14)
                    }

                    runFooter(plan, position: position, phase: phase, foreground: foreground)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.bottom, 20)
            }
            .clipped()
            .safeAreaInset(edge: .bottom, spacing: 0) {
                TimerTransportControls(
                    soundsOn: $soundsOn,
                    isRunning: timer.isRunning,
                    enabled: true,
                    foreground: foreground,
                    background: background,
                    pauseID: "pauseStandaloneTimer",
                    resumeID: "resumeStandaloneTimer",
                    skipID: "skipStandalonePhase",
                    onTogglePause: togglePause,
                    onSkip: { skipPhase(in: plan) }
                )
                .padding(.top, 14)
                .padding(.bottom, 12)
                .background(background)
            }
        }
        .padding(.horizontal, 22)
        .readableWidth()
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(background.ignoresSafeArea())
        .preferredColorScheme(isWork ? .light : .dark)
        .sensoryFeedback(.impact(weight: .heavy), trigger: position.index)
        .animation(.easeOut(duration: 0.15), value: position.index)
    }

    @ViewBuilder private func runFooter(_ plan: RunPlan, position: TimerPosition, phase: TimerPhase, foreground: Color) -> some View {
        let currentRound = phase.round ?? 0
        if plan.rounds <= 20 {
            HStack(spacing: 4) {
                ForEach(1...plan.rounds, id: \.self) { round in
                    let completed = round < currentRound || (round == currentRound && phase.kind == .rest)
                    let active = round == currentRound && phase.kind == .work
                    let opacity: Double = completed ? 1 : (active ? 0.55 : 0.18)
                    Rectangle().fill(foreground.opacity(opacity)).frame(height: 8)
                }
            }
            .accessibilityHidden(true)
            .padding(.bottom, 14)
        } else {
            let completedRounds = phase.kind == .rest ? currentRound : max(0, currentRound - 1)
            PhaseProgressBar(fraction: Double(completedRounds) / Double(max(1, plan.rounds)), color: foreground)
                .padding(.bottom, 14)
        }

        if position.index + 1 < plan.phases.count {
            let next = plan.phases[position.index + 1]
            let nextLabel = next.kind == .work
                ? String(localized: "Round \(next.round ?? 1) · \(Self.durationLabel(Double(next.seconds)))")
                : String(localized: "Rest · \(Self.durationLabel(Double(next.seconds)))")
            Mono("Up next · \(nextLabel)", size: 12, bold: false, color: phase.kind == .work ? foreground : Theme.dim)
        } else {
            Mono("Final round", size: 12, bold: false, color: foreground)
        }
    }

    // MARK: Finished

    private func finishedView(_ plan: RunPlan) -> some View {
        let activeSeconds = Int(timer.activeElapsed(cappedAt: Double(plan.total)).rounded())
        return VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        Button { dismiss() } label: { RingIcon(systemName: "xmark", size: 30) }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Close interval timer")
                        Spacer()
                    }
                    .padding(.top, 8)
                    .padding(.bottom, 10)

                    TopRule("Interval timer · Complete", activeSeconds.clockLabel)

                    Display("Done", size: 96, color: Theme.green)
                        .padding(.top, 24)
                        .accessibilityIdentifier("standaloneTimerDone")

                    Mono("\(plan.rounds) rounds · \(summaryLine(work: plan.workSeconds, rest: plan.restSeconds, rounds: plan.rounds, prep: 0))",
                         size: 12, bold: false, color: Theme.dim)
                        .padding(.top, 8)
                }
                .padding(.horizontal, 22)
                .padding(.bottom, 24)
                .readableWidth()
            }
            .clipped()

            Button { resetToSetup() } label: {
                HStack {
                    Text("Edit timer").textCase(.uppercase)
                        .font(Theme.display(20, relativeTo: .title3))
                    Spacer()
                    Image(systemName: "slider.horizontal.3")
                        .font(.body.weight(.bold))
                }
                .foregroundStyle(Theme.paper)
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
                .frame(maxWidth: .infinity, minHeight: 48)
                .overlay(RoundedRectangle(cornerRadius: Theme.ctaRadius).stroke(Theme.paper, lineWidth: 2))
                .contentShape(RoundedRectangle(cornerRadius: Theme.ctaRadius))
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 22)
            .padding(.top, 8)
            .padding(.bottom, 4)
            .readableWidth()
            .accessibilityIdentifier("editStandaloneTimer")

            BottomCTA(title: "Run again", symbol: "arrow.clockwise", identifier: "restartStandaloneTimer") {
                startRun(plan: plan)
            }
        }
        .nightBoardScreen()
        .preferredColorScheme(.dark)
        .task {
            UIApplication.shared.isIdleTimerDisabled = false
            try? await Task.sleep(for: .seconds(2))
            if !Task.isCancelled, timelineFinished { IntervalSounds.shared.stop() }
        }
    }

    // MARK: Actions & helpers

    private func startRun(plan existing: RunPlan? = nil) {
        let plan = existing ?? RunPlan(
            phases: setupPhases,
            total: setupTotal,
            rounds: clampedRounds,
            workSeconds: clampedWork,
            restSeconds: clampedRest
        )
        var fresh = IntervalTimerState()
        fresh.start()
        timelineFinished = false
        timer = fresh
        mode = .active(plan)
        reschedule()
    }

    private func resetToSetup() {
        IntervalSounds.shared.stop()
        UIApplication.shared.isIdleTimerDisabled = false
        timelineFinished = false
        timer = IntervalTimerState()
        mode = .setup
    }

    private func togglePause() {
        var value = timer
        if value.isRunning { value.pause() } else { value.start() }
        timer = value
        reschedule()
    }

    private func skipPhase(in plan: RunPlan) {
        let now = Date.now
        let currentElapsed = timer.elapsed(at: now)
        guard let position = IntervalTimeline.position(plan.phases, elapsed: currentElapsed) else { return }
        var value = timer
        if position.index + 1 < plan.phases.count {
            value.advance(by: position.remaining + 0.001)
        } else {
            value.pause(at: now)
            value.advance(by: max(0, Double(plan.total) - currentElapsed))
            value.elapsedBeforeStart = max(value.elapsedBeforeStart, Double(plan.total))
            timelineFinished = true
        }
        timer = value
        reschedule()
    }

    private func reschedule() {
        guard case .active(let plan) = mode else {
            UIApplication.shared.isIdleTimerDisabled = false
            IntervalSounds.shared.stop()
            return
        }
        let elapsed = timer.elapsed()
        let active = !timelineFinished && timer.isRunning && elapsed < Double(plan.total)
        UIApplication.shared.isIdleTimerDisabled = active
        if active, soundsOn {
            IntervalSounds.shared.schedule(phases: plan.phases, elapsed: elapsed)
        } else {
            IntervalSounds.shared.stop()
        }
    }

    private func phaseTitle(_ phase: TimerPhase) -> String {
        switch phase.kind {
        case .warmup: String(localized: "Get ready")
        case .work: String(localized: "Work", comment: "Interval phase: effort time (noun)")
        case .rest: String(localized: "Rest", comment: "Interval phase: recovery time (noun)")
        case .cooldown: String(localized: "Cool-down")
        case .steady: String(localized: "Steady")
        }
    }

    private func summaryLine(work: Int, rest: Int, rounds: Int, prep: Int) -> String {
        let workLabel = Self.durationLabel(Double(work))
        let base: String
        if rounds == 1 {
            base = String(localized: "\(workLabel) work")
        } else if rest > 0 {
            base = String(localized: "\(workLabel) on · \(Self.durationLabel(Double(rest))) rest")
        } else if work == 60 {
            base = String(localized: "1:00 EMOM")
        } else {
            base = String(localized: "\(workLabel) on · no rest")
        }
        return prep > 0 ? String(localized: "\(base) · \(Self.durationLabel(Double(prep))) ready") : base
    }

    private static func durationLabel(_ value: Double) -> String {
        let seconds = Int(value)
        if seconds == 0 { return String(localized: "OFF", comment: "Duration stepper value when set to zero") }
        if seconds < 60 { return String(localized: "\(seconds)s", comment: "Duration in seconds, short") }
        return seconds.clockLabel
    }
}

/// Guided standalone warm-up runner launched from `OPTIONS ⌄` or Rest day `START WARM-UP`.
/// Reuses the amber warm-up phase UI without touching the scheduled workout or Journal.
struct StandaloneWarmupView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.isShortScreen) private var isShortScreen
    @Environment(\.isSplitLayout) private var isSplitLayout
    @Environment(\.stageScale) private var stageScale
    let block: WarmupBlock
    private let phases: [TimerPhase]
    private let total: Int

    @State private var timer = IntervalTimerState()
    @State private var hasStarted = false
    @State private var finished = false
    @State private var fit = StageFit()
    @AppStorage("intervalSounds") private var soundsOn = true

    init(block: WarmupBlock) {
        self.block = block
        let built = IntervalTimeline.warmupPhases(for: block)
        self.phases = built
        self.total = built.reduce(0) { $0 + $1.seconds }
    }

    var body: some View {
        TimelineView(.animation(minimumInterval: 0.1, paused: !timer.isRunning || finished)) { context in
            let elapsed = timer.isRunning && !finished ? timer.elapsed(at: max(context.date, .now)) : timer.elapsed()
            if let position = IntervalTimeline.position(phases, elapsed: elapsed) {
                runningView(index: position.index, remaining: position.remaining, elapsed: elapsed)
            } else if !phases.isEmpty {
                runningView(index: phases.count - 1, remaining: 0, elapsed: Double(total))
                    .onAppear { completeNaturally() }
            } else {
                Color.clear
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Theme.ink.ignoresSafeArea())
                    .onAppear { closeNow() }
            }
        }
        .onAppear {
            guard !hasStarted else { return }
            hasStarted = true
            timer.start()
            rescheduleCues()
        }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            IntervalSounds.shared.stop()
        }
        .onChange(of: soundsOn) { _, _ in rescheduleCues() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active, !finished {
                rescheduleCues()
            } else if phase != .active {
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
        .task(id: finished) {
            guard finished else { return }
            try? await Task.sleep(for: .seconds(1.2))
            guard !Task.isCancelled else { return }
            IntervalSounds.shared.stop()
            dismiss()
        }
    }

    @ViewBuilder private func runningView(index: Int, remaining remainingSeconds: TimeInterval, elapsed: TimeInterval) -> some View {
        let phase = phases[index]
        let stepIndex = phase.warmupStepIndex ?? index
        let step = block.steps[stepIndex]
        let motion = model.warmupMotion(for: step.exercise.id)
        Group {
            if isSplitLayout {
                StageSplit {
                    VStack(alignment: .leading, spacing: 0) {
                        header
                        ScrollView {
                            VStack(alignment: .leading, spacing: 0) {
                                clock(stepIndex: stepIndex, step: step, remaining: remainingSeconds, elapsed: elapsed)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .clipped()
                        controls
                    }
                } trailing: {
                    VStack(alignment: .leading, spacing: 0) {
                        if let motion {
                            stage(motion, step: step, stepIndex: stepIndex, fills: true)
                            VStack(alignment: .leading, spacing: 0) { stepInfo(step) }.padding(.top, 14)
                        } else {
                            Spacer(minLength: 0)
                            VStack(alignment: .leading, spacing: 0) { stepInfo(step) }
                            Spacer(minLength: 0)
                        }
                    }
                    .padding(.top, 14)
                    .padding(.bottom, 12)
                }
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    header
                    ScrollView {
                        VStack(alignment: .leading, spacing: 0) {
                            VStack(alignment: .leading, spacing: 0) {
                                clock(stepIndex: stepIndex, step: step, remaining: remainingSeconds, elapsed: elapsed)
                            }
                            .measuredHeight { fit.clock = $0 }
                            VStack(alignment: .leading, spacing: 0) { stepInfo(step) }
                                .measuredHeight { fit.info = $0 }
                            if let motion { stage(motion, step: step, stepIndex: stepIndex, fills: false).padding(.top, 10) }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.bottom, isShortScreen ? 10 : 20)
                    }
                    .visibleHeight { fit.viewport = $0 }
                    .clipped()
                    .safeAreaInset(edge: .bottom, spacing: 0) {
                        controls.background(Theme.ink)
                    }
                }
                .padding(.horizontal, 22)
                .readableWidth()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Theme.ink.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .sensoryFeedback(.impact(weight: .heavy), trigger: index)
        .animation(.easeOut(duration: 0.15), value: index)
    }

    private var header: some View {
        HStack {
            Button { closeNow() } label: { RingIcon(systemName: "xmark", size: 30, color: Theme.paper) }
                .buttonStyle(.plain)
                .accessibilityLabel("Close warm-up")
            Spacer()
            Button { closeNow() } label: {
                Mono("End", size: 12, color: Theme.orange)
                    .frame(minWidth: 44, minHeight: 44, alignment: .trailing)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("endStandaloneWarmup")
        }
        .padding(.top, isShortScreen ? 4 : 8)
        .padding(.bottom, isShortScreen ? 4 : 6)
    }

    @ViewBuilder private func clock(stepIndex: Int, step: WarmupStep, remaining remainingSeconds: TimeInterval, elapsed: TimeInterval) -> some View {
        let remaining = Int(remainingSeconds.rounded(.up))
        let left = max(0, Int((Double(total) - elapsed).rounded(.up)))
        let isPaused = !timer.isRunning && !finished
        TopRule(color: Theme.rule) {
            Mono("Step \(stepIndex + 1)/\(block.steps.count)", size: 12, color: Theme.paper)
        } trailing: {
            Mono("\(left.clockLabel) left", size: 12, color: Theme.paper)
        }

        Display(isPaused ? "Paused" : "Warm-up", size: isShortScreen ? 24 : 30, color: isPaused ? Theme.paper : Theme.amber)
            .padding(.top, isShortScreen ? 6 : 10)
            .accessibilityIdentifier("standaloneWarmupTitle")

        Text(remaining.clockLabel)
            .font(Theme.displayFixed(isShortScreen ? 66 : 82))
            .foregroundStyle(Theme.paper)
            .opacity(isPaused ? 0.5 : 1)
            .lineLimit(1)
            .minimumScaleFactor(0.35)
            .monospacedDigit()
            .accessibilityLabel(isPaused ? "\(remaining) seconds left in \(step.exercise.displayName), paused" : "\(remaining) seconds left in \(step.exercise.displayName)")
            .accessibilityIdentifier("standaloneWarmupCountdown")

        if remaining <= 3 && remaining > 0 {
            CountdownBoxes(remaining: remaining).padding(.top, isShortScreen ? 6 : 10).padding(.bottom, isShortScreen ? 8 : 14)
        } else {
            Spacer().frame(height: isShortScreen ? 6 : 12)
        }
    }

    @ViewBuilder private func stepInfo(_ step: WarmupStep) -> some View {
        Text(step.exercise.displayName).textCase(.uppercase)
            .font(Theme.display(isShortScreen ? 28 : 34))
            .foregroundStyle(Theme.paper)
            .lineLimit(1)
            .minimumScaleFactor(0.75)
            .accessibilityIdentifier("warmupExercise")
        Text(CatalogLocalization.shared.cue(step.cue))
            .font(Theme.mono(isShortScreen ? 12 : 13))
            .foregroundStyle(Theme.paper)
            .lineLimit(isShortScreen ? 3 : nil)
            .padding(.vertical, isShortScreen ? 4 : 6)
    }

    private func stage(_ motion: ExerciseMotion, step: WarmupStep, stepIndex: Int, fills: Bool) -> some View {
        MotionStage(motion: motion, exercise: step.exercise,
                    height: fit.height(fallback: isShortScreen ? 156 : 170, gaps: isShortScreen ? 20 : 30, scale: stageScale), fills: fills,
                    warmup: .init(timer, block: block, index: stepIndex)).id(stepIndex)
    }

    private var controls: some View {
        TimerTransportControls(
            soundsOn: $soundsOn,
            isRunning: timer.isRunning,
            enabled: !finished,
            foreground: Theme.paper,
            background: Theme.ink,
            pauseID: "pauseStandaloneWarmup",
            resumeID: "resumeStandaloneWarmup",
            skipID: "skipStandaloneWarmup",
            onTogglePause: togglePause,
            onSkip: skipStep
        )
        .padding(.top, isShortScreen ? 8 : 14)
        .padding(.bottom, isShortScreen ? 8 : 12)
    }

    private func togglePause() {
        guard !finished else { return }
        if timer.isRunning { timer.pause() } else { timer.start() }
        rescheduleCues()
    }

    private func skipStep() {
        guard !finished else { return }
        let now = Date.now
        let currentElapsed = timer.elapsed(at: now)
        guard let position = IntervalTimeline.position(phases, elapsed: currentElapsed) else {
            closeNow()
            return
        }
        timer.advance(by: position.remaining + 0.05)
        if IntervalTimeline.position(phases, elapsed: timer.elapsed(at: now)) == nil {
            closeNow()
        } else {
            rescheduleCues()
        }
    }

    private func completeNaturally() {
        guard !finished else { return }
        finished = true
        if timer.isRunning { timer.pause() }
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func closeNow() {
        finished = true
        if timer.isRunning { timer.pause() }
        UIApplication.shared.isIdleTimerDisabled = false
        IntervalSounds.shared.stop()
        dismiss()
    }

    private func rescheduleCues() {
        let elapsed = timer.elapsed()
        let active = !finished && timer.isRunning && elapsed < Double(total)
        UIApplication.shared.isIdleTimerDisabled = active
        if active && soundsOn {
            IntervalSounds.shared.schedule(phases: phases, elapsed: elapsed)
        } else if !finished {
            IntervalSounds.shared.stop()
        }
    }
}
