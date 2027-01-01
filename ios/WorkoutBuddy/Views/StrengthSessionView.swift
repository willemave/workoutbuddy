import SwiftUI
import WorkoutCore

/// One move at a time. Log reps and weight for each set. Strength has no countdown.
struct StrengthSessionView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @Environment(\.isShortScreen) private var isShortScreen
    @Environment(\.isSplitLayout) private var isSplitLayout
    let session: WorkoutSession
    @AppStorage("weightUnit") private var weightUnit = "kg"
    @State private var index = 0
    @State private var logged: [String: [StrengthSet]] = [:]
    @State private var reps: Double = 10
    @State private var weight: Double = 0
    @State private var startedAt: Date

    init(session: WorkoutSession, preparationSeconds: TimeInterval = 0) {
        self.session = session
        _startedAt = State(initialValue: Date.now.addingTimeInterval(-preparationSeconds))
    }
    @State private var lastSetAt: Date?
    @State private var extraSet = false
    @State private var showDone = false
    @State private var confirmLeave = false
    @State private var loaded = false

    @State private var skippedIndex: Int?
    private var targets: [Int]? { skippedIndex == nil ? session.ladderReps(at: index) : nil }
    private var item: WorkoutItem { session.items[index] }
    private var prescribed: Int { item.prescribedSets ?? 3 }
    private var setsDone: Int { logged[item.id]?.count ?? 0 }
    private var order: (partner: Int?, following: Int) {
        session.strengthOrder(at: index, logged: logged, skippedIndex: skippedIndex)
    }
    private var isLast: Bool { order.following >= session.items.count }
    private var canLogSet: Bool { (setsDone < prescribed || extraSet) && setsDone < 20 }
    private static let bodyweightGear: Set<String> = ["bodyweight", "mat", "wall"]
    private var isBodyweight: Bool {
        item.exercise.equipment.allSatisfy { Self.bodyweightGear.contains($0.lowercased()) }
    }
    private var showInstruction: Bool {
        let trimmed = item.instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        return !trimmed.isEmpty && trimmed.caseInsensitiveCompare(item.exercise.name) != .orderedSame
    }

    var body: some View {
        Group {
            if isSplitLayout {
                StageSplit {
                    column(inset: 0)
                } trailing: {
                    VStack(alignment: .leading, spacing: 0) {
                        if let motion {
                            MotionStage(motion: motion, exercise: item.exercise, chrome: .cue, fills: true,
                                        suspended: confirmLeave || showDone)
                                .id(item.exercise.id)
                        } else {
                            Spacer(minLength: 0)
                        }
                        if targets == nil && showInstruction {
                            Text(CatalogLocalization.shared.cue(item.instruction)).font(Theme.mono(12)).foregroundStyle(Theme.dim).padding(.top, 10)
                        }
                    }
                    .padding(.top, 14)
                    .padding(.bottom, 10)
                }
            } else {
                column(inset: 22)
            }
        }
        .nightBoardScreen()
        .preferredColorScheme(.dark)
        .toolbar(.hidden, for: .navigationBar)
        .navigationDestination(isPresented: $showDone) {
            DoneView(session: session, strengthSets: logged, elapsedSeconds: Int(Date.now.timeIntervalSince(startedAt)))
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            if !loaded { prefill(); loaded = true }
        }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .onChange(of: index) { _, _ in prefill(); lastSetAt = nil; extraSet = false }
        .alert("Leave this workout?", isPresented: $confirmLeave) {
            Button("Leave workout", role: .destructive) { dismiss() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Sets you logged here are not saved.")
        }
    }

    private var motion: ExerciseMotion? { model.workoutMotion(for: item.exercise.id) }

    /// The logging controls. On a narrow screen this is the whole screen, with the stage inline.
    private func column(inset: CGFloat) -> some View {
        VStack(spacing: 0) {
            HStack {
                Button { confirmLeave = true } label: { RingIcon(systemName: "xmark", size: 30) }
                    .buttonStyle(.plain).accessibilityLabel("Close workout")
                Spacer()
                Button { showDone = true } label: { Mono("End workout", size: 12, color: Theme.dim).frame(minHeight: 44).contentShape(Rectangle()) }
                    .buttonStyle(.plain).accessibilityIdentifier("endWorkout")
            }
            .padding(.horizontal, inset)
            .padding(.top, 8)
            .padding(.bottom, 6)
            .readableWidth()
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    TopRule {
                        Mono("Move \(index + 1) of \(session.items.count)", size: 12)
                    } trailing: {
                        TimelineView(.animation(minimumInterval: 1, paused: showDone)) { context in
                            HStack(spacing: 4) {
                                Image(systemName: "stopwatch").font(.system(size: 11, weight: .bold))
                                Mono(Int(context.date.timeIntervalSince(startedAt)).clockLabel, size: 12)
                            }
                            .foregroundStyle(Theme.paper)
                        }
                    }
                    Mono("\(item.exercise.displayEquipment.first ?? String(localized: "Bodyweight")) · \(prescribed) sets", size: 12, color: Theme.dim).padding(.top, 16)
                    Text(item.exercise.displayName).textCase(.uppercase).font(Theme.display(isShortScreen ? 38 : 50)).foregroundStyle(Theme.paper)
                        .lineLimit(2).minimumScaleFactor(0.6).padding(.top, 6)
                        .padding(.bottom, 14)
                    if !isSplitLayout, let motion {
                        MotionStage(motion: motion, exercise: item.exercise, height: isShortScreen ? 116 : 210,
                                    suspended: confirmLeave || showDone)
                            .id(item.exercise.id)
                            .padding(.bottom, 14)
                    }
                    if let targets {
                        let partner = isLast ? String(localized: "push-ups") : String(localized: "squats")
                        let reps = targets.map(String.init).joined(separator: " / ")
                        Mono("\(reps) reps · alternate with \(partner)", size: 12, color: Theme.amber)
                            .accessibilityIdentifier("ladderTargets")
                            .padding(.bottom, 14)
                    } else if showInstruction && !isSplitLayout && !isShortScreen {
                        // Short screens drop the coaching paragraph so the first set row stays in view.
                        Text(CatalogLocalization.shared.cue(item.instruction)).font(Theme.mono(12)).foregroundStyle(Theme.dim).padding(.bottom, 14)
                    }
                    setTable
                    restLine.padding(.top, 12)
                }.padding(.horizontal, inset).padding(.bottom, 24).readableWidth()
            }
            .clipped()
            cta(inset: inset)
        }
    }

    // MARK: Set table

    @ScaledMetric(relativeTo: .title2) private var numberWidth: CGFloat = 40

    private var setTable: some View {
        VStack(spacing: 0) {
            HStack(spacing: 0) {
                Mono("Set", size: 12, color: Theme.dim).frame(minWidth: numberWidth, alignment: .leading)
                Mono("Reps", size: 12, color: Theme.dim).frame(maxWidth: .infinity)
                if !isBodyweight {
                    Mono(weightUnit, size: 12, color: Theme.dim).frame(maxWidth: .infinity)
                }
            }.padding(.bottom, 6)
            Rectangle().fill(Theme.rule).frame(height: 2)
            ForEach(0..<max(prescribed, setsDone + (canLogSet ? 1 : 0)), id: \.self) { row in
                setRow(row)
            }
            if targets == nil && !canLogSet && setsDone < 20 {
                Button { extraSet = true } label: { Mono("+ Add another set", size: 12, color: Theme.paper).frame(minHeight: 44).contentShape(Rectangle()) }
                    .buttonStyle(.plain).padding(.top, 10).frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    @ViewBuilder private func setRow(_ row: Int) -> some View {
        let sets = logged[item.id] ?? []
        let active = row == sets.count && canLogSet
        let number = Text("\(row + 1)").font(Theme.display(28)).monospacedDigit()
            .foregroundStyle(active ? Theme.paper : (row < sets.count ? Theme.green : Theme.muted))
            .frame(minWidth: numberWidth, alignment: .leading)
        Group {
            if active {
                if isBodyweight {
                    HStack(spacing: 0) {
                        number
                        repsControl.fixedSize().frame(maxWidth: .infinity)
                    }
                } else {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 0) {
                            number
                            repsControl.fixedSize().frame(maxWidth: .infinity)
                            weightControl.fixedSize().frame(maxWidth: .infinity)
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            number
                            HStack {
                                Mono("Reps", size: 12, color: Theme.dim)
                                Spacer()
                                repsControl
                            }
                            HStack {
                                Mono(weightUnit, size: 12, color: Theme.dim)
                                Spacer()
                                weightControl
                            }
                        }.padding(.horizontal, 8)
                    }
                }
            } else {
                let set = row < sets.count ? sets[row] : nil
                HStack(spacing: 0) {
                    number
                    Text(set.map { String($0.reps) } ?? "—").frame(maxWidth: .infinity)
                    if !isBodyweight {
                        Text(set.map { weightLabel($0.weight) } ?? "—").frame(maxWidth: .infinity)
                    }
                }
                .font(Theme.display(28))
                .foregroundStyle(set == nil ? Theme.muted : Theme.paper)
            }
        }
        .frame(minHeight: 54)
        .background(RoundedRectangle(cornerRadius: Theme.cardRadius).fill(active ? Theme.tile : Color.clear))
        .overlay(alignment: .bottom) {
            if !active { Rectangle().fill(Theme.line).frame(height: 1) }
        }
        .accessibilityElement(children: active ? .contain : .combine)
    }

    private var repsControl: some View {
        ValueStepper(value: $reps, range: 1...200, label: String(localized: "reps"), compact: true)
    }
    private var weightControl: some View {
        ValueStepper(value: $weight, step: weightUnit == "kg" ? 2.5 : 5, range: 0...1000,
                     format: weightLabel, label: weightUnit, compact: true)
    }

    private var restLine: some View {
        HStack {
            if let lastSetAt {
                TimelineView(.animation(minimumInterval: 1, paused: showDone)) { context in
                    Mono("Rest · \(Int(context.date.timeIntervalSince(lastSetAt)).clockLabel) since set \(setsDone)", size: 12, bold: false, color: Theme.dim)
                }
            } else {
                Mono("Rest as long as you need", size: 12, bold: false, color: Theme.dim)
            }
            Spacer()
            if canLogSet {
                Button {
                    if isLast { showDone = true }
                    else {
                        let next = order.following
                        if targets != nil || order.partner != nil { skippedIndex = index }
                        index = next
                    }
                } label: {
                    Mono(isLast ? "Finish" : "Skip move", size: 12, color: Theme.paper).frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
                }.buttonStyle(.plain).accessibilityIdentifier("skipMove")
            }
        }
        .frame(minHeight: 44)
    }

    // MARK: Actions

    @ViewBuilder private func cta(inset: CGFloat) -> some View {
        if canLogSet {
            BottomCTA(title: "Log set \(setsDone + 1)", symbol: "checkmark", identifier: "logSet", horizontalPadding: inset) { logSet() }
        } else if !isLast {
            BottomCTA(title: "Next move", identifier: "nextMove", horizontalPadding: inset) { index = order.following }
        } else {
            BottomCTA(title: "Finish", symbol: "flag.checkered", identifier: "finishWorkout", horizontalPadding: inset) { showDone = true }
        }
    }

    private func logSet() {
        guard canLogSet else { return }
        logged[item.id, default: []].append(StrengthSet(reps: Int(reps), weight: isBodyweight ? 0 : weight))
        lastSetAt = .now
        extraSet = false
        if let partner = order.partner {
            index = partner
        } else if targets != nil {
            if !isLast { index += 1 }
            else if setsDone < prescribed { index -= 1 }
        }
    }

    /// Start from the last set logged for this move: this session first, then history.
    private func prefill() {
        if let targets, targets.indices.contains(setsDone) {
            reps = Double(targets[setsDone])
            weight = 0
            return
        }
        let id = item.id
        if let last = logged[id]?.last { reps = Double(last.reps); weight = last.weight; return }
        let exerciseID = item.exercise.id
        let previous = model.logs
            .lazy.compactMap { log -> StrengthSet? in
                guard let actual = log.actuals.last(where: { $0.exerciseID == exerciseID && !$0.sets.isEmpty }),
                      let position = log.session.items.firstIndex(where: { $0.id == actual.id }),
                      log.session.ladderReps(at: position) == nil else { return nil }
                return actual.sets.last
            }
            .first
        reps = Double(previous?.reps ?? 10)
        weight = previous?.weight ?? 0
    }
}
