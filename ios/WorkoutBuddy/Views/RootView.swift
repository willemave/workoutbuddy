import SwiftUI
import WorkoutCore

struct RootView: View {
    @State private var playback = DemoPlayback()
    @Environment(AppModel.self) private var model
    var body: some View {
        Group {
            if model.startupFailure != nil {
                RecoveryView()
            } else if model.historyLoaded && !model.preferences.setupComplete {
                OnboardingFlow()
            } else if !model.isReady {
                AssetSetupView()
            } else {
                NavigationStack { TodayView() }
            }
        }
        .environment(playback)
        .preferredColorScheme(.dark)
    }
}

struct TodayView: View {
    private enum ActiveCover: Identifiable {
        case session(WorkoutSession)
        case warmup(WarmupBlock)
        case timer
        var id: String {
            switch self {
            case .session(let session): session.id.uuidString
            case .warmup(let block): "standalone-warmup-\(block.style.rawValue)"
            case .timer: "standalone-timer"
            }
        }
    }

    @Environment(AppModel.self) private var model
    @Environment(\.isShortScreen) private var isShortScreen
    @Environment(\.isSplitLayout) private var isSplitLayout
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .largeTitle) private var shortTitleHeight: CGFloat = 58
    @ScaledMetric(relativeTo: .largeTitle) private var regularTitleHeight: CGFloat = 76
    @State private var expanded: PlanSelection?

    private var previewSelection: Binding<PlanSelection?> {
        Binding(get: { expanded }, set: { slot in
            withAnimation(reduceMotion ? nil : .easeOut(duration: 0.22)) {
                expanded = slot
            }
        })
    }
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var activeCover: ActiveCover?
    @State private var showRebuildWeek = false
    private var calendar: Calendar { WeeklyPlanner.calendar() }
    private var isToday: Bool { calendar.isDate(model.selectedDate, inSameDayAs: model.today) }

    var body: some View {
        Group {
            if isSplitLayout, let draft = railDraft {
                StageSplit {
                    plan(inset: 0)
                        .environment(\.selectsPlanRows, true)
                } trailing: {
                    TodayRail(session: draft, selection: railSelection, onWarmupOnly: launchStandaloneWarmup,
                              suspended: activeCover != nil || showRebuildWeek)
                        .padding(.top, 14)
                        .padding(.bottom, 10)
                }
            } else {
                plan(inset: 22)
            }
        }
        .nightBoardScreen()
        .toolbar(.hidden, for: .navigationBar)
        .fullScreenCover(item: $activeCover) { cover in
            Group {
                switch cover {
                case .session(let session): SessionCover(session: session)
                case .warmup(let block): StandaloneWarmupView(block: block)
                case .timer: StandaloneIntervalTimerView()
                }
            }
            .measureViewport()
        }
        .sheet(isPresented: $showRebuildWeek) { RebuildWeekSheet() }
        .navigationDestination(for: PlanExerciseContext.self) { ExerciseDetailView(exercise: $0.exercise, planContext: $0) }
        .onChange(of: model.selectedDraft?.id) { previewSelection.wrappedValue = nil }
        .onChange(of: selectedDayKey) { previewSelection.wrappedValue = nil }
        .onChange(of: model.selectedDraft?.warmup == nil) { _, removed in
            if removed, expanded?.isWarmup == true { previewSelection.wrappedValue = nil }
        }
        .onChange(of: restWarmupStyle == nil) { _, removed in
            if removed, isRestDay, expanded?.isWarmup == true { previewSelection.wrappedValue = nil }
        }
        .onChange(of: model.isRebuildingSelectedDay) { previewSelection.wrappedValue = nil }
        .onChange(of: model.selectedDate) { _, _ in model.ensureWeekWorkouts() }
        .task(id: restWarmupTaskKey) {
            if isRestDay, let style = restWarmupStyle {
                _ = await model.loadStandaloneWarmup(style: style)
            }
        }
    }

    private func plan(inset: CGFloat) -> some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    topBar.padding(.top, 8)
                    weekStrip.padding(.top, isShortScreen ? 10 : 12)
                    titleRow.padding(.top, isShortScreen ? 10 : 14)
                    VStack(alignment: .leading, spacing: 0) {
                        content
                    }
                    .padding(.bottom, 24)
                }
                .padding(.horizontal, inset)
                .readableWidth()
            }
            .clipped()
            cta(inset: inset)
        }
    }

    /// The workout whose moves the stage rail shows. Logged, rest and Zone 2 days keep one column.
    private var railDraft: WorkoutSession? {
        guard model.selectedLog == nil, let draft = model.selectedDraft, draft.kind != .zone2,
              !model.isRebuildingSelectedDay else { return nil }
        return draft
    }

    /// The rail always shows a move; the first one until a row is tapped.
    private var railSelection: Binding<PlanSelection> {
        Binding(get: { expanded ?? .exercise(0) }, set: { expanded = $0 })
    }

    private var selectedDayKey: String { WeeklyPlanner.dayKey(model.selectedDate) }
    private var isRestDay: Bool { model.selectedLog == nil && model.selectedDraft == nil && model.selectedKind == nil }
    private var restWarmupStyle: WarmupStyle? { model.dailyWarmupStyle(forDayKey: selectedDayKey) }
    private var restWarmupBlock: WarmupBlock? {
        guard isRestDay, let style = restWarmupStyle else { return nil }
        return model.cachedStandaloneWarmup(for: style)
    }
    private struct RestWarmupTaskKey: Equatable {
        let dayKey: String
        let isRestDay: Bool
        let style: WarmupStyle?
        let preferences: TrainingPreferences
    }
    private var restWarmupTaskKey: RestWarmupTaskKey {
        RestWarmupTaskKey(dayKey: selectedDayKey, isRestDay: isRestDay, style: restWarmupStyle, preferences: model.preferences)
    }

    private func canEdit(_ draft: WorkoutSession) -> Bool {
        !model.startedDraftIDs.contains(draft.id) && draft.preferences == model.preferences && model.canCustomizeDay
    }

    private func launchStandaloneWarmup(style: WarmupStyle?) {
        guard activeCover == nil, let style else { return }
        let day = selectedDayKey
        Task {
            guard selectedDayKey == day,
                  let block = await model.loadStandaloneWarmup(style: style),
                  activeCover == nil else { return }
            previewSelection.wrappedValue = nil
            activeCover = .warmup(block)
        }
    }

    private var topBar: some View {
        // Narrow screens in long languages drop the label before the bar wraps; the accessibility label stays.
        func newWeekButton(labeled: Bool) -> some View {
            Button { showRebuildWeek = true } label: {
                HStack(spacing: 5) {
                    if model.isBuildingWeek {
                        ProgressView().tint(Theme.paper).scaleEffect(0.75)
                        if labeled { Text("BUILDING…") }
                    } else {
                        Image(systemName: "arrow.clockwise").font(.system(size: 10, weight: .bold))
                        if labeled { Text("NEW WEEK") }
                    }
                }
                .font(Theme.mono(10, bold: true))
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .foregroundStyle(Theme.paper)
                .padding(.horizontal, 11)
                .frame(minHeight: 34)
                .overlay(Capsule().stroke(Theme.paper, lineWidth: 2))
                .frame(minWidth: 44, minHeight: 44)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(model.isBuildingWeek)
            .opacity(model.isBuildingWeek ? 0.55 : 1)
            .accessibilityLabel(model.isBuildingWeek ? "Building week" : "Rebuild week")
            .accessibilityIdentifier("rebuildWeek")
        }

        let journalButton = NavigationLink { JournalView() } label: {
            Text("JOURNAL").font(Theme.mono(10, bold: true)).lineLimit(1).fixedSize(horizontal: true, vertical: false).foregroundStyle(Theme.paper)
                .padding(.horizontal, 11).frame(minHeight: 34).overlay(Capsule().stroke(Theme.paper, lineWidth: 2))
                .frame(minHeight: 44).contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityIdentifier("openJournal")

        let iconCluster = HStack(spacing: 0) {
            Button {
                previewSelection.wrappedValue = nil
                activeCover = .timer
            } label: { RingIcon(systemName: "timer", color: Theme.orange) }
                .buttonStyle(.plain).accessibilityLabel("Interval timer").accessibilityIdentifier("openTimer")
            NavigationLink { LibraryView() } label: { RingIcon(systemName: "magnifyingglass", color: Theme.searchRing) }
                .buttonStyle(.plain).accessibilityLabel("Library search").accessibilityIdentifier("openLibrary")
            NavigationLink { SettingsView() } label: { RingIcon(systemName: "gearshape.fill", color: Theme.paper) }
                .buttonStyle(.plain).accessibilityLabel("Settings").accessibilityIdentifier("openSettings")
        }

        return VStack(spacing: 10) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    newWeekButton(labeled: true)
                    Spacer(minLength: 4)
                    journalButton
                    iconCluster
                }
                // Large text keeps the label and wraps instead.
                if !typeSize.isAccessibilitySize {
                    HStack(spacing: 6) {
                        newWeekButton(labeled: false)
                        Spacer(minLength: 4)
                        journalButton
                        iconCluster
                    }
                }
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        newWeekButton(labeled: true)
                        Spacer(minLength: 4)
                        journalButton
                    }
                    iconCluster
                }
                VStack(alignment: .leading, spacing: 6) {
                    newWeekButton(labeled: true)
                    journalButton
                    iconCluster
                }
            }
            Rectangle().fill(Theme.rule).frame(height: 3)
        }
    }

    private var weekStrip: some View {
        HStack(spacing: 5) {
            ForEach(WeeklyPlanner.days(containing: model.today), id: \.self) { date in
                let kind = model.preferences.weekdays[calendar.component(.weekday, from: date)]
                let selected = calendar.isDate(date, inSameDayAs: model.selectedDate)
                let dayIsToday = calendar.isDate(date, inSameDayAs: model.today)
                let logged = model.logsByDay[WeeklyPlanner.dayKey(date)] != nil
                Button { model.selectedDate = date } label: {
                    WeekDayTile(date: date, kind: kind, highlighted: selected, logged: logged, isToday: dayIsToday)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(weekDayAccessibilityLabel(date: date, isToday: dayIsToday, kind: kind, done: logged))
                .accessibilityAddTraits(selected ? .isSelected : [])
                .accessibilityIdentifier("weekDay-\(calendar.component(.weekday, from: date))")
            }
        }
    }

    private var displayedKind: WorkoutKind? { model.selectedLog?.session.kind ?? model.selectedDraft?.kind ?? model.selectedKind }

    private var titleRow: some View {
        let dayTitle = Text(isToday ? String(localized: "Today") : model.selectedDate.formatted(.dateTime.weekday(.wide)))
            .font(Theme.display(isShortScreen ? 48 : 64))
            .foregroundStyle(Theme.paper)
            .tracking(-1)
            .lineLimit(1)
            .minimumScaleFactor(typeSize.isAccessibilitySize ? 0.5 : 0.6)
            .textCase(.uppercase)
        let kindTitle = Text(displayedKind?.localizedTitle ?? String(localized: "restDay", defaultValue: "Rest", comment: "Day with no workout"))
            .font(Theme.display(isShortScreen ? 24 : 28))
            .foregroundStyle(Theme.color(for: displayedKind))
            .lineLimit(1)
            .minimumScaleFactor(0.8)
            .textCase(.uppercase)

        return VStack(alignment: .leading, spacing: 6) {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 2) {
                    dayTitle
                    kindTitle
                }
            } else {
                HStack(alignment: .lastTextBaseline, spacing: 8) {
                    dayTitle
                    Spacer(minLength: 4)
                    kindTitle
                }
                .frame(height: isShortScreen ? shortTitleHeight : regularTitleHeight, alignment: .bottomLeading)
            }
            summaryRow
        }
    }

    private var activeUndo: AppModel.RebuildUndo? {
        guard model.selectedLog == nil,
              let draft = model.selectedDraft,
              let undo = model.rebuildUndo,
              undo.dayKey == draft.dayKey,
              undo.replacementID == draft.id else { return nil }
        return undo
    }

    private var showOptionsMenu: Bool {
        model.selectedLog != nil || model.selectedDraft != nil || model.selectedKind == nil
    }

    private var summaryRow: some View {
        let summary = Mono(metaLine, size: 11, bold: false, color: Theme.muted)
            .accessibilityIdentifier("daySummary")
        return Group {
            if showOptionsMenu {
                let draft = model.selectedLog == nil ? model.selectedDraft : nil
                let editableDraft = draft.map(canEdit) ?? false
                let menu = DayOptionsMenu(
                    dayKey: selectedDayKey,
                    draft: draft,
                    editable: editableDraft,
                    canRebuild: draft != nil && model.selectedKind != nil,
                    onStartWarmupOnly: launchStandaloneWarmup
                )
                if let undo = activeUndo {
                    let undoButton = Button { Task { await model.undoRebuild() } } label: {
                        Mono("Undo", size: 11, color: Theme.paper)
                            .underline()
                            .fixedSize(horizontal: true, vertical: false)
                            .frame(minWidth: 44, minHeight: 44, alignment: .leading)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .disabled(!model.canCustomizeDay)
                    .accessibilityIdentifier("undoWorkoutRebuild")

                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .center, spacing: 6) {
                            Mono("New \(undo.dayName) workout", size: 11, bold: false, color: Theme.dim)
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                            Mono("·", size: 11, bold: false, color: Theme.muted).accessibilityHidden(true)
                            undoButton
                                .padding(.vertical, typeSize.isAccessibilitySize ? 0 : -13)
                            Spacer(minLength: 6)
                            menu
                                .padding(.vertical, typeSize.isAccessibilitySize ? 0 : -13)
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Mono("New \(undo.dayName) workout", size: 11, bold: false, color: Theme.dim)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                                Mono("·", size: 11, bold: false, color: Theme.muted).accessibilityHidden(true)
                                undoButton
                            }
                            menu
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            Mono("New \(undo.dayName) workout", size: 11, bold: false, color: Theme.dim)
                                .fixedSize(horizontal: false, vertical: true)
                            undoButton
                            menu
                        }
                    }
                    .frame(minHeight: 18, alignment: .leading)
                } else {
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .center, spacing: 8) {
                            summary
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                            Spacer(minLength: 8)
                            menu
                                .padding(.vertical, typeSize.isAccessibilitySize ? 0 : -13)
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            summary
                                .fixedSize(horizontal: false, vertical: true)
                            menu
                        }
                    }
                    .frame(minHeight: 18, alignment: .leading)
                }
            } else {
                summary
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, minHeight: 18, alignment: .leading)
            }
        }
    }

    private var metaLine: String {
        if let log = model.selectedLog { return String(localized: "Logged · \(log.actualMinutes) min") }
        if let draft = model.selectedDraft {
            switch draft.kind {
            case .strength:
                let sets = draft.items.reduce(0) { $0 + ($1.prescribedSets ?? 0) }
                return String(localized: "\(draft.totalMinutes) min · \(draft.items.count) moves · \(sets) sets")
            case .hiit:
                return String(localized: "\(draft.totalMinutes) min · \(draft.items.count) moves")
            case .zone2:
                return String(localized: "\(draft.totalMinutes) min · Steady pace")
            }
        }
        if model.selectedKind != nil { return String(localized: "\(model.selectedMinutes) min planned") }
        return String(localized: "Recover. A walk is fine.")
    }

    @ViewBuilder private var content: some View {
        if let log = model.selectedLog {
            DoneSummaryCard(log: log, next: nextWorkout)
                .padding(.top, 12)
        } else if let draft = model.selectedDraft {
            if model.isRebuildingSelectedDay {
                HStack(spacing: 10) {
                    ProgressView().tint(Theme.paper)
                    Mono(model.activeDayKeys.count > 1 ? "Rebuilding your week on this device" : "Rebuilding this workout on this device",
                         size: 11, color: Theme.paper)
                }
                .padding(.top, 8)
                .padding(.bottom, 8)
            }
            Group {
                switch draft.kind {
                case .strength: StrengthPlanList(session: draft, expanded: previewSelection).id(draft.id)
                case .hiit: HIITPlanSection(session: draft, expanded: previewSelection).id(draft.id)
                case .zone2: Zone2PlanSection(session: draft, expanded: previewSelection).id(draft.id)
                }
            }
            .padding(.top, model.isRebuildingSelectedDay ? 0 : 12)
            if let failure = model.selectedFailure {
                Text(failure).font(Theme.mono(12)).foregroundStyle(Theme.paper).padding(.top, 10)
                Button { model.retryGeneration() } label: { Mono("Retry generation →", color: Theme.paper) }
                    .buttonStyle(.plain).padding(.top, 6).accessibilityIdentifier("retryGeneration")
            }
        } else if model.selectedKind != nil {
            VStack(alignment: .leading, spacing: 12) {
                Rectangle().fill(Theme.rule).frame(height: 3)
                if let failure = model.selectedFailure {
                    Text(failure).font(Theme.mono(13)).foregroundStyle(Theme.paper)
                    Button { model.retryGeneration() } label: { Mono("Try again →", color: Theme.paper) }
                        .buttonStyle(.plain).accessibilityIdentifier("retryGeneration")
                } else {
                    HStack(spacing: 10) {
                        ProgressView().tint(Theme.paper)
                        Mono("Building your week on this device", size: 11)
                    }
                    Text("Workouts for the week are built automatically from your gear, your schedule and your recent sessions.")
                        .font(Theme.mono(12)).foregroundStyle(Theme.dim)
                }
            }
            .padding(.top, 12)
        } else {
            VStack(spacing: 0) {
                Rectangle().fill(Theme.rule).frame(height: 3)
                if let warmup = restWarmupBlock {
                    WarmupPlanRow(block: warmup, expanded: previewSelection)
                }
            }
            .padding(.top, 12)
        }
    }

    private var nextWorkout: (day: String, kind: WorkoutKind, duration: String)? {
        for offset in 0...7 {
            guard let date = calendar.date(byAdding: .day, value: offset, to: model.today) else { continue }
            let key = WeeklyPlanner.dayKey(date, calendar: calendar)
            guard model.logsByDay[key] == nil else { continue }
            let weekday = calendar.component(.weekday, from: date)
            guard let kind = model.preferences.weekdays[weekday],
                  let planned = model.preferences.plannedMinutes(weekday: weekday) else { continue }
            let duration = model.draft(forDayKey: key).map { String(localized: "\($0.totalMinutes) min") } ?? String(localized: "\(planned) min")
            let day = offset == 0 ? String(localized: "Today") : date.formatted(.dateTime.weekday(.abbreviated))
            return (day, kind, duration)
        }
        return nil
    }

    @ViewBuilder private func cta(inset: CGFloat) -> some View {
        if model.selectedLog != nil {
            EmptyView()
        } else if let draft = model.selectedDraft {
            if model.isRebuildingSelectedDay {
                BottomCTA(title: "Rebuilding…", symbol: "hourglass", enabled: false, identifier: "buildingWorkout", horizontalPadding: inset) {}
            } else {
                BottomCTA(title: model.selectedKind == nil ? "Resume" : "Start", symbol: "play.fill",
                          enabled: !model.isSwappingExercise, identifier: "startWorkout", horizontalPadding: inset) {
                    Task {
                        do {
                            guard !model.isSwappingExercise else { return }
                            previewSelection.wrappedValue = nil
                            try await model.openDraft(draft.id)
                            activeCover = .session(draft)
                        } catch { model.error = error.userMessage }
                    }
                }
            }
        } else if model.selectedKind != nil && model.selectedFailure == nil {
            BottomCTA(title: "Building…", symbol: "hourglass", enabled: false, identifier: "buildingWorkout", horizontalPadding: inset) {}
        } else if let warmup = restWarmupBlock {
            BottomCTA(title: "Start warm-up", symbol: "play.fill", identifier: "startWarmupOnly", horizontalPadding: inset) {
                launchStandaloneWarmup(style: warmup.style)
            }
        }
    }
}

/// VoiceOver label for a week strip day, shared by Today and the journal.
func weekDayAccessibilityLabel(date: Date, isToday: Bool, kind: WorkoutKind?, done: Bool) -> String {
    let weekday = date.formatted(.dateTime.weekday(.wide))
    let day = isToday ? String(localized: "\(weekday), today", comment: "VoiceOver: weekday name, then today") : weekday
    let kindName = kind?.localizedTitle ?? String(localized: "restDay", defaultValue: "Rest", comment: "Day with no workout")
    return done
        ? String(localized: "\(day), \(kindName), done", comment: "VoiceOver: day, workout kind, logged")
        : String(localized: "\(day), \(kindName)", comment: "VoiceOver: day, workout kind")
}

extension PlanExerciseContext {
    init(sessionID: UUID, kind: WorkoutKind, item: WorkoutItem) {
        self.init(sessionID: sessionID, itemID: item.id, kind: kind, exercise: item.exercise,
                  prescribedSets: item.prescribedSets, workSeconds: item.workSeconds, seconds: item.seconds)
    }
}

struct PlanExerciseContext: Hashable {
    let sessionID: UUID
    let itemID: String
    let kind: WorkoutKind
    let exercise: Exercise
    let prescribedSets: Int?
    let workSeconds: Int?
    let seconds: Int

    var prescriptionLabel: String {
        switch kind {
        case .strength:
            let sets = prescribedSets ?? 3
            return String(localized: "\(sets) sets")
        case .hiit:
            return String(localized: "\(workSeconds ?? TrainingPreferences.defaultHIITWorkSeconds) s on")
        case .zone2:
            return String(localized: "\(seconds.roundedMinutes) min steady")
        }
    }
}

enum PlanSelection: Hashable {
    case warmup
    case warmupStep(Int)
    case exercise(Int)

    var isWarmup: Bool {
        switch self {
        case .warmup, .warmupStep: true
        case .exercise: false
        }
    }
}

struct PlanExerciseRow<Content: View>: View {
    let sessionID: UUID
    let kind: WorkoutKind
    let item: WorkoutItem
    let slot: Int
    @Binding var expanded: PlanSelection?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.selectsPlanRows) private var selectsPlanRows
    @State private var swaps = InlineSwaps()
    var verticalPadding: CGFloat = 11
    @ViewBuilder let content: () -> Content

    var body: some View {
        let selection = PlanSelection.exercise(slot)
        let open = expanded == selection || (selectsPlanRows && expanded == nil && slot == 0)
        let header = Button {
            expanded = selectsPlanRows || !open ? selection : nil
        } label: {
            HStack(alignment: .center, spacing: 10) {
                content()
                if !selectsPlanRows {
                    Image(systemName: "chevron.down")
                        .rotationEffect(.degrees(open ? 180 : 0))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Theme.dim)
                        .frame(width: Theme.chevronColumnWidth, alignment: .trailing)
                        .accessibilityHidden(true)
                }
            }
            .multilineTextAlignment(.leading)
            .frame(minHeight: 44)
            .padding(.vertical, verticalPadding)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .modifier(PlanRowState(open: open, selects: selectsPlanRows,
                               hint: open ? "Collapse exercise" : "Preview exercise and show details"))
        .accessibilityIdentifier(slot == 0 ? "weeklyRoutineTitle" : "planRow-\(slot)")

        VStack(spacing: 0) {
            header
            if open && !selectsPlanRows {
                InlineExercise(context: PlanExerciseContext(sessionID: sessionID, kind: kind, item: item), swaps: $swaps)
                    .transition(reduceMotion ? .identity : .opacity.animation(.easeOut(duration: 0.12).delay(0.1)))
            }
            Rectangle().fill(Theme.line).frame(height: 1)
        }
    }
}

/// Expanded/collapsed rows on one column; selected rows, with a tile and a bar at the left, beside the stage rail.
private struct PlanRowState: ViewModifier {
    let open: Bool
    let selects: Bool
    let hint: LocalizedStringKey

    func body(content: Content) -> some View {
        if selects {
            content.modifier(RailSelection(selected: open))
        } else {
            content
                .accessibilityValue(open ? "Expanded" : "Collapsed")
                .accessibilityHint(hint)
        }
    }
}

private extension WorkoutSession {
    var warmupMinutes: Int {
        guard let warmup else { return 0 }
        return warmup.totalSeconds.roundedMinutes
    }
    var workoutMinutes: Int {
        if let targetMinutes, targetMinutes > 0 { return targetMinutes }
        let sessionCalendar = WeeklyPlanner.calendar(timeZone: TimeZone(identifier: timeZoneID) ?? .current)
        if let planned = try? WeeklyPlanner.minutes(for: scheduledAt, preferences: preferences, calendar: sessionCalendar),
           planned > 0 {
            return planned
        }
        return max(1, (totalSeconds - (warmup?.totalSeconds ?? 0)).roundedMinutes)
    }
    var totalMinutes: Int { workoutMinutes + warmupMinutes }
}

private struct DayOptionsMenu: View {
    @Environment(AppModel.self) private var model
    let dayKey: String
    let draft: WorkoutSession?
    let editable: Bool
    let canRebuild: Bool
    let onStartWarmupOnly: (WarmupStyle?) -> Void

    private var isZone2: Bool { draft?.kind == .zone2 }
    private var isStartedDraft: Bool { draft.map { model.startedDraftIDs.contains($0.id) } ?? false }
    private var isUnstartedWorkoutDraft: Bool { draft != nil && !isStartedDraft && !isZone2 }
    private var showsWarmupPicker: Bool { !isZone2 }

    private var activeWarmupStyle: WarmupStyle? {
        if isUnstartedWorkoutDraft { return draft?.warmup?.style }
        if let draft, isStartedDraft, !isZone2 {
            return model.dailyWarmupStyle(forDayKey: dayKey, fallback: draft.warmup?.style)
        }
        return model.dailyWarmupStyle(forDayKey: dayKey)
    }

    private var runnableWarmupStyle: WarmupStyle? {
        if isZone2 { return model.dailyWarmupStyle(forDayKey: dayKey) ?? model.preferences.warmupStyle }
        return activeWarmupStyle
    }

    private func workoutOptions(for draft: WorkoutSession) -> [Int] {
        let base = draft.kind == .hiit ? [10, 15, 20, 30, 40] : [15, 20, 30, 45, 60]
        let workoutMinutes = draft.workoutMinutes
        guard workoutMinutes > 0, !base.contains(workoutMinutes) else { return base }
        return (base + [workoutMinutes]).sorted()
    }

    private var warmupStyleName: String {
        activeWarmupStyle?.localizedTitle ?? String(localized: "Off", comment: "Warm-up turned off")
    }

    private var accessibilitySummary: String {
        if let draft {
            if draft.kind == .zone2 { return String(localized: "\(draft.totalMinutes) minutes") }
            return String(localized: "\(draft.totalMinutes) minutes, warm-up \(warmupStyleName)")
        }
        return String(localized: "Warm-up \(warmupStyleName)")
    }

    var body: some View {
        Menu {
            if let draft {
                let warmupMinutes = draft.warmupMinutes
                let workoutMinutes = draft.workoutMinutes
                Section("Length") {
                    ForEach(workoutOptions(for: draft), id: \.self) { workout in
                        let display = workout + warmupMinutes
                        Button {
                            guard workout != workoutMinutes else { return }
                            Task { await model.customize(draft, minutes: workout) }
                        } label: {
                            if workout == workoutMinutes {
                                Label("\(display) min", systemImage: "checkmark")
                            } else {
                                Text("\(display) min")
                            }
                        }
                        .disabled(!editable)
                    }
                }
            }
            if showsWarmupPicker {
                Section {
                    Menu {
                        ForEach(WarmupStyle.allCases) { style in
                            Button {
                                selectWarmup(style)
                            } label: {
                                Text(style.localizedTitle)
                                Text("\(style.targetMinutes) min")
                                if activeWarmupStyle == style {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                        Button {
                            selectWarmup(nil)
                        } label: {
                            if activeWarmupStyle == nil {
                                Label("Off", systemImage: "checkmark")
                            } else {
                                Text("Off")
                            }
                        }
                    } label: {
                        Text("Warm-up")
                        Text(warmupStyleName)
                    }
                    .disabled(isUnstartedWorkoutDraft && !editable)
                }
            }
            if let draft, canRebuild {
                Section {
                    Button {
                        Task { await model.rebuild(draft) }
                    } label: {
                        Label("New workout", systemImage: "arrow.clockwise")
                    }
                    .disabled(!editable)
                }
            }
            Section {
                Button {
                    onStartWarmupOnly(runnableWarmupStyle)
                } label: {
                    Label("Warm-up only", systemImage: "play.fill")
                }
                .disabled(runnableWarmupStyle == nil)
            }
        } label: {
            HStack(spacing: 4) {
                Mono("Options", size: 11, bold: true, color: Theme.paper)
                Image(systemName: "chevron.down")
                    .font(Theme.mono(9, bold: true))
                    .foregroundStyle(Theme.paper)
            }
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .tint(Theme.paper)
        .accessibilityLabel("Workout options")
        .accessibilityValue(accessibilitySummary)
        .accessibilityIdentifier("dayOptions")
    }

    private func selectWarmup(_ style: WarmupStyle?) {
        if let draft, isUnstartedWorkoutDraft {
            guard editable else { return }
            if let style {
                guard draft.warmup?.style != style else { return }
                Task { await model.customize(draft, includeWarmup: true, warmupStyle: style) }
            } else {
                guard draft.warmup != nil else { return }
                Task { await model.customize(draft, includeWarmup: false) }
            }
        } else {
            model.setDailyWarmupStyle(style, forDayKey: dayKey)
        }
    }
}

struct WarmupPlanRow: View {
    @Environment(AppModel.self) private var model
    @Environment(\.isShortScreen) private var isShortScreen
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .caption) private var phaseWidth: CGFloat = 62
    let block: WarmupBlock
    @Binding var expanded: PlanSelection?
    @Environment(\.selectsPlanRows) private var selectsPlanRows
    var numberSize: CGFloat = 28
    var numberWidth: CGFloat = 42
    var titleSize: CGFloat = 26
    var verticalPadding: CGFloat = 11
    @State private var narrow = false

    private var isOpen: Bool { expanded?.isWarmup == true }
    private var stageHeight: CGFloat { isShortScreen ? 190 : (narrow ? 220 : 240) }

    var body: some View {
        VStack(spacing: 0) {
            Button {
                expanded = selectsPlanRows ? .warmup : (isOpen ? nil : .warmup)
            } label: {
                HStack(alignment: .center, spacing: 10) {
                    Text("00")
                        .font(Theme.rowNumber(numberSize))
                        .foregroundStyle(Theme.muted)
                        .frame(width: numberWidth, alignment: .leading)
                    VStack(alignment: .leading, spacing: 5) {
                        Text("WARM-UP · \(block.totalSeconds.roundedMinutes) MIN")
                            .font(Theme.display(titleSize))
                            .foregroundStyle(Theme.paper)
                            .multilineTextAlignment(.leading)
                            .lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
                            .minimumScaleFactor(0.8)
                        Mono("\(block.style.localizedTitle) · \(block.steps.count) moves", size: 11, bold: false, color: Theme.muted)
                            .lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
                    }
                    Spacer(minLength: 4)
                    if !selectsPlanRows {
                        Image(systemName: "chevron.down")
                            .rotationEffect(.degrees(isOpen ? 180 : 0))
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(Theme.dim)
                            .frame(width: Theme.chevronColumnWidth, alignment: .trailing)
                            .accessibilityHidden(true)
                    }
                }
                .frame(minHeight: 44)
                .padding(.vertical, verticalPadding)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Warm-up, \(block.style.localizedTitle), \(block.totalSeconds.roundedMinutes) minutes, \(block.steps.count) moves")
            .modifier(PlanRowState(open: isOpen, selects: selectsPlanRows,
                                   hint: isOpen ? "Collapse warm-up moves" : "Show warm-up moves"))
            .accessibilityIdentifier("warmupSteps")

            if isOpen && !selectsPlanRows {
                ForEach(block.steps) { step in
                    stepRow(step)
                }
            }
            Rectangle().fill(Theme.line).frame(height: 1)
        }
        .onGeometryChange(for: Bool.self) { $0.size.width < 345 } action: { narrow = $0 }
    }

    @ViewBuilder private func stepRow(_ step: WarmupStep) -> some View {
        let selection = PlanSelection.warmupStep(step.id)
        let motion = model.warmupMotion(for: step.exercise.id)
        let hasDetails = motion != nil || !step.cue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        VStack(spacing: 0) {
            Rectangle().fill(Theme.line).frame(height: 1)
            Button { expanded = expanded == selection ? .warmup : selection } label: {
                if typeSize.isAccessibilitySize {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Mono(step.phase.localizedTitle, size: 10, color: Theme.amber)
                            Spacer()
                            Mono(step.seconds.clockLabel, size: 11, color: Theme.dim)
                            if hasDetails {
                                Image(systemName: expanded == selection ? "chevron.up" : "chevron.down")
                                    .font(.system(size: 10)).foregroundStyle(Theme.dim)
                                    .accessibilityHidden(true)
                            }
                        }
                        Text(step.exercise.displayName)
                            .font(Theme.display(21))
                            .foregroundStyle(Theme.paper)
                            .multilineTextAlignment(.leading)
                            .textCase(.uppercase)
                    }
                    .padding(.vertical, 6)
                    .frame(minHeight: 46)
                    .contentShape(Rectangle())
                } else {
                    HStack {
                        Mono(step.phase.localizedTitle, size: 10, color: Theme.amber).frame(width: phaseWidth, alignment: .leading)
                        Text(step.exercise.displayName)
                            .font(Theme.display(21))
                            .foregroundStyle(Theme.paper)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)
                            .textCase(.uppercase)
                        Spacer()
                        Mono(step.seconds.clockLabel, size: 11, color: Theme.dim)
                        if hasDetails {
                            Image(systemName: expanded == selection ? "chevron.up" : "chevron.down")
                                .font(.system(size: 10)).foregroundStyle(Theme.dim)
                                .accessibilityHidden(true)
                        }
                    }
                    .padding(.vertical, 4)
                    .frame(minHeight: 46)
                    .contentShape(Rectangle())
                }
            }
            .buttonStyle(.plain)
            .disabled(!hasDetails)
            .accessibilityValue(hasDetails ? (expanded == selection ? "Expanded" : "Collapsed") : "")
            .accessibilityHint(hasDetails ? (expanded == selection ? "Collapse warm-up move" : "Show warm-up cue and demo") : "")
            .accessibilityIdentifier("warmupStep-\(step.id)")
            if expanded == selection {
                VStack(alignment: .leading, spacing: 6) {
                    if !step.cue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        Text(CatalogLocalization.shared.cue(step.cue))
                            .font(Theme.mono(11))
                            .foregroundStyle(Theme.dim)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if let motion {
                        MotionStage(motion: motion, exercise: step.exercise, chrome: .scrubber, height: stageHeight)
                            .id(step.exercise.id)
                    }
                }
                .padding(.bottom, 10)
            }
        }
    }
}

private struct InlineSwaps {
    struct Entry {
        let exercise: Exercise
        let occurrences: Int
    }
    var history: [Entry] = []
    var replacement: String?
}

private struct InlineExercise: View {
    @Environment(AppModel.self) private var model
    @Environment(\.isShortScreen) private var isShortScreen
    let context: PlanExerciseContext
    /// In the stage rail the demo takes the column's height and names the move.
    var fills = false
    /// Stops the demo while a cover or sheet hides the rail.
    var suspended = false
    @State private var canSwap = false
    @State private var compact = false
    @Binding var swaps: InlineSwaps
    @State private var busy = false
    @State private var note: String?

    private var stageHeight: CGFloat {
        isShortScreen ? 200 : (compact ? 240 : 280)
    }

    private func count(_ exercise: Exercise) -> Int {
        let session = model.drafts.first { $0.id == context.sessionID }
        return session?.items.filter { $0.exercise.id == exercise.id }.count ?? 0
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let motion = model.workoutMotion(for: context.exercise.id) {
                MotionStage(motion: motion, exercise: context.exercise, chrome: .scrubber, height: stageHeight,
                            fills: fills, title: fills ? context.exercise.displayName : nil, suspended: suspended)
                    .id(context.exercise.id)
            } else if fills {
                Display(context.exercise.displayName, size: 32)
                Spacer(minLength: 0)
            }
            if let note {
                Mono(note, size: 11, color: Theme.dim)
            }
            if canSwap, let previous = swaps.history.last, swaps.replacement == context.itemID,
               count(previous.exercise) < previous.occurrences {
                HStack {
                    Mono("Swapped from \(previous.exercise.displayName)", size: 11, color: Theme.dim)
                    Button { Task { await swap(restore: previous.exercise) } } label: {
                        Mono("Undo", size: 11, color: Theme.paper).underline().frame(minWidth: 44, minHeight: 44)
                    }
                    .accessibilityIdentifier("inlineUndo")
                }
            }
            HStack {
                if canSwap && model.canSwapExercise(sessionID: context.sessionID) {
                    Button { Task { await swap() } } label: {
                        Mono(busy ? "Swapping…" : "Swap exercise", size: 11, color: Theme.paper).frame(minHeight: 44).contentShape(Rectangle())
                    }
                    .accessibilityIdentifier("inlineSwap")
                }
                Spacer()
                NavigationLink(value: context) {
                    Mono("Details ›", size: 11, color: Theme.paper).frame(minHeight: 44).contentShape(Rectangle())
                }
                .accessibilityIdentifier("inlineDetails")
            }
        }
        .buttonStyle(.plain)
        .disabled(model.isSwappingExercise)
        .onGeometryChange(for: Bool.self) { $0.size.width < 345 } action: { compact = $0 }
        .task(id: context.sessionID) { canSwap = await model.isUnstartedDraft(sessionID: context.sessionID) }
        // The rail reuses this view across rows, so a note about one move must not follow the next.
        .onChange(of: context.itemID) { note = nil }
    }

    private func swap(restore: Exercise? = nil) async {
        note = nil
        busy = true
        defer { busy = false }
        if swaps.replacement != context.itemID { swaps = InlineSwaps() }
        let original = InlineSwaps.Entry(exercise: context.exercise, occurrences: count(context.exercise))
        let result: AppModel.ExerciseSwapResult
        if let restore {
            result = await model.restoreExercise(sessionID: context.sessionID, itemID: context.itemID, to: restore)
        } else {
            result = await model.swapExercise(sessionID: context.sessionID, itemID: context.itemID,
                anchorExerciseID: context.exercise.id, avoiding: Set(swaps.history.map { $0.exercise.id }))
        }
        switch result {
        case .swapped(let exercise, let updatedID):
            if let index = swaps.history.lastIndex(where: { $0.exercise.id == exercise.id }) {
                swaps.history.removeSubrange(index...)
            } else {
                swaps.history.append(original)
            }
            swaps.replacement = updatedID
        case .noAlternative: note = String(localized: "No other matching exercise for your gear.")
        case .unavailable: canSwap = false
        case .failed: note = String(localized: "Could not swap. Check the workout and try again.")
        }
    }
}

/// The right column of Today on a wide landscape window: the selected move, or the warm-up.
private struct TodayRail: View {
    let session: WorkoutSession
    @Binding var selection: PlanSelection
    let onWarmupOnly: (WarmupStyle?) -> Void
    let suspended: Bool
    @State private var swaps = InlineSwaps()

    var body: some View {
        switch selection {
        case .exercise(let slot):
            if session.items.indices.contains(slot) {
                let item = session.items[slot]
                InlineExercise(context: PlanExerciseContext(sessionID: session.id, kind: session.kind, item: item),
                               fills: true, suspended: suspended, swaps: $swaps)
            }
        case .warmup, .warmupStep:
            if let block = session.warmup, !block.steps.isEmpty {
                WarmupRail(block: block, selection: $selection, onWarmupOnly: onWarmupOnly, suspended: suspended)
            }
        }
    }
}

/// Warm-up in the stage rail: one step at a time, with arrows to step through and the warm-up-only action.
private struct WarmupRail: View {
    @Environment(AppModel.self) private var model
    let block: WarmupBlock
    @Binding var selection: PlanSelection
    let onWarmupOnly: (WarmupStyle?) -> Void
    let suspended: Bool

    private var index: Int {
        if case .warmupStep(let id) = selection, let i = block.steps.firstIndex(where: { $0.id == id }) { return i }
        return 0
    }

    var body: some View {
        let step = block.steps[index]
        VStack(alignment: .leading, spacing: 0) {
            if let motion = model.warmupMotion(for: step.exercise.id) {
                MotionStage(motion: motion, exercise: step.exercise, chrome: .scrubber, fills: true, title: step.exercise.displayName,
                            suspended: suspended)
                    .id(step.id)
            } else {
                Display(step.exercise.displayName, size: 32)
                if !step.cue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Text(CatalogLocalization.shared.cue(step.cue)).font(Theme.mono(12)).foregroundStyle(Theme.dim)
                }
                Spacer(minLength: 0)
            }
            HStack(spacing: 4) {
                Button { onWarmupOnly(block.style) } label: {
                    Mono("Warm-up only", size: 11, color: Theme.paper).frame(minHeight: 44).contentShape(Rectangle())
                }
                .accessibilityIdentifier("railWarmupOnly")
                Spacer()
                stepButton("chevron.left", label: "Previous warm-up move", to: index - 1)
                Mono("Step \(index + 1)/\(block.steps.count)", size: 11, color: Theme.dim)
                stepButton("chevron.right", label: "Next warm-up move", to: index + 1)
            }
            .buttonStyle(.plain)
        }
    }

    private func stepButton(_ symbol: String, label: LocalizedStringKey, to target: Int) -> some View {
        Button { selection = .warmupStep(block.steps[target].id) } label: {
            Image(systemName: symbol).font(.system(size: 13, weight: .bold)).foregroundStyle(Theme.paper)
                .frame(width: 44, height: 44).contentShape(Rectangle())
        }
        .disabled(!block.steps.indices.contains(target))
        .opacity(block.steps.indices.contains(target) ? 1 : 0.3)
        .accessibilityLabel(label)
    }
}

private struct StrengthPlanList: View {
    let session: WorkoutSession
    @Binding var expanded: PlanSelection?
    var body: some View {
        VStack(spacing: 0) {
            Rectangle().fill(Theme.rule).frame(height: 3)
            if let warmup = session.warmup {
                WarmupPlanRow(block: warmup, expanded: $expanded)
            }
            ForEach(session.items.indices, id: \.self) { index in
                let item = session.items[index]
                PlanExerciseRow(sessionID: session.id, kind: session.kind, item: item, slot: index, expanded: $expanded) {
                    Text(String(format: "%02d", index + 1))
                        .font(Theme.rowNumber(28))
                        .foregroundStyle(Theme.muted)
                        .frame(width: 42, alignment: .leading)
                    VStack(alignment: .leading, spacing: 5) {
                        Text(item.exercise.displayName)
                            .font(Theme.display(26))
                            .foregroundStyle(Theme.paper)
                            .textCase(.uppercase)
                        if let targets = session.ladderReps(at: index) {
                            Mono("Alternate · \(targets.map(String.init).joined(separator: " / ")) reps", size: 11, color: Theme.amber)
                        } else {
                            Mono("\(item.prescribedSets ?? 3) sets · \(item.exercise.displayEquipment.first ?? String(localized: "Bodyweight"))", size: 11, bold: false, color: Theme.muted)
                        }
                    }
                    Spacer(minLength: 0)
                }
            }
        }
    }
}

private struct DoneSummaryCard: View {
    let log: WorkoutLog
    let next: (day: String, kind: WorkoutKind, duration: String)?
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Rectangle().fill(Theme.rule).frame(height: 3)
            Display("Done", size: 64, color: Theme.green).accessibilityIdentifier("sessionLogged")
            HStack(spacing: 0) {
                stat("\(log.actualMinutes)", "Minutes")
                stat("\(log.effort)/10", "Effort")
                stat("\(log.actuals.filter(\.completed).count)/\(log.actuals.count)", "Moves")
            }
            .overlay(alignment: .top) { Rectangle().fill(Theme.rule).frame(height: 2) }
            .overlay(alignment: .bottom) { Rectangle().fill(Theme.rule).frame(height: 2) }
            if !log.summary.isEmpty { Text(log.summary).font(Theme.mono(12)).foregroundStyle(Theme.paper) }
            if let next {
                (Text("NEXT · \(next.day) · ").foregroundColor(Theme.paper)
                    + Text(next.kind.localizedTitle).foregroundColor(Theme.color(for: next.kind))
                    + Text(verbatim: " · \(next.duration)").foregroundColor(Theme.paper))
                    .textCase(.uppercase)
                    .font(Theme.mono(12, bold: true))
                    .tracking(1.2)
                    .padding(.top, 4)
            }
            NavigationLink { LogDetailView(log: log) } label: { Mono("View journal entry →", size: 12, color: Theme.paper).frame(minHeight: 44).contentShape(Rectangle()) }
                .buttonStyle(.plain).accessibilityIdentifier("viewJournalEntry")
        }
    }
    private func stat(_ value: String, _ label: LocalizedStringKey) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value).font(Theme.display(28))
            Mono(label, size: 9, bold: false, color: Theme.dim)
        }.frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 8)
    }
}

private struct RebuildWeekSheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var note = ""
    @State private var translation = NoteTranslation()
    @State private var unstartedCount = 0
    @State private var loaded = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                TopRule {
                    Mono("Rebuild week")
                } trailing: {
                    Button { dismiss() } label: {
                        RingIcon(systemName: "xmark", size: 28)
                    }
                    .buttonStyle(.plain).accessibilityLabel("Close")
                }
                .padding(.top, 12)
                Display("Fresh week", size: 44, color: Theme.paper).padding(.top, 16)
                Text(statusCopy)
                    .font(Theme.mono(12)).foregroundStyle(Theme.dim).padding(.top, 8)
                if loaded && unstartedCount > 0 {
                    VStack(alignment: .leading, spacing: 8) {
                        Mono("Note for this week (optional)", size: 10, color: Theme.ink)
                        VoiceField(text: $note, example: String(localized: "“Easier knees, quiet HIIT, dumbbells only”"),
                                   mode: .note(limit: 240), identifier: "rebuildWeekNote")
                    }
                    .padding(14)
                    .background(Theme.paper)
                    .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
                    .padding(.top, 16)
                    NoteTranslationIssue(translation: translation).padding(.top, 10)
                    if !CoachingDirective.isGeneralRequest(model.preferences.context) {
                        Text("Standing preference: \(model.preferences.displayContext)")
                            .font(Theme.mono(11)).foregroundStyle(Theme.dim)
                            .padding(.top, 10)
                    }
                }
            }
            .padding(.horizontal, 22).padding(.bottom, 16)
            .readableWidth()
        }
        .clipped()
        .safeAreaInset(edge: .bottom, spacing: 0) {
            BottomCTA(title: "Rebuild unstarted days", symbol: "arrow.clockwise",
                      enabled: loaded && unstartedCount > 0 && !model.isBuildingWeek && !model.isSwappingExercise
                        && !translation.isWorking,
                      identifier: "confirmRebuildWeek") {
                let text = note
                translation.submit(text) { prepared in
                    guard text == note else { return }
                    await model.rebuildWeek(note: prepared)
                    dismiss()
                }
            }
            .background(Theme.ink)
        }
        .nightBoardScreen()
        .preferredColorScheme(.dark)
        .onDisappear { translation.cancel() }
        .noteTranslation(translation)
        .presentationDetents([.height(440), .large])
        .presentationDragIndicator(.visible)
        .task {
            unstartedCount = await model.unstartedWeekDaysCount()
            loaded = true
        }
    }

    private var statusCopy: String {
        if !loaded { return String(localized: "Checking which days can be rebuilt…") }
        if unstartedCount == 0 {
            return String(localized: "Every scheduled workout this week is already started or logged.")
        }
        return String(localized: "Replaces \(unstartedCount) unstarted workouts with different routines. Logged and started days stay as they are.")
    }
}

/// Full-screen workout. Strength uses set logging; HIIT and Zone 2 use the interval timer.
struct SessionCover: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    let session: WorkoutSession
    var body: some View {
        NavigationStack {
            if session.kind == .strength && session.warmup == nil { StrengthSessionView(session: session) } else { IntervalTimerView(session: session) }
        }
        .onChange(of: model.logs.contains(where: { $0.id == session.id })) { _, done in if done { dismiss() } }
    }
}

struct RecoveryView: View {
    @Environment(AppModel.self) private var model
    @State private var confirmReset = false
    var body: some View {
        VStack(spacing: 20) {
            ContentUnavailableView("Your data needs attention", systemImage: "externaldrive.badge.exclamationmark", description: Text(model.startupFailure ?? String(localized: "Unable to load local state.")))
            Button("Retry") { Task { await model.start() } }
            Button("Export raw records for recovery") { Task { await model.exportRecovery() } }
            if let url = model.recoveryURL { ShareLink("Share recovery export", item: url) }
            Button("Reset local history", role: .destructive) { confirmReset = true }
        }.padding().nightBoardScreen()
        .alert("Reset local history?", isPresented: $confirmReset) {
            Button("Reset local history", role: .destructive) { Task { await model.deletePersonalData() } }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Permanently deletes local history and preferences. Export your records first.")
        }
    }
}


struct AssetSetupView: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    TopRule("WorkoutBuddy", "One-time setup").padding(.top, 8)
                    TwoLineTitle(model.isStarting
                                 ? LocalizedStringResource("Getting your\nworkout ready", comment: "First-run title while the plan builds. The line break splits the two lines; line 2 is orange.")
                                 : LocalizedStringResource("Make room for\nyour next workout", comment: "Download title. The line break splits the two lines; line 2 is orange."),
                                 accent: Theme.orange)
                        .padding(.vertical, 18)
                    if model.isStarting { progressSection } else { downloadSection }
                }
                .padding(.horizontal, 22).padding(.bottom, 24)
                .readableWidth()
            }
            .clipped()
            if !model.isStarting {
                BottomCTA(title: "Download", symbol: "arrow.down", identifier: "downloadAssets") { model.beginAssetDownload() }
            } else if model.canPauseAssetDownload {
                Button { model.pauseAssetDownload() } label: {
                    Label("Pause download", systemImage: "pause.fill")
                        .font(Theme.mono(13, bold: true)).textCase(.uppercase).tracking(1.3)
                        .frame(maxWidth: .infinity).frame(height: 52)
                        .overlay(RoundedRectangle(cornerRadius: Theme.ctaRadius).stroke(Theme.paper, lineWidth: 2))
                        .contentShape(RoundedRectangle(cornerRadius: Theme.ctaRadius))
                }
                .buttonStyle(.plain).padding(.horizontal, 22).padding(.top, 8).padding(.bottom, 10).readableWidth()
            }
        }
        .nightBoardScreen()
    }

    private var progressSection: some View {
        let progress = model.startupProgress
        let downloading = progress.totalBytes > 0
        let fraction = downloading ? min(1, Double(progress.downloadedBytes) / Double(progress.totalBytes)) : 0
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                if !downloading { ProgressView().tint(Theme.orange) }
                Mono(progress.step.localizedText, size: 11)
                Spacer()
                if downloading { Mono("\(Int(fraction * 100))%", size: 11, color: Theme.orange) }
            }
            if downloading {
                GeometryReader { geometry in
                    ZStack(alignment: .leading) {
                        Rectangle().fill(Theme.line)
                        Rectangle().fill(Theme.orange).frame(width: geometry.size.width * fraction)
                    }
                }
                .frame(height: 12)
                .accessibilityElement()
                .accessibilityLabel("Download progress")
                .accessibilityValue("\(Int(fraction * 100)) percent")
                Mono("\(progress.downloadedBytes.formatted(.byteCount(style: .decimal))) of \(progress.totalBytes.formatted(.byteCount(style: .decimal)))",
                     size: 10, bold: false, color: Theme.dim)
            }
            Mono("This happens once. After setup, planning and your journal work offline. Keep the app open; finished parts are saved if you pause.",
                 size: 10, bold: false, color: Theme.dim)
                .padding(.top, 14)
        }
    }

    @ViewBuilder private var downloadSection: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 18) {
            if let failure = model.assetFailure {
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.amber)
                    Text(failure).font(.subheadline)
                }
                .padding(14).frame(maxWidth: .infinity, alignment: .leading)
                .overlay(Rectangle().stroke(Theme.amber, lineWidth: 2))
            }
            if model.requiredDownloadBytes > 0 {
                Surface {
                    Mono("Download size", size: 10, color: Theme.dim)
                    Text(model.requiredDownloadBytes.formatted(.byteCount(style: .decimal))).font(Theme.display(44))
                    Mono("Exercise library and on-device AI. After setup, planning and your journal work offline.",
                         size: 10, bold: false, color: Theme.dim)
                }
            }
            Toggle(isOn: $model.allowCellularDownloads) {
                VStack(alignment: .leading, spacing: 3) {
                    Mono("Allow cellular downloads", size: 11)
                    Mono("Wi-Fi is used by default", size: 10, bold: false, color: Theme.dim)
                }
            }
            .tint(Theme.orange)
            Mono("Keep the app open while downloading. You can pause and resume.", size: 10, bold: false, color: Theme.dim)
            VStack(alignment: .leading, spacing: 14) {
                Button("Check downloaded files") { Task { await model.start() } }
                if !model.logs.isEmpty || !model.drafts.isEmpty {
                    Button("Export existing journal") { Task { await model.exportRecovery() } }
                    if let url = model.recoveryURL { ShareLink("Share journal export", item: url) }
                }
            }
            .font(Theme.mono(11, bold: true)).textCase(.uppercase).foregroundStyle(Theme.orange)
            .padding(.top, 6)
        }
    }
}
