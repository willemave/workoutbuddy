import SwiftUI
import WorkoutCore

// MARK: - Week presets

enum WeekPreset: String, CaseIterable, Identifiable {
    case strength, endurance, balanced, custom
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var localizedTitle: String {
        switch self {
        case .strength: String(localized: "Strength", comment: "Week preset")
        case .endurance: String(localized: "Endurance", comment: "Week preset")
        case .balanced: String(localized: "Balanced", comment: "Week preset")
        case .custom: String(localized: "Custom", comment: "Week preset")
        }
    }
    /// Calendar weekday (Sunday = 1, Monday = 2) to workout type. Missing days are rest.
    var weekdays: [Int: WorkoutKind]? {
        switch self {
        case .strength: [2: .strength, 3: .hiit, 4: .zone2, 5: .strength, 7: .strength, 1: .zone2]
        case .endurance: [2: .zone2, 3: .hiit, 4: .strength, 5: .zone2, 7: .zone2, 1: .hiit]
        case .balanced: [2: .strength, 3: .zone2, 4: .hiit, 6: .strength, 7: .zone2]
        case .custom: nil
        }
    }
    static func matching(_ weekdays: [Int: WorkoutKind]) -> WeekPreset {
        allCases.first { $0.weekdays == weekdays } ?? .custom
    }
}

struct WeekDay: Identifiable {
    let weekday: Int
    let short: String
    let shortLabel: String
    let name: String
    var id: Int { weekday }
}

enum WeekMath {
    static let order: [WeekDay] = [
        WeekDay(weekday: 2, short: "Mon", shortLabel: String(localized: "Mon", comment: "Short weekday"), name: String(localized: "Monday")),
        WeekDay(weekday: 3, short: "Tue", shortLabel: String(localized: "Tue", comment: "Short weekday"), name: String(localized: "Tuesday")),
        WeekDay(weekday: 4, short: "Wed", shortLabel: String(localized: "Wed", comment: "Short weekday"), name: String(localized: "Wednesday")),
        WeekDay(weekday: 5, short: "Thu", shortLabel: String(localized: "Thu", comment: "Short weekday"), name: String(localized: "Thursday")),
        WeekDay(weekday: 6, short: "Fri", shortLabel: String(localized: "Fri", comment: "Short weekday"), name: String(localized: "Friday")),
        WeekDay(weekday: 7, short: "Sat", shortLabel: String(localized: "Sat", comment: "Short weekday"), name: String(localized: "Saturday")),
        WeekDay(weekday: 1, short: "Sun", shortLabel: String(localized: "Sun", comment: "Short weekday"), name: String(localized: "Sunday"))]
    /// Same allocation as WeeklyPlanner.minutes: explicit per-day minutes, or auto-split capping HIIT at 20 min.
    static func minutes(weekday: Int, in prefs: TrainingPreferences) -> Int? {
        prefs.plannedMinutes(weekday: weekday)
    }
    static func clampMinutes(_ prefs: inout TrainingPreferences) {
        guard prefs.dayMinutes.isEmpty else { return }   // per-day minutes already keep the total valid
        let days = max(1, prefs.workoutDays)
        prefs.weeklyMinutes = min(max(prefs.weeklyMinutes, days * 10), days * 90)
    }
    static func summary(_ prefs: TrainingPreferences) -> String {
        var parts: [String] = []
        if prefs.strengthDays > 0 { parts.append(String(localized: "\(prefs.strengthDays) Str", comment: "Strength days per week, abbreviated")) }
        if prefs.hiitDays > 0 { parts.append(String(localized: "\(prefs.hiitDays) HIIT", comment: "HIIT days per week")) }
        if prefs.zone2Days > 0 { parts.append(String(localized: "\(prefs.zone2Days) Z2", comment: "Zone 2 days per week, abbreviated")) }
        let rest = 7 - prefs.workoutDays
        if rest > 0 { parts.append(String(localized: "\(rest) Rest", comment: "Rest days per week")) }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Shared header

private struct StepHeader: View {
    let leading: LocalizedStringKey
    let trailing: LocalizedStringKey
    var onBack: (() -> Void)?
    var body: some View {
        TopRule {
            if let onBack {
                Button(action: onBack) { Mono("← Back").frame(minWidth: 44, minHeight: 44).contentShape(Rectangle()) }.buttonStyle(.plain).accessibilityIdentifier("onboardingBack")
            } else { Mono(leading) }
        } trailing: { Mono(trailing) }
        .padding(.top, 8)
    }
}

// MARK: - 01 Welcome

struct WelcomeStepView: View {
    @Environment(AppModel.self) private var model
    let onContinue: () -> Void
    var body: some View {
        @Bindable var model = model
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    StepHeader(leading: "WorkoutBuddy", trailing: "01 / 04")
                    VStack(alignment: .leading, spacing: 0) {
                        TwoLineTitle(LocalizedStringResource("Fun\nworkouts", comment: "Welcome title. The line break splits the two lines; line 2 is orange."), accent: Theme.orange)
                        Text("Made for you every day from your gear, schedule and preferences.")
                            .font(.body.weight(.medium))
                            .foregroundStyle(Theme.dim)
                            .padding(.top, 10)
                    }.padding(.top, 18).padding(.bottom, 18)
                    VStack(alignment: .leading, spacing: 14) {
                        point("calendar", "A fresh week of workouts built around your gear and schedule.")
                        point("figure.strengthtraining.traditional", "Anatomically correct workouts, with a 3D demo for every exercise.")
                        point("lock.fill", "Fully local, no data leaves your device. No account needed.")
                    }
                    if model.requiredDownloadBytes > 0 {
                        Surface {
                            Mono("One-time download", size: 10, color: Theme.dim)
                            Text(model.requiredDownloadBytes.formatted(.byteCount(style: .decimal))).font(Theme.display(40))
                            Mono("The on-device AI. It downloads while you set up.", size: 10, bold: false, color: Theme.dim)
                            Toggle(isOn: $model.allowCellularDownloads) {
                                Mono("Allow cellular downloads", size: 11)
                            }
                            .tint(Theme.orange)
                        }
                        .padding(.top, 22)
                    }
                    safetyNote.padding(.top, 18).padding(.bottom, 24)
                }.padding(.horizontal, 22).readableWidth()
            }
            .clipped()
            BottomCTA(title: "Get started", identifier: "welcomeStart", action: onContinue)
        }
        .nightBoardScreen()
    }

    private func point(_ symbol: String, _ text: LocalizedStringKey) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: symbol).font(.system(size: 17, weight: .bold)).foregroundStyle(Theme.orange).frame(width: 26)
                .accessibilityHidden(true)
            Text(text).font(.body).foregroundStyle(Theme.paper)
        }
    }

    private var safetyNote: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "heart.text.square").foregroundStyle(Theme.amber).accessibilityHidden(true)
            Text(SafetyNotice.text).font(.footnote).foregroundStyle(Theme.dim)
        }
    }
}

enum SafetyNotice {
    static let text = String(localized: "WorkoutBuddy is not medical advice. Check with a doctor before you start a new exercise program, and stop if you feel pain, dizziness or shortness of breath.")
}

// MARK: - 02 Gear

struct GearStepView: View {
    @Binding var draft: TrainingPreferences
    var leading: LocalizedStringKey = "First run"
    var trailing: LocalizedStringKey = "02 / 04"
    var ctaTitle: LocalizedStringKey = "Next"
    var ctaEnabled = true
    let onContinue: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    StepHeader(leading: leading, trailing: trailing)
                    TwoLineTitle(LocalizedStringResource("What gear\ndo you have?", comment: "Setup title. The line break splits the two lines."))
                        .padding(.top, 18).padding(.bottom, 12)
                    VStack(spacing: 0) {
                        ForEach(EquipmentParser.options, id: \.self) { option in gearRow(option) }
                    }.padding(.bottom, 24)
                }.padding(.horizontal, 22).readableWidth()
            }
            .clipped()
            BottomCTA(title: ctaTitle, enabled: ctaEnabled, identifier: "onboardingNext") {
                draft.equipment.insert("Bodyweight")
                onContinue()
            }
        }
        .nightBoardScreen()
    }

    private func gearRow(_ option: String) -> some View {
        let have = option == "Bodyweight" || draft.equipment.contains(option)
        return Button {
            guard option != "Bodyweight" else { return }
            if have { draft.equipment.remove(option) } else { draft.equipment.insert(option) }
        } label: {
            HStack {
                Text(CatalogLocalization.shared.equipment(option)).textCase(.uppercase).font(Theme.display(23)).foregroundStyle(Theme.paper).opacity(have ? 1 : 0.45)
                Spacer()
                Chip(text: option == "Bodyweight" ? "Available" : have ? "Have" : "No", filled: have ? Theme.green : nil)
            }
            .padding(.vertical, 7).frame(minHeight: 44)
            .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(have ? String(localized: "\(CatalogLocalization.shared.equipment(option)), have")
                            : String(localized: "\(CatalogLocalization.shared.equipment(option)), don't have"))
        .accessibilityHint(option == "Bodyweight" ? "No equipment needed" : "Double tap to change")
        .accessibilityIdentifier("gear-\(option)")
    }
}

// MARK: - 03 Athlete

struct AthleteStepView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.stageScale) private var stageScale
    @Environment(\.isShortScreen) private var isShortScreen
    @Binding var selection: AthleteAvatar
    var leading: LocalizedStringKey = "First run"
    var trailing: LocalizedStringKey = "03 / 04"
    var ctaTitle: LocalizedStringKey = "Next"
    var ctaIdentifier = "onboardingNext"
    var onBack: (() -> Void)? = nil
    let onContinue: () -> Void

    @State private var start: ContinuousClock.Instant?
    @State private var angle = 0.0
    @State private var drag = 0.0

    private var previewMotion: ExerciseMotion? {
        model.motions["bodyweight-squat"] ?? model.motions.values.first
    }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    StepHeader(leading: leading, trailing: trailing, onBack: onBack)
                    TwoLineTitle(LocalizedStringResource("Choose your\ndemo athlete", comment: "Setup title. The line break splits the two lines."))
                        .padding(.top, 18).padding(.bottom, 14)
                    previewStage
                    avatarOptions.padding(.top, 14)
                    Mono("Same workouts either way. You can switch anytime in Settings.", size: 9.5, bold: false, color: Theme.dim)
                        .padding(.top, 12).padding(.bottom, 24)
                }.padding(.horizontal, 22).readableWidth()
            }
            .clipped()
            BottomCTA(title: ctaTitle, identifier: ctaIdentifier, action: onContinue)
        }
        .nightBoardScreen()
        .sensoryFeedback(.selection, trigger: selection)
        .onAppear {
            for avatar in AthleteAvatar.allCases { AthleteScene.Studio.preload(avatar) }
            if !reduceMotion && start == nil { start = .now }
        }
        .onDisappear { start = nil; drag = 0 }
        .onChange(of: reduceMotion) { _, reduced in
            start = reduced ? nil : .now
        }
    }

    private var previewStage: some View {
        let playing = !reduceMotion && scenePhase == .active
        return TimelineView(.animation(minimumInterval: 1 / 60, paused: !playing)) { _ in
            let playhead: ExerciseMotion.Playhead = {
                guard playing, let motion = previewMotion, let start else { return (0, false) }
                return motion.playhead(after: start.duration(to: .now) / .seconds(1), from: (0, false))
            }()
            ZStack {
                Theme.stage
                if let motion = previewMotion {
                    let limit = ExerciseMotion.orbitLimit
                    GeometryReader { proxy in
                        AthleteScene(
                            motion: motion,
                            progress: playhead.progress,
                            mirrored: playhead.mirrored,
                            orbit: min(limit, max(-limit, angle + drag)),
                            aspect: proxy.size.width / max(1, proxy.size.height),
                            avatar: selection
                        )
                    }
                    .transition(.identity)
                }
            }
            .frame(height: (isShortScreen ? 220 : 280) * stageScale)
            .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
            .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1))
            .contentShape(Rectangle())
            .gesture(HorizontalPanGesture(
                onChanged: { translation, _ in drag = translation.x * 0.5 },
                onEnded: { translation, _ in
                    let limit = ExerciseMotion.orbitLimit
                    angle = min(limit, max(-limit, angle + translation.x * 0.5))
                    drag = 0
                },
                onCancelled: { drag = 0 }
            ))
            .accessibilityElement()
            .accessibilityLabel(String(localized: "\(selection.localizedTitle) demo athlete preview"))
            .accessibilityIdentifier("athletePreview")
        }
    }

    private var avatarOptions: some View {
        HStack(spacing: 10) {
            ForEach(AthleteAvatar.allCases) { option in
                let selected = option == selection
                Button {
                    selection = option
                } label: {
                    Text(option.localizedTitle)
                        .textCase(.uppercase)
                        .font(Theme.display(20))
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                        .foregroundStyle(selected ? Theme.ink : Theme.dim)
                        .frame(maxWidth: .infinity, minHeight: 52)
                        .background {
                            if selected {
                                RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.paper)
                            } else {
                                RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.stage)
                                    .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1.5))
                            }
                        }
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
                .accessibilityIdentifier("athlete-\(option.rawValue)")
            }
        }
    }
}

// MARK: - 04 Week

struct WeekStepView: View {
    @Binding var draft: TrainingPreferences
    var leading: LocalizedStringKey = "First run"
    var trailing: LocalizedStringKey = "04 / 04"
    var ctaTitle: LocalizedStringKey = "Next"
    var ctaIdentifier = "onboardingNext"
    var ctaEnabled = true
    var onBack: (() -> Void)? = nil
    let onContinue: () -> Void
    @GestureState private var holdingDay: Int? = nil
    @State private var dragBaseDay: Int?
    @State private var dragBaseMinutes = 30

    private var preset: WeekPreset { WeekPreset.matching(draft.weekdays) }
    private var isValid: Bool { (try? draft.validate()) != nil }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    StepHeader(leading: leading, trailing: trailing, onBack: onBack)
                    TwoLineTitle(LocalizedStringResource("Plan your\nweek", comment: "Setup title. The line break splits the two lines."))
                        .padding(.top, 18).padding(.bottom, 12)
                    presets
                    minutesRow.padding(.vertical, 12)
                    ForEach(WeekMath.order) { day in dayRow(day) }
                    Mono("Tap a day to change its type. Tap minutes to step by 10; hold and drag up or down for ±1.", size: 9.5, bold: false, color: Theme.dim)
                        .padding(.top, 10).padding(.bottom, 24)
                }.padding(.horizontal, 22).readableWidth()
            }
            .clipped()
            .scrollDisabled(holdingDay != nil)
            BottomCTA(title: ctaTitle, enabled: isValid && ctaEnabled, identifier: ctaIdentifier, action: onContinue)
        }
        .nightBoardScreen()
        .onChange(of: holdingDay) { _, day in if day == nil { dragBaseDay = nil } }
        .sensoryFeedback(.selection, trigger: draft.dayMinutes)
        .sensoryFeedback(.impact(weight: .medium), trigger: holdingDay) { _, new in new != nil }
    }

    @ScaledMetric(relativeTo: .caption) private var presetWidth: CGFloat = 76
    @ScaledMetric(relativeTo: .caption) private var dayColumnWidth: CGFloat = 44

    private var presets: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: presetWidth), spacing: 6)], spacing: 6) {
            ForEach(WeekPreset.allCases) { option in
                let selected = option == preset
                Button {
                    guard let weekdays = option.weekdays else { return }
                    draft.weekdays = weekdays
                    draft.dayMinutes = [:]
                    if CoachingDirective.isGeneralRequest(draft.context) {
                        draft.context = option.title
                    }
                    WeekMath.clampMinutes(&draft)
                } label: {
                    Text(option.localizedTitle).textCase(.uppercase).font(Theme.display(15.5)).lineLimit(1).minimumScaleFactor(0.7)
                        .foregroundStyle(selected ? Theme.ink : Theme.dim)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .background {
                            if selected {
                                RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.paper)
                            } else {
                                RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.stage)
                                    .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1.5))
                            }
                        }
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
    }

    private var minutesRow: some View {
        let days = max(1, draft.workoutDays)
        return HStack {
            Mono("Minutes / week", size: 10)
            Spacer()
            ValueStepper(value: Binding(get: { Double(draft.weeklyMinutes) }, set: { draft.dayMinutes = [:]; draft.weeklyMinutes = Int($0) }),
                         step: 10, range: Double(days * 10)...Double(days * 90), label: String(localized: "minutes per week"))
        }
        .padding(.vertical, 6)
        .overlay(alignment: .top) { Rectangle().fill(Theme.paper).frame(height: 2) }
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.paper).frame(height: 2) }
    }

    private func dayRow(_ day: WeekDay) -> some View {
        let kind = draft.weekdays[day.weekday]
        let color = Theme.color(for: kind)
        return HStack(spacing: 0) {
            // Name area: tap cycles Strength → HIIT → Zone 2 → Rest.
            Button { cycle(day.weekday) } label: {
                HStack(spacing: 14) {
                    Text(day.shortLabel).font(Theme.mono(15, bold: true)).tracking(1.5).foregroundStyle(Theme.paper).textCase(.uppercase)
                        .lineLimit(1).fixedSize().frame(minWidth: dayColumnWidth, alignment: .leading)
                    Rectangle().fill(color).frame(width: 8, height: 30)
                    Text(kind?.localizedTitle ?? String(localized: "restDay", defaultValue: "Rest", comment: "Day with no workout")).textCase(.uppercase).font(Theme.display(24)).foregroundStyle(Theme.paper).opacity(kind == nil ? 0.4 : 1)
                    Spacer()
                }
                .frame(minHeight: 49)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("\(day.name), \(kind?.localizedTitle ?? String(localized: "restDay", defaultValue: "Rest", comment: "Day with no workout"))")
            .accessibilityHint("Double tap to change the workout type")
            minutesControl(day, kind: kind, color: color)
        }
    }

    /// Minutes area: tap steps to the next 10 (after 60, back to 10); hold, then drag up/down for ±1.
    private func minutesControl(_ day: WeekDay, kind: WorkoutKind?, color: Color) -> some View {
        let minutes = draft.plannedMinutes(weekday: day.weekday)
        let active = holdingDay == day.weekday
        return Text(minutes.map(String.init) ?? "—")
            .font(Theme.display(21))
            .foregroundStyle(active ? Theme.ink : color)
            .padding(.horizontal, 6).frame(minWidth: 40, minHeight: 34, alignment: .trailing)
            .background(active ? Theme.paper : Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: 4))
            .scaleEffect(active ? 1.15 : 1, anchor: .trailing)
            .animation(.easeOut(duration: 0.12), value: active)
            .frame(minWidth: 64, minHeight: 49, alignment: .trailing)
            .contentShape(Rectangle())
            .gesture(minutesGesture(day.weekday, current: minutes ?? 30), including: kind == nil ? .none : .all)
            .accessibilityElement()
            .accessibilityLabel("\(day.name) minutes")
            .accessibilityValue(minutes.map { String(localized: "\($0) minutes") } ?? String(localized: "Rest day"))
            .accessibilityHint(kind == nil ? "" : "Swipe up or down to change by 1. Double tap to step by 10.")
            .accessibilityAction {
                if let minutes { draft.setMinutes(TrainingPreferences.nextTapMinutes(minutes), forWeekday: day.weekday) }
            }
            .accessibilityAdjustableAction { direction in
                guard let minutes else { return }
                switch direction {
                case .increment: draft.setMinutes(minutes + 1, forWeekday: day.weekday)
                case .decrement: draft.setMinutes(minutes - 1, forWeekday: day.weekday)
                @unknown default: break
                }
            }
            .accessibilityIdentifier("minutes-\(day.short)")
    }

    private func minutesGesture(_ weekday: Int, current: Int) -> some Gesture {
        let hold = LongPressGesture(minimumDuration: 0.25)
            .sequenced(before: DragGesture(minimumDistance: 0))
            .updating($holdingDay) { value, state, _ in
                if case .second(true, _) = value { state = weekday }
            }
            .onChanged { value in
                guard case .second(true, let drag) = value else { return }
                if dragBaseDay != weekday { dragBaseDay = weekday; dragBaseMinutes = current }
                // 10 points of vertical travel = 1 minute; up adds.
                let steps = Int((-(drag?.translation.height ?? 0) / 10).rounded())
                draft.setMinutes(dragBaseMinutes + steps, forWeekday: weekday)
            }
            .onEnded { _ in dragBaseDay = nil }
        let tap = TapGesture().onEnded {
            draft.setMinutes(TrainingPreferences.nextTapMinutes(current), forWeekday: weekday)
        }
        return tap.simultaneously(with: hold)
    }

    private func cycle(_ weekday: Int) {
        let next: WorkoutKind?
        switch draft.weekdays[weekday] {
        case .strength?: next = .hiit
        case .hiit?: next = .zone2
        case .zone2?: next = draft.workoutDays > 1 ? nil : .strength   // keep at least one training day
        case nil: next = .strength
        }
        draft.setWorkoutKind(next, forWeekday: weekday)
        WeekMath.clampMinutes(&draft)
    }
}

// MARK: - Flow

struct OnboardingFlow: View {
    @Environment(AppModel.self) private var model
    @State private var step = 0
    @State private var draft = TrainingPreferences()
    @State private var loaded = false
    @State private var saving = false
    var body: some View {
        @Bindable var model = model
        Group {
            switch step {
            case 0:
                WelcomeStepView {
                    model.beginAssetDownload()   // runs while the user sets up gear and week
                    step = 1
                }
            case 1: GearStepView(draft: $draft) { step = 2 }
            case 2:
                AthleteStepView(selection: $model.athleteAvatar, onBack: { step = 1 }) {
                    step = 3
                }
            default:
                WeekStepView(
                    draft: $draft,
                    ctaTitle: saving ? "Saving…" : "Go to today",
                    ctaIdentifier: "finishSetup",
                    ctaEnabled: !saving,
                    onBack: { step = 2 },
                    onContinue: finish
                )
            }
        }
        .animation(.easeOut(duration: 0.2), value: step)
        .task {
            guard !loaded else { return }
            draft = model.preferences
            if !draft.setupComplete, let weekdays = WeekPreset.strength.weekdays {
                draft.weekdays = weekdays
                draft.weeklyMinutes = 180
                draft.context = WeekPreset.strength.title
            }
            loaded = true
        }
    }
    private func finish() {
        guard !saving else { return }
        var value = draft
        value.setupComplete = true
        // New people start in their region's unit; anyone who set up before keeps the kilograms they had.
        if UserDefaults.standard.string(forKey: "weightUnit") == nil {
            UserDefaults.standard.set(Locale.current.measurementSystem == .us ? "lb" : "kg", forKey: "weightUnit")
        }
        saving = true
        Task {
            _ = await model.savePreferences(value)
            saving = false
        }
    }
}
