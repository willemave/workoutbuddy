import SwiftUI
import WorkoutCore
import UniformTypeIdentifiers

private struct TrainingFeedback: Transferable {
    let data: Data
    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(exportedContentType: .json) { $0.data }.suggestedFileName("feedback.json")
    }
}

/// Reached from ⚙ on Today. Gear and week reopen the first-run screens, pre-filled.
struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @State private var deleting = false
    @State private var exportGeneration = 0
    @State private var feedback: TrainingFeedback?
    @State private var draft: TrainingPreferences?
    @State private var contextText = ""
    @State private var translation = NoteTranslation()
    @State private var contextLoaded = false
    @State private var debounceTask: Task<Void, Never>?
    @State private var saveTask: Task<Void, Never>?
    @State private var showDelete = false
    @State private var exportedURL: URL?
    @AppStorage("weightUnit") private var weightUnit = "kg"

    private var current: TrainingPreferences { draft ?? model.preferences }

    var body: some View {
        Form {
            Section {
                NavigationLink { GearEditorScreen() } label: {
                    LabeledContent("Gear", value: String(localized: "\(model.preferences.equipment.count) items"))
                }.accessibilityIdentifier("settingsGear")
                NavigationLink { WeekEditorScreen() } label: {
                    LabeledContent("Week", value: String(localized: "\(WeekMath.summary(model.preferences)) · \(model.preferences.weeklyMinutes) min"))
                }.accessibilityIdentifier("settingsWeek")
            } header: { Text("Setup") } footer: {
                Text("Changes update workouts you haven’t started.")
            }
            Section {
                NavigationLink { AthleteEditorScreen() } label: {
                    LabeledContent("Demo athlete", value: model.athleteAvatar.localizedTitle)
                }.accessibilityIdentifier("settingsAthlete")
            } header: { Text("Appearance") } footer: {
                Text("Changes the 3D demonstration athlete without changing your workouts.")
            }
            Section {
                ForEach(WarmupStyle.allCases) { style in
                    warmupChoiceRow(
                        title: style.localizedTitle,
                        detail: String(localized: "\(style.targetMinutes) min · \(style.localizedSubtitle)"),
                        selected: current.includeWarmup && current.warmupStyle == style,
                        identifier: "settingsWarmup-\(style.rawValue)"
                    ) {
                        update {
                            $0.includeWarmup = true
                            $0.warmupStyle = style
                        }
                    }
                }
                warmupChoiceRow(
                    title: String(localized: "Off", comment: "Warm-up setting"),
                    detail: String(localized: "Start directly with the workout"),
                    selected: !current.includeWarmup,
                    identifier: "settingsWarmup-off"
                ) {
                    update { $0.includeWarmup = false }
                }
            } header: { Text("Warm-up") } footer: {
                Text("Default for unstarted workouts and daily warm-ups. You can also switch a single day from Options on Today.")
            }
            Section {
                let demos = model.workoutDemos.count
                LabeledContent {
                    Text(model.contentLabel)
                } label: {
                    Text("Installed")
                    Text("\(demos) Library demos · \(model.motions.count - demos) warm-up demos")
                }
                Button(model.contentRequest != nil ? "Checking…" : "Check for workout updates") {
                    Task { await model.checkContent() }
                }.disabled(model.contentRequest != nil).accessibilityIdentifier("checkContent")
                Toggle("Allow cellular downloads", isOn: Binding(
                    get: { model.allowCellularDownloads }, set: { model.allowCellularDownloads = $0 }))
                if let status = model.contentStatus { Text(status).font(.footnote).foregroundStyle(.secondary) }
                #if DEBUG
                if let feedback {
                    ShareLink(item: feedback, preview: SharePreview("feedback.json")) { Text("Share feedback.json") }
                } else {
                    Button("Export training feedback") {
                        let generation = exportGeneration
                        Task {
                            do {
                                guard let catalog = model.catalog, let history = model.history else { return }
                                let data = try await history.trainingFeedback(catalog: catalog.allIDs())
                                guard generation == exportGeneration else { return }
                                feedback = TrainingFeedback(data: data)
                            } catch { model.error = error.userMessage }
                        }
                    }.accessibilityIdentifier("exportFeedback")
                }
                #endif
            } header: { Text("Content updates") } footer: {
                #if DEBUG
                Text("Feedback includes exercise swaps and exclusions with replacements. No notes, dates or workout logs.")
                #endif
            }
            Section {
                Stepper("On: \(current.hiitWorkSeconds) s", value: Binding(
                    get: { current.hiitWorkSeconds },
                    set: { value in update(debounce: true) { $0.hiitWorkSeconds = value } }
                ), in: 10...180, step: 5)
                Stepper("Rest: \(current.hiitRestSeconds) s", value: Binding(
                    get: { current.hiitRestSeconds },
                    set: { value in update(debounce: true) { $0.hiitRestSeconds = value } }
                ), in: 5...180, step: 5)
            } header: { Text("HIIT intervals") } footer: {
                Text("Default is 40 s on, 20 s rest. The 2-min cool-down counts toward your workout length.")
            }
            Section("Strength") {
                Picker("Weight unit", selection: $weightUnit) { Text("kg").tag("kg"); Text("lb").tag("lb") }
            }
            Section {
                VoiceField(text: $contextText, example: String(localized: "“Upper body with dumbbells, quiet HIIT, rowing on Sundays”"),
                           mode: .note(limit: 240), surface: .form, identifier: "settingsTrainingPreferences") {
                    let spoken = contextText
                    translation.submit(spoken) { prepared in
                        guard spoken == contextText else { return }
                        update { prepared.apply(to: &$0) }
                    }
                }
                NoteTranslationIssue(translation: translation)
            } header: { Text("Training preferences") } footer: {
                Text("Say your focus, favorite equipment, or workout style. Applies to new weeks and refreshed workouts.")
            }
            Section {
                Toggle("Low impact", isOn: Binding(
                    get: { current.lowImpactOnly },
                    set: { on in update { $0.lowImpactOnly = on } }
                ))
                Toggle("No floor work", isOn: tagBinding(["floor-work"]))
                Toggle("Go easy on knees", isOn: tagBinding(["kneeling", "knee-flexion"]))
                Toggle("Go easy on wrists", isOn: tagBinding(["wrist-loading"]))
                Toggle("Go easy on shoulders", isOn: tagBinding(["shoulder-elevation"]))
                if !current.excludedExerciseIDs.isEmpty {
                    let count = current.excludedExerciseIDs.count
                    HStack {
                        Text("\(count) exercises marked to avoid")
                        Spacer()
                        Button("Clear") { update { $0.excludedExerciseIDs.removeAll() } }
                    }
                }
            } header: { Text("Movement preferences") } footer: {
                Text("Changes save right away. You can mark individual exercises to avoid in the Library.")
            }
            .tint(Theme.green)
            Section("Your data") {
                Button("Prepare journal export") {
                    let generation = exportGeneration
                    Task {
                        do {
                            guard let json = try await model.history?.exportJSON() else { return }
                            guard generation == exportGeneration else { return }
                            let url = URL.temporaryDirectory.appending(path: "WorkoutBuddy-Journal.json")
                            try Data(json.utf8).write(to: url, options: [.atomic, .completeFileProtection])
                            exportedURL = url
                        } catch { model.error = error.userMessage }
                    }
                }
                if let exportedURL { ShareLink("Share journal JSON", item: exportedURL) }
                Button("Delete all personal data", role: .destructive) { showDelete = true }
                Text("History is excluded from automatic cloud backup. Export it before changing phones. No account or server is required.").font(.caption).foregroundStyle(.secondary)
            }
            Section {
                NavigationLink("About") { AboutSettingsView() }
                    .accessibilityIdentifier("settingsAbout")
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.ink.ignoresSafeArea())
        .toolbarBackground(Theme.ink, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .disabled(deleting)
        .navigationTitle("Settings")
        .onAppear {
            if !contextLoaded {
                contextText = CoachingDirective.isGeneralRequest(model.preferences.context) ? "" : model.preferences.displayContext
                contextLoaded = true
            }
        }
        .onDisappear {
            flushImmediately()
            // A note still translating is saved straight to the model after Settings' own save, since this screen's state goes away.
            let pending = saveTask
            translation.finish { [model] prepared in
                await pending?.value
                var preferences = model.preferences
                prepared.apply(to: &preferences)
                _ = await model.savePreferences(preferences)
            }
        }
        .noteTranslation(translation)
        .alert("Delete your plan and workout history?", isPresented: $showDelete) {
            Button("Delete all personal data", role: .destructive) {
                deleting = true
                exportGeneration += 1
                feedback = nil
                exportedURL = nil
                debounceTask?.cancel()
                debounceTask = nil
                translation.cancel()
                draft = nil
                contextText = ""
                let pending = saveTask
                saveTask = nil
                Task {
                    await pending?.value
                    await model.deletePersonalData()
                    deleting = false
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This cannot be undone.")
        }
    }

    private func warmupChoiceRow(title: String, detail: String, selected: Bool, identifier: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).foregroundStyle(.primary)
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if selected {
                    Image(systemName: "checkmark")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(Theme.green)
                }
            }
            .contentShape(Rectangle())
        }
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier(identifier)
    }

    private func tagBinding(_ tags: [String]) -> Binding<Bool> {
        Binding(
            get: { tags.contains { current.excludedTags.contains($0) } },
            set: { on in
                update { prefs in
                    if on { prefs.excludedTags.formUnion(tags) }
                    else { prefs.excludedTags.subtract(tags) }
                }
            }
        )
    }

    private func update(debounce: Bool = false, _ mutate: (inout TrainingPreferences) -> Void) {
        var next = current
        mutate(&next)
        draft = next
        debounceTask?.cancel()
        let delay = debounce ? 300 : 0
        debounceTask = Task {
            if delay > 0 {
                try? await Task.sleep(for: .milliseconds(delay))
                guard !Task.isCancelled else { return }
            }
            enqueueSave()
        }
    }

    private func flushImmediately() {
        debounceTask?.cancel()
        debounceTask = nil
        guard draft != nil else { return }
        enqueueSave()
    }

    private func enqueueSave() {
        let previous = saveTask
        saveTask = Task {
            await previous?.value
            guard let source = draft else { return }
            // Merge only the fields edited in Settings so Gear/Week edits are never clobbered.
            var merged = model.preferences
            merged.hiitWorkSeconds = source.hiitWorkSeconds
            merged.hiitRestSeconds = source.hiitRestSeconds
            merged.includeWarmup = source.includeWarmup
            merged.warmupStyle = source.warmupStyle
            merged.lowImpactOnly = source.lowImpactOnly
            merged.excludedTags = source.excludedTags
            merged.excludedExerciseIDs = source.excludedExerciseIDs
            merged.context = source.context
            merged.originalContext = source.originalContext
            if merged == model.preferences {
                if draft == source { draft = nil }
                return
            }
            _ = await model.savePreferences(merged)
            if draft == source { draft = nil }
        }
    }
}

private struct AboutSettingsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section("On-device AI") {
                Text("Qwen3.5 0.8B · BGE-small").font(.headline)
                Text("BGE searches the exercise and routine catalog. Qwen chooses your workouts for the week. Fully local, no data leaves your device.")
                    .font(.caption).foregroundStyle(.secondary)
                if model.modelInstalled { Label("Model installed", systemImage: "checkmark.circle") }
                #if targetEnvironment(simulator)
                Text("Qwen inference requires a physical device.").font(.caption).foregroundStyle(.secondary)
                #endif
            }
            Section("Catalog") {
                Text("\(model.workoutDemos.count.formatted()) searchable exercises. Zone 2 targets a pace at which you can hold a conversation.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Safety") {
                Text(SafetyNotice.text).font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Link("Privacy policy", destination: URL(string: "https://workoutbuddy.willem-ave.workers.dev/privacy")!)
                Link("Support", destination: URL(string: "https://workoutbuddy.willem-ave.workers.dev/support")!)
                NavigationLink("Licenses and acknowledgements") {
                    ScrollView {
                        Text(acknowledgements).font(.caption).padding()
                    }
                    .background(Theme.ink.ignoresSafeArea())
                    .toolbarBackground(Theme.ink, for: .navigationBar)
                    .toolbarBackground(.visible, for: .navigationBar)
                    .navigationTitle("Acknowledgements")
                }
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.ink.ignoresSafeArea())
        .toolbarBackground(Theme.ink, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .navigationTitle("About")
    }

    private var acknowledgements: String {
        let files = [("ModelAcknowledgements", "Apache License 2.0"), ("License-BGE", "BGE-small · MIT License"), ("OFL-Anton", "Anton · SIL Open Font License 1.1"),
                     ("OFL-JetBrainsMono", "JetBrains Mono · SIL Open Font License 1.1"),
                     ("License-Packages", String(localized: "Open source Swift packages"))]
        return files.map { entry in
            Bundle.main.url(forResource: entry.0, withExtension: "txt").flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? entry.1
        }.joined(separator: "\n\n———\n\n")
    }
}

struct GearEditorScreen: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var draft = TrainingPreferences()
    @State private var loaded = false
    @State private var saving = false
    var body: some View {
        GearStepView(draft: $draft, leading: "Settings", trailing: "Gear", ctaTitle: saving ? "Saving…" : "Save", ctaEnabled: !saving) {
            guard !saving else { return }
            saving = true
            Task {
                var merged = model.preferences
                merged.equipment = draft.equipment
                merged.equipmentNarration = draft.equipmentNarration
                let ok = await model.savePreferences(merged)
                saving = false
                if ok { dismiss() }
            }
        }
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(Theme.ink, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .task { if !loaded { draft = model.preferences; loaded = true } }
    }
}

struct AthleteEditorScreen: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        @Bindable var model = model
        AthleteStepView(
            selection: $model.athleteAvatar,
            leading: "Settings",
            trailing: "Athlete",
            ctaTitle: "Done",
            ctaIdentifier: "athleteDone"
        ) { dismiss() }
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(Theme.ink, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
    }
}

struct WeekEditorScreen: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var draft = TrainingPreferences()
    @State private var loaded = false
    @State private var saving = false
    var body: some View {
        WeekStepView(draft: $draft, leading: "Settings", trailing: "Week", ctaTitle: saving ? "Saving…" : "Save", ctaEnabled: !saving) {
            guard !saving else { return }
            saving = true
            Task {
                var merged = model.preferences
                merged.weekdays = draft.weekdays
                merged.weeklyMinutes = draft.weeklyMinutes
                merged.dayMinutes = draft.dayMinutes
                if CoachingDirective.isGeneralRequest(merged.context) && CoachingDirective.isGeneralRequest(draft.context) {
                    merged.context = draft.context
                    merged.originalContext = draft.originalContext
                }
                let ok = await model.savePreferences(merged)
                saving = false
                if ok { dismiss() }
            }
        }
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(Theme.ink, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .task { if !loaded { draft = model.preferences; loaded = true } }
    }
}
