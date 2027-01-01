import SwiftUI
import WorkoutCore

/// Completion: time, effort, and your note kept word for word.
struct DoneView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    let session: WorkoutSession
    var strengthSets: [String: [StrengthSet]] = [:]
    let elapsedSeconds: Int
    var initialCompleted: Set<String> = []
    @AppStorage("weightUnit") private var weightUnit = "kg"
    @State private var completed: Set<String> = []
    @State private var minutes: Double = 30
    @State private var effort = 6
    @State private var rawNote = ""
    @State private var saving = false
    @State private var loaded = false
    @State private var validationError: String?

    private var isStrength: Bool { session.kind == .strength }
    private var setCount: Int { strengthSets.values.reduce(0) { $0 + $1.count } }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    TopRule {
                        Button { dismiss() } label: { Mono("← Back").frame(minWidth: 44, minHeight: 44).contentShape(Rectangle()) }.buttonStyle(.plain)
                    } trailing: { Mono("\(session.kind.localizedTitle) · Complete") }
                    .padding(.top, 8)
                    Display("Done", size: 80, color: Theme.green).padding(.top, 18)
                    timeRow.padding(.vertical, 16)
                    moves
                    effortPicker.padding(.top, 20)
                    noteBox.padding(.top, 20).padding(.bottom, 24)
                }.padding(.horizontal, 22).readableWidth()
            }
            .clipped()
            if let validationError {
                Mono(validationError, size: 10, color: Theme.paper)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 22).padding(.top, 8)
                    .readableWidth()
            }
            BottomCTA(title: saving ? "Saving…" : "Save to journal", symbol: "checkmark",
                      enabled: !saving, identifier: "saveWorkoutLog", action: save)
        }
        .nightBoardScreen()
        .preferredColorScheme(.dark)
        .toolbar(.hidden, for: .navigationBar)
        .onAppear {
            guard !loaded else { return }
            minutes = Double(min(180, elapsedSeconds.roundedMinutes))
            completed = initialCompleted
            loaded = true
        }
        .interactiveDismissDisabled(saving)
    }

    private var timeRow: some View {
        HStack {
            Mono("Minutes", size: 12, color: Theme.dim)
            Spacer()
            ValueStepper(value: $minutes, range: 1...180, label: String(localized: "minutes"), compact: true)
        }
        .padding(.vertical, 10)
        .overlay(alignment: .top) { Rectangle().fill(Theme.rule).frame(height: 3) }
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.rule).frame(height: 2) }
    }

    @ViewBuilder private var moves: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(session.items) { item in
                if isStrength {
                    let sets = strengthSets[item.id] ?? []
                    HStack {
                        Text(item.exercise.displayName).textCase(.uppercase).font(Theme.display(19)).opacity(sets.isEmpty ? 0.4 : 1)
                        Spacer()
                        Mono(strengthSummary(sets),
                             size: 11, bold: false, color: sets.isEmpty ? Theme.muted : Theme.dim)
                    }
                    .padding(.vertical, 8)
                    .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
                } else {
                    Button {
                        validationError = nil
                        if completed.contains(item.id) { completed.remove(item.id) } else { completed.insert(item.id) }
                    } label: {
                        HStack {
                            Text(item.exercise.displayName).textCase(.uppercase).font(Theme.display(19)).opacity(completed.contains(item.id) ? 1 : 0.4)
                            Spacer()
                            Chip(text: completed.contains(item.id) ? "Done" : "Skipped", filled: completed.contains(item.id) ? Theme.green : nil)
                        }
                        .padding(.vertical, 7).frame(minHeight: 44).contentShape(Rectangle())
                        .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
                    }.buttonStyle(.plain)
                }
            }
        }
    }

    private func strengthSummary(_ sets: [StrengthSet]) -> String {
        guard let first = sets.first else { return String(localized: "Skipped") }
        if sets.allSatisfy({ $0.reps == first.reps && $0.weight == first.weight }) {
            let weight = first.weight > 0 ? " × \(weightLabel(first.weight)) \(weightUnit)" : ""
            return "\(sets.count) × \(first.reps)\(weight)"
        }
        let list = sets.map {
            $0.weight > 0 ? "\($0.reps)×\(weightLabel($0.weight)) \(weightUnit)" : "\($0.reps)"
        }.joined(separator: " / ")
        return String(localized: "\(sets.count) sets · \(list)")
    }

    private var effortPicker: some View {
        VStack(alignment: .leading, spacing: 8) {
            Mono("Effort · 1 easy to 10 max", size: 11, color: Theme.dim)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 5), spacing: 6) {
                ForEach(1...10, id: \.self) { value in
                    Button { effort = value } label: {
                        Text("\(value)").font(Theme.display(20))
                            .foregroundStyle(value == effort ? Theme.ink : Theme.dim)
                            .lineLimit(1).minimumScaleFactor(0.7)
                            .frame(maxWidth: .infinity, minHeight: 44)
                            .background {
                                if value == effort {
                                    RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.paper)
                                } else {
                                    RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.stage)
                                        .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1.5))
                                }
                            }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Effort \(value)")
                    .accessibilityAddTraits(value == effort ? .isSelected : [])
                }
            }
        }
    }

    private var noteBox: some View {
        VStack(alignment: .leading, spacing: 8) {
            Mono("Your note", size: 10, color: Theme.ink)
            VoiceField(text: $rawNote, example: String(localized: "How did it go?"), mode: .note(limit: 4000), identifier: "workoutNote")
        }
        .padding(14)
        .background(Theme.paper)
        .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
    }

    private func save() {
        let actuals = session.items.map { item -> ExerciseActual in
            if isStrength {
                let sets = strengthSets[item.id] ?? []
                return ExerciseActual(exerciseID: item.exercise.id, occurrenceID: item.occurrenceID, completed: !sets.isEmpty, sets: sets)
            }
            return ExerciseActual(exerciseID: item.exercise.id, occurrenceID: item.occurrenceID, completed: completed.contains(item.id))
        }
        let log = WorkoutLog(session: session, actualMinutes: Int(minutes), effort: effort, actuals: actuals, rawNote: rawNote,
                             summary: "", weightUnit: weightUnit)
        do { try log.validate() } catch {
            validationError = isStrength && setCount == 0 ? String(localized: "Log at least one set before saving.") : error.userMessage
            return
        }
        validationError = nil
        saving = true
        Task {
            _ = await model.saveLog(log)
            saving = false
        }
    }
}
