import SwiftUI
import WorkoutCore

struct LibraryView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @Environment(\.isSplitLayout) private var isSplitLayout
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private struct Search: Equatable {
        let text: String
        let demos: WorkoutDemos

        func results(in catalog: CatalogRepository?, offset: Int = 0) async throws -> [Exercise] {
            guard let catalog else { return [] }
            let overlay = CatalogLocalization.shared
            // A gear label in the app's language searches like its English name.
            if let gear = overlay.canonicalEquipment(for: text) {
                return try await catalog.search(gear, demos: demos, offset: offset)
            }
            let localized = overlay.exerciseIDs(matching: text).intersection(demos.exerciseIDs)
            guard !localized.isEmpty else { return try await catalog.search(text, demos: demos, offset: offset) }
            // Names in the app's language come first, then English names and aliases. Both are paged in full.
            let native = try await catalog.exercises(ids: localized).map(demos.exercise)
                .sorted { $0.displayName.localizedStandardCompare($1.displayName) == .orderedAscending }
            let page = Array(native.dropFirst(offset).prefix(Self.pageSize))
            guard page.count < Self.pageSize else { return page }
            let english = try await catalog.search(text, restrictedTo: demos.exerciseIDs.subtracting(localized),
                                                   limit: Self.pageSize - page.count, offset: max(0, offset - native.count))
            return try page + english.map(demos.exercise)
        }
        static let pageSize = 40
    }

    @State private var query = ""
    @State private var results: [Exercise] = []
    @State private var resultsQuery: Search?
    @State private var searching = true
    @State private var hasMore = true
    @State private var loadingMore = false
    @State private var selectedID: String?
    @FocusState private var searchFocused: Bool

    private var search: Search {
        Search(text: query.trimmingCharacters(in: .whitespacesAndNewlines), demos: model.workoutDemos)
    }

    var body: some View {
        let request = search
        Group {
            if isSplitLayout {
                StageSplit {
                    list(request, inset: 0)
                } trailing: {
                    // The first result shows until a row is tapped. While a new search runs, the last results keep the pane.
                    if let exercise = selection(in: results) {
                        ExerciseDetailView(exercise: exercise, embedded: true).id(exercise.id)
                    }
                }
            } else {
                list(request, inset: 22)
            }
        }
        .nightBoardScreen()
        .toolbar(.hidden, for: .navigationBar)
        .onDisappear { searchFocused = false }
        .task(id: request) {
            searching = true
            defer { if !Task.isCancelled { searching = false } }
            do {
                if !request.text.isEmpty { try await Task.sleep(for: .milliseconds(200)) }
                let found = try await request.results(in: model.catalog)
                try Task.checkCancellation()
                guard search == request else { return }
                resultsQuery = request
                results = found; hasMore = found.count == Search.pageSize
            } catch {
                guard !Task.isCancelled, search == request else { return }
                model.error = error.userMessage
            }
        }
    }

    private func selection(in exercises: [Exercise]) -> Exercise? {
        exercises.first { $0.id == selectedID } ?? exercises.first
    }

    private func list(_ request: Search, inset: CGFloat) -> some View {
        let selectedRowID = selection(in: results)?.id
        return ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                TopRule {
                    Button {
                        searchFocused = false
                        dismiss()
                    } label: {
                        Mono("← Back", size: 12)
                            .fixedSize(horizontal: true, vertical: false)
                            .frame(minWidth: 44, minHeight: 44, alignment: .leading)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Back")
                    .accessibilityIdentifier("libraryBack")
                } trailing: {
                    Mono("\(request.demos.count.formatted()) 3D demos", size: 11)
                        .accessibilityIdentifier("libraryDemoCount")
                }
                .padding(.top, 8)

                Display("Library", size: 52)
                    .padding(.top, 14)

                searchField
                    .padding(.top, 14)

                Rectangle().fill(Theme.rule).frame(height: 3).padding(.top, 16)

                if results.isEmpty && !searching && resultsQuery == request {
                    VStack(alignment: .leading, spacing: 8) {
                        Display("No matches", size: 30, color: Theme.dim)
                        Mono("Try another movement or piece of gear.", size: 11, bold: false, color: Theme.muted)
                    }
                    .padding(.top, 28)
                } else {
                    LazyVStack(spacing: 0) {
                        ForEach(results) { exercise in
                            if isSplitLayout {
                                Button {
                                    searchFocused = false
                                    selectedID = exercise.id
                                } label: { row(exercise, chevron: false) }
                                    .buttonStyle(.plain)
                                    .modifier(RailSelection(selected: exercise.id == selectedRowID))
                                    .accessibilityLabel(([exercise.displayName] + exercise.displayEquipment).joined(separator: ", "))
                                    .accessibilityValue("3D demo")
                                    .accessibilityIdentifier("libraryResult-\(exercise.id)")
                            } else {
                                NavigationLink { ExerciseDetailView(exercise: exercise) } label: { row(exercise, chevron: true) }
                                    .buttonStyle(.plain)
                                    .accessibilityLabel(([exercise.displayName] + exercise.displayEquipment).joined(separator: ", "))
                                    .accessibilityValue("3D demo")
                                    .accessibilityIdentifier("libraryResult-\(exercise.id)")
                            }
                        }
                        if hasMore, !results.isEmpty, resultsQuery == request, !searching {
                            Button {
                                let offset = results.count
                                loadingMore = true
                                Task {
                                    defer { loadingMore = false }
                                    do {
                                        let more = try await request.results(in: model.catalog, offset: offset)
                                        guard search == request, resultsQuery == request, results.count == offset else { return }
                                        results += more; hasMore = more.count == Search.pageSize
                                    } catch {
                                        if search == request { model.error = error.userMessage }
                                    }
                                }
                            } label: {
                                Mono(loadingMore ? "Loading…" : "Load more exercises", size: 11, color: Theme.paper)
                                    .frame(maxWidth: .infinity, minHeight: 44)
                                    .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius).stroke(Theme.border, lineWidth: 1.5))
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .disabled(loadingMore)
                            .padding(.top, 16)
                        }
                    }
                    .padding(.bottom, 28)
                }
            }
            .padding(.horizontal, inset)
            .readableWidth()
        }
        .scrollDismissesKeyboard(.interactively)
        .clipped()
    }

    private func row(_ exercise: Exercise, chevron: Bool) -> some View {
        HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text(exercise.displayName)
                    .font(Theme.display(22))
                    .foregroundStyle(Theme.paper)
                    .multilineTextAlignment(.leading)
                    .textCase(.uppercase)
                Mono(exercise.displayEquipment.joined(separator: " · "), size: 10, bold: false, color: Theme.muted)
            }
            Spacer(minLength: 8)
            if chevron {
                Image(systemName: "chevron.right")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Theme.dim)
                    .accessibilityHidden(true)
            }
        }
        .padding(.vertical, 10)
        .frame(minHeight: 44)
        .contentShape(Rectangle())
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
    }

    private var searchField: some View {
        VoiceField(text: $query, example: String(localized: "Search movements or gear"),
                   mode: .search(SpokenSearch.query, focus: $searchFocused),
                   surface: .stage, identifier: "librarySearch")
            .padding(.leading, 14).padding([.trailing, .vertical], 10)
            .background(Theme.stage)
            .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
            .overlay(
                RoundedRectangle(cornerRadius: Theme.cardRadius)
                    .stroke(searchFocused ? Theme.paper : Theme.border, lineWidth: 1.5)
            )
            .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: searchFocused)
    }
}

struct ExerciseDetailView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @Environment(\.dynamicTypeSize) private var typeSize
    let planContext: PlanExerciseContext?
    @State private var currentExercise: Exercise
    @State private var currentItemID: String?
    @State private var triedExerciseIDs: Set<String>
    @State private var swapHistory: [Exercise] = []
    @State private var canSwap = false
    @State private var swapping = false
    @State private var swapNote: String?
    @State private var saving = false

    /// Shown beside the Library list in the split layout, with no Back button.
    let embedded: Bool

    init(exercise: Exercise, planContext: PlanExerciseContext? = nil, embedded: Bool = false) {
        self.planContext = planContext
        self.embedded = embedded
        _currentExercise = State(initialValue: exercise)
        _currentItemID = State(initialValue: planContext?.itemID)
        _triedExerciseIDs = State(initialValue: [exercise.id])
    }

    private var metaLabel: String {
        let gear = currentExercise.displayEquipment.joined(separator: " · ")
        guard let planContext else { return gear }
        return gear.isEmpty ? planContext.prescriptionLabel : "\(gear) · \(planContext.prescriptionLabel)"
    }

    private var customDescription: String? {
        let trimmed = currentExercise.description.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if trimmed.hasPrefix("\(currentExercise.name) is a ") || trimmed.hasPrefix("\(currentExercise.name) is an ") {
            return nil
        }
        return CatalogLocalization.shared.description(of: currentExercise)
    }

    private var isAvoided: Bool { model.preferences.excludedExerciseIDs.contains(currentExercise.id) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                TopRule {
                    if embedded {
                        Mono("3D demo", size: 12, color: Theme.dim).frame(minHeight: 44)
                    } else {
                        Button { dismiss() } label: {
                            Mono("← Back", size: 12)
                                .fixedSize(horizontal: true, vertical: false)
                                .frame(minWidth: 44, minHeight: 44, alignment: .leading)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Back")
                        .accessibilityIdentifier("detailBack")
                    }
                } trailing: {
                    Mono(
                        planContext?.kind.localizedTitle ?? String(localized: "Library"),
                        size: 11,
                        color: planContext.map { Theme.color(for: $0.kind) } ?? Theme.dim
                    )
                }
                .padding(.top, 8)

                if !metaLabel.isEmpty {
                    Mono(metaLabel, size: 11, bold: false, color: Theme.dim)
                        .padding(.top, 16)
                }

                Text(currentExercise.displayName)
                    .font(Theme.display(46))
                    .foregroundStyle(Theme.paper)
                    .lineLimit(3)
                    .minimumScaleFactor(0.6)
                    .textCase(.uppercase)
                    .padding(.top, 6)
                    .accessibilityIdentifier("exerciseDetailTitle")

                if let motion = model.workoutMotion(for: currentExercise.id) {
                    MotionStage(motion: motion, exercise: currentExercise, chrome: .scrubber, height: 300)
                        .id(currentExercise.id)
                        .padding(.top, 16)
                }

                if let customDescription {
                    Text(customDescription)
                        .font(Theme.mono(13, bold: false))
                        .foregroundStyle(Theme.paper)
                        .padding(.top, 16)
                }

                if let ctx = planContext, canSwap, model.canSwapExercise(sessionID: ctx.sessionID) {
                    Button {
                        guard !swapping, !saving else { return }
                        swapping = true
                        swapNote = nil
                        Task { await swapThisExercise(ctx: ctx) }
                    } label: {
                        HStack {
                            Text(swapping ? "Swapping…" : "Swap this exercise")
                                .font(Theme.display(20, relativeTo: .title3))
                                .multilineTextAlignment(.leading)
                                .textCase(.uppercase)
                            Spacer()
                            Image(systemName: "arrow.triangle.2.circlepath")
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
                    .disabled(swapping || saving)
                    .opacity(swapping || saving ? 0.5 : 1)
                    .padding(.top, 20)
                    .accessibilityIdentifier("swapSingleExercise")

                    if let previous = swapHistory.last {
                        let undoButton = Button {
                            guard !swapping, !saving else { return }
                            swapping = true
                            swapNote = nil
                            Task { await undoSwap(ctx: ctx, to: previous) }
                        } label: {
                            Mono("Undo", size: 11, color: Theme.paper)
                                .underline()
                                .fixedSize(horizontal: true, vertical: false)
                                .frame(minWidth: 44, minHeight: 44, alignment: .leading)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(swapping || saving)
                        .accessibilityIdentifier("undoExerciseSwap")
                        if typeSize.isAccessibilitySize {
                            VStack(alignment: .leading, spacing: 2) {
                                Mono("Swapped from \(previous.displayName)", size: 11, bold: false, color: Theme.dim)
                                undoButton
                            }
                            .padding(.top, 6)
                        } else {
                            HStack(alignment: .center, spacing: 8) {
                                Mono("Swapped from \(previous.displayName)", size: 11, bold: false, color: Theme.dim)
                                    .lineLimit(2)
                                Mono("·", size: 11, bold: false, color: Theme.muted)
                                    .accessibilityHidden(true)
                                undoButton
                            }
                            .padding(.top, 4)
                        }
                    }
                    if let swapNote {
                        Mono(swapNote, size: 11, bold: false, color: Theme.dim)
                            .padding(.top, 10)
                    }
                }

                Button {
                    guard !saving, !swapping else { return }
                    saving = true
                    swapHistory.removeAll()
                    var prefs = model.preferences
                    if prefs.excludedExerciseIDs.contains(currentExercise.id) { prefs.excludedExerciseIDs.remove(currentExercise.id) }
                    else { prefs.excludedExerciseIDs.insert(currentExercise.id) }
                    Task {
                        defer { saving = false }
                        _ = await model.savePreferences(prefs)
                    }
                } label: {
                    Mono(isAvoided ? "Show this exercise again" : "Don't show me this again", size: 11, bold: false, color: Theme.dim)
                        .underline()
                        .frame(minHeight: 44, alignment: .leading)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(saving || swapping)
                .opacity(saving || swapping ? 0.5 : 1)
                .padding(.top, 10)
                .accessibilityIdentifier("avoidExercise")
            }
            .padding(.horizontal, embedded ? 0 : 22)
            .padding(.bottom, 28)
            .readableWidth()
        }
        .clipped()
        .nightBoardScreen()
        .toolbar(.hidden, for: .navigationBar)
        .task {
            if let ctx = planContext {
                canSwap = await model.isUnstartedDraft(sessionID: ctx.sessionID)
            }
        }
    }

    private func swapThisExercise(ctx: PlanExerciseContext) async {
        defer { swapping = false }
        guard let itemID = currentItemID else { return }
        let previous = currentExercise
        switch await model.swapExercise(sessionID: ctx.sessionID, itemID: itemID,
                                        anchorExerciseID: ctx.exercise.id, avoiding: triedExerciseIDs) {
        case .swapped(let exercise, let updatedItemID):
            if triedExerciseIDs.contains(exercise.id) {
                triedExerciseIDs = [previous.id, exercise.id]
            } else {
                triedExerciseIDs.insert(exercise.id)
            }
            if exercise.id == ctx.exercise.id {
                swapHistory.removeAll()
            } else if swapHistory.last?.id == exercise.id {
                swapHistory.removeLast()
            } else {
                swapHistory.append(previous)
            }
            currentExercise = exercise
            currentItemID = updatedItemID
        case .noAlternative:
            swapNote = String(localized: "No other matching exercise available for your current gear.")
        case .unavailable:
            canSwap = await model.isUnstartedDraft(sessionID: ctx.sessionID)
        case .failed:
            break
        }
    }

    private func undoSwap(ctx: PlanExerciseContext, to previous: Exercise) async {
        defer { swapping = false }
        guard let itemID = currentItemID else { return }
        switch await model.restoreExercise(sessionID: ctx.sessionID, itemID: itemID, to: previous) {
        case .swapped(let exercise, let updatedItemID):
            if !swapHistory.isEmpty { swapHistory.removeLast() }
            currentExercise = exercise
            currentItemID = updatedItemID
        case .unavailable:
            canSwap = await model.isUnstartedDraft(sessionID: ctx.sessionID)
        case .noAlternative, .failed:
            break
        }
    }
}
