import SwiftUI
import Translation
import WorkoutCore

/// Turns a typed or spoken note into the English the planner reads. When Apple's language pack is missing it shows
/// Apple's download sheet and tries again; on any other failure the draft and current plan stay as they are and the
/// person can retry or say the note was English.
@MainActor @Observable final class NoteTranslation {
    private(set) var failure: PlanningNote.Failure?
    private(set) var isWorking = false
    /// Non-nil while Apple's download sheet should show; `.translationTask` runs whenever it changes.
    fileprivate var download: TranslationSession.Configuration?

    private struct Request {
        let id: Int
        let text: String
        let source: Locale.Language
        var apply: @MainActor (PlanningNote) async -> Void
        /// Apple's sheet already ran for this note, so a second "needs download" is a failure, not another sheet.
        var downloaded = false
        var awaitingDownload = false
    }
    private var request: Request?
    private var lastID = 0
    private var task: Task<Void, Never>?
    private static let english = Locale.Language(identifier: "en")

    /// `apply` runs only if no newer note replaced this one; it should also check its own draft is unchanged.
    func submit(_ text: String, apply: @escaping @MainActor (PlanningNote) async -> Void) {
        start(text, source: AppLanguage.current, apply: apply)
    }

    func retry() {
        guard let request else { return }
        start(request.text, source: request.source, apply: request.apply)
    }

    /// The person wrote in English although the app is in another language.
    func useEnglish() {
        guard let request else { return }
        start(request.text, source: Self.english, apply: request.apply)
    }

    /// The screen is closing while a note is still translating: finish it with `apply`, which must not use the screen's state.
    func finish(detached apply: @escaping @MainActor (PlanningNote) async -> Void) {
        guard isWorking, request?.awaitingDownload == false else { return cancel() }
        request?.apply = apply
    }

    func cancel() {
        task?.cancel()
        task = nil
        request = nil
        isWorking = false
        failure = nil
        download = nil
    }

    private func start(_ text: String, source: Locale.Language, apply: @escaping @MainActor (PlanningNote) async -> Void) {
        lastID += 1
        request = Request(id: lastID, text: text, source: source, apply: apply)
        run()
    }

    private func run() {
        guard let request else { return }
        task?.cancel()
        failure = nil
        isWorking = true
        self.request?.awaitingDownload = false
        task = Task {
            do {
                let note = try await PlanningNote.prepare(request.text, source: request.source)
                guard !Task.isCancelled, let current = self.request, current.id == request.id else { return }
                await current.apply(note)
                if self.request?.id == request.id { isWorking = false }
            } catch PlanningNote.Failure.needsDownload where !request.downloaded {
                guard !Task.isCancelled, self.request?.id == request.id else { return }
                self.request?.awaitingDownload = true
                if download == nil {
                    download = TranslationSession.Configuration(source: request.source, target: Self.english)
                } else {
                    download?.invalidate()
                }
            } catch {
                guard !Task.isCancelled, self.request?.id == request.id else { return }
                isWorking = false
                failure = error as? PlanningNote.Failure ?? .unavailable
            }
        }
    }

    /// Translates again once Apple's download sheet installed the language.
    fileprivate func downloadFinished(installed: Bool) {
        guard request?.awaitingDownload == true else { return }
        if installed {
            request?.downloaded = true
            run()
        } else {
            // Declined, offline or not enough space: the note stays unsaved until the person retries.
            request?.awaitingDownload = false
            isWorking = false
            failure = .needsDownload
        }
    }
}

extension View {
    /// Hosts Apple's language download sheet for `translation`.
    func noteTranslation(_ translation: NoteTranslation) -> some View {
        // Off the main actor because the session may not cross into it.
        translationTask(translation.download) { @concurrent session in
            let installed: Bool
            do {
                try await session.prepareTranslation()
                installed = true
            } catch {
                installed = false
            }
            await translation.downloadFinished(installed: installed)
        }
    }
}

/// What went wrong with the last note, with a way forward. Shows nothing while there is no failure.
struct NoteTranslationIssue: View {
    let translation: NoteTranslation

    var body: some View {
        if let failure = translation.failure {
            VStack(alignment: .leading, spacing: 8) {
                Text(message(failure)).font(Theme.mono(11)).foregroundStyle(Theme.paper)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 16) {
                    if failure != .tooLong {
                        Button("Try again") { translation.retry() }
                            .accessibilityIdentifier("retryNoteTranslation")
                        Button("It's in English") { translation.useEnglish() }
                            .accessibilityIdentifier("noteIsEnglish")
                    }
                }
                .font(Theme.mono(11, bold: true)).foregroundStyle(Theme.orange)
            }
            .accessibilityElement(children: .contain)
        }
    }

    private func message(_ failure: PlanningNote.Failure) -> LocalizedStringKey {
        switch failure {
        case .needsDownload: "WorkoutBuddy plans in English. Download the language on this device to use your note. Nothing changed yet."
        case .unsupported: "This device can't translate your language for planning yet. Nothing changed. If you wrote in English, use it as is."
        case .tooLong: "That note is too long once translated. Shorten it and try again."
        case .unavailable: "Couldn't translate your note on this device. Nothing changed yet."
        }
    }
}
