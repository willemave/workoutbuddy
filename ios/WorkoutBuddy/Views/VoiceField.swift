import SwiftUI

/// A text value filled by speaking (`.note`) or by keyboard and speaking together (`.search`).
/// Tap the mic, talk, and it stops after a pause or a second tap.
struct VoiceField: View {
    enum Surface {
        case paper, stage, form
        var text: Color { self == .paper ? Theme.ink : Theme.paper }
        var quiet: Color { self == .paper ? Theme.ink.opacity(0.65) : Theme.dim }
    }
    enum Mode {
        /// Each take adds to the text. Undo removes the last take.
        case note(limit: Int)
        /// Keyboard search alongside voice dictation. Each voice take replaces the text with search terms.
        case search((String) -> String, focus: FocusState<Bool>.Binding)
    }

    @Binding var text: String
    let example: String
    let mode: Mode
    var surface = Surface.paper
    let identifier: String
    /// Runs when a take ends, search is submitted, or the text is undone or cleared, not on every keystroke.
    var onCommit: () -> Void = {}

    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var dictation = VoiceDictation()
    @State private var earlier: [String] = []

    private var searchFocus: FocusState<Bool>.Binding? {
        if case .search(_, let focus) = mode { focus } else { nil }
    }
    private var isSearch: Bool { searchFocus != nil }

    var body: some View {
        HStack(alignment: .center, spacing: isSearch ? 8 : 14) {
            VStack(alignment: .leading, spacing: isSearch ? 4 : 6) {
                if let focus = searchFocus {
                    searchInput(focus: focus)
                } else {
                    Text(text.isEmpty ? example : text)
                        .font(Theme.mono(14)).foregroundStyle(text.isEmpty ? surface.quiet : surface.text)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .accessibilityLabel(text.isEmpty ? String(localized: "Empty. For example: \(example)") : text)
                        .accessibilityIdentifier(identifier)
                }
                if let status { Mono(status, size: 10, color: surface.quiet) }
                action
            }
            micButton
        }
        .animation(reduceMotion ? nil : .easeOut(duration: 0.2), value: dictation.state)
        .sensoryFeedback(.impact(weight: .medium), trigger: dictation.isActive)
        .onDisappear { dictation.cancel() }
        // The audio background mode would otherwise keep the microphone on.
        .onChange(of: scenePhase) { _, phase in if phase == .background { dictation.cancel() } }
        .onChange(of: searchFocus?.wrappedValue ?? false) { _, focused in
            if focused, dictation.state != .idle { dictation.cancel() }
        }
    }

    private func searchInput(focus: FocusState<Bool>.Binding) -> some View {
        HStack(spacing: 2) {
            HStack(spacing: 8) {
                if !typeSize.isAccessibilitySize {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(focus.wrappedValue ? surface.text : surface.quiet)
                        .accessibilityHidden(true)
                        .onTapGesture { focus.wrappedValue = true }
                }
                TextField(text: $text, prompt: Text(example).foregroundStyle(surface.quiet)) {
                    Text(example)
                }
                .font(Theme.mono(14))
                .foregroundStyle(surface.text)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .submitLabel(.search)
                .focused(focus)
                .onSubmit {
                    focus.wrappedValue = false
                    onCommit()
                }
                .accessibilityIdentifier(identifier)
                .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                .background {
                    Color.clear
                        .contentShape(Rectangle())
                        .onTapGesture { focus.wrappedValue = true }
                }
            }
            if !text.isEmpty, !dictation.isActive {
                Button {
                    text = ""
                    onCommit()
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 17))
                        .foregroundStyle(surface.quiet)
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Clear search")
                .accessibilityIdentifier("\(identifier)-clear")
            }
        }
    }

    private var status: String? {
        switch dictation.state {
        case .idle: nil
        case .preparing: String(localized: "Getting voice ready…")
        case .listening: String(localized: "Listening…")
        case .finishing: String(localized: "Finishing…")
        case .failed(let problem): problem.message
        }
    }

    @ViewBuilder private var action: some View {
        if dictation.state == .failed(.microphoneOff) {
            smallButton("Open Settings", id: "openSettings") {
                if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
            }
        } else if !isSearch, !text.isEmpty, !dictation.isActive {
            if let previous = earlier.last {
                smallButton("Undo", id: "undo") { text = previous; earlier.removeLast(); onCommit() }
            } else {
                smallButton("Clear", id: "clear") { text = ""; onCommit() }
            }
        }
    }

    private func smallButton(_ title: LocalizedStringKey, id: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Mono(title, size: 11, color: surface.text).underline()
                .frame(minWidth: 44, minHeight: 44, alignment: .leading).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityIdentifier("\(identifier)-\(id)")
    }

    private var micButton: some View {
        Button {
            searchFocus?.wrappedValue = false
            dictation.isActive ? dictation.stop() : listen()
        } label: {
            ZStack {
                Circle().fill(dictation.isActive ? Theme.orange : surface == .paper ? Theme.ink : Theme.paper)
                switch dictation.state {
                case .preparing, .finishing: ProgressView().tint(Theme.stage)
                case .listening:
                    Image(systemName: "stop.fill").font(.system(size: 20, weight: .bold)).foregroundStyle(Theme.stage)
                case .idle, .failed:
                    Image(systemName: "mic.fill").font(.system(size: 22, weight: .bold))
                        .foregroundStyle(surface == .paper ? Theme.paper : Theme.ink)
                }
            }
            .frame(width: 56, height: 56)
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .disabled(dictation.state == .finishing)
        .accessibilityLabel(dictation.isActive ? "Stop listening" : isSearch ? "Search by voice" : "Speak")
        .accessibilityIdentifier("\(identifier)-mic")
    }

    private func listen() {
        let base = text
        dictation.start(punctuated: !isSearch, pause: isSearch ? .seconds(1.5) : .seconds(3)) { heard in
            switch mode {
            case .search(let terms, _): text = terms(heard)
            case .note(let limit):
                text = String([base, heard].filter { !$0.isEmpty }.joined(separator: " ").prefix(limit))
                if text.count == limit { dictation.stop() }
            }
        } onFinish: {
            guard text != base else { return }
            if !isSearch { earlier.append(base) }
            onCommit()
        }
    }
}
