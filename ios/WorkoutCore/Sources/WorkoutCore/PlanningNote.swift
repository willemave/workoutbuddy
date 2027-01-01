import Foundation
import Translation

/// Keep the editable text separate from the English input used on every subsequent refresh.
public struct PlanningNote: Sendable, Equatable {
    public enum Failure: Error, Equatable {
        case needsDownload, unsupported, tooLong, unavailable
    }

    public let original: String
    public let english: String

    public static func prepare(_ text: String, source: Locale.Language) async throws -> Self {
        try await prepare(text, source: source) { input in
            // A fitness heading disambiguates short notes like “sem saltos” (jumps vs heels).
            let headings = ["es": "Entrenamiento", "fr": "Entraînement", "de": "Training",
                            "it": "Allenamento", "pt": "Treino", "ja": "トレーニング", "ko": "운동"]
            guard let code = source.languageCode?.identifier, let heading = headings[code] else {
                throw Failure.unsupported
            }
            let target = Locale.Language(identifier: "en")
            switch await LanguageAvailability().status(from: source, to: target) {
            case .unsupported: throw Failure.unsupported
            case .supported: throw Failure.needsDownload
            case .installed: break
            @unknown default: throw Failure.unavailable
            }
            guard #available(macOS 26, *) else { throw Failure.unavailable }
            let session = TranslationSession(installedSource: source, target: target)
            do {
                let text = try await session.translate(heading + ": " + input).targetText
                guard let colon = text.firstIndex(of: ":"),
                      ["training", "exercise", "workout"].contains(text[..<colon].lowercased()) else {
                    throw Failure.unavailable
                }
                return String(text[text.index(after: colon)...])
            } catch {
                try Task.checkCancellation()
                throw Failure.unavailable
            }
        }
    }

    static func prepare(_ text: String, source: Locale.Language,
                        translate: (String) async throws -> String) async throws -> Self {
        try Task.checkCancellation()
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard input.count <= 240 else { throw Failure.tooLong }
        if input.isEmpty || source.languageCode == .english {
            return Self(original: input, english: input)
        }
        let output = try await translate(input).trimmingCharacters(in: .whitespacesAndNewlines)
        try Task.checkCancellation()
        guard !output.isEmpty else { throw Failure.unavailable }
        guard output.count <= 240 else { throw Failure.tooLong }
        return Self(original: input, english: output)
    }

    public func apply(to preferences: inout TrainingPreferences) {
        preferences.context = english.isEmpty ? "Balanced" : english
        preferences.originalContext = original == english ? nil : original
    }
}
