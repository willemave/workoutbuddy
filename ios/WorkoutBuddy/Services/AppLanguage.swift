import Foundation

/// The language the app's screens are shown in: the user's first preferred language that the app is translated into.
/// Dictation listens in it and notes are translated from it, so all three always agree.
enum AppLanguage {
    /// The bundle localization name, such as `pt-BR`; catalog files use the same names.
    static let identifier = Bundle.main.preferredLocalizations.first ?? "en"
    static let current = Locale.Language(identifier: identifier)

    static var isEnglish: Bool { current.languageCode == .english }

    /// The device locale when it speaks the app's language, so regional speech (es-MX, fr-CA, en-GB) is kept.
    static var speechLocale: Locale {
        Locale.current.language.languageCode == current.languageCode ? Locale.current : Locale(identifier: current.maximalIdentifier)
    }
}
