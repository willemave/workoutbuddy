import Foundation
import WorkoutCore

/// Localized exercise names, descriptions and cues for the app's language, keyed by canonical ID or exact English text.
/// The catalog, the planner and Head 1 stay English; only what is shown on screen goes through here.
/// Anything missing falls back to English; `tests/test_catalog_localizations.py` checks the files have no gaps.
struct CatalogLocalization: Sendable {
    struct Entry: Codable, Sendable {
        let name: String
        let description: String?
        let aliases: [String]?
    }

    struct File: Codable, Sendable {
        let locale: String
        let exercises: [String: Entry]
        let equipment: [String: String]
        let motionCues: [String: String]
    }

    private let file: File?
    /// Folded localized names and aliases, split into words, with their exercise IDs, for search.
    private let searchTerms: [(term: String, words: [Substring], id: String)]

    static let shared = CatalogLocalization(localization: AppLanguage.identifier, bundle: .main)

    init(localization name: String, bundle: Bundle) {
        let url = bundle.url(forResource: name, withExtension: "json", subdirectory: "CatalogLocalizations")
        guard let url else { self.init(file: nil); return }  // English, or a language without catalog text
        do {
            self.init(file: try JSONDecoder().decode(File.self, from: Data(contentsOf: url)))
        } catch {
            assertionFailure("Unreadable \(name) catalog localization: \(error)")
            self.init(file: nil)
        }
    }

    init(file: File?) {
        self.file = file
        searchTerms = (file?.exercises ?? [:]).flatMap { id, entry in
            ([entry.name] + (entry.aliases ?? [])).map { name in
                let term = Self.fold(name)
                return (term, term.split(whereSeparator: { !$0.isLetter && !$0.isNumber }), id)
            }
        }
    }

    func name(of exercise: Exercise) -> String { file?.exercises[exercise.id]?.name ?? exercise.name }
    func description(of exercise: Exercise) -> String { file?.exercises[exercise.id]?.description ?? exercise.description }
    func equipment(_ canonical: String) -> String { file?.equipment[canonical] ?? canonical }
    /// Saved plans store English cue text, so cues are looked up by it.
    func cue(_ english: String) -> String {
        file?.motionCues[english.trimmingCharacters(in: .whitespacesAndNewlines)] ?? english
    }

    /// IDs whose localized name or alias matches every meaningful word of a spoken query, ignoring case and accents.
    /// Words that match no exercise at all ("busca", "zeig mir") are fillers and are skipped.
    func exerciseIDs(matching query: String) -> Set<String> {
        let words = Self.fold(query).split(whereSeparator: { !$0.isLetter && !$0.isNumber })
        let matches = words.map { word in Set(searchTerms.lazy.filter { Self.matches(word, $0.term, $0.words) }.map(\.id)) }
        let meaningful = matches.filter { !$0.isEmpty }
        guard let first = meaningful.first else { return [] }
        return meaningful.dropFirst().reduce(first) { $0.intersection($1) }
    }

    /// The canonical equipment name a localized label stands for, so "mancuernas" searches like "Mancuerna" (Dumbbells).
    func canonicalEquipment(for query: String) -> String? {
        let folded = Self.fold(query.trimmingCharacters(in: .whitespacesAndNewlines))
        return file?.equipment.first { _, label in
            let term = Self.fold(label)
            return term == folded || Self.sameWord(term, folded)
        }?.key
    }

    /// Substring match, which also covers scripts written without spaces, or a word that shares its stem.
    private static func matches(_ word: Substring, _ term: String, _ termWords: [Substring]) -> Bool {
        term.contains(word) || termWords.contains { sameWord($0, word) }
    }

    /// Words that differ only in an inflected ending, such as sentadilla/sentadillas, manubrio/manubri or Kniebeuge/Kniebeugen.
    private static func sameWord(_ a: some StringProtocol, _ b: some StringProtocol) -> Bool {
        let shared = zip(a, b).prefix { $0 == $1 }.count
        return shared >= max(4, min(a.count, b.count) - 2) && abs(a.count - b.count) <= 2
    }

    private static func fold(_ text: String) -> String {
        text.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
    }
}

extension Exercise {
    /// What screens show; `name` stays English for the planner, Head 1 and saved data.
    var displayName: String { CatalogLocalization.shared.name(of: self) }
    var displayEquipment: [String] { equipment.map(CatalogLocalization.shared.equipment) }
}
