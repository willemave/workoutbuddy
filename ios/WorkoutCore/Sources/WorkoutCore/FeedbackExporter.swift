import Foundation

public enum FeedbackExporter {
    public struct Swap: Sendable {
        public let kind: WorkoutKind
        public let rejected, replacement: String
        public init(kind: WorkoutKind, rejected: String, replacement: String) {
            self.kind = kind
            self.rejected = rejected
            self.replacement = replacement
        }
    }
    private struct Correction: Encodable, Hashable {
        let action, kind, rejected, replacement: String
    }
    private struct Export: Encodable {
        let schemaVersion = 1
        let corrections: [Correction]
    }
    public static func encode(_ swaps: [Swap], excluded: Set<String>, catalog: Set<String>) throws -> Data {
        var seen = Set<Correction>()
        var rows = [Correction]()
        for swap in swaps where swap.rejected != swap.replacement && catalog.contains(swap.rejected)
            && catalog.contains(swap.replacement) && !excluded.contains(swap.replacement) {
            let row = Correction(action: excluded.contains(swap.rejected) ? "exclude" : "swap",
                                 kind: swap.kind.rawValue, rejected: swap.rejected, replacement: swap.replacement)
            if seen.insert(row).inserted { rows.append(row) }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(Export(corrections: rows))
    }
}
