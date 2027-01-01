import CryptoKit
import Foundation

public struct WeeklyExerciseHit: Codable, Sendable {
    public let id, title: String
    public let gear: [String]
    public var highImpact: Bool? = nil
    public var exclusionTags: Set<String>? = nil
}
public struct WeeklyCorpusCandidates: Codable, Sendable {
    public let cards: [RoutineCard]
    public let exercises: [WeeklyExerciseHit]
    public let cardScores: [Double]?
    public init(cards: [RoutineCard], exercises: [WeeklyExerciseHit], cardScores: [Double]? = nil) {
        self.cards = cards
        self.exercises = exercises
        self.cardScores = cardScores
    }
    public func rank(query: String, day: SearchDay, context: String, model: any WeeklyDecisionModel,
                     available: Set<String>?, limit: Int,
                     hiitWorkSeconds: Int = TrainingPreferences.defaultHIITWorkSeconds,
                     hiitRestSeconds: Int = TrainingPreferences.defaultHIITRestSeconds) async throws -> (hits: [(RoutineCard, Double)], raw: [String],
                         assembled: RoutineCard?, assemblyScore: Float?, sourceScore: Float?) {
        let exercises = self.exercises
        var entries: [(card: RoutineCard, score: Double)] =
            (cardScores?.count == cards.count)
            ? zip(cards, cardScores ?? []).map { ($0, $1) }
            : cards.enumerated().map { ($0.element, 1.0 / Double(1 + $0.offset)) }
        guard exercises.allSatisfy({ available?.contains($0.id) ?? true }),
              entries.allSatisfy({ !$0.card.moves.isEmpty && $0.card.moves.allSatisfy { available?.contains($0.id) ?? true } })
        else { throw WorkoutError.invalidProposal }

        let count = day.kind == .zone2 ? 1 : min(exercises.count, WorkoutAgent.stationCount(day.kind, minutes: day.minutes), WorkoutAgent.maxMoveCount(kind: day.kind, minutes: day.minutes,
                                                                              hiitWorkSeconds: hiitWorkSeconds, hiitRestSeconds: hiitRestSeconds))
        var raw: [String] = []
        var assembled: RoutineCard?
        // Only assemble a fallback when retrieval returned zero real cards.
        if entries.isEmpty, count > 0, exercises.count >= count {
            let menu = exercises.enumerated().map { "\($0.offset) | \($0.element.title) | \($0.element.gear.joined(separator: ", "))" }.joined(separator: "\n")
            let prompt = """
            \(context)
            Assemble \(day.day)'s \(day.minutes)-minute \(day.kind.rawValue) workout. Your search: \(query).
            Select exactly \(count) distinct numbered movement(s) in the order the user should do them.
            For steady cardio select one sustained activity. For circuits make the movements complementary.
            \(menu)
            Return only a JSON array of \(count) integer indices.
            """
            for attempt in 0..<2 {
                let answer: String
                do { answer = try await model.searchAction(prompt + (attempt == 1 ? "\nRetry. Answer with indices only." : "")) }
                catch WorkoutError.modelTimedOut { raw.append("TIMEOUT"); continue }
                raw.append(answer)
                guard let p = try? WorkoutProposal.parse(answer, candidateCount: exercises.count, requiredCount: count) else { continue }
                let chosen = p.choices.map { exercises[$0] }
                let key = ([day.kind.rawValue] + chosen.map(\.id)).joined(separator: "|")
                let id = SHA256.hash(data: Data(key.utf8)).prefix(10).map { String(format: "%02x", $0) }.joined()
                let title = chosen.count == 1 ? chosen[0].title : chosen.prefix(2).map(\.title).joined(separator: " + ")
                assembled = RoutineCard(id: "assembled-" + id, title: title, kind: day.kind,
                    gear: Set(chosen.flatMap(\.gear)).sorted(), minutes: day.minutes, source: "assembled",
                    moves: chosen.map { .init(id: $0.id, label: $0.title) })
                break
            }
        }
        if let assembled {
            entries.insert((assembled, 1.0), at: 0)
        }
        return (Array(entries.prefix(limit).map { ($0.card, $0.score) }), raw, assembled, nil, nil)
    }
}
