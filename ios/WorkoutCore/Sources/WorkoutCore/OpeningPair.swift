import Foundation

extension WorkoutSession {
    struct OpeningPair: Codable, Equatable, Sendable {
        struct Slot: Codable, Equatable, Sendable {
            let id: String
            let exerciseID: String

            init(_ item: WorkoutItem) {
                id = item.id
                exerciseID = item.exercise.id
            }
        }

        var sessionID: UUID
        let first: Slot
        let second: Slot

        init?(session: WorkoutSession, ranking: HybridPlanner.Ranking?, moves: [String: HybridMovement]) {
            guard let ranking, ranking.flow == .antagonist,
                  ranking.scope.includes(.strength),
                  session.kind == .strength, session.items.count >= 2,
                  let a = moves[session.items[0].exercise.id], let b = moves[session.items[1].exercise.id],
                  (a.press && b.row) || (a.row && b.press) else { return nil }
            sessionID = session.id
            first = Slot(session.items[0])
            second = Slot(session.items[1])
        }

        func matches(_ session: WorkoutSession) -> Bool {
            session.id == sessionID && session.kind == .strength && session.items.count >= 2
                && first == Slot(session.items[0]) && second == Slot(session.items[1])
        }
    }

    mutating func renewIDAfterResize() {
        if openingPair?.matches(self) == false { openingPair = nil }
        id = UUID()
        openingPair?.sessionID = id
    }

    /// A swap can preserve the occurrence ID while replacing the exercise.
    public func strengthOrder(
        at index: Int, logged: [String: [StrengthSet]], skippedIndex: Int?
    ) -> (partner: Int?, following: Int) {
        guard index == 0 || index == 1, openingPair?.matches(self) == true,
              items.prefix(2).allSatisfy({ (1...20).contains($0.prescribedSets ?? 0) }) else { return (nil, index + 1) }
        let other = 1 - index
        let item = items[other]
        // Skipping either move should leave the unfinished sets of its partner available.
        if other != skippedIndex && (logged[item.id]?.count ?? 0) < (item.prescribedSets ?? 0) {
            return (other, other)
        }
        return (nil, 2)
    }
}
