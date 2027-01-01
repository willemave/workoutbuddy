import Foundation
import WorkoutCore
import WorkoutPlannerReference

struct Profile: Decodable {
    let id, split: String
    let context: WeeklyContext
    let days: [SearchDay]
    let queries: [String: String]
    let refine: [String: String]?
    let refineIfMissing: [String: String]?
    let preferred, other: [String]
    let alternateWeek: [String]
}
struct Turn: Encodable {
    let profile, split, prompt, answer: String
}
struct Pair: Encodable {
    let profile, split, scope, preferred, other: String
}
actor Recorder: WeeklyDecisionModel {
    let profile: Profile
    var turns = [Turn]()
    init(_ profile: Profile) { self.profile = profile }
    func searchAction(_ prompt: String) throws -> String {
        let object: [String: Any]
        if turns.isEmpty { object = ["search": profile.queries] }
        else if turns.count == 1, let q = profile.refine {
            var refinements = q
            for (day, phrase) in profile.refineIfMissing ?? [:] {
                let result = prompt.components(separatedBy: "\n").first { $0.hasPrefix(day + ": ") } ?? ""
                if result.components(separatedBy: " OR ").first?.localizedCaseInsensitiveContains(phrase) == true {
                    refinements[day] = nil
                }
            }
            object = refinements.isEmpty ? ["finish": true] : ["search": refinements]
        }
        else { object = ["finish": true] }
        let answer = String(decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
        turns.append(Turn(profile: profile.id, split: profile.split, prompt: prompt, answer: answer))
        return answer
    }
    func preferenceScore(_ prompt: String) -> Float { 0 }
}

@main struct WeeklyTraining {
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw WorkoutError.invalidPreferences }
        let cases = URL(fileURLWithPath: CommandLine.arguments[1])
        let out = URL(fileURLWithPath: CommandLine.arguments[2])
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let profiles = try JSONDecoder().decode([Profile].self, from: Data(contentsOf: cases))
        let cards = Dictionary(uniqueKeysWithValues: try ReferenceIndexAssets.cards().map { ($0.id, $0) })
        var turns = [Turn](), pairs = [Pair]()
        for p in profiles {
            let recorder = Recorder(p)
            _ = try await WeeklySelection.choose(context: p.context.rendered, days: p.days, seed: p.id, model: recorder, index: RoutineIndex.shared)
            turns += await recorder.turns
            func resolve(_ ids: [String]) throws -> [RoutineCard] {
                guard ids.count == p.days.count else { throw WorkoutError.invalidProposal }
                return try zip(ids, p.days).map { id, day in
                    guard let card = cards[id], card.kind == day.kind else { throw WorkoutError.invalidProposal }
                    return card
                }
            }
            let winners = try resolve(p.preferred), others = try resolve(p.other)
            for i in p.days.indices where winners[i].id != others[i].id {
                let prompt = { (card: RoutineCard) in WeeklySelection.dayPrompt(context: p.context.rendered, day: p.days[i], card: card) }
                pairs.append(Pair(profile: p.id, split: p.split, scope: "day", preferred: prompt(winners[i]), other: prompt(others[i])))
            }
            pairs.append(Pair(profile: p.id, split: p.split, scope: "week",
                              preferred: WeeklySelection.weekPrompt(context: p.context.rendered, days: p.days, cards: winners),
                              other: WeeklySelection.weekPrompt(context: p.context.rendered, days: p.days, cards: try resolve(p.alternateWeek))))
        }
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        try enc.encode(ReferenceIndexAssets.indexIdentity()).write(to: out.appending(path: "index.json"), options: .atomic)
        try enc.encode(turns).write(to: out.appending(path: "turns.json"), options: .atomic)
        try enc.encode(pairs).write(to: out.appending(path: "pairs.json"), options: .atomic)
        print("\(turns.count) tool actions, \(pairs.count) preference comparisons")
    }
}
