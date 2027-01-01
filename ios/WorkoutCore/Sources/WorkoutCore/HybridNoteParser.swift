import Foundation

enum HybridFormat: String, CaseIterable, Sendable {
    case whole = "balanced strength, rotate accessories"
    case opposing = "opposing press and row"
    case unilateral = "one leg at a time"
    case bilateral = "two-legged lifts"
    case combination = "linked combination lifts"
    case simple = "simple separate lifts"
    case tool = "equipment focus"
    case repeatLast = "repeat last week"
    case upper = "upper body"
    case lower = "lower body"
    case press = "press first"
    case row = "pull first"
    case trunk = "core focus"
    case split = "upper and lower split"
    case aerobic = "balanced intervals"
    case skill = "technical first, simpler finish"
    case easy = "simple low impact throughout"
    case boxing = "boxing punches"
    case kicks = "kickboxing kicks"
    case power = "athletic jumps"
    case original = "original selection"
}

enum HybridScope: String, CaseIterable, Sendable {
    case mixed, strength, interval, steady

    func includes(_ kind: WorkoutKind) -> Bool {
        switch self {
        case .mixed: true
        case .strength: kind == .strength
        case .interval: kind == .hiit
        case .steady: kind == .zone2
        }
    }

    init(_ note: String, scheduled: [SearchDay]) {
        let text = note.lowercased()
        let terms = Set(text.split { !$0.isLetter && !$0.isNumber }.map(String.init))
        let strengthMode = !terms.isDisjoint(with: ["strength", "lifts", "lift", "lifting", "weights", "sets"])
        let intervalWords: Set<String> = ["hiit", "timed", "circuit", "circuits", "interval", "intervals"]
        let interval = !terms.isDisjoint(with: intervalWords)
        // "Hold it steady" is an effort instruction. A cardio preference can coexist
        // with a separate lifting request in the same sentence.
        let steady = text.contains("zone 2") || text.contains("zone two") || text.contains("steady state")
            || text.contains("steady cardio") || text.contains("steady ride") || text.contains("steady day")
            || (terms.contains("steady") && !terms.isDisjoint(with: ["rower", "rowing", "bike", "cycling", "walk", "walking", "jog"]))
        let liftCues = ["pulling", "pushing", "pressing", "presses", "pulls", "rows", "squat", "hinge"]
        let separateLiftClause = text.components(separatedBy: CharacterSet(charactersIn: ",.;!?—–\n")).contains { clause in
            let clauseTerms = Set(clause.split { !$0.isLetter && !$0.isNumber }.map(String.init))
            guard clauseTerms.isDisjoint(with: intervalWords) else { return false }
            return clause.contains("upper body") || clause.contains("lower body")
        }
        let strength = strengthMode || separateLiftClause || (scheduled.isEmpty && !interval && !steady && !terms.isDisjoint(with: liftCues))
        let global = ["all week", "whole week", "every day", "all sessions"].contains(where: text.contains)
        let kinds = Set(scheduled.map(\.kind))
        switch (strength || kinds.contains(.strength), interval || kinds.contains(.hiit),
                steady || kinds.contains(.zone2), global) {
        case (true, false, _, false): self = .strength
        case (false, true, _, false): self = .interval
        case (false, false, true, false): self = .steady
        default: self = .mixed
        }
    }
}

struct HybridScopedIntent: Sendable {
    let directive: CoachingDirective
    let excludedEquipment: Set<String>
    let quiet: Bool
    let omittedExerciseIDs: Set<String>
    let cardioByDay: [String: CoachingDirective.Zone2Style]

    init(
        _ directive: CoachingDirective,
        excluding gear: Set<String> = [],
        quiet: Bool = false,
        actions: Set<String> = [],
        prepIDs: Set<String> = [],
        cardioByDay: [String: CoachingDirective.Zone2Style] = [:]
    ) {
        self.directive = directive
        self.excludedEquipment = gear
        self.quiet = quiet
        self.cardioByDay = cardioByDay
        omittedExerciseIDs = actions.isEmpty ? [] : Set(prepIDs.filter { id in
            actions.contains { ("-" + id + "-").contains("-" + $0 + "-") }
        })
    }

    func sessionConstraints(
        for kind: WorkoutKind,
        effective: CoachingDirective,
        preferences: TrainingPreferences,
        allowedEquipment: Set<String>?,
        sessionEquipment: Set<String>?,
        omitted: Set<String>
    ) -> SessionConstraints? {
        let base = effective.sessionConstraints(for: kind)
        let hasGearNarrowing = !excludedEquipment.isEmpty || allowedEquipment != nil
        var narrowed = base ?? SessionConstraints()
        narrowed.quietWarmup = quiet && kind != .zone2
        if hasGearNarrowing {
            var allowed = base?.allowedEquipment ?? preferences.equipment
            if let allowedEquipment {
                allowed.formIntersection(allowedEquipment)
            }
            allowed.subtract(excludedEquipment)
            narrowed.allowedEquipment = allowed.union(["Bodyweight"])
        }
        narrowed.sessionEquipment = sessionEquipment
        narrowed.excludedExerciseIDs.formUnion(omitted)
        return narrowed.isEmpty ? nil : narrowed
    }
}

struct HybridNoteParser: Sendable {
    static func scoped(
        _ directive: CoachingDirective,
        parts: HybridNoteParser,
        mentions orders: Mentions,
        days: [SearchDay],
        prepIDs: Set<String>,
        ranking: HybridPlanner.Ranking? = nil
    ) -> HybridScopedIntent {
        let actions = orders.excluded
        let lowImpact = directive.lowImpact || parts.quiet || !actions.isDisjoint(with: ["jump", "hop"])
        var avoid = directive.avoid
        if parts.standing { avoid.append(.floorWork) }
        if parts.avoidWristSupport && !avoid.contains(.wristLoading) { avoid.append(.wristLoading) }
        if parts.avoid("lunge", "lunging") { avoid.append(.lunge) }
        let banned = orders.barredTools
        let quiet = ranking != nil && parts.quiet
        let updated = CoachingDirective(
            effort: parts.effort(directive.effort, scoped: ranking != nil),
            focus: directive.focus,
            gear: directive.gear,
            avoid: avoid,
            hiit: lowImpact && directive.hiit == .athletic ? .any : directive.hiit,
            zone2: directive.zone2,
            dayFocus: directive.dayFocus,
            lowImpact: lowImpact,
            preferredEquipment: directive.preferredEquipment.subtracting(banned),
            emphasis: directive.emphasis
        )
        return HybridScopedIntent(
            updated,
            excluding: banned,
            quiet: quiet,
            actions: actions,
            prepIDs: prepIDs,
            cardioByDay: parts.cardioByDay(days)
        )
    }

    let positive: String
    let negative: String
    let positiveWords: Set<String>
    let negativeWords: Set<String>
    let accepted: [String]
    let rejected: [String]
    let scope: HybridScope
    let appointment: SearchDay?
    private let coach: Bool

    // "Nothing except a bench" permits the bench. "Everything except a bench" excludes it.
    private static let inventoryException = #"\b(?:nothing(?: i can use)?|no (?:other )?(?:equipment|gear|tools|weights)"#
        + #"|empty (?:room|gym)|(?:take out|remove|skip|exclude) everything) "#
        + #"(?:except(?: for)?|outside of|apart from|besides|beyond|other than)\b"#

    private static let positiveListBreakers: Set<String> = Set([
        "only", "please", "strength", "hiit", "interval", "intervals", "circuit", "circuits",
        "workout", "workouts", "session", "sessions", "upper", "lower", "boxing", "kickboxing",
        "kicks", "cardio", "steady", "fine", "ok", "okay", "good", "great", "love", "like",
        "prefer", "instead", "bonus", "extra", "more", "less", "easier", "harder", "quiet",
        "gentle", "light", "heavy", "focus", "focused", "day"
    ]).union(CoachingDirective.dayKeywords.values.flatMap { $0 })

    private static func dayNames(_ words: Set<String>) -> Set<String> {
        Set(CoachingDirective.dayKeywords.compactMap { day, terms in words.isDisjoint(with: terms) ? nil : day })
    }

    init(_ input: String, days: [SearchDay], coach: Bool = false) {
        self.coach = coach
        let note = input.lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "'", with: "")
            .replacingOccurrences(of: "-", with: " ")
        // Keep the subject of a restriction separate from the activity that follows.
        // "No jumping while using bands" still permits the bands.
        let instructions = coach ? note
            .replacingOccurrences(of: Self.inventoryException, with: ".use ", options: .regularExpression)
            .replacingOccurrences(of: #"\b(?:in ?place of|swap out)\b"#, with: ".skip ", options: .regularExpression)
            .replacingOccurrences(of: #"\b(?:cant|cannot|can not) wait for\b"#, with: "want", options: .regularExpression)
            .replacingOccurrences(of: #"\b(?:wait|waiting) (?:on|for)\b"#, with: ".without ", options: .regularExpression)
            : note
        let clauses = instructions
            .replacingOccurrences(of: " but it is ", with: " is ")
            .replacingOccurrences(of: #"\b(?:dont|do not) mind\b"#, with: "allow", options: .regularExpression)
            .replacingOccurrences(of: #"\b(?:cant|cannot|can not) wait to\b"#, with: "want to", options: .regularExpression)
            .replacingOccurrences(of: " while ", with: ".")
            .replacingOccurrences(of: #"\b(but )?(leave|take) (it|them) out\b"#, with: "off limits", options: .regularExpression)
            .replacingOccurrences(of: " but ", with: ".")
            .replacingOccurrences(of: #"\b(leave|take) ([\w ]{1,48}?) out\b"#, with: ".skip $2", options: .regularExpression)
            .replacingOccurrences(of: #"\b(leave|take) out\b"#, with: ".skip", options: .regularExpression)
            .replacingOccurrences(of: " instead of ", with: ".not ")
            .replacingOccurrences(of: " rather than ", with: ".not ")
            // A list inherits the verb that introduced it. Only a new instruction
            // ("..., and add ...", "..., can we ...") ends the earlier restriction.
            .replacingOccurrences(
                of: #"(?:,\s*(?:and )?|\band )(?=(?:please )?(?:add|give|include|use|do|try|keep|focus|make|put|lets|can|could|want|i|we|id|allow|bring|with)\b)"#,
                with: ".",
                options: .regularExpression
            )
            .components(separatedBy: CharacterSet(charactersIn: ".;!?—–\n"))
        let stops: Set<String> = [
            "no", "never", "avoid", "avoiding", "without", "dont", "skip", "not", "except",
            "exclude", "cant", "cannot", "nothing", "wont"
        ]
        var accepted = [String]()
        var negated = [String]()
        let withdrawn = [
            "out of action", "out of service", "off limits", "unavailable", "not available",
            "is broken", "can wait", "save for later"
        ]
        for sentence in clauses {
            var withinList = false
            for clause in sentence.split(separator: ",") {
                let words = clause.split { !$0.isLetter && !$0.isNumber }.map(String.init)
                let breaksList = !Set(words).isDisjoint(with: Self.positiveListBreakers)
                // Subjects can precede their negation ("the bench is unavailable"). A later
                // positive clause such as "use the bands" or "dumbbells only" ends list negation.
                if (withinList && !breaksList) || withdrawn.contains(where: clause.contains) {
                    negated.append(words.joined(separator: " "))
                    withinList = true
                } else if let cut = words.firstIndex(where: stops.contains) {
                    accepted.append(words[..<cut].joined(separator: " "))
                    negated.append(words[cut...].joined(separator: " "))
                    withinList = true
                } else {
                    accepted.append(words.joined(separator: " "))
                    withinList = false
                }
            }
        }
        let target = coach ? Self.requestedChanges(in: note) : note
        let names = Self.dayNames(Set(target.split { !$0.isLetter }.map(String.init)))
        let scheduled = days.filter { names.contains($0.day) }
        appointment = names.count == 1 ? scheduled.first : nil
        scope = HybridScope(target, scheduled: scheduled)
        self.accepted = accepted
        rejected = negated
        positive = accepted.joined(separator: " ")
        negative = negated.joined(separator: " ")
        positiveWords = Set(positive.split(separator: " ").map(String.init))
        negativeWords = Set(negative.split(separator: " ").map(String.init))
    }

    private static func requestedChanges(in note: String) -> String {
        // A day mentioned only to keep it unchanged does not extend an effort request.
        let clauses = note.components(separatedBy: CharacterSet(charactersIn: ",.;!?—–\n"))
        let edits = clauses.filter { clause in
            !clause.trimmingCharacters(in: .whitespaces).isEmpty
                && clause.range(of: #"\b(?:unchanged|with the same|as is|as they are)\b"#, options: .regularExpression) == nil
        }
        let target = edits.isEmpty ? note : edits.joined(separator: ". ")
        return target.replacingOccurrences(of: #"\bhigh intensity (?=sessions?\b|days?\b|workouts?\b)"#,
                                           with: "hiit ", options: .regularExpression)
    }

    // Keep named weekdays local to a phrase. A second day after "and" or "then"
    // starts a separate request. Explicit negations were removed before this step.
    private var phrases: [String] {
        accepted.flatMap { clause in
            clause.replacingOccurrences(of: #"\b(?:and|then|followed by)\b"#, with: ".", options: .regularExpression)
                .components(separatedBy: ".")
        }
    }

    func dated(_ days: [SearchDay], kind: WorkoutKind) -> [(String, Set<String>)] {
        phrases.compactMap { clause in
            let words = Set(clause.split(separator: " ").map(String.init))
            let names = Self.dayNames(words)
            guard names.count == 1, let name = names.first,
                  days.contains(where: { $0.day == name && $0.kind == kind }) else { return nil }
            return (name, words)
        }
    }

    private static let cardioWords: [(CoachingDirective.Zone2Style, Set<String>)] = [
        (.bike, ["bike", "cycling", "biking", "airbike"]),
        (.row, ["rower", "row", "rowing"]),
        (.walk, ["walk", "walking", "stroll"]),
        (.jog, ["jog", "jogging"])
    ]
    private static let fanBike: Set<String> = ["air", "airbike", "assault"]

    // All words must be accounted for. Leave exclusions, modifiers, ambiguous
    // alternatives and non-cardio goals on the ordinary intent path.
    func onlyDatedCardio(_ days: [SearchDay]) -> Bool {
        let requests = dated(days, kind: .zone2)
        guard rejected.isEmpty, requests.count > 1, requests.count == phrases.count else { return false }
        let modes = cardioByDay(days)
        guard modes.count == requests.count else { return false }
        let filler: Set<String> = [
            "use", "on", "for", "the", "a", "an", "my", "i", "ill", "do", "try", "this", "please", "give", "me"
        ]
        let vocabulary = filler.union(Self.cardioWords.flatMap { $0.1 })
        return requests.allSatisfy { day, words in
            let allowed = modes[day] == .airBike ? vocabulary.union(Self.fanBike) : vocabulary
            return words.subtracting(CoachingDirective.dayKeywords[day] ?? []).isSubset(of: allowed)
        }
    }

    // This can only change the order of already eligible options.
    func cardioByDay(_ days: [SearchDay]) -> [String: CoachingDirective.Zone2Style] {
        func style(_ words: Set<String>) -> CoachingDirective.Zone2Style? {
            let options = Self.cardioWords.filter { !words.isDisjoint(with: $0.1) }
            guard options.count == 1, let (mode, _) = options.first else { return nil }
            return mode == .bike && !words.isDisjoint(with: Self.fanBike) ? .airBike : mode
        }
        var mapping: [String: CoachingDirective.Zone2Style] = [:]
        for (day, words) in dated(days, kind: .zone2) {
            if let mode = style(words) { mapping[day] = mode }
        }
        // A standing choice applies to unspecific days. Skip clauses about lifting rows.
        for clause in phrases {
            let words = Set(clause.split(separator: " ").map(String.init))
            guard Self.dayNames(words).isEmpty, HybridScope(clause, scheduled: []) == .steady,
                  let mode = style(words) else { continue }
            for day in days where day.kind == .zone2 && mapping[day.day] == nil { mapping[day.day] = mode }
        }
        return mapping
    }

    func has(_ terms: String...) -> Bool {
        terms.contains { positive.hasPrefix($0) || positive.contains(" " + $0) }
    }

    func hasWord(_ terms: String...) -> Bool {
        !positiveWords.isDisjoint(with: terms)
    }

    func avoid(_ terms: String...) -> Bool {
        terms.contains(where: negative.contains)
    }

    func avoidWord(_ terms: String...) -> Bool {
        !negativeWords.isDisjoint(with: terms)
    }

    // Match the longest whole name in each clause. "Close grip push-ups"
    // names the narrow variation, not a second request for regular push-ups.
    struct Mentions: Sendable {
        var ids = Set<String>()
        var unmatched = [String]()
        var extra: Set<String> { Set(unmatched) }
        var excluded = Set<String>()
        var barredTools = Set<String>()
        var needsInference = false
    }

    // Only replace model inference when the whole positive request is understood.
    // Qualifiers, unmatched weekdays and unresolved exclusions still need the full intent pass.
    func literalOrder(_ mentions: Mentions) -> CoachingDirective.Zone2Style? {
        guard !mentions.needsInference else { return nil }
        var extra = mentions.extra.subtracting([
            "a", "an", "the", "my", "i", "me", "for", "please", "in", "with", "to", "and", "into", "it",
            "include", "work", "add", "use", "put", "give", "want", "like", "love", "should", "have",
            "strength", "training", "workout", "lifting", "hiit", "intervals", "circuit",
            "can", "we", "do", "still", "would", "working", "on", "but"
        ])
        if let day = appointment {
            extra.subtract(CoachingDirective.dayKeywords[day.day] ?? [])
            extra.remove("on")
            if day.kind == .zone2 {
                guard mentions.ids.isEmpty else { return nil }
                switch extra {
                case ["bike"]: return .bike
                case ["rower"]: return .row
                case ["air", "bike"]: return .airBike
                default: return nil
                }
            }
        }
        return extra.isEmpty && !mentions.ids.isEmpty ? .any : nil
    }

    enum ToolLimit {
        case only(String)
        case keepOthers(excluding: Set<String>)
    }

    /// Only an explicit tool limit may override a soft preference. “Only dumbbell rows”
    /// names a movement, and “dumbbells only if available” still leaves the choice open.
    func toolLimit(_ mentions: Mentions) -> ToolLimit? {
        for clause in accepted {
            let words = clause.split(separator: " ").prefix { $0 != "for" }
            guard let only = words.firstIndex(of: "only") else { continue }
            let before = words[..<only]
            // "They have the only bench" describes availability. "Seated on chairs only"
            // restricts posture. Neither requires an exclusive equipment list.
            guard before.last != "the" else { continue }
            let after = words.dropFirst(only + 1).drop(while: { ["use", "the", "my"].contains($0) })
            let name = (after.isEmpty ? before : after).joined(separator: " ")
            let tools = EquipmentParser.suggestions(from: name).subtracting(["Bodyweight"])
            guard tools.count == 1, let tool = tools.first else { continue }
            let singular = tool.lowercased().replacingOccurrences(of: "-", with: " ")
            let matches = [singular, singular + "s"].contains {
                name == $0 || (after.isEmpty && name.hasSuffix(" " + $0))
            }
            let prefix = before.dropLast(singular.split(separator: " ").count)
            if after.isEmpty && prefix.last(where: { !["a", "an", "the", "my"].contains($0) }) == "on" { continue }
            if matches { return .only(tool) }
        }
        if !mentions.barredTools.isEmpty && accepted.contains(where: {
            ["keep the rest", "leave the rest", "keep everything else", "leave everything else"].contains($0)
        }) {
            return .keepOthers(excluding: mentions.barredTools)
        }
        return nil
    }

    func mentions(in moves: [String: HybridMovement]) -> Mentions {
        var result = matches(accepted, in: moves)
        if coach && quiet { result.barredTools = ["Air Bike", "Battle Ropes", "Jump Rope", "Slam Ball"] }
        guard !negative.isEmpty else { return result }
        let veto = matches(rejected, in: moves)
        result.excluded = veto.ids.union(skippedActions)
        result.ids.subtract(result.excluded)
        // "Skip kettlebell rows" bars the row. "Skip kettlebells" bars the tool.
        let remainder = veto.unmatched.joined(separator: " ")
        let explicit = EquipmentParser.suggestions(from: remainder)
        let bare = Set(veto.ids.map { $0.replacingOccurrences(of: "-", with: " ").lowercased() })
        result.barredTools.formUnion(explicit
            .union(EquipmentParser.options.filter { bare.contains($0.lowercased()) })
            .subtracting(["Bodyweight", "Mat"]))
        result.needsInference = result.ids.isEmpty || !veto.extra.isSubset(of: [
            "a", "the", "and", "or", "no", "not", "dont", "do", "skip", "avoid", "exclude",
            "want", "please", "floor", "work", "lunging", "squatting", "jumping", "pushups", "pushup"
        ])
        return result
    }

    private func matches(_ clauses: [String], in moves: [String: HybridMovement]) -> Mentions {
        var result = Mentions()
        let limit = moves.keys.lazy.map { $0.split(separator: "-").count }.max() ?? 0
        for clause in clauses {
            let words = clause.split(separator: " ")
            var start = 0
            while start < words.count {
                let last = min(words.count, start + limit)
                var advance = 0
                for end in stride(from: last, through: start + 1, by: -1) {
                    let text = words[start..<end].joined(separator: "-")
                    let forms = [
                        text,
                        text.hasSuffix("s") ? String(text.dropLast()) : "",
                        text.hasSuffix("es") ? String(text.dropLast(2)) : ""
                    ]
                    if let id = forms.first(where: { moves[$0] != nil }) {
                        result.ids.insert(id)
                        advance = end - start
                        break
                    }
                }
                if advance == 0 { result.unmatched.append(String(words[start])) }
                start += max(1, advance)
            }
        }
        return result
    }

    // Exclude complete actions throughout the session. A kickback is not a kick.
    var skippedActions: Set<String> {
        guard !negative.isEmpty else { return [] }
        let variants = [
            ["push-up", "pushup"], ["walkout", "walk-out", "inch-worm", "inchworm"],
            ["kick", "kicks"], ["punch", "punches", "punching"], ["jab"], ["burpee"],
            ["jump", "jumps", "jumping"], ["hop", "hopping"], ["slam", "slams"],
            ["snatch"], ["swing"], ["squat", "squatting"], ["deadlift", "dead-lift"], ["lunge", "lunging"],
            ["plank"], ["bird-dog"], ["hip-thrust"], ["step-up"], ["overhead-press"]
        ]
        let words = " " + negative + " "
        var result = Set<String>()
        for group in variants {
            if group.contains(where: { part in
                let phrase = " " + part.replacingOccurrences(of: "-", with: " ")
                return [" ", "s ", "es ", "ing "].contains { words.contains(phrase + $0) }
            }) {
                result.formUnion(group)
            }
        }
        if result.contains("lunge") { result.insert("split-squat") }
        return result
    }

    // Loading a hand against the floor can be ruled out without naming the joint.
    // Keep this local to a clause so "No jumping. Dumbbells in hand." stays legal.
    var avoidWristSupport: Bool {
        for clause in rejected + accepted {
            let words = Set(clause.split(separator: " ").map(String.init))
            let wrist = !words.isDisjoint(with: ["wrist", "wrists"])
            let hand = !words.isDisjoint(with: ["hand", "hands", "palm", "palms"])
            guard wrist || hand else { continue }
            if words.contains("off") && (clause.contains("off the mat") || clause.contains("off the floor")
                || clause.contains("stay off") || clause.contains("weight off") || clause.contains("pressure off")) {
                return true
            }
            if wrist && (!words.isDisjoint(with: ["unloaded", "spare"]) || clause.contains("need a break")) {
                return true
            }
            let caution = rejected.contains(clause) || clause.contains("steer clear of")
            if caution && (wrist || !words.isDisjoint(with: [
                "weight", "weightbearing", "pressure", "load", "loading", "lean", "leaning",
                "support", "supporting", "balance", "balancing", "pressing", "hold"
            ])) {
                return true
            }
        }
        return false
    }

    var liftGoal: Bool {
        has("strength", "lift", "weights", "sets", "upper", "lower", "back and", "chest", "arms", "pulls",
            "pulling", "press", "pushing", "legs", "glute", "squat", "hinge", "thigh", "core", "abs")
    }

    func effort(_ suggested: CoachingDirective.Effort, scoped: Bool = false) -> CoachingDirective.Effort {
        if !scoped && !liftGoal && (scope == .interval || scope == .steady) {
            // A separate dose request still applies to the week. Keep a workout-specific
            // cue such as "easy on the bike Sunday" from changing lifting volume.
            let independent = accepted.contains { clause in
                let words = Set(clause.split(separator: " ").map(String.init))
                return !words.isDisjoint(with: ["volume", "easier", "easy", "harder", "light", "mellow", "gentle",
                                                "effort", "intensity", "challenging", "challenge"])
                    && Self.dayNames(words).isEmpty && HybridScope(clause, scheduled: []) == .mixed
                    && words.isDisjoint(with: ["bike", "cycling", "rower", "ride", "walk", "cardio", "run"])
            }
            if !independent { return .auto }
        }
        if has("fewer sets", "less volume", "reduce volume", "cut back", "lower volume", "easy flow") {
            return .easier
        }
        // A delegated choice can mention "crank up" as one option. Only a concrete
        // dose request should override the reader's decision to follow history.
        let extraVolume = has("more sets", "increase volume", "add volume", "extra sets", "higher volume")
        if suggested != .easier && (extraVolume || (!scoped && has("crank up", "level up"))) {
            return .harder
        }
        return suggested
    }

    var quiet: Bool {
        has("quiet", "silent", "downstairs", "low noise", "neighbo") || avoid("noise", "loud", "thump", "slam")
    }

    var standing: Bool {
        has("standing only", "stay standing", "on my feet")
            || avoid("mat work", "floor work", "on the floor", "from the floor")
            || (avoidWord("floor") && !avoid("floor press", "floor presses"))
    }
}

struct HybridProfile: Sendable {
    let strength: HybridFormat
    let circuit: HybridFormat
    let splits: [String: HybridFormat]
    let preferred: Set<String>
    let requested: Set<String>
    let plainOrder: Bool
    let targetDay: String?
    let scope: HybridScope
    let singleTool: Bool
    let avoidLunges: Bool
    let avoidNoise: Bool
    let avoidFloor: Bool
    let upperPair: Bool

    func tools(_ kind: WorkoutKind) -> Set<String> {
        switch (scope, kind) {
        case (.strength, .strength), (.mixed, .strength): preferred.subtracting(["Air Bike"])
        case (.interval, .hiit), (.mixed, _): preferred
        default: []
        }
    }

    init(
        parts: HybridNoteParser,
        mentions: HybridNoteParser.Mentions,
        days: [SearchDay],
        directive: CoachingDirective,
        preferences: TrainingPreferences,
        ranking: HybridPlanner.Ranking? = nil
    ) {
        requested = mentions.ids
        plainOrder = parts.literalOrder(mentions) != nil
        targetDay = parts.appointment?.day
        scope = ranking?.scope ?? parts.scope
        preferred = directive.preferredEquipment
            .union(EquipmentParser.suggestions(from: parts.positive).intersection(preferences.equipment))
            .intersection(preferences.equipment)
            .subtracting(["Bodyweight", "Mat", "Rower", "Bike"])
            .subtracting(ranking == nil ? ["Air Bike"] : [])
        singleTool = parts.has("one kettle", "one dumb", "single kettle", "single dumb", "one bell", "single bell",
                               "1 kettle", "1 dumb", "one kb", "one db", "single implement")
        avoidLunges = directive.excludesLunges || parts.avoid("lunge", "lunging")
        avoidNoise = parts.quiet
        avoidFloor = parts.standing

        let repeatRequest = parts.has("familiar", "repeat", "same move", "same exercis", "same from", "consistent routine",
                                      "consistency", "keep the same", "same accessory", "stick with last",
                                      "use last", "unchanged", "same routine")
            || parts.avoid("new move", "variety", "rotation")
        let vary = parts.has("rotate", "vary", "variety", "mix up", "different", "fresh", "change up")

        let push = parts.hasWord("push", "pushing", "press", "presses", "pressing")
            && !parts.has("push me", "push myself", "push harder")
        let pull = parts.hasWord("pull", "pulls", "pulling")
            || (scope != .steady && parts.hasWord("row", "rows")
                && !parts.has("rower", "rowing machine", "steady row", "zone 2"))
        let unilateral = parts.has("one leg", "single leg", "one side", "unilateral", "each leg", "each side")
            || directive.emphasis.contains(.unilateral)
        let paired = parts.has("antagonist", "opposing") || (push && pull)
            || (parts.hasWord("chest") && parts.hasWord("back") && parts.has("pair", "alternate", "straight from", "next to", "superset"))
        let focus = Set(directive.focus)
        let recovery = ranking?.fatigue ?? []
        upperPair = !recovery.contains(.upper) && (parts.has("upper body", "upper strength") || focus.contains(.upper))
        var split = directive.dayFocus.filter { key, _ in
            days.contains { $0.day == key && $0.kind == .strength }
        }.mapValues(Self.format)
        for (day, words) in parts.dated(days, kind: .strength) {
            let upper = !words.isDisjoint(with: ["upper", "arms", "chest", "shoulders", "pecs"])
            let lower = !words.isDisjoint(with: ["lower", "legs", "leg", "glutes", "hamstrings", "thighs", "quads"])
            if upper != lower { split[day] = upper ? .upper : .lower }
        }
        splits = split
        let steadyOnly = !parts.liftGoal && scope == .steady

        // Resolve the most specific cue first. A format applies within its own mode.
        let strengthCues: [(Bool, HybridFormat)] = [
            (!split.isEmpty, .split),
            ((scope == .interval && !parts.liftGoal) || steadyOnly, .whole),
            (repeatRequest, .repeatLast),
            (paired, .opposing),
            (parts.has("bilateral", "both feet", "both legs", "two leg", "both sides together") || parts.avoid("single leg", "unilateral"), .bilateral),
            (unilateral, .unilateral),
            (parts.has("combin", "combo", "link", "multi move", "complex", "same rep", "two in one", "chain lifts"), .combination),
            (parts.has("simple", "separate lifts", "straight sets", "one action", "one movement at a time")
                || parts.avoid("combination", "combo", "complex", "two in one"), .simple),
            (parts.hasWord("arms") && parts.has("shoulder") && !parts.hasWord("pushing", "pulling"), .upper),
            (push && !parts.hasWord("upper"), .press),
            ((pull && !parts.hasWord("upper")) || parts.has("upper back", "lats"), .row),
            (parts.hasWord("upper") || parts.has("above the waist") || directive.emphasis.contains(.armsShoulders), .upper),
            (parts.has("lower body", "below the waist", "legs", "posterior", "glute", "hamstring", "quad", "thigh"), .lower),
            (parts.hasWord("core", "abs", "ab"), .trunk),
            (singleTool || (ranking == nil && !preferred.subtracting(["Battle Ropes", "Jump Rope", "Slam Ball"]).isEmpty), .tool),
            (vary, .whole)
        ]
        let defaultLift = focus.count == 1 ? directive.focus.first.map(Self.format) ?? .whole : .whole
        // The projection describes one format. A named day is more specific, and
        // a region mentioned for recovery isn't a positive request to train it.
        func resting(_ format: HybridFormat) -> Bool {
            switch format {
            case .press, .row, .upper, .opposing: recovery.contains(.upper)
            case .lower: recovery.contains(.lower)
            case .trunk: recovery.contains(.core)
            default: false
            }
        }
        if !split.isEmpty {
            strength = .split
        } else if ranking != nil && !scope.includes(.strength) {
            strength = .whole
        } else {
            strength = ranking?.format(for: .strength)
                ?? strengthCues.first { $0.0 && !resting($0.1) }?.1
                ?? (resting(defaultLift) ? .whole : defaultLift)
        }

        let downshift = parts.has("skill", "technical", "trick", "finish simple", "front load", "simpler at the end",
                                  "up front", "easy finish", "easy moves at the end")
        let circuitCues: [(Bool, HybridFormat)] = [
            (scope == .strength || steadyOnly, .aerobic),
            (repeatRequest, .repeatLast),
            (parts.has("low skill", "low coordination", "easy to follow"), .easy),
            (downshift, .skill),
            (parts.has("simple", "basic", "straightforward", "easy coordination")
                || parts.avoid("complicated", "complex") || avoidNoise, .easy),
            (parts.hasWord("kick", "kicks", "kicking", "kickboxing") || (directive.hiit == .kicks && !parts.avoidWord("kick", "kicks")), .kicks),
            (parts.has("boxing", "punch", "jab", "shadow box", "throw hands")
                || (directive.hiit == .boxing && !parts.avoid("boxing", "punch", "jab")), .boxing),
            (ranking == nil && !preferred.subtracting(["TRX", "Barbell", "Bench", "Pull-up Bar"]).isEmpty, .tool),
            (directive.hiit == .athletic || parts.has("plyo", "jump", "athletic", "explosive", "airtime", "high energy intervals"), .power)
        ]
        if ranking != nil && !scope.includes(.hiit) {
            circuit = .aerobic
        } else {
            circuit = ranking?.format(for: .hiit) ?? circuitCues.first { $0.0 }?.1 ?? .aerobic
        }
    }

    private static func format(_ focus: CoachingDirective.Focus) -> HybridFormat {
        switch focus {
        case .push: .press
        case .pull: .row
        case .upper: .upper
        case .lower: .lower
        case .core: .trunk
        }
    }
}
