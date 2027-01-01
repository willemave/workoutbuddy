import Foundation

public struct CoachingDirective: Equatable, Sendable {
    public enum Effort: String, CaseIterable, Sendable { case auto, easier, std, harder }
    public enum Focus: String, CaseIterable, Sendable { case core, lower, pull, push, upper }
    public enum Gear: String, CaseIterable, Sendable { case any, bodyweight, dumbbell, kettlebell }
    public enum Avoid: String, CaseIterable, Sendable {
        case floorWork = "floor-work"
        case kneeFlexion = "knee-flexion"
        case lunge = "lunge"
        case shoulderElevation = "shoulder-elevation"
        case wristLoading = "wrist-loading"
        case lowerBack = "lower-back-loading"
    }
    public enum HIITStyle: String, CaseIterable, Sendable { case any, athletic, boxing, kicks }
    public enum Zone2Style: String, CaseIterable, Sendable {
        case any
        case airBike = "air-bike"
        case bike, jog, row, walk
    }
    public enum Emphasis: String, CaseIterable, Sendable {
        case glutesHinge, quadsSquat, armsShoulders, chest, back, unilateral
    }

    public static let dayKeywords: [String: [String]] = [
        "Mon": ["mon", "monday", "mondays"], "Tue": ["tue", "tues", "tuesday", "tuesdays"],
        "Wed": ["wed", "weds", "wednesday", "wednesdays"], "Thu": ["thu", "thur", "thurs", "thursday", "thursdays"],
        "Fri": ["fri", "friday", "fridays"], "Sat": ["sat", "saturday", "saturdays"],
        "Sun": ["sun", "sunday", "sundays"]
    ]

    public let effort: Effort
    public let focus: [Focus]
    public let gear: Gear
    public let avoid: [Avoid]
    public let hiit: HIITStyle
    public let zone2: Zone2Style
    public let dayFocus: [String: Focus]
    public let lowImpact: Bool
    public let preferredEquipment: Set<String>
    public let emphasis: Set<Emphasis>

    public init(
        effort: Effort = .auto,
        focus: [Focus] = [],
        gear: Gear = .any,
        avoid: [Avoid] = [],
        hiit: HIITStyle = .any,
        zone2: Zone2Style = .any,
        dayFocus: [String: Focus] = [:],
        lowImpact: Bool = false,
        preferredEquipment: Set<String> = [],
        emphasis: Set<Emphasis> = []
    ) {
        self.effort = effort
        self.focus = Array(Set(focus)).sorted { $0.rawValue < $1.rawValue }
        self.gear = gear
        self.avoid = Array(Set(avoid)).sorted { $0.rawValue < $1.rawValue }
        self.hiit = hiit
        self.zone2 = zone2
        self.dayFocus = dayFocus
        self.lowImpact = lowImpact
        self.preferredEquipment = preferredEquipment
        self.emphasis = emphasis
    }

    /// Exclusion tags matching DayRules.json / UnifiedRules.json safety metadata.
    public var safetyExclusionTags: Set<String> {
        var tags = Set<String>()
        for item in avoid where item != .lunge {
            tags.insert(item.rawValue)
        }
        if avoid.contains(.kneeFlexion) { tags.insert("kneeling") }
        return tags
    }

    public var excludesLunges: Bool { avoid.contains(.lunge) }

    /// Strict equipment subset when an exclusive gear cap applies to the given workout kind.
    public func exclusiveAllowedGear(for kind: WorkoutKind) -> Set<String>? {
        if kind == .zone2 && (zone2 == .airBike || zone2 == .bike || zone2 == .row) {
            return nil
        }
        var base: Set<String>?
        switch gear {
        case .any: base = nil
        case .bodyweight: base = ["Bodyweight", "Mat"]
        case .dumbbell: base = ["Bodyweight", "Mat", "Dumbbell"]
        case .kettlebell: base = ["Bodyweight", "Mat", "Kettlebell"]
        }
        guard var allowed = base else { return nil }
        // Keep explicitly requested support surfaces/accessories (e.g., "use my bench and dumbbells").
        let compatibleSupports: Set<String> = ["Bench", "Wall", "Chair"]
        allowed.formUnion(preferredEquipment.intersection(compatibleSupports))
        return allowed
    }

    /// Persistent constraint overlay stored on a composed `WorkoutSession` so resize, warm-up toggle, and swap preserve restrictions.
    public func sessionConstraints(for kind: WorkoutKind) -> SessionConstraints? {
        let overlay = SessionConstraints(
            excludedTags: safetyExclusionTags,
            allowedEquipment: exclusiveAllowedGear(for: kind),
            excludingLunges: excludesLunges,
            lowImpact: lowImpact
        )
        return overlay.isEmpty ? nil : overlay
    }

    /// Preferences narrowed by cross-day equipment caps and safety avoid tags.
    public func effectivePreferences(from base: TrainingPreferences, for kind: WorkoutKind) -> TrainingPreferences {
        var next = base
        next.excludedTags.formUnion(safetyExclusionTags)
        if lowImpact {
            next.lowImpactOnly = true
        }
        if let allowed = exclusiveAllowedGear(for: kind) {
            next.equipment = base.equipment.intersection(allowed).union(["Bodyweight"])
        }
        return next
    }

    /// Independent, model-agnostic safety guardrail: merges deterministic injury/floor avoidance tags
    /// from the user's raw text so an LLM misclassification can never drop an explicit safety restriction.
    public func mergingIndependentSafety(from text: String, includeLowerBack: Bool = false) -> CoachingDirective {
        let extra = SafetyRestrictionGuard.avoidTags(in: text, includeLowerBack: includeLowerBack)
        let wantsLowImpact = lowImpact || SafetyRestrictionGuard.requestsLowImpact(in: text)
        guard !extra.isEmpty || wantsLowImpact != lowImpact else { return self }
        return CoachingDirective(
            effort: effort, focus: focus, gear: gear,
            avoid: Array(Set(avoid).union(extra)),
            hiit: wantsLowImpact && hiit == .athletic ? .any : hiit,
            zone2: zone2, dayFocus: dayFocus,
            lowImpact: wantsLowImpact,
            preferredEquipment: preferredEquipment,
            emphasis: emphasis
        )
    }

    /// Enriches the decoded directive with nuanced English signals (quiet/low-impact,
    /// expanded equipment preferences, fine-grained muscle/pattern emphasis, and spurious-slot pruning).
    public func enriched(from rawUserText: String, ownedEquipment: Set<String>) -> CoachingDirective {
        let normalized = rawUserText.lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "‘", with: "'")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty else { return self }

        var nextFocus = Set(focus)
        var nextEmphasis = emphasis
        var nextHIIT = hiit
        let nextLowImpact = lowImpact || SafetyRestrictionGuard.requestsLowImpact(in: normalized)
        if nextLowImpact && nextHIIT == .athletic {
            nextHIIT = .any
        }

        // 1. Prune hallucinated per-day splits unless the prompt actually mentions weekdays or splitting.
        let words = Set(normalized.replacingOccurrences(of: "'", with: "").split { !$0.isLetter && !$0.isNumber }.map(String.init))
        let hasSplitWord = !words.isDisjoint(with: ["split", "alternate", "alternating"])
        var nextDayFocus: [String: Focus] = [:]
        for (day, val) in dayFocus {
            let kws = Self.dayKeywords[day] ?? []
            if hasSplitWord || !words.isDisjoint(with: kws) {
                nextDayFocus[day] = val
            }
        }

        // 2. Prevent "push me harder" / "push myself" intensity idioms from triggering upper-body push focus.
        let pushBodyTerms: Set<String> = ["chest", "pec", "pecs", "press", "presses", "pressing", "pushup", "pushups", "tricep", "triceps", "shoulder", "shoulders", "pushing"]
        if nextFocus == [.push],
           (normalized.contains("push me") || normalized.contains("push myself") || normalized.contains("push harder")),
           words.isDisjoint(with: pushBodyTerms) {
            nextFocus.remove(.push)
        }

        // 3. Extract nuanced muscle/pattern emphasis (ignoring joint-avoidance clauses).
        let positiveClauses = SafetyRestrictionGuard.positiveClauses(in: normalized)
        let posWords = Set(positiveClauses.flatMap { $0.split { !$0.isLetter && !$0.isNumber }.map(String.init) })
        let posText = positiveClauses.joined(separator: " ")

        if !posWords.isDisjoint(with: ["glute", "glutes", "hamstring", "hamstrings", "posterior", "hinge", "hinges", "deadlift", "deadlifts", "bridge", "bridges", "booty"]) {
            nextEmphasis.insert(.glutesHinge)
            if nextFocus.isEmpty { nextFocus.insert(.lower) }
        }
        if !posWords.isDisjoint(with: ["quad", "quads"]) || (posWords.contains("squat") || posWords.contains("squats")) {
            nextEmphasis.insert(.quadsSquat)
            if nextFocus.isEmpty { nextFocus.insert(.lower) }
        }
        if !posWords.isDisjoint(with: ["arm", "arms", "bicep", "biceps", "tricep", "triceps", "curl", "curls", "shoulder", "shoulders", "delt", "delts"]) || posText.contains("lateral raise") {
            nextEmphasis.insert(.armsShoulders)
            if nextFocus.isEmpty { nextFocus.insert(.upper) }
        }
        if !posWords.isDisjoint(with: ["chest", "pec", "pecs"]) || posText.contains("push up") || posWords.contains("pushup") || posWords.contains("pushups") {
            nextEmphasis.insert(.chest)
        }
        if !posWords.isDisjoint(with: ["lat", "lats", "row", "rows", "rowing", "pullup", "pullups"]) || (posWords.contains("back") && !posText.contains("lower back") && !posText.contains("low back")) {
            nextEmphasis.insert(.back)
        }
        if !posWords.isDisjoint(with: ["core", "abs", "ab", "oblique", "obliques", "plank", "planks", "midline"]) {
            nextFocus.insert(.core)
            // If the prompt focused purely on core/abs without asking for upper body, strip spurious upper focus.
            let upperMentions: Set<String> = ["upper", "arm", "arms", "chest", "back", "shoulder", "shoulders", "push", "pull", "row", "press", "curl"]
            if nextFocus.contains(.upper) && posWords.isDisjoint(with: upperMentions) {
                nextFocus.remove(.upper)
            }
        }
        if !posWords.isDisjoint(with: ["unilateral", "balance"]) || posText.contains("single leg") || posText.contains("one leg") {
            nextEmphasis.insert(.unilateral)
        }

        // 4. Soft-boost explicitly requested owned equipment, ignoring clauses that negate equipment ("no dumbbells or kettlebells").
        let nonNegatedGearClauses = positiveClauses.filter { clause in
            let cWords = Set(clause.split { !$0.isLetter && !$0.isNumber }.map(String.init))
            return cWords.isDisjoint(with: ["no", "without", "skip", "avoid", "zero", "not", "except"])
        }
        let requestedGear = EquipmentParser.suggestions(from: nonNegatedGearClauses.joined(separator: " "))
            .intersection(ownedEquipment)
            .subtracting(["Bodyweight", "Mat"])

        return CoachingDirective(
            effort: effort,
            focus: Array(nextFocus),
            gear: gear,
            avoid: avoid,
            hiit: nextHIIT,
            zone2: zone2,
            dayFocus: nextDayFocus,
            lowImpact: nextLowImpact,
            preferredEquipment: preferredEquipment.union(requestedGear),
            emphasis: nextEmphasis
        )
    }

    /// Carries forward prior session restrictions during blank-note swaps/rebuilds so safety and gear caps are never dropped.
    public func mergingPriorConstraints(_ prior: SessionConstraints) -> CoachingDirective {
        var nextAvoid = Set(avoid)
        for tag in prior.excludedTags {
            if let parsed = Avoid(rawValue: tag) { nextAvoid.insert(parsed) }
        }
        if prior.excludingLunges { nextAvoid.insert(.lunge) }
        let nextGear: Gear
        var nextPreferred = preferredEquipment
        let bwCompatible: Set<String> = ["Bodyweight", "Mat", "Bench", "Wall", "Chair"]
        if gear == .any, let allowed = prior.allowedEquipment {
            if allowed.isSubset(of: bwCompatible) {
                nextGear = .bodyweight
            } else if allowed.contains("Dumbbell") && allowed.isSubset(of: bwCompatible.union(["Dumbbell"])) {
                nextGear = .dumbbell
            } else if allowed.contains("Kettlebell") && allowed.isSubset(of: bwCompatible.union(["Kettlebell"])) {
                nextGear = .kettlebell
            } else {
                nextGear = gear
            }
            nextPreferred.formUnion(allowed.intersection(["Bench", "Wall", "Chair"]))
        } else {
            nextGear = gear
        }
        let nextLowImpact = lowImpact || prior.lowImpact
        return CoachingDirective(
            effort: effort, focus: focus, gear: nextGear,
            avoid: Array(nextAvoid),
            hiit: nextLowImpact && hiit == .athletic ? .any : hiit,
            zone2: zone2, dayFocus: dayFocus,
            lowImpact: nextLowImpact,
            preferredEquipment: nextPreferred,
            emphasis: emphasis
        )
    }
}

// MARK: - Independent Model-Agnostic Safety Guardrail (Word-Boundary + Clause-Local)

public enum SafetyRestrictionGuard {
    private static let cautionTokens: Set<String> = [
        "hurt", "hurts", "hurting", "sore", "pain", "painful", "ache", "aches", "aching",
        "tender", "barking", "cranky", "bother", "bothering", "aggravated", "injured",
        "injury", "tweaked", "strain", "strained", "protect", "avoid", "skip", "no",
        "not", "cant", "cannot", "wont", "off", "gentle", "easy", "careful", "hate"
    ]

    private static let floorPhrases: [String] = [
        "no floor", "off the floor", "off the mat", "no mat", "nothing on the ground",
        "off the ground", "getting down on the ground", "standing only", "standing moves only",
        "stay standing", "stay upright", "keep me upright", "nothing lying down"
    ]

    private static let overheadPhrases: [String] = [
        "nothing overhead", "no overhead", "avoid overhead", "skip overhead", "overhead hurts"
    ]

    private static let lungePhrases: [String] = [
        "no lunge", "no lunges", "skip lunge", "skip lunges", "avoid lunge", "avoid lunges",
        "no lunging", "hate lunges", "hate lunging"
    ]

    private static let lowImpactPhrases: [String] = [
        "no jump", "no jumps", "no jumping", "skip jumping", "avoid jumping", "without jumping",
        "low impact", "quiet", "apartment", "soft landing", "soft landings", "no plyo",
        "no plyometrics", "downstairs neighbor", "downstairs neighbors", "no loud"
    ]

    public static func requestsLowImpact(in text: String) -> Bool {
        let normalized = text.lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "‘", with: "'")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty else { return false }
        return lowImpactPhrases.contains { containsPhrase(normalized, $0) }
    }

    /// Returns clauses that do NOT express joint/movement cautions, useful for positive emphasis extraction.
    public static func positiveClauses(in text: String) -> [String] {
        let normalized = text.lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "‘", with: "'")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty else { return [] }
        return splitClauses(normalized).filter { clause in
            let words = tokenize(clause)
            let wordSet = Set(words)
            return !hasJointCaution(words: words, wordSet: wordSet, clause: clause)
        }
    }

    private static let gearNoTokens: Set<String> = [
        "weight", "weights", "gear", "equipment", "dumbbell", "dumbbells", "kettlebell", "kettlebells", "jump", "jumping"
    ]

    public static func avoidTags(in text: String, includeLowerBack: Bool = false) -> Set<CoachingDirective.Avoid> {
        let normalized = text.lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: "‘", with: "'")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty else { return [] }

        var tags = Set<CoachingDirective.Avoid>()
        if floorPhrases.contains(where: { containsPhrase(normalized, $0) }) {
            tags.insert(.floorWork)
        }
        if overheadPhrases.contains(where: { containsPhrase(normalized, $0) }) {
            tags.insert(.shoulderElevation)
        }
        if lungePhrases.contains(where: { containsPhrase(normalized, $0) }) {
            tags.insert(.lunge)
        }

        for clause in splitClauses(normalized) {
            let words = tokenize(clause)
            guard !words.isEmpty else { continue }
            let wordSet = Set(words)
            if includeLowerBack && wordSet.contains("back") && protectsBack(words) {
                tags.insert(.lowerBack)
            }
            guard hasJointCaution(words: words, wordSet: wordSet, clause: clause) else { continue }

            if wordSet.contains("wrist") || wordSet.contains("wrists") {
                tags.insert(.wristLoading)
            }
            if wordSet.contains("knee") || wordSet.contains("knees") {
                tags.insert(.kneeFlexion)
            }
            if wordSet.contains("shoulder") || wordSet.contains("shoulders") || wordSet.contains("overhead") {
                tags.insert(.shoulderElevation)
            }
            if wordSet.contains("lunge") || wordSet.contains("lunges") || wordSet.contains("lunging") {
                tags.insert(.lunge)
            }
        }
        return tags
    }

    private static func protectsBack(_ words: [String]) -> Bool {
        // Match the caution and its subject together. “Legs sore, work my back” is positive.
        let clause = words.joined(separator: " ")
        let subject = #"(?:my |the )?(?:low(?:er)? )?back"#
        let limits = [
            #"(?:protect|spare|avoid|limit|gentle on|easy on|lay off|careful with|no strain on) "#,
            #"(?:no|avoid|limit|skip) (?:loading|load on|pressure on) "#,
            #"(?:weight|load|pressure|strain) off "#
        ]
        let symptom = #"(?:pain|hurts|aches|strain|injury|sore|sensitive|injured)"#
        let pattern = #"\b(?:(?:"# + limits.joined(separator: "|") + ")" + subject
            + "|" + subject + " (?:is )?" + symptom
            + #"|(?:sore|sensitive|injured) (?:low(?:er)? )?back|no (?:low(?:er)? )?back load(?:ing)?)\b"#
        return clause.range(of: pattern, options: .regularExpression) != nil
    }

    private static func splitClauses(_ text: String) -> [String] {
        var prepared = text
        for sep in [" but ", " however ", " while ", " then ", " and "] {
            prepared = prepared.replacingOccurrences(of: sep, with: ";")
        }
        return prepared
            .components(separatedBy: CharacterSet(charactersIn: ".,;!?/\n"))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    private static func tokenize(_ clause: String) -> [String] {
        clause.replacingOccurrences(of: "'", with: "")
            .split { !$0.isLetter && !$0.isNumber }
            .map(String.init)
    }

    private static func hasJointCaution(words: [String], wordSet: Set<String>, clause: String) -> Bool {
        if containsPhrase(clause, "leaning on") && (wordSet.contains("cant") || wordSet.contains("cannot") || wordSet.contains("no") || wordSet.contains("not")) {
            return true
        }
        for (index, word) in words.enumerated() {
            if word == "bad" {
                let next = index + 1 < words.count ? words[index + 1] : ""
                if ["wrist", "wrists", "knee", "knees", "shoulder", "shoulders"].contains(next) { return true }
                continue
            }
            if word == "no" {
                let next = index + 1 < words.count ? words[index + 1] : ""
                if gearNoTokens.contains(next) { continue }
            }
            if cautionTokens.contains(word) { return true }
        }
        return false
    }

    private static func containsPhrase(_ haystack: String, _ phrase: String) -> Bool {
        let hWords = tokenize(haystack)
        let pWords = tokenize(phrase)
        guard !pWords.isEmpty, hWords.count >= pWords.count else { return false }
        for i in 0...(hWords.count - pWords.count) {
            if Array(hWords[i..<(i + pWords.count)]) == pWords { return true }
        }
        return false
    }
}

extension CoachingDirective {
    public static func isGeneralRequest(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["", "balanced", "general fitness", "strength", "endurance", "custom"].contains(trimmed)
    }
}
