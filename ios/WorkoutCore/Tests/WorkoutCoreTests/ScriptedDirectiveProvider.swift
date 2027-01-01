import Foundation
@testable import WorkoutCore

// Preserve historical planner regression cases without shipping a generative adapter.
protocol ScriptedDirectiveProvider: DirectiveProvider {
    func composeIntentDirective(_ prompt: String) async throws -> String
}

extension ScriptedDirectiveProvider {
    func plan(
        preferences: TrainingPreferences, note: String, days: [SearchDay],
        parts: HybridNoteParser, mentions: HybridNoteParser.Mentions, allowLiteral: Bool, required: Bool
    ) async throws -> PlannerIntent? {
        let raw: String
        if allowLiteral, let literal = HybridNoteParser.literalDirective(for: parts, mentions: mentions, days: days) {
            raw = literal
        } else {
            let prompt = IntentPrompt.render(
                request: HybridNoteParser.modelNote(preferences.context, days: days),
                weekNote: HybridNoteParser.modelNote(note, days: days),
                equipment: preferences.equipment,
                lowImpact: preferences.lowImpactOnly,
                days: days
            )
            do {
                raw = try await composeIntentDirective(prompt)
            } catch WorkoutError.modelTimedOut where !required {
                return nil
            } catch WorkoutError.modelContextTooLong where !required {
                return nil
            }
        }
        guard let directive = CoachingDirective.parse(raw, scheduledDays: Set(days.map(\.day))) else {
            // Never silently drop a user request or carried constraints through the search fallback.
            if required { throw WorkoutError.invalidProposal }
            return nil
        }
        return PlannerIntent(preferences: preferences, directive: directive, ranking: nil, trace: raw)
    }
}

extension HybridNoteParser {
    // Keep the raw text for the independent restriction check. Translate exercise
    // names to the vocabulary used by the shipped seven-field intent adapter.
    static func canonical(_ text: String) -> String {
        let names: [(String, String)] = [
            (#"\b(cycling|bicycling|biking|pedaling|pedalling|pedal)\b"#, "bike"),
            (#"\b(stroll|strolling|strolls|walking)\b"#, "walk"),
            (#"\b(the )?ground\b"#, "the floor"),
            (#"\b(iron|kettle) bells?\b"#, "kettlebell"),
            (#"\b(airbike|assault bike)\b"#, "air bike"),
            (#"\b(concept ?2|rowing machine)\b"#, "rower"),
            // The intent adapter can otherwise emit "harder" as an invalid day focus.
            (#"\bgo harder\b"#, "make it a challenge")
        ]
        return names.reduce(text) { note, alias in
            note.replacingOccurrences(of: alias.0, with: alias.1, options: [.caseInsensitive, .regularExpression])
        }
    }

    static func modelNote(_ text: String, days: [SearchDay]) -> String {
        guard !text.isEmpty else { return text }
        // The intent schema can express only one machine. Dated cardio is handled
        // on the raw request after intent parsing, along with the safety checks.
        if days.filter({ $0.kind == .zone2 }).count > 1, HybridNoteParser(text, days: days).onlyDatedCardio(days) {
            return ""
        }
        return canonical(text)
    }

    static func literalDirective(
        for parts: HybridNoteParser,
        mentions: Mentions,
        days: [SearchDay]
    ) -> String? {
        if days.filter({ $0.kind == .zone2 }).count > 1 && parts.onlyDatedCardio(days) {
            return #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"any","d":{}}"#
        }
        guard let order = parts.literalOrder(mentions) else { return nil }
        return #"{"e":"auto","f":[],"g":"any","a":[],"h":"any","z":"\#(order.rawValue)","d":{}}"#
    }
}

// MARK: - Intent Prompt (Byte-for-Byte Parity with Python hybrid_intent.render_intent_prompt)

public enum IntentPrompt {
    /// Equipment names present in the Qwen3.5-0.8B Intent LoRA's SFT `GEAR_PROFILES`.
    /// Passing out-of-distribution equipment strings (e.g. 19 Settings chips) into `Gear:` can push the
    /// 0.8B LoRA off-schema; full `preferences.equipment` is still passed to `CoachingDirective.enriched`
    /// and `DynamicWeekComposer`.
    public static let modelGearVocabulary: Set<String> = [
        "Air Bike", "Bike", "Bodyweight", "Dumbbell", "Kettlebell", "Mat", "Rower"
    ]

    public static func isGeneralRequest(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["", "balanced", "general fitness", "strength", "endurance", "custom"].contains(trimmed)
    }

    public static func render(
        request: String,
        weekNote: String,
        equipment: Set<String>,
        lowImpact: Bool,
        days: [SearchDay]
    ) -> String {
        let trimmedReq = request.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedNote = weekNote.trimmingCharacters(in: .whitespacesAndNewlines)
        let isGeneral = isGeneralRequest(trimmedReq)

        let req: String
        let note: String
        if !isGeneral && trimmedNote.isEmpty {
            req = "Balanced"
            note = String(trimmedReq.prefix(240))
        } else if !isGeneral && !trimmedNote.isEmpty {
            req = "Balanced"
            // Reserve budget for both standing preference and week note so a long Settings preference never truncates the week note.
            let combined = "\(trimmedReq). \(trimmedNote)"
            if combined.count <= 240 {
                note = combined
            } else {
                let notePart = String(trimmedNote.prefix(120))
                let reqBudget = max(40, 238 - notePart.count)
                note = "\(String(trimmedReq.prefix(reqBudget))). \(notePart)"
            }
        } else {
            req = trimmedReq.isEmpty ? "Balanced" : String(trimmedReq.prefix(80))
            note = trimmedNote.isEmpty ? "none" : String(trimmedNote.prefix(240))
        }

        let plan = days.map { "\($0.day) \($0.kind.rawValue)" }.joined(separator: ", ")
        let gearList = equipment.intersection(modelGearVocabulary).sorted().joined(separator: ",")
        let gear = gearList.isEmpty ? "Bodyweight" : gearList
        return """
        Parse weekly workout preferences into a coaching directive JSON.
        Req: \(req)
        Note: \(note)
        Gear: \(gear) | LowImp: \(lowImpact ? "Y" : "N") | Plan: \(plan)
        Schema: {"e":"auto|easier|std|harder","f":["core|lower|pull|push|upper"],"g":"any|bodyweight|dumbbell|kettlebell","a":["floor-work|knee-flexion|lunge|shoulder-elevation|wrist-loading"],"h":"any|athletic|boxing|kicks","z":"any|air-bike|bike|jog|row|walk","d":{"Mon":"upper"}}
        Use e="auto" unless Note explicitly asks for harder, easier, or steady effort. JSON only.
        """
    }
}

extension CoachingDirective {
    public static let validDayNames: Set<String> = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    private static let requiredKeys: Set<String> = ["e", "f", "g", "a", "h", "z", "d"]
    /// Strict fail-closed parser: requires all 7 keys and valid enum values. Rejects `{}` and partial JSON.
    public static func parse(_ raw: String, scheduledDays: Set<String>) -> CoachingDirective? {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("```") {
            text = text.replacingOccurrences(of: "```json", with: "")
                .replacingOccurrences(of: "```", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard text.utf8.count <= 2048,
              let data = text.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              Set(object.keys) == requiredKeys else { return nil }

        guard let eRaw = object["e"] as? String, let effort = Effort(rawValue: eRaw),
              let fRaw = object["f"] as? [String],
              let gRaw = object["g"] as? String, let gear = Gear(rawValue: gRaw),
              let aRaw = object["a"] as? [String],
              let hRaw = object["h"] as? String, let hiit = HIITStyle(rawValue: hRaw),
              let zRaw = object["z"] as? String, let zone2 = Zone2Style(rawValue: zRaw),
              let dRaw = object["d"] as? [String: String] else { return nil }

        var focus: [Focus] = []
        for item in fRaw {
            guard let parsed = Focus(rawValue: item) else { return nil }
            focus.append(parsed)
        }
        var avoid: [Avoid] = []
        for item in aRaw {
            guard let parsed = Avoid(rawValue: item) else { return nil }
            avoid.append(parsed)
        }
        var dayFocus: [String: Focus] = [:]
        for (day, val) in dRaw {
            guard validDayNames.contains(day), let parsed = Focus(rawValue: val) else { return nil }
            if scheduledDays.contains(day) {
                dayFocus[day] = parsed
            }
        }
        return CoachingDirective(effort: effort, focus: focus, gear: gear, avoid: avoid,
                                 hiit: hiit, zone2: zone2, dayFocus: dayFocus)
    }
}
