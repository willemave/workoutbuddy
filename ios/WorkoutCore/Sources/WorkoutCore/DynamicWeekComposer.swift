import Foundation

// MARK: - Dynamic Constraint Composer

public struct ComposedDay: Sendable {
    public let day: String
    public let kind: WorkoutKind
    public let resolvedEffort: CoachingDirective.Effort
    public let moveIDs: [String]
    public let title: String

    var strengthEffort: StrengthEffort? {
        guard kind == .strength else { return nil }
        switch resolvedEffort {
        case .harder: return .harder
        case .easier: return .easier
        case .std, .auto: return nil
        }
    }
}

public enum DynamicWeekComposer {
    private static let punchIDs: Set<String> = ["punch", "cross-punch", "double-punch", "overhead-punch", "pivot-punch"]
    private static let kickIDs: Set<String> = ["front-kick", "side-kick", "knee-drive"]

    public static func compose(
        days: [SearchDay],
        preferences: TrainingPreferences,
        directive: CoachingDirective,
        history: HistorySignals,
        fixedMoveIDs: Set<String>,
        bank: UnifiedRuleBank,
        seed: String,
        availableIDs: Set<String>? = nil,
        avoidMoveIDs: [String: Set<String>] = [:],
        priorRefreshAvoidIDs: [String: Set<String>] = [:],
        independentDays: Bool = false,
        cardioByDay: [String: CoachingDirective.Zone2Style] = [:]
    ) -> [ComposedDay]? {
        let resolvedEffort: CoachingDirective.Effort = {
            if directive.effort != .auto { return directive.effort }
            return history.historyEffort ?? .std
        }()

        var rng = WeekGenerator(seed: seed)
        var usedThisWeek = fixedMoveIDs
        var composed: [ComposedDay] = []

        for day in days {
            if independentDays { rng = WeekGenerator(seed: "\(seed)/\(day.day)/\(day.kind.rawValue)") }
            let pool = bank.eligible(kind: day.kind, preferences: preferences,
                                     directive: directive, availableIDs: availableIDs)
            var needed = WorkoutAgent.stationCount(day.kind, minutes: day.minutes)
            if day.kind == .hiit {
                let interval = max(1, preferences.hiitWorkSeconds + preferences.hiitRestSeconds)
                let stations = max(1, (day.minutes * 60 - 120) / interval)
                needed = min(needed, stations)
            }
            guard pool.count >= needed else { return nil }

            let dayAvoid = avoidMoveIDs[day.day] ?? []
            let dayPriorAvoid = (priorRefreshAvoidIDs[day.day] ?? []).subtracting(dayAvoid)
            let moveIDs: [String]?
            switch day.kind {
            case .strength:
                moveIDs = composeStrengthDay(
                    day: day, count: needed, pool: pool, resolvedEffort: resolvedEffort,
                    directive: directive, history: history, usedThisWeek: usedThisWeek,
                    avoidIDs: dayAvoid, priorRefreshAvoidIDs: dayPriorAvoid, bank: bank, rng: &rng
                )
            case .hiit:
                moveIDs = composeHIITDay(
                    count: needed, pool: pool, resolvedEffort: resolvedEffort,
                    directive: directive, history: history, usedThisWeek: usedThisWeek,
                    avoidIDs: dayAvoid, priorRefreshAvoidIDs: dayPriorAvoid, bank: bank, rng: &rng
                )
            case .zone2:
                moveIDs = composeZone2Day(
                    pool: pool, style: cardioByDay[day.day] ?? directive.zone2, usedThisWeek: usedThisWeek,
                    avoidIDs: dayAvoid, priorRefreshAvoidIDs: dayPriorAvoid, rng: &rng
                )
            }

            guard let chosen = moveIDs else { return nil }
            usedThisWeek.formUnion(chosen)
            composed.append(ComposedDay(
                day: day.day,
                kind: day.kind,
                resolvedEffort: resolvedEffort,
                moveIDs: chosen,
                title: title(for: day, directive: directive, effort: resolvedEffort, moves: chosen)
            ))
        }

        guard verify(composed: composed, preferences: preferences, directive: directive, bank: bank) else {
            return nil
        }
        return composed
    }

    private static func composeStrengthDay(
        day: SearchDay,
        count: Int,
        pool: [UnifiedRule],
        resolvedEffort: CoachingDirective.Effort,
        directive: CoachingDirective,
        history: HistorySignals,
        usedThisWeek: Set<String>,
        avoidIDs: Set<String>,
        priorRefreshAvoidIDs: Set<String>,
        bank: UnifiedRuleBank,
        rng: inout WeekGenerator
    ) -> [String]? {
        var focus = Set(directive.focus)
        if let df = directive.dayFocus[day.day] {
            focus.subtract([.upper, .lower, .push, .pull])
            focus.insert(df)
        }

        var slotPatterns: [String]
        if focus.contains(.core) && !focus.contains(.upper) && !focus.contains(.lower) && !focus.contains(.push) && !focus.contains(.pull) {
            slotPatterns = count == 2 ? ["push", "core"] : Array(["squat", "push", "core", "core", "pull", "core"].prefix(count))
        } else if focus.contains(.upper) {
            slotPatterns = Array(["push", "pull", "push", "pull", "core", "push"].prefix(count))
            if count >= 4 { slotPatterns[count - 1] = "core" }
        } else if focus.contains(.push) && !focus.contains(.pull) {
            let third = directive.excludesLunges ? "pull" : "lunge"
            slotPatterns = Array(["push", "push", third, "core", "push", "hinge"].prefix(count))
            if count >= 4 { slotPatterns[count - 1] = "core" }
        } else if focus.contains(.pull) && !focus.contains(.push) {
            slotPatterns = Array(["pull", "pull", "hinge", "core", "pull", "push"].prefix(count))
            if count >= 4 { slotPatterns[count - 1] = "core" }
        } else if directive.emphasis.contains(.glutesHinge) && !focus.contains(.upper) {
            let third = directive.excludesLunges ? "squat" : "lunge"
            slotPatterns = Array(["hinge", "hinge", third, "core", "squat", "hinge"].prefix(count))
            if count >= 4 { slotPatterns[count - 1] = "core" }
        } else if directive.emphasis.contains(.quadsSquat) && !focus.contains(.upper) {
            let second = directive.excludesLunges ? "hinge" : "lunge"
            slotPatterns = Array(["squat", second, "squat", "core", "hinge", "squat"].prefix(count))
            if count >= 4 { slotPatterns[count - 1] = "core" }
        } else if focus.contains(.lower) {
            let base = directive.excludesLunges
                ? ["squat", "hinge", "push", "core", "pull", "squat"]
                : ["squat", "hinge", "lunge", "core", "push", "pull"]
            slotPatterns = Array(base.prefix(count))
            if count >= 4 { slotPatterns[count - 1] = "core" }
        } else {
            let prio = day.strengthSlot?.priority ?? .lower
            let base: [String]
            switch prio {
            case .push: base = ["push", "lunge", "pull", "core", "hinge", "squat"]
            case .pull: base = ["pull", "push", "lunge", "core", "squat", "hinge"]
            case .lower: base = ["squat", "push", "pull", "core", "lunge", "hinge"]
            }
            let mapped = base.map { p in
                if directive.excludesLunges && p == "lunge" { return "hinge" }
                if directive.avoid.contains(.kneeFlexion) && (p == "squat" || p == "lunge") { return "hinge" }
                return p
            }
            if count == 3 {
                slotPatterns = Array(mapped.prefix(2)) + ["core"]
            } else if count >= 4 {
                slotPatterns = Array(mapped.filter { $0 != "core" }.prefix(count - 1)) + ["core"]
            } else {
                slotPatterns = Array(mapped.prefix(count))
            }
        }
        if directive.avoid.contains(.kneeFlexion) {
            slotPatterns = slotPatterns.map { ($0 == "squat" || $0 == "lunge") ? "hinge" : $0 }
        }

        // Only honor anchors from completed sessions in `HistorySignals`; release anchor on explicit Swap Workout rebuilds.
        var leadAnchor: UnifiedRule?
        if avoidIDs.isEmpty && priorRefreshAvoidIDs.isEmpty, let anchorID = history.anchors[day.day], resolvedEffort != .easier,
           let cand = pool.first(where: { $0.exerciseID == anchorID }) {
            let conflict = (focus.contains(.upper) && !cand.focus.contains("upper-body"))
                || (focus.contains(.lower) && !cand.focus.contains("lower-body"))
                || (directive.gear == .kettlebell && !cand.requiredEquipment.contains("Kettlebell"))
                || (directive.gear == .dumbbell && !cand.requiredEquipment.contains("Dumbbell"))
                || (directive.gear == .bodyweight && cand.isWeighted)
                || (!directive.preferredEquipment.isEmpty && directive.preferredEquipment.isDisjoint(with: cand.requiredEquipment))
                || (resolvedEffort == .harder && !cand.isWeighted && pool.contains(where: \.isWeighted))
            if !conflict { leadAnchor = cand }
        }

        func score(_ m: UnifiedRule, targetPattern: String, isLead: Bool, jitter: Double) -> Double {
            var s = 0.0
            if m.pattern == targetPattern {
                s += 30.0
            } else if ["squat", "hinge", "lunge"].contains(targetPattern) && ["squat", "hinge", "lunge"].contains(m.pattern) {
                s += 12.0
            }
            switch resolvedEffort {
            case .harder:
                s += m.isWeighted ? 20.0 : 0.0
                s += 9.0 * Double(m.skillPoints)
                if m.family == "biceps-curl" && !directive.emphasis.contains(.armsShoulders) { s -= 4.0 }
            case .easier:
                s += m.isWeighted ? -20.0 : 8.0
                s += -14.0 * Double(m.skillPoints)
            case .std, .auto:
                // Keep foundational basic/intermediate moves favored on standard days; reserve advanced lifts for harder days.
                if m.skillPoints >= 2 { s -= 6.0 }
                else if m.skillPoints == 1 { s += 1.5 }
                if isLead && m.isWeighted { s += 7.0 }
                else if m.isWeighted && targetPattern != "core" { s += 3.0 }
            }
            if focus.contains(.upper) && m.focus.contains("upper-body") { s += 24.0 }
            if focus.contains(.lower) && m.focus.contains("lower-body") { s += 24.0 }
            if directive.gear == .kettlebell && m.requiredEquipment.contains("Kettlebell") { s += 16.0 }
            if directive.gear == .dumbbell && m.requiredEquipment.contains("Dumbbell") { s += 16.0 }
            if !directive.preferredEquipment.isEmpty && !directive.preferredEquipment.isDisjoint(with: m.requiredEquipment) {
                s += 26.0
            }
            if focus.contains(.core) && m.pattern == "core" { s += 14.0 }
            if directive.emphasis.contains(.glutesHinge) && (m.pattern == "hinge" || m.exerciseID.contains("bridge") || m.exerciseID.contains("deadlift") || m.exerciseID.contains("glute") || m.exerciseID.contains("swing")) {
                s += 16.0
            }
            if directive.emphasis.contains(.armsShoulders) && (m.family.contains("curl") || m.family.contains("shoulder") || m.family.contains("overhead") || m.family.contains("lateral-raise") || m.exerciseID.contains("curl") || m.exerciseID.contains("tricep") || m.exerciseID.contains("shoulder") || m.exerciseID.contains("raise")) {
                s += 18.0
            }
            if directive.emphasis.contains(.chest) && (m.family.contains("chest") || m.family.contains("push-up") || m.family.contains("floor-press") || m.family.contains("fly")) {
                s += 12.0
            }
            if directive.emphasis.contains(.back) && (m.family.contains("row") || m.family.contains("pull") || m.family.contains("reverse-snow-angel")) {
                s += 12.0
            }
            if directive.emphasis.contains(.unilateral) && (m.exerciseID.contains("single") || m.exerciseID.contains("split") || m.exerciseID.contains("lunge") || m.exerciseID.contains("offset")) {
                s += 10.0
            }
            if avoidIDs.contains(m.exerciseID) { s -= 28.0 }
            else if priorRefreshAvoidIDs.contains(m.exerciseID) { s -= 16.0 }
            if !isLead {
                if history.recentIDs.contains(m.exerciseID) { s -= 12.0 }
                if usedThisWeek.contains(m.exerciseID) { s -= 15.0 }
            } else if usedThisWeek.contains(m.exerciseID) {
                s -= 18.0
            }
            return s + jitter
        }

        for attempt in 0..<45 {
            var chosen: [UnifiedRule] = []
            var usedIDs = Set<String>()
            var usedFamilies = Set<String>()
            if let leadAnchor {
                chosen.append(leadAnchor)
                usedIDs.insert(leadAnchor.exerciseID)
                usedFamilies.insert(leadAnchor.family)
            }
            for slotIndex in chosen.count..<count {
                let pat = slotPatterns[slotIndex]
                var cands = pool.filter { !usedIDs.contains($0.exerciseID) && !usedFamilies.contains($0.family) }
                if cands.isEmpty { cands = pool.filter { !usedIDs.contains($0.exerciseID) } }
                if cands.isEmpty { break }
                var scored: [(UnifiedRule, Double)] = []
                for cand in cands {
                    let s = score(cand, targetPattern: pat, isLead: slotIndex == 0, jitter: Double.random(in: 0...1.5, using: &rng))
                    scored.append((cand, s))
                }
                scored.sort { lhs, rhs in
                    lhs.1 == rhs.1 ? lhs.0.exerciseID < rhs.0.exerciseID : lhs.1 > rhs.1
                }
                let pick: UnifiedRule
                if attempt == 0 {
                    // Sample within a tight quality band of the best candidate so comparable moves get genuine breadth.
                    let cutoff = scored[0].1 - 5.5
                    let bandCount = max(1, min(18, scored.prefix(while: { $0.1 >= cutoff }).count))
                    pick = scored[Int.random(in: 0..<bandCount, using: &rng)].0
                } else {
                    let topK = min(attempt >= 10 ? 12 : 8, scored.count)
                    pick = scored[Int.random(in: 0..<topK, using: &rng)].0
                }
                chosen.append(pick)
                usedIDs.insert(pick.exerciseID)
                usedFamilies.insert(pick.family)
            }
            guard chosen.count == count else { continue }
            let preferredLead = leadAnchor?.exerciseID ?? chosen[0].exerciseID
            var ordered = orderStrength(chosen, leadID: preferredLead, bank: bank)
            if ordered == nil && attempt < 25 { continue }
            if ordered == nil { ordered = orderStrength(chosen, leadID: nil, bank: bank) }
            if let ordered, Set(ordered.map(\.family)).count == ordered.count {
                return ordered.map(\.exerciseID)
            }
        }
        return nil
    }

    private static func orderStrength(_ moves: [UnifiedRule], leadID: String?, bank: UnifiedRuleBank) -> [UnifiedRule]? {
        let coreMoves = moves.filter { $0.pattern == "core" }
        let nonCore = moves.filter { $0.pattern != "core" }

        func valid(_ seq: [UnifiedRule]) -> Bool {
            for i in 0..<(seq.count - 1) {
                if bank.strengthClash(seq[i].exerciseID, seq[i + 1].exerciseID) { return false }
            }
            return true
        }

        func search(_ prefix: [UnifiedRule], _ remaining: [UnifiedRule]) -> [UnifiedRule]? {
            if remaining.isEmpty {
                let candidate = prefix + coreMoves
                return valid(candidate) ? candidate : nil
            }
            for i in remaining.indices {
                let next = remaining[i]
                if let last = prefix.last, bank.strengthClash(last.exerciseID, next.exerciseID) { continue }
                var rest = remaining
                rest.remove(at: i)
                if let found = search(prefix + [next], rest) { return found }
            }
            return nil
        }

        if let leadID, let idx = nonCore.firstIndex(where: { $0.exerciseID == leadID }) {
            let lead = nonCore[idx]
            var rest = nonCore
            rest.remove(at: idx)
            return search([lead], rest)
        }
        return search([], nonCore)
    }

    private static func composeHIITDay(
        count: Int,
        pool: [UnifiedRule],
        resolvedEffort: CoachingDirective.Effort,
        directive: CoachingDirective,
        history: HistorySignals,
        usedThisWeek: Set<String>,
        avoidIDs: Set<String>,
        priorRefreshAvoidIDs: Set<String>,
        bank: UnifiedRuleBank,
        rng: inout WeekGenerator
    ) -> [String]? {
        func baseScore(_ m: UnifiedRule) -> Double {
            var s = 0.0
            if directive.hiit == .boxing && punchIDs.contains(m.exerciseID) { s += 18.0 }
            if directive.hiit == .kicks && kickIDs.contains(m.exerciseID) { s += 18.0 }
            if directive.hiit == .athletic && m.impact == "high" { s += 16.0 }
            if !directive.preferredEquipment.isEmpty && !directive.preferredEquipment.isDisjoint(with: m.requiredEquipment) {
                s += 18.0
            }
            if resolvedEffort == .harder && (m.impact == "high" || m.skillPoints >= 1) { s += 5.0 }
            if resolvedEffort == .easier && m.impact == "low" && m.skillPoints == 0 { s += 6.0 }
            if avoidIDs.contains(m.exerciseID) { s -= 24.0 }
            else if priorRefreshAvoidIDs.contains(m.exerciseID) { s -= 12.0 }
            if history.recentIDs.contains(m.exerciseID) { s -= 6.0 }
            if usedThisWeek.contains(m.exerciseID) { s -= 10.0 }
            return s
        }

        var scored: [(UnifiedRule, Double)] = []
        for m in pool {
            scored.append((m, baseScore(m) + Double.random(in: 0...4.5, using: &rng)))
        }
        scored.sort { lhs, rhs in
            lhs.1 == rhs.1 ? lhs.0.exerciseID < rhs.0.exerciseID : lhs.1 > rhs.1
        }
        let orderPool = scored.map(\.0)

        var chosen: [UnifiedRule] = []
        var usedIDs = Set<String>()
        var nodesVisited = 0
        let maxNodes = 4096

        func backtrack(_ depth: Int) -> Bool {
            if depth == count {
                return count <= 1 || !bank.intervalClash(chosen[count - 1].exerciseID, chosen[0].exerciseID)
            }
            nodesVisited += 1
            guard nodesVisited <= maxNodes else { return false }
            for m in orderPool {
                if usedIDs.contains(m.exerciseID) { continue }
                if depth < count - 1 && m.hiitFloorFinishOnly { continue }
                if let prev = chosen.last, bank.intervalClash(prev.exerciseID, m.exerciseID) { continue }
                if depth == count - 1, let first = chosen.first, bank.intervalClash(m.exerciseID, first.exerciseID) {
                    continue
                }
                chosen.append(m)
                usedIDs.insert(m.exerciseID)
                if backtrack(depth + 1) { return true }
                chosen.removeLast()
                usedIDs.remove(m.exerciseID)
                if nodesVisited > maxNodes { return false }
            }
            return false
        }

        return backtrack(0) ? chosen.map(\.exerciseID) : nil
    }

    static func composeZone2Day(
        pool: [UnifiedRule],
        style: CoachingDirective.Zone2Style,
        usedThisWeek: Set<String>,
        avoidIDs: Set<String>,
        priorRefreshAvoidIDs: Set<String>,
        rng: inout WeekGenerator
    ) -> [String]? {
        let byID = Dictionary(uniqueKeysWithValues: pool.map { ($0.exerciseID, $0) })
        if style != .any {
            let explicitIDs: [String]
            switch style {
            case .airBike: explicitIDs = ["air-bike-ride"]
            case .bike: explicitIDs = ["cycling", "air-bike-ride"]
            case .row: explicitIDs = ["rowing"]
            case .walk: explicitIDs = ["walking", "high-knee-march"]
            case .jog: explicitIDs = ["jog", "walking"]
            case .any: explicitIDs = []
            }
            // Honor the requested modality strictly when available; rotate only among matching variants, never drop to another machine.
            let matching = explicitIDs.filter { byID[$0] != nil }
            if !matching.isEmpty {
                if let fresh = matching.first(where: { !avoidIDs.contains($0) && !priorRefreshAvoidIDs.contains($0) }) {
                    return [fresh]
                }
                if let alternate = matching.first(where: { !avoidIDs.contains($0) }) {
                    return [alternate]
                }
                return [matching[0]]
            }
            let fallbackOrder = ["air-bike-ride", "cycling", "rowing", "walking", "high-knee-march", "step-touch", "march-in-place", "jog"]
            for id in fallbackOrder where byID[id] != nil && !avoidIDs.contains(id) { return [id] }
            for id in fallbackOrder where byID[id] != nil { return [id] }
            return pool.first.map { [$0.exerciseID] }
        }

        // Unconstrained Zone 2: rotate randomly across all eligible modalities without A<->B ping-pong.
        let eligibleIDs = pool.map(\.exerciseID).sorted()
        let tiers: [[String]] = [
            eligibleIDs.filter { !avoidIDs.contains($0) && !priorRefreshAvoidIDs.contains($0) && !usedThisWeek.contains($0) },
            eligibleIDs.filter { !avoidIDs.contains($0) && !usedThisWeek.contains($0) },
            eligibleIDs.filter { !avoidIDs.contains($0) },
            eligibleIDs
        ]
        for tier in tiers where !tier.isEmpty {
            return [tier[Int.random(in: 0..<tier.count, using: &rng)]]
        }
        return pool.first.map { [$0.exerciseID] }
    }

    public static func verify(
        composed: [ComposedDay],
        preferences: TrainingPreferences,
        directive: CoachingDirective,
        bank: UnifiedRuleBank
    ) -> Bool {
        for day in composed {
            let ids = day.moveIDs
            guard !ids.isEmpty, Set(ids).count == ids.count else { return false }

            var rules: [UnifiedRule] = []
            for id in ids {
                guard let m = bank.moves[id],
                      bank.isMoveEligible(m, kind: day.kind, preferences: preferences, directive: directive) else {
                    return false
                }
                rules.append(m)
            }

            switch day.kind {
            case .strength:
                for i in 0..<(ids.count - 1) where bank.strengthClash(ids[i], ids[i + 1]) { return false }
                if let firstCore = rules.firstIndex(where: { $0.pattern == "core" }) {
                    if rules[firstCore...].contains(where: { $0.pattern != "core" }) { return false }
                }
                if Set(rules.map(\.family)).count != rules.count { return false }
            case .hiit:
                for i in 0..<(ids.count - 1) where bank.intervalClash(ids[i], ids[i + 1]) { return false }
                if ids.count > 1 && bank.intervalClash(ids[ids.count - 1], ids[0]) { return false }
                if rules.dropLast().contains(where: \.hiitFloorFinishOnly) { return false }
            case .zone2:
                break
            }
        }
        return true
    }

    private static func title(
        for day: SearchDay,
        directive: CoachingDirective,
        effort: CoachingDirective.Effort,
        moves: [String]
    ) -> String {
        switch day.kind {
        case .strength:
            let dayF = directive.dayFocus[day.day]
            let focusLabel: String
            switch dayF {
            case .upper: focusLabel = "Upper-body"
            case .lower: focusLabel = "Lower-body"
            case .push: focusLabel = "Push-focused"
            case .pull: focusLabel = "Pull-focused"
            case .core: focusLabel = "Core-focused"
            case nil:
                if directive.focus.contains(.upper) { focusLabel = "Upper-body" }
                else if directive.focus.contains(.lower) { focusLabel = "Lower-body" }
                else if directive.focus.contains(.push) { focusLabel = "Push-focused" }
                else if directive.focus.contains(.pull) { focusLabel = "Pull-focused" }
                else if directive.focus.contains(.core) { focusLabel = "Core-focused" }
                else { focusLabel = "Full-body" }
            }

            let gearLabel: String
            switch directive.gear {
            case .bodyweight: gearLabel = " bodyweight"
            case .dumbbell: gearLabel = " dumbbell"
            case .kettlebell: gearLabel = " kettlebell"
            case .any: gearLabel = ""
            }
            let pace = effort == .harder ? " · Challenging" : (effort == .easier ? " · Recovery" : "")
            return "\(focusLabel)\(gearLabel) strength\(pace)"
        case .hiit:
            switch directive.hiit {
            case .boxing: return "Boxing-style intervals"
            case .kicks: return "Kickboxing intervals"
            case .athletic: return "Athletic intervals"
            case .any: return directive.avoid.contains(.floorWork) ? "Standing intervals" : "Dynamic intervals"
            }
        case .zone2:
            switch moves.first {
            case "air-bike-ride": return "Steady air bike"
            case "cycling": return "Steady cycling"
            case "rowing": return "Steady rowing"
            case "walking": return "Brisk steady walk"
            case "jog": return "Easy steady jog"
            default: return "Steady Zone 2 cardio"
            }
        }
    }
}
