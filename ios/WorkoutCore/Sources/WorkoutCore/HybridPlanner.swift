import Foundation

/// Deterministic coaching-format planner paired with the on-device Qwen intent reader.
/// Composes Strength and HIIT directly using coaching formats, rotates secondary accessory
/// families across 32 logged sessions while anchoring lead progression lifts, and shares
/// Zone 2 selection and final verification with `DynamicWeekComposer`.
struct HybridPlanner: Sendable {
    static let rotationHistoryLimit = 32
    private static let weekdays = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    private static let exposurePenalties = [36.0, 30, 25, 21, 18, 15, 12, 10]
    private static let familyWeight = 4.0
    private static let floorBeforeRowCost = 8.0
    private static let finishBonus = 3.0

    struct Ranking: Sendable, Equatable {
        enum Variety: String, CaseIterable, Sendable {
            case familiar = "repeat_familiar", balanced, fresh = "fresh_variety"
        }
        enum Complexity: String, CaseIterable, Sendable {
            case simple = "simple_basic", standard, combo = "complex_combo"
        }

        var scope: HybridScope = .mixed
        var variety: Variety = .balanced
        var complexity: Complexity = .standard
        var strength: CoachDecision.Strength = .whole
        var circuit: CoachDecision.Circuit = .aerobic
        var style: CoachDecision.Style = .any
        var flow: CoachDecision.Flow = .standard
        var emphasis: Set<CoachDecision.Target> = []
        var fatigue: Set<CoachDecision.Fatigue> = []

        func adjustment(for rule: UnifiedRule) -> Double {
            guard !emphasis.isEmpty || !fatigue.isEmpty else { return 0 }
            let targets = (rule.coachTargets ?? []).compactMap(CoachDecision.Target.init(rawValue:))
            // Soreness shifts selection within a legal role without creating an injury restriction.
            if fatigue.contains(where: { rule.focus.contains($0.focus) })
                || !fatigue.isDisjoint(with: targets.compactMap(\.region)) { return -16 }
            return emphasis.isDisjoint(with: targets) ? 0 : 4
        }

        func format(for kind: WorkoutKind) -> HybridFormat? {
            guard kind != .zone2, scope.includes(kind) else { return nil }
            if variety == .familiar { return .repeatLast }
            if kind == .strength {
                if flow == .antagonist { return .opposing }
                if let format = strength.format { return format }
                if emphasis.contains(.upperBack) { return .row }
            } else {
                switch style {
                case .boxing: return .boxing
                case .kicks: return .kicks
                case .athletic: return .power
                case .any, .airBike: break
                }
                if let format = circuit.format { return format }
            }
            switch complexity {
            case .standard: return nil
            case .simple: return kind == .strength ? .simple : .easy
            case .combo: return kind == .strength ? .combination : .skill
            }
        }
    }

    struct Context: Sendable {
        let days: [SearchDay]
        let parts: HybridNoteParser
        let mentions: HybridNoteParser.Mentions
        let preferences: TrainingPreferences
        let directive: CoachingDirective
        let cardioByDay: [String: CoachingDirective.Zone2Style]
        let history: HistorySignals
        let recent: [WorkoutLog]
        let fixed: Set<String>
        let bank: UnifiedRuleBank
        let seed: String
        let savedEquipment: Set<String>
        let available: Set<String>
        let avoid: [String: Set<String>]
        let prior: [String: Set<String>]

        var ranking: Ranking?

        func resolvedEffort(for kind: WorkoutKind) -> CoachingDirective.Effort {
            let requested = ranking?.scope.includes(kind) == false ? .auto : directive.effort
            return requested == .auto ? history.historyEffort ?? .std : requested
        }

        func stationCount(for day: SearchDay) -> Int {
            var needed = WorkoutAgent.stationCount(day.kind, minutes: day.minutes)
            if day.kind == .hiit {
                let interval = max(1, preferences.hiitWorkSeconds + preferences.hiitRestSeconds)
                let stations = max(1, (day.minutes * 60 - 120) / interval)
                needed = min(needed, stations)
            }
            return needed
        }

        func eligible(_ kind: WorkoutKind) -> [UnifiedRule] {
            let pool = bank.eligible(kind: kind, preferences: preferences, directive: directive, availableIDs: available)
            guard ranking != nil, kind == .zone2 else { return pool }
            return pool.filter { !$0.requiredEquipment.contains("Air Bike") }
        }

        func valid(_ day: SearchDay, expectedCount: Int, _ ids: [String]) -> Bool {
            guard ids.count == expectedCount, available.isSuperset(of: ids) else { return false }
            let composed = ComposedDay(day: day.day, kind: day.kind, resolvedEffort: resolvedEffort(for: day.kind),
                                       moveIDs: ids, title: "")
            return DynamicWeekComposer.verify(composed: [composed], preferences: preferences, directive: directive, bank: bank)
        }
    }

    private struct Option {
        let format: HybridFormat
        let workouts: [[String]]
    }

    let context: Context
    let profile: HybridProfile
    let moves: [String: HybridMovement]
    let cost: [String: Double]
    let recentFamilies: Set<String>

    private var shortRest: Bool { context.preferences.hiitRestSeconds <= 15 }
    private var longWork: Bool { context.preferences.hiitWorkSeconds > 60 }

    static func movementCatalog(bank: UnifiedRuleBank, demos: WorkoutDemos) -> [String: HybridMovement] {
        bank.moves.mapValues { rule in
            HybridMovement(rule, track: demos.tracks[rule.exerciseID])
        }
    }

    func compose() throws -> [ComposedDay] {
        var chosen = Array(repeating: [String](), count: context.days.count)
        var titles = Array(repeating: "", count: context.days.count)
        var usedZone2 = context.fixed

        // 1. Compose Zone 2 days independently with per-day RNG and dated cardio routing.
        let zone2Pool = context.eligible(.zone2)
        for (index, day) in context.days.enumerated() where day.kind == .zone2 {
            guard !zone2Pool.isEmpty else { throw WorkoutError.noCandidates }
            var rng = WeekGenerator(seed: "\(context.seed)/\(day.day)/\(day.kind.rawValue)")
            let dayAvoid = context.avoid[day.day] ?? []
            let dayPriorAvoid = (context.prior[day.day] ?? []).subtracting(dayAvoid)
            guard let ids = DynamicWeekComposer.composeZone2Day(
                pool: zone2Pool,
                style: context.cardioByDay[day.day] ?? context.directive.zone2,
                usedThisWeek: usedZone2,
                avoidIDs: dayAvoid,
                priorRefreshAvoidIDs: dayPriorAvoid,
                rng: &rng
            ) else { throw WorkoutError.noCandidates }
            chosen[index] = ids
            usedZone2.formUnion(ids)
            titles[index] = Self.zone2Title(for: ids.first)
        }

        // 2. Compose Strength and HIIT directly through coaching-format selection.
        for kind in [WorkoutKind.strength, .hiit] {
            let positions = context.days.indices.filter { context.days[$0].kind == kind }
            guard !positions.isEmpty else { continue }
            let workouts = try chooseWorkouts(for: kind, positions: positions, eligible: context.eligible(kind))
            for (position, ids) in zip(positions, workouts) {
                chosen[position] = ids
            }
        }

        return try context.days.indices.map { index in
            let day = context.days[index]
            let ids = chosen[index]
            let expected = context.stationCount(for: day)
            guard context.valid(day, expectedCount: expected, ids) else { throw WorkoutError.invalidProposal }
            let effort = context.resolvedEffort(for: day.kind)
            let label = day.kind == .zone2
                ? titles[index]
                : try Self.title(for: day, effort: effort, moves: ids, catalog: moves)
            return ComposedDay(day: day.day, kind: day.kind, resolvedEffort: effort, moveIDs: ids, title: label)
        }
    }

    private static func zone2Title(for moveID: String?) -> String {
        switch moveID {
        case "air-bike-ride": "Steady air bike"
        case "cycling": "Steady cycling"
        case "rowing": "Steady rowing"
        case "walking": "Brisk steady walk"
        case "jog": "Easy steady jog"
        default: "Steady Zone 2 cardio"
        }
    }

    // The directive precedes selection. Claim only a sequence or emphasis the delivered exercises support.
    static func title(
        for day: SearchDay,
        effort: CoachingDirective.Effort,
        moves ids: [String],
        catalog: [String: HybridMovement]
    ) throws -> String {
        let list = ids.compactMap { catalog[$0] }
        guard list.count == ids.count, let lead = list.first else { throw WorkoutError.invalidProposal }
        if day.kind == .hiit {
            if list.filter(HybridRole.punch.accepts).count >= 2 { return "Boxing-style intervals" }
            if list.filter(HybridRole.kick.accepts).count >= 2 { return "Kickboxing intervals" }
            if list.contains(where: \.impact) { return "Athletic intervals" }
            return list.contains(where: \.floor) ? "Grounded intervals" : "Standing intervals"
        }
        let focus: String
        if list.count > 1 && lead.press && list[1].row { focus = "Press then pull" }
        else if list.count > 1 && lead.row && list[1].press { focus = "Pull then press" }
        else if list.filter({ $0.pattern == "core" }).count >= 2 { focus = "Core-focused" }
        else if lead.leg && list.filter({ $0.rule.focus.contains("lower-body") }).count * 2 >= list.count {
            focus = "Lower-body"
        }
        else if lead.press { focus = "Press first" }
        else if lead.row { focus = "Pull first" }
        else if list.contains(where: \.leg) && list.contains(where: { ["push", "pull"].contains($0.pattern) }) {
            focus = "Full-body"
        } else { focus = "Mixed" }
        let pace = effort == .harder ? " · Challenging" : (effort == .easier ? " · Recovery" : "")
        let gear = Set(list.flatMap(\.demoGear)).subtracting(["Mat", "Bodyweight"])
        let equipment: String
        if gear.isEmpty { equipment = " bodyweight" }
        else if gear == ["Kettlebell"] { equipment = " kettlebell" }
        else if gear == ["Dumbbell"] { equipment = " dumbbell" }
        else { equipment = "" }
        return "\(focus)\(equipment) strength\(pace)"
    }

    init(context: Context, moves: [String: HybridMovement]) {
        self.context = context
        self.moves = moves
        profile = HybridProfile(
            parts: context.parts,
            mentions: context.mentions,
            days: context.days,
            directive: context.directive,
            preferences: context.preferences,
            ranking: context.ranking
        )
        var exposure = [String: Double]()
        // Every four logged sessions roughly correspond to a week. Prefer the least recently
        // used option where a role has exhausted its pool.
        for (offset, log) in context.recent.prefix(Self.rotationHistoryLimit).enumerated() {
            let bucket = min(offset / 4, Self.exposurePenalties.count - 1)
            for item in log.session.items where exposure[item.exercise.id] == nil {
                exposure[item.exercise.id] = Self.exposurePenalties[bucket]
            }
        }
        cost = exposure
        recentFamilies = Set(exposure.keys.compactMap { moves[$0]?.family })
    }

    private func chooseWorkouts(for kind: WorkoutKind, positions: [Int], eligible: [UnifiedRule]) throws -> [[String]] {
        let wanted = kind == .strength ? profile.strength : profile.circuit
        let defaults: [HybridFormat] = kind == .strength ? [.whole, .simple] : [.aerobic, .easy]
        var formats: [HybridFormat] = kind == .strength
            ? [.whole, .opposing, .unilateral, .bilateral, .combination, .simple, .upper, .lower, .press, .row, .trunk]
            : [.aerobic, .boxing, .kicks, .skill, .power, .easy]
        if !profile.tools(kind).isEmpty { formats.append(.tool) }
        if !context.recent.isEmpty { formats.append(.repeatLast) }
        if !formats.contains(wanted) { formats.append(wanted) }

        let available = context.directive.effectivePreferences(from: context.preferences, for: kind)
            .equipment.union(["Bodyweight"])
        let pool = eligible.compactMap { moves[$0.exerciseID] }.filter {
            $0.allowed(by: profile) && available.isSuperset(of: $0.demoGear)
        }
        let validIDs = Set(pool.map(\.id))

        func buildOption(for format: HybridFormat) -> [[String]]? {
            var used = context.fixed
            var workouts = [[String]]()
            for index in positions {
                let day = context.days[index]
                let expected = context.stationCount(for: day)
                let goal = format == .split ? profile.splits[day.day] ?? .whole : format
                let ids: [String]?
                if goal == .repeatLast {
                    ids = previous(day)
                } else {
                    ids = select(day, count: expected, pool: pool, format: goal, used: used, firstLift: workouts.first)
                }
                guard let ids, acceptable(ids, for: day, expectedCount: expected, allowed: validIDs) else { return nil }
                workouts.append(ids)
                used.formUnion(ids)
            }
            return workouts.count == positions.count ? workouts : nil
        }

        // Fast path: when neither a literal multi-move order nor a repeat-overlap comparison is active,
        // return the first admissible format in strict preference order without solving the other menus.
        let namedOrder = profile.plainOrder && profile.scope == (kind == .strength ? .strength : .interval)
        if !namedOrder && wanted != .repeatLast {
            var ordered = [HybridFormat]()
            for candidate in [wanted] + defaults + formats where !ordered.contains(candidate) {
                ordered.append(candidate)
            }
            for format in ordered {
                if let workouts = buildOption(for: format) { return workouts }
            }
            return try lazyDynamicFallback(positions: positions, allowed: validIDs)
        }

        var options = [Option]()
        for format in formats {
            if let workouts = buildOption(for: format),
               !options.contains(where: { $0.workouts == workouts }) {
                options.append(Option(format: format, workouts: workouts))
            }
        }
        if options.isEmpty {
            return try lazyDynamicFallback(positions: positions, allowed: validIDs)
        }

        // "Squat to press" names a movement. An inferred press-first preference
        // cannot displace a legal workout which actually contains it.
        let hits = options.map { option in
            if wanted == .repeatLast {
                return zip(positions, option.workouts).reduce(0) { score, pair in
                    let prior = previous(context.days[pair.0]) ?? []
                    let same = zip(prior, pair.1).filter(==).count
                    return score + Set(prior).intersection(pair.1).count * (pair.1.count + 1) + same
                }
            }
            let relevant = zip(positions, option.workouts).filter { index, _ in
                profile.targetDay == nil || profile.targetDay == context.days[index].day
            }
            return profile.requested.intersection(relevant.flatMap { $0.1 }).count
        }
        if let most = hits.max(), most > 0 {
            options = zip(options, hits).compactMap { option, count in count == most ? option : nil }
        }

        for target in [wanted] + defaults + HybridFormat.allCases {
            if let chosen = options.first(where: { $0.format == target }) {
                return chosen.workouts
            }
        }
        throw WorkoutError.noCandidates
    }

    private func lazyDynamicFallback(positions: [Int], allowed: Set<String>) throws -> [[String]] {
        let slice = positions.map { context.days[$0] }
        guard let fallback = DynamicWeekComposer.compose(
            days: slice,
            preferences: context.preferences,
            directive: context.directive,
            history: context.history,
            fixedMoveIDs: context.fixed,
            bank: context.bank,
            seed: context.seed,
            availableIDs: context.available,
            avoidMoveIDs: context.avoid,
            priorRefreshAvoidIDs: context.prior,
            independentDays: true,
            cardioByDay: context.cardioByDay
        ) else { throw WorkoutError.noCandidates }
        for (day, plan) in zip(slice, fallback) {
            let expected = context.stationCount(for: day)
            guard acceptable(plan.moveIDs, for: day, expectedCount: expected, allowed: allowed) else {
                throw WorkoutError.noCandidates
            }
        }
        return fallback.map(\.moveIDs)
    }

    private func previous(_ day: SearchDay) -> [String]? {
        guard context.avoid[day.day, default: []].isEmpty, context.prior[day.day, default: []].isEmpty else { return nil }
        let calendar = WeeklyPlanner.calendar()
        let session = context.recent.first { log in
            log.session.kind == day.kind
                && Self.weekdays[calendar.component(.weekday, from: log.session.scheduledAt) - 1] == day.day
        }?.session
        return session?.items.map(\.exercise.id)
    }

    private func singleTool(_ kind: WorkoutKind) -> Bool {
        profile.scope.includes(kind) && context.ranking?.flow == .singleTool
    }

    private func equipmentLimit(for kind: WorkoutKind) -> Int {
        kind == .strength && !singleTool(kind) ? 2 : 1
    }

    func sessionEquipment(for day: ComposedDay) -> Set<String>? {
        guard context.ranking != nil else { return nil }
        let equipment = context.preferences.equipment
        if day.kind == .zone2 {
            return equipment.contains("Air Bike") ? equipment.subtracting(["Air Bike"]) : nil
        }
        guard singleTool(day.kind) else { return nil }
        let tools = day.moveIDs.compactMap { moves[$0] }.flatMap(\.gear)
        return equipment.intersection(Set(tools).union(["Bodyweight", "Mat"]))
    }

    // The same limits must apply to exercise swaps and to stations added during a resize.
    var omittedForEdits: Set<String> {
        guard context.ranking != nil, profile.avoidNoise || profile.avoidLunges || profile.singleTool else { return [] }
        return Set(moves.values.lazy.filter { !$0.allowed(by: profile) }.map(\.id))
    }

    // Repeats and fallback proposals must pass the same checks as fresh selections.
    private func acceptable(_ ids: [String], for day: SearchDay, expectedCount: Int, allowed: Set<String>) -> Bool {
        guard allowed.isSuperset(of: ids), context.valid(day, expectedCount: expectedCount, ids) else { return false }
        let list = ids.compactMap { moves[$0] }
        guard list.count == ids.count, let first = list.first, let last = list.last,
              Set(list.map(\.family)).count == ids.count,
              Set(list.flatMap(\.gear)).count <= equipmentLimit(for: day.kind) else { return false }
        for (i, move) in list.enumerated() {
            guard fits(move, slot: i, count: list.count, kind: day.kind) else { return false }
            if i > 0 && !move.canFollow(list[i - 1], in: day.kind, bank: context.bank) { return false }
        }
        return day.kind != .hiit || list.count == 1 || first.canFollow(last, in: .hiit, bank: context.bank)
    }

    private func fits(_ move: HybridMovement, slot: Int, count: Int, kind: WorkoutKind) -> Bool {
        switch kind {
        case .strength:
            if slot > 0 { return !move.ballistic }
            if move.pattern == "hinge" { return move.hipExtension }
            return move.leg || move.press || move.row
        case .hiit:
            if shortRest && move.floor { return false }
            if longWork && (move.floor || move.impact || move.slow || move.coordination || move.ballistic) {
                return false
            }
            if slot == count - 1 { return HybridRole.finish.accepts(move) }
            if move.slow || (slot >= 2 && (move.coordination || move.ballistic)) {
                return false
            }
            return !move.floor
        case .zone2:
            return false
        }
    }

    private var lastLiftIncludedCombo: Bool {
        context.recent.first { $0.session.kind == .strength }?.session.items.contains {
            moves[$0.exercise.id]?.pattern == "combination"
        } ?? false
    }

    private func select(
        _ day: SearchDay,
        count: Int,
        pool: [HybridMovement],
        format: HybridFormat,
        used: Set<String>,
        firstLift: [String]?
    ) -> [String]? {
        let isLift = day.kind == .strength
        if isLift {
            guard count >= 2, format != .trunk || count >= 3 else { return nil }
        } else if count < 4 {
            // Long intervals can leave room for just one work bout. A simple
            // station can fit, but two punches with separation cannot.
            guard format == .easy || format == .tool || (count >= 2 && format == .aerobic) else { return nil }
        }

        // On a single-day refresh the other lift is outside this menu. Keep its
        // place in the progression by looking at the full training calendar.
        let firstScheduled = [2, 3, 4, 5, 6, 7, 1].first { context.preferences.weekdays[$0] == .strength }
        let first = firstScheduled.map { Self.weekdays[$0 - 1] == day.day } ?? false
        var roles = format.roles(count, first: first, kind: day.kind, emphasis: context.directive.emphasis)
        if format == .opposing && profile.upperPair && count >= 4 { roles[2] = .upper }

        // With only two or three slots, distribute the main patterns between days.
        if isLift && format == .whole && count <= 3 {
            if first {
                roles[1] = pool.contains(where: \.row) ? .row : .push
            } else if let id = firstLift?.first, let lead = moves[id] {
                roles[1] = lead.pattern == "hinge" ? .knee : .hinge
            }
        }

        // Some travellers only have a lateral raise in the entire push pool. Rotate lower-body leads,
        // and keep upper work in the accessories when there is no loadable press or push-up.
        if format == .whole && !pool.contains(where: \.press) {
            roles[0] = first ? .squat : .hinge
            roles[1] = .upper
            if count > 3 {
                for index in 2..<(count - 1) { roles[index] = .variety }
                if first {
                    // A prone pull already trains the trunk. Finish there instead of stacking
                    // back extensions or making the athlete stand up for a final crunch.
                    let standingPull = pool.contains { $0.pattern == "pull" && !$0.floor }
                    roles[standingPull ? count - 2 : count - 1] = .pull
                }
            }
        }

        // A curl earns a pull tag but cannot take the week's only row. Pair the two lower
        // patterns across days so we can keep a stable first lift and vary its accessories.
        if format == .whole, isLift, count >= 4 {
            if let firstLift, let id = firstLift.first, let lead = moves[id] {
                if roles[1] == .leg {
                    roles[1] = lead.pattern == "hinge" ? .knee : .hinge
                }
                let pulled = firstLift.contains { moves[$0]?.row == true }
                if !pool.contains(where: \.row) {
                    // No loadable row in this kit. Keep the first day's postural work without
                    // prescribing a second rear fly to fill the same role in the second session.
                    roles[2] = .variety
                } else if !pulled {
                    roles[2] = .row
                } else if count == 4 && !lastLiftIncludedCombo {
                    roles[2] = roles[1]
                    roles[1] = .linked
                }
            } else if roles[2] == .pull && pool.contains(where: \.row) {
                roles[2] = .row
            }
        }

        // An isolation move may fill a later accessory slot. It cannot lead a session
        // presented as a press or row. Rebalance days that did not promise a specific lead.
        if isLift && roles[0] == .row && !pool.contains(where: \.row) && format == .upper {
            roles[0] = .press
            if count > 2 { roles[1] = .pull }
        }
        if isLift && roles[0] == .press && !pool.contains(where: \.press) && format == .simple {
            roles[0] = .hinge
            if count > 2 { roles[1] = .push }
        }

        let effort = context.resolvedEffort(for: day.kind)
        let repeating = (isLift ? profile.strength : profile.circuit) == .repeatLast
        let familiar = repeating ? self.previous(day) ?? [] : []
        let previous = context.avoid[day.day, default: []]
        let prior = context.prior[day.day, default: []]
        // Explicit variety lets the existing exposure cost rotate the lead too.
        let freshLead = context.ranking?.variety == .fresh
            && profile.scope.includes(.strength)
        let keepLead = !freshLead && isLift && previous.isEmpty && prior.isEmpty && effort != .easier
        let lead = keepLead ? context.history.anchors[day.day] : nil
        let tools = profile.tools(day.kind)
        let gentle = effort == .easier && (context.ranking != nil || isLift || profile.scope != .strength)
        let local = profile.scope.includes(day.kind)
        // Reserve the named movement for the scheduled day, including when a different
        // session could also use it. Otherwise an earlier day spends the request.
        let reserved = profile.targetDay != nil && profile.targetDay != day.day
        let requested = local && !reserved ? profile.requested.subtracting(used) : []
        let limit = equipmentLimit(for: day.kind)
        let only = format == .tool

        let candidates = pool.filter { m in
            if reserved && profile.requested.contains(m.id) { return false }
            if isLift && !m.gear.isDisjoint(with: ["Battle Ropes", "Jump Rope", "Air Bike", "Slam Ball"]) { return false }
            if format == .bilateral && (m.oneLeg || m.id.contains("kickstand") || m.id.contains("staggered")) { return false }
            if format == .easy && (m.impact || m.coordination || m.ballistic || m.rule.isWeighted) { return false }
            if format == .simple && (m.coordination || m.ballistic) { return false }
            if only && !m.gear.isEmpty && m.gear.isDisjoint(with: tools) { return false }
            if format == .tool && day.kind == .strength && profile.singleTool && m.floor { return false }
            return true
        }

        // Use the saved kit, before any note-specific exclusions. Otherwise people
        // training on the same date see the same ranking across very different gyms.
        let kit = context.savedEquipment.sorted().joined(separator: "|")
        let draw = "\(context.seed)/\(kit)/\(day.day)/\(format.rawValue)/"
        // Taking the lifter to the mat too early removes every standing row.
        // Keep those options open without overriding a requested move or anchor.
        let rowSlot = format == .whole && candidates.contains { $0.row && !$0.floor }
            ? roles.firstIndex(of: .row) : nil

        typealias Candidate = (move: HybridMovement, score: Double)
        func higherScore(_ a: Candidate, _ b: Candidate) -> Bool {
            a.score == b.score ? a.move.id < b.move.id : a.score > b.score
        }
        var ranks = [[Candidate]]()
        for (index, role) in roles.enumerated() {
            var list = [Candidate]()
            for m in candidates {
                if !fits(m, slot: index, count: count, kind: day.kind) { continue }
                // Where no loaded press exists, a prone accessory in slot two leaves
                // only prone exercises to choose from for the rest of the workout.
                if role == .upper && index == 1 && format == .whole && m.floor { continue }
                let exact = role.accepts(m)
                if !exact {
                    // A small kit can substitute a prone pull in a non-leading general slot.
                    let replaceable = (role == .row && index > 0 && m.pattern == "pull" && format != .opposing)
                        || (role == .press && index > 0 && m.pattern == "push" && format != .opposing)
                        || ([.hinge, .squat, .knee].contains(role) && m.leg)
                        || ((role == .push || role == .pull || role == .upper) && m.pattern != "core" && format == .tool)
                        || (role == .single && index > 0 && m.leg)
                        || (role == .linked && format == .whole && m.pattern == "pull")
                    if !replaceable { continue }
                }
                if role == .implement && m.gear.isDisjoint(with: tools) { continue }
                // Removing one disallowed move must not redraw scores for every later candidate.
                var rng = WeekGenerator(seed: draw + String(index) + "/" + m.id)
                var score = Double.random(in: 0..<8, using: &rng)
                if !exact { score -= 70 }
                // Save the lateral strike for the second station. Rotate the front kick first.
                if role == .kick && m.id == "side-kick" { score += index == 0 ? -45 : 45 }
                if role != .core {
                    if format == .upper && !m.rule.focus.contains("upper-body") { score -= 24 }
                    if format == .lower && !m.rule.focus.contains("lower-body") { score -= 24 }
                }
                if exact && m.id == lead && index == 0 { score += 140 }
                if m.floor, let rowSlot, index < rowSlot { score -= Self.floorBeforeRowCost }
                if previous.contains(m.id) { score -= 90 }
                if prior.contains(m.id) { score -= 32 }
                if used.contains(m.id) { score -= 60 }
                score -= cost[m.id, default: 0]
                if recentFamilies.contains(m.family) { score -= Self.familyWeight }
                if !m.gear.isDisjoint(with: tools) {
                    score += only ? 48 : 7
                    if tools.count > 1 && m.gear.isSuperset(of: tools) { score += 12 }
                }
                if gentle {
                    score -= Double(m.rule.skillPoints) * 4
                    if m.rule.isWeighted && tools.isEmpty { score -= 24 }
                }
                if isLift {
                    if index == 0 {
                        if m.rule.isWeighted { score += effort == .harder ? 12 : 3 }
                        if m.coordination { score -= 6 }
                    }
                    if (role == .push && m.press) || (role == .pull && m.row) { score += 3 }
                    if m.gear.isEmpty && role == .core { score += 1 }
                    if role != .core && m.pattern == "core" { score -= 18 }
                    if role != .core && context.directive.emphasis.contains(where: m.matches) { score += 16 }
                } else if role == .finish && m.floor {
                    score += Self.finishBonus
                }
                if local, let ranking = context.ranking, ranking.emphasis.isEmpty {
                    score += ranking.adjustment(for: m.rule)
                }
                list.append((m, score))
            }
            if list.isEmpty { return nil }
            list.sort(by: higherScore)
            ranks.append(list)
        }

        enum RowPriority { case fresh, actual, substitute }
        let reserveRow = familiar.isEmpty && format == .whole && roles.contains(.row)
        var budget = 0
        var selected = [HybridMovement]()
        var families = Set<String>()

        func search(_ gear: Set<String>, _ priority: RowPriority) -> Bool {
            let position = selected.count
            if position == count {
                if only {
                    let hits = selected.filter { !$0.gear.isDisjoint(with: tools) }.count
                    if hits < (profile.singleTool && isLift ? 2 : 1) { return false }
                }
                return true
            }
            // Recompute coverage from the current branch so a rejected lift spends no bonus.
            var candidates = ranks[position]
            if local, var ranking = context.ranking, !ranking.emphasis.isEmpty {
                ranking.emphasis = ranking.emphasis.filter { target in
                    selected.count(where: { $0.rule.coachTargets?.contains(target.rawValue) == true }) < 2
                }
                if !ranking.emphasis.isEmpty || !ranking.fatigue.isEmpty {
                    for i in candidates.indices {
                        candidates[i].score += ranking.adjustment(for: candidates[i].move.rule)
                    }
                    candidates.sort(by: higherScore)
                }
            }
            var nextRank = candidates.map(\.move)
            // Preserve stable order inside each group. Favor a different demand even if a
            // second high-knee variation has a different exercise family in the catalog.
            func prefer(_ matches: (HybridMovement) -> Bool) {
                nextRank = nextRank.filter(matches) + nextRank.filter { !matches($0) }
            }
            if !isLift {
                if position > 0 && position < 3 {
                    let seen = Set(selected.map(\.pattern))
                    prefer { !seen.contains($0.pattern) }
                }
                // Favor large, rhythmic stations until at least two thirds of the circuit
                // drives movement. Preserve the simple finish and the priority of feasibility.
                let needsRhythm = position < count - 1 && selected.filter(\.rhythmic).count * 3 < count * 2
                if needsRhythm { prefer(\.rhythmic) }
                prefer { cost[$0.id] == nil }
                if longWork { prefer(\.rhythmic) }
                if shortRest && !longWork { prefer { !$0.coordination && !$0.ballistic } }
                if shortRest || longWork { prefer { $0.gear.isEmpty } }
                if count < 4 && position == 0 {
                    if profile.circuit == .boxing { prefer(HybridRole.punch.accepts) }
                    if profile.circuit == .kicks { prefer(HybridRole.kick.accepts) }
                }
            }
            // A soft request can promote an eligible station without restricting the rest of the block.
            if context.ranking != nil && !tools.isEmpty && gear.isDisjoint(with: tools) {
                // A second implement or a floor transition can strand the requested lift one slot later.
                let next = position + 1
                if isLift, next < count, let target = ranks[next].lazy.map(\.move).first(where: {
                    roles[next].accepts($0) && !$0.gear.isDisjoint(with: tools)
                }) {
                    prefer { gear.union($0.gear).union(target.gear).count <= limit
                        && target.canFollow($0, in: .strength, bank: context.bank) }
                }
                prefer { roles[position].accepts($0) && !$0.gear.isDisjoint(with: tools) }
            }
            // A dumbbell lift using a bench needs two tools. Prefer a self-contained
            // option when it fits, without making a soft preference an exclusion.
            if isLift && context.ranking != nil && tools.count == 1 {
                prefer { $0.gear.isSubset(of: tools) && roles[position].accepts($0) }
            }
            // When a previous sequence is no longer admissible, keep familiar
            // movements inside the roles that still fit the new plan.
            if !familiar.isEmpty {
                prefer { familiar.contains($0.id) }
                if familiar.indices.contains(position) { prefer { familiar[position] == $0.id } }
            }
            // Within a legal role prefer explicit requests over our novelty heuristic.
            if !requested.isEmpty { prefer { requested.contains($0.id) && roles[position].accepts($0) } }

            for m in nextRank {
                if budget == 0 { return false }
                budget -= 1
                if roles[position] == .row && priority != .substitute {
                    if !m.row || (priority == .fresh && cost[m.id] != nil) { continue }
                }
                // A requested implement can return once after a bodyweight station.
                if !isLift && !gear.isEmpty && !m.gear.isEmpty && !(only && position == 2) { continue }
                if !isLift && m.rule.isWeighted && selected.last?.rule.isWeighted == true { continue }
                if !isLift && position == count - 1 && m.rule.isWeighted && selected.first?.rule.isWeighted == true { continue }
                if families.contains(m.family) { continue }
                // An overhead reach or chop may still start in a squat or lunge.
                if format == .whole && position >= 2 && m.kneeBend
                    && selected.suffix(2).allSatisfy(\.kneeBend) { continue }
                if let prev = selected.last, !m.canFollow(prev, in: day.kind, bank: context.bank) { continue }
                if !isLift && position == count - 1, let start = selected.first,
                   !start.canFollow(m, in: .hiit, bank: context.bank) { continue }
                let next = gear.union(m.gear)
                if next.count > limit { continue }
                selected.append(m)
                families.insert(m.family)
                if search(next, priority) { return true }
                families.remove(m.family)
                selected.removeLast()
            }
            return false
        }

        // Find a legal fresh row before falling back to a familiar row, then an accessory.
        let priorities: [RowPriority] = reserveRow ? [.fresh, .actual, .substitute] : [.substitute]
        for priority in priorities {
            budget = 2200
            if search([], priority) { return selected.map(\.id) }
        }
        return nil
    }
}
