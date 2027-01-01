import Foundation

enum StrengthEffort: String, Codable, Sendable {
    case harder, easier

    // Only consume a standalone intensity request. Keep focus, constraints and negations in search.
    init?(note: String) {
        let words = Set(note.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init))
        let filler: Set<String> = ["please", "make", "my", "the", "this", "week", "a", "bit", "little",
                                   "strength", "training", "workout", "workouts", "session", "sessions",
                                   "more", "slightly", "it", "i", "want", "to", "be", "days", "for",
                                   "than", "last", "them", "should", "go", "much"]
        let intent = words.subtracting(filler)
        guard !intent.isEmpty else { return nil }
        if intent.isSubset(of: ["heavy", "tough", "hard", "harder", "tougher", "challenging", "intense", "heavier"]) {
            self = .harder
        } else if intent.isSubset(of: ["gentle", "light", "easier", "lighter", "easy", "recovery", "deload", "gentler"]) {
            self = .easier
        } else { return nil }
    }
}

/// Identical rendering for the app, recorded search trajectories and preference pairs.
public struct WeeklyContext: Codable, Sendable {
    public let request: String
    public let equipment: [String]
    public let narration: String?
    public let lowImpact: Bool
    public let avoid: [String]
    public let recent: [String]
    public let fixed: [String]
    var isGeneralRequest: Bool {
        ["", "balanced", "general fitness", "strength", "endurance", "custom"]
            .contains(request.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
    }
    public var rendered: String {
        """
        Request: \(request)
        Equipment: \(equipment.sorted().joined(separator: ", ")) \((narration ?? "").prefix(250))
        Low impact requested: \(lowImpact). Avoid: \(avoid.sorted().joined(separator: ", ").prefix(400))
        Recent sessions: \(recent.isEmpty ? "none" : recent.joined(separator: "\n"))
        Already scheduled this week: \(fixed.isEmpty ? "none" : fixed.joined(separator: "\n"))
        """
    }
}

extension WorkoutAgent {
    // Include fixed days and rest days in the calendar so swapping a single
    // workout never changes which lift that weekday is meant to progress.
    static func strengthSlots(week: [Date], preferences: TrainingPreferences,
                              recent: [WorkoutLog]) -> [String: StrengthSlot] {
        let calendar = WeeklyPlanner.calendar()
        var priorities: [StrengthPriority] = [.lower, .push, .pull]
        let count = preferences.weekdays.values.filter { $0 == .strength }.count
        if let monday = week.first, count < priorities.count {
            // Reference date is a Monday. Count local calendar days across DST.
            let start = calendar.date(from: DateComponents(year: 2001, month: 1, day: 1)) ?? monday
            let days = calendar.dateComponents([.day], from: start, to: monday).day ?? 0
            let block = abs(days / 28)
            if count == 2 {
                priorities = [.lower, block.isMultiple(of: 2) ? .push : .pull]
            } else if count == 1 {
                priorities = [priorities[block % priorities.count]]
            }
        }
        var slots: [String: StrengthSlot] = [:]
        for date in week {
            let weekday = calendar.component(.weekday, from: date)
            guard preferences.weekdays[weekday] == .strength else { continue }
            let previous = calendar.date(byAdding: .day, value: -7, to: date).map { WeeklyPlanner.dayKey($0) }
            let prior = recent.first { $0.session.dayKey == previous && $0.session.kind == .strength }
            let anchor = prior?.session.items.first.flatMap { lead in
                prior?.actuals.contains { $0.id == lead.id && $0.completed } == true ? lead.exercise.id : nil
            }
            slots[WeeklyPlanner.dayKey(date)] = StrengthSlot(priority: priorities[slots.count % priorities.count], anchor: anchor)
        }
        return slots
    }

    /// The caller supplies the fixed neighbors from the same snapshot used to commit the result.
    public func generateWeek(dates: [Date], fixed: [WorkoutSession], preferences: TrainingPreferences,
                             model: any WeeklyDecisionModel, now: Date = .now,
                             index: any WeeklyRoutineSearching,
                             avoidRoutineIDs: Set<String> = [],
                             weekNote: String? = nil,
                             originalWeekNote: String? = nil,
                             seedSalt: String? = nil,
                             priorAvoidMoveIDs: [String: Set<String>] = [:]) async throws -> (sessions: [WorkoutSession], decision: WeeklyDecision) {
        guard !busy else { throw WorkoutError.busy }
        busy = true; defer { busy = false }
        try preferences.validate()
        let dates = dates.sorted()
        let calendar = WeeklyPlanner.calendar()
        let names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        let saved = try await history.drafts()
        func previous(_ date: Date, _ kind: WorkoutKind) -> WorkoutSession? {
            let key = WeeklyPlanner.dayKey(date, calendar: calendar)
            let weekday = calendar.component(.weekday, from: date)
            return saved.first {
                $0.dayKey == key && $0.kind == kind &&
                $0.preferences.plannedMinutes(weekday: weekday) == preferences.plannedMinutes(weekday: weekday)
            }
        }
        var days: [SearchDay] = try dates.map { date in
            let weekday = calendar.component(.weekday, from: date)
            guard let kind = preferences.weekdays[weekday], let minutes = preferences.plannedMinutes(weekday: weekday)
            else { throw WorkoutError.invalidPreferences }
            return SearchDay(names[weekday-1], kind, previous(date, kind)?.targetMinutes ?? minutes)
        }
        guard let first = dates.first, dates.allSatisfy({ calendar.isDate($0, equalTo: first, toGranularity: .weekOfYear) })
        else { throw WorkoutError.invalidPreferences }
        let composer = model.weeklyComposer
        let useStateScoring = await model.usesStateAnnotatedScoring
        let depth = useStateScoring ? 18 : 14
        // Extra exposure logs are for exercise rotation only; preserve the original
        // effort, progression, directive and prompt window.
        let rotationLogs = try await self.history.recent(limit: max(depth, HybridPlanner.rotationHistoryLimit))
        let recent = Array(rotationLogs.prefix(depth))
        let historyLines: [String]
        let fixedDays: [String]
        var scoringState: WeeklyScoringState?
        let sanitizedNote = (weekNote ?? "")
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        let baseContext = preferences.context.trimmingCharacters(in: .whitespacesAndNewlines)
        let requestText: String
        let effort = StrengthEffort(note: sanitizedNote)
        let pool = try DayPlan(rules: rules, demos: index.installedDemos ?? .bundled)
        for i in days.indices where days[i].kind == .strength {
            if weekNote == nil, let prior = previous(dates[i], .strength),
               (prior.plannerVersion ?? 0) >= Self.guidancePlannerVersion, prior.preferences == preferences {
                days[i].effort = prior.strengthEffort
            } else {
                days[i].effort = effort
            }
        }
        if sanitizedNote.isEmpty || effort != nil {
            requestText = preferences.context
        } else if baseContext.isEmpty {
            requestText = "This week: \(String(sanitizedNote.prefix(240)))"
        } else {
            requestText = "\(baseContext). This week: \(String(sanitizedNote.prefix(240)))"
        }
        func finalizeSession(
            date: Date,
            day: SearchDay,
            movements: [(Exercise, String)],
            method: String,
            title: String,
            sourceRoutineID: String,
            strengthEffort: StrengthEffort?,
            constraints: SessionConstraints?,
            coachingNote: String?,
            applyStrengthCues: Bool,
            exercises: [String: Exercise]
        ) throws -> WorkoutSession {
            var session = Self.render(
                manifest: manifest, date: date, preferences: preferences, now: now,
                kind: day.kind, minutes: day.minutes, movements: movements,
                method: method, reason: title
            )
            session.sourceRoutineID = sourceRoutineID
            session.constraints = constraints
            session.coachingNote = coachingNote
            let prior = previous(date, day.kind)
            if let coachingNote {
                if weekNote == nil, prior?.coachingNote == coachingNote {
                    session.originalCoachingNote = prior?.originalCoachingNote
                } else if originalWeekNote != coachingNote {
                    session.originalCoachingNote = originalWeekNote
                }
            }
            session.targetMinutes = prior?.targetMinutes
            session.strengthEffort = strengthEffort
            try pool.scale(&session, minutes: day.minutes, exercises: exercises, explicit: session.targetMinutes != nil)
            if let demos = index.installedDemos {
                for i in session.items.indices {
                    session.items[i].exercise = try demos.exercise(session.items[i].exercise)
                }
            }
            session.rationale = title
            // A replacement keeps today's choice. New settings and pre-guidance plans use the default.
            let keepChoice = (prior?.plannerVersion ?? 0) >= Self.guidancePlannerVersion && prior?.preferences == preferences
            let warmupEnabled = keepChoice ? prior?.warmup != nil : preferences.includeWarmup
            let warmupStyle = keepChoice ? (prior?.warmup?.style ?? preferences.warmupStyle) : preferences.warmupStyle
            pool.attach(&session, enabled: warmupEnabled, style: warmupStyle, exercises: exercises)
            guard session.totalSeconds <= day.minutes * 60 + (session.warmup?.totalSeconds ?? 0) else {
                throw WorkoutError.invalidProposal
            }
            if day.kind == .strength && applyStrengthCues {
                for i in session.items.indices {
                    session.items[i].instruction = Self.strengthCue(
                        for: session.items[i], recent: recent, first: i == 0, effort: strengthEffort
                    )
                }
            }
            session.weeklyCatalogSHA256 = index.catalogIdentity
            session.plannerVersion = composer.plannerVersion
            return session
        }
        let referenceDate = WeeklyPlanner.dayKey(WeeklyPlanner.days(containing: first)[0])
        let seed = WeeklyPlanner.weekSeed(weekStartKey: referenceDate, salt: seedSalt)
        let dynamicBank: UnifiedRuleBank?
        let reader: (any CoachDecisionReading)?
        switch composer {
        case .search: (dynamicBank, reader) = (model is DirectiveProvider ? pool.bank : nil, nil)
        case .coach(let active):
            guard let bank = pool.bank else { throw WorkoutError.noCandidates }
            (dynamicBank, reader) = (bank, active)
        }
        if let bank = dynamicBank {
            let activeDemos = index.installedDemos ?? .bundled
            let hybridMoves = HybridPlanner.movementCatalog(bank: bank, demos: activeDemos)
            let slots = Self.strengthSlots(week: WeeklyPlanner.days(containing: first), preferences: preferences, recent: recent)
            var dynamicDays = days
            for i in dynamicDays.indices {
                dynamicDays[i].strengthSlot = slots[WeeklyPlanner.dayKey(dates[i])]
            }
            // Carry prior session constraints and coaching note across single-day blank-note swaps (`weekNote == nil`).
            // Passing an explicit empty string `weekNote == ""` (e.g. Rebuild Week with blank note) resets the one-off note.
            var carriedConstraints: SessionConstraints? = nil
            var carriedNote: String? = nil
            if weekNote == nil {
                var mergedTags = Set<String>()
                var mergedGear: Set<String>? = nil
                var mergedLunges = false
                var mergedLowImpact = false
                var mergedExcludedIDs = Set<String>()
                for (date, day) in zip(dates, dynamicDays) {
                    guard let prior = previous(date, day.kind),
                          (prior.plannerVersion ?? 0) >= Self.guidancePlannerVersion,
                          prior.preferences == preferences else { continue }
                    if carriedNote == nil, let note = prior.coachingNote, !note.isEmpty {
                        carriedNote = note
                    }
                    if let priorOverlay = prior.constraints, !priorOverlay.isEmpty {
                        mergedTags.formUnion(priorOverlay.excludedTags)
                        mergedLunges = mergedLunges || priorOverlay.excludingLunges
                        mergedLowImpact = mergedLowImpact || priorOverlay.lowImpact
                        mergedExcludedIDs.formUnion(priorOverlay.excludedExerciseIDs)
                        if let gearCap = priorOverlay.allowedEquipment {
                            mergedGear = mergedGear?.intersection(gearCap) ?? gearCap
                        }
                    }
                }
                let candidate = SessionConstraints(excludedTags: mergedTags, allowedEquipment: mergedGear,
                                                   excludingLunges: mergedLunges, lowImpact: mergedLowImpact,
                                                   excludedExerciseIDs: mergedExcludedIDs)
                if !candidate.isEmpty { carriedConstraints = candidate }
            }
            let effectiveNote = sanitizedNote.isEmpty ? (carriedNote ?? "") : sanitizedNote
            let rawParts = [
                CoachingDirective.isGeneralRequest(baseContext) ? nil : baseContext,
                effectiveNote.isEmpty ? nil : effectiveNote
            ].compactMap { $0 }
            let rawUserText = rawParts.joined(separator: ". ")
            let hasExplicitRequest = !rawParts.isEmpty || carriedConstraints != nil
            let parsedNote = HybridNoteParser(rawUserText, days: dynamicDays, coach: reader != nil)
            let parsedMentions = parsedNote.mentions(in: hybridMoves)
            var permitted = preferences
            if let allowed = carriedConstraints?.allowedEquipment {
                permitted.equipment.formIntersection(allowed)
                permitted.equipment.insert("Bodyweight")
            }
            permitted.equipment.subtract(parsedMentions.barredTools)
            let intent: PlannerIntent?
            if let reader {
                let output = try await reader.coachDecision(for: rawUserText)
                try Task.checkCancellation()
                intent = try output.resolve(using: permitted, scopeHint: parsedNote.scope,
                                            toolLimit: parsedNote.toolLimit(parsedMentions))
            } else if let provider = model as? any DirectiveProvider {
                intent = try await provider.plan(
                    preferences: preferences, note: effectiveNote, days: dynamicDays,
                    parts: parsedNote, mentions: parsedMentions, allowLiteral: rawParts.count == 1 && carriedConstraints == nil,
                    required: hasExplicitRequest
                )
            } else {
                throw WorkoutError.modelUnavailable
            }
            if let intent {
                var directive = intent.directive
                    .mergingIndependentSafety(from: rawUserText, includeLowerBack: intent.ranking != nil)
                    .enriched(from: rawUserText, ownedEquipment: preferences.equipment)
                if let carriedConstraints {
                    directive = directive.mergingPriorConstraints(carriedConstraints)
                }
                let scoped = HybridNoteParser.scoped(
                    directive,
                    parts: parsedNote,
                    mentions: parsedMentions,
                    days: dynamicDays,
                    prepIDs: Set(activeDemos.prepTracks.keys),
                    ranking: intent.ranking
                )
                directive = scoped.directive
                var scopedPreferences = intent.ranking == nil ? permitted : intent.preferences
                let omitted = scoped.omittedExerciseIDs.union(carriedConstraints?.excludedExerciseIDs ?? [])
                scopedPreferences.excludedExerciseIDs.formUnion(omitted)
                let historySignals = HistorySignals.extract(from: recent, beforeWeekOf: first, calendar: calendar)
                let fixedMoveIDs = Set(fixed.flatMap { $0.items.map(\.exercise.id) })
                var availableIDs = try await catalog.allIDs()
                if let demos = index.installedDemos {
                    availableIDs.formIntersection(demos.availableIDs(
                        for: scopedPreferences.equipment, excluding: scopedPreferences.excludedTags.union(directive.safetyExclusionTags),
                        lowImpactOnly: scopedPreferences.lowImpactOnly || directive.lowImpact
                    ))
                }
                let isRebuild = seedSalt != nil || !avoidRoutineIDs.isEmpty
                var avoidMoveIDs: [String: Set<String>] = [:]
                var priorRefreshAvoidByDay: [String: Set<String>] = [:]
                if isRebuild {
                    for (date, day) in zip(dates, dynamicDays) {
                        // An explicit repeat request supersedes the usual Rebuild Week novelty bias.
                        if !sanitizedNote.isEmpty, intent.ranking?.format(for: day.kind) == .repeatLast { continue }
                        let key = WeeklyPlanner.dayKey(date, calendar: calendar)
                        if let prior = previous(date, day.kind) {
                            avoidMoveIDs[day.day] = Set(prior.items.map(\.exercise.id))
                        }
                        if let extraAvoid = priorAvoidMoveIDs[key], !extraAvoid.isEmpty {
                            priorRefreshAvoidByDay[day.day] = extraAvoid
                        }
                    }
                }
                // Preserve prior StrengthEffort when rebuilding/swapping without a new note and directive defers to auto.
                let effectiveDirective: CoachingDirective
                if effectiveNote.isEmpty && directive.effort == .auto,
                   let carried = dynamicDays.compactMap(\.effort).first {
                    effectiveDirective = CoachingDirective(
                        effort: carried == .harder ? .harder : .easier,
                        focus: directive.focus, gear: directive.gear, avoid: directive.avoid,
                        hiit: directive.hiit, zone2: directive.zone2, dayFocus: directive.dayFocus,
                        lowImpact: directive.lowImpact, preferredEquipment: directive.preferredEquipment,
                        emphasis: directive.emphasis
                    )
                } else {
                    effectiveDirective = directive
                }
                let hybridContext = HybridPlanner.Context(
                    days: dynamicDays,
                    parts: parsedNote,
                    mentions: parsedMentions,
                    preferences: scopedPreferences,
                    directive: effectiveDirective,
                    cardioByDay: scoped.cardioByDay,
                    history: historySignals,
                    recent: rotationLogs,
                    fixed: fixedMoveIDs,
                    bank: bank,
                    seed: seed,
                    savedEquipment: preferences.equipment,
                    available: availableIDs,
                    avoid: avoidMoveIDs,
                    prior: priorRefreshAvoidByDay,
                    ranking: intent.ranking
                )
                let planner = HybridPlanner(context: hybridContext, moves: hybridMoves)
                let composed: [ComposedDay]?
                do {
                    composed = try planner.compose()
                } catch WorkoutError.noCandidates where !hasExplicitRequest && intent.ranking == nil {
                    composed = nil
                }
                if let composed {
                    let moveIDs = Set(composed.flatMap(\.moveIDs)).union(pool.ids)
                    let exercises = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: moveIDs).map { ($0.id, $0) })
                    var winners: [String: RoutineCard] = [:]
                    let allowedGear = intent.ranking != nil && scopedPreferences.equipment != preferences.equipment
                        ? scopedPreferences.equipment : carriedConstraints?.allowedEquipment
                    let excludedForEdits = omitted.union(planner.omittedForEdits)
                    let sessions = try zip(dates, zip(dynamicDays, composed)).map { date, pair in
                        let (day, plan) = pair
                        let movements = try plan.moveIDs.map { id -> (Exercise, String) in
                            guard var ex = exercises[id] else { throw WorkoutError.noCandidates }
                            if let rule = pool.rules[id] { ex.equipment = rule.requiredEquipment }
                            let rawCue = pool.rules[id]?.cue ?? ""
                            let cue = rawCue.isEmpty ? ex.name : rawCue
                            return (ex, cue)
                        }
                        let method = effectiveNote.isEmpty ? "Qwen composer · on device" : "Qwen composer · personalized"
                        let cardID = "composed:\(WeeklyPlanner.dayKey(date)):\(day.kind.rawValue)"
                        var session = try finalizeSession(
                            date: date,
                            day: day,
                            movements: movements,
                            method: method,
                            title: plan.title,
                            sourceRoutineID: cardID,
                            strengthEffort: plan.strengthEffort,
                            constraints: scoped.sessionConstraints(
                                for: day.kind,
                                effective: effectiveDirective,
                                preferences: preferences,
                                allowedEquipment: allowedGear,
                                sessionEquipment: planner.sessionEquipment(for: plan),
                                omitted: excludedForEdits
                            ),
                            coachingNote: effectiveNote.isEmpty ? nil : effectiveNote,
                            applyStrengthCues: true,
                            exercises: exercises
                        )
                        session.openingPair = .init(session: session, ranking: hybridContext.ranking, moves: hybridMoves)
                        let cardMoves = session.items.map { RoutineCard.Move(id: $0.exercise.id, label: $0.exercise.name) }
                        winners[day.day] = RoutineCard(
                            id: cardID,
                            title: plan.title, kind: day.kind,
                            gear: Array(session.effectivePreferences.equipment).sorted(),
                            minutes: day.minutes,
                            source: "dynamic-composer",
                            moves: cardMoves,
                            isProgram: true,
                            priority: day.strengthSlot?.priority
                        )
                        return session
                    }
                    let decision = WeeklyDecision(
                        retrieval: [],
                        shortlists: [:],
                        winners: winners,
                        usedRequestQuery: !sanitizedNote.isEmpty,
                        stopReason: "dynamic_composer",
                        searchActions: [intent.trace],
                        poolSizes: [:],
                        dailyWinners: winners.mapValues(\.id),
                        weekScores: [],
                        weekOptions: [],
                        usedDynamicComposer: true
                    )
                    return (sessions, decision)
                }
            }
        }

        if useStateScoring {
            historyLines = recent.prefix(15).map { log in
                let moves = log.session.items.prefix(3).map { $0.exercise.name }.joined(separator: ", ")
                let note = log.rawNote.trimmingCharacters(in: .whitespacesAndNewlines)
                let noteSuffix = note.isEmpty ? "" : " Note: \(note.prefix(220))"
                return "\(log.session.dayKey) \(log.session.kind.rawValue): \(log.session.rationale) (\(moves)).\(noteSuffix)"
            }
            let completedSummaries = recent.prefix(18).map { log in
                CompletedSessionSummary(
                    date: log.session.dayKey,
                    kind: log.session.kind,
                    sourceRoutineID: log.session.sourceRoutineID,
                    title: log.session.rationale,
                    moves: log.session.items.map { $0.exercise.name },
                    note: log.rawNote
                )
            }
            let fixedSummaries = fixed.sorted { $0.dayKey < $1.dayKey }.map { session in
                let weekday = calendar.component(.weekday, from: session.scheduledAt)
                let dayName = names[max(0, min(6, weekday - 1))]
                let summary = RoutineCardMetadata.summary(for: session.items.map(\.exercise.id), rules: rules)
                return PlannedDaySummary(
                    day: dayName,
                    kind: session.kind,
                    id: session.sourceRoutineID ?? session.id.uuidString,
                    title: session.rationale,
                    region: summary.region,
                    moves: session.items.prefix(5).map { $0.exercise.name }
                )
            }
            fixedDays = fixedSummaries.map(\.renderedContextLine)
            let weeklyContext = WeeklyContext(request: requestText, equipment: Array(preferences.equipment),
                                              narration: preferences.equipmentNarration, lowImpact: preferences.lowImpactOnly,
                                              avoid: Array(preferences.excludedExerciseIDs.union(preferences.excludedTags)),
                                              recent: historyLines, fixed: fixedDays)
            scoringState = WeeklyScoringState(weeklyContext: weeklyContext, rules: days.contains { $0.effort != nil } ? pool.rules : rules,
                                              history: completedSummaries, fixedScheduled: fixedSummaries,
                                              referenceDate: referenceDate,
                                              hiitWorkSeconds: preferences.hiitWorkSeconds,
                                              hiitRestSeconds: preferences.hiitRestSeconds)
            if weeklyContext.isGeneralRequest {
                let slots = Self.strengthSlots(week: WeeklyPlanner.days(containing: first), preferences: preferences, recent: recent)
                for i in days.indices {
                    days[i].strengthSlot = slots[WeeklyPlanner.dayKey(dates[i])]
                }
            }
        } else {
            historyLines = recent.prefix(5).map {
                "\($0.session.dayKey) \($0.session.kind.title) \($0.actualMinutes)m effort \($0.effort)/10. \($0.session.items.prefix(4).map { $0.exercise.name }.joined(separator: ", ")). \(String($0.rawNote.prefix(220)))"
            }
            fixedDays = fixed.sorted { $0.dayKey < $1.dayKey }.map {
                "\($0.dayKey) \($0.kind.title): \($0.items.map { $0.exercise.name }.joined(separator: ", ").prefix(180))"
            }
        }
        let context = scoringState?.weeklyContext.rendered ?? WeeklyContext(
            request: requestText, equipment: Array(preferences.equipment),
            narration: preferences.equipmentNarration, lowImpact: preferences.lowImpactOnly,
            avoid: Array(preferences.excludedExerciseIDs.union(preferences.excludedTags)),
            recent: historyLines, fixed: fixedDays
        ).rendered
        let decision = try await WeeklySelection.choose(context: context, days: days, seed: seed, model: model,
                                                        available: catalog.allIDs(), index: index,
                                                        scoringState: scoringState,
                                                        hiitWorkSeconds: preferences.hiitWorkSeconds,
                                                        hiitRestSeconds: preferences.hiitRestSeconds,
                                                        avoidRoutineIDs: avoidRoutineIDs)
        let moveIDs = Set(decision.winners.values.flatMap { $0.moves.map(\.id) }).union(pool.ids)
        let exercises = Dictionary(uniqueKeysWithValues: try await catalog.exercises(ids: moveIDs).map { ($0.id, $0) })
        let sessions = try zip(dates, days).map { date, day in
            guard let card = decision.winners[day.day] else { throw WorkoutError.invalidProposal }
            let moves = try card.moves.map { move -> (Exercise, String) in
                guard let e = exercises[move.id] else { throw WorkoutError.noCandidates }
                return (e, move.label)
            }
            return try finalizeSession(
                date: date,
                day: day,
                movements: moves,
                method: decision.usedRequestQuery ? "Qwen weekly · searched your request" : "Qwen weekly · on device",
                title: card.title,
                sourceRoutineID: card.id,
                strengthEffort: day.effort,
                constraints: nil,
                coachingNote: sanitizedNote.isEmpty ? nil : sanitizedNote,
                applyStrengthCues: card.isProgram == true,
                exercises: exercises
            )
        }
        return (sessions, decision)
    }

    static func strengthCue(for item: WorkoutItem, recent: [WorkoutLog], first: Bool, effort: StrengthEffort? = nil) -> String {
        let prep = first ? "Warm up with an easy set of \(item.exercise.name) before logging. " : ""
        if effort == .easier { return prep + "Keep this set easy. Finish with several comfortable reps in reserve." }
        let start = "Aim for 8–12 controlled reps per set. Stop with a couple of good reps left."
        for log in recent where log.session.kind == .strength {
            guard let actual = log.actuals.last(where: { $0.exerciseID == item.exercise.id }) else { continue }
            if let index = log.session.items.firstIndex(where: { $0.id == actual.id }),
               log.session.ladderReps(at: index) != nil { continue }
            guard actual.completed, let last = actual.sets.last else { return prep + start }
            let summary = "Last time you logged " + actual.sets.map { String($0.reps) }.joined(separator: "/") + " reps. "
            let steady = "Repeat at a comfortable effort. Keep each rep controlled."
            guard let prior = log.session.items.first(where: { $0.id == actual.id }),
                  let target = prior.prescribedSets, log.effort <= 7,
                  actual.sets.count >= max(target, item.prescribedSets ?? target),
                  actual.sets.allSatisfy({ $0.weight == last.weight && $0.reps >= 8 }) else {
                return prep + summary + steady
            }
            if actual.sets.allSatisfy({ $0.reps >= 12 }) {
                let next = last.weight > 0 ? "If form felt solid, try the smallest weight increase and start at 8 reps."
                    : "Keep 12 clean reps and slow the lowering phase."
                return prep + summary + next
            }
            return prep + summary + "If form felt solid, add one rep to a set below 12 at the same load."
        }
        return prep + start
    }
}

protocol DirectiveProvider: WeeklyDecisionModel {
    func plan(
        preferences: TrainingPreferences, note: String, days: [SearchDay],
        parts: HybridNoteParser, mentions: HybridNoteParser.Mentions, allowLiteral: Bool, required: Bool
    ) async throws -> PlannerIntent?
}
