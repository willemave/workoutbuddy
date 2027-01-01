import Foundation

public enum PhaseKind: String, Sendable {
    case warmup, work, rest, cooldown, steady
}

public struct TimerPhase: Sendable, Identifiable {
    public var id: Int
    public var title: String
    public var seconds: Int
    public var recovery: Bool
    public var kind: PhaseKind = .work
    /// 1-based HIIT round, when the phase belongs to one.
    public var round: Int? = nil
    public var warmupStepIndex: Int? = nil
    /// Index into `WorkoutSession.items` for work, rest and steady phases.
    public var itemIndex: Int? = nil
}

public struct IntervalTimerState: Codable, Sendable {
    public var startedAt: Date?
    public var elapsedBeforeStart: TimeInterval = 0
    /// Timeline seconds jumped past via `advance(by:)`; excluded from active workout time.
    public var skippedSeconds: TimeInterval = 0
    public init() {}
    private enum CodingKeys: String, CodingKey {
        case startedAt, elapsedBeforeStart, skippedSeconds
    }
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        startedAt = try container.decodeIfPresent(Date.self, forKey: .startedAt)
        elapsedBeforeStart = try container.decodeIfPresent(TimeInterval.self, forKey: .elapsedBeforeStart) ?? 0
        skippedSeconds = try container.decodeIfPresent(TimeInterval.self, forKey: .skippedSeconds) ?? 0
    }
    public var isRunning: Bool { startedAt != nil }
    /// Current position along the session timeline, including any skipped intervals.
    public func elapsed(at date: Date = .now) -> TimeInterval { elapsedBeforeStart + (startedAt.map { max(0, date.timeIntervalSince($0)) } ?? 0) }
    /// Active workout time spent running the timer, excluding skipped intervals.
    public func activeElapsed(at date: Date = .now, cappedAt maxPosition: TimeInterval? = nil) -> TimeInterval {
        let position = maxPosition.map { min(elapsed(at: date), max(0, $0)) } ?? elapsed(at: date)
        return max(0, position - skippedSeconds)
    }
    public mutating func start(at date: Date = .now) { if startedAt == nil { startedAt = date } }
    public mutating func pause(at date: Date = .now) { elapsedBeforeStart = elapsed(at: date); startedAt = nil }
    /// Skip only the unelapsed part, even when paused. A late tap must never skip work.
    public mutating func skipWarmup(_ block: WarmupBlock, at now: Date = .now) {
        let remaining = Double(block.totalSeconds) - elapsed(at: now)
        guard remaining > 0 else { return }
        advance(by: remaining)
        start(at: now)
    }

    /// Moves the timeline position forward without counting skipped seconds as active time.
    public mutating func advance(by seconds: TimeInterval) {
        let delta = max(0, seconds)
        elapsedBeforeStart += delta
        skippedSeconds += delta
    }
}

public struct TimerPosition: Sendable {
    public var index: Int
    public var remaining: TimeInterval
    public var phaseElapsed: TimeInterval
}

public enum IntervalTimeline {
    /// Includes a shorter final round when the target ends mid-circuit.
    public static func rounds(for session: WorkoutSession) -> Int {
        guard session.kind == .hiit else { return 0 }
        return session.items.map { $0.seconds / max(1, ($0.workSeconds ?? 30) + ($0.restSeconds ?? 30)) }.max() ?? 0
    }

    /// HIIT: warm-up, rounds of work/rest per move, cool-down.
    /// Zone 2: warm-up, one steady block per move, cool-down. Strength uses the timeline only for guided preparation.
    public static func phases(for session: WorkoutSession) -> [TimerPhase] {
        var phases: [TimerPhase] = []
        func append(_ title: String, _ seconds: Int, _ kind: PhaseKind, round: Int? = nil, item: Int? = nil, step: Int? = nil) {
            if seconds > 0 {
                phases.append(TimerPhase(id: phases.count, title: title, seconds: seconds, recovery: kind != .work,
                                         kind: kind, round: round, warmupStepIndex: step, itemIndex: item))
            }
        }
        if let block = session.warmup {
            phases.append(contentsOf: warmupPhases(for: block))
        }
        switch session.kind {
        case .strength:
            return phases
        case .zone2:
            append("Warm up · easy movement", session.warmupSeconds, .warmup)
            for (index, item) in session.items.enumerated() {
                append("Steady · \(item.exercise.name)", item.seconds, .steady, item: index)
            }
            append("Cool down · easy movement", session.cooldownSeconds, .cooldown)
        case .hiit:
            if session.warmup == nil {
                append("Warm up · easy movement", session.warmupSeconds, .warmup)
            }
            for round in 0..<max(0, rounds(for: session)) {
                for (index, item) in session.items.enumerated() {
                    guard round < item.seconds / max(1, (item.workSeconds ?? 30) + (item.restSeconds ?? 30)) else { continue }
                    append("Round \(round + 1) · \(item.exercise.name)", max(1, item.workSeconds ?? 30), .work, round: round + 1, item: index)
                    append("Recover", max(1, item.restSeconds ?? 30), .rest, round: round + 1, item: index)
                }
            }
            append("Cool down · easy movement", session.cooldownSeconds, .cooldown)
        }
        return phases
    }

    /// Guided standalone warm-up timeline (one phase per positive-duration step with contiguous IDs).
    public static func warmupPhases(for block: WarmupBlock) -> [TimerPhase] {
        var phases: [TimerPhase] = []
        for (index, step) in block.steps.enumerated() where step.seconds > 0 {
            phases.append(TimerPhase(id: phases.count, title: step.exercise.name, seconds: step.seconds, recovery: true, kind: .warmup, warmupStepIndex: index))
        }
        return phases
    }

    /// Standalone interval timer timeline: optional get-ready countdown followed by work/rest rounds (no trailing rest).
    public static func customPhases(workSeconds: Int, restSeconds: Int, rounds: Int, prepSeconds: Int = 0) -> [TimerPhase] {
        let work = max(1, workSeconds)
        let rest = max(0, restSeconds)
        let totalRounds = max(1, rounds)
        let prep = max(0, prepSeconds)
        var phases: [TimerPhase] = []
        if prep > 0 {
            phases.append(TimerPhase(id: phases.count, title: "Get ready", seconds: prep, recovery: true, kind: .warmup))
        }
        for round in 1...totalRounds {
            phases.append(TimerPhase(id: phases.count, title: "Round \(round)", seconds: work, recovery: false, kind: .work, round: round))
            if rest > 0 && round < totalRounds {
                phases.append(TimerPhase(id: phases.count, title: "Rest", seconds: rest, recovery: true, kind: .rest, round: round))
            }
        }
        return phases
    }

    public static func current(_ phases: [TimerPhase], elapsed: TimeInterval) -> (TimerPhase, Int)? {
        guard let position = position(phases, elapsed: elapsed) else { return nil }
        return (phases[position.index], Int(position.remaining.rounded(.up)))
    }

    public static func position(_ phases: [TimerPhase], elapsed: TimeInterval) -> TimerPosition? {
        var offset = max(0, elapsed)
        for (index, phase) in phases.enumerated() {
            let length = TimeInterval(phase.seconds)
            if offset < length { return TimerPosition(index: index, remaining: length - offset, phaseElapsed: offset) }
            offset -= length
        }
        return nil
    }

    /// Seconds from the start of the session to the start of each phase.
    public static func starts(_ phases: [TimerPhase]) -> [Int] {
        var result: [Int] = [], total = 0
        for phase in phases { result.append(total); total += phase.seconds }
        return result
    }

    /// Item IDs whose work or steady interval has been reached by `elapsed` seconds.
    public static func reachedItemIDs(for session: WorkoutSession, elapsed: TimeInterval) -> Set<String> {
        guard elapsed > 0 else { return [] }
        var offset: TimeInterval = 0
        var reached = Set<String>()
        for phase in phases(for: session) {
            if (phase.kind == .work || phase.kind == .steady),
               let index = phase.itemIndex,
               session.items.indices.contains(index),
               elapsed > offset {
                reached.insert(session.items[index].id)
            }
            offset += TimeInterval(phase.seconds)
        }
        return reached
    }
}
