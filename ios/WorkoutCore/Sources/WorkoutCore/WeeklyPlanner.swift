import Foundation

public enum WeeklyPlanner {
    public static func calendar(timeZone: TimeZone = .current) -> Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.firstWeekday = 2
        calendar.minimumDaysInFirstWeek = 4
        calendar.timeZone = timeZone
        return calendar
    }
    public static func dayKey(_ date: Date, calendar: Calendar = calendar()) -> String {
        let parts = calendar.dateComponents([.year, .month, .day], from: date)
        return String(format: "%04d-%02d-%02d", parts.year!, parts.month!, parts.day!)
    }
    public static func days(containing date: Date, calendar: Calendar = calendar()) -> [Date] {
        let start = calendar.dateInterval(of: .weekOfYear, for: date)!.start
        return (0..<7).compactMap { calendar.date(byAdding: .day, value: $0, to: start) }
    }
    public static func weekSeed(weekStartKey: String, salt: String? = nil) -> String {
        guard let salt, !salt.isEmpty else { return weekStartKey }
        return "\(weekStartKey)|\(salt)"
    }
    public static func minutes(for date: Date, preferences: TrainingPreferences, calendar: Calendar = calendar()) throws -> Int {
        try preferences.validate()
        let weekday = calendar.component(.weekday, from: date)
        guard let minutes = preferences.plannedMinutes(weekday: weekday) else { throw WorkoutError.weekComplete }
        return minutes
    }
    public static func completedMinutes(logs: [WorkoutLog], now: Date = .now, calendar: Calendar = calendar()) -> Int {
        let interval = calendar.dateInterval(of: .weekOfYear, for: now)!
        return logs.filter { interval.contains($0.finishedAt) }.reduce(0) { $0 + $1.actualMinutes }
    }
}

public enum EquipmentParser {
    public static let options = ["Bodyweight", "Mat", "Wall", "Dumbbell", "Kettlebell", "Bench", "Resistance Band", "Barbell", "Bike", "Air Bike", "Rower", "TRX", "Medicine Ball", "Slam Ball", "Battle Ropes", "Jump Rope", "Pull-up Bar", "Box / Step", "Sled", "Landmine", "Sliders", "Sandbag", "Climbing Rope", "Chair", "Agility Ladder"]
    /// Every piece of gear the text names.
    public static func suggestions(from text: String) -> Set<String> {
        let words = text.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        let normalized = " " + words.joined(separator: " ") + " "
        let airBikeModifiers: Set<String> = ["air", "assault", "fan"]
        let nonAirBikeWords = words.indices.filter { i in
            !((words[i] == "bike" || words[i] == "bikes") && i > 0 && airBikeModifiers.contains(words[i - 1]))
        }.map { words[$0] }
        let bikeNormalized = " " + nonAirBikeWords.joined(separator: " ") + " "
        let aliases: [String: [String]] = [
            "Bodyweight": ["bodyweight", "no equipment"], "Mat": ["mat"], "Wall": ["wall"],
            "Dumbbell": ["dumbbell", "dumb bell"], "Kettlebell": ["kettlebell", "kettle bell"],
            "Bench": ["bench"], "Resistance Band": ["band"], "Barbell": ["barbell"],
            "Bike": ["bike", "bicycle", "peloton"], "Rower": ["rower", "rowing machine"], "TRX": ["trx", "suspension"],
            "Air Bike": ["air bike", "airbike", "assault bike", "assaultbike", "fan bike", "fanbike"],
            "Medicine Ball": ["medicine ball", "med ball"], "Slam Ball": ["slam ball"],
            "Battle Ropes": ["battle rope"], "Jump Rope": ["jump rope", "skipping rope"],
            "Pull-up Bar": ["pull up bar", "pullup bar", "pull up", "pullup", "chin up"], "Box / Step": ["plyo box", "step platform", "aerobic step", "box jump", "step up"],
            "Sled": ["sled"], "Landmine": ["landmine"], "Sliders": ["slider", "glider"],
            "Sandbag": ["sandbag"], "Climbing Rope": ["climbing rope"], "Chair": ["chair"],
            "Agility Ladder": ["agility ladder"]]
        return Set(aliases.filter { key, terms in
            let haystack = key == "Bike" ? bikeNormalized : normalized
            return terms.contains(where: { haystack.contains(" " + $0 + " ") || haystack.contains(" " + $0 + "s ") })
        }.map(\.key)).union(["Bodyweight"])
    }
}

/// Turns a spoken request into Library search terms. The catalog search requires every word to match,
/// so "Show me squats with dumbbells." has to become "squats dumbbells".
public enum SpokenSearch {
    private static let filler: Set<String> = [
        "a", "an", "and", "any", "can", "do", "exercise", "exercises", "find", "for", "give", "have", "i", "i'd", "like", "look",
        "looking", "me", "movement", "movements", "my", "of", "please", "search", "some", "something", "show", "that", "the",
        "to", "um", "uh", "use", "uses", "using", "want", "with", "you"]

    /// Dictation can hear a plural as a possessive ("kettlebell swing's").
    public static func query(from speech: String) -> String {
        let words = speech.replacingOccurrences(of: "\u{2019}", with: "'").replacingOccurrences(of: "'s", with: "s").split(whereSeparator: \.isWhitespace)
            .map { $0.trimmingCharacters(in: .punctuationCharacters) }.filter { !$0.isEmpty }
        let terms = words.filter { !filler.contains($0.lowercased()) }
        return (terms.isEmpty ? words : terms).joined(separator: " ")
    }
}
