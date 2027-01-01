import SwiftUI
import WorkoutCore

struct JournalView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @Environment(\.dynamicTypeSize) private var typeSize
    private var calendar: Calendar { WeeklyPlanner.calendar() }

    private var weekDays: [Date] { WeeklyPlanner.days(containing: model.today, calendar: calendar) }
    private var weekMinutes: Int { WeeklyPlanner.completedMinutes(logs: model.logs, now: model.today, calendar: calendar) }
    private var weekDoneCount: Int {
        weekDays.filter { model.logsByDay[WeeklyPlanner.dayKey($0, calendar: calendar)] != nil }.count
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                TopRule {
                    Button { dismiss() } label: {
                        Mono("← Back", size: 12)
                            .frame(minWidth: 44, minHeight: 44, alignment: .leading)
                            .contentShape(Rectangle())
                    }.buttonStyle(.plain)
                } trailing: {
                    Mono("\(model.logs.count) sessions", size: 11, color: Theme.dim)
                }
                .padding(.top, 8)

                Display("Journal", size: 52)
                    .padding(.top, 14)

                weekStrip.padding(.top, 14)
                weekTotals.padding(.top, 14)

                Rectangle().fill(Theme.rule).frame(height: 3).padding(.top, 16)

                if model.logs.isEmpty {
                    emptyState.padding(.top, 28)
                } else {
                    VStack(spacing: 0) {
                        ForEach(model.logs) { log in entryRow(log) }
                    }
                    .padding(.top, 4)
                    .padding(.bottom, 28)
                }
            }
            .padding(.horizontal, 22)
            .readableWidth()
        }
        .clipped()
        .nightBoardScreen()
        .toolbar(.hidden, for: .navigationBar)
    }

    private var weekStrip: some View {
        HStack(spacing: 5) {
            ForEach(weekDays, id: \.self) { date in
                let kind = model.preferences.weekdays[calendar.component(.weekday, from: date)]
                let isToday = calendar.isDate(date, inSameDayAs: model.today)
                let log = model.logsByDay[WeeklyPlanner.dayKey(date, calendar: calendar)]
                let label = weekDayAccessibilityLabel(date: date, isToday: isToday, kind: kind, done: log != nil)
                if let log {
                    NavigationLink { LogDetailView(log: log) } label: {
                        WeekDayTile(date: date, kind: kind, highlighted: false, logged: true, isToday: isToday, bordered: false)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(label)
                    .accessibilityHint("Opens journal entry")
                } else {
                    WeekDayTile(date: date, kind: kind, highlighted: false, logged: false, isToday: isToday, bordered: false)
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel(label)
                }
            }
        }
    }

    @ViewBuilder private var weekTotals: some View {
        let doneLabel = Mono("\(weekDoneCount) / \(max(1, model.preferences.workoutDays)) done",
                             size: 11, color: weekDoneCount > 0 ? Theme.green : Theme.dim)
        if typeSize.isAccessibilitySize {
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Display("\(weekMinutes)", size: 42)
                    Mono("min this week", size: 11, color: Theme.dim)
                }
                Mono("Goal \(model.preferences.weeklyMinutes) min", size: 10, bold: false, color: Theme.muted)
                doneLabel
            }
        } else {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Display("\(weekMinutes)", size: 42)
                VStack(alignment: .leading, spacing: 2) {
                    Mono("min this week", size: 11, color: Theme.dim)
                    Mono("Goal \(model.preferences.weeklyMinutes) min", size: 10, bold: false, color: Theme.muted)
                }
                Spacer(minLength: 8)
                doneLabel
            }
        }
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: 8) {
            Display("No workouts yet", size: 30, color: Theme.dim)
            Mono("Finish a session to start your private workout journal.", size: 11, bold: false, color: Theme.dim)
        }
    }

    private func entryRow(_ log: WorkoutLog) -> some View {
        let note = log.rawNote.trimmingCharacters(in: .whitespacesAndNewlines)
        let meta = String(localized: "\(log.actualMinutes) min · effort \(log.effort)/10")
        return NavigationLink { LogDetailView(log: log) } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Mono(journalDateLabel(for: log), size: 11, color: Theme.dim)
                        .multilineTextAlignment(.leading)
                    Spacer()
                    Image(systemName: "chevron.right")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Theme.muted)
                }
                if typeSize.isAccessibilitySize {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(log.session.kind.localizedTitle)
                            .font(Theme.display(26))
                            .foregroundStyle(Theme.color(for: log.session.kind))
                            .textCase(.uppercase)
                        Text(meta).font(Theme.mono(12, bold: true)).foregroundStyle(Theme.paper)
                    }
                } else {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Text(log.session.kind.localizedTitle)
                            .font(Theme.display(26))
                            .foregroundStyle(Theme.color(for: log.session.kind))
                            .textCase(.uppercase)
                        Spacer(minLength: 8)
                        Text(meta).font(Theme.mono(12, bold: true)).foregroundStyle(Theme.paper)
                    }
                }
                if !note.isEmpty {
                    Text(note)
                        .font(Theme.mono(12))
                        .foregroundStyle(Theme.dim)
                        .lineLimit(2)
                        .multilineTextAlignment(.leading)
                }
            }
            .padding(.vertical, 14)
            .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

struct LogDetailView: View {
    @Environment(\.dismiss) private var dismiss
    let log: WorkoutLog

    private var noteText: String { log.rawNote.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var summaryText: String { log.summary.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                TopRule {
                    Button { dismiss() } label: {
                        Mono("← Back", size: 12)
                            .fixedSize(horizontal: true, vertical: false)
                            .frame(minWidth: 44, minHeight: 44, alignment: .leading)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Back")
                } trailing: {
                    Mono(journalDateLabel(for: log), size: 11, color: Theme.dim)
                        .multilineTextAlignment(.trailing)
                }
                .padding(.top, 8)

                Display(log.session.kind.localizedTitle, size: 52, color: Theme.color(for: log.session.kind))
                    .padding(.top, 14)

                Text("\(log.actualMinutes) min · effort \(log.effort)/10")
                    .font(Theme.mono(13, bold: true))
                    .foregroundStyle(Theme.paper)
                    .padding(.top, 6)

                Rectangle().fill(Theme.rule).frame(height: 3).padding(.top, 14)

                if !log.actuals.isEmpty {
                    Mono("Movements", size: 11, color: Theme.dim)
                        .padding(.top, 16)
                        .padding(.bottom, 6)
                    ForEach(Array(log.actuals.enumerated()), id: \.element.id) { index, actual in
                        movementRow(index: index, actual: actual)
                    }
                }

                if !noteText.isEmpty {
                    noteCard(title: "Your note", body: noteText)
                        .padding(.top, 20)
                }
                if !summaryText.isEmpty && summaryText != noteText {
                    noteCard(title: "Summary", body: summaryText)
                        .padding(.top, 14)
                }

                Spacer(minLength: 28)
            }
            .padding(.horizontal, 22)
            .readableWidth()
        }
        .clipped()
        .nightBoardScreen()
        .toolbar(.hidden, for: .navigationBar)
    }

    private func movementRow(index: Int, actual: ExerciseActual) -> some View {
        let name = log.session.items.first(where: { $0.id == actual.id })?.exercise.displayName ?? actual.exerciseID
        return HStack(alignment: .top, spacing: 12) {
            Mono(String(format: "%02d", index + 1), size: 12, color: actual.completed ? Theme.green : Theme.muted)
                .padding(.top, 4)
            VStack(alignment: .leading, spacing: 4) {
                Text(name)
                    .font(Theme.display(22))
                    .foregroundStyle(actual.completed ? Theme.paper : Theme.dim)
                    .textCase(.uppercase)
                if actual.completed {
                    ForEach(actual.sets) { set in
                        if set.weight > 0 {
                            Text("\(set.reps) reps × \(set.weight, format: .number) \(log.weightUnit)")
                                .font(Theme.mono(12))
                                .foregroundStyle(Theme.dim)
                        } else {
                            Text("\(set.reps) reps")
                                .font(Theme.mono(12))
                                .foregroundStyle(Theme.dim)
                        }
                    }
                } else {
                    Mono("Skipped", size: 11, bold: false, color: Theme.muted)
                }
                if !actual.notes.isEmpty {
                    Text(actual.notes)
                        .font(Theme.mono(12))
                        .foregroundStyle(Theme.dim)
                }
            }
            Spacer(minLength: 8)
            Image(systemName: actual.completed ? "checkmark" : "minus")
                .font(.system(size: 12, weight: .bold))
                .foregroundStyle(actual.completed ? Theme.green : Theme.muted)
                .padding(.top, 6)
        }
        .padding(.vertical, 10)
        .overlay(alignment: .bottom) { Rectangle().fill(Theme.line).frame(height: 1) }
    }

    private func noteCard(title: LocalizedStringKey, body: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Mono(title, size: 10, color: Theme.ink)
            Text(body)
                .font(Theme.mono(13.5))
                .foregroundStyle(Theme.ink)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(16)
        .background(Theme.paper)
        .clipShape(RoundedRectangle(cornerRadius: Theme.cardRadius))
    }
}

private func journalDateLabel(for log: WorkoutLog) -> String {
    let timeZone = TimeZone(identifier: log.session.timeZoneID) ?? .current
    let sessionCalendar = WeeklyPlanner.calendar(timeZone: timeZone)
    let doneFormat = Date.FormatStyle(calendar: sessionCalendar, timeZone: timeZone)
        .weekday(.abbreviated).month(.abbreviated).day()
    let done = log.finishedAt.formatted(doneFormat)
    guard WeeklyPlanner.dayKey(log.finishedAt, calendar: sessionCalendar) != log.session.dayKey else { return done }
    let parts = log.session.dayKey.split(separator: "-").compactMap { Int($0) }
    guard parts.count == 3,
          let planned = sessionCalendar.date(from: DateComponents(year: parts[0], month: parts[1], day: parts[2], hour: 12)) else { return done }
    let weekdayFormat = Date.FormatStyle(calendar: sessionCalendar, timeZone: timeZone).weekday(.abbreviated)
    return String(localized: "\(planned.formatted(weekdayFormat)) plan · done \(done)")
}
