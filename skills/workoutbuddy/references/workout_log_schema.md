# Workout Log Format

Path:

```text
data/workout_log.md
```

Keep newest entries first under `## Entries`.

Entry template:

```markdown
### 2026-05-13 - 30-Min Mixed HIIT

- Status: completed
- Duration: 30 min
- Intensity: hard
- Categories: HIIT, Conditioning
- Equipment: dumbbells, TRX
- Source commands:
  - `./workoutbuddy.py moves --category HIIT --conditioning --limit 120 --json`
- Moves:
  - Dumbbell Swing - 40s
  - TRX Chest Press - 40s
- Modifications: none
- Rating:
- Notes:
```

Allowed `Status` values:

- planned
- completed
- partial
- skipped

Recommended `Intensity` values:

- recovery
- easy
- moderate
- hard
- max

When generating a new plan, read recent entries and summarize:

- Last 7 days of workouts
- Last hard day
- Repeated equipment or movement patterns
- Any notes about pain, fatigue, skipped days, or user preference

If `data/workout_log.md` does not exist, create it with:

```markdown
# Workout Log

Use newest entries first. Read this before generating new workouts.

## Entries
```
