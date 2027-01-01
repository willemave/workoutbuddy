---
name: workoutbuddy
description: Use WorkoutBuddy's exercise catalog and workout log to generate and record weekly workout plans. Trigger for HIIT, strength, conditioning, physical-therapy, recovery, equipment-based programming, exercise selection, random exercise variety, or logging completed workouts.
---

# WorkoutBuddy Exercise Programmer

Use this skill to build practical workouts from a unique exercise catalog and
to maintain continuity through the workout log.

## Packaged Files

```text
skills/workoutbuddy/
├── data/
│   ├── exercise_catalog.sqlite
│   └── workout_log.md
└── scripts/
    └── workoutbuddy.py
```

Run the CLI from the skill folder so it resolves the colocated database:

```bash
./scripts/workoutbuddy.py
```

The runtime database contains exercises only. It deliberately has no workout or
routine objects. Each exercise includes a description, difficulty, normalized
category/equipment/focus metadata, aliases, and a hosted illustration.

## Required Workflow

1. Read `data/workout_log.md` before programming a new workout or week.
2. Search the catalog before choosing exercises; do not invent exercises.
3. Build the workout from returned exercises, their metadata, and recent history.
4. Use `random` when the user wants variety or when a filtered pool needs a less
   repetitive selection.
5. Show every distinct programmed exercise illustration when `image_url` is
   present.
6. Include the CLI commands and key results when the user asks how the workout
   was assembled.
7. When the user reports completion, append one entry to `data/workout_log.md`.

## CLI

The commands are `categories`, `search`, and `random`. Use `--json` for agent
parsing. Responses contain native JSON arrays and objects; no field requires a
second JSON-decoding pass.

Discover every available category path and equipment value before filtering:

```bash
./scripts/workoutbuddy.py categories --json
```

Search by free text:

```bash
./scripts/workoutbuddy.py search "physical therapy shoulder mobility" --limit 30 --json
./scripts/workoutbuddy.py search "kettlebell core" --limit 40 --json
./scripts/workoutbuddy.py search "low impact lower body" --limit 40 --json
```

Search with exact metadata filters:

```bash
./scripts/workoutbuddy.py search --equipment kettlebell --focus core --difficulty medium --limit 40 --json
./scripts/workoutbuddy.py search --category "Physical Therapy" --focus core --difficulty easy --limit 40 --json
./scripts/workoutbuddy.py search --category HIIT --equipment bodyweight --difficulty hard --limit 60 --json
./scripts/workoutbuddy.py search --equipment dumbbell --focus "Upper Body" --limit 50 --json
```

Choose randomly from the same filtered pools:

```bash
./scripts/workoutbuddy.py random --equipment kettlebell --focus core --count 5 --json
./scripts/workoutbuddy.py random --category Conditioning --difficulty hard --count 6 --json
./scripts/workoutbuddy.py random "shoulder mobility" --difficulty easy --count 4 --json
```

Use `--seed <integer>` when a reproducible random sample is useful.

Every result includes:

```text
id, name, canonical_name, description
difficulty, difficulty_confidence
categories[], equipment[], focus[], aliases[]
image_url, image_alt
score
```

Search returns each exercise once even when it has many aliases.

## Query Strategy

Use free text for discovery and metadata filters for hard constraints:

- Free text searches names, aliases, exercise descriptions, categories,
  equipment, and focus metadata.
- `--category` matches normalized category paths such as `Physical Therapy`,
  `HIIT`, `Conditioning`, `Mobility`, or `Strength`.
- `--equipment` matches equipment such as `bodyweight`, `dumbbell`, `kettlebell`,
  `barbell`, `bench`, `mat`, `TRX`, `resistance band`, `medicine ball`, `battle
  ropes`, or `slam ball`.
- `--focus` matches areas such as `core`, `hinge`, `lower body`, `upper body`,
  `legs`, `glutes`, `back`, `shoulders`, `chest`, `arms`, `cardio`, or `power`.
- `--difficulty easy|medium|hard` is an exact filter.

For a well-rounded workout, retrieve several pools rather than one very broad
query. A kettlebell strength-and-conditioning session might use:

```bash
./scripts/workoutbuddy.py search --equipment kettlebell --focus hinge --difficulty medium --limit 20 --json
./scripts/workoutbuddy.py search --equipment kettlebell --focus core --difficulty medium --limit 20 --json
./scripts/workoutbuddy.py random --category Conditioning --equipment kettlebell --count 3 --json
./scripts/workoutbuddy.py search --category Mobility --difficulty easy --limit 15 --json
```

## Exercise Rendering Contract

When a result has `image_url`, place the illustration directly beneath the
exercise:

```markdown
### Turkish Get Up — 3 × 3/side
![Illustration demonstrating Turkish Get Up](https://example.com/turkish-get-up.png)
```

- Use the returned `image_alt` verbatim.
- Show each distinct exercise image once, even when the exercise repeats across
  rounds or circuits.
- Keep the image next to the exercise name, prescription, and coaching cue.
- Never invent or reconstruct an image URL.
- The illustration is a quick movement reference, not authoritative technique.
  For physical therapy, pain, or unfamiliar movements, rely on conservative
  coaching guidance.

## Programming Rules

Default regular week:

- Monday: lower-body strength plus a short finisher
- Tuesday: upper-body push/pull plus core
- Wednesday: Zone 2, mobility, or physical therapy
- Thursday: HIIT or mixed conditioning
- Friday: full-body strength
- Saturday: longer conditioning, circuit, hike, ride, or skill work
- Sunday: recovery, mobility, walking, and planning

Adjust from the log:

- Avoid repeating the same primary movement pattern within 48 hours when possible.
- Follow a hard lower-body day with upper body, mobility, or Zone 2.
- If two hard days were logged consecutively, prescribe recovery or low impact.
- Respect the user's equipment, time, pain, recovery, and intensity constraints.

For 30-minute HIIT:

- 3–5 minute warm-up
- 2–3 main blocks, commonly `40s/20s` or `45s/15s`
- 2–4 minute finisher
- 1 minute cooldown

For strength:

- Main movement pattern first
- Secondary push, pull, or unilateral movement
- Core or carry
- Optional short conditioning finisher

For physical therapy or recovery:

- Lower intensity and pain-free range
- 4–8 controlled exercises
- Clear side, tempo, and range notes
- Prefer primary sources from rehabilitation or instructional providers

## Logging

Use `references/workout_log_schema.md`.

When the user says they completed, skipped, modified, or rated a workout:

1. Capture the date, planned workout, completed exercises, duration, intensity,
   and known notes.
2. Use `null` for unknown fields instead of inventing details.
3. Append one compact Markdown entry under `## Entries` in
   `data/workout_log.md`.
4. Tell the user the log was updated.

Never overwrite the workout log.
