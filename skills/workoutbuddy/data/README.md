# WorkoutBuddy runtime data

`exercise_catalog.sqlite` is the sole generated corpus shipped with the skill.
It contains unique exercises, normalized metadata, aliases, and hosted image
URLs. It contains no workouts, routines, or external source records.

Every exercise has a movement description, a public `image_url`, and accessible
`image_alt`.

`workout_log.md` is mutable user history and is not part of the generated
catalog.
