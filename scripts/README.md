# WorkoutBuddy scripts

## Production path

The production dependency direction is intentionally one-way:

```text
data/canonical/*.json[l]
  -> version_canonical_data.py
  -> build_skill_database.py
  -> skills/workoutbuddy/data/exercise_catalog.sqlite
  -> validate_production_database.py
```

Commands:

```bash
python3 scripts/version_canonical_data.py --version <new-version>
python3 scripts/build_skill_database.py
python3 scripts/validate_production_database.py \
  --db skills/workoutbuddy/data/exercise_catalog.sqlite
```

For a reviewed exercise-image release, attach its immutable public URL before
versioning the canonical data:

```bash
python3 scripts/link_exercise_images.py --base-url <https-release-cards-url>
```

The command validates exact coverage between real exercise IDs and local PNG
cards, then writes `image_url` and accessible `image_alt` metadata.

`canonical_catalog.py` contains shared checksum, identity, count, and
referential-integrity validation. `build_skill_database.py` is the only release
database builder.

## Curation and model research

Importers append source records to `data/canonical/workouts.jsonl`. That file
and `workout_exercises.json` preserve source provenance for curation; neither is
read by the shipped database or CLI. The ML, Qwen, and Luna scripts write
research artifacts under `data/pipeline/`.

`run_ml_exercise_pipeline.py --data-version <new-version>` runs the gated
pipeline and uses `.cache/workoutbuddy/curation.sqlite` only as a disposable
promotion workspace. Once the gates pass, it exports accepted identities and
occurrences to canonical JSON, versions them, and invokes the release builder.

`build_workout_database.py` and `build_exercise_library.py` support that
curation/promotion step. Their disposable SQLite output is
`.cache/workoutbuddy/curation.sqlite`; they do not produce a shipped database.

Optional HTML review pages:

```bash
python3 scripts/build_summary_page.py
python3 scripts/build_corpus_navigator.py
```

The HTML pages and model reports are never inputs to the shipped SQLite build.
