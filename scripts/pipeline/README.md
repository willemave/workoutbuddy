# Weekly content workflow

Run from the repository root on an Apple Silicon Mac with uv and Xcode. Use a fresh output directory per command. The lock separates the Core ML and MLX versions of Transformers.

```sh
p=scripts/pipeline
cli=$p/run_weekly_pipeline.py
uv run --locked --project "$p" "$cli" ingest "$p/examples.json"
uv run --locked --project "$p" "$cli" ingest --kind hiit "$VIDEO_URL"
uv run --locked --project "$p" "$cli" ingest --apply "$REVIEWED_JSON"
```

Pass a draft object or list as in [examples.json](examples.json), or yt-dlp metadata with chapters. A YouTube URL needs yt-dlp on PATH. Each chapter must name a move. For intros, repeated rounds, missing chapters or ambiguous aliases, prepare a reviewed draft with exact IDs. No transcript guessing. Use a coach-slug or video ID, a title, kind, and ordered moves. Optional fields are source_url (HTTPS), source_channel, notes, tags (strings) and added_at (ISO date). A fourth JSON-encoded string preserves Swift tuple decoding. Metadata ships with the source, so keep notes public. The compiler preserves the priority lift and can reorder supporting movements.

Supply 3–4 Strength moves with core last or a circular HIIT block of 3–15 stations. The HIIT cap uses a 60-second cycle and five minutes of prep and cooldown. The app controls rounds and manual timing. Unknown demands need review. Validation rejects duplicate sets within a kind. Dry run is the default. Apply replaces the local bank only after the entire batch passes with no motion gaps. Review changes before committing. A bank edit needs a matching catalog rebuild before the shipped-assets regression test will pass.

```sh
weights=.cache/workoutbuddy/qwen2b-trial/search/bge/weights/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
uv run --locked --project "$p" --extra export "$cli" rebuild-catalog --weights "$weights" --output "$OUT/catalog" --skip-coreml
uv run --locked --project "$p" --extra train "$cli" retrain --output "$OUT/search" --catalog "$OUT/catalog/WeeklyCatalog" --feedback "$p/feedback.json"
```

Use the pinned BAAI/bge-small-en-v1.5 snapshot. Warm vector caches reduce export time. Omit --skip-coreml to convert again. The reuse path checks the bundled manifest against Swift and verifies the model and tokenizer. Both paths write scratch assets only. Build 8 pins the manifest in Swift. A new catalog still needs a reviewed pin update and rebuilt binary for native use. Adding sessions does not require retraining.

Retrain only for search changes. It defaults to the current Weekly weights, copies Score unchanged, and uses the pinned Qwen cache or downloads the matching model. Use --weights for a different complete Weekly folder. Use --prepare-only to inspect generated data. Omit --feedback for synthetic replay only. [feedback.json](feedback.json) shows synthetic examples of the v1 contract. Each skip, swap or exclusion needs a reviewed replacement. The trainer warns and skips rows whose replacement classification is ineligible or ambiguous. Unknown IDs and eligible replacements assigned to the wrong workout kind still fail validation. Do not export free text, user identifiers or raw history. The trainer doubles correction examples. inputs.json records input hashes. No model is promoted.

```sh
uv run --locked --project "$p" "$cli" eval --smoke "$SMOKE" --pin "$PIN" --model "$MODEL" --native "$NATIVE" --output "$OUT/scores" --candidate "$OUT/search/weights"
uv run --locked --project "$p" python -m unittest discover -s "$p"
uv run --locked --project "$p" --extra export "$p/export_parity.py"
```

SMOKE is the built macOS ModelSmoke executable. PIN contains catalog_manifest.json, exercise_catalog.sqlite, generation_rules.json and model_manifest.json. MODEL contains Models with the installed Qwen revision. NATIVE contains WeeklyCatalog and WorkoutBGE.mlmodelc compiled by xcrun coremlcompiler compile from the matching package. Keep those constant when comparing adapters. Omit --candidate for a baseline. Pass --baseline with a prior output directory to reuse its traces after checking input and trace hashes. During iteration pass --dev-only to exclude the blind suite. Inspect the traces as well as scorecard.md. Keys and keywords measure search structure, not satisfaction of a custom request. Demos count slots in saved Strength and HIIT sessions including uncoached results.

The [difficulty suite](../../experiments/qwen-workout-sft/weekly/flow/difficulty.json) compares neutral, harder and easier Strength notes on the same two scheduled days with and without weights, including a prior week with logged kettlebell squats and push-ups. Each day must move in the requested direction or tie, with a strict change somewhere in each pair. Skill counts intermediate moves once and advanced moves twice. Check the saved sets per ten main minutes, skill tiers and dumbbell or kettlebell slots separately. These measure prescriptions, not perceived exertion or weight lifted. Standalone intensity notes adjust Strength only. Mixed focus and intensity requests still go through search.

The [frozen fixture](../../experiments/qwen-workout-sft/weekly/flow/blind_holdout_v1.json) is read-only. Never tune on it. Use the seven development suites for iteration. Reserve the blind comparison for a preselected candidate.
