# WorkoutBuddy iOS: first implementation

WorkoutBuddy creates a daily session from a fixed weekly plan, shows illustrated
exercise cards, and keeps a private journal on the device. This is a working
prototype and Xcode project, not an App Store release or a validated training
program.

## Product decisions

- Setup records a training goal and equipment. A normal Apple text field lets
  the person dictate equipment using the keyboard microphone. A local alias
  parser suggests equipment switches; the person confirms them. The parser is
  intentionally not trusted with negation or injury interpretation.
- Each weekday is Strength, HIIT, Zone 2, or Rest. Counts are derived from those
  seven choices. The weekly minute target is distributed across training days;
  integer remainders go to earlier training days, so allocations sum exactly.
- Weeks start Monday in the current device time zone. The screen offers dates
  in the current week. Skipping a day does not move it automatically. Completing
  only part of a session still occupies that planned day, while actual minutes
  are credited to the week in which it was logged. Settings affect new sessions.
- The optional five-minute Strength and HIIT warm-up adds to the daily target. Changing a draft’s duration leaves weekly preferences and other days intact. Strength estimates include work, recovery and transitions. Prescriptions use two to four sets for 15–60 minute targets. Actual reps, sets and weight are logged separately.
- HIIT preserves whole work/recovery pairs, including in a shorter final round. The main target includes a two-minute cool-down. Start,
  pause and reset persist to SQLite. Elapsed time uses timestamps, so it survives
  backgrounding and relaunch. There are no background audio notifications yet.
- Zone 2 is a conversational-effort target, not a measured heart-rate zone.
- Completion captures explicitly checked movements, actual duration, effort,
  per-movement notes, and strength sets/reps/weight. An optional dictated note
  is retained verbatim. A local-model summary is editable before saving.
- No account, cloud inference, analytics, HealthKit or sync is included. State is
  excluded from automatic device cloud backup; JSON export and data deletion
  are explicit. Apple Dictation uses the device's own OS settings and behavior.

## Data and ownership

`data/canonical` remains the catalog source of truth. The existing exercise-only
schema v2 and FTS5 index remain unchanged. `scripts/export_ios_catalog.py` builds
an independent bundled database, runs the existing production validator, checks
stable HTTPS image URLs and generation rule IDs, and emits SHA-256 metadata.
The app checks catalog and rule hashes before opening the catalog read-only.

`data/ios/generation_rules.json` is a separate, versioned prototype prescription
layer. The original prototype searched 3,279 exercises and used 20 for generation.
The [current iOS planner](../../ios/README.md#weekly-planner-and-demo-availability)
also checks for installed workout demos. The prescription layer owns
required equipment, allowed workout types, impact, exclusion tags and cues.
The old catalog's equipment and category labels contain errors and are never an
eligibility fallback. These prescriptions, image-to-movement matches and content
rights still need a human content review before release. Expansion should add
explicit rules, not infer safety or prescriptions from existing broad tags.

The bundled catalog is replaced with app releases. Personal state lives in
`Application Support/WorkoutBuddy/history.sqlite` with file protection, WAL and
`user_version`. One actor owns the state connection. Preferences, drafts, timer
state and completed logs are separate tables. Completion inserts the entire log
and deletes its draft in one transaction. Session IDs make retries idempotent;
unique date keys prevent two sessions occupying a planned day. The app snapshots
exercise details, image URLs, catalog/rules versions, preferences, local date
and time zone into each generated session. Historical display therefore survives
future catalog changes. Future canonical ID renames require an explicit redirect
migration for saved exclusions; that migration is not implemented in this v1.

## Local agent

`WorkoutTools` exposes eligible search, recent history and explicit log save.
The orchestrator invokes the two read tools, then makes one model call to choose
a compact JSON array of candidate indices. This keeps a 0.8B model's task small.
The parser accepts integer indices or their canonical numeric-string equivalents, with identical range, uniqueness and count checks. It does not implement an unconstrained autonomous tool-call loop. Swift owns
schedule, equipment filters, exclusions, repetitions and time budgets; the model
cannot invent exercise IDs, write SQL, save a completion or change the plan.

`TextModel` separates inference from planning. Qwen3.5 0.8B runs through pinned
`mlx-swift-lm` 2.31.3 and `mlx-swift` 0.31.3; thinking is disabled, prepared input is limited to 4,096 tokens, output is capped
at 220 tokens, and token generation checks cancellation and a 25-second deadline. Responses reaching the token cap are rejected. Inference cancels when the app leaves the active state; memory warnings unload the model after any in-flight call.
Model loading and a single Metal prefill cannot be interrupted at an exact time.
The 15–20-second UX target is unmeasured on a physical phone. Invalid or failed
model responses produce an explicitly labeled local-rules session. Cancellation
never becomes a fallback or an unintended saved draft.

The generator receives up to five recent journal summaries/raw notes and recent
completion IDs. Notes are untrusted prompt data. Hard movement exclusions are
separate controls; free text alone is not a reliable exclusion mechanism. The
completion summary has its own bounded prompt and provenance label. Raw text is
always retained; structured actuals come only from user input.

## Model research via Exa, 2026-11-14

| Candidate | Evidence and intended use |
| --- | --- |
| Qwen3.5 0.8B, MLX 4-bit | Selected by the user. The pinned Hugging Face revision has 625,229,487 bytes of weights and about 652 MB total downloaded files. The Swift MLXLLM adapter supports its qwen3_5 architecture and discards vision weights for text inference. Thinking is disabled using the bundled chat template. Device memory, selection and note quality still need evaluation. |
| Qwen3 1.7B, MLX 4-bit | Quality comparison candidate supported by the MLX registry. More memory and latency; no device benchmark yet. |
| Qwen3 0.6B | Smaller alternative initially considered; superseded by the user-selected Qwen3.5 0.8B. |
| Gemma 3 1B | Small Google alternative supported by the MLX registry. Requires a separate model artifact/license review and evaluation. |
| Gemma 4 E2B | Current Google mobile-family option. Google's small mobile memory figures refer to LiteRT-LM, not MLX. Effective parameters should not be mistaken for total memory footprint. |
| FunctionGemma 270M | Specialized tool-routing model; Google positions it as a base for task-specific fine-tuning. Not selected as the general workout-selection and note-summary model. |

Google's downloadable family is **Gemma**. Gemini Nano's documented local API is
Android AICore/ML Kit; it is not the MLX iOS integration used here.

Sources:
- [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [Pinned MLX model](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462)
- [MLX Swift 2.31.3](https://github.com/ml-explore/mlx-swift-lm/tree/2.31.3)
- [Qwen3.5 conversion card](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit)
- [Gemma overview and memory requirements](https://ai.google.dev/gemma/docs/core)
- [FunctionGemma](https://ai.google.dev/gemma/docs/functiongemma)
- [Gemini Nano platform](https://developer.android.com/ai/gemini-nano)

## Asset access

The app uses public HTTPS URLs already in the catalog, currently your R2 custom
domain. It also works with public S3 HTTPS object URLs; no AWS credentials are
embedded. Images use a bounded URL cache and ImageIO downsampling with an offline
placeholder. Network access is necessary for uncached illustrations and the
explicit model download. Model files are pinned by revision and SHA-256,
verified individually, cached across retries and excluded from backups.
Downloads are foreground/cancellable, not a background resumable transfer service.
Completed files are reused after an interrupted download; a partially downloaded
file is downloaded again.

## Validation and remaining decisions

The core package can run on macOS without MLX. Tests cover FTS input escaping and pagination,
equipment and exclusions, invalid model output, cancellation, exact weekly minute
allocation, calendar dates across DST, completion transaction/idempotency,
persistence after reopen, and timer accounting. UI tests exercise setup,
generation, completion, journal persistence and search. Build the generic iOS
device target to compile the real MLX branch; simulator generation deliberately
uses local rules.

Still to establish before release: the minimum supported phone and measured peak
RAM/latency; model selection/summary quality; richer and reviewed prescriptions;
source/illustration rights; whether to add exercise swaps, per-day duration
overrides, rest-day rescheduling, HealthKit or background timer cues. Signing and
App Store distribution are separate from local project setup.

## Verification on 2026-11-14

- Xcode 27.0 simulator build passed on an iPhone 17 Pro / iOS 26.5 runtime.
- Generic iOS device build passed with signing disabled, including the real MLX
  branch. No physical phone installation or inference benchmark was performed.
- 15 Swift core tests passed.
- 21 Python tests passed, including reproducible mobile export and invalid IDs.
- 3 simulator UI tests passed: setup/generation/log/relaunch/search; HIIT timer
  persistence; and strength input saving 12 reps at 18.5 kg with no countdown.
- Independent planning and implementation reviews used explicit Claude Opus 5.5.
  Verified findings changed eligibility, actual-set entry, interval rotation,
  strength estimates, completion navigation, model lifecycle and recovery paths.
- No commits, pushes, published assets or App Store distribution were performed.

The final Qwen3.5 0.8B revision also passed the `ModelSmoke` scheme on this Mac:
verified local weights/tokenizer loading, valid compact selection, a summary
preserving the sample note's knee discomfort, and the real catalog-backed planner
using AI without fallback. A representative load plus simple selection took about
1.6 seconds on this Mac; this does not establish iPhone latency or general model
quality. The initial object-shaped response was missing a closing brace, so the
runtime prompt now requests a compact index array. Malformed, incomplete,
duplicate or out-of-range selections still fail validation.

The final Opus 5.5 model-upgrade review found no blockers. It verified the local
chat-template loader, vision-weight filtering, stopping tokens and lossless
numeric-string normalization against the pinned package sources. Qwen3.5 ignores
the generic maxKVSize option; the effective bound is the explicit 4,096-token
input guard plus at most 220 output tokens. The smoke selections matched the
native candidate order, so they establish functioning inference and validation,
not improved exercise-selection quality; a shuffled-candidate quality evaluation
remains future work.
