# WorkoutBuddy iOS

Open `WorkoutBuddy.xcodeproj` and select the **WorkoutBuddy** scheme. The project
uses SwiftUI, iOS 27+, SQLite/FTS5 and on-device MLX inference.

## Build and run

Requirements: Xcode 26 or newer with the iOS SDK and Metal toolchain, Python 3, and XcodeGen
(`brew install xcodegen`). If Xcode reports a missing Metal compiler, run
`xcodebuild -downloadComponent MetalToolchain`.

From the repository root:

```sh
python3 scripts/export_ios_catalog.py
cd ios
xcodegen generate
open WorkoutBuddy.xcodeproj
```

Publish the initial asset release using the command below before a normal app launch.
Choose your signing team for a physical device. No team or credentials are committed.
Production startup downloads the exact model/catalog release pinned to the build.
The initial download is about 660 MB, with a size prompt and Wi-Fi default. Once
installed, planning and history work offline. Qwen inference runs on physical hardware. Simulator UI tests use the
real BGE search with a fixture for Qwen and isolated storage. Ordinary app launches use the R2 installer.

## Publish assets and build a release

The bucket and its existing custom domain must support anonymous HTTPS reads.
Configure an R2 S3 credential profile or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
in the build environment; never put credentials in app resources.

```sh
python3 -m venv .venv-release
.venv-release/bin/pip install -r scripts/requirements-release.txt
export WORKOUTBUDDY_R2_BUCKET='workoutbuddy-images'
export WORKOUTBUDDY_R2_ENDPOINT='https://86d5b634fb64cd2aa6b75ff6bc94ef6f.r2.cloudflarestorage.com'
export AWS_SHARED_CREDENTIALS_FILE="$HOME/.config/workoutbuddy/r2-upload.credentials"
export AWS_PROFILE='workoutbuddy-r2'  # current token expires November 16, 2026
# Optional: reuse the model downloaded during the local smoke test
export WORKOUTBUDDY_MODEL_CACHE="$PWD/.cache/workoutbuddy/model-smoke/Models/da28692b5f139cb0ec58a356b437486b7dac7462"
ios/scripts/release.sh -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

The current upload profile is stored outside the repository with owner-only file
permissions. Replace it with a valid bucket-scoped token after expiration; do not
copy its contents into app resources. App downloads are public and do not expire
with the upload token.

The command validates inputs, tests, conditionally uploads immutable objects,
verifies every public download, bundles the manifest/pin, and builds Release.
For a signed archive, supply your normal Xcode destination/team/archive arguments.
Publishing assets does not publish an app to TestFlight or the App Store.

To prepare locally without publishing:

```sh
python3 scripts/ios_release.py --model-cache "$WORKOUTBUDDY_MODEL_CACHE"
```

To verify an already published build pin against R2 (downloads ~660 MB):

```sh
python3 scripts/verify_ios_release.py --public
```

The app pin is written only after successful publication. A Release build without
it fails intentionally. Public domain defaults to the existing
`workoutbuddy-images.willemsavenue.com`; model/catalog objects use the separate
`ios/` namespace. See [release design](../docs/initiatives/2026-11-14-ios-asset-releases.md)
for exact storage, versioning, interruption and rollback behavior.

## Checks

```sh
# Core tests (no MLX required)
cd ios/WorkoutCore && swift test

# From repository root: export, Python tests, Swift tests, Xcode UI tests
WORKOUTBUDDY_DESTINATION='platform=iOS Simulator,id=YOUR_SIMULATOR_UDID' ios/scripts/check.sh

# Compile the real-device MLX branch without installing or signing
xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme WorkoutBuddy \
  -destination 'generic/platform=iOS' -derivedDataPath ios/DerivedData \
  CODE_SIGNING_ALLOWED=NO build
```

`project.yml` is the project source. Regenerate the checked-in Xcode project after
adding source files. Swift package resolution is checked in. Development fixture resources are
reproducible exports; edit canonical catalog inputs or `data/ios/generation_rules.json`
and rerun the exporter. Never hand-edit the database. Release builds download its pinned R2 copy.

## Model pin and local smoke test

The app uses `mlx-community/Qwen3.5-0.8B-4bit`, pinned to revision
`da28692b5f139cb0ec58a356b437486b7dac7462`. The dependency pins are
`mlx-swift-lm` 2.31.3 and `mlx-swift` 0.31.3. Model files, including the separate
chat template, have individual SHA-256 checksums.

To reproduce the model manifest from the repository root:

```sh
python3 scripts/pin_ios_model.py \
  --repo mlx-community/Qwen3.5-0.8B-4bit \
  --revision da28692b5f139cb0ec58a356b437486b7dac7462
```

The **ModelSmoke** scheme runs the same reader on Apple Silicon. The two-argument
command runs the historical daily-planner comparison and caches about 652 MB of
verified model files on the first run. The Head 1 checks reuse that cache.

```sh
xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme ModelSmoke \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath ios/DerivedData \
  -configuration Release ONLY_ACTIVE_ARCH=YES CODE_SIGNING_ALLOWED=NO build
smoke=ios/DerivedData/Build/Products/Release/ModelSmoke
resources=ios/WorkoutBuddy/Resources
cache=.cache/workoutbuddy/model-smoke
"$smoke" "$resources/model_manifest.json" "$cache"
"$smoke" --head1-parity "$resources" "$cache"
"$smoke" --head1-breadth "$resources" "$cache" \
  scripts/evals/preference_breadth_suite_1274.json /tmp/head1-breadth.json
```

### Weekly planner and demo availability

After setup, the app generates the scheduled week automatically. On upgrade, it refreshes
unstarted sessions from older planners when planning the current week. Started sessions and
journal entries retain their saved movements and progress.

The [Head 1 reader](WorkoutBuddy/Services/LocalModel.swift)
applies the bundled 16-layer BF16 adapter and FP32 projection to the installed 4-bit Qwen model.
One pass over the preferences and weekly note produces 96 scores. The
[decision decoder](WorkoutCore/Sources/WorkoutCore/CoachDecision.swift) applies a 0.45 probability
cutoff to the seven movement restrictions. The planner checks the catalog, equipment and
schedule and saves the resulting workouts. No second model download is needed.

The build and runtime both verify the [bundled weights](WorkoutCore/Sources/WorkoutCore/Resources/Weekly/Decision/manifest.json).
A failed verification stops generation without replacing existing workouts.

The fallback search uses BGE-small-en-v1.5 through Core ML and the weekly adapter and
preference head. Its index retains all 3,279 exercise IDs and 1,700 sources, including
449 with multiple distinct movements. The app checks the index against the full
catalog before filtering candidates. It only offers routines whose movements have
installed workout demos. The same check applies to individual suggestions and swaps.
Equipment, timing, restrictions and history further narrow the choices.

The iOS target includes the Core ML package, the full index and the weekly Qwen
weights. The `WorkoutPlannerReference` package product contains the daily selector
and 106-card index used by training and historical comparisons.

The Core ML package and the row-aligned index live in `WeeklyAssets`. To rebuild them,
use `experiments/qwen-workout-sft/weekly/full_corpus/export_ios.py` with the pinned BGE
weights directory and an empty output directory. The catalog derives its identity from the active manifest. The build checks the compiler inputs and release
version. The runtime verifies the ordered metadata, vectors, encoder identity and head.

For a physical-device benchmark, use an unlocked iPhone with Developer Mode enabled and
a separately signed Debug bundle ID. Copy a dedicated copy of the verified release asset
directory into that app's `Documents/BenchmarkAssets`. Its layout is
`Releases/<release-pin SHA>/{exercise_catalog.sqlite,generation_rules.json}` and
`Models/<model digest>/` containing all files listed in the release manifest. Launch
with `--bge-week-benchmark` and copy back `Documents/weekly-benchmark.json` after it
contains two runs. A failure is written to `Documents/weekly-benchmark-error.txt`.
The device harness uses the app target’s reader. For the same test on a Mac, pass
the root containing the installed Releases and Models directories as the third path.

```sh
"$smoke" --head1-week-benchmark "$resources" ios/WeeklyAssets "$installed_assets" /tmp/head1-week.json
```

The harness verifies the installed assets before timing. Each pass starts with a fresh
history, loads Qwen, saves and reloads three workouts, checks that BGE stayed unloaded
and releases Qwen. Memory measurements include the process high-water mark, the highest
20 ms sample, and the footprint after generation and release.

## Layout

- `WorkoutCore`: models, SQLite adapters, weekly planner, eligibility, agent and HIIT timer.
- `WorkoutBuddy/App`: observable application state and app entry point.
- `WorkoutBuddy/Views`: Night Board UI — first-run setup (gear → week → all set), Today, strength session, interval timer, Done, Settings, journal and search. `Theme.swift` holds colors, fonts (Anton, JetBrains Mono, bundled under `Resources/Fonts`, OFL) and shared components.
- `WorkoutBuddy/Services`: MLX loader/download integrity and `IntervalSounds` (scheduled interval cues).
- `WorkoutBuddy/Resources`: published release pin/manifest, acknowledgements, and Debug fixtures.
- `WorkoutBuddyUITests`: isolated end-to-end simulator flow.

## Current scope

Setup runs once (gear, then a weekly schedule from a preset); after that
the app opens on Today and setup lives behind ⚙ Settings. HIIT is a simple interval
timer built ahead of time from the week (default 45 s on / 15 s rest, warm-up and
cool-down 2–5 min each); Zone 2 uses the same timer with one steady block. Strength
logs reps and weight set by set. Also: local journal, voice entry,
local summaries, JSON export and data deletion.

History is local and excluded from automatic cloud backup. Export it before
switching devices.

Library search combines a standard keyboard text field with voice search via `VoiceField`; notes and the standing
preference remain voice-only. Gear is picked from the list. `VoiceDictation` runs one microphone take and `SpeechRecognition` turns it into text on the device
with `DictationTranscriber` and our own word hints. The simulator has no dictation model, so there it uses
`SFSpeechRecognizer` with the Mac's microphone, or pass `--spoken "first phrase|second phrase"` to script each take.
To try a first run in the simulator, launch with `--uitesting --reset-test-state`; it uses the test planner.

The Library shows only exercises with an installed [3D workout demo](../scripts/motion/README.md).
Search by name or equipment. The count excludes warm-up variants, which the timer
can show separately. New plans and swaps use the equipment shown in the demo.
Saved workouts keep their original details and can still open with text and actions
if a demo is unavailable. The default build includes all reviewed demos offline. [Download builds](../docs/initiatives/2026-11-14-ios-asset-releases.md#optional-3d-library-download)
include the coached set and install the full library from a signed snapshot after
setup. Catalog image URLs remain metadata.
The app does not download illustrations. Initial planner setup still needs
a connection to download the model, catalog and rules.

Physical-device memory, model output quality and the 15–20-second generation
target require device testing. The first model load can take longer. HIIT tracks
time across background/relaunch. Interval cues (3-2-1 beeps, bell on each switch)
are scheduled on an AVAudioEngine player and use the `audio` background mode so
they play with the screen locked; they mix with music (no ducking). Verify on a
physical phone.
Strength has repetition guidance and estimated duration, not a countdown.

See [design and model research](../docs/initiatives/2026-11-14-ios-app-design.md).
