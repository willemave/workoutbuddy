#!/bin/bash
# Publishing is explicit; ordinary Xcode builds never upload or need R2 credentials.
set -euo pipefail
cd "$(dirname "$0")/../.."
python="${WORKOUTBUDDY_RELEASE_PYTHON:-.venv-release/bin/python}"
if [[ -n "${WORKOUTBUDDY_MODEL_CACHE:-}" ]]; then
  "$python" scripts/ios_release.py --model-cache "$WORKOUTBUDDY_MODEL_CACHE"
else
  "$python" scripts/ios_release.py
fi
"$python" -m unittest discover -s tests -p 'test_*.py'
"$python" scripts/test_workout_channel.py
(cd ios/WorkoutCore && swift test)
swift run --package-path ios/WorkoutCore AssetReleaseCheck \
  .cache/workoutbuddy/ios-release/publication.json .cache/workoutbuddy/ios-release-validation
"$python" scripts/publish_ios_release.py
(cd ios && xcodegen generate)
# Publication verifies every public object before installing the build's pin.
# Pass Xcode's signing/team/destination/archive options as arguments.
xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme WorkoutBuddy \
  -configuration Release WORKOUT_CONTENT_PUBLIC_KEY="${WORKOUT_CONTENT_PUBLIC_KEY:-}" "${@:-build}"
