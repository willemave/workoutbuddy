#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 scripts/export_ios_catalog.py
python3 -m unittest discover -s tests -p 'test_*.py'
(cd ios/WorkoutCore && swift test)
(cd ios && xcodegen generate)
xcodebuild -project ios/WorkoutBuddy.xcodeproj -scheme WorkoutBuddy \
  -destination "${WORKOUTBUDDY_DESTINATION:-platform=iOS Simulator,name=iPhone 17 Pro}" \
  -derivedDataPath ios/DerivedData CODE_SIGNING_ALLOWED=NO test
