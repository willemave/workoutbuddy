#!/bin/bash
set -euo pipefail
resources="$SRCROOT/WorkoutBuddy/Resources"
/usr/bin/env python3 "$SRCROOT/scripts/verify_weekly_bge.py" "$SRCROOT/WeeklyAssets" "$resources/release_manifest.json"
if [[ "$CONFIGURATION" == Release || -f "$resources/release_pin.json" ]]; then
  if [[ ! -f "$resources/release_pin.json" || ! -f "$resources/release_manifest.json" ]]; then
    echo 'error: No published iOS asset release. Run ios/scripts/release.sh with your R2 build credentials first.'
    exit 1
  fi
  /usr/bin/env python3 "$SRCROOT/../scripts/verify_ios_release.py" --resources "$resources"
fi
