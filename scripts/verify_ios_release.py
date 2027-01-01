#!/usr/bin/env python3
"""Read-only build gate: pin, bundled manifest, and optional public release proof."""
import argparse
import json
from pathlib import Path
from ios_release import ROOT, all_release_files, compressed_objects, validate_manifest
from publish_ios_release import verify_public


def verify(resources: Path, public: bool = False) -> dict:
    pin = json.loads((resources / 'release_pin.json').read_text())
    manifest_path = resources / 'release_manifest.json'
    release = validate_manifest(manifest_path.read_bytes(), pin)
    if public:
        for entry in [*all_release_files(release), *compressed_objects(release), pin]:
            verify_public({**entry, 'key': entry['url']})
    return pin


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources', type=Path, default=ROOT / 'ios/WorkoutBuddy/Resources')
    parser.add_argument('--public', action='store_true')
    args = parser.parse_args()
    print(verify(args.resources, args.public)['sha256'])
