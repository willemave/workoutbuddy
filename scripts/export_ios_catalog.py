#!/usr/bin/env python3
"""Build and validate a reproducible iOS resource export without changing the skill DB."""
from __future__ import annotations
import argparse
from contextlib import closing
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from build_skill_database import build_database
from validate_production_database import validate

ROOT = Path(__file__).resolve().parents[1]

def export(output: Path, rules_path: Path = ROOT / 'data/ios/generation_rules.json') -> dict:
    rules = json.loads(rules_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / 'exercise_catalog.sqlite'
        canonical_catalog = ROOT / 'data/canonical/catalog.json'
        if canonical_catalog.exists():
            build_database(canonical_catalog, db)
        else:
            shutil.copyfile(ROOT / 'skills/workoutbuddy/data/exercise_catalog.sqlite', db)
        report = validate(db)
        if not report['ok']:
            raise ValueError(f'Catalog database failed validation: {report}')
        with closing(sqlite3.connect(db)) as connection:
            records = dict(connection.execute('SELECT id,image_url FROM exercises'))
            metadata = dict(connection.execute('SELECT key,value FROM catalog_metadata'))
        seen = set()
        for rule in rules['rules']:
            identifier = rule['exerciseID']
            if identifier in seen or identifier not in records:
                raise ValueError(f'Duplicate or unresolved exercise ID: {identifier}')
            seen.add(identifier)
            equipment = set(['Bodyweight', 'Mat', 'Wall', 'Dumbbell', 'Kettlebell', 'Bench', 'Resistance Band', 'Barbell', 'Bike', 'Air Bike', 'Rower', 'TRX', 'Medicine Ball', 'Slam Ball', 'Battle Ropes', 'Jump Rope', 'Pull-up Bar', 'Box / Step', 'Sled', 'Landmine', 'Sliders', 'Sandbag', 'Climbing Rope', 'Chair', 'Agility Ladder'])
            tags = {'impact','kneeling','floor-work','wrist-loading','knee-flexion','loaded-hinge','loaded-elbow-flexion','shoulder-elevation'}
            if set(rule['requiredEquipment']) - equipment or set(rule['exclusionTags']) - tags:
                raise ValueError(f'Unknown equipment or exclusion tag: {identifier}')
            if not rule['requiredEquipment'] or not rule['cue'] or not rule['kinds']:
                raise ValueError(f'Incomplete generation rule: {identifier}')
            if set(rule['kinds']) - {'strength','hiit','zone2'} or rule['impact'] not in {'low','high'}:
                raise ValueError(f'Invalid rule: {identifier}')
        if 'classifications' in rules:
            classified = rules['classifications']
            ids = [r['exerciseID'] for r in classified]
            if len(ids) != len(set(ids)) or set(ids) != set(records):
                raise ValueError('Classifications must partition the complete catalog exactly once')
            if any(r['status'] not in {'eligible', 'mobility', 'ambiguous', 'non-exercise', 'unsupported'} for r in classified):
                raise ValueError('Unknown classification status')
            if {r['exerciseID'] for r in classified if r['status'] == 'eligible'} != seen:
                raise ValueError('Eligible classifications and exported rules differ')
            if set(rules.get('equipmentVocabulary', [])) != equipment:
                raise ValueError('Equipment vocabulary differs from app contract')
        for rule in rules['rules']:
            if 'strength' in rule['kinds'] and rule.get('dose', 'reps') not in {'reps', 'reps-per-side'}:
                raise ValueError('Strength requires a repetition-based movement: ' + rule['exerciseID'])
        for identifier, url in records.items():
            parsed = urlparse(url)
            if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.query:
                raise ValueError(f'Image must have a public, stable HTTPS URL: {identifier}')
        manifest = {'schemaVersion': 1, 'catalogVersion': metadata['data_version'],
                    'rulesVersion': rules['version'], 'exerciseCount': len(records),
                    'eligibleCount': len(seen),
                    'catalogSHA256': hashlib.sha256(db.read_bytes()).hexdigest(),
                    'rulesSHA256': hashlib.sha256(rules_path.read_bytes()).hexdigest()}
        # Each file is atomically replaced; Xcode runs only after this command succeeds.
        for source, name in [(db,'exercise_catalog.sqlite'), (rules_path,'generation_rules.json')]:
            temporary = output / (name + '.tmp')
            shutil.copyfile(source, temporary)
            temporary.replace(output / name)
        temporary = output / 'catalog_manifest.json.tmp'
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        temporary.replace(output / 'catalog_manifest.json')
        return manifest

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'ios/WorkoutBuddy/Resources')
    print(json.dumps(export(parser.parse_args().output), indent=2))
