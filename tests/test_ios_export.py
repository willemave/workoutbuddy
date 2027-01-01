"""The mobile export must keep catalog IDs, rules and checksums coherent."""
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from export_ios_catalog import export


class IOSExportTests(unittest.TestCase):
    def test_export_hashes_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = export(root / 'one')
            second = export(root / 'two')
            self.assertEqual(first, second)
            self.assertEqual(first['exerciseCount'], 3279)
            self.assertEqual(first['catalogSHA256'], hashlib.sha256((root / 'one/exercise_catalog.sqlite').read_bytes()).hexdigest())
            self.assertEqual(first['rulesSHA256'], hashlib.sha256((root / 'one/generation_rules.json').read_bytes()).hexdigest())

    def test_missing_or_duplicate_rules_fail_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rules = json.loads((ROOT / 'data/ios/generation_rules.json').read_text())
            rules['rules'][0]['exerciseID'] = 'invented-exercise'
            path = root / 'rules.json'
            path.write_text(json.dumps(rules))
            with self.assertRaises(ValueError):
                export(root / 'out', path)
            self.assertFalse((root / 'out/exercise_catalog.sqlite').exists())

    def test_every_type_has_eligible_rule(self):
        rules = json.loads((ROOT / 'data/ios/generation_rules.json').read_text())['rules']
        self.assertEqual({kind for rule in rules for kind in rule['kinds']}, {'strength', 'hiit', 'zone2'})
        self.assertTrue(all(rule['requiredEquipment'] and rule['cue'] for rule in rules))

    def test_full_catalog_partition_and_equipment_contract(self):
        rules = json.loads((ROOT / 'data/ios/generation_rules.json').read_text())
        if 'classifications' not in rules:
            self.skipTest('Full classification has not been exported yet')
        with sqlite3.connect(ROOT / 'skills/workoutbuddy/data/exercise_catalog.sqlite') as con:
            catalog_ids = {row[0] for row in con.execute('SELECT id FROM exercises').fetchall()}
        self.assertEqual(len(rules['classifications']), 3279)
        self.assertEqual({r['exerciseID'] for r in rules['classifications']}, catalog_ids)
        eligible = {r['exerciseID'] for r in rules['classifications'] if r['status'] == 'eligible'}
        self.assertEqual(eligible, {r['exerciseID'] for r in rules['rules']})
        self.assertGreater(len(eligible), 20)
        swift = (ROOT / 'ios/WorkoutCore/Sources/WorkoutCore/WeeklyPlanner.swift').read_text()
        for gear in rules['equipmentVocabulary']:
            self.assertIn('"' + gear + '"', swift)
        self.assertTrue(all(r.get('dose') in {'reps', 'reps-per-side'} for r in rules['rules'] if 'strength' in r['kinds']))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rules['classifications'].pop()
            path = root / 'rules.json'; path.write_text(json.dumps(rules))
            with self.assertRaisesRegex(ValueError, 'partition'):
                export(root / 'out', path)
            self.assertFalse((root / 'out/exercise_catalog.sqlite').exists())

    def test_model_manifest_pins_qwen35_and_chat_template(self):
        model = json.loads((ROOT / 'ios/WorkoutBuddy/Resources/model_manifest.json').read_text())
        self.assertEqual(model['id'], 'mlx-community/Qwen3.5-0.8B-4bit')
        self.assertRegex(model['revision'], r'^[0-9a-f]{40}$')
        names = {file['name'] for file in model['files']}
        self.assertTrue({'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'config.json', 'model.safetensors'}.issubset(names))
        for file in model['files']:
            self.assertRegex(file['sha256'], r'^[0-9a-f]{64}$')
            self.assertIn('/resolve/' + model['revision'] + '/', file['url'])
            self.assertGreater(file['bytes'], 0)


if __name__ == '__main__':
    unittest.main()
