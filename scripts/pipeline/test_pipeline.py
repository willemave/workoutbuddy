import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ingest_content as content
import run_weekly_pipeline as pipeline

HERE = Path(__file__).parent
CATALOG = content.ROOT / "ios/WeeklyAssets/WeeklyCatalog"


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bank = Path(self.temp.name) / "programs.json"
        self.original = content.PROGRAMS.read_bytes()
        self.bank.write_bytes(self.original)
        self.drafts = json.loads((HERE / "examples.json").read_text())

    def test_offline_day_rules_match_catalog(self):
        rules = json.loads((content.ROOT / "data/ios/generation_rules.json").read_text())["rules"]
        by_id = {rule["exerciseID"]: rule for rule in rules}
        path = content.ROOT / "ios/WorkoutCore/Sources/WorkoutCore/Resources/DayRules.json"
        subset = json.loads(path.read_text())
        self.assertEqual(len({row["exerciseID"] for row in subset}), len(subset))
        workout_rows = [row for row in subset if row.get("kinds")]
        self.assertEqual(workout_rows, [by_id[row["exerciseID"]] for row in workout_rows])

    def test_dry_run_and_promotion(self):
        first = self.drafts[:1]
        self.assertFalse(content.ingest(first, path=self.bank)["applied"])
        self.assertEqual(self.bank.read_bytes(), self.original)
        self.assertTrue(content.ingest(first, True, self.bank)["applied"])
        banks = json.loads(self.bank.read_bytes())
        self.assertEqual(banks["strength"][:-1], json.loads(self.original)["strength"])
        row = banks["strength"][-1]
        self.assertTrue(all(isinstance(item, str) for item in row))
        compiled = content.compile_programs(
            content.ROOT, content.catalog()[0], banks=banks
        )
        self.assertEqual(
            next(r for r in compiled if r["id"].endswith(first[0]["id"]))["tags"],
            ["balance"],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            content.ingest(first, True, self.bank)
        with self.assertRaisesRegex(ValueError, "Duplicate program"):
            content.ingest([dict(first[0], id="coach-other")], True, self.bank)

    def test_rejections(self):
        for moves, error in [
            ("push-up push-up squat", "Duplicate"),
            ("air-bike push-up squat", "ambiguous"),
            ("no-such-id push-up squat", "Unknown"),
            ("goblet-squat bent-over-row push-up", "clash"),
            ("push-up bird-dog squat", "Core"),
            ("push-up squat bird-dog", "station demands"),
            ("jump-squat punch jumping-jack", "HIIT"),
        ]:
            with self.subTest(moves=moves), self.assertRaisesRegex(ValueError, error):
                draft = dict(self.drafts[0], moves=moves.split())
                if error in ("HIIT", "station demands"):
                    draft["kind"] = "hiit"
                content.ingest([draft], True, self.bank)
        self.assertEqual(self.bank.read_bytes(), self.original)

    def test_gap_counts_block_entire_batch(self):
        available = content.motion_ids()
        self.assertGreaterEqual(len(available), 69)
        self.assertTrue({"glute-bridge", "high-knee-march", "hand-walkout", "inchworm-walkout"}.issubset(available))
        self.assertTrue({"dead-bug", "march-in-place", "glute-bridge-march", "leg-swing", "cat-camel"}.issubset(available))
        self.assertFalse({"easy-leg-swing", "easy-cat-camel", "bodyweight-clamshell", "supine-heel-tap",
                          "easy-march-in-place", "low-glute-bridge-march"} & available)
        self.assertEqual(content.ingest(self.drafts, path=self.bank)["motion_gaps"], [])
        extra = dict(
            self.drafts[1], id="coach-extra", moves=["squat", "push-up", "glute-bridge"]
        )
        with patch.object(
            content,
            "motion_ids",
            return_value=available - {"burpee", "plank", "glute-bridge"},
        ):
            report = content.ingest(self.drafts + [extra], True, self.bank)
        self.assertEqual(
            {r["exercise_id"]: r["frequency"] for r in report["motion_gaps"]},
            {"burpee": 1, "plank": 1, "glute-bridge": 2},
        )
        self.assertEqual(self.bank.read_bytes(), self.original)

    def test_feedback(self):
        data = json.loads((HERE / "feedback.json").read_text())
        turns = pipeline.feedback_turns(data, CATALOG)
        self.assertEqual(len(turns), 3)
        self.assertIn("Floor Press", json.loads(turns[0]["answer"])["search"]["Mon"])
        self.assertIn("Avoid: reverse-lunge", turns[2]["prompt"])
        data["corrections"][0]["replacement"] = "ab-crunch"
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(len(pipeline.feedback_turns(data, CATALOG)), 2)
        self.assertIn("ambiguous", logs.output[0])
        data["corrections"][0]["replacement"] = "walking"
        with self.assertRaisesRegex(ValueError, "unsuitable"):
            pipeline.feedback_turns(data, CATALOG)
        data["corrections"][0]["email"] = "private"
        with self.assertRaises(ValueError):
            pipeline.feedback_turns(data, CATALOG)

    def test_model_changed_in_place(self):
        root = Path(self.temp.name)
        model = root / "Models/revision/model.safetensors"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"original")
        entry = {"name": model.name, "sha256": pipeline.digest(model)}
        manifest = {"revision": "revision", "files": [entry]}
        pipeline.verify_model(root, manifest)
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Model checksum"):
            pipeline.verify_model(root, manifest)

    def test_cache_identity(self):
        inputs = {"database": "a", "WorkoutBGE.mlmodelc/weights/weight.bin": "b"}
        saved = dict(inputs, traces={}, candidate="old")
        saved["candidate/head.json"] = "old"
        self.assertEqual(pipeline.baseline_inputs(saved), inputs)
        for key in inputs:
            with self.subTest(key=key):
                changed = dict(saved)
                changed[key] = "changed"
                self.assertNotEqual(pipeline.baseline_inputs(changed), inputs)
                del changed[key]
                self.assertNotEqual(pipeline.baseline_inputs(changed), inputs)

    def test_difficulty_checks_detect_flat_weeks(self):
        profiles = {}
        for profile in ("floor", "weights", "logged"):
            for date in ("2027-04-05", "2027-04-08"):
                for index, variant in enumerate(("easier", "neutral", "harder")):
                    profiles[f"{profile} {date} {variant}"] = Counter(
                        programs=1, slots=4, seconds=1800, sets=13 + index,
                        intermediate=1 + index, weighted=2 + index if profile != "floor" else 0,
                    )
        self.assertTrue(all(pipeline.difficulty_checks(profiles).values()))
        profiles["weights 2027-04-05 easier"]["weighted"] = 0
        profiles["weights 2027-04-08 easier"]["weighted"] = 4
        profiles["logged 2027-04-08 harder"]["weighted"] = 0
        profiles["floor 2027-04-05 easier"]["advanced"] = 1
        profiles["floor 2027-04-08 harder"]["sets"] = 13
        failed = {name for name, ok in pipeline.difficulty_checks(profiles).items() if not ok}
        self.assertEqual(failed, {"bodyweight skill", "weighted slots", "logged weighted slots", "set density"})

    def test_scorecard_and_leakage(self):
        case = json.loads((pipeline.FLOW / "blind_holdout_v1.json").read_text())[0]
        with self.assertRaisesRegex(ValueError, "Blind"):
            pipeline.check_split([{"prompt": case["preferences"]["context"]}])
        result = pipeline.scorecard(
            {
                "cases": {
                    "baseline": Counter(weeks=1),
                    "candidate": Counter(weeks=1, strength=2),
                }
            }
        )
        self.assertIn("| cases | baseline | 0/1", result)
        self.assertIn("| cases | candidate | 0/1 | 0/2", result)

    def test_youtube_chapters(self):
        source = Path(self.temp.name) / "chapters.json"
        source.write_text(
            json.dumps(
                {
                    "id": "fixture0001",
                    "title": "Sample",
                    "channel": "Fixture",
                    "chapters": [{"title": name} for name in self.drafts[0]["moves"]],
                }
            )
        )
        (draft,) = content.read_drafts(str(source), "strength")
        self.assertEqual(draft["source_channel"], "Fixture")
        self.assertEqual(draft["moves"], self.drafts[0]["moves"])
        self.assertTrue(content.ingest([draft], True, self.bank)["applied"])

    def test_duration_and_ambiguous_name(self):
        with self.assertRaisesRegex(ValueError, "20 minutes"):
            content.validate_order("hiit", [str(i) for i in range(16)], {})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            content.resolve("Kettlebell Row", "strength", *content.catalog())
        with self.assertRaisesRegex(ValueError, "priority|compatible"):
            draft = dict(
                self.drafts[0], moves=["abdominal-chop", "reverse-lunge", "push-up"]
            )
            content.ingest([draft], True, self.bank)

    def test_reject_unexpected_metadata(self):
        with self.assertRaisesRegex(ValueError, "metadata"):
            content.ingest([dict(self.drafts[0], priority="lower")], True, self.bank)
        self.assertEqual(self.bank.read_bytes(), self.original)
