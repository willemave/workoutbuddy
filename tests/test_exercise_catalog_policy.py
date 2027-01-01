from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_exercise_library import is_valid_exercise, normalize_name  # noqa: E402


class ExerciseCatalogPolicyTests(unittest.TestCase):
    def test_static_yoga_poses_are_excluded(self) -> None:
        for raw_name in (
            "Warrior Three Pose",
            "Child's Pose",
            "Child's Pose Hips to Heels",
            "Child's Pose with Side Reach R",
            "Cat Cow",
            "Cat and Cow",
            "Chair Pose & Squeeze",
            "PIGEON POSE - LEFT LEG",
            "PIGEON HOLD",
            "Downward Dog",
        ):
            with self.subTest(raw_name=raw_name):
                self.assertFalse(is_valid_exercise(raw_name, normalize_name(raw_name)))

    def test_compound_strength_movements_are_retained(self) -> None:
        for raw_name in (
            "Downward Dog to Push Up",
            "Cobra Push Up",
            "Burpee to Plank to Downward Dog Ankle Touch",
            "Superman Pose",
        ):
            with self.subTest(raw_name=raw_name):
                self.assertTrue(is_valid_exercise(raw_name, normalize_name(raw_name)))


if __name__ == "__main__":
    unittest.main()
