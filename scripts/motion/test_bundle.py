import base64
from pathlib import Path
import tempfile
import unittest

from bundle_motions import CORE, embed
from motion_pack import index, workout_ids


class MotionBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = Path(temp.name) / "WorkoutBuddy.app"
        self.pack = self.app / "WorkoutCore_WorkoutCore.bundle/MotionsPack.bin"
        self.pack.parent.mkdir(parents=True)
        self.full = (CORE / "MotionsPack.bin").read_bytes()
        self.pack.write_bytes(self.full)
        self.key = base64.b64encode(bytes(range(32))).decode()

    def test_opt_in_keeps_every_coached_and_warmup_track(self):
        embed(self.app, "YES", self.key)
        starter = self.pack.read_bytes()
        ready = workout_ids(starter)
        self.assertTrue({"dead-bug", "staggered-push-up", "rowing", "jog-in-place", "wall-push-up"} <= ready)
        self.assertNotIn("spider-curl", ready)
        full = index(self.full)
        partial = index(starter)
        self.assertEqual(partial.keys() - ready, full.keys() - workout_ids(self.full))
        for key, (entry, _) in partial.items():
            self.assertEqual(entry, full[key][0])
        self.assertLess(len(starter), len(self.full))
        embed(self.app, "NO", self.key)
        self.assertEqual(self.pack.read_bytes(), self.full)

    def test_invalid_configuration_leaves_app_untouched(self):
        for flag, key in [("YSE", self.key), ("YES", ""), ("YES", "not-a-key"), ("YES", "AAAA")]:
            with self.subTest(flag=flag, key=key):
                with self.assertRaises(ValueError):
                    embed(self.app, flag, key)
                self.assertEqual(self.pack.read_bytes(), self.full)
        embed(self.app, "NO", "")
        self.assertEqual(self.pack.read_bytes(), self.full)
