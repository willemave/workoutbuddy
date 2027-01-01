import hashlib
import unittest

import numpy as np

from kinematics import bake
from motion_pack import HEADER, LENGTH, encode, index, workout_ids
from test_flight import track


class MotionPackTests(unittest.TestCase):
    def setUp(self):
        poses = np.zeros((3, 24, 3))
        poses[:, 0, 0] = [0.125, 0, -0.125]
        poses[:, 3, :] = [-0.25, 0.75, 0.125]
        poses[:, 13, :] = [0.50, 0.625, -0.25]
        poses[:, 21, :] = [0.875, 0.25, -0.375]
        self.clip = dict(id="example", alternating=True)
        bake(self.clip, poses, [0.5, 0, 0, 3])

    def test_both_sides_keep_all_sample_bits(self):
        original = encode([self.clip], legacy=True)
        compressed = encode([self.clip])
        self.assertEqual(HEADER.unpack_from(compressed)[1], 2)
        self.assertLess(len(compressed), len(original))
        for mirrored in (False, True):
            saved, step = track(original, "example", mirrored=mirrored)
            restored, interval = track(compressed, "example", mirrored=mirrored)
            self.assertEqual(interval, step)
            self.assertEqual(restored.tobytes(), saved.tobytes())

    def test_distinct_second_track_cannot_be_discarded(self):
        self.clip["mirrored"][0][0] = 1
        with self.assertRaisesRegex(ValueError, "example"):
            encode([self.clip])
        original = encode([self.clip], legacy=True)
        self.assertEqual(track(original, "example", mirrored=True)[0][0, 0, 0], 1)

    def test_import_rejects_resealed_truncated_or_extra_stream_data(self):
        valid = encode([self.clip])
        offset = index(valid)["example"][1]
        for raw in (valid[:-33], valid[:-32] + b"\0"):
            payload = raw[:offset] + LENGTH.pack(len(raw) - offset - LENGTH.size) + raw[offset + LENGTH.size:]
            with self.assertRaises(ValueError):
                workout_ids(payload + hashlib.sha256(payload).digest())
