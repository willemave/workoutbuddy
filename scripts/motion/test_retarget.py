import unittest

import numpy as np
from retarget import fit, track


def standing():
    joints = [[0, 0, 0]]
    for sign in (-1, 1):
        x = sign * 0.12
        joints.extend(
            [
                [x, 0, 0],
                [x, -0.42, 0.06],
                [x, -0.86, 0],
                [x, 0.52, 0],
                [x, 0.24, 0.10],
                [x, 0.24, 0.36],
            ]
        )
    return np.tile(joints, (121, 1, 1))


class ObservationTests(unittest.TestCase):
    def setUp(self):
        frames = standing()[::2]
        frames[:, [3, 9], 1] += 0.25 * np.sin(np.linspace(0, np.pi, len(frames))[:, None]) ** 2
        self.samples = [
            {"seconds": i / 30, "joints": frame.tolist()}
            for i, frame in enumerate(frames)
        ]

    def test_requires_valid_full_rep(self):
        for bad in ([], [[0, 1, 2]] * 12, [[np.nan, 1, 2]] * 13):
            for index in (0, -1):
                with self.subTest(index=index, joints=len(bad)):
                    samples = list(self.samples)
                    samples[index] = dict(samples[index], joints=bad)
                    with self.assertRaises(ValueError):
                        track(samples, False, 0, 2)
        frozen = [dict(row, joints=self.samples[0]["joints"]) for row in self.samples]
        with self.assertRaisesRegex(ValueError, "motion"):
            track(frozen, False, 0, 2)

    def test_requires_distinct_frames_across_the_whole_interval(self):
        repeated = list(self.samples)
        repeated[10] = repeated[9]
        for samples in (repeated, self.samples[::4], self.samples[8:], self.samples[:-6],
                        self.samples[:10] + self.samples[20:]):
            with self.assertRaises(ValueError):
                track(samples, False, 0, 2)

    def test_brief_dropout_preserves_elapsed_time(self):
        samples = self.samples[:20] + self.samples[23:]
        samples[7] = dict(samples[7], joints=[])
        full = track(self.samples, False, 0, 2)
        result = track(samples, False, 0, 2)
        self.assertAlmostEqual(result[:, 3, 1].argmax() / (len(result) - 1), 0.5, places=2)
        np.testing.assert_allclose(result, full, atol=0.001)


class GroundedFitTests(unittest.TestCase):
    def test_false_width_change_cannot_turn_into_a_step(self):
        frames = standing()
        # Side views can make Vision spread the ankles during a stationary squat.
        frames[:, 9, 0] += 0.26 * np.sin(np.linspace(0, np.pi, len(frames))) ** 2
        with self.assertRaisesRegex(ValueError, "lateral"):
            fit(frames, "none")

    def test_knee_raises_cannot_turn_into_squats(self):
        for ankle in (3, 9):
            frames = standing()
            frames[:, ankle, 1] += 0.42 * np.sin(np.linspace(0, np.pi, len(frames)))
            with self.assertRaisesRegex(ValueError, "foot lift"):
                fit(frames, "none")

    def test_backward_step_eases_into_contacts(self):
        frames = standing()
        step = np.sin(np.linspace(0, np.pi, len(frames))) ** 2
        frames[:, [3, 9], 1] += 0.26 * step[:, None]
        frames[:, 9, 2] -= 0.55 * step
        poses, support, metrics = fit(frames, "none")
        self.assertEqual(support, 0)
        self.assertLess(metrics["max_ankle_step_m"], 0.04)
        self.assertLess(poses[60][47], -0.50)
        np.testing.assert_allclose(poses[0], poses[-1], atol=1e-8)
