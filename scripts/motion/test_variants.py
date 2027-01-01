import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from motion_pack import encode, index
from test_flight import (
    PACK, ankle_angles, flights, ground_load, knee_deviation, loaded_pressure, segment_clearance, support_edge, track,
)
from variants import add_variant, add_variants


class VariantTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "exercises.json"
        self.squat = dict(id="wide-hold", family="squat", stance="wide", arms="forearms_out", depth="hold",
                          seconds=4, yaw=15, cues=["Settle low", "Keep heels down", "Hold", "Breathe"])
        self.press = dict(id="dip-press", family="press", legs="dip", arms="drive", grip="neutral", seconds=2,
                          yaw=30, cues=["Rack", "Dip", "Drive", "Reach overhead"])

    def test_new_ids_get_their_own_supports_timing_and_grips(self):
        self.source.write_text(json.dumps([self.squat, self.press]))
        library = {}
        self.assertEqual(add_variants(library, self.source), ["wide-hold", "dip-press"])
        packed = index(encode(library.values()))
        squat = packed["wide-hold"][0]
        press = packed["dip-press"][0]
        self.assertEqual((squat["duration"], squat["prop"]), (4, "none"))
        self.assertEqual((press["duration"], press["prop"]), (2, "pair"))
        self.assertEqual(press["cues"], self.press["cues"])
        # In a hold the pelvis stays low. In a push press the hand clears the head.
        self.assertLess(max(frame[1] for frame in library["wide-hold"]["frames"]), 0.6)
        self.assertGreater(max(frame[61] - frame[7] for frame in library["dip-press"]["frames"]), 0.3)

    def test_bad_row_leaves_previous_library_untouched(self):
        for change in [
            dict(family="prses"), dict(grip="forwardd"), dict(arms="overhead"), dict(cues=["Go"]),
            dict(alternating="false"), dict(stops=[0, 0.4, 0.3, 0.8]), dict(seconds=0), dict(yaw=True),
            dict(id="wide-hold"), dict(id="existing"), dict(arm="drive"),
        ]:
            with self.subTest(change=change):
                self.source.write_text(json.dumps([self.squat, self.press | change]))
                library = {"existing": {}}
                with self.assertRaisesRegex(ValueError, "row 2"):
                    add_variants(library, self.source)
                self.assertEqual(library, {"existing": {}})


class InclineTests(unittest.TestCase):
    def test_straight_and_bent_raises(self):
        data = PACK.read_bytes()
        for key, elbow_angle, shoulder_angle in [
            ("incline-bench-y-raise", 0, 130),
            ("incline-bench-t-raise", 0, 90),
            ("incline-bench-raise", 90, 45),
            ("incline-bench-w-raise", 90, 45),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                upper = (poses[:, 18] - poses[:, 17]) / 0.30
                lower = (poses[:, 19] - poses[:, 18]) / 0.28
                np.testing.assert_allclose((upper * lower).sum(axis=1), np.cos(np.radians(elbow_angle)), atol=0.001)
                middle = len(poses) // 2
                trunk = poses[middle, 1] - poses[middle, 0]
                abduction = np.degrees(np.arccos(-upper[middle] @ trunk / np.linalg.norm(trunk)))
                self.assertAlmostEqual(abduction, shoulder_angle, delta=2)
                self.assertGreater(poses[middle, 22, 1], 0.75)
                apex = poses[:, 20, 1].max()
                self.assertGreater(np.count_nonzero(poses[:, 20, 1] > apex - 0.001) * step, 0.98)
                other, _ = track(data, key, mirrored=True)
                self.assertGreater(np.ptp(other[:, 10, 1]), 0.30)
                self.assertEqual(np.ptp(poses[:, 10, 1]) > 0.30, key == "incline-bench-w-raise")

    def test_rows_and_curls_move_at_different_joints(self):
        data = PACK.read_bytes()
        spider, _ = track(data, "spider-curl")
        self.assertLess(np.ptp(spider[:, 18, 1]), 0.025)
        self.assertGreater(np.ptp(spider[:, 20, 1]), 0.60)
        row, _ = track(data, "incline-bench-chest-supported-row")
        self.assertGreater(np.ptp(row[:, 18, 1]), 0.25)
        self.assertLess((row[:, 18, 0] - row[:, 17, 0]).max(), 0.10)
        for key in ("incline-row", "incline-bench-dumbbell-row"):
            wide, _ = track(data, key)
            self.assertGreater((wide[:, 18, 0] - wide[:, 17, 0]).max(), 0.28)
            self.assertGreater((wide[:, 18, 1] - wide[:, 19, 1]).min(), 0.27)
        fly, _ = track(data, "incline-bench-rear-delt-fly")
        self.assertGreater((fly[:, 20, 0] - fly[:, 17, 0]).max(), 0.62)


class ReclinedTests(unittest.TestCase):
    def test_grip_and_arm_paths(self):
        data = PACK.read_bytes()
        curl, _ = track(data, "incline-bench-biceps-curl")
        hammer, _ = track(data, "incline-bench-hammer-curl")
        self.assertGreater(np.ptp(curl[:, 22, 0]), 0.95)
        self.assertLess(np.ptp(hammer[:, 22, 0]), 0.01)
        for key in ("incline-bench-biceps-curl", "incline-bench-hammer-curl",
                    "dumbbell-skull-crusher", "incline-bench-triceps-extension"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, 18], axis=0).max(), 0.002)
                self.assertGreater(np.ptp(poses[:, 20, 1]), 0.55)

    def test_press_width_and_forearm_stack(self):
        data = PACK.read_bytes()
        for key, degrees in [
            ("incline-bench-press", 45), ("incline-bench-dumbbell-press", 58),
            ("incline-dumbbell-bench-press", 45),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                bottom = poses[np.argmin(poses[:, 20, 1])]
                upper = (bottom[18] - bottom[17]) / 0.30
                trunk = (bottom[1] - bottom[0]) / 0.52
                self.assertAlmostEqual(np.degrees(np.arccos(-upper @ trunk)), degrees, delta=3)
                self.assertGreater((poses[:, 19, 1] - poses[:, 18, 1]).min(), 0.276)

    def test_pullovers_stop_at_the_ear_and_flies_spread_to_the_sides(self):
        data = PACK.read_bytes()
        for key in ("incline-bench-pullover", "single-arm-incline-bench-pullover",
                    "incline-dumbbell-fly", "incline-bench-dumbbell-fly"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                upper = (poses[:, 18] - poses[:, 17]) / 0.30
                lower = (poses[:, 19] - poses[:, 18]) / 0.28
                bend = np.degrees(np.arccos((upper * lower).sum(axis=1)))
                self.assertGreater(bend.min(), 9)
                self.assertLess(bend.max(), 22)
                self.assertLess(np.ptp(bend), 0.1)
        for key in ("incline-bench-pullover", "single-arm-incline-bench-pullover"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertGreater((poses[:, 18, 1] - poses[:, 17, 1]).min(), 0.207)
                self.assertGreater(np.ptp(poses[:, 20, 2]), 0.45)
        for key in ("incline-dumbbell-fly", "incline-bench-dumbbell-fly"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertGreater(np.ptp(poses[:, 20, 0]), 0.56)


class DumbbellSupportTests(unittest.TestCase):
    def test_swing_switch_uses_both_hands_for_the_hops_before_one_overhead_swing(self):
        data = PACK.read_bytes()
        for mirrored, grip, wrist, sign in [(False, 20, 9, 1), (True, 10, 19, -1)]:
            p, step = track(data, "swing-switch-burpee", mirrored=mirrored)
            weight = p[:, 23]
            self.assertTrue(np.all(weight[[0, -1], 1] < .06))
            self.assertGreater(np.linalg.norm(p[0, grip] - weight[0]), .15)
            air = p[:, 6, 1] > .0361
            takeoff = np.flatnonzero(np.diff(air.astype(int)) == 1)
            self.assertEqual(len(takeoff), 2)
            self.assertLess(p[takeoff[0]:takeoff[1], 1, 1].min(), .30)
            self.assertLess(np.abs(p[air, wrist, 1] - .047).max(), .001)
            np.testing.assert_allclose(p[air, grip], weight[air], atol=.0001)
            self.assertLess(weight[:takeoff[1], 1].max(), .06)
            top = weight[:, 1].argmax()
            self.assertGreater(weight[top, 1], 2)
            self.assertLess(weight[takeoff[1]:top, 2].min(), -.04)
            np.testing.assert_allclose(p[top, grip], weight[top], atol=.0001)
            pressure = loaded_pressure(p, step, mass=.09)
            on_hands = pressure[air[1:-1]]
            self.assertLess((sign * on_hands[:, 0]).max(), -.08)
            self.assertGreater(on_hands[:, 1].min(), .17)
            self.assertLess(on_hands[:, 1].max(), .29)
            # At the forward landing, pressure cannot fall behind the
            # diagonal from the outside heel to the free palm.
            front = (p[1:-1, 6, 2] > .14) & ~air[1:-1]
            self.assertGreater((pressure[front] @ [sign, .95]).min(), -.30)

    def test_uneven_press_keeps_the_weight_under_one_hand(self):
        p, _ = track(PACK.read_bytes(), "uneven-push-up")
        self.assertLess(np.abs(p[:, 20, 1] - .0575).max(), .001)
        self.assertLess(np.abs(p[:, 9, 1] - .047).max(), .001)
        self.assertGreater(p[0, 1, 1] - p[:, 1, 1].min(), .34)
        self.assertGreater(p[-1, 1, 1], .63)

    def test_row_starts_after_the_press_and_shifts_load_onto_the_open_palm(self):
        p, step = track(PACK.read_bytes(), "uneven-push-up-to-row")
        hand = p[1:-1, 20]
        raised = hand[:, 1] > .09
        self.assertGreater(hand[:, 1].max(), .37)
        self.assertLess(hand[raised, 2].min(), 0)
        self.assertLess(p[:, 1, 1].min(), .30)
        self.assertGreater(p[1:-1, 1, 1][raised].min(), .56)
        self.assertLess(p[:, 1, 1].argmin(), raised.argmax())
        pressure = loaded_pressure(p, step, mass=.09, grips=(20,))
        limit = support_edge(pressure, p[1:-1, 16], p[1:-1, 10])
        self.assertLess((pressure[:, 0] - limit)[raised].max(), 0)


class DumbbellSnatchTests(unittest.TestCase):
    def test_drive_pulls_elbow_first_and_rises_on_the_forefeet(self):
        data = PACK.read_bytes()
        hang, _ = track(data, "dumbbell-snatch")
        drive, dt = track(data, "single-arm-snatch")
        self.assertGreater(hang[0, 20, 1], drive[0, 20, 1] + 0.08)
        self.assertLess(np.ptp(hang[:, [5, 15], 1]), 0.001)
        for poses in (hang, drive):
            self.assertGreater(poses[:, 20, 1].max(), 2.0)
            self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
        speed = np.gradient(drive[:, 20, 1], dt)
        pull = drive[speed.argmax()]
        self.assertGreater(speed.max(), 2.9)
        self.assertGreater(pull[18, 1] - pull[20, 1], 0.12)
        self.assertGreater((pull[[5, 15], 1] - drive[0, [5, 15], 1]).min(), 0.02)
        pressure = loaded_pressure(drive, dt, grips=(20,))
        self.assertLess(pressure[:, 1].max(), 0.21)
        self.assertGreater(pressure[:, 1].min(), -0.05)

    def test_only_the_alternating_lift_releases_the_floor_weight(self):
        data = PACK.read_bytes()
        held, _ = track(data, "single-arm-dumbbell-snatch")
        self.assertAlmostEqual(held[0, 23, 1], 0.0575, places=4)
        np.testing.assert_allclose(held[:, 20], held[:, 23], atol=0.0001)
        self.assertLess(np.linalg.norm(held[:, 10] - held[:, 0], axis=1).max(), 0.33)
        for mirrored, hand in [(False, 20), (True, 10)]:
            switch, _ = track(data, "alternating-dumbbell-floor-snatch", mirrored=mirrored)
            released = np.linalg.norm(switch[:, hand] - switch[:, 23], axis=1) > 0.001
            self.assertGreater(released.mean(), 0.2)
            self.assertLess(np.abs(switch[released, 23] - held[0, 23]).max(), 0.0001)
            self.assertGreater(switch[~released, 23, 1].max(), 2.0)

    def test_extension_folds_only_the_working_elbow_after_the_catch(self):
        data = PACK.read_bytes()
        for key, hand in [("tri-snatch-extension", 20), ("triceps-snatch-extension", 10),
                          ("isometric-snatch-with-triceps-extension", 20)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                t = np.linspace(0, 1, len(poses))
                bent = poses[(t > 0.41) & (t < 0.68)]
                upper = bent[:, hand - 2] - bent[:, hand - 3]
                self.assertLess(np.ptp(upper, axis=0).max(), 0.02)
                self.assertGreater(upper[:, 1].min(), 0.28)
                self.assertGreater(poses[t < 0.41, hand, 1].max(), 2)
                self.assertLess((bent[:, hand, 2] - bent[:, hand - 2, 2]).min(), -0.28)
                self.assertGreater(poses[t > 0.68, hand, 1].max(), 2)
        left, _ = track(data, "tri-snatch-extension")
        iso, _ = track(data, "isometric-snatch-with-triceps-extension")
        self.assertGreater(left[0, 10, 1] - iso[0, 10, 1], 0.15)


class WalkoutTests(unittest.TestCase):
    def test_hands_lift_before_each_step(self):
        data = PACK.read_bytes()
        for key in ("hand-walkout", "plank-extension", "inchworm-walkout", "plank-walk-out", "pike-walkout",
                    "walkout", "walkout-to-plank", "inch-worm", "inchworm-push-up", "inchworm-to-push-up",
                    "plank-walkout", "inchworm", "inchworm-with-hop", "inchworm-hop",
                    "forward-fold-to-high-plank-to-downward-dog"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                for wrist in poses[:, [9, 19]].transpose(1, 0, 2):
                    contacts = np.flatnonzero(np.diff(np.r_[False, wrist[:, 1] < 0.049, False])).reshape(-1, 2)
                    self.assertEqual(len(contacts), 5)
                    for start, end in contacts:
                        self.assertLess(np.ptp(wrist[start:end, ::2], axis=0).max(), 0.001)

    def test_heel_rise_and_wrist_extension_in_the_hinge(self):
        poses, _ = track(PACK.read_bytes(), "inchworm-walkout")
        self.assertLess(ankle_angles(poses)[1].max(), 34)
        forearms = poses[:, [9, 19]] - poses[:, [8, 18]]
        hands = poses[:, [10, 20]] - poses[:, [9, 19]]
        self.assertGreater((forearms * hands).sum(axis=2).min(), 0)

    def test_knees_stay_grounded_as_each_hand_moves_out_past_the_head(self):
        p, dt = track(PACK.read_bytes(), "plank-walk-out")
        self.assertLess(np.ptp(p[:, [4, 14]], axis=0).max(), 0.001)
        self.assertLess(p[:, [4, 14], 1].max(), 0.065)
        self.assertGreater((p[len(p) // 2, [9, 19], 2] - p[len(p) // 2, 2, 2]).min(), 0.03)
        pressure = loaded_pressure(p, dt, mass=0)
        for sign, knee, planted, free in [(-1, 4, 20, 9), (1, 14, 10, 19)]:
            swing = p[1:-1, free, 1] > 0.049
            edge = support_edge(pressure[swing], p[1:-1, knee][swing], p[1:-1, planted][swing])
            self.assertLess((sign * (pressure[swing, 0] - edge)).max(), 0)

    def test_pike_starts_folded_and_the_overhead_version_finishes_tall(self):
        data = PACK.read_bytes()
        pike, _ = track(data, "pike-walkout")
        self.assertLess(pike[:, [9, 19], 1].max(), 0.13)
        self.assertGreater(pike[0, 0, 1] - pike[0, 1, 1], 0.30)
        self.assertLess(pike[len(pike) // 2, 0, 1], 0.48)
        reach, _ = track(data, "inch-worm")
        self.assertGreater((reach[[0, -1], 9, 1] - reach[[0, -1], 2, 1]).min(), 0.25)
        self.assertLess(reach[len(reach) // 2, [9, 19], 1].max(), 0.05)

    def test_first_step_leaves_room_to_bend_the_elbow(self):
        data = PACK.read_bytes()
        for key in ("walkout", "walkout-to-plank", "inch-worm", "inchworm-push-up", "inchworm-to-push-up",
                    "inchworm-walkout",
                    "plank-walkout", "inchworm", "inchworm-with-hop", "inchworm-hop",
                    "forward-fold-to-high-plank-to-downward-dog"):
            with self.subTest(key=key):
                p, dt = track(data, key)
                # The lead arm should soften the first landing. Near full extension the elbow snaps back.
                landing = (p[:, 9, 1] < 0.06) & (p[:, 9, 2] > 0.7) & (p[:, 9, 2] < 0.95)
                self.assertTrue(landing.any())
                reach = np.linalg.norm(p[landing, 9] - p[landing, 7], axis=1)
                self.assertLess(reach.max(), 0.576)
                acceleration = np.diff(p[:, 8], n=2, axis=0) / dt**2
                self.assertLess(np.linalg.norm(acceleration[landing[1:-1]], axis=1).max(), 60)

    def test_standing_walkouts_press_pause_or_return_immediately(self):
        data = PACK.read_bytes()
        for key, action in [
            ("walkout", "return"), ("walkout-to-plank", "pause"),
            ("inchworm-push-up", "press"), ("inchworm-to-push-up", "press"),
        ]:
            with self.subTest(key=key):
                p, dt = track(data, key)
                self.assertGreater(p[[0, -1], 0, 1].min(), 0.9)
                self.assertLess(p[0, [9, 19], 1].max(), 1)
                self.assertGreater(p[len(p) // 2, [9, 19], 2].min(), 1.35)
                steady = np.linalg.norm(p[:, 1] - p[len(p) // 2, 1], axis=1) < 0.002
                pause = dt * np.count_nonzero(steady) > 0.9
                actual = "press" if p[:, 1, 1].min() < 0.25 else "pause" if pause else "return"
                self.assertEqual(actual, action)


class BlastOffTests(unittest.TestCase):
    def test_press_order_and_four_fixed_contacts(self):
        data = PACK.read_bytes()
        for key, order in [("blast-off-plank", "hold"), ("blast-off-push-up", "after"),
                           ("mike-tyson-push-up", "before")]:
            with self.subTest(key=key):
                p, _ = track(data, key)
                self.assertLess(np.ptp(p[:, [6, 9, 16, 19]], axis=0).max(), 0.001)
                self.assertLess(ankle_angles(p)[1].max(), 34)
                back = np.argmin(p[:, 0, 2])
                self.assertGreater(p[0, 0, 2] - p[back, 0, 2], 0.45)
                self.assertGreater(p[:, 4, 1].min(), 0.09)
                self.assertLess(p[back, 4, 1], 0.19)
                low = np.argmin(p[:, 1, 1])
                actual = "hold" if p[low, 1, 1] > 0.35 else "before" if low < back else "after"
                self.assertEqual(actual, order)

    def test_three_pulls_on_one_side_then_switch(self):
        data = PACK.read_bytes()
        for mirror, knee, planted in [(False, 14, 6), (True, 4, 16)]:
            poses, _ = track(data, "plank-blast-off-with-alternating-knee-pulls", mirrored=mirror)
            self.assertGreater(poses[0, 16, 0] - poses[0, 6, 0], 0.46)
            self.assertLess(np.ptp(poses[:, [planted, 9, 19]], axis=0).max(), 0.001)
            pulled = poses[:, knee, 2] > 0.36
            self.assertEqual(np.count_nonzero(pulled[1:] & ~pulled[:-1]), 3)
            self.assertLess(np.argmin(poses[:, 0, 2]), np.argmax(pulled))

    def test_tap_follows_the_press_and_the_rock(self):
        p, _ = track(PACK.read_bytes(), "push-up-plank-blast-off-plank-shoulder-tap")
        low = np.argmin(p[:, 1, 1])
        back = np.argmin(p[:, 0, 2])
        tap = np.argmax(p[:, 19, 1])
        self.assertTrue(low < back < tap)
        self.assertLess(p[low, 1, 1], 0.24)
        self.assertGreater(p[0, 0, 2] - p[back, 0, 2], 0.43)
        self.assertLess(np.linalg.norm(p[tap, 20] - p[tap, 7]), 0.17)
        self.assertLess(np.ptp(p[:, [6, 9, 16]], axis=0).max(), 0.001)


class CrawlTests(unittest.TestCase):
    def test_opposite_limbs_step_together_then_retrace_the_path(self):
        data = PACK.read_bytes()
        for key, steps, axis in (("bear-crawl", 4, 2), ("bear-walk", 6, 2), ("lateral-bear-crawl", 4, 0)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                middle = len(poses) // 2
                contacts = poses[:, [9, 19, 16, 6]]
                raised = contacts[:, :2, 1] > 0.067
                self.assertEqual(np.count_nonzero(np.diff(raised[:middle].astype(int), axis=0) == 1), steps)
                self.assertFalse(raised.all(axis=1).any())
                self.assertTrue((contacts[:, 2:, 1][raised] > 0.05).all())
                self.assertGreater((contacts[middle, :, axis] - contacts[0, :, axis]).min(), 0.29)
                self.assertLess(np.ptp(contacts[:, :, 2 - axis], axis=0).max(), 0.01)
                self.assertLess(np.max(np.abs(contacts - contacts[::-1])), 0.002)
                self.assertGreater(poses[:, [4, 14], 1].min(), 0.08)
                self.assertLess(poses[:, [4, 14], 1].max(), 0.15)
                self.assertLess(ankle_angles(poses)[1].max(), 32)

    def test_hover_keeps_pressure_between_the_planted_palm_and_opposite_toe(self):
        data = PACK.read_bytes()
        for key in ("bear-crawl", "bear-walk", "lateral-bear-crawl"):
            poses, step = track(data, key)
            pressure = loaded_pressure(poses, step, mass=0)
            for hand, foot, free in ((9, 16, 19), (19, 6, 9)):
                with self.subTest(key=key, hand=hand):
                    swing = poses[1:-1, free, 1] > 0.055
                    self.assertTrue(swing.any())
                    wrist, toe = poses[1:-1, hand][swing], poses[1:-1, foot][swing]
                    self.assertLess(wrist[:, 1].max(), 0.05)
                    self.assertLess(toe[:, 1].max(), 0.04)
                    where = pressure[swing]
                    self.assertTrue(((toe[:, 2] < where[:, 1]) & (where[:, 1] < wrist[:, 2])).all())
                    line = support_edge(where, toe + [0, 0, 0.048], wrist + [0, 0, 0.065])
                    self.assertLess(np.abs(where[:, 0] - line).max(), 0.025)


class PlankKickTests(unittest.TestCase):
    def test_through_kick_transfers_to_the_opposite_diagonal_before_opening(self):
        data = PACK.read_bytes()
        for key, peak in (("plank-kick-through", 0.5), ("plank-leg-through-to-down-dog", 0.32)):
            for mirror, sign, toe, wrist, kick, free in [(False, 1, 16, 9, 6, 19), (True, -1, 6, 19, 16, 9)]:
                with self.subTest(key=key, mirror=mirror):
                    p, dt = track(data, key, mirrored=mirror)
                    top = p[round(peak * (len(p) - 1))]
                    self.assertGreater(sign * top[kick - 1, 0], 0.60)
                    self.assertGreater(top[free, 1], 0.86)
                    self.assertLess(np.ptp(p[:, wrist], axis=0).max(), 0.001)
                    middle = p[1:-1]
                    swing = (middle[:, free, 1] > 0.12) & (middle[:, kick, 1] > 0.055)
                    self.assertTrue(swing.any())
                    pressure = loaded_pressure(p, dt, mass=0)[swing]
                    edge = support_edge(pressure, middle[swing, toe], middle[swing, wrist] + [0, 0, 0.055])
                    self.assertLess(np.abs(pressure[:, 0] - edge).max(), 0.036)

    def test_two_hand_sweep_and_straight_leg_kicks(self):
        data = PACK.read_bytes()
        for mirror, sign, ankle, other in [(False, -1, 15, 5), (True, 1, 5, 15)]:
            with self.subTest(mirror=mirror):
                sweep, _ = track(data, "plank-leg-through", mirrored=mirror)
                self.assertLess(np.ptp(sweep[:, [9, 19]], axis=0).max(), 0.001)
                self.assertGreater(sign * sweep[len(sweep) // 2, ankle, 0], 0.60)
                p, _ = track(data, "plank-kick-up", mirrored=mirror)
                high = p[:, ankle, 1] > 0.55
                self.assertEqual(np.count_nonzero(high[1:] & ~high[:-1]), 2)
                self.assertLess(np.ptp(p[:, [0, 9, 19, other]], axis=0).max(), 0.001)
                self.assertGreater(np.linalg.norm(p[:, ankle] - p[:, ankle - 2], axis=1).min(), 0.855)

    def test_dog_rises_from_plank_without_moving_hands_or_toes(self):
        data = PACK.read_bytes()
        for key, start, top in [("plank-to-down-dog", 0, 0.5),
                                ("plank-leg-through-to-down-dog", 0.64, 0.82),
                                ("forward-fold-to-high-plank-to-downward-dog", 0.417, 0.5)]:
            with self.subTest(key=key):
                p, _ = track(data, key)
                fold = p[round(start * (len(p) - 1)):round(top * (len(p) - 1)) + 1]
                self.assertLess(fold[0, 0, 1], 0.48)
                self.assertGreater(fold[-1, 0, 1], 0.73)
                self.assertGreater(fold[0, 0, 2] - fold[-1, 0, 2], 0.29)
                self.assertLess(np.ptp(fold[:, [6, 9, 16, 19]], axis=0).max(), 0.001)
        walk, _ = track(data, "forward-fold-to-high-plank-to-downward-dog")
        self.assertGreater(walk[[0, -1]][:, [10, 20], 1].min(), 2.0)


class BearKickTests(unittest.TestCase):
    keys = ("b-boy-kick-through", "downward-dog-to-bear-leg-through", "bear-crawl-sit-kick")

    def test_approach_reaches_a_bear_hover_before_the_turn(self):
        data = PACK.read_bytes()
        for key in self.keys:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                entry = round((0.075 if key == "b-boy-kick-through" else 0.22) * (len(poses) - 1))
                self.assertEqual(poses[0, 0, 1] > 0.85, key == "downward-dog-to-bear-leg-through")
                hands = poses[:entry, [9, 19]]
                swings = hands[:, :, 1] > 0.067
                steps = np.count_nonzero(np.diff(swings.astype(int), axis=0) == 1)
                walking = key == "bear-crawl-sit-kick"
                self.assertEqual(steps, 3 if walking else 0)
                self.assertEqual((hands[-1, :, 2] - hands[0, :, 2]).min() > 0.18, walking)
                self.assertTrue((poses[:entry, [16, 6], 1][swings] > 0.05).all())
                self.assertLess(poses[entry, [4, 14], 1].max(), 0.15)
                self.assertGreater(poses[:, [4, 14], 1].min(), 0.09)
                self.assertLess(np.max(np.abs(poses - poses[::-1])), 0.002)

    def test_kick_extends_across_the_body_over_the_planted_diagonal(self):
        data = PACK.read_bytes()
        for key in self.keys:
            for mirrored, hand, free, foot, leg, sign in ((False, 9, 19, 16, 6, 1), (True, 19, 9, 6, 16, -1)):
                with self.subTest(key=key, mirrored=mirrored):
                    poses, step = track(data, key, mirrored=mirrored)
                    peak = poses[len(poses) // 2]
                    self.assertGreater(sign * (peak[leg - 1, 0] - peak[leg - 3, 0]), 0.74)
                    self.assertGreater(peak[leg - 1, 1], 0.13)
                    self.assertGreater(peak[free, 1], 0.76)
                    self.assertLess(peak[foot + 5, 0], -0.55)
                    middle = poses[1:-1]
                    swing = (middle[:, free, 1] > 0.12) & (middle[:, leg, 1] > 0.055)
                    self.assertTrue(swing.any())
                    palm = middle[swing, hand] + [0, 0, 0.055]
                    pivot = middle[swing, foot] + 0.01 * np.cross(middle[swing, foot + 5], [0, 1, 0])
                    self.assertLess(palm[:, 1].max(), 0.05)
                    self.assertLess(pivot[:, 1].max(), 0.04)
                    self.assertLess(np.ptp(palm, axis=0).max(), 0.001)
                    self.assertLess(np.ptp(pivot, axis=0).max(), 0.001)
                    # Braking the lateral shift can overload the outside edge even before the hand lifts.
                    pressure = loaded_pressure(poses, step, mass=0)
                    planted = ((middle[:, [9, 19], 1] < 0.049) & (middle[:, [6, 16], 1] < 0.038)).all(axis=1)
                    outside = support_edge(pressure, middle[:, leg] + [0, 0, 0.01], middle[:, hand] + [0, 0, 0.055])
                    self.assertTrue(planted.any())
                    self.assertLess((sign * (outside - pressure[:, 0]))[planted].max(), 0.04)
                    pressure = pressure[swing]
                    self.assertTrue(((pivot[:, 2] < pressure[:, 1]) & (pressure[:, 1] < palm[:, 2])).all())
                    edge = support_edge(pressure, pivot, palm)
                    self.assertLess(np.abs(pressure[:, 0] - edge).max(), 0.068)


class PlankTurnTests(unittest.TestCase):
    def test_press_before_opening_on_alternate_palms(self):
        data = PACK.read_bytes()
        lifts = ("t-push-up", "push-up-t-rotation", "push-up-with-rotation", "push-up-to-side-plank")
        for key in lifts:
            for mirrored, hand, free, foot in ((False, 9, 19, 11), (True, 19, 9, 21)):
                with self.subTest(key=key, mirrored=mirrored):
                    poses, step = track(data, key, mirrored=mirrored)
                    bottom = poses[:, 1, 1].argmin()
                    peak = poses[:, free, 1].argmax()
                    self.assertLess(poses[bottom, 1, 1], 0.22)
                    self.assertLess(bottom, peak)
                    self.assertLess(np.ptp(poses[:, hand], axis=0).max(), 0.001)
                    self.assertLess(poses[:bottom + 1, free, 1].max(), 0.05)
                    self.assertGreater(poses[peak, free, 1], 1.49)
                    self.assertGreater(poses[peak, free - 2, 1] - poses[peak, hand - 2, 1], 0.32)
                    self.assertGreater(abs(poses[peak, foot, 1]), 0.85)
                    duration = np.count_nonzero(poses[:, free, 1] > 1.44) * step
                    self.assertEqual(duration > 1.5, key == "push-up-to-side-plank")
                    flare = abs(poses[bottom, hand - 1, 0] - poses[bottom, hand - 2, 0])
                    self.assertEqual(flare < 0.09, key == "push-up-with-rotation")
                    self.assertEqual(poses[0, 16, 0] - poses[0, 6, 0] > 0.36, key == "push-up-t-rotation")

    def test_wide_press_between_opposite_side_planks(self):
        poses, _ = track(PACK.read_bytes(), "side-plank-to-wide-arm-push-up")
        self.assertGreater(min(poses[0, 19, 1], poses[-1, 9, 1]), 1.49)
        bottom = poses[len(poses) // 2]
        self.assertLess(bottom[1, 1], 0.20)
        self.assertGreater(bottom[19, 0] - bottom[9, 0], 0.60)
        self.assertLess(bottom[[9, 19], 1].max(), 0.05)

    def test_forward_reach_keeps_the_shoulders_level(self):
        data = PACK.read_bytes()
        for key in ("push-up-front-reach", "push-up-plank-reach"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                peak = poses[:, 19, 2].argmax()
                self.assertGreater(poses[peak, 19, 2] - poses[peak, 17, 2], 0.56)
                self.assertLess(np.abs(poses[:, 7, 1] - poses[:, 17, 1]).max(), 0.01)
                self.assertLess(poses[:, 1, 1].argmin(), peak)
                depth = poses[:, 1, 1].min()
                self.assertLess(depth, 0.22)
                self.assertEqual(depth < 0.20, key == "push-up-front-reach")

    def test_hip_dips_while_the_hand_stays_beside_the_head(self):
        data = PACK.read_bytes()
        for key, count in (("opening-plank", 0), ("plank-open-up", 2)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                at_head = np.linalg.norm(poses[:, 20] - poses[:, 2], axis=1) < 0.16
                self.assertGreater(at_head.sum(), 1)
                self.assertGreater((poses[at_head, 17, 1] - poses[at_head, 7, 1]).min(), 0.28)
                low = poses[at_head, 0, 1] < 0.49
                self.assertEqual(np.count_nonzero(~low[:-1] & low[1:]), count)


class FloorPushTests(unittest.TestCase):
    def test_diamond_press_count_before_alternating_climbs(self):
        data = PACK.read_bytes()
        for key, reps in (("diamond-push-up", 1), ("diamond-push-up-mountain-climber", 4)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.15)
                chest = poses[:, 1, 1]
                rises = np.flatnonzero((chest[:-1] < 0.54) & (chest[1:] >= 0.54))
                self.assertEqual(len(rises), reps)
                self.assertLess(poses[:rises[-1], [4, 14], 2].max(), 0)
        climber, _ = track(data, "diamond-push-up-mountain-climber")
        knees = climber[:, [4, 14], 2]
        self.assertGreater(knees.max(axis=0).min(), 0.4)
        self.assertLess(knees.min(axis=1).max(), 0)

    def test_eight_reps_before_the_low_hold(self):
        poses, step = track(PACK.read_bytes(), "push-up-hold")
        low = poses[:, 1, 1] < 0.301
        runs = np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2)
        self.assertEqual(len(runs), 9)
        durations = (runs[:, 1] - runs[:, 0]) * step
        self.assertLess(durations[:-1].max(), 0.25)
        self.assertGreater(durations[-1], 2.8)

    def test_wide_press_kneeling_support_and_dead_stop(self):
        data = PACK.read_bytes()
        wide, _ = track(data, "wide-push-up")
        self.assertGreater((wide[:, 19, 0] - wide[:, 9, 0]).min(), 0.65)
        box, _ = track(data, "box-push-up")
        self.assertLess(box[:, [4, 14], 1].max(), 0.065)
        self.assertLess(np.abs(box[:, 0, 2] - box[:, 4, 2]).max(), 0.025)
        pause, step = track(data, "dead-stop-push-up")
        self.assertGreater(np.count_nonzero(pause[:, 1, 1] < 0.122) * step, 0.85)

    def test_one_or_two_taps_after_the_press(self):
        data = PACK.read_bytes()
        for key, taps in (("push-up-with-shoulder-tap", 1), ("push-up-with-shoulder-taps", 2)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                raised = poses[:, [9, 19], 1] > 0.45
                self.assertEqual(np.count_nonzero(raised.any(axis=0)), taps)
                self.assertFalse(raised.all(axis=1).any())
                self.assertGreater(poses[raised.any(axis=1), 1, 1].min(), 0.58)
                first = raised.any(axis=1).argmax()
                self.assertGreater(first, 0)
                self.assertLess(poses[:first, 1, 1].min(), 0.24)

    def test_knee_drive_finishes_inside_or_at_the_elbow(self):
        data = PACK.read_bytes()
        drive, _ = track(data, "push-up-with-knee-drive")
        knee = drive[drive[:, 14, 2].argmax(), 14]
        self.assertGreater(knee[2], 0.4)
        self.assertLess(abs(knee[0]), 0.14)
        wide, _ = track(data, "wide-push-up-to-knee-to-elbow")
        touch = np.linalg.norm(wide[:, 14] - wide[:, 18], axis=1).argmin()
        self.assertGreater(wide[touch, 14, 0], 0.24)
        self.assertLess(np.linalg.norm(wide[touch, 14] - wide[touch, 18]), 0.11)
        self.assertGreater(wide[touch, 1, 1], 0.58)
        self.assertGreater(touch, 0)
        self.assertLess(wide[:touch, 1, 1].min(), 0.22)


class PlankTests(unittest.TestCase):
    def test_forearm_planks_keep_a_natural_ankle_angle_with_straight_knees(self):
        data = PACK.read_bytes()
        for key in ("low-plank", "low-plank-hold", "plank-reach", "low-plank-leg-raise", "plank-up-down"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                _, bend = ankle_angles(poses)
                self.assertLess(bend.max(), 34)

    def test_reaches_keep_the_correct_support(self):
        data = PACK.read_bytes()
        for key, elbow_height in [("plank-reach", 0.045), ("plank-arm-reach", 0.32)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                np.testing.assert_allclose(poses[:, 8, 1], elbow_height, atol=0.01)
                self.assertGreater((poses[:, 20, 2] - poses[:, 17, 2]).max(), 0.63)
                self.assertLess(np.ptp(poses[:, 9], axis=0).max(), 1e-5)

    def test_step_out_returns_to_ground_wide_while_the_march_stays_up(self):
        data = PACK.read_bytes()
        step_out, _ = track(data, "plank-step-out")
        march, _ = track(data, "plank-march")
        wide = step_out[len(step_out) // 2]
        self.assertGreater(wide[16, 0] - wide[6, 0], 0.44)
        self.assertAlmostEqual(wide[16, 1], wide[6, 1], places=4)
        self.assertGreater(np.ptp(march[:, 16, 1]), 0.15)
        self.assertLess(np.ptp(march[:, 16, 0]), 0.001)

    def test_taps_cross_to_different_heights(self):
        data = PACK.read_bytes()
        for key, height in [("plank-tap", 0.08), ("plank-shoulder-tap", 0.52)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                tap = poses[len(poses) // 2, 20]
                self.assertLess(tap[0], -0.1)
                self.assertAlmostEqual(tap[1], height, delta=0.02)

    def test_plank_transitions_start_at_the_prescribed_height_and_switch_leads(self):
        data = PACK.read_bytes()
        for key, high in [
            ("plank-transition", True), ("up-down-plank", True), ("commando-plank", True),
            ("walking-plank", False), ("low-plank-to-high-plank", False), ("plank-press-up", False),
        ]:
            with self.subTest(key=key):
                first, step = track(data, key)
                second, _ = track(data, key, mirrored=True)
                self.assertEqual(first[0, 1, 1] > 0.5, high)
                self.assertEqual(first[len(first) // 2, 1, 1] > 0.5, not high)
                quarter = len(first) // 4
                self.assertGreater(first[quarter, 8, 1] - first[quarter, 18, 1], 0.12)
                self.assertGreater(second[quarter, 18, 1] - second[quarter, 8, 1], 0.12)
                np.testing.assert_allclose(first[-1], second[0], atol=1e-5)
                change = (second[1] - second[0]) - (first[-1] - first[-2])
                self.assertLess(np.linalg.norm(change, axis=1).max() / step, 0.02)


class LiftTests(unittest.TestCase):
    def test_incompatible_parts_never_join(self):
        for moves in (["curl", "reverse"], ["sumo", "hammer"]):
            with self.subTest(moves=moves):
                library = {}
                with self.assertRaisesRegex(ValueError, "grip and stance"):
                    add_variant(library, id="bad-pair", family="lifts", seconds=6, yaw=32,
                                cues=["Start", "First", "Return", "Finish"], moves=moves)
                self.assertEqual(library, {})

    def test_zottman_turns_over_before_lowering(self):
        poses, step = track(PACK.read_bytes(), "zottman-curl")
        grip = poses[:, 22, 0]
        self.assertGreater(grip[len(poses) // 4], 0.9)
        self.assertLess(grip[len(poses) * 2 // 3], -0.9)
        top = poses[:, 20, 1].max()
        turn = (np.abs(grip) < 0.85) & (poses[:, 20, 1] > top - 0.2)
        self.assertGreater(turn.sum() * step, 0.3)
        self.assertLess(np.ptp(poses[turn, 20, 1]), 0.002)

    def test_hold_stays_at_a_right_angle_as_the_other_elbow_moves(self):
        key = "biceps-curl-with-isometric-hold"
        data = PACK.read_bytes()
        for mirror in (False, True):
            poses, _ = track(data, key, mirrored=mirror)
            held, working = (18, 8) if mirror else (8, 18)
            upper = poses[:, held] - poses[:, held - 1]
            lower = poses[:, held + 1] - poses[:, held]
            self.assertLess(np.abs((upper * lower).sum(axis=1)).max(), 0.002)
            self.assertGreater(np.ptp(poses[:, working + 1, 1]), 0.47)

    def test_compound_raises_keep_order_and_return_between_lifts(self):
        data = PACK.read_bytes()
        for key, first, second in [("front-and-lateral-raise", 2, 0), ("lateral-raise-to-front-raise", 0, 2)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                delta = poses[:, 20] - poses[:, 17]
                self.assertGreater(delta[len(poses) // 4, first], 0.61)
                self.assertGreater(delta[3 * len(poses) // 4, second], 0.61)
                self.assertLess(delta[len(poses) // 2, 1], -0.58)
                speed = np.linalg.norm(np.diff(poses[:, 19], axis=0), axis=1) / step
                self.assertLess(speed.max(), 1.7)

    def test_squat_stance_sets_the_route_around_the_knees(self):
        data = PACK.read_bytes()
        for key, direction in [("sumo-squat-with-hammer-curl", -1), ("squat-to-hammer-curl", 1)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                bottom = poses[np.argmin(poses[:, 0, 1])]
                self.assertLess(bottom[0, 1], 0.56)
                self.assertGreater(direction * (bottom[20, 0] - bottom[14, 0]), 0.12)
                peak = poses[np.argmax(poses[:, 20, 1])]
                self.assertGreater(peak[0, 1], 0.89)
                self.assertLess(abs(peak[22, 0]), 0.01)
                pressure = loaded_pressure(poses, step, grips=(10, 20))
                self.assertLess(np.abs(pressure[:, 1] - 0.06).max(), 0.10)


class SplitTests(unittest.TestCase):
    def test_split_squat_stance_and_load(self):
        data = PACK.read_bytes()
        for key, offset in [("split-squat", 0.09), ("static-lunge", -0.61), ("split-lunge", -0.61)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertLess(np.ptp(poses[:, [5, 6, 16]], axis=0).max(), 0.001)
                self.assertGreater(np.ptp(poses[:, 0, 1]), 0.30)
                low = poses[np.argmin(poses[:, 0, 1])]
                self.assertLess(abs(low[3, 1] - low[4, 1]), 0.06)
                self.assertLess(abs(low[14, 0] - low[16, 0]), 0.04)
                grips = poses[:, [10, 20], 1] - poses[:, [7, 17], 1]
                self.assertLess(np.abs(grips - offset).max(), 0.06)
                pressure = loaded_pressure(poses, step, grips=(10, 20))
                self.assertTrue(np.all((-0.38 < pressure[:, 1]) & (pressure[:, 1] < 0)))

    def test_pulse_stays_low(self):
        data = PACK.read_bytes()
        pulse, _ = track(data, "split-squat-pulse")
        self.assertLess(pulse[:, 0, 1].max(), 0.60)
        self.assertTrue(0.04 < np.ptp(pulse[:, 0, 1]) < 0.10)

    def test_stationary_curls(self):
        data = PACK.read_bytes()
        for key, reps in [("split-squat-plus-hammer-curl", 1), ("lunge-hold-plus-biceps-curl", 2)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(poses[:, 0, 1].max(), 0.58)
                self.assertLess(np.ptp(poses[:, 0, 1]), 0.01)
                high = poses[:, [10, 20], 1] > poses[:, [7, 17], 1] - 0.03
                self.assertTrue(np.all((~high[:-1] & high[1:]).sum(axis=0) == reps))

    def test_reverse_curl_occurs_on_the_prescribed_leg_phase(self):
        data = PACK.read_bytes()
        for key, height in [("reverse-lunge-to-biceps-curl", 0.92), ("reverse-lunge-to-curl", 0.50)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(knee_deviation(*poses[:, 3:7].transpose(1, 0, 2)).max(), 0.06)
                self.assertGreater(np.ptp(poses[:, 16, 2]), 0.85)
                top = poses[np.argmax(poses[:, 10, 1] - poses[:, 7, 1])]
                self.assertGreater(top[10, 1], top[7, 1] - 0.04)
                self.assertAlmostEqual(top[0, 1], height, delta=0.04)


class SuspensionTests(unittest.TestCase):
    def test_straps_pull_without_lifting_or_sliding_the_feet(self):
        data = PACK.read_bytes()
        entries = index(data)
        rows = json.loads(Path(__file__).with_name("variants.json").read_text())
        for key in (row["id"] for row in rows if row["family"] == "suspension"):
            with self.subTest(key=key):
                self.assertEqual(entries[key][0]["prop"], "straps")
                poses, step = track(data, key)
                self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
                # In these bilateral leans the reaction passes through the
                # heel edge or the ball of the shoe. Solve for the combined
                # strap force by taking moments about that support.
                # The mount is behind the feet in both an inverted row and a fly.
                on_heels = poses[0, 6, 1] > poses[0, 5, 1]
                pivot = np.array([0, 0, -0.053 if on_heels else 0.16])
                force, torque = ground_load(poses, step)
                hands = poses[1:-1, [10, 20]].mean(axis=1)
                direction = poses[1:-1, 23] - hands
                direction /= np.linalg.norm(direction, axis=1, keepdims=True)
                arm = np.cross(hands - pivot, direction)[:, 0]
                tension = (torque - np.cross(pivot, force))[:, 0] / arm
                ground = force - direction * tension[:, None]
                self.assertGreater(tension.min(), 0)
                self.assertGreater(ground[:, 1].min(), 0)
                self.assertLess(np.abs(ground[:, 2] / ground[:, 1]).max(), 0.6)

    def test_inverted_row_lifts_a_straight_body_from_the_heels(self):
        poses, _ = track(PACK.read_bytes(), "inverted-row")
        axis = poses[:, 1] - poses[:, [5, 15]].mean(axis=1)
        self.assertGreater(np.linalg.norm(axis, axis=1).min(), 1.36)
        self.assertLess(axis[0, 1], 0.20)
        self.assertGreater(np.ptp(axis[:, 1]), 0.40)
        self.assertGreater(poses[:, [6, 16], 1].min(), 0.19)
        self.assertGreater(poses[:, 22, 0].min(), 0.9)
        self.assertLess(poses[:, 12, 0].max(), -0.9)
        top = poses[axis[:, 1].argmax()]
        self.assertLess(np.linalg.norm(top[[10, 20]] - top[[7, 17]], axis=1).max(), 0.30)

    def test_fly_keeps_long_arms_as_the_chest_drops_between_the_handles(self):
        poses, _ = track(PACK.read_bytes(), "fly")
        reach = poses[:, [10, 20]] - poses[:, [7, 17]]
        self.assertGreater(np.linalg.norm(reach, axis=2).min(), 0.63)
        width = poses[:, 20, 0] - poses[:, 10, 0]
        self.assertLess(width[0], 0.42)
        self.assertGreater(width[poses[:, 1, 1].argmin()], 1.4)

    def test_elbows_and_grips_distinguish_the_pulls(self):
        data = PACK.read_bytes()
        for key, width, rotation in [
            ("low-row", 0.06, 0), ("mid-row", 0.16, 0), ("high-row", 0.29, -1),
            ("reverse-grip-row", 0.07, 1), ("trx-chest-press", 0.25, -1),
            ("trx-triceps-press", 0, -1), ("trx-biceps-curl", 0, 1), ("trx-reverse-curl", 0, -1),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                end = poses[len(poses) // 2]
                self.assertAlmostEqual(end[18, 0] - end[17, 0], width, delta=0.035)
                self.assertAlmostEqual(end[22, 0], rotation, delta=0.11)

    def test_linked_pulls_return_to_long_arms_in_order(self):
        data = PACK.read_bytes()
        for key, heights in [
            ("trx-high-row-to-biceps-curl", [0.08, 0.27]),
            ("trx-row-to-y-raise", [0.08, 0.56]),
            ("suspension-y-and-t-raise", [0.55, 0.04]),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                reach = poses[:, 20] - poses[:, 17]
                quarter = len(poses) // 4
                self.assertGreater(np.linalg.norm(reach[2 * quarter]), 0.64)
                np.testing.assert_allclose(reach[[quarter, 3 * quarter], 1], heights, atol=0.04)


class KneelingTests(unittest.TestCase):
    def test_kneeling_raises_lift_before_the_knee_moves_across_the_mat(self):
        data = PACK.read_bytes()
        for key in ("donkey-kick", "fire-hydrant-and-kick", "fire-hydrant-to-front-kick", "hip-extension",
                    "fire-hydrant-circle", "kickback", "fire-hydrant", "donkey-kick-into-fire-hydrant"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [4, 9, 19]], axis=0).max(), 0.001)
                knee = poses[:, 14]
                low = knee[knee[:, 1] < 0.064]
                self.assertLess(np.ptp(low[:, [0, 2]], axis=0).max(), 0.002)
                self.assertGreater(np.ptp(knee, axis=0).max(), 0.15)

    def test_extension_preserves_the_support_and_knee_bend(self):
        data = PACK.read_bytes()
        for key, knee, elbow, bend in [
            ("donkey-kick", 0.06, 0.324, 90),
            ("bear-hover-donkey-kick", 0.089, 0.325, 90),
            ("straight-leg-hip-extension", 0.06, 0.047, 5),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                np.testing.assert_allclose(poses[:, 4, 1], knee, atol=0.002)
                np.testing.assert_allclose(poses[:, 8, 1], elbow, atol=0.003)
                hip, knee, ankle = poses[len(poses) // 2, 13:16]
                self.assertLess(knee[2] - hip[2], -0.40)
                cosine = np.dot(hip - knee, knee - ankle) / 0.43**2
                self.assertAlmostEqual(np.degrees(np.arccos(cosine)), bend, delta=1)
                self.assertGreater(np.ptp(poses[:, 15, 1]), 0.38)

    def test_side_and_forward_kicks_open_the_knee_first(self):
        data = PACK.read_bytes()
        for key, direction in [("fire-hydrant-and-kick", 0), ("fire-hydrant-to-front-kick", 30)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                opened = poses[round(len(poses) * 0.30)]
                self.assertGreater(opened[14, 0], 0.49)
                self.assertLess(opened[15, 2], -0.42)
                kick = poses[len(poses) // 2]
                extension = kick[15] - kick[13]
                self.assertAlmostEqual(np.degrees(np.arctan2(extension[2], extension[0])), direction, delta=5)
                self.assertGreater(np.linalg.norm(extension), 0.85)

    def test_rock_stays_on_both_palms_while_bear_taps_cross(self):
        data = PACK.read_bytes()
        rock, _ = track(data, "quadruped-rocking")
        self.assertGreater(np.ptp(rock[:, 0, 2]), 0.27)
        self.assertLess(np.ptp(rock[:, [9, 19]], axis=0).max(), 0.001)
        tap, _ = track(data, "bear-knee-tap")
        self.assertGreater(tap[:, [4, 14], 1].min(), 0.075)
        self.assertLess(np.linalg.norm(tap[:, 20] - tap[:, 4], axis=1).min(), 0.17)
        self.assertLess(np.ptp(tap[:, [6, 9, 16]], axis=0).max(), 0.001)


class RearLegTests(unittest.TestCase):
    def test_hydrant_opens_sideways_while_kickback_straightens_behind(self):
        data = PACK.read_bytes()
        hydrant, _ = track(data, "fire-hydrant")
        foot, _ = track(data, "kickback")
        hip, knee, ankle = hydrant[len(hydrant) // 2, 13:16]
        self.assertGreater(knee[0] - hip[0], 0.29)
        self.assertLess(abs(np.dot(hip - knee, ankle - knee)) / 0.43**2, 0.03)
        self.assertGreater(np.ptp(hydrant[:, 14, 0]), 0.29)
        self.assertGreater(foot[0, 14, 2] - foot[len(foot) // 2, 14, 2], 0.40)
        self.assertLess(foot[len(foot) // 2, 15, 2], -0.83)

    def test_combination_resets_on_the_same_knee_before_lifting_sideways(self):
        poses, _ = track(PACK.read_bytes(), "donkey-kick-into-fire-hydrant")
        rear, reset, side = poses[np.rint((len(poses) - 1) * np.array([0.25, 0.5, 0.75])).astype(int)]
        self.assertGreater(rear[15, 1] - rear[14, 1], 0.4)
        np.testing.assert_allclose(reset[14], poses[0, 14], atol=0.001)
        self.assertGreater(side[14, 0] - side[13, 0], 0.29)

    def test_rainbow_leg_clears_the_support_then_taps_across_and_returns(self):
        poses, _ = track(PACK.read_bytes(), "rainbow-leg")
        taps = poses[[0, len(poses) // 2, -1], 16]
        self.assertLess(taps[:, 1].max(), 0.06)
        self.assertGreater(taps[0, 0], 0.33)
        self.assertLess(taps[1, 0], -0.24)
        np.testing.assert_allclose(taps[0], taps[2], atol=0.001)
        crossing = poses[abs(poses[:, 16, 0]) < 0.05, 16]
        self.assertGreater(crossing[:, 1].min(), 0.35)


class PressJackTests(unittest.TestCase):
    def test_two_presses_before_pivoting_on_the_trailing_forefoot(self):
        data = PACK.read_bytes()
        for key, lead in [("jack-press-core-twist", 1), ("jack-press-with-core-twist", -1)]:
            for mirrored, direction in [(False, lead), (True, -lead)]:
                with self.subTest(key=key, mirrored=mirrored):
                    poses, _ = track(data, key, mirrored=mirrored)
                    jumps = flights(poses)
                    self.assertEqual(len(jumps), 4)
                    for first, second in [(0, 1), (2, 3)]:
                        wide = (jumps[first][1] + jumps[second][0]) // 2
                        self.assertGreater(poses[wide, 23, 1], 1.86)
                    close = (jumps[1][1] + jumps[2][0]) // 2
                    self.assertLess(poses[close, 23, 1], 1.6)
                    turn = direction * (poses[:, 7, 2] - poses[:, 17, 2])
                    start = jumps[-1][1]
                    self.assertLess(np.abs(turn[:start]).max(), 0.025)
                    self.assertGreater(turn[start:].max(), 0.30)
                    self.assertLess(np.ptp(poses[start:, [6, 16]], axis=0).max(), 0.001)
                    self.assertGreater((direction * (poses[start:, 5, 1] - poses[start:, 15, 1])).max(), 0.06)

    def test_punch_follows_the_overhead_press_and_shares_one_weight(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "press-and-punch-jack")
        first, second = poses[[len(poses) // 4, 3 * len(poses) // 4]]
        self.assertGreater(first[23, 1], first[2, 1] + 0.25)
        self.assertGreater(second[23, 2] - second[1, 2], 0.60)
        self.assertLess(abs(second[23, 1] - second[1, 1]), 0.08)
        for key, low, high in [("jumping-jack-to-overhead-press", 0.1, 0.15), ("press-jack", 0.37, 0.90)]:
            lift, _ = track(data, key)
            span = lift[:, 20, 0] - lift[:, 10, 0]
            self.assertGreater(span.min(), low)
            self.assertLess(span.max(), high)
            self.assertGreater(lift[len(lift) // 2, [10, 20], 1].min(), 1.9)

    def test_ball_slams_and_floor_touch_have_distinct_low_points(self):
        data = PACK.read_bytes()
        for key, low, high in [
            ("overhead-press-squat-jack", 0.72, 0.92), ("dumbbell-slam-jack", 0.30, 0.46),
            ("slam-squat-jack", 0.09, 0.19), ("touch-down-jack-press", 0.056, 0.058),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                bottom = poses[:, 23, 1].argmin()
                self.assertTrue(low < poses[bottom, 23, 1] < high)
                self.assertGreater(poses[bottom, 16, 0] - poses[bottom, 6, 0], 0.64)
                self.assertGreater(poses[:, 23, 1].max(), 1.90)
        touch, _ = track(data, "touch-down-jack-press")
        self.assertLess(touch[:len(touch) // 2, 23, 1].min(), 0.058)
        self.assertGreater(touch[3 * len(touch) // 4:, 23, 1].max(), 1.90)


class JumpTests(unittest.TestCase):
    def test_takeoff_arm_path_and_lead_squat(self):
        data = PACK.read_bytes()
        for key, low, high, first in [
            ("squat-jump", 1.25, 1.7, 1.03),
            ("jumping-squat", 0.85, 1.2, 1.03),
            ("jump", 1.8, 2.2, 1.03),
            ("squat-and-jump-squat", 0.85, 1.2, 2.47),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                (launch, land), = flights(poses)
                self.assertAlmostEqual(launch * step, first, delta=0.02)
                wrist = poses[(launch + land) // 2, 19, 1]
                self.assertTrue(low < wrist < high)
        sequence, step = track(data, "squat-and-jump-squat")
        self.assertLess(sequence[round(0.72 / step), 0, 1], sequence[0, 0, 1] - 0.18)

    def test_rebounds_balance_in_the_air_and_brake_over_the_feet(self):
        data = PACK.read_bytes()
        for key, seconds in [
            ("pop-squat", 0.245), ("squat-jack", 0.235), ("jump-into-squat", 0.235),
            ("adductor-squat-jump", 0.24), ("in-out-squat-jump", 0.24), ("low-squat-jack", 0.18),
            ("jack-in-the-box-squat", 0.25), ("tuck-jump", 0.4),
            ("power-jack", 0.24), ("seal-jack", 0.235), ("fly-jack", 0.22),
            ("drop-squat", 0.22), ("jack-calf-raise", 0.205),
            ("squat-twist", 0.22), ("squat-jack-heel-click", (0.18, 0.18, 0.32)),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                force, torque = ground_load(poses, step)
                hops = flights(poses)
                times = seconds if isinstance(seconds, tuple) else (seconds, seconds)
                self.assertEqual(len(hops), len(times))
                for (launch, land), duration in zip(hops, times, strict=True):
                    self.assertAlmostEqual((land - launch) * step, duration, delta=0.01)
                    self.assertLess(np.abs(force[launch:land - 1]).max(), 0.03)
                    self.assertLess(np.abs(torque[launch:land - 1]).max(), 0.01)
                # A short tap and a deep squat need different braking times.
                supported = force[force[:, 1] > 1]
                shear = np.linalg.norm(supported[:, [0, 2]], axis=1)
                self.assertLess((shear / supported[:, 1]).max(), 0.3)

    def test_twist_turns_the_feet_and_hips_under_forward_shoulders(self):
        data = PACK.read_bytes()
        for mirrored, sign in ((False, 1), (True, -1)):
            poses, _ = track(data, "squat-twist", mirrored=mirrored)
            start, narrow = poses[0], poses[len(poses) // 2]
            self.assertLess(start[0, 1], 0.60)
            self.assertGreater(start[16, 0] - start[6, 0], 0.54)
            self.assertLess(narrow[16, 0] - narrow[6, 0], 0.20)
            self.assertGreater(sign * (narrow[6, 2] - narrow[16, 2]), 0.09)
            self.assertGreater(sign * (narrow[3, 2] - narrow[13, 2]), 0.09)
            self.assertLess(abs(narrow[7, 2] - narrow[17, 2]), 0.02)
            for _, land in flights(poses):
                self.assertLess(np.ptp(poses[land:land + 10, [6, 16]], axis=0).max(), 0.001)

    def test_heel_click_follows_a_low_in_and_out_jack(self):
        poses, _ = track(PACK.read_bytes(), "squat-jack-heel-click")
        hops = flights(poses)
        self.assertEqual(len(hops), 3)
        first, second, jump = hops
        narrow = poses[(first[1] + second[0]) // 2]
        wide = poses[(second[1] + jump[0]) // 2]
        apex = poses[(jump[0] + jump[1]) // 2]
        self.assertLess(narrow[16, 0] - narrow[6, 0], 0.29)
        self.assertGreater(wide[16, 0] - wide[6, 0], 0.60)
        self.assertLess(max(narrow[0, 1], wide[0, 1]), 0.71)
        self.assertGreater(apex[0, 1], 1.04)
        self.assertLess(apex[15, 0] - apex[5, 0], 0.12)

    def test_tuck_and_low_jack(self):
        data = PACK.read_bytes()
        tuck, _ = track(data, "tuck-jump")
        apex = tuck[len(tuck) // 4]
        self.assertAlmostEqual(apex[3, 1], apex[4, 1], delta=0.03)
        low, _ = track(data, "low-squat-jack")
        self.assertLess(low[:, 0, 1].max(), 0.9)
        self.assertGreater(low[0, 19, 1] - low[len(low) // 2, 19, 1], 0.85)

    def test_free_hand_during_alternating_taps(self):
        data = PACK.read_bytes()
        for key, free in [("pop-squat", [-0.15, 0.68, 0.56]), ("squat-jack", [-0.44, 0.51, -0.24]),
                          ("jump-into-squat", [-0.74, 0.8, 0.18])]:
            for mirrored in (False, True):
                with self.subTest(key=key, mirrored=mirrored):
                    poses, _ = track(data, key, mirrored=mirrored)
                    bottom = poses[len(poses) // 2]
                    tap, other = (9, 19) if mirrored else (19, 9)
                    self.assertLess(bottom[tap, 1], 0.19)
                    np.testing.assert_allclose(bottom[other], np.array(free) * [-1 if mirrored else 1, 1, 1], atol=0.1)


class SideLiftTests(unittest.TestCase):
    def test_elevated_clam_lifts_the_foot_while_the_lying_clam_rotates_about_the_heels(self):
        data = PACK.read_bytes()
        raised, _ = track(data, "clam-shell")
        lying, _ = track(data, "clamshell-hip-external-rotation")
        for p in (raised, lying):
            self.assertLess(p[:, 4, 1].max(), 0.07)
            self.assertGreater(np.ptp(p[:, 14, 1]), 0.19)
            self.assertLess(np.ptp(p[:, 5], axis=0).max(), 0.001)
        self.assertLess(np.ptp(raised[:, 9], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(raised[:, 0, 1]), 0.12)
        self.assertGreater(np.ptp(raised[:, 15, 1]), 0.17)
        self.assertLess(np.linalg.norm(lying[:, 15] - lying[:, 5], axis=1).max(), 0.12)
        self.assertLess(np.ptp(lying[:, 0, 1]), 0.002)

    def test_crunch_reaches_the_knee_as_the_straight_leg_swings_forward(self):
        p, _ = track(PACK.read_bytes(), "side-plank-with-straight-leg-crunch")
        forward = np.argmax(p[:, 15, 0] - p[:, 13, 0])
        self.assertGreater(p[forward, 15, 0] - p[forward, 13, 0], 0.75)
        self.assertGreater(np.linalg.norm(p[:, 15] - p[:, 13], axis=1).min(), 0.85)
        self.assertLess(np.linalg.norm(p[forward, 20] - p[forward, 14]), 0.12)
        self.assertGreater(p[:, 0, 1].min(), 0.52)

    def test_leg_lift_opens_against_the_band_from_forearm_support(self):
        data = PACK.read_bytes()
        hold, _ = track(data, "side-plank-hold")
        lift, _ = track(data, "side-plank-leg-lift")
        self.assertGreater(hold[:, 8, 1].min(), 0.30)
        self.assertLess(np.ptp(hold[:, :23], axis=0).max(), 0.002)
        self.assertEqual(index(data)["side-plank-leg-lift"][0]["prop"], "thighBand")
        self.assertLess(lift[:, 8, 1].max(), 0.05)
        self.assertGreater(np.ptp(lift[:, 15, 1]), 0.40)
        self.assertLess(np.ptp(lift[:, 0, 1]), 0.002)

    def test_forearm_dips_starting_height_free_arm_and_pause(self):
        data = PACK.read_bytes()
        for key, low, extended, pause in [
            ("hip-raise", True, True, False),
            ("side-plank-hip-dip", False, False, True),
            ("side-plank-with-hip-dip", False, True, False),
            ("side-plank-with-hip-drop", False, False, False),
        ]:
            with self.subTest(key=key):
                p, _ = track(data, key)
                hips = p[:, 0, 1]
                self.assertLess(p[:, 8, 1].max(), 0.05)
                self.assertGreater(np.ptp(hips), 0.14)
                self.assertEqual(hips[0] < 0.26, low)
                self.assertEqual((p[:, 19, 1] > p[:, 17, 1] + 0.50).all(), extended)
                self.assertEqual(np.mean(hips > hips.max() - 0.001) > 0.20, pause)


class SideTests(unittest.TestCase):
    def test_lower_knee_and_stacked_variants(self):
        data = PACK.read_bytes()
        for key, bent, high in [("side-plank", True, True), ("side-bridge", False, False),
                                ("side-plank-lift", False, True), ("side-plank-reach-through", True, False),
                                ("reach-through-side-plank", False, False)]:
            with self.subTest(key=key):
                p, _ = track(data, key)
                self.assertTrue(((p[:, 4, 1] < 0.07) == bent).all())
                self.assertTrue(((p[:, 8, 1] > 0.3) == high).all())
                # The shoes may roll together on their edges. They must not
                # stay vertical as the shins lean far out to the side.
                for b in (3, 13):
                    shin = (p[:, b + 1] - p[:, b + 2]) / 0.43
                    self.assertLess(np.abs((shin * p[:, b + 8]).sum(axis=1)).max(), np.sin(np.deg2rad(18)))

    def test_twist_keeps_the_hand_by_the_head(self):
        data = PACK.read_bytes()
        turn, _ = track(data, "elbow-plank-twist")
        self.assertLess(np.linalg.norm(turn[:, 19] - turn[:, 2], axis=1).max(), 0.21)
        self.assertGreater(np.ptp(turn[:, 18, 1]), 0.25)

    def test_reach_threads_the_hand_under_the_ribs_with_the_elbow_clear(self):
        data = PACK.read_bytes()
        for key in (
            "side-plank-rotation", "side-plank-with-rotation", "side-plank-reach-through", "reach-through-side-plank",
        ):
            with self.subTest(key=key):
                reach, _ = track(data, key)
                middle = reach[len(reach) // 2]
                self.assertLess(middle[19, 1], 0.15)
                self.assertLess(middle[20, 0], middle[1, 0])
                self.assertGreater(segment_clearance(reach[:, 18], reach[:, 0], reach[:, 1]), 0.23)

    def test_dip_before_drive_and_crunch_with_hips_up(self):
        data = PACK.read_bytes()
        combo, _ = track(data, "side-plank-with-hip-dip-and-knee-drive")
        low = combo[:, 0, 1].argmin()
        drive = combo[:, 14, 0].argmax()
        self.assertLess(combo[low, 0, 1], combo[drive, 0, 1] - 0.15)
        self.assertGreater(drive - low, len(combo) * 0.4)
        for key in ("side-plank-crunch", "side-plank-knee-pull"):
            p, _ = track(data, key)
            self.assertLess(np.ptp(p[:, 0, 1]), 0.02)
            self.assertLess(np.linalg.norm(p[:, 14] - p[:, 18], axis=1).min(), 0.12)


class RunningTests(unittest.TestCase):
    def test_heel_flick_and_high_knee(self):
        data = PACK.read_bytes()
        for key, bounds in [("butt-kick", (161, 172)), ("high-knee-run", (192, 201))]:
            p, seconds = track(data, key)
            cadence = 60 / (seconds * (len(p) - 1))
            self.assertTrue(bounds[0] <= cadence <= bounds[1])
        heel, _ = track(data, "butt-kick")
        self.assertLess(heel[0, 15, 2] - heel[0, 13, 2], -0.2)
        self.assertGreater(heel[0, 15, 1], heel[0, 14, 1])
        high, _ = track(data, "high-knee-run")
        self.assertGreater(high[0, 14, 1], high[0, 13, 1] - 0.10)
        self.assertGreater(high[0, 14, 2], high[0, 13, 2] + 0.38)

    def test_sprint_shortens_the_stride(self):
        data = PACK.read_bytes()
        run, run_step = track(data, "running-in-place")
        sprint, sprint_step = track(data, "sprint")
        self.assertLess(sprint_step * (len(sprint) - 1), 0.83 * run_step * (len(run) - 1))
        self.assertLess(sprint[0, 14, 1], run[0, 14, 1] - 0.04)

    def test_punch_with_opposite_knee(self):
        data = PACK.read_bytes()
        for key in ("running-and-punching", "high-knees-with-punches"):
            p, _ = track(data, key)
            self.assertTrue(index(data)[key][0]["fists"])
            for pose, lead, rear in [(p[0], 3, 13), (p[-1], 13, 3)]:
                self.assertGreater(pose[lead + 6, 2] - pose[lead + 4, 2], 0.53)
                self.assertLess(pose[rear + 6, 2] - pose[rear + 4, 2], 0.23)
                self.assertGreater(pose[rear + 1, 1] - pose[lead + 1, 1], 0.12)


class MarchTests(unittest.TestCase):
    def test_grounded_lifts_stay_tall_on_the_support_leg(self):
        data = PACK.read_bytes()
        for key in ("butt-kick-with-chest-opener", "high-knee-drive", "high-knee-jack"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.abs(poses[:, 5:7] - poses[0, 5:7]).max(), 0.001)
                hip, knee, ankle = poses[:, 3:6].transpose(1, 0, 2)
                cosine = ((hip - knee) * (knee - ankle)).sum(axis=1) / 0.43**2
                self.assertGreater(cosine.min(), np.cos(np.radians(28)))

    def test_curl_and_reach_direction(self):
        data = PACK.read_bytes()
        for key, low, high in [
            ("arm-crossover-with-butt-kick", -0.5, -0.2),
            ("butt-kick-with-chest-opener", 1.5, 1.7),
            ("butt-kick-pullback", 0.6, 0.8),
            ("rowing-butt-kick", 0.3, 0.5),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                top = poses[len(poses) // 2]
                self.assertGreater(top[15, 1], top[14, 1] + 0.10)
                self.assertLess(top[15, 2], top[14, 2] - 0.30)
                self.assertTrue(low < top[20, 0] - top[10, 0] < high)

    def test_hands_sweep_under_the_knee_only_on_the_jack(self):
        data = PACK.read_bytes()
        for key, low, high in [
            ("arm-pull-apart-with-high-knee-march", 0.45, 0.56),
            ("high-knee-jack", -0.28, -0.10),
            ("overhead-pulldown-to-high-knee", 0.08, 0.25),
            ("high-knee-pull-down", 0.28, 0.48),
            ("high-knee-drive", 1.0, 1.2),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                top = poses[len(poses) // 2]
                self.assertGreater(top[14, 1], top[13, 1] - 0.03)
                for hand in (10, 20):
                    self.assertTrue(low < top[hand, 1] - top[14, 1] < high)


class RackTimingTests(unittest.TestCase):
    def test_one_bell_presses_keep_the_legs_still_and_free_hand_in_place(self):
        data = PACK.read_bytes()
        strict, _ = track(data, "strict-press")
        seated, _ = track(data, "z-press")
        for poses in (strict, seated):
            self.assertLess(np.ptp(poses[:, [0, 4, 5, 10, 14, 15]], axis=0).max(), 0.001)
            self.assertGreater(np.ptp(poses[:, 20, 1]), 0.55)
        self.assertGreater(strict[:, 0, 1].min(), 0.90)
        self.assertGreater(strict[:, 10, 1].min(), strict[0, 7, 1])
        self.assertLess(seated[:, 0, 1].max(), 0.11)
        self.assertGreater((seated[:, [5, 15], 2] - seated[:, [3, 13], 2]).min(), 0.82)
        self.assertLess(np.linalg.norm(seated[:, 10] - seated[:, 4], axis=1).max(), 0.12)

    def test_bells_trade_places_or_meet_at_lockout(self):
        data = PACK.read_bytes()
        swap, _ = track(data, "kettlebell-seesaw-press")
        left, right = swap[:, 10, 1], swap[:, 20, 1]
        self.assertGreater(left[0] - right[0], 0.55)
        self.assertGreater(right[-1] - left[-1], 0.55)
        np.testing.assert_allclose(left, right[::-1], atol=0.001)
        self.assertLess(np.diff(left).max(), 0.001)
        hold, _ = track(data, "single-arm-kettlebell-press")
        self.assertGreater(hold[:, 10, 1].min(), 2.05)
        self.assertGreater(np.ptp(hold[:, 20, 1]), 0.55)
        self.assertLess(np.abs(hold[:, 10, 1] - hold[:, 20, 1]).min(), 0.002)

    def test_hammer_presses_maintain_a_neutral_grip_while_switching(self):
        data = PACK.read_bytes()
        for key, together in (("hammer-press", True), ("overhead-hammer-press", False)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(poses[:, [12, 22], 2].max(), -0.90)
                self.assertGreater(np.ptp(poses[:, 20, 1]), 0.55)
                self.assertEqual(index(data)[key][0]["hasMirror"], not together)
                expected = poses[:, 20, 1] if together else poses[0, 10, 1]
                np.testing.assert_allclose(poses[:, 10, 1], expected, atol=0.002)

    def test_curl_keeps_elbows_down_and_row_drives_them_back_in_the_hinge(self):
        data = PACK.read_bytes()
        curl, _ = track(data, "dumbbell-curl")
        upper_arms = curl[:, [8, 18]] - curl[:, [7, 17]]
        self.assertLess(np.ptp(upper_arms, axis=0).max(), 0.01)
        self.assertGreater(np.ptp(curl[:, [10, 20], 1], axis=0).min(), 0.60)
        self.assertGreater(np.abs(curl[:, [12, 22], 0]).min(), 0.90)
        row, _ = track(data, "romanian-deadlift-to-bent-over-row")
        hinge, pull = row[len(row) // 4], row[len(row) // 2]
        self.assertLess(hinge[[10, 20], 1].max(), 0.45)
        self.assertAlmostEqual(hinge[1, 1], pull[1, 1], delta=0.025)
        self.assertGreater((pull[[7, 17], 2] - pull[[8, 18], 2]).min(), 0.24)


class BellTests(unittest.TestCase):
    def test_clean_stops_at_the_rack_before_any_press(self):
        data = PACK.read_bytes()
        for key, rack, finish in [
            ("kettlebell-clean", 1.46, 1.46), ("clean", 1.46, 1.46),
            ("kettlebell-snatch", 2.0, 2.0), ("snatch", 2.0, 2.0),
            ("kettlebell-clean-and-press", 1.46, 2.0), ("clean-and-press", 1.46, 2.0),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                bell = poses[:, 23]
                self.assertLess(bell[0, 2], -0.22)
                first = round(1.24 / step)
                self.assertAlmostEqual(bell[first, 1], rack, delta=0.04)
                self.assertAlmostEqual(bell[-1-first, 1], rack, delta=0.04)
                self.assertAlmostEqual(bell[len(bell) // 2, 1], finish, delta=0.04)
                across, forward = loaded_pressure(poses, step, mass=0.274).T
                self.assertLess(abs(across).max(), 0.23)
                self.assertGreater(forward.min(), -0.048)
                self.assertLess(forward.max(), 0.16)

    def test_snatch_drives_with_the_hips_before_bending_the_arm(self):
        # Approximate the two speed peaks in Ross et al., doi:10.7717/peerj.3111/supp-1
        poses, step = track(PACK.read_bytes(), "kettlebell-snatch")
        for path, peak in [(poses, 4.16), (poses[::-1], 3.81)]:
            speed = np.linalg.norm(np.gradient(path[:, 23], step, axis=0), axis=1)
            fastest = np.argmax(speed[:len(speed) // 2])
            self.assertAlmostEqual(speed[fastest], peak, delta=0.17)
            self.assertTrue(0.46 < step * fastest < 0.58)
            shoulder, elbow, grip = path[fastest, [17, 18, 20]]
            self.assertGreater((elbow - shoulder) @ (grip - elbow), 0.3 * 0.35 * np.cos(np.radians(40)))

    def test_double_press_starts_racked_and_finishes_with_both_hands_overhead(self):
        poses, _ = track(PACK.read_bytes(), "kettlebell-press")
        for hand in (10, 20):
            self.assertTrue(1.48 < poses[0, hand, 1] < 1.55)
            self.assertGreater(poses[len(poses) // 2, hand, 1], 2.04)


class BellDrillTests(unittest.TestCase):
    def test_jerk_receives_at_lockout_then_stands(self):
        data = PACK.read_bytes()
        for key in ("jerk", "kettlebell-jerk"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                phases = np.array([0.13, 0.20, 0.282, 0.52])
                dip, drive, catch, stand = poses[np.rint(phases * (len(poses) - 1)).astype(int)]
                self.assertLess(dip[0, 1], drive[0, 1] - 0.07)
                self.assertLess(catch[0, 1], drive[0, 1] - 0.06)
                self.assertGreater(stand[0, 1], catch[0, 1] + 0.06)
                self.assertLess(dip[20, 1], dip[17, 1] + 0.12)
                self.assertGreater(np.linalg.norm(catch[20] - catch[17]), 0.649)
                self.assertGreater(catch[23, 1] - catch[17, 1], 0.50)
                self.assertGreater(stand[23, 1], catch[23, 1] + 0.06)
                across, ahead = loaded_pressure(poses, step).T
                self.assertLess(abs(across).max(), 0.2)
                self.assertGreater(ahead.min(), -0.039)
                self.assertLess(ahead.max(), 0.16)

    def test_gorilla_row_leaves_one_bell_planted(self):
        data = PACK.read_bytes()
        for key in ("gorilla-row", "alternating-gorilla-row", "kettlebell-gorilla-row"):
            with self.subTest(key=key):
                for mirror, support, working in [(False, 10, 20), (True, 20, 10)]:
                    poses, _ = track(data, key, mirrored=mirror)
                    fixed = poses[:, support]
                    self.assertAlmostEqual(fixed[0, 1], 0.239, delta=0.001)
                    self.assertLess(np.ptp(fixed, axis=0).max(), 0.001)
                    self.assertGreater(np.ptp(poses[:, working, 1]), 0.33)
                    self.assertGreater(np.ptp(poses[:, working - 2, 2]), 0.20)

    def test_curl_keeps_the_elbow_pinned_while_the_bell_tips(self):
        poses, _ = track(PACK.read_bytes(), "kettlebell-curl")
        self.assertLess(np.ptp(poses[:, 18], axis=0).max(), 0.015)
        self.assertGreater(np.ptp(poses[:, 20, 1]), 0.58)
        self.assertGreater((poses[:, 20, 1] - poses[:, 23, 1]).min(), 0.15)
        self.assertGreater(np.ptp(poses[:, 20, 2] - poses[:, 23, 2]), 0.035)

    def test_windmill_shifts_the_hips_under_a_straight_arm(self):
        poses, _ = track(PACK.read_bytes(), "kettlebell-windmill")
        self.assertGreater((poses[:, 20, 1] - poses[:, 17, 1]).min(), 0.63)
        self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
        deep = poses[np.argmin(poses[:, 10, 1])]
        self.assertGreater(deep[0, 0] - poses[0, 0, 0], 0.15)
        self.assertLess(deep[0, 2] - poses[0, 0, 2], -0.10)
        self.assertLess(deep[10, 1], deep[4, 1] - 0.13)
        self.assertGreater(deep[17, 1] - deep[7, 1], 0.30)


class BallPlankTests(unittest.TestCase):
    def test_roll_changes_hands_without_sliding_through_a_palm(self):
        data = PACK.read_bytes()
        for mirror, sign, hand, wrist in [(False, 1, 20, 9), (True, -1, 10, 19)]:
            poses, step = track(data, "medicine-ball-pass", mirrored=mirror)
            x = poses[:, 23, 0]
            axis = poses[:, hand + 2]
            tilt = np.arctan2(sign * axis[:, 1], -sign * axis[:, 0])
            contact = np.linalg.norm(poses[:, hand] - poses[:, 23], axis=1) < 0.1476
            self.assertGreater((sign * x).max(), 0.20)
            self.assertLess(abs(x[[0, -1]]).max(), 0.001)
            self.assertLess(np.ptp(poses[:, wrist], axis=0).max(), 0.001)
            self.assertLess(np.ptp(poses[:, 0, 0]), 0.03)
            # Constant speed between hands. Under the hand, the palm turns
            # through the same arc length as the ball rolls across the mat.
            free_speed = abs(np.diff(x) / step)[~contact[:-1]]
            self.assertGreater(free_speed.min(), 0.15)
            self.assertLess(np.ptp(free_speed), 0.001)
            self.assertGreater(np.ptp(x[contact]), 0.05)
            self.assertLess(np.ptp((x - 0.115 * tilt)[contact]), 0.0001)

    def test_burpee_transfers_weight_to_the_ball_before_each_hop(self):
        poses, step = track(PACK.read_bytes(), "medicine-ball-burpee")
        ball = poses[1:-1, 23]
        toes = poses[1:-1, [6, 16]]
        hopping = toes[:, :, 1].min(axis=1) > 0.037
        self.assertEqual(np.count_nonzero(np.diff(hopping.astype(int)) == 1), 2)
        self.assertGreater(hopping.sum() * step, 0.65)
        self.assertGreater(poses[0, 23, 1], 1.2)
        self.assertLess(toes[len(toes) // 2, :, 2].max(), -0.65)
        self.assertLess(abs(ball[hopping, 1] - 0.115).max(), 0.0001)
        self.assertLess(np.ptp(ball[hopping], axis=0).max(), 0.0001)
        # A sphere has one ground contact. Limit shear as well as the
        # pressure offset so the palms can keep the ball from rolling.
        force, torque = ground_load(poses, step, mass=0.055)
        self.assertGreater(force[:, 1].min(), 4)
        pressure = -torque[:, 0] / force[:, 1]
        self.assertLess(abs(pressure[hopping] - ball[hopping, 2]).max(), 0.0002)
        self.assertLess(abs(force[hopping, 2] / force[hopping, 1]).max(), 0.16)
        standing = pressure[ball[:, 1] > 0.116]
        self.assertGreater(standing.min(), -0.13)
        self.assertLess(standing.max(), 0.11)

    def test_push_up_lowers_the_chest_between_fixed_feet_and_ball(self):
        poses, _ = track(PACK.read_bytes(), "push-up-on-ball")
        self.assertLess(np.ptp(poses[:, [6, 16, 23]], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(poses[:, 1, 1]), 0.35)
        self.assertLess(abs(poses[:, 23, 1] - 0.115).max(), 0.001)

    def test_climber_drives_alternate_knees_toward_a_stationary_ball(self):
        data = PACK.read_bytes()
        for mirror, knee, support in [(False, 14, 6), (True, 4, 16)]:
            poses, _ = track(data, "medicine-ball-mountain-climber", mirrored=mirror)
            self.assertLess(np.ptp(poses[:, [support, 23]], axis=0).max(), 0.001)
            self.assertLess(np.ptp(poses[:, 1, 1]), 0.03)
            self.assertGreater(np.ptp(poses[:, knee, 2]), 0.65)
            self.assertGreater(poses[:, knee + 2, 1].max(), 0.14)


class BallSlamTests(unittest.TestCase):
    def test_non_bouncing_ball_falls_under_gravity_and_waits_for_both_hands(self):
        data = PACK.read_bytes()
        for key in ("slam-ball-slam", "overhead-slam", "medicine-ball-overhead-slam", "medicine-ball-slam",
                    "slam-ball-squat-slam", "squat-slam", "slam-ball-overhead-slam", "burpee-slam", "slam-ball-burpee-slam"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                ball = poses[:, 23]
                apex = ball[:, 1].argmax()
                self.assertGreater(ball[apex, 1] - poses[apex, 2, 1], 0.33)
                self.assertGreater(np.linalg.norm(poses[apex, 7] - poses[apex, 9]), 0.56)
                held = np.linalg.norm(poses[:, [10, 20]] - ball[:, None], axis=2) < 0.1476
                np.testing.assert_array_equal(held[:, 0], held[:, 1])
                free = np.flatnonzero(~held[:, 0])
                self.assertGreater(len(free), 45)
                start, end = free[0], free[-1]
                self.assertGreater(start, apex)
                self.assertEqual(len(free), end - start + 1)
                self.assertLess(end, len(ball) - 1)
                impact = start + ball[start:end, 1].argmin()
                self.assertGreater((impact - start) * step, 0.14)
                velocity = np.diff(ball[start - 1:impact + 1], axis=0) / step
                self.assertLess(velocity[0, 1], -3.5)
                acceleration = np.diff(velocity, axis=0) / step
                self.assertLess(abs(acceleration + [0, 9.80665, 0]).max(), 0.05)
                self.assertAlmostEqual(ball[impact, 1], 0.115, places=5)
                self.assertGreater((end - impact) * step, 0.25)
                self.assertLess(np.ptp(ball[impact:end + 2], axis=0).max(), 0.0001)

    def test_only_the_rising_slam_lifts_both_heels_at_the_top(self):
        data = PACK.read_bytes()
        for key, rises in [("medicine-ball-slam", True), ("medicine-ball-overhead-slam", False)]:
            poses, _ = track(data, key)
            apex = poses[:, 23, 1].argmax()
            self.assertGreater(poses[0, 23, 1], 1.2)
            self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
            lift = poses[apex, [5, 15], 1] - poses[0, [5, 15], 1]
            self.assertAlmostEqual(lift[0], lift[1], places=4)
            self.assertEqual(lift.min() > 0.03, rises)

    def test_squat_starts_low_and_keeps_the_prescribed_stance(self):
        data = PACK.read_bytes()
        for key, split in [("slam-ball-squat-slam", False), ("squat-slam", True), ("slam-ball-overhead-slam", True)]:
            poses, _ = track(data, key)
            self.assertLess(poses[0, 0, 1], 0.5)
            self.assertAlmostEqual(poses[0, 23, 1], 0.115, places=5)
            self.assertGreater(np.ptp(poses[:, 0, 1]), 0.40)
            self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
            self.assertEqual(abs(poses[0, 6, 2] - poses[0, 16, 2]) > 0.18, split)

    def test_burpee_hops_on_a_fixed_ball_before_throwing(self):
        data = PACK.read_bytes()
        for key in ("burpee-slam", "slam-ball-burpee-slam"):
            poses, step = track(data, key)
            toes = poses[1:-1, [6, 16]]
            hops = toes[:, :, 1].min(axis=1) > 0.037
            self.assertEqual(np.count_nonzero(np.diff(hops.astype(int)) == 1), 2)
            self.assertLess(np.flatnonzero(hops)[-1], poses[:, 23, 1].argmax())
            self.assertLess(toes[:, :, 2].max(axis=1).min(), -0.65)
            ball = poses[1:-1, 23][hops]
            self.assertLess(abs(ball[:, 1] - 0.115).max(), 0.0001)
            self.assertLess(np.ptp(ball, axis=0).max(), 0.0001)
            force, torque = ground_load(poses, step)
            self.assertLess(abs(-torque[hops, 0] / force[hops, 1] - ball[:, 2]).max(), 0.0002)


class BallThrowTests(unittest.TestCase):
    rotations = {"medicine-ball-rotational-throw": 0, "medicine-ball-side-toss": 0, "rotational-throw": 0.158}

    def test_wall_rebounds_preserve_gravity_and_lose_forward_speed(self):
        data = PACK.read_bytes()
        for key in ("medicine-ball-chest-pass", "chest-pass", "medicine-ball-wall-ball",
                    "medicine-ball-overhead-throw", "medicine-ball-scoop-toss", "sit-up-throw",
                    "wall-ball", "overhead-throw", *self.rotations):
            with self.subTest(key=key):
                poses, step = track(data, key)
                ball = poses[:, 23]
                gaps = np.linalg.norm(poses[:, [10, 20]] - ball[:, None], axis=2)
                free = np.flatnonzero(gaps.min(axis=1) > 0.1476)
                self.assertGreater(len(free), 40)
                release, catch = free[0] - 1, free[-1] + 1
                self.assertEqual(len(free), catch - release - 1)
                self.assertLess(gaps[:release + 1].max(), 0.1476)
                self.assertLess(gaps[catch:].max(), 0.1476)
                impact = ball[:, 2].argmax()
                self.assertTrue(release < impact < catch)
                self.assertAlmostEqual(ball[impact, 2] + 0.115, 0.45, delta=0.0001)
                speed = np.diff(ball, axis=0) / step
                self.assertGreater(speed[impact - 1, 2], 1)
                self.assertTrue(0.6 < -speed[impact, 2] / speed[impact - 1, 2] < 1)
                for edge in (release, catch):
                    self.assertLess(np.abs(speed[edge] - speed[edge - 1]).max(), 0.12)
                acceleration = np.diff(speed[release:catch], axis=0) / step
                self.assertLess(abs(acceleration[:, 1] + 9.80665).max(), 0.05)
                horizontal = np.delete(acceleration[:, [0, 2]], impact - release - 1, axis=0)
                self.assertLess(abs(horizontal).max(), 0.01)

                pivot = key in self.rotations
                fixed = [5, 6, 16] if pivot else [5, 6, 15, 16]
                self.assertLess(np.ptp(poses[:, fixed], axis=0).max(), 0.001)
                ankles = poses[0, [5, 15], 2].mean()
                rear = ankles - (0.16 if pivot else 0.04)
                if key == "sit-up-throw":
                    rear = poses[1:-1, 1, 2]

                # During flight the athlete bears only their own weight.
                body_force, body_torque = ground_load(poses, step)
                flight = slice(release, catch - 1)
                for load in (0.035, 0.055):
                    force, torque = ground_load(poses, step, mass=load)
                    force[flight] = body_force[flight]
                    torque[flight] = body_torque[flight]
                    self.assertGreater(force[:, 1].min(), 0)
                    pressure = torque[:, [2, 0]] * [1, -1] / force[:, 1, None]
                    side_limit = 0.14 if pivot else 0.05 if key == "overhead-throw" else 0.01
                    self.assertLess(abs(pressure[:, 0]).max(), side_limit)
                    self.assertGreater((pressure[:, 1] - rear).min(), 0)
                    self.assertLess(pressure[:, 1].max(), ankles + 0.16)

    def test_side_on_throw_turns_hips_before_shoulders_and_pivots_on_rear_forefoot(self):
        data = PACK.read_bytes()
        for key, stagger in self.rotations.items():
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertAlmostEqual(poses[0, 5, 0] - poses[0, 15, 0], stagger, delta=0.005)
                self.check_turn(poses)

    def check_turn(self, poses: np.ndarray) -> None:
        hips = poses[:, 13] - poses[:, 3]
        shoulders = poses[:, 17] - poses[:, 7]
        ball = poses[:, 23]
        windup = ball[:, 2].argmin()
        release = np.flatnonzero(np.linalg.norm(poses[:, 10] - ball, axis=1) > 0.1476)[0] - 1
        self.assertLess(shoulders[0, 2], -0.35)
        self.assertLess(ball[windup, 2], poses[windup, 0, 2] - 0.23)
        self.assertLess(ball[windup, 1], poses[windup, 1, 1] - 0.22)
        self.assertLess(hips[windup, 0], 0)
        self.assertGreater(hips[release, 0], 0.16)
        self.assertGreater(shoulders[release, 0], 0.35)
        returning = slice(windup, release)
        self.assertLess(np.argmax(hips[returning, 0] > 0), np.argmax(shoulders[returning, 0] > 0))
        self.assertGreater(poses[release, 15, 1] - poses[0, 15, 1], 0.075)
        for hip in (3, 13):
            joints = poses[:, hip:hip + 4].transpose(1, 0, 2)
            self.assertLess(knee_deviation(*joints).max(), 0.01)

    def test_sit_up_rises_from_the_floor_before_the_ball_leaves_the_hands(self):
        poses, _ = track(PACK.read_bytes(), "sit-up-throw")
        ball = poses[:, 23]
        self.assertLess(poses[0, 2, 1], 0.14)
        self.assertTrue(0.115 < ball[0, 1] < 0.22)
        self.assertLess(ball[0, 2], poses[0, 2, 2] - 0.3)
        self.assertLess(poses[:, 0, 1].max(), 0.13)
        free = np.flatnonzero(np.linalg.norm(poses[:, 10] - ball, axis=1) > 0.1476)
        self.assertGreater(poses[free, 1, 1].min(), 0.59)
        self.assertLess(poses[-1, 2, 1], 0.14)

    def test_stance_and_target_height(self):
        data = PACK.read_bytes()
        for key, stagger in (("medicine-ball-chest-pass", 0), ("chest-pass", 0.35)):
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertAlmostEqual(poses[0, 5, 2] - poses[0, 15, 2], stagger, delta=0.01)
                self.assertLess(ankle_angles(poses)[1].max(), 34)
                self.assertLess(np.ptp(poses[:, 0, 1]), 0.05)
                self.assertLess(poses[:, 23, 1].max(), poses[0, 2, 1])
                peak = np.linalg.norm(np.diff(poses[:, 23], axis=0), axis=1).max() / step
                self.assertTrue(3.3 < peak < 5.1)
        for key in ("medicine-ball-wall-ball", "wall-ball"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.check_high_target(poses)

    def check_high_target(self, poses: np.ndarray) -> None:
        bottom = poses[:, 0, 1].argmin()
        impact = poses[:, 23, 2].argmax()
        self.assertLess(bottom, impact)
        self.assertLess(poses[bottom, 0, 1], poses[bottom, 4, 1])
        self.assertLess(ankle_angles(poses)[1].max(), 34)
        self.assertGreater(poses[impact, 23, 1], 2.44)
        self.assertGreater(poses[impact, 0, 1] - poses[bottom, 0, 1], 0.4)

    def test_overhead_throw_carries_the_ball_clear_of_the_crown(self):
        data = PACK.read_bytes()
        for key, split in (("medicine-ball-overhead-throw", 0), ("overhead-throw", 0.276)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertAlmostEqual(poses[0, 5, 2] - poses[0, 15, 2], split, delta=0.005)
                relative = poses[:, 23] - poses[:, 2]
                self.assertLess(relative[0, 2], -0.10)
                self.assertGreater(relative[:, 1].min(), 0.23)
                self.assertGreater(relative[:, 2].max(), 0.9)

    def test_scoop_starts_between_the_knees_and_uses_the_hips(self):
        poses, _ = track(PACK.read_bytes(), "medicine-ball-scoop-toss")
        bottom = poses[:, 0, 1].argmin()
        ball = poses[:, 23]
        knees = poses[bottom, [4, 14]]
        self.assertGreater(np.ptp(knees[:, 0]), 0.5)
        self.assertLess(ball[bottom, 1], knees[:, 1].min())
        self.assertLess(abs(ball[bottom, 2] - knees[:, 2].mean()), 0.08)
        release = np.flatnonzero(np.linalg.norm(poses[:, 10] - ball, axis=1) > 0.1476)[0] - 1
        self.assertGreater(poses[release, 0, 1] - poses[bottom, 0, 1], 0.20)
        self.assertLess(ball[release, 1], poses[release, 1, 1])
        self.assertGreater(ball[:, 1].max() - ball[bottom, 1], 1.2)


class MedicineBallTests(unittest.TestCase):
    def test_knee_rises_to_the_elbow_as_the_ball_comes_down(self):
        poses, _ = track(PACK.read_bytes(), "medicine-ball-knee-to-elbow")
        peak = poses[:, 14, 1].argmax()
        self.assertGreater(poses[0, 23, 1], poses[0, 2, 1] + 0.25)
        self.assertGreater(poses[peak, 14, 1], poses[peak, 0, 1] + 0.08)
        self.assertLess(np.linalg.norm(poses[peak, 18] - poses[peak, 14]), 0.12)
        self.assertLess(poses[peak, 23, 1], poses[peak, 1, 1] - 0.15)
        self.assertLess(np.ptp(poses[:, [5, 6]], axis=0).max(), 0.001)

    def test_chop_tracks_outside_the_front_knee_as_the_other_foot_crosses(self):
        poses, _ = track(PACK.read_bytes(), "medicine-ball-curtsy-lunge-to-woodchop")
        low = poses[poses[:, 23, 1].argmin()]
        self.assertGreater(poses[0, 23, 1], poses[0, 2, 1] + 0.25)
        self.assertLess(low[16, 0], low[6, 0] - 0.14)
        self.assertLess(low[16, 2], low[6, 2] - 0.68)
        self.assertLess(low[23, 0], low[4, 0] - 0.27)
        self.assertLess(low[23, 1], low[4, 1] + 0.25)

    def test_lunge_finishes_before_the_press(self):
        poses, _ = track(PACK.read_bytes(), "reverse-lunge-to-press")
        low = poses[:, 14, 1].argmin()
        high = np.flatnonzero(poses[:, 23, 1] > poses[:, 2, 1] + 0.20)
        self.assertGreater(len(high), 0)
        self.assertLess(low, high[0])
        self.assertLess(poses[low, 14, 1], 0.18)
        self.assertLess(np.abs(poses[high, 16, 2] - poses[high, 6, 2]).max(), 0.001)

    def test_shared_grip_and_squat_timing(self):
        data = PACK.read_bytes()
        for key in ("medicine-ball-squat-press", "medicine-ball-squat-to-press"):
            poses, step = track(data, key)
            above_face = np.flatnonzero(poses[:, 23, 1] > poses[:, 1, 1] + 0.20)
            self.assertGreater(len(above_face), 0)
            rise_left = poses[0, 0, 1] - poses[above_face[0], 0, 1]
            self.assertEqual(rise_left > 0.07, key == "medicine-ball-squat-to-press")
            for load in (0.025, 0.066):
                z = loaded_pressure(poses, step, mass=load)[:, 1]
                self.assertGreater(z.min(), -0.05)
                self.assertLess(z.max(), 0.18)

    def test_figure_eight_crosses_in_the_middle_unlike_a_circle(self):
        poses, _ = track(PACK.read_bytes(), "medicine-ball-figure-eight")
        ball = poses[np.rint(np.arange(4) * (len(poses) - 1) / 4).astype(int), 23]
        self.assertTrue(np.all(ball[:, 0] * [1, -1, -1, 1] > 0.17))
        self.assertGreater(ball[::2, 1].min() - ball[1::2, 1].max(), 0.9)

    def test_twist_pivots_only_when_standing(self):
        data = PACK.read_bytes()
        seated, _ = track(data, "russian-twist")
        upright, _ = track(data, "medicine-ball-russian-twist")
        self.assertLess(seated[:, 0, 1].max(), 0.14)
        self.assertLess(np.ptp(seated[:, [5, 15], 1]), 0.001)
        self.assertGreater(np.ptp(seated[:, 23, 0]), 0.20)
        self.assertGreater(upright[:, 5, 1].max(), 0.15)
        self.assertLess(np.ptp(upright[:, 6], axis=0).max(), 0.001)

    def test_extend_or_tuck_the_arms_before_rotating(self):
        data = PACK.read_bytes()
        for key in ("lunge-with-twist", "medicine-ball-lunge-to-rotation", "lunge-to-rotation"):
            poses, _ = track(data, key)
            bottom = poses[len(poses) // 2]
            self.assertLess(bottom[14, 1], 0.18)
            reach = np.linalg.norm(bottom[23] - bottom[1])
            self.assertEqual(reach > 0.5, key != "lunge-with-twist")
            self.assertLess(bottom[23, 0], bottom[4, 0] - 0.10)


class ProneReachTests(unittest.TestCase):
    def test_prone_lat_pull_lifts_the_chest_as_the_elbows_draw_back(self):
        p, _ = track(PACK.read_bytes(), "lat-pulldown")
        start, midway, top = p[[0, len(p) // 4, len(p) // 2]]
        self.assertGreater(start[[9, 19], 2].min() - start[1, 2], 0.54)
        self.assertGreater(midway[1, 1] - start[1, 1], 0.01)
        self.assertGreater(top[1, 1] - midway[1, 1], 0.01)
        self.assertGreater((start[[8, 18], 2] - midway[[8, 18], 2]).min(), 0.15)
        self.assertGreater(top[1, 2] - top[[8, 18], 2].max(), 0.18)

    def test_foot_support_during_the_pull(self):
        data = PACK.read_bytes()
        for key in ("superman-back-extension", "superman-pulldown", "superman-pull", "superman-pull-back",
                    "lat-pulldown"):
            poses, _ = track(data, key)
            self.assertGreater(np.ptp(poses[:, 20, 2]), 0.35)
            toes = poses[:, [6, 16], 1] - poses[0, [6, 16], 1]
            lifted = key in {"superman-back-extension", "superman-pulldown"}
            self.assertEqual(toes[len(poses) // 2].min() > 0.05, lifted)
            self.assertEqual(np.max(np.abs(toes)) < 0.002, not lifted)

    def test_reach_and_lift_together(self):
        for key in ("superman", "superman-lift"):
            poses, _ = track(PACK.read_bytes(), key)
            top = poses[len(poses) // 2]
            self.assertGreater(top[20, 2] - top[1, 2], 0.62)
            self.assertGreater(top[20, 1] - poses[0, 20, 1], 0.10)
            self.assertGreater(top[6, 1] - poses[0, 6, 1], 0.06)

    def test_lift_each_letter_and_lower_between(self):
        poses, _ = track(PACK.read_bytes(), "prone-y-t-i")
        lifts = np.rint(np.array([0.085, 0.35, 0.67]) * (len(poses) - 1)).astype(int)
        shoulder = poses[lifts, 17]
        hand = poses[lifts, 20]
        self.assertTrue(np.all(hand[:, 1] > 0.13))
        np.testing.assert_allclose((hand - shoulder)[:, 2], [0.46, 0, -0.64], atol=0.03)
        for first, last in zip(lifts[:-1], lifts[1:], strict=True):
            self.assertLess(poses[first:last, 20, 1].min(), 0.10)

    def test_sweep_wide_to_the_hips_without_bending_the_elbows(self):
        poses, _ = track(PACK.read_bytes(), "snow-angel")
        arm = poses[:, 20] - poses[:, 17]
        self.assertGreater(np.linalg.norm(arm, axis=1).min(), 0.64)
        self.assertGreater(arm[:, 0].max(), 0.63)
        self.assertGreater(arm[0, 2], 0.62)
        self.assertLess(arm[len(poses) // 2, 2], -0.62)


class AssistedTests(unittest.TestCase):
    def setUp(self):
        self.data = PACK.read_bytes()
        self.entries = index(self.data)

    def supported(self, key: str, *, bilateral: bool = False) -> np.ndarray:
        entry = self.entries[key][0]
        self.assertEqual(entry["prop"], "straps")
        self.assertEqual(entry["hasMirror"], not bilateral)
        poses, _ = track(self.data, key)
        planted = [5, 6, 15, 16] if bilateral else [5, 6]
        self.assertLess(np.ptp(poses[:, planted], axis=0).max(), 0.001)
        return poses

    def test_two_feet_stay_down_as_the_arms_finish_low_narrow_or_wide(self):
        for key, width, height in [
            ("squat-and-low-row", 0.46, 1.27),
            ("squat-to-i-fly", 0.38, 2.10),
            ("squat-to-y-raise", 1.00, 2.02),
        ]:
            with self.subTest(key=key):
                poses = self.supported(key, bilateral=True)
                up, down = poses[0], poses[len(poses) // 2]
                self.assertGreater(up[0, 1] - down[0, 1], 0.28)
                self.assertGreater(np.linalg.norm(down[20] - down[17]), 0.64)
                self.assertAlmostEqual(up[20, 0] - up[10, 0], width, delta=0.06)
                self.assertAlmostEqual(up[20, 1], height, delta=0.08)

    def test_crossing_and_knee_drive_are_independent(self):
        for key, cross, drive in [
            ("trx-basic-lunge", False, False),
            ("crossover-curtsy-lunge", True, False),
            ("reverse-lunge-and-knee-drive", False, True),
            ("crossover-lunge", True, True),
        ]:
            with self.subTest(key=key):
                poses = self.supported(key)
                step = np.argmin(poses[:, 16, 2])
                self.assertLess(poses[step, 16, 2], -0.54)
                self.assertEqual(poses[step, 16, 0] < poses[step, 6, 0], cross)
                self.assertEqual(poses[step:, 15, 1].max() > 0.5, drive)

    def test_free_heel_and_partial_return_distinguish_single_leg_squats(self):
        for key, fold, pulse in [
            ("single-leg-squat", False, False),
            ("trx-pistol-squat", False, True),
            ("quadriceps-focused-leg-exercise", True, False),
        ]:
            with self.subTest(key=key):
                poses = self.supported(key)
                middle = len(poses) // 2
                self.assertEqual(poses[:middle, 15, 2].min() < -0.3, fold)
                self.assertGreater(poses[:, 15, 2].max(), 0.48)
                low = poses[:, 0, 1] < 0.5
                self.assertEqual(np.count_nonzero(low[1:] & ~low[:-1]), 2 if pulse else 1)

    def test_deadlift_tips_the_trunk_and_sends_the_leg_back(self):
        poses = self.supported("trx-deadlift")
        low = poses[len(poses) // 2]
        self.assertLess(low[15, 2], -0.9)
        self.assertGreater(low[1, 2] - low[0, 2], 0.37)
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.12)


class PlankHopTests(unittest.TestCase):
    def setUp(self):
        self.data = PACK.read_bytes()

    def hops(self, key: str, count: int) -> np.ndarray:
        poses, step = track(self.data, key)
        self.assertLess(np.ptp(poses[:, [9, 10, 19, 20]], axis=0).max(), 0.001)
        self.check_palm_support(poses, step, count)
        return poses

    def hop_load(self, poses: np.ndarray, step: float, count: int) -> tuple[np.ndarray, np.ndarray]:
        toes = poses[1:-1, [6, 16], 1]
        self.assertLess(np.ptp(toes, axis=1).max(), 0.001)
        airborne = toes[:, 0] > 0.037
        self.assertEqual(np.count_nonzero(airborne[1:] & ~airborne[:-1]), count)

        force, torque = ground_load(poses, step)
        self.assertGreater(force[:, 1].min(), 0)
        self.assertLess((np.linalg.norm(force[:, [0, 2]], axis=1) / force[:, 1]).max(), 0.65)
        return airborne, -torque[:, 0] / force[:, 1]

    def check_palm_support(self, poses: np.ndarray, step: float, count: int) -> np.ndarray:
        # Both shoes leave the ground, so only the palms support the athlete.
        airborne, z = self.hop_load(poses, step, count)
        pressure = z - poses[1:-1, 9, 2]
        self.assertGreater(pressure[airborne].min(), 0.05)
        self.assertLess(pressure[airborne].max(), 0.13)
        return np.flatnonzero(airborne) + 1

    def test_open_and_closed_keeps_pressure_on_both_forearms(self):
        p, dt = track(self.data, "plank-open-and-closed")
        self.assertLess(np.ptp(p[:, [8, 9, 18, 19]], axis=0).max(), 0.001)
        self.assertLess(p[:, [8, 9, 18, 19], 1].max(), 0.049)
        self.assertLess(p[0, 16, 0], 0.10)
        self.assertGreater(p[len(p) // 2, 16, 0], 0.30)
        air, z = self.hop_load(p, dt, 2)
        # The planted forearm starts 25 mm forward of the elbow pivot on the rig.
        self.assertGreater(z[air].min(), p[0, 8, 2] + 0.025)
        self.assertLess(z[air].max(), p[0, 9, 2])

    def test_fling_reaches_after_landing_wide(self):
        p, dt = track(self.data, "plank-jack-fling")
        air = self.check_palm_support(p, dt, 2)
        self.assertLess(np.ptp(p[:, [9, 10]], axis=0).max(), 0.001)
        self.assertLess(p[air, 19, 1].max(), 0.049)
        self.assertGreater(p[len(p) // 2, 19, 1], 0.54)
        self.assertGreater(p[len(p) // 2, 19, 2], 1.10)
        lifted = p[1:-1, 19, 1] > 0.049
        self.assertGreater(p[1:-1, 16, 0][lifted].min(), 0.30)
        pressure = loaded_pressure(p, dt, mass=0)[lifted]
        edge = support_edge(pressure, p[1:-1, 16][lifted], p[1:-1, 10][lifted])
        self.assertGreater((edge - pressure[:, 0]).min(), 0)

    def test_walkouts_shift_weight_before_each_step_and_hold_the_plank_during_hops(self):
        for key in ("plank-walkout", "inchworm", "inchworm-with-hop", "inchworm-hop"):
            with self.subTest(key=key):
                p, dt = track(self.data, key)
                pressure = loaded_pressure(p, dt, mass=0)
                for sign, toe, hand, free in [(-1, 6, 20, 9), (1, 16, 10, 19)]:
                    step = (p[1:-1, free, 1] > 0.049) & (p[1:-1, hand - 1, 1] < 0.049)
                    edge = support_edge(pressure[step], p[1:-1, toe][step], p[1:-1, hand][step])
                    self.assertLess((sign * (pressure[step, 0] - edge)).max(), 0)
                jack = key == "plank-walkout"
                air = self.check_palm_support(p, dt, 4 if jack else 2)
                hands = p[air[0]:air[-1]+1, [9, 19]]
                self.assertLess(hands[:, :, 1].max(), 0.049)
                self.assertLess(np.ptp(hands, axis=0).max(), 0.001)
                self.assertEqual(p[:, 16, 0].max() > 0.30, jack)
                self.assertEqual(np.ptp(p[:, 16, 2]) > 0.27, not jack)
                self.assertEqual(p[0, 9, 1] < 0.05, key == "inchworm-with-hop")
                self.assertEqual(p[-1, 9, 1] > p[-1, 2, 1], key == "inchworm")
                low = p[:, 1, 1] < 0.25
                self.assertEqual(np.count_nonzero(low[1:] & ~low[:-1]), int(key == "inchworm-hop"))
                self.assertFalse(low[air[0]:].any())

    def test_outward_jack_forward_hop_and_wide_frogger(self):
        for key, wide, advance in [
            ("plank-jack", True, 0.03), ("plank-hop", False, 0.48),
            ("plank-tuck", False, 0.58), ("plank-frogger", True, 0.89),
        ]:
            with self.subTest(key=key):
                poses = self.hops(key, 2)
                landing = poses[len(poses) // 2]
                self.assertEqual(landing[16, 0] > landing[19, 0], wide)
                self.assertAlmostEqual(landing[16, 2] - poses[0, 16, 2], advance, delta=0.045)

    def test_frog_lands_forward_and_outside_while_push_up_jack_lowers_between_the_hands(self):
        frog = self.hops("frog-jump", 2)
        jack = self.hops("push-up-jack", 2)
        for poses in (frog, jack):
            wide = poses[len(poses) // 2]
            self.assertGreater(wide[16, 0], wide[19, 0] + 0.06)
            self.assertLess(wide[16, 1], 0.037)
        self.assertGreater(frog[:, 1, 1].min(), 0.54)
        self.assertGreater(frog[:, 16, 2].max() - frog[0, 16, 2], 0.95)
        self.assertLess(jack[:, 1, 1].min(), 0.21)
        self.assertLess(np.ptp(jack[:, 16, 2]), 0.12)
        self.assertGreater(jack[jack[:, 1, 1] < 0.26, 16, 0].min(), 0.28)

    def test_bear_presses_hop_back_before_bending_the_arms(self):
        for key, close in [("bear-plank-to-push-up", True), ("bear-push-up", False)]:
            with self.subTest(key=key):
                poses = self.hops(key, 2)
                self.assertTrue(0.085 < poses[0, 14, 1] < 0.13)
                self.assertGreater(poses[0, 16, 2] - poses[:, 16, 2].min(), 0.36)
                airborne = poses[:, 16, 1] > 0.037
                self.assertGreater(poses[airborne, 1, 1].min(), 0.55)
                bottom = poses[poses[:, 1, 1].argmin()]
                self.assertLess(bottom[1, 1], 0.21)
                self.assertGreater(np.linalg.norm(bottom[13] - bottom[15]), 0.84)
                self.assertEqual(bottom[18, 0] < 0.30, close)

    def test_walk_to_bear_steps_both_feet_and_keeps_the_knees_off_the_floor(self):
        for key, order in [("plank-to-bear-plank", [1, 0, 1, 0]), ("plank-to-bear", [1, 0, 0, 1])]:
            with self.subTest(key=key):
                poses, _ = track(self.data, key)
                self.assertLess(np.ptp(poses[:, [9, 10, 19, 20]], axis=0).max(), 0.001)
                airborne = poses[:, [6, 16], 1] > 0.037
                self.assertFalse(airborne.all(axis=1).any())
                steps = np.nonzero(airborne[1:] & ~airborne[:-1])[1]
                self.assertEqual(steps.tolist(), order)
                self.assertGreater(poses[:, [4, 14], 1].min(), 0.08)
                self.assertLess(poses[len(poses) // 2, [4, 14], 1].max(), 0.12)
                self.assertLess(ankle_angles(poses)[1].max(), 35)

    def test_straight_leg_tuck_keeps_knees_long_at_the_top(self):
        poses = self.hops("plank-to-straight-leg-tuck", 2)
        landing = poses[len(poses) // 2]
        self.assertGreater(landing[0, 1], 0.85)
        self.assertGreater(np.linalg.norm(landing[3] - landing[5]), 0.84)

    def test_jack_comes_before_grounded_pike_jumping_pike_or_tuck(self):
        for key, count, height in [
            ("plank-jack-and-pike", 2, 0.79),
            ("plank-jack-and-pike-jump", 4, 0.90),
            ("plank-jack-and-tuck", 4, 0.72),
        ]:
            with self.subTest(key=key):
                poses = self.hops(key, count)
                jack = poses[:len(poses) // 3]
                finish = poses[len(poses) // 2:]
                self.assertGreater(jack[:, 16, 0].max(), 0.30)
                self.assertLess(jack[:, 0, 1].max(), 0.51)
                self.assertLess(finish[:, 16, 0].max(), 0.1)
                self.assertAlmostEqual(finish[:, 0, 1].max(), height, delta=0.04)


class ClimberTests(unittest.TestCase):
    def test_knee_targets_in_order_without_changing_the_planted_foot(self):
        data = PACK.read_bytes()
        entries = index(data)
        for key, low, targets in [
            ("plank-knee-drive", False, ["center"]),
            ("plank-knee-tuck", False, ["center"]),
            ("plank-to-knee-tuck", False, ["center"]),
            ("cross-climber", False, ["across"]),
            ("cross-mountain-climber", False, ["across"]),
            ("cross-body-mountain-climber", False, ["across"]),
            ("spider-climber", False, ["outside"]),
            ("knee-to-elbow-climber", False, ["outside"]),
            ("spider-crunch", True, ["outside"]),
            ("low-spiderman-plank", True, ["outside"]),
            ("plank-knee-drive-to-spider-climber", False, ["center", "outside"]),
            ("point-climber", False, ["center", "across", "outside"]),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertTrue(entries[key][0]["alternating"])
                self.assertLess(np.ptp(poses[:, [6, 9, 19]], axis=0).max(), 0.001)
                self.assertEqual(poses[:, 18, 1].max() < 0.06, low)
                forward = poses[:, 14, 2] > 0.30
                self.assertEqual(np.count_nonzero(forward[1:] & ~forward[:-1]), len(targets))
                for segment, target in zip(np.array_split(poses, len(targets)), targets, strict=True):
                    peak = segment[segment[:, 14, 2].argmax()]
                    knee = peak[14, 0]
                    self.assertLess(peak[16, 1], peak[14, 1])
                    if target == "across":
                        self.assertLess(knee, -0.10)
                    elif target == "outside":
                        self.assertGreater(knee, peak[18, 0] + 0.05)
                    else:
                        self.assertAlmostEqual(knee, peak[13, 0], delta=0.05)
                # The far toe and both hands (or elbows) bound the support triangle.
                force, torque = ground_load(poses, step)
                self.assertGreater(force[:, 1].min(), 0)
                pressure = torque[:, [2, 0]] * [1, -1] / force[:, 1, None]
                for side, hand in [(-1, 8 if low else 9), (1, 18 if low else 19)]:
                    edge = support_edge(pressure, poses[1:-1, 6], poses[1:-1, hand])
                    self.assertGreater((side * (edge - pressure[:, 0])).min(), 0)

    def test_rounding_distinguishes_tucks_from_a_straight_knee_drive(self):
        data = PACK.read_bytes()
        for key, drop in [("plank-knee-drive", 0.04), ("plank-knee-tuck", 0.10), ("plank-to-knee-tuck", 0.16)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertAlmostEqual(np.ptp(poses[:, 2, 1]), drop, delta=0.025)


class PikeTests(unittest.TestCase):
    def test_fixed_contacts_and_order_of_the_fold_and_press(self):
        data = PACK.read_bytes()
        for key, fold, press in [
            ("pike-to-push-up", 0, 0.5),
            ("downward-dog-to-push-up", 0, 0.5),
            ("pike-thrust-push-up", 0.75, 0.25),
            ("pike-back-push-up", 0.75, 0.25),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [6, 9, 16, 19]], axis=0).max(), 0.001)
                self.assertGreater(poses[round(fold * (len(poses) - 1)), 0, 1], 0.74)
                self.assertLess(poses[round(press * (len(poses) - 1)), 1, 1], 0.18)
                self.assertLess(ankle_angles(poses)[1].max(), 34)

    def test_grounded_fold_pedal_and_jack_have_different_footwork(self):
        data = PACK.read_bytes()
        fold, _ = track(data, "plank-to-pike")
        self.assertLess(np.ptp(fold[:, [6, 16]], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(fold[:, 0, 1]), 0.27)
        self.assertLess(np.ptp(fold[:, 1, 1]), 0.23)
        pedal, _ = track(data, "downward-dog-pedal")
        self.assertLess(np.ptp(pedal[:, [6, 16, 0, 5]], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(pedal[:, 15, 1]), 0.07)
        jack, _ = track(data, "plank-pike-jack")
        wide = jack[:, 16, 0].argmax()
        self.assertGreater(jack[wide, 16, 0] - jack[wide, 6, 0], 0.60)
        self.assertGreater(jack[wide:, 0, 1].max(), 0.75)

    def test_tuck_approach_knee_path_and_pulse(self):
        data = PACK.read_bytes()
        for key, lifted, crossed, count in [
            ("dog-to-climber", False, False, 1),
            ("pike-to-knee-tuck", False, False, 1),
            ("plank-twist-knee-pike", False, True, 1),
            ("down-dog-knee-tuck", True, False, 1),
            ("downdog-to-tuck-with-pulse", True, False, 2),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertLess(np.ptp(poses[:, [6, 9, 19]], axis=0).max(), 0.001)
                self.assertGreater(poses[:, 0, 1].max(), 0.74)
                self.assertEqual(poses[:, 16, 1].max() > 1.30, lifted)
                self.assertEqual(poses[:, 14, 0].min() < -0.10, crossed)
                forward = poses[:, 14, 2] > 0.30
                self.assertEqual(np.count_nonzero(forward[1:] & ~forward[:-1]), count)
                force, moment = ground_load(poses, step)
                self.assertGreater(force[:, 1].min(), 0)
                pressure = moment[:, [2, 0]] * [1, -1] / force[:, 1, None]
                edge = support_edge(pressure, poses[1:-1, 6], poses[1:-1, 19])
                # Allow 3 cm from the centreline into the actual palm and shoe pads.
                self.assertLess((pressure[:, 0] - edge).max(), 0.03)

    def test_taps_cross_to_the_opposite_contact_with_one_hand_free(self):
        data = PACK.read_bytes()
        for key in [
            "plank-toe-tap", "plank-toe-touch", "plank-toe-taps", "high-plank-toe-tap",
            "plank-to-toe-tap", "plank-to-toe-touch", "pike-shoulder-tap",
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertTrue(index(data)[key][0]["alternating"])
                self.assertLess(np.ptp(poses[:, [6, 9, 16]], axis=0).max(), 0.001)
                self.assertGreater(poses[:, 19, 1].max(), 0.2)
                self.assertEqual(poses[0, 0, 1] > 0.75, key == "pike-shoulder-tap")
                tap = poses[len(poses) // 2]
                self.assertGreater(tap[0, 1], 0.78)
                target = tap[7] if key == "pike-shoulder-tap" else tap[6]
                self.assertLess(np.linalg.norm(tap[20] - target), 0.18)


class PlatformTests(unittest.TestCase):
    def test_step_order_and_single_support(self):
        data = PACK.read_bytes()
        for key in ["step-up", "box-step-up", "step-up-with-knee-drive", "step-up-to-balance",
                    "lateral-step-up", "lateral-box-step-up", "crossover-step-up", "crossover-box-step-up"]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                deck = 0.30 if "box" in key else 0.18
                crossing = key.startswith("crossover")
                lateral = key.startswith("lateral")
                lead, trail = (15, 5) if crossing else (5, 15)
                self.assertTrue(np.allclose(poses[0, [5, 15], 1], 0.08))
                plant = poses[len(poses) // 4]
                self.assertAlmostEqual(plant[lead, 1], deck + 0.08, places=3)
                self.assertAlmostEqual(plant[trail + 1, 1], 0.036, places=3)
                self.assertEqual(plant[15, 0] < plant[5, 0], crossing)
                if crossing:
                    for hip in (3, 13):
                        joints = poses[:, hip:hip + 4].transpose(1, 0, 2)
                        self.assertLess(knee_deviation(*joints).max(), 0.03)
                        shin = poses[:, hip + 1] - poses[:, hip + 2]
                        roll = np.sum(shin * poses[:, hip + 8], axis=1) / 0.43
                        self.assertLess(np.abs(roll).max(), np.sin(np.deg2rad(20)))
                self.assertEqual(abs(plant[5, 2] - plant[15, 2]) < 0.10, lateral)
                peak = poses[len(poses) // 2]
                clearance = peak[trail, 1] - deck - 0.08
                target = {"step-up-to-balance": 0.24, "step-up-with-knee-drive": 0.42}.get(key, 0)
                self.assertAlmostEqual(clearance, target, delta=0.01)
                # Translate the net moment to the deck while the trailing foot is in the air.
                force, torque = ground_load(poses, step)
                phase = np.linspace(0, 1, len(poses))[1:-1]
                support = (phase >= 0.34) & (phase <= 0.40)
                pressure = (torque[:, [2, 0]] * [1, -1] + deck * force[:, [0, 2]]) / force[:, 1, None]
                delta = pressure[support] - plant[lead, [0, 2]]
                self.assertTrue((force[:, 1] > 0).all())
                self.assertLess(np.abs(delta[:, 0]).max(), 0.035)
                self.assertTrue(((-0.045 < delta[:, 1]) & (delta[:, 1] < 0.18)).all())

    def test_step_down_keeps_one_foot_on_top_and_taps_with_the_other(self):
        data = PACK.read_bytes()
        for key, height in [("step-down", 0.18), ("box-step-down", 0.30)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [5, 6]], axis=0).max(), 0.001)
                self.assertAlmostEqual(poses[0, 5, 1], height + 0.08, places=3)
                tap = poses[poses[:, 15, 1].argmin()]
                self.assertLess(tap[15, 1], 0.095)
                self.assertGreater(tap[16, 1], 0.05)
                self.assertEqual(tap[15, 2] > 0.216, key == "step-down")
                self.assertEqual(tap[15, 0] > 0.305, key == "box-step-down")


class BoxJumpTests(unittest.TestCase):
    def test_jump_onto_tread_then_step_down(self):
        data = PACK.read_bytes()
        for key, height in [("box-jump", 0.30), ("low-box-jump", 0.18)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                toes = poses[:, [6, 16], 1] - 0.036
                start = np.flatnonzero(toes.min(axis=1) > 0.0001)[0] - 1
                deck = (np.abs(toes - height) < 0.0001) & (poses[:, [6, 16], 2] > 0)
                self.assertTrue(deck.all(axis=1).any())
                end = np.flatnonzero(deck.all(axis=1))[0]
                self.assertTrue(0.34 < (end - start) * step < 0.44)
                self.assertLess(np.abs(toes[:end, 0] - toes[:end, 1]).max(), 0.001)
                self.assertGreater(np.linalg.norm(poses[start, 5] - poses[start, 3]), 0.84)
                self.assertGreater(toes.max(), height + 0.1)
                self.assertTrue(np.any((toes[:, 1] < 0.001) & deck[:, 0]))
                self.assertLess(np.abs(toes[-1]).max(), 0.001)

                force, torque = ground_load(poses, step)
                self.assertTrue(20 < force[:start, 1].max() < 28)
                self.assertLess(np.abs(force[start:end-1]).max(), 0.01)
                self.assertLess(np.abs(torque[start:end-1]).max(), 0.005)
                self.assertGreater(force[end:, 1].min(), 0)

    def test_alternating_taps_leave_the_weight_on_the_floor(self):
        data = PACK.read_bytes()
        poses, step = track(data, "box-toe-tap")
        self.assertTrue(index(data)["box-toe-tap"][0]["alternating"])
        for pose, floor, raised in [(poses[0], 6, 16), (poses[-1], 16, 6)]:
            self.assertAlmostEqual(pose[floor, 1], 0.036, places=3)
            self.assertAlmostEqual(pose[raised, 1], 0.336, places=3)
            self.assertGreater(pose[raised, 2], -0.25)
            self.assertLess(pose[raised - 1, 2], -0.25)
        [(launch, landing)] = flights(poses)
        self.assertTrue(0.07 < (landing - launch) * step < 0.13)
        force, torque = ground_load(poses, step)
        loaded = force[:, 1] > 1
        pressure = -torque[loaded, 0] / force[loaded, 1]
        self.assertLess(np.abs(pressure - poses[0, 6, 2]).max(), 0.02)


class ChairLegTests(unittest.TestCase):
    def test_extension_unfolds_the_shin_and_pulls_the_toes_up(self):
        poses, _ = track(PACK.read_bytes(), "leg-extension")
        top = poses[:, 15, 2].argmax()
        self.assertLess(np.ptp(poses[:, [5, 6]], axis=0).max(), 0.001)
        self.assertLess(np.ptp(poses[:, 14, 1]), 0.025)
        self.assertGreater(poses[top, 15, 2] - poses[top, 14, 2], 0.40)
        self.assertGreater(ankle_angles(poses)[1][top, 1], 1.5)

    def test_march_switches_feet_with_the_shin_vertical(self):
        data = PACK.read_bytes()
        self.assertTrue(index(data)["seated-march"][0]["alternating"])
        poses, _ = track(data, "seated-march")
        self.assertLess(np.ptp(poses[:, [5, 6]], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(poses[:, 14, 1]), 0.12)
        self.assertLess(np.abs(poses[:, 15, 2] - poses[:, 14, 2]).max(), 0.01)
        self.assertLess(np.ptp(poses[:, 1, 1]), 0.01)


class SeatedTests(unittest.TestCase):
    def test_lean_then_stand_from_chair(self):
        poses, step = track(PACK.read_bytes(), "sit-to-stand")
        self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
        self.assertGreater(poses[:, 0, 1].max() - poses[0, 0, 1], 0.35)
        trunk = poses[:, 1] - poses[:, 0]
        self.assertLess(trunk[0, 2], 0.07)
        self.assertTrue(0.66 < np.arctan2(trunk[:, 2], trunk[:, 1]).max() < 0.88)
        self.assertGreater((poses[:, 10, 2] - poses[:, 1, 2]).max(), 0.6)

        force, moment = ground_load(poses, step)
        # Once the pelvis rises the feet must carry the full reaction.
        away = poses[1:-1, 0, 1] > 0.58
        z = -moment[away, 0] / force[away, 1]
        self.assertTrue(0.29 < z.min() < z.max() < 0.52)
        self.assertTrue(1.1 < force[away, 1].max() / 9.80665 < 1.27)

    def test_box_squat_has_two_planted_feet_and_stops_at_depth(self):
        poses, _ = track(PACK.read_bytes(), "box-squat")
        self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
        self.assertGreater(poses[0, 0, 1], 0.92)
        self.assertGreater(np.mean(poses[:, 0, 1] < 0.575), 0.12)
        self.assertLess(np.max(poses[:, 10, 2] - poses[:, 1, 2]), 0.35)

    def test_single_leg_squat_keeps_the_free_leg_clear(self):
        poses, step = track(PACK.read_bytes(), "single-leg-box-squat")
        self.assertLess(np.ptp(poses[:, [5, 6]], axis=0).max(), 0.001)
        self.assertGreater(poses[:, 15, 1].min(), 0.14)
        depth = poses[:, 0, 1].argmin()
        self.assertGreater(poses[depth, 15, 2] - poses[depth, 13, 2], 0.83)
        force, moment = ground_load(poses, step)
        self.assertLess(abs(moment[:, 2] / force[:, 1] - poses[0, 5, 0]).max(), 0.04)


class RearFootTests(unittest.TestCase):
    def test_split_squats_load_front_leg_and_leave_both_weights_low(self):
        data = PACK.read_bytes()
        for key in ("bulgarian-split-squat", "dumbbell-bulgarian-split-squat"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertEqual(index(data)[key][0]["prop"], "pair")
                self.assertGreater(poses[:, 16, 1].min(), 0.44)
                self.assertLess(np.ptp(poses[:, [5, 6]], axis=0).max(), 0.001)
                self.assertLess(poses[:, 14, 1].min(), 0.18)
                self.assertGreater((poses[:, [7, 17], 1] - poses[:, [10, 20], 1]).min(), 0.62)
                pressure = loaded_pressure(poses, step, grips=(10, 20))[:, 1]
                # Approximate the two contacts by the midfoot and toe cap.
                lead = poses[0, 5, 2] + 0.045
                rear = poses[0, 16, 2] - 0.03
                share = (pressure - rear) / (lead - rear)
                self.assertTrue(0.74 < share.min() < share.max() < 0.92)

    def test_combined_rep_stands_before_folding_at_the_hip(self):
        poses, _ = track(PACK.read_bytes(), "bulgarian-split-squat-to-romanian-deadlift")
        low = poses[:, 0, 1].argmin()
        fold = (poses[:, 1, 2] - poses[:, 0, 2]).argmax()
        self.assertTrue(low < len(poses) / 2 < fold)
        self.assertLess(poses[low, 0, 1], 0.54)
        self.assertGreater(poses[len(poses) // 2, 0, 1], 0.90)
        self.assertGreater(poses[fold, 0, 1], 0.80)
        self.assertLess(poses[fold, 1, 1] - poses[fold, 0, 1], 0.18)
        self.assertGreater(poses[:, 16, 1].min(), 0.44)


class RaisedPressTests(unittest.TestCase):
    def test_raised_plank_holds_while_the_press_loads_the_hands(self):
        data = PACK.read_bytes()
        plank, _ = track(data, "elevated-plank")
        self.assertLess(np.ptp(plank[:, 1, 1]), 0.005)
        np.testing.assert_allclose(plank[:, [9, 19], 1], 0.227, atol=1e-4)
        for key, height, low, high in [
            ("bench-push-up", 0.4405, 0.43, 0.55),
            ("incline-push-up", 0.18, 0.55, 0.63),
            ("decline-push-up", -0.18, 0.63, 0.78),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                np.testing.assert_allclose(poses[:, [9, 19], 1], 0.047 + max(height, 0), atol=1e-4)
                np.testing.assert_allclose(poses[:, [6, 16], 1], 0.0366 - min(height, 0), atol=1e-4)
                self.assertGreater(np.ptp(poses[:, 1, 1]), 0.33)
                self.assertLess(ankle_angles(poses)[1].max(), 28)
                # Intersect the total reaction with the toe-to-palm line.
                # Equal friction ratios approximate how the load shifts at setup.
                force, moment = ground_load(poses, step)
                toe = poses[0, 6, 2] + 0.033
                hand = poses[0, 19, 2] + 0.075
                slope = force[0, 2] / force[0, 1]
                intercept = -moment[0, 0] / force[0, 1] - toe - min(height, 0) * slope
                self.assertTrue(low < intercept / (hand - toe - height * slope) < high)

    def test_unilateral_bench_reps_keep_the_other_arm_behind_the_back(self):
        data = PACK.read_bytes()
        for key, height in [("incline-bench-push-up", 0.4405), ("single-arm-decline-bench-push-up", 0)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertGreater(np.min(poses[:, 16, 0] - poses[:, 6, 0]), 0.60)
                np.testing.assert_allclose(poses[:, 19, 1], height + 0.047, atol=1e-4)
                self.assertGreater((poses[:, 10, 1] - poses[:, 0, 1]).min(), 0.07)
                self.assertGreater(np.ptp(poses[:, 1, 1]), 0.30)

    def test_decline_hand_switch_stays_over_the_planted_palm_and_toes(self):
        poses, step = track(PACK.read_bytes(), "decline-bench-push-up")
        np.testing.assert_allclose(poses[:, [6, 16], 1], 0.4771, atol=1e-4)
        offset = poses[:, 19, 2] - poses[:, 9, 2]
        self.assertGreater(offset[0], 0.08)
        self.assertLess(offset[-1], -0.08)
        force, moment = ground_load(poses, step)
        pressure = moment[:, [2, 0]] * [1, -1] / force[:, 1, None]
        for wrist, opposite, palm, sign in [(9, 6, 20, -1), (19, 16, 10, 1)]:
            lift = poses[1:-1, wrist, 1] > 0.05
            self.assertGreater(lift.mean(), 0.06)
            self.assertGreater(poses[1:-1, 1, 1][lift].min(), 0.60)
            toe = poses[1:-1, opposite][lift]
            toe[:, [0, 2]] -= 0.4405 * force[lift][:, [0, 2]] / force[lift, 1, None]
            limit = support_edge(pressure[lift], toe, poses[1:-1, palm][lift])
            self.assertLess((sign * (pressure[lift, 0] - limit)).max(), 0)


class DipTests(unittest.TestCase):
    def test_dip_depth_matches_the_support_and_leg_position(self):
        data = PACK.read_bytes()
        for key, deck, low, high, toe_height in [
            ("triceps-dip", 0.4405, 0.20, 0.26, 0.19),
            ("dip", 0.30, 0.20, 0.26, 0.037),
            ("floor-dip", 0, 0.05, 0.09, 0.21),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                np.testing.assert_allclose(poses[:, [9, 19], 1], deck + 0.047, atol=1e-4)
                self.assertTrue(low < np.ptp(poses[:, 0, 1]) < high)
                self.assertLess(np.ptp(poses[:, [5, 9, 15, 19]], axis=0).max(), 1e-4)
                np.testing.assert_allclose(poses[:, [6, 16], 1], toe_height, atol=0.01)
                upper = poses[:, 8] - poses[:, 7]
                trunk = poses[:, 0] - poses[:, 1]
                extension = np.arccos((upper * trunk).sum(axis=1) / (0.30 * 0.52))
                self.assertLess(np.degrees(extension).max(), 78)

    def test_bent_knee_precedes_the_high_kick_only(self):
        data = PACK.read_bytes()
        for key, height, early_drop in [("triceps-dip-kick", 0.79, 0), ("triceps-dip-with-leg-kicks", 0.68, 0.06)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                lifted = poses[len(poses) // 4]
                self.assertGreater(lifted[15, 1], 0.35)
                self.assertAlmostEqual(poses[0, 0, 1] - lifted[0, 1], early_drop, delta=0.02)
                self.assertAlmostEqual(poses[:, 15, 1].max(), height, delta=0.03)
                # Unwrap the shin as it crosses horizontal on the way up.
                ankle = (ankle_angles(poses)[1] + 180) % 360 - 180
                self.assertGreater(ankle.min(), -40)
                self.assertLess(ankle.max(), 30)

    def test_walkout_moves_one_foot_at_a_time_after_the_dip(self):
        poses, _ = track(PACK.read_bytes(), "triceps-dip-and-walkout")
        ankles = poses[:, [5, 15]]
        travel = ankles[:, :, 2] - ankles[0, :, 2]
        self.assertGreater(travel.min(axis=1).max(), 0.27)
        self.assertLess(ankles[:, :, 1].min(axis=1).max(), 0.09)
        dip = poses[:, 0, 1].argmin()
        self.assertGreater(dip, 0)
        self.assertLess(travel[:dip].max(), 0.001)
        self.assertLess(travel[-1].max(), 0.001)


class CrabTests(unittest.TestCase):
    def test_cross_body_reaches_keep_the_other_diagonal_loaded(self):
        data = PACK.read_bytes()
        for key, low, high in [
            ("crab-toe-tap", 0.79, 0.89),
            ("crab-toe-touch", 0.95, 1),
            ("crab-dance", 0.40, 0.55),
            ("triceps-dip-to-toe-touch", 0.79, 0.89),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                top = poses[poses[:, 19, 1].argmax()]
                knee = (top[4] - top[3]) @ (top[5] - top[4]) / 0.43**2
                self.assertTrue(low < knee < high)
                shoe = top[5] if key == "crab-dance" else top[6]
                self.assertLess(np.linalg.norm(shoe - top[20]), 0.14)
                self.assertLess(np.ptp(poses[:, [9, 15]], axis=0).max(), 1e-5)
                force, moment = ground_load(poses, step)
                pressure = moment[:, [2, 0]] * [1, -1] / force[:, 1, None]
                free = (poses[1:-1, 19, 1] > 0.054) & (poses[1:-1, 5, 1] > 0.094)
                diagonal = support_edge(pressure, poses[1:-1, 15], poses[1:-1, 10])
                self.assertGreater(free.mean(), 0.4)
                self.assertLess(np.abs(pressure[free, 0] - diagonal[free]).max(), 0.060)

    def test_dip_finishes_before_the_cross_body_reach(self):
        poses, _ = track(PACK.read_bytes(), "triceps-dip-to-toe-touch")
        first = poses[:len(poses) // 3]
        self.assertGreater(np.ptp(first[:, 0, 1]), 0.14)
        self.assertLess(np.ptp(first[:, [9, 19, 5, 15]], axis=0).max(), 0.001)


class ReverseTableTests(unittest.TestCase):
    def test_leg_drills_leave_one_heel_and_both_palms_down(self):
        data = PACK.read_bytes()
        for key, min_height, max_height, min_reach, max_reach in [
            ("reverse-plank", 0.08, 0.09, 0.85, 0.86),
            ("reverse-plank-knee-drive", 0.4, 0.6, 0.48, 0.56),
            ("reverse-plank-knee-tuck", 0.4, 0.6, 0.34, 0.42),
            ("reverse-tabletop-to-leg-lift", 1.2, 1.36, 0.85, 0.86),
            ("tabletop-kick", 0.8, 0.98, 0.82, 0.85),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [5, 6, 9, 19]], axis=0).max(), 1e-5)
                high = poses[poses[:, 15, 1].argmax()]
                self.assertTrue(min_height < high[15, 1] < max_height)
                self.assertTrue(min_reach < np.linalg.norm(high[13] - high[15]) < max_reach)

    def test_hip_tap_keeps_flat_feet_while_pull_through_rolls_to_heels(self):
        data = PACK.read_bytes()
        tap, _ = track(data, "reverse-tabletop-floor-tap")
        self.assertLess(np.ptp(tap[:, [5, 6, 15, 16]], axis=0).max(), 1e-5)
        self.assertLess(tap[:, 0, 1].min(), 0.105)
        self.assertGreater(tap[:, 0, 1].max(), 0.49)
        pull, _ = track(data, "tabletop-pull-through")
        low = pull[pull[:, 0, 1].argmin()]
        self.assertGreater(pull[0, 0, 2] - low[0, 2], 0.4)
        self.assertGreater(low[[6, 16], 1].min(), 0.2)
        self.assertGreater(low[0, 1], 0.14)
        self.assertLess(pull[:, [5, 15], 1].max(), 0.098)

    def test_walkout_keeps_one_foot_down_and_returns_the_correct_foot_first(self):
        data = PACK.read_bytes()
        for key, first_in in [
            ("reverse-tabletop-to-reverse-plank-transition", 15),
            ("reverse-tabletop-walk-to-reverse-plank", 5),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [9, 19]], axis=0).max(), 1e-5)
                self.assertLess(poses[:, [5, 15], 1].min(axis=1).max(), 0.09)
                middle = poses[len(poses) // 2]
                self.assertGreater(middle[[5, 15], 2].min() - poses[0, 5, 2], 0.31)
                self.assertLess(poses[3 * len(poses) // 4, first_in, 2], middle[first_in, 2] - 0.3)


class HandBridgeTests(unittest.TestCase):
    def test_straight_leg_start_rolls_to_flat_feet_bent_start_stays_flat(self):
        data = PACK.read_bytes()
        for key, toe_height in [("reverse-bridge", 0.218), ("sit-to-bridge", 0.036)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [9, 19]], axis=0).max(), 1e-5)
                self.assertAlmostEqual(poses[0, 6, 1], toe_height, delta=0.003)
                high = poses[poses[:, 0, 1].argmax()]
                self.assertGreater(high[0, 1] - poses[0, 0, 1], 0.33)
                self.assertAlmostEqual(high[6, 1], 0.036, delta=0.001)

    def test_reach_is_either_held_or_swept_over_the_opposite_shoulder(self):
        data = PACK.read_bytes()
        for key, reach in [("bridge-arm-reach", 1.296), ("bridge-with-alternating-reach", 0.047)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertAlmostEqual(poses[:, 19, 1].min(), reach, delta=0.03)
                self.assertLess(np.ptp(poses[:, [5, 9, 15]], axis=0).max(), 1e-5)
                top = poses[poses[:, 0, 1].argmax()]
                self.assertGreater(top[17, 1] - top[7, 1], 0.21)
                self.assertGreater(top[19, 1], 1.2)
                force, moment = ground_load(poses, step)
                pressure = moment[:, [2, 0]] * [1, -1] / force[:, 1, None]
                edge = support_edge(pressure, poses[1:-1, 15], poses[1:-1, 10])
                raised = poses[1:-1, 19, 1] > 0.065
                self.assertLess((pressure[:, 0] - edge)[raised].max(), 0.03)


class WeightedBridgeTests(unittest.TestCase):
    def test_heels_reach_out_or_feet_spread_wide(self):
        data = PACK.read_bytes()
        wide, _ = track(data, "glute-bridge-wide-bridge")
        long, _ = track(data, "hamstring-bridge")
        for poses in (wide, long):
            self.assertGreater(np.ptp(poses[:, 0, 1]), 0.14)
            self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
        self.assertGreater((wide[:, 15, 0] - wide[:, 5, 0]).min(), 0.45)
        self.assertLess(wide[:, [6, 16], 1].max(), 0.05)
        self.assertGreater(long[:, [6, 16], 1].min(), 0.17)
        self.assertGreater((long[:, 15, 2] - long[:, 13, 2]).min(), 0.68)

    def test_open_and_close_both_knees_with_hips_lifted(self):
        data = PACK.read_bytes()
        for key, height in (("hip-abduction", 0.08), ("elevated-glute-bridge", 0.39)):
            poses, _ = track(data, key)
            self.assertLess(np.abs(poses[:, [5, 15], 1] - height).max(), 0.005)
            self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)
            high = poses[:, 0, 1]
            self.assertGreater(np.ptp(high), 0.21)
            before, middle, after = poses[np.rint(np.array([0.26, 0.50, 0.74]) * (len(poses) - 1)).astype(int)]
            for sign, knee in ((-1, 4), (1, 14)):
                apart = sign * middle[knee, 0]
                self.assertGreater(apart - sign * before[knee, 0], 0.035)
                self.assertGreater(apart - sign * after[knee, 0], 0.035)
            self.assertLess(high.max() - min(before[0, 1], after[0, 1]), 0.01)

    def test_dumbbell_follows_the_waistband_as_the_torso_rolls(self):
        data = PACK.read_bytes()
        for key in ("hip-abduction", "elevated-glute-bridge", "glute-bridge-wide-bridge", "hamstring-bridge"):
            poses, _ = track(data, key)
            normal = np.cross(poses[:, 0] - poses[:, 1], [1, 0, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            height = (normal * (poses[:, 23] - poses[:, 0])).sum(axis=1)
            self.assertLess(np.abs(height - 0.172).max(), 0.004)


class BenchBridgeTests(unittest.TestCase):
    def test_calf_raise_rolls_onto_both_forefeet_at_the_top(self):
        data = PACK.read_bytes()
        thrust, _ = track(data, "hip-thrust")
        calf, _ = track(data, "glute-bridge-with-calf-raise")
        for poses in (thrust, calf):
            top = poses[:, 0, 1].argmax()
            self.assertGreater(np.ptp(poses[:, 0, 1]), 0.28)
            self.assertLess(np.ptp(poses[top, [0, 7, 17, 4, 14], 1]), 0.06)
            self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
        self.assertLess(np.ptp(thrust[:, [5, 15]], axis=0).max(), 0.001)
        heels = calf[:, [5, 15], 1]
        self.assertGreater(np.ptp(heels, axis=0).min(), 0.06)
        self.assertGreater(calf[heels.max(axis=1) > 0.14, 0, 1].min(), 0.50)

    def test_switch_legs_at_the_top_only_for_the_held_bridge(self):
        data = PACK.read_bytes()
        for name, lift in (("bridge-with-quadriceps-extension", 0),
                           ("glute-bridge-to-alternating-leg-extension", 0.31)):
            for mirrored, foot, support in ((False, 15, 5), (True, 5, 15)):
                poses, _ = track(data, name, mirrored=mirrored)
                self.assertAlmostEqual(np.ptp(poses[:, 0, 1]), lift, delta=0.01)
                self.assertLess(np.ptp(poses[:, support], axis=0).max(), 0.001)
                ankle = poses[:, foot]
                self.assertGreater(ankle[:, 1].max(), 0.50)
                self.assertGreater(np.linalg.norm(ankle - poses[:, foot - 2], axis=1).max(), 0.85)
                self.assertGreater(poses[ankle[:, 1] > 0.12, 0, 1].min(), 0.50)


class ShoulderBridgeTests(unittest.TestCase):
    def test_crossed_ankle_stays_above_the_support_thigh(self):
        poses, _ = track(PACK.read_bytes(), "single-leg-glute-bridge")
        self.assertLess(poses[:, 15, 0].max(), -0.14)
        self.assertGreater(poses[:, 14, 0].min(), 0.22)
        self.assertLess(np.ptp(poses[:, 5], axis=0).max(), 1e-5)
        self.assertGreater(np.ptp(poses[:, 0, 1]), 0.21)

    def test_pulse_stays_high_and_heel_dig_keeps_the_toes_up(self):
        data = PACK.read_bytes()
        pulse, _ = track(data, "glute-bridge-pulse")
        self.assertGreater(pulse[:, 0, 1].min(), 0.25)
        self.assertAlmostEqual(np.ptp(pulse[:, 0, 1]), 0.055, delta=0.01)
        dig, _ = track(data, "hamstring-hip-lift")
        self.assertGreater(dig[:, [6, 16], 1].min(), 0.16)
        self.assertGreater(np.ptp(dig[:, 0, 1]), 0.17)

    def test_march_extends_one_leg_without_dropping_the_pelvis(self):
        poses, _ = track(PACK.read_bytes(), "marching-bridge")
        self.assertLess(np.ptp(poses[:, [0, 5]], axis=0).max(), 1e-5)
        self.assertGreater(poses[:, 0, 1].min(), 0.30)
        self.assertGreater(poses[:, 15, 1].max(), 1.1)
        self.assertLess(poses[-1, 15, 1], 0.09)

    def test_heel_walk_lifts_before_moving_and_keeps_one_heel_down(self):
        poses, step = track(PACK.read_bytes(), "hip-thrust-walk-out")
        heels = poses[:, [5, 15]]
        self.assertGreater(np.ptp(heels[:, :, 2], axis=0).min(), 0.33)
        self.assertLess(heels[:, :, 1].min(axis=1).max(), 0.10)
        # Ankle travel while the toes roll up is rotation about the planted heel.
        pitch, _ = ankle_angles(poses)
        height = heels[:, :, 1]
        slip = np.gradient(heels[:, :, 2], step, axis=0) - height * np.gradient(pitch, step, axis=0)
        self.assertLess(abs(slip[height < 0.10]).max(), 0.15)
        self.assertGreater(poses[:, 0, 1][heels[:, :, 2].max(axis=1) > 0.49].min(), 0.22)


class MatPressTests(unittest.TestCase):
    def test_paused_bench_press_keeps_elbows_tucked_while_fly_opens_to_chest_height(self):
        data = PACK.read_bytes()
        paused, step = track(data, "dumbbell-press")
        press, _ = track(data, "flat-bench-dumbbell-press")
        fly, _ = track(data, "flat-bench-dumbbell-fly")
        for poses in (paused, press, fly):
            self.assertGreater(poses[:, 0, 1].min(), 0.5)
            self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 1e-5)
        low = paused[:, 20, 1].argmin()
        self.assertGreater(np.ptp(paused[:, 20, 1]), 0.35)
        self.assertLess(np.ptp(paused[low:low + round(0.42 / step), [10, 20]], axis=0).max(), 0.001)
        self.assertLess(paused[:, 18, 0].max(), 0.31)
        self.assertTrue(0.36 < press[:, 18, 0].max() < 0.46)
        self.assertGreater((fly[:, 20, 0] - fly[:, 10, 0]).max(), 1.48)
        self.assertLess(abs((fly[:, 18, 1] - fly[:, 17, 1]).min()), 0.01)

    def test_diamond_press_shares_one_weight_while_floor_pair_opens_then_stays_together(self):
        data = PACK.read_bytes()
        joined, _ = track(data, "diamond-press")
        self.assertEqual(index(data)["diamond-press"][0]["prop"], "shortBar")
        self.assertLess(abs(joined[:, 20, 0] - joined[:, 10, 0] - 0.122).max(), 0.001)
        self.assertGreater(np.ptp(joined[:, 23, 1]), 0.32)
        self.assertGreater(joined[:, 23, 2].min(), -0.6)
        pair, _ = track(data, "floor-fly-to-close-press")
        fly, press = np.array_split(pair, 2)
        self.assertGreater((fly[:, 20, 0] - fly[:, 10, 0]).max(), 1.5)
        self.assertLess(abs(press[:, 20, 0] - press[:, 10, 0] - 0.162).max(), 0.001)
        self.assertGreater(np.ptp(press[:, 20, 1]), 0.35)

    def test_bicycle_presses_pair_each_arm_with_opposite_leg_and_only_one_pauses_at_tabletop(self):
        data = PACK.read_bytes()
        cycle, _ = track(data, "bicycle-press")
        paused, _ = track(data, "alternating-press-and-bicycle")
        for poses in (cycle, paused):
            for hand, heel in ((10, 15), (20, 5)):
                high = poses[:, hand, 1].argmax()
                self.assertGreater(np.ptp(poses[:, hand, 1]), 0.32)
                self.assertLess(poses[high, heel, 1], 0.32)
                self.assertGreater(poses[high, heel, 2], 0.8)
                self.assertLess(np.ptp(poses[:, hand, 0]), 0.1)
        self.assertGreater(cycle[:, 2, 1].min(), 0.2)
        self.assertLess(paused[:, 2, 1].max(), 0.12)
        self.assertGreater(paused[0, [5, 15], 1].min(), 0.53)
        self.assertLess(paused[0, [10, 20], 1].max(), 0.46)

    def test_unloaded_bridge_rises_with_the_press_and_kettlebell_curl_follows_it(self):
        data = PACK.read_bytes()
        bridge, _ = track(data, "bridge-with-press")
        self.assertEqual(index(data)["bridge-with-press"][0]["prop"], "none")
        self.assertGreater(np.ptp(bridge[:, 0, 1]), 0.19)
        self.assertGreater(bridge[bridge[:, 0, 1].argmax(), [10, 20], 1].min(), 0.75)
        crunch, _ = track(data, "chest-press-crunch")
        self.assertEqual(index(data)["chest-press-crunch"][0]["prop"], "horns")
        self.assertGreater(crunch[:, [5, 15], 1].min(), 0.52)
        reach = crunch[:, 2, 1].argmax()
        self.assertGreater(crunch[reach, 2, 1], 0.29)
        self.assertGreater(crunch[reach, 23, 2] - crunch[0, 23, 2], 0.2)
        self.assertGreater(crunch[:reach, 23, 1].max() - crunch[0, 23, 1], 0.33)
        self.assertGreater(crunch[reach:, 23, 1].max() - crunch[-1, 23, 1], 0.33)

    def test_two_dumbbell_bridges_time_the_arms_differently(self):
        data = PACK.read_bytes()
        press, _ = track(data, "dumbbell-chest-press-with-glute-bridge")
        extension, _ = track(data, "dumbbell-triceps-extension-bridge")
        for poses in (press, extension):
            self.assertGreater(np.ptp(poses[:, 0, 1]), 0.19)
            self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 1e-5)
        self.assertGreater(press[press[:, 0, 1].argmax(), 20, 1], 0.7)
        self.assertLess(extension[extension[:, 0, 1].argmax(), 20, 2], -0.8)

    def test_one_arm_press_then_fly_has_a_wide_base_and_two_distinct_paths(self):
        poses, _ = track(PACK.read_bytes(), "chest-press-to-fly-with-bridge")
        press, fly = np.array_split(poses, 2)
        self.assertGreater((poses[:, 15, 0] - poses[:, 5, 0]).min(), 0.35)
        self.assertLess(np.ptp(poses[:, [0, 9]], axis=0).max(), 1e-5)
        self.assertLess(press[:, 20, 0].max(), 0.3)
        self.assertGreater(fly[:, 20, 0].max(), 0.7)
        self.assertGreater(poses[:, 0, 1].min(), 0.3)

    def test_wide_then_narrow_brings_the_bells_together(self):
        poses, _ = track(PACK.read_bytes(), "wide-to-narrow-chest-press")
        wide, narrow = np.array_split(poses, 2)
        self.assertGreater(np.ptp(wide[:, 20, 0]), 0.32)
        self.assertLess(abs(narrow[:, 20, 0] - narrow[:, 10, 0] - 0.162).max(), 0.001)
        self.assertGreater(np.ptp(narrow[:, 20, 1]), 0.32)

    def test_skull_crusher_bends_elbows_after_the_fly(self):
        poses, _ = track(PACK.read_bytes(), "chest-fly-triceps-skull-crusher")
        fly, extension = np.array_split(poses, 2)
        self.assertGreater(fly[:, 20, 0].max(), 0.7)
        self.assertLess(np.ptp(extension[:, 18], axis=0).max(), 0.001)
        self.assertLess(extension[:, 20, 2].min(), -0.8)

    def test_reverse_grip_turns_both_palms_toward_the_head(self):
        poses, _ = track(PACK.read_bytes(), "reverse-grip-chest-press")
        self.assertLess(poses[:, 12, 0].max(), -0.95)
        self.assertGreater(poses[:, 22, 0].min(), 0.95)
        self.assertGreater(np.ptp(poses[:, 20, 1]), 0.35)


class BridgeGripTests(unittest.TestCase):
    def test_reverse_press_then_wide_press_keep_the_bridge_level(self):
        poses, _ = track(PACK.read_bytes(), "bridge-chest-press")
        reverse, wide = np.array_split(poses, 2)
        self.assertGreater(poses[:, 0, 1].min(), 0.3)
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.001)
        for side, sign in [(0, -1), (10, 1)]:
            low = reverse[reverse[:, side + 10, 1].argmin()]
            far = wide[wide[:, side + 10, 1].argmin()]
            self.assertGreater(sign * low[side + 12, 0], 0.95)
            self.assertLess(sign * far[side + 12, 0], -0.95)
            self.assertGreater(sign * (far[side + 8, 0] - low[side + 8, 0]), 0.15)

    def test_wide_fly_then_joined_press_over_raised_hips(self):
        poses, _ = track(PACK.read_bytes(), "bridge-chest-fly")
        fly, close = np.array_split(poses, 2)
        self.assertGreater(poses[:, 0, 1].min(), 0.3)
        self.assertGreater((fly[:, 20, 0] - fly[:, 10, 0]).max(), 1.28)
        self.assertLess(abs(close[:, 20, 0] - close[:, 10, 0] - 0.162).max(), 0.001)
        self.assertGreater(np.ptp(close[:, 10, 1]), 0.22)

    def test_bench_presses_alternate_before_both_arms_open(self):
        poses, _ = track(PACK.read_bytes(), "chest-press-and-chest-fly")
        self.assertGreater(poses[:, 0, 1].min(), 0.5)
        right, left, fly = np.array_split(poses, 3)
        for press, moving, fixed in [(right, 20, 10), (left, 10, 20)]:
            low = press[press[:, moving, 1] < 1.1]
            self.assertGreater(len(low), 0)
            self.assertLess(np.ptp(low[:, fixed], axis=0).max(), 0.001)
            self.assertGreater(low[:, fixed, 1].min(), 1.2)
        self.assertGreater((fly[:, 20, 0] - fly[:, 10, 0]).max(), 1.55)
        self.assertLess(abs(fly[:, 20, 1] - fly[:, 10, 1]).max(), 0.001)

    def test_floor_fly_and_standing_press_use_different_supports(self):
        data = PACK.read_bytes()
        fly, _ = track(data, "dumbbell-fly")
        overhead, _ = track(data, "press")
        self.assertLess(fly[:, 0, 1].max(), 0.11)
        self.assertGreater((fly[:, 20, 0] - fly[:, 10, 0]).max(), 1.6)
        self.assertGreater(overhead[:, 0, 1].min(), 0.9)
        self.assertLess(np.ptp(overhead[:, [5, 15]], axis=0).max(), 0.001)
        self.assertGreater(overhead[:, [10, 20], 1].min(axis=1).max(), 2.1)


class BellPressTests(unittest.TestCase):
    def test_bridge_press_keeps_the_lifted_leg_on_the_working_side(self):
        poses, _ = track(PACK.read_bytes(), "single-arm-chest-press-to-hip-bridge")
        self.assertLess(poses[:, 5, 1].max(), 0.09)
        self.assertGreater(poses[:, 15, 1].min(), 0.6)
        self.assertGreater(np.ptp(poses[:, 20, 1]), 0.3)
        self.assertLess(np.ptp(poses[:, 10, 1]), 0.001)
        self.assertGreater(poses[:, 0, 1].min(), 0.3)

    def test_bridge_pullover_passes_the_head_with_the_hips_up(self):
        poses, _ = track(PACK.read_bytes(), "glute-bridge-pullover")
        self.assertLess(poses[:, 20, 2].min(), -1.05)
        self.assertGreater(poses[:, 0, 1].min(), 0.3)

    def test_chest_press_precedes_the_pullover_in_tabletop(self):
        poses, _ = track(PACK.read_bytes(), "chest-press-to-pullover")
        self.assertGreater(poses[:, [5, 15], 1].min(), 0.5)
        press, pull = np.array_split(poses, 2)
        self.assertGreater(press[:, 23, 2].min(), -0.6)
        self.assertGreater(np.ptp(press[:, 20, 1]), 0.3)
        self.assertLess(pull[:, 20, 2].min(), -1.08)

    def test_skullcrusher_tracks_the_bell_around_stationary_elbows(self):
        poses, _ = track(PACK.read_bytes(), "kettlebell-skullcrusher")
        self.assertLess(np.ptp(poses[:, [8, 18]], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(poses[:, 23, 2]), 0.4)


class HaloTests(unittest.TestCase):
    def test_circle_reverses_and_clears_the_head(self):
        for key in ("kettlebell-halo", "halo"):
            for mirror, sign in [(False, 1), (True, -1)]:
                poses, _ = track(PACK.read_bytes(), key, mirrored=mirror)
                bell = poses[:, 23] - poses[:, 2]
                turn = np.unwrap(np.arctan2(bell[:, 0], bell[:, 2]))
                self.assertAlmostEqual(turn[-1] - turn[0], sign * 2 * np.pi, places=3)
                self.assertGreater(np.linalg.norm(bell, axis=1).min(), 0.22)

    def test_loaded_single_leg_circle_stays_over_the_stance_foot(self):
        poses, dt = track(PACK.read_bytes(), "single-leg-halo")
        self.assertGreater(poses[:, 14, 1].min(), 0.9)
        self.assertLess(np.ptp(poses[:, 5], axis=0).max(), 0.001)
        for mass in (0, 0.1, 0.2):
            pressure = loaded_pressure(poses, dt, mass=mass) - poses[1:-1, 5, [0, 2]]
            self.assertLess(abs(pressure[:, 0]).max(), 0.045)
            self.assertGreater(pressure[:, 1].min(), -0.05)
            self.assertLess(pressure[:, 1].max(), 0.15)

    def test_halo_stays_low_after_the_lunge_curl(self):
        poses, _ = track(PACK.read_bytes(), "lunge-back-halo")
        self.assertLess(poses[0, 23, 1], 1)
        orbit = poses[len(poses) // 4:3 * len(poses) // 4]
        self.assertLess(orbit[:, 14, 1].max(), 0.12)
        self.assertLess(np.ptp(orbit[:, 0, 1]), 0.01)
        self.assertGreater(np.ptp(orbit[:, 23, 0]), 0.4)

    def test_seated_press_follows_the_halo(self):
        poses, _ = track(PACK.read_bytes(), "kettlebell-halo-press")
        circle, press = np.split(poses, [int(0.58 * len(poses))])
        self.assertLess(poses[:, 0, 1].max(), 0.11)
        self.assertLess(circle[:, 23, 2].min(), -0.3)
        self.assertGreater(press[:, 23, 1].max(), 1.24)

    def test_curl_precedes_the_squat(self):
        poses, _ = track(PACK.read_bytes(), "curl-to-squat")
        curl, lower, rise, _ = np.array_split(poses, 4)
        self.assertGreater(curl[:, 0, 1].min(), 0.9)
        self.assertGreater(curl[-1, 23, 1] - curl[0, 23, 1], 0.55)
        self.assertLess(lower[-1, 0, 1], 0.6)
        self.assertGreater(rise[-1, 0, 1], 0.9)

    def test_extension_happens_behind_the_head_after_pressing(self):
        poses, _ = track(PACK.read_bytes(), "curl-press-and-extend")
        press, extend = np.array_split(poses[:len(poses) // 2], 2)
        self.assertLess(press[0, 23, 1], 1)
        self.assertGreater(extend[:, 23, 1].max(), 2.05)
        self.assertLess(extend[-1, 23, 2], extend[-1, 2, 2] - 0.15)


class DiagonalLiftTests(unittest.TestCase):
    def test_ribbon_circles_the_head_between_opposite_hips(self):
        for mirror, sign in [(False, 1), (True, -1)]:
            poses, _ = track(PACK.read_bytes(), "kettlebell-ribbon", mirrored=mirror)
            bell = poses[:, 23]
            self.assertLess(sign * bell[0, 0], -0.17)
            self.assertGreater(sign * bell[-1, 0], 0.17)
            self.assertLess(bell[[0, -1], 1].max(), 1)
            offset = bell - poses[:, 2]
            self.assertLess(offset[:, 2].min(), -0.22)
            self.assertGreater(np.linalg.norm(offset, axis=1).min(), 0.22)

    def test_slasher_drives_up_and_woodchopper_squats_down(self):
        data = PACK.read_bytes()
        slasher, _ = track(data, "kettlebell-slasher")
        chop, _ = track(data, "kettlebell-woodchopper")
        self.assertGreater(slasher[:, 0, 1].min(), 0.84)
        self.assertLess(chop[:, 0, 1].min(), 0.75)
        for poses, direction in [(slasher, 1), (chop, -1)]:
            bell = poses[:, 23]
            low, high = bell[:, 1].argmin(), bell[:, 1].argmax()
            self.assertGreater(direction * (high - low), len(poses) * 0.3)
            self.assertGreater(bell[high, 0] - bell[low, 0], 0.35)
            self.assertGreater(bell[high, 1] - bell[low, 1], 0.65)

    def test_reverse_chop_keeps_the_hands_together_from_hip_to_overhead(self):
        poses, _ = track(PACK.read_bytes(), "reverse-chop")
        self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.08)
        hands = poses[:, [10, 20]].mean(axis=1)
        self.assertLess(hands[0, 1], poses[0, 0, 1])
        self.assertLess(hands[0, 0], -0.18)
        top = hands[:, 1].argmax()
        self.assertGreater(hands[top, 0], 0.22)
        self.assertGreater(hands[top, 1], poses[top, 2, 1] + 0.1)

    def test_pendulum_sweeps_past_the_opposite_ankle_without_a_snap(self):
        data = PACK.read_bytes()
        for key in ("pendulum-ab-twist", "pendulum-abdominal-twist", "pendulum-ab-swing"):
            poses, step = track(data, key)
            hand = poses[:, 20]
            self.assertGreater(hand[0, 0], 0.6)
            self.assertGreater(hand[0, 1], poses[0, 1, 1])
            bottom = hand[:, 1].argmin()
            self.assertLess(hand[bottom, 0], poses[bottom, 5, 0])
            self.assertLess(hand[bottom, 1], 0.26)
            acceleration = np.diff(hand, n=2, axis=0) / step**2
            self.assertLess(np.linalg.norm(acceleration, axis=1).max(), 8)


class ChopTests(unittest.TestCase):
    def test_diagonal_lift_turns_the_back_foot_but_the_narrow_chop_stays_planted(self):
        data = PACK.read_bytes()
        for key in ("diagonal-chop", "narrow-woodchop"):
            poses, _ = track(data, key)
            top = poses[:, 23, 1].argmax()
            self.assertLess(poses[0, 23, 0], -0.15, key)
            self.assertGreater(poses[top, 23, 0], 0.04, key)
            self.assertGreater(poses[top, 23, 1], 1.9, key)
            self.assertEqual(poses[top, 5, 1] > 0.15, key == "diagonal-chop", key)
            self.assertEqual(poses[0, 15, 0] - poses[0, 5, 0] < 0.4, key == "narrow-woodchop", key)

    def test_rainbow_reverses_at_the_other_hip_with_a_pivot_at_each_end(self):
        data = PACK.read_bytes()
        for key in ("rainbow-chop", "rainbow-ab-chop", "rainbow-wood-chop"):
            poses, _ = track(data, key)
            weight = poses[:, 23]
            self.assertLess(weight[0, 0], -0.4, key)
            self.assertGreater(weight[-1, 0], 0.4, key)
            self.assertLess(weight[[0, -1], 1].max(), 1.05, key)
            self.assertGreater(weight[len(poses) // 2, 1], 1.95, key)
            self.assertGreater(poses[0, 15, 1] - poses[0, 5, 1], 0.07, key)
            self.assertGreater(poses[-1, 5, 1] - poses[-1, 15, 1], 0.07, key)
            other, _ = track(data, key, mirrored=True)
            np.testing.assert_allclose(other[0, 23], weight[-1], atol=0.001)

    def test_squat_chops_come_down_from_overhead_with_joined_hands_or_two_weights(self):
        data = PACK.read_bytes()
        for key, prop in [("squat-woodchopper", "none"), ("woodchopper-squat", "pair")]:
            self.assertEqual(index(data)[key][0]["prop"], prop)
            poses, _ = track(data, key)
            hands = poses[:, [10, 20]]
            self.assertGreater(hands[0, :, 1].min(), 1.95, key)
            bottom = poses[:, 0, 1].argmin()
            self.assertLess(poses[bottom, 0, 1], 0.66, key)
            self.assertLess(hands[bottom, :, 0].max(), -0.14, key)
            self.assertLess(hands[bottom, :, 1].max(), 0.8, key)
            self.assertEqual(np.linalg.norm(hands[0, 0] - hands[0, 1]) < 0.09, prop == "none", key)

    def test_skier_sweeps_both_weights_forward_and_finishes_over_the_toes(self):
        poses, step = track(PACK.read_bytes(), "standing-skier-lift")
        hands = poses[:, [10, 20]]
        self.assertLess(hands[0, :, 2].max(), -0.1)
        top = poses[:, 0, 1].argmax()
        self.assertGreater(hands[top, :, 1].min(), 2)
        self.assertGreater(poses[top, [5, 15], 1].min(), 0.135)
        self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
        raised = poses[1:-1, 5, 1] > 0.095
        for mass in (0, 0.1, 0.2):
            pressure = loaded_pressure(poses, step, mass=mass, grips=(10, 20))[raised, 1]
            self.assertGreater(pressure.min(), 0.13)
            self.assertLess(pressure.max(), 0.21)


class BellHingeTests(unittest.TestCase):
    def test_arabesque_reaches_back_then_drives_the_knee(self):
        poses, dt = track(PACK.read_bytes(), "arabesque-deadlift-with-knee-drive")
        self.assertGreater(poses[0, 4, 1], 0.9)
        self.assertLess(poses[:, 5, 2].min(), -0.95)
        self.assertGreater(poses[:, 6, 1].min() - 0.036, 0.02)
        self.assertLess(np.ptp(poses[:, 15], axis=0).max(), 0.001)
        poses[:, 23] = poses[:, 20] - [0, 0.158, 0]
        pressure = loaded_pressure(poses, dt)
        self.assertLess(abs(pressure[:, 0]).max(), 0.043)
        self.assertGreater(pressure[:, 1].min(), -0.045)
        self.assertLess(pressure[:, 1].max(), 0.15)

    def test_kickstand_lifts_from_the_floor_with_rear_heel_raised(self):
        poses, _ = track(PACK.read_bytes(), "kickstand-deadlift")
        self.assertAlmostEqual(poses[0, 20, 1], 0.239, delta=0.001)
        self.assertLess(abs(poses[:, 5, 1] - 0.08).max(), 0.001)
        self.assertGreater(poses[:, 15, 1].min(), 0.13)
        self.assertLess(abs(poses[:, 16, 1] - 0.036).max(), 0.001)

    def test_sumo_tracks_toes_with_a_wide_stance(self):
        poses, _ = track(PACK.read_bytes(), "sumo-deadlift")
        self.assertGreater((poses[:, 15, 0] - poses[:, 5, 0]).min(), 0.65)
        for hip in (3, 13):
            deviation = knee_deviation(*(poses[:, hip + i] for i in range(4)))
            self.assertLess(deviation.max(), 0.02)
        self.assertAlmostEqual(poses[:, 23, 1].min(), 0.267, delta=0.001)

    def test_conventional_touches_down_then_romanian_keeps_soft_knees(self):
        poses, _ = track(PACK.read_bytes(), "deadlift-to-romanian-deadlift")
        first, second = np.array_split(poses, 2)
        self.assertAlmostEqual(first[:, 23, 1].min(), 0.267, delta=0.001)
        self.assertGreater(second[:, 23, 1].min(), 0.34)
        self.assertGreater(np.ptp(second[:, 23, 1]), 0.4)
        self.assertGreater(np.linalg.norm(second[:, 3] - second[:, 5], axis=1).min(), 0.84)

class SplitJumpTests(unittest.TestCase):
    def test_lead_foot_changes_only_while_both_feet_are_off_the_floor(self):
        data = PACK.read_bytes()
        for key in ("lunge-jump", "scissor-jump", "split-jump", "jumping-lunge",
                    "switch-lunge", "alternating-lunge-jump"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                (leave, touch), = flights(poses)
                lead = poses[:, 6, 2] - poses[:, 16, 2]
                self.assertGreater(lead[0], 0.55)
                self.assertLess(np.ptp(lead[:leave + 1]), 0.001)
                self.assertLess(np.ptp(lead[touch:]), 0.001)
                expected = lead[0] if key == "lunge-jump" else -lead[0]
                self.assertAlmostEqual(lead[-1], expected, places=3)
                for side in (3, 13):
                    joints = poses[:, side:side + 4].transpose(1, 0, 2)
                    self.assertLess(knee_deviation(*joints).max(), 0.03)
                    self.assertGreater(joints[1][:, 1].min(), 0.095)

    def test_guard_arm_drive_and_reach_are_distinct(self):
        data = PACK.read_bytes()
        for key, low, high in [("switch-lunge", 0.0, 0.15), ("jumping-lunge", 0.4, 0.6),
                               ("alternating-lunge-jump", 0.7, 0.95)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                for side in (7, 17):
                    swing = poses[:, side + 2, 2] - poses[:, side, 2]
                    self.assertTrue(low < np.ptp(swing) < high)

class KneeDriveTests(unittest.TestCase):
    def test_rear_knee_comes_through_without_resetting_the_front_foot(self):
        data = PACK.read_bytes()
        for key in ("step-back-knee-drive", "lunge-to-knee-drive", "lunge-to-knee-lift", "lunge-to-high-knee",
                    "rear-lunge-to-knee-drive", "rear-lunge-knee-drive", "lunge-with-knee-drive",
                    "lunge-reach-overhead-and-knee-drive-pulldown", "reverse-lunge-to-runner-s-hold",
                    "reverse-lunge-to-front-kick", "reverse-lunge-to-knee-kick", "lunge-drive", "lunge-kick"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, 5:7], axis=0).max(), 0.001)
                planted = poses[:, 16, 1] < 0.038
                self.assertLess(np.ptp(poses[planted, 16, 2]), 0.002)
                self.assertLess(poses[0, 16, 2], -0.65)
                self.assertGreater(poses[:, 14, 1].min(), 0.095)
                self.assertGreater((poses[:, 14, 1] - poses[:, 13, 1]).max(), -0.05)
                for side in (3, 13):
                    self.assertLess(knee_deviation(*poses[:, side:side + 4].transpose(1, 0, 2)).max(), 0.03)

    def test_front_kick_unfolds_after_lift_and_knee_kick_stays_bent(self):
        data = PACK.read_bytes()
        full, _ = track(data, "reverse-lunge-to-front-kick")
        short, _ = track(data, "reverse-lunge-to-knee-kick")
        kick = full[len(full) // 2]
        knee = short[len(short) // 2]
        self.assertGreater(kick[15, 2] - kick[14, 2], 0.32)
        self.assertLess(knee[15, 2], knee[14, 2])
        self.assertGreater(knee[14, 1] - knee[15, 1], 0.37)
        chamber = full[round(0.37 * len(full))]
        self.assertGreater(chamber[14, 1] - chamber[15, 1], 0.39)
        self.assertGreater(chamber[14, 1], 0.89)

    def test_overhead_pull_and_runner_hold(self):
        data = PACK.read_bytes()
        pull, _ = track(data, "lunge-reach-overhead-and-knee-drive-pulldown")
        self.assertGreater(pull[0, [9, 19], 1].min(), pull[0, 2, 1])
        self.assertLess(pull[len(pull) // 2, [9, 19], 1].max(), 1.23)
        run, step = track(data, "reverse-lunge-to-runner-s-hold")
        mid = len(run) // 2
        radius = round(0.3 / step)
        self.assertLess(np.ptp(run[mid - radius:mid + radius, 16], axis=0).max(), 0.002)
        self.assertGreater(run[mid, 9, 2] - run[mid, 19, 2], 0.4)


class CurtsyTests(unittest.TestCase):
    def setUp(self):
        self.data = PACK.read_bytes()
        self.entries = index(self.data)

    def test_front_shoe_stays_planted_as_the_rear_toe_crosses(self):
        free = ("curtsy-squat", "curtsy-lunge-to-squat", "squat-to-curtsy-lunge",
                "curtsy-lunge-with-squat", "squat-and-curtsy-lunge")
        paired = ("curtsey-lunge", "squat-curtsy", "squat-to-curtsy", "curtsy-lunge-and-lateral-raise",
                  "curtsy-lunge-to-lateral-raise", "curtsy-and-curl", "biceps-curl-with-curtsy")
        for key in free + paired:
            with self.subTest(key=key):
                self.assertEqual(self.entries[key][0]["prop"], "pair" if key in paired else "none")
                p, dt = track(self.data, key)
                self.assertLess(np.ptp(p[:, 5:7], axis=0).max(), 0.001)
                self.assertGreater(p[0, 16, 0], 0.09)
                crossed = p[:, 16, 0] < p[0, 5, 0] - 0.14
                self.assertTrue(crossed.any())
                self.assertLess(p[crossed, 0, 1].min(), 0.58)
                self.assertLess(p[crossed, 16, 2].min(), -0.54)
                air = p[1:-1, 16, 1] > 0.042
                self.assertEqual(np.count_nonzero(np.diff(air)), 4)
                weight = 0.10 if key in paired else 0
                pressure = loaded_pressure(p, dt, mass=weight, grips=(10, 20))[air]
                self.assertLess(np.abs(pressure[:, 0] - p[0, 5, 0]).max(), 0.025)
                self.assertGreater(pressure[:, 1].min(), -0.04)
                self.assertLess(pressure[:, 1].max(), 0.16)

    def test_pulses_hold_the_cross_and_keep_the_weight_in_place(self):
        for key, low, high in (("curtsy-pulse", -0.08, 0.04), ("curtsy-pulse-with-bicep-hold", -0.36, -0.23),
                               ("curtsy-pulse-with-triceps-hold", 0.1, 0.22)):
            with self.subTest(key=key):
                p, _ = track(self.data, key)
                self.assertEqual(self.entries[key][0]["prop"], "none" if key == "curtsy-pulse" else "pair")
                self.assertLess(np.ptp(p[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
                self.assertLess(p[0, 16, 0], p[0, 5, 0] - 0.12)
                self.assertTrue(0.04 < np.ptp(p[:, 0, 1]) < 0.09)
                lift = p[:, [10, 20], 1] - p[:, [7, 17], 1]
                self.assertGreater(lift.min(), low)
                self.assertLess(lift.max(), high)

    def test_one_or_two_straight_steps_before_crossing(self):
        for key, count in (("rear-and-curtsy-lunge", 1), ("reverse-lunge-to-curtsy-lunge", 2)):
            p, _ = track(self.data, key)
            back = np.flatnonzero(np.diff((p[:, 16, 2] < -0.55).astype(int)) > 0) + 1
            self.assertEqual(len(back), count + 1)
            self.assertGreater(p[back[:-1], 16, 0].min(), 0.09)
            self.assertLess(p[back[-1], 16, 0], -0.20)
            self.assertEqual(self.entries[key][0]["hasMirror"], count == 2)

    def test_squat_before_or_after_the_cross(self):
        for key, first, width in (("curtsy-lunge-to-squat", False, 0.35), ("curtsy-lunge-with-squat", False, 0.4),
                                  ("squat-and-curtsy-lunge", True, 0.21), ("squat-to-curtsy-lunge", True, 0.35)):
            p, _ = track(self.data, key)
            both = p[:, 16, 2] > 0.15
            bottom = np.where(both, p[:, 0, 1], np.inf).argmin()
            self.assertLess(p[bottom, 0, 1], 0.64)
            self.assertAlmostEqual(p[bottom, 15, 0] - p[bottom, 5, 0], width, delta=0.02)
            self.assertEqual(bottom < np.argmin(p[:, 16, 2]), first)

    def test_weights_pass_outside_for_two_pulses_and_inside_for_the_pull(self):
        for key, count, direction in (("squat-curtsy", 2, 1), ("squat-to-curtsy", 1, -1)):
            p, _ = track(self.data, key)
            hips = p[:len(p) // 2, 0, 1]
            low = hips < 0.62
            self.assertEqual(np.count_nonzero(np.diff(low)), 2 * count)
            legs = p[:len(hips)][low]
            span = legs[:, 20, 0] - legs[:, 10, 0] - (legs[:, 14, 0] - legs[:, 4, 0])
            self.assertGreater((direction * span).min(), 0.22)

    def test_raise_during_or_after_the_step_and_two_distinct_curls(self):
        for key, span, bend in (("curtsy-lunge-and-lateral-raise", 1.62, 0.0),
                                ("curtsy-lunge-to-lateral-raise", 0.66, -0.63),
                                ("curtsy-and-curl", 0.65, 0.02), ("biceps-curl-with-curtsy", 1.05, -0.30)):
            p, _ = track(self.data, key)
            bottom = p[np.argmin(p[:, 0, 1])]
            self.assertAlmostEqual(bottom[20, 0] - bottom[10, 0], span, delta=0.12)
            self.assertAlmostEqual(bottom[20, 1] - bottom[17, 1], bend, delta=0.09)
        after, _ = track(self.data, "curtsy-lunge-to-lateral-raise")
        wide = after[:, 20, 0] - after[:, 10, 0] > 1.5
        self.assertTrue(wide.any())
        self.assertGreater(after[wide, 16, 2].min(), 0.15)


class CurtsyFinishTests(unittest.TestCase):
    def setUp(self):
        self.data = PACK.read_bytes()
        self.entries = index(self.data)

    def test_same_leg_crosses_then_steps_or_lifts_without_sliding_the_support_foot(self):
        for key, toe, ankle, direction in (
            ("curtsy-to-side-lunge", 6, 15, -1), ("curtsy-lunge-to-side-lunge", 16, 5, 1),
            ("curtsy-lunge-plus-leg-raise", 6, 15, -1), ("curtsy-lunge-to-lateral-leg-lift", 16, 5, 1),
        ):
            with self.subTest(key=key):
                p, dt = track(self.data, key)
                self.assertLess(np.ptp(p[:, ankle:ankle + 2], axis=0).max(), 0.001)
                cross = p[:, toe, 2].argmin()
                self.assertLess(cross, len(p) / 2)
                self.assertLess(direction * (p[cross, toe, 0] - p[cross, ankle, 0]), -0.14)
                self.assertLess(p[cross, toe, 2], -0.54)
                air = p[1:-1, toe, 1] > 0.042
                pressure = loaded_pressure(p, dt, mass=0, grips=(10, 20))[air]
                self.assertLess(np.abs(pressure[:, 0] - p[0, ankle, 0]).max(), 0.03)
                self.assertGreater(pressure[:, 1].min(), -0.04)
                self.assertLess(pressure[:, 1].max(), 0.16)

    def test_side_step_lands_wide_and_loads_the_stepping_knee(self):
        for key, foot, sign in (("curtsy-to-side-lunge", 5, -1), ("curtsy-lunge-to-side-lunge", 15, 1)):
            with self.subTest(key=key):
                p, _ = track(self.data, key)
                finish = p[len(p) // 2:]
                low = finish[finish[:, 0, 1].argmin()]
                self.assertGreater(sign * low[foot, 0], 0.64)
                self.assertAlmostEqual(low[foot, 1], 0.08, places=3)
                self.assertGreater(sign * low[0, 0], 0.31)
                self.assertLess(low[0, 1], 0.78)

    def test_hip_tilts_into_a_long_leg_raise_and_the_band_limits_travel(self):
        for key, hip, gear, height in (("curtsy-lunge-plus-leg-raise", 3, "none", 0.50),
                                       ("curtsy-lunge-to-lateral-leg-lift", 13, "thighBand", 0.29)):
            with self.subTest(key=key):
                self.assertEqual(self.entries[key][0]["prop"], gear)
                p, _ = track(self.data, key)
                top = p[p[:, hip + 2, 1].argmax()]
                self.assertAlmostEqual(top[hip + 2, 1], height, delta=0.03)
                self.assertGreater(top[hip, 1] - top[0, 1], 0.014)
                self.assertGreater(np.linalg.norm(top[hip + 2] - top[hip]), 0.84)
                thigh = p[:, hip + 1] - p[:, hip]
                out = np.sum(thigh * (p[:, hip] - p[:, 0]), axis=1) / (0.43 * 0.105)
                self.assertLess(np.max(out), np.sin(np.radians(46)))


class LinkedLungeTests(unittest.TestCase):
    def test_stationary_presses_keep_their_contacts_and_use_the_right_number_of_weights(self):
        data = PACK.read_bytes()
        entries = index(data)
        for key, prop, sides in [
            ("stationary-lunge", "pair", (True, True)),
            ("in-place-lunge-with-single-arm-overhead-press", "pair", (False, True)),
            ("single-arm-press-hold-lunge", "single", (False, False)),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertEqual(entries[key][0]["prop"], prop)
                self.assertLess(np.ptp(poses[:, [5, 6, 16]], axis=0).max(), 0.001)
                self.assertGreater(np.ptp(poses[:, 0, 1]), 0.31)
                reach = poses[:, [10, 20], 1] - poses[:, [7, 17], 1]
                self.assertEqual(tuple(np.ptp(reach, axis=0) > 0.5), sides)
                self.assertGreater(reach[:, 1].max(), 0.61)
                self.assertLess(reach.min(axis=1).max(), 0.15)
                grips = (20,) if prop == "single" else (10, 20)
                pressure = loaded_pressure(poses, step, mass=0.2, grips=grips)
                # The support strip runs diagonally from the lead sole to the rear toes.
                self.assertLess(np.abs(pressure[:, 0] + 0.30 * pressure[:, 1] + 0.105).max(), 0.05)

    def test_the_forward_rack_stays_high_but_the_reverse_bell_curls_before_the_knee(self):
        data = PACK.read_bytes()
        forward, _ = track(data, "kettlebell-lunge")
        back, _ = track(data, "alternating-reverse-lunge-curl")
        self.assertGreater(forward[:, 15, 2].max(), 0.75)
        self.assertLess(np.ptp(forward[:, 23, 1] - forward[:, 1, 1]), 0.03)
        self.assertLess(back[:, 15, 2].min(), -0.67)
        self.assertGreater(np.ptp(back[:, 23, 1] - back[:, 1, 1]), 0.50)
        low = back[back[:, 0, 1] < 0.57]
        self.assertGreater((low[:, 23, 1] - low[:, 4, 1]).min(), 0.30)

    def test_each_curl_reaches_the_shoulder_at_its_own_stage(self):
        data = PACK.read_bytes()
        for key, low, high in [
            ("rear-lunge-and-biceps-curl", True, False), ("reverse-lunge-and-curl", True, False),
            ("reverse-lunge-with-bicep-curl", False, True),
            ("reverse-lunge-with-biceps-curl", True, True), ("reverse-lunge-with-dumbbell-curls", True, True),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                reach = (poses[:, [10, 20], 1] - poses[:, [7, 17], 1]).min(axis=1)
                self.assertGreater(np.ptp(poses[:, 15, 2]), 0.7)
                self.assertEqual(np.any((reach > -0.03) & (poses[:, 0, 1] < 0.55)), low)
                self.assertEqual(np.any((reach > -0.03) & (poses[:, 0, 1] > 0.88)), high)
                self.assertLess(reach[0], -0.52)

    def test_knee_drive_finishes_opposite_the_press_over_one_foot(self):
        poses, step = track(PACK.read_bytes(), "reverse-lunge-and-shoulder-press")
        top = poses[poses[:, 4, 1].argmax()]
        self.assertLess(poses[:, 5, 2].min(), -0.67)
        self.assertGreater(top[4, 1], 0.83)
        self.assertGreater(top[20, 1] - top[17, 1], 0.61)
        self.assertLess(np.ptp(poses[:, 15], axis=0).max(), 0.001)
        air = poses[1:-1, 6, 1] > 0.045
        for load in (0, 0.2):
            pressure = loaded_pressure(poses, step, mass=load, grips=(20,))
            self.assertLess(np.abs(pressure[air, 0] - top[15, 0]).max(), 0.045)

    def test_unloaded_forward_press_and_planted_rotation_have_distinct_reaches(self):
        data = PACK.read_bytes()
        press, _ = track(data, "lunge-with-shoulder-press")
        turn, _ = track(data, "lunge-with-rotation")
        bottom = press[press[:, 0, 1].argmin()]
        self.assertGreater(bottom[15, 2], 0.75)
        self.assertGreater((bottom[[10, 20], 1] - bottom[[7, 17], 1]).min(), 0.60)
        self.assertLess(np.ptp(turn[:, [5, 16]], axis=0).max(), 0.001)
        twist = turn[:, 17, 2] - turn[:, 7, 2]
        self.assertGreater(twist.max(), 0.25)
        self.assertLess(np.abs(twist[turn[:, 0, 1] > 0.60]).max(), 0.02)


class SlamTests(unittest.TestCase):
    def test_straight_slam_reaches_between_the_knees(self):
        poses, _ = track(PACK.read_bytes(), "slam")
        hands = poses[:, [10, 20]]
        self.assertLess(np.max(np.abs(hands.mean(axis=1)[:, 0])), 0.01)
        self.assertLess(hands[:, :, 1].max(axis=1).min(), 0.28)
        self.assertGreater(hands[:, :, 1].min(axis=1).max(), 1.91)
        np.testing.assert_allclose(np.linalg.norm(hands[:, 0] - hands[:, 1], axis=1), 0.072, atol=0.003)

    def test_halo_crosses_behind_the_head_and_reverses_on_the_next_rep(self):
        data = PACK.read_bytes()
        for direction in (1, -1):
            poses, step = track(data, "halo-slam", mirrored=direction < 0)
            hands = poses[:, [10, 20]].mean(axis=1)
            np.testing.assert_allclose(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1), 0.072, atol=0.003)
            x = direction * hands[:, 0]
            crown = hands[:, 2].argmin()
            self.assertGreater(x.max(), 0.30)
            self.assertLess(x.min(), -0.28)
            self.assertLess(x.argmax(), crown)
            self.assertLess(crown, x.argmin())
            self.assertGreater(hands[crown, 1] - poses[crown, 2, 1], 0.25)
            self.assertLess(hands[crown, 2] - poses[crown, 2, 2], -0.10)
            self.assertLess(hands[-1, 1], 0.46)
            self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
            pressure = loaded_pressure(poses, step, mass=0)
            self.assertLess(np.max(np.abs(pressure[:, 0])), 0.26)
            self.assertLess(np.max(np.abs(pressure[:, 1] - 0.05)), 0.10)

    def test_squat_slam_reaches_below_the_knees_before_rising_onto_the_toes(self):
        poses, step = track(PACK.read_bytes(), "squat-to-slam")
        low = poses[:, 0, 1].argmin()
        high = poses[:, 5, 1].argmax()
        self.assertLess(poses[low, [10, 20], 1].max(), 0.17)
        self.assertLess(low, high)
        self.assertGreater(poses[high, [10, 20], 1].min(), 2.05)
        self.assertGreater(poses[high, [5, 15], 1].min(), 0.14)
        self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
        raised = poses[1:-1, 5, 1] > 0.09
        np.testing.assert_allclose(loaded_pressure(poses, step, mass=0)[raised, 1], 0.16, atol=0.01)


class HangingTests(unittest.TestCase):
    def test_both_hands_stay_on_the_bar_without_driving_the_swing(self):
        data = PACK.read_bytes()
        for key in ("pull-up", "hanging-knee-raise-toes-to-bar"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                grips = poses[:, [10, 20]]
                self.assertLess(np.ptp(grips, axis=0).max(), 0.001)
                self.assertGreater(grips[0, 1, 0] - grips[0, 0, 0], 0.40)
                self.assertGreater(poses[:, 12, 0].min(), 0.999)
                self.assertLess(poses[:, 22, 0].max(), -0.999)
                force, torque = ground_load(poses, step)
                about_bar = torque - np.cross(grips[0].mean(axis=0), force)
                self.assertLess(np.abs(about_bar[:, 0]).max(), 0.002)
                self.assertGreater(force[:, 1].min(), 0.65 * 9.80665)

    def test_pull_returns_to_a_full_hang_without_a_knee_kick(self):
        poses, _ = track(PACK.read_bytes(), "pull-up")
        for hip, ankle, shoulder, hand in ((3, 5, 7, 10), (13, 15, 17, 20)):
            arm = poses[:, hand] - poses[:, shoulder]
            self.assertGreater(np.linalg.norm(arm[[0, -1]], axis=1).min(), 0.648)
            self.assertGreater(np.ptp(poses[:, shoulder, 1]), 0.53)
            self.assertLess(np.ptp(poses[:, ankle, 2]), 0.16)
            self.assertLess(np.ptp(np.linalg.norm(poses[:, ankle] - poses[:, hip], axis=1)), 0.005)

    def test_knee_raise_folds_both_legs_together_under_long_arms(self):
        poses, _ = track(PACK.read_bytes(), "hanging-knee-raise-toes-to-bar")
        above = poses[:, [4, 14], 1] - poses[:, [3, 13], 1]
        self.assertGreater(above.min(axis=1).max(), 0.10)
        self.assertLess(above[[0, -1]].max(), -0.41)
        reach = poses[:, [10, 20]] - poses[:, [7, 17]]
        self.assertGreater(np.linalg.norm(reach, axis=2).min(), 0.64)
        top = poses[above.min(axis=1).argmax()]
        legs = top[[5, 15]] - top[[3, 13]]
        self.assertLess(np.linalg.norm(legs, axis=1).max(), 0.56)


class BoardTests(unittest.TestCase):
    def test_sit_up_height_and_alternating_shoulder_rotation(self):
        data = PACK.read_bytes()
        entries = index(data)
        for key, sit, twist in (("bench-sit-up", True, False),
                                ("incline-crunch", False, False), ("incline-twisting-crunch", False, True),
                                ("incline-sit-up", True, False), ("incline-twisting-sit-up", True, True)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)
                self.assertGreater(poses[0, 5, 1] - poses[0, 2, 1], 0.26)
                height = poses[len(poses) // 2, 1, 1] - poses[0, 1, 1]
                low, high = (0.55, 0.7) if sit else (0.08, 0.15)
                self.assertTrue(low < height < high)
                self.assertEqual(entries[key][0]["alternating"], twist)
                for mirror in range(1 + int(twist)):
                    half, _ = track(data, key, mirrored=bool(mirror))
                    across = half[len(half) // 2, 17] - half[len(half) // 2, 7]
                    turn = np.arctan2(np.copysign(np.linalg.norm(across[1:]), across[1]), across[0])
                    expected = (2 * mirror - 1) * 0.45 if twist else 0
                    self.assertAlmostEqual(turn, expected, delta=0.08)

    def test_reverse_crunch_rolls_off_the_board_only_after_the_knees_fold_in(self):
        poses, _ = track(PACK.read_bytes(), "incline-bench-reverse-crunch")
        self.assertLess(np.ptp(poses[:, [2, 10, 20]], axis=0).max(), 0.001)
        top = len(poses) // 2
        self.assertGreater(poses[top, 0, 1] - poses[0, 0, 1], 0.15)
        for phase in (0.20, 0.82):
            frame = poses[round(phase * (len(poses) - 1))]
            self.assertAlmostEqual(frame[0, 1], poses[0, 0, 1], delta=0.002)
            for knee in (4, 14):
                self.assertGreater(frame[knee, 2] - poses[0, knee, 2], 0.09)

    def test_bent_and_straight_leg_raises_share_a_stationary_overhead_grip(self):
        data = PACK.read_bytes()
        for key, straight in (("incline-leg-raise", False), ("incline-straight-leg-raise", True)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [1, 2, 10, 20]], axis=0).max(), 0.001)
                self.assertGreater(poses[0, 2, 1] - poses[0, 0, 1], 0.18)
                for hip in (3, 13):
                    legs = poses[:, hip + 2] - poses[:, hip]
                    span = np.linalg.norm(legs, axis=1)
                    self.assertGreater(span[0], 0.85)
                    self.assertGreater(legs[len(poses) // 2, 1], 0.83 if straight else 0.55)
                    self.assertAlmostEqual(span.min(), 0.86 if straight else 0.68, delta=0.02)


class ScissorTests(unittest.TestCase):
    def test_single_switches_distinguish_short_steps_from_lunges(self):
        data = PACK.read_bytes()
        for key, shortest, longest in (
            ("small-scissor-switch", 0.18, 0.32), ("scissor-jack", 0.38, 0.50),
            ("split-jumps", 0.51, 0.65), ("scissor-lunge", 0.67, 0.82),
        ):
            with self.subTest(key=key):
                p, _ = track(data, key)
                lead = p[:, 16, 2] - p[:, 6, 2]
                self.assertLess(lead[0] * lead[-1], 0)
                self.assertTrue(shortest < abs(lead[0]) < longest)
        jack, _ = track(data, "scissor-jack")
        self.assertLess(np.ptp(jack[:, 20, 1] - jack[:, 0, 1]), 0.04)
        short, _ = track(data, "small-scissor-switch")
        self.assertGreater(np.ptp(short[:, 20, 1] - short[:, 0, 1]), 0.26)

    def test_four_switches_with_an_overhead_chop_or_crossover(self):
        data = PACK.read_bytes()
        chop, _ = track(data, "scissor-chop")
        self.assertGreater(chop[len(chop) // 2, [10, 20], 1].min(), chop[:, 2, 1].max() + 0.16)
        self.assertLess(chop[0, [10, 20], 1].max(), chop[0, 0, 1])
        steps, _ = track(data, "scissors")
        for p, count in ((chop, 4), (steps, 7)):
            ends = [end for _, end in flights(p)]
            self.assertEqual(len(ends), count)
            lead = p[ends[:4], 16, 2] - p[ends[:4], 6, 2]
            self.assertTrue(np.all(lead[:-1] * lead[1:] < -0.08))
        cross = [end for _, end in flights(steps)][4:]
        width = steps[cross, 16, 0] - steps[cross, 6, 0]
        self.assertTrue(width[0] > 0.35 and width[1] < -0.07 and width[2] > 0.35)

    def test_two_switches_into_a_lunge_and_clap_under_the_lead_thigh(self):
        data = PACK.read_bytes()
        for key in ("scissor-scissor-lunge", "scissor-lunge-with-clap"):
            p, _ = track(data, key)
            ends = [end for _, end in flights(p)]
            self.assertEqual(len(ends), 3)
            lead = p[ends, 16, 2] - p[ends, 6, 2]
            self.assertTrue(0.28 < lead[0] < 0.44 and -0.44 < lead[1] < -0.28 and lead[2] > 0.74)
            self.assertLess(p[-1, 0, 1], 0.57)
        plain, _ = track(data, "scissor-scissor-lunge")
        self.assertGreater(np.min(plain[:, 20, 0] - plain[:, 10, 0]), 0.34)
        clap, _ = track(data, "scissor-lunge-with-clap")
        for low, leg in ((clap[0], 3), (clap[-1], 13)):
            palms = low[[10, 20]]
            self.assertLess(np.linalg.norm(palms[1] - palms[0]), 0.08)
            self.assertLess(palms[:, 1].max(), low[leg + 1, 1] - 0.14)
            self.assertLess(abs(palms[:, 0].mean() - low[leg + 1, 0]), 0.05)
            self.assertTrue(low[leg, 2] < palms[:, 2].mean() < low[leg + 1, 2])

    def test_hop_lands_narrow_before_split_but_squat_jump_stays_wide(self):
        data = PACK.read_bytes()
        hop, _ = track(data, "hop-to-split-jump")
        ends = [end for _, end in flights(hop)]
        self.assertEqual(len(ends), 3)
        split = hop[ends, 16, 2] - hop[ends, 6, 2]
        self.assertTrue(abs(split[0]) < 0.02 and split[1] > 0.72 and abs(split[2]) < 0.02)
        squat, _ = track(data, "scissor-jump-to-squat-jump")
        ends = [end for _, end in flights(squat)]
        self.assertEqual(len(ends), 5)
        lead = squat[ends, 16, 2] - squat[ends, 6, 2]
        self.assertTrue(lead[0] > 0.26 and lead[1] < -0.26)
        width = squat[ends, 16, 0] - squat[ends, 6, 0]
        self.assertTrue(width[2] > 0.52 and width[3] > 0.52 and width[-1] < 0.30)



class HandBandTests(unittest.TestCase):
    def test_standing_and_seated_pulls_open_at_chest_height(self):
        data = PACK.read_bytes()
        for key, height in (("band-pull-apart", 0.92), ("pull-apart", 0.58)):
            with self.subTest(key=key):
                p, _ = track(data, key)
                self.assertLess(np.abs(p[:, 0, 1] - height).max(), 0.015)
                self.assertLess(np.abs(p[:, 10, 1] - p[:, 1, 1]).max(), 0.06)
                self.assertGreater(p[0, 10, 2] - p[0, 1, 2], 0.62)
                self.assertGreater((p[:, 20, 0] - p[:, 10, 0]).max(), 1.59)

    def test_rotation_keeps_elbows_tucked_and_chest_stretch_passes_overhead(self):
        data = PACK.read_bytes()
        rotate, _ = track(data, "external-rotation")
        self.assertLess(np.ptp(rotate[:, 18, 0] - rotate[:, 8, 0]), 0.01)
        self.assertGreater(np.ptp(rotate[:, 20, 0] - rotate[:, 10, 0]), 0.54)
        self.assertLess(np.abs(rotate[:, 10, 1] - rotate[:, 8, 1]).max(), 0.03)
        arc, _ = track(data, "chest-pull")
        reach = arc[:len(arc) // 2 + 1, 10] - arc[:len(arc) // 2 + 1, 2]
        self.assertGreater(reach[np.abs(reach[:, 2]).argmin(), 1], 0.30)
        self.assertLess(reach[-1, 2], -0.15)
        self.assertLess(np.ptp(arc[:, 20, 0] - arc[:, 10, 0]), 0.01)

    def test_band_opens_during_the_lunge_and_closes_on_return(self):
        data = PACK.read_bytes()
        for key, axis, direction in (("side-lunge-pull-apart", 0, 1), ("step-back-pull-apart", 2, -1)):
            with self.subTest(key=key):
                p, _ = track(data, key)
                low = p[p[:, 0, 1].argmin()]
                self.assertGreater(direction * (low[16, axis] - p[0, 16, axis]), 0.55)
                self.assertGreater(low[14, 1], 0.30)
                self.assertGreater(low[20, 0] - low[10, 0], 1.6)
                self.assertLess(p[-1, 20, 0] - p[-1, 10, 0], 0.65)
                self.assertLess(np.ptp(p[:, 6], axis=0).max(), 0.001)


class TubeTests(unittest.TestCase):
    def test_stepping_and_stationary_curls_keep_the_lead_foot_on_the_tube(self):
        data = PACK.read_bytes()
        for key, steps in (("lunge-with-biceps-curl", True), ("stationary-lunge-and-curl", False)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.abs(poses[:, 5] - poses[0, 5]).max(), 0.001)
                self.assertEqual(np.ptp(poses[:, 15, 2]) > 0.65, steps)
                low = poses[poses[:, 0, 1].argmin()]
                self.assertLess(low[15, 2] - low[5, 2], -0.65)
                self.assertGreater(poses[0, 0, 1] - low[0, 1], 0.3)
                for shoulder in (7, 17):
                    self.assertLess(poses[0, shoulder + 3, 1] - poses[0, shoulder, 1], -0.55)
                    self.assertGreater(low[shoulder + 3, 1], low[shoulder, 1])

    def test_press_follows_the_squat_and_kickback_follows_the_row(self):
        data = PACK.read_bytes()
        press, _ = track(data, "squat-to-overhead-press")
        low, high = press[len(press) // 4], press[3 * len(press) // 4]
        self.assertGreater(high[0, 1] - low[0, 1], 0.29)
        row, _ = track(data, "row-and-triceps-kickback")
        pull, extend = row[len(row) // 4], row[len(row) // 2]
        for shoulder in (7, 17):
            elbow, hand = shoulder + 1, shoulder + 3
            self.assertLess(low[hand, 1] - low[shoulder, 1], 0.25)
            self.assertGreater(high[hand, 1] - high[shoulder, 1], 0.5)
            self.assertGreater(row[0, elbow, 2] - pull[elbow, 2], 0.14)
            self.assertGreater(pull[hand, 2] - extend[hand, 2], 0.35)
            self.assertLess(np.linalg.norm(pull[elbow] - extend[elbow]), 0.03)

    def test_only_the_combination_opens_sideways_before_the_front_raise(self):
        data = PACK.read_bytes()
        for key, combo in (("arm-raise", True), ("shoulder-raise", False)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                for shoulder in (7, 17):
                    reach = poses[:, shoulder + 3] - poses[:, shoulder]
                    lateral = np.abs(reach[:, 0])
                    self.assertEqual(lateral[len(poses) // 4] > 0.55, combo)
                    self.assertLess(lateral[len(poses) // 2:].max(), 0.02)
                    self.assertLess(reach[len(poses) // 2, 1], -0.3 if combo else 0)
                    self.assertGreater(reach[(3 if combo else 2) * len(poses) // 4, 2], 0.5)


class LoadedWalkTests(unittest.TestCase):
    def test_weights_stay_at_the_prescribed_height_while_the_other_arm_swings(self):
        data = PACK.read_bytes()
        entries = index(data)
        for key, prop, paired, height in [
            ("farmer-carry", "pair", True, -0.63),
            ("farmers-carry", "bell", True, -0.63),
            ("kettlebell-farmer-carry", "bell", True, -0.63),
            ("kettlebell-suitcase-carry", "bell", True, -0.63),
            ("kettlebell-rack-carry", "rack", True, 0.08),
            ("kettlebell-overhead-carry", "rack", True, 0.64),
            ("suitcase-carry", "bell", False, -0.63),
            ("carry", "bell", False, -0.63),
            ("rack-carry", "rack", False, 0.08),
            ("overhead-carry", "rack", False, 0.64),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                entry = entries[key][0]
                self.assertEqual(entry["prop"], prop)
                self.assertEqual(entry.get("pairedBells", False), paired and prop != "pair")
                self.assertEqual(entry["alternating"], paired)
                hands = [10, 20] if paired else [20]
                shoulders = [7, 17] if paired else [17]
                np.testing.assert_allclose(poses[:, hands, 1] - poses[:, shoulders, 1], height, atol=0.025)
                swing = np.ptp(poses[:, 10, 2] - poses[:, 7, 2])
                self.assertEqual(swing > 0.30, not paired)
                self.assertGreater(np.ptp(poses[:, 5, 1]), 0.14)


class WalkingLungeTests(unittest.TestCase):
    def test_heel_strike_and_toe_off_follow_the_moving_ground(self):
        data = PACK.read_bytes()
        entries = index(data)
        for key in ("walking-lunge", "walking-lunge-with-rotation-and-reach"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                following, _ = track(data, key, mirrored=True)
                np.testing.assert_array_equal(poses[-1], following[0])
                t = np.linspace(0, 1, len(poses))
                travel = entries[key][0].get("stepLength", 0)
                ground = poses[:, :, 2] + t[:, None] * travel
                self.assertGreater(poses[0, 16, 1], 0.065)
                self.assertLess(np.ptp(ground[t < 0.34, 6]), 0.001)
                self.assertLess(np.ptp(ground[t > 0.13, 16]), 0.001)
                self.assertGreater(ground[-1, 5] - ground[0, 5], 1.5)
                low = poses[poses[:, 4, 1].argmin()]
                self.assertLess(low[4, 1], 0.105)
                self.assertAlmostEqual(low[13, 1], low[14, 1], delta=0.035)
                self.assertLess(ankle_angles(poses)[1].max(), 41)

    def test_ball_reaches_over_the_lead_knee_then_centers_before_takeoff(self):
        data = PACK.read_bytes()
        carry, _ = track(data, "walking-lunge")
        self.assertLess((carry[:, [10, 20], 1] - carry[:, 0:1, 1]).max(), -0.06)
        poses, step = track(data, "walking-lunge-with-rotation-and-reach")
        turn = poses[:, 7, 2] - poses[:, 17, 2]
        peak = turn.argmax()
        self.assertGreater(turn[peak], 0.21)
        self.assertLess(poses[peak, 4, 1], 0.1)
        self.assertGreater(poses[peak, 23, 0] - poses[peak, 1, 0], 0.38)
        self.assertLess(np.abs(turn[poses[:, 6, 1] > 0.055]).max(), 0.01)
        # While both feet are loaded the pressure must stay inside the
        # width of the shoes along the diagonal from rear toe to front heel.
        support = poses[1:-1]
        both = (support[:, 6, 1] < 0.0361) & (support[:, 16, 1] < 0.0361)
        pressure = loaded_pressure(poses, step, mass=0.2)[both]
        line = support_edge(pressure, support[both, 6], support[both, 15])
        self.assertLess(np.abs(pressure[:, 0] - line).max(), 0.05)


class LungeTests(unittest.TestCase):
    def test_forward_lunge_rolls_onto_the_lead_foot_and_pushes_back(self):
        data = PACK.read_bytes()
        for key in ("forward-lunge", "front-lunge"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                first = poses[round(0.33 * len(poses))]
                self.assertGreater(first[16, 1] - first[15, 1], -0.03)
                self.assertGreater(first[15, 2], 0.78)
                middle = poses[len(poses) // 2]
                self.assertAlmostEqual(middle[15, 1], 0.08, delta=0.001)
                self.assertLess(middle[4, 1], 0.14)
                self.assertGreater(middle[5, 1] - poses[0, 5, 1], 0.10)
                self.assertLess(np.ptp(poses[:, 6], axis=0).max(), 0.001)
                self.assertAlmostEqual(poses[-1, 15, 2], 0, delta=0.001)

    def test_direction_changes_preserve_the_support_and_the_selected_transition(self):
        data = PACK.read_bytes()
        for key, clearance in [("front-and-back-lunge", 0), ("front-to-back-lunge", 0.056),
                               ("front-to-back-lunge-with-knee-drive", 0.391)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, 6], axis=0).max(), 0.001)
                self.assertGreater(poses[len(poses) // 4, 16, 2], 0.9)
                self.assertLess(poses[3 * len(poses) // 4, 16, 2], -0.7)
                self.assertAlmostEqual(poses[len(poses) // 2, 16, 1] - 0.036, clearance, delta=0.01)

    def test_lunge_to_hinge_and_staggered_squat_finish_on_different_supports(self):
        data = PACK.read_bytes()
        for key, front in [("front-lunge-and-single-leg-deadlift", True), ("reverse-lunge-to-deadlift", False)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertEqual(poses[len(poses) // 4, 16, 2] > 0.5, front)
                hinge = poses[3 * len(poses) // 4]
                self.assertGreater(hinge[15, 1], 0.60)
                self.assertLess(hinge[1, 1] - hinge[0, 1], 0.15)
        for key in ("rear-lunge-to-staggered-squat", "reverse-lunge-to-staggered-squat"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(poses[len(poses) // 4, 16, 2], -0.7)
                squat = poses[3 * len(poses) // 4]
                self.assertLess(squat[16, 2], -0.09)
                self.assertGreater(squat[16, 2], -0.2)
                self.assertAlmostEqual(squat[16, 1], 0.036, delta=0.001)

    def test_heel_raise_moves_only_the_front_heel_under_steady_hips(self):
        poses, _ = track(PACK.read_bytes(), "front-lunge-and-heel-lift")
        self.assertLess(np.ptp(poses[:, [5, 6, 16]], axis=0).max(), 0.001)
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.02)
        self.assertGreater(poses[len(poses) // 2, 15, 1] - poses[0, 15, 1], 0.06)


class RopeTests(unittest.TestCase):
    def test_wave_timing_and_stance(self):
        data = PACK.read_bytes()
        for name, phase, base in [("wave", -1, "stand"), ("alternating-wave", -1, "low"),
                                  ("double-waves", 1, "stand"), ("alternating-waves", -1, "split"),
                                  ("alternating-wave-with-lunge", -1, "lunge"), ("squat-wave", -1, "squat")]:
            with self.subTest(name=name):
                poses, _ = track(data, "battle-rope-" + name)
                hands = poses[:, [10, 20], 1] - poses[:, 1:2, 1]
                self.assertGreater(np.ptp(hands, axis=0).min(), 0.35)
                self.assertGreater(phase * np.corrcoef(hands.T)[0, 1], 0.95)
                self.assertEqual(np.ptp(poses[:, 0, 1]) > 0.25, base in ("lunge", "squat"))
                self.assertEqual(poses[0, 16, 2] < -0.6, base in ("lunge", "split"))
                self.assertEqual(poses[0, 0, 1] < 0.7, base == "low")
                self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)

    def test_circle_direction_and_knee_contact(self):
        data = PACK.read_bytes()
        for direction in ("inside", "outside"):
            for kneel in (False, True):
                key = f"battle-rope-{direction}-circle" + ("s" if kneel else "")
                with self.subTest(key=key):
                    poses, _ = track(data, key)
                    width = poses[:, 20, 0] - poses[:, 10, 0]
                    self.assertGreater(width.min(), 0.12)
                    self.assertEqual(width[len(width) // 4] > width[0], direction == "outside")
                    self.assertGreater(poses[0, 20, 1] - poses[len(width) // 2, 20, 1], 0.3)
                    self.assertEqual(poses[:, 4, 1].max() < 0.07, kneel)

    def test_in_out_snakes_and_parallel_sweeps(self):
        data = PACK.read_bytes()
        for name in ("snake", "snakes", "side-to-side-wave", "side-to-side-waves", "waves"):
            with self.subTest(name=name):
                poses, _ = track(data, "battle-rope-" + name)
                hands = poses[:, [10, 20]]
                self.assertGreater(np.ptp(hands[:, :, 0], axis=0).min(), 0.32)
                self.assertLess(np.ptp(hands[:, :, 1], axis=0).max(), 0.06)
                self.assertEqual(np.corrcoef(hands[:, :, 0].T)[0, 1] < 0, name.startswith("snake"))


class RopePowerTests(unittest.TestCase):
    def test_slam_lifts_both_ends_overhead_and_absorbs_at_the_correct_depth(self):
        data = PACK.read_bytes()
        for name, depth in [("power-slam", 0.216), ("slams", 0.128), ("power-slams", 0.021)]:
            with self.subTest(name=name):
                poses, _ = track(data, "battle-rope-" + name)
                hands = poses[:, [10, 20], 1]
                self.assertLess(np.abs(hands[:, 0] - hands[:, 1]).max(), 0.001)
                self.assertGreater((hands[:, 0] - poses[:, 2, 1]).max(), 0.28)
                self.assertLess(hands[:, 0].min(), 0.85)
                self.assertAlmostEqual(np.ptp(poses[:, 0, 1]), depth, delta=0.01)
                self.assertEqual(poses[:, 4, 1].max() < 0.07, name == "power-slams")

    def test_pivot_leads_the_sweep_and_uppercut_rises_on_the_pivot_side(self):
        data = PACK.read_bytes()
        for name in ("uppercut", "sidewinder", "rainbow", "grappler-throw"):
            with self.subTest(name=name):
                poses, _ = track(data, "battle-rope-" + name)
                heel = poses[:, 5, 1]
                self.assertGreater(np.ptp(heel), 0.04)
                self.assertLess(np.ptp(poses[:, [6, 15, 16]], axis=0).max(), 0.001)
                hands = poses[:, [10, 20]]
                shoulder_turn = poses[:, 7, 2] - poses[:, 17, 2]
                self.assertLess(np.argmax(heel), np.argmax(shoulder_turn))
                self.assertEqual(hands.mean(axis=1)[:, 0].max() > 0.32, name != "uppercut")
                self.assertEqual((hands[:, 0, 1] - hands[:, 1, 1]).max() > 0.4, name == "uppercut")
                self.assertEqual(hands[:, :, 1].max() < 1, name == "sidewinder")
                self.assertEqual(hands[:, :, 1].max() > 1.65, name == "grappler-throw")

    def test_kneeling_arc_keeps_its_base_when_switching_hips(self):
        data = PACK.read_bytes()
        for name in ("rainbows", "rotating-slam", "kneeling-rotating-slam", "grappler-throws"):
            with self.subTest(name=name):
                poses, _ = track(data, "battle-rope-" + name)
                self.assertLess(np.ptp(poses[:, [4, 6, 14, 16]], axis=0).max(), 0.001)
                self.assertLess(poses[:, 4, 1].max(), 0.07)
                self.assertEqual(poses[0, 14, 1] > 0.4, name == "grappler-throws")
                self.assertEqual(poses[0, 0, 1] < 0.4, name == "kneeling-rotating-slam")
                hands = poses[:, [10, 20]].mean(axis=1)
                self.assertGreater(hands[:, 0].max(), 0.4)
                self.assertEqual(hands[:, 0].min() < -0.4, name == "grappler-throws")
                self.assertEqual((hands[:, 1] - poses[:, 2, 1]).max() < 0.10, name == "rainbows")


class MovingRopeTests(unittest.TestCase):
    def test_jacks_open_the_feet_with_opposite_arm_paths(self):
        data = PACK.read_bytes()
        for name in ("jumping-jack", "double-slam-with-jumping-jacks"):
            with self.subTest(name=name):
                poses, step = track(data, "battle-rope-" + name)
                middle = len(poses) // 2
                self.assertLess(poses[0, 16, 0], 0.15)
                self.assertGreater(poses[middle, 16, 0], 0.35)
                arms = poses[:, [10, 20], 1]
                self.assertLess(np.abs(arms[:, 0] - arms[:, 1]).max(), 0.001)
                self.assertEqual(arms[middle, 0] > arms[0, 0] + 0.4, name == "jumping-jack")
                intervals = flights(poses)
                self.assertEqual(len(intervals), 2)
                # Remove the assumed horizontal rope pull from the segment
                # forces and moments. The feet cannot apply a force in flight.
                force, torque = ground_load(poses, step)
                force[:, 2] -= 0.54
                torque[:, 0] -= 0.54 * arms[1:-1].mean(axis=1)
                for start, end in intervals:
                    self.assertGreater((end - start) * step, 0.17)
                    self.assertLess(np.abs(force[start:end - 1]).max(), 0.01)
                    self.assertLess(np.abs(torque[start:end - 1]).max(), 0.005)
                loaded = (force[:, 1] > 1) & (poses[1:-1, 5, 1] > 0.107)
                pressure = -torque[loaded, 0] / force[loaded, 1]
                self.assertGreater(pressure.min(), 0.13)
                self.assertLess(pressure.max(), 0.20)

    def test_shuffle_keeps_waves_in_phase_and_lunge_alternates_them(self):
        data = PACK.read_bytes()
        for name in ("lateral-shuffle-wave", "reverse-lunge-wave"):
            with self.subTest(name=name):
                poses, _ = track(data, "battle-rope-" + name)
                heights = poses[:, [10, 20], 1] - poses[:, 1:2, 1]
                self.assertEqual(np.corrcoef(heights.T)[0, 1] < -0.9, name == "reverse-lunge-wave")
                self.assertGreater(np.ptp(heights, axis=0).min(), 0.4)
                self.assertEqual(poses[:, 16, 2].min() < -0.7, name == "reverse-lunge-wave")
                self.assertEqual(np.ptp(poses[:, 0, 0]) > 0.6, name == "lateral-shuffle-wave")

    def test_single_slam_keeps_the_other_arm_down(self):
        poses, _ = track(PACK.read_bytes(), "battle-rope-single-arm-slam")
        self.assertGreater((poses[:, 10, 1] - poses[:, 2, 1]).max(), 0)
        self.assertLess(poses[:, 20, 1].max(), 0.95)
        self.assertLess(np.ptp(poses[:, 20, 1] - poses[:, 1, 1]), 0.01)


class HollowTests(unittest.TestCase):
    def test_hold_and_flutter_keep_the_reach_but_only_flutter_changes_heel_height(self):
        for name in ("hollow-hold", "hollow-hold-flutter"):
            poses, step = track(PACK.read_bytes(), name)
            self.assertTrue((poses[:, [10, 20], 2] < poses[:, 2:3, 2]).all())
            self.assertGreater(poses[:, [5, 15], 1].min(), 0.16)
            spread = poses[:, 5, 1] - poses[:, 15, 1]
            if name == "hollow-hold":
                self.assertLess(np.ptp(poses[:, [5, 15], 1]), 0.01)
            else:
                self.assertLess(spread.min(), -0.15)
                self.assertGreater(spread.max(), 0.15)
            pressure = loaded_pressure(poses, step, mass=0)
            self.assertLess(np.abs(pressure[:, 1] + 0.14).max(), 0.04)

    def test_dead_stop_rests_both_heels_and_head_before_the_next_curl(self):
        poses, step = track(PACK.read_bytes(), "deadstop-to-hollow-crunch")
        self.assertLess(poses[0, 2, 1], 0.12)
        self.assertLess(poses[0, [5, 15], 1].max(), 0.10)
        self.assertTrue(np.array_equal(poses[0], poses[round(0.17 / step)]))
        self.assertGreater(poses[len(poses) // 2, [2, 5, 15], 1].min(), 0.24)

    def test_alternating_tuck_keeps_one_thigh_upright_while_the_drop_moves_both_legs(self):
        data = PACK.read_bytes()
        tuck, _ = track(data, "hollow-tuck")
        self.assertGreater(np.ptp(tuck[:, 4, 2]), 0.36)
        self.assertLess(np.abs(tuck[:, 14, 2]).max(), 0.03)
        drop, _ = track(data, "leg-drop")
        self.assertGreater(drop[0, [5, 15], 1].min(), 0.90)
        self.assertLess(drop[len(drop) // 2, [5, 15], 1].max(), 0.45)
        self.assertGreater(drop[:, [5, 15], 1].min(), 0.16)

    def test_hug_reaches_the_shins_and_sweep_reaches_past_the_hips(self):
        for name in ("hug-to-hollow", "sweep-tuck-to-hollow"):
            poses, _ = track(PACK.read_bytes(), name)
            peak = poses[len(poses) // 2]
            self.assertLess(peak[[4, 14], 2].max(), -0.18)
            if name == "hug-to-hollow":
                self.assertGreater(peak[[10, 20], 1].min(), peak[4, 1])
            else:
                self.assertGreater(peak[[10, 20], 2].min(), peak[0, 2] + 0.10)


class LegPathTests(unittest.TestCase):
    def test_flutters_finish_before_ankles_cross(self):
        for name in ("scissor", "flutter-and-scissor-kicks"):
            poses, step = track(PACK.read_bytes(), name)
            delta = poses[:, 15] - poses[:, 5]
            self.assertLess(delta[:, 0].min(), -0.06)
            crossing = delta[:, 0] < 0.06
            self.assertGreater(np.abs(delta[crossing, 1]).min(), 0.16)
            self.assertEqual(delta[:, 1].max() > 0.18, name == "flutter-and-scissor-kicks")
            # A discontinuity at the side change produces a force spike.
            other, _ = track(PACK.read_bytes(), name, mirrored=True)
            pressure = loaded_pressure(np.vstack([poses[:-1], other]), step, mass=0)
            self.assertLess(np.abs(pressure[:, 0]).max(), 0.06)

    def test_circles_keep_both_feet_together_or_open_then_close(self):
        data = PACK.read_bytes()
        for name in ("leg-circle", "extended-leg-circle"):
            poses, _ = track(data, name)
            feet = poses[:, [5, 15]]
            self.assertLess(np.ptp(feet[:, 1, 0] - feet[:, 0, 0]), 0.02)
            self.assertGreater(np.ptp(feet[:, :, 0].mean(axis=1)), 0.14)
            self.assertEqual(feet[:, :, 1].max() > 0.85, name == "leg-circle")
        opened, _ = track(data, "leg-circles")
        self.assertGreater(np.ptp(opened[:, 15, 0] - opened[:, 5, 0]), 0.55)
        self.assertLess(np.abs(opened[:, 15, 0] + opened[:, 5, 0]).max(), 0.01)

    def test_leg_lift_ranges_and_still_leg(self):
        data = PACK.read_bytes()
        for name, low, high in (("partial-leg-lift", 0.43, 0.56), ("lower-leg-lift", 0.60, 0.78),
                                ("double-leg-lower", 0.88, 1.0)):
            poses, _ = track(data, name)
            self.assertTrue(low < poses[:, 5, 1].max() < high)
            self.assertLess(np.abs(poses[:, 5, 1] - poses[:, 15, 1]).max(), 0.01)
        single, _ = track(data, "leg-lowering")
        self.assertGreater(np.ptp(single[:, 5, 1]), 0.65)
        self.assertGreater(single[:, 15, 1].min(), 0.90)
        exchange, _ = track(data, "knee-to-chest")
        self.assertLess(exchange[0, 4, 2], -0.15)
        self.assertLess(exchange[-1, 14, 2], -0.15)


class PelvicCurlTests(unittest.TestCase):
    def test_hip_lift_opens_further_than_tuck(self):
        data = PACK.read_bytes()
        for name, extended in (("hip-lift", True), ("tuck-to-hip-lift", False)):
            poses, _ = track(data, name)
            top = poses[poses[:, 0, 1].argmax()]
            self.assertGreater(top[0, 1] - poses[0, 0, 1], 0.13)
            self.assertEqual(top[4, 2] > -0.25, extended)
            self.assertLess(abs(top[5, 2] - top[4, 2]), 0.04)

    def test_crunch_to_extension_opens_on_the_way_down(self):
        data = PACK.read_bytes()
        for name, start_long, finish_long in (("reverse-crunch-leg-drop", True, False),
                                               ("reverse-crunch-to-hip-lift", False, True),
                                               ("reverse-crunch-plus-hip-lift", False, False)):
            poses, _ = track(data, name)
            self.assertEqual(poses[0, 5, 1] < 0.35, start_long)
            self.assertEqual(poses[round(0.8 * len(poses)), 5, 1] < 0.35, finish_long)
            self.assertGreater(poses[:, 0, 1].max(), 0.23)
            self.assertLess(np.abs(poses[:, 5, 1] - poses[:, 15, 1]).max(), 0.01)

    def test_overhead_version_uses_no_arm_support(self):
        poses, _ = track(PACK.read_bytes(), "straight-leg-reverse-crunch")
        self.assertGreater(poses[:, [9, 19], 1].min(), 0.36)
        self.assertGreater(poses[:, 0, 1].max(), 0.17)
        self.assertGreater(np.linalg.norm(poses[:, 5] - poses[:, 3], axis=1).min(), 0.85)

    def test_one_leg_lowers_after_each_flutter_crunch(self):
        poses, _ = track(PACK.read_bytes(), "reverse-crunch-with-flutter-kicks")
        feet = poses[:, [5, 15], 1]
        self.assertGreater(feet[0, 1] - feet[0, 0], 0.55)
        self.assertGreater(feet[len(feet) // 2].min(), 1.0)
        self.assertGreater(feet[-1, 0] - feet[-1, 1], 0.55)

    def test_twist_turns_both_hips_in_opposite_directions_across_reps(self):
        data = PACK.read_bytes()
        for mirrored, direction in ((False, 1), (True, -1)):
            poses, _ = track(data, "hip-lift-to-alternating-twist", mirrored=mirrored)
            peak = poses[len(poses) // 2]
            self.assertGreater(direction * peak[[5, 15], 0].mean(), 0.24)
            self.assertGreater(abs(peak[3, 1] - peak[13, 1]), 0.04)
            self.assertLess(abs(peak[7, 1] - peak[17, 1]), 0.001)


class SeatedSupportTests(unittest.TestCase):
    def test_knee_in_holds_the_elbows_where_in_and_out_pivots(self):
        data = PACK.read_bytes()
        for name, moving in (("knee-in", False), ("seated-in-and-out", True), ("v-tuck", True)):
            poses, _ = track(data, name)
            self.assertLess(np.ptp(poses[:, [9, 19]], axis=0).max(), 0.001)
            self.assertGreater(np.ptp(poses[:, 5, 2]), 0.35)
            self.assertEqual(np.ptp(poses[:, 8, 2]) > 0.08, moving)
            self.assertEqual(poses[0, 5, 1] > 0.7, name == "v-tuck")

    def test_tuck_exchanges_knees_and_flutters_exchange_heights(self):
        data = PACK.read_bytes()
        tucks, _ = track(data, "tuck-to-extension")
        self.assertGreater(tucks[0, 4, 2] - tucks[0, 14, 2], 0.40)
        self.assertGreater(tucks[-1, 14, 2] - tucks[-1, 4, 2], 0.40)
        kicks, _ = track(data, "leg-flutter")
        self.assertGreater(kicks[0, 5, 1] - kicks[0, 15, 1], 0.25)
        self.assertGreater(kicks[-1, 15, 1] - kicks[-1, 5, 1], 0.25)
        self.assertGreater(kicks[:, [4, 14], 2].min(), 0.3)

    def test_lateral_sweeps_cross_at_different_heights(self):
        data = PACK.read_bytes()
        for name, high in (("rainbow-leg-raise", False), ("diagonal-leg-lower", True)):
            poses, _ = track(data, name)
            centre = poses[:, [5, 15], 0].mean(axis=1)
            self.assertLess(centre[0] * centre[-1], -0.05)
            self.assertEqual(poses[np.abs(centre).argmin(), 5, 1] > 0.74, high)
            self.assertLess(np.ptp(poses[:, [8, 18]], axis=0).max(), 0.001)

    def test_lift_then_crunch_or_crunch_then_circle(self):
        data = PACK.read_bytes()
        lift, _ = track(data, "forearm-leg-lift-to-crunch-to-leg-hover")
        self.assertLess(lift[:, 5, 1].argmax(), lift[:, 4, 2].argmin())
        self.assertLess(lift[-1, 5, 1], 0.32)
        circle, _ = track(data, "forearms-crunch-to-hip-circle")
        centre = circle[:, [5, 15], 0].mean(axis=1)
        bottom = circle[:, 5, 1].argmin()
        self.assertLess(circle[:, 4, 2].argmin(), centre.argmin())
        self.assertLess(centre.argmin(), bottom)
        self.assertGreater(centre.argmax(), bottom)
        self.assertGreater(np.ptp(centre), 0.52)


class BalanceTests(unittest.TestCase):
    def test_long_leg_rollback_and_small_pulse_keep_distinct_ranges(self):
        data = PACK.read_bytes()
        lean, _ = track(data, "lean-back")
        pulse, _ = track(data, "lean-back-pulses")
        self.assertGreater(np.ptp(lean[:, 1, 2]), 0.3)
        self.assertLess(lean[:, 4, 1].max(), 0.2)
        self.assertLess(np.ptp(pulse[:, 1, 2]), 0.07)
        self.assertGreater(pulse[:, 4, 1].min(), 0.28)
        self.assertLess(np.ptp(pulse[:, 5, 2]), 0.001)

    def test_punch_out_from_guard_or_across_the_chest(self):
        data = PACK.read_bytes()
        for name, across in (("v-sit-punch", False), ("v-sit-and-punches", True)):
            poses, _ = track(data, name)
            self.assertGreater(poses[:, [5, 15], 1].min(), 0.25)
            self.assertGreater(np.ptp(poses[:, 19, 2]), 0.35)
            self.assertLess(np.ptp(poses[:, 9, 2]), 0.05)
            self.assertEqual(poses[:, 19, 0].min() < 0.06, across)

    def test_overhead_sweep_finishes_beside_the_knee(self):
        poses, _ = track(PACK.read_bytes(), "v-sit-overhead-twist")
        self.assertGreater(poses[0, [9, 19], 1].min(), poses[0, 2, 1])
        side = poses[len(poses) // 2]
        self.assertLess(side[[9, 19], 0].max(), side[4, 0] - 0.1)
        self.assertLess(np.ptp(poses[:, [0, 5, 15]], axis=0).max(), 0.001)

    def test_curl_keeps_both_feet_off_the_floor(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "v-sit-and-curl")
        self.assertEqual(index(data)["v-sit-and-curl"][0]["prop"], "horns")
        self.assertGreater(poses[:, [5, 15], 1].min(), 0.16)
        self.assertGreater(poses[0, 9, 2] - poses[len(poses) // 2, 9, 2], 0.15)
        hold, _ = track(data, "boat-hold")
        self.assertGreater(hold[:, [5, 15], 1].min(), 0.2)
        self.assertLess(np.ptp(hold, axis=0).max(), 0.001)


class FloorRollTests(unittest.TestCase):
    def test_sprinter_drives_one_knee_and_the_opposite_arm_without_planting_the_long_leg(self):
        data = PACK.read_bytes()
        for mirror, lead, trailing in ((False, 13, 3), (True, 3, 13)):
            poses, step = track(data, "sprinter-abs", mirrored=mirror)
            top = poses[len(poses) // 2]
            self.assertGreater(poses[:, [5, 15], 1].min(), 0.13)
            self.assertGreater(np.linalg.norm(top[trailing] - top[trailing + 2]), 0.85)
            self.assertGreater(top[lead + 1, 1] - top[trailing + 1, 1], 0.29)
            self.assertGreater(top[trailing + 6, 2] - top[lead + 6, 2], 0.26)
            force, torque = ground_load(poses, step)
            pressure = -torque[:, 0] / force[:, 1]
            self.assertLess(pressure[0], -0.21)
            self.assertGreater(pressure[len(pressure) // 2], 0.09)
            self.assertLess(force[:, 1].max(), 20)

    def test_v_sit_holds_long_legs_level_with_the_head(self):
        poses, _ = track(PACK.read_bytes(), "v-sit")
        self.assertLess(np.ptp(poses[:, [1, 5, 15]], axis=0).max(), 0.001)
        self.assertGreater(poses[:, [5, 15], 1].min(), 0.68)
        self.assertLess(abs(poses[:, [5, 15], 1] - poses[:, 2:3, 1]).max(), 0.05)
        self.assertGreater(np.linalg.norm(poses[:, [5, 15]] - poses[:, [3, 13]], axis=2).min(), 0.85)

    def test_criss_cross_lowers_once_and_trades_the_top_ankle_at_the_two_teaching_stops(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "leg-raise-criss-cross")
        stops = index(data)["leg-raise-criss-cross"][0]["stops"]
        samples = poses[np.rint(np.array(stops[1:3]) * (len(poses) - 1)).astype(int)]
        self.assertGreater(poses[[0, -1], 5, 1].min(), 0.9)
        self.assertGreater((samples[:, 5, 0] - samples[:, 15, 0]).min(), 0.06)
        self.assertGreater(samples[0, 5, 1] - samples[0, 15, 1], 0.29)
        self.assertGreater(samples[1, 15, 1] - samples[1, 5, 1], 0.29)
        crossed = poses[:, 5, 0] > poses[:, 15, 0]
        self.assertEqual(np.count_nonzero(np.diff(crossed)), 4)
        self.assertLess(poses[crossed, 5, 1].max(), 0.55)

    def test_straight_leg_rises_to_the_bent_knee_and_returns_to_the_floor(self):
        poses, _ = track(PACK.read_bytes(), "straight-leg-raise")
        self.assertLess(np.ptp(poses[:, 14:17], axis=0).max(), 0.001)
        self.assertLess(poses[:, 15, 1].max(), 0.081)
        self.assertLess(poses[[0, -1], 5, 1].max(), 0.075)
        self.assertGreater(poses[:, 5, 1].max(), poses[0, 14, 1])
        self.assertLess(poses[:, 5, 1].max(), 0.56)
        self.assertGreater(np.linalg.norm(poses[:, 5] - poses[:, 3], axis=1).min(), 0.856)

    def test_weighted_flutter_holds_both_dumbbells_over_lifted_shoulders(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "weighted-crunch-flutter")
        self.assertEqual(index(data)["weighted-crunch-flutter"][0]["prop"], "pair")
        self.assertGreater(poses[:, [7, 17], 1].min(), 0.16)
        self.assertGreater(poses[:, [9, 19], 1].min(), 0.71)
        self.assertLess(np.ptp(poses[:, [10, 20]], axis=0).max(), 0.001)
        self.assertGreater(poses[0, 5, 1] - poses[0, 15, 1], 0.18)
        self.assertGreater(poses[-1, 15, 1] - poses[-1, 5, 1], 0.18)


class JackknifeTests(unittest.TestCase):
    def test_tuck_bends_the_knees_instead_of_raising_both_ankles(self):
        tuck, _ = track(PACK.read_bytes(), "jackknife")
        apex = tuck[len(tuck) // 2]
        self.assertGreater(apex[4, 1] - apex[5, 1], 0.18)
        self.assertGreater(apex[1, 1] - tuck[0, 1, 1], 0.3)

    def test_low_boat_starts_long_and_finishes_near_the_ankles(self):
        boat, _ = track(PACK.read_bytes(), "jackknife-to-low-boat")
        apex = boat[len(boat) // 2]
        self.assertLess(boat[0, 9, 1], 0.2)
        self.assertGreater(apex[5, 1], 0.85)
        self.assertLess(abs(apex[9, 1] - apex[5, 1]), 0.05)

    def test_calf_tap_closes_the_arms_below_the_ankles(self):
        tap, _ = track(PACK.read_bytes(), "v-sit-calf-tap-suitcase")
        apex = tap[len(tap) // 2]
        self.assertGreater(tap[0, 19, 0] - tap[0, 9, 0], 0.9)
        self.assertGreater(apex[5, 1] - apex[9, 1], 0.1)
        self.assertGreater(apex[9, 1] - apex[4, 1], 0.15)

    def test_pressure_transfers_from_back_to_seat_without_the_feet(self):
        data = PACK.read_bytes()
        for name in ("jackknife", "jackknife-to-low-boat", "v-sit-calf-tap-suitcase"):
            poses, step = track(data, name)
            self.assertGreater(poses[:, [5, 15], 1].min(), 0.15)
            force, torque = ground_load(poses, step)
            pressure = -torque[:, 0] / force[:, 1]
            self.assertLess(pressure[0], -0.2)
            seated = len(pressure) // 3
            self.assertGreater(pressure[seated:-seated].min(), 0.08)
            self.assertLess(np.ptp(pressure[seated:-seated]), 0.01)
            self.assertGreater(force[:, 1].min(), 6)
            self.assertLess(force[:, 1].max(), 22)


class MatCurlTests(unittest.TestCase):
    def test_knee_in_curl_leaves_floor_and_finishes_with_level_shins(self):
        poses, _ = track(PACK.read_bytes(), "knee-in-crunch")
        self.assertTrue(np.allclose(poses[0, [5, 15], 1], 0.08, atol=0.001))
        top = poses[len(poses) // 2]
        self.assertGreater(top[5, 1], 0.5)
        self.assertLess(abs(top[5, 1] - top[4, 1]), 0.02)
        self.assertGreater(top[1, 1] - poses[0, 1, 1], 0.045)

    def test_reaching_tuck_keeps_hands_outside_the_shins(self):
        poses, _ = track(PACK.read_bytes(), "knee-tuck")
        top = poses[len(poses) // 2]
        self.assertGreater(top[9, 2], top[4, 2])
        self.assertLess(top[9, 0], top[4, 0])
        self.assertGreater(top[19, 0], top[14, 0])
        self.assertGreater(poses[0, 5, 1] - top[5, 1], 0.21)

    def test_double_tuck_brings_the_ribs_and_knees_together_twice(self):
        poses, _ = track(PACK.read_bytes(), "tuck-crunch")
        distance = np.linalg.norm(poses[:, 1] - poses[:, 4], axis=1)
        self.assertEqual(np.count_nonzero(np.diff(distance < 0.45)), 4)
        self.assertGreater(poses[:, 5, 1].min(), 0.18)
        self.assertGreater(np.ptp(poses[:, 1, 1]), 0.035)

    def test_frog_tuck_spreads_knees_only_after_the_straight_leg_drop(self):
        data = PACK.read_bytes()
        frog, _ = track(data, "leg-lower-to-frog-tuck")
        low = frog[len(frog) // 4]
        open_hips = frog[3 * len(frog) // 4]
        self.assertLess(low[5, 1], 0.4)
        self.assertLess(low[14, 0] - low[4, 0], 0.24)
        self.assertGreater(open_hips[14, 0] - open_hips[4, 0], 0.8)
        self.assertLess(open_hips[15, 0] - open_hips[5, 0], 0.19)
        lift, _ = track(data, "leg-lift")
        self.assertGreater(lift[len(lift) // 2, 5, 1], 0.9)
        self.assertLess(lift[:, 14, 0].max(), 0.12)


class DiagonalCurlTests(unittest.TestCase):
    def test_figure_four_turns_only_for_the_oblique_version(self):
        data = PACK.read_bytes()
        for key, turns in [("figure-crunch", False), ("elbow-to-knee-crunch", True)]:
            poses, _ = track(data, key)
            self.assertLess(poses[:, 15, 0].max(), -0.14)
            offset = poses[:, 15] - poses[:, 4]
            self.assertLess(np.ptp(offset, axis=0).max(), 0.01)
            self.assertLess(np.ptp(poses[:, 5], axis=0).max(), 0.001)
            self.assertGreater(np.ptp(poses[:, 1, 1]), 0.06)
            self.assertEqual((poses[:, 7, 1] - poses[:, 17, 1]).max() > 0.12, turns)

    def test_extended_cross_keeps_the_other_heel_up(self):
        data = PACK.read_bytes()
        for key, raised in [("knee-twist-crunch", False), ("leg-extended-cross-crunch", True)]:
            poses, _ = track(data, key)
            gap = np.linalg.norm(poses[:, 8] - poses[:, 14], axis=1)
            self.assertLess(gap.min(), 0.16)
            self.assertGreater(gap.max(), 0.7)
            self.assertEqual(poses[:, 5, 1].min() > 0.2, raised)

    def test_starfish_closes_one_diagonal_and_keeps_the_other_open(self):
        star, _ = track(PACK.read_bytes(), "starfish-crunch")
        top = star[len(star) // 2]
        self.assertGreater(star[0, 15, 0] - star[0, 5, 0], 0.75)
        self.assertGreater(top[9, 0], 0)
        self.assertLess(np.linalg.norm(top[9] - top[15]), 0.3)
        self.assertGreater(np.linalg.norm(top[19] - top[5]), 1.7)

    def test_two_hand_reaches_aim_at_one_shin_or_stay_together(self):
        data = PACK.read_bytes()
        reach, _ = track(data, "leg-lift-crunch")
        top = reach[len(reach) // 2]
        self.assertGreater(top[15, 1], 0.90)
        self.assertLess(top[5, 1], 0.10)
        self.assertLess(np.linalg.norm(top[[9, 19]] - top[15], axis=1).max(), 0.4)
        prayer, _ = track(data, "prayer-crunch")
        self.assertLess(np.linalg.norm(prayer[:, 9] - prayer[:, 19], axis=1).max(), 0.08)
        self.assertLess(prayer[:, [5, 15], 1].max(), 0.1)


class WallSitTests(unittest.TestCase):
    def test_hold_keeps_both_shins_upright(self):
        hold, _ = track(PACK.read_bytes(), "wall-sit")
        self.assertLess(np.ptp(hold[:, :23], axis=0).max(), 0.001)
        self.assertLess(abs(hold[:, [4, 14], 2] - hold[:, [5, 15], 2]).max(), 0.01)
        self.assertLess(abs(hold[0, 4, 1] - hold[0, 3, 1]), 0.02)

    def test_wall_march_lifts_a_bent_knee(self):
        march, _ = track(PACK.read_bytes(), "wall-sit-with-leg-lift")
        self.assertGreater(march[:, 14, 1].max() - march[0, 14, 1], 0.11)
        self.assertLess(np.ptp(march[:, 15, 2]), 0.02)
        self.assertLess(np.ptp(march[:, 5], axis=0).max(), 0.001)

    def test_straighten_one_leg_at_a_time(self):
        data = PACK.read_bytes()
        for other_side, lifted, planted in [(False, 15, 5), (True, 5, 15)]:
            poses, _ = track(data, "wall-sit-with-leg-extension", mirrored=other_side)
            self.assertLess(np.ptp(poses[:, planted], axis=0).max(), 0.001)
            self.assertLess(poses[:, lifted, 2].min(), -0.50)
            self.assertGreater(poses[:, lifted, 1].max(), 0.51)

    def test_both_heels_rise_then_land_before_single_extension(self):
        reps, _ = track(PACK.read_bytes(), "wall-sit-and-calf-raise-alternating-leg-extension")
        rise, down, rep = np.split(reps, [int(len(reps) * 0.42), int(len(reps) * 0.47)])
        self.assertGreater(rise[:, [5, 15], 1].min(axis=1).max(), 0.14)
        self.assertLess(np.ptp(rise[:, [6, 16]], axis=0).max(), 0.001)
        self.assertLess(down[:, [5, 15], 1].max(), 0.081)
        self.assertLess(rep[:, 5, 1].max(), 0.081)
        self.assertLess(rep[:, 15, 2].min(), -0.50)


class WallReachTests(unittest.TestCase):
    def test_angel_opens_from_a_w_with_the_trunk_on_the_panel(self):
        poses, _ = track(PACK.read_bytes(), "wall-angel")
        self.assertLess(poses[0, 8, 1], poses[0, 7, 1] - 0.1)
        self.assertGreater(poses[:, 8, 1].max(), poses[0, 7, 1] + 0.23)
        self.assertLess(np.ptp(poses[:, :2], axis=0).max(), 0.001)
        self.assertGreater(poses[:, 0, 2].min(), 0.34)

    def test_slide_leans_in_over_staggered_feet_as_forearms_rise(self):
        poses, _ = track(PACK.read_bytes(), "wall-slide")
        self.assertGreater(np.ptp(poses[:, 1, 2]), 0.11)
        self.assertGreater(abs(poses[0, 5, 2] - poses[0, 15, 2]), 0.16)
        self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)
        for elbow in [8, 18]:
            self.assertGreater(poses[:, elbow, 1].max(), poses[0, elbow, 1] + 0.22)
            self.assertGreater(poses[:, elbow + 1, 1].min(), poses[0, elbow, 1] + 0.27)
            self.assertLess(np.ptp(poses[:, elbow, 2]), 0.01)


class SquatLoadTests(unittest.TestCase):
    def test_the_two_deadlift_stances_carry_the_plates_on_opposite_sides_of_the_knees(self):
        data = PACK.read_bytes()
        for key, outside, height in [("deadlift-squat", 1, 0.25), ("sumo-deadlift-squat", -1, 0.07)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                low = poses[np.argmin(poses[:, 0, 1])]
                for sign, hand in [(-1, 10), (1, 20)]:
                    self.assertGreater(sign * outside * (low[hand, 0] - low[hand - 6, 0]), 0.12)
                    self.assertAlmostEqual(low[hand, 1], height, delta=0.05)
                pressure = loaded_pressure(poses, step, mass=0.4, grips=(10, 20))
                self.assertLess(np.abs(pressure[:, 1] - 0.07).max(), 0.10)

    def test_plie_keeps_an_upright_chest_while_the_unloaded_squat_reaches_forward(self):
        data = PACK.read_bytes()
        plie, _ = track(data, "plie-squat")
        self.assertGreater(plie[:, 15, 0].min(), 0.30)
        self.assertLess((plie[:, 1, 2] - plie[:, 0, 2]).max(), 0.08)
        self.assertLess(plie[:, 20, 0].max(), 0.15)
        self.assertGreater(np.ptp(plie[:, 0, 1]), 0.22)
        poses, _ = track(data, "squat-and-stand")
        low = poses[np.argmin(poses[:, 0, 1])]
        self.assertGreater(low[20, 2] - low[17, 2], 0.60)
        self.assertLess(poses[0, 20, 1], poses[0, 13, 1])

    def test_stagger_plants_the_rear_toes_while_the_single_load_stays_level_on_two_heels(self):
        data = PACK.read_bytes()
        stagger, _ = track(data, "staggered-squat")
        self.assertGreater((stagger[:, 6, 2] - stagger[:, 16, 2]).min(), 0.25)
        self.assertGreater(stagger[:, 15, 1].min(), 0.15)
        self.assertLess(np.ptp(stagger[:, [5, 16]], axis=0).max(), 0.001)
        self.assertLess(knee_deviation(*stagger[:, 13:17].transpose(1, 0, 2)).max(), 0.01)
        uneven, _ = track(data, "uneven-squat")
        self.assertEqual(index(data)["uneven-squat"][0]["prop"], "single")
        self.assertLess(uneven[:, [5, 15], 1].max(), 0.081)
        self.assertAlmostEqual(np.ptp(uneven[:, 0, 1]), 0.185, delta=0.03)
        self.assertLess(np.abs(uneven[:, 7, 1] - uneven[:, 17, 1]).max(), 0.01)



class HingeTests(unittest.TestCase):
    def test_reverse_row_pulls_to_the_waist_with_palms_forward(self):
        poses, _ = track(PACK.read_bytes(), "reverse-row")
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.01)
        self.assertGreater(poses[:, 22, 0].min(), 0.95)
        self.assertLess(poses[:, 12, 0].max(), -0.95)
        self.assertGreater(np.ptp(poses[:, 20, 1]), 0.28)
        top = poses[np.argmax(poses[:, 20, 1])]
        self.assertLess(abs(top[20, 1] - top[0, 1]), 0.065)
        self.assertLess(top[18, 2] - top[17, 2], -0.25)

    def test_stiff_leg_keeps_a_small_knee_bend_through_the_hinge(self):
        poses, _ = track(PACK.read_bytes(), "stiff-leg-deadlift")
        span = np.linalg.norm(poses[:, 13] - poses[:, 15], axis=1)
        bend = 2 * np.degrees(np.arccos(span / 0.86))
        self.assertGreater(bend.min(), 9)
        self.assertLess(bend.max(), 17)
        self.assertLess(np.ptp(bend), 1)
        self.assertGreater(np.ptp(poses[:, 19, 1]), 0.44)

    def test_wide_row_changes_grip_and_elbow_path(self):
        data = PACK.read_bytes()
        for key, wide in [("romanian-deadlift-to-row", False), ("romanian-deadlift-to-bent-over-wide-row", True)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                height = poses[:, 19, 1] - poses[:, 17, 1]
                top = poses[np.argmax(height)]
                self.assertGreater(top[1, 2] - top[0, 2], 0.46)
                self.assertEqual(top[18, 0] > 0.43, wide)
                self.assertEqual(top[22, 0] < -0.9, wide)
                self.assertAlmostEqual(np.ptp(height), 0.29, delta=0.034)

    def test_three_distinct_pulls_before_standing(self):
        poses, _ = track(PACK.read_bytes(), "romanian-deadlift-to-pulse-row")
        high = poses[:, 19, 1] - poses[:, 17, 1] > -0.36
        self.assertEqual(np.count_nonzero(high[1:] & ~high[:-1]), 3)
        self.assertGreater((poses[high, 1, 2] - poses[high, 0, 2]).min(), 0.46)

    def test_press_before_or_after_hinge_stays_over_the_feet(self):
        data = PACK.read_bytes()
        for key, overhead in [("curl-and-press-plus-bent-over-row", 0.25), ("back-fly-curl-press", 0.75)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertAlmostEqual(np.argmax(poses[:, 20, 1]) * step, overhead * step * (len(poses) - 1), delta=0.08)
                self.assertGreater(poses[:, 20, 1].max(), 2.08)
                for mass in (0, 0.2, 0.4):
                    pressure = loaded_pressure(poses, step, grips=(10, 20), mass=mass)
                    self.assertLess(np.max(np.abs(pressure[:, 1] - 0.078)), 0.127)


class CuffTests(unittest.TestCase):
    def test_external_rotation_opens_the_hands_without_moving_the_elbows(self):
        data = PACK.read_bytes()
        for key, travel in [("rotator-cuff-exercise", 0), ("external-rotation-step", 0.47),
                            ("side-to-side-dumbbell-external-rotation-step", 0.394)]:
            poses, _ = track(data, key)
            span = poses[:, 20, 0] - poses[:, 10, 0]
            self.assertLess(max(span[0], span[-1]), 0.36)
            self.assertGreater(span[len(poses) // 2], 0.95)
            for side in (0, 10):
                upper = poses[:, 8 + side] - poses[:, 7 + side]
                self.assertLess(np.linalg.norm(upper + [0, 0.30, 0], axis=1).max(), 0.015)
                self.assertAlmostEqual(np.ptp(poses[:, 5 + side, 0]), travel, delta=0.014)
            self.assertGreater(poses[:, 20, 1].min(), poses[:, 18, 1].max())

    def test_curl_finishes_when_the_trailing_foot_comes_in(self):
        poses, _ = track(PACK.read_bytes(), "side-to-side-step-curl")
        width = poses[:, 15, 0] - poses[:, 5, 0]
        self.assertGreater(width.max(), 0.55)
        self.assertLess(max(width[0], width[-1]), 0.20)
        self.assertLess(poses[width > 0.56][:, [10, 20], 1].max(), 0.91)
        self.assertGreater(poses[[0, -1]][:, [10, 20], 1].min(), 1.4)

    def test_cuban_press_rows_before_rotating_then_reverses_on_return(self):
        poses, step = track(PACK.read_bytes(), "cuban-press")
        self.assertLess(poses[0, [10, 20], 1].max(), 0.92)
        self.assertGreater(poses[len(poses) // 2, [10, 20], 1].min(), 2.05)
        for side in (0, 10):
            level = np.abs(poses[:, 8 + side, 1] - poses[:, 7 + side, 1]) < 0.02
            height = poses[:, 9 + side, 1] - poses[:, 8 + side, 1]
            up, down = np.array_split(height[level], 2)
            self.assertGreater(min(len(up), len(down)), 1)
            self.assertLess(max(up[0], down[-1]), -0.24)
            self.assertGreater(min(up[-1], down[0]), 0.27)
        for mass in (0.05, 0.2):
            pressure = loaded_pressure(poses, step, mass=mass, grips=(10, 20))
            self.assertGreater(pressure[:, 1].min(), 0.03)
            self.assertLess(pressure[:, 1].max(), 0.21)


class ArmLiftTests(unittest.TestCase):
    def test_overhead_arcs_distinguish_two_hinges_and_a_raised_heel(self):
        for key, hinged, staggered in [
            ("around-the-world", False, False), ("world-fly", False, True),
            ("standing-dumbbell-around-the-world-fly", True, False), ("fly-around-the-world", True, False),
        ]:
            poses, _ = track(PACK.read_bytes(), key)
            quarters = poses[np.rint(np.linspace(0, len(poses) - 1, 5)).astype(int)]
            reach = quarters[:, 20, 0] - quarters[:, 10, 0]
            self.assertEqual((reach > 1.5).tolist(), [False, True, False, True, False], key)
            self.assertGreater(quarters[2, [10, 20], 1].min() - quarters[2, 2, 1], 0.35, key)
            hinge = quarters[:, 1, 2] - quarters[:, 0, 2]
            self.assertEqual((hinge > 0.4).tolist(), [False, hinged, False, hinged, False], key)
            self.assertEqual(np.all(poses[:, 15, 1] > poses[:, 5, 1] + 0.06), staggered, key)

    def test_only_the_alternating_fly_crosses_the_chest(self):
        data = PACK.read_bytes()
        both, _ = track(data, "standing-chest-fly")
        single, _ = track(data, "standing-dumbbell-chest-fly")
        for hand in (10, 20):
            self.assertGreater(np.ptp(both[:, hand, 1]), 0.49)
        self.assertLess(np.ptp(single[:, 10, 1]), 0.001)
        self.assertLess(single[:, 20, 0].min(), -0.10)
        self.assertGreater(single[:, 20, 2].max() - single[0, 20, 2], 0.25)

    def test_neutral_press_keeps_both_handles_pointing_fore_and_aft(self):
        poses, _ = track(PACK.read_bytes(), "neutral-shoulder-press-sets")
        self.assertGreater(np.abs(poses[:, [12, 22], 2]).min(), 0.90)
        self.assertGreater(np.ptp(poses[:, [10, 20], 1], axis=0).min(), 0.5)

    def test_two_presses_then_two_extensions_on_one_handle(self):
        poses, step = track(PACK.read_bytes(), "shoulder-press-plus-overhead-triceps-extension")
        self.assertTrue(np.allclose(poses[:, 20] - poses[:, 10], [0.122, 0, 0], atol=0.001))
        low = poses[:, 23, 1] < poses[:, 2, 1] + 0.02
        front = poses[1:][low[1:] & ~low[:-1]]
        self.assertEqual((front[:, 23, 2] > front[:, 2, 2]).tolist(), [True, True, False, False])
        for mass in (0, 0.2, 0.4):
            pressure = loaded_pressure(poses, step, mass=mass)
            self.assertLess(np.max(np.abs(pressure[:, 1] - 0.077)), 0.13)

    def test_wide_curl_then_neutral_without_rocking(self):
        poses, step = track(PACK.read_bytes(), "biceps-curl-combination")
        wide, hammer = np.array_split(poses, 2)
        self.assertGreater(wide[:, 20, 0].max(), 0.41)
        self.assertLess(np.ptp(hammer[:, 20, 0]), 0.01)
        for rep in (wide, hammer):
            self.assertGreater(np.ptp(rep[:, 20, 1]), 0.6)
        for mass in (0, 0.2, 0.4):
            pressure = loaded_pressure(poses, step, grips=(10, 20), mass=mass)
            self.assertLess(np.max(np.abs(pressure[:, 1] - 0.077)), 0.13)

    def test_circle_reverses_the_arc_on_the_second_curl(self):
        poses, _ = track(PACK.read_bytes(), "in-and-out-circle-curl")
        hand = poses[:, 20]
        low = hand[:, 1] < 1.13
        crossings = np.flatnonzero(low[1:] != low[:-1])
        self.assertEqual((hand[crossings, 0] > 0.43).tolist(), [False, True, True, False])

    def test_kickback_extends_both_arms_from_fixed_elbows(self):
        poses, _ = track(PACK.read_bytes(), "dumbbell-triceps-kickback")
        for elbow in (8, 18):
            self.assertLess(np.ptp(poses[:, elbow, 1]), 0.001)
            hand = poses[:, elbow + 2] - poses[:, elbow]
            self.assertLess(hand[0, 1], -0.32)
            self.assertLess(np.min(hand[:, 2]), -0.33)


class BracedLiftTests(unittest.TestCase):
    def test_curls_keep_upper_arm_against_the_inside_of_the_lead_thigh(self):
        data = PACK.read_bytes()
        for key, wide in [("concentration-curl", False), ("concentrated-bicep-curl", True)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                thigh = poses[:, 14] + 0.15 * (poses[:, 13] - poses[:, 14])
                triceps = poses[:, 18] + 0.32 * (poses[:, 17] - poses[:, 18])
                self.assertLess(np.linalg.norm(triceps - thigh, axis=1).max(), 0.125)
                self.assertGreater(np.ptp(poses[:, 20, 1]), 0.48)
                self.assertLess(np.max(poses[:, 4, 1]), 0.062)
                self.assertEqual(poses[0, 14, 0] - poses[0, 13, 0] > 0.065, wide)

    def test_press_from_grounded_knee_opposite_forward_foot(self):
        poses, _ = track(PACK.read_bytes(), "kneeling-shoulder-press")
        self.assertLess(np.max(poses[:, 14, 1]), 0.062)
        self.assertGreater(poses[:, 4, 1].min(), 0.45)
        self.assertLess(np.ptp(poses[:, 10, 1]), 0.001)
        self.assertGreater(np.ptp(poses[:, 18, 1]), 0.45)

    def test_seated_extension_keeps_a_fixed_elbow_and_clears_the_head(self):
        poses, _ = track(PACK.read_bytes(), "dumbbell-triceps-extension")
        self.assertGreater((poses[:, 18, 1] - poses[:, 2, 1]).min(), 0.06)
        self.assertLess(np.ptp(poses[:, 18, 1]), 0.001)
        self.assertLess((poses[:, 20, 2] - poses[:, 2, 2]).min(), -0.2)
        self.assertGreater(np.ptp(poses[:, 20, 1]), 0.5)


class KneelingLiftTests(unittest.TestCase):
    def test_snatch_leads_with_elbows_and_descends_as_a_shoulder_press(self):
        poses, step = track(PACK.read_bytes(), "kneeling-dual-snatch")
        self.assertLess(poses[:, [4, 14], 1].max(), 0.064)
        self.assertGreater(np.ptp(poses[:, 0, 2]), 0.2)
        for hand in (10, 20):
            elbow = poses[:, hand - 2, 1]
            height = poses[:, hand, 1]
            pull = np.argmax(height > poses[:, 1, 1] - 0.2)
            shoulder = len(poses) - 1 - np.argmax(height[::-1] > poses[::-1, 1, 1])
            self.assertGreater(elbow[pull] - height[pull], 0.09)
            self.assertGreater(height[shoulder] - elbow[shoulder], 0.24)
            self.assertGreater(poses[:, hand, 1].max(), 1.65)
        for mass in (0, 0.2, 0.4):
            pressure = loaded_pressure(poses, step, mass=mass, grips=(10, 20))
            self.assertLess(pressure[:, 1].max(), -0.025)
            self.assertGreater(pressure[:, 1].min(), -0.48)

    def test_kneeling_chop_passes_over_the_lead_leg_with_fixed_hips(self):
        poses, _ = track(PACK.read_bytes(), "kneeling-wood-chop")
        self.assertLess(np.ptp(poses[:, [3, 13]], axis=0).max(), 0.001)
        self.assertGreater(poses[0, 14, 1] - poses[0, 4, 1], 0.4)
        weight = poses[:, 23]
        self.assertLess(weight[0, 0], -0.17)
        self.assertGreater(weight[weight[:, 1].argmax(), 0], 0.13)

    def test_other_hand_stays_low_in_the_row_and_racked_in_the_press(self):
        data = PACK.read_bytes()
        for key, height in [("kneeling-bent-over-alternating-row", 0.14),
                            ("kneeling-rack-single-arm-press", 1.07)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                np.testing.assert_allclose(poses[:, 10, 1], height, atol=0.01)
                self.assertGreater(np.ptp(poses[:, 20, 1]), 0.25)
                self.assertLess(poses[:, [4, 14], 1].max(), 0.064)


class LoopBandTests(unittest.TestCase):
    def test_bridge_opens_at_the_top_but_pulses_stay_high(self):
        data = PACK.read_bytes()
        bridge, _ = track(data, "glute-bridge-abduction")
        opening = bridge[:, 14, 0] - bridge[:, 4, 0]
        self.assertGreater(np.ptp(opening), 0.16)
        self.assertGreater(bridge[opening.argmax(), 0, 1], 0.32)
        self.assertLess(bridge[:, 0, 1].min(), 0.12)
        pulse, _ = track(data, "glute-bridge-hip-thrust-pulse")
        self.assertGreater(pulse[:, 0, 1].min(), 0.25)
        self.assertGreater(np.ptp(pulse[:, 0, 1]), 0.05)
        self.assertLess(np.ptp(pulse[:, 14, 0]), 0.01)

    def test_feet_open_after_both_legs_lower(self):
        poses, _ = track(PACK.read_bytes(), "double-leg-lower-with-abduction")
        width = poses[:, 15, 0] - poses[:, 5, 0]
        self.assertGreater(width.max(), 0.60)
        self.assertLess(poses[width > 0.45, 5, 1].max(), 0.49)
        np.testing.assert_allclose(poses[:, 5, 1], poses[:, 15, 1], atol=0.001)
        self.assertGreater(poses[0, 5, 1], 0.90)

    def test_two_walk_steps_and_one_squat_each_way(self):
        data = PACK.read_bytes()
        walk, _ = track(data, "lateral-band-walk")
        squat, _ = track(data, "squat-with-lateral-walk")
        # The follow foot recovers the same gap after each side step.
        for clip, count in [(walk, 2), (squat, 1)]:
            for toe in (6, 16):
                off = clip[:, toe, 1] > 0.05
                self.assertEqual(np.count_nonzero(off[1:] & ~off[:-1]), count)
            np.testing.assert_allclose(clip[0, 15, 0] - clip[0, 5, 0], clip[-1, 15, 0] - clip[-1, 5, 0])
        self.assertLess(np.ptp(walk[:, 0, 1]), 0.04)
        self.assertGreater(np.ptp(squat[:, 0, 1]), 0.16)

    def test_kickback_balances_on_a_single_planted_foot(self):
        poses, step = track(PACK.read_bytes(), "glute-kickback")
        self.assertGreater(np.ptp(poses[:, 5, 2]), 0.34)
        self.assertGreater(poses[:, 6, 1].min(), 0.04)
        self.assertLess(np.ptp(poses[:, 15], axis=0).max(), 0.001)
        pressure = loaded_pressure(poses, step, mass=0)
        self.assertLess(np.abs(pressure[:, 0] - poses[1:-1, 15, 0]).max(), 0.03)


class BarbellTests(unittest.TestCase):
    def test_floor_pull_rises_past_the_knees_with_the_weight_over_the_shoes(self):
        poses, step = track(PACK.read_bytes(), "barbell-deadlift")
        bar = poses[:, 23]
        self.assertAlmostEqual(bar[0, 1], 0.225, delta=0.001)
        self.assertGreater(bar[:, 1].max(), 0.8)
        self.assertLess(np.ptp(bar[:, 2]), 0.035)
        passing = np.abs(bar[:, 1] - poses[:, 4, 1]) < 0.05
        self.assertGreater((bar[passing, 2] - poses[passing, 4, 2]).min(), 0.075)
        speed = np.diff(bar[:, 1]) / step
        self.assertAlmostEqual(np.mean(speed[speed > 0.02]), 0.48, delta=0.08)
        pressure = loaded_pressure(poses, step, mass=0.50)
        self.assertGreater(pressure[:, 1].min(), -0.045)
        self.assertLess(pressure[:, 1].max(), 0.18)

    def test_supported_presses_stop_at_the_chest_or_the_floor(self):
        data = PACK.read_bytes()
        bench, _ = track(data, "bench-press")
        low = bench[bench[:, 23, 1].argmin()]
        self.assertLess(low[8, 1], low[1, 1] - 0.15)
        self.assertGreater(low[23, 2] - bench[0, 23, 2], 0.08)
        bridge, _ = track(data, "decline-chest-press")
        self.assertGreater(bridge[:, 0, 1].min(), 0.30)
        self.assertAlmostEqual(bridge[:, 8, 1].min(), 0.045, delta=0.006)

    def test_the_joint_driving_the_bar_is_specific_to_the_lift(self):
        data = PACK.read_bytes()
        row, _ = track(data, "barbell-row")
        self.assertGreater(np.ptp(row[:, 23, 1]), 0.38)
        self.assertLess(np.ptp(row[:, 1], axis=0).max(), 0.003)
        shrug, _ = track(data, "shrug")
        self.assertGreater(np.ptp(shrug[:, 7, 1]), 0.05)
        self.assertLess(np.ptp(shrug[:, 7, 1] - shrug[:, 23, 1]), 0.01)
        curl, _ = track(data, "wrist-curl")
        self.assertLess(np.ptp(curl[:, 8:10], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(curl[:, 23, 1]), 0.06)


class RackedBarbellTests(unittest.TestCase):
    def test_back_squat_keeps_both_hands_on_one_dumbbell_for_one_full_rep(self):
        poses, step = track(PACK.read_bytes(), "back-squat")
        self.assertTrue(np.all(poses[:, 23, 2] < poses[:, 1, 2]))
        grips = poses[:, [10, 20]]
        self.assertLess(np.linalg.norm(grips.mean(axis=1) - poses[:, 23], axis=1).max(), 0.001)
        self.assertLess(np.linalg.norm(grips[:, 0] - grips[:, 1], axis=1).max(), 0.20)
        self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
        hips = poses[:, 0, 1]
        bottom = hips.argmin()
        self.assertAlmostEqual(hips[bottom], poses[bottom, 4, 1], delta=0.02)
        self.assertGreater(hips[0] - hips[bottom], 0.29)
        self.assertLessEqual(np.diff(hips[:bottom + 1]).max(), 0)
        self.assertGreaterEqual(np.diff(hips[bottom:]).min(), 0)
        pressure = loaded_pressure(poses, step, mass=0.15)
        self.assertTrue(np.all((0 < pressure[:, 1]) & (pressure[:, 1] < 0.12)))

    def test_quarter_rep_reverses_below_parallel_before_full_ascent(self):
        poses, step = track(PACK.read_bytes(), "barbell-back-squat")
        self.assertTrue(np.all(poses[:, 23, 2] < poses[:, 1, 2]))
        below = poses[:, 0, 1] - poses[:, 4, 1]
        deep = np.flatnonzero(below < -0.065)
        self.assertGreater(len(deep), 1)
        partial = below[deep[0]:deep[-1]].max()
        self.assertLess(partial, 0)
        self.assertGreater(partial, -0.03)
        speed = np.diff(poses[deep[-1]:, 23, 1]) / step
        self.assertAlmostEqual(speed[speed > 0.02].mean(), 0.604, delta=0.08)

    def test_front_squat_stays_on_the_shoulders_with_elbows_forward(self):
        poses, step = track(PACK.read_bytes(), "barbell-front-squat")
        self.assertGreater((poses[:, 8, 2] - poses[:, 7, 2]).min(), 0.24)
        self.assertLess((poses[:, 0, 1] - poses[:, 4, 1]).min(), -0.02)
        self.assertLess(np.ptp(poses[:, 23, 2]), 0.05)
        pressure = loaded_pressure(poses, step, mass=0.55)
        self.assertGreater(pressure[:, 1].min(), 0)
        self.assertLess(pressure[:, 1].max(), 0.12)

    def test_reverse_lunge_supports_the_load_on_the_forward_foot(self):
        poses, step = track(PACK.read_bytes(), "barbell-reverse-lunge")
        self.assertLess(poses[:, 15, 2].min(), -0.70)
        self.assertLess(poses[:, 14, 1].min(), 0.13)
        swing = poses[1:-1, 16, 1] > 0.045
        pressure = loaded_pressure(poses, step, mass=0.40)[swing]
        self.assertGreater(pressure[:, 1].min(), -0.05)
        self.assertLess(pressure[:, 1].max(), 0.18)
        self.assertLess(np.max(np.abs(pressure[:, 0] - poses[0, 5, 0])), 0.035)


class BarPressTests(unittest.TestCase):
    def test_strict_press_starts_at_the_chest_and_lowers_under_control(self):
        poses, step = track(PACK.read_bytes(), "overhead-press")
        self.assertGreater(poses[0, 15, 0], 0.14)
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.005)
        height = poses[:, 23, 1] - poses[:, 17, 1]
        self.assertLess(height.min(), 0.08)
        self.assertGreater(height.max(), 0.62)
        speed = np.diff(poses[:, 23, 1]) / step
        self.assertAlmostEqual(speed[speed > 0.005].mean(), 0.37, delta=0.07)
        self.assertAlmostEqual(speed[speed < -0.005].mean(), -0.23, delta=0.06)

    def test_military_press_uses_a_close_stance_without_a_dip(self):
        poses, _ = track(PACK.read_bytes(), "military-press")
        self.assertLess(poses[0, 15, 0] - poses[0, 5, 0], 0.25)
        self.assertGreater(poses[0, 20, 0] - poses[0, 10, 0], 0.70)
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.005)
        self.assertGreater(poses[:, 23, 1].max() - poses[0, 23, 1], 0.55)

    def test_push_press_has_one_dip_and_a_supported_drive(self):
        poses, step = track(PACK.read_bytes(), "barbell-push-press")
        bottom = poses[:, 0, 1].argmin()
        self.assertAlmostEqual(bottom * step, 0.53, delta=0.08)
        self.assertAlmostEqual(poses[0, 0, 1] - poses[bottom, 0, 1], 0.20, delta=0.04)
        self.assertLess(poses[bottom, 23, 1] - poses[bottom, 17, 1], 0.08)
        self.assertGreater(np.diff(poses[:, 23, 1]).max() / step, 1.45)
        heels_up = poses[1:-1, 5, 1] > 0.085
        self.assertGreater(heels_up.sum() * step, 0.20)
        catch = poses[:, 23, 1] > poses[:, 2, 1]
        self.assertGreater(np.linalg.norm(poses[catch, 13] - poses[catch, 15], axis=1).min(), 0.85)
        for mass in (0, 0.4, 0.8):
            support = loaded_pressure(poses, step, mass=mass)[heels_up, 1]
            self.assertGreater(support.min(), 0.125)
            self.assertLess(support.max(), 0.20)
        force, _ = ground_load(poses, step, mass=0.8)
        self.assertGreater(force[:, 1].min(), 0)
        self.assertAlmostEqual(force[:, 1].max() / 1.8, 18.6, delta=2)


class HangCleanTests(unittest.TestCase):
    def test_legs_drive_before_turnover_and_front_rack(self):
        from momentum import center_of_mass

        poses, step = track(PACK.read_bytes(), "hang-clean")
        bar = poses[:, 23, 1]
        dip = bar.argmin()
        self.assertAlmostEqual(bar[dip] - poses[dip, 14, 1], 0.13, delta=0.04)
        extension = poses[:, 0, 1].argmax()
        self.assertGreater(extension, dip)
        long_arm = np.linalg.norm(poses[:dip, 17] - poses[:dip, 19], axis=1)
        self.assertGreater(long_arm.min(), 0.57)
        self.assertGreater(np.linalg.norm(poses[extension, 13] - poses[extension, 15]), 0.85)
        self.assertAlmostEqual(np.diff(bar).max() / step, 2.28, delta=0.15)
        combined = (center_of_mass(poses)[:, 1] + 0.5 * bar) / 1.5
        self.assertAlmostEqual(np.diff(combined).max() / step, 1.39, delta=0.16)
        rack = poses[:, 18, 2] - poses[:, 17, 2] > 0.28
        self.assertGreater(np.flatnonzero(rack)[0], extension)
        self.assertGreater(np.ptp(poses[rack, 0, 1]), 0.12)
        self.assertLess(abs(bar[rack] - poses[rack, 17, 1] - 0.09).max(), 0.025)
        heels_up = poses[1:-1, 5, 1] > 0.085
        pressure = loaded_pressure(poses, step, mass=0.5)[heels_up, 1]
        self.assertGreater(pressure.min(), 0.12)
        self.assertLess(pressure.max(), 0.20)


class BandedLegTests(unittest.TestCase):
    def test_butterfly_keeps_outside_edges_down_and_knees_wide(self):
        poses, _ = track(PACK.read_bytes(), "butterfly-bridge")
        self.assertGreater(np.ptp(poses[:, 0, 1]), 0.19)
        self.assertGreater((poses[:, 14, 0] - poses[:, 4, 0]).min(), 0.56)
        self.assertLess((poses[:, 16, 0] - poses[:, 6, 0]).max(), 0.12)
        self.assertLess(poses[:, [5, 15], 1].max(), 0.07)

    def test_kick_extends_from_the_forearms_without_lifting_the_other_knee(self):
        poses, _ = track(PACK.read_bytes(), "hip-extension")
        self.assertLess(poses[:, [8, 18], 1].max(), 0.05)
        self.assertLess(poses[:, 4, 1].max(), 0.065)
        heel = poses[poses[:, 15, 1].argmax()]
        self.assertGreater(heel[13, 2] - heel[15, 2], 0.845)
        self.assertAlmostEqual(heel[15, 1], heel[13, 1], delta=0.025)

    def test_bent_knee_sweeps_a_circle_in_both_directions(self):
        poses, _ = track(PACK.read_bytes(), "fire-hydrant-circle")
        self.assertLess(np.linalg.norm(poses[:, 13] - poses[:, 15], axis=1).max(), 0.61)
        self.assertLess(poses[:, 4, 1].max(), 0.065)
        # Signed area separates a circle from an out-and-back reach.
        x, z = poses[:, 14, 0], poses[:, 14, 2]
        area = (x[:-1] + x[1:]) * np.diff(z) / 2
        self.assertGreater(area[:len(area) // 2].sum(), 0.02)
        self.assertLess(area[len(area) // 2:].sum(), -0.02)

    def test_calf_raise_follows_flat_footed_squat(self):
        poses, step = track(PACK.read_bytes(), "squat-with-calf-raise")
        raised = poses[1:-1, 5, 1] > 0.09
        self.assertGreater(poses[:, 5, 1].max(), 0.125)
        self.assertLess(poses[:, 0, 1].min(), 0.62)
        self.assertGreater(poses[1:-1, 0, 1][raised].min(), 0.925)
        self.assertGreater(poses[:, 5, 1].argmax(), poses[:, 0, 1].argmin())
        np.testing.assert_allclose(loaded_pressure(poses, step, mass=0)[raised, 1], 0.16, atol=0.01)


class BandPositionTests(unittest.TestCase):
    def test_pulse_spreads_both_raised_legs_without_lowering_them(self):
        poses, _ = track(PACK.read_bytes(), "abductor-pulse")
        self.assertGreater(poses[:, [5, 15], 1].min(), 0.84)
        width = poses[:, 15, 0] - poses[:, 5, 0]
        self.assertGreater(np.ptp(width), 0.30)
        self.assertGreater(width[width.size // 2], width[0] + 0.30)

    def test_abduction_follows_the_squat_on_a_single_support(self):
        poses, _ = track(PACK.read_bytes(), "squat-to-leg-abduction")
        self.assertLess(poses[:, 0, 1].min(), 0.64)
        self.assertLess(poses[:, 0, 1].argmin(), poses[:, 5, 1].argmax())
        self.assertGreater(poses[poses[:, 5, 1].argmax(), 0, 1], 0.9)
        self.assertGreater(poses[:, 15, 0].max() - poses[:, 5, 0].min(), 0.64)
        np.testing.assert_allclose(poses[:, 15, 1], 0.08, atol=0.001)

    def test_tap_reverses_legs_while_forearms_stay_crossed(self):
        poses, _ = track(PACK.read_bytes(), "side-tap")
        self.assertGreater((poses[:, 9, 0] - poses[:, 19, 0]).min(), 0.1)
        self.assertGreater((poses[:, 19, 1] - poses[:, 9, 1]).min(), 0.07)
        for start, index in [(1, 5), (3, 15)]:
            peak = poses[len(poses) * start // 4]
            self.assertGreater(peak[index, 1], 0.18)
            self.assertGreater(abs(peak[index, 0]), 0.42)

    def test_low_step_stays_bent_and_ankle_walk_takes_two_steps(self):
        for key, steps in [("lateral-walk", 1), ("banded-lateral-walk", 2)]:
            poses, _ = track(PACK.read_bytes(), key)
            for toe in (6, 16):
                lifted = poses[:, toe, 1] > 0.05
                self.assertEqual(np.count_nonzero(lifted[1:] & ~lifted[:-1]), steps)
            self.assertGreater((poses[:, 15, 0] - poses[:, 5, 0]).min(), 0.3)
        low, _ = track(PACK.read_bytes(), "lateral-walk")
        self.assertLess(low[:, 0, 1].max(), 0.81)


class PalmStrapTests(unittest.TestCase):
    def test_bicycle_keeps_the_shoulders_up_while_the_legs_trade_places(self):
        poses, _ = track(PACK.read_bytes(), "bicycle-legs")
        self.assertGreater(poses[:, 1, 1].min(), 0.18)
        self.assertLess(np.ptp(poses[:, 9, 1]), 0.005)
        spread = poses[:, 5, 2] - poses[:, 15, 2]
        self.assertGreater(np.abs(spread[[0, -1]]).min(), 0.50)
        self.assertLess(spread[0] * spread[-1], 0)

    def test_teaser_lifts_one_leg_first_then_holds_both_shins_level(self):
        data = PACK.read_bytes()
        for mirror, first, last in [(False, 5, 15), (True, 15, 5)]:
            poses, _ = track(data, "teaser", mirrored=mirror)
            quarter = poses[len(poses) // 4]
            self.assertGreater(quarter[first, 1] - quarter[last, 1], 0.35)
            hold = poses[round(0.45 * len(poses)):round(0.55 * len(poses))]
            self.assertGreater(hold[:, [5, 15], 1].min(), 0.45)
            self.assertLess(np.abs(hold[:, [4, 14], 1] - hold[:, [5, 15], 1]).max(), 0.04)
            self.assertLess(poses[-1, [5, 15], 1].max(), 0.1)

    def test_rows_pull_before_the_shoulder_turn_and_keep_the_legs_still(self):
        data = PACK.read_bytes()
        for key, height in [("seated-row-to-rotation", 0.093), ("teaser-row-to-rotation", 0.49)]:
            poses, _ = track(data, key)
            self.assertLess(np.abs(poses[:, [5, 15], 1] - height).max(), 0.01)
            self.assertLess(np.ptp(poses[:, [4, 14]], axis=0).max(), 0.002)
            row = poses[len(poses) // 4]
            self.assertLess(np.linalg.norm(row[9] - row[7]), 0.39)
            self.assertLess(abs(row[7, 2] - row[17, 2]), 0.01)
            reach = poses[round(0.56 * len(poses))]
            self.assertGreater(reach[17, 2] - reach[7, 2], 0.19)
            self.assertGreater(reach[7, 0] - reach[9, 0], 0.51)

    def test_rollback_stays_seated_and_roll_up_reaches_over_long_legs(self):
        data = PACK.read_bytes()
        back, _ = track(data, "seated-rollback")
        self.assertGreater(back[:, 2, 1].min(), 0.73)
        self.assertGreater(back[0, 1, 2] - back[len(back) // 2, 1, 2], 0.22)
        self.assertLess(np.ptp(back[:, [5, 15]], axis=0).max(), 0.002)
        up, _ = track(data, "pilates-roll-up")
        self.assertLess(up[0, 2, 1], 0.13)
        self.assertGreater(np.linalg.norm(up[:, 5] - up[:, 3], axis=1).min(), 0.85)
        self.assertGreater(up[:, 2, 1].max(), 0.79)
        bow = up[len(up) // 2]
        self.assertGreater(bow[10, 2], bow[5, 2])
        self.assertLess(bow[10, 1], 0.24)


class PilatesStrapTests(unittest.TestCase):
    def test_bridge_keeps_the_palms_down_and_heels_close(self):
        poses, _ = track(PACK.read_bytes(), "bridge")
        self.assertGreater(np.ptp(poses[:, 0, 1]), 0.22)
        self.assertLess(poses[:, [9, 19], 1].max(), 0.05)
        self.assertLess(poses[:, [5, 15], 2].max(), 0.55)

    def test_crisscross_turns_the_upper_shoulder_towards_the_drawn_knee(self):
        data = PACK.read_bytes()
        for mirror, raised, low in [(False, 0, 10), (True, 10, 0)]:
            poses, _ = track(data, "pilates-crisscross", mirrored=mirror)
            top = poses[len(poses) // 2]
            self.assertGreater(top[7 + raised, 1] - top[7 + low, 1], 0.15)
            self.assertGreater(top[5 + raised, 2] - top[5 + low, 2], 0.36)
            self.assertLess(np.linalg.norm(top[8 + raised] - top[4 + low]), 0.36)

    def test_double_crunch_draws_both_heels_smoothly_as_the_head_rises(self):
        poses, dt = track(PACK.read_bytes(), "suspension-double-leg-crunch")
        peak = poses[:, 2, 1].argmax()
        self.assertGreater(poses[peak, 2, 1] - poses[0, 2, 1], 0.15)
        ankles = poses[:, [5, 15]]
        self.assertGreater((ankles[0, :, 2] - ankles[peak, :, 2]).min(), 0.14)
        acceleration = np.diff(ankles, n=2, axis=0) / dt**2
        self.assertLess(np.linalg.norm(acceleration, axis=-1).max(), 2)

    def test_imprint_rolls_the_pelvis_without_lifting_the_head_or_dropping_the_heels(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "imprinted-spine")
        self.assertLess(np.ptp(poses[:, 2, 1]), 0.001)
        self.assertGreater(poses[:, [5, 15], 1].min(), 0.65)
        entry, _ = index(data)["imprinted-spine"]
        self.assertIn("spineBend", entry)
        bend = entry["spineBend"]
        self.assertLess(bend[0], -0.1)
        self.assertGreater(bend[len(bend) // 2], 0.08)

    def test_fold_lets_the_head_hang_below_the_arms_with_both_feet_planted(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "forward-fold")
        bottom = poses[poses[:, 2, 1].argmin()]
        self.assertGreater(bottom[0, 1] - bottom[2, 1], 0.34)
        self.assertGreater(bottom[[10, 20], 1].min() - bottom[2, 1], 0.22)
        self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)


class HeelCradleTests(unittest.TestCase):
    def test_one_heel_moves_while_the_pelvis_stays_up(self):
        data = PACK.read_bytes()
        for mirrored, pulled, planted in [(False, 5, 15), (True, 15, 5)]:
            poses, _ = track(data, "glute-bridge-with-hamstring-curl", mirrored=mirrored)
            self.assertGreater(np.ptp(poses[:, pulled, 2]), 0.16)
            self.assertLess(np.ptp(poses[:, planted, 2]), 0.01)
            self.assertGreater(poses[:, 0, 1].min(), 0.18)

    def test_hips_rise_before_the_curl_but_stay_low_in_the_supported_version(self):
        data = PACK.read_bytes()
        full, _ = track(data, "hamstring-curl")
        start, raised, curled = full[[0, len(full) // 5, len(full) // 2]]
        self.assertGreater(raised[0, 1] - start[0, 1], 0.09)
        self.assertLess(abs(raised[5, 2] - start[5, 2]), 0.02)
        self.assertGreater(raised[5, 2] - curled[5, 2], 0.29)
        low, _ = track(data, "suspension-hamstring-curl")
        self.assertLess(low[:, 0, 1].max(), 0.115)
        self.assertGreater(np.ptp(low[:, 5, 2]), 0.2)

    def test_opening_the_legs_follows_the_lift_or_the_curl(self):
        data = PACK.read_bytes()
        inward, _ = track(data, "glute-bridge-to-hip-adduction")
        outward, _ = track(data, "straight-leg-glute-bridge-to-hip-abduction")
        for poses in [inward, outward]:
            self.assertGreater(np.ptp(poses[:, 15, 0] - poses[:, 5, 0]), 0.38)
        self.assertLess(inward[len(inward) // 2, 15, 0], inward[0, 15, 0] - 0.19)
        self.assertGreater(outward[len(outward) // 2, 15, 0], outward[0, 15, 0] + 0.19)
        combo, _ = track(data, "hamstring-curl-with-leg-abduction")
        self.assertLess(combo[:, 5, 2].argmin(), combo[:, 15, 0].argmax())
        self.assertGreater(combo[combo[:, 15, 0].argmax(), 5, 2], 0.77)

    def test_arms_reach_up_and_shoulders_settle_before_hip_press(self):
        poses, _ = track(PACK.read_bytes(), "trx-crunch-to-hip-press")
        self.assertGreater(poses[:, [9, 19], 1].min(), 0.65)
        self.assertGreater(poses[len(poses) // 4, 1, 1], 0.19)
        self.assertLess(poses[len(poses) // 2, 1, 1], 0.13)
        self.assertLess(poses[:len(poses) // 2, 0, 1].max(), 0.14)
        self.assertGreater(poses[len(poses) * 3 // 4, 0, 1], 0.33)


class SuspendedPlankTests(unittest.TestCase):
    def test_press_up_lowers_the_chest_without_tucking_the_suspended_feet(self):
        poses, _ = track(PACK.read_bytes(), "press-up")
        self.assertLess(np.ptp(poses[:, [9, 19]], axis=0).max(), 0.001)
        self.assertGreater(poses[:, [6, 16], 1].min(), 0.19)
        self.assertGreater(np.ptp(poses[:, 1, 1]), 0.40)
        legs = poses[:, [5, 15]] - poses[:, [3, 13]]
        self.assertGreater(np.linalg.norm(legs, axis=2).min(), 0.85)

    def test_body_saw_glides_back_over_planted_forearms(self):
        data = PACK.read_bytes()
        saw, _ = track(data, "suspension-body-saw")
        hold, _ = track(data, "trx-forearm-plank")
        for poses in [saw, hold]:
            self.assertLess(np.ptp(poses[:, [8, 9, 18, 19]], axis=0).max(), 0.001)
            self.assertLess(poses[:, 8, 1].max(), 0.05)
        self.assertLess(np.ptp(hold[:, 1, 2]), 0.01)
        self.assertGreater(saw[0, 1, 2] - saw[len(saw) // 2, 1, 2], 0.14)

    def test_three_knee_drives_reset_between_center_and_both_diagonals(self):
        poses, _ = track(PACK.read_bytes(), "trx-twist-to-crunch")
        knees = poses[:, [4, 14]].mean(axis=1)
        peaks = knees[np.rint((len(knees) - 1) * np.array([1, 3, 5]) / 6).astype(int)]
        self.assertGreater(peaks[:, 2].min(), 0)
        self.assertLess(abs(peaks[0, 0]), 0.01)
        self.assertGreater(peaks[1, 0], 0.19)
        self.assertLess(peaks[2, 0], -0.19)
        self.assertLess(knees[[len(knees) // 3, 2 * len(knees) // 3], 2].max(), -0.42)

    def test_pendulum_builds_momentum_before_the_first_tuck(self):
        data = PACK.read_bytes()
        build, _ = track(data, "pendulum")
        swing, _ = track(data, "pendulum-swing")
        start = build[:2 * len(build) // 3]
        self.assertGreater(np.ptp(start[:, 5, 0]), 0.65)
        self.assertLess(start[:, 4, 2].max(), -0.36)
        self.assertGreater(build[:, 4, 2].max(), 0.09)
        self.assertGreater(swing[len(swing) // 2, 4, 2], 0.09)

    def test_runner_exchanges_heels_without_dropping_the_hips(self):
        poses, _ = track(PACK.read_bytes(), "trx-runner")
        self.assertGreater(poses[:, 0, 1].min(), 0.19)
        self.assertGreater(poses[:, [10, 20], 1].min(), 0.70)
        lead = poses[:, 5, 2] - poses[:, 15, 2]
        self.assertGreater(lead[0], 0.17)
        self.assertLess(lead[len(lead) // 2], -0.17)


class SuspendedLungeTests(unittest.TestCase):
    def test_extended_lunge_reaches_forward_while_the_back_knee_stays_high(self):
        poses, _ = track(PACK.read_bytes(), "extended-lunge")
        bottom = poses[len(poses) // 2]
        self.assertGreater(bottom[4, 1], 0.34)
        self.assertLess(abs(bottom[9, 1] - bottom[7, 1]), 0.12)
        self.assertGreater(bottom[9, 2] - bottom[7, 2], 0.55)

    def test_arm_circle_returns_wide_after_passing_overhead(self):
        poses, _ = track(PACK.read_bytes(), "extended-lunge-with-arm-circle")
        reach, top, sweep = poses[np.arange(1, 4) * (len(poses) - 1) // 4]
        self.assertGreater(reach[9, 2] - reach[7, 2], 0.47)
        self.assertGreater(top[9, 1] - top[7, 1], 0.48)
        self.assertGreater(sweep[19, 0] - sweep[9, 0], 1.25)

    def test_hinge_opens_the_rear_knee_after_rising_from_the_split_squat(self):
        poses, _ = track(PACK.read_bytes(), "split-squat-to-deadlift")
        low, tall, hinge = poses[np.arange(1, 4) * (len(poses) - 1) // 4]
        self.assertLess(low[4, 1], 0.19)
        self.assertGreater(tall[1, 1] - low[1, 1], 0.35)
        self.assertGreater(np.linalg.norm(hinge[3] - hinge[5]), 0.85)
        self.assertGreater(hinge[1, 2] - hinge[0, 2], 0.48)


class StandingHingeTests(unittest.TestCase):
    def test_bells_track_in_front_of_the_knees_or_clear_the_sides(self):
        data = PACK.read_bytes()
        for key, romanian in [("deadlift", False), ("romanian-deadlift", True)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                bottom = poses[np.argmin(poses[:, 20, 1])]
                leg = np.linalg.norm(bottom[13] - bottom[15])
                bend = 2 * np.degrees(np.arccos(leg / 0.86))
                offset = bottom[20] - bottom[14]
                self.assertLess(offset[1], -0.06)
                self.assertAlmostEqual(bend, 34 if romanian else 78, delta=11)
                self.assertGreater(offset[2] if romanian else offset[0], 0.09)

    def test_rack_stays_at_the_shoulders_while_hips_move(self):
        poses, _ = track(PACK.read_bytes(), "good-morning")
        separation = np.linalg.norm(poses[:, 20] - poses[:, 17], axis=1)
        self.assertLess(separation.max(), 0.205)
        self.assertLess(np.ptp(separation), 0.001)
        self.assertGreater(np.ptp(poses[:, 1, 2] - poses[:, 0, 2]), 0.42)
        self.assertGreater(np.linalg.norm(poses[:, 13] - poses[:, 15], axis=1).min(), 0.84)

    def test_feet_roll_only_after_standing_up(self):
        data = PACK.read_bytes()
        for key in ("deadlift-and-calf-raise", "deadlift-with-calf-raise"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                heels_up = poses[:, 15, 1] > 0.1
                self.assertGreater(heels_up.sum() * step, 0.48)
                self.assertLess(poses[:, 20, 1].min(), 0.415)
                self.assertGreater(poses[heels_up, 1, 1].min(), 1.43)
                self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
                for mass in (0, 0.4):
                    pressure = loaded_pressure(poses, step, grips=(10, 20), mass=mass)
                    self.assertLess(np.max(np.abs(pressure[heels_up[1:-1], 1] - 0.172)), 0.036)

    def test_underhand_pull_and_fly_keep_different_elbow_paths(self):
        data = PACK.read_bytes()
        for key, row in [("deadlift-to-reverse-grip-row", True), ("deadlift-to-fly", False)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                top = poses[np.argmax(poses[:, 20, 1] - poses[:, 17, 1])]
                self.assertGreater(top[1, 2] - top[0, 2], 0.45)
                self.assertEqual(top[18, 0] < 0.33, row)
                self.assertEqual(top[22, 0] > 0.94, row)

    def test_wide_high_pull_drives_up_before_elbows_open(self):
        poses, _ = track(PACK.read_bytes(), "romanian-deadlift-to-high-pull")
        opening = np.flatnonzero(poses[:, 18, 0] > 0.38)
        self.assertGreater(len(opening), 0)
        self.assertGreater(poses[:, 15, 0].min(), 0.3)
        self.assertGreater(poses[opening[0], 0, 1] - poses[:, 0, 1].min(), 0.075)
        self.assertGreater(poses[opening, 18, 1].max(), 1.35)
        self.assertGreater(poses[opening, 18, 1].max(), poses[opening, 20, 1].max())


class FanBikeTests(unittest.TestCase):
    def test_sprint_cycles_faster_than_steady_riding(self):
        data = PACK.read_bytes()
        steady, dt = track(data, "air-bike")
        sprint, step = track(data, "air-bike-sprint")
        self.assertLess((len(sprint) - 1) * step, (len(steady) - 1) * dt * 0.75)
        self.assertGreater(sprint[0, 1, 2] - steady[0, 1, 2], 0.03)

    def test_intervals_accelerate_and_recover_while_seated(self):
        data = PACK.read_bytes()
        for key in ("air-bike-power-smash", "air-bike-interval", "air-bike-intervals"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                ankle = poses[:, 15, 1]
                strokes = np.flatnonzero((ankle[:-1] > 0.40) & (ankle[1:] <= 0.40))
                periods = np.diff(strokes) * step
                self.assertGreaterEqual(len(periods), 4)
                self.assertGreater(min(periods[0], periods[-1]), periods.min() + 0.09)
                self.assertLess(np.ptp(poses[:, 0, 1]), 0.012)

    def test_rider_moves_over_the_pedals_then_returns_to_the_saddle(self):
        poses, _ = track(PACK.read_bytes(), "air-bike-stand-up-sit-down")
        hips = poses[:, 0]
        seated = hips[[0, -1]]
        standing = hips[len(hips) // 3:2 * len(hips) // 3]
        self.assertGreater(standing[:, 1].min() - seated[:, 1].max(), 0.03)
        self.assertGreater(standing[:, 2].min() - seated[:, 2].max(), 0.1)


class StandingCoreTests(unittest.TestCase):
    def test_knee_meets_the_correct_elbow_while_the_supporting_leg_stays_tall(self):
        data = PACK.read_bytes()
        for key, elbow in (("standing-crunch", 18), ("standing-side-crunch", 18),
                           ("standing-abdominal-crunch", 8), ("standing-bicycle-crunch", 8),
                           ("standing-knee-to-elbow", 8)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                peak = poses[len(poses) // 2]
                self.assertLess(np.linalg.norm(peak[14] - peak[elbow]), 0.17)
                self.assertGreater(peak[14, 1] - poses[0, 14, 1], 0.40)
                stance = np.linalg.norm(poses[:, 3] - poses[:, 5], axis=1)
                self.assertGreater(stance.min(), 0.80)

    def test_wide_counterbalance(self):
        data = PACK.read_bytes()
        wide, _ = track(data, "standing-crunch")
        tucked, _ = track(data, "standing-side-crunch")
        self.assertGreater(np.linalg.norm(wide[:, 9] - wide[:, 2], axis=1).min(), 0.70)
        self.assertLess(np.linalg.norm(tucked[:, 9] - tucked[:, 2], axis=1).max(), 0.24)

    def test_only_the_bicycle_switches_sides(self):
        records = index(PACK.read_bytes())
        self.assertTrue(records["standing-bicycle-crunch"][0]["hasMirror"])
        self.assertFalse(records["standing-knee-to-elbow"][0]["hasMirror"])


class KneePullTests(unittest.TestCase):
    def test_palms_close_under_the_raised_thigh(self):
        data = PACK.read_bytes()
        for key in ("knee-raise-with-under-leg-clap", "knee-lift-and-clap"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                peak = poses[len(poses) // 2]
                hands = peak[[10, 20]]
                self.assertTrue(0.07 < np.linalg.norm(hands[0] - hands[1]) < 0.075)
                self.assertLess(hands[:, 1].max(), peak[14, 1] - 0.2)
                self.assertTrue(peak[13, 2] < hands[:, 2].mean() < peak[14, 2])
                self.assertGreater(segment_clearance(poses[:, 8], poses[:, 0], poses[:, 1]), 0.195)

    def test_reach_uses_one_arm_and_pulldown_turns_both_hands_to_one_side(self):
        data = PACK.read_bytes()
        reach, _ = track(data, "standing-knee-drive-with-reach")
        self.assertGreater(reach[0, 9, 1] - reach[0, 19, 1], 1.0)
        peak = reach[len(reach) // 2]
        self.assertLess(np.linalg.norm(peak[10] - peak[14]), 0.12)
        turn, _ = track(data, "knee-pulldown")
        self.assertLess(np.linalg.norm(turn[:, 10] - turn[:, 20], axis=1).max(), 0.08)
        self.assertGreater(turn[len(turn) // 2, 10, 0], turn[len(turn) // 2, 14, 0])

    def test_two_drives_with_a_rear_tap_before_switching(self):
        data = PACK.read_bytes()
        pair, _ = track(data, "double-knee-pull")
        self.assertGreater(pair[[len(pair) // 4, 3 * len(pair) // 4], 14, 1].min(), 0.9)
        self.assertLess(pair[len(pair) // 2, 16, 2], -0.15)
        self.assertTrue(index(data)["double-knee-pull"][0]["hasMirror"])
        single, _ = track(data, "knee-pull")
        self.assertLess(single[0, 16, 2], -0.3)
        self.assertFalse(index(data)["knee-pull"][0]["hasMirror"])


class TurningDriveTests(unittest.TestCase):
    def test_guard_meets_the_other_knee_and_both_legs_reset_symmetrically(self):
        data = PACK.read_bytes()
        key = "knee-drive-with-rotation"
        poses, _ = track(data, key)
        other, _ = track(data, key, mirrored=True)
        peak = poses[len(poses) // 2]
        self.assertLess(np.linalg.norm(peak[8] - peak[14]), 0.15)
        self.assertLess(np.linalg.norm(poses[0, 4] - other[0, 4]), 0.0001)
        self.assertLess(np.linalg.norm(poses[0, 14] - other[0, 14]), 0.0001)

    def test_twist_sweeps_together_at_chest_height(self):
        poses, _ = track(PACK.read_bytes(), "knee-drive-twist")
        self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.08)
        self.assertGreater(poses[:, 10, 1].min(), 1.25)
        self.assertGreater(np.ptp(poses[:, 10, 0]), 0.48)

    def test_side_knee_progresses_through_three_heights(self):
        poses, _ = track(PACK.read_bytes(), "side-knee")
        peaks = [phase[:, 14, 1].max() for phase in np.array_split(poses, 3)]
        self.assertGreater(np.diff(peaks).min(), 0.1)
        self.assertLess(poses[[len(poses) // 3, 2 * len(poses) // 3], 16, 1].max(), 0.04)

    def test_cardio_reaches_forward_and_the_waist_drill_draws_one_arm_back(self):
        data = PACK.read_bytes()
        drive, _ = track(data, "standing-cardio-knee-drive")
        self.assertGreater(drive[0, [10, 20], 2].min(), 0.6)
        self.assertLess(drive[0, 16, 2], -0.40)
        turn, _ = track(data, "knee-drive-with-waist-twist")
        peak = turn[len(turn) // 2]
        self.assertGreater(peak[10, 0], peak[14, 0])
        self.assertGreater(peak[10, 2] - peak[20, 2], 0.45)


class StandingReachTests(unittest.TestCase):
    def test_hip_opener_rocks_back_with_hands_on_the_waist(self):
        poses, _ = track(PACK.read_bytes(), "hip-opener")
        self.assertGreater(np.ptp(poses[:, 0, 2]), 0.20)
        for hand in (10, 20):
            self.assertLess(np.ptp(np.linalg.norm(poses[:, hand] - poses[:, 0], axis=1)), 0.01)

    def test_side_bend_reaches_over_in_both_directions(self):
        data = PACK.read_bytes()
        for mirror, sign, hand in ((False, 1, 10), (True, -1, 20)):
            poses, _ = track(data, "side-bend", mirrored=mirror)
            bend = poses[len(poses) // 2]
            self.assertGreater(sign * (bend[2, 0] - bend[0, 0]), 0.30)
            self.assertGreater(bend[hand, 1], 1.9)
            self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)

    def test_bodyweight_chop_keeps_hands_together_and_lunges_across(self):
        poses, _ = track(PACK.read_bytes(), "wood-chopper")
        self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.10)
        top, low = poses[[0, len(poses) // 2]]
        self.assertGreater(top[10, 0] - low[10, 0], 0.75)
        self.assertGreater(top[0, 1] - low[0, 1], 0.15)
        self.assertLess(low[10, 0], low[4, 0])

    def test_balance_holds_one_foot_behind_for_two_seconds(self):
        poses, step = track(PACK.read_bytes(), "single-leg-balance")
        held = poses[(poses[:, 16, 1] > 0.21) & (poses[:, 16, 2] < 0)]
        self.assertGreater(len(held) * step, 2)
        self.assertLess(np.ptp(held[:, 16], axis=0).max(), 0.025)
        self.assertLess(poses[:, 6, 1].max(), 0.04)

    def test_oblique_twist_lifts_only_on_three_and_transfers_smoothly(self):
        data = PACK.read_bytes()
        poses, step = track(data, "standing-oblique-twist")
        n = len(poses) - 1
        turns = poses[[round(n / 6), n // 2, round(5 * n / 6)]]
        self.assertTrue(np.all((turns[:, 7, 2] - turns[:, 17, 2]) * [1, -1, 1] > 0.20))
        self.assertLess(poses[:2 * n // 3, [6, 16], 1].max(), 0.04)
        self.assertGreater(turns[2, 16, 1], 0.4)
        self.assertLess(np.linalg.norm(turns[2, 10] - turns[2, 14]), 0.17)
        other, _ = track(data, "standing-oblique-twist", mirrored=True)
        pair = np.vstack([poses[:-1], other])
        force, _ = ground_load(pair, step)
        self.assertLess((np.linalg.norm(force[:, [0, 2]], axis=1) / force[:, 1]).max(), 0.4)
        knees = pair[n - 2:n + 3, [4, 14]]
        self.assertLess(np.linalg.norm(np.diff(knees, n=2, axis=0), axis=2).max() / step**2, 10)

    def test_cross_body_touch_starts_at_ears_and_diagonal_reaches_low_first(self):
        data = PACK.read_bytes()
        cross, _ = track(data, "cross-body-toe-touch")
        diagonal, _ = track(data, "diagonal-toe-tap-kick")
        self.assertLess(np.linalg.norm(cross[0, [10, 20]] - cross[0, 2], axis=1).max(), 0.18)
        self.assertLess(np.linalg.norm(diagonal[0, 20] - diagonal[0, 6]), 0.15)
        for poses in (cross, diagonal):
            kick = poses[len(poses) // 2]
            self.assertGreater(kick[16, 1], 1.0)
            self.assertLess(np.linalg.norm(kick[10] - kick[16]), 0.14)


class SquatKickTests(unittest.TestCase):
    def setUp(self):
        self.data = PACK.read_bytes()

    def test_weight_transfers_to_the_supporting_foot_before_kicking(self):
        for key in ("rainbow-swing-kick", "squat-to-rainbow-kick", "dumbbell-rainbow-kick-squat",
                    "prisoner-squat-front-kick", "squat-with-low-kick", "squat-kick-reach", "front-kick-squat",
                    "squat-with-side-kick", "squat-to-side-kick-out", "squat-and-toe-touch-kick", "squat-and-kick"):
            with self.subTest(key=key):
                p, dt = track(self.data, key)
                self.assertLess(np.ptp(p[:, [5, 6]], axis=0).max(), 0.001)
                self.assertGreater(p[:, 16, 1].min(), 0.0359)
                air = p[1:-1, 16, 1] > 0.042
                mass = 0.10 if key == "dumbbell-rainbow-kick-squat" else 0
                pressure = loaded_pressure(p, dt, mass=mass)[air] - p[1:-1, 5][air][:, [0, 2]]
                self.assertLess(np.abs(pressure[:, 0]).max(), 0.04)
                self.assertGreater(pressure[:, 1].min(), -0.04)
                self.assertLess(pressure[:, 1].max(), 0.16)
                if key == "rainbow-swing-kick":
                    continue
                bottom = np.argmin(p[:, 0, 1])
                self.assertLess(p[bottom, 0, 1], 0.60)
                self.assertEqual(np.argmax(p[:, 16, 1]) < bottom, key == "front-kick-squat")

    def test_rainbows_cross_inward_then_open_after_the_apex(self):
        for key in ("rainbow-swing-kick", "squat-to-rainbow-kick", "dumbbell-rainbow-kick-squat"):
            p, _ = track(self.data, key)
            reach = p[:, 16, 0] - p[:, 13, 0]
            peak = np.argmax(p[:, 16, 1])
            self.assertLess(reach[:peak].min(), -0.30)
            self.assertGreater(reach[peak:].max(), 0.55)
            self.assertGreater(p[peak, 16, 1], 1)
            self.assertEqual(np.ptp(p[:, 0, 1]) < 0.04, key == "rainbow-swing-kick")
        self.assertEqual(index(self.data)["dumbbell-rainbow-kick-squat"][0]["prop"], "shared")

    def test_low_lateral_and_chambered_kicks(self):
        low, _ = track(self.data, "squat-with-low-kick")
        self.assertGreater(low[:, 16, 2].max(), 0.75)
        self.assertLess(low[:, 16, 1].max(), 0.5)
        for key in ("squat-with-side-kick", "squat-to-side-kick-out"):
            p, _ = track(self.data, key)
            self.assertGreater((p[:, 16, 0] - p[:, 13, 0]).max(), 0.65)
            self.assertEqual(p[:, 16, 1].max() > 0.55, key == "squat-to-side-kick-out")

    def test_hands_at_the_head_overhead_down_or_at_the_opposite_toe(self):
        held, _ = track(self.data, "prisoner-squat-front-kick")
        self.assertLess(np.linalg.norm(held[:, [10, 20]] - held[:, 2:3], axis=2).max(), 0.16)
        reach, _ = track(self.data, "squat-kick-reach")
        high = reach[np.argmax(reach[:, 16, 1])]
        self.assertLess(high[16, 0] - high[13, 0], -0.25)
        self.assertGreater(high[[10, 20], 1].min() - high[2, 1], 0.26)
        kick, _ = track(self.data, "squat-and-kick")
        self.assertLess(kick[np.argmax(kick[:, 16, 1]), [10, 20], 1].max(), 0.95)
        tap, _ = track(self.data, "squat-and-toe-touch-kick")
        self.assertLess(np.linalg.norm(tap[:, 10] - tap[:, 16], axis=1).min(), 0.14)
        self.assertLess(tap[np.argmin(tap[:, 0, 1]), [10, 20], 1].max(), 1.1)


class StandingTargetTests(unittest.TestCase):
    def test_floor_weight_stays_put_through_hand_then_shoe_taps(self):
        poses, _ = track(PACK.read_bytes(), "alternating-hands-and-feet-tap")
        np.testing.assert_allclose(np.ptp(poses[:, 23], axis=0), 0, atol=1e-6)
        self.assertAlmostEqual(poses[0, 23, 1], 0.07, delta=0.001)
        hand = poses[:, 20, 1].argmin()
        toe = poses[:, 16, 2].argmax()
        self.assertLess(hand, toe)
        self.assertLess(poses[hand, 20, 1], 0.23)
        self.assertGreater(poses[toe, 16, 1], 0.18)
        self.assertLess(ankle_angles(poses)[1].max(), 30)
        self.assertLess(knee_deviation(poses[:, 13], poses[:, 14], poses[:, 15], poses[:, 16]).max(), 0.003)

    def test_opposite_hand_finds_the_raised_instep_or_heel(self):
        data = PACK.read_bytes()
        for key, squat, heel in [("feet-tap", False, False), ("squat-toe-tap", True, False),
                                 ("squat-heel-taps", True, True)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertEqual(np.ptp(poses[:, 0, 1]) > 0.29, squat)
                tap = poses[round((0.75 if squat else 0.5) * len(poses))]
                self.assertGreater(tap[16, 1], 0.60)
                self.assertLess(np.linalg.norm(tap[10] - tap[15]), 0.15)
                self.assertEqual(np.linalg.norm(tap[10] - tap[16]) > 0.23, heel)

    def test_side_lift_uses_a_long_leg_and_side_drive_keeps_it_bent(self):
        data = PACK.read_bytes()
        for key, extended in (("front-to-side-knee-drive", False), ("knee-drive-front-side", False),
                              ("knee-raise-to-leg-lift", True)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                front, side = poses[[len(poses) // 4, 3 * len(poses) // 4]]
                self.assertGreater(front[14, 2] - front[13, 2], 0.4)
                self.assertGreater(side[16, 0] - side[13, 0], 0.35)
                self.assertEqual(np.linalg.norm(side[15] - side[13]) > 0.8, extended)

    def test_kick_changes_legs_only_after_the_guarded_drive(self):
        data = PACK.read_bytes()
        for key, toe, support in (("knee-pump-with-kick-out", 16, 6), ("knee-drive-to-kick", 6, 16)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                knee, kick = poses[[len(poses) // 4, 3 * len(poses) // 4]]
                self.assertGreater(knee[14, 1], 0.95)
                self.assertLess(knee[16, 1], 0.55)
                self.assertGreater(kick[toe, 1], 1.0)
                self.assertLess(kick[support, 1], 0.04)

    def test_hand_meets_knee_and_toe_in_order(self):
        data = PACK.read_bytes()
        for key, first in (("knee-tap-toe-tap", 1), ("leg-kick-to-knee-drive", 3)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                knee = poses[first * len(poses) // 4]
                kick = poses[(4 - first) * len(poses) // 4]
                self.assertLess(np.linalg.norm(knee[10] - knee[14]), 0.11)
                self.assertLess(np.linalg.norm(kick[10] - kick[16]), 0.14)

    def test_heel_and_instep_reaches_follow_two_bent_knee_lifts(self):
        data = PACK.read_bytes()
        for key, toe in (("knee-taps-to-ankle-taps", False), ("high-knees-with-inner-foot-taps", True)):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertGreater(poses[0, 14, 1], 0.95)
                self.assertGreater(poses[len(poses) // 4, 4, 1], 0.95)
                self.assertEqual(np.linalg.norm(poses[0, 10] - poses[0, 14]) > 0.5, toe)
                for part, hand, ankle in ((2, 10, 15), (3, 20, 5)):
                    peak = poses[part * len(poses) // 4]
                    self.assertLess(np.linalg.norm(peak[hand] - peak[ankle]), 0.15)
                    self.assertEqual(np.linalg.norm(peak[hand] - peak[ankle + 1]) < 0.20, toe)


class StrapSequenceTests(unittest.TestCase):
    def test_pull_before_rotating_and_lower_elbows_on_second_raise(self):
        data = PACK.read_bytes()
        poses, _ = track(data, "trx-face-pull")
        pull, rotate = poses[[len(poses) // 4, len(poses) // 2]]
        self.assertGreater(pull[18, 0] - pull[17, 0], 0.29)
        self.assertLess(pull[20, 1] - pull[18, 1], 0.2)
        self.assertGreater(rotate[20, 1] - rotate[18, 1], 0.32)
        pair, _ = track(data, "trx-and-w-raise")
        first, second = pair[[len(pair) // 4, 3 * len(pair) // 4]]
        self.assertAlmostEqual(first[18, 1], first[17, 1], delta=0.02)
        self.assertLess(second[18, 1], second[17, 1] - 0.14)
        self.assertGreater(second[20, 0] - second[18, 0], 0.15)

    def test_grip_reverses_and_elbows_stay_narrow_for_the_extension(self):
        data = PACK.read_bytes()
        under, _ = track(data, "reverse-triceps-press")
        regular, _ = track(data, "triceps-exercise")
        self.assertGreater(under[:, 22, 0].min(), 0.95)
        self.assertLess(regular[:, 22, 0].max(), -0.95)
        poses, _ = track(data, "trx-push-up-to-triceps-extension")
        chest, triceps = poses[[len(poses) // 4, 3 * len(poses) // 4]]
        self.assertGreater(chest[18, 0] - chest[17, 0], 0.2)
        self.assertLess(triceps[18, 0] - triceps[17, 0], 0.04)
        self.assertGreater(triceps[20, 1] - triceps[18, 1], 0.32)

    def test_fly_spreads_before_the_overhead_reach(self):
        poses, _ = track(PACK.read_bytes(), "trx-fly-to-ab-rollout")
        wide, high = poses[[len(poses) // 4, 3 * len(poses) // 4]]
        self.assertGreater(wide[20, 0] - wide[10, 0], 1.4)
        self.assertGreater(high[20, 1] - high[17, 1], 0.43)
        self.assertGreater(np.linalg.norm(poses[:, 20] - poses[:, 17], axis=1).min(), 0.64)

    def test_hip_hinge_keeps_the_arms_long_and_both_feet_down(self):
        poses, _ = track(PACK.read_bytes(), "hip-hinge")
        self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
        self.assertGreater(np.linalg.norm(poses[:, 20] - poses[:, 17], axis=1).min(), 0.63)
        self.assertGreater(np.ptp(poses[:, 0, 2]), 0.16)
        self.assertLess(np.ptp(poses[:, 0, 1]), 0.05)
        self.assertGreater((poses[:, 1, 2] - poses[:, 0, 2]).max(), 0.47)


class CurlSequenceTests(unittest.TestCase):
    def test_three_reaches_are_low_up_then_toward_knees(self):
        poses, _ = track(PACK.read_bytes(), "point-crunch")
        hands = poses[[round((len(poses) - 1) * i / 6) for i in (1, 3, 5)], 20]
        self.assertLess(hands[0, 1], 0.12)
        self.assertGreater(hands[1, 1], 0.8)
        self.assertLess(np.linalg.norm(hands[2] - poses[-1, 14]), 0.16)

    def test_halfway_pause_before_full_lift(self):
        poses, _ = track(PACK.read_bytes(), "half-to-full-crunch")
        rise = poses[:, 1, 1] - poses[0, 1, 1]
        pause = rise[len(poses) // 4:round(0.32 * len(poses))]
        self.assertLess(np.ptp(pause), 0.001)
        self.assertGreater(pause.min(), 0.04)
        self.assertGreater(rise.max() - pause.max(), 0.04)

    def test_both_hands_reach_past_one_leg_while_the_shins_stay_level(self):
        poses, _ = track(PACK.read_bytes(), "tabletop-side-reach-crunch")
        self.assertLess(np.abs(poses[:, [4, 14], 1] - poses[:, [5, 15], 1]).max(), 0.001)
        self.assertLess(np.ptp(poses[:, [4, 14], 2], axis=0).max(), 0.002)
        self.assertGreater(poses[:, [10, 20], 0].min(axis=1).max(), 0.22)

    def test_diagonal_curls_start_from_different_leg_positions(self):
        bent, _ = track(PACK.read_bytes(), "crossover-crunch")
        long, _ = track(PACK.read_bytes(), "cross-elbow-to-knee")
        self.assertGreater(bent[0, 4, 1], 0.45)
        self.assertLess(long[0, 4, 1], 0.16)
        for poses in (bent, long):
            self.assertLess(np.ptp(poses[:, 5], axis=0).max(), 0.001)
            self.assertLess(np.linalg.norm(poses[:, 8] - poses[:, 14], axis=1).min(), 0.105)


class MatContactTests(unittest.TestCase):
    def test_side_crunch_brings_top_knee_to_elbow_over_a_planted_palm(self):
        poses, _ = track(PACK.read_bytes(), "knee-to-elbow")
        self.assertLess(np.ptp(poses[:, [5, 10]], axis=0).max(), 0.001)
        self.assertLess(poses[:, 10, 1].max(), 0.05)
        gap = np.linalg.norm(poses[:, 14] - poses[:, 18], axis=1)
        self.assertGreater(gap[0], 1)
        self.assertLess(gap.min(), 0.16)
        self.assertGreater(poses[:, 15, 1].min(), 0.14)

    def test_four_alternating_taps_before_the_bridge(self):
        data = PACK.read_bytes()
        for key, order in [("oblique-heel-tap", [1]), ("side-crunch-tap-and-hip-lift", [1, 0, 1, 0])]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                near = np.linalg.norm(poses[:, [10, 20]] - poses[:, [5, 15]], axis=2) < 0.133
                starts, hands = np.nonzero(near[1:] & ~near[:-1])
                self.assertEqual(hands.tolist(), order)
                self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)
                high = poses[:, 0, 1] > 0.28
                self.assertFalse(high[:starts[-1] + 1].any())
                self.assertEqual(high.any(), len(order) == 4)

    def test_band_overhead_or_still_through_a_straight_leg_raise(self):
        data = PACK.read_bytes()
        sweep, _ = track(data, "abdominal-exercise")
        self.assertLess(sweep[:, [10, 20], 2].max(axis=1).min(), -1.02)
        self.assertLess(sweep[len(sweep) // 2, 15, 1], 0.16)
        lift, _ = track(data, "dead-bug-to-leg-raise")
        self.assertLess(np.ptp(lift[:, [10, 20]], axis=0).max(), 0.002)
        self.assertLess(np.ptp(lift[:, [4, 5]], axis=0).max(), 0.002)
        middle = lift[len(lift) // 4:3 * len(lift) // 4]
        self.assertGreater(np.linalg.norm(middle[:, 15] - middle[:, 13], axis=1).min(), 0.84)
        self.assertLess(max(middle[0, 15, 1], middle[-1, 15, 1]), 0.16)
        self.assertGreater(middle[:, 15, 1].max(), 0.90)

    def test_pump_keeps_both_shins_in_tabletop(self):
        poses, _ = track(PACK.read_bytes(), "dead-bug-with-arm-pumps")
        self.assertLess(np.ptp(poses[:, [4, 5, 14, 15]], axis=0).max(), 0.001)
        self.assertGreater(poses[:, [5, 15], 1].min(), 0.50)
        hands = poses[:, [10, 20], 1]
        self.assertLess(hands.max(axis=1).min(), 0.10)
        self.assertGreater(hands.min(axis=1).max(), 0.72)


class CurlTargetTests(unittest.TestCase):
    def test_elevated_heel_reach_keeps_legs_tucked(self):
        poses, _ = track(PACK.read_bytes(), "elevated-crunch-heel-tap")
        feet = poses[:, [5, 15]]
        self.assertGreater(feet[:, :, 1].min(), 0.24)
        self.assertLess(np.ptp(feet, axis=0).max(), 0.015)
        distance = np.linalg.norm(poses[:, [10, 20]] - feet, axis=2)
        self.assertLess(distance.max(axis=1).min(), 0.145)

    def test_heel_steps_go_out_then_in_during_a_held_curl(self):
        poses, _ = track(PACK.read_bytes(), "isometric-crunch-hold-with-heel-taps")
        self.assertLess(np.ptp(poses[:, 1], axis=0).max(), 0.001)
        steps = poses[np.rint(np.linspace(0, len(poses) - 1, 5)).astype(int)]
        width = steps[:, 15, 0] - steps[:, 5, 0]
        np.testing.assert_allclose(width, [0.24, 0.43, 0.62, 0.43, 0.24], atol=0.02)
        self.assertLess(poses[:, [5, 15], 1].min(axis=1).max(), 0.1)

    def test_punch_above_planted_knees_or_through_open_legs(self):
        planted, _ = track(PACK.read_bytes(), "crunch-and-punch")
        through, _ = track(PACK.read_bytes(), "crunch-reach-through")
        self.assertLess(np.ptp(planted[:, [5, 15]], axis=0).max(), 0.001)
        self.assertGreater((planted[:, 10, 1] - planted[:, 4, 1]).max(), 0.14)
        peak = through[len(through) // 2]
        self.assertLess(peak[4, 1], peak[10, 1])
        self.assertLess(peak[10, 1], peak[14, 1])
        self.assertLess(abs(peak[10, 0]), 0.02)
        self.assertGreater(peak[10, 2], 0.1)

    def test_sprinter_drives_opposite_arm_and_knee(self):
        poses, _ = track(PACK.read_bytes(), "sprinter-crunch")
        self.assertLess(np.ptp(poses[:, 5], axis=0).max(), 0.001)
        peak = poses[np.argmin(poses[:, 14, 2])]
        self.assertLess(peak[14, 2], -0.2)
        self.assertGreater(peak[10, 2] - peak[20, 2], 0.2)


class TabletopTests(unittest.TestCase):
    def test_both_toes_tap_then_both_legs_reach_high(self):
        poses, _ = track(PACK.read_bytes(), "toe-taps")
        tap, reset, reach = poses[np.rint(np.array([0.25, 0.5, 0.75]) * (len(poses) - 1)).astype(int)]
        self.assertLess(tap[[6, 16], 1].max(), 0.05)
        self.assertGreater(tap[[5, 15], 1].min(), 0.10)
        self.assertLess(abs(reset[[4, 14], 2]).max(), 0.05)
        self.assertGreater(reach[[5, 15], 2].min(), 0.72)
        self.assertGreater(reach[[5, 15], 1].min(), 0.40)

    def test_same_leg_extends_twice_without_dropping_the_other(self):
        poses, _ = track(PACK.read_bytes(), "tabletop-single-leg-extension")
        self.assertLess(np.ptp(poses[:, [2, 14, 15]], axis=0).max(), 0.005)
        self.assertGreater(poses[:, 15, 1].min(), 0.45)
        extended = (poses[:, 5, 2] > 0.8) & (poses[:, 5, 1] < 0.3)
        self.assertEqual(np.count_nonzero(extended[1:] & ~extended[:-1]), 2)

    def test_tuck_sweeps_from_overhead_to_outside_both_knees(self):
        poses, _ = track(PACK.read_bytes(), "tabletop-tuck")
        self.assertLess(poses[0, [10, 20], 2].max(), -1.08)
        self.assertLess(np.ptp(poses[:, [4, 14], 2], axis=0).max(), 0.08)
        peak = poses[len(poses) // 2]
        self.assertGreater(peak[2, 1] - poses[0, 2, 1], 0.16)
        self.assertLess(peak[10, 0], peak[4, 0] - 0.07)
        self.assertGreater(peak[20, 0], peak[14, 0] + 0.07)
        self.assertGreater(peak[[10, 20], 2].min(), 0.03)

    def test_turn_crosses_the_still_knee_while_other_leg_extends(self):
        poses, _ = track(PACK.read_bytes(), "tabletop-twist-and-extend")
        self.assertLess(np.ptp(poses[:, 14], axis=0).max(), 0.016)
        self.assertGreater(poses[:, 2, 1].min(), 0.19)
        peak = poses[np.argmax(poses[:, 5, 2])]
        self.assertGreater(peak[5, 2], 0.80)
        self.assertGreater(peak[10, 0], peak[14, 0] + 0.05)
        self.assertGreater(peak[10, 1], peak[14, 1])
        self.assertLess(peak[20, 1], 0.14)


class KneelingTransferTests(unittest.TestCase):
    def test_kneeling_squat_keeps_hands_together_through_both_leads(self):
        data = PACK.read_bytes()
        for mirrored in (False, True):
            poses, _ = track(data, "kneeling-squat", mirrored=mirrored)
            self.assertLess(poses[0, [4, 14], 1].max(), 0.06)
            front, back = (14, 4) if mirrored else (4, 14)
            self.assertGreater(poses[len(poses) // 4, front, 1] - poses[len(poses) // 4, back, 1], 0.35)
            self.assertLess(poses[len(poses) // 2, [5, 15], 1].max(), 0.081)
            self.assertLess(poses[:, 0, 1].max(), 0.62)
            self.assertLess(np.linalg.norm(poses[:, 20] - poses[:, 10], axis=1).max(), 0.075)

    def test_three_pulses_happen_after_both_feet_are_planted(self):
        poses, _ = track(PACK.read_bytes(), "kneel-to-squat-pulse")
        plain, _ = track(PACK.read_bytes(), "kneel-to-squat")
        self.assertLess(plain[:, 0, 1].max(), 0.61)
        self.assertLess(poses[[0, -1]][:, [4, 14], 1].max(), 0.06)
        high = poses[:, 0, 1] > 0.63
        self.assertEqual(np.count_nonzero(high[1:] & ~high[:-1]), 3)
        self.assertLess(np.ptp(poses[high][:, [5, 15]], axis=0).max(), 0.001)

    def test_side_load_stays_outside_the_thigh_and_over_the_kneeling_side(self):
        poses, dt = track(PACK.read_bytes(), "kettlebell-surrender")
        self.assertGreater((poses[:, 20, 0] - poses[:, 13, 0]).min(), 0.18)
        self.assertLess((poses[:, 20, 1] - poses[:, 0, 1]).max(), 0)
        poses[:, 20, 1] -= 0.158  # Bell centre below the handle.
        pressure = loaded_pressure(poses, dt, mass=0.15, grips=(20,))
        transfer = slice(round(len(poses) * 0.34), round(len(poses) * 0.4))
        knee, toe = poses[transfer, 14], poses[transfer, 16]
        self.assertLess(knee[:, 1].max(), 0.06)
        self.assertLess(toe[:, 1].max(), 0.04)
        self.assertLess(np.abs(pressure[transfer, 0] - knee[:, 0]).max(), 0.02)
        self.assertTrue(np.all(pressure[transfer, 1] > toe[:, 2]))
        self.assertTrue(np.all(pressure[transfer, 1] < knee[:, 2]))

    def test_goblet_bell_stays_at_chest_through_both_steps(self):
        poses, _ = track(PACK.read_bytes(), "surrender")
        self.assertLess(np.abs(poses[:, 23, 1] - poses[:, 1, 1]).max(), 0.16)
        self.assertLess(np.ptp(poses[:, 20, 0] - poses[:, 10, 0]), 0.002)
        self.assertLess(poses[len(poses) // 2, [4, 14], 1].max(), 0.06)

    def test_prisoner_carries_the_weights_at_the_shoulders_until_standing(self):
        data = PACK.read_bytes()
        for mirrored in (False, True):
            poses, _ = track(data, "prisoner-squat-to-overhead-press", mirrored=mirrored)
            kneeling = poses[len(poses) // 2]
            self.assertLess(kneeling[[4, 14], 1].max(), 0.06)
            grips = poses[:, [10, 20], 1]
            level = grips - poses[:, [7, 17], 1]
            racked = level[poses[:, 0, 1] < 0.85]
            self.assertGreater(racked.min(), 0.08)
            self.assertLess(racked.max(), 0.19)
            self.assertGreater(grips[0].min(), 2)
            self.assertGreater(poses[level[:, 0] > 0.32, 0, 1].min(), 0.88)

    def test_two_dumbbells_go_from_outside_the_hips_to_overhead(self):
        poses, _ = track(PACK.read_bytes(), "dumbbell-surrender")
        self.assertLess(poses[len(poses) // 2, [10, 20], 1].max(), 0.4)
        self.assertGreater(poses[0, [10, 20], 1].min(), 2)


class GetUpTests(unittest.TestCase):
    def test_diagonal_reaches_toward_the_opposite_foot_on_a_planted_forearm(self):
        poses, _ = track(PACK.read_bytes(), "diagonal-getup")
        self.assertLess(np.ptp(poses[:, [9, 10, 15]], axis=0).max(), 0.001)
        self.assertLess(poses[:, 8, 1].max(), 0.05)
        self.assertGreater(np.linalg.norm(poses[:, 20] - poses[:, 17], axis=1).min(), 0.649)
        top = poses[len(poses) // 2]
        self.assertGreater(top[6, 1] - poses[0, 6, 1], 0.25)
        self.assertGreater(top[20, 2] - top[17, 2], 0.35)
        self.assertLess(top[20, 0], top[17, 0] - 0.12)

    def test_only_full_get_ups_rise_from_the_rear_knee_to_both_feet(self):
        data = PACK.read_bytes()
        for key, standing in [("half-turkish-get-up", False), ("turkish-get-up", True), ("kettlebell-get-up", True)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertLess(np.ptp(poses[:, 15], axis=0).max(), 0.001)
                pivot = poses[round(4.6 / step):round(6 / step)]
                self.assertLess(pivot[:, 4, 1].max(), 0.06)
                self.assertGreater(np.ptp(pivot[:, 5, 0]), 0.38)
                self.assertGreater(pivot[-1, 9, 1] - pivot[0, 9, 1], 0.35)
                top = poses[len(poses) // 2]
                self.assertAlmostEqual(top[4, 1], 0.50 if standing else 0.057, delta=0.01)
                self.assertAlmostEqual(top[5, 1], 0.08 if standing else 0.20, delta=0.01)

    def test_bridge_lifts_the_hips_higher_before_the_sweep_both_return_low(self):
        data = PACK.read_bytes()
        for key, high in [("turkish-get-up", True), ("half-turkish-get-up", True), ("kettlebell-get-up", False)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                sweep = round(2.8 / step)
                up, down = poses[[sweep, -1 - sweep]]
                self.assertGreater(min(up[5, 2], down[5, 2]), 0.78)
                self.assertAlmostEqual(up[0, 1], 0.49 if high else 0.36, delta=0.03)
                self.assertAlmostEqual(down[0, 1], 0.36, delta=0.03)

    def test_sit_up_rolls_from_elbow_to_palm_under_one_dumbbell(self):
        poses, step = track(PACK.read_bytes(), "turkish-sit-up")
        self.assertLess(np.ptp(poses[:, [9, 15]], axis=0).max(), 0.001)
        self.assertGreater((poses[:, 20, 1] - poses[:, 17, 1]).min(), 0.649)
        self.assertLess(poses[:, 0, 1].max(), 0.18)
        on_elbow = poses[len(poses) // 4]
        self.assertLess(on_elbow[8, 1], 0.05)
        self.assertGreater(on_elbow[7, 1], 0.28)
        seated = poses[len(poses) // 2]
        self.assertGreater(np.linalg.norm(seated[7] - seated[9]), 0.575)
        self.assertGreater(seated[1, 1], 0.59)
        pressure = loaded_pressure(poses, step, mass=0.10, grips=(20,))
        # Weight shifts onto the free hand as the supporting elbow leaves the mat.
        transfer = pressure[len(poses) // 3:2 * len(poses) // 5]
        self.assertLess(transfer[:, 0].min(), -0.3)
        self.assertGreater(transfer[:, 0].min(), seated[9, 0])


class StaggeredRowTests(unittest.TestCase):
    def test_strap_lesson_moves_from_tucked_to_wide_to_mid(self):
        poses, _ = track(PACK.read_bytes(), "row")
        tops = poses[np.rint(np.array([1, 3, 5]) * (len(poses) - 1) / 6).astype(int)]
        np.testing.assert_allclose(tops[:, 18, 0] - tops[:, 17, 0], [0.06, 0.29, 0.16], atol=0.035)

    def test_short_stance_keeps_both_heels_down_and_a_free_hand_braced(self):
        data = PACK.read_bytes()
        for key, pulls in [("single-arm-row", 1), ("split-stance-row", 2)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                np.testing.assert_allclose(poses[:, [5, 15], 1], 0.08, atol=0.001)
                self.assertGreater(poses[0, 5, 2] - poses[0, 15, 2], 0.12)
                travel = np.ptp(poses[:, [9, 19], 1], axis=0)
                self.assertEqual(np.count_nonzero(travel > 0.25), pulls)
        poses, _ = track(data, "single-arm-row")
        self.assertLess(np.ptp(poses[:, 10], axis=0).max(), 0.001)
        self.assertLess(np.linalg.norm(poses[0, 10] - poses[0, 4]), 0.14)

    def test_front_leg_extends_in_the_lunge_but_holds_in_the_bell_row(self):
        data = PACK.read_bytes()
        for key, rise in [("staggered-row", 0), ("lunge-hinge-row", 0.16)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertAlmostEqual(np.ptp(poses[:, 0, 1]), rise, delta=0.02)
                self.assertGreater(poses[:, 15, 1].min(), 0.18)
                shin = (poses[:, 14] - poses[:, 15]) / 0.43
                self.assertLess(abs((shin * poses[:, 21]).sum(axis=1)).max(), 0.12)

    def test_reverse_fly_starts_after_the_arm_returns_to_hang(self):
        poses, _ = track(PACK.read_bytes(), "row-to-reverse-fly")
        middle = len(poses) // 2
        np.testing.assert_allclose(poses[0], poses[middle], atol=0.001)
        self.assertGreater(np.ptp(poses[:middle, 19, 1]), 0.30)
        self.assertLess(np.ptp(poses[:middle, 20, 0]), 0.08)
        self.assertGreater(np.ptp(poses[middle:, 20, 0]), 0.48)

    def test_turn_with_the_pull_while_the_hips_stay_square(self):
        poses, _ = track(PACK.read_bytes(), "single-arm-row-to-open")
        self.assertGreater(np.ptp(poses[:, 17, 1] - poses[:, 7, 1]), 0.18)
        self.assertLess(np.ptp(poses[:, [3, 13]], axis=0).max(), 0.001)


class PulloverTests(unittest.TestCase):
    def test_single_dumbbell_reaches_past_head_from_bench_or_bridge(self):
        data = PACK.read_bytes()
        for key, surface in [("dumbbell-pullover", "bench"), ("pullover", "mat")]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertEqual(index(data)[key][0]["surface"], surface)
                self.assertGreater(poses[:, 0, 1].min(), 0.29)
                self.assertLess(poses[:, 23, 2].min(), -1.08)
                np.testing.assert_allclose((poses[:, 10] + poses[:, 20]) / 2, poses[:, 23], atol=0.001)

    def test_press_and_fly_occur_on_the_prescribed_side_of_the_arc(self):
        data = PACK.read_bytes()
        for key, first in [("floor-pullover-press", True), ("diamond-press-to-pullover", False)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                farthest = poses[:, 20, 2].argmin()
                tucked = poses[:, 20, 2].argmax()
                self.assertLess(poses[farthest, 20, 2], -1.08)
                self.assertGreater(poses[tucked, 20, 2], -0.40)
                self.assertEqual(farthest < tucked, first)
        fly, _ = track(data, "chest-fly-to-pullover")
        self.assertGreater(fly[:len(fly) // 2, 20, 0].max(), 0.72)
        self.assertLess(fly[len(fly) // 2:, 20, 2].min(), -1.08)
        self.assertGreater(fly[:, 0, 1].min(), 0.29)

    def test_tabletop_stays_level_unless_one_leg_extends_with_the_arms(self):
        data = PACK.read_bytes()
        still, _ = track(data, "dead-bug-pullover")
        np.testing.assert_allclose(still[:, [4, 14], 1], still[:, [5, 15], 1], atol=0.002)
        self.assertGreater(still[:, 15, 1].min(), 0.50)
        for mirror, down, up in [(False, 15, 5), (True, 5, 15)]:
            poses, _ = track(data, "dumbbell-pullover-with-leg-lower", mirrored=mirror)
            at_reach = poses[:, 23, 2].argmin()
            self.assertGreater(poses[0, down, 1] - poses[at_reach, down, 1], 0.30)
            self.assertGreater(poses[:, up, 1].min(), 0.50)

    def test_shoulders_rise_as_the_weight_comes_forward(self):
        data = PACK.read_bytes()
        drive, _ = track(data, "bent-knee-pullover-drive")
        self.assertLess(drive[0, 23, 2], -1.08)
        self.assertGreater(np.ptp(drive[:, 1, 1]), 0.06)
        np.testing.assert_allclose(drive[:, [5, 15], 1], 0.08, atol=0.001)
        curl, _ = track(data, "pullover-to-crunch")
        top = curl[:, 1, 1].argmax()
        self.assertGreater(top, len(curl) // 2)
        self.assertGreater(curl[top, 14, 0] - curl[top, 4, 0], 0.46)
        self.assertGreater(curl[top, 20, 2], -0.09)


class BenchSupportTests(unittest.TestCase):
    def test_hand_path_follows_the_torso_on_all_three_slopes(self):
        data = PACK.read_bytes()
        for names, surface in [
            (("t-raise", "y-raise", "w-raise"), "incline"),
            (("rear-delt-t-raise", "flat-bench-y-raise", "rear-delt-w-raise"), "sealBench"),
            (("decline-bench-t-raise", "decline-bench-y-raise", "decline-bench-w-raise"), "declineBench"),
        ]:
            for key, angle in zip(names, (90, 130, 45), strict=True):
                with self.subTest(key=key):
                    self.assertEqual(index(data)[key][0]["surface"], surface)
                    poses, _ = track(data, key)
                    peak = poses[len(poses) // 2]
                    upper = (peak[18] - peak[17]) / 0.30
                    trunk = (peak[1] - peak[0]) / 0.52
                    self.assertAlmostEqual(np.degrees(np.arccos(-upper @ trunk)), angle, delta=2)
                    self.assertAlmostEqual(upper @ (peak[19] - peak[18]), 0 if angle == 45 else 0.28, delta=0.002)
                    self.assertGreater(peak[22, 1], 0.74)
                    self.assertGreater(np.ptp(poses[:, 20, 1]), 0.30)
                    self.assertEqual(np.ptp(poses[:, 10, 1]) > 0.30, surface != "declineBench")

    def test_row_width_and_elbow_bend_distinguish_the_fly(self):
        data = PACK.read_bytes()
        for key, wide, straight in [
            ("chest-supported-row", False, False), ("flat-bench-dumbbell-row", True, False),
            ("decline-bench-dumbbell-row", False, False), ("decline-bench-chest-supported-row", True, False),
            ("flat-bench-rear-delt-fly", True, True), ("decline-bench-rear-delt-fly", True, True),
            ("incline-lateral-raise", True, True),
        ]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                top = poses[poses[:, 18, 1].argmax()]
                self.assertGreater(poses[:, 20, 1].min(), 0.11)
                self.assertGreater(np.ptp(poses[:, 18, 1]), 0.20)
                self.assertEqual(top[18, 0] - top[17, 0] > 0.25, wide)
                self.assertEqual(np.linalg.norm(top[19] - top[17]) > 0.55, straight)


class ShoulderTests(unittest.TestCase):
    def test_squeeze_holds_both_elbows_back_for_eight_seconds_without_straps(self):
        data = PACK.read_bytes()
        self.assertEqual(index(data)["isometric-squeeze"][0]["prop"], "none")
        poses, step = track(data, "isometric-squeeze")
        middle, half = len(poses) // 2, round(4 / step)
        self.assertGreater(middle, half)
        hold = poses[middle - half:middle + half + 1]
        self.assertGreater((hold[:, [9, 19], 1] - hold[:, [8, 18], 1]).min(), 0.25)
        self.assertGreater((hold[:, [7, 17], 2] - hold[:, [8, 18], 2]).min(), 0.06)
        self.assertLess(np.ptp(hold[:, [9, 19]] - hold[:, [7, 17]], axis=0).max(), 0.002)
        self.assertLess(poses[[0, -1], 9, 1].max(), poses[middle, 8, 1])

    def test_large_circle_comes_up_in_front_and_down_to_the_side(self):
        poses, _ = track(PACK.read_bytes(), "arm-circles")
        path = poses[:, 20] - poses[:, 17]
        half = len(poses) // 2
        top = path[:half, 1].argmax()
        self.assertGreater(path[top, 1], 0.6)
        self.assertGreater(path[:top, 2].max(), 0.55)
        self.assertGreater(path[top:half, 0].max(), 0.6)
        self.assertLess(path[half, 1], -0.6)
        np.testing.assert_allclose(path, path[::-1], atol=0.001)

    def test_small_and_growing_circles_change_direction(self):
        data = PACK.read_bytes()
        for key, count in [("arm-circle", 3), ("shoulder-circle", 2)]:
            poses, _ = track(data, key)
            path = poses[:, 20] - poses[:, 17]
            angles = np.unwrap(np.arctan2(path[:, 2], path[:, 1]))
            self.assertAlmostEqual(np.ptp(angles) / (2 * np.pi), count, delta=0.18)
            self.assertAlmostEqual(angles[0], angles[-1], places=3)
            self.assertEqual(np.ptp(path[:, 1]) > 0.50, key == "arm-circle")

    def test_crosses_switch_the_top_hand_in_the_plane_of_the_torso(self):
        data = PACK.read_bytes()
        for key in ("arm-swing", "chest-cross-arm-swing"):
            self.assertTrue(index(data)[key][0]["alternating"])
            for mirrored in (False, True):
                poses, _ = track(data, key, mirrored=mirrored)
                crossed = poses[len(poses) // 2]
                up = (crossed[1] - crossed[0]) / 0.52
                self.assertEqual(up[2] > 0.8, key == "arm-swing")
                self.assertLess(crossed[20, 0] - crossed[10, 0], -0.5)
                self.assertAlmostEqual((crossed[20] - crossed[10]) @ up, -0.25 if mirrored else 0.25, delta=0.02)

    def test_front_raise_height_depends_on_the_grip(self):
        data = PACK.read_bytes()
        for key, prop, angle in [("frontal-raise", "shortBar", 45), ("raise", "pair", 78)]:
            self.assertEqual(index(data)[key][0]["prop"], prop)
            poses, _ = track(data, key)
            arc = poses[:, 20] - poses[:, 17]
            self.assertAlmostEqual(np.degrees(np.arctan2(arc[:, 1], arc[:, 2])).max(), angle, delta=3)

    def test_half_curl_precedes_the_lateral_raise(self):
        poses, _ = track(PACK.read_bytes(), "lateral-arm-raise")
        curl = poses[len(poses) // 4]
        self.assertLess(curl[18, 1] - curl[17, 1], -0.25)
        self.assertGreater(curl[20, 2] - curl[18, 2], 0.34)
        top = poses[len(poses) // 2]
        self.assertGreater(top[18, 0] - top[17, 0], 0.29)
        self.assertAlmostEqual(top[18, 1], top[17, 1], delta=0.005)


class RollingSitupTests(unittest.TestCase):
    def test_flat_feet_through_both_finishes(self):
        basic, _ = track(PACK.read_bytes(), "sit-up")
        reach, _ = track(PACK.read_bytes(), "sit-up-and-press")
        for poses in (basic, reach):
            self.assertGreater(np.ptp(poses[:, 1, 1]), 0.45)
            np.testing.assert_allclose(poses[:, [6, 16], 1], 0.036, atol=0.001)
            self.assertLess(np.ptp(poses[:, [5, 15]], axis=0).max(), 0.001)
        top = len(basic) // 2
        self.assertGreater(basic[top, 10, 2] - basic[top, 4, 2], 0.18)
        self.assertLess(basic[top, 10, 1], basic[top, 4, 1])
        self.assertGreater(reach[top, 10, 1] - reach[top, 1, 1], 0.60)

    def test_open_knees_or_low_reach_over_raised_toes(self):
        frog, _ = track(PACK.read_bytes(), "frog-full-sit-up")
        janda, _ = track(PACK.read_bytes(), "janda-sit-up")
        self.assertGreater((frog[:, 14, 0] - frog[:, 15, 0]).min(), 0.20)
        self.assertGreater((frog[:, 5, 0] - frog[:, 4, 0]).min(), 0.20)
        self.assertLess(np.linalg.norm(frog[:, 10] - frog[:, 5], axis=1).min(), 0.15)
        self.assertGreater(janda[:, 6, 1].min(), 0.16)
        self.assertLess(janda[:, 10, 1].max(), 0.23)
        self.assertGreater(janda[:, 1, 1].max(), 0.58)

    def test_punch_crosses_midline_only_after_sitting_up(self):
        data = PACK.read_bytes()
        for mirror, hand, direction in [(False, 10, 1), (True, 20, -1)]:
            poses, _ = track(data, "sit-up-to-cross-punch", mirrored=mirror)
            crossing = direction * poses[:, hand, 0]
            self.assertGreater(crossing.max(), 0.10)
            self.assertGreater(poses[crossing > 0, 1, 1].min(), 0.56)
            self.assertGreater(poses[crossing.argmax(), hand, 2], 0.65)

    def test_press_moves_the_dumbbell_from_chest_to_overhead(self):
        poses, _ = track(PACK.read_bytes(), "bent-knee-sit-up-and-press")
        height = poses[:, 23, 1] - poses[:, 1, 1]
        self.assertGreater(height[0], 0.62)
        self.assertLess(height.min(), 0.28)
        self.assertGreater(height[len(poses) // 2], 0.61)
        self.assertGreater(np.ptp(poses[:, 1, 1]), 0.44)

    def test_bell_sweeps_forward_but_the_short_curl_keeps_the_weight_high(self):
        bell, _ = track(PACK.read_bytes(), "ab-curl-pullover")
        curl, _ = track(PACK.read_bytes(), "ab-curl")
        self.assertLess(bell[0, 23, 2], -1.05)
        self.assertGreater(bell[len(bell) // 2, 23, 2], 0.32)
        self.assertGreater(curl[:, 23, 1].min(), 0.73)
        self.assertTrue(0.04 < np.ptp(curl[:, 1, 1]) < 0.09)


class WideStanceTests(unittest.TestCase):
    def test_cossack_rolls_one_foot_onto_the_heel(self):
        data = PACK.read_bytes()
        for mirror, toe, plant in [(False, 6, 16), (True, 16, 6)]:
            poses, _ = track(data, "cossack-squat", mirrored=mirror)
            bottom = poses[poses[:, 0, 1].argmin()]
            self.assertGreater(np.ptp(poses[:, 0, 1]), 0.38)
            self.assertGreater(bottom[toe, 1], 0.19)
            self.assertAlmostEqual(bottom[plant, 1], 0.036, delta=0.001)
            self.assertGreater(np.linalg.norm(bottom[toe - 3] - bottom[toe - 1]), 0.85)

    def test_low_shifts_differ_in_shoulder_rotation(self):
        for key, turn in [("lateral-squat", 0), ("side-to-side-lunge", 0.19)]:
            poses, _ = track(PACK.read_bytes(), key)
            self.assertLess(poses[:, 0, 1].max(), 0.72)
            self.assertGreater(np.ptp(poses[:, 0, 0]), 0.27)
            self.assertLess(poses[:, [6, 16], 1].max(), 0.06)
            self.assertAlmostEqual((poses[:, 17, 1] - poses[:, 7, 1]).max(), turn, delta=0.015)

    def test_reaches_cross_to_the_opposite_shoe(self):
        data = PACK.read_bytes()
        for key in ("toe-touch", "wide-toe-touch", "cross-toe-touch", "cross-body-toe-tap", "speed-tap"):
            for mirror, hand, toe in [(False, 10, 16), (True, 20, 6)]:
                poses, _ = track(data, key, mirrored=mirror)
                self.assertLess(np.linalg.norm(poses[:, hand] - poses[:, toe], axis=1).min(), 0.115)
                self.assertGreater(np.ptp(poses[:, hand, 0]), 1.1)
        quick, _ = track(data, "toe-touch")
        tall, _ = track(data, "wide-toe-touch")
        self.assertGreater(tall[0, 1, 1] - quick[0, 1, 1], 0.12)

    def test_windmill_stays_hinged_and_reaches_between_the_feet(self):
        poses, _ = track(PACK.read_bytes(), "windmill")
        low = poses[poses[:, 10, 1].argmin()]
        self.assertLess(poses[:, 1, 1].max(), 0.95)
        self.assertLess(abs(low[10, 0]), 0.08)
        self.assertLess(low[10, 1], 0.10)
        self.assertGreater(low[20, 1], 1.68)


class TurningSquatTests(unittest.TestCase):
    def test_rise_before_turn_and_keep_balance_on_the_pivot(self):
        data = PACK.read_bytes()
        for key in ("squat-with-rotation", "squat-with-torso-rotation", "rotational-goblet-squat"):
            for mirrored, foot, sign in ((False, 15, 1), (True, 5, -1)):
                poses, step = track(data, key, mirrored=mirrored)
                low = poses[:, 0, 1].argmin()
                turn = (sign * (poses[:, 17, 2] - poses[:, 7, 2])).argmax()
                self.assertLess(poses[low, 0, 1], 0.58)
                self.assertLess(low, turn)
                self.assertGreater(poses[turn, 0, 1], 0.90)
                self.assertGreater(poses[turn, foot, 1] - poses[low, foot, 1], 0.07)
                self.assertLess(np.ptp(poses[:, foot + 1, 0]), 0.015)
                pressure = loaded_pressure(poses, step, mass=0.1 if key == "rotational-goblet-squat" else 0)
                # With one heel raised the rear edge runs from the planted heel to the opposite forefoot.
                lifted = poses[1:-1, foot, 1] > 0.09
                self.assertGreater((pressure[lifted, 1] - 0.4 * sign * pressure[lifted, 0]).min(), 0.02)

    def test_elbows_up_long_arms_and_single_weight(self):
        data = PACK.read_bytes()
        elbows, _ = track(data, "squat-with-rotation")
        wide, _ = track(data, "squat-with-torso-rotation")
        goblet, _ = track(data, "rotational-goblet-squat")
        self.assertGreater((elbows[:, 8, 1] - elbows[:, 7, 1]).min(), -0.10)
        self.assertLess(np.linalg.norm(elbows[:, 9] - elbows[:, 7], axis=1).max(), 0.23)
        self.assertGreater(np.linalg.norm(wide[:, 9] - wide[:, 19], axis=1).min(), 1.49)
        self.assertEqual(index(data)["rotational-goblet-squat"][0]["prop"], "shared")
        self.assertLess(np.linalg.norm(goblet[:, 23] - goblet[:, 1], axis=1).max(), 0.24)

    def test_turn_in_place_and_punch_from_a_held_squat(self):
        data = PACK.read_bytes()
        upright, _ = track(data, "squat-and-twist")
        punch, _ = track(data, "squat-rotation-with-punch")
        for poses in (upright, punch):
            self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
            self.assertGreater((poses[:, 17, 2] - poses[:, 7, 2]).max(), 0.22)
        self.assertGreater(np.ptp(upright[:, 0, 1]), 0.32)
        self.assertLess(punch[:, 0, 1].max(), 0.60)
        self.assertGreater(np.linalg.norm(punch[:, 19] - punch[:, 17], axis=1).max(), 0.57)

    def test_swivel_turns_the_shoe_with_the_knee_beneath_two_racked_weights(self):
        data = PACK.read_bytes()
        self.assertEqual(index(data)["squat-swivel"][0]["prop"], "pair")
        for mirrored, offset, sign in ((False, 10, 1), (True, 0, -1)):
            poses, _ = track(data, "squat-swivel", mirrored=mirrored)
            hip, knee, ankle, toe = (poses[:, i + offset] for i in (3, 4, 5, 6))
            self.assertGreater((sign * (knee[0, 0] - knee[:, 0])).max(), 0.20)
            self.assertGreater(knee[0, 1] - knee[:, 1].min(), 0.10)
            self.assertLess(knee_deviation(hip, knee, ankle, toe).max(), 0.05)
            self.assertLess(abs(((knee - ankle) * poses[:, 11 + offset]).sum(axis=1)).max(), 0.105)
            self.assertLess(np.linalg.norm(poses[:, [10, 20]] - poses[:, [7, 17]], axis=2).max(), 0.25)
            self.assertLess(np.ptp(poses[:, 0, 1]), 0.01)


class SideStepTests(unittest.TestCase):
    def test_reach_repeats_on_one_side_while_the_crunch_alternates_and_closes(self):
        data = PACK.read_bytes()
        entries = index(data)
        reach, crunch = "side-step-knee-lift", "side-step-knee-to-elbow-crunch"
        self.assertFalse(entries[reach][0]["alternating"])
        self.assertTrue(entries[crunch][0]["alternating"])
        for key in (reach, crunch):
            with self.subTest(key=key):
                p, step = track(data, key)
                peak = p[len(p) // 2]
                self.assertGreater(peak[14, 1], peak[0, 1] + 0.07)
                airborne = p[1:-1, 16, 1] > 0.04
                pressure = loaded_pressure(p, step, mass=0)
                self.assertLess(np.abs(pressure[airborne, 0] - p[1:-1, 5, 0][airborne]).max(), 0.04)
        lift, _ = track(data, reach)
        turn, _ = track(data, crunch)
        self.assertGreater((lift[:, 9, 1] - lift[:, 2, 1]).max(), 0.20)
        self.assertLess(np.linalg.norm(turn[:, 8] - turn[:, 14], axis=1).min(), 0.14)
        self.assertLess((turn[:, 19, 1] - turn[:, 0, 1]).min(), 0.06)

    def test_forearms_stay_upright_in_the_fly_and_trade_places_in_the_crosses(self):
        data = PACK.read_bytes()
        fly, _ = track(data, "side-step-pec-fly")
        self.assertGreater((fly[:, 9, 1] - fly[:, 8, 1]).min(), 0.26)
        self.assertGreater(np.ptp(fly[:, 18, 0] - fly[:, 8, 0]), 0.72)
        for key, height in (("lateral-step", -0.26), ("side-step-with-arm-cross", 0)):
            with self.subTest(key=key):
                p, _ = track(data, key)
                wide = p[len(p) // 2]
                self.assertGreater(wide[15, 0] - wide[5, 0], 0.55)
                self.assertGreater(wide[19, 0] - wide[9, 0], 1.1)
                self.assertAlmostEqual(wide[9, 1] - wide[7, 1], height, delta=0.08)
                self.assertGreater(p[0, 9, 0] - p[0, 19, 0], 0.10)
                self.assertLess(p[0, 9, 1] - p[0, 19, 1], -0.15)
                self.assertGreater(p[-1, 9, 1] - p[-1, 19, 1], 0.15)

    def test_drop_stands_tall_on_the_wide_step_and_punch_extends_on_the_close(self):
        data = PACK.read_bytes()
        drop, _ = track(data, "side-step-drop")
        high = drop[len(drop) // 2]
        self.assertGreater(high[0, 1] - drop[0, 0, 1], 0.14)
        self.assertGreater(high[[9, 19], 1].min() - high[2, 1], 0.18)
        punch, _ = track(data, "side-step-to-cardio-punches")
        guard = punch[len(punch) // 2]
        self.assertLess(np.linalg.norm(guard[[9, 19]] - guard[[7, 17]], axis=1).max(), 0.3)
        self.assertGreater(punch[0, 20, 2] - punch[0, 17, 2], 0.52)
        self.assertGreater(punch[-1, 10, 2] - punch[-1, 7, 2], 0.52)
        self.assertLess(punch[-1, 15, 0] - punch[-1, 5, 0], 0.2)


class SteppingSquatTests(unittest.TestCase):
    def test_follow_foot_stays_down_when_returning_to_the_start(self):
        out, _ = track(PACK.read_bytes(), "squat-with-lateral-step")
        walk, _ = track(PACK.read_bytes(), "squat-walk")
        self.assertLess(np.ptp(out[:, 5, 0]), 0.001)
        self.assertGreater(np.ptp(out[:, 15, 0]), 0.31)
        self.assertGreater(walk[-1, 5, 0] - walk[0, 5, 0], 0.31)
        self.assertGreater(walk[:, 5, 1].argmax(), walk[:, 0, 1].argmin())

    def test_wide_then_narrow_returns_to_standing_between_squats(self):
        poses, _ = track(PACK.read_bytes(), "wide-squat-to-narrow-squat")
        wide, top, close = poses[np.rint((len(poses) - 1) * np.array([0.325, 0.65, 0.825])).astype(int)]
        self.assertGreater(top[0, 1] - max(wide[0, 1], close[0, 1]), 0.25)
        self.assertGreater(wide[15, 0] - wide[5, 0], 0.45)
        self.assertLess(close[15, 0] - close[5, 0], 0.19)

    def test_low_weights_clear_each_other_and_stay_below_the_rack(self):
        low, _ = track(PACK.read_bytes(), "dumbbell-low-squat-walk")
        rack, _ = track(PACK.read_bytes(), "front-carry-squat-walk")
        self.assertGreater((low[:, 20, 0] - low[:, 10, 0]).min(), 0.15)
        self.assertLess((low[:, 20, 1] - low[:, 0, 1]).max(), -0.05)
        self.assertGreater((rack[:, 20, 1] - rack[:, 1, 1]).min(), 0.08)

    def test_prisoner_keeps_hands_at_the_head_and_band_walk_stays_low(self):
        squat, _ = track(PACK.read_bytes(), "prisoner-squat")
        walk, _ = track(PACK.read_bytes(), "lateral-squat-walk")
        self.assertLess(np.linalg.norm(squat[:, [10, 20]] - squat[:, 2:3], axis=2).max(), 0.13)
        self.assertGreater(np.ptp(squat[:, 0, 1]), 0.35)
        self.assertLess(np.ptp(walk[:, 0, 1]), 0.04)
        self.assertGreater(walk[-1, 15, 0] - walk[0, 15, 0], 0.5)


class LungeFinishTests(unittest.TestCase):
    def test_side_lunge_finishes_balanced_on_the_other_foot(self):
        poses, step = track(PACK.read_bytes(), "side-lunge-to-hold")
        self.assertGreater(poses[:, 16, 0].max() - poses[0, 16, 0], 0.5)
        self.assertLess(np.ptp(poses[:, 5:7], axis=0).max(), 0.001)
        self.assertGreater(np.sum(poses[:, 14, 1] > poses[:, 13, 1]) * step, 0.9)

    def test_raised_knee_returns_after_a_brief_pause(self):
        poses, step = track(PACK.read_bytes(), "lateral-lunge-to-knee-raise")
        self.assertGreater(poses[:, 16, 0].max() - poses[0, 16, 0], 0.5)
        at_top = np.sum(poses[:, 14, 1] > poses[:, 13, 1]) * step
        self.assertGreater(at_top, 0.2)
        self.assertLess(at_top, 0.65)
        self.assertLess(poses[-1, 16, 1], 0.038)

    def test_squat_finishes_before_the_side_step(self):
        poses, _ = track(PACK.read_bytes(), "squat-and-side-lunge")
        start = np.flatnonzero(poses[:, 16, 0] > poses[0, 16, 0] + 0.01)[0]
        self.assertGreater(poses[start, 0, 1] - poses[:start, 0, 1].min(), 0.24)
        self.assertGreater(poses[start, 0, 1] - poses[start:, 0, 1].min(), 0.11)

    def test_drive_keeps_weights_low_while_the_kick_extends_past_the_knee(self):
        data = PACK.read_bytes()
        lift, _ = track(data, "lunge-drive")
        kick, _ = track(data, "lunge-kick")
        self.assertLess((lift[:, [10, 20], 1] - lift[:, :1, 1]).max(), 0)
        self.assertLess((lift[:, 15, 2] - lift[:, 14, 2]).max(), 0.1)
        self.assertGreater((kick[:, 15, 2] - kick[:, 14, 2]).max(), 0.36)


class LateralJumpTests(unittest.TestCase):
    def test_hop_keeps_hands_close_and_returns_to_center(self):
        poses, _ = track(PACK.read_bytes(), "lateral-lunge-hop")
        (start, end), = flights(poses)
        self.assertGreater(poses[:start, 16, 0].max() - poses[0, 16, 0], 0.5)
        self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.12)
        self.assertLess(np.abs(poses[end, [6, 16]] - poses[0, [6, 16]]).max(), 0.001)

    def test_jump_swings_both_arms_and_lands_on_both_feet(self):
        poses, _ = track(PACK.read_bytes(), "lateral-lunge-jump")
        (start, end), = flights(poses)
        reach = poses[:start, [10, 20], 2] - poses[:start, 1:2, 2]
        lunge = poses[:start, 0, 0].argmax()
        self.assertGreater((reach[lunge] - reach[0]).min(), 0.2)
        self.assertGreater((reach[lunge] - reach[-1]).min(), 0.15)
        self.assertLess(poses[end, [6, 16], 1].max(), 0.037)

    def test_stutter_brakes_midway_then_lands_on_one_foot(self):
        poses, step = track(PACK.read_bytes(), "stutter-lunge-drive")
        (start, end), = flights(poses)
        hold = poses[round(1.66 / step):round(1.82 / step)]
        travel = poses[:start, 0, 0].max() - poses[start, 0, 0]
        self.assertGreater(travel, 0.4)
        self.assertLess(abs(hold[0, 0, 0] - poses[start, 0, 0] - travel / 2), travel / 6)
        self.assertLess(np.ptp(hold[:, 0], axis=0).max(), 0.006)
        self.assertLess(poses[end, 6, 1], 0.037)
        self.assertGreater(poses[end, 14, 1], poses[end, 13, 1])


class SkaterTests(unittest.TestCase):
    def test_half_whole_tuck_lands_on_one_then_two_before_tucking_and_returning(self):
        poses, _ = track(PACK.read_bytes(), "tuck")
        jumps = flights(poses)
        self.assertEqual(len(jumps), 4)
        half, both, landing, back = (poses[end] for _, end in jumps)
        self.assertGreater(half[6, 1], 0.10)
        self.assertAlmostEqual(half[16, 1], 0.036, delta=0.001)
        self.assertAlmostEqual(half[16, 0] * 2, both[[6, 16], 0].mean(), delta=0.03)
        np.testing.assert_allclose(both[[6, 16], 1], 0.036, atol=1e-5)
        apex = poses[sum(jumps[2]) // 2]
        self.assertLess(np.abs(apex[[4, 14], 1] - apex[[3, 13], 1]).max(), 0.035)
        np.testing.assert_allclose(both[[6, 16]], landing[[6, 16]], atol=1e-5)
        self.assertGreater(landing[16, 0] - back[16, 0], 0.70)
        self.assertGreater(back[6, 1], 0.10)
        np.testing.assert_allclose(back[16], poses[0, 6], atol=1e-5)

    def test_speed_skater_reaches_across_to_knee_height(self):
        poses, _ = track(PACK.read_bytes(), "speed-skater")
        self.assertLess(poses[0, 20, 0], poses[0, 0, 0])
        self.assertLess(abs(poses[0, 20, 1] - poses[0, 4, 1]), 0.08)
        self.assertGreater(poses[0, 16, 1], 0.11)

    def test_jump_spreads_the_arms_for_the_wide_transfer(self):
        poses, _ = track(PACK.read_bytes(), "skater-jump")
        apex = poses[len(poses) // 2]
        self.assertGreater(apex[20, 0] - apex[10, 0], 0.79)
        self.assertGreater(poses[-1, 16, 0] - poses[0, 6, 0], 0.87)

    def test_hop_keeps_the_hands_in_front_and_the_back_foot_clear(self):
        poses, _ = track(PACK.read_bytes(), "skater-hop")
        self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.13)
        self.assertGreater(poses[0, 16, 1], 0.10)
        self.assertLess(poses[0, 16, 0], poses[0, 6, 0] - 0.08)

    def test_lunge_taps_the_toes_behind_the_supporting_foot(self):
        poses, _ = track(PACK.read_bytes(), "skater-lunge")
        self.assertLess(poses[0, 16, 1], 0.037)
        self.assertLess(poses[0, 16, 2], poses[0, 6, 2] - 0.30)
        self.assertGreater(poses[0, 15, 1], 0.17)
        self.assertLess(poses[-1, 6, 1], 0.037)


class SkatingStepTests(unittest.TestCase):
    def test_ice_skater_reaches_down_while_the_back_leg_floats(self):
        poses, _ = track(PACK.read_bytes(), "ice-skater")
        self.assertLess(np.linalg.norm(poses[0, 20] - poses[0, 6]), 0.18)
        self.assertGreater(poses[0, 16, 1], 0.15)

    def test_walk_crosses_behind_with_hands_at_chest_height(self):
        poses, _ = track(PACK.read_bytes(), "walking-skater")
        self.assertLess(poses[0, 16, 0], poses[0, 6, 0])
        self.assertLess(poses[-1, 16, 0], poses[-1, 6, 0])
        self.assertLess(np.abs(poses[:, [10, 20], 1] - poses[:, 1:2, 1]).max(), 0.16)

    def test_skater_squat_sits_lowest_between_steps(self):
        poses, _ = track(PACK.read_bytes(), "skater-squat")
        middle = poses[len(poses) // 2]
        self.assertLess(middle[0, 1], poses[0, 0, 1] - 0.08)
        self.assertGreater(middle[16, 0] - middle[6, 0], 0.60)
        self.assertLess(poses[0, 16, 2], poses[0, 6, 2] - 0.37)

    def test_side_squat_stays_wide_and_reaches_toward_the_shin(self):
        poses, _ = track(PACK.read_bytes(), "skater-side-squat")
        self.assertGreater((poses[:, 16, 0] - poses[:, 6, 0]).min(), 0.4)
        self.assertLess(poses[0, 20, 1], poses[0, 4, 1])
        self.assertLess(poses[-1, 10, 1], poses[-1, 14, 1])

    def test_rainbow_arcs_over_the_head_between_taps(self):
        poses, _ = track(PACK.read_bytes(), "rainbow-skater")
        middle = poses[len(poses) // 2]
        self.assertGreater(middle[[10, 20], 1].min(), middle[2, 1] + 0.28)
        self.assertLess(poses[0, [10, 20], 0].max(), poses[0, 0, 0])
        self.assertGreater(poses[-1, [10, 20], 0].min(), poses[-1, 0, 0])
        self.assertLess(poses[0, 16, 1], 0.037)


class SkippingTests(unittest.TestCase):
    def test_one_forward_wrist_circle_per_bounce(self):
        data = PACK.read_bytes()
        entries = index(data)
        for key, prop, rpm in [("jump-rope", "jumpRope", 140), ("single-bounce", "jumpRope", 128),
                               ("ghost-rope", "none", 120), ("rope-jump", "none", 150)]:
            with self.subTest(key=key):
                self.assertEqual(entries[key][0]["prop"], prop)
                poses, step = track(data, key)
                self.assertAlmostEqual(60 / ((len(poses) - 1) * step), rpm, delta=1)
                np.testing.assert_allclose(poses[:, 6, 1:], poses[:, 16, 1:], atol=0.001)
                self.assertLess(poses[:, 16, 0].max() - poses[:, 6, 0].min(), 0.16)
                hands = poses[:, [10, 20], 1:] - poses[:, [7, 17], 1:]
                delta = hands - hands.mean(axis=0)
                self.assertGreater(np.linalg.norm(delta, axis=-1).min(), 0.025)
                angle = np.unwrap(np.arctan2(delta[:, :, 1], delta[:, :, 0]), axis=0)
                self.assertGreater(np.diff(angle, axis=0).min(), 0)
                np.testing.assert_allclose(angle[-1] - angle[0], 2 * np.pi, atol=0.01)


class TwoFootJumpTests(unittest.TestCase):
    def test_hops_share_landing_flexion_with_the_hips(self):
        data = PACK.read_bytes()
        for key in ("side-to-side-hop", "ski-jump", "ski-hop", "star-jump", "star-jack"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                _, flexion = ankle_angles(poses)
                self.assertLess(flexion.max(), 38)

    def test_line_hop_keeps_the_feet_and_hands_close(self):
        poses, _ = track(PACK.read_bytes(), "side-to-side-hop")
        self.assertGreater((poses[-1, [6, 16], 0] - poses[0, [6, 16], 0]).min(), 0.2)
        self.assertLess((poses[:, 16, 0] - poses[:, 6, 0]).max(), 0.2)
        self.assertLess(np.linalg.norm(poses[:, 20] - poses[:, 10], axis=1).max(), 0.15)

    def test_ski_jump_keeps_both_arms_low(self):
        poses, _ = track(PACK.read_bytes(), "ski-jump")
        self.assertGreater((poses[-1, [6, 16], 0] - poses[0, [6, 16], 0]).min(), 0.35)
        self.assertLess((poses[:, [10, 20], 1] - poses[:, 1:2, 1]).max(), -0.3)

    def test_ski_hop_drives_both_hands_overhead(self):
        poses, _ = track(PACK.read_bytes(), "ski-hop")
        middle = poses[len(poses) // 2]
        self.assertLess(poses[0, [10, 20], 2].max(), poses[0, 0, 2])
        self.assertGreater(middle[[10, 20], 1].min(), middle[2, 1] + 0.14)
        self.assertGreater((poses[-1, [6, 16], 0] - poses[0, [6, 16], 0]).min(), 0.4)

    def test_star_jump_reaches_low_then_extends_the_arms(self):
        poses, _ = track(PACK.read_bytes(), "star-jump")
        middle = poses[len(poses) // 2]
        self.assertLess(poses[0, [10, 20], 1].max(), 0.3)
        self.assertGreater(np.linalg.norm(middle[10] - middle[7]), 0.63)
        self.assertGreater(middle[16, 0] - middle[6, 0], 0.73)
        self.assertLess(poses[-1, 16, 0] - poses[-1, 6, 0], 0.25)

    def test_star_jack_opens_with_bent_arms_then_lands_narrow(self):
        poses, _ = track(PACK.read_bytes(), "star-jack")
        middle = poses[len(poses) // 2]
        self.assertGreater(middle[10, 1] - middle[8, 1], 0.31)
        self.assertLess(np.linalg.norm(middle[10] - middle[7]), 0.59)
        self.assertGreater(middle[16, 0] - middle[6, 0], 0.63)
        self.assertLess(poses[-1, 16, 0] - poses[-1, 6, 0], 0.25)


class WideLandingTests(unittest.TestCase):
    def test_power_jack_lands_in_a_squat_with_hands_overhead(self):
        poses, _ = track(PACK.read_bytes(), "power-jack")
        bottom = poses[len(poses) // 2]
        self.assertLess(bottom[3, 1] - bottom[4, 1], 0.10)
        self.assertGreater(bottom[[10, 20], 1].min(), bottom[2, 1] + 0.25)
        self.assertGreater(bottom[16, 0] - bottom[6, 0], 0.7)

    def test_drop_squat_swings_hands_in_front_and_reaches_parallel(self):
        poses, _ = track(PACK.read_bytes(), "drop-squat")
        bottom = poses[len(poses) // 2]
        self.assertLess(poses[0, [10, 20], 2].max(), poses[0, 0, 2])
        self.assertGreater(bottom[[10, 20], 2].min(), bottom[1, 2] + 0.25)
        self.assertAlmostEqual(bottom[3, 1], bottom[4, 1], delta=0.04)

    def test_arms_close_in_front_at_shoulder_or_chest_height(self):
        data = PACK.read_bytes()
        for key, height in [("seal-jack", -0.03), ("fly-jack", -0.116)]:
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertAlmostEqual(poses[0, 10, 1] - poses[0, 7, 1], height, delta=0.04)
                self.assertLess(np.linalg.norm(poses[0, 20] - poses[0, 10]), 0.08)
                spread = poses[len(poses) // 2]
                self.assertGreater(spread[20, 0] - spread[10, 0], 1.58)
                self.assertGreater(spread[16, 0] - spread[6, 0], 0.58)

    def test_calf_raise_rolls_up_after_landing_and_lowers_before_takeoff(self):
        poses, step = track(PACK.read_bytes(), "jack-calf-raise")
        (_, touch), (leave, _) = flights(poses)
        wide = poses[touch:leave + 1]
        middle = len(wide) // 2
        np.testing.assert_allclose(wide[:, [6, 16], 1], 0.036, atol=1e-5)
        self.assertLess(wide[:middle, [5, 15], 1].max(axis=1).min(), 0.081)
        self.assertGreater(wide[middle, [5, 15], 1].min(), 0.15)
        self.assertLess(wide[middle:, [5, 15], 1].max(axis=1).min(), 0.081)
        force, _ = ground_load(wide, step)
        self.assertLess(np.abs(np.diff(force[:, 1])).max(), 4)


class GroundedJackTests(unittest.TestCase):
    def test_tap_ahead_and_behind_with_optional_side_target(self):
        data = PACK.read_bytes()
        for key, count in [("point-foot-tap", 3), ("forward-and-backward-foot-tap", 2)]:
            poses, _ = track(data, key)
            offset = round(len(poses) / (2 * count))
            self.assertGreater(poses[offset, 16, 2], 0.40)
            self.assertLess(poses[-offset, 16, 2], -0.11)
            self.assertEqual(poses[len(poses) // 2, 16, 0] > 0.4, count == 3)
            np.testing.assert_allclose(poses[:, 6, 1], 0.036, atol=1e-5)

    def test_squat_tap_reaches_overhead_opposite_the_foot_and_punch_stays_same_side(self):
        data = PACK.read_bytes()
        squat, _ = track(data, "squat-toe-taps")
        self.assertGreater(squat[0, 0, 1] - squat[len(squat) // 4, 0, 1], 0.29)
        ahead = squat[3 * len(squat) // 4]
        self.assertGreater(ahead[16, 2], 0.4)
        self.assertAlmostEqual(ahead[16, 1], 0.036, delta=0.001)
        self.assertGreater(ahead[9, 1], ahead[2, 1])
        punch, _ = track(data, "side-tap-with-overhead-punch")
        wide = punch[len(punch) // 2]
        self.assertGreater(wide[16, 0] - punch[0, 16, 0], 0.30)
        self.assertGreater(wide[19, 1], wide[2, 1])
        self.assertLess(wide[9, 1], wide[2, 1])

    def test_step_variations_always_keep_a_foot_planted(self):
        data = PACK.read_bytes()
        for key in ("jack", "power-jack-steps", "jack-squat", "in-and-out-squat", "cross-behind-jack-tap",
                    "step-jack-to-front-arms", "wide-step-jack-with-knee-pull",
                    "jack-arms-with-side-leg-lift", "deadlift-jack"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                np.testing.assert_allclose(poses[:, [6, 16], 1].min(axis=1), 0.036, atol=1e-5)
                self.assertGreater(poses[:, [6, 16], 1].max(), 0.08)
                travel = np.linalg.norm(np.diff(poses[:, [6, 16]], axis=0), axis=2)
                self.assertLess(travel.max(), 0.025)

    def test_power_steps_squat_and_reach_overhead_with_bent_or_long_arms(self):
        data = PACK.read_bytes()
        for key in ("jack", "power-jack-steps"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                wide = poses[len(poses) // 2]
                self.assertGreater(poses[0, 0, 1] - wide[0, 1], 0.25)
                self.assertGreater(wide[[10, 20], 1].min(), wide[2, 1] + 0.23)
                self.assertEqual(wide[20, 0] > wide[18, 0], key == "power-jack-steps")

    def test_tap_both_sides_before_dropping_low(self):
        poses, _ = track(PACK.read_bytes(), "jack-squat")
        other = poses[round(0.23 * len(poses))]
        self.assertGreater(poses[0, 16, 0], 0.27)
        self.assertLess(other[6, 0], -0.27)
        self.assertGreater(min(poses[0, 0, 1], other[0, 1]), 0.85)
        self.assertLess(poses[round(0.62 * len(poses)), 0, 1], 0.62)

    def test_in_and_out_takes_two_steps_while_staying_low(self):
        poses, _ = track(PACK.read_bytes(), "in-and-out-squat")
        self.assertLess(poses[:, 0, 1].max(), 0.70)
        wide = poses[len(poses) // 2]
        self.assertGreater(wide[16, 0] - poses[0, 16, 0], 0.15)
        self.assertLess(wide[6, 0] - poses[0, 6, 0], -0.15)

    def test_cross_behind_taps_past_the_supporting_foot(self):
        poses, _ = track(PACK.read_bytes(), "cross-behind-jack-tap")
        tap = poses[len(poses) // 2]
        self.assertLess(tap[16, 0], tap[6, 0] - 0.10)
        self.assertLess(tap[16, 2], tap[6, 2] - 0.30)
        self.assertAlmostEqual(tap[16, 1], 0.036, places=4)

    def test_arms_meet_in_front_while_the_foot_is_out(self):
        poses, _ = track(PACK.read_bytes(), "step-jack-to-front-arms")
        open_step = poses[len(poses) // 2]
        self.assertGreater(open_step[16, 0] - open_step[6, 0], 0.55)
        self.assertLess(np.linalg.norm(open_step[20] - open_step[10]), 0.08)
        self.assertGreater(open_step[10, 2] - open_step[1, 2], 0.53)

    def test_arms_pull_down_as_knee_comes_to_waist(self):
        poses, _ = track(PACK.read_bytes(), "wide-step-jack-with-knee-pull")
        pull = poses[len(poses) // 2]
        self.assertGreater(pull[14, 1], pull[0, 1] + 0.10)
        self.assertLess(pull[8, 0], pull[14, 0])
        self.assertLess(pull[14, 0], pull[18, 0])
        self.assertGreater(poses[0, 20, 1] - pull[20, 1], 0.45)

    def test_straight_leg_lifts_from_squat_or_hinge(self):
        data = PACK.read_bytes()
        for key in ("jack-arms-with-side-leg-lift", "deadlift-jack"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                lift = poses[len(poses) // 2]
                self.assertGreater(lift[16, 1], 0.47)
                self.assertGreater(lift[15, 0] - lift[13, 0], 0.70)
                self.assertGreater(lift[20, 1], lift[2, 1] + 0.34)
                self.assertEqual(poses[0, 1, 2] - poses[0, 0, 2] > 0.45, key == "deadlift-jack")


class SwingTests(unittest.TestCase):
    def test_hip_drive_precedes_high_two_hand_or_shoulder_height_one_hand_float(self):
        data = PACK.read_bytes()
        for key in ("swing", "single-arm-swing"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                middle = len(poses) // 2
                lift = poses[:middle + 1]
                self.assertLess(lift[0, 23, 2], lift[0, 0, 2])
                self.assertGreater(lift[-1, 23, 2], lift[-1, 1, 2] + 0.70)
                hip_drive = np.gradient(lift[:, 0, 2], step)
                speed = np.linalg.norm(np.gradient(lift[:, 23], step, axis=0), axis=1)
                self.assertLess(hip_drive.argmax(), speed.argmax())
                pressure = loaded_pressure(poses, step, mass=0.20)
                self.assertGreater(pressure[:, 1].min(), -0.05)
                self.assertLess(pressure[:, 1].max(), 0.17)
                top = lift[-1]
                self.assertEqual(top[23, 1] > top[1, 1] + 0.14, key == "swing")
                self.assertEqual(lift[0, 10, 0] < -0.32, key == "single-arm-swing")

    def test_skier_swings_both_hands_past_the_hips_in_a_continuous_crouch(self):
        poses, _ = track(PACK.read_bytes(), "skier-swing")
        self.assertLess(poses[:, 0, 1].max(), 0.80)
        hands = poses[:, [10, 20], 2] - poses[:, 0:1, 2]
        self.assertLess(hands[0].max(), -0.12)
        self.assertGreater(hands[len(hands) // 2].min(), 0.80)


class BalancedHingeTests(unittest.TestCase):
    def test_unweighted_drive_keeps_the_free_foot_up_through_the_hinge(self):
        poses, _ = track(PACK.read_bytes(), "single-leg-romanian-deadlift")
        self.assertGreater(poses[0, 4, 1], 0.98)
        self.assertGreater(poses[:, 6, 1].min(), 0.06)
        bottom = poses[len(poses) // 2]
        self.assertLess(bottom[5, 2], bottom[15, 2] - 0.95)
        self.assertGreater(bottom[1, 2] - bottom[0, 2], 0.50)

    def test_fly_opens_and_closes_while_the_rear_leg_stays_high(self):
        poses, step = track(PACK.read_bytes(), "single-leg-deadlift-and-reverse-fly")
        hold = poses[round(len(poses) * 0.28):round(len(poses) * 0.70)]
        self.assertGreater(hold[:, 6, 1].min(), 0.56)
        width = hold[:, 20, 0] - hold[:, 10, 0]
        self.assertLess(max(width[0], width[-1]), 0.60)
        self.assertGreater(width.max(), 1.60)
        pressure = loaded_pressure(poses, step, mass=0.13, grips=(10, 20))
        self.assertLess(abs(pressure[:, 0]).max(), 0.04)
        self.assertLess(pressure[:, 1].max(), 0.15)

    def test_weighted_drive_lifts_one_knee_only_after_the_two_foot_hinge(self):
        key = "romanian-deadlift-with-abdominal-drive"
        data = PACK.read_bytes()
        for mirror, knee in ((False, 14), (True, 4)):
            with self.subTest(mirror=mirror):
                poses, _ = track(data, key, mirrored=mirror)
                fold = poses[:, 1, 2] - poses[:, 0, 2]
                self.assertGreater(fold.max(), 0.48)
                self.assertLess(poses[fold > 0.30][:, [6, 16], 1].max(), 0.04)
                peak = poses[:, knee, 1].argmax()
                self.assertGreater(peak, fold.argmax())
                self.assertGreater(poses[peak, knee, 1], 0.96)
                self.assertLess(fold[peak], 0.05)


class SeatedTwistTests(unittest.TestCase):
    def test_bell_turn_reaches_the_mat_while_kayak_keeps_the_weight_at_the_chest(self):
        data = PACK.read_bytes()
        for key in ("torso-twist", "kayak-twist"):
            for mirror, sign in ((False, 1), (True, -1)):
                with self.subTest(key=key, mirror=mirror):
                    poses, _ = track(data, key, mirrored=mirror)
                    self.assertEqual(index(data)[key][0]["prop"], "horns")
                    self.assertGreater(poses[:, 5, 2].min(), 0.82)
                    side = poses[len(poses) // 2]
                    self.assertGreater(sign * side[23, 0], 0.28)
                    target = 0.10 if key == "torso-twist" else side[1, 1]
                    self.assertAlmostEqual(side[23, 1], target, delta=0.01)

    def test_feet_stay_raised_only_in_the_balanced_twist(self):
        data = PACK.read_bytes()
        for key in ("rotary-twist", "twist"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.linalg.norm(poses[:, 10] - poses[:, 20], axis=1).max(), 0.08)
                self.assertGreater(poses[:, 10, 0].max(), 0.24)
                ankles = poses[:, [5, 15], 1]
                self.assertLess(np.ptp(ankles), 0.001)
                self.assertEqual(ankles.min() > 0.22, key == "twist")

    def test_seated_twist_carries_one_dumbbell_while_v_twist_reaches_down_unloaded(self):
        data = PACK.read_bytes()
        library = index(data)
        self.assertEqual(library["seated-twist"][0]["prop"], "shortBar")
        self.assertEqual(library["v-twist"][0]["prop"], "none")
        weighted, _ = track(data, "seated-twist")
        free, _ = track(data, "v-twist")
        self.assertGreater(weighted[:, 23, 0].max(), 0.3)
        self.assertLess(free[:, 20, 1].min(), 0.18)
        self.assertGreater(free[:, 10, 1].min(), 0.4)


class SidePressTests(unittest.TestCase):
    def test_triceps_press_finishes_before_the_kick(self):
        data = PACK.read_bytes()
        basic, _ = track(data, "side-lying-triceps-press")
        kick, _ = track(data, "triceps-press-and-kick")
        for poses in (basic, kick):
            self.assertLess(np.ptp(poses[:, 19], axis=0).max(), 0.001)
            self.assertLess(poses[0, 19, 1], 0.05)
            self.assertGreater(np.ptp(poses[:, 2, 1]), 0.21)
            top = poses[poses[:, 2, 1].argmax()]
            self.assertGreater(np.linalg.norm(top[17] - top[19]), 0.56)
            self.assertLess(top[15, 1] - top[5, 1], 0.10)
        self.assertLess(np.ptp(basic[:, 15, 1]), 0.001)
        self.assertGreater(kick[:, 15, 1].max(), 0.95)
        lifted = kick[:, 15, 1] > 0.20
        self.assertLess(kick[:, 2, 1].argmax(), lifted.argmax())
        self.assertLess(kick[lifted, 8, 1].max(), 0.05)

    def test_side_press_and_row_travel_on_opposite_sides_of_the_shoulder(self):
        data = PACK.read_bytes()
        entries = index(data)
        self.assertEqual(entries["side-plank-with-press"][0]["prop"], "single")
        press, _ = track(data, "side-plank-with-press")
        self.assertLess(press[:, 8, 1].max(), 0.05)
        self.assertGreater(press[:, 20, 1].min(), press[:, 17, 1].max())
        self.assertGreater(np.ptp(press[:, 20, 1]), 0.35)
        self.assertEqual(entries["side-plank-row"][0]["prop"], "bell")
        row, _ = track(data, "side-plank-row")
        self.assertGreater((row[:, 15, 0] - row[:, 5, 0]).min(), 0.24)
        self.assertAlmostEqual(row[:, 20, 1].min(), 0.239, delta=0.002)
        self.assertLess((row[:, 20, 1] - row[:, 17, 1]).max(), 0)
        self.assertGreater(np.ptp(row[:, 20, 1]), 0.47)

    def test_banded_lift_keeps_the_supporting_knee_down_and_the_top_arm_up(self):
        data = PACK.read_bytes()
        key = "side-plank-hip-lift"
        self.assertEqual(index(data)[key][0]["prop"], "thighBand")
        poses, _ = track(data, key)
        self.assertLess(poses[:, 4, 1].max(), 0.06)
        self.assertGreater((poses[:, 20, 1] - poses[:, 17, 1]).min(), 0.64)
        self.assertGreater(np.ptp(poses[:, 15, 1]), 0.28)
        self.assertGreater(np.linalg.norm(poses[:, 15] - poses[:, 13], axis=1).min(), 0.85)


class SideLyingTests(unittest.TestCase):
    def test_only_the_tucked_crunch_brings_elbow_and_knee_together(self):
        data = PACK.read_bytes()
        for key in ("side-crunch", "oblique-crunch"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertGreater(np.ptp(poses[:, 2, 1]), 0.20)
                self.assertLess(np.ptp(poses[:, 5], axis=0).max(), 0.001)
                peak = poses[poses[:, 2, 1].argmax()]
                distance = np.linalg.norm(peak[14] - peak[18])
                if key == "side-crunch":
                    self.assertLess(distance, 0.20)
                else:
                    self.assertGreater(distance, 0.8)
                    self.assertGreater(np.linalg.norm(peak[15] - peak[13]), 0.85)

    def test_leg_raise_lifts_the_ankle_while_the_weighted_clam_pivots_on_the_heel(self):
        data = PACK.read_bytes()
        straight, _ = track(data, "side-lying-hip-abduction")
        self.assertGreater(np.ptp(straight[:, 15, 1]), 0.55)
        clam, _ = track(data, "side-lying-clam")
        self.assertEqual(index(data)["side-lying-clam"][0]["prop"], "bell")
        self.assertLess(np.ptp(clam[:, 15], axis=0).max(), 0.001)
        self.assertGreater(np.ptp(clam[:, 14, 1]), 0.20)
        thigh = 0.51 * clam[:, 13] + 0.49 * clam[:, 14]
        handle = clam[:, 20] - thigh
        self.assertLess(abs(handle[:, [0, 2]]).max(), 0.002)
        self.assertLess(abs(handle[:, 1] - 0.315).max(), 0.006)

    def test_hip_dip_stacks_the_weight_over_the_shoulder(self):
        data = PACK.read_bytes()
        self.assertEqual(index(data)["hip-dip"][0]["prop"], "single")
        poses, _ = track(data, "hip-dip")
        self.assertGreater(np.ptp(poses[:, 0, 1]), 0.16)
        self.assertGreater((poses[:, 20, 1] - poses[:, 17, 1]).min(), 0.64)

    def test_dip_reacher_folds_the_arm_and_extends_past_the_head(self):
        poses, _ = track(PACK.read_bytes(), "hip-dip-reacher")
        self.assertGreater(poses[0, 20, 2] - poses[0, 2, 2], 0.30)
        low = poses[poses[:, 0, 1].argmin()]
        self.assertLess(low[20, 2], low[17, 2])
        upper = (low[18] - low[17]) / 0.30
        lower = (low[19] - low[18]) / 0.28
        self.assertLess(np.dot(upper, lower), 0.35)


class MatReachTests(unittest.TestCase):
    def test_mermaid_tucks_over_a_planted_forearm_and_only_leg_lower_extends_high(self):
        data = PACK.read_bytes()
        for key in ("mermaid-crunch", "oblique-tuck-to-leg-lower"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, 8], axis=0).max(), 0.001)
                self.assertGreater(np.ptp(poses[:, 5, 2]), 0.5)
                tuck = poses[:, 4, 2].argmin()
                self.assertEqual(poses[tuck:, 5, 1].max() > 0.75, key == "oblique-tuck-to-leg-lower")

    def test_ball_stays_over_the_chest_for_heel_lifts_and_follows_one_shin_for_v_up(self):
        data = PACK.read_bytes()
        lifts, _ = track(data, "medicine-ball-heels-to-heaven-crunch")
        self.assertLess(np.ptp(lifts[:, 23], axis=0).max(), 0.01)
        peak = lifts[lifts[:, 0, 1].argmax()]
        self.assertGreater(peak[0, 1] - lifts[0, 0, 1], 0.018)
        self.assertGreater((peak[[5, 15], 1] - lifts[0, [5, 15], 1]).min(), 0.025)
        reach, _ = track(data, "v-up")
        self.assertGreater(np.ptp(reach[:, 23, 2]), 0.85)
        self.assertGreater(reach[:, 15, 1].max(), 0.95)
        self.assertLess(np.ptp(reach[:, 5], axis=0).max(), 0.001)

    def test_star_folds_both_legs_and_alternating_crunch_leaves_one_heel_planted(self):
        data = PACK.read_bytes()
        star, _ = track(data, "star-crunch")
        self.assertGreater(star[0, 20, 0] - star[0, 10, 0], 1)
        self.assertGreater(np.ptp(star[:, [5, 15], 2], axis=0).min(), 0.55)
        for mirror, still, folding in ((False, 5, 15), (True, 15, 5)):
            poses, _ = track(data, "alternating-tuck-crunch", mirrored=mirror)
            self.assertLess(np.ptp(poses[:, still], axis=0).max(), 0.001)
            self.assertGreater(np.ptp(poses[:, folding, 2]), 0.6)

    def test_hollow_drills_hold_a_weight_sweep_a_pair_or_scissor_bare_arms(self):
        data = PACK.read_bytes()
        library = index(data)
        for key, prop in (("hollow-body-hold", "shortBar"), ("extend-to-tuck", "pair"),
                          ("hollow-hold-with-alternating-knee-tuck", "none")):
            self.assertEqual(library[key][0]["prop"], prop)
        hold, _ = track(data, "hollow-body-hold")
        self.assertLess(np.ptp(hold[:, 23], axis=0).max(), 0.01)
        sweep, _ = track(data, "extend-to-tuck")
        self.assertGreater(np.ptp(sweep[:, [10, 20], 2], axis=0).min(), 1.2)
        split, _ = track(data, "hollow-hold-with-alternating-knee-tuck")
        self.assertGreater((split[:, 20, 2] - split[:, 10, 2]).max(), 1.05)
        self.assertGreater(split[:, [5, 15], 1].min(), 0.2)
