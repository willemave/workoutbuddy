"""Check actual shipped samples against gravity, ground contact and takeoff timing."""

import unittest
from pathlib import Path

import numpy as np

from momentum import center_of_mass, moment, particles
from kinematics import reflect
from motion_pack import FRAME, HEADER, index, inflate

PACK = Path(__file__).resolve().parents[2] / "ios/WorkoutCore/Sources/WorkoutCore/Resources/MotionsPack.bin"
SKATING_STEPS = ("ice-skater", "walking-skater", "skater-squat", "skater-side-squat", "rainbow-skater")


def track(data: bytes, key: str, *, mirrored: bool = False) -> tuple[np.ndarray, float]:
    entry, offset = index(data)[key]
    other = mirrored and entry["hasMirror"]
    count = entry["count"]
    columns = FRAME.size // 4
    if HEADER.unpack_from(data)[1] == 1:
        if other:
            offset += count * FRAME.size
        values = np.frombuffer(data, "<f4", count * columns, offset).reshape(count, columns)
        poses = values[:, :72].reshape(-1, 24, 3).astype(float)
    else:
        planes = np.frombuffer(inflate(data, offset, count), "u1").reshape(4, -1)
        delta = planes.T.copy().view("<u4").reshape(columns, count)
        values = delta.cumsum(axis=1, dtype="<u4").view("<f4").T
        poses = values[:, :72].reshape(-1, 24, 3).astype(float)
        if other:
            poses = reflect(poses)
    return poses, entry["duration"] / (count - 1)


def flights(poses: np.ndarray) -> list[tuple[int, int]]:
    # Burpees have another airborne leg phase supported by both hands.
    hands_up = poses[:, [9, 19], 1].min(axis=1) > 0.08
    toes_up = poses[:, [6, 16], 1].min(axis=1) > 0.0361
    ankles_up = poses[:, [5, 15], 1].min(axis=1) > 0.0801
    switches = np.diff((hands_up & toes_up & ankles_up).astype(int))
    return list(zip(np.flatnonzero(switches == 1), np.flatnonzero(switches == -1) + 1, strict=True))


def ground_load(poses: np.ndarray, step: float, *, mass: float = 0,
                grips: tuple[int, ...] = (23,)) -> tuple[np.ndarray, np.ndarray]:
    """Sum each segment's force and moment about the ground origin."""
    center = center_of_mass(poses)
    positions = particles(poses) + center[:, None]
    force = np.diff(center, n=2, axis=0) / step**2 + [0, 9.80665, 0]
    acceleration = np.diff(positions, n=2, axis=0) / step**2 + [0, 9.80665, 0]
    torque = moment(positions[1:-1], acceleration)
    if not mass:
        return force, torque
    for grip in grips:
        position = poses[:, grip]
        load = mass / len(grips) * (np.diff(position, n=2, axis=0) / step**2 + [0, 9.80665, 0])
        torque += np.cross(position[1:-1], load)
        force += load
    return force, torque


def loaded_pressure(poses: np.ndarray, step: float, *, mass: float = 0.2,
                    grips: tuple[int, ...] = (23,)) -> np.ndarray:
    """Estimate pressure with total carried mass split between the weights."""
    force, torque = ground_load(poses, step, mass=mass, grips=grips)
    return torque[:, [2, 0]] * [1, -1] / force[:, 1, None]


def ankle_angles(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shoe pitch in radians and sagittal dorsiflexion in degrees."""
    knees, ankles, toes = (poses[:, [i, i + 10]] for i in (4, 5, 6))
    shank = knees - ankles
    foot = toes - ankles
    # Remove the 44 mm drop from the ankle landmark to the ball.
    pitch = np.arctan2(-foot[:, :, 1], foot[:, :, 2]) - np.arctan2(0.044, 0.16)
    incline = np.arctan2(shank[:, :, 1], shank[:, :, 2])
    return pitch, 90 - np.degrees(pitch + incline)


def knee_deviation(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray, toe: np.ndarray) -> np.ndarray:
    """Distance from the hip–ankle–forefoot plane."""
    normal = np.cross(hip - ankle, toe - ankle)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.abs(((knee - ankle) * normal).sum(axis=1))


def segment_clearance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    segment = end - start
    along = ((points - start) * segment).sum(axis=-1) / (segment * segment).sum(axis=-1)
    nearest = start + np.clip(along, 0, 1)[..., None] * segment
    return float(np.linalg.norm(points - nearest, axis=-1).min())


def support_edge(pressure: np.ndarray, toe: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """Lateral limit along the diagonal from the opposite toe to the planted hand."""
    forward = (pressure[:, 1] - toe[:, 2]) / (hand[:, 2] - toe[:, 2])
    return (1 - forward) * toe[:, 0] + forward * hand[:, 0]


class FlightTests(unittest.TestCase):
    def test_loaded_jacks_leave_the_ground_with_the_weight(self):
        data = PACK.read_bytes()
        for key, jumps in [
            ("press-jack", 2), ("jumping-jack-to-overhead-press", 2), ("overhead-press-squat-jack", 2),
            ("slam-squat-jack", 2), ("dumbbell-slam-jack", 2), ("touch-down-jack-press", 4),
            ("press-and-punch-jack", 4), ("jack-press-core-twist", 4), ("jack-press-with-core-twist", 4),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                spans = flights(poses)
                self.assertEqual(len(spans), jumps)
                grips = (10, 20) if key == "press-jack" else (23,)
                force, torque = ground_load(poses, step, mass=0.09, grips=grips)
                self.assertGreater(force[:, 1].min(), -0.02)
                for launch, land in spans:
                    self.assertGreater((land - launch) * step, 0.18)
                    # Second differences at index i use pose i + 1.
                    self.assertLess(np.abs(force[launch:land - 1]).max(), 0.02)
                    self.assertLess(np.abs(torque[launch:land - 1]).max(), 0.01)

    def test_clock_and_ballistic_trajectory(self):
        data = PACK.read_bytes()
        for key, count, bounds in [
            ("jump-squat", 1, (0.25, 0.32)),
            ("burpee", 1, (0.20, 0.32)),
            ("burpee-jack", 2, (0.21, 0.27)),
            ("jumping-jack", 2, (0.21, 0.27)),
            ("high-knee", 1, (0.10, 0.17)),
            ("jog-in-place", 1, (0.065, 0.105)),
            ("butt-kick", 1, (0.10, 0.12)),
            ("high-knee-run", 1, (0.09, 0.11)),
            ("sprint", 1, (0.06, 0.08)),
            ("running-and-punching", 1, (0.07, 0.09)),
            ("skater", 1, (0.19, 0.31)),
            ("speed-skater", 1, (0.20, 0.24)),
            ("skater-jump", 1, (0.22, 0.26)),
            ("skater-hop", 1, (0.15, 0.19)),
            ("skater-lunge", 1, (0.14, 0.18)),
            ("side-to-side-hop", 1, (0.19, 0.21)),
            ("jump-rope", 1, (0.20, 0.22)),
            ("single-bounce", 1, (0.21, 0.23)),
            ("ghost-rope", 1, (0.21, 0.23)),
            ("rope-jump", 1, (0.19, 0.21)),
            ("run-in-place", 1, (0.09, 0.11)),
            ("ski-jump", 1, (0.22, 0.24)),
            ("ski-hop", 1, (0.28, 0.30)),
            ("star-jump", 1, (0.35, 0.37)),
            ("star-jack", 1, (0.31, 0.33)),
            ("lunge-jump", 1, (0.20, 0.30)),
            ("jumping-lunge", 1, (0.20, 0.30)),
            ("switch-lunge", 1, (0.20, 0.30)),
            ("small-scissor-switch", 1, (0.13, 0.15)),
            ("scissor-jack", 1, (0.17, 0.19)),
            ("scissor-chop", 4, (0.17, 0.19)),
            ("scissors", 7, (0.18, 0.20)),
            ("scissor-lunge", 1, (0.21, 0.23)),
            ("split-jumps", 1, (0.17, 0.19)),
            ("scissor-scissor-lunge", 3, (0.20, 0.22)),
            ("scissor-lunge-with-clap", 3, (0.21, 0.23)),
            ("hop-to-split-jump", 3, (0.21, 0.23)),
            ("scissor-jump-to-squat-jump", 5, (0.21, 0.23)),
            ("scissor-jump", 1, (0.20, 0.30)),
            ("split-jump", 1, (0.16, 0.23)),
            ("alternating-lunge-jump", 1, (0.20, 0.30)),
            ("lateral-lunge-hop", 1, (0.15, 0.17)),
            ("lateral-lunge-jump", 1, (0.21, 0.23)),
            ("tuck", 4, (0.23, 0.39)),
            ("stutter-lunge-drive", 1, (0.22, 0.24)),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                spans = flights(poses)
                self.assertEqual(len(spans), count)
                center = center_of_mass(poses)
                velocity = np.diff(center, axis=0) / step
                # Even in the burpee's plank transfer, the floor can only push.
                self.assertGreater(np.diff(velocity[:, 1]).min() / step, -9.89)
                for start, end in spans:
                    self.assertGreaterEqual((end - start) * step, bounds[0])
                    self.assertLessEqual((end - start) * step, bounds[1])
                    acceleration = np.diff(velocity[start:end], axis=0) / step
                    residual = np.linalg.norm(acceleration + [0, 9.80665, 0], axis=1)
                    self.assertLess(residual.max(), 0.08, "Check gravity and horizontal momentum")
                    self.assertLess(np.linalg.norm(velocity[start-1] - velocity[start]), 0.28)
                    self.assertLess(np.linalg.norm(velocity[end] - velocity[end-1]), 0.35)
                    mass = particles(poses[start:end+1])
                    angular = moment(mass[:-1], np.diff(mass, axis=0) / step)
                    self.assertLess(np.ptp(angular, axis=0).max(), 0.001, "Midair rotation gained momentum")

    def test_jog_lift_and_cadence(self):
        data = PACK.read_bytes()
        for key, low, high in [("jog", 0.03, 0.065), ("jog-in-place", 0.105, 0.16)]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                cadence = 60 / (step * (len(poses) - 1))
                self.assertTrue(155 < cadence < 195)
                for toe in (6, 16):
                    self.assertTrue(low < np.ptp(poses[:, toe, 1]) < high)

    def test_kneeling_does_not_force_a_straight_line_from_shin_to_toe(self):
        data = PACK.read_bytes()
        for key in ("bird-dog", "cat-camel", "easy-cat-camel", "half-kneeling-hip-flexor-stretch"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                shin = poses[:, [4, 14]] - poses[:, [5, 15]]
                shoe = poses[:, [6, 16]] - poses[:, [5, 15]]
                # The neutral shoe slopes down 15 degrees. Leave room at
                # the ankle even when the instep is on the mat.
                cosine = np.sum(shin * shoe, axis=2) / (0.43 * np.linalg.norm(shoe, axis=2))
                self.assertGreater(cosine.min(), np.cos(np.deg2rad(158)))

    def test_bird_dog_lifts_before_reaching_and_drives_through_the_heel(self):
        poses, _ = track(PACK.read_bytes(), "bird-dog")
        wrist = poses[:, 9]
        knee = poses[:, 14]
        self.assertLess(np.ptp(wrist[wrist[:, 1] < 0.050, 2]), 0.006)
        self.assertLess(np.ptp(knee[knee[:, 1] < 0.061, 2]), 0.018)
        extended = poses[len(poses) // 2]
        self.assertGreater(extended[15, 1] - extended[16, 1], 0.14)

    def test_burpee_transfers_pressure_between_palms_and_feet(self):
        data = PACK.read_bytes()
        for key in ("burpee", "half-burpee", "burpee-jack"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                force, torque = ground_load(poses, step)
                loaded = force[:, 1] > 1
                pressure = -torque[loaded, 0] / force[loaded, 1]
                ankle, toe, wrist = (poses[1:-1, i][loaded] for i in (5, 6, 9))
                on_hands = wrist[:, 1] < 0.049
                # Include the first fraction of a millimetre off the mat.
                hopping = (toe[:, 1] > 0.0361) & on_hands
                self.assertEqual(np.count_nonzero(np.diff(hopping.astype(int)) == 1), 2)
                self.assertGreater(hopping.sum() * step, 0.4)
                palm = pressure[hopping] - wrist[hopping, 2]
                self.assertGreater(palm.min(), 0.05)
                self.assertLess(palm.max(), 0.13)
                # With the hands up, the support moves to the ball of the
                # foot as soon as the heel comes up for a jump.
                forefoot = ankle[~on_hands, 1] > 0.1
                self.assertEqual(forefoot.any(), key != "half-burpee")
                self.assertLess(pressure[~on_hands].max(), 0.21)
                self.assertTrue(np.all(pressure[~on_hands] > np.where(forefoot, 0.13, -0.055)))

    def test_half_burpee_releases_both_hands_low_and_jack_opens_overhead(self):
        data = PACK.read_bytes()
        half, _ = track(data, "half-burpee")
        low = half[len(half) // 2]
        self.assertLess(half[:, 1, 1].max(), 0.90)
        self.assertGreater(low[[9, 19], 1].min(), 0.23)
        self.assertLess(low[[5, 15], 1].max(), 0.085)

        jack, _ = track(data, "burpee-jack")
        opened = jack[len(jack) // 2]
        self.assertGreater(opened[16, 0] - opened[6, 0], 0.65)
        self.assertGreater(opened[[9, 19], 1].min(), opened[2, 1] + 0.15)
        self.assertLess(opened[[6, 16], 1].max(), 0.039)
        for poses in (half, jack):
            self.assertGreater(poses[:, 1, 1].min(), 0.50)
            self.assertLess(poses[[0, -1], 9, 1].max(), 0.049)
            self.assertGreater((poses[[0, -1], 9, 2] - poses[[0, -1], 6, 2]).min(), 1.1)

    def test_squat_jump_pushes_through_the_ball_and_bends_on_landing(self):
        poses, step = track(PACK.read_bytes(), "jump-squat")
        (release, catch), = flights(poses)
        force, torque = ground_load(poses, step)
        # Broad envelopes around the two peaks in the Lee & Lee recordings
        # (17.6 N/kg before release and 29.1 N/kg after contact).
        vertical = force[:, 1]
        push = np.argmax(vertical[:release])
        brake = catch - 1 + np.argmax(vertical[catch - 1:])
        self.assertTrue(15 < vertical[push] < 21)
        self.assertTrue(23 < vertical[brake] < 34)
        self.assertTrue(0.08 < (release - push - 1) * step < 0.13)
        self.assertTrue(0.07 < (brake + 1 - catch) * step < 0.12)
        loaded = vertical > 1
        pressure = -torque[loaded, 0] / vertical[loaded]
        self.assertGreater(pressure.min(), -0.055)
        self.assertLess(pressure.max(), 0.20)
        raised = poses[1:-1, 5, 1][loaded] > 0.115
        self.assertGreater(pressure[raised].min(), 0.135)
        length = np.linalg.norm(poses[:, 3] - poses[:, 5], axis=1)
        flexion = 2 * np.rad2deg(np.arccos(length / 0.86))
        self.assertTrue(78 < flexion[:release].max() < 97)
        self.assertTrue(6 < flexion[release] < 15)
        self.assertTrue(15 < flexion[catch] < 25)
        self.assertGreater(flexion[catch:].max(), 45)

    def test_side_bound_lands_over_one_shoe(self):
        poses, step = track(PACK.read_bytes(), "skater")
        foot = poses[:, [6, 16]]
        self.assertGreater(foot[-1, 1, 0] - foot[0, 0, 0], 0.80)
        self.assertLess(foot[0, 1, 0], foot[0, 0, 0])
        self.assertLess(foot[0, 1, 2], foot[0, 0, 2] - 0.30)
        # The trailing foot rolls with the shin and the elbows stay bent.
        shin = poses[:, 4] - poses[:, 5]
        np.testing.assert_allclose(np.linalg.norm(poses[:, 11], axis=1), 1, atol=1e-6)
        tilt = np.sum(shin * poses[:, 11], axis=1) / 0.43
        self.assertLess(np.abs(tilt).max(), np.sin(np.deg2rad(22)))
        self.assertLess(np.linalg.norm(poses[:, 9] - poses[:, 7], axis=1).max(), 0.48)
        # Sum external moments about the ground origin. During loading,
        # torque about Z divided by vertical force gives lateral pressure centre.
        force, torque = ground_load(poses, step)
        loaded = force[:, 1] > 4
        self.assertLess(force[:, 1].max(), 25)
        self.assertGreater(loaded.sum(), len(poses) / 3)
        soles = foot[1:-1][loaded]
        support = soles[np.arange(len(soles)), np.argmin(soles[:, :, 1], axis=1)]
        self.assertLess(np.max(np.abs(support[:, 1] - 0.036)), 1e-4)
        lateral = torque[loaded, 2] / force[loaded, 1]
        self.assertLess(np.max(np.abs(lateral - support[:, 0])), 0.055)

    def test_skating_knee_tracks_the_supporting_foot_until_takeoff(self):
        data = PACK.read_bytes()
        for key in ("skater", "speed-skater", "skater-jump", "skater-hop", "skater-lunge"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                (leave, touch), = flights(poses)
                for base, stance in [(3, poses[:leave + 1]), (13, poses[touch:])]:
                    offset = knee_deviation(*stance[:, base:base + 4].transpose(1, 0, 2))
                    self.assertLess(offset.max(), 0.01)
                    shin = stance[:, base + 1] - stance[:, base + 2]
                    tilt = np.sum(shin * stance[:, base + 8], axis=1) / 0.43
                    self.assertLess(np.abs(tilt).max(), np.sin(np.deg2rad(22)))

    def test_repeated_jumps_roll_onto_the_forefoot(self):
        data = PACK.read_bytes()
        for key in ("jumping-jack", "high-knee", "skater", "jog-in-place", "speed-skater",
                    "skater-jump", "skater-hop", "skater-lunge"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                force, torque = ground_load(poses, step)
                ankles = poses[1:-1, [5, 15]]
                raised = (force[:, 1] > 1) & (ankles[:, :, 1].min(axis=1) > 0.107)
                self.assertGreater(raised.sum(), 8)
                # When both heels are clear, the pressure centre has to be
                # under the ball or toe even if the arms are still swinging.
                z = -torque[raised, 0] / force[raised, 1]
                self.assertGreater(z.min(), 0.13)
                self.assertLess(z.max(), 0.2)
                x = torque[raised, 2] / force[raised, 1]
                if key == "jumping-jack":
                    self.assertLess(np.abs(x).max(), 0.0435)
                    continue
                # A turned-out toe can be several centimetres outside the
                # ankle. Measure across the forefoot in the shoe's own frame.
                planted = np.argmin(ankles[raised, :, 1], axis=1)
                stance = poses[1:-1][raised]
                rows = np.arange(len(x))
                toe = stance[rows, 6 + 10 * planted]
                across = stance[rows, 11 + 10 * planted]
                lateral = (x - toe[:, 0]) * across[:, 0] + (z - toe[:, 2]) * across[:, 2]
                self.assertLess(np.abs(lateral).max(), 0.0435)

    def test_grounded_steps_transfer_weight_to_the_stance_foot(self):
        data = PACK.read_bytes()
        for key in ("jog", "side-step", "step-touch", "step-jack", "step-jack-to-front-arms", "toe-tap",
                    "lateral-shuffle", "fast-feet",
                    "skater-step", *SKATING_STEPS, "high-knee-march", "easy-march-in-place", "march-in-place", "knee-drive",
                    "standing-elbow-to-knee", "single-leg-deadlift", "single-leg-hinge", "front-kick", "side-kick",
                    "lateral-lunge", "side-lunge", "curtsy-lunge", "reverse-lunge", "reverse-lunge-to-knee-raise"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                force, torque = ground_load(poses, step)
                self.assertGreater(force[:, 1].min(), 0)
                toes = poses[1:-1, [6, 16]]
                self.assertLess(np.abs(toes[:, :, 1].min(axis=1) - 0.036).max(), 0.001)
                single = toes[:, :, 1].max(axis=1) > 0.044
                self.assertGreater(single.mean(), 0.20)
                planted = np.argmin(toes[:, :, 1], axis=1)
                foot = toes[np.arange(len(toes)), planted]
                pressure = torque[:, [2, 0]] * [1, -1] / force[:, 1, None]
                self.assertLess(np.abs(pressure[single, 0] - foot[single, 0]).max(), 0.055)
                forefoot = foot[single, 2] - pressure[single, 1]
                self.assertGreater(forefoot.min(), -0.035)
                self.assertLess(forefoot.max(), 0.215)

    def test_grounded_cardio_lifts_before_moving_sideways(self):
        data = PACK.read_bytes()
        for key in ("side-step", "step-touch", "step-jack", "step-jack-to-front-arms", "toe-tap",
                    "lateral-shuffle", "skater-step", "fast-feet", *SKATING_STEPS):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                for toe in (poses[:, 6], poses[:, 16]):
                    grounded = np.flatnonzero(toe[:, 1] <= 0.038)
                    gaps = np.flatnonzero(np.diff(grounded) > 1)
                    for plant in np.split(toe[grounded], gaps + 1):
                        self.assertLess(np.linalg.norm(np.ptp(plant[:, [0, 2]], axis=0)), 0.003)

    def test_standing_toe_tap_drives_opposite_arm_while_reaching_wide(self):
        poses, _ = track(PACK.read_bytes(), "toe-tap")
        tap = poses[np.argmax(poses[:, 16, 0])]
        self.assertGreater(tap[16, 0] - tap[6, 0], 0.6)
        self.assertGreater(tap[15, 1] - tap[16, 1], 0.08)
        self.assertGreater(tap[9, 2] - tap[19, 2], 0.3)
        self.assertLess(poses[:, 9, 1].max(), poses[:, 7, 1].min())

    def test_skater_step_reaches_toward_the_opposite_shoe(self):
        poses, _ = track(PACK.read_bytes(), "skater-step")
        reach = poses[poses[:, 20, 1].argmin()]
        self.assertLess(np.linalg.norm(reach[20] - reach[6]), 0.18)
        self.assertGreater(reach[6, 2] - reach[16, 2], 0.35)

    def test_trailing_toe_finishes_swinging_before_a_side_step_lands(self):
        data = PACK.read_bytes()
        for key in ("side-step", "step-touch", "side-to-side-step-curl", "external-rotation-step",
                    "side-to-side-dumbbell-external-rotation-step"):
            with self.subTest(key=key):
                p, _ = track(data, key)
                toe = p[len(p) // 2:, 6]
                descent = toe[toe[:, 1].argmax():]
                contact = descent[descent[:, 1] < 0.038]
                self.assertGreater(len(contact), 3)
                self.assertLess(np.ptp(contact[:, 2]), 0.0005)

    def test_step_touch_rolls_the_lead_foot_and_taps_on_the_other_toe(self):
        poses, step = track(PACK.read_bytes(), "step-touch")
        lead_ankle = poses[:, 15, 1]
        lead_toe = poses[:, 16, 1]
        follow_toe = poses[:, 6, 1]
        # The heel is 30 mm behind and 80 mm below the ankle in the neutral shoe.
        pitch = np.arcsin((lead_ankle - lead_toe) / np.hypot(0.16, 0.044)) - np.arctan(0.044 / 0.16)
        heel = lead_ankle - 0.08 * np.cos(pitch) + 0.03 * np.sin(pitch)
        self.assertGreater((lead_toe.argmax() - heel.argmax()) * step, 0.06)
        self.assertTrue(0.30 < (follow_toe.argmax() - lead_toe.argmax()) * step < 0.45)
        self.assertLess(follow_toe[-1], 0.037)
        self.assertGreater(poses[-1, 5, 1] - lead_ankle[-1], 0.01)
        # A tall walking step, with a soft knee at the widest stance.
        length = np.linalg.norm(poses[:, 13] - poses[:, 15], axis=1)
        bend = 2 * np.rad2deg(np.arccos(length / 0.86))
        self.assertTrue(10 < bend.min() < 22)
        self.assertTrue(35 < bend.max() < 50)

    def test_fast_feet_pumps_opposite_the_low_taps(self):
        poses, step = track(PACK.read_bytes(), "fast-feet")
        self.assertLess(step * (len(poses) - 1), 0.30)
        self.assertTrue(0.025 < np.ptp(poses[:, 16, 1]) < 0.051)
        self.assertGreater(poses[:, 15, 1].min(), 0.09)
        self.assertGreater(np.linalg.norm(poses[:, 13] - poses[:, 15], axis=1).min(), 0.72)
        forward = poses[:, 9, 2] - poses[:, 19, 2]
        self.assertGreater(forward[0], 0.14)
        self.assertLess(forward[-1], -0.14)

    def test_hinges_clear_the_floor_before_reaching_back(self):
        data = PACK.read_bytes()
        for key in ("single-leg-hinge", "single-leg-deadlift"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                toe = poses[:, 16]
                self.assertGreater(np.ptp(toe[:, 2]), 0.85)
                self.assertLess(np.ptp(toe[toe[:, 1] < 0.038, 2]), 0.002)
                # The free foot clears the floor without a deep squat on the stance leg.
                stance = np.linalg.norm(poses[:, 3] - poses[:, 5], axis=1)
                self.assertGreater(stance[0], 0.84)
                self.assertGreater(stance.min(), 0.79)
                self.assertLess(stance.max(), 0.86)

    def test_rail_is_light_support_for_the_standing_leg(self):
        data = PACK.read_bytes()
        for key in ("bent-knee-hip-flexor-lift", "easy-leg-swing"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                # The movement should balance over one sole even for a light
                # touch on the rail. The tread extends 43.5 mm each way.
                force, torque = ground_load(poses, step)
                self.assertGreater(force[:, 1].min(), 9)
                offset = torque[:, 2] / force[:, 1] - poses[1:-1, 5, 0]
                self.assertLess(np.abs(offset).max(), 0.0435)

    def test_wall_swing_reaches_ahead_and_behind_the_planted_leg(self):
        poses, _ = track(PACK.read_bytes(), "leg-swing")
        self.assertLess(np.ptp(poses[:, [5, 6, 9, 10]], axis=0).max(), 0.001)
        self.assertGreater(poses[:, 15, 0].max(), 0.78)
        self.assertLess(poses[:, 15, 0].min(), -0.40)
        self.assertGreater(poses[:, 15, 1].min(), 0.10)

    def test_cat_camel_opens_further_without_sliding_the_hands_or_knees(self):
        data = PACK.read_bytes()
        full, _ = track(data, "cat-camel")
        easy, _ = track(data, "easy-cat-camel")
        for poses in (full, easy):
            self.assertLess(np.ptp(poses[:, [4, 9, 14, 19]], axis=0).max(), 0.001)
        self.assertGreater(full[:, 2, 1].max() - easy[:, 2, 1].max(), 0.03)

    def test_side_kick_turns_on_the_ball_of_the_foot(self):
        data = PACK.read_bytes()
        for mirrored, ankle in [(False, 5), (True, 15)]:
            poses, step = track(data, "side-kick", mirrored=mirrored)
            force, torque = ground_load(poses, step)
            pressure = torque[:, [2, 0]] * [1, -1] / force[:, 1, None]
            turning = poses[1:-1, ankle, 1] > 0.09
            toe = poses[1:-1, ankle + 1][:, [0, 2]]
            self.assertGreater(turning.mean(), 0.5)
            self.assertLess(np.linalg.norm(pressure - toe, axis=1)[turning].max(), 0.0435)

    def test_side_kick_follows_the_shin_from_chamber_to_heel_strike(self):
        poses, _ = track(PACK.read_bytes(), "side-kick")
        leg = poses[:, 13:23]
        shin = (leg[:, 1] - leg[:, 2]) / 0.43
        lateral = leg[:, 8]
        self.assertLess(np.abs((shin * lateral).sum(axis=1)).max(), 0.18)

        peak = len(poses) // 2
        bend = np.linalg.norm(leg[:peak, 0] - leg[:peak, 2], axis=1).argmin()
        # The supporting foot has already turned when the other knee folds.
        self.assertGreater(poses[bend, 11] @ poses[peak, 11], 0.99)
        toe = leg[peak, 3] - leg[peak, 2]
        forward = toe + 0.275 * np.cross(toe, lateral[peak])
        self.assertLess(forward[1], 0)
        self.assertLess(leg[peak, 2, 1], leg[peak, 0, 1])

    def test_clam_rotates_from_the_hip_without_twisting_the_ankles(self):
        poses, _ = track(PACK.read_bytes(), "bodyweight-clamshell")
        for leg in (poses[:, 3:13], poses[:, 13:23]):
            shin = (leg[:, 1] - leg[:, 2]) / 0.43
            toe = leg[:, 3] - leg[:, 2]
            # Undo the 44 mm drop over the 160 mm foot landmark to recover the sole.
            sole = np.cross(toe, leg[:, 8]) - 0.275 * toe
            sole /= np.linalg.norm(sole, axis=1, keepdims=True)
            self.assertGreater((shin * sole).sum(axis=1).min(), np.cos(np.deg2rad(18)))
        self.assertLess(np.linalg.norm(poses[:, 20] - poses[:, 13], axis=1).max(), 0.10)

    def test_smooth_sweeps_and_side_changes(self):
        data = PACK.read_bytes()
        for key in ("lateral-shuffle", "supported-90-90-hip-switch"):
            with self.subTest(key=key):
                previous, step = track(data, key)
                following, _ = track(data, key, mirrored=True)
                # Estimate each one-sided velocity at the join. Equal positions
                # alone missed a reversal of over 1 m/s in the shuffle.
                incoming = (3 * previous[-1] - 4 * previous[-2] + previous[-3]) / (2 * step)
                outgoing = (-3 * following[0] + 4 * following[1] - following[2]) / (2 * step)
                hands_and_ankles = [5, 9, 10, 15, 19, 20]
                error = (incoming - outgoing)[hands_and_ankles]
                self.assertLess(np.linalg.norm(error, axis=1).max(), 0.01)
        skater, _ = track(data, "skater-step")
        for elbow in (8, 18):
            forearm = skater[:, elbow + 1] - skater[:, elbow]
            sweep = np.linalg.norm(np.diff(forearm, axis=0), axis=1)
            self.assertLess(sweep.max(), 2.25 * sweep.mean())

    def test_punches_turn_then_extend_and_recover(self):
        data = PACK.read_bytes()
        for key in ("punch", "double-punch", "cross-punch", "pivot-punch", "overhead-punch"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                count = 2 if key == "double-punch" else 1
                for rep in np.array_split(poses, count):
                    hit = rep[:len(rep)//2 + 1]
                    def peak_rotation(landmark: int) -> int:
                        across = hit[:, landmark + 10] - hit[:, landmark]
                        return int(np.argmax(np.diff(np.arctan2(across[:, 2], across[:, 0]))))

                    fist = np.linalg.norm(np.diff(hit[:, 20], axis=0), axis=1)
                    self.assertLess(peak_rotation(3), peak_rotation(7))
                    self.assertLess(peak_rotation(7), np.argmax(fist))
                    self.assertLess(np.linalg.norm(rep[:, 10] - rep[:, 2], axis=1).max(), 0.26)
                    self.assertLess(np.linalg.norm(rep[-1, 20] - rep[-1, 2]), 0.26)

    def test_side_lunges_lower_over_the_stepping_leg(self):
        data = PACK.read_bytes()
        for key in ("side-lunge", "lateral-lunge"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                low = poses[poses[:, 0, 1].argmin()]
                length = np.linalg.norm(low[[3, 13]] - low[[5, 15]], axis=1)
                trail, lead = 2 * np.rad2deg(np.arccos(length / 0.86))
                self.assertLess(trail, 21)
                self.assertTrue(60 < lead < 85)
                stance = low[15, 0] - low[5, 0]
                self.assertLess(low[15, 0] - low[0, 0], 0.25 * stance)
                for side in (3, 13):
                    hip, knee, ankle, toe = poses[:, side:side + 4].transpose(1, 0, 2)
                    planted = ankle[:, 1] < 0.081
                    self.assertLess(knee_deviation(hip, knee, ankle, toe)[planted].max(), 0.06)

    def test_twist_under_one_shoe(self):
        data = PACK.read_bytes()
        for key in ("reverse-lunge", "curtsy-lunge", "reverse-lunge-to-knee-raise", "side-kick",
                    "lateral-lunge", "side-lunge", "step-touch", "side-step", "fast-feet", "lateral-shuffle", "skater",
                    "speed-skater", "skater-jump", "skater-hop", "skater-lunge"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                single = poses[1:-1, [6, 16], 1].max(axis=1) > 0.04
                mass = 0.2 if key == "reverse-lunge-to-knee-raise" else 0
                force, torque = ground_load(poses, step, mass=mass)
                # M = pressure point × force + vertical free moment. Dot with
                # force to isolate twist, then normalize by vertical load.
                # In flight there is no support and no defined pressure point.
                loaded = single & (force[:, 1] > 1)
                arm = np.sum(torque[loaded] * force[loaded], axis=1) / force[loaded, 1]**2
                limit = 0.05 if key in ("lateral-lunge", "side-lunge", "step-touch") else 0.03
                self.assertLess(np.abs(arm).max(), limit)

    def test_rear_toe_clears_the_floor_before_traveling(self):
        data = PACK.read_bytes()
        for key in ("reverse-lunge", "curtsy-lunge", "lunge-back-halo", "medicine-ball-reverse-lunge-to-press"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                toe = poses[:, 16]
                grounded = toe[toe[:, 1] < 0.038, ::2]
                contacts = toe[[0, toe[:, 2].argmin()], ::2]
                distance = np.linalg.norm(grounded[:, None] - contacts, axis=2)
                self.assertLess(distance.min(axis=1).max(), 0.001)

    def test_straight_reverse_lunge_knees_follow_the_feet(self):
        data = PACK.read_bytes()
        for key in ("reverse-lunge", "reverse-lunge-to-knee-raise"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(knee_deviation(*poses[:, 3:7].transpose(1, 0, 2)).max(), 0.06)
                planted = poses[:, 16, 1] < 0.038
                self.assertLess(knee_deviation(*poses[planted, 13:17].transpose(1, 0, 2)).max(), 0.10)

    def test_stepping_back_keeps_the_front_leg_loaded_at_depth(self):
        data = PACK.read_bytes()
        for key in ("reverse-lunge", "curtsy-lunge", "reverse-lunge-to-knee-raise"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                bottom = poses[:, 0, 1].argmin()
                pose = poses[bottom]
                self.assertGreater(pose[4, 2] - pose[5, 2], 0.12)
                weight = 0.2 if key == "reverse-lunge-to-knee-raise" else 0
                pressure = loaded_pressure(poses, step, mass=weight)[bottom - 1, 1]
                # Position along the line from the planted midfoot to the rear toes.
                midfoot = pose[5, 2] + 0.047
                self.assertTrue(0.15 < (midfoot - pressure) / (midfoot - pose[16, 2]) < 0.45)

    def test_lunge_with_one_weight_stays_balanced_through_the_drive(self):
        data = PACK.read_bytes()
        key = "reverse-lunge-to-knee-raise"
        self.assertEqual(index(data)[key][0]["prop"], "shared")
        poses, step = track(data, key)
        weight = poses[:, 23]
        np.testing.assert_allclose(weight, poses[:, [10, 20]].mean(axis=1), atol=1e-5)
        self.assertLess(np.abs(weight[:, 1] - poses[:, 1, 1]).max(), 0.05)
        low = np.argmin(poses[:, 14, 1])
        high = np.argmax(poses[:, 14, 1])
        self.assertLess(poses[low, 14, 1], 0.15)
        self.assertGreater(high, low)
        self.assertGreater(poses[high, 14, 1], poses[high, 13, 1] - 0.06)
        single = poses[1:-1, 16, 1] > 0.044
        pressure = loaded_pressure(poses, step)[single]
        self.assertLess(np.abs(pressure[:, 0] - poses[0, 6, 0]).max(), 0.055)
        self.assertLess(pressure[:, 1].max(), poses[0, 6, 2])
        self.assertGreater(pressure[:, 1].min(), poses[0, 5, 2] - 0.055)

    def test_chop_keeps_pressure_between_the_pivot_toe_and_planted_heel(self):
        poses, step = track(PACK.read_bytes(), "wood-chop")
        np.testing.assert_allclose(poses[:, 23], poses[:, [10, 20]].mean(axis=1), atol=1e-5)
        x, z = loaded_pressure(poses, step).T
        pivot = poses[1:-1, 5, 1] > 0.09
        toe = poses[0, 6]
        ankle = poses[0, 15]
        heel = ankle[2] - 0.05
        boundary = np.interp(x[pivot], [toe[0], ankle[0]], [toe[2], heel])
        self.assertGreater((z[pivot] - boundary).min(), 0)
        self.assertGreater(x.min(), toe[0])
        self.assertLess(x.max(), ankle[0])
        self.assertGreater(z.min(), heel)
        self.assertLess(z.max(), toe[2] + 0.02)
        # Long arms through the diagonal raise, even as the weight slows.
        for shoulder in (7, 17):
            reach = np.linalg.norm(poses[:, shoulder + 2] - poses[:, shoulder], axis=1)
            self.assertGreater(reach.min(), 0.57)
        heavy = loaded_pressure(poses, step, mass=0.4)
        self.assertLess(heavy[:, 1].max(), toe[2] + 0.04)

    def test_bridge_stops_near_shoulder_hip_knee_alignment(self):
        poses, _ = track(PACK.read_bytes(), "glute-bridge")
        trunk = poses[:, 0] - poses[:, 1]
        self.assertLess(np.ptp(poses[:, [2, 5, 9, 15, 19]], axis=0).max(), 1e-5)
        # At a rolling contact, translation cancels the arc swept under the shoulder.
        angle = np.arctan2(trunk[:, 1], trunk[:, 2])
        radius = (poses[:-1, 1, 1] + poses[1:, 1, 1]) / 2
        slip = np.diff(poses[:, 1, 2]) + radius * np.diff(angle)
        self.assertLess(np.ptp(slip.cumsum()), 0.003)
        for hip in (3, 13):
            thigh = poses[:, hip + 1] - poses[:, hip]
            extension = np.arctan2(trunk[:, 1], trunk[:, 2]) - np.arctan2(thigh[:, 1], thigh[:, 2])
            # A modest range for this demonstration, measured in the sagittal plane.
            self.assertLess(abs(np.degrees(extension.max())), 10)

    def test_squats_stay_grounded_and_finish_their_specific_reaches(self):
        data = PACK.read_bytes()
        for key in ("squat", "bodyweight-squat", "frog-squat", "goblet-squat", "kettlebell-squat",
                    "dumbbell-squat", "close-stance-single-dumbbell-squat", "kettlebell-deadlift",
                    "squat-to-overhead-reach"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 1e-5)
                force, torque = ground_load(poses, step)
                self.assertGreater(force[:, 1].min(), 0)
                pressure = -torque[:, 0] / force[:, 1]
                self.assertGreater(pressure.min(), -0.055)
                self.assertLess(pressure.max(), 0.18)
        for key in ("squat", "bodyweight-squat"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                height = poses[:, 0, 1]
                self.assertTrue(0.35 < np.ptp(height) < 0.43)
                bottom = np.argmin(height)
                times = np.flatnonzero(height < height.min() + np.ptp(height) / 2)
                self.assertTrue(0.31 < (bottom - times[0]) * step < 0.41)
                self.assertTrue(0.29 < (times[-1] - bottom) * step < 0.38)
        frog, _ = track(data, "frog-squat")
        self.assertLess(np.ptp(frog[:, [9, 19]], axis=0).max(), 1e-4)
        self.assertGreater(np.ptp(frog[:, 0, 1]), 0.3)
        self.assertGreater(np.linalg.norm(frog[0, 3] - frog[0, 5]), 0.83)
        reach, _ = track(data, "squat-to-overhead-reach")
        touch = np.argmin(reach[:, 0, 1])
        self.assertLess(reach[touch, [9, 19], 1].max(), 0.165)
        self.assertLess(reach[touch, 20, 0] - reach[touch, 10, 0], 0.30)
        # The wrists stay just below two metres even with straight arms.
        self.assertGreater(reach[touch:, [10, 20], 1].min(axis=1).max(), 2)
        pickup, _ = track(data, "dumbbell-squat")
        self.assertAlmostEqual(pickup[:, [10, 20], 1].max(axis=1).min(), 0.084, delta=0.001)
        self.assertGreater(np.abs(pickup[:, [10, 20], 0]).min(), 0.3)
        # A double overhand deadlift places the thumbs toward the midpoint.
        deadlift, _ = track(data, "kettlebell-deadlift")
        self.assertGreater(deadlift[:, 12, 0].min(), 0.99)
        self.assertLess(deadlift[:, 22, 0].max(), -0.99)
        rack, _ = track(data, "kettlebell-squat")
        forearm = rack[:, 19] - rack[:, 18]
        self.assertLess(abs(np.sum(forearm * rack[:, 22], axis=1)).max(), 1e-5)
        for key in ("goblet-squat", "kettlebell-deadlift"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                # The mass is in the bell, below the handle.
                poses[:, 23, 1] -= 0.169
                pressure = loaded_pressure(poses, step)
                self.assertGreater(pressure[:, 1].min(), -0.055)
                self.assertLess(pressure[:, 1].max(), poses[0, 6, 2])

    def test_dumbbell_combinations_keep_their_sequence_and_support(self):
        data = PACK.read_bytes()
        for key, drop, curls in [
            ("push-press", 0.15, 0),
            ("arnold-push-press", 0.15, 0),
            ("thruster", 0.50, 0),
            ("alternating-squat-press", 0.41, 0),
            ("squat-press", 0.41, 0),
            ("squat-to-press", 0.41, 0),
            ("biceps-curl-to-overhead-press", 0, 1),
            ("curl-to-press", 0, 1),
            ("hammer-curl-to-overhead-press", 0, 1),
            ("hammer-curl-to-press", 0, 1),
            ("bicep-curl-to-arnold-press", 0, 1),
            ("biceps-curl-shoulder-press", 0, 1),
            ("curl-to-overhead-press", 0, 2),
            ("overhead-shoulder-press", 0, 0),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                height = poses[:, 0, 1]
                reach = poses[:, 20, 1] - poses[:, 17, 1]
                self.assertAlmostEqual(np.ptp(height), drop, delta=0.03)
                self.assertEqual(np.count_nonzero(np.diff((reach > -0.15).astype(int)) == 1), curls)
                self.assertEqual(np.count_nonzero(np.diff((reach > 0.60).astype(int)) == 1), 1)
                self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
                # Complete the leg drive before pressing beyond the rack.
                self.assertGreater(height[np.argmax(reach > 0.22)], height.max() - 0.02)
                for mass in (0, 0.2):
                    pressure = loaded_pressure(poses, step, mass=mass, grips=(10, 20))
                    self.assertGreater(pressure[:, 1].min(), -0.055)
                    self.assertLess(pressure[:, 1].max(), 0.19)

        for mirror, active, resting in [(False, 20, 10), (True, 10, 20)]:
            side, _ = track(data, "alternating-squat-press", mirrored=mirror)
            self.assertGreater((side[:, active, 1] - side[:, active - 3, 1]).max(), 0.60)
            self.assertLess((side[:, resting, 1] - side[:, resting - 3, 1]).max(), 0.15)
        neutral, _ = track(data, "squat-press")
        self.assertLess(np.max(np.abs(neutral[:, [12, 22], 0])), 0.05)
        self.assertGreater((neutral[:, [10, 20], 1] - neutral[:, [7, 17], 1]).min(axis=1).max(), 0.60)
        arnold, _ = track(data, "bicep-curl-to-arnold-press")
        self.assertGreater(arnold[0, 22, 0], 0.95)
        self.assertLess(arnold[arnold[:, 20, 1].argmax(), 22, 0], -0.95)
        hammer, _ = track(data, "hammer-curl-to-press")
        self.assertLess(np.max(np.abs(hammer[:, 22, 0])), 0.05)

    def test_squat_variations_keep_their_range_support_and_load(self):
        data = PACK.read_bytes()
        clips = index(data)
        for key, travel, grips in [
            ("air-squat", (0.35, 0.43), ()),
            ("sumo-squat", (0.35, 0.43), ()),
            ("pli-squat", (0.22, 0.33), ()),
            ("squat-hold", (0, 0.01), ()),
            ("squat-pulse", (0.04, 0.11), ()),
            ("wide-squat-pulse", (0.04, 0.11), ()),
            ("sumo-squat-pulse", (0.04, 0.11), ()),
            ("squat-hold-with-pulse", (0.04, 0.11), ()),
            ("dumbbell-squat-pulse", (0.04, 0.11), (23,)),
            ("squat-to-pulse", (0.35, 0.43), ()),
            ("kettlebell-front-squat", (0.35, 0.43), (20,)),
            ("front-rack-squat", (0.35, 0.43), (20,)),
            ("front-squat", (0.35, 0.43), (10, 20)),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertTrue(travel[0] <= np.ptp(poses[:, 0, 1]) <= travel[1])
                self.assertLess(np.ptp(poses[:, [5, 6, 15, 16]], axis=0).max(), 0.001)
                for side in (3, 13):
                    leg = poses[:, side:side + 4].transpose(1, 0, 2)
                    self.assertLess(knee_deviation(*leg).max(), 0.07)
                pressure = loaded_pressure(poses, step, grips=grips)
                self.assertGreater(pressure[:, 1].min(), -0.055)
                self.assertLess(pressure[:, 1].max(), 0.18)
                expected_prop = {(): "none", (23,): "shared", (20,): "rack", (10, 20): "rack"}
                self.assertEqual(clips[key][0]["prop"], expected_prop[grips])
                self.assertEqual(clips[key][0].get("pairedBells", False), len(grips) == 2)
        # The pulse in a full rep needs two low positions separated by a partial rise.
        squat, _ = track(data, "squat-to-pulse")
        height = squat[:, 0, 1]
        middle = len(height) // 2
        self.assertTrue(0.05 < height[middle] - height[:middle].min() < 0.12)
        self.assertTrue(0.05 < height[middle] - height[middle:].min() < 0.12)

    def test_deep_squats_clear_the_knees_and_track_the_feet(self):
        data = PACK.read_bytes()
        for key in ("squat-to-overhead-reach", "frog-squat"):
            poses, _ = track(data, key)
            for side in (3, 13):
                with self.subTest(key=key, side=side):
                    hip, knee, ankle, toe, _, elbow, wrist, hand = poses[:, side:side + 8].transpose(1, 0, 2)
                    self.assertLess(knee_deviation(hip, knee, ankle, toe).max(), 0.07)
                    arm = np.stack([elbow, (elbow + wrist) / 2, wrist, hand])
                    self.assertGreater(segment_clearance(arm, knee, hip), 0.12)
                    self.assertGreater(segment_clearance(arm, knee, ankle), 0.12)

    def test_swings_are_driven_from_the_hips_before_the_load_floats(self):
        data = PACK.read_bytes()
        for key, load in (("kettlebell-swing", 0.2465), ("dumbbell-swing", 0.12)):
            with self.subTest(key=key):
                poses, step = track(data, key)
                top = len(poses) // 2
                hip, knee, ankle, toe = poses[:, 3:7].transpose(1, 0, 2)
                self.assertLess(knee_deviation(hip, knee, ankle, toe).max(), 0.05)
                self.assertLess(np.ptp(poses[:, 5:7], axis=0).max(), 0.001)
                self.assertLess(abs(poses[top, 23, 1] - poses[top, 1, 1]), 0.035)
                trunk = poses[:, 1] - poses[:, 0]
                thigh = knee - hip
                bend = np.arctan2(trunk[:, 2], trunk[:, 1]) + np.arctan2(thigh[:, 2], -thigh[:, 1])
                self.assertGreater(bend[0], np.deg2rad(75))
                self.assertLess(abs(bend[top]), np.deg2rad(4))
                extension = -np.gradient(bend[:top], step)
                speed = np.linalg.norm(np.gradient(poses[:top, 23], step, axis=0), axis=1)
                self.assertLess(extension.argmax(), speed.argmax())
                self.assertGreater(speed.argmax() * step, 0.36)
                pressure = loaded_pressure(poses, step, mass=load)
                self.assertTrue(np.all((-0.05 < pressure[:, 1]) & (pressure[:, 1] < 0.18)))

        # Shoulder-height 16 kg condition in PMC11698002. Use the bell
        # centre here, since the hands trace a shorter path.
        swing, step = track(data, "kettlebell-swing")
        up = swing[:len(swing) // 2 + 1]
        peak = np.linalg.norm(np.gradient(up[:, 23], step, axis=0), axis=1).max()
        self.assertLess(abs(peak - 3.90), 0.26)
        self.assertLess(abs(step * (len(up) - 1) - 0.87), 0.10)
        force, _ = ground_load(swing, step, mass=0.2465)
        self.assertLess(abs(force[:, 1].max() / 9.80665 - 1.97), 0.24)

    def test_row_sequence_and_grips(self):
        data = PACK.read_bytes()
        for key in ("alternating-dumbbell-row", "bent-over-row", "rear-delt-row",
                    "kettlebell-row", "close-grip-dumbbell-row", "renegade-row"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertGreater(np.ptp(poses[:, 20, 1]), 0.3)
                self.assertLess(np.ptp(poses[:, 1] - poses[:, 0], axis=0).max(), 0.01)
                wrist = poses[:, 19]
                self.assertLess(np.linalg.norm(wrist - poses[:, 18] - 4 * (poses[:, 20] - wrist), axis=1).max(), 0.001)
        sequence, step = track(data, "alternating-dumbbell-row")
        pressure = loaded_pressure(sequence, step, mass=0.4, grips=(10, 20))
        self.assertGreater(pressure[:, 1].min(), sequence[0, 5, 2] - 0.05)
        heights = sequence[:, [20, 10], 1] - sequence[0, [20, 10], 1]
        for part, expected in zip(np.array_split(heights, 3), [[True, False], [False, True], [True, True]], strict=True):
            np.testing.assert_array_equal(part.max(axis=0) > 0.33, expected)
            self.assertLess(part[-1].max(), 0.003)
        wide, _ = track(data, "rear-delt-row")
        narrow, _ = track(data, "close-grip-dumbbell-row")
        self.assertGreater((wide[:, 18, 0] - wide[:, 8, 0]).max(), 0.88)
        self.assertLess((narrow[:, 18, 0] - narrow[:, 8, 0]).max(), 0.50)

    def test_renegade_row_shifts_before_unloading_one_arm(self):
        poses, step = track(PACK.read_bytes(), "renegade-row")
        force, torque = ground_load(poses, step)
        # In plan view the support triangle ends on the diagonal from the
        # opposite toe to the grounded handle. Include the rising bell.
        hand = poses[:, 20]
        load = 0.1 * (np.diff(hand, n=2, axis=0) / step**2 + [0, 9.80665, 0])
        torque += np.cross(hand[1:-1], load)
        pressure = torque[:, [2, 0]] * [1, -1] / (force + load)[:, 1, None]
        boundary = support_edge(pressure, poses[1:-1, 16], poses[1:-1, 10])
        lifted = hand[1:-1, 1] > 0.085
        self.assertGreater(lifted.mean(), 0.45)
        self.assertLess((pressure[:, 0] - boundary)[lifted].max(), 0)

    def test_plank_transfers_before_a_palm_leaves_the_mat(self):
        data = PACK.read_bytes()
        for key, direction, min_fraction in [
            ("shoulder-tap", 1, 0.2), ("plank-up-down", 1, 0.2), ("plank-up-down", -1, 0.2),
            ("plank-shoulder-tap", 1, 0.5), ("plank-tap", 1, 0.5),
            ("plank-reach", 1, 0.5), ("plank-arm-reach", 1, 0.5),
            ("low-plank-to-high-plank", 1, 0.2), ("low-plank-to-high-plank", -1, 0.2),
            ("staggered-push-up", 1, 0.075), ("staggered-push-up", -1, 0.075),
            ("hand-walkout", 1, 0.18), ("hand-walkout", -1, 0.18),
            ("inchworm-walkout", 1, 0.15), ("inchworm-walkout", -1, 0.15),
        ]:
            with self.subTest(key=key, direction=direction):
                poses, step = track(data, key)
                force, torque = ground_load(poses, step)
                pressure = torque[:, [2, 0]] * [1, -1] / force[:, 1, None]
                toe, hand, wrist = (16, 10, 19) if direction == 1 else (6, 20, 9)
                airborne = poses[1:-1, wrist, 1] > 0.049
                if key == "inchworm-walkout":
                    # At either end both arms are free. Only the feet bear weight.
                    walking = poses[1:-1, hand - 1, 1] < 0.049
                    standing = airborne & ~walking
                    self.assertGreater(pressure[standing, 1].min(), -0.053)
                    self.assertLess(pressure[standing, 1].max(), 0.208)
                    airborne &= walking
                self.assertGreater(airborne.mean(), min_fraction)
                boundary = support_edge(pressure[airborne], poses[1:-1, toe][airborne], poses[1:-1, hand][airborne])
                self.assertLess((direction * (pressure[airborne, 0] - boundary)).max(), 0)
                self.assertLess(np.abs(pressure[:, 0]).max(), 0.20)
                self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 1e-5)

    def test_push_ups_allow_ankle_motion_with_a_straight_knee(self):
        data = PACK.read_bytes()
        for key in ("push-up", "triceps-push-up", "close-grip-push-up", "hand-release-push-up", "staggered-push-up"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                pitch, bend = ankle_angles(poses)
                self.assertLess(bend.max(), 34)
                self.assertGreater(np.ptp(pitch, axis=0).min(), 0.3)

    def test_push_up_starts_over_the_wrists_then_loads_the_hands(self):
        data = PACK.read_bytes()
        for key, width, flare in [
            ("push-up", (0.40, 0.50), (30, 45)),
            ("close-grip-push-up", (0.23, 0.32), (0, 25)),
            ("triceps-push-up", (0.36, 0.38), (0, 20)),
            ("hand-release-push-up", (0.40, 0.50), (30, 50)),
        ]:
            with self.subTest(key=key):
                poses, step = track(data, key)
                start = poses[0]
                self.assertLess(abs(start[7, 2] - start[9, 2]), 0.04)
                self.assertGreater(np.linalg.norm(start[7] - start[9]), 0.577)
                self.assertTrue(width[0] < start[19, 0] - start[9, 0] < width[1])
                low = poses[:, 1, 1].argmin()
                arm = poses[low, 8] - poses[low, 7]
                back = (poses[low, 0] - poses[low, 1]) / 0.52
                angle = np.degrees(np.arctan2(abs(arm[0]), arm @ back))
                self.assertTrue(flare[0] < angle < flare[1])
                force, torque = ground_load(poses, step)
                pressure = -torque[:, 0] / force[:, 1]
                # Compare just before the chest contacts the mat on a hand release.
                share = (pressure - start[6, 2]) / (start[10, 2] - start[6, 2])
                self.assertTrue(0.60 < share[0] < 0.73)
                self.assertTrue(0.72 < share[low - 2] < 0.85)
                self.assertGreater(share[low - 2], share[0] + 0.05)

    def test_staggered_push_up_switches_the_lead_only_at_the_top(self):
        poses, step = track(PACK.read_bytes(), "staggered-push-up")
        wrists = poses[:, [9, 19]]
        offset = wrists[:, 1, 2] - wrists[:, 0, 2]
        self.assertGreater(offset[0], 0.1)
        self.assertLess(offset[-1], -0.1)
        np.testing.assert_allclose(wrists[:, :, 1].min(axis=1), 0.047, atol=1e-5)
        chest = poses[:, 1, 1]
        np.testing.assert_allclose(offset[chest < 0.55], offset[0], atol=1e-5)
        low = chest.argmin()
        self.assertLess(chest[low], 0.19)
        for elbow in (8, 18):
            upper = poses[low, elbow] - poses[low, elbow - 1]
            forearm = poses[low, elbow + 1] - poses[low, elbow]
            bend = np.degrees(np.arccos(np.dot(upper, forearm) / (0.30 * 0.28)))
            self.assertTrue(85 < bend < 125)
        # The centre of pressure moves toward the hands at the bottom.
        force, torque = ground_load(poses, step)
        forward = -torque[:, 0] / force[:, 1]
        self.assertGreater(forward[low - 1], forward[0] + 0.05)

    def test_curls_keep_the_upper_arm_close_and_the_grips_distinct(self):
        data = PACK.read_bytes()
        for key in ("biceps-curl", "hammer-curl"):
            with self.subTest(key=key):
                poses, step = track(data, key)
                upper = poses[:, 18] - poses[:, 17]
                lower = poses[:, 19] - poses[:, 18]
                cosine = np.sum(upper * lower, axis=1) / (0.30 * 0.28)
                bend = np.degrees(np.arccos(cosine))
                self.assertTrue(10 < bend.min() < 22)
                self.assertTrue(130 < bend.max() < 148)
                self.assertLess(upper[:, 0].max(), 0.075)
                self.assertLess(np.ptp(upper, axis=0).max(), 0.03)
                self.assertLess(np.argmax(bend) * step, (len(bend) - 1) * step / 2)
                lateral = np.abs(poses[:, 22, 0])
                np.testing.assert_allclose(lateral, float(key == "biceps-curl"), atol=0.01)
        raised, step = track(data, "side-arm-raise")
        self.assertTrue(1.7 < step * (len(raised) - 1) < 2.5)
        self.assertLess(abs((raised[:, 19, 1] - raised[:, 17, 1]).max()), 0.025)

    def test_calf_raise_rolls_onto_the_forefoot_before_the_heel_leaves(self):
        data = PACK.read_bytes()
        for key, rise in (("calf-raise", 0.087), ("calf-bounce", 0.050)):
            with self.subTest(key=key):
                poses, step = track(data, key)
                self.assertLess(np.ptp(poses[:, [6, 16]], axis=0).max(), 0.001)
                self.assertAlmostEqual(np.ptp(poses[:, 15, 1]), rise, delta=0.006)
                pressure = loaded_pressure(poses, step, grips=(10, 20))
                raised = poses[1:-1, 15, 1] > 0.085
                self.assertGreater(pressure[raised, 1].min(), 0.14)
                self.assertLess(pressure[:, 1].max(), 0.201)
                self.assertLess(np.ptp(np.linalg.norm(poses[:, 13] - poses[:, 15], axis=1)), 0.002)

    def test_dumbbells_follow_the_press_raise_and_row_planes(self):
        data = PACK.read_bytes()
        press, step = track(data, "shoulder-press")
        peak = np.argmax(press[:, 19, 1])
        # MM-Fit session medians for the press: 47% ascent and just under
        # half the starting wrist span overhead. These are frontal measures.
        self.assertTrue(0.42 < peak / (len(press) - 1) < 0.52)
        self.assertTrue(1.7 < (len(press) - 1) * step < 2.6)
        span = press[:, 19, 0] - press[:, 9, 0]
        self.assertTrue(0.44 < span[peak] / span[0] < 0.56)
        self.assertLess(np.abs(press[peak, [9, 19], 0] - press[peak, [7, 17], 0]).max(), 0.04)
        front, _ = track(data, "front-raise")
        self.assertGreater((front[:, 20, 2] - front[:, 17, 2]).max(), 0.62)
        self.assertLess(abs((front[:, 20, 1] - front[:, 17, 1]).max()), 0.01)
        row, _ = track(data, "upright-row")
        self.assertLess((row[:, 18, 1] - row[:, 17, 1]).max(), 0)
        self.assertGreater((row[:, 18, 1] - row[:, 19, 1]).min(), 0.12)
        self.assertLess(np.ptp(row[:, 20, 2]), 0.05)
        self.assertGreater(np.ptp(row[:, 20, 1]), 0.35)

    def test_triceps_pivot_at_the_elbows_and_flies_at_the_shoulders(self):
        data = PACK.read_bytes()
        for key in ("triceps-kickback", "triceps-extension", "overhead-triceps-extension"):
            with self.subTest(key=key):
                poses, _ = track(data, key)
                self.assertLess(np.ptp(poses[:, [8, 18]], axis=0).max(), 0.005)
                self.assertGreater(np.ptp(poses[:, 20], axis=0).max(), 0.28)
        kneeling, step = track(data, "overhead-triceps-extension")
        pressure = loaded_pressure(kneeling, step, grips=(10, 20))
        self.assertLess(pressure[:, 1].max(), kneeling[0, 14, 2])
        self.assertGreater(pressure[:, 1].min(), kneeling[0, 15, 2])
        for key in ("chest-fly", "rear-delt-fly"):
            with self.subTest(key=key):
                fly, _ = track(data, key)
                self.assertGreater(np.ptp(fly[:, 20, 0] - fly[:, 10, 0]), 1)
                self.assertGreater(np.linalg.norm(fly[:, 19] - fly[:, 17], axis=1).min(), 0.558)

    def test_arm_and_leg_timing(self):
        jack, step = track(PACK.read_bytes(), "jumping-jack")
        width = jack[:, 15, 0] - jack[:, 5, 0]
        self.assertTrue(0.20 < width.min() < 0.26)
        self.assertTrue(0.69 < width.max() < 0.86)
        self.assertGreater(jack[:, 9, 1].max(), jack[:, 2, 1].max())
        self.assertTrue(0.48 < np.argmax(jack[:, 9, 1] - jack[:, 7, 1]) * step < 0.57)
        run, step = track(PACK.read_bytes(), "high-knee")
        self.assertTrue(0.29 < step * (len(run) - 1) < 0.39)
        for pose, leg, opposite in ((run[0], 13, 3), (run[-1], 3, 13)):
            self.assertGreater(pose[leg+1, 1], pose[opposite+1, 1] + 0.24)
            self.assertGreater(pose[opposite+6, 2], pose[leg+6, 2] + 0.20)

    def test_jump_squat_lands_on_the_forefoot_and_brakes(self):
        poses, step = track(PACK.read_bytes(), "jump-squat")
        [(launch, landing)] = flights(poses)
        flexion = []
        for leg in poses[:, 3:6]:
            thigh, shin = np.diff(leg, axis=0)
            flexion.append(np.degrees(np.arccos(np.dot(thigh, shin) / np.linalg.norm(thigh) / np.linalg.norm(shin))))
        deepest = np.argmax(flexion[:launch])
        brake = landing + np.argmin(poses[landing:, 0, 1])
        self.assertTrue(78 <= flexion[deepest] <= 98)
        self.assertTrue(5 <= flexion[launch] <= 15)
        self.assertTrue(16 <= flexion[landing] <= 26)
        self.assertTrue(0.38 <= (launch - deepest) * step <= 0.56)
        self.assertTrue(0.10 <= (brake - landing) * step <= 0.22)
        self.assertTrue(0.10 <= poses[landing, 0, 1] - poses[brake, 0, 1] <= 0.18)
        self.assertGreater(poses[landing, 5, 1], poses[brake, 5, 1] + 0.04)
        np.testing.assert_allclose(poses[landing:, 6], np.tile(poses[landing, 6], (len(poses) - landing, 1)), atol=1e-5)
        acceleration = np.diff(center_of_mass(poses)[:, 1], n=2) / step**2
        self.assertGreater(acceleration.min(), -9.9, "The floor cannot pull the jumper down")
