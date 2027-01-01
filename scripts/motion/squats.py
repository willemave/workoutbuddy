"""Two-foot squats and pickups. Distances in metres and angles in radians."""

from collections.abc import Callable
from math import acos, cos, pi, sin, sqrt
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HEAD, RIGHT, SHOULDER, UP, ClipOptions, Demo, Points,
    add_clip, arm, bake, body, ease, grip, phases, reach, sagittal, sample_cycle, sides, stance, unit,
)
from lower_body import chest_hold, guard
from momentum import balance_lift, balance_stride, center_of_mass


def planted(height: float, back: float, pitch: float, width: float, turnout: float, knees: float) -> Points:
    pose = body([0, height, -back], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + 0.05 * sagittal(pitch) + 0.168 * sagittal(0.64 * pitch)
    for sign, side in sides(pose):
        sole = [0.16 * sign * sin(turnout), -0.044, 0.16 * cos(turnout)]
        stance(side, [sign * width, 0.08, 0], [sign * knees, 0, 1], sole)
    return pose


def rack_to_overhead(side: Points, lift: float, *, sign: int = 1) -> None:
    # The offset bell stacks over the elbow in the rack and the shoulder at
    # lockout. Keep the wrist straight as the forearm turns under the handle.
    angle = 0.657 + (pi - 0.657) * lift
    plane = 0.162 + 0.828 * lift
    arc = np.array([sign * sin(angle) * sin(plane), -cos(angle), sin(angle) * cos(plane)])
    lockout = np.array([-sign * 0.095, 0, 0.18])
    upper = unit(arc + lift**1.5 * lockout)
    forearm = unit((1 - lift) * np.array([-sign * 0.42, 1, 0.19]) + lift * (UP + lockout))
    arm(side, upper, forearm)
    axis = np.array([-sign * (0.456 + 0.539 * lift), 0, -1 + 0.474 * lift])
    side[GRIP_AXIS] = unit(axis - forearm * np.dot(axis, forearm))


def press_bells(pose: Points, left: float, right: float) -> None:
    for (sign, side), lift in zip(sides(pose), (left, right), strict=True):
        side[SHOULDER, 1] += 0.025 * lift
        rack_to_overhead(side, lift, sign=sign)


def frog(t: float) -> Points:
    # Keep both sets of fingertips planted as the hips rise.
    depth = sin(pi * t)**2
    height = 0.87 - 0.412 * depth
    pitch = acos((0.714 - 0.005 * depth - height) / 0.52)
    pose = planted(height, 0.247 - 0.045 * depth, pitch, 0.272, 0.429, 0.515)
    for sign, side in sides(pose):
        reach(side, [sign * 0.207, 0.164, 0.18], [-sign * 1.1, 0, -1], -UP)
        side[GRIP_AXIS] = FORWARD
    return pose


def overhead(t: float) -> Points:
    depth = ease(t, 0.012, 0.34) - ease(t, 0.353, 0.677)
    lift = ease(t, 0.33, 0.676) - ease(t, 0.69, 0.997)
    pitch = 0.086 * (1 - depth) + acos(0.289 / 0.52) * depth
    pose = planted(0.91 - 0.471 * depth, 0.012 + 0.166 * depth, pitch, 0.30, 0.378, 0.355)
    # Swing forward to clear the thighs, touch between the feet and finish
    # with the hands directly above the shoulders.
    forward = 4 * depth * (1 - depth) * (1 - lift)
    swing = pi * (1 - lift)
    upper = sagittal(swing - 0.025 - 0.065 * depth - 0.212 * forward)
    lower = sagittal(swing - 0.27 + 0.06 * depth - 0.31 * forward)
    elbow_out = 0.215 - 0.34 * depth - 0.035 * lift
    wrist_out = 0.182 - 0.352 * depth - 0.37 * lift
    for sign, side in sides(pose):
        arm(side, unit(upper + sign * elbow_out * RIGHT), unit(lower + sign * wrist_out * RIGHT))
    return pose


def pickup(t: float) -> Points:
    # At the bottom shoulder height minus the loaded arm drop equals
    # the plate radius. The elbows pass outside the knees.
    depth = sin(pi * t)**2
    pitch = 0.024 * (1 - depth) + acos(0.249 / 0.52) * depth
    pose = planted(0.925 - 0.505 * depth, 0.197 * depth - 0.015, pitch, 0.196, 0.337, 0.391)
    # Arc the plates around the thighs before the weights pass the knees.
    width = 0.307 + 0.112 * depth + 0.035 * sin(pi * depth)
    for sign, side in sides(pose):
        hand = pose[CHEST] + [sign * width, -0.634 + 0.049 * depth, 0.055 - 0.079 * depth]
        grip(side, hand, [sign, 0, 0.735], FORWARD)
    return pose


def deadlift(t: float) -> Points:
    depth = sin(pi * t)**2
    pitch = 0.045 * (1 - depth) + acos(0.299 / 0.52) * depth
    pose = planted(0.917 - 0.315 * depth, 0.237 * depth - 0.012, pitch, 0.248, 0.31, 0.437)
    return hang_bell(pose, depth, 0.259 - 0.127 * depth)


def hang_bell(pose: Points, depth: float, z: float) -> Points:
    # A narrow grip keeps both hands inside the horns as the elbows straighten.
    grip_offset = 0.061
    drop = sqrt((0.647 + 0.0025 * depth)**2 - (0.185 - grip_offset)**2 - (z - pose[CHEST, 2])**2)
    pose[23] = [0, pose[CHEST, 1] - drop, z]
    for sign, side in sides(pose):
        grip(side, pose[23] + sign * grip_offset * RIGHT, [sign, -0.1, 0.04], -sign * RIGHT)
    return pose


class SquatPath(NamedTuple):
    """Ankle half-spacing, toe angle, knee pole and the pelvis and trunk path."""
    width: float
    turnout: float
    knees: float
    standing: tuple[float, float, float]
    travel: tuple[float, float, float]

    def pose(self, depth: float) -> Points:
        height, back, pitch = self.standing
        drop, shift, bend = self.travel
        return planted(height - drop * depth, back + shift * depth, pitch + bend * depth,
                       self.width, self.turnout, self.knees)


REACH = SquatPath(0.22, 0.213, 0.192, (0.925, 0.028, 0.05), (0.371, 0.198, 0.60))
STANDARD = SquatPath(0.207, 0.236, 0.211, (0.925, 0.031, 0.04), (0.386, 0.169, 0.612))
GOBLET = SquatPath(0.218, 0.284, 0.245, (0.925, 0.032, 0.035), (0.411, 0.14, 0.473))
CLOSE = SquatPath(0.085, 0.05, 0.038, (0.933, 0.028, 0.03), (0.358, 0.147, 0.508))
RACK = SquatPath(0.198, 0.166, 0.18, (0.925, 0.035, 0.025), (0.38, 0.15, 0.501))

WIDE = SquatPath(0.31, 0.50, 0.51, (0.90, 0.021, 0.041), (0.372, 0.146, 0.52))
PLIE = SquatPath(0.344, 0.73, 0.88, (0.9, 0.001, 0.012), (0.26, 0.051, 0.094))


def calf_squat(path: SquatPath, seconds: float, roll: float, upper: Callable[[Points, float], None]) -> Points:
    # Move pressure onto the balls of both feet before the heels rise.
    def transfer(t: float) -> float:
        return ease(t, 0.53, 0.64) - ease(t, 0.946, 1)

    height, back, pitch = path.standing
    drop, shift, bend = path.travel
    out, front = sin(path.turnout), cos(path.turnout)

    def frame(t: float) -> Points:
        depth = ease(t, 0, 0.303) - ease(t, 0.317, 0.62)
        lift = ease(t, 0.621, 0.789) - ease(t, 0.811, 0.972)
        foot = forefoot(roll * lift)
        y = height - 0.044 - foot[1] - drop * depth - 0.005 * transfer(t) + 0.002 * lift
        pose = body([0, y, -back - shift * depth], sagittal(pitch + bend * depth))
        upper(pose, t)
        for sign, side in sides(pose):
            toe = [sign * (path.width + 0.16 * out), 0.036, 0.16 * front]
            sole = np.array([sign * foot[2] * out, foot[1], foot[2] * front])
            stance(side, toe - sole, [sign * path.knees, 0, 1], sole)
        return pose

    poses = sample_cycle(frame, seconds)
    phase = np.arange(len(poses) - 1) / (len(poses) - 1)
    support = [0.053 + 0.106 * transfer(t) for t in phase]
    return balance_lift(poses, seconds, path.knees, load=0, support_z=np.array(support))


def full(t: float) -> float:
    # Match the lower half of the optical squat cycles (0.36 s down,
    # 0.33 s up) without dwelling at the bottom. Slow the loaded versions.
    return sin(pi * (t - 0.019 * sin(pi * t)))**4.44


def hands_up(pose: Points, _: float) -> None:
    guard(pose)


def arms_forward(pose: Points, _: float) -> None:
    for sign, side in sides(pose):
        arm(side, unit([0.125 * sign, -0.075, 1]), unit([-0.14 * sign, 0.12, 1]))
        side[GRIP_AXIS] = -sign * RIGHT


def goblet(pose: Points, _: float) -> None:
    pose[23] = pose[CHEST] + [0, 0.062, 0.228]
    for sign, side in sides(pose):
        hand = unit([-sign * 0.53, 0.61, 0.76])
        horn = pose[23] + [sign * 0.122, -0.061, 0]
        reach(side, horn - 0.07 * hand, [sign * 0.32, -1, 0.04], hand)
        side[GRIP_AXIS] = UP


def dumbbell_at_chest(pose: Points, _: float) -> None:
    chest_hold(pose)
    pose[23] = pose[[10, 20]].mean(axis=0)


def single_rack(pose: Points, depth: float) -> None:
    rack_to_overhead(pose[13:23], 0)
    arm(pose[3:13], unit([-0.47, -1, 0.18 + 0.43 * depth]), unit([-0.17, -1, 0.35 + 0.75 * depth]))


def swing_up(pose: Points, depth: float) -> None:
    angle = pi - 1.58 * depth
    for sign, side in sides(pose):
        upper = sagittal(angle + 0.038) + 0.185 * sign * RIGHT
        lower = sagittal(angle - 0.142) + sign * (0.10 - 0.22 * depth) * RIGHT
        arm(side, unit(upper), unit(lower))
        side[GRIP_AXIS] = unit((1 - depth) * side[GRIP_AXIS] - depth * sign * RIGHT)


def rack_and_reach(pose: Points, depth: float) -> None:
    rack_to_overhead(pose[13:23], 0)
    arm(pose[3:13], unit([-0.39, -1 + 0.72 * depth, 0.16 + 0.82 * depth]),
        unit([-0.128, -0.81 + 1.22 * depth, 0.324 + 0.72 * depth]))


def double_rack(pose: Points, _: float) -> None:
    rack_to_overhead(pose[13:23], 0)
    mirror_grip(pose)


def mirror_grip(pose: Points) -> None:
    # Mirror elbow to hand, including the thumb axis of the grip.
    pose[8:11] = pose[18:21] * [-1, 1, 1]
    pose[12] = pose[22] * [-1, 1, 1]


def forearms_out(pose: Points, _: float) -> None:
    guard(pose, 0.82)


def smooth(t: float) -> float:
    return sin(pi * t)**2


def pulse(t: float) -> float:
    return 0.75 + 0.243 * smooth(t)


def hold(t: float) -> float:
    return 0.969 + 0.007 * smooth(t)


pause_low = phases((0, 0), (0.434, 1), (0.586, 1), (1, 0))
short_pulse = phases((0, 0.79), (0.54, 0.94), (1, 0.79))
hold_pulse = phases((0, 0.972), (0.34, 0.972), (0.5, 0.795), (0.66, 0.972), (1, 0.972))
squat_pulse = phases((0, 0), (0.33, 1), (0.49, 0.76), (0.65, 1), (1, 0))


class Squat(NamedTuple):
    path: SquatPath
    arms: Callable[[Points, float], None]
    depth: Callable[[float], float] = full

    def __call__(self, t: float) -> Points:
        amount = self.depth(t)
        pose = self.path.pose(amount)
        self.arms(pose, amount)
        return pose


def add_squat(library: dict, demo: Demo, *, stance: str, arms: str, depth: str) -> None:
    paths = {"reach": REACH, "standard": STANDARD, "wide": WIDE, "goblet": GOBLET,
             "rack": RACK, "plie": PLIE, "close": CLOSE}
    depths = {"smooth": smooth, "full": full, "hold": hold, "pulse": pulse, "short_pulse": short_pulse,
              "pause_low": pause_low, "hold_pulse": hold_pulse, "squat_pulse": squat_pulse}
    # Keep each grip with its equipment even when the stance or range changes.
    grips: dict[str, tuple[Callable[[Points, float], None], ClipOptions]] = {
        "swing_up": (swing_up, {}),
        "hands_up": (hands_up, {"relaxedHands": True}),
        "forearms_out": (forearms_out, {"relaxedHands": True}),
        "rack_and_reach": (rack_and_reach, {"prop": "rack"}),
        "double_rack": (double_rack, {"prop": "rack", "pairedBells": True}),
        "dumbbell_at_chest": (dumbbell_at_chest, {"prop": "shared"}),
        "single_rack": (single_rack, {"prop": "rack"}),
    }
    action, equipment = grips[arms]
    move = Squat(paths[stance], action, depths[depth])
    add_clip(library, demo.key, demo.seconds, sample_cycle(move, demo.seconds),
             (demo.yaw, 8, 0.87, 0.085, 3.84), demo.cues, stops=demo.stops, surface="floor", **equipment)


def add_squats(library: dict) -> None:
    library["frog-squat"].update(cues=["Fingertips down", "Bend your knees", "Sit between heels", "Lift your hips"])
    library["dumbbell-squat"].update(pairSize="large",
        cues=["One in each hand", "Sit back", "Touch down beside feet", "Push up"])
    library["squat-to-overhead-reach"].update(
        stops=[0, 0.27, 0.51, 0.75], cues=["Feet wide", "Reach to the floor", "Drive through your feet", "Reach overhead"],
    )
    for key, motion, seconds, camera in [
        ("squat", Squat(REACH, arms_forward), 2, [0, 0.87, 0.119, 3.75]),
        ("bodyweight-squat", Squat(STANDARD, hands_up), 2.04, [0, 0.87, 0.047, 3.63]),
        ("goblet-squat", Squat(GOBLET, goblet), 2.825, [0, 0.87, 0.1, 3.67]),
        ("kettlebell-squat", Squat(RACK, single_rack), 2.85, [0, 0.87, 0.09, 3.7]),
        ("close-stance-single-dumbbell-squat", Squat(CLOSE, dumbbell_at_chest), 2.75, [0, 0.87, 0.1, 3.69]),
        ("dumbbell-squat", pickup, 3.25, [0, 0.82, 0.15, 3.76]),
        ("kettlebell-deadlift", deadlift, 3.25, [0, 0.86, 0.12, 3.66]),
        ("frog-squat", frog, 2.32, [0, 0.46, 0.09, 2.615]),
        ("squat-to-overhead-reach", overhead, 3.45, [0, 1, 0.1, 4.07]),
    ]:
        clip = library[key]
        clip.update(duration=seconds, relaxedHands=key in ("bodyweight-squat", "kettlebell-squat"))
        poses = sample_cycle(motion, seconds)
        if motion is overhead:
            # Counter the angular impulse of both arms swinging overhead.
            path = center_of_mass(poses[:-1])
            path[:, 0] = 0
            path[:, 2] = 0.05
            poses = balance_stride(poses[:-1], path, np.array([-0.086, 0.086]), seconds)
        bake(clip, poses, camera)
