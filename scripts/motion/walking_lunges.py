"""Walking lunges in the moving floor's frame, from heel strike to heel strike."""

from math import cos, pi, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from dynamics import ankle_offset, forefoot
from kinematics import (
    ANKLE, FORWARD, RIGHT, SHOE_AXIS, TOE, ClipOptions, Demo, Points,
    add_clip, arm, body, ease, sagittal, sides, unit,
)
from medicine_ball import hold
from momentum import balance_carry, balance_stride, center_of_mass
from steps import StraightStep

STEP = 0.874
HALF_WIDTH = 0.106
OFF = 0.359
HEEL = -0.175
REAR = 1.35


def swing_path() -> CubicSpline:
    # The foot passes from toe to heel in the air. Using the planted
    # shoe's rolling pivot here would abruptly reverse ankle velocity.
    height, roll = ankle_offset(HEEL)
    return CubicSpline(
        [OFF, 0.40, 0.455, 0.50, 0.57, 0.665, 0.735, 0.815, 0.90, 0.945, 1],
        [ankle_offset(REAR), (0.231, 0.178), (0.287, 0.337), (0.302, 0.49), (0.304, 0.641),
         (0.24, 0.791), (0.177, 0.928), (0.148, 1.176), (0.141, 1.473), (0.135, 1.634),
         (height, 2 * STEP + roll)],
        bc_type="clamped",
    )


SWING = swing_path()


def step(elapsed: float, turn: bool) -> StraightStep:
    # Slow the legs through the turn while the camera keeps a constant speed.
    t = elapsed
    if turn:
        t += 0.111 * (sin(2 * pi * (0.307 - elapsed)) - sin(2 * pi * 0.307))
    drive = 2 * pi * (t - 0.198)
    height = 0.849 - 0.180 * cos(drive) - 0.008 * cos(2 * drive)
    height -= 0.027 * (1 - ease(t, 0, 0.08) + ease(t, 0.826, 1))
    up = sagittal(0.047 + 0.065 * (1 + cos(drive)))
    pose = body([0, 0, 0], up)
    for sign, side in sides(pose):
        back = 0.073 * sign * cos(pi * (t - 0.155))
        arm(side, unit(0.231 * sign * RIGHT - sagittal(back + 0.055)),
            unit(0.168 * sign * RIGHT - sagittal(back - 0.148)))
    if turn:
        # Account for the arms lifting without lifting the hips out of the lunge.
        before = center_of_mass(pose[None])[0, 1]
        reach = ease(elapsed, 0, 0.24) - ease(elapsed, 0.374, 0.61)
        twist = ease(elapsed, 0.019, 0.30) - ease(elapsed, 0.314, 0.597)
        hold(pose, up, 0.754 * twist, 2.79 - 1.21 * reach, 0.675 + 0.701 * reach, 0.324 - 0.212 * reach)
        height += center_of_mass(pose[None])[0, 1] - before

    lead = HEEL * (1 - ease(t, 0, 0.108)) + 0.91 * ease(t, 0.70, 1)
    rear = 0.91 + (REAR - 0.91) * ease(t, 0, 0.205)
    rear += 0.113 * ease(t, OFF, 0.454) + (HEEL - REAR - 0.113) * ease(t, 0.482, 0.912)
    z = STEP * (0.5 - elapsed)
    for sign, side in sides(pose):
        angle = lead if sign > 0 else rear
        y, roll = SWING(t) if sign < 0 and t > OFF else ankle_offset(angle)
        origin = z if sign > 0 else z - STEP
        side[ANKLE] = [sign * HALF_WIDTH, y, origin + roll]
        side[TOE] = side[ANKLE] + forefoot(angle)
        side[SHOE_AXIS] = RIGHT

    # Take the forward load sooner when the arms reach past the knee.
    load, land = (0.738, 0.05) if turn else (0.626, 0.099)
    share = load * ease(t, 0, land) + (1 - load) * ease(t, 0.199, OFF)
    pressure = -0.041 + 0.034 * ease(t, 0.03, 0.154) + 0.084 * ease(t, 0.422, 0.596) + 0.103 * ease(t, 0.627, 0.856)
    return pose, (HALF_WIDTH * (2 * share - 1), height, z + pressure * share + (0.18 - STEP) * (1 - share))


def walking_lunge(seconds: float, turn: bool) -> Points:
    count = round(seconds * 144)
    samples = [step(t, turn) for t in np.arange(count) / count]
    poses, path = map(np.stack, zip(*samples))
    stride = balance_stride(poses, path, np.zeros((count, 2)), seconds)[:-1]
    if turn:
        stride[:, 23] += stride[:, 0]
    # Keep the knee pointing forward when the trailing shoe passes vertical.
    grips = (23,) if turn else (10, 20)
    return balance_carry(stride, seconds, path, grips, FORWARD, load=0.10, alternating=True)


def add_walking_lunge(library: dict, demo: Demo, *, action: Literal["carry", "turn"]) -> None:
    options: ClipOptions = {"alternating": True, "surface": "floor", "stepLength": STEP}
    if action == "carry":
        options.update(prop="pair", pairSize="regular")
    elif action == "turn":
        options.update(prop="medicineBall")
    else:
        raise ValueError("Unknown walking lunge")
    poses = walking_lunge(demo.seconds, action == "turn")
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 0.86, 0, 3.86),
             demo.cues, stops=demo.stops, **options)
