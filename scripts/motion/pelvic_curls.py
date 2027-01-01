"""Supine pelvic curls, from palm-assisted hip lifts to an unbraced roll."""

from math import pi, sin
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from core_floor import raised_leg, roll_up, rolled_back, sweep_leg
from kinematics import CHEST, PELVIS, SHOE_AXIS, TOE, Demo, Points, add_clip, ease, sides, unit
from situps import reach_up

Action = Literal["hip", "tuck", "bent", "extend", "drop", "flutter", "straight", "twist"]


def unbraced(t: float) -> tuple[Points, float]:
    # With no hand support, fold further before lifting and keep the ribs on the mat.
    fold = ease(t, 0.012, 0.372) - ease(t, 0.654, 0.99)
    roll = ease(t, 0.295, 0.505) - ease(t, 0.515, 0.72)
    pitch = -pi / 2 + 0.044 - 0.1498 * roll - 0.015 * sin(pi * roll)
    height = 0.125 - 0.0011 * roll + 0.010 * roll**2
    height += 0.0002 * sin(pi * roll)**2 - 0.00005 * sin(2 * pi * roll)
    pose, bend = rolled_back(roll, pitch, height, 0.0054 * roll)
    reach_up(pose, -0.975, 0.172)
    for sign, side in sides(pose):
        fit_leg(side, sign, 1.298 - 1.615 * fold - 0.428 * roll, 0.073 + 0.14 * roll)
    return pose, bend


def fit_leg(side: Points, sign: int, hip: float, knee: float) -> None:
    raised_leg(side, hip, knee, 0.35)
    sweep_leg(side, hip + knee / 2, sign * 0.039)


def lift(t: float, action: Action) -> tuple[Points, float]:
    if action == "straight":
        return unbraced(t)
    fold = ease(t, 0.015, 0.39) - ease(t, 0.654, 0.985)
    roll = ease(t, 0.228, 0.493) - ease(t, 0.522, 0.79)
    reach = ease(t, 0.252, 0.507) - ease(t, 0.548, 0.73)
    pose, bend = roll_up(roll)
    for sign, side in sides(pose):
        if action == "hip":
            fit_leg(side, sign, 0.17 - 0.895 * fold + 0.426 * reach, 1.32 - 1.07 * reach)
        elif action == "tuck":
            fit_leg(side, sign, 0.17 - 0.974 * fold + 0.087 * reach, 1.32 - 0.652 * reach)
        elif action == "bent":
            fit_leg(side, sign, 1.03 - 1.66 * fold, 0.352 + 1.075 * fold - 0.391 * reach)
        elif action == "extend":
            start = ease(t, 0.01, 0.317)
            rise = ease(t, 0.231, 0.461)
            lower = ease(t, 0.545, 0.796)
            tuck = ease(t, 0.811, 0.987)
            hip = 0.172 - 0.798 * start + 0.375 * rise + 1.568 * lower - 1.145 * tuck
            fit_leg(side, sign, hip, 1.27 - 1.16 * rise + 1.16 * tuck)
        elif action in ("drop", "flutter"):
            # Both legs meet in the tuck. For flutters lower only the other leg on exit.
            low = action == "drop" or (sign < 0) == (t < 0.5)
            hip = (1.319 if low else 0.064) * (1 - fold) - 0.46 * fold + 0.213 * reach
            fit_leg(side, sign, hip, 0.09 + 0.745 * fold - 0.355 * reach)
        elif action == "twist":
            fit_leg(side, sign, 0.017 - 0.327 * roll, 0.093 + 0.08 * roll)
            axis = unit(pose[CHEST] - pose[PELVIS])
            rotation = Rotation.from_rotvec(0.35 * reach * axis)
            side[:TOE + 1] = pose[PELVIS] + rotation.apply(side[:TOE + 1] - pose[PELVIS])
            side[SHOE_AXIS] = rotation.apply(side[SHOE_AXIS])
        else:
            raise ValueError(f"Unknown pelvic curl: {action}")
    return pose, bend


def add_roll(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses, bends = zip(*(lift(t, action) for t in times))
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 16, 0.565, -0.02, 3.5),
             demo.cues, stops=demo.stops, spineBend=bends, headOnMat=True, alternating=action in ("twist", "flutter"))
