"""High plank with a crossing leg, either holding both hands down or opening over one arm."""

from math import asin, cos, pi, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from climbers import drive_leg, support
from kinematics import (
    ANKLE, HIP, KNEE, RIGHT, SHOE_AXIS, SOLE, TOE, UP, Demo, Points, add_clip, ease, glide, sample_cycle, unit,
)
from pikes import straight_fold
from plank_turns import turn


def thread(t: float) -> Points:
    depth = 0.85 * glide(t / 0.694, ramp=0.315)
    pose = support(depth, "cross", 0)
    side = pose[13:23]
    drive_leg(side, depth, "cross")
    if t <= 0.562:
        return pose

    # Unfold through the gap below the chest. Raise the heel through the middle
    # of the swing so the outside edge clears the floor as the ankle turns.
    u = glide((t - 0.562) / 0.438, ramp=0.332)
    thigh = unit(side[KNEE] - side[HIP])
    shin = unit(side[ANKLE] - side[KNEE])
    pitch = asin(shin @ unit(side[TOE] - side[ANKLE]))
    thigh = unit((1 - u) * thigh + u * np.array([-0.853, -0.378, 0.326]))
    shin = unit((1 - u) * shin + u * np.array([-0.89, -0.443, 0.111]) + 0.188 * sin(pi * u) * UP)
    lateral = unit(np.cross(thigh, shin))
    side[KNEE] = side[HIP] + 0.43 * thigh
    side[ANKLE] = side[KNEE] + 0.43 * shin
    side[SHOE_AXIS] = lateral
    foot = cos(pitch) * np.cross(shin, lateral) + sin(pitch) * shin
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * foot
    return pose


# Start with the weight on the supporting hand before bending the opposite knee.
PLANK = turn(0)
TRANSFER = turn(0.30, temple_dip=0)
KNOTS = [0, 0.16, 0.32, 0.5, 0.71, 0.85, 1]
THIGH = CubicSpline(KNOTS, [
    unit(TRANSFER[4] - TRANSFER[3]), [0.16, -0.55, -0.8], [0.446, -0.746, -0.449],
    [0.766, -0.531, 0.15], [0.91, -0.24, 0.33], [0.947, -0.134, 0.26], [0.954, -0.102, 0.28],
])
BEND = CubicSpline(KNOTS, [0, 0.79, 1.50, 1.82, 1.025, 0.43, 0.16])


def sweep(t: float) -> Points:
    # Counterbalance the leg over the wrist-to-toe diagonal, most at the tuck.
    u = glide((t - 0.31) / 0.69, ramp=0.235)
    pose = turn(t, temple_dip=0, countershift=0.032 * sin(pi * u)**2)
    if u == 0:
        return pose
    side = pose[3:13]
    thigh = unit(THIGH(u))
    roll = pi / 2 * glide(u, ramp=0.17)
    axis = cos(roll) * RIGHT + sin(roll) * UP
    axis = unit(axis - thigh * np.dot(axis, thigh))
    shin = Rotation.from_rotvec(axis * BEND(u)).apply(thigh)
    side[KNEE] = side[HIP] + 0.43 * thigh
    side[ANKLE] = side[KNEE] + 0.43 * shin

    # Roll the shoe off the ball before it follows the shin.
    blend = glide(u / 0.455, ramp=0.23)
    across = unit((1 - blend) * RIGHT + blend * axis)
    forward = unit(np.cross(shin, axis) + 0.118 * shin)
    foot = (1 - blend) * unit(TRANSFER[6] - TRANSFER[5]) + blend * forward
    side[SHOE_AXIS] = across
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * unit(foot - np.dot(foot, across) * across)
    return pose


def sweep_to_dog(t: float) -> Points:
    if t < 0.64:
        return sweep(min(t, 0.64 - t) / 0.32)
    lift = ease(min(t - 0.64, 1 - t), 0, 0.18)
    return straight_fold(PLANK, lift, heel=0.21, flare=0.57)


def add_plank_kick(library: dict, demo: Demo, *, action: Literal["under", "sweep", "dog"]) -> None:
    paths = {
        "under": lambda t: thread(2 * min(t, 1 - t)),
        "sweep": lambda t: sweep(2 * min(t, 1 - t)),
        "dog": sweep_to_dog,
    }
    poses = sample_cycle(paths[action], demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 20, 0.45, 0.04, 3.77),
             demo.cues, stops=demo.stops, alternating=True)
