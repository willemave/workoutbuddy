"""Side steps through a two-foot stance, with a trailing tap or a lifted shoe."""

from math import cos, pi, sin
from typing import NamedTuple

import numpy as np

from kinematics import (
    ANKLE, CHEST, FORWARD, RIGHT, SHOE_AXIS, SHOULDER, TOE, Demo, Points,
    add_clip, arm, body, ease, sagittal, sides, unit,
)
from lower_body import guard
from steps import StraightStep, foot, straight_steps, turn_foot


class Slide(NamedTuple):
    half_width: float
    crossover: float
    trail: float
    clearance: float
    side_height: float
    center_height: float
    side_pitch: float
    center_pitch: float
    lean: float
    twist: float


SLIDES = {
    "ice": Slide(0.287, 0.039, 0.494, 0.149, 0.6737, 0.912, 1.195, 0.352, 0.278, 0.854),
    "walk": Slide(0.252, 0.124, 0.382, 0.058, 0.878, 0.983, 0.46, 0.142, 0.179, 0.378),
    "squat": Slide(0.26, -0.025, 0.435, 0.058, 0.873, 0.798, 0.601, 0.534, 0.183, 0.234),
    "side": Slide(0.287, -0.464, 0.181, 0, 0.738, 0.921, 1.153, 0.351, 0.29, 0.547),
    "rainbow": Slide(0.269, 0.072, 0.451, 0, 0.913, 0.975, 0.302, 0.14, 0.066, 0.225),
}


def sweep_shoe(side: Points, sign: int, t: float, action: str) -> None:
    # Unweight the toe before the sweep. The wide side squat taps in place
    # of crossing the stance leg, so that shoe turns inward with the knee.
    style = SLIDES[action]
    behind = 1 - ease(t, 0.065, 0.417)
    air = ease(t, 0.039, 0.25) - ease(t, 0.25, 0.442)
    x = style.half_width - (2 * style.half_width + style.crossover) * behind
    z = 0.16 - style.trail * behind * (2 - behind)
    if action == "side":
        roll = 0.301 * behind + 0.225 * air
        yaw = 0.455 - 1.111 * behind
    else:
        roll = (1.022 + 1.354 * style.clearance) * behind + 0.419 * air
        yaw = 0.455 + 0.39 * behind
    foot(side, sign * x, 0.106 * air + style.clearance * behind, z, roll)
    turn_foot(side, sign * yaw)
    tilt = sign * 0.36 * (ease(t, 0.121, 0.236) - ease(t, 0.293, 0.422))
    axis = side[SHOE_AXIS]
    normal = unit(np.cross(side[TOE] - side[ANKLE], axis))
    side[SHOE_AXIS] = cos(tilt) * axis + sin(tilt) * normal


def sweep_arms(pose: Points, shift: float, action: str) -> None:
    if action == "walk":
        guard(pose)
        return
    dip = shift**2
    for sign, side in sides(pose):
        if action == "squat":
            upper = [0.372 * sign - 0.386 * shift, -1, 0.25]
            lower = [-0.392 * sign - 0.391 * shift, 0.764 - 0.635 * dip - 0.26 * shift * sign, 1]
        elif action == "rainbow":
            angle = -1.835 * shift + 0.283 * sign
            elbow = angle - 0.179 * sign - 0.384 * shift
            upper = [sin(angle), cos(angle), 0.264 + 2.706 * dip - 1.909 * dip**2]
            lower = [sin(elbow), cos(elbow), 0.36 - 0.10 * dip]
        elif sign * shift > 0:
            # Sweep the opposite hand down, leaving room for the bent knee.
            angle = 1.008 + 2.352 * dip
            upper = [sign * (0.39 - 0.385 * dip), -0.781 - 0.18 * dip, 0.30 - 0.346 * dip]
            lower = [sign * (-0.41 + 0.29 * dip), cos(angle), sin(angle)]
        else:
            upper = [sign * (0.39 + 0.392 * dip), -0.781 + 0.97 * dip, 0.30 - 0.96 * dip]
            lower = [sign * (-0.41 + 1.31 * dip), cos(1.008) - 0.22 * dip, sin(1.008) - 1.521 * dip]
        arm(side, unit(upper), unit(lower))


def transfer(t: float, action: str) -> StraightStep:
    style = SLIDES[action]
    shift = cos(pi * t)
    pitch = style.center_pitch + (style.side_pitch - style.center_pitch) * shift**2
    spine = unit(sagittal(pitch) - style.lean * shift * RIGHT)
    across = unit(np.cross(spine, FORWARD - style.twist * shift * RIGHT))
    pose = body([0, 0, 0], spine)
    for sign, side in sides(pose):
        sweep_shoe(side, sign, t if sign > 0 else 1 - t, action)
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
    sweep_arms(pose, shift, action)
    # Transfer pressure only during the double-support interval.
    pressure = (style.half_width + 0.021) * (2 * ease(t, 0.435, 0.565) - 1)
    height = style.center_height + (style.side_height - style.center_height) * shift**2
    return pose, (pressure, height, 0.066)


def add_skating_step(library: dict, demo: Demo, *, action: str) -> None:
    poses = straight_steps(lambda t: transfer(t, action), demo.seconds, alternating=True)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 8, 0.88, 0, 3.82), demo.cues,
             surface="floor", stops=demo.stops, alternating=True, relaxedHands=True)
