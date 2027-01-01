"""Shoulder-blade support on a 440.5 mm bench with a 21 mm cushion radius."""

from math import atan2, hypot, pi, sin
from typing import Literal

import numpy as np

from dynamics import ankle_offset, forefoot
from glute_bridges import hands_on_waist
from kinematics import (
    ANKLE, HEAD, HIP, KNEE, RIGHT, SHOE_AXIS, TOE, Demo, Points, add_clip, body, ease, sagittal,
    sample_cycle, sides, stance, unit,
)

Action = Literal["thrust", "calf", "extend", "hold"]


def swing_segment(delta: Points, angle: float, phase: float) -> Points:
    # Unwrap around the vertical shin to keep the foot moving forward.
    start = pi + atan2(-delta[2], -delta[1])
    direction = sagittal(start + phase * (angle - start))
    leg = hypot(delta[1], delta[2]) * direction
    leg[0] = delta[0]
    return leg


def straight_leg(side: Points, amount: float) -> None:
    thigh = side[KNEE] - side[HIP]
    shin = side[ANKLE] - side[KNEE]
    # Lift the thigh before swinging the shin forward.
    lag = sin(pi * amount)
    swing = amount - 0.308 * lag
    side[KNEE] = side[HIP] + swing_segment(thigh, 1.371, amount + 0.17 * lag)
    side[ANKLE] = side[KNEE] + swing_segment(shin, 1.458, swing)
    side[TOE] = side[ANKLE] + forefoot(-1.53 * swing)


def thrust(t: float, action: Action) -> Points:
    heel = leg = 0.0
    if action == "hold":
        drive = 1.0
        leg = ease(t, 0, 0.421) - ease(t, 0.559, 1)
    elif action == "extend":
        drive = ease(t, 0, 0.272) - ease(t, 0.735, 1)
        leg = ease(t, 0.231, 0.465) - ease(t, 0.542, 0.769)
    elif action == "calf":
        drive = ease(t, 0, 0.314) - ease(t, 0.686, 1)
        heel = 0.452 * (ease(t, 0.204, 0.405) - ease(t, 0.602, 0.803))
    elif action == "thrust":
        drive = ease(t, 0, 0.357) - ease(t, 0.495, 1)
    else:
        raise ValueError(f"Unknown bench bridge {action}")

    angle = 0.77 - 0.70 * drive
    up = sagittal(angle)
    feet = np.cross(RIGHT, up)
    # Roll the shoulder blades over the front edge. The contact travels
    # one radius times the angle along the shirt, keeping the pad stationary.
    chest = np.array([0, 0.4195, 0.149]) + 0.13585 * up - (0.071 + 0.021 * angle) * feet
    pose = body(chest + 0.52 * feet, -feet)
    pose[HEAD] = chest - 0.05 * feet + 0.168 * unit(-feet + (0.29 + 0.15 * drive) * up)
    hands_on_waist(pose)
    height, travel = ankle_offset(heel)
    for sign, side in sides(pose):
        stance(side, [sign * 0.142, height, 1.033 + travel], [0.079 * sign, 1, 0.35], forefoot(heel))
        side[SHOE_AXIS] = RIGHT
    if leg:
        straight_leg(pose[13:23], leg)
    return pose


def add_thrust(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: thrust(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 11, 0.50, 0.58, 3.75), demo.cues, stops=demo.stops,
             surface="crossBench", alternating=action in ("extend", "hold"))
