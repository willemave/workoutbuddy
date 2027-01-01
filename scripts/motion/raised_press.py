"""Press from a split-level support. Roll each heel about a fixed forefoot."""

from math import acos, cos, pi, sin, sqrt
from typing import Literal, NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, GRIP_AXIS, HIP, KNEE, PALM, PELVIS, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP,
    Demo, Points, add_clip, body, ease, reach, sagittal, sample_cycle, sides, unit,
)
from upper_body import rise_and_fall


class Support(NamedTuple):
    surface: Literal["step", "crossBench"]
    hands: float
    feet: float
    start_pitch: float
    end_pitch: float
    lean: float
    low: float


# Heights refer to the top of the tread or upholstery. The steeper decline
# needs a higher turnaround to leave room for the head and ankle flexion.
SUPPORTS = {
    "hands_step": Support("step", 0.18, 0, 0.677, 1.055, -0.077, 0.238),
    "hands_bench": Support("crossBench", 0.4405, 0, 0.484, 0.860, -0.187, 0.247),
    "feet_step": Support("step", 0, 0.18, 0.943, 1.284, 0.041, 0.254),
    "feet_bench": Support("crossBench", 0, 0.4405, 1.136, 1.380, 0.099, 0.285),
}
Action = Literal["hold", "press", "single", "stagger"]


def press(t: float, support: Support, action: Action) -> Points:
    lean = support.lean
    if action == "stagger":
        width, spread, flare = 0.204, 0.38, 0.625
        depth = ease(t, 0, 0.235) - ease(t, 0.255, 0.49)
        # Transfer onto the stationary hand before walking the other hand.
        shift = 0.115 * (ease(t, 0.44, 0.60) - 2 * ease(t, 0.665, 0.825) + ease(t, 0.89, 1))
        lean = 0.056
        extension = 0.578**2 - (lean + 0.046)**2
    else:
        shift = 0.0
        if action == "single":
            width, spread, flare = 0.124, 0.336, 0.57
        else:
            width, spread, flare = 0.249, 0.105, 0.764
        extension = 0.579**2 - lean**2
        lower = rise_and_fall(t, 0.52)
        depth = lower + 0.39 * lower * (1 - lower) * (2 * lower - 1)

    # Project the straight leg into the sagittal plane. Opening the feet
    # shortens that reach even though neither knee bends.
    leg = sqrt(0.86**2 - (spread - 0.105)**2)
    span = leg + 0.52
    top = 0.047 + sqrt(extension - (width - 0.185)**2)
    ball = support.feet + 0.0366
    start = forefoot(support.start_pitch)
    distance = sqrt(span**2 - (top + support.hands - ball + start[1])**2) - start[2] - lean
    toe = -0.085 - distance if support.hands else -0.036
    pitch = support.start_pitch + depth * (support.end_pitch - support.start_pitch)
    ankle = [0, ball, toe] - forefoot(pitch)
    chest = support.hands + top + (support.low - top) * depth
    axis = sagittal(acos((chest - ankle[1]) / span))
    back = np.cross(axis, RIGHT)
    across = cos(shift) * RIGHT - sin(shift) * axis
    pose = body(ankle + leg * axis, cos(shift) * axis + sin(shift) * RIGHT)
    for sign, side in sides(pose):
        side[ANKLE] = ankle + sign * spread * RIGHT
        side[KNEE] = (side[ANKLE] + side[HIP]) / 2
        side[TOE] = [sign * spread, ball, toe]
        side[SHOE_AXIS] = RIGHT
        # Retract at the bottom. During a transfer the supporting elbow
        # stays slightly bent so the other hand has room to step.
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across + 0.04 * depth * back - 1.24 * shift**2 * UP
        if action == "single" and sign < 0:
            fingers = unit(RIGHT - 0.92 * axis)
            wrist = pose[PELVIS] - 0.088 * RIGHT + 0.1255 * back + 0.057 * axis
            reach(side, wrist, back - 0.93 * RIGHT, fingers)
            side[GRIP_AXIS] = unit(np.cross(fingers, back))
            continue
        wrist = np.array([sign * width, support.hands + 0.047, toe + distance])
        if action == "stagger":
            step = ease(t, 0.57, 0.69) if sign < 0 else 1 - ease(t, 0.803, 0.923)
            wrist += [0, 0.07 * sin(pi * step), 0.092 * (step - 0.5)]
        fingers = PALM - 0.019 * RIGHT if action == "single" else PALM
        reach(side, wrist, [sign * flare, 0.12 * depth, -1], fingers)
    return pose


def add_raised_press(library: dict, demo: Demo, *, setup: str, action: Action) -> None:
    support = SUPPORTS[setup]
    if action == "hold":
        poses = np.repeat(press(0, support, action)[None], 2, axis=0)
    else:
        if action == "stagger" and setup != "feet_bench":
            raise ValueError("Staggered presses need both feet on the bench")
        if action not in ("press", "single", "stagger"):
            raise ValueError(f"Unknown raised press {action}")
        poses = sample_cycle(lambda t: press(t, support, action), demo.seconds)
    view = (demo.yaw, 9, 0.49, -0.5 if support.hands else 0.56, 3.8)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops,
             alternating=action == "stagger", surface=support.surface)
