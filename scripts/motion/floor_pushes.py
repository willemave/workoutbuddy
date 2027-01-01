"""Push-ups distinguished by hand placement and the movement after the press."""

from collections.abc import Callable
from math import asin, cos, pi, sin
from typing import Literal, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from blast_off import TAP, plank_press
from climbers import knee_drive
from floor_work import push_up, shoulder_tap
from kinematics import (
    CHEST, ELBOW, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, PELVIS, SHOE_AXIS, SHOULDER, TOE, UP, WRIST,
    Demo, Points, add_clip, body, ease, kneel, reach, reflect, sagittal, sample_cycle, sides, unit,
)

Action = Literal["diamond", "wide", "pause", "box", "count", "tap", "double", "climb", "drive", "elbow"]

# Space the repeated presses by arm rotation, and the drives by the roll of the shoe.
PRESS = CubicSpline(np.linspace(0, 1, 11), [0, 0.156, 0.25, 0.332, 0.413, 0.494, 0.569, 0.638, 0.713, 0.808, 1])
KNEE_SWING = CubicSpline(np.linspace(0, 1, 11), [0, 0.129, 0.198, 0.26, 0.329, 0.42, 0.514, 0.61, 0.756, 0.894, 1])
LOW = CubicSpline(np.linspace(0, 1, 11), [0, 0.149, 0.232, 0.305, 0.375, 0.444, 0.514, 0.588, 0.672, 0.781, 1])

# Match the inner edges of the extended index fingers and thumbs on the flattened palms.
DIAMOND = 0.09647
TURN = 0.3849


def diamond(pose: Points) -> Points:
    for sign, side in sides(pose):
        direction = unit([-sign * sin(TURN) * PALM[2], PALM[1], cos(TURN) * PALM[2]])
        side[HAND] = side[WRIST] + 0.07 * direction
        side[GRIP_AXIS] = [-sign * cos(TURN), 0, -sin(TURN)]
    return pose


def box(t: float) -> Points:
    depth = ease(min(t, 1 - t), 0, 0.475)
    angle = 0.03 * depth
    pelvis = 0.06 * UP + 0.43 * sagittal(angle)
    pitch = pi / 2 - asin((0.621 - 0.352 * depth - pelvis[1]) / 0.52)
    pose = body(pelvis, sagittal(pitch))
    for sign, side in sides(pose):
        kneel(side, np.array([sign * 0.105, 0.06, 0]))
        reach(side, [sign * 0.193, 0.047, 0.503], [sign * 0.546, 0, -1], PALM)
    return pose


def climb(t: float) -> Points:
    phase = float(KNEE_SWING(2 * min(t, 1 - t)))
    pose, _ = knee_drive(phase, "center", 0)
    for sign, side in sides(pose):
        # Settle the shoulders as weight shifts onto the supporting leg.
        side[SHOULDER] -= 0.25 * abs(pose[PELVIS, 0]) * UP
        reach(side, [sign * DIAMOND, 0.047, 0.575], [0.275 * sign, 0, -1], PALM)
    return diamond(pose)


def to_elbow(t: float) -> Points:
    phase = 2 * min(t, 1 - t)
    pose, _ = knee_drive(phase, "outside", 0)
    # A wider base brings the chest closer to the ground.
    axis = sagittal(pi / 2 - asin((0.592 - pose[PELVIS, 1]) / 0.52))
    pose[CHEST] = pose[PELVIS] + 0.52 * axis
    pose[HEAD] = pose[CHEST] + 0.218 * axis
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + [sign * 0.185, 0, 0]
        reach(side, [sign * 0.313, 0.047, 0.514], [0.764 * sign, 0, -1], PALM)

    # Turn the thigh in toward the elbow only once the knee clears the ribs.
    leg = pose[13:23]
    pivot = leg[HIP]
    aim = np.cross(unit(leg[KNEE] - pivot), unit(leg[ELBOW] - pivot))
    turn = Rotation.from_rotvec(0.525 * ease(phase, 0.54, 1) * aim)
    leg[KNEE:TOE + 1] = pivot + turn.apply(leg[KNEE:TOE + 1] - pivot)
    leg[SHOE_AXIS] = turn.apply(leg[SHOE_AXIS])
    return pose


def tap(t: float) -> Points:
    return shoulder_tap(TAP(t) if t <= 0.5 else 1 - TAP(1 - t))


def drive(t: float) -> Points:
    return knee_drive(2 * min(t, 1 - t), "center", 0)[0]


class Combination(NamedTuple):
    finish: Callable[[float], Points]
    rise: float
    bottom: float
    sides: Literal["both", "alternate", "same"]


COMBINATIONS: dict[Action, Combination] = {
    "tap": Combination(tap, 0.48, 0.227, "alternate"),
    "double": Combination(tap, 0.272, 0.227, "both"),
    "climb": Combination(climb, 0.50, 0.202, "both"),
    "drive": Combination(drive, 0.56, 0.204, "alternate"),
    "elbow": Combination(to_elbow, 0.53, 0.204, "same"),
}


def sequence(t: float, action: Action) -> Points:
    if action == "box":
        return box(t)
    if action == "wide":
        return push_up(t, 0.344, 0.165, 0.814, release=False)
    if action == "pause":
        # Stop at chest contact, before the hands release.
        return push_up(min(t, 0.38, 1 - t), 0.245, 0.121, 0.46, release=True)
    if action == "diamond":
        return diamond(push_up(t, DIAMOND, 0.190, 0.193, release=False))
    if action == "count":
        end = 0.76
        if t < end:
            rep = 8 * t / end % 1
            phase = 2 * min(rep, 1 - rep)
        else:
            phase = min((t - end) / 0.045, (1 - t) / 0.045, 1)
        return push_up(0.51 * float(LOW(phase)), 0.196, 0.295, 0.189, release=False)

    combo = COMBINATIONS[action]
    if t < combo.rise:
        u = t / combo.rise
        start = combo.finish(0)
        if action == "climb":
            rep = u * 4 % 1
            down = ease(float(PRESS(2 * min(rep, 1 - rep))), 0, 1)
            return diamond(plank_press(start, down, combo.bottom))
        depth = ease(u, 0, 0.48) - ease(u, 0.52, 1)
        return plank_press(start, depth, combo.bottom)

    progress = (2 if combo.sides == "both" else 1) * (t - combo.rise) / (1 - combo.rise)
    if progress <= 1:
        return combo.finish(progress)
    return reflect(combo.finish(progress - 1)[None])[0]


def add_floor_push(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: sequence(t, action), demo.seconds)
    combo = COMBINATIONS.get(action)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 18, 0.34, 0.11, 3.24),
             demo.cues, stops=demo.stops, alternating=combo is not None and combo.sides == "alternate", matOffset=0.05)
