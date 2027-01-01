"""Cross-body lifts on planted feet. Distances in metres, angles in radians."""

from math import cos, pi, sin
from typing import Callable, Literal, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from bell_presses import hold_horns
from halos import circle, curl, orient
from kinematics import (
    CHEST, GRIP_AXIS, HAND, RIGHT, SHOULDER, UP, WRIST, ClipOptions, Demo, Points, add_clip, arm, ease,
    reach, sample_cycle, sides, unit,
)
from momentum import balance_carry
from slams import joined
from squats import planted
from upper_body import rise_and_fall


def ribbon(t: float) -> Points:
    pose = planted(0.922, 0.026, 0, 0.175, 0.12, 0.16)
    edge = min(t, 1 - t)
    if edge < 0.2:
        curl(pose, 0.87 * (1 - ease(edge, 0, 0.2)))
    else:
        circle(pose, (t - 0.2) / 0.6)
    yaw = 0.665 * (ease(t, 0, 0.292) - 1 + ease(t, 0.708, 1))
    orient(pose, Rotation.from_euler("y", yaw).as_matrix())
    return pose


def slasher(t: float) -> Points:
    drive = ease(t, 0.275, 0.647)
    low = ease(t, 0, 0.238) - drive
    high = drive - ease(t, 0.688, 1)
    pose = planted(0.922 - 0.059 * low, 0.028 + 0.045 * low, 0.01 + 0.123 * low, 0.175, 0.13, 0.16)
    hold_horns(pose, 2.778 + 0.11 * low - 0.641 * high, 0.718 + 1.694 * low - 0.23 * high,
               0.12 - 0.08 * low, inverted=True)
    orient(pose, Rotation.from_euler("y", 0.687 * high - 0.711 * low).as_matrix())
    return pose


def woodchopper(t: float) -> Points:
    chop = ease(t, 0.272, 0.623)
    high = ease(t, 0, 0.229) - chop
    low = chop - ease(t, 0.66, 1)
    pose = planted(0.897 - 0.201 * low, 0.033 + 0.124 * low, 0.055 + 0.33 * low, 0.285, 0.39, 0.412)
    hold_horns(pose, 2.25 - 1.065 * high + 0.373 * low, 1.201 - 0.383 * high + 1.047 * low,
               0.115, inverted=True)
    orient(pose, Rotation.from_euler("y", 0.762 * high - 0.722 * low).as_matrix())
    return pose


def reverse_chop(t: float) -> Points:
    high = rise_and_fall(t, 0.539)
    low = 1 - high
    pose = planted(0.903 - 0.173 * low, 0.038 + 0.113 * low, 0.05 + 0.411 * low, 0.249, 0.224, 0.24)
    angle = 2.59 - 1.778 * high
    joined(pose, np.array([0, 0.534 * cos(angle), 0.534 * sin(angle)]), 0.746 * high - 0.68 * low,
           0.614, 0.023 * high)
    return pose


def pendulum(t: float) -> Points:
    low = rise_and_fall(t, 0.486)
    high = 1 - low
    pitch = 0.051 + 1.243 * low
    pose = planted(0.898 - 0.195 * low, 0.041 + 0.198 * low, pitch, 0.245, 0.14, 0.16)
    turn = Rotation.from_euler("yx", [0.448 * high - 0.943 * low, pitch]).as_matrix()
    across = turn @ RIGHT
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
    (_, free), (_, working) = sides(pose)
    reach(free, pose[CHEST] + turn @ np.array([-0.079, -0.142, 0.195]), -across - turn @ (0.46 * UP))
    free[GRIP_AXIS] = unit(np.cross(free[HAND] - free[WRIST], turn @ UP))

    # Travel around the shoulder. A straight blend between the endpoints whips the weight past the knees.
    angle = 1.773 - 2.506 * low
    bend = 1.811 - 2.566 * low
    sweep = sin(pi * low)
    upper = unit([sin(angle), -cos(angle), 0.277 * high - 0.128 * low + 0.135 * sweep])
    lower = unit([sin(bend), -cos(bend), 0.342 * high - 0.036 * low + 0.216 * sweep])
    arm(working, upper, lower, np.array([cos(bend), sin(bend), 0]))
    return pose


Action = Literal["ribbon", "slasher", "wood", "reverse", "pendulum"]


class Lift(NamedTuple):
    move: Callable[[float], Points]
    knees: float
    grip: Literal["horns", "none", "single"]
    load: float


LIFTS: dict[Action, Lift] = {
    "ribbon": Lift(ribbon, 0.16, "horns", 0.085),
    "slasher": Lift(slasher, 0.16, "horns", 0.085),
    "wood": Lift(woodchopper, 0.412, "horns", 0.085),
    "reverse": Lift(reverse_chop, 0.24, "none", 0),
    "pendulum": Lift(pendulum, 0.16, "single", 0.048),
}


def add_diagonal_lift(library: dict, demo: Demo, *, action: Action) -> None:
    move, knees, grip, load = LIFTS[action]
    poses = sample_cycle(move, demo.seconds)[:-1]
    path = np.tile([0, 0, 0.063], (len(poses), 1))
    poles = np.array([[-knees, 0, 1], [knees, 0, 1]])
    alternate = grip == "horns"
    poses = balance_carry(poses, demo.seconds, path, (20,) if grip == "single" else (23,), poles,
                          load=load, alternating=alternate)
    options: ClipOptions = {"prop": grip, "alternating": alternate, "surface": "floor"}
    if grip == "single":
        options["pairSize"] = "compact"
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 10, 0.969, 0.061, 3.95), demo.cues,
             stops=demo.stops, **options)
