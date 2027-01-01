"""Plank variations with a shared support pose and explicit weight transfer."""

from math import asin, cos, pi, sin, sqrt

import numpy as np

from dynamics import forefoot
from floor_work import brace_on_toes, plank_walkup, shoulder_tap
from kinematics import (
    ANKLE, ELBOW, FORWARD, GRIP_AXIS, HAND, HIP, KNEE, PALM, RIGHT, SHOULDER, SHOE_AXIS, TOE,
    UP, WRIST, Demo, Points, add_clip, body, ease, joint, reach, reflect, sagittal, sample_cycle,
    sides, unit,
)
from walkouts import hand_walkout


def supported(shift: float, height: float, chest_z: float, heel: float) -> Points:
    tilt = asin((height - heel) / 1.38)
    axis = sagittal(pi / 2 - tilt)
    return body([shift, height, chest_z] - 0.52 * axis, axis)


def bear() -> Points:
    pose = body([0, 0.518, 0], sagittal(1.37))
    for sign, side in sides(pose):
        side[KNEE] = side[HIP] - 0.43 * sagittal(0.055)
        side[ANKLE] = side[KNEE] + 0.43 * sagittal(-1.3035)
        side[TOE] = side[ANKLE] + forefoot(1.30)
        reach(side, [sign * 0.185, 0.047, 0.497], [sign * 0.26, 0, -1], PALM)
    return pose


def forearm(shift: float, width: float, swing: float = 0, foot_lift: float = 0) -> Points:
    # Slide the trunk over a fixed elbow before the other arm lifts.
    height = 0.0453 + sqrt(0.30**2 - shift**2)
    pose = supported(shift, height, 0.58, 0.19)
    for sign, side in sides(pose):
        toe = np.array([sign * width, 0.0366, -0.755])
        if sign > 0:
            toe += foot_lift * np.array([0, 0.217, -0.055])
        brace_on_toes(side, toe)
        angle = swing * pi / 2 if sign > 0 else 0
        upper = cos(angle) * unit([-shift, 0.0453 - height, 0]) + sin(angle) * FORWARD
        side[ELBOW] = side[SHOULDER] + 0.30 * upper
        side[WRIST] = side[ELBOW] + 0.28 * sagittal(1.565 - 0.25 * sin(2 * angle))
        side[HAND] = side[WRIST] + 0.07 * unit(PALM)
    return pose


def low_reach(t: float) -> Points:
    shift = -0.076 * (ease(t, 0, 0.234) - ease(t, 0.766, 1))
    swing = ease(t, 0.18, 0.445) - ease(t, 0.555, 0.82)
    return forearm(shift, 0.275, swing=swing)


def low_lift(t: float) -> Points:
    shift = -0.052 * (ease(t, 0, 0.21) - ease(t, 0.79, 1))
    lift = ease(t, 0.13, 0.47) - ease(t, 0.53, 0.87)
    return forearm(shift, 0.135, foot_lift=lift)


def high_reach(t: float) -> Points:
    swing = ease(t, 0.155, 0.413) - ease(t, 0.587, 0.845)
    shift = -0.083 * (ease(t, 0, 0.22) - ease(t, 0.78, 1))
    height = 0.047 + sqrt(0.577**2 - shift**2)
    pose = supported(shift, height, 0.572, 0.196)
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([sign * 0.267, 0.03675, -0.675]))
        angle = 1.563 * swing if sign > 0 else 0
        base = unit([-shift, 0.047 - height, 0])
        direction = cos(angle) * base + sin(angle) * FORWARD
        span = 0.577 - 0.048 * sin(pi * swing) if sign > 0 else 0.577
        pole = [0.521 * sign, -sin(angle), -cos(angle)]
        reach(side, side[SHOULDER] + span * direction, pole, PALM)
    return pose


def hand_tap(t: float) -> Points:
    tap = ease(t, 0.152, 0.471) - ease(t, 0.529, 0.848)
    shift = -0.084 * sin(pi * t) * (1 + 0.4 * cos(pi * t)**2)
    pose = supported(shift, 0.625 - shift**2, 0.591, 0.195)
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([sign * 0.294, 0.0367, -0.652]))
        wrist = np.array([sign * 0.185, 0.047, 0.591])
        move = tap if sign > 0 else 0
        wrist += move * ([-0.043, 0.0991, 0.642] - wrist) + 0.101 * sin(pi * move) * UP
        hand = (1 - move) * unit(PALM) + move * np.array([-0.93, -0.24, 0.25])
        side[GRIP_AXIS] = sign * unit(np.cross(hand, UP))
        reach(side, wrist, [sign * 0.4, -0.85 * move, -1], hand)
    return pose


def knee_tap(t: float) -> Points:
    lower = ease(t, 0.02, 0.5) - ease(t, 0.51, 0.99)
    toe = np.array([0, 0.03645, -0.675])
    ankle = toe - forefoot(1.065 + 0.283 * lower)
    knee = ankle + 0.43 * sagittal(1.252 + 0.654 * lower)
    hip = knee + 0.43 * sagittal(1.252 - 0.457 * lower)
    # The shoulder follows the knees with hands and toes pinned.
    shoulder = joint(hip, np.array([0, 0.047, 0.567]), UP, 0.52, 0.576)
    pose = body(hip, (shoulder - hip) / 0.52)
    for sign, side in sides(pose):
        side[KNEE] = knee + sign * 0.105 * RIGHT
        side[ANKLE] = ankle + sign * 0.105 * RIGHT
        side[TOE] = toe + sign * 0.105 * RIGHT
        side[SHOE_AXIS] = RIGHT
        reach(side, [sign * 0.206, 0.047, 0.567], [sign * 0.21, 0, -1], PALM)
    return pose


def high_step(shift: float, offset: Points) -> Points:
    pose = supported(shift, 0.62 - shift**2, 0.588, 0.192)
    for sign, side in sides(pose):
        toe = np.array([sign * 0.108, 0.0366, -0.667])
        if sign > 0:
            toe += offset
        brace_on_toes(side, toe)
        reach(side, [sign * 0.23, 0.047, 0.587], [sign * 0.45, 0, -1], PALM)
    return pose


def step_out(t: float) -> Points:
    shift = -0.036 * (ease(t, 0, 0.14) - ease(t, 0.86, 1))
    step = ease(t, 0.138, 0.400) - ease(t, 0.6, 0.862)
    lift = ease(t, 0.058, 0.204) - ease(t, 0.31, 0.448) + ease(t, 0.552, 0.69) - ease(t, 0.796, 0.942)
    return high_step(shift, np.array([0.236 * step, 0.053 * lift, 0.052 * step]))


def march(t: float) -> Points:
    shift = -0.055 * (ease(t, 0, 0.221) - ease(t, 0.779, 1))
    lift = ease(t, 0.11, 0.414) - ease(t, 0.586, 0.89)
    return high_step(shift, lift * np.array([0, 0.163, -0.033]))


def up_down(t: float) -> Points:
    # Begin halfway through the two-sided cycle, including the change
    # of lead arm at the top. Reversing just the rise jolts the hips.
    if t <= 0.5:
        return plank_walkup(t + 0.5)
    return reflect(plank_walkup(t - 0.5)[None])[0]


def add_plank(library: dict, demo: Demo, *, action: str) -> None:
    holds = {
        "hands": lambda: plank_walkup(0), "long": lambda: hand_walkout(0.5), "bear": bear,
        "forearms": lambda: forearm(0, 0.135), "wide": lambda: forearm(0, 0.235),
    }
    paths = {
        "low_reach": (low_reach, True), "high_reach": (high_reach, True),
        "shoulder_tap": (shoulder_tap, True), "hand_tap": (hand_tap, True),
        "low_lift": (low_lift, True), "step_out": (step_out, True), "march": (march, True),
        "down_up": (plank_walkup, True), "up_down": (up_down, True),
        "knee_tap": (knee_tap, False),
        "extend": (lambda t: hand_walkout(min(t, 1 - t, 0.46) / 0.92), False),
    }
    if action in holds:
        alternating = False
        poses = np.stack([holds[action]()] * 2)
    else:
        path, alternating = paths[action]
        poses = sample_cycle(path, demo.seconds)
    center = 0.90 if action in ("extend", "long") else 0.10
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 19, 0.32, center, 3.62),
             demo.cues, stops=demo.stops, alternating=alternating, matOffset=center)
