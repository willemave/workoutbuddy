"""Abdominal curls with fixed, airborne or crossed legs and a controlled shoulder turn."""

from math import cos, pi, sin
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from core_floor import crunch, head_pitch, raised_leg, sweep_leg
from dynamics import forefoot
from glute_bridges import cross_ankle
from hollow import knee_curl, roll_contact
from kinematics import (
    ANKLE, CHEST, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, PELVIS, RIGHT, SHOULDER, TOE, UP,
    Demo, Points, add_clip, ease, reach, sagittal, sides, stance, unit,
)
from mobility import hands_at_ears, spine
from reverse_table import rolling_heel
from situps import reach_up

Table = Literal["pulse", "table", "outside"]
Planted = Literal["half", "tap", "slide", "circle", "three"]
Diagonal = Literal["figure", "turn", "bent", "long", "knee", "extend"]
Reach = Literal["star", "reach", "pray"]
Action = Diagonal | Reach | Table | Planted | Literal["double"]


def shoulder_line(pose: Points, angle: float) -> Points:
    trunk = unit(pose[CHEST] - pose[PELVIS])
    return cos(angle) * RIGHT - sin(angle) * np.cross(RIGHT, trunk)


def turn_trunk(pose: Points, angle: float) -> None:
    rotate = Rotation.from_rotvec(angle * UP)
    pose[CHEST:HEAD + 1] = rotate.apply(pose[CHEST:HEAD + 1])
    for _, side in sides(pose):
        side[SHOULDER:HAND + 1] = rotate.apply(side[SHOULDER:HAND + 1])
        side[GRIP_AXIS] = rotate.apply(side[GRIP_AXIS])


def diagonal(lift: float, action: Diagonal) -> tuple[Points, float]:
    turn = 0 if action == "figure" else lift
    twist = turn**2
    roll = 0.37 + 0.63 * lift if action == "long" else lift
    flexion = 0.65 * roll + (0.249 if action == "turn" else 0.118) * twist
    height, pitch, bend = roll_contact(roll, flexion)
    height += 0.002 * twist - 0.0004 * (1 - roll)**4
    gaze = head_pitch(flexion)
    pose = spine(np.array([0, height, -0.001 * roll]), pitch, bend, gaze)
    across = shoulder_line(pose, 0.49 * twist)
    lead_in = {"knee": 0.578, "extend": 0.541}.get(action, 0.326)
    hands_at_ears(pose, across, sagittal(gaze), turn, 0.78 * UP + 0.69 * FORWARD, unit([lead_in, 0.24, 0.78]))
    lead, free = pose[3:13], pose[13:23]
    if action == "extend":
        planted_heel(lead, -1, 0.8556)
        raised_leg(free, 1.5518 - 2.208 * lift, 0.077 + 1.818 * lift, 0.372)
        return pose, bend
    if action == "long":
        raised_leg(lead, 1.304, 0.128, 0.365)
    else:
        stance(lead, [-0.105, 0.08, 0.352], UP)

    if action == "knee":
        stance(free, [0.105, 0.08, 0.352], UP)
        raise_leg = Rotation.from_rotvec(-1.151 * lift * RIGHT)
        free[KNEE:TOE + 1] = free[HIP] + raise_leg.apply(free[KNEE:TOE + 1] - free[HIP])
    elif action in ("figure", "turn"):
        cross_ankle(pose, 0)
        if action == "turn":
            # Turn the upper body toward the knee without pulling the foot off the thigh.
            turn_trunk(pose, -0.175 * twist)
    else:
        raised_leg(free, 1.25 - 1.942 * lift, 0.13 + 1.746 * lift, 0.33)
        if action == "long":
            reach(free, [0.338, 0.047, 0.003], [0.8, -0.08, -0.09], PALM)
            free[GRIP_AXIS] = 0
        else:
            reach(free, [0.724, 0.067, -0.434], [0, 0.012, -1], [0.069, -0.012, 0])
            free[GRIP_AXIS] = FORWARD
    return pose, bend


def planted_heel(side: Points, sign: int, distance: float) -> None:
    height, _ = rolling_heel(1.21, 0)
    stance(side, [sign * 0.105, height, distance], UP, forefoot(-1.21))


def arm_sweep(side: Points, sign: int, lift: float, target: Points, span: float) -> None:
    start = unit(sign * span * RIGHT - 0.91 * FORWARD - 0.066 * UP)
    finish = unit(target - side[SHOULDER])
    path = unit(start * (1 - lift) + finish * lift + 0.55 * UP * sin(pi * lift))
    reach(side, side[SHOULDER] + 0.575 * path, sign * RIGHT, path)
    side[GRIP_AXIS] = unit(np.cross(path, RIGHT))


def reaching_curl(lift: float, action: Reach) -> tuple[Points, float]:
    star = action == "star"
    flexion = 0.65 * lift + (0.155 if star else 0.201) * lift**2
    height, pitch, bend = roll_contact(lift, flexion)
    # The star balances entirely on the curved back. Both other reaches keep a heel planted.
    if star:
        pitch -= 0.00165 * lift**4
        height += 0.00112 * lift**2 - 0.00108 * lift**5 - 0.0011 * lift * (1 - lift)**2
    else:
        pitch -= 0.0093 * lift**2
        height += 0.0029 * lift**2 - 0.0018 * lift**5 + 0.00008 * lift
    pose = spine(np.array([0, height, -0.001 * lift]), pitch, bend, head_pitch(flexion))
    if action == "pray":
        angle = 0.04 + 0.47 * lift
        for sign, side in sides(pose):
            planted_heel(side, sign, 0.764)
            direction = unit(sagittal(angle) - 0.2691 * sign * RIGHT)
            reach(side, side[SHOULDER] + 0.575 * direction, sign * RIGHT, sagittal(angle))
            side[GRIP_AXIS] = sagittal(angle - pi / 2)
        return pose, bend

    lead, free = pose[3:13], pose[13:23]
    if star:
        across = shoulder_line(pose, 0.241 * lift**2)
        for sign, side in sides(pose):
            up = lift if sign > 0 else 0
            tilt = 1.395 - 1.674 * up
            raised_leg(side, tilt, 0.19, 0.30)
            sweep_leg(side, tilt + 0.095, -sign * 0.354 * (1 - 0.943 * up))
            side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        shin = free[ANKLE] - 0.11 * UP
        arm_sweep(lead, -1, lift, shin - 0.057 * RIGHT, 0.72)
        arm_sweep(free, 1, 0, shin, 0.72)
    else:
        planted_heel(lead, -1, 0.8556)
        raised_leg(free, 1.493 - 1.64 * lift, 0.19, 0.3)
        shin = free[ANKLE] - 0.11 * UP + 0.12 * FORWARD
        arm_sweep(lead, -1, lift, shin - 0.016 * RIGHT, 0.118)
        arm_sweep(free, 1, lift, shin + 0.093 * RIGHT, 0.118)
    return pose, bend


def tabletop(lift: float, action: Table) -> tuple[Points, float]:
    roll = 0.51 + 0.49 * lift if action == "pulse" else lift
    twist = 0 if action == "pulse" else lift**2
    flexion = 0.65 * roll + 0.133 * twist
    height, pitch, bend = roll_contact(roll, flexion)
    height += 0.002 * twist - 0.0004 * (1 - roll)**4 - 0.006 * roll * (1 - roll)**3
    gaze = head_pitch(flexion)
    pose = spine(np.array([0, height, -0.001 * roll]), pitch, bend, gaze)
    across = shoulder_line(pose, 0.49 * twist)
    for sign, side in sides(pose):
        raised_leg(side, 0, pi / 2)
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
    if action == "table":
        hands_at_ears(pose, across, sagittal(gaze), lift, 0.78 * UP + 0.69 * FORWARD, unit([0.326, 0.24, 0.78]))
    elif action == "pulse":
        reach_up(pose, 1.023 + 0.187 * lift, 0.220)
    else:
        for sign, side in sides(pose):
            fingers = unit(sagittal(1.082 * lift) + (0.598 * lift - 0.232 * sign) * RIGHT)
            reach(side, side[SHOULDER] + 0.575 * fingers, sign * RIGHT, fingers)
            side[GRIP_AXIS] = unit(np.cross(fingers, RIGHT))
    return pose, bend


def grounded(t: float, action: Planted) -> tuple[Points, float]:
    if action == "half":
        half = ease(t, 0, 0.245)
        return crunch(0.51 * half + 0.49 * ease(t, 0.32, 0.571) - ease(t, 0.68, 1))
    if action == "circle":
        t -= sin(2 * pi * t) / (2 * pi)
        lift = sin(pi * t)**2
        pose, bend = crunch(0.128 + 0.81 * lift)
        turn_trunk(pose, 0.183 * sin(2 * pi * t))
        return pose, bend
    if action == "three":
        lift = sin(pi * t * 3)**2
        low = lift if t <= 1 / 3 else 0
        high = lift if t >= 2 / 3 else 0
        pose, bend = crunch(lift)
        reach_up(pose, low * 1.819 + high * 1.115, 0.135 + low * 0.169)
        return pose, bend
    lift = sin(pi * t)**2
    pose, bend = crunch(lift, cross=action == "tap")
    if action == "slide":
        reach_up(pose, 1.0365 + 0.0785 * lift, 0.135)
    return pose, bend


def add_curls(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    lifts = np.sin(pi * times)**2
    if action in ("figure", "turn", "bent", "long", "knee", "extend"):
        poses, bends = zip(*(diagonal(lift, action) for lift in lifts))
    elif action in ("star", "reach", "pray"):
        poses, bends = zip(*(reaching_curl(lift, action) for lift in lifts))
    elif action in ("pulse", "table", "outside"):
        poses, bends = zip(*(tabletop(lift, action) for lift in lifts))
    elif action in ("half", "slide", "tap", "circle", "three"):
        poses, bends = zip(*(grounded(t, action) for t in times))
    elif action == "double":
        poses, bends = zip(*(knee_curl(t, "in") for t in times))
    else:
        raise ValueError(f"Unknown curl: {action}")
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 24, 0.46, 0, 3.6),
             demo.cues, stops=demo.stops, spineBend=bends,
             alternating=action in ("star", "knee", "tap", "table", "outside", "circle"))
