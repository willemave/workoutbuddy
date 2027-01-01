"""Hip extension, abduction and rocking from a supported kneeling position."""

from math import asin, atan2, cos, pi, sin, sqrt

import numpy as np

from core_floor import sweep_leg
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, PELVIS, RIGHT, SHOULDER,
    SHOE_AXIS, SOLE, TOE, UP, WRIST, Demo, Points, add_clip, body, ease, joint, kneel,
    reach, sagittal, sample_cycle, sides, unit,
)
from planks import bear


def rock(t: float) -> Points:
    # The hips pivot about the knees. Keep the supporting arms almost straight.
    bend = 0.71 * (ease(t, 0, 0.46) - ease(t, 0.54, 1))
    pad = 0.00252 * ease(bend, 0, 0.35)
    pelvis = (0.06 + pad) * UP + 0.43 * sagittal(-bend)
    hand = np.array([0, 0.047, 0.503])
    chest = joint(pelvis, hand, UP, 0.52, 0.575)
    pose = body(pelvis, (chest - pelvis) / 0.52)
    for sign, side in sides(pose):
        kneel(side, [sign * 0.105, 0.06 + pad, 0], heel_lift=-pad / 0.43)
        reach(side, hand + sign * 0.185 * RIGHT, [sign * 0.22, 0.24, -1], PALM)
    return pose


def supported(shift: float = 0, *, forearms: bool = False, phase: float = 0) -> Points:
    height = 0.06 + sqrt(0.43**2 - shift**2)
    span = 0.30 if forearms else 0.574
    support = 0.0469 if forearms else 0.047
    chest = support + sqrt(span**2 - shift**2)
    angle = pi / 2 - asin((chest - height) / 0.52)
    pose = body([-shift, height, 0], sagittal(angle))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(angle + 0.16)
    elbow = np.array([0, support, pose[CHEST, 2]])
    # A small pelvic tilt lifts the working knee before it travels. Keep
    # the opposite hip over its knee and the hands or forearms planted.
    roll = 0.042 * (ease(phase, 0, 0.089) - ease(phase, 0.911, 1))
    if roll:
        delta = 0.21 * np.array([cos(roll) - 1, sin(roll), 0])
        pose[13 + HIP] += delta
        pelvis = pose[PELVIS] + 0.5 * delta
        pose[PELVIS] = pelvis
        if forearms:
            center = joint(pelvis, elbow, UP, 0.52, 0.30)
        else:
            vertical = chest - pelvis[1]
            center = pelvis + [0, vertical, sqrt(0.52**2 - vertical**2)]
        pose[[CHEST, HEAD, 3 + SHOULDER, 13 + SHOULDER]] += center - pose[CHEST]
    for sign, side in sides(pose):
        kneel(side, np.array([sign * 0.105, 0.06, 0]))
        if forearms:
            side[ELBOW] = elbow + sign * 0.185 * RIGHT
            side[WRIST] = side[ELBOW] + 0.28 * sagittal(1.565)
            side[HAND] = side[WRIST] + 0.07 * unit(PALM)
        else:
            reach(side, [sign * 0.185, 0.047, 0.503], [sign * 0.3, 0, -1], PALM)
    return pose


def extend(side: Points, swing: float, bend: float, ankle: float) -> None:
    side[KNEE] = side[HIP] - 0.43 * sagittal(swing)
    side[ANKLE] = side[KNEE] - 0.43 * sagittal(swing + bend)
    side[TOE] = side[ANKLE] - np.linalg.norm(SOLE) * sagittal(swing + bend - ankle)
    side[SHOE_AXIS] = RIGHT


def donkey(t: float) -> Points:
    swing = ease(t, 0.085, 0.48) - ease(t, 0.52, 0.915)
    lift = ease(t, 0.045, 0.18) - ease(t, 0.82, 0.955)
    pose = supported(phase=t)
    extend(pose[13:23], 1.32 * swing, (pi / 2 + 0.093) - 0.093 * swing + 0.105 * lift * (1 - swing),
           0.46 + 0.84 * swing)
    return pose


def hydrant(t: float) -> Points:
    lift = ease(t, 0.055, 0.455) - ease(t, 0.545, 0.945)
    rise = ease(t, 0.015, 0.16) - ease(t, 0.84, 0.985)
    bend = pi / 2 + 0.093 + 0.121 * rise - 0.201 * lift
    return lateral_pose(t, 0.79 * lift, -0.119 * lift, bend, 0.46 + 0.49 * lift)


def kickback(t: float) -> Points:
    lift = ease(t, 0.065, 0.481) - ease(t, 0.519, 0.935)
    rise = ease(t, 0.016, 0.198) - ease(t, 0.802, 0.984)
    pose = supported(phase=t)
    bend = pi / 2 + 0.093 + 0.092 * rise - 1.673 * lift
    extend(pose[13:23], 1.695 * lift, bend, 0.46 + 0.38 * lift)
    return pose


def rainbow(t: float) -> Points:
    pose = supported(0.044)
    side = pose[13:23]
    # The toe leaves the mat before crossing the supporting leg.
    extend(side, 1.19495 + 0.44 * sin(2 * pi * t)**2, 0.102, 0.965)
    sweep_leg(side, pi / 2, 0.32 - 0.70 * ease(sin(pi * t)**2, 0.05, 0.95))
    return pose


def hover(t: float) -> Points:
    swing = ease(t, 0.055, 0.47) - ease(t, 0.53, 0.945)
    pose = bear()
    release = ease(t, 0.02, 0.14) - ease(t, 0.86, 0.98)
    roll = 0.058 * release * (1 - swing)
    knee = pi - 1.3035 - 0.055
    ankle = pi - 1.3035 + atan2(SOLE[2], -SOLE[1]) - 1.30
    pose[3 + SHOE_AXIS] = RIGHT
    extend(pose[13:23], 0.055 + 1.299 * swing, knee - 0.212 * swing + roll, ankle - 0.595 * swing + roll)
    return pose


def straight(t: float) -> Points:
    lift = ease(t, 0, 0.46) - ease(t, 0.54, 1)
    pose = supported(0.048, forearms=True)
    extend(pose[13:23], 1.245 + 0.49 * lift, 0.081, 0.918)
    return pose


def lateral(t: float, forward: bool) -> Points:
    lift = ease(t, 0.08, 0.315) - ease(t, 0.685, 0.92)
    kick = ease(t, 0.30, 0.49) - ease(t, 0.51, 0.7)
    angle = 1.20 * lift + (0.13 * kick if forward else 0)
    flex = (0.555 * kick if forward else 0) - 0.295 * sin(pi * lift)
    rise = ease(t, 0.03, 0.13) - ease(t, 0.87, 0.97)
    shin = (pi / 2 + 0.093) - 1.464 * kick - 0.106 * lift + 0.11 * rise * (1 - lift)
    return lateral_pose(t, angle, flex, shin, 0.46 + 0.55 * kick)


def lateral_pose(t: float, angle: float, flex: float, shin: float, ankle: float) -> Points:
    pose = supported(phase=t)
    axis = cos(angle) * RIGHT + sin(angle) * UP
    wide = sin(angle) * RIGHT - cos(angle) * UP
    thigh = cos(flex) * wide + sin(flex) * FORWARD
    lower = cos(flex - shin) * wide + sin(flex - shin) * FORWARD
    shoe = flex - shin + ankle
    side = pose[13:23]
    side[KNEE] = side[HIP] + 0.43 * thigh
    side[ANKLE] = side[KNEE] + 0.43 * lower
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * (cos(shoe) * wide + sin(shoe) * FORWARD)
    side[SHOE_AXIS] = axis
    return pose


def bear_tap(t: float) -> Points:
    # Move the mass over the opposite palm before the reaching hand leaves the mat.
    transfer = ease(t, 0, 0.34) - ease(t, 0.66, 1)
    tap = ease(t, 0.18, 0.47) - ease(t, 0.53, 0.82)
    rest = bear()
    shift = -0.093 * transfer
    hip = np.array([shift, 0.518 - 0.022 * transfer, -0.147 * transfer])
    span = np.linalg.norm(rest[7] - rest[9])
    support = np.array([shift, 0.047, 0.497])
    chest = joint(hip, support, UP, 0.52, sqrt(span**2 - shift**2))
    pose = body(hip, (chest - hip) / 0.52)
    for (sign, side), (_, anchor) in zip(sides(pose), sides(rest), strict=True):
        side[TOE] = anchor[TOE]
        side[ANKLE] = anchor[ANKLE]
        side[KNEE] = joint(side[HIP], side[ANKLE], [sign * 0.08 * transfer, -1, 1], 0.43, 0.43)
        start = anchor[WRIST]
        if sign < 0:
            reach(side, start, [-0.26, 0, -1], PALM)
            side[GRIP_AXIS] = RIGHT
        else:
            goal = pose[3 + KNEE] + [0.132, 0.086, 0.159]
            wrist = start + tap * (goal - start) + np.array([0.009, 0.065, 0]) * sin(pi * tap)
            aim = (1 - tap) * unit(PALM) + tap * unit([-0.94, -0.19, -0.34]) + 0.1 * sin(pi * tap) * FORWARD
            reach(side, wrist, [0.26 + 0.44 * tap, -0.47 * tap, -1 + 1.21 * tap], aim)
            side[GRIP_AXIS] = unit(np.cross(aim, UP))
    return pose


def add_kneeling(library: dict, demo: Demo, *, action: str) -> None:
    motions = {
        "rock": rock, "bent_knee": donkey, "hover": hover, "straight": straight, "knee_tap": bear_tap,
        "kickback": kickback, "rainbow": rainbow,
        "rear_side": lambda t: donkey(2 * t) if t <= 0.5 else hydrant(2 * t - 1),
        "side_kick": lambda t: lateral(t, False), "front_kick": lambda t: lateral(t, True),
    }
    poses = sample_cycle(motions[action], demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 21, 0.375, 0, 3.3), demo.cues,
             stops=demo.stops, alternating=action not in ("rock", "straight", "rainbow"))
