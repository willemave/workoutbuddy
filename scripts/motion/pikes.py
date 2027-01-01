"""Plank transitions with fixed hand and toe contacts."""

from math import asin, atan2, ceil, cos, pi, sin, sqrt

import numpy as np

from climbers import drive_leg, knee_drive, support
from dynamics import forefoot
from floor_work import push_up, turn_palm
from kinematics import (
    ANKLE, CHEST, GRIP_AXIS, HIP, KNEE, PALM, PELVIS, RIGHT, SHOE_AXIS, SHOULDER, SOLE, TOE, UP, WRIST,
    Demo, Points, add_clip, body, ease, glide, joint, reach, sagittal, sides, stance, unit,
)


def press(progress: float) -> Points:
    return push_up(progress, 0.245, 0.16, 0.48, release=False)


def fold_frame(start: Points, lift: float, foot: Points, leg: float, span: float, extension: float) -> Points:
    # Solve from both ends, allowing for the extra reach a wide stance uses in the transverse plane.
    side = start[3:13]
    ankle = side[TOE] * [0, 1, 1] - foot
    wrist = side[WRIST] * [0, 1, 1]
    length = sqrt(leg**2 - (side[TOE, 0] - side[HIP, 0])**2)
    torso = np.linalg.norm(start[PELVIS] - wrist)
    arm = np.linalg.norm(start[CHEST] - wrist)
    hip = joint(ankle, wrist, UP, length, (1 - lift) * torso + lift * span)
    chest = joint(hip, wrist, UP, 0.52, (1 - lift) * arm + lift * extension)
    return body(hip, unit(chest - hip))


def straight_fold(start: Points, lift: float, *, heel: float, flare: float) -> Points:
    left = start[3:13]
    foot = left[TOE] - left[ANKLE]
    roll = atan2(-foot[1], foot[2]) - atan2(-SOLE[1], SOLE[2])
    extension = sqrt(0.579**2 - (left[WRIST, 0] + 0.185)**2)
    foot = forefoot((1 - lift) * roll + lift * heel)
    pose = fold_frame(start, lift, foot, 0.86, 1.093, extension)
    for (sign, side), (_, source) in zip(sides(pose), sides(start)):
        # Face both feet forward even when the ankles start wider than the hips.
        side[SHOE_AXIS] = RIGHT
        side[TOE] = source[TOE]
        side[ANKLE] = side[TOE] - foot
        side[KNEE] = (side[HIP] + side[ANKLE]) / 2
        reach(side, source[WRIST], [flare * sign, 0, -1], PALM)
    return pose


def fold(lift: float, *, from_press: bool = False) -> Points:
    if from_press:
        return straight_fold(press(0), lift, heel=0.17, flare=0.48)
    return straight_fold(support(0, "center", 0), lift, heel=0.21, flare=0.57)


def extend(side: Points, angle: float, point: float) -> None:
    shin = np.array([0, sin(angle), -cos(angle)])
    side[KNEE] = side[HIP] + 0.43 * shin
    side[ANKLE] = side[HIP] + 0.86 * shin
    foot = cos(point) * np.cross(shin, RIGHT) + sin(point) * shin
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * foot


def plank_lift(progress: float) -> Points:
    pose = support(0, "center", 0)
    side = pose[13:23]
    leg = side[ANKLE] - side[HIP]
    angle = atan2(leg[1], -leg[2])
    roll = asin(unit(leg) @ unit(side[TOE] - side[ANKLE]))
    depth = glide(progress, ramp=0.31)
    extend(side, angle + (0.293 - angle) * depth, roll + (0.28 - roll) * ease(depth, 0.1, 0.7))
    return pose


def three_legged(t: float, pulse: bool) -> tuple[Points, float]:
    # Clear the ground first. Keep the raised foot off the mat through
    # the transition to plank and the subsequent knee drive.
    plank = 9 / 32
    if t <= plank:
        pose = fold(1 - ease(t, 0.135, plank))
        leg = pose[15] - pose[13]
        foot = pose[16] - pose[15]
        raise_leg = ease(t, 0, 0.148)
        point = ease(t, 0.006, 0.164)
        lower = ease(t, 0.14, plank)
        angle = atan2(leg[1], -leg[2]) * (1 - raise_leg) + raise_leg * (0.86 - 1.054 * lower)
        pitch = asin(unit(leg) @ unit(foot)) * (1 - point) + point * (0.782 - 0.412 * lower)
        extend(pose[13:23], angle, pitch)
        return pose, 0

    depth = ease(t, plank, 0.452 if pulse else 0.5)
    if pulse:
        depth -= 0.185 * ease(t, 0.452, 0.5)
    bend = 0.22 * depth
    pose = support(depth, "center", bend)
    extend(pose[13:23], -0.194, 0.37)
    drive_leg(pose[13:23], depth, "center")
    return pose, bend


def brace(lift: float, turn: float, *, shoulder: bool) -> Points:
    width, hand, span = (0.279, 0.18, 1.065) if shoulder else (0.237, 0.168, 1.178)
    wrist = np.array([0, 0.047, span - 0.654])
    foot = forefoot(0.716 * (1 - lift) + lift * (0.426 if shoulder else 0.438))
    leg = sqrt(0.86**2 - (width - 0.105)**2)
    angle = 1.237 * (1 - lift) + lift * (0.643 if shoulder else 0.65)
    hip = [0, 0.0366, -0.654] - foot + leg * sagittal(angle)

    # Project the braced shoulder into the sagittal plane. The chest
    # rotates toward the opposite foot while the planted arm stays long.
    offset = 0.185 * sin(turn)
    arm = sqrt(0.579**2 - (hand - 0.185 * cos(turn))**2)
    support = joint(hip, wrist, UP, sqrt(0.52**2 + offset**2), arm) - hip
    axis = sagittal(atan2(support[2], support[1]) + atan2(offset, 0.52))
    across = RIGHT * cos(turn) + np.cross(RIGHT, axis) * sin(turn)
    pose = body(hip, axis)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        side[TOE] = [sign * width, 0.0366, -0.654]
        side[ANKLE] = side[TOE] - foot
        side[KNEE] = (side[HIP] + side[ANKLE]) / 2
        side[SHOE_AXIS] = RIGHT
    reach(pose[3:13], wrist - hand * RIGHT, [-0.53, 0, -1], PALM)
    pose[3 + GRIP_AXIS] = RIGHT
    return pose


def shoulder_tap(progress: float) -> Points:
    pose = brace(1, 0, shoulder=True)
    tap = ease(progress, 0.10, 0.95)
    start = pose[9] * [-1, 1, 1]
    target = pose[CHEST] + [-0.044, -0.1815, -0.0145]
    arc = np.array([0.07, 0.056, 0.075]) + tap * np.array([0.056, -0.149, -0.212])
    wrist = start + tap * (target - start) + sin(pi * tap) * arc
    pole = (1 - tap) * np.array([0.53, 0, -1]) + tap * np.array([0.051, -1.033, -0.388])
    hand = pose[13:23]
    reach(hand, wrist, pole)
    turn_palm(hand, lift=ease(tap, 0.017, 0.22), turn=1.665 * ease(tap, 0.13, 0.88), angle=1.38 - 1.687 * tap)
    return pose


def toe_tap(progress: float) -> Points:
    # Transfer weight toward the feet before lifting the working hand.
    tap = ease(progress, 0.25, 0.955)
    pose = brace(ease(progress, 0, 0.947), 0.859 * tap, shoulder=False)
    hand = pose[13:23]
    start = pose[9] * [-1, 1, 1]
    shoe = pose[6] + [0.032, 0.034, -0.027]
    target = shoe - 0.184 * unit(shoe - hand[SHOULDER])
    arc = np.array([0.118, 0.208, 0.273]) + tap * np.array([0.074, -0.066, -0.26])
    wrist = (1 - tap) * start + tap * target + sin(pi * tap) * arc
    reach(hand, wrist, [0.605, 0.80 * tap, -1 + 0.55 * tap])
    angle = 0.84 - 0.78 * ease(tap, 0.015, 0.50)
    turn_palm(hand, lift=ease(tap, 0.033, 0.318), turn=0, angle=angle)
    return pose


def transition(t: float, action: str) -> tuple[Points, float]:
    if action in ("press_first", "fold_first"):
        if action == "press_first":
            t = (t + 0.25) % 1
        if 0.25 <= t <= 0.75:
            return press(2 * t - 0.5), 0
        return fold(ease(abs(0.5 - t), 0.25, 0.5), from_press=True), 0
    if action == "cross":
        if t <= 0.5:
            return knee_drive(4 * min(t, 0.5 - t), "cross", 0)
        return fold(ease(min(t - 0.5, 1 - t), 0, 0.25)), 0

    half = min(t, 1 - t)
    if action == "kick":
        return plank_lift(1 - abs(4 * half - 1)), 0
    if action == "toe":
        return toe_tap(2 * half), 0
    if action == "shoulder":
        return shoulder_tap(2 * half), 0
    if action == "fold":
        return fold(ease(half, 0, 0.5)), 0
    if action == "tuck":
        if half <= 0.25:
            return fold(1 - ease(half, 0, 0.25)), 0
        return knee_drive(4 * half - 1, "center", 0.22)
    if action in ("lift", "pulse"):
        return three_legged(half, action == "pulse")
    if action == "pedal":
        pose = fold(1)
        foot = forefoot(0.21 + 0.8 * ease(half, 0, 0.48))
        stance(pose[13:23], pose[16] - foot, [0, -1, 1], foot)
        return pose, 0
    raise ValueError(f"Unknown pike transition: {action}")


def add_pike(library: dict, demo: Demo, *, action: str) -> None:
    # Include the exact support changes at the quarter and 9/32 marks.
    steps = 32 * ceil(144 * demo.seconds / 32)
    poses, bends = zip(*(transition(i / steps, action) for i in range(steps + 1)))
    height = 0.71 if action in ("lift", "pulse") else 0.4
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 14, height, 0.04, 3.72),
             demo.cues, stops=demo.stops, matOffset=0.1,
             alternating=action not in ("fold", "press_first", "fold_first"))
    if any(bends):
        library[demo.key]["spineBend"] = bends
