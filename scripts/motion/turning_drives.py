"""Rotating knee drives with one foot grounded throughout each lift."""

from math import cos, pi, sin

import numpy as np

from kinematics import (
    CHEST, HIP, RIGHT, SHOULDER, Demo, Points, add_clip,
    arm, body, ease, sagittal, sides, unit,
)
from knee_pulls import joined_swing
from marching import march_height
from steps import Step, foot, stride, turn_foot


def arms(pose: Points, action: str, lift: float) -> None:
    start, end = {
        "drive": (0, 0.22), "sweep": (-0.58, 0.54), "waist": (-0.36, 0.58),
        "swing": (-0.30, 0.78), "elbow": (0, 0.70), "tap": (0, 0.10), "levels": (-0.59, 0.51),
    }[action]
    yaw = start + (end - start) * lift
    # The pelvis follows part of the turn. Keep the supporting shoe facing forward.
    for sign, side in sides(pose):
        side[HIP] = 0.105 * sign * np.array([cos(0.28 * yaw), 0, -sin(0.28 * yaw)])
    if action in ("levels", "swing"):
        top, bottom = (0.57, 2.71) if action == "levels" else (1.6, 1.80)
        joined_swing(pose, yaw, top + (bottom - top) * lift, top - 0.12 + (1.34 - top) * lift)
        return

    up = unit(pose[CHEST])
    across = cos(yaw) * RIGHT - sin(yaw) * np.cross(RIGHT, up)
    forward = np.cross(across, up)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        if action == "elbow":
            pull = lift if sign < 0 else 0
            upper = unit(sign * (1 - 1.39 * pull) * across + (0.38 + 0.50 * pull) * forward
                         - (0.24 + 0.65 * pull) * up)
            lower = unit(up + (0.74 - 0.16 * pull) * forward - sign * (0.85 - 0.78 * pull) * across)
            arm(side, upper, lower)
        else:
            upper_angle, lower_angle = {
                "drive": (1.2 + 1.49 * lift, 1.20 + 0.89 * lift),
                "waist": (2.51 + 0.54 * lift + 0.72 * lift * sign, 1.83 - 0.09 * lift + 0.07 * lift * sign),
                "sweep": (2.78 - 0.23 * lift, 2.62 - 0.85 * lift),
                "tap": (2.49 + 0.93 * lift, 1.9 + 0.91 * lift),
            }[action]
            outside = 0.46 if action == "tap" else 0.35
            inward = 0.055 if action == "waist" else 0.22
            if action == "tap":
                inward = -0.13
            if action == "waist" and sign < 0:
                outside -= 0.39 * lift
                inward += 0.14 * lift
            arm(side, unit(cos(upper_angle) * up + sin(upper_angle) * forward + outside * sign * across),
                unit(cos(lower_angle) * up + sin(lower_angle) * forward - inward * sign * across))


def step(t: float, action: str) -> Step:
    levels = action == "levels"
    clock = 3 * t if levels else t
    phase = 0.5 - abs((clock % 1) - 0.5)
    lift = ease(phase, 0.099, 0.476)
    height = [0.205, 0.327, 0.46][int(clock)] if levels else 0.448
    pitch = 0.06 + (0.38 if action == "elbow" else 0.13) * lift
    if action == "drive":
        pitch += 0.26 * (1 - lift)
    pose = body([0, 0, 0], sagittal(pitch))
    arms(pose, action, 0.5 - 0.5 * cos(2 * pi * phase) if levels else lift)
    width, length = {
        "drive": (0.135, 0.58), "sweep": (0.14, 0.48), "waist": (0.265, 0.36),
        "swing": (0.231, 0), "elbow": (0.135, 0), "tap": (0.22, 0.298), "levels": (0.224, 0),
    }[action]
    planted = action in ("elbow", "swing", "levels")
    shift = ease(phase, 0, 0.094) if planted else 1
    base = -width if planted else -0.115
    foot(pose[3:13], base)
    rise = height * lift + 0.055 * sin(pi * lift)
    # Unweight the toe before moving the foot horizontally.
    swing = lift**1.18
    travel = 0.16 + 0.317 * swing - length * (1 - swing)
    roll = 0.23 * lift + (0 if planted else 0.92 * (1 - lift))
    target = -0.046 if action == "elbow" else 0.029
    foot(pose[13:23], width + (target - width) * swing, rise, travel, roll)
    if action != "elbow":
        turn_foot(pose[13:23], 0.14 * (1 - lift))
    pelvis = 0.915 - (0.061 if length else width * 0.215) * (1 - lift)
    center = march_height(pose, pelvis, height * lift)
    return Step(pose, (base * shift, center, 0.061), (-0.113, 0.113 - 0.092 * lift))


def add_turn(library: dict, demo: Demo, *, action: str) -> None:
    alternating = action == "elbow"
    poses = stride(lambda t: step(t, action), demo.seconds, alternating=alternating)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 5, 1.01, 0.06, 3.81), demo.cues,
             stops=demo.stops, alternating=alternating, surface="floor",
             relaxedHands=action not in ("swing", "levels", "elbow"), fists=action == "elbow")
