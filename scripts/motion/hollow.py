"""Hollow holds, drops and tucks. The shoulder blades clear the mat while the waist bears weight."""

from math import atan2, cos, pi, sin
from typing import Literal

import numpy as np

from core_floor import curl, curl_shape, head_pitch, raised_leg
from kinematics import (
    ELBOW, FORWARD, GRIP_AXIS, HAND, RIGHT, SHOULDER, SOLE, UP, WRIST,
    Demo, Points, add_clip, ease, reach, sagittal, sides, stance, unit,
)
from mobility import hands_at_ears, spine
from situps import reach_up

Action = Literal["hold", "flutter", "drop", "alternate", "deadstop", "hug", "sweep", "in", "double", "under"]


def roll_contact(lift: float, flexion: float) -> tuple[float, float, float]:
    # Roll from the seat and lower ribs to the waist. Fit a common
    # tangent through both loaded patches of the skinned surface.
    height, pitch, bend = curl_shape(flexion)
    transition = lift * (1 - lift)
    pitch += transition * (0.011 + 0.202 * lift - 0.254 * lift**2)
    height += 0.0002 - transition * (0.0065 + 0.0403 * lift - 0.0515 * lift**2)
    return height, pitch, bend


def from_rest(lift: float, *, settle: float = 0) -> tuple[Points, float]:
    height, pitch, bend = roll_contact(lift, 0.65 * lift)
    height -= settle * (1 - lift)**4
    pose = spine(np.array([0, height, -0.001 * lift]), pitch, bend, head_pitch(0.65 * lift))
    return pose, bend


def hug_shins(pose: Points, tuck: float) -> None:
    close = ease(tuck, 0.51, 1)
    for sign, side in sides(pose):
        # Pass outside the knees before bringing the fingers over the shins.
        shoulder = side[SHOULDER]
        sweep = unit(side[WRIST] - shoulder) + 0.26 * sign * RIGHT * sin(pi * tuck)
        start = shoulder + 0.575 * unit(sweep)
        finish = np.array([sign * (0.202 + 0.157 * (1 - tuck)), 0.537 + 0.26 * (1 - tuck), -0.102])
        wrist = (1 - close) * start + close * finish
        reach(side, wrist, sign * RIGHT + UP * (0.28 - 0.99 * close))
        forearm = unit(wrist - side[ELBOW])
        fingers = unit(forearm + close * (0.03 * FORWARD - sign * 0.49 * RIGHT))
        side[HAND] = wrist + 0.07 * fingers
        side[GRIP_AXIS] = unit(np.cross(fingers, RIGHT - 0.037 * UP))


def knee_sweep(t: float, hug: bool) -> tuple[Points, float]:
    tuck = ease(t, 0, 0.48) - ease(t, 0.54, 1)
    pose, bend = curl(0.65 + 0.27 * tuck)
    for _, side in sides(pose):
        raised_leg(side, 1.30 - 1.85 * tuck, 0.071 + 1.96 * tuck, 0.372)
    if hug:
        reach_up(pose, -1.139 + 2.43 * tuck, 0.161 + 0.08 * tuck)
        hug_shins(pose, tuck)
    else:
        reach_up(pose, -1.139 + 2.82 * tuck, 0.161 + 0.119 * tuck)
    return pose, bend


def knee_curl(t: float, action: Literal["in", "double", "under"]) -> tuple[Points, float]:
    tuck = sin((2 if action == "double" else 1) * pi * t)**2
    if action == "under":
        pose, bend = curl(0.619 + 0.252 * tuck)
        reach_up(pose, 1.023 + 0.204 * tuck, 0.194 + 0.021 * tuck)
        for _, side in sides(pose):
            raised_leg(side, 0.642 - 1.162 * tuck, 0.197 + 1.899 * tuck, 0.38)
        return pose, bend

    roll = tuck if action == "in" else 0.4 + 0.6 * tuck
    pose, bend = from_rest(roll, settle=0.00038 if action == "in" else 0)
    hands_at_ears(pose, RIGHT, sagittal(head_pitch(0.65 * roll)), 0, UP + FORWARD, UP)
    for sign, side in sides(pose):
        if action == "in":
            ankle = [sign * 0.136, 0.08 + 0.453 * tuck, 0.414 - 0.085 * tuck + 0.17 * sin(pi * tuck)]
            foot = np.linalg.norm(SOLE) * sagittal(pi / 2 + atan2(0.044, 0.16) - 0.95 * tuck)
            stance(side, ankle, [sign * 0.03, 1, 0.1], foot)
        else:
            raised_leg(side, 1.355 - 1.849 * tuck, 0.115 + 1.648 * tuck, 0.374)
    return pose, bend


def hollow(t: float, action: Action) -> tuple[Points, float]:
    if action in ("in", "double", "under"):
        return knee_curl(t, action)
    if action in ("sweep", "hug"):
        return knee_sweep(t, action == "hug")

    shoulder = 0.652 + 0.025 * sin(pi * t)**2
    if action in ("hold", "flutter"):
        pose, bend = curl(shoulder)
        reach_up(pose, -1.139 if action == "hold" else -0.82, 0.161)
        kick = 0.117 * cos(pi * t) if action == "flutter" else 0
        for sign, side in sides(pose):
            raised_leg(side, 1.30 + sign * kick, 0.071, 0.372)
        return pose, bend

    if action == "deadstop":
        lift = ease(t, 0.085, 0.463) - ease(t, 0.547, 0.925)
        shoulder = 0.65 * lift
        pose, bend = from_rest(lift)
        for _, side in sides(pose):
            raised_leg(side, 1.5518 - 0.26 * lift, 0.077 + 0.03 * lift, 0.372)
    elif action == "drop":
        shoulder = 0.58
        pose, bend = curl(shoulder)
        drop = ease(t, 0, 0.48) - ease(t, 0.54, 1)
        for _, side in sides(pose):
            raised_leg(side, 0.036 + 1.112 * drop, 0.082 + 0.125 * drop, 0.372)
    elif action == "alternate":
        pose, bend = curl(shoulder)
        extend = ease(t, 0, 0.415) - ease(t, 0.56, 1)
        raised_leg(pose[3:13], 0.02 + 1.294 * extend, 1.56 - 1.47 * extend, 0.372)
        raised_leg(pose[13:23], 0.02, 1.56, 0.372)
    else:
        raise ValueError(f"Unknown hollow hold: {action}")
    hands_at_ears(pose, RIGHT, sagittal(head_pitch(shoulder)), 0, UP + FORWARD, UP)
    return pose, bend


def add_hollow(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(demo.seconds * 144) + 1)
    poses, bends = zip(*(hollow(t, action) for t in times))
    offset = -0.15 if action in ("hold", "flutter", "sweep", "hug") else 0
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 16, 0.46, offset, 3.8),
             demo.cues, stops=demo.stops, alternating=action in ("flutter", "alternate"),
             spineBend=bends, matOffset=offset)
