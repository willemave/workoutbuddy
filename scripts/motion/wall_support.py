"""Wall-supported holds, leg lifts and overhead reaches."""

from math import cos, sin, sqrt

import numpy as np
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from kinematics import (
    ANKLE, ELBOW, FORWARD, GRIP_AXIS, HAND, HIP, KNEE, RIGHT, SHOULDER, TOE, UP, WRIST,
    Demo, Points, add_clip, arm, body, ease, sagittal, sample_cycle, sides, stance, unit,
)


WALL = 0.45


def angel(lift: float) -> Points:
    pose = body([0, 0.883, 0.10347 - WALL], sagittal(0.0266))
    slope = -0.49 + 1.52 * lift
    tilt = -0.193 + 0.222 * lift
    # The thicker part of the forearm rolls away from the panel near the top.
    pad = 0.04315 + 0.00385 * max(0, 1 - lift / 0.49)**2
    for sign, side in sides(pose):
        stance(side, [sign * 0.14, 0.08, -0.127], FORWARD)
        out = sign * RIGHT
        span = sqrt(0.30**2 - (side[SHOULDER, 2] + WALL - pad)**2)
        side[ELBOW] = side[SHOULDER] + span * (cos(slope) * out + sin(slope) * UP)
        side[ELBOW, 2] = pad - WALL
        hand = cos(tilt) * UP + sin(tilt) * out
        side[WRIST] = side[ELBOW] + 0.28 * unit(hand - (pad - 0.03085) / 0.28 * FORWARD)
        side[HAND] = side[WRIST] + 0.07 * unit(hand - 0.145 * FORWARD)
        side[GRIP_AXIS] = unit(np.cross(sign * hand, -FORWARD))
    return pose * [-1, 1, -1]


def slide(lift: float) -> Points:
    angle = 0.04 + 0.93 * lift
    pad = 0.0458 + 0.0039 * lift**2 - 0.0048 * lift * (1 - lift)
    # Transfer weight to the front foot as the elbows come overhead.
    chest = WALL - pad - 0.30 * cos(angle)
    pitch = 0.02 + 0.05 * lift
    pose = body([0, 0.916, chest - 0.52 * sin(pitch)], sagittal(pitch))
    for sign, side in sides(pose):
        stance(side, [sign * 0.142, 0.08, 0.101 + sign * 0.084], FORWARD)
        upper = sin(angle) * UP + cos(angle) * FORWARD
        lower = unit([0, 1, (pad - 0.0445) / 0.28])
        arm(side, upper, lower, -FORWARD)
        side[HAND] = side[WRIST] + 0.07 * UP
    return pose


def add_slide(library: dict, demo: Demo, *, action: str) -> None:
    path = {"angel": angel, "slide": slide}[action]
    poses = sample_cycle(lambda t: path(ease(t, 0, 0.465) - ease(t, 0.535, 1)), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 1.04, 0.06, 4.5), demo.cues, surface="wall")


def sitting(t: float, action: str) -> Points:
    # Solve facing forward, then turn away from the panel at +0.45 m.
    # The pelvis offset and pitch put both shorts and shoulder blades on it.
    pose = body([0, 0.524, 0.10258 - WALL], sagittal(0.0282))
    roll = 0.0
    lift = ease(t, 0, 0.463) - ease(t, 0.534, 1)
    if action == "combo":
        roll = 0.464 * (ease(t, 0, 0.202) - ease(t, 0.235, 0.435))
        lift = ease(t, 0.47, 0.72) - ease(t, 0.77, 1)

    sole = forefoot(roll)
    for sign, side in sides(pose):
        stance(side, [sign * 0.122, 0.036, 0.696 - WALL] - sole, FORWARD, sole)
        arm(side, unit([-0.043 * sign, -0.095, 1]), unit([-0.056 * sign, 0.118, 1]), -RIGHT * sign)
        if sign < 0 or lift == 0:
            continue
        thigh = side[KNEE] - side[HIP]
        if action in ("extend", "combo"):
            shin = side[ANKLE] - side[KNEE]
            # First unweight the heel, then straighten the knee.
            flex = (0.091 + 0.144 * (1 - lift)) * lift
            sweep = 1.511 * lift
            side[KNEE] = side[HIP] + Rotation.from_rotvec(-flex * RIGHT).apply(thigh)
            side[ANKLE] = side[KNEE] + Rotation.from_rotvec(-sweep * RIGHT).apply(shin)
            side[TOE] = side[ANKLE] + forefoot(-sweep)
        elif action == "march":
            side[KNEE:TOE+1] += Rotation.from_rotvec(-0.29 * lift * RIGHT).apply(thigh) - thigh
    return pose * [-1, 1, -1]


def add_wall(library: dict, demo: Demo, *, action: str) -> None:
    if action not in ("hold", "march", "extend", "combo"):
        raise ValueError(f"Unknown wall sit: {action}")
    poses = sample_cycle(lambda t: sitting(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 11, 0.68, 0.05, 3.9), demo.cues,
             surface="wall", alternating=action != "hold")
