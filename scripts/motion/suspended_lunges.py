"""Keep the rear instep in one fixed-length strap while the lead foot bears weight."""

from math import atan2, cos, hypot, pi, sin

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, FORWARD, HIP, KNEE, RIGHT, SHOE_AXIS, TOE, Demo, Points, add_clip, arm, body,
    joint, sagittal, sample_cycle, sides, stance, unit,
)


def suspend(side: Points, thigh: float, anchor: Points, point: float) -> None:
    knee = side[KNEE] = side[HIP] - 0.43 * sagittal(thigh)
    # Rotate the shoe-space grip offset into the shin frame. The grip
    # lies on both the resulting knee arc and the strap's 1.881 m arc.
    along = 0.43 + 0.098 * cos(point) + 0.035 * sin(point)
    across = 0.098 * sin(point) - 0.035 * cos(point)
    handle = joint(knee, anchor, -FORWARD, hypot(along, across), 1.881)
    dy, dz = (handle - knee)[1:]
    roll = atan2(dy, -dz) - atan2(across, along)
    side[ANKLE] = knee + 0.43 * np.array([0, sin(roll), -cos(roll)])
    side[TOE] = side[ANKLE] + forefoot(pi / 2 + roll + point)
    side[SHOE_AXIS] = RIGHT


def place_arms(pose: Points, action: str, depth: float, t: float) -> None:
    for sign, side in sides(pose):
        if action == "circle":
            angle = pi * depth
            plane = 0.16 if t < 0.5 else 1.25
            out = sin(angle) * sin(plane)
            forward = sin(angle) * cos(plane)
            upper = unit([sign * (0.08 + out), -cos(angle), forward + 0.47 * depth])
            lower = unit([sign * (0.12 + out), -cos(angle), forward + 0.56 * depth + 0.06])
        elif action == "base":
            upper = unit([sign * 0.155, -0.98, 0.38 - sign * 0.16 * depth])
            lower = unit([-sign * 0.56, 0.515, 1])
        else:
            lift = 0.1 + (0.18 if action == "hinge" else 1.59) * depth
            width = 0.13 + 0.21 * depth if action == "hinge" else 0.13
            upper = unit([sign * width, -cos(lift), sin(lift)])
            lower = unit([-sign * 0.15, -cos(lift + 0.094), sin(lift + 0.094)])
        arm(side, upper, lower)


def lunge(t: float, action: str) -> Points:
    depth = sin(pi * t)**2
    hinge = 0.0
    if action == "base":
        depth = 1 - depth
        # Carry the hips forward before the knee straightens. A rapid
        # stop at the top would shift the support beyond the front toes.
        y = 0.925 - 0.4446 * depth**1.85
        z = -0.066 - 0.237 * depth - 0.12 * depth * (1 - depth)
        tilt = 0.037 + 0.385 * depth
        rear = 0.182 * depth
    else:
        if action == "hinge":
            depth = sin(2 * pi * t)**2 if t < 0.5 else 0
            hinge = sin(2 * pi * t)**2 if t > 0.5 else 0
            shin = 0.115 + 0.21 * depth - 0.105 * hinge
            thigh = 0.106 + 1.295 * depth + 0.314 * hinge
            tilt = 0.037 + 0.205 * depth + 1.24 * hinge
            rear = 0.041 + 0.40 * depth + 0.86 * hinge
        elif action in ("extend", "circle"):
            shin = 0.115 + 0.255 * depth
            thigh = 0.106 + 1.10 * depth
            tilt = 0.037 + 0.45 * depth
            rear = 0.04 + 0.92 * depth
        else:
            raise ValueError(f"Unknown suspended lunge: {action}")
        y = 0.072 + 0.43 * (cos(shin) + cos(thigh))
        z = 0.43 * (sin(shin) - sin(thigh))
    pose = body([-0.045, y, z], sagittal(tilt))
    stance(pose[13:23], [0, 0.08, 0], [-0.052, 0, 1])
    pose[23] = [-0.15, 2.25, -0.88 if action == "base" else -0.739]
    suspend(pose[3:13], rear, pose[23], 0.38 * (1 + hinge))
    place_arms(pose, action, depth, t)
    return pose


def add_rear(library: dict, demo: Demo, *, action: str) -> None:
    track = sample_cycle(lambda t: lunge(t, action), demo.seconds)
    view = (demo.yaw, 11, 0.95, -0.25, 3.5)
    add_clip(library, demo.key, demo.seconds, track, view, demo.cues,
             stops=demo.stops, surface="floor", prop="rearCradle")
