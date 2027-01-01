"""Shoulder bridges. Follow the upper back as the load shifts to the heels."""

from math import atan2
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, GRIP_AXIS, HIP, KNEE, PELVIS, RIGHT, SHOE_AXIS, TOE, UP, Demo, Points, add_clip, ease,
    reach, sagittal, sample_cycle, sides, stance, unit,
)
from mobility import bridge_palms, rolling_back
from reverse_table import rolling_heel
from upper_body import rise_and_fall

Action = Literal["cross", "pulse", "dig", "march", "walk"]


def foot_support(
    tilt: float, z: float, pitch: float = 0, *, half_width: float = 0.105, extra_height: float = 0,
) -> Points:
    pose = rolling_back(tilt, extra_height=extra_height)
    y, _ = rolling_heel(pitch, z)
    for sign, side in sides(pose):
        stance(side, [sign * half_width, y, z], UP, forefoot(-pitch))
        side[SHOE_AXIS] = RIGHT
    return pose


def press_bridge(lift: float = 1, *, half_width: float = 0.105, feet_z: float = 0.346) -> Points:
    # As the pelvis lifts, both shoulder blades take the load instead of the resting head.
    tilt = -0.029 + 0.458 * lift
    return foot_support(tilt, feet_z, half_width=half_width, extra_height=-0.00145 * ease(tilt, 0, 0.38))


def cross_ankle(pose: Points, lift: float) -> None:
    leg, free = pose[3:13], pose[13:23]
    thigh = unit(leg[KNEE] - leg[HIP])
    up = np.cross(thigh, RIGHT)
    # Follow the surface of the support thigh as the knee angle changes.
    ankle = leg[KNEE] - 0.059 * RIGHT - 0.079 * thigh + (0.1445 + 0.006 * lift - 0.0131 * lift**2) * up
    stance(free, ankle, [1, -0.15, 0.25])
    shin = unit(ankle - free[KNEE])
    across = unit(np.cross(free[KNEE] - free[HIP], shin))
    free[SHOE_AXIS] = across
    free[TOE] = ankle + 0.044 * shin + 0.16 * np.cross(shin, across)


def extend_leg(leg: Points, t: float) -> None:
    lift = ease(t, 0, 0.47) - ease(t, 0.54, 1)
    kick = ease(t, 0.085, 0.5) - ease(t, 0.5, 0.9)
    thigh = leg[KNEE] - leg[HIP]
    calf = leg[ANKLE] - leg[KNEE]
    angle = atan2(thigh[2], thigh[1])
    shin = atan2(calf[2], calf[1])
    leg[KNEE] = leg[HIP] + 0.43 * sagittal(angle + (0.04 - angle) * lift)
    leg[ANKLE] = leg[KNEE] + 0.43 * sagittal(shin + (0.17 - shin) * kick)
    leg[TOE] = leg[ANKLE] + forefoot(-2.68 * kick)


def hands_on_waist(pose: Points, *, follow: float = 0) -> None:
    feet = unit(pose[PELVIS] - pose[CHEST])
    up = np.cross(feet, RIGHT)
    for sign, side in sides(pose):
        outside = sign * RIGHT
        wrist = pose[PELVIS] + 0.158 * outside + (0.12284 + sign * follow) * up - 0.161 * feet
        fingers = unit(0.83 * (feet - outside) + 0.17 * up)
        reach(side, wrist, outside - 0.38 * up, fingers)
        side[GRIP_AXIS] = sign * unit(np.cross(fingers, up + 0.23 * outside))


def walk(t: float) -> Points:
    lift = ease(t, 0, 0.153) - ease(t, 0.847, 1)
    distance = ease(t, 0.18, 0.51) - ease(t, 0.51, 0.82)
    tilt = -0.029 + 0.465 * lift - 0.176 * distance
    # With the hands resting on the waist, the shoulders roll onto a
    # different part of the shirt than when the arms are on the mat.
    pose = rolling_back(tilt, extra_height=0.00464 * ease(tilt, 0.242, 0.414),
                        extra_travel=0.0015 * ease(tilt, 0.29, 0.454))
    hands_on_waist(pose)
    for sign, side in sides(pose):
        offset = 0.08 if sign < 0 else 0
        reach_z = height = 0.0
        for step in range(4):
            u = (t - 0.18 - offset - 0.16 * step) / 0.078
            reach_z += (1 if step < 2 else -1) * ease(u, 0.12, 0.88)
            height += ease(u, 0, 0.44) - ease(u, 0.56, 1)
        pitch = 0.52 * (ease(t, 0.118, 0.18) - ease(t, 0.82, 0.882)) + 0.29 * reach_z
        y, z = rolling_heel(pitch, 0.414 + 0.195 * reach_z)
        stance(side, [sign * 0.136, y + 0.04 * height, z], [sign * 0.055, 1, 0.4], forefoot(-pitch))
        side[SHOE_AXIS] = RIGHT
    return pose


def glute_pose(t: float, action: Action) -> Points:
    lift = ease(t, 0, 0.4) - ease(t, 0.6, 1)
    if action == "cross":
        pose = foot_support(-0.029 + 0.483 * lift, 0.364)
        cross_ankle(pose, lift)
    elif action == "pulse":
        pose = foot_support(0.329 + 0.126 * rise_and_fall(t, 0.5), 0.349)
    elif action == "dig":
        pose = foot_support(-0.029 + 0.408 * lift, 0.610, 0.78)
    elif action == "march":
        pose = foot_support(0.455, 0.346)
        extend_leg(pose[13:23], t)
    elif action == "walk":
        return walk(t)
    else:
        raise ValueError(f"Unknown shoulder bridge {action}")
    bridge_palms(pose)
    return pose


def add_glute(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: glute_pose(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 18, 0.41, -0.02, 3.4),
             demo.cues, stops=demo.stops, alternating=action in ("march", "walk"), headOnMat=True)
