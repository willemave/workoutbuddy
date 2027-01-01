"""High-plank push-ups, with the same four contacts through a bent-knee rock."""

from math import atan2, cos, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from climbers import drive_leg, support
from floor_work import push_up, shoulder_tap
from kinematics import (
    ANKLE, CHEST, ELBOW, GRIP_AXIS, HIP, KNEE, PALM, RIGHT, SHOE_AXIS, SHOULDER, SOLE, TOE, WRIST,
    Demo, Points, add_clip, body, ease, reach, sample_cycle, sides, stance, unit,
)


def plant(limb: Points, start: Points, flare: float, depth: float) -> None:
    # Carry the elbow plane of the starting plank into the first part of the press.
    axis = unit(start[WRIST] - start[SHOULDER])
    upper = start[ELBOW] - start[SHOULDER]
    pole = unit(upper - (upper @ axis) * axis)
    reach(limb, start[WRIST], (1 - depth) * pole + depth * np.array([flare, 0.15, -1]), PALM)
    limb[GRIP_AXIS] = start[GRIP_AXIS]
    limb[SHOE_AXIS] = RIGHT


def plank_press(plank: Points, depth: float, bottom: float, *, flare: float = 0.32) -> Points:
    """Rock over the toes into a push-up without changing hand or foot spacing."""
    lead = plank[3:13]
    leg = lead[HIP] - lead[ANKLE]
    line = lead[TOE] - lead[ANKLE]
    toe_angle = atan2(-line[1], line[2])
    # At the bottom, the hip and chest line up between the ankles and shoulders.
    end = atan2(0.044, 0.16) + 1.36
    drop = bottom - lead[TOE, 1] - np.linalg.norm(line[1:]) * sin(end)
    angle = np.arcsin(drop / (0.52 + np.linalg.norm(leg[1:])))
    shoe = Rotation.from_rotvec((end - toe_angle) * depth * RIGHT)
    lower = Rotation.from_rotvec((atan2(leg[1], leg[2]) - angle) * depth * RIGHT)
    trunk = plank[CHEST] - plank[0]
    upper = Rotation.from_rotvec((atan2(trunk[1], trunk[2]) - angle) * depth * RIGHT)
    pelvis = lead[TOE] - shoe.apply(line) + lower.apply(leg) + plank[0] - lead[HIP]
    pose = body(pelvis, upper.apply(trunk) / 0.52)
    for (sign, limb), (_, start) in zip(sides(pose), sides(plank)):
        limb[TOE] = start[TOE]
        limb[ANKLE] = limb[TOE] - shoe.apply(start[TOE] - start[ANKLE])
        limb[KNEE] = limb[ANKLE] + lower.apply(start[KNEE] - start[ANKLE])
        plant(limb, start, flare * sign, depth)
    return pose


def rock(plank: Points, t: float) -> Points:
    """Rotate the arms about planted palms while the knees stay off the floor."""
    depth = (ease(t, 0, 0.56) - ease(t, 0.56, 1))**1.5
    lead = plank[3:13]
    delta = lead[SHOULDER] - lead[WRIST]
    span = np.linalg.norm(delta[1:])
    angle = atan2(delta[2], delta[1])
    tilt = angle - (angle + 0.94) * depth
    shoulder_y = lead[WRIST, 1] + span * cos(tilt)
    shoulder_z = lead[WRIST, 2] + span * sin(tilt)
    height = plank[0, 1] + (0.525 - plank[0, 1]) * depth + 0.244 * depth * (1 - depth)
    length = sqrt(0.52**2 - (shoulder_y - height)**2)
    pose = body([0, height, shoulder_z - length], np.array([0, shoulder_y - height, length]) / 0.52)
    # The heel follows the initial knee bend before the hip can travel very far.
    line = lead[TOE] - lead[ANKLE]
    heel = (1.58 - atan2(-line[1], line[2])) * (1 - (1 - depth)**20) + 0.068 * sin(pi * depth)
    roll = Rotation.from_rotvec(heel * RIGHT)
    for (sign, limb), (_, start) in zip(sides(pose), sides(plank)):
        foot = roll.apply(start[TOE] - start[ANKLE])
        stance(limb, start[TOE] - foot, [sign * 0.21 * depth, -1, 0.24], foot)
        plant(limb, start, 0, 0)
    return pose


# Leave time for the toe to unroll and the palm to turn on the way to the shoulder.
DRIVE = CubicSpline(np.linspace(0, 1, 9), [0, 0.1104, 0.1654, 0.2759, 0.4351, 0.5942, 0.7534, 0.9125, 1],
                    bc_type="clamped")
TAP = CubicSpline([0, 0.12, 0.20, 0.26, 0.32, 0.406, 0.46, 0.50],
                  [0, 0.16, 0.232, 0.292, 0.331, 0.377, 0.420, 0.50], bc_type=((1, 0), (2, 0)))


def pulse(t: float) -> Points:
    u = min(t, 1 - t)
    depth = DRIVE(u / 0.28) if u <= 0.28 else 1 - 0.32 * (ease(u, 0.28, 0.39) - ease(u, 0.39, 0.5))
    pose = support(depth, "center", 0, half_width=0.242)
    side = pose[13:23]
    before = unit(side[TOE] - side[ANKLE])
    drive_leg(side, depth, "center")
    # Release the shoe from the wide stance before turning into the pull.
    turn = ease(depth, 0.002, 0.175)
    direction = unit((1 - turn) * before + turn * unit(side[TOE] - side[ANKLE]))
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * direction
    side[SHOE_AXIS] = unit((1 - turn) * RIGHT + turn * side[SHOE_AXIS])
    return pose


Action = Literal["plank", "press", "return", "pulls", "tap"]


def sequence(action: Action, t: float) -> Points:
    if action == "pulls":
        return rock(pulse(0), t / 0.4) if t <= 0.4 else pulse((t - 0.4) / 0.6)
    if action == "tap":
        if t < 0.306:
            return plank_press(shoulder_tap(0), ease(t, 0, 0.16) - ease(t, 0.17, 0.306), 0.227)
        if t < 0.596:
            return rock(shoulder_tap(0), (t - 0.306) / 0.29)
        u = (t - 0.596) / 0.404
        return shoulder_tap(TAP(u) if u <= 0.5 else 1 - TAP(1 - u))

    def push(phase: float) -> Points:
        return push_up(phase, 0.242, 0.179, 0.48, release=False)

    if action == "plank":
        return rock(push(0), t)
    if action == "press":
        return rock(push(0), t / 0.49) if t <= 0.49 else push((t - 0.49) / 0.51)
    if action == "return":
        return push(t / 0.5) if t <= 0.5 else rock(push(0), (t - 0.5) / 0.5)
    raise ValueError(f"Unknown blast-off: {action}")


def add_blast(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: sequence(action, t), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 12, 0.33, 0.08, 3.51), demo.cues,
             stops=demo.stops, matOffset=0.05, alternating=action in ("pulls", "tap"))
