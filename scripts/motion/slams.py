"""Empty-hand slams, with a planted stance or a finish on the forefeet."""

from math import cos, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from kinematics import (
    CHEST, ELBOW, GRIP_AXIS, HAND, HEAD, PELVIS, RIGHT, SHOULDER, UP, WRIST, Demo, Points,
    add_clip, arm, ease, reach, sagittal, sample_cycle, sides, unit,
)
from momentum import balance_lift
from squats import SquatPath, calf_squat

PLANTED = SquatPath(0.267, 0.255, 0.315, (0.909, 0.028, 0.045), (0.448, 0.185, 0.656))
DEEP = SquatPath(0.224, 0.193, 0.318, (0.912, 0, 0.048), (0.482, 0.19, 0.819))


def joined(pose: Points, offset: Points, yaw: float, flare: float, lift: float) -> None:
    across = np.array([cos(yaw), 0, -sin(yaw)])
    front = np.cross(across, UP)
    x, y, z = offset
    center = pose[CHEST] + x * across + y * UP + z * front
    (_, left), (_, right) = sides(pose)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across + lift * UP
    # The two forearms meet at different angles around the head. Refit both
    # wrists about their bisector so the palms turn together through the arc.
    normal = across
    for _ in range(5):
        for sign, side in sides(pose):
            reach(side, center + sign * 0.0361 * normal, sign * across + flare * front)
        normal = unit(right[ELBOW] - left[ELBOW])
    fingers = unit(center - 0.5 * (left[ELBOW] + right[ELBOW]))
    for _, side in sides(pose):
        side[HAND] = side[WRIST] + 0.07 * fingers
        side[GRIP_AXIS] = np.cross(fingers, normal)


def straight(t: float) -> Points:
    depth = ease(t, 0.018, 0.431) - ease(t, 0.463, 0.92)
    pull = ease(t, 0.073, 0.437) - ease(t, 0.473, 0.987)
    back = 1 - ease(t, 0, 0.162) + ease(t, 0.84, 1)
    pose = PLANTED.pose(depth)
    arc = sagittal(0.178 + 2.806 * pull - 0.628 * back)
    joined(pose, (0.555 - 0.147 * back) * arc, 0, 1.02 * back, 0)
    return pose


# Wrist midpoint relative to the chest, shoulder yaw and forward elbow bias.
HALO = CubicSpline(
    [0, 0.135, 0.246, 0.348, 0.45, 0.552, 0.654, 0.752, 0.822, 0.902, 1],
    [[0, -0.539, 0.116, 0, 0], [0.178, -0.252, 0.37, 0.25, 0.5],
     [0.225, 0.067, 0.342, 0.44, 0.94], [0.114, 0.385, 0.236, 0.214, 1.35],
     [0, 0.497, -0.087, 0, 1.46], [-0.114, 0.385, 0.236, -0.214, 1.35],
     [-0.211, 0.208, 0.302, -0.35, 0.89], [-0.093, 0.312, 0.365, -0.172, 0.52],
     [0, 0.1, 0.523, 0, 0.27], [0, -0.374, 0.387, 0, 0.035], [0, -0.539, 0.116, 0, 0]],
    bc_type="clamped",
)


def halo(t: float) -> Points:
    path = HALO(t)
    depth = 1 - ease(t, 0, 0.346) + ease(t, 0.688, 0.996)
    pose = PLANTED.pose(0.726 * depth)
    shrug = ease(t, 0.18, 0.38) - ease(t, 0.524, 0.74)
    joined(pose, path[:3], path[3], 1.45 * path[4], 0.041 * shrug)
    return pose


def sweep(pose: Points, t: float) -> None:
    swing = ease(t, 0.058, 0.318) - ease(t, 0.349, 0.664)
    angle = 0.084 + 2.967 * swing
    up = unit(pose[CHEST] - pose[PELVIS])
    pose[HEAD] = pose[CHEST] + 0.05 * up + 0.168 * unit(0.64 * up + 0.36 * UP)
    for sign, side in sides(pose):
        arm(side, unit(sagittal(angle + 0.023) - sign * (0.111 + 0.203 * swing) * RIGHT),
            unit(sagittal(angle + 0.083) - sign * 0.086 * RIGHT))


def add_bodyweight_slam(library: dict, demo: Demo, *, action: Literal["straight", "halo", "calf"]) -> None:
    if action == "calf":
        poses = calf_squat(DEEP, demo.seconds, 0.471, sweep)
    else:
        movement = {"straight": straight, "halo": halo}[action]
        poses = balance_lift(sample_cycle(movement, demo.seconds), demo.seconds, PLANTED.knees, load=0)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 8, 1.04, 0, 4.17), demo.cues,
             stops=demo.stops, alternating=action == "halo", surface="floor")
