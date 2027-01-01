"""Seated leg work, chair rises and box squats with the supporting sole planted."""

from math import asin, cos, pi, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from kinematics import (ANKLE, CHEST, FORWARD, GRIP_AXIS, HEAD, HIP, KNEE, PELVIS, RIGHT,
                        SHOE_AXIS, TOE, UP, Demo, Points, add_clip, arm, body, ease,
                        reach, sagittal, sample_cycle, sides, stance, unit)
from lower_body import guard
from squats import arms_forward

Seat = Literal["chair", "box", "single"]


def chair_rise(progress: Points) -> Points:
    # Seconds, hip height and forward travel (m), trunk pitch (rad), reach.
    # Fit the seated roll to the skinned contact. The feet-only phase follows
    # the pelvis and trunk timing of the rise trials in doi:10.7274/28689221.v1.
    keys = np.array([
        [0, 0.57890, 0.00200, 0.06000, 0],
        [0.16, 0.57788, 0.00931, 0.11109, 0.06195],
        [0.32, 0.57261, 0.03026, 0.28732, 0.31097],
        [0.46, 0.56278, 0.05745, 0.50283, 0.61298],
        [0.56, 0.55753, 0.07412, 0.60874, 0.81243],
        [0.63, 0.56288, 0.08598, 0.65339, 0.91591],
        [0.74, 0.59614, 0.10827, 0.70888, 0.98962],
        [0.85, 0.65398, 0.13389, 0.73364, 1],
        [1.00, 0.74904, 0.17675, 0.67355, 1],
        [1.16, 0.84139, 0.23736, 0.50876, 1],
        [1.33, 0.90528, 0.30660, 0.29431, 1],
        [1.48, 0.92921, 0.34978, 0.13892, 1],
        [1.62, 0.93646, 0.36655, 0.05427, 1],
        [1.80, 0.93790, 0.37000, 0.03000, 1],
    ])
    # A slower return spreads the braking force before touching down.
    phase = np.clip(4.16 * np.minimum(progress, (1 - progress) / 1.065) - 0.13, 0, 1.8)
    return CubicSpline(keys[:, 0], keys[:, 1:], bc_type="clamped")(phase)


def box_squat(t: Points, single: bool) -> Points:
    # Forward displacement trails the vertical drive. Keep the load over
    # the planted foot while the free thigh rotates down.
    progress = np.clip((3.6 * np.abs(t - 0.5) - 0.22) / 1.4, 0, 1)
    curves = CubicSpline([0, 0.17, 0.32, 0.49, 0.68, 0.85, 1], [
        [0, 0, 0], [0.082, 0.07, 0.019], [0.26, 0.214, 0.164], [0.592, 0.425, 0.424],
        [0.877, 0.699, 0.741], [0.984, 0.90, 0.91], [1, 1, 1],
    ], bc_type="clamped")
    rise, travel, unfold = curves(progress).T
    if single:
        return np.column_stack([0.5801 + 0.3479 * rise, 0.116 + 0.213 * travel,
                                0.628 - 0.601 * unfold, 1.62 - 1.06 * rise])
    return np.column_stack([0.56955 + 0.36645 * rise, 0.116 + 0.264 * travel,
                            0.73 - 0.69 * unfold, np.zeros_like(rise)])


def pose_at(seat: Seat, y: float, z: float, pitch: float, motion: float) -> Points:
    single = seat == "single"
    width = {"single": 0.092, "chair": 0.126, "box": 0.095}[seat]
    pose = body([-0.117 if single else 0, y, z], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + 0.05 * sagittal(pitch) + 0.168 * sagittal(0.58 * pitch)
    for sign, side in sides(pose):
        if single and sign > 0:
            side[KNEE] = side[HIP] - 0.43 * sagittal(-motion)
            side[ANKLE] = side[KNEE] - 0.43 * sagittal(0.14 - motion)
            foot = 0.45 * motion
            side[TOE] = side[ANKLE] + [0, 0.16 * sin(foot) - 0.044 * cos(foot),
                                      0.16 * cos(foot) + 0.044 * sin(foot)]
        else:
            stance(side, [sign * width, 0.08, 0.346], [sign * 0.083, 0, 1])
        side[SHOE_AXIS] = RIGHT
        if seat == "chair":
            upper = 0.2 + 1.29 * motion
            lower = 1.16 + 0.53 * motion
            arm(side, unit([-0.012 * sign, -cos(upper), sin(upper)]),
                unit([-0.03 * sign, -cos(lower), sin(lower)]))
            side[GRIP_AXIS] = -sign * RIGHT
    if seat == "box":
        guard(pose)
    if single:
        arms_forward(pose, 0)
    return pose


def add_seated(library: dict, demo: Demo, *, seat: Seat) -> None:
    t = np.linspace(0, 1, round(demo.seconds * 144) + 1)
    path = chair_rise(t) if seat == "chair" else box_squat(t, seat == "single")
    poses = [pose_at(seat, *row) for row in path]
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 1, 0.24, 4.5), demo.cues,
             stops=demo.stops, surface="chair" if seat == "chair" else "tallBox", relaxedHands=True)


def add_chair_leg(library: dict, demo: Demo, *, action: Literal["extend", "march"]) -> None:
    seat_y = 0.57924
    rest = asin((seat_y - 0.51) / 0.43)

    def seated(t: float) -> Points:
        if action == "march":
            lift = 0.35 * (ease(t, 0.01, 0.43) - ease(t, 0.56, 1))
            extend = 0.0
        else:
            # Clear the heel before the shin swings forward.
            lift = 0.044 * (ease(t, 0, 0.165) - ease(t, 0.85, 1))
            extend = 1.32 * (ease(t, 0.125, 0.465) - ease(t, 0.51, 0.89))

        # Let the pelvis roll under the working thigh to keep both sides of the seat loaded.
        roll = 0.65 * lift
        y = seat_y - 0.01212 * lift
        pose = body([0, y, 0.002], sagittal(0.05))
        pose[HEAD] = pose[CHEST] + 0.05 * sagittal(0.05) + 0.168 * sagittal(0.029)
        for sign, side in sides(pose):
            out = sign * RIGHT
            wrist = pose[PELVIS] + 0.1862 * out + 0.195 * UP - 0.04 * FORWARD
            reach(side, wrist, 0.6 * out - FORWARD, -0.195 * out - 0.5 * UP + 0.92 * FORWARD)
            side[GRIP_AXIS] = unit(0.92 * UP + 0.5 * FORWARD)
            side[HIP] = pose[PELVIS] + sign * 0.105 * (cos(roll) * RIGHT - sin(roll) * UP)
            side[SHOE_AXIS] = RIGHT
            if sign < 0:
                stance(side, [-0.105, 0.08, 0.002 + 0.43 * cos(rest)], FORWARD)
                continue
            angle = asin((y - 0.51) / 0.43) - lift
            side[KNEE] = side[HIP] + 0.43 * sagittal(pi / 2 + angle)
            side[ANKLE] = side[KNEE] - 0.43 * sagittal(-extend)
            foot = 1.03 * extend
            side[TOE] = side[ANKLE] + 0.16 * sagittal(pi / 2 - foot) - 0.044 * sagittal(-foot)
        return pose

    add_clip(library, demo.key, demo.seconds, sample_cycle(seated, demo.seconds),
             (demo.yaw, 10, 0.69, 0.19, 2.96), demo.cues, stops=demo.stops,
             surface="chair", alternating=action == "march", relaxedHands=True)
