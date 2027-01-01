"""Single-leg balance and simultaneous pulls on a fixed suspension trainer."""

from math import acos, atan2, cos, degrees, pi, sin

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, FORWARD, HIP, RIGHT, SHOE_AXIS, SOLE, TOE, UP, Demo, Points, add_clip,
    body, ease, grip, sagittal, sample_cycle, sides, stance, unit,
)
from mobility import spine
from steps import foot
from suspension import PULLS, TOP, Stance, length, pull_path, square_handle, suspend


ANCHOR = np.array([0, 2.25, 1.50])
SPAN = 1.598
SQUAT = Stance(np.array([0, 0.08, 0]), SOLE, np.array([0, 2.25, 1.43]), -1)


def support(pose: Points, reach: float) -> Points:
    # Intersect the reach arc with the circle of constant strap length.
    pose[23] = ANCHOR
    vertical, forward = (ANCHOR - pose[CHEST])[1:]
    radius = np.hypot(vertical, forward)
    angle = atan2(vertical, forward) - acos((radius**2 + reach**2 - SPAN**2) / (2 * radius * reach))
    center = ANCHOR + (reach * cos(angle) - forward) * FORWARD + (reach * sin(angle) - vertical) * UP
    junction = ANCHOR + TOP * unit(center - ANCHOR)
    for sign, side in sides(pose):
        grip(side, center + sign * 0.208 * RIGHT, [sign * 0.14, -1, -0.56], -sign * RIGHT)
        square_handle(side, junction)
    return pose


def step(pelvis: list[float], angle: float, knee: float) -> Points:
    pose = body(pelvis, sagittal(angle))
    stance(pose[3:13], [-0.085, 0.08, 0], [knee, 0, 1])
    pose[3 + SHOE_AXIS] = pose[13 + SHOE_AXIS] = RIGHT
    return pose


def pistol(t: float, action: str) -> Points:
    u = min(t, 1 - t)
    transfer = ease(u, 0, 0.174)
    if action == "swing":
        # Fold the free shin behind the body before swinging through.
        fold = ease(u, 0.149, 0.228) - ease(u, 0.236, 0.409)
        extend = ease(u, 0.211, 0.387)
        clear = 0.041 * (ease(u, 0.136, 0.182) - ease(u, 0.204, 0.313))
        depth = ease(u, 0.255, 0.49)
    else:
        fold = 0.0
        extend = ease(u, 0.145, 0.30)
        clear = 0.026 * (ease(u, 0.135, 0.196) - ease(u, 0.22, 0.305))
        depth = ease(u, 0.18, 0.49)
        if action == "half":
            depth = ease(u, 0.18, 0.365) - 0.46 * ease(u, 0.372, 0.49)

    pose = step([-0.069 * transfer, 0.917 - 0.493 * depth, -0.142 - 0.13 * depth],
                -0.075 + 0.296 * depth, 0.245 * transfer)
    free = pose[13:23]
    rest = np.array([0.085, 0.08, 0]) - free[HIP]
    radius = np.linalg.norm(rest[1:]) * (1 - extend) + (0.845 + 0.006 * depth) * extend - 0.241 * fold
    pitch = atan2(rest[2], -rest[1]) * (1 - extend) + (0.552 + 0.705 * depth) * extend - 0.647 * fold
    ankle = free[HIP] + [rest[0] + 0.037 * extend, clear - radius * cos(pitch), radius * sin(pitch)]
    stance(free, ankle, FORWARD, forefoot(-0.218 * extend - 0.921 * depth + 1.09 * fold))
    return support(pose, np.linalg.norm((ANCHOR - pose[CHEST])[1:]) - SPAN + 0.126 - 0.007 * depth)


def lunge(t: float, action: str) -> Points:
    cross = action in ("curtsy", "cross_drive")
    if action in ("drive", "cross_drive"):
        u = min(t / 0.79, (0.788 - t) / 0.786)
        lift = ease(t, 0.543, 0.769) - ease(t, 0.804, 0.921)
        transfer = ease(t, 0, 0.151) - ease(t, 0.838, 1)
    else:
        u = min(t, 1 - t)
        lift = 0.0
        transfer = ease(u, 0, 0.184)

    back = ease(u, 0.148, 0.353)
    air = ease(u, 0.134, 0.237) - ease(u, 0.29, 0.369)
    down = ease(u, 0.17, 0.475)
    torso = -0.075 + 0.319 * down + 0.188 * (back - down)
    shift = -0.070 * transfer
    if cross:
        shift -= 0.009 * (transfer - back)
    pose = step([shift, 0.917 - 0.39 * down, -0.142 - 0.16 * down - 0.104 * (back - down)],
                torso, 0.234 * transfer)
    free = pose[13:23]
    across = 0.354 * ease(u, 0.196, 0.353) if cross else 0
    foot(free, 0.085 - across, 0.096 * air + 0.423 * lift,
         0.16 - (0.735 if cross else 0.89) * back + 0.128 * lift, 1.32 * back + 0.652 * lift)
    knee = 0.03 * transfer + (0.87 if cross else -0.205) * back
    stance(free, free[ANKLE], [knee, 0, 1], free[TOE] - free[ANKLE])
    return support(pose, np.linalg.norm((ANCHOR - pose[CHEST])[1:]) - SPAN + 0.126 + 0.014 * down)


def forward_fold(t: float) -> tuple[Points, float]:
    bow = ease(t, 0, 0.375) - ease(t, 0.622, 1)
    bend = 0.47 * bow
    pelvis = np.array([0, 0.93 - 0.034 * bow, -0.081 - 0.153 * bow])
    pose = spine(pelvis, 1.97 * bow, bend, 2.7 * bow)
    for sign, side in sides(pose):
        stance(side, [sign * 0.065, 0.08, 0], [sign * 0.049, 0, 1])
        side[SHOE_AXIS] = RIGHT
    return support(pose, 0.633), bend


def hip_hinge(t: float) -> Points:
    down = sin(pi * t)**2
    pose = body([0, 0.90 - 0.030 * down, -0.15 - 0.165 * down], sagittal(-0.05 + 1.24 * down))
    for sign, side in sides(pose):
        stance(side, [sign * 0.134, 0.08, 0], [sign * 0.062, 0, 1])
        side[SHOE_AXIS] = RIGHT
    return support(pose, 0.642)


def hinge(t: float) -> Points:
    u = min(t, 1 - t)
    transfer = ease(u, 0, 0.155)
    down = ease(u, 0.182, 0.475)
    clear = ease(u, 0.139, 0.217) - ease(u, 0.228, 0.410)
    pose = step([-0.069 * transfer - 0.012 * down, 0.917 - 0.075 * down, -0.142 - 0.065 * down],
                -0.075 + 1.188 * down, 0.237 * transfer)
    free = pose[13:23]
    rest = np.array([0.085, 0.08, 0]) - free[HIP]
    pitch = atan2(rest[2], -rest[1]) * (1 - down) - 1.203 * down + 0.26 * clear
    radius = np.linalg.norm(rest[1:]) * (1 - down) + 0.846 * down - 0.22 * clear
    ankle = free[HIP] + [rest[0] - 0.032 * down, -radius * cos(pitch), radius * sin(pitch)]
    stance(free, ankle, sagittal(pi / 2 + 1.203 * down), forefoot(0.314 * clear + 1.18 * down))
    return support(pose, 0.55 + 0.085 * down)


def add_assisted(library: dict, demo: Demo, *, action: str) -> None:
    if action == "fold":
        times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
        poses, bends = zip(*(forward_fold(t) for t in times))
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 1.08, 0.41, 4.66),
                 demo.cues, surface="floor", prop="straps", stops=demo.stops, spineBend=bends)
        return
    pulls = {"row": "low", "mid_row": "mid", "i": "i", "y": "y"}
    if action in pulls:
        style = PULLS[pulls[action]]
        top = pull_path(style, 1, linked=True)
        row = action in ("row", "mid_row")
        strap = length(SQUAT, top, degrees(0.10 if row else 0.081))

        def squat(t: float) -> Points:
            u = min(t, 1 - t)
            amount = 1 - ease(u, 0.008, 0.363)
            if row:
                amount = 0.034 + 0.966 * amount
            path = pull_path(style, amount, linked=True)
            return suspend(SQUAT, strap, path, squat=ease(u, 0.113, 0.474))

        poses = sample_cycle(squat, demo.seconds)
    elif action in ("pistol", "half", "swing"):
        poses = sample_cycle(lambda t: pistol(t, action), demo.seconds)
    elif action in ("reverse", "curtsy", "drive", "cross_drive"):
        poses = sample_cycle(lambda t: lunge(t, action), demo.seconds)
    elif action in ("hinge", "hip_hinge"):
        poses = sample_cycle(hinge if action == "hinge" else hip_hinge, demo.seconds)
    else:
        raise ValueError("Unknown assisted exercise")
    distance = 4.95 if action in ("hinge", "hip_hinge") else 4.45
    alternating = action not in pulls and action != "hip_hinge"
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 1.1, 0.54, distance),
             demo.cues, surface="floor", prop="straps", stops=demo.stops, alternating=alternating)
