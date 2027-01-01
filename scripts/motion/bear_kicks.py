"""Pivot on one forefoot and thread the opposite leg under a raised hand."""

from math import acos, cos, hypot, pi, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from crawling import TORSO, move_pairs, travel
from dynamics import forefoot
from kinematics import (
    ANKLE, FORWARD, GRIP_AXIS, HAND, HIP, KNEE, PALM, RIGHT, SHOE_AXIS, SOLE, TOE, UP, WRIST,
    Demo, Points, add_clip, body, ease, glide, joint, reach, sagittal, sides, stance, unit,
)
from pikes import fold_frame
from plank_turns import elbow_lead

Action = Literal["hover", "dog", "crawl"]
WRIST_PLANT = np.array([-0.212, 0.047, 0.455])
TOE_PLANT = np.array([0.136, 0.0366, -0.35])
DIAGONAL = unit((TOE_PLANT - WRIST_PLANT) * [1, 0, 1])
KICK = np.cross(DIAGONAL, UP)
REST = np.array([0, 0.539, -0.04])
TRANSFER = 0.084 * RIGHT
HEEL = 1.375
SHOULDER = 0.52 * sagittal(pi / 2 - 0.105) - 0.185 * RIGHT
ARM = np.linalg.norm(SHOULDER + REST - WRIST_PLANT)
RADIUS = hypot(0.52, 0.185)


def trunk(pelvis: Points, turn: float) -> Points:
    # Solve the planted shoulder first, then turn the chest around the hip-to-shoulder diagonal.
    pole = (1 - turn) * SHOULDER + turn * (UP - 0.05 * KICK)
    shoulder = joint(pelvis, WRIST_PLANT, pole, RADIUS, ARM + (0.561 - ARM) * turn)
    axis = (shoulder - pelvis) / RADIUS
    target = (1 - turn) * RIGHT + turn * (0.92 * DIAGONAL + 0.36 * UP)
    transverse = unit(target - np.dot(target, axis) * axis)
    up = (0.52 * axis + 0.185 * transverse) / RADIUS
    across = (0.52 * transverse - 0.185 * axis) / RADIUS
    pose = body(pelvis, up, across)
    hips = unit((1 - turn) * RIGHT + turn * (0.95 * DIAGONAL + 0.32 * UP))
    for sign, side in sides(pose):
        side[HIP] = pelvis + 0.105 * sign * hips
    reach(pose[3:13], WRIST_PLANT, [-0.57, 0, -1], PALM)
    return pose


def folded(side: Points, sign: int) -> None:
    toe = TOE_PLANT * [sign, 1, 1]
    stance(side, toe - forefoot(HEEL), [sign * 0.11, -1, 1.4], forefoot(HEEL))
    side[SHOE_AXIS] = RIGHT


def pivot(side: Points, turn: float) -> None:
    # The pivot is on the tread, 10 mm beyond the toe landmark. Lower the heel as the knee opens.
    yaw = 2.25 * glide((turn - 0.12) / 0.69, ramp=0.29)
    tilt = HEEL * (1 - ease(turn, 0.115, 0.899)) + 0.112 * ease(turn, 0.24, 0.72) * (1 - ease(turn, 0.77, 1))
    across = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    front = sin(yaw) * RIGHT + cos(yaw) * FORWARD
    _, dy, dz = forefoot(tilt)
    toe = TOE_PLANT + 0.010 * (FORWARD - front)
    opening = ease(turn, 0.02, 0.72)
    aim = front * (1.4 - opening) + (1.6 * opening - 1) * UP
    aim += (0.11 * (1 - opening) + 0.06 * sin(pi * turn)) * across
    foot = dz * front + dy * UP
    stance(side, toe - foot, aim, foot)
    side[SHOE_AXIS] = across


ENTRY = trunk(REST - TRANSFER, 0)
folded(ENTRY[3:13], -1)

# The knee clears the mat before the shin swings past the supporting leg.
KNOTS = [0, 0.16, 0.35, 0.5, 0.65, 0.82, 1]
THIGH = CubicSpline(KNOTS, [
    unit(ENTRY[4] - ENTRY[3]), [0.22, -0.88, 0.455], [0.45, -0.74, 0.53], [0.59, -0.48, 0.65],
    [0.71, -0.25, 0.65], [0.90, 0.08, 0.45], KICK + 0.08 * UP,
])
SHIN = CubicSpline(KNOTS, [
    unit(ENTRY[5] - ENTRY[4]), [-0.22, 0.31, -0.94], [-0.39, 0.085, -0.9], [-0.29, -0.079, -0.93],
    [0.45, -0.178, -0.8], [0.92, -0.25, -0.09], KICK - 0.22 * UP,
])
TIMING = CubicSpline([0, 0.195, 0.33, 0.415, 0.566, 0.736, 0.867, 1],
                     [0, 0.185, 0.353, 0.467, 0.605, 0.758, 0.854, 1])


def extend(side: Points, turn: float) -> None:
    thigh, shin = unit(THIGH(turn)), unit(SHIN(turn))
    side[KNEE] = side[HIP] + 0.43 * thigh
    side[ANKLE] = side[KNEE] + 0.43 * shin
    axis = unit(np.cross(thigh, shin))
    forward = unit(np.cross(shin, axis) + 0.26 * shin)
    blend = ease(turn, 0.004, 0.486)
    across = unit((1 - blend) * RIGHT + blend * axis)
    foot = (1 - blend) * unit(forefoot(HEEL)) + blend * forward
    side[SHOE_AXIS] = across
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * unit(foot - np.dot(foot, across) * across)


def kick_through(t: float) -> Points:
    turn = glide((t - 0.207) / 0.793, ramp=0.265)
    ready = REST - ease(t, 0, 0.195) * TRANSFER
    finish = WRIST_PLANT * [1, 0, 1] + 0.399 * DIAGONAL + 0.256 * UP - 0.124 * KICK
    arc = sin(turn * pi)
    pelvis = (1 - turn) * ready + turn * finish + 0.107 * arc * UP
    pelvis += arc**2 * (0.098 * DIAGONAL - 0.032 * KICK)
    pose = trunk(pelvis, turn)
    pivot(pose[13:23], turn)
    if turn > 0:
        extend(pose[3:13], turn)
    else:
        folded(pose[3:13], -1)
    lift = ease(t, 0.195, 0.86)
    wrist = WRIST_PLANT * [-1, 1, 1]
    if lift == 0:
        reach(pose[13:23], wrist, [0.57, 0, -1], PALM)
    else:
        elbow_lead(pose, ENTRY, wrist, lift)
    return pose


def downward_dog(start: Points, lift: float) -> Points:
    foot = forefoot(HEEL * (1 - lift) + 0.19 * lift)
    ankle = TOE_PLANT * [0, 1, 1] - foot
    half_bend = acos(np.linalg.norm(start[3] - start[5]) / 0.86) * (1 - lift) + 0.055 * lift
    pose = fold_frame(start, lift, foot, 0.86 * cos(half_bend), 1.09, 0.578)
    for sign, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
        stance(side, ankle + sign * TOE_PLANT[0] * RIGHT, [sign * 0.11, -1, 1.4], foot)
        reach(side, WRIST_PLANT * [-sign, 1, 1], [sign * 0.57, 0, -1], PALM)
    return pose


def approach(start: Points, count: int, step: float) -> Points:
    # Leave four contacts down at each end to settle the crawl before transferring weight for the kick.
    pause = round(count * 0.11)
    moving = count - 2 * pause
    offset, lift, load = travel(2 * moving, 3, 0.103, False)
    frames = np.arange(count * 2)
    clock = np.clip(np.minimum(frames, count * 2 - frames) - pause, 0, moving)
    offset = offset[clock] - offset.max()
    hover = start.copy()
    hover[TORSO, 2] -= REST[2]
    path = move_pairs(hover, offset, lift[clock], load[clock], step, lateral=False, pitch=HEEL, hand_share=0.60)
    for i, pose in enumerate(path[:count]):
        rest = 1 - ease(i, 0, pause) * ease(count - i, 0, pause)
        pose[TORSO] += rest * (REST + offset[i].mean() * FORWARD - pose[0])
        for sign, side in sides(pose):
            stance(side, side[ANKLE], [sign * 0.11, -1, 1.4], forefoot(HEEL))
            reach(side, side[WRIST], [sign * 0.57, 0, -1], side[HAND] - side[WRIST])
            side[GRIP_AXIS] = 0
    return path[:count]


def add_kick(library: dict, demo: Demo, *, action: Action) -> None:
    count = round(demo.seconds * 144)
    half = count // 2
    prep = round(half * {"hover": 0, "dog": 0.42, "crawl": 0.432}[action])
    path = np.empty((half + 1, 24, 3))
    for i, t in enumerate(TIMING(np.linspace(0, 1, half - prep + 1)), prep):
        path[i] = kick_through(t)
    if action == "dog":
        path[:prep] = [downward_dog(path[prep], 1 - ease(i, 0, prep)) for i in range(prep)]
    elif action == "crawl":
        path[:prep] = approach(path[prep], prep, demo.seconds / count)
    frames = np.arange(count + 1)
    poses = path[np.minimum(frames, count - frames)]
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 20, 0.45, 0.04, 3.77), demo.cues,
             stops=demo.stops, alternating=True, surface="floor" if action == "hover" else "mat")
