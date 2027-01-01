"""Rows with one foot forward. The longer stances pivot on the rear forefoot."""

from math import cos, pi, sin
from typing import Literal

import numpy as np

from dumbbell_hinges import draw
from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HEAD, HIP, KNEE, RIGHT, SHOE_AXIS, SHOULDER, UP,
    ClipOptions, Demo, Points, add_clip, arm, body, reach, sagittal, sample_cycle, sides, stance, unit,
)
from rows import pull

Row = Literal["single", "pair", "bell", "lunge", "fly", "open"]


def brace(side: Points, depth: float) -> None:
    # The palm follows the slope of the thigh as the front knee bends.
    along = unit(side[KNEE] - side[HIP])
    normal = unit(np.cross(along, RIGHT))
    wrist = side[KNEE] - 0.123 * along + (0.112 + 0.0034 * depth**2) * normal
    reach(side, wrist, [-1, 0, -0.02], along)
    side[GRIP_AXIS] = unit(np.cross(normal, along))


def rear_foot(side: Points, x: float, z: float, yaw: float, depth: float = 0) -> None:
    # Point the rear shoe along the shin, keeping the ball of the foot fixed.
    lateral = np.array([cos(yaw), 0, -sin(yaw)])
    arc = forefoot(1.19 + 0.122 * depth)
    foot = arc[1] * UP + arc[2] * np.cross(lateral, UP)
    stance(side, [x, 0.036, z] - foot, foot, foot)
    side[SHOE_AXIS] = lateral


def setup(action: Row, lift: float) -> tuple[Points, float]:
    depth = 1 - lift if action == "lunge" else 0
    if action in ("pair", "single"):
        pitch = 1.235
        pose = body([-0.055, 0.874, -0.242], sagittal(pitch))
        stance(pose[3:13], [-0.154, 0.08, 0], [-0.09, 0, 1])
        stance(pose[13:23], [0.136, 0.08, -0.145], [0.063, 0, 1])
    elif action == "open":
        turn = 0.66 * lift - 0.104
        pitch = 1.136 - 0.212 * lift
        pose = body([-0.079, 0.718, -0.337], sagittal(pitch))
        stance(pose[3:13], [-0.186, 0.08, 0], [-0.06, 0, 1])
        rear_foot(pose[13:23], 0.312, -0.71, -0.645)
        across = cos(turn) * RIGHT - sin(turn) * sagittal(pitch + pi / 2)
        for sign, side in sides(pose):
            side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        arm(pose[3:13], unit([0.124, -1, 0.18]), unit([0.179, -1, 0.39]), FORWARD)
    elif action == "fly":
        pitch = 1.02
        pose = body([-0.119, 0.689, -0.366], sagittal(pitch))
        stance(pose[3:13], [-0.146, 0.08, 0], [-0.086, 0, 1])
        rear_foot(pose[13:23], 0.357, -0.749, -0.70)
    else:
        pitch = 1.02 - 0.246 * depth
        pelvis = [-0.109 + 0.033 * depth, 0.735 - 0.164 * depth, -0.341 - 0.005 * depth]
        pose = body(pelvis, sagittal(pitch))
        stance(pose[3:13], [-0.155, 0.08, 0], [-0.04, 0, 1])
        rear_foot(pose[13:23], 0.202, -0.906, -0.31, depth)
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.82 * pitch)
    if action not in ("pair", "open"):
        brace(pose[3:13], depth)
    return pose, pitch


def outward(start: Points, angle: float, forward: float) -> Points:
    x, y, z = start
    return unit([x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle), z + forward])


def staggered(t: float, action: Row) -> Points:
    phase = 2 * t if action == "fly" else t
    lift = pull(phase - 1 if phase > 1 else phase)
    pose, pitch = setup(action, lift)
    for sign, side in sides(pose):
        if sign < 0 and action != "pair":
            continue
        side[SHOULDER] += 0.017 * (lift - 0.5) * sagittal(pitch - pi / 2)
        if action == "pair":
            draw(side, sign, lift)
        elif action == "open":
            angle = 0.08 + 1.71 * lift
            upper = [-0.176 + 0.723 * lift + 0.142 * sin(pi * lift), -cos(angle) + 0.306 * lift, -sin(angle)]
            lower = [-0.065 + 0.282 * lift, -1, 0.105 + 0.21 * lift]
            arm(side, unit(upper), unit(lower), FORWARD)
        else:
            # Return to the same hanging arm before opening into the fly.
            row = lift if phase <= 1 else 0
            fly = lift - row
            angle = 0.072 + 1.616 * row
            upper = np.array([0.154 + 0.187 * row, -cos(angle), -sin(angle)])
            lower = np.array([0.179, -1, 0.057 + 0.162 * row])
            arm(side, outward(upper, 1.368 * fly, -0.116 * fly),
                outward(lower, 1.25 * fly, 0.055 * fly), FORWARD)
            if action == "bell":
                side[GRIP_AXIS] = -RIGHT
    return pose


def add_staggered_row(library: dict, demo: Demo, *, action: Row) -> None:
    props: ClipOptions
    if action == "bell":
        props = {"prop": "bell"}
    elif action == "pair":
        props = {"prop": "pair", "pairSize": "regular"}
    elif action in ("single", "fly", "lunge", "open"):
        props = {"prop": "single", "pairSize": "regular"}
    else:
        raise ValueError(f"Unknown staggered row: {action}")
    poses = sample_cycle(lambda t: staggered(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 5, 0.67, -0.14, 3.36), demo.cues,
             stops=demo.stops, surface="floor", **props)
