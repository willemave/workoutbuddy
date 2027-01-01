"""Kettlebell drills with a planted stance. Positions in metres, angles in radians."""

from math import cos, pi, radians, sin, sqrt
from typing import Literal

import numpy as np

from kinematics import (
    CHEST, FORWARD, HAND, HEAD, RIGHT, SHOULDER, UP, Demo, Points, add_clip,
    arm, body, grip, sample_cycle, sides, stance, unit,
)
from squats import planted, rack_to_overhead
from upper_body import rise_and_fall


def gorilla_row(t: float, turn: float) -> Points:
    lift = rise_and_fall(t, 0.433)
    pitch = 1.222
    pose = planted(0.691, 0.231, pitch, 0.375, 0.48, 0.83)
    angle = lift * turn
    across = np.array([cos(angle), sin(angle) * sin(pitch), -sin(angle) * cos(pitch)])
    for sign, side in sides(pose):
        move = lift if sign > 0 else 0
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        # The opposite hand bears on the stationary bell throughout the pull.
        target = [sign * (0.115 + 0.044 * move), 0.2392 + 0.369 * move, 0.259 - 0.095 * move]
        grip(side, target, [sign * 0.119, 0, -1], -sign * RIGHT)
    return pose


def curl(t: float) -> Points:
    lift = rise_and_fall(t, 0.465)
    pose = planted(0.924, 0.018, 0.015, 0.169, 0.106, 0.17)
    arm(pose[3:13], unit([-0.22, -1, 0.02]), unit([-0.155, -1, 0.243]))
    forearm = 0.404 + 2.18 * lift
    upper = unit([0.219, -1, 0.146 + 0.03 * lift])
    lower = np.array([0, -cos(forearm), sin(forearm)])
    side = pose[13:23]
    arm(side, upper, lower, RIGHT)
    # The weight hangs vertically until contact with the wrist tips it forward.
    tilt = np.logaddexp(0, 16 * (forearm - radians(133))) / 16
    pose[23] = side[HAND] + 0.158 * np.array([0, -cos(tilt), sin(tilt)])
    return pose


def windmill(depth: float, turn: float) -> Points:
    # Hinge in the direction of the toes. The chest rotates farther than
    # the hips to stack the upper shoulder under the bell.
    angle = depth * 1.17
    across = (RIGHT + FORWARD) / sqrt(2)
    ahead = (FORWARD - RIGHT) / sqrt(2)
    spine = cos(angle) * UP + sin(angle) * ahead
    slope = sin(angle) * UP - cos(angle) * ahead
    hip_angle = 0.956 + 0.159 * depth
    rib_angle = 0.956 - 0.78 * depth
    hips = cos(hip_angle) * slope + sin(hip_angle) * across
    shoulders = cos(rib_angle) * slope + sin(rib_angle) * across

    width = 0.185
    x = 0.004 + 0.216 * sin(angle)
    z = -0.001 - 0.136 * sin(angle)
    # Maintain the length of the loaded leg while the other knee softens.
    rear = x * RIGHT + z * FORWARD + 0.105 * hips
    height = 0.08 + sqrt(0.856**2 - (rear[0] - width)**2 - rear[2]**2) - rear[1]
    pose = body([x, height, z], spine, hips)
    pose[17] = pose[CHEST] + 0.185 * shoulders + 0.023 * spine
    pose[7] = pose[CHEST] - 0.185 * shoulders
    for sign, side in sides(pose):
        stance(side, [width * sign, 0.08, 0], ahead, 0.16 * ahead - 0.044 * UP)

    rack_to_overhead(pose[13:23], 1)
    front = np.cross(shoulders, spine)
    chin = 0.988 - 0.87 * depth + 0.174 * sin(pi * depth)
    head = unit(spine - chin * (cos(turn) * front + sin(turn) * shoulders))
    pose[HEAD] = pose[CHEST] + 0.05 * spine + 0.168 * head
    upper = unit([-0.186 + 0.357 * depth, -1, 0.155 - 0.60 * depth - 0.052 * sin(pi * depth)])
    lower = unit([0.352 - 0.136 * depth, -1, 0.36 - 0.49 * depth])
    arm(pose[3:13], upper, lower)
    return pose


def add_drill(library: dict, demo: Demo, *, action: Literal["row", "square_row", "curl", "windmill"]) -> None:
    view = (demo.yaw, 7, 0.92, 0.12, 4.15)
    if action == "windmill":
        times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
        depths = np.array([rise_and_fall(t, 0.516) for t in times])
        turns = 0.94 + 0.409 * depths
        poses = [windmill(d, turn) for d, turn in zip(depths, turns, strict=True)]
        add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops,
                 prop="rack", headTurn=turns.tolist(), surface="floor")
    elif action == "curl":
        add_clip(library, demo.key, demo.seconds, sample_cycle(curl, demo.seconds), view, demo.cues,
                 stops=demo.stops, prop="turnover", surface="floor")
    else:
        turn = {"row": 0.163, "square_row": 0}[action]
        cycle = sample_cycle(lambda t: gorilla_row(t, turn), demo.seconds)
        add_clip(library, demo.key, demo.seconds, cycle, view, demo.cues, stops=demo.stops,
                 prop="bell", pairedBells=True, alternating=True, surface="floor")
