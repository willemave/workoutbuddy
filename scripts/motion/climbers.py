"""Grounded mountain climbers with an explicit supporting foot and knee path."""

from math import asin, cos, pi, sin, sqrt
from typing import NamedTuple

import numpy as np

from floor_work import brace_on_toes
from kinematics import (
    ANKLE, HIP, KNEE, PALM, PELVIS, RIGHT, SHOE_AXIS, SOLE, TOE,
    Demo, Points, add_clip, ease, reach, sagittal, sides, unit,
)
from mobility import spine
from planks import forearm


class Drive(NamedTuple):
    sweep: float
    turn: float
    heel_height: float
    heel_offset: float


# Femur arc and hip opening in radians, heel coordinates in metres.
DRIVES = {
    "center": Drive(2.052, 0.066, 0.266, 0),
    "cross": Drive(2.043, -0.752, 0.215, 0.143),
    "outside": Drive(2.285, 0.868, 0.251, -0.025),
    "low": Drive(2.43, 0.945, 0.191, 0.074),
}


def support(depth: float, path: str, bend: float, *, half_width: float = 0.105) -> Points:
    if path == "low":
        return forearm(0, 0.105)
    shift = -0.019 * depth
    height = 0.461 + (0.04 if path == "outside" else 0.093) * depth + 0.02 * sin(pi * depth)
    twist = 0.0
    if path == "cross":
        shift = 0.01 * depth
        twist = -0.535 * ease(depth, 0.12, 1)
    elif path == "outside":
        shift = -0.031 * depth
        twist = 0.14 * depth
    pitch = pi / 2 - asin((0.617 - height) / 0.52)
    hips = cos(twist) * RIGHT + sin(twist) * np.cross(sagittal(pitch), RIGHT)

    # The stance hip stays one straight leg from the approximate heel
    # position. Solve the exact heel roll below, about a fixed toe.
    pivot = 0.105 * hips
    span = sqrt(0.86**2 - (height - pivot[1] - 0.198)**2 - (shift - pivot[0] + 0.105)**2)
    pos = spine(np.array([shift, height, -0.713 + span + pivot[2] + 0.015 * depth]), pitch, bend, pitch + bend)
    for sign, side in sides(pos):
        side[HIP] = pos[PELVIS] + sign * pivot
        brace_on_toes(side, np.array([sign * half_width, 0.0366, -0.667]))
        reach(side, [sign * 0.218, 0.047, 0.584], [sign * 0.57, 0, -1], PALM)
    return pos


def drive_leg(side: Points, depth: float, path: str) -> None:
    if depth == 0:
        return
    arc = DRIVES[path]
    start = unit(side[HIP] - side[ANKLE])
    right = unit(RIGHT - start[0] * start)
    down = np.cross(right, start)
    # Open early to clear the torso on the outside. Turn across only
    # after the leg has cleared the planted shin.
    turn = arc.turn * ease(depth, 0, 0.48)
    if path == "cross":
        turn = arc.turn * ease(depth, 0.42, 1)
    elif path == "low":
        turn = (arc.turn + 0.126 * sin(pi * depth)) * ease(depth, 0, 0.376)
    angle = depth * arc.sweep
    thigh = -cos(angle) * start + sin(angle) * (sin(turn) * right + cos(turn) * down)
    knee = side[HIP] + 0.43 * thigh
    heel = side[ANKLE, 1] * (1 - depth) + arc.heel_height * depth
    heel += (0.04 if path == "cross" else 0.069) * sin(pi * depth) + 0.30 * depth * (1 - depth)**3
    dx = -0.43 * start[0] * (1 - depth) + arc.heel_offset * ease(depth, 0.16, 1)
    dy = heel - knee[1]
    shin = np.array([dx, dy, -sqrt(0.43**2 - dx**2 - dy**2)]) / 0.43

    # Roll about the knee axis so the shoe turns with the shank.
    across = unit(np.cross(thigh, shin))
    foot = unit(side[TOE] - side[ANKLE])
    pitch = -asin(np.dot(start, foot)) * (1 - depth) + 0.235 * depth
    side[KNEE] = knee
    side[ANKLE] = knee + 0.43 * shin
    side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * (cos(pitch) * np.cross(shin, across) + sin(pitch) * shin)
    side[SHOE_AXIS] = across


def knee_drive(progress: float, path: str, tuck: float) -> tuple[Points, float]:
    # Lift the foot before driving through. Slow the swing through
    # toe release to leave time for the shoe to uncurl.
    progress += 0.052 * sin(2 * pi * progress) + 0.04 * sin(4 * pi * progress)
    depth = ease(progress, 0, 1)
    bend = tuck * depth
    pose = support(depth, path, bend)
    drive_leg(pose[13:23], depth, path)
    return pose, bend


def add_climber(library: dict, demo: Demo, *, moves: list[str], tuck: float = 0) -> None:
    if not isinstance(moves, list) or not moves or any(move not in DRIVES for move in moves):
        raise ValueError("Expected one or more known knee paths")
    if len(moves) > 3 or ("low" in moves and len(moves) != 1):
        raise ValueError("Use one forearm drive or up to three high plank drives")
    if tuck and moves != ["center"]:
        raise ValueError("Round the spine only for a single knee tuck")
    if type(tuck) not in (float, int) or not 0 <= tuck <= 0.7:
        raise ValueError("Keep spinal flexion between 0 and 0.7 radians")
    poses = []
    bends = []
    steps = round(demo.seconds * 144 / len(moves))
    for frame in range(steps * len(moves) + 1):
        phase = frame / steps
        index = min(int(phase), len(moves) - 1)
        path = moves[index]
        progress = 1 - 2 * abs(phase - index - 0.5)
        pose, bend = knee_drive(progress, path, tuck)
        poses.append(pose)
        bends.append(bend)
    add_clip(library, demo.key, demo.seconds, np.stack(poses), (demo.yaw, 17, 0.32, 0.15, 3.62),
             demo.cues, stops=demo.stops, matOffset=0.15, alternating=True)
    if tuck:
        library[demo.key]["spineBend"] = bends
