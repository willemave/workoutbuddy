"""Seated balances with the hands free to reach, punch or curl."""

from math import cos, pi, sin
from typing import Literal, NamedTuple

import numpy as np

from bell_presses import hold_horns
from core_floor import raised_leg, sweep_leg
from dynamics import forefoot
from kinematics import (
    CHEST, RIGHT, SHOE_AXIS, SHOULDER, UP, Demo, Points, add_clip, ease, reach, sagittal, sides, stance, unit,
)
from mobility import spine
from reverse_table import rolling_heel
from situps import reach_up
from strikes import fist

Action = Literal["boat", "v", "lean", "pulse", "jab", "cross", "twist", "curl"]


class Seat(NamedTuple):
    pitch: float
    height: float
    travel: float = 0
    turn: float = 0
    bend: float = 0.37


def support(action: Action, phase: float) -> Seat:
    # Follow the seat of the shorts over the mat as the pelvis rolls. Each leg
    # position changes the contact radius and how far the upper body must lean.
    if action == "boat":
        return Seat(-0.638, 0.1198)
    if action == "v":
        return Seat(-0.592, 0.1156, bend=0.23)
    if action == "lean":
        height = 0.10614 + 0.032 * phase - 0.012 * phase**2
        travel = -0.044 * phase - 0.0106 * phase**2
        return Seat(-0.055 - 0.541 * phase, height, travel, bend=0.09 + 0.18 * phase)
    if action == "pulse":
        return Seat(-0.61 + 0.1 * phase, 0.12048 - 0.00255 * phase, 0.0115 * phase)
    if action == "twist":
        return Seat(-0.435, 0.11355, turn=0.93 * phase)
    if action == "jab":
        return Seat(-0.586 - 0.026 * phase, 0.11845 + 0.00062 * phase, -0.0036 * phase, 0.084 * phase)
    if action == "cross":
        return Seat(-0.60 - 0.026 * phase, 0.11915 + 0.00056 * phase, -0.0031 * phase, 0.236 * phase)
    if action == "curl":
        height = 0.1216 + 0.0002 * phase - 0.0011 * phase**2
        return Seat(-0.782 + 0.137 * phase, height, 0.0162 * phase)
    raise ValueError(f"Unknown balance: {action}")


def legs(pose: Points, action: Action, phase: float) -> None:
    airborne = {
        "boat": (0.928, 1.007, 0.055), "v": (0.693, 0.092, 0.035), "jab": (0.799, 1.062, 0.055),
        "cross": (0.915, 0.87, 0.055), "curl": (1.094, 0.789, -0.074),
    }
    if action in airborne:
        hip, knee, sweep = airborne[action]
        for sign, side in sides(pose):
            raised_leg(side, hip, knee, 0.264)
            sweep_leg(side, hip + knee / 2, sign * sweep)
        return

    if action == "lean":
        tilt = 0.911 + 0.493 * phase + 0.268 * phase**2
        height, distance = rolling_heel(tilt, 0.8571 - rolling_heel(0.911, 0)[1])
    else:
        tilt, distance = (0.847, 0.769) if action == "pulse" else (0.58, 0.59)
        height, _ = rolling_heel(tilt, distance)
    for sign, side in sides(pose):
        stance(side, [sign * 0.115, height, distance], UP, forefoot(-tilt))
        side[SHOE_AXIS] = RIGHT


def balance(t: float, action: Action) -> tuple[Points, float]:
    phase = sin(pi * t)**2 if action in ("lean", "pulse") else ease(t, 0.023, 0.489) - ease(t, 0.534, 0.976)
    seat = support(action, phase)
    pose = spine(np.array([0, seat.height, seat.travel]), seat.pitch, seat.bend, seat.pitch + 0.37)
    legs(pose, action, phase)
    forward = sagittal(pi / 2 + seat.pitch)
    across = RIGHT * cos(seat.turn) + forward * sin(seat.turn)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across

    if action == "curl":
        hold_horns(pose, 1.212 + 0.31 * phase, 1.003 - 1.129 * phase)
    elif action in ("jab", "cross"):
        target = unit([-0.29 if action == "cross" else -0.072, 0.231, 1])
        for sign, side in sides(pose):
            fist(side, sign, pose[CHEST], phase if sign > 0 else 0, target)
    elif action == "twist":
        # Sweep beside the knee in the rotated rib cage frame. Move the elbow
        # pole along the arc to avoid a flip as the hands pass shoulder level.
        front = -sin(seat.turn) * RIGHT + cos(seat.turn) * forward
        up = sagittal(seat.pitch)
        angle = 0.49 + 1.732 * phase
        direction = cos(angle) * up + sin(angle) * front
        tangent = -sin(angle) * up + cos(angle) * front
        for sign, side in sides(pose):
            wrist = pose[CHEST] + 0.56 * direction + 0.083 * sign * across
            reach(side, wrist, sign * 0.63 * across + tangent, unit(direction - 0.245 * sign * across))
    else:
        reach_up(pose, 1.572 if action in ("lean", "v") else 1.671, 0.213)
    return pose, seat.bend


def add_balance(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses, bends = zip(*(balance(t, action) for t in times))
    punches = action in ("jab", "cross")
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 19, 0.5, 0, 3.5), demo.cues,
             stops=demo.stops, spineBend=bends, alternating=punches or action == "twist",
             fists=punches, prop="horns" if action == "curl" else "none")
