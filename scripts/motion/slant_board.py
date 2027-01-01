"""Abdominal work at both ends of a 15-degree slant board."""

from math import cos, pi, sin
from typing import Literal, get_args

import numpy as np

from core_floor import curl, raised_leg, reverse_phases, rolling_spine
from cross_curls import shoulder_line
from dynamics import forefoot
from kinematics import (
    CHEST, HEAD, PELVIS, RIGHT, SHOE_AXIS, Demo, Points, add_clip, ease, grip, sides, stance, unit,
)
from mobility import hands_at_ears
from reverse_table import rolling_heel
from rolling_situps import supported_roll
from upper_body import rise_and_fall

Action = Literal["crunch", "turn_crunch", "sit", "turn_sit", "raise", "straight", "reverse"]
SLOPE = pi / 12
BAR_HEIGHT = 0.2106
BAR_POSITION = 0.679
# Rotate vectors with the board, but translate only the landmark positions.
POSITIONS = [*range(11), *range(13, 21)]


def on_board(pose: Points, offset: float, *, head_up: bool) -> Points:
    pose[POSITIONS, 2] += offset
    if head_up:
        pose *= [-1, 1, -1]
    c, s = cos(SLOPE), sin(SLOPE)
    tilted = pose @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    tilted[POSITIONS, 1] += 0.48
    return tilted


def trunk_lift(t: float, *, sit: bool, twist: bool) -> tuple[Points, float]:
    phase = min(t, 1 - t)
    turn = 0.46 * ease(phase, 0.26, 0.48) if twist else 0
    if sit:
        pose, bend, _ = supported_roll(phase, "flat")
    else:
        pose, bend = curl(rise_and_fall(t, 0.5), turn)
    # Set the heels on the vinyl with the laces just under the roller.
    offset = 0.046
    pitch = 0.44
    height, _ = rolling_heel(pitch, 0)
    for sign, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
        stance(side, [sign * 0.105, height, BAR_POSITION - 0.093 - offset], [sign * 0.04, 1, 0.1], forefoot(-pitch))
    across = shoulder_line(pose, turn)
    trunk = unit(pose[CHEST] - pose[PELVIS])
    front = np.cross(across, trunk)
    crown = unit(pose[HEAD] - pose[CHEST])
    hands_at_ears(pose, across, crown, 0, 0.94 * front - 0.72 * trunk, front)
    return on_board(pose, offset, head_up=False), bend


def leg_lift(t: float, action: Action) -> tuple[Points, float]:
    offset = 0.363
    if action == "reverse":
        fold, roll = reverse_phases(t)
        pose, bend = rolling_spine(roll)
        # With the arms overhead, the back rolls onto the shoulder blades earlier.
        pose[POSITIONS, 1] += 0.00054 * ease(roll, 0, 0.24) - 0.00014
        pose[HEAD, 1] = 0.1131
        hip, knee = 0.04 - 0.735 * fold, 1.50 - 0.17 * fold
    else:
        lift = rise_and_fall(t, 0.45)
        pose, bend = curl(0)
        if action == "straight":
            hip, knee = 1.429 - 1.714 * lift, 0.054
        else:
            hip, knee = 1.39 - 1.75 * lift, 0.19 + 1.12 * lift
    for sign, side in sides(pose):
        raised_leg(side, hip, knee)
        target = [sign * 0.244, BAR_HEIGHT, -BAR_POSITION - offset]
        grip(side, target, [sign * 0.46, 1, 0], -sign * RIGHT)
    return on_board(pose, offset, head_up=True), bend


def add_board(library: dict, demo: Demo, *, action: Action) -> None:
    if action not in get_args(Action):
        raise ValueError("Unknown board movement")
    times = np.linspace(0, 1, 2 * round(72 * demo.seconds) + 1)
    head_up = action in ("raise", "straight", "reverse")
    twist = action in ("turn_crunch", "turn_sit")
    if head_up:
        frames = (leg_lift(t, action) for t in times)
    else:
        sit = action in ("sit", "turn_sit")
        frames = (trunk_lift(t, sit=sit, twist=twist) for t in times)
    poses, bends = zip(*frames)
    # Look above the knees to show which shoulder crosses the midline.
    camera = (demo.yaw, 24 if twist else 12, 0.72, -0.16 if head_up else 0, 4.4)
    add_clip(library, demo.key, demo.seconds, poses, camera,
             demo.cues, stops=demo.stops, spineBend=bends, alternating=twist,
             surface="headUpBoard" if head_up else "feetUpBoard")
