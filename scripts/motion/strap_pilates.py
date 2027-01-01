"""TRX Pilates. Press open hands into the fabric below the rubber grips."""

from math import atan2, cos, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from core_floor import curl, raised_leg
from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HEAD, PELVIS, RIGHT, SHOE_AXIS, SHOULDER, UP, WRIST, ClipOptions, Demo, Points,
    add_clip, arm, ease, sagittal, sides, stance, unit,
)
from mobility import spine
from reverse_table import rolling_heel
from rolling_situps import supported_roll
from situps import rolling_phase
from suspension import TOP

Action = Literal["bicycle", "teaser", "rollback", "row", "teaser_row", "roll_up"]

# Seat height for bent knees and the change from the supported sit-up
# with long legs. Sample the back-to-hip transfer more densely.
SEAT = CubicSpline(
    np.linspace(0, 1, 13),
    np.array([75.36, 79.878, 84.277, 88.495, 93.023, 96.552, 99.93,
              103.308, 106.587, 109.365, 111.843, 114.122, 115.97]) / 1000,
)
ROLL_HEIGHT = CubicSpline(
    np.array([0, 8, 16, 20, 24, 25, 27, 28, 29, 30, 31, 32, 33, 38, 40,
              44, 48, 49, 50, 51, 52, 56, 64, 72, 80, 88, 96, 104, 112, 120]) / 240,
    np.array([0.55, 0.590, 0.540, 0.703, 0.757, 0.689, 0.417, 0.167, -0.174, -0.121,
              0.062, 0.149, 0.168, 0.165, 0.120, 0.015, -0.05, -0.207, -0.255, 0.219,
              0.585, 1.14, 1.068, 1.571, 2.9, 3.312, 0.323, -5.518, -9.799, -10.82]) / 1000,
    bc_type="clamped",
)
# Squared speed along the arc, fitted with tension at the palms and
# the ground reaction within the back, seat and heel contacts.
ROLL_RATES = (
    1.00094, 1.00317, 1.00528, 1.00666, 1.00598, 1.00095, 0.98842, 0.96511,
    0.92939, 0.88463, 0.84427, 0.83822, 0.91868, 1.16089, 1.65187, 2.45514,
    3.54294, 4.67285, 5.26436, 4.11840, 3.37493, 3.01572, 2.77946, 2.67354,
    2.65064, 2.75382, 2.98395, 3.31301, 3.81016, 4.50527, 5.35502, 6.08011,
    5.54070, 5.01604, 4.54884, 3.81918, 2.86803, 2.08447, 1.49034, 1.04709,
    0.70939, 0.45591, 0.27235, 0.14191, 0.06329, 0.02186, 0.02238, 0.04655,
    0.10813, 0.22788, 0.38657, 0.52956, 0.63178, 0.73830, 0.82871, 0.90963,
    0.96458, 0.99606, 1.01000, 1.01335, 1.01149, 1.00793, 1.00452, 1.00202,
    1.00049, 0.99974, 0.99949, 0.99951, 0.99964, 0.99978, 0.99989, 0.99996,
    1.00000, 1.00002, 1.00003, 1.00003,
)


def loop_arm(side: Points, sign: int, junction: Points, length: float, upper_yaw: float, lower_yaw: float) -> Points:
    """Solve arm elevation with the loop normal pointing back to the junction."""
    offset = junction - side[SHOULDER]
    upper = cos(upper_yaw) * FORWARD + sign * sin(upper_yaw) * RIGHT
    lower = cos(lower_yaw) * FORWARD + sign * sin(lower_yaw) * RIGHT
    # The grip in StrapLoop.palm is 16 mm along the hand from the wrist
    # and 131.3 mm above it. Resolve the line along and across the forearm.
    x, y, z = offset @ lower, offset[1], offset @ upper
    dot = upper @ lower
    squared = offset @ offset + 0.30**2

    def error(angle: float) -> float:
        u, v = cos(angle - 0.09), sin(angle - 0.09)
        c, s = cos(angle), sin(angle)
        along = x * c + y * s - 0.30 * (dot * c * u + s * v)
        across = sqrt(squared - 0.60 * (z * u + y * v) - along**2)
        return (along - 0.296)**2 + (across - 0.1313)**2 - length**2

    angle = brentq(error, -1.10, 1)
    forearm = cos(angle) * lower + sin(angle) * UP
    arm(side, cos(angle - 0.09) * upper + sin(angle - 0.09) * UP, forearm)
    axis = unit(np.cross(forearm, junction - side[WRIST]))
    side[GRIP_AXIS] = sign * axis
    return side[WRIST] + 0.016 * forearm + 0.1313 * np.cross(axis, forearm)


def straps(pose: Points, anchor_z: float, length: float, row: float = 0, sweep: float = 0) -> None:
    pose[23] = [0, 2.25, anchor_z]
    junction = pose[23] - TOP * UP
    # The junction itself swings as either hand moves.
    for _ in range(8):
        left = loop_arm(pose[3:13], -1, junction, length,
                        0.16 + 1.88 * row + 1.53 * sweep, 0.16 + 0.08 * row + 1.49 * sweep)
        right = loop_arm(pose[13:23], 1, junction, length, 0.16 + 0.14 * sweep, 0.16 + 0.085 * sweep)
        junction = pose[23] + TOP * unit(0.5 * (left + right) - pose[23])


def roll_up(phase: float) -> tuple[Points, float]:
    pose, bend, _ = supported_roll(phase, "extended")
    bow = ease(phase, 0.325, 0.5)
    base = pose[PELVIS].copy()
    base[2] -= 0.002 * bow
    base[1] += ROLL_HEIGHT(phase) + 0.0127 * ease(phase, 0.241, 0.456)
    trunk = pose[CHEST] - pose[PELVIS]
    pitch = atan2(trunk[2], trunk[1])
    gaze = pose[HEAD] - pose[CHEST] - 0.05 * sagittal(pitch + bend / 2)
    bend += 0.81 * bow
    pose = spine(base, pitch + 0.819 * bow, bend, atan2(gaze[2], gaze[1]) + 1.35 * bow)
    # Let the heels glide as the pelvis rolls, keeping the legs long.
    toe = 1.29 - 0.16 * ease(phase, 0.19, 0.415)
    height = rolling_heel(toe, 0)[0]
    length = sqrt(0.8596**2 - 0.008**2 - (height - base[1])**2)
    for sign, side in sides(pose):
        stance(side, [sign * 0.113, height, base[2] + length], UP, forefoot(-toe))
        side[SHOE_AXIS] = RIGHT
    straps(pose, 0.724, 1.533)
    return pose, bend


def bicycle(t: float) -> tuple[Points, float]:
    pose, bend = curl(0.70)
    for sign, side in sides(pose):
        draw = 0.5 - 0.5 * sign * cos(pi * t)
        raised_leg(side, 1.092 - 1.55 * draw, 0.184 + 1.79 * draw)
    straps(pose, 0.06, 1.564)
    return pose, bend


def seated(t: float, action: Literal["teaser", "rollback", "row", "teaser_row"]) -> tuple[Points, float, float]:
    left = right = row = sweep = shift = 0.0
    lean, bend = -0.41, 0.57
    if action == "rollback":
        back = ease(2 * min(t, 1 - t), 0, 1)
        lean, bend = -0.41 * back, 0.12 + 0.45 * back
        seat, shift = SEAT(back), 0.066 * (1 - back)
        anchor, length = 0.68, 1.263
    elif action == "teaser":
        left = ease(t, 0, 0.238) - ease(t, 0.762, 1)
        right = ease(t, 0.218, 0.455) - ease(t, 0.545, 0.782)
        seat = 0.11597 - 0.00106 * (left + right)
        anchor, length = 0.36, 1.225
    else:
        if action == "teaser_row":
            left = right = 1.0
        # Stay square during the pull. Lean back just enough to balance
        # the reaching arm while the pelvis stays on the mat.
        row = ease(t, 0, 0.261) - ease(t, 0.27, 0.566)
        sweep = ease(t, 0.26, 0.565) - ease(t, 0.587, 1)
        counter = 0.030 * (0.44 * row + sweep)
        lean -= counter
        bend -= 2 * counter
        seat = 0.11597 - 0.00219 * left
        anchor, length = -0.06, 1.252

    pose = spine(np.array([0, seat, shift]), lean, bend, 0.08)
    turn = 0.695 * sweep
    across = cos(turn) * RIGHT + sin(turn) * sagittal(lean + pi / 2)
    for (sign, side), lift in zip(sides(pose), (left, right), strict=True):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        ankle = [sign * (0.113 - 0.015 * lift), rolling_heel(0.881, 0)[0] + 0.397 * lift,
                 0.628 - 0.062 * ease(lift, 0, 1)]
        stance(side, ankle, [sign * 0.035, 1, 0], forefoot(-0.881 + 0.45 * lift))
        side[SHOE_AXIS] = RIGHT
    straps(pose, anchor, length, row, sweep)
    return pose, bend, -0.53 * sweep


def add_strap_pilates(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, 2 * round(72 * demo.seconds) + 1)
    options: ClipOptions = {}
    if action == "roll_up":
        poses, bends = zip(*(roll_up(t) for t in rolling_phase(times, ROLL_RATES)))
        view = (demo.yaw, 16, 0.466, 0.083, 3.78)
        options["matOffset"] = 0.105
    elif action == "bicycle":
        poses, bends = zip(*(bicycle(t) for t in times))
        view = (demo.yaw, 16, 0.39, 0.056, 3.3)
        options["alternating"] = True
    elif action in ("teaser", "rollback", "row", "teaser_row"):
        poses, bends, turns = zip(*(seated(t, action) for t in times))
        view = (demo.yaw, 14, 0.54, 0.013, 3.63)
        if action in ("row", "teaser_row"):
            options["headTurn"] = turns
        options["alternating"] = action != "rollback"
    else:
        raise ValueError(f"Unknown strap Pilates movement: {action}")
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops,
             prop="palmStraps", spineBend=bends, **options)
