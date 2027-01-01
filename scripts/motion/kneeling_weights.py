"""Pulls and presses from a tall or half kneel."""

from math import cos, pi, sin, sqrt

import numpy as np
from scipy.interpolate import CubicSpline

from dumbbell_hinges import draw
from dumbbells import snatch_grip
from kinematics import (
    CHEST, FORWARD, HEAD, RIGHT, SHOULDER, UP, Demo, Points, add_clip, arm, body, grip, kneel,
    sagittal, sample_cycle, sides, stance,
)
from ropes import kneeling_base
from squats import mirror_grip, press_bells
from upper_body import rise_and_fall


def rack(t: float) -> Points:
    pose = kneeling_base(0.306, 0.025, half=False)
    press_bells(pose, 0, rise_and_fall(t, 0.45))
    return pose


def row(t: float) -> Points:
    pose = kneeling_base(0.674, 0.759, half=False)
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.646)
    for sign, side in sides(pose):
        draw(side, sign, rise_and_fall(t, 0.44) if sign > 0 else 0)
    return pose


def chop(t: float) -> Points:
    lift = rise_and_fall(t, 0.453)
    turn = -0.679 + 1.298 * lift
    across = cos(turn) * RIGHT - sin(turn) * FORWARD
    forward = sin(turn) * RIGHT + cos(turn) * FORWARD
    pose = body([0, 0.06021 + sqrt(0.43**2 - 0.058**2 - 0.047**2), 0.047], sagittal(0.086 * (1 - lift)))
    kneel(pose[3:13], np.array([-0.163, 0.06021, 0]))
    stance(pose[13:23], [0.171, 0.08, 0.457], [0.132, 1, 1])
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.31 - 0.562 * lift)
    angle = -0.991 + 2.028 * lift
    length = 0.547 - 0.20 * sin(lift * pi)**2 + 0.058 * lift
    weight = pose[CHEST] + length * (cos(angle) * forward + sin(angle) * UP)
    pose[23] = weight
    spread = 0.298 + 0.379 * (1 - lift)**4
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        pole = sin(angle) * forward - cos(angle) * UP + spread * sign * across
        grip(side, weight + 0.0513 * sign * across, pole, sign * across)
    return pose


# Hips, trunk, upper-arm elevation and plane, forearm elevation and
# splay, thumb rotation and shoulder lift, over one complete rep.
SNATCH = np.array([
    [0, 0.679, 0.45796, 0.3652, 0.32321, 0.22108, 0.12806, 1.08557, -0.00067],
    [0.059, 0.57879, 0.3345, 0.45209, 0.30461, 0.24979, 0.04785, 0.91274, 0.0032],
    [0.121, 0.36037, 0.0371, 0.97085, 0.20317, 0.5547, -0.37632, 0.49433, 0.02071],
    [0.172, 0.27456, -0.1302, 1.35863, 0.09685, 1.38504, -0.523, 0.21818, 0.02911],
    [0.232, 0.21477, -0.09496, 1.75611, 0.10792, 2.4197, -0.45127, 0.13047, 0.02371],
    [0.293, 0.17398, -0.01552, 2.41398, 0.24764, 2.9924, -0.10876, 0.0363, 0.02088],
    [0.356, 0.13359, 0.02041, 3.035, 0.27198, 3.12957, 0.016, 0.00224, 0.02495],
    [0.417, 0.12257, 0.02805, 3.035, 0.22369, 3.12502, 0.01505, 0.00764, 0.0248],
    [0.515, 0.16368, 0.03308, 2.05958, 0.25658, 3.12646, -0.09761, 0.04623, 0.01213],
    [0.608, 0.23439, 0.05152, 1.12619, 0.42867, 3.06131, -0.026, 0.19477, 0.00407],
    [0.692, 0.32054, 0.03843, 0.5918, 0.67839, 2.676, 0.11018, 0.74566, 0.0008],
    [0.778, 0.43067, -0.01337, 0.31982, 0.71104, 1.60166, 0.08655, 1.29628, 0.00007],
    [0.881, 0.52201, 0.2235, 0.34245, 0.50261, 0.44156, 0.1112, 1.26457, 0.00005],
    [1, 0.679, 0.45796, 0.3652, 0.32321, 0.22108, 0.12806, 1.08557, -0.00067],
])
# Fitted together against the support area from kneecaps to insteps.
PULL = CubicSpline(SNATCH[:, 0], SNATCH[:, 1:], bc_type="periodic")


def snatch(t: float) -> Points:
    bend, pitch, elevation, plane, swing, splay, turn, lift = PULL(t)
    pose = kneeling_base(bend, pitch, half=False)
    pose[[7, 17], 1] += lift
    arm(pose[13:23], *snatch_grip(elevation, plane, swing, splay, turn))
    mirror_grip(pose)
    return pose


def add_knee_lift(library: dict, demo: Demo, *, action: str) -> None:
    path = {"row": row, "rack": rack, "chop": chop, "snatch": snatch}[action]
    poses = sample_cycle(path, demo.seconds)
    view = (demo.yaw, 8, 0.85, 0.048, 3.43)
    if action in ("snatch", "row"):
        if action == "row":
            view = (demo.yaw, 12, 0.47, 0, 2.41)
        add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
                 prop="pair", surface="mat", pairSize="compact", alternating=action == "row", stops=demo.stops)
    elif action == "rack":
        add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
                 prop="rack", surface="mat", pairedBells=True, alternating=True, stops=demo.stops)
    else:
        add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
                 prop="shortBar", surface="mat", stops=demo.stops)
