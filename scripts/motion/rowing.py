"""Rowing on a sliding seat with a fixed stretcher and one shared handle."""

from math import cos, radians, sqrt

import numpy as np
from scipy.interpolate import CubicSpline

from dynamics import forefoot
from kinematics import CHEST, HEAD, RIGHT, SHOULDER, Points, add_clip, body, ease, grip, sagittal, sides, stance

ANGLE = radians(42)
TOE = [0, 0.214, 0] + 0.0363 * sagittal(-ANGLE)

# Drive/recovery timing from 100 complete strokes in doi:10.6084/m9.figshare.8228756.v1.
# Use Concept2's teaching range here. Stop at upright shins and a small layback.
STROKE = CubicSpline(
    [0, 0.09, 0.18, 0.27, 0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 0.84, 0.92, 1],
    [
        # seat travel, heel lift, trunk and elbow degrees, grip height (m)
        [0,     0.765,  15,   6, 0.696],
        [0.230, 0.480,  15,   7, 0.739],
        [0.710, 0.125,  10,  14, 0.753],
        [0.968, 0.014,  -4,  75, 0.755],
        [0.999, 0.001, -14, 116, 0.753],
        [1,     0,     -11,  80, 0.726],
        [0.999, 0,       2,  31, 0.691],
        [0.980, 0.012,  14,  10, 0.682],
        [0.872, 0.050,  16,   6, 0.678],
        [0.650, 0.120,  16,   6, 0.671],
        [0.386, 0.265,  16,   6, 0.679],
        [0.126, 0.566,  15,   6, 0.689],
        [0,     0.765,  15,   6, 0.696],
    ],
    bc_type="periodic",
)

# As the pelvis rolls, the lowest point of the shorts must stay on the 36 cm seat.
PELVIS_HEIGHT = CubicSpline(
    np.linspace(0, 1, 13),
    [0.46901, 0.47232, 0.48404, 0.49720, 0.50099, 0.50096, 0.49972,
     0.49347, 0.48754, 0.48149, 0.47577, 0.47162, 0.46901],
    bc_type="periodic",
)


def stroke(t: float) -> Points:
    slide, lift, lean, curl, height = STROKE(t)
    foot = forefoot(ANGLE * (lift - 1))
    start = TOE - forefoot(ANGLE * (STROKE(0)[1] - 1))
    end = TOE - forefoot(-ANGLE)
    catch = start[2] - sqrt(0.43**2 - (start[1] + 0.43 - PELVIS_HEIGHT(0))**2)
    finish = end[2] - sqrt(0.85**2 - (end[1] - PELVIS_HEIGHT(0.42))**2)
    pose = body([0, PELVIS_HEIGHT(t), catch + (finish - catch) * slide], sagittal(radians(lean)))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(radians(lean * 0.39))

    # Retract the shoulders late in the drive. Solve to the handle with
    # straight wrists, keeping it level when the elbows travel behind the ribs.
    pull = ease(t, 0.15, 0.348) - ease(t, 0.374, 0.592)
    span_squared = 0.30**2 + 0.35**2 + 2 * 0.30 * 0.35 * cos(radians(curl))
    for sign, side in sides(pose):
        stance(side, TOE - foot + [sign * 0.112, 0, 0], [sign * 0.093, 1, 1], foot)
        side[SHOULDER, 2] += 0.022 * (1 - 2 * pull)
        shoulder = side[SHOULDER]
        reach = sqrt(span_squared - (0.212 - 0.185)**2 - (height - shoulder[1])**2)
        grip(side, [sign * 0.212, height, shoulder[2] + reach], [sign * (0.65 - 0.515 * pull), -1, -0.56], -sign * RIGHT)
    return pose


def add_rower(library: dict) -> None:
    track = [stroke(t) for t in np.linspace(0, 1, 361)]
    add_clip(library, "rowing", 3, track, (68, 9, 0.7, -0.11, 3.95),
             ["Press with your legs", "Open the hips", "Finish at the lower ribs", "Hands away, then bend the knees"],
             stops=[0, 0.19, 0.36, 0.59], surface="rower")
