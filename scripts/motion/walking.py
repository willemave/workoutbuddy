"""A forward walking cycle, in the frame of a tracking camera."""
from math import cos, pi, sin

import numpy as np
from scipy.interpolate import CubicSpline

from dynamics import ankle_offset, forefoot
from kinematics import (
    ANKLE, CHEST, SHOE_AXIS, SHOULDER, TOE,
    Points, add_clip, arm, body, ease, sagittal, sides, unit,
)
from momentum import balance_stride

STEP = 0.69
TURN = 0.07
LATERAL = 0.061
START = 0.322
OFF = 0.61
KNEE_BIAS = np.array([-0.16, 0.16])

# Timing and relative joint excursions fitted to the median of 30 walkers
# in doi:10.6084/m9.figshare.25592865.v1. Positive pitch raises the heel.
PITCH = CubicSpline(
    [0.325, 0.405, 0.45, 0.50, 0.55, 0.61, 0.652, 0.7, 0.755, 0.81, 0.855, 0.905, 0.95, 1, 1.085],
    [0, 0.028, 0.090, 0.231, 0.502, 1.103, 1.32, 1.048, 0.656, 0.232, -0.003, -0.291, -0.442, -0.346, 0],
    bc_type="clamped",
)


def pitch(t: float) -> float:
    if t < 0.085:
        return float(PITCH(t + 1))
    return 0 if t < 0.325 else float(PITCH(t))


def planted(t: float) -> Points:
    height, roll = ankle_offset(pitch(t))
    return np.array([LATERAL + roll * sin(TURN), height, START + roll * cos(TURN) - 2 * STEP * t])


def swing_path(*, loaded: bool) -> CubicSpline:
    # Match velocity at toe-off and heel strike, including camera travel.
    def velocity(t: float) -> Points:
        return (planted(t + 1e-5) - planted(t - 1e-5)) / 2e-5

    # At the slower loaded cadence let the heel clear the lane until the shoe
    # is moving backwards at ground speed.
    approach, landing = (0.105, 0.109) if loaded else (0.100, 0.102)
    return CubicSpline(
        [OFF, 0.657, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1],
        [planted(OFF), [0.061, 0.248, -0.348], [0.069, 0.231, -0.252], [0.089, 0.197, -0.133],
         [0.090, 0.143, 0.002], [0.085, 0.1045, 0.154], [0.077, approach, 0.271],
         [0.066, landing, 0.316], planted(0)],
        bc_type=((1, velocity(OFF)), (1, velocity(0))),
    )


def step(t: float, swing: CubicSpline) -> tuple[Points, Points]:
    angle = 2 * pi * t
    c, s = cos(angle), sin(angle)
    hip_turn = 0.071 * c + 0.032 * s - 0.010 * sin(3 * angle)
    hip_roll = 0.034 * c + 0.043 * s - 0.023 * cos(3 * angle) + 0.015 * sin(3 * angle)
    shoulders = unit([1, 0, -0.054 * c + 0.023 * s])
    pose = body([0, 0, 0], sagittal(0.018 - 0.013 * sin(2 * angle)), unit([1, hip_roll, hip_turn]))
    for sign, side in sides(pose):
        u = t if sign > 0 else t + 0.5
        turn = TURN
        if u > OFF:
            turn += 0.101 * sin(pi * (u - OFF) / (1 - OFF))**2
        side[ANKLE] = (swing(u) if u > OFF else planted(u)) * [sign, 1, 1]
        side[SHOE_AXIS] = [cos(turn), 0, -sign * sin(turn)]
        _, y, z = forefoot(pitch(u))
        side[TOE] = side[ANKLE] + [sign * z * sin(turn), y, z * cos(turn)]
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * shoulders
        upper = -0.171 + sign * (-0.246 * c + 0.020 * s)
        lower = upper + 0.627 - sign * 0.224 * c + 0.049 * cos(2 * angle)
        out = sign * (0.234 - 0.04 * sign * c - 0.022 * sin(2 * angle))
        arm(side, unit([out, -cos(upper), sin(upper)]), unit([-sign * 0.026, -cos(lower), sin(lower)]))

    # Double support, then transfer the pressure from heel to forefoot.
    front = -0.027 + 0.064 * ease(t, 0.032, 0.187) + 0.142 * ease(t, 0.143, 0.35)
    back = 0.179 + 0.010 * ease(t, 0, 0.11)
    load = ease(t, 0, 0.101)
    x = (LATERAL + front * sin(TURN)) * load - (LATERAL + back * sin(TURN)) * (1 - load)
    z = START - 2 * STEP * t + front * cos(TURN) * load + (back * cos(TURN) - STEP) * (1 - load)
    height = 1.0147 - 0.01388 * cos(2 * angle) - 0.00385 * sin(2 * angle)
    height += 0.00088 * cos(4 * angle) + 0.00134 * sin(4 * angle)
    return pose, np.array([x, height, z])


def walking_step(seconds: float, *, loaded: bool = False) -> tuple[Points, Points]:
    swing = swing_path(loaded=loaded)
    poses, path = map(np.stack, zip(*(step(t, swing) for t in np.arange(100) / 200)))
    return balance_stride(poses, path, KNEE_BIAS, seconds), path


def add_walk(library: dict) -> None:
    track, _ = walking_step(0.525)
    add_clip(library, "walking", 0.525, track, (63, 6, 0.88, 0.04, 3.8),
             ["Touch the heel down", "Roll through the foot", "Swing the opposite arm", "Push off with the toes"],
             surface="floor", alternating=True, relaxedHands=True, stepLength=STEP)
