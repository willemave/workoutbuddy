"""Face-up leg paths with the pelvis supported, including changes of plane."""

from math import cos, pi, sin
from typing import Literal

import numpy as np

from core_floor import raised_leg, supported_legs, sweep_leg
from core_floor import scissors as kicks
from kinematics import PELVIS, RIGHT, SHOE_AXIS, Demo, Points, add_clip, arm, ease, sagittal, sides, stance

Circle = Literal["orbit", "open", "short"]
Action = Circle | Literal["frog", "raise", "double", "partial", "lower", "single", "exchange", "cross", "both",
                          "toe_taps", "tabletop", "straight", "cross_raise", "weighted_flutter"]
HEAD_DOWN = ("double", "orbit", "raise", "frog", "toe_taps", "tabletop", "straight", "cross_raise")


def circle(side: Points, sign: int, t: float, action: Circle) -> None:
    phase = 2 * pi * t
    if action == "open":
        # Opposed circles open the legs on the way up and close them on the way down.
        tilt = 1.11 + 0.19 * cos(phase)
        sweep = sign * (-0.169 - 0.207 * sin(phase))
    else:
        # Both feet trace one circle and reverse direction on the mirrored rep.
        turn = sin(phase) * sin(pi * t)
        if action == "orbit":
            tilt = 0.08 + 1.209 * sin(pi * t)**2
            sweep = sign * 0.048 + 0.258 * turn
        else:
            tilt = 1.206 + 0.137 * cos(phase)
            sweep = sign * 0.015 + 0.152 * turn
    raised_leg(side, tilt, 0.09, 0.35)
    sweep_leg(side, tilt + 0.045, sweep)


def scissors(side: Points, sign: int, t: float, action: Literal["cross", "both", "cross_raise"]) -> None:
    # Keep the vertical kicks separate from the cross to clear the opposite shin.
    if action == "both" and t < 0.5:
        tilt = 1.222 + sign * 0.139 * sin(4 * pi * t)**3
        cross = 0.025
    elif action == "cross_raise" and min(t, 1 - t) < 0.286:
        tilt = 0.024 + 1.198 * ease(min(t, 1 - t), 0, 0.286)
        cross = 0.025
    else:
        if action == "cross_raise":
            # Two low crosses with opposite ankles on top.
            phase = (min(t, 1 - t) - 0.286) / 0.214
            top = sign if t <= 0.5 else -sign
        else:
            phase = 2 * t - 1 if action == "both" else t
            top = sign
        over = sin(pi * phase)**3
        tilt = 1.222 + top * 0.205 * over
        cross = 0.025 + 0.147 * over - 0.112 * sin(2 * pi * phase)**2
    raised_leg(side, tilt, 0.09, 0.35)
    sweep_leg(side, tilt + 0.045, sign * cross)


def leg_range(action: Literal["double", "partial", "lower"], sweep: float) -> tuple[float, float]:
    if action == "double":
        return 0.01 + 1.214 * sweep, 0.051 + 0.164 * sweep
    if action == "partial":
        return 1.363 - 0.339 * sweep, 0.09
    return 1.354 - 0.586 * sweep, 0.099 + 0.044 * sweep


def frog_tuck(pose: Points, t: float) -> None:
    # The long-leg drop precedes the frog. Keep the inside edges touching
    # as the point of contact moves from the toe box to the heel.
    sweep = sin(2 * pi * t)**2
    drop = sweep if t < 0.5 else 0
    tuck = sweep if t >= 0.5 else 0
    tilt = 0.065 + 1.241 * drop + 0.41 * tuck
    roll = 1.507 * tuck * (1.86 - 0.86 * tuck)
    ankle_angle = tilt - 0.827 + 0.75 * tuck + 0.157 * sin(pi * tuck)
    shoe = ((52.7, 20), (47.8, 71), (44.95, 78.2), (38.05, 85.5), (27.3, 89.08), (0, 91.5))
    width = max(cos(roll) * x + sin(roll) * y for x, y in shoe) / 1000
    center = pose[PELVIS] + (0.854 - 0.488 * tuck) * sagittal(tilt)
    for sign, side in sides(pose):
        pole = sign * sin(roll) * RIGHT + cos(roll) * sagittal(tilt - pi / 2)
        stance(side, center + sign * width * RIGHT, pole, 0.166 * sagittal(ankle_angle))
        side[SHOE_AXIS] = cos(roll) * RIGHT + sign * sin(roll) * sagittal(ankle_angle + pi / 2)


def leg_path(t: float, action: Action) -> tuple[Points, float]:
    if action == "weighted_flutter":
        pose, bend = kicks(t, 0.865, 0.152, 0.081)
        for _, side in sides(pose):
            arm(side, sagittal(0.141), sagittal(-0.041))
        return pose, bend
    pose, bend = supported_legs(0 if action in HEAD_DOWN else 0.61)
    if action == "straight":
        raised_leg(pose[3:13], 1.5773 - 0.565 * sin(pi * t)**2, 0.062, 0.035)
        stance(pose[13:23], [0.137, 0.08, 0.463], [0.08, 1, 0.3])
        return pose, bend
    if action == "frog":
        frog_tuck(pose, t)
        return pose, bend
    beats = 2 if action in ("toe_taps", "tabletop") else 1
    sweep = sin(beats * pi * t)**2
    for sign, side in sides(pose):
        if action in ("open", "short", "orbit"):
            circle(side, sign, t, action)
        elif action in ("cross", "both", "cross_raise"):
            scissors(side, sign, t, action)
        elif action == "raise":
            raised_leg(side, 1.245 - 1.263 * sweep, 0.145 - 0.04 * sweep, 0.25)
            sweep_leg(side, 1.318 - 1.283 * sweep, sign * 0.043)
        elif action == "exchange":
            change = sign * cos(pi * t)
            raised_leg(side, 0.393 + 0.886 * change, 0.952 - 0.846 * change, 0.35)
        elif action == "single":
            drop = sweep if sign < 0 else 0
            raised_leg(side, 0.02 + 1.33 * drop, 0.09 + 0.036 * drop, 0.35)
        elif action == "tabletop":
            extend = sweep if sign < 0 else 0
            raised_leg(side, 0.07 + 1.269 * extend, pi / 2 - 1.468 * extend, 0.58)
        elif action == "toe_taps":
            # Both toes touch together. The second beat is a long reach off the mat.
            if t < 0.5:
                raised_leg(side, 0.09 + 0.512 * sweep, pi / 2 + (1.92 - pi / 2) * sweep, 0.71 + 0.08 * sweep)
            else:
                raised_leg(side, 0.09 + 0.938 * sweep, pi / 2 - 1.456 * sweep, 0.71 - 0.094 * sweep)
        elif action in ("double", "partial", "lower"):
            tilt, knee = leg_range(action, sweep)
            raised_leg(side, tilt, knee, 0.35)
            sweep_leg(side, tilt + knee / 2, sign * 0.03)
        else:
            raise ValueError(f"Unknown leg path: {action}")
    return pose, bend


def add_legs(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses, bends = zip(*(leg_path(t, action) for t in times))
    overhead = action in ("cross", "both", "orbit", "short", "open", "cross_raise")
    alternating = action in ("single", "exchange", "cross", "both", "orbit", "short", "tabletop", "weighted_flutter")
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 39 if overhead else 18, 0.46, -0.02, 3.5),
             demo.cues, stops=demo.stops, spineBend=bends, headOnMat=action in HEAD_DOWN,
             alternating=alternating, prop="pair" if action == "weighted_flutter" else "none")
