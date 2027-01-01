"""Squat turns. Pivot on the ball of the foot or roll onto the inside edge."""

from math import cos, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from halos import orient
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HEAD, HIP, RIGHT, SHOE_AXIS, SHOULDER, UP, ClipOptions, Demo,
    Points, add_clip, arm, body, ease, reach, sagittal, sample_cycle, sides, stance, unit,
)
from lower_body import guard
from momentum import balance_lift
from squats import dumbbell_at_chest

Action = Literal["guard", "span", "punch", "swivel", "goblet", "turn"]

# Motion of the ball of the foot as pressure moves along the medial edge.
# Fit to the tread of both shoes, in mm, including the change to toe support.
SWIVEL = CubicSpline([0, 0.12, 0.25, 0.35, 0.46, 0.60, 0.80, 1], np.array([
    [0, 0, 0], [-3.85, 3.05, 11.38], [-8.62, 5.06, 23.23], [-12.17, 6.01, 31.28],
    [-11.03, 8.34, 36.79], [-9.24, 11.22, 43.54], [-7.48, 14.22, 53.41], [-4.1, 16.07, 62.44],
]) / 1000)


def swivel_foot(side: Points, sign: int, pivot: float) -> None:
    sweep = pivot * (1 - pivot)
    yaw = sign * 0.91 - 1.18 * pivot + 0.31 * sweep
    bank = 0.545 * pivot + 0.55 * sweep
    front = cos(yaw) * FORWARD + sin(yaw) * RIGHT
    right = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    side[SHOE_AXIS] = cos(bank) * right + sin(bank) * UP
    sole = cos(bank) * UP - sin(bank) * right
    _, drop, forward = forefoot(0.4 * pivot - 0.17 * sweep)
    foot = drop * sole + forward * front
    toe = SWIVEL(pivot) + [sign * (0.353 + 0.16 * sin(0.91)), 0.036, 0.16 * cos(0.91)]
    guide = yaw + 0.22 * pivot + 0.132 * sweep
    stance(side, toe - foot, [sin(guide), -0.215, cos(guide)], foot)


def planted_turn(side: Points, sign: int, width: float, turnout: float, pivot: float) -> None:
    angle = sign * turnout - 0.97 * pivot
    _, drop, forward = forefoot(0.61 * pivot)
    direction = sin(angle) * RIGHT + cos(angle) * FORWARD
    foot = forward * direction + drop * UP
    toe = np.array([sign * (width + 0.16 * sin(turnout)), 0.036, 0.16 * cos(turnout)])
    # The contact patch rolls forward of the toe joint as the heel comes up.
    toe += [0.0124 * pivot, 0, 0.004 * pivot**2]
    side[SHOE_AXIS] = cos(angle) * RIGHT - sin(angle) * FORWARD
    stance(side, toe - foot, direction, foot)


def upper(pose: Points, action: Action, t: float, yaw: float, pitch: float) -> None:
    if action == "goblet":
        dumbbell_at_chest(pose, 0)
        pitch = 0
    elif action == "turn":
        guard(pose)
    else:
        for sign, side in sides(pose):
            if action == "swivel":
                arm(side, unit([sign * 0.20, -1, 0.72]), unit([-sign * 0.10, 1, 0.096]), sign * RIGHT)
            elif action == "span":
                arm(side, unit([sign, -0.055, 0.028]), unit([sign, 0.014, 0.119]), UP)
            elif action == "guard":
                arm(side, unit([sign, -0.20, 0.23]), unit([-sign, 0.31, 0.44]))
            else:
                extend = ease(t, 0.13, 0.5) - ease(t, 0.507, 0.876) if sign > 0 else 0
                start = pose[CHEST] + [sign * 0.148, -0.066, 0.259]
                end = side[SHOULDER] + 0.574 * unit([-0.27, 0.092, 1])
                reach(side, start + extend * (end - start), [sign * 0.5, -1, 0.19])
                side[GRIP_AXIS] = sign * RIGHT
    orient(pose, Rotation.from_euler("xy", [pitch, -yaw]).as_matrix())
    if action != "goblet":
        pose[23] = 0


def frame(t: float, action: Action, *, height: float, back: float, shift: float,
          tilt: float, hip: float, yaw: float) -> Points:
    up = sagittal(tilt)
    hips = cos(hip) * RIGHT + sin(hip) * FORWARD
    pose = body([-shift, height, -back], up)
    pose[HEAD] = pose[CHEST] + 0.05 * up + 0.168 * sagittal(0.54 * tilt)
    upper(pose, action, t, yaw, tilt)
    for sign, side in sides(pose):
        side[HIP] = pose[0] + 0.105 * sign * hips
    return pose


def twist(t: float, action: Action) -> Points:
    if action in ("punch", "swivel"):
        turn = ease(t, 0.025, 0.463) - ease(t, 0.50, 0.964)
        if action == "swivel":
            pose = frame(t, action, height=0.598, back=0.063, shift=0.020 * turn,
                         tilt=0.292, hip=0.48 * turn, yaw=0.118 * turn)
            for sign, side in sides(pose):
                swivel_foot(side, sign, turn if sign > 0 else 0)
            return pose
        pose = frame(t, action, height=0.58, back=0.116, shift=0,
                     tilt=0.224, hip=0.156 * turn, yaw=0.754 * turn)
        pivot, width, turnout = 0.0, 0.334, 0.534
    else:
        width = {"guard": 0.216, "span": 0.241, "turn": 0.198, "goblet": 0.218}[action]
        turnout = 0.24
        depth = ease(t, 0, 0.317) - ease(t, 0.324, 0.653)
        turn = ease(t, 0.493, 0.738) - ease(t, 0.754, 1)
        pivot = 0.0 if action == "turn" else ease(t, 0.465, 0.71) - ease(t, 0.764, 0.986)
        pose = frame(t, action, height=0.918 - 0.368 * depth + 0.008 * pivot,
                     back=0.026 + 0.162 * depth, shift=0.056 * pivot, tilt=0.04 + 0.545 * depth,
                     hip=0.17 * turn + 0.324 * pivot, yaw=0.74 * turn + 0.33 * pivot)
    for sign, side in sides(pose):
        planted_turn(side, sign, width, turnout, pivot if sign > 0 else 0)
    return pose


def add_twisting_squat(library: dict, demo: Demo, *, action: Action) -> None:
    options: ClipOptions
    if action == "goblet":
        options = {"prop": "shared"}
    elif action == "swivel":
        options = {"prop": "pair", "pairSize": "compact"}
    else:
        options = {"relaxedHands": action in ("span", "turn")}
    poses = sample_cycle(lambda t: twist(t, action), demo.seconds)
    if action not in ("swivel", "punch"):
        poses = balance_lift(poses, demo.seconds, None, grips=(23,), load=0.09 if action == "goblet" else 0,
                             support_z=0.084)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 9, 0.84, 0, 3.83),
             demo.cues, stops=demo.stops, surface="floor", alternating=True, **options)
