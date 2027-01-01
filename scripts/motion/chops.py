"""One or two dumbbells sweeping across the body, with pressure shifting before the heel rises."""

from math import cos, pi, sin
from typing import Literal, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from arm_lifts import hold_short_bar
from dynamics import forefoot
from halos import orient
from kinematics import (
    CHEST, FORWARD, HEAD, RIGHT, SHOE_AXIS, SHOULDER, UP, ClipOptions, Demo, Points, add_clip,
    arm, body, ease, sagittal, sides, stance, unit,
)
from momentum import balance_carry
from slams import joined
from upper_body import rise_and_fall

Chop = Literal["diagonal", "narrow", "rainbow", "squat", "pair"]


class Setup(NamedTuple):
    prop: Literal["shortBar", "none", "pair"]
    alternating: bool
    load: float


SWEEPS: dict[Chop | Literal["ski"], Setup] = {
    "diagonal": Setup("shortBar", False, 0.075),
    "narrow": Setup("shortBar", False, 0.075),
    "rainbow": Setup("shortBar", True, 0.075),
    "squat": Setup("none", True, 0),
    "pair": Setup("pair", True, 0.075),
    "ski": Setup("pair", False, 0.086),
}


class Frame(NamedTuple):
    pose: Points
    pressure: tuple[float, float, float]
    poles: Points


# Motion in mm of the toe landmark as the shoe rolls onto its inner edge.
# Fitted at equal intervals to the contact patches of both deformed treads.
PIVOT = CubicSpline(np.linspace(0, 1, 17), np.array([
    [0, 0, 0], [-0.083, 0.24, 0.175], [-0.214, 0.615, 0.424],
    [-0.428, 1.185, 0.785], [-0.579, 1.909, 1.318], [-0.331, 2.751, 2.134],
    [0.479, 3.673, 3.305], [1.834, 4.639, 4.868], [3.585, 5.613, 6.817],
    [5.515, 6.561, 9.087], [7.394, 7.454, 11.554], [9.033, 8.265, 14.037],
    [10.315, 8.973, 16.328], [11.2, 9.56, 18.236], [11.715, 10.009, 19.622],
    [11.94, 10.304, 20.44], [12.007, 10.421, 20.745],
]) / 1000)


def pivot(side: Points, sign: int, width: float, turnout: float, roll: float) -> None:
    angle = sign * (turnout - 0.562 * ease(roll, 0.17, 1.043))
    bank = sign * 0.302 * roll * (2 - roll)
    front = sin(angle) * RIGHT + cos(angle) * FORWARD
    right = cos(angle) * RIGHT - sin(angle) * FORWARD
    side[SHOE_AXIS] = cos(bank) * right + sin(bank) * UP
    sole = cos(bank) * UP - sin(bank) * right
    _, drop, forward = forefoot(0.59 * (1 - (1 - roll)**1.7))
    foot = drop * sole + forward * front
    toe = np.array([sign * (width + 0.16 * sin(turnout)), 0.036, 0.16 * cos(turnout)])
    toe += PIVOT(roll) * [sign, 1, 1]
    stance(side, toe - foot, front, foot)


def sweep(pose: Points, action: Chop, lift: float, twist: float) -> None:
    depth = 1 - lift
    if action == "squat":
        joined(pose, 0.539 * sagittal(2.291 * depth + 0.221), twist, 0.694, 0.023 * lift)
        return
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * RIGHT + 0.027 * lift * UP
    upper = 0.279 + 2.278 * depth + 0.197 * sin(pi * lift)
    lower = 0.169 + 1.823 * depth - 0.16 * sin(pi * lift)
    if action == "pair":
        for sign, side in sides(pose):
            arm(side, unit(sagittal(upper) - 0.198 * sign * RIGHT), unit(sagittal(lower) - 0.081 * sign * RIGHT))
    else:
        hold_short_bar(pose, upper, lower)
    orient(pose, Rotation.from_euler("y", twist).as_matrix())


def chop(t: float, action: Chop) -> Frame:
    if action in ("squat", "pair"):
        depth = rise_and_fall(t, 0.512)
        lift = 1 - depth
        turn = -depth
        twist = -0.723 * depth
        pelvis = -0.137 * depth
        width, turnout = 0.291, 0.273
        height = 0.899 - 0.278 * depth
        pitch = 0.054 + 0.372 * depth
        swivel = 0.0
    elif action == "rainbow":
        turn = -cos(pi * t)
        lift = sin(pi * t)**2
        depth = 1 - lift
        swivel = ease(abs(turn), 0.18, 0.929)
        height = 0.858 + 0.036 * lift
        width, turnout = 0.252, 0.101
        pitch = 0.086 + 0.224 * depth
        twist = 0.921 * turn
        pelvis = 0.421 * turn
    else:
        lift = rise_and_fall(t, 0.482)
        depth = 1 - lift
        turn = lift
        narrow = action == "narrow"
        swivel = 0.0 if narrow else ease(lift, 0.592, 0.899)
        height = 0.871 - 0.132 * depth
        width = 0.184 if narrow else 0.271
        turnout = 0.101
        pitch = 0.061 + 0.384 * depth
        twist = (-0.524 if narrow else -0.566) * depth + (0.537 if narrow else 0.934) * lift
        pelvis = -0.156 * depth + (0.156 if narrow else 0.469) * lift

    pose = body([0, height, -0.026 - 0.123 * depth], sagittal(pitch), cos(pelvis) * RIGHT - sin(pelvis) * FORWARD)
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.78 * pitch - 0.063 * lift)
    poles = []
    for sign, side in sides(pose):
        roll = swivel if sign * turn < 0 else 0.0
        pivot(side, sign, width, turnout, roll)
        poles.append([sign * (turnout + 0.069 - 0.747 * roll) + 0.392 * pelvis, 0, 1])
    sweep(pose, action, lift, twist)
    pressure = (0.192 * swivel * turn, 0, 0.074 + 0.028 * swivel + 0.021 * sin(pi * lift))
    return Frame(pose, pressure, np.array(poles))


def skier(t: float) -> Frame:
    rise = rise_and_fall(t, 0.498)
    transfer = ease(rise, 0.725, 0.927)
    lift = ease(rise, 0.921, 0.999)
    depth = 1 - rise
    foot = forefoot(0.425 * lift)
    pitch = 0.047 + 0.899 * depth
    pose = body([0, 0.913 - 0.181 * depth - 0.044 - foot[1], -0.047 - 0.153 * depth], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.661 * pitch)
    upper = -0.82 + 3.78 * (rise + 0.422 * depth * rise)
    lower = upper + 0.139
    poles = np.array([[-0.09, 0, 1], [0.09, 0, 1]])
    for (sign, side), pole in zip(sides(pose), poles, strict=True):
        toe = np.array([sign * 0.143, 0.036, 0.16])
        stance(side, toe - foot, pole, foot)
        side[SHOULDER, 1] += 0.025 * rise
        arm(side, unit([sign * (0.067 + 0.299 * depth), -cos(upper), sin(upper)]),
            unit([sign * 0.091, -cos(lower), sin(lower)]))
    return Frame(pose, (0, 0, 0.055 + 0.118 * transfer), poles)


def add_chop(library: dict, demo: Demo, *, action: Chop | Literal["ski"]) -> None:
    prop, alternating, load = SWEEPS[action]
    count = round(144 * demo.seconds)
    frames = [skier(t) if action == "ski" else chop(t, action) for t in np.arange(count) / count]
    poses, pressure, poles = map(np.stack, zip(*frames, strict=True))
    options: ClipOptions = {"prop": prop, "alternating": alternating, "surface": "floor"}
    if prop == "pair":
        options["pairSize"] = "compact"
    grips = (10, 20) if prop == "pair" else (23,)
    track = balance_carry(poses, demo.seconds, pressure, grips, poles, load=load, alternating=alternating)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 9, 1.01, 0.063, 4.19), demo.cues,
             stops=demo.stops, **options)
