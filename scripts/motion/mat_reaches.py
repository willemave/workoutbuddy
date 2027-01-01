"""Hollow holds, tucks and reaches from the mat."""

from math import atan2, pi
from typing import Literal

import numpy as np

from arm_lifts import hold_short_bar
from core_floor import curl, head_pitch, raised_leg, rolled_back, sweep_leg
from cross_curls import planted_heel
from hollow import from_rest
from kinematics import (
    ANKLE, FORWARD, HIP, KNEE, RIGHT, SHOE_AXIS, SOLE, TOE, UP, ClipOptions, Demo, Points,
    add_clip, arm, sagittal, sides, unit,
)
from medicine_ball import hold
from mobility import hands_at_ears
from pelvic_curls import fit_leg

Action = Literal["heels", "single_leg", "hold", "star", "knee", "extend", "scissors"]


def one_leg(pose: Points, lift: float, distance: float, hip: float, knee: float) -> None:
    # Use the planted heel solution at each trunk angle, so the returning
    # foot meets the mat in exactly the same place before the side change.
    for sign, side in sides(pose):
        planted_heel(side, sign, distance)
        side[SHOE_AXIS] = RIGHT
        if sign < 0:
            continue
        thigh, shin, foot = np.diff(side[HIP:TOE + 1], axis=0)
        start = atan2(thigh[2], thigh[1])
        flexion = atan2(shin[2], shin[1]) - start
        pitch = atan2(foot[2], foot[1])
        raised_leg(side, start + lift * (hip - start), flexion + lift * (knee - flexion))
        pitch += lift * (hip + knee - pi / 2 + 0.56 - pitch)
        side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * sagittal(pitch)


def star(lift: float) -> tuple[Points, float]:
    pose, bend = from_rest(lift, settle=0.00099)
    hip = 1.315 - 1.843 * lift
    knee = 0.134 + 1.854 * lift
    for sign, side in sides(pose):
        raised_leg(side, hip, knee, 0.36)
        spread = sign * (1 - lift)
        sweep_leg(side, hip + knee / 2, -0.323 * spread)
        upper = unit(0.78 * spread * RIGHT + sagittal(-1.239 + 2.405 * lift))
        lower = unit(0.64 * spread * RIGHT + sagittal(-1.375 + 0.57 * lift))
        arm(side, upper, lower, sign * RIGHT)
    return pose, bend


def hollow(lift: float, action: Literal["hold", "extend", "scissors"]) -> tuple[Points, float]:
    if action == "hold":
        pose, bend = curl(0.66 + 0.02 * lift)
        hold_short_bar(pose, -0.787 - 0.014 * lift, -0.989 - 0.01 * lift)
        for _, side in sides(pose):
            raised_leg(side, 1.29, 0.1, 0.31)
    elif action == "extend":
        pose, bend = curl(0.55 + 0.34 * lift)
        for sign, side in sides(pose):
            raised_leg(side, 1.29 - 1.83 * lift, 0.118 + 1.83 * lift, 0.36)
            upper = unit(sign * (0.028 + 0.282 * lift) * RIGHT + sagittal(-1.11 + 2.68 * lift))
            lower = unit(sign * (0.036 + 0.061 * lift) * RIGHT + sagittal(-1.25 + 2.57 * lift))
            arm(side, upper, lower)
    else:
        pose, bend = curl(0.56 + 0.13 * lift)
        for sign, side in sides(pose):
            tuck = lift if sign > 0 else 0
            raised_leg(side, 1.32 - 1.32 * tuck, 0.127 + 1.39 * tuck, 0.36)
            angle = 0.212 + sign * 1.19 * lift
            upper = unit(0.27 * sign * RIGHT + sagittal(angle + 0.11))
            lower = unit(0.2 * sign * RIGHT + sagittal(angle))
            arm(side, upper, lower, sign * RIGHT)
    return pose, bend


def reach(lift: float, action: Action) -> tuple[Points, float]:
    if action == "heels":
        height = 0.12574 + 0.00072 * lift - 0.00086 * lift * (1 - lift)
        pose, bend = rolled_back(0.246 * lift, -pi / 2 + 0.0491 - 0.04 * lift, height, -0.004 * lift)
        for sign, side in sides(pose):
            fit_leg(side, sign, -0.566 + 0.163 * lift, 0.534 - 0.443 * lift)
        hold(pose, UP, 0, 0.157, -0.047, 0.12)
    elif action == "single_leg":
        pose, bend = from_rest(lift, settle=0.00097)
        one_leg(pose, lift, 0.855, -0.106, 0.134)
        sweep_leg(pose[13:23], 0.02, 0.082 * lift)
        hold(pose, UP, 0, -1.144 + 1.719 * lift, -1.327 + 1.804 * lift, 0.151)
    elif action == "knee":
        pose, bend = from_rest(lift, settle=0.00076)
        one_leg(pose, lift, 0.846, -0.546, 2.018)
        hands_at_ears(pose, RIGHT, sagittal(head_pitch(0.65 * lift)), 0, FORWARD + 0.84 * UP, UP)
    elif action == "star":
        return star(lift)
    elif action in ("hold", "extend", "scissors"):
        return hollow(lift, action)
    else:
        raise ValueError(f"Unknown mat reach: {action}")
    return pose, bend


def add_mat_reaches(library: dict, demo: Demo, *, action: Action) -> None:
    lifts = np.sin(np.linspace(0, pi, round(144 * demo.seconds) + 1))**2
    poses, bends = zip(*(reach(lift, action) for lift in lifts))
    options: ClipOptions = {}
    if action in ("single_leg", "heels"):
        options.update(prop="medicineBall", headOnMat=action == "heels")
    elif action == "hold":
        options.update(prop="shortBar")
    elif action == "extend":
        options.update(prop="pair", pairSize="compact")
    view = (demo.yaw, 31 if action == "star" else 18, 0.4, -0.08, 4)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops,
             alternating=action in ("single_leg", "knee", "scissors"), spineBend=bends,
             matOffset=-0.14 if action in ("hold", "extend", "scissors") else 0, **options)
