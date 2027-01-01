"""Supine reach targets with one or both legs moving."""

from math import pi, sin
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from core_floor import curl_shape, head_pitch, heel_touch, raised_leg, sweep_leg
from cross_curls import planted_heel, shoulder_line
from dynamics import forefoot
from hollow import from_rest, roll_contact
from kinematics import (
    CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HIP, KNEE, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP, WRIST,
    Demo, Points, add_clip, ease, reach, sagittal, sides, stance, unit,
)
from mobility import hands_at_ears, spine
from reverse_table import rolling_heel
from situps import reach_up
from strikes import fist

Drive = Literal["through", "punch", "twist"]
Action = Drive | Literal["heels", "gather", "sprint", "tap", "tabletop", "brush", "bridge"]


def elevated(lift: float) -> tuple[Points, float]:
    flexion = 0.65 * lift + 0.344 * lift**3
    height, pitch, bend = roll_contact(lift, flexion)
    height -= 0.0006 * (1 - lift)**4
    pose = spine(np.array([0, height, -0.001 * lift]), pitch, bend, head_pitch(flexion))
    for sign, side in sides(pose):
        raised_leg(side, -0.142, 2.403, 0.084)
        turn = Rotation.from_rotvec(sign * 0.202 * UP)
        side[KNEE:TOE + 1] = side[HIP] + turn.apply(side[KNEE:TOE + 1] - side[HIP])
        side[SHOE_AXIS] = turn.apply(RIGHT)
    # Follow the outside of the calf before bringing both fingertips to the heels.
    span = 0.161 + 0.0574 * lift + 0.129 * sin(pi * lift)
    reach_up(pose, 1.63 * lift, span)
    for sign, side in sides(pose):
        fingers = unit(side[HAND] - side[WRIST]) - 0.267 * sign * lift**3 * RIGHT
        side[HAND] = side[WRIST] + 0.07 * unit(fingers)
    return pose, bend


def gather(lift: float) -> tuple[Points, float]:
    pose, bend = from_rest(lift, settle=0.00064)
    for _, side in sides(pose):
        raised_leg(side, -0.36 * lift, pi / 2 + 0.53 * lift, 0.362)
    reach_up(pose, -0.87 + 1.94 * lift, 0.132 + 0.136 * lift)
    return pose, bend


def sprint(lift: float) -> tuple[Points, float]:
    flexion = 0.65 * lift + 0.212 * lift**2
    height, pitch, bend = roll_contact(lift, flexion)
    pose = spine(np.array([0, height, -0.001 * lift]), pitch, bend, head_pitch(flexion))
    across = shoulder_line(pose, 0.275 * lift)
    planted_heel(pose[3:13], -1, 0.8556)
    raised_leg(pose[13:23], 1.5518 - 2.158 * lift, 0.077 + 2.07 * lift, 0.372)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        guard = pose[CHEST] + sign * 0.157 * RIGHT + 0.346 * UP + 0.055 * FORWARD
        direction = unit([0.279, 0.47, 0.94])
        wrist = side[SHOULDER] + 0.572 * direction if sign < 0 else np.array([0.356, 0.356, -0.228])
        reach(side, (1 - lift) * guard + lift * wrist, [sign, -0.74, 0.63])
        side[GRIP_AXIS] = unit(np.cross(side[HAND] - side[WRIST], RIGHT))
    return pose, bend


def drive(lift: float, action: Drive) -> tuple[Points, float]:
    if action == "twist":
        roll, aim = 0.51 + 0.49 * lift, [0.816, 0.784, 1]
    elif action == "through":
        roll, aim = 0.32 + 0.68 * lift, [0.247, 0.182, 1]
    else:
        roll, aim = lift, [0.19, 0.63, 1]
    flexion = 0.65 * roll + 0.17 * lift**2
    height, pitch, bend = roll_contact(roll, flexion)
    height += 0.00105 * lift**2 - 0.0004 * (1 - roll)**4
    if action == "twist":
        height += 0.0002
    pose = spine(np.array([0, height, -0.001 * roll]), pitch, bend, head_pitch(flexion))
    across = shoulder_line(pose, 0.432 * lift**2)
    crown = sagittal(pitch + bend / 2)
    front = unit(np.cross(across, crown))
    axes = np.stack([across, np.cross(front, across), front])
    for sign, side in sides(pose):
        if action == "through":
            thigh = 0.09 + (-0.697 if sign > 0 else 1.164) * lift
            raised_leg(side, thigh, pi / 2 + (0.333 if sign > 0 else -1.39) * lift)
            sweep_leg(side, 0.54, -0.225 * sign)
        elif action == "twist":
            extend = lift if sign < 0 else 0
            raised_leg(side, 1.303 * extend, pi / 2 - 1.482 * extend, 0.35)
        else:
            stance(side, [sign * 0.136, 0.08, 0.414], [sign * 0.055, 1, 0.4])
    punch_from_guard(pose, axes, ease(lift, 0.12, 1), unit(aim) @ axes.T)
    if action == "twist":
        # Open the trailing elbow out to the side as the fist sweeps toward the hip.
        # Keeping the elbow tucked on this path takes it through the mat.
        side = pose[13:23]
        target = side[SHOULDER] + 0.569 * unit([0.35, -0.054, 1])
        pole = unit(side[ELBOW] - side[SHOULDER])
        reach(side, (1 - lift) * side[WRIST] + lift * target, (1 - lift) * pole + lift * unit([1, 0.028, 0.12]))
        normal = (1 - lift) * (0.72 * across + 0.92 * front) + lift * UP
        side[GRIP_AXIS] = unit(np.cross(side[WRIST] - side[ELBOW], normal))
    return pose, bend


def punch_from_guard(pose: Points, axes: Points, extension: float, target: Points, *, guard: float = 0) -> None:
    for sign, side in sides(pose):
        local = np.zeros_like(side)
        local[SHOULDER] = 0.185 * sign * RIGHT
        fist(local, sign, np.zeros(3), extension if sign < 0 else guard, target if sign < 0 else FORWARD)
        side[SHOULDER:HAND + 1] = pose[CHEST] + local[SHOULDER:HAND + 1] @ axes
        side[GRIP_AXIS] = local[GRIP_AXIS] @ axes


def taps(t: float) -> tuple[Points, float]:
    height, pitch, bend = curl_shape(0.602)
    pose = spine(np.array([0, height - 0.00049, 0]), pitch, bend, head_pitch(0.602))
    hands_at_ears(pose, RIGHT, sagittal(head_pitch(0.602)), 0, UP + FORWARD, UP)
    heel, _ = rolling_heel(0.86, 0)
    for sign, side in sides(pose):
        phase = t - (0 if sign < 0 else 0.25)
        spread = ease(phase, 0, 0.25) - ease(phase, 0.5, 0.75)
        lift = 4 * spread * (1 - spread)
        ankle = [sign * (0.119 + 0.19 * spread), heel + 0.095 * lift, 0.53 - 0.03 * lift]
        stance(side, ankle, [0.15 * sign * spread, 1, 0], forefoot(-0.86))
    return pose, bend


def targeted(t: float, action: Action) -> tuple[Points, float]:
    lift = sin(pi * t)**2
    if action == "heels":
        return elevated(lift)
    if action == "gather":
        return gather(lift)
    if action == "sprint":
        return sprint(lift)
    if action in ("through", "punch", "twist"):
        return drive(lift, action)
    if action == "tabletop":
        roll = ease(t, 0, 0.475) - ease(t, 0.534, 1)
        pose, bend = from_rest(roll, settle=0.00108)
        for _, side in sides(pose):
            raised_leg(side, 0.032 - 0.154 * roll, pi / 2 + 0.133 * roll, 0.41)
        reach_up(pose, -1.56 + 2.654 * roll, 0.174 + 0.029 * roll)
        return pose, bend
    if action == "tap":
        return taps(t)
    if action in ("brush", "bridge"):
        return heel_touch(t, combined=action == "bridge")
    raise ValueError(f"Unknown curl target: {action}")


def add_targeted(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses, bends = zip(*(targeted(t, action) for t in times))
    elevation = 42 if action == "tap" else 21
    boxing = action in ("through", "punch", "twist")
    view = (demo.yaw, elevation, 0.46, 0, 3.56)
    if action in ("brush", "bridge"):
        view = (demo.yaw, 54 if action == "brush" else 39, 0.24, -0.13, 3.56)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops, spineBend=bends,
             fists=boxing, alternating=boxing or action == "brush")
