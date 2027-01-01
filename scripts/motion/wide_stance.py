"""Wide stances with a rolling heel, a bent-knee shift or a twisting reach."""

from math import cos, pi, sin, sqrt

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from kinematics import (
    CHEST, GRIP_AXIS, HAND, RIGHT, SHOE_AXIS, SHOULDER, UP, Demo, Points,
    add_clip, arm, ease, reach, sagittal, sample_cycle, sides, stance, unit,
)
from mobility import spine
from reverse_table import rolling_heel
from steps import turn_foot


def heel_path() -> CubicSpline:
    # Roll about the tread contact as the foot turns. The slope of ankle
    # height with respect to pitch gives the contact's horizontal offset.
    phase = np.linspace(0, 1, 145)
    pitch = 1.102 * phase
    yaw = -0.527 - 0.738 * np.array([ease(t, 0.124, 0.49) for t in phase])
    height, _ = rolling_heel(pitch, 0)
    forward = np.stack((np.sin(yaw), np.cos(yaw)))
    across = np.stack((np.cos(yaw), -np.sin(yaw)))
    velocity = (np.gradient(yaw, phase) * np.gradient(height, pitch) * across
                - 1.102 * height * forward)
    x, z = cumulative_trapezoid(velocity, phase, initial=0)
    return CubicSpline(phase, np.column_stack((x, height, z, yaw, pitch)))


HEEL = heel_path()


def clasp(pose: Points) -> None:
    center = pose[CHEST] + [0, -0.098, 0.288]
    for sign, side in sides(pose):
        hand = unit([-0.06 * sign, 1, 0.32])
        reach(side, center + [sign * 0.055, 0, 0] - 0.07 * hand, [sign * 0.28, -1, 0.38], hand)
        side[GRIP_AXIS] = sign * RIGHT


def cossack(t: float) -> Points:
    depth = sin(pi * t)**3
    shift = 0.85 * depth + 0.15 * depth**2
    x, y, z, yaw, pitch = HEEL(1 - (1 - shift)**1.67)
    height = 0.401 + (sqrt(0.854**2 - 0.426**2 - 0.04**2) + 0.0801 - 0.401) * (1 - shift)
    back = -0.04 - 0.201 * shift
    # Solve across the extended leg so the heel never has to slide out.
    length = 0.854 + 0.002 * shift
    hip = x - 0.426 + sqrt(length**2 - (height - y)**2 - (back - z)**2)
    lean = 0.11 + 0.563 * shift
    pose = spine(np.array([hip, height, back]), lean, 0, 0.64 * lean)
    clasp(pose)
    for sign, side in sides(pose):
        if sign > 0:
            stance(side, [0.531, 0.0801, 0], [sin(0.527), 0, cos(0.527)])
            turn_foot(side, 0.527)
        else:
            knee = [sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)]
            stance(side, [x - 0.531, y, z], knee, forefoot(-pitch))
            turn_foot(side, yaw)
    return pose


def lateral(t: float, twist: bool) -> Points:
    if twist:
        width, low, back, lean = 0.438, 0.589, -0.254, 0.97
    else:
        width, low, back, lean = 0.408, 0.625, -0.225, 0.716
    shift = sin(pi * t)
    lift = 1 - shift**2
    # The toes stay down. Pivot the trailing shoe about its inside edge.
    roll = 0.397 * shift**2
    yaw = 0.251
    right = np.array([cos(yaw), 0, sin(yaw)])
    travel = 0.08 * sin(roll) + 0.0435 * (1 - cos(roll))
    ankle = np.array([-width, 0, 0]) + travel * right
    ankle[1] = 0.08 * cos(roll) + (0.0435 + 0.0034 * roll**4) * sin(roll)
    reach_x = sqrt(0.847**2 - (low - ankle[1])**2 - (back - ankle[2])**2)
    hip = (reach_x + 0.105 + ankle[0]) * shift
    pitch = lean - 0.156 * lift
    pose = spine(np.array([hip, low + 0.086 * lift, back + 0.049 * lift]), pitch, 0, 0.61 * pitch)
    clasp(pose)
    rotation = Rotation.from_rotvec(0.67 * shift * sagittal(pitch))
    for sign, side in sides(pose):
        if twist:
            points = side[SHOULDER:HAND + 1]
            points[:] = pose[CHEST] + rotation.apply(points - pose[CHEST])
            side[GRIP_AXIS] = rotation.apply(side[GRIP_AXIS])
        pole = [sign * (sin(yaw) + 0.082) - 0.082 * shift, -0.18, cos(yaw)]
        if sign > 0:
            stance(side, [width, 0.08, 0], pole)
            turn_foot(side, yaw)
        else:
            sole = sin(roll) * right + cos(roll) * UP
            front = np.array([-sin(yaw), 0, cos(yaw)])
            stance(side, ankle, pole, 0.16 * front - 0.044 * sole)
            side[SHOE_AXIS] = cos(roll) * right - sin(roll) * UP
    return pose


def toe_touch(t: float, action: str) -> Points:
    rise = sin(pi * t)
    drop = rise**2
    if action == "windmill":
        width, pitch, turn = 0.443, 1.389, 1.411 * rise
        pelvis = [0, 0.8165, -0.257]
    else:
        turn = 1.38 * rise
        if action == "cross":
            width = 0.41
            pitch = 0.26 + 1.3315 * drop
            pelvis = [0.035 * rise, 0.868 - 0.065 * drop, 0.026 - 0.224 * drop]
        else:
            width = 0.353
            start, back = (0.757, -0.119) if action == "quick" else (0.15, -0.022)
            pitch = start + (1.548 - start) * drop
            pelvis = [0.035 * rise, 0.864 - 0.033 * drop, back - (0.215 + back) * drop]
    up = sagittal(pitch)
    across = Rotation.from_rotvec(turn * up).apply(RIGHT)
    pose = spine(np.array(pelvis), pitch, 0, pitch - 0.11)
    for sign, side in sides(pose):
        stance(side, [sign * width, 0.08, 0], [sign * 0.26, 0, 1])
        turn_foot(side, sign * 0.223)
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        direction = sign * across
        if action == "windmill":
            opening = 0.157 + (2.876 if sign > 0 else -0.114) * drop
            # Bring the lower fingers down vertically between the feet as the upper arm opens.
            align = drop * (1 - drop) * (1 + 1.64 * (1 - drop)) if sign < 0 else 0
            direction = unit([sign * sin(opening) + 0.283 * align, -cos(opening),
                              0.09 - 0.224 * drop - 0.209 * align])
        elif sign < 0:
            target = np.array([width - 0.007, 0.096, 0.151])
            direction = unit((1 - drop) * direction + drop * unit(target - side[SHOULDER]))
        if action == "cross":
            direction = unit(direction - [0, 0.316 * (1 - drop), -0.229 * (1 - drop)])
        arm(side, unit(direction - 0.154 * up), unit(direction + 0.151 * up), up)
    return pose


def add_wide(library: dict, demo: Demo, *, action: str) -> None:
    def motion(t: float) -> Points:
        if action == "cossack":
            return cossack(t)
        if action in ("lateral", "turn"):
            return lateral(t, action == "turn")
        if action in ("windmill", "quick", "straight", "cross"):
            return toe_touch(t, action)
        raise ValueError(f"Unknown wide stance: {action}")

    add_clip(library, demo.key, demo.seconds, sample_cycle(motion, demo.seconds),
             (demo.yaw, 13, 0.8, 0, 3.86), demo.cues, stops=demo.stops,
             surface="floor", relaxedHands=True, alternating=True)
