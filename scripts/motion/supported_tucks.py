"""Seated leg drills with pressure through planted hands or forearms."""

from math import acos, atan2, cos, hypot, pi, sin, sqrt
from typing import Literal, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from core_floor import raised_leg, sweep_leg
from kinematics import (
    CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, RIGHT, SHOE_AXIS, SHOULDER,
    TOE, UP, WRIST, Demo, Points, add_clip, body, ease, reach, sagittal, sides, unit,
)
from mobility import hands_at_ears, spine

Action = Literal["inout", "v", "flutter", "rainbow", "knee", "diagonal", "single", "lift", "circle", "mermaid", "oblique_lower"]


class Leg(NamedTuple):
    hip: float
    knee: float
    sweep: float = 0


def hands(tuck: float, thigh: float) -> tuple[Points, float]:
    # Roll over the seat as the chest rises, accounting for thigh travel independent of the trunk.
    swing = thigh - (1.24 - 1.025 * tuck)
    seat = 0.12225 - 0.0015 * tuck - 0.00805 * tuck**2 + 0.0035 * swing * (1 - tuck)
    forward = 0.0488 * tuck + 0.0012 * swing
    pitch = -0.963 + 0.382 * tuck
    bend = 0.222 - 0.088 * tuck
    pose = spine(np.array([0, seat, forward]), pitch, bend, pitch + 0.46)
    for sign, side in sides(pose):
        reach(side, [sign * 0.317, 0.047, -0.316], [sign * 0.38, 0, -1], PALM)
    return pose, bend


def elbows(thigh: float) -> tuple[Points, float]:
    # Both ends of each forearm stay put. Solve the pelvis from the fixed shoulders.
    seat = 0.1162 + 0.00134 * thigh
    bend = 0.22
    chord = 0.52 * np.sinc(bend / (2 * pi))
    pitch = -acos((0.336 - seat) / chord)
    forward = chord * (-0.905 - sin(pitch))
    pose = spine(np.array([0, seat, forward]), pitch, bend, pitch + 0.46)
    drop = 0.336 - 0.057
    behind = sqrt(0.30**2 - drop**2 - 0.04**2)
    for sign, side in sides(pose):
        side[ELBOW] = side[SHOULDER] + [sign * 0.04, -drop, -behind]
        side[WRIST] = side[ELBOW] + 0.28 * sagittal(1.60652)
        side[HAND] = side[WRIST] + 0.07 * unit(PALM)
    return pose, bend


def mermaid(t: float, *, leg_lower: bool) -> tuple[Points, float]:
    if leg_lower:
        tuck = ease(t, 0, 0.32) - ease(t, 0.34, 0.59)
        extension = ease(t, 0.34, 0.59) - ease(t, 0.628, 1)
    else:
        tuck = sin(pi * t)**2
        extension = 0

    # Roll just behind one hip. The fitted translation keeps the loaded
    # patch of the shorts in place while both thighs rotate.
    fold = tuck * (1 - tuck)
    lift = extension * (1 - extension)
    transition = tuck * extension
    pelvis = np.array([
        10.9 * tuck + 5.4 * fold + 3.9 * extension + 2 * lift - 7.2 * transition,
        151.45 - 7.7 * tuck - 6.8 * fold - 5.1 * extension - 2.8 * lift + 9.5 * transition,
        -9.1 * tuck - 3.3 * fold - 0.65 * extension - 3.3 * lift + 8.3 * transition,
    ]) / 1000

    # Intersect the upper-arm and torso arcs in the plane of the fixed elbow.
    roll = 0.72
    bend = 0.262 + 0.25 * tuck
    elbow = np.array([-0.17, 0.06178, -0.608])
    offset = elbow - pelvis
    chord = 0.52 * np.sinc(bend / (2 * pi))
    drop = 0.185 * sin(roll)
    radius = hypot(chord, drop)
    distance = hypot(offset[1], offset[2])
    arm_squared = 0.30**2 - (offset[0] + 0.185 * cos(roll))**2
    angle = acos((radius**2 + distance**2 - arm_squared) / (2 * radius * distance))
    pitch = atan2(drop, chord) + atan2(offset[1], -offset[2]) + angle
    up = sagittal(pitch - pi / 2)
    across = cos(roll) * RIGHT + sin(roll) * sagittal(pitch)
    face = np.cross(across, up)
    pose = body(pelvis, chord / 0.52 * up, across)
    nod = 0.43 + 0.12 * tuck
    crown = cos(nod) * up + sin(nod) * face
    pose[HEAD] = pose[CHEST] + 0.218 * crown
    hands_at_ears(pose, across, crown, tuck, 0.18 * face + 0.38 * FORWARD,
                  -0.55 * across + 0.62 * face + 0.82 * FORWARD, working_side=1)
    lower = pose[3:13]
    planted = Rotation.from_rotvec(0.82 * UP).apply
    lower[ELBOW] = elbow
    lower[WRIST] = elbow + 0.28 * planted(sagittal(1.62355))
    lower[HAND] = lower[WRIST] + 0.07 * planted(unit(PALM))
    lower[GRIP_AXIS] = planted(RIGHT)

    hip = 1.135 - 1.433 * tuck - 0.833 * extension
    knee = 0.155 + 1.715 * tuck
    lean = Rotation.from_rotvec(roll * FORWARD).apply
    for sign, side in sides(pose):
        raised_leg(side, hip, knee, 0.38)
        sweep_leg(side, hip + knee / 2, sign * 0.05 / cos(knee / 2) - 0.225 * tuck - 0.17 * extension)
        side[KNEE:TOE + 1] = side[HIP] + lean(side[KNEE:TOE + 1] - side[HIP])
        side[SHOE_AXIS] = lean(side[SHOE_AXIS])
    return pose, bend


def drill(t: float, action: Action) -> tuple[Points, float]:
    if action in ("mermaid", "oblique_lower"):
        return mermaid(t, leg_lower=action == "oblique_lower")
    tuck = ease(t, 0, 0.485) - ease(t, 0.52, 1)
    if action == "inout":
        left = right = Leg(1.24 - 1.025 * tuck, 0.15 + 1.945 * tuck)
        pose, bend = hands(tuck, left.hip)
    elif action == "v":
        fold = ease(t, 0.033, 0.299) - ease(t, 0.345, 0.683)
        lower = ease(t, 0.349, 0.636) - ease(t, 0.693, 1)
        left = right = Leg(0.654 - 0.541 * fold + 0.695 * lower, 0.088 + 2.087 * fold)
        pose, bend = hands(0.65 * fold, left.hip)
    elif action == "flutter":
        kick = 0.171 * cos(pi * t)
        left, right = Leg(1.211 - kick, 0.086), Leg(1.211 + kick, 0.086)
        pose, bend = hands(0, 1.211)
    elif action == "single":
        fold = ease(t, 0.06, 0.931)
        left = Leg(1.294 - 1.457 * fold, 0.132 + 1.78 * fold)
        right = Leg(1.294 - 1.457 * (1 - fold), 0.132 + 1.78 * (1 - fold))
        pose, bend = elbows((left.hip + right.hip) / 2)
    else:
        left = right = together(t, tuck, action)
        pose, bend = elbows(left.hip)
    for (sign, side), leg in zip(sides(pose), (left, right), strict=True):
        raised_leg(side, leg.hip, leg.knee, 0.32)
        sweep_leg(side, leg.hip + leg.knee / 2, leg.sweep + sign * 0.022)
    return pose, bend


def together(t: float, tuck: float, action: Action) -> Leg:
    if action == "knee":
        return Leg(1.252 - 1.35 * tuck, 0.113 + 1.878 * tuck)
    if action == "rainbow":
        return Leg(1.365 - 0.988 * tuck, 0.137 + 0.873 * tuck, 0.36 * cos(pi * t))
    if action == "diagonal":
        return Leg(1.312 - 1.102 * tuck, 0.172 + 0.316 * tuck, 0.29 * (1 - tuck) * cos(pi * t))
    if action == "lift":
        lift = ease(t, 0, 0.334) - ease(t, 0.577, 0.982)
        fold = ease(t, 0.36, 0.648) - ease(t, 0.673, 1)
        return Leg(1.351 - 1.233 * lift - 0.461 * fold, 0.123 + 1.941 * fold)
    if action == "circle":
        fold = ease(t, 0.005, 0.207) - ease(t, 0.234, 0.428)
        rise = ease(t, 0.22, 0.464) - ease(t, 0.812, 1)
        arc = 2 * pi * ease(t, 0.425, 0.988)
        hip = 0.346 - 0.669 * fold - 0.235 * rise + 0.602 * (1 - cos(arc))
        return Leg(hip, 0.139 + 1.73 * fold, 0.355 * sin(arc))
    raise ValueError(f"Unknown seated leg path: {action}")


def add_supported(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses, bends = zip(*(drill(t, action) for t in times))
    transverse = action in ("rainbow", "diagonal", "circle")
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 31 if transverse else 18, 0.48, 0, 3.5),
             demo.cues, stops=demo.stops, spineBend=bends, alternating=transverse or action in ("single", "flutter"))
