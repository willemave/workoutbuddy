"""Free-weight pickups. Distances in metres and joint angles in radians."""

from collections.abc import Callable
from math import acos, cos, pi, sin, sqrt

from scipy.spatial.transform import Rotation

from bench import rear_fly
from core_floor import raised_leg
from dumbbell_hinges import from_hang, stiff_leg
from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HEAD, RIGHT, ClipOptions, Demo, Points,
    add_clip, arm, body, ease, phases, reach, sagittal, sample_cycle, sides, stance, unit,
)
from squats import deadlift, hang_bell, planted
from upper_body import rise_and_fall


def hinge(x: float, back: float, pitch: float, bend: float, stance_x: float) -> Points:
    # Set knee flexion independently of trunk angle. Solve the pelvis height
    # from the fixed thigh and shin lengths before placing the trailing foot.
    height = 0.08 + sqrt((0.86 * cos(bend / 2))**2 - stance_x**2 - back**2)
    pose = body([x, height, -back], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + 0.05 * sagittal(pitch) + 0.168 * sagittal(0.86 * pitch)

    return pose


def rest_hand(pose: Points, pitch: float) -> None:
    turn = Rotation.from_euler("x", pitch).as_matrix()
    free = pose[3:13]
    wrist = pose[CHEST] + turn @ [-0.113, -0.125, 0.183]
    reach(free, wrist, turn @ [-0.455, -1, 0.26], turn @ [0.85, 0.57, -0.07])
    free[GRIP_AXIS] = turn @ unit([-0.57, 0.85, 0])


def lower_bell(side: Points, depth: float) -> None:
    upper = unit([-0.065 - 0.075 * depth, -1, 0.215 - 0.57 * depth])
    lower = unit([0, -1, 0.368 - 0.623 * depth])
    arm(side, upper, lower, -RIGHT)


def single_leg(depth: float, lift: float, *, bell: bool) -> Points:
    back = -0.041 + 0.208 * depth + 0.040 * lift + 0.039 * sin(pi * depth)
    pitch = 0.05 + 1.39 * depth
    x = -0.026 + 0.012 * depth if bell else 0
    pose = hinge(x, back, pitch, 0.202 + 0.078 * depth, x + 0.105)
    if bell:
        rest_hand(pose, pitch)
        lower_bell(pose[13:23], depth)
    stance(pose[13:23], [0, 0.08, 0], [0.09, 0, 1])
    return pose


def arabesque(t: float, *, drive: bool) -> Points:
    depth = rise_and_fall(t, 0.504 if drive else 0.542)
    lift = ease(1 - depth, 0.54, 1) if drive else 0
    pose = single_leg(depth, lift, bell=True)
    raised_leg(pose[3:13], pi - 0.235 + 1.496 * depth - 1.34 * lift,
               0.9 - 0.681 * depth + 0.726 * lift, -0.5 + 0.395 * (depth + lift))
    return pose


def balance(depth: float, lift: float) -> Points:
    pose = single_leg(depth, lift, bell=False)
    raised_leg(pose[3:13], pi - 0.235 + 1.496 * depth - 1.52 * lift,
               0.9 - 0.681 * depth + 0.842 * lift, -0.5 + 0.395 * (depth + lift))
    return pose


def knee_drive(t: float) -> Points:
    depth = rise_and_fall(t, 0.53)
    curl = 1 - depth
    pose = balance(depth, ease(curl, 0.36, 1))
    angle = 0.09 + 2.28 * curl
    for sign, side in sides(pose):
        arm(side, unit([sign * 0.193, -1, -0.047 + 0.14 * curl]),
            unit([-sign * 0.386 * curl, -cos(angle), sin(angle)]))
    return pose


FOLD = phases((0, 0), (0.275, 1), (0.708, 1), (1, 0))


def hinge_fly(t: float) -> Points:
    depth = FOLD(t)
    pose = balance(depth, 0)
    spread = ease(t, 0.275, 0.493) - ease(t, 0.493, 0.708)
    for sign, side in sides(pose):
        rear_fly(side, sign, spread)
        from_hang(side, sign, depth)
    return pose


def staggered(t: float) -> Points:
    depth = rise_and_fall(t, 0.553)
    pitch = 0.038 + 1.245 * depth
    pose = hinge(-0.097, 0.012 + 0.25 * depth, pitch, 0.24 + 0.21 * depth, 0.082)
    rest_hand(pose, pitch)
    stance(pose[3:13], [-0.12, 0.08, 0], [-0.094, 0, 1])
    roll = forefoot(0.61)
    stance(pose[13:23], [0.086, 0.036, -0.205] - roll, [-0.068, 0, 1], roll)
    lower_bell(pose[13:23], depth)
    return pose


def kickstand(t: float) -> Points:
    depth = 1 - rise_and_fall(t, 0.45)
    back = 0.014 + 0.256 * depth + 0.037 * sin(pi * depth)
    pitch = 0.046 + 1.481 * depth
    pose = hinge(-0.111, back, pitch, 0.234 + 0.33 * depth, 0.052)
    rest_hand(pose, pitch)
    stance(pose[3:13], [-0.164, 0.08, 0], [-0.061, 0, 1])
    roll = forefoot(0.47)
    stance(pose[13:23], [0.171, 0.036, -0.078] - roll, [-0.164, 0, 1], roll)
    upper = unit([0.019 - 0.126 * depth, -1, 0.237 - 0.411 * depth])
    arm(pose[13:23], upper, unit([0, -1, 0.34 - 0.43 * depth]), -RIGHT)
    return pose


def offset(t: float) -> Points:
    depth = rise_and_fall(t, 0.539)
    pose = planted(0.919 - 0.2848 * depth, 0.232 * depth - 0.012, 0.04 + 1.125 * depth, 0.163, 0.19, 0.214)
    upper = unit([-0.281 - 0.203 * depth, -1, 0.014 - 0.15 * depth])
    arm(pose[3:13], upper, unit([-0.136, -1, 0.115 - 0.162 * depth]))
    upper = unit([0.277 + 0.209 * depth, -1, -0.034 - 0.39 * depth])
    arm(pose[13:23], upper, unit([0.21 - 0.106 * depth, -1, 0]), FORWARD)
    return pose


def sumo(t: float) -> Points:
    depth = rise_and_fall(t, 0.54)
    pitch = 0.041 + (acos(0.329 / 0.52) - 0.041) * depth
    pose = planted(0.896 - 0.324 * depth, 0.217 * depth - 0.012, pitch, 0.352, 0.63, 0.694)
    return hang_bell(pose, depth, 0.228 - 0.103 * depth)


def conventional_then_romanian(t: float) -> Points:
    if t < 0.5:
        return deadlift(t * 2)
    depth = rise_and_fall(2 * t - 1, 0.54)
    # Start at the same lockout but keep the knees soft on the second descent.
    z = 0.012 - 0.281 * depth
    standing = sqrt(0.837**2 + 0.012**2 + 0.143**2)
    height = 0.08 + sqrt((standing - 0.006 * depth)**2 - z**2 - 0.143**2)
    pose = planted(height, -z, 0.045 + 1.262 * depth, 0.248, 0.31, 0.437)
    return hang_bell(pose, depth, 0.259 - 0.083 * depth)


def add_hinge(library: dict, demo: Demo, *, action: str) -> None:
    grips: dict[str, tuple[Callable[[float], Points], ClipOptions]] = {
        "arabesque": (lambda t: arabesque(t, drive=False), {"prop": "bell"}),
        "drive": (lambda t: arabesque(t, drive=True), {"prop": "bell"}),
        "balance": (knee_drive, {}),
        "fly": (hinge_fly, {"prop": "pair", "pairSize": "compact"}),
        "staggered": (staggered, {"prop": "bell"}),
        "kickstand": (kickstand, {"prop": "bell"}),
        "offset": (offset, {"prop": "bell"}),
        "sumo": (sumo, {"prop": "hanging"}),
        "stiff": (stiff_leg, {"prop": "pair", "pairSize": "compact"}),
        "romanian": (conventional_then_romanian, {"prop": "hanging"}),
        "pulse": (lambda t: deadlift(0.5 - 0.389 * rise_and_fall(t, 0.49)), {"prop": "hanging"}),
    }
    motion, equipment = grips[action]
    add_clip(library, demo.key, demo.seconds, sample_cycle(motion, demo.seconds),
             (demo.yaw, 8, 0.92, 0, 4), demo.cues, stops=demo.stops, surface="floor", **equipment)
