"""Bench support poses with interchangeable paths for each arm."""

from collections.abc import Callable
from functools import partial
from math import cos, pi, radians, sin, sqrt
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, FORWARD, HIP, KNEE, RIGHT, SHOE_AXIS, SHOULDER, SOLE, TOE, UP, ClipOptions, Demo, Points,
    add_clip, arm, body, phases, sagittal, sample_cycle, sides, stance, unit,
)
from upper_body import rise_and_fall

ArmPath = Callable[[Points, int, float], None]
SLOPE = radians(37.5)
ALONG = sagittal(pi / 2 - SLOPE)
NORMAL = sagittal(-SLOPE)


def incline_support() -> Points:
    # The chest rests near the high end of the 37.5° pad. Leave room
    # below the hips for the legs to straddle its lower end.
    pelvis = 0.612 * UP + 0.1863 * NORMAL - 0.07 * ALONG
    pose = body(pelvis, sagittal(pi / 2 - SLOPE + 0.041))
    for sign, side in sides(pose):
        foot = forefoot(0.78)
        ankle = np.array([0.242 * sign, 0.0371 - foot[1], 0])
        ankle[2] = pelvis[2] - sqrt(0.85**2 - ((ankle[:2] - side[HIP, :2])**2).sum())
        stance(side, ankle, [sign * 0.32, 0, 1], foot)
    return pose


def raised_support(slope: float) -> Points:
    # Support the chest and thighs, with the face and toes clear of the ends.
    along = sagittal(pi / 2 - slope)
    pelvis = 0.7675 * UP + 0.16332 * sagittal(-slope) + 0.065 * along
    pose = body(pelvis, sagittal(pi / 2 - slope - 0.008))
    for _, side in sides(pose):
        side[KNEE] = side[HIP] - 0.43 * sagittal(pi / 2 - slope - 0.13)
        side[ANKLE] = side[KNEE] - 0.43 * sagittal(pi / 2 - slope + 0.064)
        side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * sagittal(pi + 0.49 - slope)
        side[SHOE_AXIS] = RIGHT
    return pose


def prone(lift: float, action: ArmPath, *, alternating: bool = False, slope: float = SLOPE) -> Points:
    if slope == SLOPE:
        pose = incline_support()
        travel = 0.022
    else:
        # Keep both sides of the chest supported during one-arm pulls.
        pose = raised_support(slope)
        travel = 0.009
    normal = sagittal(-slope)
    for sign, side in sides(pose):
        amount = 0 if alternating and sign < 0 else lift
        side[SHOULDER] += normal * (travel * amount - 0.01)
        action(side, sign, amount)
    return pose


def draw_elbow(side: Points, sign: int, lift: float) -> None:
    sweep = 0.053 + 1.409 * lift
    upper = unit([sign * (0.13 + 0.166 * lift), -cos(sweep), -sin(sweep)])
    lower = unit([sign * 0.089, -1, 0.043 - 0.07 * lift])
    arm(side, upper, lower, FORWARD)


def rear_fly(side: Points, sign: int, lift: float) -> None:
    angle = 0.186 + 1.43 * lift
    sweep = -cos(angle) * UP + sign * sin(angle) * RIGHT
    upper = unit(sweep - 0.14 * FORWARD * lift)
    lower = unit(-cos(angle - 0.095) * UP + sign * sin(angle - 0.095) * RIGHT + FORWARD * 0.184)
    arm(side, upper, lower, FORWARD)


def lateral_raise(side: Points, sign: int, lift: float) -> None:
    angle = 0.216 + 1.354 * lift
    upper = sin(angle) * sign * RIGHT - cos(angle) * UP
    lower = sin(angle - 0.178) * sign * RIGHT - cos(angle - 0.178) * UP
    arm(side, upper, lower, FORWARD)


def spider_curl(side: Points, sign: int, lift: float) -> None:
    # Leave the upper arms hanging on either side of the pad throughout the curl.
    angle = 0.186 + 2.284 * lift
    lower = unit([0.036 * sign, -cos(angle), sin(angle)])
    arm(side, unit([sign * 0.364, -1, 0.017]), lower, sign * RIGHT)


def wide_row(side: Points, sign: int, lift: float) -> None:
    angle = 0.328 + 1.282 * lift
    upper = unit([sin(angle) * sign, -cos(angle), -0.155 * lift])
    lower = unit([0.112 * sign, -1, 0.084 - 0.201 * lift])
    arm(side, upper, lower, -sign * RIGHT)


def straight_raise(side: Points, sign: int, lift: float, *, angle: float, slope: float) -> None:
    goal = cos(angle) * sign * RIGHT + sin(angle) * sagittal(pi / 2 - slope)
    direction = unit((1 - lift) * unit(-UP + 0.186 * sign * RIGHT) + lift * goal)
    thumb = unit((1 - lift) * FORWARD + lift * sagittal(-slope))
    arm(side, direction, direction, thumb)


def bent_raise(side: Points, sign: int, lift: float, *, slope: float) -> None:
    # Rotate the W as a unit, maintaining 90° at the elbow and 45° at the armpit.
    along = sagittal(pi / 2 - slope)
    normal = sagittal(-slope)
    drop = 1.009 * (1 - lift)
    across = cos(drop) * sign * RIGHT - sin(drop) * normal
    thumb = sin(drop) * sign * RIGHT + cos(drop) * normal
    arm(side, unit(across - along), unit(across + along), thumb)


def add_prone(
    library: dict, demo: Demo, *, arms: str, tempo: str, alternating: bool,
    surface: Literal["incline", "sealBench", "declineBench"] = "incline",
) -> None:
    slope = {"incline": SLOPE, "sealBench": 0.0, "declineBench": -pi / 18}[surface]
    actions: dict[str, ArmPath] = {
        "spider": spider_curl, "wide_row": wide_row, "row": draw_elbow, "fly": rear_fly,
        "t": partial(straight_raise, angle=0, slope=slope), "y": partial(straight_raise, angle=0.708, slope=slope),
        "w": partial(bent_raise, slope=slope), "lateral": lateral_raise,
    }
    tempos = {
        "smooth": partial(rise_and_fall, peak=0.455),
        "pause": phases((0, 0), (0.332, 1), (0.58, 1), (1, 0)),
    }
    action, lift = actions[arms], tempos[tempo]

    def motion(t: float) -> Points:
        return prone(lift(t), action, alternating=alternating, slope=slope)

    unloaded = arms in ("t", "y", "w")
    equipment: ClipOptions = {} if unloaded else {"prop": "pair", "pairSize": "compact"}
    view = (demo.yaw, 47 if unloaded else 15, 0.73, 0.03, 3.6)
    add_clip(library, demo.key, demo.seconds, sample_cycle(motion, demo.seconds), view, demo.cues,
             stops=demo.stops, surface=surface, alternating=alternating, **equipment)
