"""Dumbbell paths on a 45° backrest with a level seat."""

from functools import partial
from math import cos, pi, sin
from typing import Literal, get_args

import numpy as np

from bench import ArmPath
from kinematics import (
    CHEST, FORWARD, HEAD, HIP, RIGHT, SHOULDER, UP, Demo, Points,
    add_clip, arm, body, ease, phases, sagittal, sample_cycle, sides, stance, unit,
)
from upper_body import rise_and_fall

Mode = Literal["single", "both", "alternating"]


def seated() -> Points:
    # Fit the upper back and head independently of the seated pelvis.
    pose = body([0, 0.53, 0], sagittal(-pi / 4 + 0.027))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(-pi / 4 - 0.027)
    for sign, side in sides(pose):
        direction = np.array([sin(0.307) * sign, 0, cos(0.307)])
        ankle = side[HIP] + 0.447 * direction
        ankle[1] = 0.08
        stance(side, ankle, UP, 0.16 * direction - 0.044 * UP)
    return pose


def press(side: Points, sign: int, depth: float, *, wide: bool = False) -> None:
    yaw = 0.436 if wide else 0.625
    angle = 0.145 + depth * (1.793 if wide else 1.974)
    plane = cos(yaw) * sign * RIGHT + sin(yaw) * FORWARD
    upper = sin(angle) * plane + cos(angle) * UP
    lower = unit(UP - 0.092 * sign * RIGHT - 0.048 * FORWARD)
    arm(side, upper, lower, -sign * RIGHT - 0.258 * FORWARD)


def curl(side: Points, sign: int, lift: float, *, hammer: bool = False) -> None:
    angle = 0.265 + 2.265 * lift
    upper = unit([sign * 0.256, -1, 0.063])
    lower = unit([sign * 0.154, -cos(angle), sin(angle)])
    # Turn the palm up only after the inside plate clears the hip and seat.
    turn = 0 if hammer else ease(lift, 0.389, 0.78) * pi / 2
    arm(side, upper, lower, cos(turn) * np.cross(lower, RIGHT) + sin(turn) * sign * RIGHT)


def extension(side: Points, sign: int, depth: float) -> None:
    start = 0.298
    angle = start + 2.155 * depth
    upper = unit([sign * 0.169, cos(start), -sin(start)])
    arm(side, upper, unit([sign * 0.016, cos(angle), -sin(angle)]))


def fly(side: Points, sign: int, depth: float, *, wide: bool = False) -> None:
    angle = 0.216 + 1.531 * depth
    bend = 0.189 if wide else 0.332
    plane = unit([sign, 0, 0.131])
    upper = cos(angle) * UP + sin(angle) * plane
    lower = cos(angle - bend) * UP + sin(angle - bend) * plane
    arm(side, upper, lower, -FORWARD)


def pullover(side: Points, sign: int, depth: float) -> None:
    # Stop with the upper arm alongside the ear, parallel to the inclined torso.
    angle = -0.14 + 0.859 * depth
    upper = unit([sign * 0.126, cos(angle), -sin(angle)])
    lower = unit([sign * 0.033, cos(angle + 0.233), -sin(angle + 0.233)])
    arm(side, upper, lower)


def shoulder_raise(side: Points, sign: int, lift: float) -> None:
    side[SHOULDER] += (lift * 0.044) * unit(UP + FORWARD)
    arm(side, UP, UP, -sign * RIGHT)


def add_reclined(library: dict, demo: Demo, *, arms: str, mode: Mode, tempo: str) -> None:
    actions: dict[str, ArmPath] = {
        "press": press, "wide_press": partial(press, wide=True),
        "fly": fly, "wide_fly": partial(fly, wide=True),
        "curl": curl, "hammer": partial(curl, hammer=True),
        "extension": extension, "pullover": pullover, "shoulder_raise": shoulder_raise,
    }
    tempos = {
        "even": partial(rise_and_fall, peak=0.5),
        "slow_lower": partial(rise_and_fall, peak=0.583),
        "pause": phases((0, 0), (0.27, 1), (0.73, 1), (1, 0)),
    }
    if mode not in get_args(Mode):
        raise ValueError(f"Invalid arm mode: {mode}")
    action, progress = actions[arms], tempos[tempo]

    def motion(t: float) -> Points:
        pose = seated()
        for sign, side in sides(pose):
            if sign < 0 and mode == "single":
                arm(side, unit([sign * 0.256, -1, 0.063]), unit([sign * 0.067, -1, 0.286]))
            else:
                action(side, sign, 0 if sign < 0 and mode == "alternating" else progress(t))
        return pose

    add_clip(library, demo.key, demo.seconds, sample_cycle(motion, demo.seconds),
             (demo.yaw, 13, 0.78, -0.146, 3.6), demo.cues, stops=demo.stops, surface="reclined",
             prop="single" if mode == "single" else "pair", pairSize="compact", alternating=mode == "alternating")
