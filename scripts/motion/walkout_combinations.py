"""Walkout variations with fixed toe positions through the plank and return."""

from math import acos, cos, pi, radians, sin
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from blast_off import plank_press
from dynamics import crouch_pole, forefoot
from kinematics import (
    ANKLE, ELBOW, HAND, HIP, RIGHT, SHOE_AXIS, SHOULDER, TOE, WRIST,
    Demo, Points, add_clip, ease, glide, reach, sample_cycle, sides, stance,
)
from pikes import fold_frame
from walkouts import hand_walkout, inchworm, pike_walkout

Action = Literal["stand", "hold", "overhead", "push", "pike", "knees", "dog"]


def overhead(pose: Points, lift: float) -> Points:
    swing = Rotation.from_rotvec(-2.82 * lift * RIGHT)
    for _, side in sides(pose):
        shoulder = side[SHOULDER]
        arm = side[ELBOW:HAND+1]
        arm[:] = shoulder + swing.apply(arm - shoulder)
    return pose


def walk_to_dog(lift: float) -> Points:
    start = inchworm(0.5)
    side = start[3:13]
    leg = np.linalg.norm(side[HIP] - side[ANKLE])
    half = acos(leg / 0.86) * (1 - lift) + 0.044 * lift
    foot = forefoot(radians(68) * (1 - lift) + 0.228 * lift)
    pose = fold_frame(start, lift, foot, 0.86 * cos(half), 1.095, 0.578)
    for (sign, side), (_, source) in zip(sides(pose), sides(start)):
        side[SHOE_AXIS] = RIGHT
        stance(side, source[TOE] - foot, crouch_pole(sign, 70.05, 0.62), foot)
        reach(side, source[WRIST], [sign * 0.35, 0, -1], source[HAND] - source[WRIST])
    return pose


def sequence(action: Action, t: float, seconds: float) -> Points:
    phase = min(t, 1 - t)
    match action:
        case "pike":
            return pike_walkout(phase)
        case "knees":
            return hand_walkout(phase, knees=True)
        case "stand":
            return inchworm(phase)
        case "overhead":
            return overhead(inchworm(phase), 1 - ease(phase, 0, 0.172))
        case "dog":
            if phase >= 0.417:
                return walk_to_dog(ease(phase, 0.417, 0.5))
            # Leave time for the wrists to roll onto the palms on the early steps.
            progress = phase / 0.417
            walk = 0.5 * progress + 0.008 * sin(2 * pi * progress)
            return overhead(inchworm(walk), 1 - glide(walk / 0.174, ramp=0.292))
        case "hold" | "push":
            # Reserve one count in high plank or a full push-up between walks.
            turn = 0.5 - (0.5 if action == "hold" else 0.65) / seconds
            if phase < turn:
                return inchworm(0.5 * phase / turn)
            plank = inchworm(0.5)
            if action == "hold":
                return plank
            return plank_press(plank, ease(phase, turn, 0.5), 0.202)
        case _:
            raise ValueError(f"Unknown walkout: {action}")


def add_walkout(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: sequence(action, t, demo.seconds), demo.seconds)
    camera = {
        "pike": (16, 0.53, 0.75, 3.66),
        "knees": (18, 0.34, 0.98, 3.55),
        "overhead": (14, 0.96, 0.73, 4.65),
    }.get("overhead" if action == "dog" else action, (14, 0.815, 0.73, 4.31))
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, *camera), demo.cues,
             stops=demo.stops, matOffset=0.90)
