"""Dumbbell squats with a wide turnout or a fixed, asymmetric load."""

from math import cos, sin
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import FORWARD, RIGHT, Demo, Points, add_clip, arm, body, sagittal, sample_cycle, sides, stance, unit
from momentum import balance_carry, balance_lift
from paired_lifts import SUMO
from squats import PLIE, STANDARD, SquatPath
from upper_body import rise_and_fall

Squat = Literal["plie", "sumo", "uneven", "stagger"]
WIDE_PULL = SUMO._replace(travel=(0.444, 0.199, 1.034))
REAR_FOOT = forefoot(0.62)


def between_thighs(depth: float, path: SquatPath) -> Points:
    pose = path.pose(depth)
    # Keep the pair ahead of the thighs in the upright plié. The hinge lets them
    # hang straight down between the shins at the bottom of the sumo lift.
    if path == PLIE:
        upper, lower = 0.34 + 0.018 * depth, 0.664 - 0.093 * depth
    else:
        upper, lower = 0.30 - 0.268 * depth, 0.648 - 0.712 * depth
    for sign, side in sides(pose):
        arm(side, unit([sign * (0.076 - 0.183 * depth), -cos(upper), sin(upper)]),
            unit([sign * (-0.34 + 0.275 * depth), -cos(lower), sin(lower)]))
    return pose


def carry(side: Points, sign: int, depth: float) -> None:
    arm(side, unit([sign * 0.264, -1, 0.056 - depth * 0.212]),
        unit([sign * 0.226, -1, 0.105 - depth * 0.193]), FORWARD)


def uneven(depth: float) -> Points:
    pose = STANDARD.pose(0.482 * depth)
    arm(pose[3:13], unit([-0.217, -1, 0.267 * depth]), unit([-0.206, -1, 0.147 + 0.586 * depth]), RIGHT)
    carry(pose[13:23], 1, depth)
    return pose


def staggered(depth: float) -> Points:
    pose = body([-0.029, 0.935 - 0.419 * depth, -0.018 - 0.215 * depth], sagittal(0.022 + 0.829 * depth))
    stance(pose[3:13], [-0.151, 0.08, 0], FORWARD)
    stance(pose[13:23], [0.03, 0.036, -0.149] - REAR_FOOT, REAR_FOOT, REAR_FOOT)
    for sign, side in sides(pose):
        carry(side, sign, depth)
    return pose


def add_loaded_squat(library: dict, demo: Demo, *, action: Squat) -> None:
    if action in ("plie", "sumo"):
        path = PLIE if action == "plie" else WIDE_PULL
        cycle = sample_cycle(lambda t: between_thighs(rise_and_fall(t, 0.536), path), demo.seconds)
        poses = balance_lift(cycle, demo.seconds, path.knees, load=1 / 6, support_z=0.06)
    else:
        grips: tuple[int, ...]
        if action == "uneven":
            move, grips, load = uneven, (20,), 0.1
            target, poles = [0, 0, 0.054], np.array([[-0.19, 0, 1], [0.19, 0, 1]])
        elif action == "stagger":
            move, grips, load = staggered, (10, 20), 1 / 6
            target, poles = [-0.074, 0, 0.008], np.array([FORWARD, REAR_FOOT])
        else:
            raise ValueError(f"Unknown loaded squat: {action}")
        cycle = sample_cycle(lambda t: move(rise_and_fall(t, 0.536)), demo.seconds)
        # Keep the lead foot or the loaded hand fixed through a full set.
        poses = balance_carry(cycle[:-1], demo.seconds, np.tile(target, (len(cycle) - 1, 1)), grips,
                              poles, load=load, alternating=False)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 9, 0.89, 0.092, 3.76), demo.cues,
             stops=demo.stops, surface="floor", prop="single" if action == "uneven" else "pair", pairSize="compact")
