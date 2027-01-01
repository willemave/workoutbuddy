"""Medicine ball passes and two-handed supports from a high plank."""

from math import acos, cos, pi, sin, sqrt
from typing import Literal

import numpy as np

from climbers import drive_leg
from dynamics import forefoot
from floor_work import brace_on_toes
from kinematics import (
    ANKLE, FORWARD, GRIP_AXIS, PALM, RIGHT, SHOE_AXIS, SOLE, TOE, UP, Demo, Points, add_clip,
    body, ease, reach, sagittal, sample_cycle, sides, unit,
)
from medicine_ball import GRIP, PALM_OFFSET
from planks import supported


RADIUS = 0.115


def cup(side: Points, sign: int, center: Points, tilt: float, forward: Points = FORWARD) -> Points:
    # Contact is 7.5 mm behind the palm joint. Turn around the ball as it rolls.
    up = np.cross(forward, RIGHT)
    normal = sin(tilt) * RIGHT + cos(tilt) * up
    axis = sign * (sin(tilt) * up - cos(tilt) * RIGHT)
    side[GRIP_AXIS] = axis
    return center - 0.0625 * forward + GRIP * normal + PALM_OFFSET * axis


def roll(t: float) -> Points:
    u = min(t, 1 - t)
    shift = -0.022 * ease(u, 0, 0.165)
    height = 0.047 + sqrt(0.577**2 - (0.044 - shift)**2)
    pose = supported(shift, height, 0.572, 0.196)
    # The ball coasts between hands. Integrate a smooth deceleration into the palm.
    start, end = 0.229, 0.434
    distance = 0.213
    speed = 2 * distance / (start + end)
    f = min(1, max(0, (u - start) / (end - start)))
    x = speed * (min(u, end) - (end - start) * f**4 * (2.5 - 3 * f + f**2))
    center = np.array([x, RADIUS, 0.89])
    pose[23] = center
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([sign * 0.208, 0.03675, -0.675]))
        wrist = np.array([sign * 0.141, 0.047, 0.572])
        active = u if sign > 0 else 0
        rise = ease(active, 0.051, 0.161)
        lift = ease(active, 0.094, 0.208)
        tilt = ease(active, 0.138, start) * ((x - distance) / RADIUS + 0.313)
        target = cup(side, sign, center, tilt)
        # Clear the near edge with the fingertips before the palm descends.
        arc = 0.215 * (rise - lift) + 0.057 * (rise - ease(active, 0.146, start))
        wrist += lift * (target - wrist) + arc * UP
        hand = (1 - rise) * unit(PALM) + rise * FORWARD
        reach(side, wrist, [sign * 0.49, -0.41 * lift, -1], hand)
    return pose


def knee_drive(side: Points, drive: float) -> None:
    plant = side[TOE].copy()
    drive_leg(side, drive, "center")
    if drive < 0.21:
        # Rise vertically off the toe before rolling the foot under the shin.
        toe_off = plant - side[ANKLE]
        toe_off[1] = -sqrt(SOLE @ SOLE - toe_off[0]**2 - toe_off[2]**2)
        roll_in = ease(drive, 0, 0.21)
        foot = unit((1 - roll_in) * toe_off + roll_in * (side[TOE] - side[ANKLE]))
        side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * foot
        axis = RIGHT + roll_in * (side[SHOE_AXIS] - RIGHT)
        side[SHOE_AXIS] = unit(axis - (axis @ foot) * foot)


def support(t: float, *, climb: bool) -> Points:
    depth = 0 if climb else ease(t, 0, 0.474) - ease(t, 0.539, 1)
    phase = min(t, 1 - t)
    drive = sin(pi * max(0, phase - 0.057) / 0.886)**2 if climb else 0
    # Transfer over the supporting toe before the opposite leg moves. Odd harmonics
    # carry the hips smoothly through the exchange into the mirrored step.
    a = pi * phase
    shift = -0.0356 * sin(a) - 0.0065 * sin(3 * a) + 0.0005 * sin(5 * a) if climb else 0
    height = 0.773 - 0.379 * depth - 0.016 * drive
    toe = np.array([0, 0.03665, -0.726])
    ankle = toe - forefoot(0.80 + 0.52 * depth)
    spine = sagittal(acos((height - ankle[1]) / 1.38))
    pose = body(ankle + 0.86 * spine + shift * RIGHT, spine)
    center = np.array([0, RADIUS, 0.508])
    pose[23] = center
    for sign, side in sides(pose):
        brace_on_toes(side, toe + sign * 0.105 * RIGHT)
        if sign > 0 and drive > 0:
            knee_drive(side, drive)
        wrist = cup(side, sign, center, sign * 0.825)
        reach(side, wrist, [sign * (0.64 + 0.30 * depth), 0.17 * depth, -1], FORWARD)
    return pose


def add_ball_plank(library: dict, demo: Demo, *, action: Literal["roll", "push", "climb"]) -> None:
    if action == "roll":
        poses = sample_cycle(roll, demo.seconds)
    elif action in ("push", "climb"):
        poses = sample_cycle(lambda t: support(t, climb=action == "climb"), demo.seconds)
    else:
        raise ValueError(f"Unknown ball plank: {action}")
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 16, 0.38, 0.085, 3.22),
             demo.cues, stops=demo.stops, alternating=action != "push",
             prop="rollingBall" if action == "roll" else "medicineBall", matOffset=0.06)
