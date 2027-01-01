"""Running drills in place, from a grounded jog to a sprint."""

from math import cos, exp, pi, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    CHEST, RIGHT, SHOE_AXIS, SHOULDER, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit,
)
from locomotion import RATE, Bound, fit_bounds, plant
from momentum import balance_stride
from strikes import fist


class Jog(NamedTuple):
    lean: float
    hip_turn: float
    shoulder_turn: float
    arm_swing: float
    width: float
    lift: float
    reach: float
    sweep: float


EASY = Jog(0.116, 0.027, 0.060, 0.17, 0.082, 0.047, -0.010, 0)
SPRING = Jog(0.057, 0.047, 0.083, 0.273, 0.084, 0.128, 0.067, 0.036)
KNEES = Jog(0.093, 0.049, 0.124, 0.53, 0.100, 0.335, 0.224, 0.050)
RUN = Jog(0.103, 0.046, 0.120, 0.44, 0.090, 0.236, 0.143, 0.037)
SPRINT = Jog(0.123, 0.060, 0.161, 0.545, 0.092, 0.185, 0.089, 0.050)
HEELS = Jog(0.112, 0.026, 0.082, 0.27, 0.096, 0.413, -0.371, 0)


class Drill(NamedTuple):
    style: Jog
    contact: float
    height: float
    punch: bool = False


DRILLS = {
    "run": Drill(RUN, 0.25, 1.085),
    "sprint": Drill(SPRINT, 0.18, 1.075),
    "knees": Drill(KNEES, 0.20, 1.097),
    "heels": Drill(HEELS, 0.25, 1.103),
    "punch": Drill(RUN._replace(shoulder_turn=0.07), 0.26, 1.099, punch=True),
    "knee_punch": Drill(KNEES, 0.24, 1.104, punch=True),
}


def runner(t: float, style: Jog, *, punch: bool = False) -> Points:
    swing = cos(pi * (t + 0.04))
    pelvis = unit([1, 0.029 * cos(pi * (t + 0.09)), style.hip_turn * swing])
    pose = body([0, 0, 0], sagittal(style.lean), pelvis)
    shoulders = unit([1, 0, -style.shoulder_turn * cos(pi * t)])
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * shoulders
        if punch:
            extension = (0.5 - 0.5 * sign * cos(pi * t))**2
            fist(side, sign, pose[CHEST], extension, unit([-sign * 0.14, 0.037, 1]))
            continue
        drive = -sign * swing
        upper = -0.303 + style.arm_swing * drive
        lower = upper + 1.64 + drive * 0.079
        spread = 0.21 if style == KNEES else 0.15
        arm(side, unit([sign * spread, -cos(upper), sin(upper)]),
            unit([-sign * (0.168 + 0.147 * drive), -cos(lower), sin(lower)]))

    return pose


def step(t: float, style: Jog, release: float) -> tuple[Points, Points]:
    pose = runner(t, style)
    feet = []
    for sign, _ in sides(pose):
        phase = t if sign < 0 else 1 - t
        lift = (1 - cos(pi * max(0, phase - release) / (1 - release))) / 2
        travel = sign * sin(pi * t)
        roll = (1 - cos(pi * min(1, phase / 0.57))) / 2
        forward = 0.16 + (style.reach + style.sweep * travel) * lift
        toe = np.array([sign * style.width, 0.036 + style.lift * lift, forward])
        pitch = 0.039 + 0.33 * roll - 0.071 * travel - 0.053 * lift
        feet.append((toe, forefoot(pitch), np.array([sign * 0.05, 0, 1])))
    return plant(pose, feet)


def drill_step(t: float, drill: Drill, release: float) -> tuple[Points, Points]:
    style = drill.style
    pose = runner(t, style, punch=drill.punch)
    feet = []
    for sign, side in sides(pose):
        phase = t if sign < 0 else 1 - t
        u = max(0, phase - release) / (1 - release)
        roll = (1 - cos(pi * min(phase / 0.41, 1))) / 2
        if style == HEELS:
            # The sole rotates past vertical as the heel approaches the seat.
            lift = (1 - cos(pi * u)) / 2
            pitch = 0.288 + 0.301 * roll + 1.36 * lift
            forward = style.reach * lift - 0.101 * sin(pi * lift)
        else:
            u += 0.77 * u * (1 - u)
            lift = u**2 * (3 - 2 * u)
            pitch = 0.25 + 0.30 * roll - 0.091 * lift
            travel = style.reach + style.sweep * sign * sin(pi * t)
            forward = travel * lift + 0.087 * sin(pi * lift)
        # Delay horizontal travel until the sole has cleared the floor.
        rise = style.lift * lift
        toe = [sign * style.width, 0.036 + rise, 0.16 + forward * (1 - exp(-rise / 0.011))]
        side[SHOE_AXIS] = RIGHT
        feet.append((np.array(toe), forefoot(pitch), np.array([sign * 0.05, 0, 1])))
    return plant(pose, feet)


def add_run(library: dict, demo: Demo, *, stride: str) -> None:
    drill = DRILLS[stride]
    steps = round(demo.seconds * RATE)
    flight = (steps - round(drill.contact * RATE)) / RATE
    if demo.seconds != steps / RATE or not 0.04 <= flight <= 0.14:
        raise ValueError("Choose a running step on a 5 ms boundary with 40–140 ms in flight")
    bound = Bound(demo.seconds, flight, drill.height, 0.25)
    times = np.linspace(0, 1, steps + 1)
    poses, poles = map(np.stack, zip(*(drill_step(t, drill, bound.release) for t in times), strict=True))
    track = fit_bounds(poses, poles, bound, alternating=True)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 0.90, 0.04, 3.62), demo.cues,
             stops=demo.stops, alternating=True, surface="floor", relaxedHands=not drill.punch, fists=drill.punch)


def add_jogs(library: dict) -> None:
    # Self-paced in-place measurements (doi:10.1186/s13102-026-02126-5,
    # tables 2–3). Transfer pressure while both forefeet are still down.
    seconds = 0.35
    release = 0.54
    t = np.linspace(0, 1, round(RATE * seconds), endpoint=False)
    poses = np.stack([step(q, EASY, release)[0] for q in t])
    lateral = [EASY.width * (2 * ease(q, 1 - release, release) - 1) for q in t]
    height = 1.0204 + 0.004 * np.cos(2 * pi * t) + 0.014 * np.sin(2 * pi * t)
    forward = 0.162 - 0.026 * np.exp(-(np.minimum(t, 1 - t) / 0.145) ** 2)
    track = balance_stride(poses, np.column_stack([lateral, height, forward]), np.array([-0.15, 0.15]), seconds)
    add_clip(library, "jog", seconds, track, (49, 7, 0.9, 0.054, 3.65),
             ["Step lightly in place", "Rise on the forefoot", "Swing the arms gently", "Land under the hips"],
             alternating=True, surface="floor", relaxedHands=True)

    hop = Bound(0.335, 0.085, 1.041, 0.251)
    times = np.linspace(0, 1, round(RATE * hop.period) + 1)
    poses, poles = map(np.stack, zip(*(step(q, SPRING, hop.release) for q in times), strict=True))
    track = fit_bounds(poses, poles, hop, alternating=True)
    add_clip(library, "jog-in-place", hop.period, track, (49, 7, 0.9, 0.054, 3.65),
             ["Drive the opposite arm", "Push off the forefoot", "Keep a short flight", "Land under the hips"],
             alternating=True, surface="floor", relaxedHands=True)
