"""Single-under skipping and unloaded wrist circles with two-foot landings."""

from math import pi, sin, sqrt
from typing import Literal, NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, ELBOW, FORWARD, GRIP_AXIS, HAND, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP, WRIST,
    Demo, Points, add_clip, body, ease, joint, sagittal, sides,
)
from locomotion import RATE, Bound
from momentum import Flight, balance_jumps


class Skip(NamedTuple):
    hop: Bound
    clearance: float
    circle: float
    prop: Literal["jumpRope", "none"]


# 140 turns/min, contact fraction and speed peaks from PMC11851774, tables 2–3.
SKIPS = {
    "basic": Skip(Bound(0.43, 0.21, 1.067, 0.29), 0.082, 0.046, "jumpRope"),
    "bounce": Skip(Bound(0.47, 0.22, 1.067, 0.29), 0.090, 0.046, "jumpRope"),
    "ghost": Skip(Bound(0.50, 0.22, 1.067, 0.29), 0.070, 0.042, "none"),
    "quick": Skip(Bound(0.40, 0.20, 1.067, 0.29), 0.058, 0.037, "none"),
}


def turn(t: float) -> float:
    angle = 2 * pi * t
    return angle - 0.035 * sin(2 * angle)


def swing_arms(pose: Points, t: float, skip: Skip) -> None:
    # The wrists lead the free span. Keep the handles coaxial and the elbows
    # clear of the rotating cord by solving in the forearm's sagittal plane.
    spread = 0.166 if skip.prop == "jumpRope" else 0.145
    reach = 0.155 * FORWARD - 0.392 * UP + skip.circle * sagittal(turn(t) + 0.41)
    for sign, side in sides(pose):
        start = side[SHOULDER] + sign * (spread - 0.09) * RIGHT
        elbow = joint(start, start + reach, -FORWARD - 0.75 * UP,
                      sqrt(0.30**2 - (spread - 0.09)**2), sqrt(0.35**2 - 0.09**2))
        hand = start + reach + sign * 0.09 * RIGHT
        side[ELBOW] = elbow
        side[WRIST] = elbow + 0.8 * (hand - elbow)
        side[HAND] = hand
        side[GRIP_AXIS] = sign * RIGHT


def add_skip(library: dict, demo: Demo, *, action: str) -> None:
    skip = SKIPS[action]
    hop = skip.hop
    if demo.seconds != hop.period:
        raise ValueError("Use one turn per bounce")
    count = round(hop.period * RATE)
    release = round(count * hop.release)
    landing = count - release
    frames = []
    path = []
    for i in range(count + 1):
        t = i / count
        lift = ease(min(i, count - i), 0.28 * release, 1.22 * release)
        pose = body([0, 0, 0], sagittal(0.09 - 0.01 * lift))
        swing_arms(pose, t, skip)
        air = (i - release) / (landing - release)
        arc = sin(pi * air)**2 if 0 < air < 1 else 0
        shoe = forefoot(0.079 + 0.401 * lift - 0.12 * arc)
        toe = 0.036 + skip.clearance * arc**0.93
        for sign, side in sides(pose):
            side[TOE] = [sign * 0.062, toe, 0.16]
            side[ANKLE] = side[TOE] - shoe
            side[SHOE_AXIS] = RIGHT
        frames.append(pose)
        path.append([0, hop.altitude(t), 0.151])
    poles = np.tile([[-0.08, 0, 1], [0.08, 0, 1]], (count + 1, 1, 1))
    drive = round(release * 0.92)
    track = balance_jumps(np.stack(frames), poles, np.array(path[:-1]), 1 / RATE,
                          [Flight(release, landing, drive, drive)])
    has_rope = skip.prop == "jumpRope"
    if has_rope:
        # A direction, not an attached mass. Store it after translating the body.
        track[:, 23] = [sagittal(turn(i / count)) for i in range(count + 1)]
    view = (demo.yaw, 6, 1.10, 0.12, 4.31) if has_rope else (demo.yaw, 7, 0.96, 0.09, 3.8)
    add_clip(library, demo.key, demo.seconds, track, view, demo.cues, stops=demo.stops,
             surface="floor", prop=skip.prop, fists=not has_rope)
