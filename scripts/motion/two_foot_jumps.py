"""Two-foot hops that change direction or spread into a star in flight."""

from math import cos, exp, pi, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, RIGHT, SHOE_AXIS, TOE, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit,
)
from locomotion import RATE, Bound, jack_arms
from momentum import Flight, balance_jumps
from wide_stance import clasp


class Jump(NamedTuple):
    bound: Bound
    half_travel: float
    half_width: float
    lean: float
    clearance: float
    spread: float = 0


JUMPS = {
    "side": Jump(Bound(0.42, 0.2, 1.063, 0.25), 0.130, 0.086, 0.201, 0.044),
    "ski": Jump(Bound(0.55, 0.23, 1.048, 0.35), 0.195, 0.083, 0.455, 0.057),
    "swing": Jump(Bound(0.89, 0.29, 1.048, 0.66), 0.236, 0.104, 0.831, 0.076),
    "bent": Jump(Bound(0.76, 0.32, 1.073, 0.48), 0, 0.111, 0.611, 0.126, 0.231),
    "star": Jump(Bound(0.96, 0.36, 1.068, 0.463), 0, 0.117, 0.922, 0.166, 0.284),
}


def drive_arms(pose: Points, action: str, lift: float) -> None:
    if action == "side":
        clasp(pose)
        return
    for sign, side in sides(pose):
        if action == "bent":
            jack_arms(side, sign, 0.013 + 0.87 * lift)
        elif action == "star":
            upper = 0.154 + 2.184 * lift
            lower = upper - 0.18
            arm(side, unit([sign * sin(upper), -cos(upper), 0.319 - 0.187 * lift]),
                unit([sign * sin(lower), -cos(lower), 0.182 - 0.06 * lift]),
                np.array([sign * cos(lower), sin(lower), 0.23]))
        elif action == "ski":
            upper = -0.49 + 0.97 * lift
            arm(side, unit([sign * 0.46, -cos(upper), sin(upper)]),
                unit([sign * 0.17, -cos(upper + 0.49), sin(upper + 0.49)]))
        else:
            upper = -1.078 + 3.254 * lift
            lower = upper + 0.461 + 0.233 * lift
            arm(side, unit([sign * 0.458, -cos(upper), sin(upper)]),
                unit([sign * 0.235, -cos(lower), sin(lower)]))


def add_two_foot_jump(library: dict, demo: Demo, *, action: str) -> None:
    jump = JUMPS[action]
    hop = jump.bound
    if demo.seconds != hop.period:
        raise ValueError("Jump duration must match takeoff and landing")
    count = round(RATE * hop.period)
    release = round(count * hop.release)
    landing = count - release
    lateral = jump.half_travel > 0
    frames = []
    poles = []
    path = []
    for i in range(count + 1):
        t = i / count
        rise = ease(min(i, count - i), 0, release)
        pitch = jump.lean * (1 - rise) + 0.042 * rise
        tilt = 0.156 * cos(pi * t) if lateral else 0
        pose = body([0, 0, 0], unit(sagittal(pitch) + tilt * RIGHT))
        drive_arms(pose, action, sin(pi * t)**2)

        # Both toes leave the ground before they move apart or across.
        air = (i - release) / (landing - release)
        arc = sin(pi * air)**2 if 0 < air < 1 else 0
        sole = forefoot(0.467 * rise - 0.18 * arc)
        travel = jump.half_travel * (2 * ease(i, release, landing) - 1)
        width = jump.half_width + jump.spread * arc
        toe_height = 0.036 + jump.clearance * arc**0.83
        for sign, side in sides(pose):
            side[TOE] = [travel + sign * width, toe_height, 0.16]
            side[ANKLE] = side[TOE] - sole
            side[SHOE_AXIS] = RIGHT
        frames.append(pose)
        knee = 0.07 if lateral else 0.07 + 0.32 * arc
        poles.append([[-knee, 0, 1], [knee, 0, 1]])
        # Pressure follows the midpoint between the two shoes as the heels rise.
        heel = toe_height - sole[1] - 0.08
        path.append([travel, hop.altitude(t), 0.156 - 0.09 * exp(-heel / 0.007)])

    drive = round(release * (0.782 if action in ("swing", "star") else 0.918))
    flight = Flight(release, landing, drive, drive)
    track = balance_jumps(np.stack(frames), np.array(poles), np.array(path[:-1]), 1 / RATE,
                          [flight], alternating=lateral)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 8, 0.96, 0, 4), demo.cues,
             stops=demo.stops, surface="floor", alternating=lateral, relaxedHands=True)
