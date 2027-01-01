"""Light switches, crossed landings, and combinations with full lunges."""

from itertools import pairwise
from math import cos, exp, pi, sin
from typing import Literal, NamedTuple

import numpy as np

from dynamics import forefoot
from glute_bridges import hands_on_waist
from kinematics import (
    ANKLE, GRIP_AXIS, HAND, RIGHT, SHOE_AXIS, TOE, WRIST, Demo, Points,
    add_clip, arm, body, ease, joint, sagittal, sides, unit,
)
from locomotion import RATE, Bound, running_arms
from lower_body import guard
from momentum import Flight, balance_jumps

Switch = Literal["small", "waist", "chop", "cross"]
Pattern = Switch | Literal["lunge", "hop", "squat", "clap"]


class Landing(NamedTuple):
    width: float  # Signed half-width. The feet cross at negative widths.
    split: float  # Half the front-to-back distance. Positive leads with the right.
    contact: float
    shape: Literal["bounce", "lunge", "squat"] = "bounce"

    @property
    def half_stance(self) -> int:
        return round(self.contact * RATE / 2)


class Sequence(NamedTuple):
    flight: float
    height: float
    spread: float
    steps: tuple[Landing, ...]


WIDE = Landing(0.214, 0, 0.19)
FEET = Landing(0.121, 0, 0.23)
START = Landing(0.12, 0, 0.22)
SQUAT = Landing(0.293, 0, 0.55, "squat")

SEQUENCES: dict[Pattern, Sequence] = {
    "cross": Sequence(0.19, 1.039, 0.30, (
        WIDE, *(Landing(0.105, 0.178 * (-1)**i, 0.19) for i in range(4)),
        WIDE, Landing(-0.056, 0.172, 0.19), WIDE,
    )),
    "chop": Sequence(0.18, 1.037, 0.28, tuple(Landing(0.108, 0.193 * (-1)**i, 0.20) for i in range(5))),
    "waist": Sequence(0.18, 1.04, 0.28, (Landing(0.111, 0.23, 0.20), Landing(0.111, -0.23, 0.20))),
    "small": Sequence(0.14, 1.067, 0.32, (Landing(0.099, 0.126, 0.17), Landing(0.099, -0.126, 0.17))),
    "clap": Sequence(0.22, 1.003, 0.19, (
        Landing(0.14, -0.40, 0.69, "lunge"), Landing(0.109, 0.187, 0.22),
        Landing(0.109, -0.187, 0.22), Landing(0.14, 0.40, 0.69, "lunge"),
    )),
    "lunge": Sequence(0.21, 0.99, 0.26, (
        Landing(0.112, -0.405, 0.59, "lunge"), Landing(0.11, 0.171, 0.21),
        Landing(0.11, -0.171, 0.21), Landing(0.112, 0.405, 0.59, "lunge"),
    )),
    "hop": Sequence(0.22, 1.005, 0.27, (FEET, FEET, Landing(0.112, 0.405, 0.61, "lunge"), FEET)),
    "squat": Sequence(0.22, 1.045, 0.29, (
        START, Landing(0.112, 0.174, 0.20), Landing(0.112, -0.174, 0.20), SQUAT, SQUAT, START,
    )),
}


def swing(pose: Points, action: Switch, phase: float) -> None:
    if action == "waist":
        # Each shoulder turns over a stationary hip as the feet trade places.
        hands_on_waist(pose, follow=0.0041 * sin(2 * pi * phase) * sin(pi * phase)**2)
        return
    for sign, side in sides(pose):
        if action == "chop":
            angle = -0.39 + 3.16 * sin(phase * pi / 4)**2
            arm(side, unit([sign * 0.235, -cos(angle), sin(angle)]),
                unit([sign * 0.094, -cos(angle + 0.25), sin(angle + 0.25)]))
        elif action == "small":
            running_arms(side, sign, -sign * cos(pi * phase) * 1.1)
        else:
            open_arms = ease(phase, 4.03, 5) - ease(phase, 5, 6) + ease(phase, 6, 7)
            open_arms += 1 - ease(phase, 0, 0.97)
            drive = sign * cos(pi * phase) * (1 - open_arms)
            angle = -0.21 + 0.385 * drive
            bend = 1.38 + 0.24 * drive - 1.15 * open_arms
            arm(side, unit([sign * (0.34 + 0.46 * open_arms), -cos(angle), sin(angle)]),
                unit([sign * 0.24 * open_arms, -cos(angle + bend), sin(angle + bend)]))


def clap_below(pose: Points, down: float, lead: int, phase: float) -> None:
    pull = ease(down, 0.03, 0.575)
    clap = ease(down, 0.39, 0.991)
    for sign, side in sides(pose):
        drive = sign * cos(pi * phase)
        angle = -0.22 + 0.36 * drive
        bend = angle + 1.38 + 0.21 * drive
        wide = sign * (0.248 + 0.31 * pull)
        upper = unit([wide, -cos(angle), sin(angle)])
        lower = unit([wide, -cos(bend), sin(bend)])
        # Fold under the thigh only after both elbows clear the knee.
        offset = np.array([lead * 0.145 + sign * (0.036 - 0.185), -0.475, -0.096])
        elbow = joint(np.zeros(3), offset, [sign, -0.54, 0.12], 0.30, 0.28)
        opening = unit([sign * 0.36, -1, -0.14])
        target = unit([sign * 0.036, -1, 0.10])
        outward = unit((1 - pull) * upper + pull * opening)
        down_arm = unit((1 - pull) * lower + pull * target)
        first = unit((1 - clap) * outward + clap * elbow / 0.30)
        second = unit((1 - clap) * down_arm + clap * (offset - elbow) / 0.28)
        arm(side, first, second)
        fingers = unit((1 - clap) * second + clap * np.array([0, -1, 0.11]))
        side[HAND] = side[WRIST] + 0.07 * fingers
        side[GRIP_AXIS] = unit(np.cross(fingers, RIGHT))


def takeoff(start: Landing, end: Landing, tick: int, jump: Flight, height: float, action: Pattern,
            index: int) -> tuple[Points, list[list[float]], list[float]]:
    leave, land, drive, brake = jump
    phase = tick / (land + brake)
    rise = ease(tick, 0, drive) - ease(tick, land, land + brake)
    air = max(0, min(1, (tick - leave) / (land - leave)))
    blend = (1 - cos(pi * air)) / 2
    arc = 4 * air * (1 - air)
    width = start.width + (end.width - start.width) * blend
    split = start.split + (end.split - start.split) * blend
    loaded = start if tick < land else end
    depth = 1 - rise
    tilt = 0.076 + depth * {"lunge": 0.199, "squat": 0.586, "bounce": 0.064}[loaded.shape]
    lead = -1 if (start if start.shape == "lunge" else end).split < 0 else 1
    clap = depth if action == "clap" and loaded.shape == "lunge" else 0.0
    tilt += 0.528 * (1 - (1 - clap)**2)
    pose = body([0, 0, 0], sagittal(tilt))
    if action == "clap":
        close = max(0, 1 - tick / drive, (tick - land) / brake) if loaded.shape == "lunge" else 0
        clap_below(pose, close, lead, index + phase)
    elif action == "hop":
        guard(pose, 0.12 * rise)
    elif action == "lunge":
        for sign, side in sides(pose):
            running_arms(side, sign, sign * cos(pi * (index + phase)) * (1 + 0.46 * depth))
    elif action == "squat":
        guard(pose, 0.27 * depth)
    else:
        swing(pose, action, index + phase)
    # Blend the two contacts only in the air. A wide, flat squat rolls
    # pressure toward the heel only once the heel is close to the floor.
    deep = (1 - blend) * (start.shape == "lunge") + blend * (end.shape == "lunge")
    wide = (1 - blend) * (start.shape == "squat") + blend * (end.shape == "squat")
    forward = 0.161 - 0.136 * deep
    heel = -forefoot(0.52 * rise)[1] - 0.044
    center = forward - 0.004 + 0.048 * depth * deep - 0.093 * wide * exp(-heel / 0.007)
    pressure = [0.026 * lead * depth * deep, height, center]
    # The trailing foot pivots up in a split but stays low on a crossover
    # so the nearer knee clears the calf.
    roll = 0.14 + 0.35 * rise
    poles = []
    for sign, side in sides(pose):
        front = (1 + sign * lead) / 2
        turnout = front * deep if action == "clap" else 0
        angle = sign * (0.27 * wide + 0.119 * turnout)
        lunge = 0.55 * front * rise + (1 - front) * (1.27 - 0.14 * rise)
        tap = roll + 2.3 * max(0, -sign * split) * depth if width > 0 else roll
        pitch = tap * (1 - deep - wide) + deep * lunge + wide * 0.52 * rise
        sole = forefoot(pitch - 0.16 * arc)
        side[TOE] = [sign * width, 0.036 + 0.071 * arc**1.30, forward + sign * split]
        side[ANKLE] = side[TOE] - [sin(angle) * sole[2], sole[1], cos(angle) * sole[2]]
        side[SHOE_AXIS] = [cos(angle), 0, -sin(angle)]
        knee = (0.052 + 0.28 * (width - 0.1)) * (1 - deep - wide)
        knee += deep * (0.096 * front - 0.058) + 0.065 * turnout + wide * 0.29
        poles.append([sign * knee, 0, 1])
    return pose, poles, pressure


def add_switch(library: dict, demo: Demo, *, action: Pattern) -> None:
    flight, height, spread, steps = SEQUENCES[action]
    jumps = []
    frames = []
    for index, (start, end) in enumerate(pairwise(steps)):
        drive, brake = start.half_stance, end.half_stance
        touch = drive + round(flight * RATE)
        jump = Flight(drive, touch, drive, brake)
        base = len(frames)
        jumps.append(Flight(base + drive, base + touch, drive, brake))
        # Adjacent landings can have different braking times. Match height
        # and vertical velocity at each end of the same ballistic arc.
        last = index == len(steps) - 2
        for tick in range(touch + brake + int(last)):
            mark = start if tick <= touch else end
            hop = Bound(mark.contact + flight, flight, height, spread)
            elapsed = tick if tick <= touch else touch + brake - tick
            altitude = hop.altitude(elapsed / (hop.period * RATE))
            frames.append(takeoff(start, end, tick, jump, altitude, action, index))
    if demo.seconds != (len(frames) - 1) / RATE:
        raise ValueError(f"Switch duration must include every landing: {(len(frames) - 1) / RATE}")
    poses, poles, pressure = map(np.stack, zip(*frames))
    alternating = action != "chop"
    track = balance_jumps(poses, poles, pressure[:-1], 1 / RATE, jumps, alternating=alternating)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 0.97, 0.08, 4.05), demo.cues,
             stops=demo.stops, surface="floor", alternating=alternating, relaxedHands=action not in ("waist", "clap"))
