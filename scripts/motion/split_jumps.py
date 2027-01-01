"""Jump from two feet in a split stance, with or without a midair exchange."""

from math import cos, pi, sin
from typing import Literal, NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, RIGHT, SHOE_AXIS, TOE, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit,
)
from locomotion import RATE, Bound, running_arms
from lower_body import guard
from momentum import Flight, balance_jumps


Swing = Literal["fixed", "guard", "reach"] | float


class Split(NamedTuple):
    length: float
    flight: float
    height: float
    spread: float
    swing: Swing


# Horizontal toe separation, flight time, launch height and distribution of
# impulse across stance. The split jump uses a shorter, shallower plant.
EXCHANGES = {
    "rhythm": Split(0.716, 0.22, 1.024, 0.26, 0.53),
    "compact": Split(0.572, 0.18, 1.039, 0.35, 0.29),
    "fixed": Split(0.86, 0.24, 0.989, 0.29, "fixed"),
    "drive": Split(0.875, 0.27, 1.002, 0.25, 1.67),
    "guard": Split(0.89, 0.27, 1.01, 0.26, "guard"),
    "quick": Split(0.62, 0.195, 1.031, 0.23, 0.75),
    "scissor": Split(0.81, 0.23, 1.009, 0.22, 1.20),
    "reach": Split(0.861, 0.26, 1.009, 0.454, "reach"),
}


def arms(pose: Points, action: Swing, t: float) -> None:
    rise = sin(pi * t)**2
    if action == "guard":
        guard(pose, 0.08 * rise)
        return
    for sign, side in sides(pose):
        drive = sign * cos(pi * t)
        if action == "fixed":
            running_arms(side, sign, sign * (1.25 - 2.3 * rise))
        elif action == "reach":
            # Unfold the lead forearm on takeoff, then bring the other
            # hand up as the opposite knee drops toward the floor.
            phase = t if sign > 0 else 1 - t
            tap = ease(phase, 0, 0.248) - ease(phase, 0.23, 0.72)
            angle = 0.32 - 1.03 * ease(phase, 0.24, 0.89) + 0.987 * tap
            bend = 1.68 - 1.23 * ease(phase, 0, 0.286) - 0.19 * tap
            arm(side, unit([sign * 0.23, -cos(angle), sin(angle)]), -sagittal(-angle - bend))
        else:
            running_arms(side, sign, drive * action)


def add_exchange(library: dict, demo: Demo, *, action: str) -> None:
    split = EXCHANGES[action]
    switch = split.swing != "fixed"
    count = round(demo.seconds * RATE)
    leave = round((count - split.flight * RATE) / 2)
    touch = count - leave
    if leave <= 0 or count / RATE != demo.seconds or (touch - leave) / RATE != split.flight:
        raise ValueError("A split jump needs equal plants on both sides of the flight")
    jump = Bound(demo.seconds, split.flight, split.height, split.spread)
    frames = []
    pressure = []
    poles = []
    for i in range(count + 1):
        t = i / count
        air = max(0, min(1, (i - leave) / (touch - leave)))
        lift = (4 * air * (1 - air))**1.4
        change = cos(pi * air) if switch else 1
        # The lead heel rolls up into takeoff. The trailing heel stays off the floor.
        heel = ease(min(i, count - i), 0, leave)
        pose = body([0, 0, 0], sagittal(0.265 - 0.158 * sin(pi * t)**2))
        arms(pose, split.swing, t)
        knees = []
        for sign, side in sides(pose):
            lead = -sign * change
            front = 0.5 + 0.5 * lead
            pitch = 0.55 * front * heel + (1 - front) * (1.27 - 0.14 * heel) - 0.22 * lift
            side[TOE] = [sign * 0.112, 0.036 + 0.071 * lift, 0.025 + split.length * lead / 2]
            side[ANKLE] = side[TOE] - forefoot(pitch)
            side[SHOE_AXIS] = RIGHT
            knees.append([sign * (0.096 * front - 0.058), 0, 1])
        poles.append(knees)
        frames.append(pose)
        pressure.append([-0.026 * change * (1 - heel), jump.altitude(t), 0.025 + 0.044 * (1 - heel)])
    flight = Flight(leave, touch, leave, leave)
    track = balance_jumps(np.stack(frames), np.array(poles), np.array(pressure[:-1]), 1 / RATE, [flight], alternating=switch)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 0.93, 0, 4), demo.cues,
             stops=demo.stops, surface="floor", alternating=switch, relaxedHands=True)
