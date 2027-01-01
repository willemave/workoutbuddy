"""Pedalling with fixed bars or a crank-driven pair of fan bike handles."""

from math import cos, pi, sin

import numpy as np

from dynamics import forefoot
from kinematics import (
    CHEST, HEAD, RIGHT, SHOULDER, SHOE_AXIS, Demo, Points,
    add_clip, body, ease, grip, joint, sagittal, sample_cycle, sides, stance, unit,
)

HUB = np.array([0, 0.30, 0])
PIVOT = np.array([0, 0.48, 0.63])


def handle(angle: float) -> Points:
    # A 42 mm eccentric drives a 630 mm rod and a 180 mm rocker.
    # The hand on the driving leg's side moves forward on the downstroke.
    pin = HUB + 0.042 * sagittal(angle + pi / 2)
    end = joint(PIVOT, pin, [0, -1, 0], 0.18, 0.63)
    up = unit(PIVOT - end)
    return PIVOT + 0.795 * up - 0.26 * np.cross(RIGHT, up)


def ride(angle: float, fan: bool, drive: float = 0, rise: float = 0) -> Points:
    # Twice per revolution the rolling pelvis changes which side of the
    # shorts rests on the saddle. Fit both riding postures to the same pad.
    base, travel, roll = (1.0811, 0.0031, 0.23) if fan else (1.07666, 0.00448, 0.30)
    height = base + travel * (cos(2 * angle) + 0.18 * sin(2 * angle) - roll * sin(4 * angle))
    across = unit([1, 0.029 * cos(angle - 0.377), 0.011 * sin(angle)])
    # Leaning into a harder stroke rolls the shorts forward on the pad.
    height -= 0.0008 * drive * (1 - cos(2 * angle) + 0.27 * sin(4 * angle))
    height += 0.044 * rise
    lean = 0.30 + 0.085 * drive + 0.07 * rise if fan else 0.56
    pose = body([0, height, -0.185 + 0.131 * rise], sagittal(lean), across)
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(lean * 0.3)

    for sign, side in sides(pose):
        phase = angle if sign > 0 else angle + pi
        # Foot pitch lags the downstroke. Keep the metatarsals over a
        # 170 mm crank and reach peak knee extension just before bottom.
        pitch = 0.45 - 0.273 * cos(phase - 0.61 * pi) - 0.022 * cos(2 * (phase - 0.86 * pi))
        pitch += (0.17 - 0.11 * cos(phase)) * rise
        pedal = HUB + [sign * 0.131, 0, 0] + 0.17 * sagittal(phase)
        ball = pedal + 0.049 * sagittal(pitch) + 0.03 * sagittal(pitch + pi / 2)
        foot = forefoot(pitch)
        stance(side, ball - foot, [sign * 0.05, 0.3, 1], foot)
        side[SHOE_AXIS] = RIGHT
        if fan:
            side[SHOULDER, 2] -= 0.044 * cos(phase)
            grip(side, handle(phase) + [sign * 0.246, 0, 0], [sign * 0.5, -1, -0.5], -sign * RIGHT)
        else:
            grip(side, [sign * 0.225, 1.135, 0.565], [sign * 0.37, -1, -0.3], -sign * RIGHT)
    return pose



def add_bikes(library: dict) -> None:
    # Seated timing from 2,659 cycles in doi:10.5281/zenodo.10668611.
    # Check joint motion against stationary riding (doi:10.1186/s12891-021-04905-2).
    angles = np.linspace(0, 2 * pi, 161)
    view = (67, 9, 0.9, 0.14, 3.95)
    add_clip(library, "cycling", 0.8, [ride(a, False) for a in angles], view,
             ["Pedal in smooth circles", "Relax the elbows", "Keep a slight knee bend", "Stay seated"],
             surface="bike")
    add_clip(library, "air-bike-ride", 1.1, [ride(a, True) for a in angles], view,
             ["Relax your shoulders", "Keep your wrists straight", "Push and pull at an easy pace", "Keep a slight knee bend"],
             surface="airBike")


def add_fan(library: dict, demo: Demo, *, action: str) -> None:
    # The demo shows a change in effort within a few revolutions. The
    # workout timer controls the actual work and recovery intervals.
    turns, contrast, effort = {
        "roll": (1, 0, 0),
        "sprint": (1, 0, 1),
        "power": (5, 0.31, 1),
        "interval": (5, 0.23, 0.62),
        "tabata": (6, 0.28, 0.90),
        "rise": (6, 0.18, 0.65),
    }[action]

    def stroke(t: float) -> Points:
        # Integrate the cadence, so the pedals keep turning through recovery.
        turn = 2 * pi * t
        angle = turns * (turn - contrast * sin(turn))
        drive = effort * (1 - cos(turn)) / 2 if contrast else effort
        rise = ease(min(t, 1 - t), 0.14, 0.28) if action == "rise" else 0
        # Accelerate through each downstroke, coast through the top.
        # www.uni-konstanz.de/mmsp/pubsys/publishedFiles/QuDaSa15.pdf
        angle += (0.03 + 0.01 * rise) * (cos(2 * angle - 0.32) - cos(0.32))
        return ride(angle, True, drive, rise)

    add_clip(library, demo.key, demo.seconds, sample_cycle(stroke, demo.seconds),
             (demo.yaw, 9, 0.9, 0.14, 3.95), demo.cues, surface="airBike", stops=demo.stops)
