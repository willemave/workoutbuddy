"""Burpees that return from a crouch or a jumping jack without a push-up."""

import json
from math import pi, sin
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.interpolate import BSpline

from floor_keyframes import floor_channels, floor_pose
from kinematics import (
    ANKLE, CHEST, ELBOW, GRIP_AXIS, HAND, HIP, KNEE, PELVIS, RIGHT, SHOE_AXIS, SHOULDER, WRIST,
    Demo, Points, add_clip, body, ease, sagittal, sides, stance, unit,
)
from locomotion import RATE, Bound, fit_bounds, jack_arms, jack_stance
from momentum import ROOT, plant_knees

HOP = Bound(0.56, 0.22, 1.068, spread_load=0.26)


def approach(half: bool) -> Points:
    """Reverse the drop to plank. Keep the airborne interval at its original speed."""
    moves = json.loads(Path(__file__).with_name("moves.json").read_text())
    spec = next(row for row in moves if row["id"] == "burpee")

    def brake(start: int, stop: int) -> Points:
        # Match the 100 Hz source at the far end, coming to rest at the near end.
        u = np.linspace(0, 1, round(2 * abs(stop - start) * RATE / 100) + 1)
        return start + (stop - start) * u**3 * (2 - u)

    finish = brake(62, 93)[::-1] if half else np.array([0])
    times = np.concatenate([brake(159, 153), np.arange(153, finish[0], -100 / RATE)[1:], finish])
    rows = floor_channels(spec, times)
    for time, row in zip(times, rows, strict=True):
        # The heels take the weight before the palms leave the floor.
        row[6] *= ease(time, 79, 94)
    return np.stack([floor_pose(spec, row) for row in rows])


def jumping_jack() -> Points:
    def frame(t: float) -> tuple[Points, Points]:
        phase = 2 * min(t, 1 - t)
        tilt = 0.24 * (1 - ease(min(phase, 1 - phase), 0, 0.35))
        pose, poles = jack_stance(t, HOP, closed=0.16, up=sagittal(tilt))
        for sign, side in sides(pose):
            jack_arms(side, sign, sin(pi * t)**2)
            # Keep the same shoe and wrist axes as the floor transfer.
            side[SHOE_AXIS] = RIGHT
            side[GRIP_AXIS] = 0
        return pose, poles

    poses, poles = zip(*(frame(t) for t in np.linspace(0, 1, round(2 * RATE * HOP.period) + 1)), strict=True)
    return fit_bounds(np.stack(poses), np.stack(poles), HOP, False)


def load_jump(rise: Points, dip: Points, t: float) -> Points:
    blend = ease(t, 0, 1)
    target = (1 - blend) * rise + blend * dip
    pose = body(target[PELVIS], unit(target[CHEST] - target[PELVIS]))
    for (_, side), (_, goal) in zip(sides(pose), sides(target), strict=True):
        stance(side, goal[ANKLE], goal[KNEE] - 0.5 * (goal[HIP] + goal[ANKLE]))
        side[SHOE_AXIS] = RIGHT
        for start, end, length in [(SHOULDER, ELBOW, 0.30), (ELBOW, WRIST, 0.28), (WRIST, HAND, 0.07)]:
            side[end] = side[start] + length * unit(goal[end] - goal[start])
    return pose


def stand_into_jack(rise: Points) -> Points:
    jack = jumping_jack()
    # Start the countermovement during the rise, without a pause at lockout.
    overlap, steps = round(0.40 * RATE), round(0.68 * RATE)
    tail = rise[-overlap - 1:]
    transition = np.stack([load_jump(tail[min(i, overlap)], jack[0], i / steps) for i in range(steps)])
    entry = np.concatenate([rise[:-len(tail)], transition])

    # Vertical and forward shifts in metres fitted to keep the pressure under
    # both shoes from heel settlement into the upward impulse of the first jump.
    offsets = np.array([
        [-0.002944, 0.010533], [-0.007741, 0.021442], [-0.011372, 0.034855],
        [-0.018407, 0.051397], [-0.032962, 0.055935], [-0.022419, 0.044715],
        [0.006973, 0.026111], [0.030000, 0.009327], [0.038436, 0.000902],
    ])
    knots = np.pad(np.linspace(0, 1, len(offsets) + 3), 3, mode="edge")
    shift = BSpline(knots, np.pad(offsets, ((3, 2), (0, 0))), 3)
    flat = entry[round(0.86 * RATE):]
    poles = flat[:, [4, 14]] - 0.5 * (flat[:, [3, 13]] + flat[:, [5, 15]])
    flat[:, ROOT, 1:] += shift(np.arange(len(flat)) / len(flat))[:, None, :]
    plant_knees(flat, poles)
    return np.concatenate([entry, jack, entry[::-1]])


def add_burpee(library: dict, demo: Demo, *, action: Literal["half", "jack"]) -> None:
    if action == "half":
        rise = approach(half=True)
        track = np.concatenate([rise, rise[-2::-1]])
        view = (demo.yaw, 14, 0.502, 0, 3.5)
    elif action == "jack":
        track = stand_into_jack(approach(half=False))
        view = (demo.yaw, 12, 0.96, 0, 4.2)
    else:
        raise ValueError("Choose a half burpee or a burpee with a jumping jack")
    seconds = (len(track) - 1) / RATE
    if demo.seconds != seconds:
        raise ValueError(f"{demo.key} needs {seconds} seconds to preserve takeoff timing")
    add_clip(library, demo.key, seconds, track, view, demo.cues, stops=demo.stops)
