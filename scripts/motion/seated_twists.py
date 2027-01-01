"""Seated rotations with fixed hips. Each clip turns to one side and returns."""

from math import cos, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from arm_lifts import hold_short_bar
from bell_presses import hold_horns
from dynamics import forefoot
from halos import orient
from kinematics import (
    CHEST, HEAD, RIGHT, SHOE_AXIS, SHOULDER, ClipOptions, Demo, Points,
    add_clip, arm, body, ease, grip, sagittal, sample_cycle, sides, stance, unit,
)
from knee_pulls import joined_swing
from reverse_table import rolling_heel

Action = Literal["bell", "kayak", "long", "v", "rotary", "boat"]
LEAN = -0.63

# Shoulder turn, bell centre in metres, handle yaw/pitch/roll, elbow flares.
# The far elbow opens first so the bell can descend outside the thigh.
LOW_TURN = CubicSpline(np.linspace(0, 1, 6), [
    [0.000000, 0.000000, 0.526959, 0.197215, 0.000000, -0.889918, 0.000000, 0.362731, 0.362731],
    [0.279969, 0.128037, 0.509945, 0.239788, 0.221958, -0.723537, -0.077265, 0.376002, 0.289754],
    [0.532533, 0.238964, 0.458939, 0.254359, 0.404237, -0.433613, -0.114765, 0.387641, 0.297712],
    [0.732969, 0.315829, 0.373939, 0.225092, 0.524328, -0.046158, -0.139955, 0.391862, 0.240689],
    [0.861657, 0.345729, 0.254977, 0.156841, 0.551026, 0.259665, -0.254566, 0.395268, 0.078989],
    [0.906000, 0.291614, 0.103163, 0.054720, 0.327014, 0.537571, -0.367991, 0.615952, -0.143386],
])


def lower_bell(pose: Points, turn: float) -> None:
    knot = LOW_TURN(turn)
    shoulders = Rotation.from_euler("XY", [LEAN, knot[0]]).apply(RIGHT)
    across, up, front = Rotation.from_euler("YXZ", knot[4:7]).as_matrix().T
    pose[23] = knot[1:4]
    for (sign, side), flare in zip(sides(pose), knot[7:], strict=True):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * shoulders
        hand = pose[23] + 0.108 * up + 0.122 * sign * across
        forearm = cos(flare) * front - sign * sin(flare) * across
        grip(side, hand, hand - 0.35 * forearm - side[SHOULDER], up)


def seated(action: Action) -> Points:
    # The underside of the shorts rolls back as the knees straighten.
    if action == "boat":
        seat, distance, toe, lift = 0.11275, 0.659, 0.881, 0.15
    elif action in ("rotary", "v"):
        seat, distance, toe, lift = 0.1135, 0.628, 0.881, 0
    else:
        seat, distance, toe, lift = 0.122, 0.847, 1.215, 0
    up = sagittal(LEAN)
    pose = body([0, seat, 0], up)
    pose[HEAD] = pose[CHEST] + 0.05 * up + 0.168 * sagittal(-0.28)
    width = 0.147 if action == "bell" else 0.113
    height = rolling_heel(toe, 0)[0] + lift
    for sign, side in sides(pose):
        stance(side, [sign * width, height, distance], [sign * 0.035, 1, 0], forefoot(-toe))
        side[SHOE_AXIS] = RIGHT
    return pose


def twist(t: float, action: Action) -> Points:
    pose = seated(action)
    edge = 2 * min(t, 1 - t)
    if action == "bell":
        # Turn early so the loaded descent and its braking take longer.
        phase = edge + 0.8 * edge * (1 - edge)**2
        lower_bell(pose, ease(phase, 0, 1))
        return pose
    turn = ease(edge, 0, 1)
    if action in ("rotary", "boat"):
        drop = 0.26 if action == "boat" else 0.933
        joined_swing(pose, 0.77 * turn, 2.73, 1.05 + drop * turn)
        return pose
    if action == "long":
        hold_short_bar(pose, 2.806 - 0.1 * turn, 1.02 + 1.125 * turn, 0.012)
    elif action == "v":
        for sign, side in sides(pose):
            sweep, drop = (0.663, 0.28) if sign < 0 else (-0.26, 1.22)
            arm(side, unit([sign * 0.178, -1, 0.41]),
                unit([-sign * (0.42 + sweep * turn), 0.44 - drop * turn, 0.81]))
    elif action == "kayak":
        hold_horns(pose, 2.8, 1.144, 0.036)
    else:
        raise ValueError(f"Unknown seated twist: {action}")
    yaw = 0.77 if action == "kayak" else 0.915
    orient(pose, Rotation.from_euler("XY", [LEAN, yaw * turn]).as_matrix())
    if action == "v":
        pose[23] = 0
    return pose


def add_twist(library: dict, demo: Demo, *, action: Action) -> None:
    options: ClipOptions = {"relaxedHands": action == "v"}
    if action == "long":
        options["prop"] = "shortBar"
    elif action in ("bell", "kayak"):
        options["prop"] = "horns"
    frames = sample_cycle(lambda t: twist(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, frames, (demo.yaw, 22, 0.41, 0, 3.82), demo.cues,
             stops=demo.stops, surface="mat", alternating=True, **options)
