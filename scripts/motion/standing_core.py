"""Standing knee lifts with a lateral bend or contralateral shoulder turn."""

from math import cos, pi, sin

import numpy as np

from kinematics import (
    CHEST, FORWARD, HEAD, RIGHT, UP, Demo, add_clip, arm, ease, sagittal, unit,
)
from lower_body import rotation, standing_crunch
from mobility import hands_at_ears, spine
from momentum import balance_stride
from steps import Step, foot, turn_foot


def lateral(t: float, *, extended: bool) -> Step:
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.13)
    lift = ease(phase, 0.135, 0.456)
    bend = rotation(t)
    pitch = 0.054 + 0.11 * bend
    pose = spine(np.zeros(3), pitch, 0.24 * bend, pitch + 0.18 * bend)
    hands_at_ears(pose, RIGHT, sagittal(pitch + 0.18 * bend), bend, 0.27 * FORWARD - 0.29 * UP,
                  RIGHT + 0.27 * FORWARD - 2.42 * UP, working_side=1)
    roll = 0.599 * bend
    upper = [CHEST, HEAD, 7, 8, 9, 10, 12, 17, 18, 19, 20, 22]
    pose[upper] = pose[upper] @ np.array([[cos(roll), -sin(roll), 0], [sin(roll), cos(roll), 0], [0, 0, 1]])
    if extended:
        arm(pose[3:13], unit([-1, -0.1, 0.04]), unit([-1, 0.01, 0.115]), UP)
    width = 0.16
    foot(pose[3:13], -width)
    foot(pose[13:23], width + 0.055 * lift, 0.501 * lift + 0.038 * sin(pi * lift),
         0.16 + 0.264 * lift, 0.41 * lift)
    turn_foot(pose[13:23], 0.83 * lift)
    return Step(pose, (-width * shift, 1.035 - 0.016 * lift, 0.046), (-0.13 - 0.40 * lift, 0.104 + 0.27 * lift))


def open_cross(t: float) -> Step:
    pose, pressure, knees = standing_crunch(t)
    twist = rotation(t)
    arc = 0.24 + 2.38 * twist
    arm(pose[3:13], unit([-cos(arc), -0.33 - 0.31 * twist, sin(arc)]),
        unit([0.05 + 0.27 * twist, 1, 0.18 - 0.27 * twist]))
    arm(pose[13:23], unit([0.96, -0.37, 0.25 - 0.48 * twist]),
        unit([1, -0.067, 0.41 - 0.46 * twist]))
    return Step(pose, pressure, knees)


def add_crunch(library: dict, demo: Demo, *, action: str) -> None:
    poses, flex = {
        "side": (lambda t: lateral(t, extended=False), 0.24),
        "wide": (lambda t: lateral(t, extended=True), 0.24),
        "bicycle": (standing_crunch, 0.65),
        "cross": (standing_crunch, 0.65),
        "open": (open_cross, 0.65),
    }[action]
    alternating = action == "bicycle"
    times = np.linspace(0, 1, round(demo.seconds * 144), endpoint=False)
    track, path, knees = map(np.stack, zip(*(poses(t) for t in times)))
    if action in ("cross", "open"):
        # The free leg always returns to the same side. Keep a little
        # bend in the other knee as the foot touches down again.
        path[:, 1] -= 0.021 if action == "open" else 0.009
        knees[:, 0] = -0.20
    cycle = balance_stride(track, path, knees, demo.seconds, alternating=alternating)
    bends = [flex * rotation(t) for t in np.linspace(0, 1, len(cycle))]
    add_clip(library, demo.key, demo.seconds, cycle, (demo.yaw, 6, 0.98, 0.10, 3.85), demo.cues,
             stops=demo.stops, surface="floor", alternating=alternating, spineBend=bends)
