"""Alternate a planted curl or a knee lift with a coordinated upper-body action."""

from math import cos, exp, pi, sin
from typing import Literal

import numpy as np

from kinematics import RIGHT, SHOE_AXIS, UP, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit
from momentum import center_of_mass
from steps import Step, foot, stride

Leg = Literal["march", "curl"]
Arms = Literal["open", "cross", "pull", "row", "overhead", "reach", "guard", "sweep"]


def swing(side: Points, sign: int, action: Arms, u: float) -> None:
    if action in ("open", "cross"):
        spread = 1 - u if action == "cross" else u
        angle = 1.61 * spread - 0.02
        cross = u if action == "cross" else 0
        bend = angle - 0.28 - 1.08 * cross
        vertical = sign * 0.16 * cross
        arm(side, unit([sign * sin(angle), vertical - 0.09, cos(angle)]),
            unit([sign * sin(bend), vertical + 0.045, cos(bend)]), UP)
    elif action in ("pull", "row"):
        width = 2.55 if action == "pull" else 0.42
        angle = 0.05 + 2.25 * u
        arm(side, unit([width * sign * u, -sin(angle), cos(angle)]),
            unit([sign * (-0.09 - 0.20 * u), 0.07 - 0.18 * u, 1]))
    elif action == "overhead":
        arm(side, unit([0.18 * sign, 1, 0.05]), unit([-0.37 * sign, 1, 0.14]))
    elif action in ("reach", "guard"):
        angle = 0.24 + 2.15 * u
        bend = -0.14 + 1.31 * u if action == "guard" else 0.26 + 1.63 * u
        width = (0.82 - 0.62 * u) if action == "guard" else 0.1
        arm(side, unit([width * sign + 0.31 * u, cos(angle), sin(angle)]),
            unit([-sign * (width + 0.21) + 0.16 * u, cos(bend), sin(bend)]))
    elif action == "sweep":
        sweep = 2.70 * u + 0.22
        bend = 3.993 * u - 0.26
        thumb = np.array([-sign * cos(bend) * sin(pi * u), sin(bend) * sin(pi * u), -cos(pi * u)])
        arm(side, unit([sign * sin(sweep) + 0.27 * u**3, cos(sweep), 0.27]),
            unit([sign * sin(bend) + 0.268 * u**3, cos(bend), 0.22]), thumb)
    else:
        raise ValueError(action)


def march(t: float, step: Leg, action: Arms) -> Step:
    phase = min(t, 1 - t)
    load = ease(phase, 0, 0.096)
    lift = ease(phase, 0.096, 0.50)
    u = ease(phase, 0, 0.50)
    pitch = 0.07 + (0.13 if action in ("sweep", "reach", "guard") else 0.0) * lift
    pose = body([0, 0, 0], sagittal(pitch))
    width = 0.142 if step == "curl" else 0.131
    knee_rise = 0.0
    bias = 0.095
    for sign, side in sides(pose):
        swing(side, sign, action, u)
        side[SHOE_AXIS] = RIGHT
        if sign < 0:
            foot(side, -width)
        elif step == "curl":
            bias -= 0.065 * lift
            roll = 1.77 * lift + 0.27 * sin(pi * lift)
            rise = 0.491 * lift - 0.104 * sin(pi * lift)
            travel = 0.592 * lift + 0.115 * sin(pi * lift)
            free = 1 - exp(-rise / 0.022)
            foot(side, width - 0.15 * lift * free, rise, 0.16 - travel * free, roll)
        elif step == "march":
            # The hands need room to pass under the thigh on the jack.
            if action == "sweep":
                shift, rise, knee_rise = 0.098, 0.529, 0.560
            else:
                shift, rise, knee_rise = 0.065, 0.396, 0.442
            foot(side, width - shift * lift, rise * lift, 0.16 + 0.333 * lift**1.4, 0.21 * lift)
        else:
            raise ValueError(step)

    height = march_height(pose, 0.925, knee_rise * lift)
    return Step(pose, (-width * load, height, 0.056), (-0.095, bias))


def march_height(pose: Points, pelvis: float, knee_rise: float) -> float:
    # Let the centre of mass rise with the arms and free leg. Holding its
    # height constant would bend the supporting knee as the other knee lifts.
    reference = pose.copy()
    reference[[4, 14], 1] = -0.418
    reference[14, 1] += knee_rise
    reference[[5, 6, 15, 16], 1] -= pelvis
    return pelvis + center_of_mass(reference[None])[0, 1]


def add_march(library: dict, demo: Demo, *, step: Leg, action: Arms) -> None:
    track = stride(lambda t: march(t, step, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 1.025, 0.04, 3.85), demo.cues,
             stops=demo.stops, alternating=True, surface="floor", relaxedHands=True)
