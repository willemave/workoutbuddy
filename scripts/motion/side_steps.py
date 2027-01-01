"""Transfer weight through a side step while the arms open, reach or punch."""

from math import cos, pi, sin
from typing import Literal

from arm_sweeps import cross_arms
from kinematics import (
    CHEST, ELBOW, FORWARD, RIGHT, SHOULDER, UP, WRIST, Demo, Points, add_clip,
    arm, body, ease, sagittal, sides, unit,
)
from locomotion import jack_arms
from marching import march_height
from steps import Step, foot, lateral_step, stride, turn_foot
from turning_drives import arms as turning_arms

Swing = Literal["fly", "drop", "cross", "low", "punch"]


def knee_step(t: float, *, crunch: bool) -> Step:
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.142)
    lift = ease(phase, 0.146, 0.475)
    rise = ease(phase, 0.02, 0.411)
    pitch = 0.083 + 0.271 * lift if crunch else 0.428 - 0.376 * rise
    width = 0.248 if crunch else 0.29
    pose = body([0, 0, 0], sagittal(pitch))
    if crunch:
        turning_arms(pose, "elbow", lift)
        # Lower the free arm from the shared guard so the mirrored rep joins smoothly.
        free = pose[13:23]
        upper = unit(free[ELBOW] - free[SHOULDER])
        lower = unit(free[WRIST] - free[ELBOW])
        arm(free, unit((1 - rise) * upper + rise * unit([0.57, -1.44, -0.54])),
            unit((1 - rise) * lower + rise * unit([0.38, -0.75, 0.18]) + 0.48 * sin(pi * rise) * FORWARD))
    else:
        for sign, side in sides(pose):
            if sign < 0:
                angle = 0.34 + 1.977 * rise
                arm(side, unit([-0.19 - 0.274 * rise, -cos(angle), sin(angle)]),
                    unit([0.292 - 0.143 * rise, 1, 0.625 - 0.581 * rise]))
            else:
                angle = 2.47 - 2.44 * rise
                arm(side, unit([0.211 + 0.68 * rise, -1, 0.32 - 0.72 * rise]),
                    unit([-0.271 + 0.854 * rise, -cos(angle), sin(angle)]))
    foot(pose[3:13], -width)
    turn_foot(pose[3:13], -0.16)
    sweep = lift**1.2
    placement, clearance = (0.134, 0.522) if crunch else (0.18, 0.457)
    foot(pose[13:23], width - (2 * width - placement) * sweep, clearance * lift + 0.043 * sin(pi * lift),
         0.16 + 0.338 * sweep - 0.044 * sin(pi * lift), 0.22 * lift)
    turn_foot(pose[13:23], 0.16 * (1 - lift))
    pelvis = 0.859 + 0.06 * rise if crunch else 0.678 + 0.236 * rise
    height = march_height(pose, pelvis, 0.441 * lift)
    return Step(pose, (-width * shift, height, 0.051), (-0.16, 0.16 - 0.141 * lift))


def punch(pose: Points, phase: float) -> None:
    yaw = 0.457 * (ease(phase, 0.605, 0.959) - 1 + ease(phase, 0.04, 0.395))
    across = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    forward = sin(yaw) * RIGHT + cos(yaw) * FORWARD
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        hit = ease(phase, 0.657, 0.969) if sign < 0 else 1 - ease(phase, 0.031, 0.343)
        upper = 0.35 + 1.117 * hit
        lower = 2.648 - 0.947 * hit
        arm(side, unit(0.125 * sign * across - cos(upper) * UP + sin(upper) * forward),
            unit(-0.247 * sign * across - cos(lower) * UP + sin(lower) * forward))


def follow(t: float, action: Swing) -> Step:
    pose, (x, y, z), knees = lateral_step(t, "short" if action == "drop" else "touch")
    spread = sin(pi * t)**2
    if action == "cross":
        cross_arms(pose, cos(pi * t)**3)
    elif action == "punch":
        punch(pose, t)
    elif action == "drop":
        for sign, side in sides(pose):
            jack_arms(side, sign, spread)
        y = 0.86 + 0.181 * spread
    elif action == "fly":
        angle = -0.401 + 1.79 * spread
        for sign, side in sides(pose):
            arm(side, unit([sign * sin(angle), -0.214, cos(angle)]),
                unit([-sign * 0.033, 1, 0.091]), unit([sign * cos(angle), 0, -sin(angle)]))
    elif action == "low":
        angle = -0.23 + 1.67 * spread
        for sign, side in sides(pose):
            high = 0.282 * sign * cos(pi * t)
            arm(side, unit([sign * sin(angle), -0.98 + high, cos(angle)]),
                unit([sign * sin(angle - 0.644), -0.19 + high, cos(angle - 0.644)]), UP)
    else:
        raise ValueError(f"Unknown side step: {action}")
    return Step(pose, (x, y, z), knees)


def add_side_step(library: dict, demo: Demo, *, action: Literal["reach", "crunch"] | Swing) -> None:
    alternating = action != "reach"
    if action in ("reach", "crunch"):
        track = stride(lambda t: knee_step(t, crunch=action == "crunch"), demo.seconds, alternating=alternating)
    else:
        track = stride(lambda t: follow(t, action), demo.seconds)
    view = (demo.yaw, 9, 1.027, 0.076, 4.14) if action in ("drop", "reach") else (demo.yaw, 9, 0.911, 0.08, 4.27)
    add_clip(library, demo.key, demo.seconds, track, view, demo.cues, stops=demo.stops,
             alternating=alternating, surface="floor", relaxedHands=action != "punch", fists=action == "punch")
