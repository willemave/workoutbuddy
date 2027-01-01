"""Standing knee drives, reaches, and under-thigh claps."""

from math import cos, pi, sin

import numpy as np

from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HAND, PELVIS, RIGHT, SHOULDER, WRIST, Demo, Points,
    add_clip, arm, body, ease, joint, sagittal, sides, unit,
)
from marching import march_height
from steps import Step, foot, stride


def clap(side: Points, sign: int, phase: float, down: float, wide: bool) -> None:
    opening = 0.99 if wide else 0.30
    sweep = opening + (2.99 - opening) * down
    bend = 3.54 * down + opening * (1 - down) - 0.13
    thumb = np.array([-sign * cos(bend) * sin(pi * down), sin(bend) * sin(pi * down), -cos(pi * down)])
    upper = unit([sign * sin(sweep), cos(sweep), 0.31])
    lower = unit([sign * sin(bend), cos(bend), 0.28])
    # Let the forearms close under the thigh before bringing the palms together.
    close = ease(phase, 0.257, 0.495)
    offset = np.array([0.085 + sign * (0.0359 - 0.185), -0.509, 0.119])
    # Reach around the ribs with the far arm, outside the raised leg with the near arm.
    forward = 0.88 if sign < 0 else 0.34
    elbow = joint(np.zeros(3), offset, [sign, 0.0, forward], 0.30, 0.28)
    direction = unit(upper * (1 - close) + close * elbow / 0.30)
    forearm = unit(lower * (1 - close) + close * (offset - elbow) / 0.28)
    arm(side, direction, forearm, thumb)
    fingers = unit((1 - close) * forearm + close * np.array([0, -1, 0.20]))
    side[HAND] = side[WRIST] + 0.07 * fingers
    side[GRIP_AXIS] = unit(thumb - np.dot(thumb, fingers) * fingers)


def joined_swing(pose: Points, yaw: float, angle: float, bend: float) -> None:
    up = unit(pose[CHEST] - pose[PELVIS])
    across = cos(yaw) * RIGHT - sin(yaw) * np.cross(RIGHT, up)
    forward = np.cross(across, up)
    lower = cos(bend) * up + sin(bend) * forward
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        arm(side, cos(angle) * up + sin(angle) * forward,
            unit(lower - sign * 0.629 * across), np.cross(lower, across))
        side[HAND] = side[WRIST] + 0.07 * lower


def swing(pose: Points, action: str, phase: float, lift: float) -> None:
    down = 0.5 - 0.5 * cos(2 * pi * phase)
    angle = 0.18 + 2.51 * down
    if action == "turn":
        # Pull the hands together to the outside of the raised knee.
        joined_swing(pose, 0.67 * lift, angle, 0.02 + 1.20 * down)
        return
    for sign, side in sides(pose):
        if action in ("clap", "wide"):
            clap(side, sign, phase, down, action == "wide")
        elif action == "jack":
            sweep = 0.38 + 2.52 * down
            arm(side, unit([sign * sin(sweep), cos(sweep), 0.13]),
                unit([sign * sin(sweep - 0.48), cos(sweep - 0.48), 0.32]), FORWARD)
        elif action == "reach":
            if sign < 0:
                arm(side, unit([-0.16 + 0.44 * down, cos(angle), sin(angle)]),
                    unit([0.09 + 1.06 * down, cos(0.03 + 1.89 * down), sin(0.03 + 1.89 * down)]))
            else:
                arm(side, unit([0.35, -1, -0.21 - 0.43 * down]), unit([0.09, -1, -0.27 * down]))
        elif action in ("rear", "double", "front"):
            initial = 1.27 if action == "front" else 0.25
            sweep = initial + (2.84 - initial) * down
            bend = initial - 0.23 + (2.25 - initial) * down
            arm(side, unit([0.199 * sign + 0.35 * down, cos(sweep), sin(sweep)]),
                unit([-0.35 * sign + 0.40 * down, cos(bend), sin(bend)]))
        else:
            raise ValueError(action)


def step(t: float, action: str) -> Step:
    repeated = action == "double"
    rear = action in ("rear", "front")
    # Between pulls the same foot taps back. Only transfer weight after the pair.
    clock = min(t, 1 - t) * (2 if repeated else 1)
    phase = min(clock, 1 - clock)
    back = 1 - ease(phase, 0, 0.31) if rear or clock > 0.5 else 0
    shift = 1 if rear else ease(clock, 0, 0.105)
    under = action in ("wide", "clap")
    lift = ease(phase, 0.105, 0.403 if under else 0.465)
    pitch = 0.06 + (0.292 if under else 0.17) * lift + 0.12 * back
    pose = body([0, 0, 0], sagittal(pitch))
    swing(pose, action, phase, lift)
    width = 0.136
    foot(pose[3:13], -width)
    if under:
        foot(pose[13:23], width - 0.145 * lift, 0.561 * lift, 0.16 + 0.404 * lift**1.4, 0.20 * lift)
        bias = 0.095 - (0.12 if action == "wide" else 0.136) * lift
    else:
        backstep = 0.50 if action == "rear" else 0.33
        rise = 0.453 * lift + 0.15 * sin(pi * back)
        foot(pose[13:23], width - 0.095 * lift, rise, 0.16 + 0.31 * lift**1.4 - backstep * back,
             0.193 * lift + 0.85 * back)
        bias = 0.077 - 0.044 * lift
    knee_rise = (0.505 if under else 0.47) * lift
    height = march_height(pose, 0.918, knee_rise) - 0.063 * back
    return Step(pose, (-width * shift, height, 0.056), (-0.095, bias))


def add_drives(library: dict, demo: Demo, *, action: str) -> None:
    alternating = action not in ("rear", "front", "reach")
    cycle = stride(lambda t: step(t, action), demo.seconds, alternating=alternating)
    add_clip(library, demo.key, demo.seconds, cycle, (demo.yaw, 7, 1.025, 0.04, 3.85), demo.cues,
             stops=demo.stops, alternating=alternating, surface="floor")
