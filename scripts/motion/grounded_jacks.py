"""Alternating jack steps and leg lifts with a continuous support foot."""

from math import cos, pi, sin

import numpy as np

from hops import open_arms, power_arms
from kinematics import (
    ELBOW, FORWARD, HIP, RIGHT, SHOULDER, WRIST, ClipOptions, Demo, add_clip, arm, body, ease, reflect, sagittal,
    sides, unit,
)
from locomotion import jack_arms
from lower_body import chest_hold, guard
from marching import march_height
from mobility import spine
from standing_targets import WIDTH, Lift, cycle, raised_leg
from steps import Step, StraightStep, foot, lateral_tap, straight_steps, stride, turn_foot


def wide_step(t: float, action: str) -> StraightStep:
    phase = min(t, 1 - t)
    tap = action == "tap"
    width = 0.206
    spread, bend, drop = (0.452, 0.56, 0.307)
    if tap:
        spread, bend, drop = (0.364, 0, 0)
    elif action == "power":
        spread, bend, drop = (0.438, 0.452, 0.257)
    shift = ease(phase, 0, 0.088)
    plant = 0.388 if tap else 0.273
    settle = ease(phase, plant, plant + 0.081)
    apex = (0.088 + plant) / 2
    swing = ease(phase, 0.088, apex) - ease(phase, apex, plant)
    place = ease(phase, 0.106, plant - 0.018)
    lift = sin(pi * phase)**2
    depth = ease(phase, 0.096, 0.5)
    pitch = 0.07 + bend * depth
    pose = spine(np.zeros(3), pitch, 0, pitch * 0.57)
    for sign, side in sides(pose):
        if action == "deep":
            jack_arms(side, sign, lift)
        else:
            power_arms(side, sign, lift)
        moving = sign > 0
        travel = (spread - width) * place if moving else 0
        air = swing if moving else 0
        foot(side, sign * width / 2 + travel, 0.052 * air, 0.16 - 0.01 * air, 0.122 * air)
        turn_foot(side, sign * (0.143 + 0.13 * place * moving))
    pressure = -0.095 * shift + (spread / 2 + 0.032) * settle
    height = 0.997 + (0.021 if tap else 0.05) * lift - drop * depth
    return pose, (pressure, height, 0.063)


def double(t: float) -> StraightStep:
    # Start on the first open position so the four coaching stops show
    # different parts of the combination.
    phase = t + 0.115
    if 0.46 <= phase < 1:
        return wide_step((phase - 0.46) / 0.54, "drop")
    if phase < 0.23:
        return wide_step(phase / 0.23, "tap")
    # The next repetition starts on the other side.
    phase -= 1 if phase >= 1 else 0.23
    pose, (x, y, z) = wide_step(phase / 0.23, "tap")
    return reflect(pose[None])[0], (-x, y, z)


def low(t: float) -> StraightStep:
    phase = min(t, 1 - t)
    width = 0.114
    spread = 0.243
    pose = spine(np.zeros(3), 0.555, 0, 0.293)
    chest_hold(pose)
    for sign, side in sides(pose):
        clock = phase if sign > 0 else phase - 0.214
        lift = ease(clock, 0.049, 0.121) - ease(clock, 0.121, 0.193)
        turn = ease(clock, 0.067, 0.178)
        x = width + (spread - width) * turn
        foot(side, sign * x, 0.05 * lift, 0.16 - 0.016 * lift, 0.15 * lift)
        turn_foot(side, sign * (0.126 + 0.19 * turn))
    pressure = -0.105 * ease(phase, 0, 0.048) + 0.327 * ease(phase, 0.194, 0.263)
    pressure -= 0.288 * ease(phase, 0.403, 0.464)
    return pose, (pressure, 0.784 + 0.018 * sin(4 * pi * phase)**2, 0.059)


def knee_or_tap(t: float, action: str) -> StraightStep:
    phase = min(t, 1 - t)
    lift = ease(phase, 0.116, 0.462)
    rise = sin(pi * t)**2
    knee = action == "knee"
    width = 0.228 if knee else 0.125
    pitch = 0.052 + 0.12 * rise if knee else 0.083 + 0.137 * rise
    pose = body([0, 0, 0], sagittal(pitch))
    pressure = -width * ease(phase, 0, 0.108)
    foot(pose[3:13], -width)
    if knee:
        foot(pose[13:23], width - 0.26 * lift, 0.513 * lift, 0.16 + 0.317 * lift**1.45, 0.212 * lift)
        angle = 2.406 - 1.887 * rise
        for sign, side in sides(pose):
            arm(side, unit([sign * (0.855 - 0.78 * rise), -cos(angle), sin(angle)]),
                unit([-sign * 0.362, 1, 0.152 + 0.995 * rise]))
        height = march_height(pose, 0.898, 0.413 * lift)
        return pose, (pressure, height, 0.052)

    # Move behind the supporting calf before crossing the midline.
    across = ease(phase, 0.232, 0.413)
    back = ease(phase, 0.139, 0.37)
    foot(pose[13:23], width - 0.356 * across, 0.113 * sin(pi * lift), 0.16 - 0.35 * back, 1.041 * back)
    for sign, side in sides(pose):
        jack_arms(side, sign, rise)
    return pose, (pressure, 1.004 + 0.013 * lift, 0.064)


def side_lift(t: float, hinge: bool) -> Lift:
    rise = sin(pi * t)**2
    phase = min(t, 1 - t)
    pitch = (1.416 if hinge else 0.547) * (1 - rise) + 0.054 * rise
    pose = spine(np.zeros(3), pitch, 0, 0.83 * pitch)
    foot(pose[3:13], -WIDTH)
    abduct = ease(phase, 0.149, 0.47)
    tilt = 0.173 * abduct
    across = np.array([cos(tilt), sin(tilt), 0])
    start = -0.092 if hinge else 0.148
    upper = start + (3.068 - start) * rise
    lower = upper + 0.382 * rise
    for sign, side in sides(pose):
        side[HIP] = sign * 0.105 * across
        arm(side, unit([sign * sin(upper), -cos(upper), 0.035]),
            unit([sign * sin(lower), -cos(lower), 0.172]), FORWARD)
    pole, free = raised_leg(pose, "jack", phase)
    height = 0.925 - (0.082 if hinge else 0.233) * (1 - ease(phase, 0, 0.355))
    shift = -WIDTH * ease(phase, 0, 0.095)
    return Lift(pose, np.stack([FORWARD - 0.12 * RIGHT, pole]), np.array([0, free]), (shift, height, 0.061))


def punching_tap(t: float) -> Step:
    frame = lateral_tap(t)
    for sign, side in sides(frame.pose):
        up = sin(pi * t) ** 2 if sign > 0 else 0
        upper = unit([sign * (0.36 - 0.06 * up), -1 + 1.98 * up, 0.47 + 0.53 * sin(pi * up) - 0.41 * up])
        lower = unit([-sign * (0.37 - 0.58 * up), 1, 0.24 - 0.27 * up])
        arm(side, upper, lower)
    return frame


TAP_PATHS = {"two": ("front", "back"), "three": ("front", "side", "back"), "squat_tap": ("front",)}


def foot_taps(t: float, action: str) -> StraightStep:
    squat = action == "squat_tap"
    path = TAP_PATHS[action]
    clock = max(0, 2 * t - 1) if squat else t * len(path)
    target = path[int(clock)]
    phase = 0.5 - abs(clock % 1 - 0.5)
    depth = ease(t, 0, 0.226) - ease(t, 0.226, 0.49) if squat else 0
    shift = ease(min(clock, len(path) - clock), 0, 0.102)
    tap = ease(phase, 0.126, 0.426)
    air = ease(phase, 0.105, 0.256) - ease(phase, 0.256, 0.456)
    height = 0.996 - 0.317 * depth - 0.024 * tap
    pitch = 0.119 + 0.54 * depth + (0.158 if target == "back" else 0.032) * tap
    pose = body([0, 0, 0], sagittal(pitch))
    width = 0.142 if squat else 0.105
    x, z, roll = {"front": (0, 0.278, 0.142), "side": (0.32, 0, 0.32), "back": (0, -0.298, 0.948)}[target]
    foot(pose[3:13], -width)
    turn_foot(pose[3:13], -0.11)
    foot(pose[13:23], width + x * tap, 0.077 * air, 0.16 + z * tap, roll * tap + 0.127 * air)
    turn_foot(pose[13:23], 0.11 + (0.313 * tap if target == "side" else 0))
    guard(pose)
    if squat:
        approach = sin(pi * phase) ** 2
        for sign, side in sides(pose):
            angle, fore = (0.47, 0.31) if sign < 0 else (3.28, 2.83)
            upper = unit(sagittal(angle) + 0.62 * sign * RIGHT)
            lower = unit(sagittal(fore) + 0.28 * sign * RIGHT)
            arm(side, unit((1 - approach) * unit(side[ELBOW] - side[SHOULDER]) + approach * upper),
                unit((1 - approach) * unit(side[WRIST] - side[ELBOW]) + approach * lower))
    return pose, (-width * shift, height, 0.073 + 0.021 * tap)


def add_grounded_jack(library: dict, demo: Demo, *, action: str) -> None:
    def sample(t: float) -> StraightStep:
        if action in TAP_PATHS:
            return foot_taps(t, action)
        if action == "in_out":
            return low(t)
        if action == "double":
            return double(t)
        if action == "front":
            pose, pressure, _ = lateral_tap(t)
            open_arms(pose, abs(cos(pi * t)), False)
            return pose, pressure
        if action in ("deep", "power"):
            return wide_step(t, action)
        if action in ("knee", "behind"):
            return knee_or_tap(t, action)
        raise ValueError(f"Unknown jack step: {action}")

    if action in ("hinge", "side"):
        center = 1.042
        times = np.linspace(0, 1, round(144 * demo.seconds), endpoint=False)
        track = cycle([side_lift(t, action == "hinge") for t in times], demo.seconds, alternating=True)
    elif action == "toe":
        center = 0.82
        track = stride(lambda t: lateral_tap(t, running=True), demo.seconds)
    elif action == "sky":
        center = 1.021
        track = stride(punching_tap, demo.seconds)
    else:
        center = 1.021 if action == "squat_tap" else 0.947
        track = straight_steps(sample, demo.seconds, alternating=True)
    hands: ClipOptions = {"fists": True} if action == "sky" else {"relaxedHands": action != "front"}
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 8, center, 0.03, 3.96),
             demo.cues, stops=demo.stops, surface="floor", alternating=True, **hands)
