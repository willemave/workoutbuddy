"""Time a crossover step against squats, straight steps and dumbbell lifts."""

from math import cos, pi, sin
from typing import Literal, get_args

import numpy as np

from kinematics import (
    FORWARD, RIGHT, SHOE_AXIS, ClipOptions, Demo, add_clip, arm, ease, phases, sides, unit,
)
from lower_body import curtsy_height, guard, rear_lunge
from mobility import spine
from momentum import balance_carry, balance_stride, center_of_mass, stride_poles
from split_stance import curl_arms
from steps import Step, foot, stride
from upper_body import lateral_path

Bodyweight = Literal["repeat", "pulse", "rear", "double", "first", "last", "narrow", "deep"]
Weighted = Literal["suitcase", "out", "after", "curl", "pulses", "pull", "serve", "hold", "overhead"]

DOUBLE_PULSE = phases((0, 0), (0.31, 1), (0.506, 0.806), (0.678, 1), (1, 0))


def sit(depth: float, width: float) -> Step:
    pose = spine(np.zeros(3), 0.032 + 0.649 * depth, 0, 0.032 + 0.381 * depth)
    guard(pose)
    for sign, side in sides(pose):
        foot(side, sign * width)
        side[SHOE_AXIS] = RIGHT
    bias = 0.07 + 0.17 * depth
    return Step(pose, (0, curtsy_height(width) - 0.318 * depth, 0.025 + 0.04 * depth), (-bias, bias))


def pulse(t: float) -> Step:
    # Both feet have landed over this part of the lowering phase.
    return rear_lunge(0.406 + 0.03 * cos(2 * pi * t), "curtsy")


def bodyweight(t: float, action: Bodyweight) -> Step:
    if action == "repeat":
        return rear_lunge(t, "curtsy", width=0.135)
    if action == "pulse":
        return pulse(t)
    if action in ("rear", "double"):
        count = 3 if action == "double" else 2
        clock = t * count
        return rear_lunge(clock % 1, "curtsy" if clock >= count - 1 else "reverse")

    width = {"narrow": 0.105, "deep": 0.202}.get(action, 0.174)
    clock = (t + 0.42) % 1 if action in ("first", "deep") else t
    if clock < 0.42:
        lift = ease(clock, 0, 0.21) - ease(clock, 0.21, 0.42)
        step = sit(lift, width)
    else:
        u = (clock - 0.42) / 0.58
        lift = ease(u, 0.082, 0.355) - ease(u, 0.645, 0.918)
        step = rear_lunge(u, "curtsy", width=width)
    if action != "last":
        return step

    # The hands fall past the hips between the squat and the crossover.
    pose, (x, y, z), bias = step
    before = center_of_mass(pose[None])[0, 1]
    shoulder = 0.092 + 0.178 * lift
    elbow = 0.18 + 2.35 * lift
    for sign, side in sides(pose):
        upper = unit([sign * (0.286 - 0.205 * lift), -cos(shoulder), sin(shoulder)])
        lower = unit([sign * (0.174 - 0.543 * lift), -cos(elbow), sin(elbow)])
        arm(side, upper, lower)
    return Step(pose, (x, y + center_of_mass(pose[None])[0, 1] - before, z), bias)


def loaded(t: float, action: Weighted) -> Step:
    depth = 0.0
    if action in ("hold", "overhead"):
        u = t
        pose, (x, y, z), bias = pulse(t)
    elif action in ("pulses", "pull"):
        cutoff = 0.51 if action == "pulses" else 0.42
        width = 0.174 if action == "pulses" else 0.246
        u = (t - cutoff) / (1 - cutoff)
        if t < cutoff:
            depth = DOUBLE_PULSE(t / cutoff) if action == "pulses" else ease(t, 0, 0.21) - ease(t, 0.21, 0.42)
            pose, (x, y, z), bias = sit(depth, width)
        else:
            pose, (x, y, z), bias = rear_lunge(u, "curtsy", width=width)
    else:
        u = min(t / 0.61, 1) if action == "after" else t
        pose, (x, y, z), bias = rear_lunge(u, "curtsy", width=0.135)

    before = center_of_mass(pose[None])[0, 1]
    lift = ease(u, 0.143, 0.427) - ease(u, 0.573, 0.857)
    if action == "overhead":
        for sign, side in sides(pose):
            arm(side, unit([-sign * 0.076, 1, -0.055]), unit([-sign * 0.27, -0.48, -0.96]))
    elif action in ("hold", "serve"):
        spread = 0.065 + (0.982 * lift if action == "serve" else 0)
        for sign, side in sides(pose):
            plane = sign * RIGHT * sin(spread) + FORWARD * cos(spread)
            axis = sign * RIGHT * cos(spread) - FORWARD * sin(spread)
            arm(side, unit([sign * 0.131, -1, 0.091]), plane, axis)
    elif action in ("after", "out"):
        if action == "after":
            lift = ease(t, 0.61, 0.8) - ease(t, 0.8, 1)
        for sign, side in sides(pose):
            arm(side, *lateral_path(sign, lift))
    elif action == "curl":
        curl_arms(pose, lift, hammer=True, wide=True)
    elif action == "suitcase":
        curl_arms(pose, 0, wide=True)
    elif action == "pulses":
        # Widen the carry when the trailing knee comes past the hip.
        clear = ease(u, 0, 0.143) - ease(u, 0.349, 0.471) + ease(u, 0.529, 0.651) - ease(u, 0.857, 1)
        for sign, side in sides(pose):
            upper = unit([sign * (0.235 + 0.188 * depth + 0.155 * clear), -1, 0.058 - 0.19 * depth])
            lower = unit([sign * (0.132 + 0.164 * depth + 0.10 * clear), -1, 0.21 - 0.25 * depth])
            arm(side, upper, lower)
    else:
        lift = ease(u, 0.024, 0.386) - ease(u, 0.614, 0.976)
        # Bring the rear plates in front of the thighs before dropping between the knees.
        reach = 0.30 * sin(pi * depth)
        for sign, side in sides(pose):
            angle = 0.54 - 0.51 * depth + 2.13 * lift
            upper = unit([sign * (-0.11 + 0.282 * lift), -1, 0.364 + reach - 0.33 * depth - 0.211 * lift])
            fore = unit([sign * (-0.214 + 0.214 * lift), -cos(angle), sin(angle)])
            arm(side, upper, fore)
    return Step(pose, (x, y + center_of_mass(pose[None])[0, 1] - before, z + 0.036), bias)


def add_curtsy(library: dict, demo: Demo, *, action: Bodyweight | Weighted) -> None:
    alternating = action in ("double", "narrow", "curl", "out", "after", "pull", "serve")
    options: ClipOptions
    if action in get_args(Bodyweight):
        track = stride(lambda t: bodyweight(t, action), demo.seconds, alternating=alternating)
        options = {"relaxedHands": True}
    elif action in get_args(Weighted):
        times = np.linspace(0, 1, round(144 * demo.seconds), endpoint=False)
        poses, path, bias = map(np.stack, zip(*(loaded(t, action) for t in times)))
        poses = balance_stride(poses, path, bias, demo.seconds, alternating=alternating)[:-1]
        track = balance_carry(poses, demo.seconds, path, (10, 20), stride_poles(poses, bias),
                              load=0.10, alternating=alternating)
        options = {"prop": "pair", "pairSize": "compact"}
    else:
        raise ValueError(f"Unknown curtsy: {action}")

    low = action in ("pulse", "hold", "overhead")
    view = (demo.yaw, 7, 0.738, -0.202, 3.25) if low else (demo.yaw, 7, 0.904, -0.202, 3.86)
    add_clip(library, demo.key, demo.seconds, track, view, demo.cues, stops=demo.stops,
             alternating=alternating, surface="mat" if action == "pulses" else "floor", **options)
