"""Follow a single overhead arc with a fixed grip, on a bench, the mat or a bridge."""

from collections.abc import Sequence
from math import cos, pi, sin
from typing import Literal, get_args

import numpy as np

from arm_lifts import hold_short_bar
from bell_presses import hold_horns, two_hand_press
from core_floor import raised_leg, sweep_leg
from glute_bridges import press_bridge
from hollow import from_rest
from kinematics import (
    RIGHT, SHOULDER, ClipOptions, Demo, Points, add_clip, arm, sagittal, sides, stance,
)
from mat_presses import FOREARM, START, press
from mobility import feet_planted_on_mat, supine
from upper_body import bench_support, rise_and_fall

Action = Literal["bridge", "bench", "diamond", "diamond_press", "table", "press", "lower", "drive", "crunch", "fly"]


def pullover_curl(t: float, *, planted: bool) -> tuple[Points, float]:
    if planted:
        # Clear the face before lifting, then set the shoulders down before the weight.
        forward = rise_and_fall(t, 0.479)
        lift = rise_and_fall(max(0, min(1, (t - 0.241) / 0.507)), 0.5)
        pose, bend = from_rest(lift, settle=0.00104)
        for sign, side in sides(pose):
            stance(side, [sign * 0.16, 0.08, 0.444], [sign * 0.055, 1, 0.4])
            side[SHOULDER, 1] += 0.014 * (1 - lift)
        hold_short_bar(pose, -1.336 + 1.611 * forward, -1.585 + 1.63 * forward)
        return pose, bend

    # With both legs up the back alone has to carry the load through the roll.
    pull = rise_and_fall(min(1, 2 * t), 0.525)
    lift = rise_and_fall(max(0, 2 * t - 1), 0.49)
    pose, bend = from_rest(lift, settle=0.00118 + 0.003 * lift)
    angle = 0.103 - 0.263 * lift
    for sign, side in sides(pose):
        raised_leg(side, angle, 1.184, 0.12)
        sweep_leg(side, angle, -sign * 0.412 * lift)
        side[SHOULDER, 1] += 0.014 * (1 - lift)
    hold_horns(pose, 0.04 - 1.37 * pull + 0.823 * lift, -0.11 - 1.453 * pull + 0.837 * lift)
    return pose, bend


def fly_then_pull(pose: Points, t: float, depth: float) -> None:
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.032 + 0.042 * depth
        if t < 0.5:
            press(side, sign, "fly", rise_and_fall(2 * t, 0.525), t, 0.34)
        else:
            # Keep the handles parallel so the near plates stay side by side.
            axis = sign * RIGHT
            upper = cos(START) * sagittal(-1.11 * depth) + sin(START) * axis
            lower = cos(FOREARM) * sagittal(-1.375 * depth) + sin(FOREARM) * axis
            arm(side, upper, lower, sagittal(-pi / 2 - 1.375 * depth))


def supported(t: float, action: Action) -> Points:
    depth = rise_and_fall(t, 0.54)
    lower = 0.0
    if action == "diamond_press":
        depth, lower = 0, rise_and_fall(t, 0.48)
    elif action in ("diamond", "fly"):
        depth = rise_and_fall(max(0, 2 * t - 1), 0.54)
        lower = rise_and_fall(min(1, 2 * t), 0.48)
    elif action == "press":
        depth = rise_and_fall(min(1, t / 0.55), 0.54)
        lower = rise_and_fall(max(0, (t - 0.55) / 0.45), 0.48)

    if action == "bench":
        pose = bench_support()
    elif action in ("bridge", "fly"):
        pose = press_bridge(half_width=0.163)
        if action == "fly":
            fly_then_pull(pose, t, depth)
            return pose
    elif action in ("table", "lower"):
        pose = supine(-0.03055)
        for sign, side in sides(pose):
            leg = depth if sign == 1 and action == "lower" else 0
            raised_leg(side, 1.485 * leg, pi / 2 - 1.5 * leg, 0.1 + 0.34 * leg)
    else:
        pose = feet_planted_on_mat()

    for _, side in sides(pose):
        side[SHOULDER, 1] += 0.025 + 0.024 * lower
        if action == "bridge":
            side[SHOULDER, 1] += 0.04 * depth

    if action in ("table", "press"):
        two_hand_press(pose, lower, depth)
    else:
        upper = 0.06 - (1.16 if action == "bridge" else 1.434) * depth + 1.623 * lower
        # Bring the elbows in only on the arc. The wrists need room between the plates on the press.
        inward = 0.008 + 0.049 * depth - 0.012 * lower if action in ("diamond", "diamond_press") else 0.057
        hold_short_bar(pose, upper, upper - 0.177 - 0.065 * depth - 1.873 * lower, inward)
    return pose


def add_pullover(library: dict, demo: Demo, *, action: Action) -> None:
    if action not in get_args(Action):
        raise ValueError(f"Unknown pullover: {action}")
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses: Sequence[Points]
    options: ClipOptions = {}
    if action in ("crunch", "drive"):
        poses, bends = zip(*(pullover_curl(t, planted=action == "drive") for t in times))
        options["spineBend"] = bends
    else:
        poses = [supported(t, action) for t in times]
        if action == "bench":
            options["surface"] = "bench"
        else:
            options["headOnMat"] = True

    if action == "fly":
        options.update(prop="pair", pairSize="regular")
    elif action in ("table", "press", "crunch"):
        options["prop"] = "horns"
    else:
        options["prop"] = "shortBar"
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 17, 0.43, -0.27, 3.59),
             demo.cues, stops=demo.stops, alternating=action == "lower", **options)
