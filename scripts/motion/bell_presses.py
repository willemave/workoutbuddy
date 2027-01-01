"""Kettlebell presses and elbow extensions with the back or shoulders on the mat."""

from math import cos, pi, sin, sqrt
from typing import Literal, get_args

import numpy as np

from core_floor import raised_leg
from glute_bridges import press_bridge
from hollow import from_rest
from kinematics import (
    FORWARD, HAND, RIGHT, SHOULDER, UP, Demo, Points, add_clip, arm, ease, sagittal, sample_cycle, sides, unit,
)
from mat_presses import free_arm
from mobility import feet_planted_on_mat
from upper_body import rise_and_fall

Action = Literal["chest", "pullover", "bridge", "single", "leg", "triceps", "combo", "crunch"]


def hold_horns(
    pose: Points, upper: float, lower: float, spread: float = -0.028, *, inverted: bool = False,
) -> None:
    # Both forearms end at the verticals of the same rigid handle.
    inward = (0.122 - 0.185 - 0.30 * spread) / 0.35
    horns = sagittal(lower - pi / 2)
    for sign, side in sides(pose):
        out = sign * RIGHT
        above = spread * out + sqrt(1 - spread**2) * sagittal(upper)
        below = inward * out + sqrt(1 - inward**2) * sagittal(lower)
        arm(side, above, below, horns)
    left, right = pose[3:13], pose[13:23]
    offset = 0.108 if inverted else -0.108
    pose[23] = (left[HAND] + right[HAND]) / 2 + offset * horns


def one_arm(depth: float, extend_leg: bool) -> Points:
    # With one foot raised, plant the other under the center of the hips.
    pose = press_bridge(half_width=0 if extend_leg else 0.08)
    free, active = pose[3:13], pose[13:23]
    free[SHOULDER, 1] += 0.025
    free_arm(free)
    if extend_leg:
        raised_leg(active, 1.102, 0.069, 0.12)
    # Roll on the loaded shoulder, with the bell above the elbow at the bottom.
    active[SHOULDER, 1] += 0.01185 + 0.002 * sin(pi * depth)
    angle = 0.06 + 1.71 * depth
    plane = unit([0.16 if extend_leg else 0.45, 0, 1])
    thumb = -FORWARD - 1.15 * RIGHT if extend_leg else -FORWARD
    arm(active, cos(angle) * UP + sin(angle) * plane, unit(UP - 0.26 * RIGHT), thumb)
    return pose


def two_hand_press(pose: Points, press: float, pull: float, lift: float = 0) -> None:
    hold_horns(pose, 0.04 + 1.692 * press - 1.37 * pull + 0.64 * lift,
               -0.11 - 0.34 * press - 1.453 * pull + 0.65 * lift, -0.028 + 0.155 * press)


def press_crunch(t: float) -> tuple[Points, float]:
    # Clear the chest before rolling forward. Finish above the knees with the handle tilted back.
    drive = ease(t, 0, 0.27) - ease(t, 0.73, 1)
    lift = ease(t, 0.22, 0.504) - ease(t, 0.54, 0.8)
    pose, bend = from_rest(lift, settle=0.00118 + 0.003 * lift)
    for _, side in sides(pose):
        side[SHOULDER, 1] += 0.049 * (1 - lift)
        raised_leg(side, 0.166, 1.338, 0.26)
    two_hand_press(pose, 1 - drive, 0, lift)
    return pose, bend


def bell_pose(t: float, action: Action) -> Points:
    depth = rise_and_fall(t, 0.53)
    if action in ("single", "leg"):
        return one_arm(depth, action == "leg")

    elevated = action in ("chest", "bridge")
    pose = press_bridge(half_width=0.163) if elevated else feet_planted_on_mat()
    for _, side in sides(pose):
        side[SHOULDER, 1] += 0.025
        if action == "bridge":
            # The shoulders rotate up against the inclined torso as the arms pass the ears.
            side[SHOULDER, 1] += 0.040 * depth
        if action == "combo":
            raised_leg(side, 0, pi / 2, 0.1)

    if action == "triceps":
        hold_horns(pose, -0.129, -0.192 - 1.663 * depth)
    elif action == "chest":
        hold_horns(pose, 0.04 + 1.379 * depth, -0.11 - 0.255 * depth, -0.028 + 0.156 * depth)
    elif action == "bridge":
        hold_horns(pose, 0.04 - 1.128 * depth, -0.11 - 1.189 * depth)
    else:
        press, pull = 0.0, depth
        if action == "combo":
            press = rise_and_fall(min(1, 2 * t), 0.52)
            pull = rise_and_fall(max(0, 2 * t - 1), 0.565)
        two_hand_press(pose, press, pull)
    return pose


def add_bell_press(library: dict, demo: Demo, *, action: Action) -> None:
    if action not in get_args(Action):
        raise ValueError(f"Unknown kettlebell mat action {action}")
    if action == "crunch":
        times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
        frames, bends = zip(*(press_crunch(t) for t in times))
        add_clip(library, demo.key, demo.seconds, frames, (demo.yaw, 24, 0.33, -0.082, 3.37),
                 demo.cues, stops=demo.stops, spineBend=bends, prop="horns")
        return
    poses = sample_cycle(lambda t: bell_pose(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 20, 0.29, -0.14, 3.44),
             demo.cues, stops=demo.stops, headOnMat=True,
             prop="rack" if action in ("single", "leg") else "horns")
