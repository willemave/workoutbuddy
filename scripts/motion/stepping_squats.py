"""Squat after a lateral step, then return the lead foot or follow it across."""

from math import pi, sin

import numpy as np

from kinematics import ClipOptions, Demo, Points, add_clip, arm, ease, sides, unit
from lower_body import chest_hold
from mobility import spine
from steps import StraightStep, foot, straight_steps, turn_foot
from upper_body import press_arm
from wide_stance import clasp


def step(t: float, action: str) -> StraightStep:
    # The low carry needs room between the knees even at the narrowest point.
    if action == "low":
        start, end = 0.341, 0.639
    elif action == "rack":
        start, end = 0.241, 0.568
    else:
        start, end = 0.165, 0.492
    travel = action in ("across", "walk", "rack", "low")
    phase = t / 0.65 if action == "narrow" else t
    swing = min(phase, 1 - phase)
    air = ease(swing, 0.071, 0.164) - ease(swing, 0.164, 0.24)
    out = ease(swing, 0.096, 0.218)
    depth = ease(swing, 0.093, 0.499)
    if travel:
        left = -end / 2
        support = left - 0.006 if action == "low" else left + 0.003
        pressure = support * (1 - ease(t, 0.24, 0.41) - ease(t, 0.59, 0.76))
    else:
        left = -start / 2
        pressure = (left + 0.006) * ease(swing, 0, 0.065) + (end / 2 - 0.006) * ease(swing, 0.243, 0.342)

    # Set the vertical path of the whole body independently of the airborne
    # foot. Coupling them unloads the stance foot just before landing.
    if phase > 1:
        depth = sin(pi * (t - 0.65) / 0.35)**2
        height, pitch = 1.035 - 0.278 * depth, 0.061 + 0.484 * depth
    elif action == "low":
        height, pitch = 0.848 - 0.118 * depth, 0.554 + 0.135 * depth
    elif action in ("walk", "rack"):
        height, pitch = 0.963 - 0.239 * depth, 0.357 + 0.205 * depth
    else:
        height, pitch = 1.035 - 0.326 * depth, 0.061 + 0.571 * depth

    pose = spine(np.zeros(3), pitch, 0, 0.6 * pitch)
    if action in ("walk", "return"):
        chest_hold(pose)
    elif action in ("across", "narrow"):
        clasp(pose)
    for sign, side in sides(pose):
        if action == "rack":
            press_arm(side, sign, 0, "neutral", pitch)
        elif action == "low":
            arm(side, unit([-sign * 0.132, -1, 0.27]), unit([-sign * 0.23, -1, 0.551]))
        x = left if sign < 0 else left + end
        moving = sign < 0 if travel and t >= 0.5 else sign > 0
        lift = air if moving else 0
        if moving:
            x -= sign * (end - start) * (1 - out)
        foot(side, x, 0.052 * lift, 0.16 - 0.035 * lift, 0.107 * lift)
        turn_foot(side, sign * (0.225 if action == "low" else 0.169))
    return pose, (pressure, height, 0.048 if action == "low" else 0.063)


def add_step_squat(library: dict, demo: Demo, *, action: str) -> None:
    options: ClipOptions = {}
    if action in ("walk", "return"):
        options["prop"] = "shared"
    elif action in ("rack", "low"):
        options.update(prop="pair", pairSize="compact")
    elif action in ("across", "narrow"):
        options["relaxedHands"] = True
    else:
        raise ValueError(f"Unknown stepping squat: {action}")
    poses = straight_steps(lambda t: step(t, action), demo.seconds, alternating=True)
    if options.get("prop") == "shared":
        poses[:, 23] = poses[:, [10, 20]].mean(axis=1)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 11, 0.85, 0, 3.8),
             demo.cues, stops=demo.stops, alternating=True, surface="floor", **options)
