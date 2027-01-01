"""Face-down trunk extension shared by weighted and unweighted reaches."""

from math import cos, pi, sin
from typing import Literal

import numpy as np

from kinematics import (
    ANKLE, FORWARD, HIP, KNEE, RIGHT, SHOE_AXIS, SOLE, TOE, UP, Demo, Points, add_clip, arm, ease, sagittal, sides,
)
from mobility import spine


def extension_pose(lift: float, support: Literal["toes", "free", "ball"], pull: float = 0) -> tuple[Points, float]:
    # Curve the spinal arc about the abdomen. A rigid trunk would lift off
    # the mat between the two ends of the lever.
    bend = (-0.25 if support == "toes" else -0.258) * lift
    if support == "free":
        # Pulling both elbows back brings the load toward the pelvis.
        pitch = 0.104 + 0.051 * pull + 0.067 * (1 - lift)
        rise = -0.00325 - 0.00791 * pull - 0.01261 * (1 - lift)
    elif support == "toes":
        pitch, rise = 0.05, 0.0061
    else:
        pitch, rise = 0.078, 0.00165
    gaze = pi / 2 - 0.048 - (pitch + 0.059) * lift
    # Roll about the front of the trunk. A fixed hip slides the shirt and
    # exaggerates the horizontal acceleration during the elbow pull.
    offset = -0.11 * (pitch - 0.045)
    pelvis = np.array([0, 0.1161 + rise * lift, offset * lift])
    pose = spine(pelvis, pi / 2 - 0.031 - pitch * lift, bend, gaze)
    leg = -0.089 * lift if support == "toes" else lift
    if support == "free":
        leg *= 0.68 + 0.32 * lift
    for _, side in sides(pose):
        side[KNEE] = side[HIP] - 0.43 * sagittal(pi / 2 - 0.114 + 0.15 * leg)
        side[ANKLE] = side[KNEE] - 0.43 * sagittal(pi / 2 + 0.254 + 0.012 * leg)
        side[TOE] = side[ANKLE] + np.linalg.norm(SOLE) * sagittal(pi + 0.728 + 0.018 * leg)
        side[SHOE_AXIS] = RIGHT
    return pose, bend


def yti(t: float) -> tuple[float, float, float]:
    # Lower before sweeping to the next letter. Leave extra time for I to Y.
    y, tee, i = (0.78, pi / 2), (pi / 2, pi / 2), (2.98, 3.02)
    for start, end, before, after in ((0, 0.285, y, tee), (0.285, 0.595, tee, i), (0.595, 1, i, y)):
        if t <= end:
            turn = ease(t, start + 0.175, end)
            angle = before[0] + (after[0] - before[0]) * turn
            thumb = before[1] + (after[1] - before[1]) * turn
            lift = ease(t - start, 0, 0.072) - ease(t - start, 0.095, 0.17)
            return angle, thumb, lift
    raise ValueError("Expected a cycle fraction in [0, 1]")


def reach_pose(t: float, action: str) -> tuple[Points, float]:
    lift = ease(t, 0, 0.28) - ease(t, 0.72, 1)
    pull = 0.0
    reach = 0.06
    support: Literal["toes", "free"] = "toes"
    match action:
        case "raise" | "lift":
            support = "free"
            if action == "lift":
                lift = ease(t, 0, 0.455) - ease(t, 0.545, 1)
        case "lat":
            # Lift with the pull and lower on the reach, keeping both toes down.
            pull = ease(t, 0.03, 0.455) - ease(t, 0.545, 0.97)
            pose, bend = extension_pose(0.965 * pull, "toes")
            extend_arms(pose, (0.104 + 2.266 * pull, -0.22 + 0.276 * pull),
                        (0.084 + 0.256 * pull, -0.095 - 0.16 * pull), 0)
            return pose, bend
        case "pull":
            lift = 0.73
            pull = ease(t, 0, 0.43) - ease(t, 0.57, 1)
        case "pull_back" | "pulldown" | "extend":
            support = "toes" if action == "pull_back" else "free"
            pull = ease(t, 0.26, 0.48) - ease(t, 0.52, 0.74)
        case "t":
            reach = pi / 2
        case "squeeze":
            lift *= 0.83
            reach = 0.095 + 0.20 * ease(lift, 0.12, 0.83)
        case "yti" | "fly" | "angel":
            return shoulder_raise(action, t, lift)
        case _:
            raise ValueError(f"Unknown prone reach {action!r}")
    pose, bend = extension_pose(lift, support, pull)
    upper = reach + ((1.78 if action == "pulldown" else 2.20) - reach) * pull
    lower = reach + (0.22 - reach) * pull
    elbow = -0.220 + 0.200 * lift + 0.04 * pull
    wrist = -0.095 + 0.096 * lift - 0.17 * pull
    extend_arms(pose, (upper, elbow), (lower, wrist), 0)
    return pose, bend


def shoulder_raise(action: Literal["yti", "angel", "fly"], t: float, lift: float) -> tuple[Points, float]:
    if action == "yti":
        upper, thumb, height = yti(t)
        lift = 0.15 + 0.25 * height
    elif action == "angel":
        sweep = ease(t, 0, 0.42) - ease(t, 0.58, 1)
        upper = 0.15 + 2.84 * sweep
        thumb = pi / 2 + 1.54 * sweep
        height = 0.55 + 0.36 * sweep
        lift = 0.18 + 0.38 * sweep
    else:
        upper = 1.90 - 0.25 * lift
        thumb = pi / 2
        height = lift
        lift = 0.12 + 0.30 * height
    lower = upper - 0.27 if action == "fly" else upper
    pose, bend = extension_pose(lift, "toes")
    extend_arms(pose, (upper, -0.117 + 0.113 * height), (lower, -0.04 + 0.04 * height), thumb)
    return pose, bend


def extend_arms(pose: Points, upper_angles: tuple[float, float], lower_angles: tuple[float, float], thumb: float) -> None:
    """Arm and forearm sweep from overhead, elevation from horizontal."""
    upper, elbow = upper_angles
    lower, wrist = lower_angles
    for sign, side in sides(pose):
        across = sign * RIGHT
        arm_axis = cos(upper) * FORWARD + sin(upper) * across
        hand_axis = cos(lower) * FORWARD + sin(lower) * across
        inward = sin(lower) * FORWARD - cos(lower) * across
        arm(side, cos(elbow) * arm_axis + sin(elbow) * UP, cos(wrist) * hand_axis + sin(wrist) * UP,
            cos(thumb) * inward + sin(thumb) * UP)


def add_extension(library: dict, demo: Demo, *, action: str) -> None:
    times = np.linspace(0, 1, round(demo.seconds * 144) + 1)
    poses, bends = zip(*(reach_pose(t, action) for t in times), strict=True)
    pitch = 39 if action in {"yti", "angel", "fly", "t"} else 18
    # Outstretched palms need the same floor plane as the toes. The Y-T-I
    # keeps both arms off the floor and calls for a mat under the trunk.
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, pitch, 0.18, 0, 4.2), demo.cues,
             stops=demo.stops, surface="mat" if action == "yti" else "floor", spineBend=bends)
