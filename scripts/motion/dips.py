"""Backward elbow bends with the palms on a pad or on the mat."""

from math import pi, sin, sqrt
from typing import Literal

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, FORWARD, HEAD, HIP, KNEE, PALM, RIGHT, SHOE_AXIS, SHOULDER, SOLE, TOE, UP,
    Demo, Points, add_clip, body, ease, reach, sagittal, sample_cycle, sides, stance, unit,
)
from upper_body import rise_and_fall

Dip = Literal["bench", "box", "floor", "walk", "kick", "diagonal"]


def heel_step(t: float, sign: int, side: Points) -> None:
    if sign > 0:
        step = ease(t, 0.268, 0.46) - ease(t, 0.609, 0.803)
    else:
        step = ease(t, 0.443, 0.631) - ease(t, 0.808, 1)
    # Lift first. As the foot rolls onto the heel the ankle rises 6.8 mm.
    lift = 0.073 * sin(pi * step) + 0.00684 * ease(step, 0, 0.8)
    ankle = side[ANKLE] + [0, lift, 0.287 * ease(step, 0.15, 0.876)]
    stance(side, ankle, UP, forefoot(-1.1 * ease(step, 0.08, 0.84)))


def kick(side: Points, lift: float, stretch: float, high: bool) -> None:
    finish = 0.672 if high else 0.862
    thigh = sagittal(0.63 + (finish - 0.63) * stretch)
    shin = sagittal(1.85 + (finish + 0.104 - 1.85) * stretch)
    start = unit(side[KNEE] - side[HIP])
    lower = unit(side[ANKLE] - side[KNEE])
    side[KNEE] = side[HIP] + 0.43 * unit((1 - lift) * start + lift * thigh)
    side[ANKLE] = side[KNEE] + 0.43 * unit((1 - lift) * lower + lift * shin)
    side[TOE] = side[ANKLE] + forefoot(-lift * (0.95 + (0.91 if high else 0.695) * stretch))


def dip_depth(t: float, action: Dip) -> float:
    if action == "walk":
        return ease(t, 0, 0.135) - ease(t, 0.155, 0.29)
    if action == "kick":
        return ease(t, 0.225, 0.51) - ease(t, 0.56, 0.83)
    if action == "diagonal":
        return ease(t, 0, 0.49) - ease(t, 0.52, 1)
    return rise_and_fall(t, 0.575)


def dip_pose(t: float, action: Dip) -> Points:
    depth = dip_depth(t, action)
    # The finger hinges clear the front of each pad while the palm stays
    # loaded. Stop short of maximal shoulder extension on the descent.
    if action == "bench":
        height, wrist = 0.4405, 0.17 - 0.114
        y = height + 0.134 - 0.226 * depth
        lean = 0.422 * (1 - depth) - 0.012 * depth
    elif action == "box":
        height, wrist = 0.30, 0.25 - 0.114
        y = height + 0.136 - 0.226 * depth
        lean = 0.38 * (1 - depth) - 0.012 * depth
    else:
        height, wrist = 0.0, -0.40
        if action == "floor":
            y = 0.204 - 0.068 * depth
            lean = 0.637 - 0.09 * depth
        else:
            y = 0.289 - 0.138 * depth
            lean = 0.877 - 0.08 * depth

    if action in ("bench", "floor"):
        ankle, distance, pitch = (0.0912, 1.113, 0.94) if height else (0.0868, 0.79, 1.10)
        z = distance - sqrt(0.859**2 - (y - ankle)**2)
        foot, spread = forefoot(-pitch), 0.105
    else:
        z = wrist + 0.274 - 0.048 * depth if height else -0.006 - 0.046 * depth
        ankle, distance = 0.08, 0.944 if height else 0.534
        foot, spread = SOLE, 0.126

    axis = sagittal(-lean)
    pose = body([0, y, z], axis)
    gaze = sagittal((0.23 if height else 0.407) - lean)
    pose[HEAD] = pose[CHEST] + 0.05 * axis + 0.168 * gaze
    for sign, side in sides(pose):
        stance(side, [sign * spread, ankle, distance], UP, foot)
        side[SHOE_AXIS] = RIGHT
        if action == "walk":
            heel_step(t, sign, side)
        elif sign > 0 and action == "kick":
            lift = ease(t, 0, 0.285) - ease(t, 0.76, 1)
            extend = ease(t, 0.184, 0.528) - ease(t, 0.545, 0.873)
            kick(side, lift, extend, True)
        elif sign > 0 and action == "diagonal":
            kick(side, ease(t, 0, 0.31) - ease(t, 0.685, 1), depth, False)
        if height:
            side[SHOULDER] -= 0.035 * (1 - depth) * FORWARD
        reach(side, [sign * 0.221, height + 0.047, wrist], [sign * 0.14, 0, -1], PALM)
    return pose


def add_dip(library: dict, demo: Demo, *, action: Dip) -> None:
    if action not in ("bench", "box", "floor", "walk", "kick", "diagonal"):
        raise ValueError(f"Unknown dip {action}")
    surface = "crossBench" if action == "bench" else "box" if action == "box" else "mat"
    poses = sample_cycle(lambda t: dip_pose(t, action), demo.seconds)
    view = (demo.yaw, 11, 0.55, 0 if surface == "mat" else 0.45, 3.8)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops,
             alternating=action in ("walk", "kick", "diagonal"), surface=surface)
