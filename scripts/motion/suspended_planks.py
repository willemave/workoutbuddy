"""Knee tucks, pendulums and planks with each instep supported by a strap."""

from math import asin, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from kinematics import (
    ANKLE, ELBOW, HAND, HIP, KNEE, PALM, PELVIS, SHOE_AXIS, TOE, UP, WRIST, Demo, Points,
    add_clip, body, ease, reach, sagittal, sample_cycle, sides, unit,
)
from suspension import TOP

ANCHOR = np.array([0, 2.25, -0.946])
LENGTH = 1.479


def shoe(side: Points, ring: Points, tilt: float) -> Points:
    ankle = side[ANKLE]
    # The grip crosses the sole square to both the shin and the strap.
    axis = unit(np.cross(ankle - side[KNEE], ring - ankle))
    toes = -sagittal(tilt)
    forward = unit(toes - np.dot(axis, toes) * axis)
    up = np.cross(forward, axis)
    side[TOE] = ankle - 0.044 * up + 0.16 * forward
    side[SHOE_AXIS] = axis
    return ankle - 0.098 * up + 0.035 * forward


def hang(height: float, z: float, bend: float, fold: float, swing: float, tilt: float) -> Points:
    span = 0.86 * cos(bend / 2)
    angle = fold - bend / 2
    a, b = 0.52 + span * cos(angle), span * sin(angle)
    yaw = 0.43 * swing
    across = np.array([cos(yaw), 0, sin(yaw)])
    travel = np.array([sin(swing), 0, -cos(swing)])
    lateral = np.array([cos(swing), 0, sin(swing)])
    turn = 1.85 * swing
    heights = np.full(2, 0.343 + 0.063 * bend)
    # Rotate the pelvis with the knees in the diagonal tuck, keeping
    # the shoulder girdle level above the palms.
    twist = 0.56 * swing * (bend - 0.077)
    ring = ANCHOR - TOP * UP
    # The two feet follow different arcs on a diagonal tuck. Fit the
    # shared trunk angle, then solve each ankle against the moving ring.
    for _ in range(32):
        pitch = asin((height - np.mean(heights)) / hypot(a, b)) - atan2(b, a)
        trunk = np.array([-sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)])
        pose = body(np.array([0, height, z]) - 0.52 * trunk, trunk, across)
        pose[23] = ANCHOR
        hips = cos(twist) * across + sin(twist) * np.cross(trunk, across)
        grips = []
        for (sign, side), y in zip(sides(pose), heights):
            side[HIP] = pose[PELVIS] + sign * 0.105 * hips
            dy = y - side[HIP, 1]
            segment = sqrt(span**2 - dy**2) * travel + dy * UP
            side[ANKLE] = side[HIP] + segment
            down = np.cross(segment, lateral) / span
            pole = cos(turn) * down + sin(turn) * lateral
            side[KNEE] = side[HIP] + 0.5 * segment + 0.43 * sin(bend / 2) * pole
            grips.append(shoe(side, ring, tilt))
        ring = ANCHOR + TOP * unit(0.5 * (grips[0] + grips[1]) - ANCHOR)
        x, y, z_offset = (ring - np.array(grips)).T
        error = y - np.sqrt(LENGTH**2 - x**2 - z_offset**2)
        if np.max(abs(error)) < 5e-7:
            return pose
        heights += 0.75 * error + 0.25 * np.mean(error)
    raise ValueError("Unable to fit both instep loops")


def forearms(glide: float) -> Points:
    height = 0.0453 + sqrt(0.30**2 - glide**2)
    pose = hang(height, 0.504 - glide, 0.077, 0.073, 0, 0.246)
    for sign, side in sides(pose):
        side[ELBOW] = [sign * 0.185, 0.0453, 0.504]
        side[WRIST] = side[ELBOW] + 0.28 * sagittal(1.565)
        side[HAND] = side[WRIST] + 0.07 * unit(PALM)
    return pose


def plank(*, push: float = 0, pike: float = 0, tuck: float = 0, swing: float = 0) -> Points:
    height = 0.621 - 0.423 * push - 0.024 * swing**2
    bend = 0.077 + 1.69 * tuck
    fold = 0.073 + 1.55 * pike + 1.95 * tuck
    tilt = 0.246 - 0.34 * pike - 0.13 * tuck
    pose = hang(height, 0.485 + 0.103 * push, bend, fold, swing, tilt)
    for sign, side in sides(pose):
        reach(side, [sign * 0.218, 0.047, 0.453], [sign * 0.40, 0.1 * push, -1], PALM)
    return pose


def cycle(t: float, action: str) -> Points:
    u = sin(pi * t)**2
    if action == "hold":
        return forearms(0.007 * u)
    if action == "saw":
        return forearms(0.157 * u)
    if action == "press":
        return plank(push=u)
    if action == "pike":
        return plank(pike=ease(t, 0, 1 / 3) - ease(t, 2 / 3, 1))
    if action == "push":
        if t < 0.46:
            return plank(push=sin(pi * t / 0.46)**2)
        draw = sin(pi * (t - 0.46) / 0.54)**2
        return plank(tuck=1.169 * draw, swing=0.314 * draw)
    if action == "three":
        draw = sin(3 * pi * t)**2
        if t < 1 / 3:
            return plank(tuck=draw)
        return plank(tuck=1.169 * draw, swing=(0.314 if t < 2 / 3 else -0.314) * draw)
    if action == "build":
        wave = sin(3 * pi * t)
        return plank(tuck=1.13 * wave**2 if t > 2 / 3 else 0, swing=0.331 * wave)
    if action == "swing":
        return plank(tuck=1.166 * u, swing=0.363 * sin(pi * t))
    raise ValueError("Unknown suspended plank")


def add_toe(library: dict, demo: Demo, *, action: str) -> None:
    poses = sample_cycle(lambda t: cycle(t, action), demo.seconds)
    elevation = 28 if action in ("three", "push", "build", "swing") else 14
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, elevation, 0.5, 0, 3.22), demo.cues,
             stops=demo.stops, prop="toeStraps", alternating=action in ("push", "build", "swing"))
