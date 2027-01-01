"""Roll from high plank onto one palm with the toes staggered for support."""

from math import atan2, cos, hypot, pi, sin, sqrt
from typing import Literal, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from blast_off import plank_press
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, PELVIS, RIGHT, SHOE_AXIS,
    SHOULDER, SOLE, TOE, UP, Demo, Points, add_clip, body, ease, glide, joint, reach, reflect,
    sagittal, sample_cycle, sides, unit,
)
from planks import high_reach

Action = Literal["standard", "broad", "close", "pause", "wide", "point", "extend", "open", "dips"]


class Press(NamedTuple):
    rise: float
    half_width: float
    flare: float
    bottom: float
    hold: float = 0


PRESSES = {
    "standard": Press(0.31, 0.218, 0.36, 0.183),
    "broad": Press(0.30, 0.245, 0.493, 0.179),
    "close": Press(0.31, 0.187, 0.18, 0.204),
    "pause": Press(0.29, 0.211, 0.32, 0.215, 0.14),
}

# Toe landmark in mm, fitted to both treads as the contact rolls onto the edge.
ROLL = CubicSpline(np.linspace(0, 1, 11), np.array([
    [0, 36.6, 0], [-3.48, 45.599, 7.467], [-10.767, 53.181, 17.251], [-20.088, 58.655, 26.529],
    [-29.772, 60.919, 34.592], [-39.091, 61.753, 41.213], [-47.794, 61.84, 46.368],
    [-55.936, 61.8, 49.985], [-63.535, 61.31, 52.23], [-70.76, 60.985, 53.011], [-77.789, 60.36, 52.602],
]) / 1000)


def shoes(turn: float) -> tuple[Points, Points, Points]:
    angle = turn * pi / 2
    lean = 0.2772552 + (0.47 - 0.2772552) * turn
    right = cos(angle) * RIGHT + sin(angle) * sagittal(-lean)
    down = sin(angle) * RIGHT - cos(angle) * sagittal(-lean)
    foot = cos(turn * 0.325) * down - sin(turn * 0.325) * sagittal(pi / 2 - lean)
    toe = ROLL(turn) - 0.667 * FORWARD
    return right, toe, toe - foot * np.linalg.norm(SOLE)


def balanced(transfer: float, turn: float, width: float, dip: float, countershift: float = 0) -> Points:
    shoe, toe, ankle = shoes(turn)
    roll = turn * pi / 2
    # Shift over the supporting palm before the free hand leaves the mat.
    offset = width - 0.218
    shift = transfer * (1 - turn)
    dx = -(0.128 + 0.62 * offset) * shift + (0.05 - 0.76 * offset) * turn + countershift
    dy = 0.461 - 0.026 * transfer + 0.115 * turn - 0.095 * dip - ankle[1]
    half = 0.175 + 0.5 * offset
    # The hip line must keep both legs straight despite the wider ankle spacing.
    # Recompute its lateral projection as the distance to the pelvis changes.
    lateral = cos(roll)
    for _ in range(5):
        span = sqrt(0.86**2 - 0.105**2 - half**2 + 2 * 0.105 * half * lateral)
        aim = np.array([dx, dy, sqrt(span**2 - dx**2 - dy**2)]) / span
        right = unit(RIGHT - aim * aim[0])
        along = aim[0] * half / 0.105
        hips = along * aim + sqrt(1 - along**2) * (cos(roll) * right + sin(roll) * np.cross(aim, right))
        lateral = hips[0]
    pelvis = ankle + span * aim

    # Solve for the shoulder in the vertical plane through the planted wrist.
    roll -= 1.86 * (width - 0.185) * shift
    anchor = np.array([-width, 0.047, 0.584])
    length = hypot(0.57, 0.033, 0.01785) - 0.025 * shift + 0.005 * turn
    base = pelvis - 0.185 * cos(roll) * RIGHT
    drop = 0.185 * sin(roll)
    projected = anchor - (anchor[0] - base[0]) * RIGHT
    shoulder = joint(base, projected, UP, hypot(0.52, drop), sqrt(length**2 - (anchor[0] - base[0])**2))
    pitch = atan2(shoulder[1] - base[1], shoulder[2] - base[2]) + atan2(drop, 0.52)
    across = cos(roll) * RIGHT + sin(roll) * sagittal(-pitch)
    pose = body(pelvis, sin(pitch) * UP + cos(pitch) * FORWARD, across)
    for sign, side in sides(pose):
        side[HIP] = pelvis + 0.105 * sign * hips
        side[ANKLE] = ankle + half * sign * RIGHT
        side[KNEE] = 0.5 * (side[HIP] + side[ANKLE])
        side[TOE] = toe + half * sign * RIGHT
        side[SHOE_AXIS] = shoe
    reach(pose[3:13], anchor, [-0.57, 0, -1], PALM)
    return pose


def raise_arm(side: Points, start: Points, wrist: Points, lift: float) -> None:
    delta = wrist - start[SHOULDER]
    angle = atan2(delta[0], -delta[1])
    sweep = (pi - angle) * lift
    span = np.linalg.norm(delta) * (1 - lift) + 0.578 * lift - 0.12 * sin(pi * lift) * (1 - lift)
    z = delta[2] * (1 - lift)
    direction = sin(angle + sweep) * RIGHT - cos(angle + sweep) * UP
    target = side[SHOULDER] + sqrt(span**2 - z**2) * direction + z * FORWARD
    pole = 0.57 * (cos(sweep) * RIGHT + sin(sweep) * UP) - FORWARD
    reach(side, target, pole)
    # Unbend the wrist in the moving arm frame. Delay the palm roll until it clears the mat.
    relax = ease(sqrt(lift), 0.30, 0.78)
    lower = Rotation.from_rotvec(-sweep * FORWARD).apply(unit(target - side[ELBOW]))
    spin = (pi - angle) * glide((lift - 0.09) / 0.91, ramp=0.088)
    rotation = Rotation.from_rotvec(spin * FORWARD)
    side[HAND] = target + 0.07 * rotation.apply(unit((1 - relax) * unit(PALM) + relax * lower))
    side[GRIP_AXIS] = rotation.apply(-RIGHT)


def chest_frame(pose: Points) -> Points:
    axis = unit(pose[13 + SHOULDER] - pose[CHEST])
    up = unit(pose[CHEST] - pose[PELVIS])
    return np.array([axis, np.cross(axis, up), up])


def elbow_lead(pose: Points, start: Points, wrist: Points, lift: float) -> None:
    # Carry the wrist with the chest so the fingers approach the temple from outside.
    side = pose[13:23]
    frame = chest_frame(pose)
    axis, front, up = frame
    rotate = frame.T @ chest_frame(start)
    origin = rotate @ (wrist - start[13 + SHOULDER])
    target = pose[HEAD] + 0.125 * front + 0.136 * axis - 0.115 * up
    path = (1 - lift) * (side[SHOULDER] + origin) + lift * target + 0.08 * sin(pi * lift) * axis
    pole = (1 - lift) * (rotate @ (0.57 * RIGHT - FORWARD)) + lift * (0.96 * front + 0.30 * axis - 0.4 * up)
    reach(side, path, pole)
    relax = ease(lift, 0.16, 0.52)
    lower = unit(path - side[ELBOW])
    side[HAND] = path + 0.07 * unit((1 - relax) * unit(PALM) + relax * lower)
    thumb = -cos(lift * pi / 2) * (rotate @ RIGHT) + sin(lift * pi / 2) * (0.81 * front + 0.6 * up)
    side[GRIP_AXIS] = unit(-(1 - relax) * RIGHT + relax * thumb)


def turn(t: float, width: float = 0.218, *, temple_dip: float | None = None, countershift: float = 0) -> Points:
    pose = balanced(ease(t, 0, 0.30), ease(t, 0.31, 1), width, temple_dip or 0, countershift)
    wrist = np.array([width, 0.047, 0.584])
    if t <= 0.30:
        reach(pose[13:23], wrist, [0.57, 0, -1], PALM)
    else:
        start = balanced(1, 0, width, 0)
        if temple_dip is None:
            raise_arm(pose[13:23], start[13:23], wrist, ease(t, 0.30, 0.98))
        else:
            elbow_lead(pose, start, wrist, glide((t - 0.30) / 0.68, ramp=0.275))
    return pose


def press(start: Points, t: float, bottom: float, flare: float) -> Points:
    depth = ease(t, 0, 0.485) - ease(t, 0.515, 1)
    return plank_press(start, depth, bottom, flare=flare)


def exercise(t: float, action: Action) -> Points:
    if action == "open":
        return turn(2 * min(t, 1 - t), temple_dip=0)
    if action == "dips":
        half = min(t, 1 - t)
        dip = ease(half, 0.31, 0.405) - ease(half, 0.405, 0.50)
        return turn(min(1, half / 0.31), temple_dip=dip)
    if action == "wide":
        if t < 0.342:
            return turn(1 - t / 0.342, 0.305)
        if t > 0.658:
            return reflect(turn((t - 0.658) / 0.342, 0.305)[None])[0]
        return press(turn(0, 0.305), (t - 0.342) / 0.316, 0.173, 0.85)
    if action in ("point", "extend"):
        rise, bottom = (0.436, 0.184) if action == "point" else (0.412, 0.212)
        if t < rise:
            return press(high_reach(0), t / rise, bottom, 0.28)
        return high_reach((t - rise) / (1 - rise))
    lift = PRESSES[action]
    if t < lift.rise:
        return press(turn(0, lift.half_width), t / lift.rise, lift.bottom, lift.flare)
    return turn(min(1, 2 * min(t - lift.rise, 1 - t) / (1 - lift.rise - lift.hold)), lift.half_width)


def add_plank_turn(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: exercise(t, action), demo.seconds)
    view = (demo.yaw, 16, 0.39, 0.29, 3.78) if action in ("point", "extend") else (demo.yaw, 17, 0.65, 0, 3.61)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops, alternating=True)
