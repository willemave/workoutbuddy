"""Two equal, inextensible straps support the athlete on heels or toes."""

from math import acos, atan2, cos, hypot, pi, radians, sin, sqrt
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    FORWARD, GRIP_AXIS, HAND, RIGHT, UP, Demo, Directions, Points, add_clip, arm, body, ease,
    sagittal, sample_cycle, sides, stance, unit,
)

# From the fixed mount to the equalizer ring. The two lower straps pivot here.
TOP = 0.43
SHOULDER_HEIGHT = 0.857 + 0.52
# A free grip follows the intersection of the forearm and strap planes.
HandlePath = tuple[Points, Points, Points | None]
OVERHEAD = ("sweep", "pulldown", "circle", "fly", "fly_rollout")


class Stance(NamedTuple):
    ankle: Points
    foot: Points
    anchor: Points
    direction: int  # positive faces away


# The heel tread ends 53 mm behind the ankle. Facing away, stand on the forefoot.
HEEL = 0.08 * cos(0.285) + 0.053 * sin(0.285)
BACK = Stance(np.array([0, HEEL, 0]), forefoot(-0.285), np.array([0, 2.25, 0.83]), -1)
# On the rounded back of the shoe the contact line stays 53 mm behind the origin.
INVERTED = Stance(np.array([0, 0.083, -0.094]), forefoot(-1.2), np.array([0, 2.25, -1.06]), -1)
FRONT = Stance([0, 0.036, 0.16] - forefoot(0.39), forefoot(0.39), np.array([0, 2.25, -0.55]), 1)


class Pull(NamedTuple):
    shoulder: float  # measured from the forward reach toward the elbow path
    elbow: float
    flare: float    # zero tucks the elbow, 90 brings it out to shoulder height
    turn: float     # positive rotates the palms up
    start: float = 14
    start_turn: float = 0


PULLS = {
    "low": Pull(108, 120, 12, 0),
    "close": Pull(106, 122, 9, 0),
    "underhand": Pull(105, 119, 13, 85, start_turn=85),
    "inverted": Pull(99, 134, 12, 85, start=5, start_turn=85),
    "mid": Pull(108, 121, 34, 0),
    "rotate": Pull(105, 122, 32, 0, start_turn=-77),
    "high": Pull(105, 121, 83, -83, 5, -83),
    "curl": Pull(18, 130, 0, 87, 13, 87),
    "high_curl": Pull(7, 132, 0, 87, 8, 87),
    "reverse_curl": Pull(12, 128, 0, -87, 8, -87),
    "triceps": Pull(-19, 102, 0, -83, -19, -83),
    "reverse_triceps": Pull(-19, 102, 0, 85, -19, 85),
    "i": Pull(90, 5, 180, -87, 0, -46),
    "y": Pull(85, 5, 151, -55, 0, -46),
    "t": Pull(81, 5, 90, 5, 0, -46),
}


def pull_path(style: Pull, amount: float, *, linked: bool, rotation: float | None = None) -> Directions:
    # Linked exercises share a long-arm return between pulls.
    start, elbow, grip = (0, 0, -46) if linked else (style.start, 9, style.start_turn)
    shoulder = radians(start + (style.shoulder - start) * amount)
    forearm = shoulder - radians(elbow + (style.elbow - elbow) * amount)
    flare = radians(style.flare)
    turn = radians(grip + (style.turn - grip) * amount if rotation is None else rotation)
    pole = RIGHT * sin(flare) - UP * cos(flare)
    upper = FORWARD * cos(shoulder) + pole * sin(shoulder)
    lower = FORWARD * cos(forearm) + pole * sin(forearm)
    axis = unit(np.cross(lower, RIGHT))
    return upper, lower, axis * cos(turn) + np.cross(axis, lower) * sin(turn)


def chest_press(amount: float) -> Directions:
    # Start near shoulder height so the straps pass over the upper arms.
    start = sagittal(radians(69)) + 0.068 * RIGHT
    swing = RIGHT * sin(radians(61)) - sagittal(radians(-21)) * cos(radians(61))
    angle = radians(103) * amount
    upper = unit(start * cos(angle) + swing * sin(angle))
    return upper, sagittal(radians(59 - 12 * amount)), -RIGHT


def high_pull(lift: float, spin: float, flare: float = 0) -> Directions:
    # The high pull precedes external rotation. Lowering the elbows widens the W.
    depth, angle = radians(91) * lift, radians(73) * spin
    out = RIGHT * cos(flare) - UP * sin(flare)
    upper = FORWARD * cos(depth) + out * sin(depth)
    lower = FORWARD * cos(angle) + (UP * cos(flare) + RIGHT * sin(flare)) * sin(angle)
    return upper, unit(lower - RIGHT * 0.32 * (lift - spin)), -out


def overhead(t: float, action: str) -> HandlePath:
    lift = sin(pi * t)**2
    if action == "sweep":
        arc = 0.165 + 2.637 * lift
        return unit([sin(arc), -cos(arc), -0.16]), unit([sin(arc), -cos(arc), 0.015]), None
    if action == "pulldown":
        arc = 0.21 + 1.44 * lift
        bend = arc - 0.45 * lift
        return unit([0.15, cos(arc), sin(arc)]), unit([0.03, cos(bend), sin(bend)]), -RIGHT
    if action == "circle":
        arc = 0.48 + 1.06 * lift
        reach = 1.13 * sin(2 * pi * t)**2 if t < 0.5 else 0
        upper = UP * cos(arc) + RIGHT * sin(arc) + FORWARD * (0.26 + reach)
        lower = UP + 0.43 * RIGHT + FORWARD * (0.12 + 0.89 * reach)
        return unit(upper), unit(lower), None
    # A wide fly and overhead rollout start with the same forward reach.
    rise = lift if action == "fly" else sin(2 * pi * t)**2
    angle = 1.26 * rise
    if action == "fly" or t < 0.5:
        upper = UP * 0.36 + RIGHT * sin(angle) + FORWARD * cos(angle)
        lower = UP * 0.51 + RIGHT * sin(angle * 0.85) + FORWARD * cos(angle * 0.85)
    else:
        upper = sagittal(atan2(1, 0.36) - angle * 0.87) + 0.48 * rise * RIGHT
        lower = sagittal(atan2(1, 0.51) - angle * 0.82) + 0.44 * rise * RIGHT
    return unit(upper), unit(lower), None


def hand_offset(path: HandlePath) -> Points:
    return [0.185, SHOULDER_HEIGHT, 0] + 0.30 * path[0] + 0.35 * path[1]


def length(base: Stance, path: HandlePath, lean: float) -> float:
    width, height, reach = hand_offset(path)
    pitch = base.direction * radians(lean)
    middle = base.ankle + height * sagittal(pitch) + reach * sagittal(pi / 2 + pitch)
    return hypot(np.linalg.norm(base.anchor - middle) - TOP, width)


def square_handle(side: Points, junction: Points) -> None:
    # Each rigid handle stays square to the load even during wrist rotation.
    direction = unit(junction - side[HAND])
    axis = side[GRIP_AXIS]
    side[GRIP_AXIS] = unit(axis - np.dot(axis, direction) * direction)


def suspend(base: Stance, strap: float, path: HandlePath, *, squat: float | None = None) -> Points:
    width, height, reach = hand_offset(path)
    hips, bend = 0.857, 0.0
    if squat is not None:
        # Rotate the hand path about the hips as the torso inclines.
        hips -= 0.236 * squat
        bend = 0.185 * squat
        vertical = height - 0.857
        height = hips + cos(bend) * vertical - sin(bend) * reach
        reach = sin(bend) * vertical + cos(bend) * reach
    # The ankle, anchor and midpoint between the hands form a triangle.
    # Solving its angle makes the torso move with the pull, without slack.
    radius = hypot(height, reach)
    span = TOP + sqrt(strap**2 - width**2)
    anchor = base.anchor - base.ankle
    distance = np.linalg.norm(anchor)
    angle = acos((radius**2 + distance**2 - span**2) / (2 * radius * distance))
    pitch = atan2(anchor[2], anchor[1]) + base.direction * angle - atan2(reach, height)
    up, forward = sagittal(pitch), sagittal(pitch + pi / 2)
    middle = height * up + reach * forward
    junction = base.anchor + TOP * unit(middle - anchor)
    pelvis = base.ankle + hips * up
    if squat is not None:
        up, forward = sagittal(pitch + bend), sagittal(pitch + bend + pi / 2)
    pose = body(pelvis, up)
    pose[23] = base.anchor
    upper, lower, thumb = path
    for sign, side in sides(pose):
        if squat is None:
            stance(side, base.ankle + sign * 0.115 * RIGHT, forward, base.foot)
        else:
            stance(side, base.ankle + sign * 0.172 * RIGHT, [sign * 0.19, 0, 1])
        basis = np.column_stack([sign * RIGHT, up, forward])
        if thumb is None:
            hand = base.ankle + middle + sign * width * RIGHT
            axis = sign * np.cross(basis @ lower, junction - hand)
            arm(side, basis @ upper, basis @ lower, axis)
        else:
            arm(side, basis @ upper, basis @ lower, basis @ thumb)
            square_handle(side, junction)
    return pose


def add_suspension(library: dict, demo: Demo, *, arms: str, lean: float) -> None:
    sequence = {
        "y_t": ("y", "t"), "high_y": ("high", "y"), "high_curl_pair": ("high", "curl"),
        "row_series": ("low", "high", "mid"),
    }
    moves = sequence.get(arms, (arms,))
    if arms == "inverted":
        base, low, high = INVERTED, 80, 84
        view = (demo.yaw, 4, 0.94, -0.74, 4.2)
    elif arms in (*OVERHEAD, "chest", "triceps", "reverse_triceps", "chest_triceps"):
        base, low, high = FRONT, 20, 32
        view = (demo.yaw, 5, 1.11, 0.43, 4.45)
    else:
        base, low, high = BACK, 35, 52
        view = (demo.yaw, 5, 1.11, -0.065, 4.45)
    if type(lean) not in (int, float) or not low <= lean <= high:
        raise ValueError(f"Use an initial lean of {low}–{high} degrees from vertical")

    def path(t: float) -> HandlePath:
        if arms in OVERHEAD:
            return overhead(t, arms)
        if arms == "face":
            u = min(t, 1 - t)
            return high_pull(ease(u, 0.004, 0.333), ease(u, 0.252, 0.492))
        if arms == "l_w":
            lift = sin(2 * pi * t)**2
            return high_pull(lift, lift, 0.58 * lift if t > 0.5 else 0)
        if arms == "chest_triceps":
            lift = sin(2 * pi * t)**2
            if t <= 0.5:
                return chest_press(lift)
            return chest_press(0)[0], sagittal(radians(59 - 94 * lift)), -RIGHT
        phase = t * len(moves)
        amount = sin(pi * phase)**2
        if arms == "chest":
            return chest_press(amount)
        action = moves[min(int(phase), len(moves) - 1)]
        if arms == "high_curl_pair":
            # Turn the handles through the long-arm return. Turning while
            # curling would put the wrist across the line of tension.
            turn = 87 - 170 * ease(sin(pi * phase), -0.51, 0.51)
            return pull_path(PULLS[action], amount, linked=True, rotation=turn)
        return pull_path(PULLS[action], amount, linked=len(moves) > 1)

    strap = length(base, path(0), lean)
    poses = sample_cycle(lambda t: suspend(base, strap, path(t)), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, surface="floor", prop="straps", stops=demo.stops)
