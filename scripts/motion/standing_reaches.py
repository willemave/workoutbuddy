"""Standing reaches with weight over both feet or transferring to one leg."""

from math import cos, pi, sin
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from glute_bridges import hands_on_waist
from kinematics import (
    ANKLE, CHEST, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP, WRIST,
    ClipOptions, Demo, Points, add_clip, arm, body, ease, reach, sagittal, sides, unit,
)
from knee_pulls import joined_swing
from mobility import hands_at_ears
from standing_targets import WIDTH, Lift, cycle, raised_leg
from steps import foot, turn_foot

Action = Literal["hinge", "bend", "chop", "hold", "cross", "twist", "diagonal"]


def stance(pose: Points, width: float, angle: float, x: float, height: float, z: float) -> Lift:
    for sign, side in sides(pose):
        foot(side, sign * width)
        turn_foot(side, sign * angle)
    poles = np.array([[-sin(angle), 0, cos(angle)], [sin(angle), 0, cos(angle)]])
    return Lift(pose, poles, np.zeros(2), (x, height, z))


def hinge(t: float) -> Lift:
    back = sin(pi * t)**2
    pitch = -0.057 + 0.642 * back
    pose = body([0, 0, 0], sagittal(pitch))
    hands_on_waist(pose)
    return stance(pose, 0.141, 0.102, 0, 0.927 - 0.092 * back, 0.061 - 0.085 * back)


def curve(t: float) -> float:
    return 0.517 * ease(min(t, 1 - t), 0.125, 0.483)


def bend(t: float) -> Lift:
    # The shoulders and reaching arm follow the tangent to the spinal arc.
    angle = curve(t)
    arc = 0.76 * angle
    tangent = arc + angle / 2
    up = cos(tangent) * UP + sin(tangent) * RIGHT
    across = cos(tangent) * RIGHT - sin(tangent) * UP
    pose = body([0, 0, 0], np.sinc(angle / (2 * pi)) * (cos(arc) * UP + sin(arc) * RIGHT))
    pose[HEAD] = pose[CHEST] + 0.218 * up
    swing = ease(min(t, 1 - t), 0, 0.328)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        a = 2.83 - (2.65 * swing if sign < 0 else tangent)
        b = 2.92 - (3.13 * swing if sign < 0 else tangent)
        arm(side, unit(cos(a) * up + sign * sin(a) * across + 0.13 * FORWARD),
            unit(cos(b) * up + sign * sin(b) * across + 0.28 * FORWARD), FORWARD)
    return stance(pose, 0.235, 0.19, 0.084 * swing, 0.914, 0.042)


def chop(t: float) -> Lift:
    depth = ease(min(t, 1 - t), 0, 0.455)
    turn = 0.77 - 1.3 * depth
    pose = body([0, 0, 0], sagittal(0.061 + 0.493 * depth))
    joined_swing(pose, 0, 0.754 + 1.216 * depth, 0.312 + 1.198 * depth)
    upper = [CHEST, HEAD, 7, 8, 9, 10, 12, 17, 18, 19, 20, 22]
    pose[upper] = Rotation.from_rotvec(turn * UP).apply(pose[upper])
    return stance(pose, 0.447, 0.34, 0.116 - 0.487 * depth, 0.837 - 0.182 * depth, 0.022)


def hold(t: float) -> Lift:
    phase = min(t, 1 - t)
    lift = ease(phase, 0.118, 0.27)
    pose = body([0, 0, 0], sagittal(0.058))
    for sign, side in sides(pose):
        arm(side, unit([sign * (0.29 + 0.62 * lift), -1, 0.05]),
            unit([sign * (0.135 + 0.54 * lift), -1, 0.37]), FORWARD)
    planted = stance(pose, 0.112, 0, -0.112 * ease(phase, 0, 0.114), 0.924, 0.048)
    foot(pose[13:23], 0.112 - 0.03 * lift**2, 0.183 * lift, 0.16 - 0.22 * lift**2, 0.64 * lift)
    return planted


def turning(pitch: float, yaw: float, depth: float = 0) -> tuple[Points, Points, Points]:
    up = sagittal(pitch)
    across = cos(yaw) * RIGHT - sin(yaw) * np.cross(RIGHT, up)
    pose = body([0, 0, depth], up)
    foot(pose[3:13], -WIDTH)
    pose[3 + SHOE_AXIS] = RIGHT
    return pose, up, across


def twist(t: float) -> Lift:
    # Two turns on both feet, then lift only on the third turn.
    yaw = 0.647 * sin(3 * pi * t)
    phase = max(0, 3.0 * t - 2)
    raise_knee = sin(pi * phase)**2
    pose, up, across = turning(0.063 + 0.25 * raise_knee, yaw)
    forward = np.cross(across, up)
    for sign, side in sides(pose):
        side[HIP] = 0.105 * sign * (cos(0.2 * yaw) * RIGHT - sin(0.2 * yaw) * FORWARD)
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        stretch = raise_knee if sign < 0 else 0
        arm(side, unit(sign * across * (1 - 0.266 * stretch) + (0.6 + 0.075 * stretch) * forward
                       - (0.28 - 0.373 * stretch) * up),
            unit(-sign * across * (1 - 0.290 * stretch) + (0.34 - 0.073 * stretch) * forward
                 + (0.19 - 0.841 * stretch) * up), up)
    pole, air = raised_leg(pose, "front", 0.5 - abs(phase - 0.5))
    transfer = ease(t, 0.54, 0.683) - ease(t, 0.95, 1)
    return Lift(pose, np.stack([FORWARD - 0.12 * RIGHT, pole]), np.array([0, air]),
                (-WIDTH * transfer, 0.905 + 0.009 * raise_knee, 0.066))


def cross(t: float) -> Lift:
    phase = min(t, 1 - t)
    lift = sin(pi * phase)**2
    pose, up, across = turning(0.06 + 0.352 * lift, 0.60 * lift)
    hands_at_ears(pose, across, up, 0, 0.33 * FORWARD - 0.33 * UP, FORWARD)
    side = pose[3:13]
    pull = ease(phase, 0, 0.464)
    high, low = side[WRIST].copy(), side[SHOULDER] + [0.171, -0.227, 0.4684]
    direction = unit(side[HAND] - side[WRIST])
    target = unit([0.50, -0.41, 0.751])
    # Clear the ear before turning the hand toward the raised shoe.
    wrist = high + (low - high) * pull + sin(pi * pull) * (0.093 * FORWARD - 0.079 * RIGHT)
    reach(side, wrist, -across + 0.33 * FORWARD - 0.33 * UP,
          unit(direction * (1 - pull) + target * pull + RIGHT * (0.58 * sin(pi * pull))))
    side[GRIP_AXIS] = unit(side[GRIP_AXIS] * (1 - pull) - UP * pull)
    pole, air = raised_leg(pose, "kick", phase)
    return Lift(pose, np.stack([FORWARD - 0.12 * RIGHT, pole]), np.array([0, air]),
                (-WIDTH * ease(phase, 0, 0.096), 0.902 + 0.012 * lift, 0.066 + 0.02 * lift))


def diagonal(t: float) -> Lift:
    phase = sin(pi * t)**2
    high = phase**1.47
    low = (1 - phase)**1.38
    pitch = 0.112 + 1.185 * low + 0.126 * high
    yaw = -0.63 * low + 0.635 * high
    pose, _, across = turning(pitch, yaw, -0.18 * low)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
    # Guide the free hand outside the rising knee as the arms change places.
    pass_by = sin(pi * phase)
    arm(pose[13:23], unit([0.45 - 0.706 * low + 0.51 * pass_by, -1 + 0.48 * high, 0.07 - 0.49 * low - 0.89 * high]),
        unit([0.26 - 0.48 * low, -1 + 0.33 * high, 0.48 - 0.77 * low - 1.08 * high]), -RIGHT)
    arm(pose[3:13], unit([-0.52 - 0.39 * low + 0.74 * high, -1 + 1.38 * low + 1.13 * high - 0.58 * pass_by,
                         0.19 - 1.5 * low + 0.78 * high]),
        unit([-0.32 - 0.38 * low + 0.78 * high, -1 + 1.48 * low + 1.001 * high - 0.41 * pass_by,
              0.55 - 1.72 * low + 0.45 * high]), RIGHT)
    # Flex the free knee as the toe passes under the hip so the tread clears the floor.
    leg = pose[13:23]
    free = ease(phase, 0.025, 0.405)
    hip = -0.502 + 2.51 * phase
    bend = 0.765 - 0.531 * phase + 1.07 * pass_by
    foot(leg, 0.133, 0.165 * phase, -0.754 + 0.84 * phase**2, 1.025)
    swing = leg[HIP] - 0.43 * (sagittal(-hip) + sagittal(bend - hip))
    leg[ANKLE] += (swing - leg[ANKLE]) * free
    leg[TOE] = leg[ANKLE] + forefoot((1 - free) * 1.025 + (bend - hip + 0.062) * free)
    leg[SHOE_AXIS] = RIGHT
    poles = np.stack([FORWARD - 0.114 * RIGHT, sagittal(pi / 2 - hip + bend / 2)])
    return Lift(pose, poles, np.array([0, free]), (-WIDTH, 0.912 - 0.1787 * low, 0.064 + 0.012 * high))


def add_reach(library: dict, demo: Demo, *, action: Action) -> None:
    motion, alternating = {
        "hinge": (hinge, False), "bend": (bend, True), "chop": (chop, False),
        "hold": (hold, True), "twist": (twist, True), "cross": (cross, False), "diagonal": (diagonal, False),
    }[action]
    times = np.linspace(0, 1, round(144 * demo.seconds), endpoint=False)
    poses = cycle([motion(t) for t in times], demo.seconds, alternating)
    options: ClipOptions = {}
    if action == "bend":
        options.update(lateralBend=[curve(t) for t in np.linspace(0, 1, len(poses))])
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 1.01, 0.06, 3.93), demo.cues,
             stops=demo.stops, surface="floor", alternating=alternating, **options)
