"""Medicine ball paths. Segment angles are measured forward from the spine."""

from functools import partial
from math import cos, pi, sin, sqrt
from typing import Literal

import numpy as np

from back_line import extension_pose
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, RIGHT, SHOULDER, TOE, UP, WRIST, ClipOptions, Demo, Points,
    add_clip, body, ease, kneel, sagittal, sample_cycle, sides, stance, unit,
)
from knee_pulls import step as knee_pull
from lower_body import hinge, rear_lunge
from mobility import feet_planted_on_mat
from momentum import balance_carry, balance_lift, balance_stride, center_of_mass, stride_poles
from squats import GOBLET, STANDARD, planted
from steps import Step, stride
from strikes import pivot


PALM_OFFSET = 0.0046
GRIP = 0.1472


def arm_lengths(flare: float, clearance: float) -> tuple[float, float, float]:
    # The ball sits 7.5 mm back from the palm landmark, over the heel of the hand.
    reach = 0.35 - 0.0075
    span = clearance * cos(flare) + reach * sin(flare)
    length = sqrt(0.30**2 - (span - 0.185) ** 2)
    return span, length, reach * cos(flare) - clearance * sin(flare)


def hold(pose: Points, up: Points, turn: float, upper: float, lower: float, flare: float,
         *, clearance: float = GRIP) -> None:
    # Two forearms converge on opposite sides of a 230 mm ball. Solve the
    # hands together so the wrists stay straight through the whole arc.
    across = cos(turn) * RIGHT - sin(turn) * np.cross(RIGHT, up)
    forward = np.cross(across, up)
    direction = cos(lower) * up + sin(lower) * forward
    thumb = np.cross(direction, across)
    span, length, reach = arm_lengths(flare, clearance)
    elbows = pose[CHEST] + length * (cos(upper) * up + sin(upper) * forward)
    pose[23] = elbows + reach * direction - PALM_OFFSET * thumb
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        side[ELBOW] = elbows + sign * span * across
        forearm = cos(flare) * direction - sign * sin(flare) * across
        side[WRIST] = side[ELBOW] + 0.28 * forearm
        side[HAND] = side[ELBOW] + 0.35 * forearm
        side[GRIP_AXIS] = thumb


def press(pose: Points, lift: float, drop: float = 0) -> None:
    upper = 2.60 - 2.52 * lift + 0.23 * drop
    lower = 0.44 + 0.095 * sin(pi * lift) - 0.42 * lift + 2.18 * drop
    hold(pose, unit(pose[CHEST] - pose[0]), 0, upper, lower, 0.305 - 0.245 * lift - 0.135 * drop)


def squat_press(t: float) -> Points:
    depth = ease(t, 0.015, 0.36) - ease(t, 0.37, 0.70)
    lift = ease(t, 0.455, 0.719) - ease(t, 0.746, 0.995)
    pose = GOBLET.pose(depth)
    press(pose, lift)
    return pose


def curl_press(t: float) -> Points:
    curl = ease(t, 0, 0.23) - ease(t, 0.77, 1)
    lift = ease(t, 0.25, 0.49) - ease(t, 0.51, 0.75)
    pose = GOBLET.pose(0)
    press(pose, lift, 1 - curl)
    return pose


def extension(t: float) -> Points:
    bend = ease(t, 0.01, 0.50) - ease(t, 0.52, 0.99)
    pose = STANDARD.pose(0)
    hold(pose, UP, 0, 0.06, 0.05 - 2.22 * bend, 0.060 + 0.13 * bend)
    return pose


def seated(t: float) -> Points:
    up = sagittal(-0.63)
    pose = body([0, 0.1138, 0], up)
    pose[HEAD] = pose[CHEST] + 0.05 * up + 0.168 * sagittal(-0.28)
    for sign, side in sides(pose):
        stance(side, [sign * 0.142, 0.08, 0.59], [sign * 0.035, 1, 0])
    turn = 0.695 * (ease(t, 0, 0.5) - ease(t, 0.5, 1))
    hold(pose, up, turn, 2.76, 1.10, 0.286)
    return pose


def pivot_twist(t: float) -> Points:
    roll = ease(t, 0.01, 0.35) - ease(t, 0.62, 0.99)
    pivot_turn = ease(t, 0.065, 0.446) - ease(t, 0.548, 0.93)
    turn = ease(t, 0.055, 0.5) - ease(t, 0.5, 0.945)
    yaw = 0.47 * pivot_turn
    hips = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    pose = body([0.072 * turn, 0.891, -0.005 - 0.020 * turn], UP, hips)
    for sign, side in sides(pose):
        pivot(side, sign * 0.224, -0.68 * pivot_turn if sign < 0 else 0, 0.6 * roll if sign < 0 else 0)
        stance(side, side[ANKLE], [sign * 0.12 + 0.72 * pivot_turn, 0, 1], side[TOE] - side[ANKLE])
    hold(pose, UP, 1.12 * turn, 1.687, 1.48, 0.11)
    return pose


def wood_chop(t: float) -> Points:
    high = ease(t, 0, 0.24) - ease(t, 0.245, 0.651)
    low = ease(t, 0.249, 0.65) - ease(t, 0.684, 1)
    yaw = 0.827 * high - 0.636 * low
    tilt = 0.055 + 0.33 * low
    pose = planted(0.897 - 0.201 * low, 0.033 + 0.124 * low, tilt, 0.285, 0.39, 0.412)
    hold(pose, sagittal(tilt), yaw, 2.15 - 0.89 * high + 0.168 * low, 1.77 - 0.98 * high + 0.248 * low, 0.16)
    return pose


def deep_sweep(t: float, circle: bool = False) -> Points:
    depth = ease(t, 0, 0.50) - ease(t, 0.50, 1)
    tilt = 0.058 + 0.882 * depth
    pose = planted(0.896 - 0.439 * depth, 0.021 + 0.166 * depth, tilt, 0.341, 0.56, 0.71)
    arc = 0.11 + 2.986 * depth - tilt
    turn = 0.82 * sin(2 * pi * t) * (1 - depth**3) if circle else 0
    hold(pose, sagittal(tilt), turn, arc, arc - 0.075 - 0.10 * depth, 0.091 - 0.148 * depth)
    return pose


def figure_eight(t: float) -> Points:
    low = sin(2 * pi * t) ** 2
    tilt = 0.04 + 0.23 * low
    pose = planted(0.893 - 0.17 * low, 0.021 + 0.105 * low, tilt, 0.28, 0.37, 0.393)
    lift = 1.79 - 0.872 * cos(4 * pi * t) - tilt
    hold(pose, sagittal(tilt), 0.763 * cos(2 * pi * t + pi / 4), lift, lift - 0.285, 0.157)
    return pose


def chest_extension(t: float) -> Points:
    pose = feet_planted_on_mat()
    press = ease(t, 0, 0.223) - ease(t, 0.779, 1)
    bend = ease(t, 0.234, 0.494) - ease(t, 0.50, 0.767)
    # Allow the upper back to roll as the arms clear the mat.
    tilt = 0.029 + 0.0044 * sin(pi * press)
    pose[CHEST] = pose[0] + 0.52 * sagittal(tilt - pi / 2)
    hold(
        pose,
        -FORWARD,
        0,
        2.89 - 1.353 * press,
        1.09 + 0.38 * press - 1.75 * bend,
        0.32 - 0.25 * press + 0.073 * bend,
    )
    return pose


def half_kneeling(t: float) -> Points:
    pose = body([0, 0.06021 + sqrt(0.43**2 - 0.018**2), 0.018])
    kneel(pose[3:13], np.array([-0.105, 0.06021, 0]))
    stance(pose[13:23], [0.185, 0.08, 0.468], [0.135, 1, 1])
    drop = ease(t, 0.02, 0.452) - ease(t, 0.53, 0.99)
    hold(pose, UP, 0.72 - 1.37 * drop, 0.985 + 1.71 * drop, 0.712 + 1.67 * drop, 0.13)
    return pose


def step(t: float, action: str) -> Step:
    if action == "hinge":
        legs = hinge(t, deadlift=True)
    elif action == "press":
        legs = rear_lunge(min(1, t / 0.606), "reverse")
    else:
        phase = t / 0.635 if t < 0.3175 else max(0.5, 1 - (1 - t) / 0.635)
        legs = rear_lunge(phase, "reverse")
    pose = legs.pose
    before = center_of_mass(pose[None])[0, 1]
    up = unit(pose[CHEST])
    if action == "hinge":
        angle = np.arccos(up[1])
        hold(pose, up, 0, 2.84 - angle, 2.48 - angle, 0.145)
    elif action == "press":
        lift = ease(t, 0.602, 0.788) - ease(t, 0.80, 1)
        press(pose, lift)
    else:
        turn = ease(t, 0.315, 0.501) - ease(t, 0.511, 0.684)
        if action == "long":
            out = ease(t, 0.093, 0.29) - ease(t, 0.733, 0.919)
            hold(pose, up, -0.792 * turn, 2.60 - 0.96 * out, 0.44 + 0.91 * out, 0.305 - 0.193 * out)
        else:
            hold(pose, up, -0.826 * turn, 2.54, 0.638, 0.298)
    x, y, z = legs.support
    return Step(pose, (x, y + center_of_mass(pose[None])[0, 1] - before, z), legs.knee_bias)


def separate_press(t: float) -> Points:
    depth = ease(t, 0, 0.246) - ease(t, 0.265, 0.493)
    lift = ease(t, 0.505, 0.748) - ease(t, 0.753, 1)
    pose = GOBLET.pose(depth)
    press(pose, lift)
    return pose


BallPull = Literal["knee", "curtsy"]


def descending(t: float, action: BallPull) -> Step:
    pose, (x, y, z), bias = knee_pull(t, "front") if action == "knee" else rear_lunge(t, "curtsy", width=0.135)
    before = center_of_mass(pose[None])[0, 1]
    pull = ease(min(t, 1 - t), 0.024, 0.481)
    up = unit(pose[CHEST])
    # Advance pressure from the front heel as the ball sweeps past the knee.
    if action == "curtsy":
        hold(pose, up, -0.831 * pull, 0.109 + 2.126 * pull, 0.078 + 1.833 * pull, 0.111)
    else:
        # Raise the free ankle and toe together as the trunk bends toward the knee.
        pose[15:17, 1] += 0.035 * pull
        up = sagittal(np.arccos(up[1]) + 0.13 * pull)
        pose[HEAD] += 0.52 * up - pose[CHEST]
        pose[CHEST] = 0.52 * up
        hold(pose, up, -0.291 * pull, 0.012 + 2.258 * pull, 0.095 + 1.135 * pull, 0.094 + 0.055 * pull)
    height = y + center_of_mass(pose[None])[0, 1] - before
    return Step(pose, (x, height, z + (0.069 if action == "curtsy" else 0.018)), bias)


def pull_down(seconds: float, action: BallPull) -> Points:
    times = np.linspace(0, 1, round(144 * seconds), endpoint=False)
    poses, path, bias = map(np.stack, zip(*(descending(t, action) for t in times), strict=True))
    poses = balance_stride(poses, path, bias, seconds, alternating=False)[:-1]
    poses[:, 23] += poses[:, 0]
    return balance_carry(poses, seconds, path, (23,), stride_poles(poses, bias), load=0.045, alternating=False)


def add_ball(library: dict, demo: Demo, *, action: str) -> None:
    options: ClipOptions = {"prop": "medicineBall", "surface": "floor"}
    seconds = demo.seconds
    if action in ("knee", "curtsy"):
        track = pull_down(seconds, action)
    elif action in {"hinge", "press", "long", "tight"}:
        track = stride(lambda t: step(t, action), seconds)
        # The stepping solver positions the upper body relative to the pelvis.
        track[:, 23] += track[:, 0]
        options["alternating"] = True
    elif action == "superman":
        poses = []
        bends = []
        for t in np.linspace(0, 1, round(seconds * 144) + 1):
            lift = ease(t, 0, 0.425) - ease(t, 0.575, 1)
            pose, bend = extension_pose(lift, "ball")
            hold(pose, FORWARD, 0, 0.055 - 0.158 * lift, -0.015 - 0.054 * lift, 0.282)
            poses.append(pose)
            bends.append(bend)
        track = np.stack(poses)
        options.update(surface="mat", matOffset=0.065, spineBend=bends)
    elif action in {"seated", "kneeling", "chest"}:
        move = {"seated": seated, "kneeling": half_kneeling, "chest": chest_extension}[action]
        track = sample_cycle(move, seconds)
        options.update(surface="mat", alternating=action == "seated", headOnMat=action == "chest")
    elif action == "pivot":
        track = sample_cycle(pivot_twist, seconds)
        options["alternating"] = True
    else:
        paths = {
            "squat_press": (squat_press, GOBLET.knees),
            "separate_press": (separate_press, GOBLET.knees),
            "curl_press": (curl_press, GOBLET.knees),
            "extension": (extension, STANDARD.knees),
            "wood_chop": (wood_chop, 0.412),
            "sweep": (deep_sweep, 0.71),
            "circle": (partial(deep_sweep, circle=True), 0.71),
            "eight": (figure_eight, 0.393),
        }
        move, knees = paths[action]
        track = balance_lift(sample_cycle(move, seconds), seconds, knees, grips=(23,), load=0.045)
        options["alternating"] = action == "wood_chop"
    add_clip(
        library,
        demo.key,
        seconds,
        track,
        (demo.yaw, 12, 0.88, 0.065, 4.20),
        demo.cues,
        stops=demo.stops,
        **options,
    )
