"""Dumbbell work from a standing stance or a lateral step."""

from collections.abc import Callable
from functools import partial
from math import asin, cos, pi, sin, sqrt
from typing import Literal, TypeGuard, get_args

import numpy as np

from dumbbell_hinges import FIXED
from dumbbells import STANCE, TURN, curl_path
from dynamics import forefoot
from kinematics import (
    FORWARD, GRIP_AXIS, PELVIS, RIGHT, SHOULDER, UP, Demo, Points, add_clip, arm, ease,
    reach, sagittal, sample_cycle, sides, stance, unit,
)
from momentum import balance_carry, balance_lift, balance_stride, stride_poles
from presses import full_press
from squats import planted
from steps import Step, lateral_step
from upper_body import lateral_raise, press_arm, rise_and_fall


def overhand(t: float) -> Points:
    pose = STANCE.pose(0)
    turn = -TURN * (ease(t, 0, 0.17) - ease(t, 0.564, 0.971))
    amount = rise_and_fall((t - 0.156) / 0.844, 0.464) if t > 0.156 else 0
    for sign, side in sides(pose):
        arm(side, *curl_path(sign, amount, turn, 0))
    return pose


def circles(t: float) -> Points:
    pose = STANCE.pose(0)
    u = 2 * min(t, 1 - t)
    lift = rise_and_fall(u, 0.5)
    spread = 0.815 * (ease(u, 0.20, 0.65) - ease(u, 0.76, 1))
    for sign, side in sides(pose):
        arm(side, *curl_path(sign, lift, TURN * ease(lift, 0, 0.79), spread))
    return pose


def wide_and_hammer(t: float) -> Points:
    pose = STANCE.pose(0)
    lift = rise_and_fall((2 * t) % 1, 0.464)
    spread = lift if t < 0.5 else 0
    for sign, side in sides(pose):
        arm(side, *curl_path(sign, lift, TURN * spread, 0.79 * spread))
    return pose


def open_curl(t: float) -> Points:
    pose = STANCE.pose(0)
    angle = -0.252 + 1.167 * rise_and_fall(t, 0.474)
    for sign, side in sides(pose):
        arm(side, *curl_path(sign, 0.51, pi / 2, angle))
    return pose


def rotate_out(pose: Points, amount: float) -> None:
    # Turn about the upper arm so elbow flexion stays fixed as the palms open.
    angle = -0.070 + 1.22 * amount
    for sign, side in sides(pose):
        upper = unit([sign * 0.023, -1, 0])
        outside = unit([sign, 0.023, 0])
        lower = unit(cos(angle) * FORWARD + sin(angle) * outside - 0.25 * upper)
        thumb = cos(angle) * outside - sin(angle) * FORWARD
        arm(side, upper, lower, thumb)


def cuff(t: float) -> Points:
    pose = STANCE.pose(0)
    rotate_out(pose, rise_and_fall(t, 0.46))
    return pose


LIGHT_PAIR = 0.09
StepLift = Literal["step_turn", "quick_turn", "step_curl"]


def is_step_lift(action: str) -> TypeGuard[StepLift]:
    return action in get_args(StepLift)


def step_arms(t: float, action: StepLift) -> Step:
    frame = lateral_step(t, "loaded" if action == "step_turn" else "short")
    amount = sin(pi * t)**2
    if action == "step_curl":
        for sign, side in sides(frame.pose):
            arm(side, *curl_path(sign, 1 - amount, TURN, 0.429))
    else:
        rotate_out(frame.pose, amount)
    return frame


def step_track(action: StepLift, seconds: float) -> Points:
    frames = [step_arms(t, action) for t in np.linspace(0, 1, round(144 * seconds), endpoint=False)]
    poses, path, bias = map(np.stack, zip(*frames))
    poses = balance_stride(poses, path, bias, seconds, alternating=True)[:-1]
    poles = stride_poles(poses, bias)
    return balance_carry(poses, seconds, path, (10, 20), poles, load=LIGHT_PAIR, alternating=True)


def cuban(t: float) -> Points:
    pose = STANCE.pose(0)
    # Row, rotate in place with the elbows level, then press. Reverse in order.
    time = 1 - abs(2 * t - 1)
    pull = ease(time, 0, 0.31)
    turn = 0.415 + (pi - 0.415) * ease(time, 0.28, 0.72)
    press = ease(time, 0.7, 1)
    height = -1.467 * (1 - pull) + 1.42 * press
    for sign, side in sides(pose):
        outward = sign * RIGHT
        plane = cos(0.21) * outward + sin(0.21) * FORWARD
        front = cos(0.21) * FORWARD - sin(0.21) * outward
        upper = unit(cos(height) * plane + sin(height) * UP + 0.282 * (1 - pull) * FORWARD)
        lower = unit(sin(turn) * front - cos(turn) * UP - 0.39 * sin(pi * pull) * outward)
        arm(side, upper, lower, -plane)
    return pose


def serve(t: float) -> Points:
    pose = STANCE.pose(0)
    for sign, side in sides(pose):
        lift = rise_and_fall(t, 0.51) if sign > 0 else 0
        angle = 0.112 + lift * 1.33
        elbow = 2.005 - 0.34 * lift
        upper = unit([sign * 0.184, -cos(angle), sin(angle)])
        forearm = unit([sign * 0.049, -cos(elbow), sin(elbow)])
        arm(side, upper, forearm, sign * RIGHT)
    return pose


def horizontal(t: float) -> Points:
    pose = STANCE.pose(0)
    lift = rise_and_fall(t, 0.46)
    angle = -0.832 + 1.029 * lift
    for sign, side in sides(pose):
        upper = unit([sign * 0.608, -0.123, 1])
        lower = unit([sign * sin(angle), 0.09, cos(angle)])
        arm(side, upper, lower, UP)
    return pose


def kickback(t: float) -> Points:
    pose = FIXED.pose(1)
    angle = 0.097 - 1.552 * rise_and_fall(t, 0.475)
    for sign, side in sides(pose):
        upper = unit([sign * 0.349, -0.125, -1])
        lower = unit([sign * 0.226, -cos(angle), sin(angle)])
        arm(side, upper, lower)
    return pose


def arm_radii(inward: float) -> tuple[float, float]:
    # Shoulder centres are 370 mm apart. Keep the hands 122 mm apart on the bar.
    return sqrt(0.30**2 - inward**2), sqrt(0.35**2 - (0.124 - inward)**2)


def hold_short_bar(pose: Points, upper: float, lower: float, inward: float = 0.057) -> None:
    radius, reach = arm_radii(inward)
    for sign, side in sides(pose):
        humerus = -inward * sign * RIGHT + radius * sagittal(upper)
        forearm = (inward - 0.124) * sign * RIGHT + reach * sagittal(lower)
        arm(side, humerus / 0.30, forearm / 0.35)
        side[GRIP_AXIS] = -sign * RIGHT
    pose[23] = (pose[10] + pose[20]) / 2


def shared(t: float, *, presses: bool = False) -> Points:
    pose = STANCE.pose(0)
    # A full press takes longer than bending just the elbows.
    pressing = presses and t < 0.55
    cycle = t
    if presses:
        cycle = t * 2 / 0.55 if pressing else (t - 0.55) * 2 / 0.45
    bend = rise_and_fall(cycle % 1, 0.525)
    upper = 0.047
    inward = 0.057
    if pressing:
        radius, reach = arm_radii(inward)
        upper += 2.328 * bend
        forward = (radius + reach) * sin(0.047) + 0.243 * bend
        lower = asin((forward - radius * sin(upper)) / reach)
    else:
        inward -= 0.032 * bend
        lower = upper - 2.20 * bend
    hold_short_bar(pose, upper, lower, inward)
    return pose


def around_world(t: float, *, base: Literal["tall", "hinge", "staggered"]) -> Points:
    sweep = sin(pi * t)**2
    # In the combined rear fly, the trunk reaches its lowest point each time the arms form a T.
    hinge = sin(2 * pi * t)**2 if base == "hinge" else 0
    width = 0.157 if base == "staggered" else 0.214
    pose = planted(0.919 - 0.065 * hinge, 0.018 + 0.205 * hinge, 0.021 + 1.119 * hinge, width, 0.09, STANCE.knees)
    if base == "staggered":
        foot = forefoot(0.53)
        stance(pose[13:23], [0.149, 0.036, -0.052] - foot, [0.08, 0, 1], foot)
    upper = 0.363 + 2.452 * sweep
    lower = 0.148 + 3.231 * sweep
    for sign, side in sides(pose):
        side[SHOULDER] += 0.026 * sweep * UP
        across = sign * RIGHT
        humerus = sin(upper) * across - cos(upper) * UP + (0.11 - 0.18 * hinge) * FORWARD
        forearm = sin(lower) * across - cos(lower) * UP + (0.354 - 0.24 * sweep - 0.043 * hinge) * FORWARD
        arm(side, unit(humerus), unit(forearm), cos(lower) * across + sin(lower) * UP)
    return pose


def standing_fly(t: float, *, alternating: bool) -> Points:
    pose = STANCE.pose(0)
    for sign, side in sides(pose):
        lift = rise_and_fall(t, 0.477) if sign > 0 or not alternating else 0
        across = sign * RIGHT
        angle = pi - 0.162 - 1.105 * lift
        # Only a single working hand can cross the midline.
        upper = 0.345 - (0.724 if alternating else 0.43) * lift
        lower = 0.267 - (0.991 if alternating else 0.249) * lift
        arm(side, unit(sagittal(angle) + upper * across), unit(sagittal(angle - 0.445) + lower * across), across)
    return pose


def single_press(t: float) -> Points:
    pose = STANCE.pose(0)
    press_arm(pose[13:23], 1, full_press(t), "forward")
    free = pose[3:13]
    reach(free, pose[PELVIS] + [-0.204, 0.058, -0.025], [-0.8, 0, -1], [0.404, -1.17, 1])
    free[GRIP_AXIS] = unit([-0.28, -1, 1.17])
    return pose


ARCS: dict[str, Callable[[float], Points]] = {
    "around": partial(around_world, base="tall"),
    "fly_around": partial(around_world, base="hinge"),
    "staggered_around": partial(around_world, base="staggered"),
}
FLIES: dict[str, Callable[[float], Points]] = {
    "standing_fly": partial(standing_fly, alternating=False),
    "alternating_fly": partial(standing_fly, alternating=True),
}
PAIRED: dict[str, Callable[[float], Points]] = {
    **ARCS, **FLIES,
    "overhand": overhand, "circles": circles, "open": open_curl,
    "serve": serve, "horizontal": horizontal, "kickback": kickback,
    "wide_and_hammer": wide_and_hammer, "raise": lateral_raise,
    "cuff": cuff, "cuban": cuban,
}


def add_arms(library: dict, demo: Demo, *, action: str) -> None:
    if action in ("extension", "press_twice"):
        poses = sample_cycle(lambda t: shared(t, presses=action == "press_twice"), demo.seconds)
        poses = balance_lift(poses, demo.seconds, STANCE.knees, grips=(23,), load=0.15, support_z=0.075)
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 4, 1.07, 0.05, 4.17), demo.cues,
                 prop="shortBar", surface="floor", stops=demo.stops)
        return
    if action == "single_press":
        poses = sample_cycle(single_press, demo.seconds)
        poses = balance_lift(poses, demo.seconds, STANCE.knees, grips=(20,), load=0.06, support_z=0.102)
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 1.06, 0.085, 4.21), demo.cues,
                 prop="single", surface="floor", pairSize="compact", stops=demo.stops)
        return
    if is_step_lift(action):
        poses = step_track(action, demo.seconds)
        alternating = True
    else:
        poses = sample_cycle(PAIRED[action], demo.seconds)
        light = action in ARCS or action in FLIES or action in ("cuff", "cuban")
        load, support = (LIGHT_PAIR, 0.102) if light else (1 / 6, 0.078)
        if action == "staggered_around":
            support = 0.04
        poses = balance_lift(poses, demo.seconds, STANCE.knees, load=load, support_z=support)
        alternating = action in ("serve", "alternating_fly")
    view = (demo.yaw, 7, 0.931, 0.132, 3.68)
    if action == "kickback":
        view = (demo.yaw, 9, 0.673, 0, 3.27)
    elif action == "cuban" or action in ARCS:
        view = (demo.yaw, 5, 1.084, 0.095, 4.22)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
             surface="floor", prop="pair", pairSize="compact", alternating=alternating, stops=demo.stops)
