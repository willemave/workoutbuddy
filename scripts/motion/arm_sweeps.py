"""Shoulder warm-ups and raises from a planted stance."""

from collections.abc import Callable
from functools import partial
from math import cos, pi, sin, tanh

import numpy as np

from arm_lifts import hold_short_bar
from dumbbell_hinges import FIXED
from dumbbells import STANCE
from kinematics import (
    CHEST, FORWARD, PELVIS, RIGHT, SHOULDER, UP, ClipOptions, Demo, Points, add_clip, arm, ease,
    sagittal, sample_cycle, sides, unit,
)
from momentum import balance_lift
from upper_body import rise_and_fall


def full_circle(t: float) -> Points:
    pose = STANCE.pose(0)
    angle = pi * (1 - cos(2 * pi * t))
    swing = sin(angle)
    # Reach in front on one half. Open out to the side on the return
    # so the arm never goes straight back through the shoulder.
    front = 0.5 + 0.5 * tanh(4 * swing)
    out = 0.176 + (1.27 * front - 0.964) * swing
    z = swing * (0.16 + 0.795 * front)
    for sign, side in sides(pose):
        upper = unit([sign * out, -cos(angle), z])
        lower = unit(upper + 0.127 * FORWARD - sign * 0.074 * RIGHT)
        thumb = unit([sign * 0.37, swing * (2 * front - 1), cos(angle)])
        arm(side, upper, lower, thumb)
    return pose


def circles(t: float, *, grow: bool) -> Points:
    pose = STANCE.pose(0)
    phase = rise_and_fall(t, 0.5)
    angle = 2 * pi * (3 if grow else 2) * phase
    radius = 0.15 + 0.65 * phase if grow else 0.202
    for sign, side in sides(pose):
        direction = sign * RIGHT + radius * sagittal(angle)
        arm(side, unit(direction), unit(direction + 0.133 * FORWARD), FORWARD)
    return pose


def lift_and_circle(t: float) -> Points:
    pose = STANCE.pose(0)
    height = ease(t, 0, 0.24) - ease(t, 0.73, 1)
    angle = 0.153 + 1.41 * height
    turn = 4 * pi * ease(t, 0.172, 0.823)
    offset = 0.205 * height * (sagittal(turn) - UP)
    for sign, side in sides(pose):
        sweep = sin(angle) * sign * RIGHT - cos(angle) * UP + offset
        arm(side, unit(sweep), unit(sweep + 0.16 * FORWARD), FORWARD)
    return pose


def cross_arms(pose: Points, overlap: float) -> None:
    """The sign of the overlap picks the higher forearm."""
    close = abs(overlap)
    normal = unit(pose[CHEST] - pose[PELVIS])
    forward = FORWARD * normal[1] - UP * normal[2]
    sweep = 1.62 - 2.37 * close
    for sign, side in sides(pose):
        side[SHOULDER] += (0.057 * close - 0.017) * forward
        above = 0.202 * sign * overlap
        upper = sign * sin(sweep) * RIGHT + cos(sweep) * forward
        lower = sign * sin(sweep - 0.27) * RIGHT + cos(sweep - 0.27) * forward
        arm(side, unit(upper + above * normal), unit(lower + above * normal), normal)


def cross(t: float, *, hinged: bool) -> Points:
    pose = FIXED.pose(1) if hinged else STANCE.pose(0)
    cross_arms(pose, rise_and_fall(t, 0.496))
    return pose


def opener(t: float) -> Points:
    pose = STANCE.pose(0)
    close = rise_and_fall(t, 0.476)
    for sign, side in sides(pose):
        spread = sign * (0.56 - 0.634 * close) * RIGHT
        sweep = spread - (0.68 - 0.31 * close) * UP + (1.12 * close - 0.25) * FORWARD
        side[SHOULDER] += (0.043 * close - 0.021) * FORWARD
        arm(side, unit(sweep), unit(sweep - sign * 0.115 * RIGHT + 0.124 * FORWARD), UP)
    return pose


def squeeze(t: float) -> Points:
    draw = ease(t, 0, 0.13) - ease(t, 0.87, 1)
    pose = STANCE.pose(0.045 * draw)
    angle = 0.19 + 1.095 * draw
    turn = 1.38 * draw
    for sign, side in sides(pose):
        side[SHOULDER] -= 0.019 * draw * FORWARD
        # Turn the forearms up as the elbows open, holding a right angle.
        upper = unit(sign * sin(angle) * RIGHT - cos(angle) * UP - 0.24 * draw * FORWARD)
        out = sign * cos(angle) * RIGHT + sin(angle) * UP
        lower = out * sin(turn) + sign * np.cross(upper, out) * cos(turn)
        arm(side, upper, lower, sign * RIGHT)
    return pose


def high_raise(t: float) -> Points:
    pose = STANCE.pose(0)
    lift = rise_and_fall(t, 0.466)
    angle = 0.207 + lift * 2.60
    for sign, side in sides(pose):
        upper = unit([0.111 * sign, -cos(angle), sin(angle)])
        lower = sagittal(pi - angle - 0.188)
        arm(side, upper, lower, -sign * RIGHT)
    return pose


def angled_raise(t: float) -> Points:
    pose = STANCE.pose(0)
    lift = rise_and_fall(t, 0.455)
    hold_short_bar(pose, pi - 0.299 - 1.8 * lift, pi - 0.396 - 2.22 * lift,
                   inward=0.01 + 0.046 * lift)
    return pose


def half_curl_raise(t: float) -> Points:
    pose = STANCE.pose(0)
    bend = ease(t, 0, 0.24) - ease(t, 0.75, 1)
    lift = ease(t, 0.222, 0.481) - ease(t, 0.481, 0.775)
    angle = 0.177 + 1.394 * lift
    for sign, side in sides(pose):
        upper = unit(sign * sin(angle) * RIGHT - cos(angle) * UP + 0.156 * FORWARD)
        forearm = unit(sagittal(pi - 0.326 - 1.245 * bend) + sign * 0.098 * RIGHT)
        arm(side, upper, forearm)
    return pose


RAISES = {"raise": high_raise, "angled": angled_raise, "half_curl": half_curl_raise}
WARMUPS: dict[str, Callable[[float], Points]] = {
    "full": full_circle, "grow": partial(circles, grow=True), "small": partial(circles, grow=False),
    "lateral": lift_and_circle, "open": opener, "swing": partial(cross, hinged=True),
    "cross": partial(cross, hinged=False), "squeeze": squeeze,
}


def add_shoulder(library: dict, demo: Demo, *, action: str) -> None:
    if action in RAISES:
        shared = action == "angled"
        gear: ClipOptions = {"prop": "shortBar"} if shared else {"prop": "pair", "pairSize": "compact"}
        poses = sample_cycle(RAISES[action], demo.seconds)
        poses = balance_lift(poses, demo.seconds, STANCE.knees, grips=(23,) if shared else (10, 20),
                             load=0.107, support_z=0.074)
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 1.064, 0.122, 4.004), demo.cues,
                 surface="floor", stops=demo.stops, **gear)
        return
    poses = sample_cycle(WARMUPS[action], demo.seconds)
    poses = balance_lift(poses, demo.seconds, STANCE.knees, load=0, support_z=0.061)
    view = (demo.yaw, 24, 0.784, 0.075, 3.74) if action == "swing" else (demo.yaw, 9, 1, 0.09, 4.46)
    hands: ClipOptions = {"fists": True} if action == "squeeze" else {"relaxedHands": True}
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, surface="floor",
             alternating=action in ("swing", "cross"), stops=demo.stops, **hands)
