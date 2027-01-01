"""Dumbbell lifts on the floor, standing and with bench support."""

from math import cos, sin, sqrt

import numpy as np

from bench import prone, rear_fly
from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, HEAD, RIGHT, SHOULDER, UP,
    Directions, Points, add_clip, arm, body, kneel, sagittal, sample_cycle, sides, stance, unit,
)
from mobility import feet_planted_on_mat
from squats import SquatPath, planted
from upper_body import rise_and_fall

STANCE = SquatPath(0.153, 0.135, 0.197, (0.925, 0.033, 0.016), (0.395, 0.215, 0.635))
TURN = 1.23


def snatch_grip(elevation: float, plane: float, swing: float, splay: float, turn: float) -> Directions:
    above = sin(elevation) * (cos(plane) * RIGHT + sin(plane) * FORWARD) - cos(elevation) * UP
    direction = -cos(swing) * UP + sin(swing) * FORWARD
    lower = sin(splay) * RIGHT + cos(splay) * direction
    thumb = -cos(splay) * RIGHT + sin(splay) * direction
    axis = cos(turn) * thumb + sin(turn) * (sin(swing) * UP + cos(swing) * FORWARD)
    return above, lower, axis


def curl_path(sign: int, lift: float, turn: float, spread: float) -> Directions:
    # The grip rotates about the forearm. A fixed transverse axis would
    # deflect the wrist sideways on a wide curl.
    forward = cos(spread) * FORWARD + sin(spread) * sign * RIGHT
    across = cos(spread) * sign * RIGHT - sin(spread) * FORWARD
    shoulder = 0.153 + 0.015 * lift
    elbow = shoulder + 0.268 + 2.258 * lift
    upper = unit(0.201 * sign * RIGHT - cos(shoulder) * UP + sin(shoulder) * FORWARD)
    lower = unit(0.109 * across - cos(elbow) * UP + sin(elbow) * forward)
    axis = sign * unit(np.cross(lower, across))
    thumb = cos(turn) * axis + sign * sin(turn) * np.cross(axis, lower)
    return upper, lower, thumb


def standing_press(t: float) -> Points:
    # In the filmed standing press both elbows begin just below shoulder level.
    lift = rise_and_fall(t, 0.471)
    pose = planted(0.925, 0.012, 0.019, 0.168, 0.089, 0.139)
    angle = 1.449 + 1.625 * lift
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.011 + 0.015 * lift
        plane = sign * cos(0.347) * RIGHT + sin(0.347) * FORWARD
        upper = sin(angle) * plane - cos(angle) * UP
        lower = unit([-sign * 0.125 * (1 - lift), 1, 0.024 * (1 - lift)])
        arm(side, upper, lower, -sign * RIGHT)
    return pose


def front_path(sign: int, lift: float) -> tuple[Points, Points, Points]:
    angle = 0.237 + 1.237 * lift
    upper = unit([sign * 0.061, -cos(angle), sin(angle)])
    lower = unit([sign * 0.029, -cos(angle + 0.18), sin(angle + 0.18)])
    return upper, lower, -sign * RIGHT


def front_raise(t: float) -> Points:
    lift = rise_and_fall(t, 0.456)
    pose = planted(0.926, 0.047, 0.036, 0.151, 0.096, 0.125)
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.012 * lift
        arm(side, *front_path(sign, lift))
    return pose


def upright_path(sign: int, lift: float) -> tuple[Points, Points, Points]:
    angle = 0.116 + 1.318 * lift
    upper = unit([sign * sin(angle), -cos(angle), 0.241 - 0.116 * lift])
    lower = unit([-sign * (0.088 + 0.544 * lift), -1 + 0.461 * lift, 0.489 + 0.068 * lift])
    return upper, lower, -sign * RIGHT - 0.71 * lift * FORWARD


def upright_row(t: float) -> Points:
    lift = rise_and_fall(t, 0.452)
    pose = planted(0.926, 0.035, 0.027, 0.146, 0.08, 0.11)
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.012 * lift
        arm(side, *upright_path(sign, lift))
    return pose


def kickback(t: float) -> Points:
    lift = rise_and_fall(t, 0.48)
    pose = body([0, 0.795, -0.062], sagittal(0.785))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.667)
    front, back = pose[13:23], pose[3:13]
    stance(front, [0.136, 0.08, 0.234], [0.126, 0, 1])
    foot = forefoot(1.019)
    stance(back, [-0.124, 0.036, -0.236] - foot, [-0.066, 0, 1], foot)
    angle = 0.302 - lift * 1.524
    for sign, side in sides(pose):
        upper = unit([sign * 0.225, -0.299, -1])
        lower = unit([sign * 0.168, -cos(angle), sin(angle)])
        arm(side, upper, lower)
    return pose


def chest_fly(t: float) -> Points:
    pose = feet_planted_on_mat()
    angle = 0.112 + 1.694 * rise_and_fall(t, 0.51)
    for sign, side in sides(pose):
        plane = unit([sign, 0, 0.279])
        upper = sin(angle) * plane + cos(angle) * UP
        lower = sin(angle - 0.457) * plane + cos(angle - 0.457) * UP
        arm(side, upper, lower, -FORWARD)
    return pose


def floor_extension(t: float) -> Points:
    pose = feet_planted_on_mat()
    angle = 0.181 + 1.873 * rise_and_fall(t, 0.539)
    for _, side in sides(pose):
        arm(side, sagittal(-0.112), sagittal(-angle))
    return pose


def overhead_extension(t: float) -> Points:
    # Set the hips back just enough to keep the load behind the knees
    # through the change of direction above the head.
    knee_height, back = 0.06021, 0.053
    pose = body([0, knee_height + sqrt(0.43**2 - back**2), -back])
    angle = -0.172 - 1.89 * rise_and_fall(t, 0.53)
    for sign, side in sides(pose):
        kneel(side, np.array([sign * 0.105, knee_height, 0]))
        arm(side, unit([sign * 0.033, 1, -0.115]), sagittal(angle))
    return pose


def add_dumbbells(library: dict) -> None:
    for key, motion, seconds, view, surface, cues in [
        ("shoulder-press", standing_press, 2.36, (23, 5, 1.04, 0.09, 4.14), "floor",
         ["Start with elbows just below shoulders", "Press up and in", "Finish over shoulders", "Keep ribs down"]),
        ("front-raise", front_raise, 3.55, (56, 8, 0.87, 0.185, 3.75), "floor",
         ["Hold both weights in front", "Keep the elbows soft", "Stop at shoulder height", "Lower without swinging"]),
        ("upright-row", upright_row, 3.52, (26, 7, 0.87, 0.123, 3.76), "floor",
         ["Bring the weights close", "Lead with both elbows", "Stop below shoulder level", "Lower with control"]),
        ("triceps-kickback", kickback, 2.51, (62, 8, 0.70, 0.116, 3.61), "floor",
         ["Hinge in a split stance", "Keep the upper arms still", "Straighten the elbows", "Bend the elbows slowly"]),
        ("chest-fly", chest_fly, 3.94, (152, 24, 0.22, -0.13, 3.0), "mat",
         ["Hold weights over the chest", "Open with a soft bend", "Bring elbows near the mat", "Hug the weights together"]),
        ("rear-delt-fly", lambda t: prone(rise_and_fall(t, 0.451), rear_fly), 3.3, (22, 19, 0.65, 0.02, 3.44), "incline",
         ["Rest your chest on the pad", "Raise both arms out", "Keep your shoulders down", "Lower under control"]),
        ("triceps-extension", floor_extension, 2.51, (118, 19, 0.19, -0.13, 2.86), "mat",
         ["Lie with both feet planted", "Keep upper arms still", "Lower beside the head", "Straighten your elbows"]),
        ("overhead-triceps-extension", overhead_extension, 2.55, (59, 6, 0.803, 0.08, 3.33), "mat",
         ["Kneel tall with two weights", "Keep your elbows tucked", "Lower behind your head", "Extend the elbows"]),
    ]:
        add_clip(library, key, seconds, sample_cycle(motion, seconds), view, cues,
                 prop="pair", pairSize="compact", surface=surface,
                 headOnMat=key in ("chest-fly", "triceps-extension"))
