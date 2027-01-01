"""Controlled fitness punches and kicks. Each repetition ends back in guard."""

from math import atan2, cos, pi, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HEAD, HIP, KNEE, RIGHT, SHOE_AXIS,
    SHOULDER, SOLE, TOE, UP, WRIST, Points, bake, body, ease, reach, sagittal, sides, unit,
)
from steps import Step, foot, stride


class Punch(NamedTuple):
    seconds: float
    hip: float
    turn: float
    pivot: float
    target: tuple[float, float, float]
    count: int = 1


PUNCHES = {
    "punch": Punch(1.0, 0.234, 0.49, 0, (-0.15, 0.17, 1)),
    "double-punch": Punch(1.6, 0.227, 0.436, 0, (-0.144, 0.175, 1), 2),
    "cross-punch": Punch(1.29, 0.451, 0.858, 0.715, (-0.56, 0.218, 1)),
    "pivot-punch": Punch(1.37, 0.577, 0.958, 0.98, (-0.218, 0.20, 1)),
    "overhead-punch": Punch(1.14, 0.277, 0.48, 0.28, (-0.128, 1, 0.394)),
}


def fist(side: Points, sign: int, chest: Points, extension: float = 0, target: Points = FORWARD) -> None:
    guard = chest + [sign * 0.141, 0.052, 0.183]
    elbow = unit([sign * 0.63, -0.932, -0.16])
    pole = elbow * (1 - extension) + extension * np.array([sign * 0.44, -0.96, 0.17])
    # Stop short of locking out. Turn the knuckles over with the forearm.
    wrist = guard * (1 - extension) + extension * (side[SHOULDER] + 0.576 * target)
    reach(side, wrist, pole)
    normal = [sign * (0.72 - 0.64 * extension), 0.93 * extension, 0.92 - 1.032 * extension]
    side[GRIP_AXIS] = unit(sign * np.cross(side[WRIST] - side[ELBOW], normal))


def pivot(leg: Points, x: float, angle: float, roll: float) -> None:
    forward = forefoot(roll)
    leg[TOE] = [x, 0.036, 0.16]
    leg[ANKLE] = leg[TOE] - [-sin(angle) * forward[2], forward[1], cos(angle) * forward[2]]


def shoulder_turn(phase: float, punch: Punch) -> float:
    return punch.turn * (ease(phase, 0.105, 0.47) - ease(phase, 0.508, 0.914))


def strike(phase: float, punch: Punch) -> Step:
    # The heel and hips lead the shoulders, then the fist accelerates.
    drive = ease(phase, 0.01, 0.373) - ease(phase, 0.545, 0.938)
    hip = ease(phase, 0.055, 0.413) - ease(phase, 0.505, 0.936)
    shoulder = shoulder_turn(phase, punch)
    extension = ease(phase, 0.145, 0.5) - ease(phase, 0.505, 0.868)
    pitch = 0.087 + 0.055 * extension
    pelvis = RIGHT * cos(punch.hip * hip) + FORWARD * sin(punch.hip * hip)
    across = RIGHT * cos(shoulder) + sagittal(pi/2 + pitch) * sin(shoulder)
    pose = body([0, 0, 0], sagittal(pitch), pelvis)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
    turn = punch.pivot * drive
    foot(pose[3:13], -0.214)
    pivot(pose[13:23], 0.214, turn, 0.55 * turn)
    fist(pose[3:13], -1, pose[CHEST])
    fist(pose[13:23], 1, pose[CHEST], extension, unit(punch.target))
    support = (-0.088 * drive, 0.992 + 0.026 * hip, 0.069 + 0.047 * drive)
    return Step(pose, support, (-0.17, 0.17 - 1.15 * turn))


def chamber(t: float) -> float:
    return ease(min(t, 1 - t), 0.09, 0.306)


def side_kick(pose: Points, lift: float, extend: float, swivel: float) -> None:
    planted, free = pose[3:13], pose[13:23]
    angle = 1.05 * swivel
    pivot(planted, -0.143, angle, 0.226 * swivel)
    planted[SHOE_AXIS] = cos(angle) * RIGHT + sin(angle) * FORWARD
    free[ANKLE] = [0.143 - 0.067 * lift + 0.788 * extend, 0.08 + 0.431 * lift + 0.253 * extend,
                   0.165 * lift + 0.015 * extend - 0.38 * extend * (1 - extend)]
    free[SHOE_AXIS] = RIGHT
    free[TOE] = free[ANKLE] + SOLE


def align_kicking_foot(leg: Points, phase: float) -> None:
    # Wait for the solved knee. Turning the shoe with the pelvis twists
    # the ankle sideways before the shin comes up.
    air = ease(min(phase, 1 - phase), 0.09, 0.22)
    shin = unit(leg[KNEE] - leg[ANKLE])
    hinge = unit(np.cross(leg[HIP] - leg[KNEE], shin))
    right = unit((1 - air) * RIGHT + air * hinge)
    forward = unit(np.cross(right, (1 - air) * UP + air * shin))
    pitch = atan2(SOLE[1], SOLE[2]) + 0.18 * air
    leg[SHOE_AXIS] = right
    leg[TOE] = leg[ANKLE] + np.linalg.norm(SOLE) * (cos(pitch) * forward + sin(pitch) * np.cross(forward, right))


def front_kick(pose: Points, lift: float, extend: float) -> None:
    pose[5] = [-0.161, 0.08, 0]
    pose[15] = [0.161 - 0.129 * lift - 0.069 * extend, 0.08 + 0.42 * lift + 0.196 * extend,
                0.231 * lift + 0.671 * extend]
    for sign, side in sides(pose):
        angle = 0.192 if sign < 0 else -0.192 * (1 - lift)
        toe = SOLE if sign < 0 else forefoot(-1.65 * extend)
        side[SHOE_AXIS] = cos(angle) * RIGHT + sin(angle) * FORWARD
        side[TOE] = side[ANKLE] + [-sin(angle) * toe[2], toe[1], cos(angle) * toe[2]]


def kick(t: float, sideways: bool) -> Step:
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.086)
    lift = chamber(t)
    if sideways:
        swivel = ease(phase, 0.036, 0.285)
        unfold = ease(phase, 0.23, 0.5)
        extend = 1 - (1 - unfold)**1.5
        roll = 0.12 * lift + 0.27 * extend
        turn = 0.2 * extend
        pelvis = cos(roll) * (cos(turn) * RIGHT - sin(turn) * FORWARD) + sin(roll) * UP
        lean = 0.108 * lift + 0.452 * extend
        up = unit([-sin(lean), cos(lean), 0.049])
        across = cos(lean) * RIGHT + sin(lean) * UP
        pose = body([0, 0, 0], up, pelvis)
        side_kick(pose, lift, extend, swivel)
        # Look along the kick without burying the chin in the leading shoulder.
        gaze = up + [0.37 * extend, 0, 0.10 * lift]
        pose[HEAD] = pose[CHEST] + (0.218 + 0.008 * extend) * unit(gaze)
        # Pressure reaches the ball of the foot before the heel finishes turning.
        pressure = ease(phase, 0.036, 0.18)
        support = (-0.143 * shift, 1.023 + 0.072 * lift - 0.052 * extend, 0.072 + 0.088 * pressure)
        knees = (-0.102 - 1.58 * swivel, 0.102 + 0.6 * lift - 3.2 * unfold)
    else:
        extend = ease(phase, 0.284, 0.496)
        up = sagittal(0.045 - 0.13 * lift - 0.125 * extend)
        across = RIGHT
        pose = body([0, 0, 0], up)
        front_kick(pose, lift, extend)
        support = (-0.161 * shift, 1.026 + 0.055 * lift - 0.016 * extend, 0.03 + 0.083 * lift)
        knees = (-0.22, 0.22 - 0.232 * lift)
        pose[HEAD] = pose[CHEST] + 0.218 * unit(up + [0, 0, 0.10 * lift + 0.145 * extend])
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        wide = 0.036 * extend if sideways and sign > 0 else 0
        fist(side, sign, pose[CHEST] + [wide, 0, 0.018 * extend])
    return Step(pose, support, knees)


def refine_strikes(library: dict) -> None:
    for key, punch in PUNCHES.items():
        clip = library[key]
        poses = stride(lambda t: strike(t * punch.count % 1, punch), punch.seconds)
        turns = [shoulder_turn(t * punch.count % 1, punch) for t in np.linspace(0, 1, len(poses))]
        clip.update(fists=True, duration=punch.seconds, headTurn=turns)
        camera = [0, 1.009, 0.12, 4.025] if key == "overhead-punch" else [0, 0.878, 0.217, 3.65]
        bake(clip, poses, camera)
    for key, seconds, z in [("side-kick", 2.5, 0.06), ("front-kick", 1.76, 0.27)]:
        clip = library[key]
        poses = stride(lambda t: kick(t, key == "side-kick"), seconds)
        clip.update(fists=True, duration=seconds, stops=[0, 0.30, 0.50, 0.70])
        if key == "side-kick":
            phases = np.linspace(0, 1, len(poses))
            for pose, phase in zip(poses, phases, strict=True):
                align_kicking_foot(pose[13:23], phase)
            clip.update(headTurn=[1.31 * chamber(t) for t in phases],
                        cues=["Find your balance", "Turn the base foot", "Lead with the heel", "Fold the knee and lower"])
        else:
            clip["cues"] = ["Balance tall", "Lift the knee", "Extend with toes up", "Bend the knee and lower"]
        bake(clip, poses, [0, 0.87, z, 3.71])
