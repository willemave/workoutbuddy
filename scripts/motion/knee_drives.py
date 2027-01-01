"""Reverse lunges with a knee drive, balance hold or kick."""

from math import cos, pi, sin

from dynamics import forefoot
from kinematics import (
    ANKLE, RIGHT, SHOE_AXIS, TOE, ClipOptions, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit,
)
from locomotion import running_arms
from lower_body import chest_hold, guard
from marching import swing
from momentum import center_of_mass
from split_stance import curl_arms
from steps import StraightStep, foot, straight_steps


def drive_arms(pose: Points, action: str, phase: float) -> None:
    down = ease(phase, 0.035, 0.398)
    if action == "loaded":
        curl_arms(pose, 0)
        return
    if action in ("hands", "kick"):
        guard(pose)
        return
    for sign, side in sides(pose):
        if action in ("pull", "sweep"):
            swing(side, sign, "reach" if action == "pull" else "guard", 1 - down)
        elif action == "lift":
            angle = -0.828 + 2.01 * down
            bend = angle + 0.26
            arm(side, unit([0.26 * sign, -cos(angle), sin(angle)]),
                unit([(-0.16 + 0.29 * sin(pi * down)) * sign, -cos(bend), sin(bend)]))
        elif action == "drop":
            angle = -0.52 + 0.79 * down
            bend = angle + 0.36 + 1.35 * down
            arm(side, unit([0.30 * sign, -cos(angle), sin(angle)]),
                unit([(0.09 - 0.36 * down) * sign, -cos(bend), sin(bend)]))
        elif action == "swing":
            angle = -0.241 + sign * (0.985 * down - 0.69)
            bend = angle + 0.75 + 0.73 * down
            arm(side, unit([0.30 * sign, -cos(angle), sin(angle)]),
                unit([(0.11 - 0.26 * down) * sign, -cos(bend), sin(bend)]))
        else:
            distance = {"sprint": 1.68, "runner": 1.54, "pump": 1.32}[action]
            running_arms(side, sign, sign * (2 * down - 1) * distance)


def drive(t: float, action: str, depth: float, rise: float) -> StraightStep:
    # Keep the same stance leg for the entire set. Clear the toes before
    # bringing the thigh up, and ease back into the low position.
    phase = abs(t - 0.5)
    if action == "runner":
        phase = max(0, (phase - 0.072) / 0.856)
    extend = 0.0
    if action == "kick":
        extend = 1 - ease(phase, 0.014, 0.14)
        phase = max(0, (phase - 0.106) / 0.788)
    back = ease(phase, 0.133, 0.317)
    load = ease(phase, 0.355, 0.417)
    drop = ease(phase, 0.115, 0.466)
    lift = 1 - ease(phase, 0.045, 0.198)
    air = ease(phase, 0.014, 0.151) - ease(phase, 0.219, 0.355)
    pitch = 0.032 + 0.17 * drop + 0.46 * (back - drop)
    if action == "kick":
        pitch -= 0.07 * lift + 0.137 * extend
    pose = body([0, 0, 0], sagittal(pitch))
    # The height curve uses a chest hold. Correct for raising or lowering the arms.
    chest_hold(pose)
    before = center_of_mass(pose[None])[0, 1]
    drive_arms(pose, action, phase)
    offset = center_of_mass(pose[None])[0, 1] - before
    foot(pose[3:13], -0.115)
    rear = pose[13:23]
    foot(rear, 0.115 - 0.094 * lift, 0.085 * air + rise * lift,
         0.16 - 0.917 * back + 0.308 * lift, 1.28 * back + 0.095 * lift)
    if extend > 0:
        rear[ANKLE] += [-0.054 * extend, 0.227 * extend, 0.548 * extend]
        rear[TOE] = rear[ANKLE] + forefoot(0.095 - 1.56 * extend)
    for _, side in sides(pose):
        side[SHOE_AXIS] = RIGHT

    share = 0.375 * load
    x = -0.115 + 0.23 * share
    z = 0.031 - 0.788 * share + 0.054 * extend
    height = 1.033 - depth * drop + 0.111 * rise * lift + offset - 0.009 * extend
    return pose, (x, height, z)


def add_knee_drive(library: dict, demo: Demo, *, action: str, depth: float, rise: float) -> None:
    track = straight_steps(lambda t: drive(t, action, depth, rise), demo.seconds, alternating=False)
    options: ClipOptions = {"relaxedHands": True}
    if action == "loaded":
        options = {"prop": "pair", "pairSize": "compact"}
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 0.94, -0.06, 4), demo.cues,
             stops=demo.stops, surface="floor", **options)
