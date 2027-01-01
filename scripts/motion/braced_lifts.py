"""Arm work from a half kneel and with a fixed seat."""

from math import cos, pi, sin, sqrt

import numpy as np

from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, RIGHT, SHOE_AXIS, SHOULDER, UP, WRIST,
    Demo, Points, add_clip, arm, body, kneel, reach, sagittal, sample_cycle, sides, stance, unit,
)
from seated_rises import pose_at
from upper_body import press_arm, rise_and_fall


def curl(t: float, *, wide: bool) -> Points:
    if wide:
        pitch, lean, roll = 0.804, 0.328, 0.224
        rear = np.array([-0.224, 0.06061, 0.176])
        rest_x, yaw, twist = -0.186, 0.787, 0.375
    else:
        pitch, lean, roll = 0.897, 0.056, 0.312
        rear = np.array([-0.224, 0.06021, 0.144])
        rest_x, yaw, twist = -0.201, 0.41, 0.423

    offset = 0.026
    height = rear[1] + sqrt(0.43**2 - (rear[0] + 0.105)**2 - (rear[2] - offset)**2)
    pose = body([0, height, offset], cos(lean) * sagittal(pitch) + sin(lean) * RIGHT)
    lateral = cos(lean) * RIGHT - sin(lean) * sagittal(pitch)
    across_chest = cos(roll) * lateral + sin(roll) * sagittal(pi / 2 + pitch)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across_chest
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.796)
    trail, front = pose[3:13], pose[13:23]
    kneel(trail, rear, heel_lift=-(rear[1] - 0.06021) / 0.43)
    reach(trail, [rest_x, 0.59, offset + 0.02], [-0.48, 0, -1], [0.22, -0.76, 0.64])
    trail[GRIP_AXIS] = unit(np.cross(trail[HAND] - trail[WRIST], RIGHT))

    heading = sin(yaw) * RIGHT + cos(yaw) * FORWARD
    across = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    ankle = front[HIP] + 0.497 * heading
    ankle[1] = 0.08
    stance(front, ankle, heading + UP, 0.16 * heading - 0.044 * UP)
    front[SHOE_AXIS] = across

    lift = rise_and_fall(t, 0.464)
    # Roll the contact along the upper arm as the elbow tissue bunches.
    if wide:
        gap = 0.1146 + 0.0178 * lift - 0.028 * lift * (1 - lift)
    else:
        gap = 0.114 + 0.01395 * lift - 0.024 * lift * (1 - lift)
    brace = front[KNEE] - 0.056 * heading - gap * across
    distance = brace - front[SHOULDER]
    distance[1] = -sqrt(0.30**2 - distance[0]**2 - distance[2]**2)
    upper = distance / 0.30
    bend = 0.457 + 1.726 * lift
    swing = -sin(twist) * RIGHT + cos(twist) * FORWARD
    grip = unit(np.cross(swing, upper))
    arm(front, upper, cos(bend) * upper + sin(bend) * np.cross(upper, grip), grip)
    # Set the stance diagonally so the entire lead shoe rests on the mat.
    angle = 0.48
    return pose @ np.array([[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]])


def seated(t: float, *, press: bool) -> Points:
    pose = pose_at("chair", 0.57890, 0.002, 0.06, 0)
    if press:
        for sign, side in sides(pose):
            press_arm(side, sign, rise_and_fall(t, 0.47), "forward")
    else:
        rest, working = pose[3:13], pose[13:23]
        reach(rest, [-0.135, 0.659, 0.275], [-1, -0.35, -1], [-0.08, -0.214, 1])
        rest[GRIP_AXIS] = RIGHT
        angle = 0.032 - 2.23 * rise_and_fall(t, 0.525)
        axis = unit([0.548, 0, 1])
        upper = unit([0.068, 1, 0.042])
        arm(working, upper, cos(angle) * UP + sin(angle) * axis, np.cross(axis, UP))
    return pose


def half_kneeling_press(t: float) -> Points:
    pose = body([0, 0.06021 + sqrt(0.43**2 - 0.022**2 - 0.077**2), 0.022])
    free, pressing = pose[3:13], pose[13:23]
    kneel(pressing, np.array([0.182, 0.06021, 0]))
    stance(free, [-0.192, 0.08, 0.461], [-0.173, 0.54, 1])
    arm(free, unit([-1, -0.485, 0.212]), unit([-1, -0.43, 0.488]), FORWARD)
    press_arm(pressing, 1, rise_and_fall(t, 0.46), "forward")
    return pose


def add_braced(library: dict, demo: Demo, *, action: str) -> None:
    if action == "half_press":
        poses = sample_cycle(half_kneeling_press, demo.seconds)
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 0.884, 0.026, 3.56), demo.cues,
                 prop="single", surface="mat", pairSize="compact", stops=demo.stops)
        return
    if action in ("extension", "press"):
        press = action == "press"
        poses = sample_cycle(lambda t: seated(t, press=press), demo.seconds)
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 4, 0.91, 0.195, 3.82), demo.cues,
                 prop="pair" if press else "single", surface="chair", pairSize="compact", stops=demo.stops)
        return
    wide = {"wide": True, "forward": False}[action]
    poses = sample_cycle(lambda t: curl(t, wide=wide), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 16, 0.452, 0.063, 2.85), demo.cues,
             prop="single", surface="mat", pairSize="compact", stops=demo.stops)
