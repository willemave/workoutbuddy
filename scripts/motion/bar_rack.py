"""Shoulder-supported lifts with a barbell or a single dumbbell."""

from math import atan2, cos, pi, sin

import numpy as np

from hang_clean import hang_clean, rack_head
from kinematics import (
    CHEST, ELBOW, GRIP_AXIS, HAND, HEAD, PELVIS, RIGHT, SHOULDER, WRIST, Demo, Points,
    add_clip, joint, phases, sample_cycle, sides, unit,
)
from lunges import backwards
from momentum import balance_lift, center_of_mass
from squats import SquatPath
from steps import StraightStep, straight_steps
from upper_body import rise_and_fall

BACK = SquatPath(0.204, 0.267, 0.24, (0.932, 0.019, 0.137), (0.566, 0.221, 0.542))
FRONT = SquatPath(0.206, 0.266, 0.25, (0.932, 0.031, 0.044), (0.528, 0.15, 0.336))


def rack(pose: Points, *, front: bool) -> Points:
    up = unit(pose[CHEST] - pose[PELVIS])
    forward = np.cross(RIGHT, up)
    if front:
        pose[HEAD] = pose[CHEST] + rack_head(atan2(up[2], up[1]))
        bar = 0.1016 * up + 0.084 * forward
        shoulder = 0.012 * up + 0.092 * forward
        angle, width = -2.15, 0.313
    else:
        bar = 0.0636 * up - 0.084 * forward
        shoulder = -0.010 * up - 0.034 * forward
        angle, width = 0.033, 0.384
    pose[23] = pose[CHEST] + bar
    for sign, side in sides(pose):
        side[SHOULDER] += shoulder
        side[HAND] = pose[23] + sign * width * RIGHT
        side[GRIP_AXIS] = -sign * RIGHT
        side[WRIST] = side[HAND] - 0.07 * (cos(angle) * up + sin(angle) * forward)
        if front:
            pole = sign * 0.16 * RIGHT + 0.1 * up + forward
        else:
            pole = sign * RIGHT - up - 0.67 * forward
        side[ELBOW] = joint(side[SHOULDER], side[WRIST], pole, 0.30, 0.28)
    return pose


def reverse_step(t: float) -> StraightStep:
    # Shift the pressure target forward to keep the loaded stance foot flat.
    pose, (x, y, z) = backwards(t, "guard")
    delta = y - center_of_mass(pose[None])[0, 1]
    rack(pose, front=False)
    return pose, (x, delta + center_of_mass(pose[None])[0, 1], z + 0.054)


def squats(demo: Demo, front: bool) -> Points:
    path = FRONT if front else BACK
    # The 1¼ variant rises to just below parallel before a second descent.
    quarter = phases((0, 0), (0.364, 1), (0.502, 0.895), (0.64, 1), (0.942, 0), (1, 0))

    def frame(t: float) -> Points:
        depth = rise_and_fall(t, 0.563) if front else quarter(t)
        return rack(path.pose(depth), front=front)

    poses = sample_cycle(frame, demo.seconds)
    return balance_lift(poses, demo.seconds, path.knees, grips=(23,), load=0.55, support_z=0.042)


def dumbbell_squat(seconds: float) -> Points:
    def frame(t: float) -> Points:
        depth = 0.868 * rise_and_fall(t, 0.583)
        pose = BACK.pose(depth)
        up = unit(pose[CHEST] - pose[PELVIS])
        forward = np.cross(RIGHT, up)
        # Both plates rest on the traps. Settle the flats as the torso tips forward.
        settle = (0.0006 + 0.0026 * sin(pi * depth) ** 2) * unit(0.82 * forward - 0.55 * up)
        pose[23] = pose[CHEST] + 0.123 * up - 0.1595 * forward + settle
        for sign, side in sides(pose):
            side[SHOULDER] += 0.005 * up - 0.033 * forward
            side[HAND] = pose[23] + 0.094 * sign * RIGHT
            side[GRIP_AXIS] = -sign * RIGHT
            side[WRIST] = side[HAND] + 0.07 * unit(0.68 * up + 0.77 * forward)
            pole = 0.53 * sign * RIGHT + 0.70 * up + forward
            side[ELBOW] = joint(side[SHOULDER], side[WRIST], pole, 0.30, 0.28)
        return pose

    poses = sample_cycle(frame, seconds)
    return balance_lift(poses, seconds, BACK.knees, grips=(23,), load=0.15, support_z=0.032)


def add_rack(library: dict, demo: Demo, *, action: str) -> None:
    if action == "dumbbell":
        add_clip(library, demo.key, demo.seconds, dumbbell_squat(demo.seconds),
                 (demo.yaw, 9, 0.91, 0, 3.85), demo.cues, stops=demo.stops, prop="shared", surface="floor")
        return
    if action == "reverse":
        poses = straight_steps(reverse_step, demo.seconds, alternating=True)
        poses[:, 23] = (poses[:, 10] + poses[:, 20]) / 2
    elif action == "hang":
        poses = hang_clean(demo.seconds)
    else:
        poses = squats(demo, front={"front": True, "back": False}[action])
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 12, 0.8, 0, 4), demo.cues,
             stops=demo.stops, prop="barbell", surface="floor", alternating=action == "reverse")
