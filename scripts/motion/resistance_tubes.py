"""Underfoot tubes. The feet and hands belong to the same loaded system."""

from math import cos, sin
from typing import Literal, get_args

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, ELBOW, GRIP_AXIS, HAND, SHOULDER, Demo, Points, add_clip, arm, body, ease,
    sagittal, sample_cycle, sides, stance, unit,
)
from lower_body import rear_lunge
from momentum import balance_carry, balance_lift, center_of_mass
from split_stance import curl_arms, split
from squats import SquatPath
from steps import Step, stride
from suspension import square_handle
from upper_body import rise_and_fall

Action = Literal["press", "step_curl", "split_curl", "row_kickback", "front", "side_front"]
SQUAT = SquatPath(0.145, 0, 0.084, (0.923, 0.033, 0.04), (0.33, 0.17, 0.49))


def step_curl(t: float) -> Step:
    pose, (x, y, z), knees = rear_lunge(t, "reverse")
    before = center_of_mass(pose[None])[0, 1]
    curl_arms(pose, ease(t, 0.025, 0.39) - ease(t, 0.61, 0.975))
    return Step(pose, (x, y + center_of_mass(pose[None])[0, 1] - before, z), knees)


def split_curl(t: float) -> Points:
    depth = rise_and_fall(t, 0.43)
    pose = split(depth, 0.04 + 0.1 * depth)
    curl_arms(pose, ease(t, 0, 0.37) - ease(t, 0.71, 0.99))
    return pose


def squat_press(t: float) -> Points:
    lift = ease(t, 0.442, 0.71) - ease(t, 0.75, 1)
    depth = ease(t, 0, 0.27) - ease(t, 0.27, 0.55)
    pose = SQUAT.pose(depth)
    # Start with elbows forward of the handles. The lines must pass
    # behind the arms even where the wrists approach full extension.
    angle = 1.17 + 1.54 * lift
    for sign, side in sides(pose):
        upper = unit([sign * sin(angle) * 0.986, -cos(angle), sin(angle) * (0.30 - 0.52 * lift)])
        lower = unit([sign * (0.104 + 0.42 * lift), 1, -0.41 + 0.12 * lift])
        side[SHOULDER, 1] += 0.025 * lift
        arm(side, upper, lower)
    return pose


def row_kickback(t: float) -> Points:
    # Keep the rear thigh inside the diagonal from the lead foot to the other hand.
    pose = body([-0.035, 0.85, -0.254], sagittal(0.886))
    stance(pose[3:13], [-0.078, 0.08, 0], [-0.03, 0, 1])
    foot = forefoot(0.84)
    stance(pose[13:23], [0.066, 0.036, -0.483] - foot, [0.03, 0, 1], foot)
    pull = ease(t, 0, 0.244) - ease(t, 0.752, 1)
    extend = ease(t, 0.243, 0.497) - ease(t, 0.508, 0.753)
    angle = 0.293 + 1.037 * pull
    swing = 0.56 - 0.307 * pull - 1.49 * extend
    for sign, side in sides(pose):
        upper = unit([sign * (0.285 + 0.145 * pull), -cos(angle), -sin(angle)])
        lower = unit([sign * (0.135 + 0.26 * extend), -cos(swing), sin(swing)])
        arm(side, upper, lower)
    return pose


def raise_arms(t: float, *, lateral: bool) -> Points:
    pose = body([0, 0.895, -0.132], sagittal(0.042))
    stance(pose[3:13], [-0.111, 0.08, 0], [-0.03, 0, 1])
    stance(pose[13:23], [0.114, 0.08, -0.228], [0.03, 0, 1])
    if lateral and t < 0.5:
        out, front = rise_and_fall(2 * t, 0.51), 0
    else:
        out, front = 0, rise_and_fall(2 * t - 1 if lateral else t, 0.49)
    pitch = 0.097 + 0.78 * front + 0.14 * out
    tilt = 0.13 + 1.18 * out
    elbow = 1.47 + 0.50 * front + 0.13 * out
    yaw = 1.36 * out
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.015 * (front + out)
        upper = np.array([sign * sin(tilt), -cos(pitch) * cos(tilt), sin(pitch) * cos(tilt)])
        lower = unit([sign * (sin(yaw) - 0.10), -cos(elbow), cos(yaw) * sin(elbow)])
        arm(side, upper, lower, np.array([-sign * cos(yaw), 0, sin(yaw)]))
    return pose


def fixed_track(seconds: float, action: Action) -> Points:
    poles = np.array([[-0.03, 0, 1], [0.03, 0, 1]])
    if action == "split_curl":
        poses = sample_cycle(split_curl, seconds)[:-1]
        poles = np.array([[-0.048, 0, 1], [-0.04, 0, 1]])
        support = [-0.025, 0, -0.287]
    elif action == "row_kickback":
        poses = sample_cycle(row_kickback, seconds)[:-1]
        support = [-0.044, 0, -0.055]
    else:
        poses = sample_cycle(lambda t: raise_arms(t, lateral=action == "side_front"), seconds)[:-1]
        support = [0, 0, -0.068]
    path = np.broadcast_to(support, poses[:, 0].shape)
    return balance_carry(poses, seconds, path, (10, 20), poles, load=0, alternating=False)


def add_tube(library: dict, demo: Demo, *, action: Action) -> None:
    if action not in get_args(Action):
        raise ValueError("Unknown tube movement")
    if action == "press":
        track = balance_lift(sample_cycle(squat_press, demo.seconds), demo.seconds, SQUAT.knees, load=0)
    elif action == "step_curl":
        track = stride(step_curl, demo.seconds, alternating=False)
    else:
        track = fixed_track(demo.seconds, action)
    both = action == "press"
    for pose in track:
        for sign, side in sides(pose):
            # Square each handle to its own exit from the sole after the balance solve.
            ankle = side[ANKLE] if both else pose[3 + ANKLE]
            exit_point = ankle * [1, 0, 1] + [sign * 0.053, 0.0055, 0.08]
            if action in ("front", "side_front"):
                square_handle(side, exit_point)
            else:
                across = unit(np.cross(side[HAND] - exit_point, side[HAND] - side[ELBOW]))
                side[GRIP_AXIS] = (-sign if action == "row_kickback" else sign) * across
    focus = 0 if both else -0.17
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 6, 1.0, focus, 4.5), demo.cues,
             surface="floor", stops=demo.stops, prop="resistanceTube" if both else "splitTube")
