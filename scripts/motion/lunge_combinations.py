"""Link upper-body work to the plant, lowest point or drive of a lunge."""

from math import atan2, pi, sin
from typing import Literal, get_args

import numpy as np
from scipy.spatial.transform import Rotation

from halos import curl, orient, press
from kinematics import (
    CHEST, ClipOptions, Demo, Points, add_clip, arm, ease, glide, phases, reflect,
    sagittal, sample_cycle, sides, unit,
)
from lower_body import rear_lunge
from lunges import forward
from momentum import balance_carry, balance_stride, center_of_mass, stride_poles
from split_stance import curl_arms, split
from steps import Step
from upper_body import press_arm, rise_and_fall

Planted = Literal["exchange", "single_press", "overhead_hold", "turn"]
Moving = Literal["bell", "reach", "bell_curl", "curl_down", "curl_up", "double_curl", "drive"]
# Each arm passes the shoulder on the way up and again on the descent.
EXCHANGE = phases((0, -1), (0.02, -1), (0.246, 0), (0.26, 0), (0.48, 1),
                  (0.501, 1), (0.694, 0), (0.703, 0), (0.893, -1), (1, -1))


def planted(t: float, action: Planted) -> Points:
    if action == "exchange":
        depth = sin(2 * pi * t)**2
    elif action == "turn":
        depth = ease(t, 0, 0.289) - ease(t, 0.716, 1)
    else:
        depth = rise_and_fall(t, 0.512)
    pitch = 0.045 + 0.095 * depth
    pose = split(depth, pitch)
    if action == "turn":
        twist = ease(t, 0.27, 0.49) - ease(t, 0.551, 0.73)
        for sign, side in sides(pose):
            arm(side, unit([sign * 0.038, 0.06, 1]), unit([-0.136 * sign, 0.172, 1]))
        orient(pose, Rotation.from_rotvec(-0.83 * twist * sagittal(pitch)).as_matrix())
    elif action == "overhead_hold":
        press_arm(pose[13:23], 1, 1, "neutral", pitch)
        arm(pose[3:13], unit([-0.88, -0.42, 0.46]), unit([-0.83, -0.23, 0.78]))
    elif action == "single_press":
        press_arm(pose[3:13], -1, -1, "neutral", pitch)
        press_arm(pose[13:23], 1, 1 - depth, "neutral", pitch)
    else:
        for sign, side in sides(pose):
            press_arm(side, sign, EXCHANGE(t if sign < 0 else (t + 0.5) % 1), "neutral", pitch)
    return pose


def moving(t: float, action: Moving) -> Step:
    if action in ("reach", "bell"):
        pose, support = forward(t, "guard")
        bias = (0.0, 0.0)
    elif action == "drive":
        # The single dumbbell is on the stance side, opposite the rising knee.
        # Finish the knee drive at lockout, then plant before the weight returns.
        original, (x, y, z), (front, rear) = rear_lunge(min(1, t / 0.884), "drive")
        pose = reflect(original[None])[0]
        support = (-x, y, z)
        bias = (-rear, -front)
    else:
        if action == "curl_up":
            phase = min(1, t / 0.64)
        else:
            u = min(t / 0.71, 1) if action == "double_curl" else t
            phase = min(0.5, u / 0.64) if u < 0.5 else max(0.5, 1 - (1 - u) / 0.64)
        pose, support, bias = rear_lunge(phase, "reverse")

    before = center_of_mass(pose[None])[0, 1]
    pitch = atan2(pose[CHEST, 2], pose[CHEST, 1])
    if action == "bell":
        press(pose, 0)
    elif action == "reach":
        lift = ease(t, 0.22, 0.46) - ease(t, 0.523, 0.792)
        for sign, side in sides(pose):
            press_arm(side, sign, lift, "neutral", pitch)
    elif action == "bell_curl":
        # Clear the leading knee before the thigh reaches horizontal.
        lift = ease(t, 0.094, 0.345) - ease(t, 0.655, 0.906)
        curl(pose, 1 - lift)
    elif action == "drive":
        lift = glide((t - 0.36) / 0.34, ramp=0.23) - glide((t - 0.70) / 0.30, ramp=0.23)
        press_arm(pose[13:23], 1, lift, "tucked", pitch)
        arm(pose[3:13], unit([-0.73, -0.72, 0.09]), unit([-0.49, -0.45, 0.34]))
    else:
        if action == "curl_up":
            lift = ease(t, 0.579, 0.789) - ease(t, 0.789, 1)
        elif action == "double_curl":
            lift = (ease(t, 0.194, 0.352) - ease(t, 0.358, 0.515)
                    + ease(t, 0.681, 0.84) - ease(t, 0.84, 1))
        else:
            lift = ease(t, 0.298, 0.489) - ease(t, 0.508, 0.705)
        curl_arms(pose, lift, wide=True)
    x, y, z = support
    return Step(pose, (x, y + center_of_mass(pose[None])[0, 1] - before, z), bias)


def add_combination(library: dict, demo: Demo, *, action: Planted | Moving) -> None:
    options: ClipOptions
    grips: tuple[int, ...]
    if action in ("bell", "bell_curl"):
        options, grips = {"prop": "horns"}, (23,)
    elif action in ("overhead_hold", "drive"):
        options, grips = {"prop": "single", "pairSize": "regular" if action == "overhead_hold" else "compact"}, (20,)
    elif action in ("turn", "reach"):
        options, grips = {"relaxedHands": True}, (10, 20)
    else:
        size = "compact" if action in ("exchange", "single_press") else "regular"
        options, grips = {"prop": "pair", "pairSize": size}, (10, 20)

    seconds = demo.seconds
    if action in get_args(Planted):
        poses = sample_cycle(lambda t: planted(t, action), seconds)[:-1]
        poles = np.array([[-0.048, 0, 1], [-0.04, 0, 1]])
        path = np.broadcast_to([-0.025, 0, -0.287], poses[:, 0].shape)
        alternating = False
        track = balance_carry(poses, seconds, path, grips, poles, load=0 if action == "turn" else 0.10,
                              alternating=False)
    elif action in get_args(Moving):
        alternating = action != "drive"
        count = round(seconds * 144)
        frames = [moving(t, action) for t in np.arange(count) / count]
        poses, path, bias = map(np.stack, zip(*frames))
        track = balance_stride(poses, path, bias, seconds, alternating=alternating)
        if action != "reach":
            poses = track[:-1]
            if grips == (23,):
                poses[:, 23] += poses[:, 0]
            if action != "bell":
                # Leave heel clearance for the backward pull of a loaded curl.
                path[:, 2] += 0.061
            poles = stride_poles(poses, bias)
            track = balance_carry(poses, seconds, path, grips, poles, load=0.10, alternating=alternating)
    else:
        raise ValueError("Unknown linked lunge")

    focus = 0.43 if action in ("reach", "bell") else -0.27
    add_clip(library, demo.key, seconds, track, (demo.yaw, 6, 1.0, focus, 4.5),
             demo.cues, surface="floor", stops=demo.stops, alternating=alternating, **options)
