"""Barbell presses with a fixed stance or a single leg drive."""

from math import cos, pi, sin, sqrt

import numpy as np
from scipy.interpolate import BPoly, CubicSpline

from dynamics import forefoot
from kinematics import (
    CHEST, HEAD, PELVIS, RIGHT, Demo, Points, add_clip, body, ease, grip, sagittal, sample_cycle, sides, stance,
)
from momentum import balance_lift
from squats import planted
from upper_body import rise_and_fall


def shoulders(pose: Points, width: float, lift: float, push_time: float | None = None) -> Points:
    # Guide the head back as the bar passes the chin, then through the arms.
    clear = ease(lift, 0.37, 0.86)
    reach = ease(lift, 0.43, 0.915)
    pose[HEAD] = pose[CHEST] + 0.05 * (pose[CHEST] - pose[PELVIS]) / 0.52 + 0.168 * sagittal(-0.30 + 0.367 * clear)
    pose[[7, 17], 0] += np.array([-0.010, 0.010]) * reach
    pose[[7, 17], 1] += 0.032 * reach
    pose[[7, 17], 2] += 0.018 * reach
    base, start = (0.0722, 0.072) if push_time is None else (0.06731, 0.07614)
    if push_time is not None and push_time <= 1.32:
        depth = BAR_OFFSET(max(push_time, 0.695)) - 0.018 * reach
    else:
        depth = start + 0.042 * sin(pi * lift)**2 - (start + 0.013) * ease(lift, 0.21, 0.85)
    top = sqrt(0.6498**2 - (width - 0.195)**2 - 0.013**2)
    height = base + (top - base) * lift
    pose[23] = [0, pose[17, 1] + height, pose[17, 2] + depth]
    for sign, side in sides(pose):
        pole = [sign * (0.53 + 0.30 * lift), -1, 0.53 + 0.49 * sin(pi * lift) - 0.60 * lift]
        grip(side, pose[23] + sign * width * RIGHT, pole, -sign * RIGHT)
    return pose


def strict(lift: float, military: bool) -> Points:
    pitch = -0.127 + 0.165 * ease(lift, 0.338, 0.85)
    width, grip_width = (0.114, 0.361) if military else (0.158, 0.339)
    pose = planted(0.933, 0.015, pitch, width, 0.08, 0.055)
    return shoulders(pose, grip_width, lift)


# Knots in seconds. The dip and drive follow the combined lifter + bar
# displacement and force phases in Soriano et al. (10.1080/14763141.2021.1993983).
# The final small hip correction keeps the knees extended as the heels settle.
DIP = BPoly.from_derivatives(
    [0, 0.53, 0.705, 0.87, 0.982, 1.088, 1.248],
    [[0, 0, 0], [-0.205, 0, 8.0], [-0.076, 1.185, -1.4], [0.0219, 0, -1.32],
     [0.0084, -0.209, 0.28], [-0.00265, 0, 1.02], [0, 0, 0]],
)
RISE = BPoly.from_derivatives(
    [0.654, 0.842, 1.425], [[0, 0, 0], [0.217, 2.35, -0.4], [1, 0, 0]],
)
# Match the trunk turn to the bar clearance. The loaded pressure must stay
# under the forefoot even through the brief minimum in vertical force.
BAR_OFFSET = BPoly.from_derivatives(
    [0.695, 0.875, 1.32], [[0.07614, 0, 0], [0.067, -0.141, -0.58], [0.005, 0, 0]],
)
LEAN = CubicSpline(
    [0.48, 0.63, 0.72, 0.767, 0.801, 0.831, 0.858, 0.902, 0.954, 1.038, 1.139, 1.32, 1.49],
    [-0.061, -0.02453, -0.08612, -0.120834, -0.135841, -0.140024, -0.137072,
     -0.121501, -0.094287, -0.017025, 0.07569, 0.095924, 0.042],
    bc_type="clamped",
)


def drive(t: float) -> Points:
    depth = DIP(t) if t <= 1.248 else 0
    heel = 0.183 * (ease(t, 0.688, 0.868) - ease(t, 0.868, 1.1))
    lift = RISE(np.clip(t, 0.654, 1.425)) - ease(t, 1.6, 3.04)
    pitch = LEAN(max(t, 0.48)) if t < 1.49 else -0.061 + 0.103 * ease(lift, 0.353, 0.87)
    foot = forefoot(heel)
    pose = body([0, 0.9366 + depth, 0.021], sagittal(pitch))
    for sign, side in sides(pose):
        sole = foot * [1, 1, cos(0.2)] + sign * foot[2] * sin(0.2) * RIGHT
        toe = [sign * (0.15 + 0.16 * sin(0.2)), 0.036, 0.16 * cos(0.2)]
        stance(side, toe - sole, [sign * 0.29, 0, 1], sole)
    return shoulders(pose, 0.352, lift, t)


def power(seconds: float) -> Points:
    times = np.linspace(0, 3.04, round(144 * seconds) + 1)
    poses = np.stack([drive(t) for t in times])
    support = [0.036 + 0.127 * (ease(t, 0.576, 0.715) - ease(t, 1.085, 1.23)) for t in times[:-1]]
    return balance_lift(poses, seconds, 0.29, grips=(23,), load=0.205, support_z=np.array(support))


def add_bar_press(library: dict, demo: Demo, *, action: str) -> None:
    if action == "push":
        poses = power(demo.seconds)
    else:
        military = {"standing": False, "military": True}[action]

        def frame(t: float) -> Points:
            return strict(rise_and_fall(t, 0.387), military)

        poses = sample_cycle(frame, demo.seconds)
        poses = balance_lift(poses, demo.seconds, 0.055, grips=(23,), load=0.26, support_z=0.063)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 1, 0, 4), demo.cues,
             stops=demo.stops, prop="barbell", surface="floor")
