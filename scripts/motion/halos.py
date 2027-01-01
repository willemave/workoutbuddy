"""Two-handed kettlebell halos, with distances in metres and angles in radians."""

from math import cos, pi, sin
from typing import Literal, get_args

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from bell_presses import hold_horns
from core_floor import raised_leg
from dynamics import forefoot
from kinematics import (
    CHEST, RIGHT, SHOE_AXIS, SHOULDER, Demo, Points, add_clip, body, ease, glide, grip, reflect,
    sample_cycle, sides, stance, unit,
)
from lower_body import rear_lunge
from momentum import balance_lift, center_of_mass
from reverse_table import rolling_heel
from squats import GOBLET, planted
from steps import Step, stride
from upper_body import rise_and_fall

Action = Literal["halo", "twist", "leg", "seated", "lunge", "low_lunge", "curl_halo_press",
                 "curl", "extend", "triceps", "squat_press", "curl_squat"]


def halo_path() -> CubicSpline:
    # Front to nape. Fitted jointly for head clearance, neutral wrists and a
    # rigid handle. Grip midpoint relative to chest, transverse and thumb axes,
    # then the two angles at which the forearms approach the handle.
    half = np.array([
        [0.00000, -0.02553, 0.32677, 1.00000, 0.00000, 0.00000, 0.00000, 0.65788, -0.75312, 0.28677, 0.28677],
        [0.09163, 0.04758, 0.32873, 0.95799, -0.16708, -0.23312, -0.11589, 0.51797, -0.84751, 0.33130, 0.26007],
        [0.16297, 0.12839, 0.30403, 0.88323, -0.37925, -0.27581, -0.13921, 0.34961, -0.92650, 0.39611, 0.24392],
        [0.21032, 0.20978, 0.25748, 0.81722, -0.55660, -0.14950, -0.10347, 0.11348, -0.98814, 0.46540, 0.24190],
        [0.23092, 0.28800, 0.19053, 0.77301, -0.62883, 0.08378, -0.04263, -0.18326, -0.98214, 0.51907, 0.27262],
        [0.22832, 0.34983, 0.10262, 0.75028, -0.57333, 0.32921, 0.01779, -0.48026, -0.87695, 0.54793, 0.32547],
        [0.21591, 0.36989, -0.00236, 0.75079, -0.43521, 0.49690, 0.02069, -0.73639, -0.67624, 0.55395, 0.34989],
        [0.19692, 0.34568, -0.10710, 0.78334, -0.28722, 0.55127, -0.05927, -0.91732, -0.39371, 0.50308, 0.33849],
        [0.15677, 0.30299, -0.19511, 0.85658, -0.15577, 0.49194, -0.13066, -0.98776, -0.08525, 0.40315, 0.31260],
        [0.08911, 0.26325, -0.25750, 0.95155, -0.05550, 0.30244, -0.11042, -0.97965, 0.16763, 0.31453, 0.28360],
        [0.00000, 0.23971, -0.28869, 1.00000, 0.00000, 0.00000, 0.00000, -0.95610, 0.29304, 0.28318, 0.28318],
    ])
    other = half[-2::-1].copy()
    other[:, [0, 4, 5, 6]] *= -1
    other[:, [9, 10]] = other[:, [10, 9]]
    return CubicSpline(np.linspace(0, 1, 2 * len(half) - 1), np.vstack([half, other]), bc_type="periodic")


HALO = halo_path()


def travel_phase(t: float) -> float:
    # Accelerate out of the goblet hold, then circle at a steady pace.
    return glide(t, ramp=0.132)


def circle(pose: Points, t: float) -> None:
    phase = travel_phase(t)
    knot = HALO(phase)
    middle = pose[CHEST] + knot[:3]
    across = unit(knot[3:6])
    forward = unit(np.cross(across, knot[6:9]))
    thumb = np.cross(forward, across)
    pose[23] = middle + 0.108 * thumb
    angle = 2 * pi * phase
    for (sign, side), flare in zip(sides(pose), knot[9:], strict=True):
        side[SHOULDER, 1] += 0.021 * (1 - cos(angle)) + 0.025 * sin(angle)**2
        hand = middle + sign * 0.122 * across
        forearm = cos(flare) * forward - sign * sin(flare) * across
        grip(side, hand, hand - 0.35 * forearm - side[SHOULDER], thumb)


def orient(pose: Points, rotation: Points) -> None:
    arms = [7, 8, 9, 10, 17, 18, 19, 20, 23]
    pose[arms] = (pose[arms] - pose[CHEST]) @ rotation.T + pose[CHEST]
    pose[[12, 22]] = pose[[12, 22]] @ rotation.T


def curl(pose: Points, low: float) -> None:
    hold_horns(pose, 2.778 + 0.13 * low, 0.718 + 1.969 * low, 0.12 - 0.078 * low, inverted=True)


def press(pose: Points, lift: float, *, depth: float = 0, bend: float = 0) -> None:
    pose[[7, 17], 1] += 0.026 * lift
    hold_horns(pose, 2.778 - 0.13 * depth - 2.702 * lift, 0.718 - 0.08 * depth - 0.671 * lift - 1.974 * bend,
               0.12 - 0.208 * lift + 0.151 * bend, inverted=True)


def lunge(t: float, low: bool) -> Step:
    entry = 0.229
    edge = min(t, 1 - t)
    step = rear_lunge(min(0.5, 0.5 * edge / entry), "reverse")
    pose = step.pose
    initial = center_of_mass(pose[None])[0, 1]
    if edge < entry:
        curl(pose, 1 - ease(edge, 0, entry) if low else 0)
    else:
        circle(pose, (t - entry) / (1 - 2 * entry))
    pitch = np.arctan2(pose[CHEST, 2], pose[CHEST, 1])
    orient(pose, Rotation.from_euler("x", pitch).as_matrix())
    # Account for the mass of the arms so the back knee stays clear as the bell rises.
    change = center_of_mass(pose[None])[0, 1] - initial
    x, y, z = step.support
    return Step(pose, (x - 0.077 * pose[23, 0], y + change + 0.022 * ease(edge, 0, entry), z), step.knee_bias)


def single_leg(t: float) -> Points:
    # Shift the pelvis against the moving bell while the stance foot stays fixed.
    angle = 2 * pi * travel_phase(t)
    pose = body([-0.030 * sin(angle), 0.922, -0.026 * cos(angle)])
    circle(pose, t)
    stance(pose[3:13], [0, 0.08, 0], [-0.215, 0, 1])
    raised_leg(pose[13:23], 1.515, 1.66, -0.1)
    return pose


def long_sit() -> Points:
    pose = body([0, 0.0971, -0.074])
    height, _ = rolling_heel(1.21, 0.78)
    for sign, side in sides(pose):
        stance(side, [sign * 0.218, height, 0.772], [0.06 * sign, 1, 0.06], forefoot(-1.21))
        side[SHOE_AXIS] = RIGHT
    return pose


def seated(t: float) -> Points:
    pose = long_sit()
    if t < 0.578:
        circle(pose, t / 0.578)
    else:
        press(pose, rise_and_fall((t - 0.578) / 0.422, 0.47))
    return pose


def squat(t: float, action: Action) -> Points:
    if action == "squat_press":
        depth = rise_and_fall(min(1, t / 0.56), 0.54)
        lift = rise_and_fall(max(0, (t - 0.41) / 0.59), 0.496)
        pose = GOBLET.pose(depth)
        press(pose, lift, depth=depth)
    else:
        edge = min(t, 1 - t)
        depth = ease(edge, 0.25, 0.5)
        pose = GOBLET.pose(depth)
        if edge < 0.25:
            curl(pose, 1 - ease(edge, 0, 0.25))
        else:
            press(pose, 0, depth=depth)
    return pose


def curl_halo_press(pose: Points, t: float) -> None:
    if t < 0.153:
        curl(pose, 1 - ease(t, 0, 0.153))
    elif t < 0.57:
        circle(pose, (t - 0.153) / 0.417)
    elif t < 0.85:
        press(pose, rise_and_fall((t - 0.57) / 0.28, 0.47))
    else:
        curl(pose, ease(t, 0.85, 1))


def standing(t: float, action: Action) -> Points:
    pose = planted(0.922, 0.026, 0, 0.175, 0.12, 0.16)
    if action == "curl":
        curl(pose, 1 - rise_and_fall(t, 0.48))
    elif action == "extend":
        edge = min(t, 1 - t)
        if edge < 0.18:
            curl(pose, 1 - ease(edge, 0, 0.18))
        else:
            press(pose, ease(edge, 0.18, 0.356), bend=ease(edge, 0.356, 0.50))
    elif action == "triceps":
        pose[[7, 17], 1] += 0.026
        bend = rise_and_fall(t, 0.52)
        hold_horns(pose, 0.076, 0.047 - 1.974 * bend, -0.088 + 0.151 * bend)
    elif action == "curl_halo_press":
        curl_halo_press(pose, t)
    else:
        circle(pose, t)
        if action == "twist":
            orient(pose, Rotation.from_euler("y", 0.516 * cos(pi * travel_phase(t))).as_matrix())
    return pose


def add_halo(library: dict, demo: Demo, *, action: Action) -> None:
    seconds = demo.seconds
    if action not in get_args(Action):
        raise ValueError(f"Unknown two-handed kettlebell path {action}")
    if action in ("lunge", "low_lunge"):
        poses = stride(lambda t: lunge(t, action == "low_lunge"), seconds)
        poses[:, 23] = (poses[:, 10] + poses[:, 20]) / 2 + 0.108 * poses[:, 12]
    elif action == "leg":
        poses = sample_cycle(single_leg, seconds)
    elif action == "seated":
        poses = sample_cycle(seated, seconds)
    else:
        squatting = action in ("squat_press", "curl_squat")
        build = squat if squatting else standing
        track = sample_cycle(lambda t: build(t, action), seconds)
        poses = balance_lift(track, seconds, GOBLET.knees if squatting else 0.16, grips=(23,), load=0.08)
        if action == "twist":
            poses[-1] = reflect(poses[:1])[0]
    sitting = action == "seated"
    view = (demo.yaw, 14 if sitting else 8, 0.66 if sitting else 1, 0.02, 3.9)
    alternate = action in ("halo", "twist", "seated", "lunge", "low_lunge", "curl_halo_press")
    add_clip(library, demo.key, seconds, poses, view, demo.cues, stops=demo.stops,
             prop="horns", alternating=alternate, surface="mat" if sitting else "floor")
