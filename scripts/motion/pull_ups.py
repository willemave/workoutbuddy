"""Strict pull-ups and hanging knee raises about a fixed horizontal bar."""

from math import pi, sin
from typing import Literal

import numpy as np
from scipy.sparse import diags_array
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, FORWARD, HEAD, HIP, KNEE, RIGHT, SHOULDER, TOE, UP, Demo, Points,
    add_clip, body, ease, grip, sagittal, sample_cycle, sides,
)
from momentum import WEIGHTS, acceleration, center_of_mass, moment, particles

BAR_HEIGHT = 2.30
POSITIONS = [*range(11), *range(13, 21)]


def suspend(track: Points, seconds: float) -> Points:
    """Solve pitch through the loop so the hands supply force without a turning moment."""
    poses = track[:-1].copy()
    count = len(poses)
    step = seconds / count
    for _ in range(8):
        center = center_of_mass(poses)
        points = particles(poses) + center[:, None]
        torque = moment(points, acceleration(points, step) + 9.80665 * UP)[:, 0]
        if np.max(np.abs(torque)) < 1e-8:
            poses[:, POSITIONS, 1] += BAR_HEIGHT
            return np.vstack([poses, poses[:1]])
        # The derivative of each cross product with respect to the next frame's
        # pitch is the dot product in the swing plane. Couple the last frame to the first.
        arms = points[:, :, 1:]
        link = np.einsum("nki,nki,k->n", arms, np.roll(arms, -1, axis=0), WEIGHTS) / step**2
        diagonal = -link - np.roll(link, 1) - 9.80665 * center[:, 1]
        jacobian = diags_array([link[-1:], link[:-1], diagonal, link[:-1], link[-1:]],
                               offsets=[1 - count, -1, 0, 1, count - 1], format="csc")
        delta = splu(jacobian).solve(-torque)
        pitch = Rotation.from_rotvec(delta[:, None] * RIGHT)
        poses = poses @ pitch.as_matrix().transpose(0, 2, 1)
    raise ValueError("Unbalanced hang about the bar")


def hang(*, reach: float, back: float, pitch: float, neck: float, shrug: float,
         elbow: float, drop: float, thigh: float, bend: float, foot: float) -> Points:
    up = sagittal(pitch)
    pose = body(np.array([0, -reach - shrug, -back]) - 0.52 * up, up)
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(neck)
    shin = thigh + bend
    for sign, side in sides(pose):
        side[SHOULDER, 1] += shrug
        pole = sign * elbow * RIGHT + FORWARD - drop * UP
        grip(side, sign * 0.233 * RIGHT, pole, -sign * RIGHT)
        side[KNEE] = side[HIP] - 0.43 * sagittal(thigh)
        side[ANKLE] = side[KNEE] - 0.43 * sagittal(shin)
        side[TOE] = side[ANKLE] + forefoot(shin + foot)
    return pose


def pull(t: float) -> Points:
    rise = ease(t, 0.051, 0.405) - ease(t, 0.466, 0.933)
    arc = sin(pi * rise)
    return hang(reach=0.6476 - 0.714 * rise, back=0.018 + 0.179 * rise + 0.078 * arc,
                pitch=-0.180 + 0.355 * rise + 0.273 * arc, neck=-0.098 + 0.57 * rise,
                shrug=0.042 * (1 - rise), elbow=1.22 - 0.36 * rise, drop=0.5 + 0.63 * rise,
                thigh=-0.577 + 0.989 * rise + 0.316 * arc, bend=0.8, foot=0.36)


def raise_knees(t: float) -> Points:
    lift = ease(t, 0.066, 0.397) - ease(t, 0.493, 0.915)
    fold = ease(t, 0.022, 0.352) - ease(t, 0.56, 0.961)
    return hang(reach=0.644, back=0.027, pitch=-0.024 - 0.074 * lift, neck=0.071 + 0.155 * lift,
                shrug=0.033, elbow=0.58, drop=0.41, thigh=-0.084 - 1.89 * lift,
                bend=0.246 + 1.62 * fold, foot=0.288)


def add_high_bar(library: dict, demo: Demo, *, action: Literal["pull", "knees"]) -> None:
    frame = {"pull": pull, "knees": raise_knees}[action]
    poses = suspend(sample_cycle(frame, demo.seconds), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 5, 1.25, 0, 4.87), demo.cues,
             stops=demo.stops, surface="pullUpBar")
