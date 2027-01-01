"""Plank jacks supported on both forearms or followed by a one-hand reach."""

from math import cos, pi, sin, sqrt
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import (
    ELBOW, FORWARD, HAND, PALM, RIGHT, SHOULDER, UP, WRIST, Demo, Points,
    add_clip, body, ease, joint, reach, sagittal, sides, unit,
)
from plank_hops import HANDS, HOPS, Hop, hop_duration, jump, pelvis, plant_feet, trajectory

# The elbows fix the shoulder path. Only hip height, knee bend and heel
# roll are free to keep pressure on the forearms while the toes are up.
LOW = Hop(72, 25, 47,
    np.array([
        [0.287, 0.064, 1.076],
        [0.28460116, 0.11182723, 1.09721825],
        [0.28193855, 0.16341952, 1.1421764],
        [0.28325294, 0.1861496, 1.18591565],
        [0.28857291, 0.11818918, 1.17678439],
        [0.3090916, 0.01893905, 1.20470652],
        [0.32423325, 0.12405464, 1.28888353],
        [0.328437, 0.17657581, 1.30926436],
        [0.32293174, 0.14489875, 1.31506661],
        [0.30908723, 0.0090767, 1.22337534],
        [0.28839402, 0.13679444, 1.20931244],
        [0.2822542, 0.2174833, 1.24088198],
        [0.28040186, 0.18052719, 1.18438638],
        [0.2837303, 0.11876801, 1.13227901],
        [0.287, 0.065, 1.11],
    ]),
    np.array([
        [0.075, 0.0366, -0.75],
        [0.0812309, 0.0488381, -0.7526523],
        [0.0999496, 0.0652495, -0.7548138],
        [0.1332958, 0.0785142, -0.7541751],
        [0.1729401, 0.0853533, -0.7514084],
        [0.2180331, 0.0848308, -0.7476665],
        [0.2568847, 0.0779844, -0.7441774],
        [0.2916685, 0.0648387, -0.7393247],
        [0.3057605, 0.0488553, -0.7346166],
        [0.312, 0.0366, -0.73],
    ]))


def forearm_jack() -> Points:
    elbow = np.array([0, 0.04616, 0.58])
    poses = []
    for (height, bend, roll), toe in trajectory(LOW):
        foot = forefoot(roll)
        hip = pelvis(height, bend, foot, toe)
        chest = joint(hip, elbow, UP, 0.52, 0.30)
        pose = body(hip, unit(chest - hip))
        plant_feet(pose, foot, toe)
        for sign, side in sides(pose):
            side[ELBOW] = elbow + sign * 0.185 * RIGHT
            side[WRIST] = side[ELBOW] + 0.28 * sagittal(1.56806)
            side[HAND] = side[WRIST] + 0.07 * unit(PALM)
        poses.append(pose)
    return np.stack(poses + poses[-2::-1])


def fling(t: float) -> Points:
    # Shift toward the supporting palm before the other arm swings forward.
    shift = ease(t, 0, 0.238) - ease(t, 0.762, 1)
    move = ease(t, 0.182, 0.46) - ease(t, 0.54, 0.818)
    turn = 0.14 * shift
    right = np.array([cos(turn), 0, sin(turn)])
    base, bend, shoulders, roll = HOPS["jack"].trunk[-1]
    toe = HOPS["jack"].toes[-1]
    foot = forefoot(roll)
    pitch = (shoulders - base) / 0.52
    axis = np.array([-sin(turn), 0, cos(turn)]) * sqrt(1 - pitch**2) + pitch * UP
    # Measure the extended leg from the shifted and rotated hip socket.
    offset = -0.069 * shift * RIGHT
    local_toe = toe - offset - 0.105 * (right - RIGHT)
    hip = pelvis(base - 0.031 * shift, bend + 0.077 * shift, foot, local_toe)
    pose = body(hip + offset, axis, right)
    plant_feet(pose, foot, toe)
    for sign, side in sides(pose):
        wrist = HANDS + sign * 0.226 * RIGHT
        lift = move if sign > 0 else 0
        angle = 1.59 * lift
        if lift > 0:
            arm = wrist - side[SHOULDER]
            span = (1 - lift) * np.linalg.norm(arm) + 0.576 * lift - 0.048 * sin(pi * lift)
            wrist = side[SHOULDER] + span * unit(cos(angle) * unit(arm) + sin(angle) * FORWARD)
        reach(side, wrist, [0.75 * sign, -sin(angle), -cos(angle)], PALM + 0.011 * lift * UP)
    return pose


def add_jack(library: dict, demo: Demo, *, action: Literal["forearm", "fling"]) -> None:
    match action:
        case "forearm":
            poses = forearm_jack()
            camera = (demo.yaw, 22, 0.28, 0.07, 3.82)
            offset = 0.06
        case "fling":
            outward = jump(HOPS["jack"])
            reach_out = np.stack([fling(t) for t in np.linspace(0, 1, 245)])
            poses = np.concatenate([outward[:-1], reach_out, outward[-2::-1]])
            camera = (demo.yaw, 18, 0.38, 0.2, 4.1)
            offset = 0.156
        case _:
            raise ValueError(f"Unknown plank jack {action!r}")
    add_clip(library, demo.key, hop_duration(demo, poses), poses, camera, demo.cues,
             stops=demo.stops, alternating=action == "fling", matOffset=offset)
