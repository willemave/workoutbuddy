"""Bridge variations with both hands steadying the ends of one dumbbell."""

from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import (
    CHEST, GRIP_AXIS, PELVIS, RIGHT, SHOE_AXIS, SHOULDER, Demo, Points, add_clip, ease, joint, reach,
    sagittal, sample_cycle, sides, stance, unit,
)
from mobility import rolling_back
from reverse_table import rolling_heel
from steps import turn_foot

Action = Literal["open", "wide", "heels", "box"]


def hip_weight(pose: Points, rise: float, roll: float, clearance: float) -> None:
    up = sagittal(0.029 - rise)
    feet = unit(pose[PELVIS] - pose[CHEST])
    # The hex plates roll across the waistband. Their 70 mm inradius
    # sets the travel as the torso turns beneath the horizontal handle.
    height = 0.174 - 0.0326 * roll + 0.0692 * roll**2 - 0.0364 * roll**3 + clearance
    pose[23] = pose[PELVIS] + height * up - (0.086 - 0.070 * rise) * feet
    for sign, side in sides(pose):
        outside = sign * RIGHT
        target = pose[23] + (0.2014 + 0.00165 * roll) * outside + 0.023 * up + 0.025 * feet
        pole = outside - 1.35 * up
        # Follow the forearm, turning the fingertips around the end cap.
        elbow = joint(side[SHOULDER], target, pole, 0.30, 0.35)
        direction = unit(target - elbow + 0.094 * outside)
        reach(side, target - 0.07 * direction, pole, direction)
        side[GRIP_AXIS] = np.cross(direction, RIGHT)


def loaded_bridge(t: float, action: Action) -> Points:
    if action in ("open", "box"):
        lift = ease(t, 0, 0.312) - ease(t, 0.694, 1)
        opening = ease(t, 0.269, 0.479) - ease(t, 0.555, 0.736)
    else:
        lift = ease(t, 0, 0.419) - ease(t, 0.568, 1)
        opening = 0.0
    rise = {"wide": 0.485, "heels": 0.332, "box": 0.575, "open": 0.493}[action] * lift
    # Beyond a floor bridge the shirt rolls onto the shoulder seams.
    roll = rise / 0.493
    clearance = 0.0022 * ease(roll, 0.99, 1.175)
    pose = rolling_back(rise - 0.029, extra_height=-0.00055 - 0.0011 * roll + clearance)
    hip_weight(pose, rise, roll, clearance)
    for sign, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
        if action == "heels":
            y, z = rolling_heel(0.90, 0.804)
            stance(side, [sign * 0.121, y, z], [0, 1, 0], forefoot(-0.90))
        elif action == "wide":
            stance(side, [sign * 0.238, 0.08, 0.398], [sign * 0.233, 1, 0.35])
            turn_foot(side, sign * 0.32)
        elif action == "box":
            y, z = rolling_heel(0.98, 0.755)
            stance(side, [sign * 0.145, y + 0.30, z], [sign * (0.048 + 0.221 * opening), 1, 0.04], forefoot(-0.98))
        else:
            stance(side, [sign * 0.142, 0.08, 0.349], [sign * (0.03 + 0.175 * opening), 1, 0.325])
    if action == "box":
        # Center the heels over the deck, leaving the direction vectors alone.
        pose[:3, 2] -= 0.653
        pose[23, 2] -= 0.653
        for _, side in sides(pose):
            side[:SHOE_AXIS, 2] -= 0.653
    return pose


def add_weighted_bridge(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: loaded_bridge(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 17, 0.4, -0.71 if action == "box" else -0.05, 3.65),
             demo.cues, stops=demo.stops, headOnMat=True, surface="box" if action == "box" else "mat",
             prop="bandedHipDumbbell" if action in ("open", "box") else "hipDumbbell", pairSize="regular")
