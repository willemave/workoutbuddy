"""A resistance band pulled between two closed hands."""

from math import cos, sin
from typing import Literal

import numpy as np

from kinematics import (
    CHEST, FORWARD, PELVIS, RIGHT, SHOULDER, UP, Demo, Points, add_clip, arm, body, ease,
    sagittal, sample_cycle, sides, stance, unit,
)
from lower_body import rear_lunge, side_lunge
from momentum import balance_lift, center_of_mass
from seated_rises import pose_at
from steps import Step, stride
from upper_body import rise_and_fall

Standing = Literal["pull", "rotation", "overhead"]
Action = Standing | Literal["seated", "side", "back"]


def pull(pose: Points, amount: float) -> None:
    up = unit(pose[CHEST] - pose[PELVIS])
    forward = np.cross(RIGHT, up)
    upper = 0.30 + 1.27 * amount
    lower = upper - 0.216
    for sign, side in sides(pose):
        side[SHOULDER] += (0.024 - 0.0435 * amount) * forward
        arm(side, unit(sign * sin(upper) * RIGHT + cos(upper) * forward - 0.12 * up),
            unit(sign * sin(lower) * RIGHT + cos(lower) * forward + 0.067 * up),
            -sign * cos(lower) * RIGHT + sin(lower) * forward)


def standing(t: float, action: Standing) -> Points:
    pose = body([0, 0.919, 0], sagittal(0.04))
    for sign, side in sides(pose):
        stance(side, [0.156 * sign, 0.08, 0], [0.06 * sign, 0, 1])
    if action == "overhead":
        lift = ease(t, 0, 0.426) - ease(t, 0.581, 1)
        angle = -0.849 + 2.789 * lift
        arc = cos(angle) * FORWARD + sin(angle) * UP
        for sign, side in sides(pose):
            side[SHOULDER, 1] += 0.037 * lift
            arm(side, unit(sign * 0.97 * RIGHT + arc), unit(sign * 0.697 * RIGHT + arc),
                -sign * RIGHT + 0.697 * arc)
    elif action == "rotation":
        turn = 0.024 + 1.02 * rise_and_fall(t, 0.45)
        for sign, side in sides(pose):
            thumb = UP + 0.54 * np.array([-sign * cos(turn), 0, sin(turn)])
            arm(side, unit([sign * 0.14, -1, 0.065]), unit([sign * sin(turn), 0.054, cos(turn)]), thumb)
    else:
        pull(pose, rise_and_fall(t, 0.5))
    return pose


def seated(t: float) -> Points:
    pose = pose_at("chair", 0.57890, 0.002, 0.06, 0)
    pull(pose, rise_and_fall(t, 0.45))
    return pose


def stepping(t: float, *, lateral: bool) -> Step:
    phase = min(t, 1 - t)
    pose, (x, y, z), knees = side_lunge(t, sweep=False) if lateral else rear_lunge(t, "step_back")
    # Account for the raised arms so the balance solve preserves the intended knee bend.
    before = center_of_mass(pose[None])[0, 1]
    pull(pose, ease(phase, 0.113, 0.479))
    y += center_of_mass(pose[None])[0, 1] - before
    return Step(pose, (x, y, z), knees)


def add_hand_band(library: dict, demo: Demo, *, action: Action) -> None:
    if action in ("pull", "rotation", "overhead"):
        cycle = sample_cycle(lambda t: standing(t, action), demo.seconds)
        poses = balance_lift(cycle, demo.seconds, 0.06, load=0)
    elif action == "seated":
        poses = sample_cycle(seated, demo.seconds)
    elif action in ("side", "back"):
        poses = stride(lambda t: stepping(t, lateral=action == "side"), demo.seconds)
    else:
        raise ValueError(f"Unknown hand band action: {action}")
    view = (demo.yaw, 8, 0.74 if action == "seated" else 0.92, 0.09, 4.17)
    if action == "overhead":
        view = (demo.yaw, 7, 1.061, 0.06, 4.32)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops, prop="handBand",
             alternating=action in ("side", "back"), surface="chair" if action == "seated" else "floor")
