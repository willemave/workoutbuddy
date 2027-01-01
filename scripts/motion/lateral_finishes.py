"""Side and crossover lunges with stepping or single-leg finishes."""

from math import cos, pi, sin

import numpy as np

from kinematics import (
    ANKLE, CHEST, HEAD, HIP, SHOE_AXIS, SHOULDER, TOE, Demo, add_clip, arm, ease, reflect, sides, unit,
)
from lower_body import guard, rear_lunge, side_lunge
from mobility import spine
from momentum import center_of_mass
from steps import Step, foot, stride, turn_foot
from wide_stance import clasp


def squat_then_lunge(t: float) -> Step:
    # Finish the squat with the same stance, grip and pressure as the first step.
    if t >= 0.346:
        return side_lunge((t - 0.346) / 0.654, sweep=False)
    depth = sin(pi * t / 0.346)**2
    pitch = 0.062 + 0.519 * depth
    pose = spine(np.zeros(3), pitch, 0, 0.64 * pitch)
    guard(pose)
    for sign, side in sides(pose):
        foot(side, 0.115 * sign)
        turn_foot(side, 0.11 * sign)
    return Step(pose, (0, 1.034 - 0.314 * depth, 0.042), (-0.10, 0.10))


def knee_finish(t: float, *, hold: bool) -> Step:
    if hold:
        phase = min(t / 0.61, 1)
        lift = ease(t, 0.452, 0.659) - ease(t, 0.827, 0.941)
        settle = ease(t, 0.94, 1)
    else:
        phase = min(t / 0.72, 1)
        lift = ease(t, 0.541, 0.751) - ease(t, 0.792, 0.925)
        settle = ease(t, 0.926, 1)
    pose, (x, height, z), knees = side_lunge(phase, sweep=False, lift=lift)
    before = center_of_mass(pose[None])[0, 1]
    if hold:
        guard(pose, 0.15)
    else:
        clasp(pose)
    height += center_of_mass(pose[None])[0, 1] - before
    # Keep pressure on the support leg until the raised shoe is down again.
    x -= 0.107 * (ease(phase, 0.9, 1) - settle)
    return Step(pose, (x, height, z), knees)


def crossover(t: float) -> Step:
    if t < 0.48:
        return rear_lunge(t / 0.48, "cross_side")
    return side_lunge((t - 0.48) / 0.52, sweep=False)


def side_lift(t: float, *, band: bool) -> Step:
    u = min(1, t / 0.74)
    pose, (x, y, z), (front, rear) = rear_lunge(u, "curtsy")
    before = center_of_mass(pose[None])[0, 1]
    swing = ease(t, 0.545, 0.75) - ease(t, 0.778, 0.917)
    air = ease(t, 0.554, 0.654) - ease(t, 0.816, 0.954)
    roll = (0.64 if band else 0.978) * swing
    travel = 0.692 if band else 0.600 + 0.155 * swing
    leg = pose[13:23]
    forward = leg[TOE] - leg[ANKLE]
    leg[ANKLE] += [travel * sin(roll), 0.045 * air + 0.856 * (1 - cos(roll)), 0]
    leg[SHOE_AXIS] = [cos(roll), sin(roll), 0]
    leg[TOE] = leg[ANKLE] + [-sin(roll) * forward[1], cos(roll) * forward[1], forward[2]]
    # Tilt the pelvis and shoulders together. A level pelvis would make
    # the hip supply the whole angle between the raised foot and the floor.
    lean = (0.175 if band else 0.314) * swing
    across = np.array([cos(lean), sin(lean), 0])
    up = unit([-sin(lean), cos(lean), pose[CHEST, 2] / pose[CHEST, 1]])
    pose[CHEST] = 0.52 * up
    pose[HEAD] = pose[CHEST] + 0.218 * up
    for sign, side in sides(pose):
        side[HIP] = 0.105 * sign * across
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
    if band:
        guard(pose)
    else:
        hold = ease(u, 0.06, 0.32) - ease(u, 0.62, 0.91)
        for sign, side in sides(pose):
            bend = 0.53 + 1.95 * hold + 0.54 * swing
            upper = unit([sign * (0.43 - 0.26 * hold), -1, 0.02 + 0.23 * hold + 0.12 * swing])
            lower = unit([sign * (-0.13 - 0.18 * hold), -cos(bend), sin(bend)])
            arm(side, upper, lower)
    x -= 0.115 * (ease(u, 0.89, 1) - ease(t, 0.95, 1))
    y += center_of_mass(pose[None])[0, 1] - before + 0.025 * swing
    return Step(pose, (x, y, z), (front, rear + 0.22 * swing))


def add_lateral_finish(library: dict, demo: Demo, *, action: str) -> None:
    motions = {
        "squat": squat_then_lunge,
        "raise": lambda t: knee_finish(t, hold=False),
        "hold": lambda t: knee_finish(t, hold=True),
        "cross_left": crossover,
        "cross_right": crossover,
        "lift": lambda t: side_lift(t, band=False),
        "band": lambda t: side_lift(t, band=True),
    }
    alternating = action == "squat"
    poses = stride(motions[action], demo.seconds, alternating=alternating)
    if action in ("cross_right", "lift"):
        poses = reflect(poses)
    depth = -0.102 if action in ("cross_left", "cross_right", "lift", "band") else 0.04
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 10, 0.90, depth, 3.9),
             demo.cues, stops=demo.stops, alternating=alternating, surface="floor", relaxedHands=True,
             prop="thighBand" if action == "band" else "none")
