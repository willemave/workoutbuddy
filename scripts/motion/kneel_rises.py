"""Shift the load to one knee and its tucked toes before moving the other foot."""

from math import cos, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from bell_presses import hold_horns
from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, RIGHT, SHOE_AXIS, SHOULDER, SOLE, TOE,
    ClipOptions, Demo, Points, add_clip, arm, body, ease, reach, reflect, sagittal, sides, unit,
)
from lower_body import guard
from momentum import ROOT, loaded_shift
from upper_body import press_arm

Action = Literal["low", "pulse", "clasp", "goblet", "hang", "press", "rack_press"]
LOW = ("low", "pulse", "clasp")
PRESSES = ("press", "rack_press")
KNEE_HEIGHT = 0.05691
TUCK = 1.383
REAR = -sqrt(0.43**2 - (0.036 - forefoot(TUCK)[1] - KNEE_HEIGHT)**2)
FRONT = 0.352
HALF_WIDTH = 0.105
MOVING = ROOT + [23]


def step(side: Points, x: float, travel: float, lift: float, pitch: float) -> None:
    shoe = forefoot(TUCK * pitch)
    # Finish the pitch around a planted forefoot, keeping it still on the mat.
    z = FRONT + 0.16 + (REAR + forefoot(TUCK)[2] - FRONT - 0.16) * travel - shoe[2]
    side[ANKLE] = [x, 0.036 - shoe[1] + lift, z]
    side[TOE] = side[ANKLE] + shoe
    side[SHOE_AXIS] = RIGHT


def dumbbells(pose: Points, t: float, pitch: float) -> None:
    level = 1 - ease(t, 0, 0.293) - ease(t, 0.293, 0.555)
    for sign, side in sides(pose):
        press_arm(side, sign, level, "neutral", pitch)
    # Carry the near dumbbell outside the thigh while the leading knee comes through.
    spread = 0.29 * ease(t, 0.26, 0.475) + 0.35 * ease(t, 0.5, 0.73) - 0.54 * ease(t, 0.8, 1)
    turn = Rotation.from_rotvec(-spread * FORWARD)
    side = pose[3:13]
    shoulder = side[SHOULDER]
    side[ELBOW:HAND + 1] = shoulder + turn.apply(side[ELBOW:HAND + 1] - shoulder)
    side[GRIP_AXIS] = turn.apply(side[GRIP_AXIS])


def palms_together(pose: Points) -> None:
    center = pose[CHEST] + [0, -0.064, 0.268]
    for sign, side in sides(pose):
        fingers = unit([-0.203 * sign, 1, 0.36])
        wrist = center + [sign * 0.0321, 0, 0] - 0.07 * fingers
        reach(side, wrist, [sign * 0.41, -1, 0.22], fingers)
        side[GRIP_AXIS] = unit(np.cross(fingers, RIGHT))


def descent(t: float, action: Action) -> tuple[Points, list[float], list[float]]:
    low = action in LOW
    pulse = 0.0
    if action == "pulse":
        # Reserve the middle of the rep for three small pulses with both feet down.
        if t < 0.168:
            pulse = cos(1.5 * pi * t / 0.168)**2
        t -= 0.168
        t += 0.073 * ease(t, 0, 0.097) + 0.095 * ease(t, 0.317, 0.58)
    drop = ease(t, 0.061, 0.5)
    shift = ease(t, 0, 0.113)
    split = ease(t, 0.346, 0.51)
    kneel = ease(t, 0.506, 0.616)
    tall = ease(t, 0.924, 1)
    pitch = 0.044 + 0.235 * drop - 0.253 * kneel
    x = HALF_WIDTH * (-shift + 0.7 * split + 1.3 * kneel - tall) - 0.0015 * kneel * (1 - tall)
    z = FRONT + 0.033 - 0.01 * shift - 0.281 * split - 0.173 * kneel
    height, clearance = 0.913, 0.087
    if low:
        height, clearance = 0.6 + 0.046 * pulse, 0.048
        pitch += 0.554 * (1 - drop) - 0.062 * pulse
        z -= 0.061 * (1 - drop)
    if action == "hang":
        height, clearance = 0.897, 0.073
    pose = body([0, 0, 0], sagittal(pitch))
    if action == "clasp":
        palms_together(pose)
    elif low:
        guard(pose)
    elif action == "goblet":
        hold_horns(pose, 2.707, 0.318)
    elif action == "rack_press":
        for sign, side in sides(pose):
            press_arm(side, sign, 1 - ease(t, 0, 0.281), "neutral", pitch)
    elif action == "press":
        dumbbells(pose, t, pitch)
    elif action == "hang":
        spread = 0.532 + 0.115 * ease(t, 0, 0.2) - 0.39 * kneel
        arm(pose[3:13], unit([-0.48, -1, 0.37]), unit([-0.38, 0.38, 1]))
        loaded = pose[13:23]
        arm(loaded, unit([spread, -1, 0]), unit([0.181, -1, 0.14]))
        loaded[GRIP_AXIS] = FORWARD
    else:
        raise ValueError(f"Unknown kneeling transition: {action}")

    lift = ease(t, 0.053 if low else 0.075, 0.165) - ease(t, 0.244, 0.346)
    roll = ease(t, 0.044, 0.298) if low else ease(t, 0.08, 0.36)
    step(pose[13:23], HALF_WIDTH, ease(t, 0.107 if low else 0.128, 0.336), clearance * lift, roll)
    lift = ease(t, 0.599, 0.746) - ease(t, 0.759, 0.928)
    sweep = 0.095 * (ease(t, 0.635, 0.746) - ease(t, 0.759, 0.891))
    step(pose[3:13], -HALF_WIDTH - sweep, ease(t, 0.62, 0.896), 0.023 * lift, ease(t, 0.643, 0.861))
    # The stepping hip lifts to keep the kneecap off the mat until the shoe is tucked.
    tilt = 0.031 * (ease(t, 0.677, 0.748) - ease(t, 0.864, 0.932))
    offset = HALF_WIDTH * np.array([1 - cos(tilt), sin(tilt), 0])
    pose[MOVING] += offset
    pose[3] += offset
    pose[13] -= offset
    return pose, [x, 0, z], [height + (0.503 - height) * drop, ease(t, 0.36, 0.508)]


def fit_knees(poses: Points, heights: Points, shoe: Points, tuck: Points) -> None:
    x, z = poses[:, 13, 0] - HALF_WIDTH, poses[:, 0, 2]
    height, plant = heights.T
    # Fitted to the knee pad of the skinned leg. Fixing the joint centre instead
    # lets the front of the knee skid as the thigh tips and the shin turns.
    lateral = (0.124 - 0.18 * z) * x * plant
    delta = (0.406 * (z - 0.04) + 0.22 * x**2) * plant
    pitch = delta[:, None] * tuck
    c, s = np.cos(pitch), np.sin(pitch)
    tip = poses[:, [6, 16]]
    poses[:, [5, 15], 1] = tip[:, :, 1] - c * shoe[:, :, 1] + s * shoe[:, :, 2]
    poses[:, [5, 15], 2] = tip[:, :, 2] - s * shoe[:, :, 1] - c * shoe[:, :, 2]

    # The planted toe fixes the ankle, then the shin locates the knee on the mat.
    radius2 = 0.43**2 - lateral**2
    rear = poses[:, 15, 2] + np.sqrt(radius2 - (poses[:, 15, 1] - KNEE_HEIGHT)**2)
    rear = np.where(plant > 0, rear, 0)
    reach = 0.43**2 - (x - lateral)**2 - (z - rear)**2
    if np.any(reach <= 0):
        raise ValueError("Hip is beyond the planted knee")
    down = KNEE_HEIGHT + np.sqrt(reach)
    poses[:, MOVING, 1] += (height + (down - 0.503) * plant - poses[:, 13, 1])[:, None]
    hips = poses[:, [3, 13]]
    ankles = poses[:, [5, 15]]
    # Intersect the thigh and shin spheres in the plane through each shifted knee.
    dy, dz = (hips - ankles)[:, :, 1:].transpose(2, 0, 1)
    distance = np.hypot(dy, dz)
    knees = ankles.copy()
    knees[:, :, 0] += lateral[:, None]
    dx = knees[:, :, 0] - hips[:, :, 0]
    along = 0.5 * (distance + (dx**2 - lateral[:, None]**2) / distance)
    radius2 = radius2[:, None]
    if np.any(along**2 >= radius2):
        raise ValueError("Kneeling step is out of reach")
    bend = np.sqrt(radius2 - along**2)
    knees[:, :, 1] += (along * dy - bend * dz) / distance
    knees[:, :, 2] += (along * dz + bend * dy) / distance
    poses[:, [4, 14]] = knees


def balanced(action: Action, seconds: float) -> Points:
    count = round(seconds * 144)
    t = np.linspace(0, 1, count, endpoint=False)
    phase = 2 * np.minimum(t, 1 - t)
    if action in LOW:
        phase = 1 - phase
    poses, path, heights = map(np.stack, zip(*(descent(u, action) for u in phase)))
    # Keep pressure over the knee as it rolls outwards on the tucked shin.
    path[:, 0] += 0.13 * path[:, 0] * heights[:, 1]
    alternate = action != "hang"
    targets = np.vstack([path, path * [-1, 1, 1]]) if alternate else path.copy()
    step_time = seconds / count
    poses[:, MOVING, 0] += (path[:, 0] * 0.65)[:, None]
    poses[:, MOVING, 2] += (path[:, 2] - 0.095)[:, None]
    shoe = poses[:, [6, 16]] - poses[:, [5, 15]]
    tuck = (shoe[:, :, 1] - SOLE[1]) / (forefoot(TUCK)[1] - SOLE[1])
    for _ in range(24):
        fit_knees(poses, heights, shoe, tuck)
        cycle = np.vstack([poses, reflect(poses)]) if alternate else poses
        if action == "hang":
            load, grip = 0.15, cycle[:, [20]] - [0, 0.158, 0]
        elif action in PRESSES:
            load, grip = 0.17, cycle[:, [10, 20]]
        else:
            load, grip = (0.17 if action == "goblet" else 0), cycle[:, [23]]
        shift = loaded_shift(cycle, step_time, grip, load, targets)[:count]
        if np.max(np.abs(shift)) < 1e-8:
            return cycle[:count + 1] if alternate else np.vstack([poses, poses[:1]])
        poses[:, MOVING, 0] += shift[:, 0, None] * 0.91
        poses[:, MOVING, 2] += shift[:, 1, None] * 0.91
    raise ValueError("Cannot balance transition between knees and feet")


def add_kneel(library: dict, demo: Demo, *, action: Action) -> None:
    options: ClipOptions = {"alternating": action != "hang"}
    if action in PRESSES:
        options.update(prop="pair", pairSize="compact")
    if action == "goblet":
        options.update(prop="horns")
    if action == "hang":
        options.update(prop="bell")
    target = 1.08 if action in PRESSES else 0.89
    if action in LOW:
        target = 0.7
    add_clip(library, demo.key, demo.seconds, balanced(action, demo.seconds), (demo.yaw, 12, target, 0.11, 4),
             demo.cues, stops=demo.stops, **options)
