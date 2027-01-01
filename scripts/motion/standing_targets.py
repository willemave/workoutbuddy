"""Solve standing targets from the hip while keeping the stance foot on the ground."""

from math import cos, pi, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, FORWARD, HEAD, HIP, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP, ClipOptions, Demo, Points,
    add_clip, arm, body, ease, reflect, sagittal, sides, unit,
)
from momentum import ROOT, acceleration, center_of_mass, horizontal_center, loaded_shift, plant_knees
from steps import foot, turn_foot

WIDTH = 0.124


class Lift(NamedTuple):
    pose: Points
    poles: Points
    free: Points
    support: tuple[float, float, float]


def cycle(steps: list[Lift], seconds: float, alternating: bool, *, hand_load: float = 0) -> Points:
    # Solve pressure for an entire pair. The free leg belongs to the hip, so
    # moving the pelvis preserves the reach between the hand and raised foot.
    reference, poles, free, support = map(np.stack, zip(*steps))
    delta = seconds / len(steps)
    shift = np.zeros_like(support)
    shift[:, 1] = support[:, 1]
    path = support.copy()
    for _ in range(26):
        poses = reference.copy()
        poses[:, ROOT] += shift[:, None]
        for i, ankle in enumerate((3 + ANKLE, 13 + ANKLE)):
            poses[:, ankle:ankle + 2] += free[:, i, None, None] * shift[:, None]
        plant_knees(poses, poles)
        center = center_of_mass(poses)
        path[:, 1] = center[:, 1]
        loop = np.vstack([poses, reflect(poses)]) if alternating else poses
        pressure = np.vstack([path, path * [-1, 1, 1]]) if alternating else path
        if hand_load:
            error = loaded_shift(loop, delta, loop[:, [10, 20]], hand_load, pressure)[:len(steps)]
        else:
            target = horizontal_center(pressure, delta, loop)[:len(steps)]
            error = target - center[:, [0, 2]]
        if np.max(np.abs(error)) < 1e-8:
            if acceleration(pressure[:, 1], delta).min() <= -9.80665:
                raise ValueError("Lift lost ground support")
            return loop[:len(steps) + 1] if alternating else np.vstack([poses, poses[:1]])
        shift[:, [0, 2]] += error
    raise ValueError("Cannot balance free leg")


def dumbbell_tap(t: float) -> Lift:
    # Transfer weight to the support foot as the reaching hand clears the dumbbell.
    down = sin(pi * t / 0.522) ** 2 if t < 0.522 else 0.0
    phase = 0.5 - abs(t - 0.75)
    shift = ease(phase, 0.25, 0.328)
    air = ease(phase, 0.301, 0.434)
    tap = ease(phase, 0.334, 0.49)
    lift = sin(pi * air)
    pose = body([0, 0, 0], sagittal(0.131 + 1.075 * down - 0.084 * shift))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.11 + 0.791 * down - 0.081 * shift)
    foot(pose[3:13], -0.179)
    foot(pose[13:23], 0.179 - 0.064 * tap, 0.177 * air + 0.125 * lift - 0.025 * tap,
         0.16 + 0.215 * tap, 0.31 * tap + 0.465 * lift)
    turn_foot(pose[3:13], -0.186)
    turn_foot(pose[13:23], 0.186 * (1 - tap))
    bend = 1.37 - 0.79 * down + 0.11 * tap
    for sign, side in sides(pose):
        upper = unit(sagittal(pi + 0.425 - 0.255 * down) + sign * 0.38 * RIGHT)
        lower = unit(sagittal(pi - bend) + sign * 0.112 * RIGHT)
        if sign > 0:
            upper = unit((1 - down) * upper + down * unit([0.145, -1, 0.075]))
            lower = unit((1 - down) * lower + down * unit([-0.215, -1, 0.367]))
        arm(side, upper, lower)
    pose[23] = [0, 0.07, 0.418]
    poles = pose[[6, 16]] - pose[[5, 15]]
    support = (-0.179 * shift, 0.887 - 0.236 * down + 0.005 * shift, 0.063 + 0.044 * down + 0.029 * tap)
    return Lift(pose, poles, np.zeros(2), support)


def raised_leg(pose: Points, kind: str, phase: float) -> tuple[Points, float]:
    leg = pose[13:23]
    lift = ease(phase, 0.102, 0.476)
    free = ease(phase, 0.139, 0.381)
    forward = FORWARD
    down = -UP
    rotation = 0.0
    hip = 0.26 + 1.465 * lift
    bend = 0.52 + 1.36 * lift
    point = 0.10 * lift
    if kind == "open":
        turn = 1.08 * ease(phase, 0.124, 0.48)
        forward = sin(turn) * RIGHT + cos(turn) * FORWARD
        hip -= 0.15 * lift
    elif kind in ("ankle", "instep"):
        inside = kind == "instep"
        lift = 0.5 - 0.5 * cos(pi * phase / 0.5)
        turn = (0.84 if inside else 0.80) * ease(phase, 0.125, 0.50)
        forward = sin(turn) * RIGHT + cos(turn) * FORWARD
        hip = 0.26 + (1.496 if inside else 1.527) * lift
        bend = 0.52 + (1.87 if inside else 1.58) * lift
        rotation = (0.83 if inside else 0.767) * ease(phase, 0.16, 0.50)
    elif kind in ("side", "jack"):
        width = 0.625 if kind == "side" else 1.052
        roll = width * ease(phase, 0.157, 0.478)
        down = sin(roll) * RIGHT - cos(roll) * UP
        hip = 0.44 - 0.31 * lift
        bend = 0.79 - 0.59 * lift**1.6
        point = -0.19 + 0.07 * lift
    elif kind == "kick":
        free = ease(phase, 0.116, 0.257)
        lift = 0.5 - 0.5 * cos(pi * (phase - 0.096) / 0.404) if phase > 0.096 else 0
        hip = 0.26 + 1.44 * lift
        bend = 0.52 - 0.22 * lift
        point = 0.06 * lift

    if rotation:
        # Rotate the whole shin and shoe about the thigh to present the inner edge.
        thigh = cos(hip) * down + sin(hip) * forward
        flexion = cos(hip) * forward - sin(hip) * down
        flexion = cos(rotation) * flexion + sin(rotation) * np.cross(flexion, thigh)
        down = cos(hip) * thigh - sin(hip) * flexion
        forward = sin(hip) * thigh + cos(hip) * flexion
    clearance = 0.047 * sin(pi * ease(phase, 0.095, 0.389))
    if kind == "kick":
        clearance = 0.027 * sin(pi * ease(phase, 0.076, 0.345))
    pole = swing_foot(leg, down, forward, hip, bend, point, free, clearance)
    return pole, free


def swing_foot(leg: Points, down: Points, forward: Points, hip: float, bend: float,
               point: float, free: float, clearance: float, *, width: float = WIDTH, bias: float = 0.12) -> Points:
    thigh = cos(hip) * down + sin(hip) * forward
    shin = cos(hip - bend) * down + sin(hip - bend) * forward
    ankle = leg[HIP] + 0.43 * (thigh + shin)
    base = np.array([width, 0.08, 0.0])
    leg[ANKLE] = (1 - free) * base + free * ankle + UP * clearance
    local = forefoot((bend - hip + point) * free)
    leg[TOE] = leg[ANKLE] - local[1] * down + local[2] * forward
    leg[SHOE_AXIS] = np.cross(forward, down)
    return unit((1 - free) * (FORWARD + bias * RIGHT) + free * unit(thigh - shin))


def tap_arm(side: Points, sign: int, action: str, kind: str, lift: float) -> None:
    if sign > 0 or (action == "inner" and kind == "front"):
        sweep = 0.45 + (1.41 if action == "inner" else 1.16) * lift
        arm(side, unit([sign * sweep, -1, 0.33]),
            unit([sign * (0.28 + 0.69 * lift), -1, 0.54 - 0.29 * lift]), -sign * RIGHT)
    elif kind == "front":
        arc = 2.92
        bend = 1.798
        arm(side, unit([-0.45 + 0.55 * lift, -1 + (1 + cos(arc)) * lift, 0.33 + (sin(arc) - 0.33) * lift]),
            unit([-0.28 + 1.14 * lift, -1 + (1 + cos(bend)) * lift, 0.54 + (sin(bend) - 0.54) * lift]), RIGHT)
    else:
        inside = kind == "instep"
        arm(side, unit([-0.45 + (0.817 if inside else 0.833) * lift, -1,
                       0.33 - (0.107 if inside else 0.12) * lift]),
            unit([-0.28 + (0.64 if inside else 0.62) * lift, -1,
                  0.54 - (0.153 if inside else 0.20) * lift]), RIGHT)


def falling_arm(side: Points, sign: int, action: str, kind: str, lift: float) -> None:
    kick = kind == "kick"
    if action == "switch":
        angle = 2.54 + 0.22 * lift if kick else 2.54 + (0.16 + sign * 0.08) * lift
        fore = 0.48 + (0.08 if kick else 0.98) * lift
        spread = 0.41 + 0.46 * lift if kick else 0.41 - 0.28 * lift
        arm(side, unit([spread * sign, cos(angle), sin(angle)]),
            unit([-0.41 * sign, cos(fore), sin(fore)]))
        return
    initial = 0.62 if action == "touch" else 0.18
    if sign > 0:
        if action == "reverse":
            arm(side, unit([0.52, -1, 0.14 - 0.8 * lift]), unit([0.26, -1, 0.58 - 0.55 * lift]))
            return
        arc = initial + (3.74 - initial) * lift
        bend = initial + (3.42 - initial) * lift
        arm(side, unit([0.22 + 1.1 * sin(pi * lift), cos(arc), sin(arc)]),
            unit([0.10 + 0.16 * lift, cos(bend), sin(bend)]), -RIGHT)
        return
    if kick:
        arc = initial + (2.22 - initial) * lift
        bend = initial + (1.78 - initial) * lift
        arm(side, unit([-0.22 + 0.41 * lift, cos(arc), sin(arc)]),
            unit([-0.10 + 0.58 * lift, cos(bend), sin(bend)]), RIGHT)
    else:
        arc = initial + (2.92 - initial) * lift
        bend = initial + (1.798 - initial) * lift
        arm(side, unit([-0.22 + 0.32 * lift, cos(arc), sin(arc)]),
            unit([-0.10 + 0.96 * lift, cos(bend), sin(bend)]), RIGHT)


def swing(pose: Points, action: str, kind: str, lift: float) -> None:
    for sign, side in sides(pose):
        if action == "running":
            angle = -0.22 - 0.65 * sign * lift
            upper = unit([sign * (0.35 + (0.62 if kind == "open" else 0.09) * lift), -cos(angle), sin(angle)])
            arm(side, upper, -sagittal(-angle - 1.43 + 0.36 * sign * lift))
        elif action in ("ankles", "inner"):
            tap_arm(side, sign, action, kind, lift)
        elif action in ("switch", "tap", "touch", "reverse"):
            falling_arm(side, sign, action, kind, lift)
        elif action == "rotate":
            pull = lift if sign < 0 else 0
            arm(side, unit([sign * (1 - 2.00 * pull), -0.38 - 1.08 * pull, 0.15 + 0.20 * pull]),
                unit([-sign * (1 + 0.83 * pull), 0.14 + 0.69 * pull, 0.61 - 0.17 * pull]))
        elif action == "guard":
            spread = 0.82 if kind == "open" else 0.15
            arm(side, unit([sign * (0.34 + spread * lift), -1, 0.30 * lift]),
                unit([-0.41 * sign, 0.67 - (0.13 if kind == "open" else 0.69) * lift, 0.56]))
        else:
            arc = 0.17 + (2.45 if action == "pump" else 2.33) * lift
            bend = 0.11 + (1.96 if action == "pump" else 1.34) * lift
            arm(side, unit([sign * 0.18, cos(arc), sin(arc)]),
                unit([-sign * (0.39 - (0.31 * lift if action == "pump" else 0)), cos(bend), sin(bend)]))


SEQUENCES = {
    "instep": ("instep",), "squat_instep": ("instep",), "squat_heel": ("ankle",),
    "inner": ("front", "front", "instep", "instep"), "ankles": ("front", "front", "ankle", "ankle"),
    "rotate": ("front",),
    "running": ("front", "open"), "guard": ("front", "open"), "lateral": ("front", "side"),
    "pump": ("front", "kick"), "reverse": ("kick", "front"),
    "switch": ("front", "kick"), "touch": ("kick",), "tap": ("front", "kick"),
}


def step(t: float, action: str) -> Lift:
    if action == "weight":
        return dumbbell_tap(t)
    sequence = SEQUENCES[action]
    clock = (len(sequence) * t + (0.5 if len(sequence) == 4 else 0)) % len(sequence)
    part = int(clock)
    kind = sequence[part]
    phase = 0.5 - abs(clock - part - 0.5)
    squat = action in ("squat_instep", "squat_heel")
    if squat:
        phase = max(0, 0.5 - abs(2 * t - 1.5))
    if action in ("instep", "squat_instep"):
        action = "inner"
    elif action == "squat_heel":
        action = "ankles"
    lift = ease(phase, 0.071, 0.483)
    if action in ("touch", "tap", "reverse", "pump"):
        lift = 0.5 - 0.5 * cos(2 * pi * phase)
    width = 0.17 if squat else WIDTH
    depth = ease(t, 0, 0.226) - ease(t, 0.226, 0.49) if squat else 0
    pose = body([0, 0, 0], sagittal(0.056 + 0.642 * depth)) if depth else torso(action, kind, lift)
    swing(pose, action, kind, lift)
    foot(pose[3:13], -width)
    pose[3 + SHOE_AXIS] = RIGHT
    pole, air = raised_leg(pose, kind, phase)
    poles = np.stack([FORWARD - 0.12 * RIGHT, pole])
    free = np.array([0, air])
    if squat:
        pose[15:17, 0] += (width - WIDTH) * (1 - air)
        shift = ease(t, 0.378, 0.542) - ease(t, 0.948, 1)
        return Lift(pose, poles, free, (-width * shift, 0.891 - 0.321 * depth + 0.018 * lift,
                                        0.066 + 0.02 * lift - 0.014 * depth))
    shift = ease(phase, 0, 0.096)
    direction = -1
    if action in ("switch", "ankles", "inner") and part % 2 == 1:
        pose = reflect(pose[None])[0]
        poles = poles[::-1] * [-1, 1, 1]
        free = free[::-1]
        direction = 1
    return Lift(pose, poles, free, (direction * WIDTH * shift, 0.902 + 0.012 * lift, 0.066 + 0.02 * lift))


def torso(action: str, kind: str, lift: float) -> Points:
    pitch = 0.056 + 0.08 * lift
    if kind == "kick":
        pitch += (-0.41 if action == "switch" else 0.264) * lift
    if kind in ("ankle", "instep"):
        pitch += 0.116 * lift
    if action == "rotate":
        pitch += 0.27 * lift
    up = sagittal(pitch)
    pose = body([0, 0, 0], up)
    if action in ("tap", "touch", "reverse", "ankles", "inner", "rotate"):
        rotation = (0.55 if kind == "kick" else 0.32) * lift
        if action == "rotate":
            rotation = 0.66 * lift
            for sign, side in sides(pose):
                side[HIP] = sign * 0.105 * np.array([cos(0.135 * lift), 0, -sin(0.135 * lift)])
        if action == "inner" and kind == "front":
            rotation = 0
        across = cos(rotation) * RIGHT - sin(rotation) * np.cross(RIGHT, up)
        for sign, side in sides(pose):
            side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
    return pose


def add_lift(library: dict, demo: Demo, *, action: str) -> None:
    alternating = action in ("touch", "pump", "tap", "rotate", "instep", "weight", "squat_instep", "squat_heel")
    times = np.linspace(0, 1, round(144 * demo.seconds), endpoint=False)
    poses = cycle([step(t, action) for t in times], demo.seconds, alternating)
    options: ClipOptions = {"prop": "freeDumbbell", "pairSize": "regular"} if action == "weight" else {"relaxedHands": True}
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 1.00, 0.09, 3.95), demo.cues,
             stops=demo.stops, alternating=alternating, surface="floor", **options)
