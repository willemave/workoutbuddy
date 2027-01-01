"""Drive both ends of a battle rope. Grip axes point towards each thumb."""

from functools import partial
from math import cos, pi, sin, sqrt
from typing import Literal

import numpy as np

from kinematics import (
    ANKLE, CHEST, FORWARD, RIGHT, SHOULDER, TOE, UP, Demo, Points, add_clip, arm, body, ease,
    kneel, sagittal, sample_cycle, sides, stance, unit,
)
from locomotion import JACK, RATE, Bound, fit_bounds, jack_stance
from lower_body import rear_lunge
from momentum import balance_lift, center_of_mass
from split_stance import split
from squats import planted
from steps import Step, shuffle, stride
from strikes import pivot

Base = Literal["stand", "low", "squat", "split", "lunge", "half", "reverse"]
Pattern = Literal["alternate", "double", "inside", "outside", "open", "lateral"]


def position(base: Base, t: float) -> Points:
    depth = sin(pi * t)**2
    if base == "half":
        pose = body([0, 0.06021 + sqrt(0.43**2 - 0.018**2), 0.018], sagittal(0.13))
        kneel(pose[3:13], np.array([-0.105, 0.06021, 0]))
        stance(pose[13:23], [0.175, 0.08, 0.468], [0.135, 1, 1])
        return pose
    if base == "split":
        return split(0.34, 0.25)
    if base == "lunge":
        return split(0.05 + 0.85 * depth, 0.14)
    if base == "squat":
        return planted(0.903 - 0.325 * depth, 0.14 + 0.1 * depth, 0.17 + 0.48 * depth, 0.21, 0.15, 0.17)
    if base == "low":
        return planted(0.674, 0.205, 0.475, 0.235, 0.19, 0.20)
    if base == "reverse":
        return planted(0.76, 0.17, 0.87, 0.205, 0.15, 0.17)
    if base == "stand":
        return planted(0.878, 0.16, 0.69, 0.201, 0.15, 0.17)
    raise ValueError(f"Unknown rope stance: {base}")


def wave_arm(side: Points, sign: int, phase: float, alternate: bool) -> None:
    offset = phase + (pi if alternate and sign == 1 else 0)
    upper = 0.62 + 0.40 * cos(offset)
    lower = 1.24 + 0.48 * cos(offset - 0.42)
    arm(side, unit([0.28 * sign, -cos(upper), sin(upper)]),
        unit([-0.082 * sign, -cos(lower), sin(lower)]))


def wave(t: float, base: Base, pattern: Pattern) -> Points:
    pose = position(base, t)
    turns = 4 if base in ("lunge", "squat") else 1
    phase = 2 * pi * turns * t
    for sign, side in sides(pose):
        if base == "reverse":
            reach = -0.61 + 0.64 * sign * cos(phase)
            arm(side, unit([sign * 0.28, -cos(reach), sin(reach)]),
                unit([sign * 0.072, -cos(reach + 0.14), sin(reach + 0.14)]))
        elif pattern in ("alternate", "double"):
            wave_arm(side, sign, phase, pattern == "alternate")
        elif pattern in ("inside", "outside", "open", "lateral"):
            # Leave room for the lead knee at the bottom of a circle.
            height = 1.08 if base == "half" else 0.75
            upper, lower = height, height + 0.39
            if pattern in ("inside", "outside"):
                upper += 0.316 * cos(phase)
                lower += 0.352 * cos(phase)
                direction = 1 if pattern == "outside" else -1
                sweep = sign * (0.098 + direction * 0.329 * sin(phase))
            elif pattern == "open":
                sweep = sign * (0.081 - 0.32 * cos(phase))
            else:
                sweep = 0.36 * cos(phase)
            arm(side, unit([0.24 * sign + sweep, -cos(upper), sin(upper)]),
                unit([-0.1 * sign + sweep, -cos(lower), sin(lower)]))
        else:
            raise ValueError(f"Unknown rope action: {pattern}")
    return pose


def add_waves(library: dict, demo: Demo, *, base: Base, pattern: Pattern) -> None:
    if base == "reverse" and pattern != "alternate":
        raise ValueError("Reverse grip expects alternating arms")
    track = sample_cycle(partial(wave, base=base, pattern=pattern), demo.seconds)
    if base in ("stand", "low", "squat", "reverse"):
        # Leave room on the sole for the horizontal pull towards the post.
        track = balance_lift(track, demo.seconds, 0.20 if base == "low" else 0.17,
                             load=0.02, support_z=0.09 if base == "reverse" else 0.022)
    # The post stays fixed when the hips shift to counter the arm swing.
    track[:, 23] = [0, 0.03, -7.3 if base == "reverse" else 7.3]
    z = {"split": 0.25, "lunge": 0.25, "reverse": -0.48}.get(base, 0.64)
    y = 0.61 if base == "half" else 0.83
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 11, y, z, 4.52),
             demo.cues, stops=demo.stops, surface="floor",
             prop="invertedRopes" if base == "reverse" else "battleRopes")


def kneeling_base(bend: float, pitch: float, *, half: bool) -> Points:
    pad = 0.00252 * ease(bend, 0, 0.35)
    span = 0 if half else 0.068
    pelvis = (0.06 + pad) * UP + sqrt(0.43**2 - span**2) * sagittal(-bend)
    pose = body(pelvis, sagittal(pitch))
    for sign, side in sides(pose):
        if half and sign == 1:
            stance(side, [0.175, 0.08, 0.468], [0.135, 1, 1])
        else:
            kneel(side, np.array([sign * (0.105 + span), 0.06 + pad, 0]), heel_lift=-pad / 0.43)
    return pose


def slam(t: float, base: Literal["stand", "squat", "half"]) -> Points:
    # Drive with the legs, then let the forearms follow the upper arms.
    depth = 1 - ease(t, 0.008, 0.382) + ease(t, 0.394, 0.927)
    lift = ease(t, 0.06, 0.572) - ease(t, 0.601, 0.967)
    whip = ease(t, 0.104, 0.59) - ease(t, 0.62, 0.99)
    if base == "half":
        pose = kneeling_base(0.086 + 0.24 * depth, 0.03 + 0.26 * depth, half=True)
        low = 0.618
    elif base in ("stand", "squat"):
        power = base == "squat"
        height = 0.876 - (0.216 if power else 0.128) * depth
        pitch = 0.068 + (0.85 if power else 0.68) * depth
        pose = planted(height, 0.12 + 0.147 * depth, pitch, 0.215, 0.128, 0.18)
        for sign, side in sides(pose):
            side[[ANKLE, TOE], 2] += sign * 0.17
        low = 0.276 if power else 0.346
    else:
        raise ValueError(f"Unknown rope slam stance: {base}")
    upper = low + (2.69 - low) * lift
    lower = 1.32 + 1.746 * whip
    for sign, side in sides(pose):
        arm(side, unit([sign * (0.25 - 0.14 * lift), -cos(upper), sin(upper)]),
            unit([-sign * 0.095, -cos(lower), sin(lower)]))
    return pose


def add_slam(library: dict, demo: Demo, *, base: Literal["stand", "squat", "half"]) -> None:
    track = sample_cycle(partial(slam, base=base), demo.seconds)
    if base != "half":
        # Shift back as the moment arm of the pull grows. The nominal
        # horizontal pull in both hands is about 6% of body weight.
        support = 0.068 - 0.061 * track[:-1, 10, 1]
        track = balance_lift(track, demo.seconds, 0.18, load=0, support_z=support)
    track[:, 23] = [0, 0.03, 7.3]
    y = 0.83 if base == "half" else 1
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 11, y, 0.55, 4.95),
             demo.cues, stops=demo.stops, surface="floor", prop="invertedRopes")


Sweep = Literal["uppercut", "side", "toss", "rotate", "rainbow"]
Kneeling = Literal["half", "low", "tall"]


def sweep(pose: Points, up: Points, pattern: Sweep, turn: float) -> None:
    yaw = {"uppercut": 0.59, "side": 0.414}.get(pattern, 0.889) * turn
    across = cos(yaw) * RIGHT - sin(yaw) * np.cross(RIGHT, up)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
    if pattern == "uppercut":
        for sign, side in sides(pose):
            push = (1 - sign * turn) / 2
            upper = 0.09 + 0.95 * push
            lower = 1.42 + 1.37 * push
            arm(side, unit([sign * 0.144, -cos(upper), sin(upper)]),
                unit([-sign * 0.04, -cos(lower), sin(lower)]))
        return

    direction = unit(np.cross(across, up) + 0.26 * turn * across)
    if pattern == "side":
        upper, lower, spread = 0.72, 1.034, 0.17
    else:
        # The two ends cross the midline at shoulder height for a rainbow
        # and overhead for a rotational slam.
        high = {"rainbow": 1.70, "toss": 2.054, "rotate": 2.17}[pattern]
        lift = 1 - turn**2
        upper = 0.38 + (high - 0.38) * lift
        lower = 1.335 + (0.465 if pattern == "rainbow" else high - 1.105) * lift
        spread = 0.358
    for sign, side in sides(pose):
        humerus = unit(-cos(upper) * up + sin(upper) * direction + sign * 0.124 * across)
        forearm = unit(-cos(lower) * up + sin(lower) * direction - sign * spread * across)
        arm(side, humerus, forearm, np.cross(forearm, across))


def pivot_sweep(t: float, pattern: Sweep) -> Step:
    drive = sin(pi * t)
    turn = sin(pi * (t - 0.046))
    if pattern == "side":
        pitch, height = 0.256, 0.953
    elif pattern == "uppercut":
        pitch, height = 0.14, 0.962 + 0.058 * turn**2
    else:
        pitch = 0.091 + 0.215 * drive**2
        height = 0.934 + 0.078 * (1 - turn**2)
    angle = (0.215 if pattern == "side" else 0.457) * drive
    up = sagittal(pitch)
    pose = body([0, 0, 0], up, cos(angle) * RIGHT - sin(angle) * FORWARD)
    # Transfer pressure to the planted side before lifting the other heel.
    roll = (0.33 if pattern == "side" else 0.605) * drive**4
    pivot(pose[3:13], -0.207, -1.13 * roll, roll)
    pivot(pose[13:23], 0.207, 0, 0)
    sweep(pose, up, pattern, turn)
    z = (0.02 if pattern == "uppercut" else 0.065) * drive**4 + 0.001
    return Step(pose, (0.121 * drive, height, z), (-0.12 + 1.52 * roll, 0.12 + 0.19 * drive))


def kneeling_sweep(t: float, pattern: Sweep, base: Kneeling) -> Points:
    # Complete both directions without changing knees in a half kneel.
    turn = sin(pi * t * (2 if base == "half" else 1))
    if base == "half":
        pitch = -0.08 + 0.333 * turn**2
        pose = kneeling_base(0.368, pitch, half=True)
    else:
        pitch = -0.205 + 0.267 * turn**2
        pose = kneeling_base(0.755 if base == "low" else 0.494, pitch, half=False)
    sweep(pose, sagittal(pitch), pattern, turn)
    return pose


def add_sweep(library: dict, demo: Demo, *, base: Literal["stand"] | Kneeling, pattern: Sweep) -> None:
    if base == "stand":
        track = stride(partial(pivot_sweep, pattern=pattern), demo.seconds)
    elif base in ("tall", "low", "half") and pattern in ("toss", "rotate", "rainbow"):
        track = sample_cycle(partial(kneeling_sweep, pattern=pattern, base=base), demo.seconds)
    else:
        raise ValueError(f"Invalid rope sweep: {pattern} in {base}")
    track[:, 23] = [0, 0.03, 7.3]
    y = 0.89 if base == "stand" else 0.642
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 11, y, 0.47, 4.51),
             demo.cues, stops=demo.stops, surface="floor", alternating=base != "half",
             prop="battleRopes" if pattern == "side" else "invertedRopes")


def single_slam(t: float) -> Points:
    # Keep the other elbow low while the working hand reaches head height.
    lift = ease(t, 0.09, 0.585) - ease(t, 0.61, 0.946)
    hips = ease(t, 0.014, 0.438) - ease(t, 0.456, 0.963)
    pose = planted(0.694 + 0.172 * hips, 0.17, 0.721 - 0.64 * hips, 0.22, 0.168, 0.17)
    for sign, side in sides(pose):
        high = lift if sign < 0 else 0
        upper = 0.45 + 1.39 * high
        lower = 0.831 + 1.401 * high
        arm(side, unit([sign * 0.25, -cos(upper), sin(upper)]),
            unit([-sign * 0.101, -cos(lower), sin(lower)]))
    return pose


def moving_wave(t: float, reverse: bool) -> Step:
    step = rear_lunge(t, "reverse") if reverse else shuffle(t)
    pose = step.pose
    before = center_of_mass(pose[None])[0, 1]
    # A half wave swaps hands as we mirror the lunge. The shuffle uses
    # both hands together and therefore needs a whole number of waves.
    phase = 2 * pi * t * (5.5 if reverse else 2)
    for sign, side in sides(pose):
        wave_arm(side, sign, phase, reverse)
    x, height, z = step.support
    height += center_of_mass(pose[None])[0, 1] - before
    return Step(pose, (x, height, z + 0.041 if reverse else 0.028), step.knee_bias)


def rope_jack(t: float, hop: Bound, slam: bool) -> tuple[Points, Points]:
    pose, poles = jack_stance(t, hop)
    lift = sin(pi * (t - 0.01))**2
    for sign, side in sides(pose):
        if slam:
            upper = 0.31 + 1.05 * (1 - lift)
            lower = 0.75 + 1.06 * (1 - lift)
            arm(side, unit([sign * 0.28, -cos(upper), sin(upper)]),
                unit([-sign * 0.06, -cos(lower), sin(lower)]))
        else:
            upper = 0.19 + 1.956 * lift
            lower = 0.156 + 3.053 * lift
            arm(side, unit([sign * sin(upper), -cos(upper), 0.22]),
                unit([sign * sin(lower), -cos(lower), 0.42]), np.array([0, 0.28, 1]))
    return pose, poles


def add_rope_drill(library: dict, demo: Demo, *,
                   action: Literal["single", "reverse", "shuffle", "jack", "jack_slam"]) -> None:
    if action == "single":
        track = sample_cycle(single_slam, demo.seconds)
        support = 0.072 - 0.056 * track[:-1, [10, 20], 1].mean(axis=1)
        track = balance_lift(track, demo.seconds, 0.17, load=0, support_z=support)
    elif action in ("reverse", "shuffle"):
        track = stride(partial(moving_wave, reverse=action == "reverse"), demo.seconds)
    elif action in ("jack", "jack_slam"):
        slam = action == "jack_slam"
        hop = Bound(0.41, 0.18, 1.027, 0.22) if slam else JACK
        if demo.seconds != 2 * hop.period:
            raise ValueError(f"Rope jack needs {2 * hop.period} seconds")
        times = np.linspace(0, 1, 1 + round(demo.seconds * RATE))
        poses, poles = zip(*(rope_jack(t, hop, slam) for t in times), strict=True)
        # Approximate the pull at the grips by a horizontal 20 N per hand
        # for the 74 kg reference athlete, including during flight.
        track = fit_bounds(np.stack(poses), np.stack(poles), hop, False, pull_z=0.54)
    else:
        raise ValueError(f"Unknown battle rope drill: {action}")
    track[:, 23] = [0, 0.03, 7.3]
    jumping = action in ("jack", "jack_slam")
    y = 1 if jumping else 0.87
    z = 0.30 if action == "reverse" else 0.53
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 11, y, z, 4.9),
             demo.cues, stops=demo.stops, surface="floor", alternating=not jumping, prop="battleRopes")
