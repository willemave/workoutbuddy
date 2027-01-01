"""Grounded cardio. Author one weight transfer, then solve both sides together."""

from collections.abc import Callable
from math import cos, pi, sin
from typing import Literal, NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, FORWARD, GRIP_AXIS, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP,
    Points, arm, bake, body, ease, sagittal, sides, unit,
)
from locomotion import jack_arms, running_arms
from mobility import spine
from momentum import balance_stride


Support = tuple[float, float, float]
StraightStep = tuple[Points, Support]


class Step(NamedTuple):
    pose: Points
    support: Support  # pressure X, centre height, pressure Z
    knee_bias: tuple[float, float]


def stride(motion: Callable[[float], Step], seconds: float, *, alternating: bool = True) -> Points:
    samples = [motion(t) for t in np.linspace(0, 1, round(144 * seconds), endpoint=False)]
    poses, support, knees = map(np.stack, zip(*samples))
    return balance_stride(poses, support, knees, seconds, alternating=alternating)


def straight_steps(motion: Callable[[float], StraightStep], seconds: float, *, alternating: bool) -> Points:
    times = np.linspace(0, 1, round(144 * seconds), endpoint=False)
    frames = [motion(t) for t in times]
    poses, path = map(np.stack, zip(*frames))
    return balance_stride(poses, path, None, seconds, alternating=alternating)


def foot(side: Points, x: float, rise: float = 0, z: float = 0.16, roll: float = 0) -> None:
    side[TOE] = [x, 0.036 + rise, z]
    side[ANKLE] = side[TOE] - forefoot(roll)


def turn_foot(side: Points, angle: float) -> None:
    forward = side[TOE] - side[ANKLE]
    side[SHOE_AXIS] = cos(angle) * RIGHT - sin(angle) * FORWARD
    side[TOE] = side[ANKLE] + [sin(angle) * forward[2], forward[1], cos(angle) * forward[2]]


Lateral = Literal["low", "touch", "loaded", "short"]
# Travel, closing width and centre of pressure (lateral, forward) in metres.
# Carry the weights over midfoot to leave heel clearance during the curl.
LATERAL_STEPS: dict[Lateral, tuple[float, float, float, float]] = {
    "low": (0.43, 0.20, 0.30, 0.066), "touch": (0.47, 0.18, 0.30, 0.066),
    "loaded": (0.47, 0.18, 0.312, 0.075), "short": (0.394, 0.18, 0.274, 0.075),
}


def lateral_step(t: float, style: Lateral) -> Step:
    # The leading foot lands before the trailing foot moves. The tap at the
    # end stays unloaded, ready to lead on the way back.
    travel, width, support, depth = LATERAL_STEPS[style]
    low = style == "low"
    half = (travel + width) / 2
    pressure = support * (2 * ease(t, 0.475, 0.525) - 1)
    rise = sin(2 * pi * t)**2
    pitch = 0.31 if low else 0.084 - 0.026 * rise
    height = 0.918 + 0.011 * rise if low else 1.023 - 0.035 * ease(min(t, 1 - t), 0.265, 0.46)
    pose = body([0, 0, 0], sagittal(pitch))
    knees = []
    for sign, side in sides(pose):
        phase = t if sign > 0 else 1 - t
        travelled = ease(phase, 0.05, 0.44)
        lift = ease(phase, 0.015, 0.325) - ease(phase, 0.325, 0.475)
        # Lateral gait has an early heel lift on the leading side. Only
        # the trailing foot lifts the heel and toe together.
        if sign > 0:
            heel = (0.02 + 0.035 * ease(phase, 0, 0.22)) * (1 - ease(phase, 0.27, 0.475))
            clearance, sweep = 0.055, 0.014
        else:
            heel = (0.02 + 0.032 * ease(phase, 0.015, 0.325)) * (1 - ease(phase, 0.325, 0.475))
            clearance, sweep = 0.047, 0.038
        x = sign * (half - travel * (1 - travelled))
        toe = clearance * lift
        # Finish swinging forward while the toe still clears the floor.
        foot(side, x, toe, 0.16 - sweep * lift**1.5, (heel - toe) / 0.19)
        turn_foot(side, sign * 0.09)
        knees.append(sign * (0.09 - 0.65 * (travelled - ease(phase, 0.25, 0.74))))
    return Step(pose, (pressure, height, depth), tuple(knees))


def sideways(t: float, *, circles: bool) -> Step:
    step = lateral_step(t, "low" if circles else "touch")
    for sign, side in sides(step.pose):
        if circles:
            angle = 2 * pi * t
            direction = unit([sign, 0.143 * sin(angle), 0.135 * cos(angle) + 0.04])
            arm(side, direction, direction)
            side[GRIP_AXIS] = FORWARD
        else:
            pump = -sign * cos(pi * t)
            upper = unit(-sagittal(0.12 - 0.61 * pump) + sign * 0.415 * RIGHT)
            lower = unit(-sagittal(-0.39 - 0.83 * pump) + sign * 0.18 * RIGHT)
            arm(side, upper, lower)
    return step


def shuffle(t: float) -> Step:
    # Two lead-and-follow steps. Shift back onto the inside shoe at halfway
    # so the outside foot can push out again without crossing the feet.
    travel, width = 0.395, 0.23
    phase_index = int(t >= 0.5)
    phase = 2 * t - phase_index
    transfer = ease(phase, 0.45, 0.55) + phase_index
    pressure = -travel - width / 2 + (travel + width) * transfer - width * ease(t, 0.475, 0.525)
    pose = spine(np.zeros(3), 0.48 - 0.01 * cos(8 * pi * t), 0, 0.18)
    for sign, side in sides(pose):
        swing = phase if sign > 0 else 1 - phase
        reach = ease(swing, 0.055, 0.43)
        x = travel * (phase_index - 0.5) + sign * (width / 2 + travel * (reach - 0.5))
        # Clear the floor before moving, then land on the forefoot and settle the heel.
        lift = ease(swing, 0.02, 0.24) - ease(swing, 0.24, 0.46)
        heel = ease(swing, 0.02, 0.33) - ease(swing, 0.33, 0.5)
        foot(side, x, 0.046 * lift, 0.16 - 0.03 * lift**1.5, 0.16 * heel)
        # Ease the arm pump to rest before reversing the leading side.
        pump = 0.20 * sign * sin(4 * pi * t) * sin(pi * t)
        arm(side, unit([0.36 * sign, -1, pump]), unit([-0.15 * sign, 0.86 + 2 * pump, 0.88]))
    return Step(pose, (pressure, 0.87 + 0.009 * sin(4 * pi * t)**2, 0.10), (0, 0))


def lateral_tap(t: float, *, running: bool = False) -> Step:
    load = ease(t, 0, 0.102) - ease(t, 0.898, 1)
    lift = sin(pi * t)**2
    phase = min(t, 1 - t)
    swing = ease(phase, 0.122, 0.419)
    air = ease(phase, 0.102, 0.27) - ease(phase, 0.27, 0.45)
    if running:
        pose = spine(np.zeros(3), 0.407 + 0.089 * lift, 0, 0.214)
        across = unit([1, 0, -0.102 * lift])
        height, pressure, travel = 0.913 - 0.014 * lift, 0.099, 0.368
        for sign, side in sides(pose):
            side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
            drive = -sign * lift
            upper = -0.356 + 0.688 * drive
            lower = 1.47 + 0.527 * drive
            arm(side, unit([sign * 0.279, -cos(upper), sin(upper)]),
                unit([-sign * (0.096 + 0.309 * drive), -cos(lower), sin(lower)]))
    else:
        pose = body([0, 0, 0], sagittal(0.043))
        height, pressure, travel = 0.987 + 0.035 * lift, 0.066, 0.31
        for sign, side in sides(pose):
            jack_arms(side, sign, lift)

    planted, tapping = pose[3:13], pose[13:23]
    foot(planted, -0.104)
    turn_foot(planted, -0.09)
    # Roll onto the inside of the forefoot. The outer edge rises with the shin.
    foot(tapping, 0.104 + travel * swing, 0.054 * air + 0.0109 * swing, roll=0.18 * air + 0.45 * swing)
    turn_foot(tapping, 0.09 + 0.325 * swing)
    tilt = 0.37 * swing
    right = tapping[SHOE_AXIS]
    normal = cos(tilt) * UP - sin(tilt) * right
    tapping[ANKLE] += (tapping[ANKLE, 1] - tapping[TOE, 1]) * (normal - UP)
    tapping[SHOE_AXIS] = cos(tilt) * right + sin(tilt) * UP
    return Step(pose, (-0.104 * load, height, pressure), (-0.09, 0.09 - 0.42 * swing))


def fast_feet(t: float) -> Step:
    pose = body([0, 0, 0], sagittal(0.24))
    for sign, side in sides(pose):
        phase = t if sign > 0 else 1 - t
        # Reverse at the top without a pause. Settle before transferring load.
        swing = cos(0.5 * pi * min(1, phase / 0.45))**3
        foot(side, 0.144 * sign, 0.04 * swing, 0.16 - 0.027 * swing, 0.14 + 0.03 * swing)
        running_arms(side, sign, -sign * 0.55 * cos(pi * t))
    pressure = 0.144 * (2 * ease(t, 0.45, 0.55) - 1)
    return Step(pose, (pressure, 1.0 + 0.002 * sin(pi * t)**2, 0.156), (0.10, -0.10))


def knee_lift(t: float, key: str) -> Step:
    load = ease(t, 0, 0.114) - ease(t, 0.886, 1)
    lift = ease(t, 0.12, 0.487) - ease(t, 0.513, 0.88)
    pitch = 0.04 + 0.13 * lift if key == "knee-drive" else 0.03
    pose = body([0, 0, 0], sagittal(pitch))
    if key in ("easy-march-in-place", "march-in-place"):
        if key == "easy-march-in-place":
            forward, rise = 0.177, 0.135
            height = 1.019 + 0.024 * lift
            angle, swing, bend = -0.18, 0.51, 0.82
        else:
            forward, rise = 0.32, 0.331
            height = 1.029 + 0.047 * lift
            angle, swing, bend = -0.12, 0.88, 1.39
        for sign, side in sides(pose):
            phase = angle - swing * sign * lift
            upper = unit([0.31 * sign, -cos(phase), sin(phase)])
            arm(side, upper, -sagittal(-phase - bend + 0.33 * sign * lift))
    elif key == "high-knee-march":
        forward, rise = 0.345, 0.397
        height = 1.068 + 0.04 * lift
        for sign, side in sides(pose):
            arm(side, unit([0.55 * sign, 1, 0.17]), unit([-0.09 * sign, 1, 0.25]))
    elif key == "knee-drive":
        forward, rise = 0.345, 0.397
        height = 1.061 - 0.006 * lift
        angle = 0.25 + 2.34 * lift
        pull = 0.28 + 1.83 * lift
        for sign, side in sides(pose):
            upper = unit([0.32 * sign + 0.26 * lift, cos(angle), sin(angle)])
            lower = unit([-(0.45 + 0.24 * lift) * sign + 0.17 * lift, cos(pull), sin(pull)])
            arm(side, upper, lower)
    else:
        raise ValueError(key)
    air = sin(pi * lift)
    toe = 0.16 + lift * forward - 0.062 * air
    for sign, side in sides(pose):
        if sign < 0:
            foot(side, -0.111)
        else:
            foot(side, 0.111 - 0.071 * lift, 0.027 * air + rise * lift, toe, 0.16 * air + 0.055 * lift)
    return Step(pose, (-0.111 * load, height, 0.052), (-0.07, 0.07))


def skater_step(t: float) -> Step:
    load = ease(t, 0, 0.155) - ease(t, 0.845, 1)
    phase = min(t, 1 - t)
    step = ease(phase, 0.174, 0.443)
    air = ease(phase, 0.155, 0.31) - ease(phase, 0.31, 0.463)
    dip = sin(pi * t)**2
    up = unit(sagittal(0.33 + 0.897 * dip) - 0.355 * dip * RIGHT)
    yaw = RIGHT * cos(1.08 * dip) + FORWARD * sin(1.08 * dip)
    across = unit(yaw - up * (up @ yaw))
    pose = body([0, 0, 0], up)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        if sign < 0:
            foot(side, -0.282)
            turn_foot(side, -0.22)
            upper = unit([-1 + 0.69 * dip, 0.12 + 0.16 * dip, -0.16 - 0.61 * dip])
            # Sweep through one angle. Independent Y and Z curves nearly
            # cancelled mid-swing, whipping the hand behind the shoulder.
            lower = unit(sagittal(0.46 - 2.82 * dip) - (0.05 + 0.15 * dip) * RIGHT)
        else:
            foot(side, 0.282 - 0.613 * step, 0.103 * air, 0.16 - 0.461 * step, 0.955 * step + 0.14 * air)
            turn_foot(side, 0.22 * (1 - ease(phase, 0.232, 0.443)))
            upper = unit([cos(1.60 * dip), 0.12 - sin(1.49 * dip), -0.16 + 0.065 * dip])
            lower = unit([0.05 - 0.31 * dip, cos(0.46 + 3.075 * dip), sin(0.46 + 3.075 * dip)])
        arm(side, upper, lower)
    return Step(pose, (-0.282 * load, 0.944 - 0.298 * dip, 0.073), (-0.15, 0.15 + 0.54 * step))


def add_steps(library: dict) -> None:
    for key in ("easy-march-in-place", "march-in-place"):
        if key in library:
            raise ValueError(f"Duplicate motion ID: {key}")
        library[key] = dict(id=key, prop="none", matOffset=0, rearMargin=0, surface="floor")
    library["easy-march-in-place"]["warmupFor"] = "march-in-place"

    def add(key: str, motion: Callable[[float], Step], seconds: float, yaw: float,
            view: list[float], stops: list[float], cues: list[str]) -> None:
        clip = library[key]
        clip.update(duration=seconds, alternating=True, relaxedHands=True, azimuth=yaw, stops=stops, cues=cues)
        bake(clip, stride(motion, seconds), [0, *view])

    peaks = [0, 0.25, 0.5, 0.78]
    add("side-step", lambda t: sideways(t, circles=True), 1.22, 10, [0.82, 0.06, 3.61], peaks,
        ["Hold a half squat", "Step sideways", "Circle the raised arms", "Keep your hips low"])
    add("step-touch", lambda t: sideways(t, circles=False), 1.10, 22, [0.87, 0.08, 3.4], [0, 0.31, 0.54, 0.92],
        ["Stand tall", "Lead to the side", "Swing your arms", "Tap the free foot in"])
    add("lateral-shuffle", shuffle, 1.44, 12, [0.79, 0.10, 3.45], [0, 0.23, 0.45, 0.90],
        ["Sit back", "Push to the side", "Follow without crossing", "Change direction"])
    add("step-jack", lateral_tap, 1.22, 26, [1, 0.06, 3.78], peaks,
        ["Arms at sides", "Step one foot out", "Reach overhead", "Bring the foot in"])
    add("fast-feet", fast_feet, 0.25, 35, [0.866, 0.14, 3.26], peaks,
        ["Stay low", "Tap lightly", "Pump the arms", "Switch feet"])
    add("skater-step", skater_step, 1.64, 22, [0.85, 0, 3.37], peaks,
        ["Soft knees", "Step behind", "Reach toward the opposite shoe", "Return under control"])
    add("knee-drive", lambda t: knee_lift(t, "knee-drive"), 1.22, 40, [1.02, 0.14, 3.9], peaks,
        ["Reach up", "Shift over one foot", "Pull hands to knee", "Extend again"])
    add("high-knee-march", lambda t: knee_lift(t, "high-knee-march"), 1, 46, [1.04, 0.09, 3.87], peaks,
        ["Raise both arms", "Keep the chest tall", "Lift one knee", "Step down lightly"])
    add("easy-march-in-place", lambda t: knee_lift(t, "easy-march-in-place"), 0.84, 46, [0.90, 0, 3.43], peaks,
        ["Stand tall", "Shift your weight", "Lift the opposite foot", "Place it down softly"])
    add("march-in-place", lambda t: knee_lift(t, "march-in-place"), 0.81, 38, [0.90, 0, 3.43], peaks,
        ["Stand tall", "Shift your weight", "Lift knee and opposite arm", "Step down softly"])
