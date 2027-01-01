"""Contact-first floor exercises. Distances in metres, angles in radians."""

from math import acos, asin, cos, pi, sin, sqrt

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, RIGHT, SOLE,
    SHOULDER, SHOE_AXIS, TOE, UP, WRIST, Points, bake, body, ease, grip, joint, kneel, reach,
    sagittal, sides, stance, unit,
)
from side_support import hip_dip


def brace_on_toes(side: Points, toe: Points) -> None:
    # The body rocks slightly about the ball of the foot. A fixed ankle would
    # either bend the knee or force the toes to skate as the shoulders move.
    side[TOE] = toe
    side[SHOE_AXIS] = RIGHT
    side[ANKLE] = joint(side[HIP], toe, UP, 0.86, np.linalg.norm(SOLE))
    side[KNEE] = (side[HIP] + side[ANKLE]) / 2


def pike(t: float) -> Points:
    lower = ease(t, 0, 0.48) - ease(t, 0.55, 1)
    foot = forefoot(0.89)
    ankle = np.array([0.156, 0.036, -0.57]) - foot
    y = 0.962 - 0.292 * lower
    z = ankle[2] + sqrt(0.851**2 - (y - ankle[1])**2 - 0.051**2)
    pose = body([0, y, z], sagittal(2.36 - 0.04 * lower))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(2.432)
    for sign, leg in sides(pose):
        stance(leg, ankle * [sign, 1, 1], [0.21 * sign, -1, 1], foot)
        reach(leg, [0.24 * sign, 0.047, 0.26], [0.45 * sign, 0.12, -1], PALM)
    return pose


def bird_dog(t: float) -> Points:
    extend = ease(t, 0, 0.39) - ease(t, 0.60, 1)
    # Unweight the free hand and knee before reaching out along the mat.
    lift = (ease(t, 0, 0.10) - ease(t, 0.90, 1)) * (1 - extend)
    pose = body([0, 0.0598 + 0.43 * cos(0.08), 0], sagittal(1.315))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(1.49)
    for sign, side in sides(pose):
        leg = extend if sign > 0 else 0
        knee = side[HIP] - 0.43 * sagittal(0.08 + 1.205 * leg)
        heel = 0.29 * sin(pi * leg) - 0.323 * leg
        if sign > 0:
            heel += 0.13 * lift
        kneel(side, knee, heel_lift=heel, toe_drop=leg)
        arm = extend if sign < 0 else 0
        swing = (pi - 1.315) * arm
        direction = sagittal(pi - swing)
        pole = np.array([0.30 * sign, -sin(swing), -cos(swing)])
        span = side[SHOULDER, 1] - 0.047 - 0.024 * sin(pi * arm) + 0.004 * arm
        wrist = side[SHOULDER] + span * direction
        if sign < 0:
            wrist += 0.026 * lift * UP
        reach(side, wrist, pole, sagittal(1.743 - swing * 0.234))
    return pose


def mountain_climber(t: float) -> Points:
    # Lift the hips as the moving shin clears the mat. The other leg stays
    # extended from a fixed toe plant and both wrists remain under the shoulders.
    drive = sin(pi * t) ** 2
    support = sagittal(1.267 - 0.155 * drive)
    foot = forefoot(1.12)
    heel = 0.036 - foot[1]
    pelvis = np.array([0, heel, -0.70]) + support * 0.86
    tilt = asin((0.613 - pelvis[1]) / 0.52)
    pose = body(pelvis, sagittal(pi / 2 - tilt))
    for sign, side in sides(pose):
        angle = 2.19 * drive if sign > 0 else 0
        if sign < 0:
            side[KNEE] = side[HIP] - 0.43 * support
            side[ANKLE] = [sign * 0.105, heel, -0.70]
        else:
            thigh = unit(sagittal(1.267 - angle) - 0.16 * drive * RIGHT)
            side[KNEE] = side[HIP] - thigh * 0.43
            rise = heel + 0.085 * drive - side[KNEE, 1]
            side[ANKLE] = side[KNEE] + [0, rise, -sqrt(0.43**2 - rise**2)]
        side[TOE] = side[ANKLE] + foot
        reach(side, [sign * 0.245, 0.047, 0.535], [sign * 0.5, 0, -1], PALM)
    return pose


def plank_walkup(t: float) -> Points:
    phase = min(t, 1 - t)
    first = ease(phase, 0.054, 0.205)
    second = ease(phase, 0.294, 0.445)
    # Come to rest on both forearms before reversing the same two transfers.
    shift = -0.074 * sin(4 * pi * phase) * (1 - ease(phase, 0.38, 0.495))
    low = 0.044 + sqrt(0.30**2 - shift**2)
    high = 0.047 + sqrt(0.579**2 - shift**2)
    height = high + (low - high) * ease(phase, 0.04, 0.205)
    tilt = asin((height - 0.185) / 1.38)
    axis = sagittal(pi / 2 - tilt)
    pose = body([shift, height, 0.578] - 0.52 * axis, axis)
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([0.252 * sign, 0.036, -0.727]))
        lower = first if sign > 0 else second
        wrist = [0.185 * sign, 0.047 + 0.087 * sin(pi * lower), 0.578 + 0.28 * lower]
        # Flat on the mat, the wrist centre sits 3 mm above the elbow centre.
        reach(side, wrist, [sign * 0.139 * (1 - lower), -0.003 / 0.28, -1], PALM)
    return pose


def snow_angel(t: float) -> Points:
    arc = ease(min(t, 1 - t), 0, 0.495)
    pose = body([0, 0.119, 0.01], sagittal(pi / 2 - 0.011))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(pi / 2 - 0.036)
    sweep = 0.127 + 2.858 * arc
    for sign, side in sides(pose):
        side[KNEE] = side[HIP] + [0, -0.053, -sqrt(0.43**2 - 0.053**2)]
        side[ANKLE] = side[KNEE] + [0, 0.07, -sqrt(0.43**2 - 0.07**2)]
        side[TOE] = side[ANKLE] + [0, -0.09, -sqrt(0.044**2 + 0.16**2 - 0.09**2)]
        side[SHOE_AXIS] = RIGHT
        # Retract the shoulder blades and roll the thumbs up through the T.
        side[SHOULDER] += [-0.013 * arc * sign, 0.019 * arc, 0.021 - 0.026 * arc]
        arm = unit([sign * sin(sweep), 0.046 + 0.094 * arc, cos(sweep)])
        side[ELBOW] = side[SHOULDER] + 0.30 * arm
        side[WRIST] = side[ELBOW] + 0.28 * arm
        side[HAND] = side[WRIST] + 0.07 * arm
        normal = unit(UP - arm * arm[1])
        thumb = sign * unit(np.cross(arm, UP))
        side[GRIP_AXIS] = cos(pi * arc) * thumb + sin(pi * arc) * normal
    return pose


def push_up(t: float, width: float, bottom: float, flare: float, *, release: bool) -> Points:
    if release:
        lower = ease(t, 0, 0.38) - ease(t, 0.62, 1)
        lift = ease(t, 0.38, 0.47) - ease(t, 0.53, 0.62)
    else:
        lower = ease(t, 0, 0.51) - ease(t, 0.54, 1)
        lift = 0

    # The heels come forward as the chest lowers. Derive shoulder travel
    # from the ankle pivot so a straight knee doesn't force the foot up.
    top = 0.047 + sqrt(0.579**2 - (width - 0.185)**2 - 0.036**2)
    height = top + (bottom - top) * lower
    toes = np.array([0, 0.0366, -0.726])
    ankle = toes - forefoot(0.78 + 0.54 * lower)
    trunk = sagittal(acos((height - ankle[1]) / 1.38))
    pose = body(ankle + 0.86 * trunk, trunk)
    if release:
        pose[HEAD] += 0.017 * lower * UP
    for sign, side in sides(pose):
        brace_on_toes(side, toes + sign * 0.105 * RIGHT)
        wrist = [sign * (width + 0.015 * lift), 0.047 + 0.055 * lift, 0.463]
        reach(side, wrist, [sign * flare, 0.12 * lower + 0.58 * lift, -1], PALM)
    return pose


def staggered_push_up(t: float) -> Points:
    lower = ease(t, 0, 0.235) - ease(t, 0.255, 0.49)
    # Move weight over the planted palm before each step. The wide toe
    # stance keeps the pressure inside that hand's triangle of support.
    shift = 0.104 * (ease(t, 0.44, 0.60) - 2 * ease(t, 0.665, 0.825) + ease(t, 0.89, 1))
    height = 0.616 - 0.440 * lower - shift**2
    tilt = asin((height - 0.197) / 1.38)
    axis = sagittal(pi / 2 - tilt)
    pose = body([shift, height, 0.584 + 0.162 * lower] - 0.52 * axis, axis)
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([0.25 * sign, 0.0369, -0.630]))
        step = ease(t, 0.57, 0.69) if sign < 0 else 1 - ease(t, 0.803, 0.923)
        # Retract at the bottom. At the top each shoulder follows its hand
        # so both elbows can straighten despite the stagger.
        raised = -0.012 + 0.014 * step
        side[SHOULDER] += [0, raised * (1 - lower) + 0.021 * lower, 0.015 * (2 * lower - 1)]
        wrist = [0.218 * sign, 0.047 + 0.045 * sin(pi * step), 0.435 + 0.102 * step]
        reach(side, wrist, [sign * 0.413, 0, -1], PALM)
    return pose


def turn_palm(side: Points, *, lift: float, turn: float, angle: float) -> None:
    # Turn the forearm as the elbow comes forward. A free interpolation
    # of the palm can bend the hand sideways or land on the thumb.
    wrist = side[WRIST]
    lower = unit(wrist - side[ELBOW])
    flat = unit(np.cross(lower, UP))
    thumb = cos(turn) * flat + sin(turn) * np.cross(flat, lower)
    direction = cos(angle) * lower + sin(angle) * np.cross(thumb, lower)
    side[GRIP_AXIS] = unit(lift * thumb - (1 - lift) * RIGHT)
    side[HAND] = wrist + 0.07 * unit(lift * direction + (1 - lift) * unit(PALM))


def shoulder_tap(t: float) -> Points:
    tap = ease(t, 0.153, 0.47) - ease(t, 0.53, 0.847)
    transfer = sin(pi * t) * (1 + 0.4 * cos(pi * t)**2)
    rock = 0.006 * transfer**2
    pose = body([-0.075 * transfer, 0.457 - rock, 0.115 - rock], sagittal(1.247))
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([sign * 0.294, 0.036, -0.673]))
        wrist = np.array([sign * 0.183, 0.047, 0.562])
        if sign < 0:
            reach(side, wrist, [-0.45, 0, -1], PALM)
            side[GRIP_AXIS] = RIGHT
            continue
        target = pose[CHEST] + [-0.044, -0.1315, 0.121]
        wrist += tap * (target - wrist) + sin(pi * tap) * (0.019 * FORWARD - 0.048 * UP)
        reach(side, wrist, [0.45 - 0.3994 * tap, -tap, -1 + 1.4656 * tap])

        turn = 1.6555 * ease(wrist[1], 0.147, 0.485)
        turn_palm(side, lift=ease(tap, 0.017, 0.22), turn=turn, angle=1.38 - 1.687 * tap)
    return pose


def renegade(t: float) -> Points:
    # Load the supporting hand before a dumbbell leaves the ground.
    shift = ease(t, 0, 0.217) - ease(t, 0.789, 1)
    pull = ease(t, 0.211, 0.479) - ease(t, 0.53, 0.8)
    pose = body([-0.098 * shift, 0.554 - 0.008 * shift, 0.032], sagittal(1.221))
    for sign, side in sides(pose):
        brace_on_toes(side, np.array([0.344 * sign, 0.03745, -0.643]))
        center = np.array([sign * 0.186, 0.084, 0.523])
        if sign > 0:
            # Follow the elbow back in an arc to keep the forearm over the handle.
            center += pull * np.array([0.042, 0.337, -0.288])
            center[2] -= 0.073 * sin(pi * pull)
        grip(side, center, [0.36 * sign, 0, -1], FORWARD)
    return pose


def refine_floor(library: dict) -> None:
    # Show narrow vs shoulder-width hands from the front, and the gap
    # under the released palms from just above the floor.
    for key, width, bottom, flare, azimuth, elevation in [
        ("push-up", 0.245, 0.160, 0.48, 50, 8),
        ("close-grip-push-up", 0.140, 0.177, 0.145, 26, 7),
        ("triceps-push-up", 0.185, 0.177, 0.14, 26, 7),
        ("hand-release-push-up", 0.245, 0.121, 0.46, 82, 4),
    ]:
        clip = library[key]
        release = key == "hand-release-push-up"
        duration = 4 if release else 3.4
        clip.update(duration=duration, stops=[0, 0.25, 0.52, 0.76], azimuth=azimuth, elevation=elevation)
        times = np.linspace(0, 1, 2 * round(60 * duration) + 1)
        poses = [push_up(t, width, bottom, flare, release=release) for t in times]
        camera = [0, 0.37, 0.10, 3.0] if release else [0, 0.36, 0.20, 3.24]
        bake(clip, np.stack(poses), camera)

    # A pure side view hides the far hand and the weight transfer.
    library["bird-dog"].update(azimuth=62, elevation=35)
    library["mountain-climber"].update(azimuth=65, elevation=14)
    library["plank-up-down"].update(azimuth=60, elevation=19)
    library["renegade-row"].update(azimuth=46, elevation=7, pairSize="large")
    library["shoulder-tap"]["azimuth"] = 34
    library["side-plank-dip"]["cues"] = [
        "Stack over the elbow", "Lower the hips", "Hover above the mat", "Lift in line. Work both sides"]
    library["staggered-push-up"].update(
        alternating=True, azimuth=46, elevation=24, stops=[0, 0.235, 0.44, 0.65],
        cues=["Offset the hands", "Angle elbows back", "Press up as one unit", "Switch one hand at a time"])
    library["reverse-snow-angel"].update(azimuth=56, elevation=37, matOffset=0,
        cues=["Reach overhead", "Sweep wide, thumbs up", "Palms up by hips", "Return overhead"])
    for key, exercise, duration, camera in [
        ("bird-dog", bird_dog, 6, [0, 0.22, 0.22, 3.53]),
        ("pike-push-up", pike, 2.5, [0, 0.468, 0.015, 2.99]),
        ("mountain-climber", mountain_climber, 0.82, [0, 0.31, 0.16, 2.88]),
        ("side-plank-dip", hip_dip, 3.4, [-0.10, 0.65, -0.08, 3.10]),
        ("plank-up-down", plank_walkup, 4.36, [0, 0.25, 0.12, 3.14]),
        ("staggered-push-up", staggered_push_up, 4.2, [0, 0.21, 0.15, 3.16]),
        ("shoulder-tap", shoulder_tap, 2.08, [0, 0.30, 0.15, 2.98]),
        ("reverse-snow-angel", snow_angel, 4.435, [0, 0.02, 0.25, 3.51]),
        ("renegade-row", renegade, 3.4, [0, 0.38, 0.03, 3.48]),
    ]:
        clip = library[key]
        clip["duration"] = duration
        times = np.linspace(0, 1, 2 * max(120, round(60 * duration)) + 1)
        bake(clip, np.stack([exercise(t) for t in times]), camera)
