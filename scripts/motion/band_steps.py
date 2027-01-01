"""Keep the band loaded while the stepping foot moves freely."""

from math import cos, pi, sin

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, FORWARD, GRIP_AXIS, PELVIS, SHOE_AXIS, TOE, UP, Demo, Points, add_clip, arm, body, ease,
    reach, reflect, sagittal, sides, unit,
)
from lower_body import guard
from momentum import center_of_mass
from squats import SquatPath, calf_squat, hands_up
from steps import StraightStep, foot, straight_steps, turn_foot


def at_waist(pose: Points, pitch: float) -> None:
    for sign, side in sides(pose):
        wrist = pose[PELVIS] + 0.14 * sagittal(pitch) + [(0.165 + 0.017 * pitch) * sign, 0, 0.054]
        reach(side, wrist, [sign * 0.75, -0.53, -1], [-sign * 0.027, -0.072, 0.051])
        side[GRIP_AXIS] = sagittal(pitch + 1.57)


def walk(t: float, *, action: str) -> StraightStep:
    # A one-tile stride doubles foot spacing on the two-step walk.
    squat = action == "squat"
    count, travel, width, lean, height = {
        "mid": (2, 0.267, 0.321, 0.524, 0.897),
        "walk": (2, 0.3048, 0.3048, 0.399, 0.979),
        "squat": (1, 0.267, 0.292, 0.339, 0.957),
        "low": (1, 0.298, 0.342, 0.563, 0.857),
        "ankles": (2, 0.3048, 0.3048, 0.446, 0.97),
    }[action]
    index = int(t * count)
    phase = count * t - index
    load = ease(phase, 0.44, 0.56) + index
    pressure = (travel + width) * load - (travel * count + width) / 2
    if count == 2:
        pressure -= width * ease(t, 0.462, 0.538)
        pressure *= 0.956
    dip = ease(t, 0.115, 0.469) - ease(t, 0.546, 0.907) if squat else 0
    pitch = lean + 0.254 * dip
    pose = body([0, 0, 0], sagittal(pitch))
    if action in ("walk", "mid"):
        at_waist(pose, pitch)
    else:
        guard(pose)
    for sign, side in sides(pose):
        swing = phase if sign > 0 else 1 - phase
        # Lift clear before moving across the floor.
        reach_out = ease(swing, 0.107, 0.381)
        x = travel * (index + (1 - count) / 2) + sign * (width / 2 + travel * (reach_out - 0.5))
        lift = ease(swing, 0.074, 0.24) - ease(swing, 0.24, 0.427)
        heel = ease(swing, 0.04, 0.296) - ease(swing, 0.296, 0.435)
        foot(side, x, 0.046 * lift, 0.16 - 0.027 * lift**2, 0.117 * heel)
        turn_foot(side, sign * (0.195 if count == 1 else 0.086))
    height -= 0.196 * dip if squat else 0.015 * sin(pi * phase)**4
    return pose, (pressure, height, 0.071)


def abduct(t: float, *, tap: bool) -> StraightStep:
    reverse = tap and t >= 0.5
    if tap:
        phase = min(t % 0.5, 0.5 - t % 0.5) * 2
        dip = 1 - ease(phase, 0, 0.385)
        swing = ease(phase, 0.166, 0.474)
        lift = ease(phase, 0.135, 0.319) - ease(phase, 0.337, 0.48)
        weight = ease(phase, 0, 0.148)
        pelvis = 0.914 - 0.189 * dip
    else:
        dip = ease(t, 0, 0.234) - ease(t, 0.246, 0.505)
        swing = ease(t, 0.438, 0.693) - ease(t, 0.724, 0.884)
        lift = ease(t, 0.394, 0.524) - ease(t, 0.859, 0.928)
        weight = ease(t, 0.205, 0.397) - ease(t, 0.943, 1)
        pelvis = 0.921 - 0.295 * dip - 0.012 * weight * (1 - lift)
    pitch = 0.10 + 0.52 * dip
    roll = 0.217 * swing
    up = np.array([sin(roll) * cos(pitch), cos(roll) * cos(pitch), sin(pitch)])
    pose = body([0, 0, 0], up)
    foot(pose[13:23], 0.17)
    turn_foot(pose[13:23], 0.15)
    leg = pose[3:13]
    width = 0.295 if tap else 0.315
    ankle_y = 0.08 + 0.058 * swing + (0.061 if tap else 0.066) * swing**2 + 0.032 * lift
    leg[ANKLE] = [-0.17 - width * swing, ankle_y, 0.035 * swing]
    leg[TOE] = leg[ANKLE] + forefoot((0.42 if tap else 0.22) * swing)
    turn_foot(leg, -0.15)
    # The free foot follows the tilt of the shin.
    tilt = 0.52 * swing
    normal = cos(tilt) * UP + sin(tilt) * leg[SHOE_AXIS]
    leg[TOE] += (leg[TOE, 1] - ankle_y) * (normal - UP)
    leg[SHOE_AXIS] = cos(tilt) * leg[SHOE_AXIS] - sin(tilt) * UP
    # Change the stepping side but keep the same forearm on top.
    if reverse:
        pose = reflect(pose[None])[0]
        weight *= -1
    if tap:
        for sign, side in sides(pose):
            pitch = 0.461 - sign * 0.177
            arm(side, unit([0.08 * sign, -sin(pitch), cos(pitch)]),
                unit([-sign, 0.049, -0.127 * sign]), sign * FORWARD)
    else:
        guard(pose)
    # Start with a bent-knee estimate for the target centre of mass. The
    # stride solver then fits both knee positions to the planted shoes.
    reference = pose.copy()
    reference[[4, 14], 1] = -0.414 + 0.134 * dip
    reference[14 if reverse else 4, 1] += 0.081 * swing
    reference[[5, 6, 15, 16], 1] -= pelvis
    height = pelvis + center_of_mass(reference[None])[0, 1]
    return pose, (0.154 * weight, height, 0.067)


def kickback(t: float) -> StraightStep:
    lift = ease(t, 0, 0.416) - ease(t, 0.536, 1)
    pose = body([0, 0, 0], sagittal(0.70))
    at_waist(pose, 0.70)
    foot(pose[13:23], 0.131)
    leg = pose[3:13]
    axis = sagittal(0.46 + 0.674 * lift)
    leg[ANKLE] = [-0.046, 0.894, -0.064 + 0.033 * lift] - (0.842 + 0.017 * lift) * axis
    leg[TOE] = leg[ANKLE] + forefoot(0.31 + 0.68 * lift)
    return pose, (0.131, 0.956 + 0.022 * lift, 0.063)


BANDED = SquatPath(0.175, 0.195, 0.244, (0.93, 0, 0.052), (0.34, 0.18, 0.543))


def add_band_step(library: dict, demo: Demo, *, action: str) -> None:
    alternate = action not in ("tap", "calf", "kickback")
    if action == "calf":
        result = calf_squat(BANDED, demo.seconds, 0.352, hands_up)
    elif action == "kickback":
        result = straight_steps(kickback, demo.seconds, alternating=False)
    elif action in ("tap", "abduct"):
        result = straight_steps(lambda t: abduct(t, tap=action == "tap"), demo.seconds, alternating=alternate)
    else:
        result = straight_steps(lambda t: walk(t, action=action), demo.seconds, alternating=True)
    add_clip(library, demo.key, demo.seconds, result, (demo.yaw, 10, 0.839, 0, 3.84),
             demo.cues, stops=demo.stops, prop="ankleBand" if action in ("ankles", "abduct") else "thighBand",
             surface="floor", alternating=alternate)
