"""Walk on the palms from a plank, a pike or a standing hip hinge."""

from math import asin, cos, pi, radians, sqrt

import numpy as np
from scipy.interpolate import CubicSpline

from dynamics import crouch_pole, forefoot
from floor_work import brace_on_toes
from kinematics import (
    PALM, RIGHT, SHOE_AXIS, UP, Points, add_clip, body, ease, glide, joint, kneel, reach, sagittal,
    sides, stance,
)


def hand_walkout(t: float, *, knees: bool = False) -> Points:
    # Two short steps per hand, then reverse. The leading arm controls how
    # far the chest can stay above the mat as the shoulder opens.
    step = (t - 0.095) / 0.105
    # The knees are closer together than the toes, so they need a larger transfer.
    sway = (0.055 if knees else 0.040) * cos(pi * step) * (ease(t, 0, 0.067) - ease(t, 0.414, 0.5))
    lead = ease(t, 0.018, 0.124) + ease(t, 0.220, 0.329)
    reach_z = 1.377 + 0.16 * lead
    if knees:
        # Pivot from the knees. The lateral weight shift shortens both
        # the thigh and the supporting arm in the sagittal plane.
        center = np.array([0, 0.061, 0.631])
        length = 0.52 + sqrt(0.43**2 - sway**2)
        chest = joint(center, [0, 0.047, reach_z], UP, length, sqrt(0.577**2 - sway**2))
        trunk = (chest - center) / length
        pose = body(chest + sway * RIGHT - 0.52 * trunk, trunk)
        for sign, side in sides(pose):
            kneel(side, center + 0.105 * sign * RIGHT)
    else:
        chest_z = 1.392 + 0.015 * lead
        height = 0.047 + sqrt(0.577**2 - (reach_z - chest_z)**2 - sway**2)
        trunk = sagittal(pi / 2 - asin((height - 0.198) / 1.38))
        pose = body([sway, height, chest_z] - 0.52 * trunk, trunk)
        for sign, side in sides(pose):
            brace_on_toes(side, np.array([0.24 * sign, 0.0366, 0.16]))
    for sign, side in sides(pose):
        swing = step if sign < 0 else step - 1
        progress = ease(swing, -0.28, 0.28) + ease(swing, 1.72, 2.28)
        lift = sum(0.046 * 4 * u * (1 - u) for u in (ease(swing, -0.345, 0.345), ease(swing, 1.655, 2.345)))
        wrist = [0.185 * sign, 0.047 + lift, 1.377 + 0.16 * progress]
        reach(side, wrist, [sign * 0.54, 0, -1], PALM)
    return pose


# The inchworm hinges, walks to a high plank and reverses. Time is a fraction
# of the full repetition. Distances in metres, angles in degrees.
# Pelvis height, depth and trunk pitch.
HINGE = CubicSpline(
    [0, 0.05, 0.10, 0.15, 0.185, 0.20, 0.235, 0.27, 0.305, 0.34, 0.375, 0.41, 0.445, 0.48, 0.50],
    [[0.932, 0.015, 1], [0.886, -0.055, 16], [0.757, -0.175, 52], [0.665, -0.178, 84],
     [0.642, -0.142, 98], [0.672, -0.115, 101], [0.708, -0.018, 106], [0.722, 0.122, 108],
     [0.720, 0.308, 107.5], [0.700, 0.480, 105], [0.615, 0.635, 96], [0.519, 0.7675, 84.8],
     [0.453, 0.883, 77], [0.446, 0.951, 70.2], [0.446, 0.957, 70.05]],
    bc_type="clamped",
)
# Shift more weight to the planted hand as the hips move away from the heels.
TRANSFER = CubicSpline(
    [0, 0.10, 0.16, 0.192, 0.239, 0.313, 0.382, 0.450, 0.5],
    [0, 0, 0, -0.006, 0.031, -0.054, 0.069, -0.079, 0], bc_type="clamped",
)
# Wrist height, depth and palm pitch up to first contact.
PLANT = CubicSpline(
    [0, 0.06, 0.12, 0.155, 0.195],
    [[0.892, 0.072, -83], [0.822, 0.186, -59], [0.467, 0.412, -53],
     [0.200, 0.498, -23], [0.047, 0.540, -9.86]], bc_type="clamped",
)


def hand_step(phase: float, height: float) -> tuple[float, float]:
    # Take weight off the palm before moving it. Lead with the hand so
    # the elbow can finish extending as the wrist settles.
    lift = glide(phase / 0.026 + 1, ramp=0.18) - glide(phase / 0.026, ramp=0.18)
    travel = glide(phase / 0.048 + 0.5, ramp=0.18)
    return travel + 0.23 * travel * (1 - travel), height * lift


def walk_hands(pose: Points, t: float, *, landing: tuple[float, float] = (0.18, 1.416),
               flare: float = 0.35) -> None:
    wrist_y, wrist_z, pitch = PLANT(min(t, 0.195))
    width = 0.18 + 0.075 * (1 - ease(t, 0.031, 0.169))
    for sign, side in sides(pose):
        phase, middle = (t, 0.830) if sign < 0 else (t - 0.07, 1.117)
        # Let the shoulder travel forward before taking weight on the lead hand.
        first, high = hand_step(phase - (0.238 if sign < 0 else 0.2335), 0.077)
        second, low = hand_step(phase - 0.3735, 0.052)
        travel = (middle - 0.540) * first + (landing[1] - middle) * second
        wrist = [sign * (width + (landing[0] - 0.18) * second), wrist_y + high + low, wrist_z + travel]
        reach(side, wrist, [flare * sign, 0, -1], sagittal(radians(90 - pitch)))


def inchworm(t: float) -> Points:
    height, depth, tilt = HINGE(t)
    pose = body([TRANSFER(t), height, depth], sagittal(radians(tilt)))
    foot = forefoot(radians(68) * ease(t, 0.187, 0.376))
    for sign, side in sides(pose):
        toe = np.array([sign * 0.213, 0.036, 0.16])
        side[SHOE_AXIS] = RIGHT
        stance(side, toe - foot, crouch_pole(sign, tilt, 0.62), foot)
    walk_hands(pose, t)
    return pose


PIKE = CubicSpline(
    [0, 0.0875, 0.19, 0.2925, 0.395, 0.50],
    [[0.965, 0.210, 134.6], [0.932, 0.286, 132], [0.889, 0.459, 125.5],
     [0.749, 0.650, 107.5], [0.531, 0.870, 85.4], [0.446, 0.957, 70.05]],
    bc_type="clamped",
)


def pike_walkout(t: float) -> Points:
    height, depth, tilt = PIKE(t)
    step = (t - 0.095) / 0.105
    shift = 0.060 * cos(pi * (step - 0.04)) * (ease(t, 0, 0.072) - ease(t, 0.435, 0.5))
    pose = body([shift, height, depth], sagittal(radians(tilt)))
    foot = forefoot(0.56 + 0.627 * ease(t, 0, 0.42))
    for sign, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
        toe = np.array([sign * 0.213, 0.036, 0.16])
        stance(side, toe - foot, crouch_pole(sign, tilt, 0.42), foot)
        phase, middle = (step, 0.935) if sign < 0 else (step - 1, 1.160)
        first, high = hand_step(phase * 0.07, 0.057)
        second, low = hand_step((phase - 2) * 0.07, 0.052)
        wrist_z = 0.744 + (middle - 0.744) * first + (1.416 - middle) * second
        reach(side, [sign * 0.18, 0.047 + high + low, wrist_z], [sign * 0.43, 0, -1], PALM)
    return pose


def add_walkouts(library: dict) -> None:
    for key, motion, duration, camera, azimuth, elevation, stops, cues in [
        ("hand-walkout", hand_walkout, 5.2, [0, 0.33, 0.985, 3.72], 63, 18, [0, 0.18, 0.46, 0.65],
         ["Start in high plank", "Walk one hand at a time", "Pause with hips steady", "Return under your shoulders"]),
        ("inchworm-walkout", inchworm, 8, [0, 0.815, 0.73, 4.31], 60, 14, [0, 0.19, 0.48, 0.63],
         ["Stand tall", "Hinge and plant your palms", "Hold a high plank", "Walk back and stand up"]),
    ]:
        outward = np.stack([motion(t) for t in np.linspace(0, 0.5, round(60 * duration) + 1)])
        add_clip(library, key, duration, np.concatenate([outward, outward[-2::-1]]),
                 (azimuth, elevation, *camera[1:]), cues, stops=stops, matOffset=0.90)
