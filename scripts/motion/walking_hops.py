"""Walk from a narrow stance into a plank with two-foot jumps."""

from math import atan2, radians
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from blast_off import plank_press
from dynamics import crouch_pole, forefoot
from kinematics import (
    CHEST, PELVIS, RIGHT, SHOE_AXIS, TOE, WRIST, Demo, Points, add_clip, body, ease, glide, sagittal,
    sides, stance,
)
from plank_hops import Hop, hop_duration, jump
from walkout_combinations import overhead
from walkouts import HINGE, walk_hands

Action = Literal["double_jack", "hop_reach", "floor_hop", "press_hop"]

# These short, low hops start in the same plank. Their shoulder and heel
# curves keep the pressure under the palms from the last toe off until landing.
PLANK_JACK = Hop(
    82, 27, 55,
    np.array([
        [0.454, 0.06973499, 0.618, 1.11],
        [0.44795074, 0.11229192, 0.61994986, 1.12223457],
        [0.44023183, 0.16155242, 0.6224596, 1.15455933],
        [0.43612696, 0.18945271, 0.62357091, 1.19168381],
        [0.43466004, 0.13178555, 0.62285943, 1.18036733],
        [0.46255224, 0.03107188, 0.60467331, 1.2019924],
        [0.48807472, 0.07715381, 0.60403729, 1.31458103],
        [0.49735261, 0.05516308, 0.60867812, 1.30831881],
        [0.4996104, 0.05133977, 0.61003141, 1.30821732],
        [0.49820576, 0.05747801, 0.60794472, 1.30990042],
        [0.49007658, 0.08628991, 0.60259854, 1.31136402],
        [0.47095976, 0.05677765, 0.60168181, 1.20719679],
        [0.43737288, 0.14374438, 0.62252709, 1.18964287],
        [0.43694342, 0.19145946, 0.62356059, 1.19888619],
        [0.44298757, 0.16421471, 0.62243299, 1.16619357],
        [0.4531033, 0.1169283, 0.61992988, 1.13836893],
        [0.461, 0.0763327, 0.618, 1.129],
    ]),
    np.array([
        [0.075, 0.0366, -0.672],
        [0.0916485, 0.048869, -0.6789075],
        [0.1213901, 0.0519484, -0.6768166],
        [0.1545289, 0.0534466, -0.6722379],
        [0.1828589, 0.0551226, -0.668778],
        [0.212889, 0.0550734, -0.6652806],
        [0.2400678, 0.0534336, -0.6621951],
        [0.2696018, 0.0519626, -0.6594132],
        [0.2969258, 0.0488686, -0.6548818],
        [0.314, 0.0366, -0.644],
    ]),
)

FORWARD_HOP = Hop(
    105, 34, 71,
    np.array([
        [0.454, 0.06973499, 0.618, 1.11],
        [0.44908479, 0.10110524, 0.61457974, 1.09639757],
        [0.435978, 0.16434396, 0.6149986, 1.09525324],
        [0.4196716, 0.22806276, 0.61871364, 1.12289093],
        [0.4103275, 0.26336888, 0.62272293, 1.1576709],
        [0.41162269, 0.20401692, 0.62542759, 1.12089203],
        [0.44265603, 0.09733405, 0.61649736, 1.12924687],
        [0.49031376, 0.02776152, 0.59921304, 1.26158753],
        [0.54293455, 0.09875298, 0.59949293, 1.3417871],
        [0.60209915, 0.13014892, 0.60028393, 1.22964731],
        [0.64194433, 0.23164703, 0.60681633, 1.09946544],
        [0.66728932, 0.32139157, 0.61259112, 0.95088438],
        [0.68939875, 0.39633881, 0.61028103, 0.84670224],
        [0.69347449, 0.43245596, 0.609997, 0.75902786],
        [0.69259424, 0.48764701, 0.60776228, 0.79928818],
        [0.66477386, 0.59802748, 0.61335005, 0.95567477],
        [0.62571632, 0.6835736, 0.6227398, 1.04987035],
        [0.60291932, 0.73542678, 0.62272322, 1.15375846],
        [0.58914759, 0.75088367, 0.62123169, 1.18787348],
        [0.58299893, 0.74708259, 0.61827952, 1.18641656],
        [0.58180772, 0.7339991, 0.61484735, 1.16704053],
        [0.583, 0.72232929, 0.612, 1.151],
    ]),
    np.array([
        [0.075, 0.0366, -0.672],
        [0.0753889, 0.05094, -0.6741095],
        [0.080223, 0.0500099, -0.654639],
        [0.0823524, 0.0456413, -0.6219333],
        [0.0830367, 0.052926, -0.5885741],
        [0.0836275, 0.0638425, -0.5523124],
        [0.0845575, 0.0736369, -0.5151497],
        [0.0856708, 0.0752756, -0.4756663],
        [0.0872701, 0.0693791, -0.4370527],
        [0.0857183, 0.0625535, -0.4087909],
        [0.0769974, 0.0506945, -0.3867347],
        [0.078, 0.0366, -0.371],
    ]),
)

# A narrower stance needs a larger transfer before the last hand lifts.
# Phase of the standing walk, then lateral displacement in metres.
PHASE = CubicSpline(
    [0, 0.077, 0.141, 0.179, 0.219, 0.247, 0.267, 0.317, 0.345, 0.38, 0.41, 0.443, 0.469, 0.5],
    [0, 0.08, 0.15, 0.195, 0.235, 0.26, 0.281, 0.322, 0.35, 0.378, 0.407, 0.442, 0.468, 0.5],
)
SWAY = CubicSpline(
    [0, 0.08, 0.14, 0.17, 0.19, 0.204, 0.218, 0.232, 0.246, 0.26, 0.274, 0.288, 0.302,
     0.316, 0.33, 0.344, 0.358, 0.372, 0.386, 0.4, 0.414, 0.428, 0.442, 0.456, 0.47, 0.5],
    [0, 0.00027, 0.001456, 0.003646, 0.006925, 0.009864, 0.01029, 0.004318, -0.011032,
     -0.032126, -0.049855, -0.05858, -0.057043, -0.042966, -0.012136, 0.028591, 0.055432,
     0.064413, 0.056231, 0.025224, -0.028675, -0.075224, -0.097846, -0.097324, -0.07181, 0],
    bc_type="clamped",
)


def approach(clock: float, plank: Points) -> Points:
    t = float(PHASE(clock))
    finish = ease(t, 0.37, 0.50)
    height, depth, tilt = HINGE(t)
    # The last pair of hand steps widens the base for the jump.
    end_height, end_depth, end_tilt = HINGE(0.5)
    height += (plank[PELVIS, 1] - end_height) * finish
    depth += (plank[PELVIS, 2] - end_depth) * finish
    axis = plank[CHEST] - plank[PELVIS]
    pitch = radians(tilt) + (atan2(axis[2], axis[1]) - radians(end_tilt)) * finish
    pose = body([SWAY(clock), height, depth], sagittal(pitch))
    foot = forefoot(1.11 * ease(t, 0.187, 0.376))
    for (sign, side), (_, target) in zip(sides(pose), sides(plank), strict=True):
        side[SHOE_AXIS] = RIGHT
        pole = (1 - finish) * crouch_pole(sign, tilt, 0.54) + finish * np.array([sign * 0.118, -0.85, 0.74])
        stance(side, target[TOE] - foot, pole, foot)
    wrist = plank[13 + WRIST]
    walk_hands(pose, t, landing=(wrist[0], wrist[2]), flare=0.35 + 0.4 * finish)
    return pose


def add_walk_hop(library: dict, demo: Demo, *, action: Action) -> None:
    match action:
        case "double_jack":
            hop, reps = PLANK_JACK, 2
        case "floor_hop" | "hop_reach" | "press_hop":
            hop, reps = FORWARD_HOP, 1
        case _:
            raise ValueError(f"Unknown walkout hop: {action}")
    outbound = jump(hop)
    # Move the high plank to the standing walk's toes, leaving the shoe and grip axes unchanged.
    offset = 0.16 - hop.toes[0, 2]
    outbound[:, :11, 2] += offset
    outbound[:, 13:21, 2] += offset
    plank = outbound[0]

    def walk(t: float) -> Points:
        if action == "floor_hop":
            # Start with palms already down and accelerate into the first step.
            return approach(0.187 + 0.626 * glide(t / 2, ramp=0.09), plank)
        pose = approach(t / 2, plank)
        if action == "hop_reach":
            return overhead(pose, 1 - glide(float(PHASE(t / 2)) / 0.184, ramp=0.358))
        return pose

    steps = 393 if action == "floor_hop" else 571
    entry = np.stack([walk(t) for t in np.linspace(0, 1, steps + 1)])
    parts = [entry[:-1]]
    if action == "press_hop":
        press = np.stack([plank_press(plank, glide(t, ramp=0.4), 0.202) for t in np.linspace(0, 1, 93)])
        parts.extend((press[:-1], press[:0:-1]))
    parts.extend([outbound[:-1], outbound[:0:-1]] * reps)
    track = np.concatenate([*parts, entry[::-1]])
    camera = {
        "hop_reach": (14, 0.96, 0.73, 4.65),
        "floor_hop": (18, 0.43, 0.80, 3.66),
    }.get(action, (14, 0.815, 0.73, 4.31))
    add_clip(library, demo.key, hop_duration(demo, track), track, (demo.yaw, *camera), demo.cues,
             stops=demo.stops, matOffset=0.90)
