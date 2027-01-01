"""Roll the spine before rotating the pelvis to sit, with the heels kept on the mat."""

from math import asin, pi
from typing import Literal

import numpy as np

from arm_lifts import hold_short_bar
from bell_presses import hold_horns
from cross_curls import shoulder_line
from curl_targets import punch_from_guard
from dynamics import forefoot
from hollow import from_rest
from kinematics import (
    CHEST, FORWARD, PELVIS, RIGHT, SHOE_AXIS, SHOULDER, UP, ClipOptions, Demo, Points, add_clip, ease, sides, stance, unit,
)
from reverse_table import rolling_heel
from situps import reach_up, roll, rolling_phase, situp, situp_phase
from upper_body import rise_and_fall

Action = Literal["classic", "reach", "janda", "punch", "press", "pullover", "curl", "frog"]
Footing = Literal["flat", "heels", "extended"]

# The hand path and load change the moment about the heels. Squared speeds
# constrain pressure to the contacts as the shoulders leave the mat.
RATES = {
    "classic": (
        0.65103, 0.74729, 0.86680, 1.04969, 1.34488, 1.79835, 2.43159, 3.21856,
        4.01641, 4.61427, 4.30199, 3.87405, 3.54765, 3.26630, 2.63881, 2.19291,
        1.92102, 1.77091, 1.74752, 1.85697, 2.10612, 2.55684, 3.24020, 3.85632,
        3.44232, 3.17054, 2.47380, 1.70552, 1.15383, 0.76180, 0.48697, 0.30092,
        0.18408, 0.12693, 0.12790, 0.19242, 0.33014, 0.52201, 0.69935, 0.83949,
        0.93602, 0.99423, 1.02343, 1.03335, 1.03216, 1.02581, 1.01810, 1.01112,
        1.00575, 1.00211, 0.99995, 0.99891, 0.99857, 0.99864, 0.99889, 0.99920,
    ),
    "janda": (
        1.01553, 0.99804, 0.97951, 0.95905, 0.93710, 0.91687, 0.90575, 0.91665,
        0.96878, 1.08695, 1.29788, 1.62306, 2.06205, 2.58061, 3.04479, 3.32320,
        2.74524, 2.24206, 1.95819, 1.79810, 1.77324, 1.83665, 2.02210, 2.32122,
        2.79841, 3.46025, 4.03108, 3.59576, 3.25890, 2.84847, 2.11898, 1.46308,
        0.99036, 0.65923, 0.42774, 0.26906, 0.16735, 0.11386, 0.10096, 0.13593,
        0.22493, 0.37597, 0.56850, 0.73716, 0.86649, 0.95289, 1.00319, 1.02694,
        1.03360, 1.03078, 1.02389, 1.01627, 1.00966, 1.00472, 1.00148, 0.99964,
        0.99881, 0.99861, 0.99875, 0.99905, 0.99937, 0.99968, 0.99996, 1.00022,
    ),
    "punch": (
        0.91992, 0.87723, 0.83986, 0.82137, 0.84594, 0.94974, 1.17905, 1.58403,
        2.20104, 3.03428, 3.98269, 4.90361, 5.10459, 4.94278, 4.40817, 4.22287,
        3.27313, 2.57903, 2.18214, 1.95335, 1.87978, 1.91020, 2.06752, 2.34222,
        2.79189, 3.42213, 3.96485, 3.54602, 3.22176, 2.82019, 2.10182, 1.45686,
        0.99476, 0.67312, 0.44825, 0.28934, 0.18624, 0.12336, 0.10001, 0.12082,
        0.18880, 0.31991, 0.50503, 0.68361, 0.82680, 0.92720, 0.98885, 1.02070,
        1.03240, 1.03225, 1.02639, 1.01881, 1.01176, 1.00622, 1.00242, 1.00013,
        0.99900, 0.99861, 0.99866, 0.99891, 0.99919, 0.99949, 0.99976, 1.00000,
    ),
    "press": (
        0.93977, 0.89460, 0.85319, 0.82590, 0.83226, 0.90267, 1.07801, 1.40531,
        1.92651, 2.65895, 3.55936, 4.49086, 5.11903, 5.03151, 4.80577, 4.58021,
        4.32287, 4.05792, 3.29055, 2.69077, 2.31303, 2.04642, 1.88935, 1.82761,
        1.83075, 1.93309, 2.11394, 2.41013, 2.81887, 3.35680, 3.70148, 3.12032,
        2.78215, 2.40284, 1.82090, 1.31500, 0.93523, 0.65825, 0.45737, 0.31008,
        0.20821, 0.14226, 0.10605, 0.10304, 0.13706, 0.21285, 0.33688, 0.50604,
        0.67732, 0.81720, 0.91806, 0.98216, 1.01731, 1.03230, 1.03489, 1.03081,
        1.02359, 1.01485, 1.00475, 0.99251, 0.97702, 0.95772, 0.93531, 0.91368,
        0.89877, 0.90933, 0.94155, 0.96470, 0.98391, 0.99807, 1.00932, 1.01931,
    ),
    "pullover": (
        0.63871, 0.91485, 1.22065, 1.59465, 2.05079, 2.57649, 2.98567, 3.28161,
        3.52383, 3.74302, 3.92919, 4.06756, 4.00757, 3.53898, 3.14903, 2.88628,
        2.69987, 2.55257, 2.16893, 1.86598, 1.66960, 1.53689, 1.48068, 1.48859,
        1.54718, 1.68645, 1.90529, 2.24349, 2.72097, 3.36291, 3.81522, 3.29921,
        3.01552, 2.65569, 2.04085, 1.49946, 1.07708, 0.76222, 0.53027, 0.36048,
        0.23988, 0.16024, 0.11549, 0.10010, 0.12193, 0.17771, 0.28662, 0.44758,
        0.63876, 0.79627, 0.90991, 0.98016, 1.01666, 1.03030, 1.03067, 1.02482,
        1.01722, 1.01032, 1.00509, 1.00166, 0.99975, 0.99891, 0.99873, 0.99890,
        0.99919, 0.99948, 0.99972, 0.99989, 0.99999, 1.00005, 1.00008, 1.00011,
    ),
}


def cross(pose: Points, phase: float) -> None:
    across = shoulder_line(pose, 0.523 * ease(phase, 0.311, 0.471))
    crown = unit(pose[CHEST] - pose[PELVIS]) + 0.097 * UP
    front = unit(np.cross(across, unit(crown)))
    axes = np.stack([across, np.cross(front, across), front])
    punch = ease(phase, 0.349, 0.491)
    aim = unit([0.496, 0.06, 1]) @ axes.T
    target = unit((1 - punch) * FORWARD + punch * aim)
    punch_from_guard(pose, axes, 0.19 + 0.81 * punch, target, guard=0.19)


def weighted_curl(phase: float) -> tuple[Points, float]:
    lift = rise_and_fall(phase, 0.5)
    pose, bend = from_rest(0.795 * lift, settle=0.00104)
    for sign, side in sides(pose):
        stance(side, [sign * 0.16, 0.08, 0.448], [sign * 0.055, 1, 0.4])
        side[SHOULDER, 1] += 0.011 * (1 - lift)
    hold_short_bar(pose, 0.229 + 0.192 * lift, 0.01 + 0.116 * lift)
    return pose, bend


def supported_roll(phase: float, feet: Footing) -> tuple[Points, float, float]:
    # Ease out the last part of the roll to let the arms finish above
    # the shoulders without pushing the trunk into the knees.
    end = max(0, 4 * phase - 1)
    t = phase - 0.25 * end**3 * (1 - 0.5 * end)
    shift = 0.0145 * ease(t, 0.065, 0.233) + 0.0152 * ease(t, 0.214, 0.393)
    rise = 0.0004 * ease(t, 0.138, 0.22) + 0.001 * ease(t, 0.27, 0.36)
    if feet != "flat":
        lift = 0.00108 + (0.0011 * ease(t, 0.20, 0.32) if feet == "extended" else 0)
        rise += lift * ease(t, 0.198, 0.291)
    pose, bend = roll(t, rise=rise, shift=shift)
    return pose, bend, t


def planted(phase: float, action: Action) -> tuple[Points, float]:
    feet: Footing = "heels"
    if action in ("classic", "reach"):
        feet = "flat"
    elif action in ("punch", "press"):
        feet = "extended"
    pose, bend, t = supported_roll(phase, feet)
    for sign, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
        if feet == "flat":
            stance(side, [sign * 0.131, 0.08, 0.655], [sign * 0.036, 1, 0.10])
        else:
            ankle = [sign * 0.124, rolling_heel(0.986, 0)[0], 0.826 if feet == "extended" else 0.79]
            stance(side, ankle, [sign * 0.053, 1, 0], forefoot(-0.986))

    swing = 1 - max(0, 1 - (t / 0.305)**2)**3
    rotate = ease(t, 0.13, 0.49)
    if feet == "flat":
        angle = -1.648 + 3.078 * swing + 0.71 * rotate
        if action == "reach":
            reach_up(pose, angle - 1.966 * ease(phase, 0.316, 0.492), 0.281 - 0.12 * ease(phase, 0.33, 0.45))
        else:
            reach_up(pose, angle, 0.286)
    elif action == "janda":
        reach_up(pose, pi / 2 + asin((pose[CHEST, 1] - 0.110) / 0.737), 0.246)
    elif action == "punch":
        cross(pose, phase)
    elif action == "press":
        for _, side in sides(pose):
            side[SHOULDER, 1] += 0.032 * (1 - ease(phase, 0.07, 0.187))
        upper = 0.021 + 1.302 * swing + 1.25 * rotate - 2.272 * ease(phase, 0.313, 0.489)
        lower = -0.105 + 0.511 * swing + 0.188 * rotate - 0.729 * ease(phase, 0.292, 0.482)
        hold_short_bar(pose, upper, lower)
    elif action == "pullover":
        hold_horns(pose, -1.253 + 2.83 * swing + 1.226 * rotate, -1.48 + 1.424 * swing + 0.294 * rotate, 0.056)
    else:
        raise ValueError(f"Unknown sit-up: {action}")
    return pose, bend


def add_situp(library: dict, demo: Demo, *, action: Action) -> None:
    times = np.linspace(0, 1, 2 * round(72 * demo.seconds) + 1)
    options: ClipOptions
    if action == "frog":
        frames = (situp(t, drop=0.7203, span=0.112) for t in situp_phase(times))
    elif action == "curl":
        frames = (weighted_curl(t) for t in np.minimum(times, 1 - times))
    else:
        rates = RATES["classic" if action == "reach" else action]
        frames = (planted(t, action) for t in rolling_phase(times, rates))
    if action == "punch":
        options = dict(fists=True, alternating=True)
    elif action in ("press", "curl"):
        options = dict(prop="shortBar")
    elif action == "pullover":
        options = dict(prop="horns")
    else:
        options = dict(relaxedHands=True)
    poses, bends = zip(*frames)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 22, 0.41, -0.17, 3.77), demo.cues,
             stops=demo.stops, spineBend=bends, matOffset=-0.142, **options)
