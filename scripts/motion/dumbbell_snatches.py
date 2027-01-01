"""One-arm dumbbell snatches from the floor or a hang, with an optional overhead extension."""

from math import cos, pi, sin
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from dumbbells import snatch_grip
from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HAND, HEAD, PELVIS, RIGHT, UP, WRIST,
    Demo, Points, add_clip, arm, body, ease, joint, reach, reflect, sagittal, sample_cycle, sides, stance, unit,
)
from momentum import balance_lift

Action = Literal["hang", "drive", "extension_left", "extension_right", "iso_extension", "floor", "alternate"]

# Pull, float, catch and lower. Seconds, pelvis height and depth (m), trunk
# pitch, upper arm elevation and plane, forearm swing and splay, grip turn
# (rad), shoulder rise (m), free arm spread (rad). The elbow leads the grip
# up to the catch. The dumbbell then returns in a longer, controlled arc.
POSES = np.array([
    [0, 0.6946266, -0.2865099, 0.9687394, 0.1509482, 2.0363432, 0.069276, -0.3583288, 0.2796162, -0.0005509, 1.3416616],
    [0.182, 0.7291833, -0.222712, 0.720854, 0.3324474, 2.1126946, 0.4167163, -0.1758956, 0.1624387, -0.0037845, 1.376201],
    [0.335, 0.8211177, -0.0872231, 0.31, 0.4777439, 1.5899861, 0.5661228, -0.1161774, -0.044335, -0.0039248, 1.4590958],
    [0.376, 0.8553174, -0.0468649, 0.2082731, 0.4982818, 1.2512734, 0.5586099, -0.2140063, -0.0894575, -0.0031833, 1.4836858],
    [0.443, 0.9028178, 0.0105482, 0.0684901, 0.6549419, 0.6817856, 0.6453729, -0.4512702, -0.1246285, -0.0039564, 1.5214377],
    [0.495, 0.9203339, 0.0371736, 0.0027372, 1.0007214, 0.4882752, 0.7375549, -0.6699922, -0.11294, -0.006498, 1.5480625],
    [0.544, 0.923222, 0.0530067, -0.0356514, 1.3564849, 0.3998747, 0.8871862, -0.7955494, -0.0623557, -0.0057958, 1.5703949],
    [0.592, 0.9208607, 0.071538, -0.0833974, 1.6429784, 0.3017114, 1.1368647, -0.808506, 0.0391231, 0.0056152, 1.5848886],
    [0.642, 0.9211836, 0.0906123, -0.1322619, 1.8310644, 0.2132696, 1.4677959, -0.7720041, 0.189896, 0.0291157, 1.5880661],
    [0.693, 0.9173418, 0.0925888, -0.1394304, 1.9758571, 0.2012341, 1.8220116, -0.7319446, 0.3503955, 0.0431671, 1.5831299],
    [0.749, 0.9018134, 0.0823695, -0.1296695, 2.1056118, 0.29847, 2.1584739, -0.6789407, 0.4775445, 0.0411341, 1.5740888],
    [0.793, 0.8834822, 0.0799832, -0.1380751, 2.2352469, 0.3941813, 2.3576189, -0.5975284, 0.5301904, 0.0341269, 1.5639067],
    [0.857, 0.8749137, 0.0807171, -0.1375976, 2.5030776, 0.4488871, 2.5928717, -0.4296557, 0.552721, 0.0237505, 1.5515484],
    [0.922, 0.8776642, 0.0813829, -0.1165052, 2.8105616, 0.4148747, 2.7935612, -0.2228145, 0.5365731, 0.0173983, 1.5418108],
    [0.988, 0.8800495, 0.0807796, -0.0911639, 3.0450169, 0.3991289, 2.9743755, -0.0567991, 0.4788001, 0.0165101, 1.5328457],
    [1.082, 0.9022468, 0.0750351, -0.0690411, 3.1179518, 0.4459706, 3.124425, -0.0239539, 0.3241497, 0.0205841, 1.5245135],
    [1.21, 0.9140925, 0.0679697, -0.0697999, 3.1529576, 0.5345572, 3.1596813, -0.0234598, 0.1164341, 0.025366, 1.5263441],
    [1.348, 0.9160276, 0.0610987, -0.0720182, 3.1274568, 0.5345599, 3.1513193, -0.0379457, 0.0664007, 0.0264863, 1.5280613],
    [1.46, 0.9147338, 0.0556528, -0.0666125, 3.0837088, 0.5244208, 3.1271883, -0.0384917, 0.1160553, 0.0243812, 1.5227027],
    [1.57, 0.9121258, 0.0482407, -0.0705726, 2.8275298, 0.5268396, 3.0893695, -0.1723433, 0.1966112, 0.0206757, 1.5104429],
    [1.68, 0.910418, 0.0332623, -0.0716548, 2.4295953, 0.5516584, 2.9775215, -0.3828364, 0.2999635, 0.0180148, 1.4935142],
    [1.88, 0.9070018, 0.0063454, -0.058192, 1.646706, 0.6550706, 2.518322, -0.7324717, 0.4578078, 0.0171715, 1.4621713],
    [1.98, 0.8994401, -0.0129172, -0.0196005, 1.2809404, 0.7269569, 2.0927786, -0.8569711, 0.4487215, 0.0158133, 1.4504821],
    [2.08, 0.8822404, -0.0442103, 0.0638971, 0.9423153, 0.8374866, 1.6018251, -0.8908149, 0.3828417, 0.0131326, 1.4410347],
    [2.28, 0.8171399, -0.146964, 0.3829038, 0.423058, 1.2475782, 0.7767754, -0.649616, 0.2558619, 0.0071366, 1.4167002],
    [2.388, 0.7746697, -0.2072167, 0.5977015, 0.2649107, 1.5579224, 0.4714688, -0.4968435, 0.2386704, 0.0047515, 1.3963262],
    [2.5, 0.7317194, -0.2515709, 0.7818149, 0.1760408, 1.822042, 0.2293209, -0.4019213, 0.2544863, 0.0028513, 1.3726174],
    [2.61, 0.7014121, -0.2771855, 0.9102165, 0.1370009, 1.9616774, 0.0719634, -0.3724493, 0.2772599, 0.0011919, 1.3521869],
])
PULL = CubicSpline(np.r_[POSES[:, 0], 2.72], np.vstack((POSES[:, 1:], POSES[0, 1:])), bc_type="periodic")

# Give the elbow time to fold while the shoulder stays over the hip.
EXTENSION_PHASE = np.array([0, .072, .137, .223, .295, .39, .48, .562, .635, .714, .838, .921, 1])
EXTENSION_TIME = np.array([0, .264, .43, .647, .833, 1.112, 1.22, 1.245, 1.298, 1.537, 1.992, 2.337, 2.72])
EXTENSION = CubicSpline(EXTENSION_PHASE, EXTENSION_TIME - 2.72 * EXTENSION_PHASE, bc_type="periodic")


def base(height: float, depth: float, pitch: float, width: float, knees: float, heel: float = 0) -> Points:
    pose = body([0, height, depth], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + .05 * sagittal(pitch) + .168 * sagittal(.72 * pitch)
    foot = forefoot(heel)
    for sign, side in sides(pose):
        facing = sign * sin(.285) * RIGHT + cos(.285) * FORWARD
        toe = sign * width * RIGHT + .036 * UP + .16 * facing
        sole = foot[1] * UP + foot[2] * facing
        stance(side, toe - sole, [sign * knees, 0, 1], sole)
    return pose


def counterbalance(spread: float) -> tuple[Points, Points]:
    direction = -sin(spread) * RIGHT - cos(spread) * UP
    return unit(direction + .112 * FORWARD), unit(direction + .27 * FORWARD)


def hang(phase: float, action: Action) -> Points:
    t = 2.72 * phase
    fold = 0.0
    if action == "drive":
        # Spread the initial load and brake the catch without slowing the heel drive.
        t = 2.80 * phase
        t -= .02 * ease(t, .19, .435) + .06 * ease(t, .66, 1.22)
    elif action in ("extension_left", "extension_right", "iso_extension"):
        t += EXTENSION(phase)
        fold = sin(pi * min(1, max(0, (phase - .382) / .345))) ** 2.5
    height, depth, pitch, elevation, plane, swing, splay, turn, rise, free = PULL(t)
    heel = 0.0
    if action == "drive":
        heel = .154 * (ease(t, .375, .546) - ease(t, .546, .736))
    else:
        height -= .028 * (ease(t, .362, .535) - ease(t, .583, .799))
    if action == "hang":
        low = 1 - ease(t, 0, .35) + ease(t, 2.28, 2.72)
        height += .061 * low
        pitch -= .126 * low
        free -= .54
    if action == "iso_extension":
        free -= .36
    pose = base(height, depth, pitch, .227, .468, heel)
    arm(pose[3:13], *counterbalance(free), FORWARD)
    pose[17, 1] += rise
    arm(pose[13:23], *snatch_grip(elevation, plane, swing + 2.06 * fold, splay - .168 * fold, turn - .089 * fold))
    return pose


# Hold the unloaded dumbbell on both flats throughout the change of hands.
# The clock eases out of the grip before the faster hip and elbow drive.
REST = np.array([0, .0575, .205])
HINGE = np.array([.539, -.298, 1.318])
RESET = np.array([.056, .079, -.279])
FLOOR_TIME = np.array([
    0, 0.11199, 0.18153, 0.21501, 0.25047, 0.29639, 0.33156, 0.35739,
    0.38359, 0.4258, 0.49979, 0.58728, 0.6629, 0.71449, 0.75385, 0.78796,
    0.81988, 0.8532, 0.8972, 0.97099, 1.0576, 1.13194, 1.20182, 1.27226,
    1.32907, 1.37388, 1.41679, 1.46734, 1.53195, 1.59965, 1.6691, 1.7483,
    1.83624, 1.93442, 2.03825, 2.14423, 2.24394, 2.33827, 2.43158, 2.52815,
    2.61509, 2.68297, 2.74573, 2.8183, 2.91574, 3.02572, 3.14436, 3.26746,
    3.34774, 3.3973, 3.44385, 3.49668, 3.56639, 3.65974, 3.75725, 3.83033,
    3.86983, 3.89532, 3.92177, 3.95803, 4.00192, 4.03485, 4.06825, 4.13793,
    4.25,
])
FLOOR_PHASE = np.linspace(0, 1, len(FLOOR_TIME))
FLOOR = CubicSpline(FLOOR_PHASE, FLOOR_TIME - 4.25 * FLOOR_PHASE, bc_type="periodic")


def blend(start: Points, end: Points, fraction: float) -> Points:
    return unit((1 - fraction) * start + fraction * end)


def pickup(side: Points, sign: int, lift: float, pull: float, upper: Points, lower: Points, thumb: Points) -> None:
    # Lift the open hand vertically between the plates before drawing it aside.
    clear = ease(lift, .143, .206)
    wrist = REST + (.07 + lift) * UP + clear * (.128 * sign * RIGHT + .085 * FORWARD)
    height, depth, pitch = HINGE + RESET * (lift / .206)
    shoulder = np.array([.185 * sign, height, depth]) + .52 * sagittal(pitch)
    elbow = joint(shoulder, wrist, [.56 * sign, 0, 1], .30, .28)
    forearm = unit(wrist - elbow)
    palm = blend(-UP, forearm, ease(lift, .119, .194))
    arm(side, blend(unit(elbow - shoulder), upper, pull), blend(forearm, lower, pull), thumb)
    direction = blend(palm, lower, pull)
    axis = blend(-sign * RIGHT, thumb, pull)
    side[HAND] = side[WRIST] + .07 * direction
    side[GRIP_AXIS] = unit(axis - np.dot(axis, direction) * direction)


def floor(phase: float, alternate: bool) -> Points:
    if not alternate:
        phase = .153 + .69 * phase
    t = 4.25 * phase + FLOOR(phase)
    change = min(t, 4.25 - t)
    release = 1 - ease(change, 0, .46)
    pull = ease(t, .5, .899) - ease(t, 3.285, 3.75)
    x = t - .765
    height, depth, pitch, elevation, plane, swing, splay, turn, rise, free = PULL(x)
    height -= .019 * (ease(x, .315, .528) - ease(x, .564, .745))
    start = HINGE + release * RESET
    pose = base(*((1 - pull) * start + pull * np.array([height, depth, pitch])), .252, .58)
    pose[17, 1] += pull * rise
    pickup(pose[13:23], 1, .206 * release, pull, *snatch_grip(elevation, plane, swing, splay, turn))
    if pull == 0 and release == 0:
        pose[20] = REST
    pose[23] = REST if release else pose[20]
    side = pose[3:13]
    if alternate:
        pickup(side, -1, .206, ease(change, .02, .435), *counterbalance(free), FORWARD)
    else:
        # The spare hand rests on the waist and follows the torso into the hinge.
        up = unit(pose[CHEST] - pose[PELVIS])
        front = np.cross(RIGHT, up)
        wrist = pose[PELVIS] - .1872 * RIGHT + .212 * up - .16 * front
        reach(side, wrist, -.17 * RIGHT - front, .077 * RIGHT - .64 * up + .89 * front)
        side[GRIP_AXIS] = unit(.89 * up + .64 * front)
    return pose


def add_snatch(library: dict, demo: Demo, *, action: Action) -> None:
    match action:
        case "alternate" | "floor":
            track = sample_cycle(lambda t: floor(t, action == "alternate"), demo.seconds)
        case "drive" | "hang" | "extension_left" | "extension_right" | "iso_extension":
            track = sample_cycle(lambda t: hang(t, action), demo.seconds)
            if action != "drive":
                track = balance_lift(track, demo.seconds, .468, grips=(20,), load=.089, support_z=.078)
            if action in ("extension_left", "extension_right"):
                track[:, 23] = track[:, 20]
                if action == "extension_right":
                    track = reflect(track)
        case _:
            raise ValueError(f"Unknown dumbbell snatch: {action}")
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 1.04, .05, 4.35), demo.cues,
             prop="freeDumbbell" if action in ("alternate", "floor", "extension_left", "extension_right") else "single",
             pairSize="compact", alternating=action == "alternate", stops=demo.stops,
             surface="mat" if action in ("alternate", "extension_left", "extension_right") else "floor")
