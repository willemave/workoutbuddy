"""Uneven push-ups, a supported row and a swing-switch burpee on one dumbbell."""

from math import acos, cos, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.interpolate import BSpline, CubicSpline

from dumbbell_snatches import HINGE, REST, base, counterbalance
from dynamics import forefoot
from kinematics import (
    CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, PALM, PELVIS, RIGHT, SHOE_AXIS,
    SHOULDER, UP, WRIST, Demo, Points, add_clip, arm, body, ease, glide, joint,
    sagittal, sample_cycle, sides, stance, unit,
)


def path(start: float, end: float, controls: list[float] | list[list[float]]) -> BSpline:
    # Repeat both endpoints so position, velocity and acceleration join at rest.
    knots = np.linspace(start, end, len(controls))
    return BSpline(np.pad(knots, 4, mode="edge"), [controls[0]] * 2 + controls + [controls[-1]] * 2, 4)


# The foot leaves at 54/144 s, lands at 122/144 s and takes the free palm's load
# by 152/144 s. Fit pressure to the two hands between takeoff and landing.
HOP = 1.75
SWING = 5 / 3
TAKEOFF, LAND, RELEASE = 54 / 144, 122 / 144, 152 / 144
# Pelvis XYZ, trunk inclination and shoulder roll.
TRUNK = path(0, HOP, [
    [-0.259, 0.452, -0.2462387, 1.174, 0.244],
    [-0.259262, 0.4817326, -0.2732269, 1.2435937, 0.2550631],
    [-0.267582, 0.4702398, -0.3130651, 1.2308, 0.1597467],
    [-0.2714662, 0.3790347, -0.3281579, 1.0361068, 0.1704208],
    [-0.2874718, 0.3919051, -0.374006, 1.1364337, 0.0585939],
    [-0.2935341, 0.4117484, -0.3563481, 1.1665605, -0.052306],
    [-0.2769683, 0.5602204, -0.318102, 1.4965177, -0.0005896],
    [-0.2803212, 0.6499226, -0.2808638, 1.6611428, -0.021813],
    [-0.2936909, 0.7134301, -0.2447381, 1.7389026, 0.0907679],
    [-0.3002942, 0.741558, -0.2141208, 1.7600874, 0.1615117],
    [-0.3086365, 0.7451195, -0.1967494, 1.7600879, 0.1929333],
    [-0.3236417, 0.7577658, -0.1950599, 1.7841752, 0.1637684],
    [-0.3313182, 0.7595183, -0.2035289, 1.7984184, 0.1530248],
    [-0.3260599, 0.7521679, -0.2154996, 1.8395878, 0.0674859],
    [-0.3200902, 0.6908939, -0.2256506, 1.7503065, 0.0023969],
    [-0.3077646, 0.6087945, -0.2399918, 1.5354518, 0.0285694],
    [-0.2856152, 0.5395934, -0.2440262, 1.3638994, 0.1647577],
    [-0.2667864, 0.5466451, -0.2633458, 1.3669619, 0.1826058],
    [-0.2496195, 0.5904402, -0.2899635, 1.4631844, 0.2403009],
    [-0.236267, 0.6134207, -0.3007547, 1.4617942, 0.1400005],
    [-0.221242, 0.6247323, -0.3089211, 1.4490054, 0.0860067],
    [-0.2033391, 0.6154247, -0.3136251, 1.4281086, 0.0844184],
    [-0.1838751, 0.5939844, -0.3132945, 1.3860423, 0.0884457],
    [-0.1622842, 0.5736566, -0.3112448, 1.3496834, 0.0925992],
    [-0.1374085, 0.5583461, -0.308374, 1.3254958, 0.0977047],
    [-0.1080028, 0.5488733, -0.3056093, 1.3145134, 0.1008195],
    [-0.0725486, 0.5434331, -0.3034031, 1.3141509, 0.1009042],
    [-0.037231, 0.5410964, -0.301764, 1.3209213, 0.0896218],
    [-0.0106412, 0.5403825, -0.3001009, 1.325206, 0.0564942],
    [-0.0018412, 0.5394161, -0.2985176, 1.3205813, 0.0159677],
    [0, 0.539, -0.298, 1.318, 0],
])
# Midpoint X, half stance width, toe height and forward position.
FEET = path(TAKEOFF, LAND, [
    [-0.253, 0.117, 0.036, -1.051],
    [-0.1929562, 0.1323425, 0.0890584, -0.9451665],
    [-0.0457093, 0.2130525, 0.0934813, -0.8046876],
    [0.0038992, 0.1952162, 0.0904521, -0.6749929],
    [0.0743325, 0.2374922, 0.0912445, -0.5328913],
    [0.110776, 0.2419324, 0.09194, -0.3982013],
    [0.1249543, 0.2345373, 0.0906433, -0.2593784],
    [0.1168796, 0.2516843, 0.0912322, -0.0977235],
    [0.0614422, 0.2525797, 0.0931523, 0.0081855],
    [0.0087762, 0.2799415, 0.0517463, 0.0967605],
    [0, 0.2969852, 0.036, 0.1535459],
])
HEEL = path(0, 138 / 144, [
    1.217, 1.2264519, 1.3640421, 1.1239932, 1.1722522, 1.2001626, 0.7270509,
    1.5286683, 0.8741136, 0.8646113, 0.7110065, 0.6444946, 0.4903406, 0.2645852,
    -0.0002486, 0.0001411, 0.0000383, 0.000042, 0,
])
KNEES = path(0, 1.25, [
    0, 0.2558461, 0.2431625, 0.7152464, 1.1629586, 0.7943986, 0.8397561,
    0.9532006, 1.013466, 0.9943975, 0.922115, 0.7590687, 0.8370603, 0.8440109,
    0.763682, 0.6034911, 0.58,
])
ELBOW_PATH = path(0, 1.30, [
    0.804, 1.2740145, 2.1633969, 2.3520486, 2.8220716, 2.8724684, 2.8159894,
    2.6726409, 2.4635146, 2.0223229, 1.687584, 1.4265157, 1.4547009, 1.7378298,
    1.9935581, 2.264863, 2.4945397, 2.6119942, 2.6311043,
])
PALM_PATH = path(RELEASE, HOP, [
    [-0.535, 0.047, 0.205],
    [-0.5381388, 0.0818458, 0.2033844],
    [-0.5491826, 0.1111936, 0.2287918],
    [-0.5996455, 0.1358184, 0.2566093],
    [-0.6371664, 0.1669599, 0.2781076],
    [-0.6681849, 0.1997328, 0.2947112],
    [-0.6978658, 0.2411639, 0.3064998],
    [-0.7209034, 0.2911736, 0.3136057],
    [-0.7366743, 0.3544561, 0.3167229],
    [-0.7448932, 0.4318741, 0.3167034],
    [-0.7455125, 0.5126609, 0.3145549],
    [-0.744206, 0.554989, 0.3126237],
    [-0.7437649, 0.5645401, 0.3118504],
])
# Hip height and depth, torso pitch, upper and lower arm pitch and splay, shoulder rise and free arm spread.
RAISE = path(0, SWING, [
    [0.539, -0.298, 1.318, 0.14294, -0.252367, -0.163301, -0.40409, 0, 1.385881],
    [0.5458392, -0.294981, 1.2891154, 0.0902417, -0.2660598, -0.1675431, -0.3838192, 0.0007748, 1.3772519],
    [0.5635713, -0.2895391, 1.2383789, -0.121806, -0.2725181, -0.3282913, -0.3566524, -0.0021128, 1.3606079],
    [0.5884687, -0.2923614, 1.2384408, -0.3141501, -0.288128, -0.4954561, -0.3336618, 0.0015715, 1.3409533],
    [0.6208573, -0.3007777, 1.2852763, -0.524383, -0.2546468, -0.696318, -0.3322025, -0.0028057, 1.3137188],
    [0.6613129, -0.3147447, 1.3342287, -0.663042, -0.2503697, -0.4088451, -0.2895785, -0.0003437, 1.2874588],
    [0.6839044, -0.3190529, 1.2681152, -0.4722676, -0.2394348, -0.1058233, -0.3066397, -0.0057342, 1.2907886],
    [0.6968775, -0.3088635, 1.1314541, -0.2873842, -0.2531649, 0.1980626, -0.2905979, 0.0020243, 1.284119],
    [0.7177164, -0.2884647, 0.9585438, -0.0385417, -0.2551135, 0.4923775, -0.3011018, -0.0026847, 1.2594333],
    [0.7455905, -0.250898, 0.7586222, 0.2835281, -0.2252176, 0.8051287, -0.2686242, 0.0067486, 1.2356203],
    [0.7762826, -0.1976055, 0.5408545, 0.60756, -0.1815815, 1.1201028, -0.2005166, -0.0033727, 1.2236386],
    [0.8017848, -0.1347772, 0.3151474, 0.8809928, -0.1345823, 1.3970957, -0.1806681, 0.0128662, 1.1993637],
    [0.833672, -0.0614253, 0.0835434, 1.1891582, -0.1057069, 1.6722238, -0.0764602, 0.0117165, 1.2294261],
    [0.8596075, -0.0195505, -0.0442073, 1.441504, 0.0388963, 1.9451299, -0.1019845, 0.0160968, 1.2717422],
    [0.8693911, 0.0116382, -0.136472, 1.7127825, -0.0387966, 2.183191, -0.0457542, 0.0229882, 1.2540768],
    [0.8660802, 0.0121772, -0.1346842, 1.9463406, -0.0792629, 2.4845659, -0.1075877, -0.0056956, 1.2964168],
    [0.8551954, 0.0152428, -0.1351435, 2.1716038, -0.0671162, 2.6847515, -0.1331946, -0.0033883, 1.3012549],
    [0.8455279, 0.0200251, -0.1348355, 2.3212214, 0.0577344, 2.8612546, -0.1069727, 0.0234901, 1.3459216],
    [0.8546907, 0.0295545, -0.1352509, 2.5226949, 0.0560434, 2.9751898, -0.0550422, 0.0256728, 1.4156286],
    [0.8831277, 0.043595, -0.1338888, 2.7375033, 0.0508277, 3.0514676, -0.0503712, 0.0232814, 1.4231645],
    [0.9074538, 0.0631759, -0.1388932, 2.906237, -0.0278854, 3.1488363, -0.0048884, 0.0341553, 1.5037857],
    [0.9175323, 0.0538613, -0.0891975, 3.0119174, 0.0323971, 3.1699184, -0.0248696, 0.0362672, 1.4491631],
    [0.921, 0.039, -0.04, 3.038, 0.026, 3.191, -0.017, 0.038, 1.413],
])

# The closing fingers rotate fastest near the handle. Slow the last few
# millimetres so the thumb clears both plates before the hand moves sideways.
REACH = CubicSpline(np.arange(13) / 12, [.196, .178, .144, .1264, .113, .076, .0383,
                                         .0273, .0197, .0136, .0085, .004, 0], bc_type="clamped")


def wide_base(hinge: Points, knees: float) -> Points:
    pose = base(*hinge, .252, knees)
    for sign, side in sides(pose):
        side[SHOE_AXIS] = cos(.285) * RIGHT - sign * sin(.285) * FORWARD
    return pose


def drive(t: float) -> Points:
    height, depth, tilt, a, b, h, k, rise, spread = RAISE(t)
    knees = .58 + .205 * ease(t, .02, .261) * (1 - ease(t, .49, .793))
    pose = wide_base(np.array([height, depth, tilt]), knees)
    # Lead with the shoulder to make room for the inside plate on the backswing.
    draw = ease(t, .071, .285) * (1 - ease(t, .595, .842))
    pose[17] += rise * UP + draw * (.063 * FORWARD + .009 * RIGHT)
    upper = sin(b) * RIGHT + cos(b) * (-cos(a) * UP + sin(a) * FORWARD)
    lower = sin(k) * RIGHT + cos(k) * (-cos(h) * UP + sin(h) * FORWARD)
    axis = -cos(k) * RIGHT + sin(k) * (-cos(h) * UP + sin(h) * FORWARD)
    arm(pose[13:23], upper, lower, axis)
    blend = ease(t, 0, .30)
    palm = unit((1 - blend) * -UP + blend * lower)
    thumb = blend * axis - (1 - blend) * RIGHT
    pose[20] = REST if t == 0 else pose[19] + .07 * palm
    pose[22] = unit(thumb - np.dot(thumb, palm) * palm)
    pose[23] = pose[20]
    arm(pose[3:13], *counterbalance(spread), FORWARD)
    return pose


READY = drive(0)


def exchange(t: float) -> Points:
    # The boundary between reps is symmetric. Both hands clear the resting
    # weight before the next one reaches down between the plates.
    reach = float(REACH(t))
    clear = 1 - ease(t, 0, .1725)
    pose = wide_base(HINGE + np.array([.056, .079, -.278]) * (reach / .196), .58)
    pose[23] = REST
    pose[20] = REST + reach * UP + clear * np.array([.093, 0, .05])
    pose[19] = pose[20] + .07 * UP
    pose[22] = -RIGHT
    pose[18] = joint(pose[17], pose[19], [.56, 0, 1], .30, .28)
    fraction = glide(t, ramp=.17)

    def arc(start: Points, end: Points) -> Points:
        a, b = unit(start), unit(end)
        angle = acos(np.dot(a, b))
        return unit(sin((1 - fraction) * angle) * a + sin(fraction * angle) * b)

    shoulder = np.array([-.185, .595, -.219]) + .52 * sagittal(1.04)
    wrist = REST + np.array([-.093, .266, .05])
    elbow = joint(shoulder, wrist, [-.56, 0, 1], .30, .28)
    pose[8] = pose[7] + .30 * arc(elbow - shoulder, READY[8] - READY[7])
    pose[9] = pose[8] + .28 * arc(wrist - elbow, READY[9] - READY[8])
    palm = arc(-UP, READY[10] - READY[9])
    pose[10] = pose[9] + .07 * palm
    axis = arc(RIGHT, READY[12])
    pose[12] = unit(axis - np.dot(axis, palm) * palm)
    return pose


def torso(root: Points, tilt: float, roll: float) -> Points:
    up = sagittal(tilt)
    right = cos(roll) * RIGHT - sin(roll) * np.cross(RIGHT, up)
    pose = body(root, up)
    pose[HEAD] = pose[CHEST] + .05 * up + .168 * sagittal(.72 * tilt)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * .185 * right
    return pose


def transfer(t: float, depth: float = 0) -> Points:
    # At t=0 the toes and both hands are planted. Move the trunk in an arc
    # about the ankles through the press without sliding either foot.
    root_x, height, root_z, tilt, bank = TRUNK(t)
    pitch = HEEL(min(t, 138 / 144)) + .11 * depth
    sole = forefoot(pitch)
    x, width, y, z = FEET(min(LAND, max(TAKEOFF, t)))
    if depth:
        root_x -= .012 * depth
        height -= .210 * depth
        root_z = z - sole[2] + sqrt(.85657434**2 - (height - y + sole[1])**2 - .016**2)
        tilt += .362 * depth
        bank -= .057 * depth
    pose = torso(np.array([root_x, height, root_z]), tilt, bank)
    yaw = .285 * ease(t, TAKEOFF, LAND)
    knees = KNEES(min(t, 1.25))
    for sign, side in sides(pose):
        step = sole[1] * UP + sole[2] * (sign * sin(yaw) * RIGHT + cos(yaw) * FORWARD)
        ankle = np.array([x + sign * width, y, z]) - step
        stance(side, ankle, [sign * knees, -.55 * (1 - ease(t, .78, 1.25)), 1], step)
        side[SHOE_AXIS] = cos(yaw) * RIGHT - sign * sin(yaw) * FORWARD
    angle = ELBOW_PATH(min(t, 1.30))
    pose[23] = pose[20] = REST
    pose[19] = REST + .07 * UP
    pose[22] = -RIGHT
    pose[18] = joint(pose[17], pose[19], [sin(angle), 0, -cos(angle)], .30, .28)

    # Raise the bare palm before turning the wrist. Keep the grip axis
    # horizontal while the rig settles the fingertips against the floor.
    pose[9] = PALM_PATH(max(RELEASE, t))
    start = RELEASE + .175
    turn = glide(max(0, (t - start) / (HOP - start)), ramp=.165)
    palm = unit((1 - turn) * PALM / .07 + turn * unit(READY[10] - READY[9]))
    pose[10] = pose[9] + .07 * palm
    axis = unit(np.cross(UP, palm))
    axis += ease(pose[9, 1], .151, .42) * (READY[12] - axis)
    pose[12] = unit(axis - np.dot(axis, palm) * palm)
    bend = ease(t, RELEASE, HOP)
    aim = READY[8] - READY[7] - .30 * unit(READY[9] - READY[7])
    pole = (1 - bend) * np.array([-.75, 0, -1]) + bend * aim / .022
    pose[8] = joint(pose[7], pose[9], pole, .30, .28)
    return pose


def burpee() -> Points:
    change = sample_cycle(exchange, 1)
    hop = sample_cycle(lambda t: transfer(t * HOP), HOP)
    press = sample_cycle(lambda t: transfer(0, sin(pi * t)**2), 7 / 6)
    swing = sample_cycle(lambda t: drive(t * SWING), SWING)
    return np.concatenate([change[:-1], hop[:0:-1], press[:-1], hop[:-1],
                           swing[:-1], swing[:0:-1], change[::-1]])


def uneven(t: float, row: bool) -> Points:
    # Shift over the open palm before unloading the dumbbell. A wide
    # stance and a small pelvic turn keep both toes planted through the row.
    lower = sin(pi * min(t / .392, 1) if row else pi * t)**2
    shift = ease(t, .385, .538) - ease(t, .863, 1) if row else 0
    pull = ease(t, .532, .683) - ease(t, .71, .865) if row else 0
    sole = forefoot(1.217 + .11 * lower)
    height = .458 - .196 * lower - .016 * shift
    tilt = 1.176 + .354 * lower + .003 * shift
    bank = .237 + .052 * pull
    width = .324
    x = -.205
    hip_x = -.111 * shift
    hip_y = height - .036 + sole[1]
    turn = -.345 * shift
    hips = .105 * np.array([cos(turn), 0, sin(turn)])
    length = sqrt(.856**2 - hip_x**2 - hip_y**2 - np.linalg.norm(hips - width * RIGHT)**2)
    pose = torso(np.array([x + hip_x, height, -1.013 - sole[2] + length]), tilt, bank)
    for sign, side in sides(pose):
        side[HIP] = pose[PELVIS] + sign * hips
        toe = np.array([x + sign * width, .036, -1.013])
        stance(side, toe - sole, [0, -.55, 1], sole)
        side[SHOE_AXIS] = RIGHT
    pose[9] = [-.410, .047, .205]
    pose[10] = pose[9] + PALM
    pose[12] = RIGHT
    pose[8] = joint(pose[7], pose[9], [-.476, 0, -1], .30, .28)
    pose[20] = REST + pull * np.array([.005, .332, -.265]) - .055 * sin(pi * pull) * FORWARD
    pose[19] = pose[20] + .07 * UP
    pose[22] = FORWARD
    pose[18] = joint(pose[17], pose[19], [.504, 0, -1], .30, .28)
    return pose


def add_dumbbell_support(library: dict, demo: Demo, *, action: Literal["swing", "press", "row"]) -> None:
    match action:
        case "swing":
            if demo.seconds != 10:
                raise ValueError("The swing-switch burpee needs 10 seconds to time both landings")
            add_clip(library, demo.key, demo.seconds, burpee(), (demo.yaw, 9, 1.023, -.26, 4.5), demo.cues,
                     stops=demo.stops, prop="freeDumbbell", pairSize="compact", surface="floor",
                     relaxedHands=False, alternating=True)
        case "press" | "row":
            poses = sample_cycle(lambda t: uneven(t, action == "row"), demo.seconds)
            add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 13, .40, -.20, 3.0), demo.cues,
                     stops=demo.stops, prop="single", pairSize="compact", surface="floor", relaxedHands=False)
        case _:
            raise ValueError(f"Unknown supported dumbbell exercise: {action}")
