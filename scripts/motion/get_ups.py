"""Weighted rolls to the supporting elbow, palm, knee and feet."""

from math import atan2, cos, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from get_up_keys import HIGH_BRIDGE, LOW_SWEEP, LUNGE, PIVOT, ROLL_TIME
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HIP, KNEE, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP,
    Demo, Directions, Points, add_clip, arm, body, ease, joint, reach, sagittal, sides, unit,
)
from kneel_rises import KNEE_HEIGHT, REAR, TUCK
from squats import rack_to_overhead

POST = np.array([-0.590923, 0.047, -0.121632])
PLANT = np.array([0.324, 0.08, 0.374])
# Bring the planted foot closer for the transition to single-hand support.
LEAD = np.array([0.324, 0.08, 0.299])
REAR_KNEE = np.array([-0.107, KNEE_HEIGHT, 0.034])
Frame = tuple[Points, float, float]

# Equal-time knots from the shoulder, elbow and palm contact fit for this rig.
# Pelvis XYZ, elevation, lean, hip roll, shoulder roll, trunk bend, elbow XYZ,
# palm heading and heel pitch (metres and radians). Ayash & Jones, figs 3–4.
ROLL = np.array([
    [-0.000000, 0.102300, -0.000000, 0.044000, 0.000000, 0.000000, -0.000000, 0.090000, -0.380570, 0.043360, -0.306423, -1.190000, 1.478000],
    [-0.000974, 0.101950, 0.000708, 0.041580, -0.004077, 0.005153, 0.024253, 0.076480, -0.380766, 0.043005, -0.306613, -1.190117, 1.478142],
    [-0.002104, 0.101803, 0.002125, 0.042453, -0.008393, 0.001584, 0.032866, 0.070599, -0.381060, 0.042657, -0.306938, -1.190466, 1.477639],
    [-0.003674, 0.101991, 0.003876, 0.042600, -0.013591, 0.004437, 0.039114, 0.067965, -0.381461, 0.042585, -0.307389, -1.191046, 1.473652],
    [-0.006626, 0.103159, 0.005868, 0.040306, -0.021563, 0.024753, 0.049947, 0.062110, -0.382048, 0.042544, -0.308048, -1.191836, 1.463577],
    [-0.012022, 0.105593, 0.007939, 0.036512, -0.033618, 0.070093, 0.073154, 0.052660, -0.382835, 0.042490, -0.308925, -1.192799, 1.444819],
    [-0.020733, 0.109073, 0.009443, 0.032144, -0.050112, 0.143345, 0.115481, 0.047666, -0.383710, 0.042334, -0.309889, -1.193894, 1.415907],
    [-0.032270, 0.113780, 0.010270, 0.029418, -0.068918, 0.239782, 0.179379, 0.060829, -0.384515, 0.042237, -0.310769, -1.195080, 1.378360],
    [-0.045565, 0.119086, 0.010633, 0.032286, -0.086953, 0.352632, 0.264442, 0.102405, -0.385073, 0.042139, -0.311375, -1.196322, 1.334988],
    [-0.059573, 0.124618, 0.010936, 0.042842, -0.101678, 0.472802, 0.369353, 0.178308, -0.385280, 0.042229, -0.311600, -1.197590, 1.288544],
    [-0.073601, 0.130632, 0.011975, 0.064987, -0.111779, 0.590626, 0.483643, 0.266310, -0.385382, 0.042894, -0.311726, -1.198867, 1.241159],
    [-0.086486, 0.137909, 0.013527, 0.085553, -0.117357, 0.697082, 0.589294, 0.300045, -0.385973, 0.042541, -0.312357, -1.200151, 1.196530],
    [-0.098993, 0.144973, 0.015784, 0.104240, -0.118996, 0.788610, 0.701853, 0.280717, -0.387307, 0.042140, -0.313771, -1.201429, 1.150154],
    [-0.110651, 0.151137, 0.018236, 0.123115, -0.114281, 0.860568, 0.820870, 0.226680, -0.389179, 0.042134, -0.315735, -1.202696, 1.098580],
    [-0.120728, 0.156043, 0.020732, 0.141763, -0.100904, 0.909959, 0.951794, 0.158994, -0.391280, 0.042792, -0.317910, -1.203971, 1.040424],
    [-0.128657, 0.159106, 0.024978, 0.160061, -0.078109, 0.940049, 1.100197, 0.095264, -0.393309, 0.043143, -0.319958, -1.205309, 0.978102],
    [-0.133934, 0.161078, 0.032345, 0.186595, -0.050012, 0.953262, 1.240514, 0.049871, -0.394859, 0.041587, -0.321453, -1.206806, 0.919729],
    [-0.136251, 0.163170, 0.037877, 0.226054, -0.028233, 0.954992, 1.307168, 0.030023, -0.395502, 0.042431, -0.322103, -1.208607, 0.878768],
    [-0.136636, 0.165131, 0.042656, 0.275866, -0.014230, 0.955299, 1.308060, 0.032298, -0.395404, 0.042979, -0.322018, -1.210836, 0.856095],
    [-0.136179, 0.166681, 0.047412, 0.330529, -0.002392, 0.955696, 1.269561, 0.048190, -0.394821, 0.043419, -0.321458, -1.213624, 0.846885],
    [-0.135689, 0.167748, 0.051889, 0.385577, 0.012426, 0.955770, 1.206857, 0.070017, -0.394079, 0.043727, -0.320732, -1.217139, 0.844438],
    [-0.135406, 0.168531, 0.055579, 0.436719, 0.034099, 0.954994, 1.130154, 0.092226, -0.393386, 0.043879, -0.320046, -1.221608, 0.843553],
    [-0.135470, 0.169139, 0.058285, 0.481298, 0.065234, 0.953012, 1.049064, 0.111546, -0.392853, 0.043896, -0.319514, -1.227328, 0.840880],
    [-0.135848, 0.169634, 0.059957, 0.517855, 0.106429, 0.948934, 0.972543, 0.126500, -0.392527, 0.043814, -0.319186, -1.234669, 0.835114],
    [-0.136503, 0.170078, 0.060676, 0.546216, 0.155967, 0.942892, 0.908324, 0.137080, -0.392412, 0.043681, -0.319068, -1.244073, 0.826572],
    [-0.137454, 0.170546, 0.060686, 0.567490, 0.210464, 0.936170, 0.862388, 0.144113, -0.392494, 0.043602, -0.319148, -1.256021, 0.816575],
    [-0.138724, 0.171073, 0.060414, 0.583680, 0.266329, 0.930408, 0.838813, 0.148428, -0.392765, 0.043698, -0.319422, -1.271009, 0.806792],
    [-0.140166, 0.171555, 0.060383, 0.596553, 0.320717, 0.926664, 0.840553, 0.150218, -0.393210, 0.043847, -0.319869, -1.289500, 0.798699],
    [-0.141552, 0.171850, 0.060779, 0.609121, 0.373037, 0.922913, 0.867193, 0.148954, -0.393748, 0.043920, -0.320407, -1.311866, 0.793026],
    [-0.142436, 0.171720, 0.061966, 0.622783, 0.424185, 0.918574, 0.918569, 0.145646, -0.394414, 0.044064, -0.321068, -1.338341, 0.789502],
    [-0.142728, 0.171411, 0.063615, 0.637254, 0.475230, 0.911055, 0.985366, 0.143196, -0.395110, 0.045160, -0.321764, -1.368967, 0.787296],
    [-0.142337, 0.171174, 0.064533, 0.652233, 0.517714, 0.897963, 1.046808, 0.144210, -0.395369, 0.048703, -0.322019, -1.403569, 0.786227],
    [-0.140810, 0.170930, 0.065003, 0.670095, 0.551169, 0.879594, 1.096182, 0.149131, -0.395147, 0.055320, -0.321637, -1.441734, 0.785694],
    [-0.138118, 0.170555, 0.065601, 0.692427, 0.575568, 0.856946, 1.131236, 0.155968, -0.394631, 0.064922, -0.320498, -1.482833, 0.785485],
    [-0.134435, 0.169936, 0.066626, 0.719808, 0.590952, 0.831891, 1.152190, 0.162362, -0.394119, 0.077138, -0.318506, -1.526050, 0.785458],
    [-0.130087, 0.168984, 0.068283, 0.751959, 0.597503, 0.806961, 1.160669, 0.166818, -0.393909, 0.091451, -0.315563, -1.570436, 0.785485],
    [-0.125424, 0.167643, 0.070595, 0.787886, 0.595377, 0.784901, 1.158902, 0.168977, -0.394230, 0.107312, -0.311564, -1.614957, 0.785503],
    [-0.120807, 0.165921, 0.073516, 0.826222, 0.584810, 0.768130, 1.149202, 0.169288, -0.395232, 0.124242, -0.306398, -1.658562, 0.785490],
    [-0.116559, 0.163933, 0.076940, 0.865450, 0.566279, 0.758186, 1.133583, 0.168491, -0.397010, 0.141890, -0.299939, -1.700236, 0.785459],
    [-0.112894, 0.161851, 0.080683, 0.904075, 0.540745, 0.755360, 1.113571, 0.167277, -0.399631, 0.159984, -0.292048, -1.739066, 0.785470],
    [-0.109903, 0.159705, 0.084494, 0.940755, 0.509926, 0.758586, 1.090269, 0.166337, -0.403077, 0.178090, -0.282658, -1.774282, 0.785510],
    [-0.107515, 0.157480, 0.088219, 0.974706, 0.475712, 0.765823, 1.064069, 0.166090, -0.407340, 0.195891, -0.271727, -1.805300, 0.785532],
    [-0.105629, 0.155250, 0.091699, 1.005254, 0.440314, 0.774978, 1.035108, 0.166395, -0.412438, 0.213105, -0.259298, -1.831745, 0.785532],
    [-0.104153, 0.153131, 0.094795, 1.031742, 0.406212, 0.784272, 1.003641, 0.166714, -0.418373, 0.229373, -0.245593, -1.853456, 0.785522],
    [-0.103040, 0.151241, 0.097390, 1.053488, 0.376278, 0.792424, 0.970690, 0.166393, -0.424980, 0.244122, -0.231203, -1.870469, 0.785506],
    [-0.102253, 0.149670, 0.099427, 1.070031, 0.353022, 0.798690, 0.938336, 0.165023, -0.431778, 0.256597, -0.217245, -1.882994, 0.785497],
    [-0.101748, 0.148476, 0.100890, 1.081317, 0.337659, 0.802836, 0.909994, 0.162840, -0.437851, 0.265979, -0.205400, -1.891374, 0.785507],
    [-0.101474, 0.147726, 0.101768, 1.087726, 0.329611, 0.805057, 0.890184, 0.160789, -0.442032, 0.271648, -0.197555, -1.896056, 0.785534],
    [-0.101389, 0.147460, 0.102064, 1.089771, 0.327186, 0.805782, 0.883196, 0.160006, -0.443503, 0.273509, -0.194851, -1.897587, 0.785545],
])


def heading(angle: float) -> Points:
    return sin(angle) * RIGHT + cos(angle) * FORWARD


def torso(pelvis: Points, up: Points, hip: Points, across: Points, bend: float,
          *, lift: float = 1, follow: float = 1) -> Frame:
    pose = body(pelvis, up, hip)
    pose[CHEST] = pose[0] + 0.52 * np.sinc(bend / (2 * pi)) * up
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across

    # Leave the head supported at rest. Follow the bell until upright, then face ahead.
    front = np.cross(hip, up)
    neck = pose[CHEST] + 0.05 * (cos(bend / 2) * up + sin(bend / 2) * front)
    look = unit(pose[17] + 0.62 * UP - neck)
    crown = unit(up - 0.66 * follow * np.dot(up, look) * look + 0.025 * (1 - follow) * np.cross(across, up))
    crown = unit((1 - lift) * sagittal(-1.6668) + lift * crown)
    pose[2] = neck + 0.168 * crown
    turn = 0.69 * follow * atan2(look @ across, look @ np.cross(across, crown))
    return pose, bend, turn


def shoe(side: Points, ankle: Points, knee: Points, yaw: float, pitch: float) -> None:
    side[ANKLE] = ankle
    side[KNEE] = knee
    step = forefoot(-pitch)
    side[TOE] = ankle + step[1] * UP + step[2] * heading(yaw)
    side[SHOE_AXIS] = heading(yaw + pi / 2)


def heel(pitch: float) -> Points:
    # Roll around the curved heel of the trainer without dragging the foot.
    def arc(angle: float) -> float:
        return 0.08567 * angle + 0.0183585 * angle**2 - 0.0109093 * angle**3

    height = 0.08617 + 0.036717 * pitch - 0.032728 * pitch**2
    distance = 0.855 + arc(1.478) - arc(pitch)
    return -0.105 * RIGHT + distance * heading(-0.475) + height * UP


def carry(right: Points, pole_x: float, pole_z: float) -> None:
    rack_to_overhead(right, 1)
    shoe(right, LEAD, joint(right[HIP], LEAD, [pole_x, 1, pole_z], 0.43, 0.43), 0.39, 0)


def roll_to_hand(q: Points, *, bell: bool = False) -> Frame:
    elevation, lean, hips, ribs, bend = q[3:8]
    up = sin(elevation) * UP - cos(elevation) * heading(lean)
    right = unit(RIGHT - up[0] * up)
    ahead = np.cross(right, up)
    hip = cos(hips) * right + sin(hips) * ahead
    across = cos(ribs) * right + sin(ribs) * ahead
    pose, bend, turn = torso(q[:3], up, hip, across, bend, lift=ease(elevation, 0.044, 0.37))
    left, right = pose[3:13], pose[13:23]
    if bell:
        carry(right, 0.305, 0.71)
    else:
        arm(right, UP, UP, unit([-0.65, 0, -0.76]))
        shoe(right, PLANT, joint(right[HIP], PLANT, [0.305, 1, 0.71], 0.43, 0.43), 0.39, 0)
    reach(left, POST, q[8:11] - left[SHOULDER], heading(q[11]))
    left[GRIP_AXIS] = heading(q[11] + pi / 2)
    ankle = heel(q[12])
    shoe(left, ankle, joint(left[HIP], ankle, [-0.3, 1, -0.11], 0.43, 0.43), -0.475, q[12])
    return pose, bend, turn


def add_get_up(library: dict, demo: Demo) -> None:
    curve = CubicSpline(np.linspace(0, 1, len(ROLL)), ROLL, bc_type="clamped")
    t = np.linspace(0, 1, round(demo.seconds * 144) + 1)
    poses, bends, turns = zip(*(roll_to_hand(q) for q in curve(2 * np.minimum(t, 1 - t))))
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 18, 0.72, 0, 4), demo.cues, stops=demo.stops,
             spineBend=bends, headTurn=turns, surface="floor", relaxedHands=False, prop="single", pairSize="compact")


# Keep the supporting arm the same length and in the same elbow plane as the
# end of the roll. The palm is fixed until the rear knee can carry the load.
SEATED = roll_to_hand(ROLL[-1])[0][3:13]
POST_LENGTH = np.linalg.norm(SEATED[SHOULDER] - POST)
POST_DIRECTION = unit(SEATED[SHOULDER] - POST)
ELBOW_OFFSET = SEATED[ELBOW] - POST
ELBOW_POLE = unit(ELBOW_OFFSET - np.dot(ELBOW_OFFSET, POST_DIRECTION) * POST_DIRECTION)
PALM_YAW = ROLL[-1, 11]


def axes(yaw: float, tilt: float, pitch: float, rotation: float) -> Directions:
    across = cos(tilt) * heading(pi / 2 - yaw) + sin(tilt) * UP
    forward = heading(-yaw)
    up = cos(pitch) * np.cross(forward, across) - sin(pitch) * forward
    hip = cos(rotation) * across + sin(rotation) * np.cross(across, up)
    return up, hip, across


def free_arm(side: Points, wrist: Points, pitch: float) -> None:
    reach(side, wrist, ELBOW_POLE, cos(pitch) * heading(PALM_YAW) - sin(pitch) * UP)
    side[GRIP_AXIS] = heading(PALM_YAW + pi / 2)


def sweep(q: Points) -> Frame:
    up, hip, across = axes(*q[2:6])
    bend = q[6]
    # The planted wrist fixes the shoulder height for each arm angle.
    shoulder = POST + POST_LENGTH * unit([q[0], 1, q[1]])
    pelvis = shoulder + 0.185 * across - 0.52 * np.sinc(bend / (2 * pi)) * up
    pose, bend, turn = torso(pelvis, up, hip, across, bend)
    left = pose[3:13]
    free_arm(left, POST, 0)
    carry(pose[13:23], *q[13:15])
    yaw, tilt, thigh, shin, pitch, foot = q[7:13]
    fore = heading(yaw)
    vertical = cos(tilt) * UP - sin(tilt) * heading(yaw + pi / 2)
    knee = left[HIP] + 0.43 * (sin(thigh) * fore - cos(thigh) * vertical)
    ankle = knee + 0.43 * (sin(shin) * fore - cos(shin) * vertical)
    shoe(left, ankle, knee, foot, pitch)
    return pose, bend, turn


def pivot(q: Points) -> Frame:
    up, hip, across = axes(*q[2:6])
    x, z, yaw, lift, palm, follow, pole_x, pole_z, height, shift, travel = q[7:]
    # Keep the tucked toe down at first. Once it lifts, turn the shin about
    # the knee, allowing a small roll over the rounded patella.
    rise = 0.036 - forefoot(TUCK)[1] - KNEE_HEIGHT + lift
    ankle = REAR_KNEE + rise * UP + (REAR + travel) * heading(yaw)
    drop = rise - height
    knee = ankle - drop * UP + sqrt(0.43**2 - drop**2) * heading(yaw + shift)
    pelvis = knee + [x, sqrt(0.43**2 - x*x - z*z), z] + 0.105 * hip
    pose, bend, turn = torso(pelvis, up, hip, across, q[6], follow=follow)
    left = pose[3:13]
    shoe(left, ankle, knee, yaw, -TUCK)
    free_arm(left, left[SHOULDER] - POST_LENGTH * unit([q[0], 1, q[1]]), palm)
    carry(pose[13:23], pole_x, pole_z)
    return pose, bend, turn


def stand(q: Points) -> Frame:
    pose, bend, turn = torso(q[:3], *axes(*q[3:7]), q[7], follow=0)
    left = pose[3:13]
    free_arm(left, left[SHOULDER] - POST_LENGTH * unit([q[8], 1, q[9]]), PIVOT[-1, 11])
    carry(pose[13:23], *q[10:12])
    yaw = PIVOT[-1, 9]
    step = forefoot(-q[16])
    ankle = q[13:16] - step[1] * UP - step[2] * heading(yaw)
    shoe(left, ankle, joint(left[HIP], ankle, heading(q[12]), 0.43, 0.43), yaw, q[16])
    return pose, bend, turn


def sample(keys: Points, seconds: float, *, clamped: bool = True) -> Points:
    time = np.linspace(0, 1, round(seconds * 144) + 1)
    curve = CubicSpline(np.linspace(0, 1, len(keys)), keys, bc_type="clamped" if clamped else "not-a-knot")
    return curve(time)


def diagonal(q: Points, phase: float) -> Frame:
    pose, bend, turn = roll_to_hand(q, bell=True)
    left, right = pose[3:13], pose[13:23]
    lift = ease(phase, 0.24, 0.95)
    leg = Rotation.from_rotvec(-0.37 * lift * left[SHOE_AXIS])
    left[KNEE:SHOULDER] = left[HIP] + leg.apply(left[KNEE:SHOULDER] - left[HIP])

    # Follow the curve of the supporting hip while the palm and planted shoe stay put.
    pitch = 0.022 + 0.026 * ease(phase, 0.45, 0.665) - 0.015 * ease(phase, 0.665, 0.84)
    rock = Rotation.from_rotvec(pitch * lift * unit(right[SHOULDER] - left[SHOULDER]))
    hips = [0, 3, 4, 5, 6, 13]
    pose[hips] = pose[CHEST] + rock.apply(pose[hips] - pose[CHEST])
    left[SHOE_AXIS] = rock.apply(left[SHOE_AXIS])
    right[KNEE] = joint(right[HIP], LEAD, [0.305, 1, 0.71], 0.43, 0.43)

    shoulder = right[SHOULDER]
    axis = unit(np.cross(UP, left[TOE] - shoulder))
    reach_across = Rotation.from_rotvec(0.50 * lift * axis)
    right[ELBOW:SHOE_AXIS] = shoulder + reach_across.apply(right[ELBOW:SHOE_AXIS] - shoulder)
    right[GRIP_AXIS] = reach_across.apply(right[GRIP_AXIS])
    return pose, bend, turn


def add_diagonal(library: dict, demo: Demo) -> None:
    # Match the leg lift to the shoulder-to-elbow transfer. The weighted
    # reach ends here, before the supporting hand would turn to push up.
    time = sample(np.array([
        0, 0.064568, 0.12917, 0.193824, 0.258561, 0.323424, 0.388424, 0.453523,
        0.518303, 0.581968, 0.641227, 0.696857, 0.754006, 0.813197, 0.874269, 0.936654, 1,
    ]), demo.seconds / 2, clamped=False)
    progress = CubicSpline(np.linspace(0, 1, 9), [0, 0.082, 0.16, 0.232, 0.2973, 0.3581, 0.4255, 0.4996, 0.54],
                           bc_type=((1, 0.668), (1, 0)))(time)
    keys = CubicSpline(np.linspace(0, 1, len(ROLL)), ROLL, bc_type="clamped")(progress)
    keys[:, 11] = ROLL[0, 11]
    up = [diagonal(q, phase) for q, phase in zip(keys, time)]
    poses, bends, turns = zip(*(up + up[-2::-1]))
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 18, 0.685, 0.09, 4), demo.cues, stops=demo.stops,
             spineBend=bends, headTurn=turns, prop="rack", surface="floor", relaxedHands=False)


def add_turkish(library: dict, demo: Demo, *, action: Literal["half", "bridge", "sweep"]) -> None:
    if action not in ("half", "bridge", "sweep"):
        raise ValueError(f"Unknown get-up: {action}")
    # Ayash & Jones, figures 5–8. Reverse through the low sweep in both
    # variations. Each support transfer has a stationary start and finish.
    progress = sample(ROLL_TIME, 2, clamped=False)
    roll = CubicSpline(np.linspace(0, 1, len(ROLL)), ROLL, bc_type="clamped")
    seated = [roll_to_hand(q, bell=True) for q in roll(progress)]
    sweep_seconds = 2.514
    low = [sweep(q) for q in sample(LOW_SWEEP, sweep_seconds)]
    lift = low if action == "sweep" else [sweep(q) for q in sample(HIGH_BRIDGE, sweep_seconds)]
    finish = [pivot(q) for q in sample(PIVOT, 1.60)]
    if action != "half":
        finish.extend(stand(q) for q in sample(LUNGE, 1.41)[1:])
    frames = seated[:-1] + lift[:-1] + finish + finish[-2::-1] + low[-2::-1] + seated[-2::-1]
    poses, bends, turns = zip(*frames)
    height = 0.89 if action == "half" else 1.04
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 13, height, 0.11, 4.6), demo.cues,
             stops=demo.stops, spineBend=bends, headTurn=turns, surface="floor", relaxedHands=False, prop="rack")
