"""Hip-driven swings. The handle and the displaced mass follow different arcs."""

from math import cos, pi, sin, sqrt

import numpy as np
from scipy.interpolate import CubicSpline

from bell_lifts import lift_pose
from kinematics import CHEST, HEAD, RIGHT, Demo, Points, add_clip, arm, grip, sagittal, sample_cycle, sides, unit
from squats import planted


# Periodic knots at equal time intervals. Knee bend, hip Z in metres,
# trunk lean, arm angle from vertical down, then bell angle where present.
# Fitted to the timing and speed of shoulder-height swings (PMC11698002)
# with ground reaction and load moment constraints on this particular body.
KETTLEBELL = np.array([
    [ 0.671459, -0.164544,  1.158078, -0.722793, -0.909692],
    [ 0.603668, -0.160430,  1.120815, -0.685310, -0.876064],
    [ 0.472745, -0.148430,  1.002179, -0.564582, -0.775233],
    [ 0.317815, -0.130256,  0.826550, -0.357752, -0.641770],
    [ 0.185387, -0.110912,  0.624954, -0.079736, -0.419577],
    [ 0.116632, -0.082400,  0.371109,  0.271807, -0.007504],
    [ 0.096475, -0.054523,  0.143023,  0.640750,  0.564913],
    [ 0.082546, -0.040779,  0.024798,  0.968150,  1.034652],
    [ 0.075230, -0.038185, -0.003163,  1.228663,  1.295543],
    [ 0.073137, -0.035161, -0.005147,  1.411903,  1.436095],
    [ 0.073088, -0.026845, -0.015792,  1.519461,  1.537103],
    [ 0.073280, -0.017937, -0.031637,  1.569762,  1.600429],
    [ 0.073270, -0.014873, -0.037623,  1.590999,  1.577805],
    [ 0.073008, -0.016441, -0.040940,  1.555668,  1.498975],
    [ 0.073451, -0.018763, -0.047604,  1.454760,  1.389460],
    [ 0.073006, -0.019727, -0.052153,  1.295475,  1.235472],
    [ 0.078677, -0.022936, -0.030679,  1.082394,  1.018989],
    [ 0.115980, -0.039698,  0.062368,  0.816421,  0.732316],
    [ 0.202839, -0.075911,  0.253787,  0.506994,  0.394818],
    [ 0.321750, -0.117639,  0.504389,  0.182314,  0.053808],
    [ 0.421493, -0.139077,  0.717109, -0.116670, -0.243493],
    [ 0.507528, -0.147588,  0.878080, -0.366035, -0.478648],
    [ 0.588838, -0.154895,  1.012337, -0.556874, -0.674509],
    [ 0.653845, -0.161874,  1.115486, -0.678829, -0.835573],
])

# A higher float needs its own descent and braking path. The bell trails
# the hands through the turn at the top.
HIGH_SWING = np.array([
    [ 0.677056, -0.163308,  1.136933, -0.701921, -0.944932],
    [ 0.613646, -0.161242,  1.109136, -0.673974, -0.886764],
    [ 0.488839, -0.152117,  0.996016, -0.557453, -0.748011],
    [ 0.334108, -0.134655,  0.805518, -0.334119, -0.579574],
    [ 0.198889, -0.115074,  0.583810, -0.030111, -0.327749],
    [ 0.127367, -0.086390,  0.315560,  0.356947,  0.078244],
    [ 0.101126, -0.059372,  0.092345,  0.761188,  0.606460],
    [ 0.089128, -0.045351, -0.015287,  1.096274,  1.071478],
    [ 0.086344, -0.037652, -0.045788,  1.364587,  1.354944],
    [ 0.087686, -0.027932, -0.054369,  1.567419,  1.518838],
    [ 0.084667, -0.018237, -0.056580,  1.699829,  1.639685],
    [ 0.074662, -0.016430, -0.043269,  1.771667,  1.719770],
    [ 0.073980, -0.015403, -0.040315,  1.798366,  1.715322],
    [ 0.078325, -0.014946, -0.054227,  1.758744,  1.640394],
    [ 0.083373, -0.019653, -0.067750,  1.642387,  1.521388],
    [ 0.080741, -0.024737, -0.076963,  1.461917,  1.343414],
    [ 0.081428, -0.031061, -0.060171,  1.223918,  1.095847],
    [ 0.112679, -0.047717,  0.026721,  0.928221,  0.783660],
    [ 0.194834, -0.081420,  0.215143,  0.585181,  0.428071],
    [ 0.319281, -0.124424,  0.482931,  0.224155,  0.073362],
    [ 0.440606, -0.152174,  0.738324, -0.111610, -0.233311],
    [ 0.530797, -0.158991,  0.912479, -0.379356, -0.473726],
    [ 0.605775, -0.160697,  1.032098, -0.567469, -0.678440],
    [ 0.662225, -0.162529,  1.108786, -0.670482, -0.860062],
])

DUMBBELL = np.array([
    [ 0.714414, -0.161356,  0.979153, -0.412153],
    [ 0.654345, -0.159527,  0.962301, -0.395295],
    [ 0.511996, -0.152701,  0.906835, -0.339829],
    [ 0.344818, -0.139705,  0.812815, -0.245813],
    [ 0.204449, -0.117779,  0.675306, -0.108306],
    [ 0.126203, -0.080503,  0.470638,  0.116667],
    [ 0.111702, -0.036834,  0.236252,  0.465527],
    [ 0.101196, -0.015081,  0.096304,  0.801081],
    [ 0.082482, -0.017701,  0.063283,  1.065565],
    [ 0.073881, -0.020156,  0.056140,  1.245565],
    [ 0.073220, -0.014832,  0.038240,  1.365314],
    [ 0.074934, -0.004594,  0.011262,  1.457803],
    [ 0.078276,  0.004198, -0.009271,  1.528353],
    [ 0.080271,  0.007343, -0.015829,  1.556438],
    [ 0.076752,  0.006107, -0.015686,  1.516736],
    [ 0.073012,  0.005147, -0.018374,  1.405963],
    [ 0.073736,  0.006864, -0.020960,  1.263466],
    [ 0.073642,  0.007715, -0.008390,  1.076442],
    [ 0.089586, -0.000057,  0.046121,  0.853229],
    [ 0.139096, -0.025464,  0.172986,  0.587250],
    [ 0.222554, -0.068282,  0.379201,  0.279806],
    [ 0.313938, -0.110891,  0.605570, -0.006973],
    [ 0.383246, -0.135521,  0.766479, -0.195531],
    [ 0.461023, -0.149597,  0.873054, -0.306053],
    [ 0.562501, -0.156786,  0.936018, -0.368999],
    [ 0.666421, -0.160137,  0.968242, -0.401236],
])


def swing_pose(row: Points, *, width: float, turnout: float, pole: float, reach: float, elbow: float) -> Points:
    knee, hip_z, pitch, arm = row[:4]
    height = 0.08 + sqrt((0.86 * cos(knee / 2))**2 - hip_z**2 - (width - 0.105)**2)
    pose = planted(height, -hip_z, pitch, width, turnout, pole)
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(0.80 * pitch)
    offset = 0.061
    length = sqrt(reach**2 - (0.185 - offset)**2)
    center = pose[CHEST] + length * np.array([0, -cos(arm), sin(arm)])
    for sign, side in sides(pose):
        outside = sign * RIGHT - elbow * np.array([0, sin(arm), cos(arm)])
        grip(side, center + sign * offset * RIGHT, outside, -sign * RIGHT)
    pose[23] = center
    if len(row) == 5:
        angle = row[4]
        pose[23] += 0.169 * np.array([0, -cos(angle), sin(angle)])
    return pose


def cycle(knots: Points) -> Points:
    path = CubicSpline(np.linspace(0, 1, len(knots) + 1), np.vstack([knots, knots[0]]), bc_type="periodic")
    return path(np.linspace(0, 1, 361))


def one_arm(row: Points) -> Points:
    knee, z, pitch, angle, bell = row
    travel = (angle + 0.72) / 2.31
    width = -0.268 + 0.216 * travel
    upper = angle - 0.063
    lower = angle + 0.053
    free = -1.51 + 2.817 * travel
    pose = lift_pose((knee, z, pitch, upper, width + 0.079 + 0.14 * (1 - travel),
                      lower, width - 0.08 - 0.121 * (1 - travel), -0.28 * (1 - travel), bell - lower, free))
    # Keep the free hand outside the thigh until the bell passes it.
    close = travel**3
    arm(pose[3:13], unit([-0.51 + 0.518 * close, -cos(free), sin(free)]),
        unit([-0.252 + 0.608 * close, -cos(free + 0.409), sin(free + 0.409)]))
    return pose


def ski(t: float) -> Points:
    sweep = sin(pi * t)**2
    pose = planted(0.721 + 0.046 * sweep, 0.172 - 0.011 * sweep, 0.962 - 0.242 * sweep, 0.199, 0.164, 0.24)
    angle = -1.534 + 2.67 * sweep
    lower = angle + 0.36 + 0.52 * sweep
    for sign, side in sides(pose):
        arm(side, unit([0.57 * sign, -cos(angle), sin(angle)]),
            unit([(0.048 - 0.318 * sweep**3) * sign, -cos(lower), sin(lower)]))
    return pose


def add_swing(library: dict, demo: Demo, *, action: str) -> None:
    view = (demo.yaw, 8, 0.885, 0.125, 3.65)
    if action in ("bell", "high"):
        knots = KETTLEBELL if action == "bell" else HIGH_SWING
        poses = [swing_pose(row, width=0.319, turnout=0.50, pole=0.893, reach=0.6482, elbow=0.04)
                 for row in cycle(knots)]
        view = (demo.yaw, 9, 0.885, 0.125, 3.65)
        prop = "swing"
    elif action == "one":
        poses = [one_arm(row) for row in cycle(KETTLEBELL)]
        prop = "turnover"
    elif action == "ski":
        poses = sample_cycle(ski, demo.seconds)
        prop = "none"
    elif action == "dumbbell":
        poses = [swing_pose(row, width=0.334, turnout=0.51, pole=0.890, reach=0.6472, elbow=0.21)
                 for row in cycle(DUMBBELL)]
        view = (demo.yaw, 11, 0.885, 0.105, 3.65)
        prop = "shortBar"
    else:
        raise ValueError(f"Unknown swing: {action}")
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
             surface="floor", prop=prop, stops=demo.stops)
