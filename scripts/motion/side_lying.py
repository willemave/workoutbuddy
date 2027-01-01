"""Side-lying crunches, presses and upper-leg work, with the left side on the mat."""

from math import cos, pi, sin, sqrt
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, RIGHT, SHOE_AXIS,
    SHOULDER, TOE, UP, WRIST, ClipOptions, Demo, Points, add_clip, body, ease, grip,
    reach, sagittal, sample_cycle, sides, stance, unit,
)
from mobility import clamshell, open_clam, resting_leg, side_rest

HEAD_TURN = 0.185
CLAM_BEND = 0.303


def side_arc(height: float, tilt: float, bend: float, roll: float = 0, *,
             x: float = 0) -> tuple[Points, Points, Points]:
    # Use the chord between the ends of the rig's spinal arc, and the tangent
    # at the shoulders for the neck and the arm supporting the head.
    lean = Rotation.from_rotvec(roll * FORWARD).apply
    chord = np.sinc(bend / (2 * pi)) * lean(sagittal(tilt + bend / 2 - pi / 2))
    pose = body([x, height, 0], chord, lean(sagittal(tilt)))
    crown = lean(sagittal(tilt + bend - pi / 2))
    across = lean(sagittal(tilt + bend))
    pose[HEAD] = pose[CHEST] + 0.218 * crown
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
    return pose, crown, across


def foot(leg: Points) -> None:
    shin = unit(leg[KNEE] - leg[ANKLE])
    leg[TOE] = leg[ANKLE] + 0.16 * np.cross(leg[SHOE_AXIS], shin) - 0.044 * shin


def down(angle: float) -> Points:
    return cos(angle) * FORWARD - sin(angle) * RIGHT


class SideCrunch(NamedTuple):
    abduction: float
    hip: float
    knee: float
    initial: float = 0
    bend: float = 0.506
    palm: tuple[float, float] = (-0.193, -0.985)
    elbow: float = 0.04
    mat: float = -0.096


CRUNCHES = {
    "long": SideCrunch(0.70, 0, 0),
    "tuck": SideCrunch(0.44, 2.194, 1.97),
    # Start on the forearm. Press through the hand as the knee meets the elbow.
    "meet": SideCrunch(0.50, 2.2325, 2.05, initial=0.064, bend=0.602, palm=(-0.177, -1.014),
                       elbow=-0.203, mat=-0.114),
}


def crunch(t: float, form: SideCrunch) -> tuple[Points, float]:
    lift = ease(t, 0.02, 0.46) - ease(t, 0.53, 0.99)
    bend = form.initial + form.bend * lift
    pose, crown, across = side_arc(0.1823, 0.133, bend, 0.26)
    lower, upper = pose[3:13], pose[13:23]
    ear = Rotation.from_rotvec(HEAD_TURN * crown).apply(across)
    face = np.cross(ear, crown)
    wrist = pose[HEAD] + 0.1285 * ear + 0.015 * crown + 0.112 * face
    fingers = 0.32 * crown - 0.24 * ear - face
    elbow = (1 - 1.44 * lift) * across + (0.18 + 0.93 * lift) * face - 0.8 * crown
    reach(upper, wrist, elbow, fingers)
    upper[GRIP_AXIS] = unit(np.cross(fingers, ear))
    x, z = form.palm
    reach(lower, [x, 0.047, z], [-1, form.elbow, 0.1], [0.295, -0.174, -0.955])
    lower[GRIP_AXIS] = unit([-0.955, 0, -0.295])

    sole = -down(-0.14)
    lower[SHOE_AXIS] = unit(UP - 0.024 * np.cross(UP, sole))
    forward = np.cross(lower[SHOE_AXIS], sole)
    ankle = lower[HIP] + 0.857 * down(-0.043)
    ankle[1] = 0.04845
    stance(lower, ankle, -RIGHT, 0.16 * forward - 0.044 * sole)

    abduction = -0.131 + form.abduction * lift
    flex = 0.138 + form.hip * lift
    knee = 0.114 + form.knee * lift
    thigh = cos(abduction) * down(flex) + sin(abduction) * UP
    upper[KNEE] = upper[HIP] + 0.43 * thigh
    upper[ANKLE] = upper[KNEE] + 0.43 * (cos(knee) * thigh + sin(knee) * down(flex - pi / 2))
    upper[SHOE_AXIS] = cos(abduction) * UP - sin(abduction) * down(flex)
    foot(upper)
    return pose, bend


def weighted_clam(t: float) -> Points:
    pose, crown, across = side_arc(0.185, 0.146, CLAM_BEND)
    lower, upper = pose[3:13], pose[13:23]
    resting_leg(lower)
    opening = open_clam(upper, t)

    shoulder = lower[SHOULDER]
    reach_back = sqrt(0.30**2 - (shoulder[1] - 0.0413)**2)
    lower[ELBOW] = [shoulder[0], 0.0413, shoulder[2] - reach_back]
    wrist = pose[HEAD] - 0.14 * across + 0.015 * crown - 0.112 * RIGHT
    fingers = 0.32 * crown + 0.24 * across + RIGHT
    lower[WRIST] = lower[ELBOW] + 0.28 * unit(wrist - lower[ELBOW])
    lower[HAND] = lower[WRIST] + 0.07 * unit(fingers)
    lower[GRIP_AXIS] = unit(np.cross(fingers, across))

    # Height of the handle above the femur, fitted to the shorts as the leg rotates.
    height = 0.3149 - 0.0259 * opening + 0.0447 * opening**2 - 0.01425 * opening**3
    handle = 0.51 * upper[HIP] + 0.49 * upper[KNEE] + height * UP
    grip(upper, handle, [-1, 0.75, -0.2], RIGHT)
    upper[GRIP_AXIS] = unit(np.cross(upper[HAND] - upper[ELBOW], UP))
    return pose


def abduction(t: float) -> Points:
    pose = side_rest()
    upper = pose[13:23]
    angle = -0.171 + 0.727 * sin(pi * t)**2
    upper[KNEE] = upper[HIP] + 0.43 * unit([-0.086, sin(angle), cos(angle)])
    upper[ANKLE] = upper[KNEE] + 0.43 * unit([0.018, sin(angle), cos(angle)])
    upper[SHOE_AXIS] = sagittal(-angle)
    foot(upper)
    # Align the extended arm and bent lower leg with the mat.
    pose[:23] = Rotation.from_rotvec(-0.305 * UP).apply(pose[:23])
    return pose


def triceps_press(t: float, kick: bool) -> tuple[Points, float]:
    if kick:
        # Lower onto the elbow before starting the kick.
        rise = ease(t, 0, 0.217) - ease(t, 0.25, 0.465)
        lift = ease(t, 0.47, 0.70) - ease(t, 0.749, 0.993)
    else:
        rise = ease(t, 0, 0.452) - ease(t, 0.5, 0.985)
        lift = 0
    bend = 0.165 + 0.706 * rise
    pose, crown, across = side_arc(0.14986, 0.171, bend, 0.588, x=0.22)
    lower, upper = pose[3:13], pose[13:23]
    # Roll the pressing shoulder over the palm without turning the hips.
    across = Rotation.from_rotvec((0.148 + 0.475 * rise) * crown).apply(across)
    front = np.cross(across, crown)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
    fingers = -cos(2.365) * RIGHT - sin(2.365) * FORWARD
    reach(upper, [-0.204, 0.047, -0.358], front - (0.36 - 0.18 * rise) * crown, fingers - 0.174 * UP)
    upper[GRIP_AXIS] = np.cross(fingers, UP)

    # The crossed hand follows the sleeve as the upper arm straightens.
    slide = 0.107 + 0.008 * ease(rise, 0.322, 0.598) - 0.187 * max(0, rise - 0.68)**2
    wrist = pose[CHEST] + 0.080 * across + 0.119 * front + slide * crown
    reach(lower, wrist, 0.48 * crown + front + 0.22 * across, across - 0.15 * crown - 0.38 * front)
    lower[GRIP_AXIS] = unit(-crown + 0.3 * across)

    knee_drop = 0.084 - lower[HIP, 1]
    ankle_drop = 0.04845 - 0.084
    lower[KNEE] = lower[HIP] + sqrt(0.43**2 - knee_drop**2) * down(0.579) + knee_drop * UP
    lower[ANKLE] = lower[KNEE] + sqrt(0.43**2 - ankle_drop**2) * down(0.404) + ankle_drop * UP
    sole = -down(0.404)
    lower[SHOE_AXIS] = unit(UP - 0.024 * np.cross(UP, sole))
    lower[TOE] = lower[ANKLE] + 0.16 * np.cross(lower[SHOE_AXIS], sole) - 0.044 * sole

    angle = -0.1085 + 1.1925 * lift
    upper[KNEE] = upper[HIP] + 0.43 * (cos(angle) * down(0.615) + sin(angle) * UP)
    upper[ANKLE] = upper[KNEE] + 0.43 * (cos(angle) * down(0.463) + sin(angle) * UP)
    upper[SHOE_AXIS] = cos(angle) * UP - sin(angle) * down(0.615)
    foot(upper)
    return pose, bend


def add_side_lying(library: dict, demo: Demo, *, action: str) -> None:
    options: ClipOptions = {}
    view = (demo.yaw, 18, 0.28, -0.06, 4.1)
    if action in CRUNCHES or action in ("press", "press_kick"):
        times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
        if action in CRUNCHES:
            form = CRUNCHES[action]
            poses, bends = zip(*(crunch(t, form) for t in times))
            options.update(headTurn=[HEAD_TURN] * len(poses), matOffset=form.mat)
        else:
            poses, bends = zip(*(triceps_press(t, action == "press_kick") for t in times))
            options.update(matOffset=0.07)
            view = (demo.yaw, 18, 0.37, 0.03, 4.1)
        options.update(lateralBend=bends)
    elif action == "clam":
        poses = sample_cycle(weighted_clam, demo.seconds)
        options.update(prop="bell", lateralBend=[CLAM_BEND] * len(poses), matOffset=-0.14)
    elif action == "abduct":
        poses = sample_cycle(abduction, demo.seconds)
        options.update(matOffset=-0.17)
    elif action == "rotate":
        poses = sample_cycle(clamshell, demo.seconds)
        options.update(matOffset=-0.25)
    else:
        raise ValueError(f"Unknown side-lying movement {action}")
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops, **options)
