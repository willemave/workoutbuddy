"""Hip hinges with a shoulder rack, forward grip, or moving base of support."""

from collections.abc import Callable
from functools import partial
from math import cos, sin, sqrt
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from dumbbell_hinges import from_hang, outside_knees
from dumbbells import STANCE, upright_path
from dynamics import forefoot
from kinematics import (
    CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, RIGHT, SHOULDER, ClipOptions, Demo, Points, add_clip,
    arm, body, ease, reach, sagittal, sample_cycle, sides, stance, unit,
)
from momentum import balance_lift
from squats import SquatPath, planted
from standing_targets import WIDTH, Lift, cycle, raised_leg
from steps import foot
from upper_body import press_arm, rise_and_fall

WIDE = SquatPath(0.329, 0.41, 0.561, (0.905, 0.017, 0.026), (0.092, 0.191, 1.182))


Hold = Literal["ears", "prisoner", "rack"]


def good_morning(t: float, *, hold: Hold) -> Points:
    # Finish the hinge before starting the squat. A nearly fixed bend at
    # the knee means the pelvis drops only as much as its travel requires.
    if hold == "rack":
        bend, squat = rise_and_fall(t, 0.535), 0.0
    elif t <= 0.5:
        bend, squat = rise_and_fall(2 * t, 0.52), 0.0
    else:
        bend, squat = 0.0, rise_and_fall(2 * t - 1, 0.517)
    return hinge_pose(bend, squat, hold)


def hinge_pose(bend: float, squat: float, hold: Hold) -> Points:
    loaded = hold == "rack"
    pitch = 0.016 + 1.078 * bend + 0.641 * squat
    back = (0.29 if loaded else 0.235) * sin(pitch) - 0.026 + 0.06 * squat
    height = 0.08 + sqrt((0.86 * cos(0.157))**2 - (0.169 - 0.105)**2 - back**2) - 0.387 * squat
    pose = planted(height, back, pitch, 0.169, 0.157, 0.208)
    if loaded:
        turn = Rotation.from_euler("x", pitch).as_matrix()
        for sign, side in sides(pose):
            press_arm(side, sign, 0, "neutral")
            arm_points = side[ELBOW:HAND + 1]
            arm_points[:] = (arm_points - side[SHOULDER]) @ turn.T + side[SHOULDER]
            side[GRIP_AXIS] = turn @ side[GRIP_AXIS]
        return pose

    crown = unit(pose[HEAD] - pose[CHEST])
    gaze = np.cross(RIGHT, crown)
    for sign, side in sides(pose):
        ear = sign * RIGHT
        if hold == "prisoner":
            wrist = pose[HEAD] + 0.1145 * ear + 0.004 * crown - 0.029 * gaze
            reach(side, wrist, 0.71 * ear - 0.29 * crown + 0.74 * gaze, 0.09 * crown - 0.61 * ear - gaze)
            side[GRIP_AXIS] = unit(crown + 0.09 * gaze)
        else:
            wrist = pose[HEAD] + 0.112 * ear + 0.037 * crown + 0.042 * gaze
            reach(side, wrist, ear - 0.31 * crown + 0.12 * gaze, 0.12 * crown - 0.26 * ear - gaze)
            side[GRIP_AXIS] = unit(crown + 0.12 * gaze)
    return pose


def front_hinge(t: float, *, finish: Literal["stand", "straight", "angled"]) -> Points:
    if finish == "stand":
        depth = rise_and_fall(t, 0.521)
        pose = STANCE._replace(standing=(0.929, 0.023, 0.016), travel=(0.059, 0.19, 1.20)).pose(depth)
    else:
        depth = ease(t, 0, 0.291) - ease(t, 0.314, 0.623)
        rise = ease(t, 0.642, 0.788) - ease(t, 0.815, 0.965)
        sole = forefoot(0.568 * rise)
        ankle = [0, 0.036, 0.16] - sole
        pitch = 0.016 + 1.255 * depth
        pose = body(ankle + [0, 0.843 - 0.069 * depth, 0.127 * rise - 0.236 * depth], sagittal(pitch))
        pose[HEAD] = pose[CHEST] + 0.05 * sagittal(pitch) + 0.168 * sagittal(0.64 * pitch)
        for sign, side in sides(pose):
            stance(side, ankle + sign * 0.153 * RIGHT, [sign * 0.18, 0, 1], sole)

    for sign, side in sides(pose):
        if finish == "stand":
            upper = unit([0.054 * sign, -1, 0.166 - 0.419 * depth])
            lower = unit([-0.038 * sign, -1, 0.352 - 0.572 * depth])
        else:
            upper = unit([0.05 * sign, -1, 0.16 - 0.394 * depth])
            lower = unit([-0.036 * sign, -1, 0.318 - 0.51 * depth])
        turn = 0.495 if finish == "angled" else 0.11
        arm(side, upper, lower, -sign * RIGHT + turn * FORWARD)
    return pose


def high_pull(t: float) -> Points:
    # The hips start the ascent. Elbows take over near the top.
    depth = ease(t, 0, 0.36) - ease(t, 0.39, 0.649)
    lift = ease(t, 0.526, 0.726) - ease(t, 0.766, 1)
    pose = WIDE.pose(depth)
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.018 * lift
        upper, lower, axis = upright_path(sign, lift)
        upper = unit(upper + [-0.049 * sign * (1 - lift), 0, -0.38 * depth])
        lower = unit(lower + [-0.011 * sign * (1 - lift), 0, -0.542 * depth])
        arm(side, upper, lower, axis)
    return pose


def abdominal_drive(t: float) -> Lift:
    depth = ease(t, 0, 0.314) - ease(t, 0.314, 0.618)
    pose = body([0, 0, 0], sagittal(0.034 + 1.227 * depth))
    foot(pose[3:13], -WIDTH)
    phase = (0.256 - abs(t - 0.744)) * 2.1
    pole, free = raised_leg(pose, "drive", phase)
    for sign, side in sides(pose):
        outside_knees(side, sign, 0)
        from_hang(side, sign, depth)
    shift = ease(phase, 0.014, 0.092)
    support = (-WIDTH * shift, 0.922 - 0.044 * depth, 0.059 - 0.033 * depth)
    return Lift(pose, np.stack([FORWARD - 0.11 * RIGHT, pole]), np.array([0, free]), support)


def add_standing_hinge(library: dict, demo: Demo, *, action: str) -> None:
    if action == "abdominal_drive":
        times = np.linspace(0, 1, round(demo.seconds * 144), endpoint=False)
        poses = cycle([abdominal_drive(t) for t in times], demo.seconds, alternating=True)
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 8, 0.92, -0.06, 3.91), demo.cues,
                 stops=demo.stops, surface="floor", prop="pair", pairSize="compact", alternating=True)
        return
    paths: dict[str, Callable[[float], Points]] = {
        "prisoner": partial(good_morning, hold="prisoner"),
        "prisoner_squat": lambda t: hinge_pose(0, rise_and_fall(t, 0.517), "prisoner"),
        "ears": partial(good_morning, hold="ears"),
        "rack": partial(good_morning, hold="rack"),
        "stand": partial(front_hinge, finish="stand"),
        "calf": partial(front_hinge, finish="straight"),
        "angled_calf": partial(front_hinge, finish="angled"),
        "wide_pull": high_pull,
    }
    frames = sample_cycle(paths[action], demo.seconds)
    support: float | Points = 0.063
    if action in ("calf", "angled_calf"):
        # Shift pressure to the balls of both feet before leaving the heels.
        phases = np.arange(len(frames) - 1) / (len(frames) - 1)
        support = np.array([0.069 + 0.101 * (ease(t, 0.479, 0.654) - ease(t, 0.938, 1)) for t in phases])
    loaded = action not in ("prisoner", "ears", "prisoner_squat")
    knees = WIDE.knees if action == "wide_pull" else 0.18
    poses = balance_lift(frames, demo.seconds, knees, load=1 / 6 if loaded else 0, support_z=support)
    view = (demo.yaw, 7, 0.9, 0.1, 3.76)
    props: ClipOptions = {"surface": "floor"}
    if loaded:
        props.update(prop="pair", pairSize="compact")
    elif action == "prisoner_squat":
        props["relaxedHands"] = True
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops, **props)
