"""Barbell lifts. The last landmark is the midpoint of the shaft."""

from math import sqrt

import numpy as np
from scipy.interpolate import CubicSpline

from glute_bridges import press_bridge
from kinematics import (
    CHEST, ELBOW, GRIP_AXIS, HAND, HEAD, RIGHT, SHOULDER, WRIST, ClipOptions, Demo, Points,
    add_clip, body, grip, sagittal, sample_cycle, sides, stance,
)
from squats import planted
from upper_body import bench_support, rise_and_fall

# Hip height, hip depth, torso pitch, shaft depth. Lift clear of the
# 225 mm plate radius as the knees retract, then bring the hips through.
# Fitted for pressure under the soles, with a 1.36 s ascent. The 0.02 m/s
# cutoff matches the conventional lifts in doi:10.5281/zenodo.10864547.
PULL = CubicSpline(np.linspace(0, 1, 13), [
    [0.635056, 0.300833, 1.110302, 0.111000],
    [0.638074, 0.301339, 1.107627, 0.111509],
    [0.655786, 0.303455, 1.092079, 0.113983],
    [0.689775, 0.304297, 1.060971, 0.117403],
    [0.734939, 0.299240, 1.008777, 0.120239],
    [0.783678, 0.283104, 0.925192, 0.121547],
    [0.828412, 0.251848, 0.801306, 0.121097],
    [0.865390, 0.205151, 0.641806, 0.119679],
    [0.894535, 0.147786, 0.463380, 0.118416],
    [0.916266, 0.087992, 0.288670, 0.117746],
    [0.930486, 0.036944, 0.145989, 0.117441],
    [0.937168, 0.007134, 0.065886, 0.117228],
    [0.938288, 0.001859, 0.052000, 0.117141],
], bc_type="clamped")


def straight_arms(pose: Points, half_grip: float, forward: float) -> Points:
    shoulder = pose[17]
    drop = sqrt(0.6498**2 - (half_grip - shoulder[0])**2 - (forward - shoulder[2])**2)
    pose[23] = [0, shoulder[1] - drop, forward]
    for sign, side in sides(pose):
        grip(side, pose[23] + sign * half_grip * RIGHT, [sign, 0, -1], -sign * RIGHT)
    return pose


def deadlift(t: float) -> Points:
    height, back, pitch, forward = PULL(min(t / 0.405, (1 - t) / 0.491, 1))
    pose = planted(height, back, pitch, 0.124, 0.12, 0.07)
    return straight_arms(pose, 0.278, forward)


def shrug(t: float) -> Points:
    lift = rise_and_fall(t, 0.438)
    pose = planted(0.93, 0.015, 0.02, 0.181, 0.18, 0.18)
    for sign, side in sides(pose):
        side[SHOULDER] += lift * np.array([-sign * 0.02, 0.065, 0])
    return straight_arms(pose, 0.293, 0.128)


def row(t: float) -> Points:
    lift = rise_and_fall(t, 0.464)
    pose = planted(0.818, 0.214, 1.068, 0.151, 0.16, 0.15)
    width = 0.322
    reach = sqrt(0.6497**2 - (width - 0.185)**2)
    pose[23] = pose[CHEST] + [0, -reach + lift * (reach - 0.189), -0.07 * lift]
    for sign, side in sides(pose):
        grip(side, pose[23] + sign * width * RIGHT, [sign * 0.32, 0, -1], -sign * RIGHT)
    return pose


def horizontal_press(t: float, *, bridge: bool) -> Points:
    if bridge:
        pose = press_bridge()
        pose[[7, 17], 1] += 0.027
        # On the floor the elbows meet the mat before the bar reaches the chest.
        width, bottom, travel = 0.363, 0.273, 0.222
    else:
        pose = bench_support()
        width, bottom, travel = 0.377, 0.132, 0.126
    depth = rise_and_fall(t, 0.52)
    top = sqrt(0.6498**2 - (width - 0.185)**2)
    # Travel toward the lower chest on the way down and over the
    # shoulders on the way up (Król and Gołaś, 2017, table 5).
    pose[23] = [0, pose[17, 1] + top + (bottom - top) * depth, pose[17, 2] + travel * depth]
    tuck = 1.37 if bridge else 0.716
    for sign, side in sides(pose):
        grip(side, pose[23] + sign * width * RIGHT, [sign, 0, tuck], -sign * RIGHT)
    return pose


def wrist_curl(t: float) -> Points:
    pitch = 0.793
    pose = body([0, 0.53645, 0.027], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + 0.05 * sagittal(pitch) + 0.168 * sagittal(0.64 * pitch)
    angle = 2.20 - 1.16 * rise_and_fall(t, 0.475)
    for sign, side in sides(pose):
        stance(side, [0.193 * sign, 0.08, 0.405], [0.035 * sign, 1, 0])
        # The forearms rest on the thighs. Only the wrist turns.
        down = side[SHOULDER, 1] - 0.6636
        side[ELBOW] = side[SHOULDER] - [0, down, sqrt(0.30**2 - down**2)]
        side[WRIST] = side[ELBOW] + 0.28 * sagittal(1.738)
        side[HAND] = side[WRIST] + 0.07 * sagittal(angle)
        side[GRIP_AXIS] = sign * RIGHT
    pose[23] = (pose[10] + pose[20]) / 2
    return pose


def add_barbell(library: dict, demo: Demo, *, action: str) -> None:
    options: ClipOptions = {"prop": "barbell", "surface": "floor"}
    if action in ("bridge", "bench"):
        if action == "bridge":
            options.update(surface="mat", headOnMat=True)
        else:
            options["surface"] = "bench"
        poses = sample_cycle(lambda t: horizontal_press(t, bridge=action == "bridge"), demo.seconds)
    else:
        path = {"deadlift": deadlift, "shrug": shrug, "row": row, "wrist": wrist_curl}[action]
        if action == "wrist":
            options["surface"] = "bench"
        poses = sample_cycle(path, demo.seconds)
    elevation = 23 if action == "wrist" else 14
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, elevation, 0.8, 0, 4), demo.cues,
             stops=demo.stops, **options)
