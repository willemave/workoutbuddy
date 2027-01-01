"""Face-up holds, leg changes and roll-throughs supported on the palms."""

from math import acos, atan2, cos, pi, sin, sqrt
from typing import Literal

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, HEAD, HIP, KNEE, PALM, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP,
    Demo, Points, add_clip, body, ease, reach, sagittal, sample_cycle, sides, stance,
)
from upper_body import rise_and_fall

Action = Literal["hold", "drive", "tuck", "kick", "low", "floor", "pull", "walk", "step"]
WRIST_Z = -0.5
ARM = 0.579
TILT = 0.041
# At full extension the shoulder, hip and ankle lie on one line.
DROP = 0.047 + ARM * cos(TILT) - 0.0868
PLANK_Z = WRIST_Z + ARM * sin(TILT) + sqrt(1.379**2 - DROP**2)
PLANK_HEIGHT = 0.0868 + DROP * 0.859 / 1.379
# Thigh, shin and shoe angles at the top of each kick, in radians.
KICKS = {
    "drive": (0.59, 2.45, 0.98),
    "tuck": (0.39, 2.59, 0.78),
    "kick": (0.33, 0.455, 2.54),
    "low": (0.69, 1.09, 1.86),
}


def support(height: float, tilt: float = TILT, *, shrug: float = 0, nod: float = 0.22,
            wrist_x: float = 0.197) -> Points:
    # Preserve the elbow angle when widening the hands to clear seated hips.
    span = sqrt(ARM**2 + 0.012**2 - (wrist_x - 0.185)**2)
    shoulder_y = 0.047 + span * cos(tilt)
    lean = acos((shoulder_y - height) / (0.52 + shrug))
    axis = sagittal(-lean)
    z = WRIST_Z + span * sin(tilt) + (0.52 + shrug) * sin(lean)
    pose = body([0, height, z], axis)
    pose[HEAD] = pose[CHEST] + 0.05 * axis + 0.168 * sagittal(nod - lean)
    for sign, side in sides(pose):
        side[SHOULDER] += axis * shrug
        reach(side, [sign * wrist_x, 0.047, WRIST_Z], [sign * 0.1, 0, -1], PALM)
        side[SHOE_AXIS] = RIGHT
    return pose


def lift(side: Points, progress: float, action: Action, pitch: float) -> None:
    upper, lower, toe = KICKS[action]
    thigh = side[KNEE] - side[HIP]
    calf = side[ANKLE] - side[KNEE]
    hip_angle = atan2(thigh[2], thigh[1])
    shin_angle = atan2(calf[2], calf[1])
    # Lead with the knee so the heel leaves the mat before the leg straightens.
    extend = progress * (1 - 0.82 * (1 - progress)**2) if action == "kick" else progress
    side[KNEE] = side[HIP] + 0.43 * sagittal(hip_angle + progress * (upper - hip_angle))
    side[ANKLE] = side[KNEE] + 0.43 * sagittal(shin_angle + extend * (lower - shin_angle))
    side[TOE] = side[ANKLE] + forefoot(-pitch - extend * (toe - pitch))


def walkout(t: float, same_lead: bool) -> Points:
    if same_lead:
        first = ease(t, 0, 0.229) - ease(t, 0.512, 0.737)
        second = ease(t, 0.263, 0.489) - ease(t, 0.758, 1)
    else:
        first = ease(t, 0, 0.216) - ease(t, 0.732, 0.963)
        second = ease(t, 0.234, 0.458) - ease(t, 0.524, 0.737)
    pose = support(PLANK_HEIGHT + (0.505 - PLANK_HEIGHT) * (1 - first) * (1 - second))
    for sign, side in sides(pose):
        step = first if sign > 0 else second
        y = 0.08 + 0.102 * sin(pi * step) + 0.0068 * ease(step, 0, 0.8)
        z = 0.46 + (PLANK_Z - 0.46) * ease(step, 0.15, 0.876)
        stance(side, [sign * 0.105, y, z], UP, forefoot(-1.1 * ease(step, 0.08, 0.84)))
    return pose


def rolling_heel(pitch: float, flat_z: float) -> tuple[float, float]:
    # Fit the rendered heel radius against pitch. Its integral gives the
    # backward ankle travel for rolling contact on a stationary mat.
    y = 0.0801 + 0.0567 * pitch - 0.05447 * pitch**2 + 0.00761 * pitch**3
    travel = 0.0798 * pitch + 0.02835 * pitch**2 - 0.01816 * pitch**3 + 0.0019 * pitch**4
    return y, flat_z - travel


def reverse_pose(t: float, action: Action) -> Points:
    if action in ("step", "walk"):
        return walkout(t, same_lead=action == "step")

    progress = rise_and_fall(t, 0.5)
    pitch, y, z = 0.0, 0.08, 0.46
    if action in ("hold", "drive", "tuck"):
        pose = support(PLANK_HEIGHT + 0.002 * progress)
        pitch, y, z = 1.1, 0.0868, PLANK_Z
    elif action == "pull":
        pose = support(0.507 - 0.357 * progress, 0.042 - 0.302 * progress, nod=0.22 + 0.144 * progress)
        pitch = 1.24 * progress
        y, z = rolling_heel(pitch, 0.5679)
    elif action == "floor":
        pose = support(0.09745 + 0.40855 * progress, 0.068 - 0.027 * progress, shrug=0.039 * (1 - progress)**6)
        z = 0.29
    elif action == "kick":
        pose = support(0.315 + 0.19 * (ease(t, 0, 0.284) - ease(t, 0.713, 1)))
        progress = ease(t, 0.25, 0.5) - ease(t, 0.51, 0.76)
    elif action == "low":
        pose = support(0.254 + 0.092 * progress)
    else:
        raise ValueError(f"Unknown reverse tabletop action {action}")
    for sign, side in sides(pose):
        stance(side, [sign * 0.105, y, z], UP, forefoot(-pitch))
        if sign > 0 and action in KICKS:
            lift(side, progress, action, pitch)
    return pose


def add_reverse_table(library: dict, demo: Demo, *, action: Action) -> None:
    poses = sample_cycle(lambda t: reverse_pose(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 11, 0.6, 0, 3.9),
             demo.cues, stops=demo.stops, alternating=action in KICKS or action in ("step", "walk"))
