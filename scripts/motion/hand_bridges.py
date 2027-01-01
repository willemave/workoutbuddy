"""Face-up bridges over the hands, including a one-arm opening reach."""

from math import acos, atan2, cos, hypot, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, GRIP_AXIS, HEAD, PALM, RIGHT, SHOE_AXIS, SHOULDER, UP,
    Demo, Points, add_clip, body, ease, reach, sagittal, sample_cycle, sides, stance, unit,
)
from reverse_table import ARM, rolling_heel, support
from upper_body import rise_and_fall

Bridge = Literal["sit", "roll", "reach", "open"]
PALM_X = 0.197
PALM_Z = -0.462


def open_arm(side: Points, t: float, lift: float, sweep: bool) -> None:
    if sweep:
        # The palm stays flat until the wrist clears the plant in AthleteRig.
        turn = ease(t, 0.17, 0.514) - ease(t, 0.531, 0.844)
        angle, over = (pi + 0.357) * turn, 0.874 * turn
    else:
        angle, over = pi + 0.123, 0.315
    swing = Rotation.from_rotvec(-over * RIGHT) * Rotation.from_rotvec(angle * FORWARD)
    wrist = side[SHOULDER] + swing.apply([0.012, -sqrt(ARM**2 - 0.012**2 - 0.029**2), -0.029])
    if sweep:
        # Transfer onto the supporting palm, then peel up before moving out.
        start = np.array([PALM_X, 0.047, PALM_Z])
        wrist = start + ease(lift, 0.067, 0.33) * (wrist - start)
        wrist[1] += 0.093 * ease(lift, 0.067, 0.243) * (1 - ease(lift, 0.2, 0.548))
    flex = 1.3986 * (1 - ease(angle, 0.1, 2.33))
    reach(side, wrist, swing.apply([0.145, 0, -1]), swing.apply(sagittal(pi - flex)))
    side[GRIP_AXIS] = swing.apply(-RIGHT)


def arm_bridge(t: float, lift: float, sweep: bool) -> Points:
    if sweep:
        transfer = ease(t, 0, 0.165) - ease(t, 0.837, 1)
        x = -0.083 * transfer
        turn = ease(lift, 0.055, 0.87)
        roll, arm, nod = 1.025 * turn, 0.573 + 0.006 * turn, 0.23 - 0.19 * turn
    else:
        turn = 0.59 + 0.275 * lift
        x = -0.082 * turn
        roll, arm, nod = 0.835, ARM, 0.145
    # As the chest opens, solve the lean from the height of the fixed
    # shoulder. The grounded hand and both feet remain in place.
    height = 0.242 + 0.247 * lift
    offset = x - 0.185 * cos(roll) + PALM_X
    shoulder = 0.047 + sqrt(arm**2 - offset**2 - 0.029**2)
    spread = 0.185 * sin(roll)
    lean = acos((shoulder - height) / hypot(0.52, spread)) - atan2(spread, 0.52)
    z = PALM_Z + 0.029 + 0.52 * sin(lean) + spread * cos(lean)
    axis = sagittal(-lean)
    across = cos(roll) * RIGHT + sin(roll) * sagittal(pi / 2 - lean)
    pose = body([x, height, z], axis)
    gaze = unit(sagittal(nod - lean) - 0.121 * turn * RIGHT)
    pose[HEAD] = pose[CHEST] + 0.05 * axis + 0.168 * gaze
    for sign, side in sides(pose):
        stance(side, [sign * 0.245, 0.08, 0.473], [sign * 0.18, 1, 0.35])
        side[SHOE_AXIS] = RIGHT
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
        if sign < 0:
            reach(side, [-PALM_X, 0.047, PALM_Z], [-0.145, 0, -1], PALM)
            side[GRIP_AXIS] = RIGHT
        else:
            open_arm(side, t, lift, sweep)
    return pose


def bridge_pose(t: float, action: Bridge) -> Points:
    lift = rise_and_fall(t, 0.52)
    if action in ("reach", "open"):
        return arm_bridge(t, lift, sweep=action == "open")
    if action == "sit":
        pose = support(0.151 + 0.345 * lift, 0.06 - 0.018 * lift, shrug=0.013 * (1 - lift)**3)
        for sign, side in sides(pose):
            stance(side, [sign * 0.128, 0.08, 0.382], UP)
    elif action == "roll":
        low = 1 - lift
        pose = support(0.5 - 0.3825 * low, 0.041 - 0.257 * low, nod=0.29 + 0.195 * low, wrist_x=0.223)
        pitch = 1.24 * low
        y, z = rolling_heel(pitch, 0.50865)
        for sign, side in sides(pose):
            stance(side, [sign * 0.115, y, z], UP, forefoot(-pitch))
    else:
        raise ValueError(f"Unknown hand-supported bridge {action}")
    return pose


def add_hand_bridge(library: dict, demo: Demo, *, action: Bridge) -> None:
    poses = sample_cycle(lambda t: bridge_pose(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 14, 0.623, 0, 3.78),
             demo.cues, stops=demo.stops, alternating=action == "open")
