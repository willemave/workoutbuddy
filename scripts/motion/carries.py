"""Loaded walks. A unilateral carry keeps the same hand loaded across both steps."""

from math import cos, pi, radians, sin
from typing import Literal, NamedTuple

import numpy as np

from kinematics import (
    CHEST, ELBOW, FORWARD, HEAD, PELVIS, SHOULDER, WRIST,
    ClipOptions, Demo, Points, add_clip, arm, ease, reflect, sides, unit,
)
from momentum import ROOT, balance_carry, stride_poles
from squats import rack_to_overhead
from walking import KNEE_BIAS, STEP, walking_step


class Carry(NamedTuple):
    position: Literal["sides", "dumbbells", "rack", "overhead"]
    hands: Literal[1, 2]

    @property
    def raised(self) -> bool:
        return self.position in ("rack", "overhead")


CARRIES = {
    "dumbbells": Carry("dumbbells", 2),
    "farmer": Carry("sides", 2),
    "suitcase": Carry("sides", 1),
    "rack": Carry("rack", 1),
    "double_rack": Carry("rack", 2),
    "overhead": Carry("overhead", 1),
    "double_overhead": Carry("overhead", 2),
}


def hold(pose: Points, angle: float, carry: Carry) -> None:
    # The unilateral reference (PMC8628027) measured less pelvic drop and
    # more trunk lean during stance on the side opposite the weight.
    shoulders = pose[17] - pose[7]
    hips = pose[13] - pose[3]
    hips[1] = 0.68 * hips[1] if carry.hands == 2 else 0.47 * hips[1] + 0.00366
    pose[3] = pose[PELVIS] - 0.105 * unit(hips)
    pose[13] = pose[PELVIS] + 0.105 * unit(hips)
    if carry.hands == 1:
        lean = radians(-1.35 + 2.25 * sin(angle - 0.38))
        back = pose[CHEST] - pose[PELVIS]
        up = unit([sin(lean), cos(lean), back[2] / 0.52])
        pose[CHEST] = pose[PELVIS] + 0.52 * up
        pose[HEAD] = pose[CHEST] + 0.218 * up
        pose[8:10] += 0.52 * up - back

    # A small shoulder turn counters the angular impulse at toe-off.
    yaw = 0.014 * cos(3 * angle - 2.28)
    shoulders = unit([1, 0, shoulders[2] / shoulders[0] - yaw])
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * shoulders
        if carry.hands == 1 and sign < 0:
            upper = side[ELBOW] - side[SHOULDER] - [0.017, 0, 0]
            arm(side, unit(upper), unit(side[WRIST] - side[ELBOW]))
        elif carry.raised:
            lift = 1 if carry.position == "overhead" else 0
            side[SHOULDER, 1] += 0.025 * lift
            rack_to_overhead(side, lift, sign=sign)
        else:
            upper = [sign * 0.307, -1, -0.115 - 0.036 * sign * cos(angle)]
            arm(side, unit(upper), unit([sign * 0.11, -1, 0]), FORWARD)


def loaded_walk(seconds: float, carry: Carry) -> Points:
    paired = carry.hands == 2
    step, pressure = walking_step(seconds if paired else seconds / 2, loaded=True)
    poses = step[:-1]
    count = len(poses)
    if not paired:
        poses = np.vstack([poses, reflect(poses)])
        pressure = np.vstack([pressure, pressure * [-1, 1, 1]])
    for i, pose in enumerate(poses):
        hold(pose, pi * i / count, carry)
        # In the rack the weight is in front. Keep the knees soft and shift
        # pressure towards the forefoot after the heel takes the load.
        if carry.position == "rack":
            t = (i % count) / (2 * count)
            pressure[i, 2] += 0.014 * (ease(t, 0, 0.101) - ease(t, 0.305, 0.42)) - 0.004
    if carry.position == "overhead":
        pressure[:, 2] += 0.014
    poses[:, ROOT, 1] -= 0.020 if carry.position == "rack" else 0.004
    return balance_carry(poses, seconds, pressure, (10, 20) if paired else (20,),
                         stride_poles(poses, KNEE_BIAS), load=0.13 if carry.raised else 0.15,
                         alternating=paired)


def add_carry(library: dict, demo: Demo, *, action: str) -> None:
    carry = CARRIES[action]
    options: ClipOptions
    if carry.position == "dumbbells":
        options = {"prop": "pair", "pairSize": "regular"}
    else:
        options = {"prop": "rack" if carry.raised else "bell", "pairedBells": carry.hands == 2}
    y, distance = (1.02, 4.14) if carry.position == "overhead" else (0.88, 3.8)
    add_clip(library, demo.key, demo.seconds, loaded_walk(demo.seconds, carry), (demo.yaw, 6, y, 0.04, distance),
             demo.cues, stops=demo.stops, surface="floor", stepLength=STEP, alternating=carry.hands == 2, **options)
