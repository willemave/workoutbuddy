"""Cross-body taps over one planted palm and the opposite foot."""

from math import acos, cos, pi, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from floor_work import turn_palm
from kinematics import (
    ANKLE, CHEST, GRIP_AXIS, HEAD, HIP, KNEE, PALM, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP,
    Demo, Points, add_clip, body, ease, reach, sagittal, sample_cycle, stance, unit,
)
from upper_body import rise_and_fall


class Reach(NamedTuple):
    hip_lift: float
    shoulder_advance: float
    thigh: float
    shin: float
    target: int
    offset: tuple[float, float, float]


REACHES = {
    "tap": Reach(0.017, 0.056, 0.131, 0.715, TOE, (0.024, 0, -0.0261)),
    "touch": Reach(0.071, 0.032, 0.209, 0.428, TOE, (0.024, 0, -0.0345)),
    "dance": Reach(0.019, 0.061, 0.121, 1.194, ANKLE, (0.024, 0.042, -0.02345)),
}


def raise_foot(side: Points, form: Reach, lift: float) -> None:
    start = unit(side[KNEE] - side[HIP])
    thigh = unit(sagittal(form.thigh) + 0.092 * RIGHT)
    # The shin travels through up to 135 degrees. Blend its angle to avoid
    # whipping through the middle of the kick.
    calf = unit(side[ANKLE] - side[KNEE])
    finish = unit(sagittal(form.shin) + 0.09 * RIGHT)
    angle = acos(calf @ finish)
    shin = (sin((1 - lift) * angle) * calf + sin(lift * angle) * finish) / sin(angle)
    side[KNEE] = side[HIP] + 0.43 * unit((1 - lift) * start + lift * thigh)
    side[ANKLE] = side[KNEE] + 0.43 * shin
    side[TOE] = side[ANKLE] + forefoot(-(pi - form.shin - 0.43) * lift)


def tap_shoe(side: Points, shoe: Points, progress: float) -> None:
    start = np.array([0.202, 0.047, -0.4])
    target = shoe - 0.15 * unit(shoe - side[SHOULDER])
    # Peel off the mat before sweeping around the planted knee.
    sweep = progress * ease(progress, 0, 0.127)
    wrist = start + sweep * (target - start) + sin(pi * sweep) * np.array([0.092, 0.102, 0.042])
    wrist[1] += progress * (1 - sweep) * 0.237
    reach(side, wrist, [0.21 + 0.31 * progress, -progress, -1 + 0.89 * progress])
    turn_palm(side, lift=ease(progress, 0.034, 0.329), turn=0.1 * progress, angle=1.384 * (1 - progress))


def crab_pose(progress: float, form: Reach, dip: float = 0) -> Points:
    shift = 0.081 * ease(progress, 0, 0.44)
    turn = ease(progress, 0.30, 1)
    high = form == REACHES["touch"]
    yaw = (0.57 if high else 0.50) * turn
    height = 0.284 + form.hip_lift * turn - 0.147 * dip
    forward = 0.002 + 0.036 * turn - 0.052 * dip
    chest = 0.618 + (0.14 if high else 0.125) * yaw - 0.88 * shift**2 - 0.106 * dip
    lean = acos((chest - height) / 0.52)
    axis = sagittal(-lean)
    front = sagittal(pi / 2 - lean)
    across = cos(yaw) * RIGHT + sin(yaw) * front
    pose = body([-shift, height, forward], axis)
    pose[HEAD] = pose[CHEST] + 0.05 * axis + 0.168 * sagittal(0.38 - lean)

    planted, reaching = pose[3:13], pose[13:23]
    planted[SHOULDER] = pose[CHEST] - 0.185 * across
    reaching[SHOULDER] = pose[CHEST] + 0.185 * across + form.shoulder_advance * turn * front
    stance(planted, [-0.17, 0.08, 0.528], UP)
    stance(reaching, [0.17, 0.08, 0.528], UP)
    planted[SHOE_AXIS] = reaching[SHOE_AXIS] = RIGHT
    reach(planted, [-0.202, 0.047, -0.4], [-0.21, 0, -1], PALM)
    planted[GRIP_AXIS] = RIGHT
    raise_foot(planted, form, ease(progress, 0.14, 0.972))
    tap_shoe(reaching, planted[form.target] + form.offset, ease(progress, 0.235, 1))
    return pose


def add_crab(library: dict, demo: Demo, *, action: str) -> None:
    first = 0.34 if action == "dip" else 0
    form = REACHES["tap" if first else action]

    def motion(t: float) -> Points:
        if t < first:
            return crab_pose(0, form, rise_and_fall(t / first, 0.52))
        phase = (t - first) / (1 - first)
        return crab_pose(2 * min(phase, 1 - phase), form)

    poses = sample_cycle(motion, demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 12, 0.6, 0.05, 3.4),
             demo.cues, stops=demo.stops, alternating=True)
