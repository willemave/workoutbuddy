"""Compose two-dumbbell lifts from stance, leg drive, arm timing and grip."""

from collections.abc import Callable
from typing import NamedTuple, get_args

from kinematics import Demo, Points, add_clip, phases, sample_cycle, sides
from momentum import balance_lift
from squats import GOBLET, SquatPath
from upper_body import PressGrip, press_arm

DEEP = SquatPath(0.213, 0.28, 0.314, (0.928, 0.028, 0.022), (0.502, 0.19, 0.642))
DIP = SquatPath(0.159, 0.095, 0.13, (0.935, 0.017, 0.016), (0.155, 0.059, 0.063))
STAND = SquatPath(0.167, 0.12, 0.139, (0.926, 0.034, 0.021), (0, 0, 0))

dip = phases((0, 0), (0.024, 0), (0.236, 1), (0.415, 0), (1, 0))
drive = phases((0, 0), (0.362, 0), (0.646, 1), (0.7, 1), (1, 0))
squat = phases((0, 0), (0.312, 1), (0.593, 0), (1, 0))
overhead = phases((0, 0), (0.516, 0), (0.731, 1), (0.74, 1), (1, 0))
curl_press = phases((0, -1), (0.248, 0), (0.496, 1), (0.765, 0), (1, -1))

hold = phases((0, 0), (1, 0))
two_curls = phases((0, -1), (0.151, 0), (0.308, -1), (0.47, 0), (0.65, 1), (0.831, 0), (1, -1))
high_rack = phases((0, 0.243), (0.469, 1), (1, 0.243))
full_press = phases((0, 0), (0.469, 1), (1, 0))
# Leave more time for forearm rotation than for the straight press.
rotating = phases((0, -1), (0.225, 0), (0.5, 1), (0.775, 0), (1, -1))
reset = phases((0, -1), (0.263, 0), (0.503, 1), (0.756, 0), (1, -1))


class Lift(NamedTuple):
    base: SquatPath
    depth: Callable[[float], float]
    press: Callable[[float], float]
    grip: PressGrip
    alternating: bool = False

    def __call__(self, t: float) -> Points:
        amount = self.depth(t)
        pose = self.base.pose(amount)
        pitch = self.base.standing[2] + amount * self.base.travel[2]
        height = self.press(t)
        for sign, side in sides(pose):
            working = sign > 0 or not self.alternating
            press_arm(side, sign, height if working else 0, self.grip, pitch)
        return pose


def add_press(library: dict, demo: Demo, *, legs: str, arms: str, grip: PressGrip, alternating: bool = False) -> None:
    # The press must start during the upward drive. Each leg pattern
    # has its own clock for the hands leaving the rack.
    standing = {"curl_press": curl_press, "reset": reset, "rotating": rotating,
                "two_curls": two_curls, "high_rack": high_rack, "full_press": full_press}
    paths = {
        "stand": (STAND, hold, standing),
        "dip": (DIP, dip, {"drive": drive}),
        "deep": (DEEP, squat, {"overhead": overhead}),
        "goblet": (GOBLET, squat, {"overhead": overhead}),
    }
    if grip not in get_args(PressGrip):
        raise ValueError(f"Invalid press grip: {grip}")
    base, depth, actions = paths[legs]
    motion = Lift(base, depth, actions[arms], grip, alternating)
    track = balance_lift(sample_cycle(motion, demo.seconds), demo.seconds, base.knees)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 6, 1.05, 0.077, 4.13), demo.cues,
             prop="pair", pairSize="compact", surface="floor", alternating=alternating, stops=demo.stops)
