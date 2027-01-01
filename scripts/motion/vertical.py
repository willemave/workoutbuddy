"""Countermovement jump with a separate landing and recovery."""

from math import radians, sqrt
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline

from dynamics import jump_height, keyframes
from kinematics import ANKLE, CHEST, TOE, Demo, Points, add_clip, bake, body, ease, reach, sagittal, sides
from locomotion import jack_arms
from lower_body import guard
from momentum import Flight, balance_jumps


# Two seconds at 100 Hz. Lee & Lee, doi:10.5281/zenodo.19632046 (CC BY 4.0).
# Times below are seconds. The torso and arms follow the squat, arm sweep
# past the hips, landing and return. Knee angles come from the force fit.
# Time, tilt (degrees), wrist X/Y/Z from shoulder centre, palm pitch.
SQUAT_SWING = [
    [0, 0, 0.31, -0.51, 0.07, -80],
    [0.56, 30, 0.082, -0.11, 0.43, 52],
    [0.84, 25, 0.18, -0.29, 0.37, 12],
    [0.94, 16, 0.29, -0.40, 0.26, -32],
    [0.99, 11, 0.32, -0.465, 0.17, -57],
    [1.03, 8, 0.32, -0.50, 0.095, -75],
    [1.17, 8, 0.315, -0.535, -0.055, -98],
    [1.31, 8, 0.315, -0.52, -0.115, -107],
    [1.34, 8.6, 0.315, -0.52, -0.109, -106],
    [1.38, 10, 0.315, -0.52, -0.089, -102],
    [1.44, 12, 0.315, -0.52, -0.045, -96],
    [2.00, 0, 0.31, -0.51, 0.07, -80],
]


ArmPath = Literal["sweep", "guard", "overhead"]


def squat_jump(arms: ArmPath = "sweep", *, wide: bool = False, first_squat: int = 0) -> Points:
    times = np.arange(201) / 100
    release, catch = 103, 131
    height = jump_height(times, times[release], times[catch])
    # Match the extra mass carried high in the guard or overhead. Keep
    # the shift constant throughout flight so acceleration remains -g.
    width = 0.202 if wide else 0.16
    if wide:
        height -= 0.005
    if arms == "guard":
        height += 0.010
    if arms == "overhead":
        height += 0.044 * np.array([ease(t, 0.52, 1.02) - ease(t, 1.37, 1.86) for t in times])
    pressure = keyframes([
        [0, 0.008], [0.15, -0.018], [0.56, 0.048], [0.80, 0.078], [0.86, 0.095],
        [0.92, 0.136], [0.98, 0.151], [1.03, 0.158], [1.31, 0.158], [1.36, 0.142],
        [1.41, 0.095], [1.46, 0.073], [1.60, 0.038], [1.82, 0.004], [2, 0.008],
    ], times)
    # Fit ankle rise independently of toe clearance. At the edges of flight
    # the toe is stationary while the heel is already moving.
    ankle = np.zeros_like(times)
    rise = CubicSpline(
        [80, 90, 94, 98, 101, 104, 108, 113, 117, 123, 128, 131, 135, 138, 141, 144],
        [0, 7.5, 14.5, 33.5, 59.3, 93.3, 133.5, 161.7, 165.9, 140.8, 95, 58.9, 18.7, 5.6, 1, 0],
        bc_type="clamped",
    )
    ankle[80:145] = rise(np.arange(80, 145)) / 1000
    toe = np.zeros_like(times)
    phase = np.linspace(0, 1, catch - release + 1)
    arc = 4 * phase * (1 - phase)
    toe[release:catch + 1] = 0.09 * arc**2 * (2 - arc)
    poses = []
    for i, (tilt, wx, wy, wz, palm) in enumerate(keyframes(SQUAT_SWING, times)):
        pose = body([0, 0, 0], sagittal(radians(tilt)))
        drop = 0.044 + ankle[i] - toe[i]
        length = sqrt(0.16**2 + 0.044**2 - drop**2)
        for sign, side in sides(pose):
            side[TOE] = [sign * width, 0.036 + toe[i], 0.16]
            side[ANKLE] = [sign * width, 0.08 + ankle[i], 0.16 - length]
            if arms == "sweep":
                wrist = pose[CHEST] + [sign * wx, wy, wz]
                reach(side, wrist, [sign * 0.75, 0, -1], sagittal(radians(90 - palm)))
            elif arms == "overhead":
                lift = ease(times[i], 0.46, 1.07) - ease(times[i], 1.3, 1.95)
                jack_arms(side, sign, lift)
        if arms == "guard":
            guard(pose, 0.18 * tilt / 30)
        poses.append(pose)
    path = np.column_stack((np.zeros_like(times), height, pressure))
    if first_squat:
        # Start the grounded rep at the same foot and hand positions as
        # the jump. Solve the whole sequence so weight shifts continuously.
        depths = np.sin(np.linspace(0, np.pi, first_squat, endpoint=False))**2
        extra = []
        for depth in depths:
            pose = body([0, 0, 0], sagittal(radians(30 * depth)))
            for sign, side in sides(pose):
                side[TOE] = [sign * width, 0.036, 0.16]
                side[ANKLE] = [sign * width, 0.08, 0]
                wrist = pose[CHEST] + [sign * (0.31 - 0.228 * depth), -0.51 + 0.40 * depth, 0.07 + 0.36 * depth]
                reach(side, wrist, [sign * 0.75, 0, -1], sagittal(radians(170 - 132 * depth)))
            extra.append(pose)
        poses = extra + poses
        path = np.vstack([path[0] + depths[:, None] * [0, -0.23, 0.05], path])
        release += first_squat
        catch += first_squat
    poles = np.array([[-0.25, -0.55, 1], [0.25, -0.55, 1]])
    return balance_jumps(np.stack(poses), poles, path[:-1], 0.01, [Flight(release, catch, 10, 10)])


def add_vertical(library: dict, demo: Demo, *, arms: ArmPath, stance: str, first: str = "jump") -> None:
    if arms not in ("sweep", "guard", "overhead"):
        raise ValueError("Unknown vertical jump reach")
    wide = {"regular": False, "wide": True}[stance]
    lead = round((demo.seconds - 2) * 100)
    if first == "jump":
        if demo.seconds != 2:
            raise ValueError("The measured jump takes 2 seconds")
    elif first != "squat" or arms != "sweep" or not 120 <= lead <= 320:
        raise ValueError("A preceding squat needs an arm sweep and 1.2–3.2 extra seconds")
    poses = squat_jump(arms, wide=wide, first_squat=lead)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 0.97, 0.08, 4), demo.cues,
             stops=demo.stops, surface="floor", relaxedHands=True)


def refine_jump_squat(library: dict) -> None:
    jump = library["jump-squat"]
    jump["duration"] = 2.0
    jump["stops"] = [0, 0.28, 0.585, 0.72]
    bake(jump, squat_jump(), [0, 0.91, 0.045, 3.57])
