"""Standing curls, shoulder work and bench presses."""

from math import atan, cos, pi, sin, sqrt
from typing import Literal

import numpy as np

from kinematics import (
    ANKLE, CHEST, FORWARD, GRIP_AXIS, HEAD, HIP, KNEE, RIGHT, SHOULDER, SOLE, TOE, UP,
    Points, add_clip, arm, bake, body, ease, reach, sagittal, sample_cycle, sides, stance, unit,
)
from squats import planted, rack_to_overhead


def rise_and_fall(t: float, peak: float) -> float:
    # Longer eccentric phase, zero speed at the turn and across repeats.
    phase = t / peak if t < peak else (1 - t) / (1 - peak)
    return (1 - cos(pi * phase)) / 2


def curl(t: float, *, hammer: bool) -> Points:
    # Slow ULTRA-MoCap trials peaked at 47% with ~142 degrees of flexion.
    # Leave room for the end plate beside the shoulder on the neutral grip.
    lift = rise_and_fall(t, 0.47)
    pose = planted(0.926, 0.015, 0.018, 0.161, 0.085, 0.126)
    upper = 0.166 + lift * 0.019
    forearm = upper + 0.251 + lift * (2.205 if hammer else 2.218)
    for sign, side in sides(pose):
        humerus = unit([(0.204 if hammer else 0.155) * sign, -cos(upper), sin(upper)])
        lower = unit([(0.137 if hammer else 0.01) * sign, -cos(forearm), sin(forearm)])
        arm(side, humerus, lower, None if hammer else sign * RIGHT)
    return pose


def lateral_path(sign: int, lift: float) -> tuple[Points, Points, Points]:
    upper = 0.16 + 1.264 * lift
    forearm = upper + 0.128 + 0.167 * lift
    humerus = unit([sign * sin(upper), -cos(upper), 0.042 * lift])
    lower = unit([sign * sin(forearm), -cos(forearm), 0.118 + 0.214 * lift])
    return humerus, lower, FORWARD


def lateral_raise(t: float) -> Points:
    lift = rise_and_fall(t, 0.486)
    pose = planted(0.926, 0.012, 0.018, 0.164, 0.13, 0.14)
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.011 * lift
        arm(side, *lateral_path(sign, lift))
    return pose


def dumbbell_raise(t: float) -> Points:
    lift = rise_and_fall(t, 0.475)
    pose = planted(0.926, 0.036, 0.055, 0.148, 0.104, 0.13)
    # Keep a soft elbow as the weights travel a little forward of the
    # coronal plane. At the top the thumbs stay level with the little fingers.
    angle = 0.169 + 1.402 * lift
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.011 * lift
        plane = sign * cos(0.265) * RIGHT + sin(0.265) * FORWARD
        upper = sin(angle) * plane - cos(angle) * UP
        axis = cos(0.265) * FORWARD - sign * sin(0.265) * RIGHT
        lower = cos(0.355) * upper + sin(0.355) * axis
        arm(side, upper, lower)
        side[GRIP_AXIS] = cos(0.355) * axis - sin(0.355) * upper
    return pose


PressGrip = Literal["arnold", "forward", "neutral"]


def press_arm(side: Points, sign: int, lift: float, grip: PressGrip | Literal["tucked"], pitch: float = 0) -> None:
    # Negative lift curls up to the rack, zero rests there, one locks out.
    if grip in ("neutral", "tucked"):
        # Follow the shoulder as the torso tips in the squat. The near
        # plate of a compact hex dumbbell rests just above the shirt.
        start = 0.529 + pitch * (0.054 + 0.091 * pitch)
        yaw, spread, slope = 0.407, 0 if grip == "tucked" else 0.557, 0.047
    elif grip == "arnold":
        start, yaw, spread, slope = 0.711, 0.244, 0.98, 0.097
    else:
        start, yaw, spread, slope = 0.937, 1.061, 0.168, 0.097

    if lift < 0:
        # First bend the elbow. Carry it forward near the top of the curl.
        swing = ease(lift, -0.5, 0)
        angle = 0.21 + swing * (start - 0.21)
        plane = 1.054 + swing * (yaw - 1.054)
        bend = 0.343 + (1 + lift) * (pi - atan(slope) - 0.343)
        x = sign * (0.081 - 0.124 * swing) / (1 + slope * slope)**0.5
        lower = unit([x, -cos(bend), sin(bend)])
    else:
        angle = start + (3.05 - start) * lift
        plane = yaw + spread * lift
        side[SHOULDER, 1] += 0.025 * lift
        rack = unit([-sign * 0.043, 1, slope])
        # Let the elbows sweep out, but send the weights straight from
        # the shoulder rack to lockout above the middle of each shoe.
        start_z = 0.30 * sin(start) * cos(yaw) + 0.35 * rack[2]
        x = rack[0] * (1 - lift)
        z = ((1 - lift) * start_z + 0.012 * lift - 0.30 * sin(angle) * cos(plane)) / 0.35
        lower = np.array([x, sqrt(1 - x * x - z * z), z])
    upper = np.array([sign * sin(angle) * sin(plane), -cos(angle), sin(angle) * cos(plane)])
    thumb = None
    if grip == "arnold":
        turn = pi * ease(lift, 0, 0.91)
        thumb = np.array([sign * cos(turn), 0, -sin(turn)])
    elif grip == "forward":
        thumb = np.array([-sign * 0.963, 0, -0.261 * (1 - lift)])
    arm(side, upper, lower, thumb)


def shoulder_press(t: float, key: str) -> Points:
    lift = rise_and_fall(t, 0.477)
    pose = planted(0.924, 0.005, 0.02, 0.174, 0.088, 0.128)
    if key == "kettlebell-overhead-press":
        arm(pose[3:13], unit([-0.26, -1, 0.118]), unit([-0.106, -1, 0.244]))
        working = pose[13:23]
        working[SHOULDER, 1] += 0.025 * lift
        rack_to_overhead(working, lift)
        return pose
    for sign, side in sides(pose):
        press_arm(side, sign, lift, "arnold" if key == "arnold-press" else "forward")
    return pose


def bench_support() -> Points:
    # The back of the head, shoulder blades and pelvis rest on the 440.5 mm pad.
    pose = body([0, 0.545, 0.026], sagittal(-pi / 2 + 0.0298))
    pose[HEAD] = pose[CHEST] + [0, -0.0086, -0.218]
    pose[[CHEST, 7, 17], 1] -= 0.0023
    for sign, side in sides(pose):
        # Turn out from the hip and set both soles flat beneath bent knees.
        direction = np.array([sign * sin(0.33), 0, cos(0.33)])
        ankle = side[HIP] + 0.393 * direction
        ankle[1] = 0.08
        stance(side, ankle, UP, 0.16 * direction - 0.044 * UP)
    return pose


def bench_press(t: float) -> Points:
    pose = bench_support()
    depth = rise_and_fall(t, 0.521)
    angle = 0.122 + depth * 1.728
    for sign, side in sides(pose):
        upper = np.array([sign * sin(angle) * cos(0.661), cos(angle), sin(angle) * sin(0.661)])
        lower = unit([-0.029 * sign, 1, -0.075 * depth])
        arm(side, upper, lower, np.array([-sign, 0, -0.276 * depth]))
    return pose


def wall_push_up(t: float) -> Points:
    # Rigid line from ankle to shoulder. Both heels and the two palms
    # stay planted during the one-second pause at the wall.
    press = ease(t, 0.02, 0.391) - ease(t, 0.61, 0.99)
    trunk = sagittal(0.102 + 0.231 * press)
    base = np.array([0, 0.08, -0.31])
    stance_width = 0.16
    length = sqrt(0.86**2 - (stance_width - 0.105)**2)
    pose = body(base + length * trunk, trunk)
    for sign, side in sides(pose):
        side[ANKLE] = base + stance_width * sign * RIGHT
        side[KNEE] = (side[HIP] + side[ANKLE]) / 2
        side[TOE] = side[ANKLE] + SOLE
        fingers = UP * cos(0.11) + sign * RIGHT * sin(0.11)
        reach(side, [sign * 0.217, 1.42, 0.403], [sign * 0.38, -1, 0], fingers + 0.079 * FORWARD)
        side[GRIP_AXIS] = unit(np.cross(sign * fingers, -FORWARD))
    return pose


def add_upper_body(library: dict) -> None:
    add_clip(library, "wall-push-up", 4.4, [wall_push_up(t) for t in np.linspace(0, 1, 441)],
             (107, 6, 0.87, 0.025, 3.74),
             ["Place palms at chest height", "Bend the elbows down", "Keep hips in line", "Press away from the wall"],
             stops=[0, 0.2, 0.43, 0.713], surface="wall")
    add_clip(library, "lateral-raise", 4, [dumbbell_raise(t) for t in np.linspace(0, 1, 481)],
             (26, 8, 0.87, 0.13, 3.61),
             ["Start with soft elbows", "Lift out and slightly forward", "Stop at shoulder height", "Lower slowly"],
             stops=[0, 0.23, 0.475, 0.75], prop="pair", pairSize="compact", surface="floor")
    # Looking from the head end keeps the far wrist clear of the near plate.
    duration = 3.278
    add_clip(library, "dumbbell-bench-press", duration,
             sample_cycle(bench_press, duration),
             (128, 13, 0.54, -0.18, 3.365),
             ["Plant both feet", "Lower beside the chest", "Stack wrists over elbows", "Press above shoulders"],
             prop="pair", surface="bench")
    upright = [0, 0.87, 0.085, 3.6]
    overhead = [0, 1.04, 0.096, 4.14]
    for key, motion, seconds, camera in [
        ("biceps-curl", lambda t: curl(t, hammer=False), 2.88, upright),
        ("hammer-curl", lambda t: curl(t, hammer=True), 2.88, upright),
        ("side-arm-raise", lateral_raise, 2.105, upright),
        ("arnold-press", lambda t: shoulder_press(t, "arnold-press"), 3.278, overhead),
        ("dumbbell-shoulder-press", lambda t: shoulder_press(t, "dumbbell-shoulder-press"), 3.278, overhead),
        ("kettlebell-overhead-press", lambda t: shoulder_press(t, "kettlebell-overhead-press"), 3.278, overhead),
    ]:
        clip = library[key]
        clip["duration"] = seconds
        bake(clip, sample_cycle(motion, seconds), camera)
