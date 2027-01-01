"""Floor exercises with the lumbar spine supported or rolling against the mat."""

from math import atan2, cos, pi, sin

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from glute_bridges import press_bridge
from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PALM, PELVIS, RIGHT, SHOULDER,
    SHOE_AXIS, TOE, UP, WRIST, Points, add_clip, ease, reach, sagittal, sides, stance, unit,
)
from mobility import hands_at_ears, spine


def head_pitch(lift: float) -> float:
    return -pi / 2 - 0.096 + 1.055 * lift


def curl_shape(lift: float) -> tuple[float, float, float]:
    pitch = -pi / 2 + 0.044 + 0.188 * lift
    bend = 0.09 + 0.8 * lift
    # Fit to the back surface from the shoulder blades to the waist.
    lower = 0.1023 - 0.001 * lift + 0.0105 * lift**2
    return lower, pitch, bend


def curl(lift: float, rotation: float = 0) -> tuple[Points, float]:
    lower, pitch, bend = curl_shape(lift)
    lower += 0.0042 * rotation
    return spine(np.array([0, lower, 0]), pitch, bend, head_pitch(lift)), bend


def crunch(lift: float, *, cross: bool = False) -> tuple[Points, float]:
    rotation = 0.55 * lift if cross else 0
    pose, bend = curl(lift, rotation)
    trunk = unit(pose[CHEST] - pose[PELVIS])
    facing = np.cross(RIGHT, trunk)
    across = cos(rotation) * RIGHT - sin(rotation) * facing
    crown = sagittal(head_pitch(lift))
    elbows = 0.91 * facing + 0.89 * FORWARD
    hands_at_ears(pose, across, crown, 0, elbows, UP)
    for sign, side in sides(pose):
        stance(side, [sign * 0.136, 0.08, 0.414], [sign * 0.055, 1, 0.4])
    if cross:
        moving, opposite = pose[3:13], pose[13:23]
        shoulder = moving[SHOULDER]
        finish = shoulder + 0.575 * unit(opposite[KNEE] - shoulder + [0, 0.089, 0])
        arc = sin(pi * lift)
        target = moving[WRIST] * (1 - lift) + finish * lift + arc * np.array([-0.075, 0.19, 0.02])
        # The elbow leads as the hand comes away from the temple.
        pole = -across + elbows - 1.62 * lift * UP
        wrist_bend = unit(moving[HAND] - moving[WRIST]) - unit(moving[WRIST] - moving[ELBOW])
        reach(moving, target, pole)
        direction = unit(moving[WRIST] - moving[ELBOW])
        fingers = unit(direction + (1 - lift)**2 * wrist_bend)
        moving[HAND] = target + 0.07 * fingers
        moving[GRIP_AXIS] = unit(np.cross(fingers, RIGHT))
    return pose, bend


# Difference between a straight interpolation and the rolling contact of the
# lower ribs, upper back and shoulder blades during the lift, in metres.
BACK_ROLL = CubicSpline(
    [0, 0.016, 0.06, 0.28, 0.325, 0.35, 0.375, 0.55, 0.71, 0.84, 1],
    [0, -0.00226, -0.0064, -0.0242, -0.02754, -0.02834, -0.02787, -0.02297, -0.0168, -0.0098, -0.00048],
)


def side_reach(sweep: float) -> tuple[Points, float]:
    lean = 0.343 * sweep
    pose, bend = curl(0.66)
    across = cos(lean) * RIGHT + sin(lean) * FORWARD
    toward = cos(lean) * FORWARD - sin(lean) * RIGHT
    # Pivot at the shirt's point of contact, 96 mm above the pelvis.
    shift = 0.096 * (toward - FORWARD)
    pose[PELVIS] += shift
    for index in [CHEST, HEAD]:
        pose[index] = shift + pose[index, 1] * UP + pose[index, 2] * toward
    for sign, side in sides(pose):
        side[HIP] += shift
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
    return pose, bend


def heel_touch(t: float, *, combined: bool = False) -> tuple[Points, float]:
    lift = sweep = 0.0
    if combined and t >= 0.60:
        lift = ease(t, 0.60, 0.79) - ease(t, 0.834, 1)
        start, start_bend = curl(0.66)
        top = press_bridge()
        chest = start[CHEST] + lift * (top[CHEST] - start[CHEST])
        chest += BACK_ROLL(lift) * UP - lift * (0.078 - 0.0302 * lift) * FORWARD
        _, pitch, _ = curl_shape(0.66)
        axis = top[CHEST] - top[PELVIS]
        pitch += (atan2(axis[2], axis[1]) - pitch) * lift
        bend = start_bend * (1 - lift)
        base = chest - 0.52 * np.sinc(bend / (2 * pi)) * sagittal(pitch)
        pose = spine(base, pitch, bend, head_pitch(0.66) - 0.22 * lift)
    else:
        step = t / 0.15 if combined else t
        sweep = sin(pi * step)**2
        if combined and int(step) % 2:
            sweep = -sweep
        pose, bend = side_reach(sweep)
    for sign, side in sides(pose):
        stance(side, [sign * 0.18, 0.08, 0.318], [sign * 0.07, 1, 0.4])
        span = 0.228 + (0.148 if sign * sweep < 0 else 0.0065) * abs(sweep) + 0.074 * lift
        target = np.array([sign * span, 0.062 + 0.027 * lift, 0.318])
        drop = unit(target - side[SHOULDER])
        reach(side, side[SHOULDER] + 0.578 * drop, [sign, 0, 0], drop)
        side[GRIP_AXIS] = UP
    return pose, bend


def raised_leg(side: Points, hip: float, knee: float, point: float = 0.28) -> None:
    side[KNEE] = side[HIP] + 0.43 * sagittal(hip)
    side[ANKLE] = side[KNEE] + 0.43 * sagittal(hip + knee)
    side[TOE] = side[ANKLE] + 0.166 * sagittal(hip + knee - pi / 2 + 0.268 + point)
    side[SHOE_AXIS] = RIGHT


def arms_down(pose: Points) -> None:
    for sign, side in sides(pose):
        reach(side, [sign * 0.282, 0.047, 0.026], [sign, -0.16, 0], PALM)


def rolled_back(roll: float, pitch: float, height: float, shift: float) -> tuple[Points, float]:
    bend = 0.09 + 0.60 * roll
    upper = np.array([0, height, -0.52 - shift])
    base = upper - 0.52 * np.sinc(bend / (2 * pi)) * sagittal(pitch)
    pose = spine(base, pitch, bend, -pi / 2)
    pose[HEAD] = [0, 0.11, -0.733]
    return pose, bend


def rolling_spine(roll: float) -> tuple[Points, float]:
    # Follow the contact rolling up the shirt. A fixed shoulder slides the fabric along the mat.
    pitch = -pi / 2 + 0.044 - 0.315 * roll
    height = 0.125 - 0.0135 * roll + 0.010 * roll**2
    height += 0.00062 * sin(pi * roll)**2 - 0.00097 * sin(2 * pi * roll)
    return rolled_back(roll, pitch, height, 0.0234 * roll)


def roll_up(roll: float) -> tuple[Points, float]:
    pose, bend = rolling_spine(roll)
    for sign, side in sides(pose):
        reach(side, [sign * 0.272, 0.047, 0.006], [sign, -0.14, 0], PALM)
    return pose, bend


def reverse_phases(t: float) -> tuple[float, float]:
    # Knees travel in first. Roll the pelvis up and return it before the legs open.
    fold = ease(t, 0, 0.46) - ease(t, 0.57, 1)
    roll = ease(t, 0.20, 0.48) - ease(t, 0.52, 0.82)
    return fold, roll


def reverse_crunch(t: float) -> tuple[Points, float]:
    fold, roll = reverse_phases(t)
    pose, bend = roll_up(roll)
    for _, side in sides(pose):
        raised_leg(side, 0.17 - 0.86 * fold, 1.27 + 0.06 * fold)
    return pose, bend


def supported_legs(shoulder_lift: float) -> tuple[Points, float]:
    pose, bend = curl(shoulder_lift)
    if shoulder_lift == 0:
        pose[HEAD] = [0, 0.11, -0.733]
    arms_down(pose)
    return pose, bend


def sweep_leg(side: Points, tilt: float, angle: float) -> None:
    # Rotate from the hip, carrying the foot's transverse axis with the leg.
    rotation = Rotation.from_rotvec(angle * sagittal(tilt + pi / 2))
    side[KNEE:TOE + 1] = side[HIP] + rotation.apply(side[KNEE:TOE + 1] - side[HIP])
    side[SHOE_AXIS] = rotation.apply(side[SHOE_AXIS])


def leg_raise(t: float, *, curled: bool) -> tuple[Points, float]:
    pose, bend = supported_legs(0.34 if curled else 0)
    down = ease(t, 0, 0.52) - ease(t, 0.56, 1)
    for sign, side in sides(pose):
        hip = 0.01 + 1.35 * down
        raised_leg(side, hip, 0.085, 0.25)
        sweep_leg(side, hip + 0.043, sign * 0.0535)
    return pose, bend


def single_lower(t: float) -> tuple[Points, float]:
    pose, bend = supported_legs(0)
    down = ease(t, 0, 0.52) - ease(t, 0.56, 1)
    for sign, side in sides(pose):
        raised_leg(side, 0.03 + (1.3 * down if sign > 0 else 0), 0.088)
    return pose, bend


def scissors(t: float, middle: float, amplitude: float, knee: float) -> tuple[Points, float]:
    pose, bend = supported_legs(0.47)
    swing = cos(pi * t)
    for sign, side in sides(pose):
        hip = middle + sign * amplitude * swing
        raised_leg(side, hip, knee, 0.39)
    return pose, bend


def pedal(t: float) -> tuple[Points, float]:
    pose, bend = supported_legs(0)
    for sign, side in sides(pose):
        # Phase lag between hip and knee traces a small oval with the heel.
        thigh = 0.18 + sign * 0.68 * cos(pi * t)
        knee = 1.245 - sign * 0.75 * cos(pi * t + 0.425)
        raised_leg(side, thigh, knee, 0.12)
    return pose, bend


def add_core_floor(library: dict) -> None:
    times = np.linspace(0, 1, 241)
    frames, bends = zip(*(heel_touch(t) for t in times))
    for key in ("heel-tap", "heel-taps"):
        add_clip(library, key, 1.5, frames, (15, 59, 0.2, -0.13, 2.65),
                 ["Feet close to the hips", "Bend through the side", "Reach for one heel", "Come back to centre"],
                 alternating=True, spineBend=bends)
    frames, bends = zip(*(crunch(ease(t, 0, 0.40) - ease(t, 0.52, 1)) for t in times))
    add_clip(library, "crunch", 3.6, frames, (69, 23, 0.26, -0.10, 2.69),
             ["Plant both feet", "Curl up through the ribs", "Keep the neck long", "Unroll with control"],
             spineBend=bends)
    frames, bends = zip(*(crunch(ease(t, 0, 0.22) - ease(t, 0.76, 1)) for t in np.linspace(0, 1, 361)))
    add_clip(library, "crunch-hold", 6, frames, (67, 24, 0.26, -0.10, 2.69),
             ["Bend both knees", "Lift the shoulder blades", "Hold for three counts", "Lower with control"],
             spineBend=bends)
    frames, bends = zip(*(crunch(ease(t, 0, 0.47) - ease(t, 0.52, 1), cross=True) for t in times))
    add_clip(library, "cross-crunch", 2.8, frames, (22, 46, 0.26, -0.10, 2.69),
             ["Bend both knees", "Turn as you curl", "Reach to the far knee", "Return to centre"],
             alternating=True, spineBend=bends)
    frames, bends = zip(*(reverse_crunch(t) for t in times))
    add_clip(library, "reverse-crunch", 3.8, frames, (78, 15, 0.45, -0.12, 2.69),
             ["Start with bent knees", "Draw the knees in", "Roll the hips off the mat", "Set the hips down first"],
             spineBend=bends, headOnMat=True)
    for key, curled in (("leg-raise", False), ("double-leg-raise", True)):
        frames, bends = zip(*(leg_raise(t, curled=curled) for t in times))
        cue = "Keep shoulders up" if curled else "Rest the head down"
        add_clip(library, key, 3.9, frames, (76, 18, 0.49, 0, 3.08),
                 [cue, "Lower both legs", "Keep the back down", "Lift the legs together"],
                 headOnMat=not curled, spineBend=bends)
    frames, bends = zip(*(single_lower(t) for t in times))
    add_clip(library, "single-leg-raise", 2.6, frames, (64, 19, 0.49, 0, 3.08),
             ["Both legs up", "Lower one leg", "Keep the other leg still", "Meet at the top"],
             alternating=True, headOnMat=True, spineBend=bends)
    for key, seconds, middle, amplitude, knee, cue in (
        ("alternating-leg-raise", 1.06, 0.728, 0.514, 0.224, "Raise one as the other lowers"),
        ("flutter-kick", 0.34, 1.235, 0.145, 0.094, "Keep kicks small and quick"),
        ("scissor-kick", 0.82, 0.770, 0.628, 0.077, "Make long scissor kicks"),
    ):
        frames, bends = zip(*(scissors(t, middle, amplitude, knee) for t in times))
        add_clip(library, key, seconds, frames, (63, 17, 0.35, 0, 3.05),
                 ["Lift the shoulders", "Keep both heels clear", cue, "Keep the back down"],
                 alternating=True, spineBend=bends)
    frames, bends = zip(*(pedal(t) for t in times))
    add_clip(library, "bicycle", 1.05, frames, (65, 21, 0.35, 0, 3.05),
             ["Rest head and shoulders", "Draw one knee in", "Reach the other leg out", "Keep the hips level"],
             alternating=True, headOnMat=True, spineBend=bends)
