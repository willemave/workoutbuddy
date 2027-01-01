"""Bent-knee core work. Distinguish the supported feet from the airborne tuck."""

from collections.abc import Sequence
from math import atan2, cos, pi, sin

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from core_floor import curl, curl_shape, head_pitch
from kinematics import (
    GRIP_AXIS, PELVIS, RIGHT, SHOULDER, SHOE_AXIS, Points, add_clip, ease, reach, sagittal, sides, stance, unit,
)
from mobility import spine


def open_knees(
    pose: Points, height: float, distance: float, *, roll: float, spread: float, tilt: float,
) -> None:
    # The inside edges of the soles meet while the knees point out.
    forward = sagittal(pi / 2 - tilt)
    up = sagittal(-tilt)
    gap = 0.08 * cos(roll) + 0.05 * sin(roll)
    for sign, side in sides(pose):
        sole = sign * cos(roll) * RIGHT + sin(roll) * up
        pole = sign * cos(spread) * RIGHT + sin(spread) * up
        stance(side, [sign * gap, height, distance], pole, 0.16 * forward - 0.044 * sole)
        side[SHOE_AXIS] = sin(roll) * RIGHT - sign * cos(roll) * up


def reach_up(pose: Points, angle: float, span: float) -> None:
    for sign, side in sides(pose):
        forward = unit(sagittal(angle) + (span - 0.185) * sign / 0.575 * RIGHT)
        reach(side, side[SHOULDER] + 0.575 * forward, [sign, 0, 0], forward)
        side[GRIP_AXIS] = unit(np.cross(forward, RIGHT))


def plant_feet(pose: Points, distance: float) -> None:
    open_knees(pose, 0.0652, distance, roll=0.26, spread=0.45, tilt=0.12)


def butterfly(lift: float) -> tuple[Points, float]:
    pose, bend = curl(lift)
    plant_feet(pose, 0.51)
    reach_up(pose, 1.38 * lift, 0.105)
    return pose, bend


def frog(lift: float) -> tuple[Points, float]:
    # With both feet up, the load rolls from the shoulder blades to the lumbar spine.
    start = (1 - lift)**4
    height, pitch, bend = curl_shape(lift)
    height -= (0.00085 + 0.039 * lift) * start
    pitch += 0.004 * (1 - lift) + 0.118 * lift * start
    pose = spine(np.array([0, height, 0]), pitch, bend, head_pitch(lift))
    heel = 0.303 + 0.162 * lift
    distance = 0.654 - 0.362 * lift
    tilt = atan2(heel - pose[PELVIS, 1], distance)
    open_knees(pose, height=heel, distance=distance, roll=0.44, spread=0.74, tilt=tilt + 0.10)
    reach_up(pose, -0.21 + 1.2 * lift, 0.105)
    return pose, bend


# Hip height in mm from the skinned seat and back, sampled more densely
# at the transfer from the lower back to the glutes.
SEAT = CubicSpline(
    np.array([0, 13, 20, 25, 27, 29, 32, 34, 39, 46, 48, 51, 53, 55, 60, 67,
              74, 82, 88, 97, 102, 106, 120]) / 240,
    np.array([101.54, 101.54, 101.45, 100.26, 99.50, 98.94, 100.54, 101.85, 103.72, 101.46, 99.87, 98.57,
              100.36, 102.95, 109.68, 117.28, 119.24, 112.62, 103.43, 89.10, 82.95, 80.04, 77.90]) / 1000,
    bc_type="clamped",
)


def situp_phase(times: Points) -> Points:
    rates = [
        0.9323, 0.9251, 0.9236, 0.9395, 0.9913, 1.1021, 1.2957, 1.5888,
        1.9678, 2.3910, 2.6580, 2.7439, 2.5581, 2.5969, 2.1735, 1.8139,
        1.5908, 1.4658, 1.4465, 1.5430, 1.7552, 2.1469, 2.7579, 3.3339,
        3.2655, 3.0882, 2.5626, 1.7562, 1.1945, 0.7990, 0.5145, 0.3233,
        0.2090, 0.1619, 0.1770, 0.2534, 0.3939, 0.5851, 0.7535, 0.8805,
        0.9627, 1.0082, 1.0277, 1.0313, 1.0268, 1.0194, 1.0122, 1.0065,
        1.0025, 1.0002, 0.9991, 0.9987, 0.9988, 0.9991, 0.9995, 0.9998,
    ]
    return rolling_phase(times, rates)


def rolling_phase(times: Points, rates: Sequence[float]) -> Points:
    # Squared path speed, fitted with the whole-body moment constrained to
    # the support polygon. Build elapsed time by integrating the inverse speed.
    phase = np.linspace(0, 0.5, 2401)
    speed = np.sqrt(CubicSpline(np.linspace(0, 0.5, len(rates)), rates, bc_type="clamped")(phase))
    elapsed = cumulative_trapezoid(1 / speed, phase, initial=0)
    progress = CubicSpline(0.5 * elapsed / elapsed[-1], phase)
    return progress(np.minimum(times, 1 - times))


def roll(t: float, *, rise: float = 0, shift: float = 0) -> tuple[Points, float]:
    round_back = ease(t, 0.073, 0.238)
    rotate = ease(t, 0.13, 0.49)
    bend = 0.09 + 1.27 * round_back - 0.98 * rotate + 0.30 * round_back * (1 - round_back)
    tilt = 0.044 + 0.456 * round_back + 1.166 * rotate
    pelvis = np.array([0, SEAT(t) + rise, 0.094 * (tilt - bend / 2) + shift])
    pitch = tilt - pi / 2
    gaze = pitch - 0.14 + 0.94 * round_back - 0.68 * rotate
    return spine(pelvis, pitch, bend, gaze), bend


def situp(t: float, *, drop: float = 0.61, span: float = 0.133) -> tuple[Points, float]:
    pose, bend = roll(t)
    swing = 1 - max(0, 1 - (t / 0.31)**2)**3
    plant_feet(pose, 0.665)
    reach_up(pose, -1.648 + 3.197 * swing + drop * ease(t, 0.13, 0.49), span)
    return pose, bend


def add_situps(library: dict) -> None:
    frames, bends = zip(*(situp(t) for t in situp_phase(np.linspace(0, 1, 481))))
    add_clip(library, "butterfly-sit-up", 4.27, frames, (60, 26, 0.41, -0.17, 3.77),
             ["Bring the soles together", "Curl up as you reach", "Sit tall and reach forward", "Roll back down"],
             spineBend=bends, matOffset=-0.16)
    for key, move, cue in [
        ("butterfly-crunch", butterfly, "Reach toward the feet"),
        ("frog-crunch", frog, "Reach between the knees"),
    ]:
        frames, bends = zip(*(move(ease(t, 0, 0.43) - ease(t, 0.54, 1)) for t in np.linspace(0, 1, 241)))
        add_clip(library, key, 3.6, frames, (36, 36, 0.4, -0.03, 2.82),
                 ["Open both knees", "Curl the shoulders up", cue, "Lower with control"], spineBend=bends)
