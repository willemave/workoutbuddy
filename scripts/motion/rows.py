"""Rows. Keep the ribcage steady as the shoulder blades retract."""

from math import cos, pi, sin

import numpy as np

from bench import draw_elbow, prone
from kinematics import (
    GRIP_AXIS, KNEE, RIGHT, SHOULDER,
    Points, add_clip, arm, bake, ease, reach, sagittal, sample_cycle, sides, unit,
)
from squats import planted


def pull(t: float) -> float:
    return ease(t, 0.012, 0.42) - ease(t, 0.47, 0.99)


def row(t: float, key: str) -> Points:
    wide = key == "rear-delt-row"
    narrow = key == "close-grip-dumbbell-row"
    single = key == "kettlebell-row"
    pitch = 1.315 if wide else 1.018
    pose = planted(0.799, 0.192 if wide else 0.212, pitch, 0.158, 0.116, 0.17)
    for sign, side in sides(pose):
        if single and sign < 0:
            # The unloaded hand braces against the front of the thigh.
            reach(side, side[KNEE] + [-0.01, 0.148, 0.005], [sign, 0, 0.19], unit([-0.055, -0.69, 0.72]))
            side[GRIP_AXIS] = RIGHT
            continue
        if key == "alternating-dumbbell-row":
            # The prescribed sequence ends with a bilateral pull.
            start = 0 if sign > 0 else 1
            lift = pull(3 * t - start) + pull(3 * t - 2)
        else:
            lift = pull(t)
        side[SHOULDER] += 0.018 * (lift - 0.5) * sagittal(pitch - pi / 2)
        if wide:
            angle = 0.072 + lift * 1.523
            upper = [sin(angle) * sign, -cos(angle), -0.019 - 0.25 * lift]
            lower = [sign * (0.078 - 0.182 * lift), -1, 0.06 - 0.071 * lift]
        else:
            angle = 0.082 + 1.789 * lift
            flare = 0.329 if single else 0.31
            spread = 0.17 - 0.03 * lift if narrow or single else 0.145 - 0.035 * lift
            upper = [sign * (0.193 if narrow else flare), -cos(angle), -sin(angle)]
            lower = [spread * sign, -1, 0.18 + 0.052 * lift]
        forearm = unit(lower)
        arm(side, unit(upper), forearm)
        if single:
            side[GRIP_AXIS] = -sign * RIGHT
        elif wide:
            side[GRIP_AXIS] = -sign * unit(RIGHT - forearm * forearm[0])
        else:
            side[GRIP_AXIS] = unit([0, 0, 1] - forearm * forearm[2])
    return pose


def add_rows(library: dict) -> None:
    poses = [prone(pull(t), draw_elbow, alternating=True) for t in np.linspace(0, 1, 409)]
    add_clip(library, "dumbbell-row", 3.4, poses,
             (16, 5, 0.70, 0.04, 3.28),
             ["Chest against the pad", "Draw one elbow back", "Pull toward your ribs", "Lower and switch"],
             stops=[0, 0.24, 0.48, 0.74], prop="pair", surface="incline", alternating=True)
    library["alternating-dumbbell-row"].update(
        alternating=False, azimuth=42, elevation=5, stops=[0, 0.143, 0.48, 0.81],
        cues=["Hold a steady hinge", "Pull one elbow back", "Switch arms", "Row both together"],
    )
    library["bent-over-row"].update(azimuth=43, elevation=6,
        cues=["Hold the hinge", "Pull elbows back", "Row toward ribs", "Lower with control"])
    library["close-grip-dumbbell-row"].update(azimuth=35, elevation=6)
    library["rear-delt-row"].update(azimuth=7)
    for key in ("alternating-dumbbell-row", "bent-over-row", "close-grip-dumbbell-row", "rear-delt-row", "kettlebell-row"):
        clip = library[key]
        pulls = 3 if key == "alternating-dumbbell-row" else 1
        seconds = 2.71 * pulls
        clip.update(duration=seconds)
        camera = [0, 0.58, 0.09, 3.18] if key == "rear-delt-row" else [0, 0.67, 0.13, 3.18]
        bake(clip, sample_cycle(lambda t: row(t, key), seconds), camera)
