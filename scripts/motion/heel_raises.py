"""Balance both heels over stationary shoe contacts."""

from math import cos

import numpy as np

from dynamics import forefoot
from kinematics import FORWARD, Points, add_clip, arm, body, ease, sagittal, sides, stance, unit
from momentum import center_of_mass, horizontal_center


def heel_pose(roll: float, lean: float) -> Points:
    sole = forefoot(roll)
    ankle = [0, 0.036, 0.16] - sole
    # Keep the knee slightly soft without using a squat to raise the load.
    length = 2 * 0.43 * cos(0.059)
    pose = body(ankle + length * sagittal(lean), sagittal(lean * 0.36))
    for sign, side in sides(pose):
        stance(side, ankle + [sign * 0.105, 0, 0], FORWARD, sole)
        arm(side, unit([sign * 0.183, -1, -0.023]), unit([sign * 0.102, -1, 0.098]))
    return pose


def balance_heels(angle: Points, pressure: Points, seconds: float) -> Points:
    lean = np.full_like(angle, 0.1)
    for _ in range(16):
        poses = np.stack([heel_pose(a, b) for a, b in zip(angle, lean, strict=True)])
        center = center_of_mass(poses)
        path = center.copy()
        path[:, 2] = pressure
        target = horizontal_center(path, seconds / len(angle), poses)[:, 1]
        error = target - center[:, 2]
        if np.max(np.abs(error)) < 1e-7:
            return np.concatenate([poses, poses[:1]])
        # Rotate the whole leg about the ankle. The centre travels about
        # 90 cm per radian with the arms hanging down.
        lean += error / 0.90
    raise ValueError("Cannot balance the heel raise")


def add_heel_raises(library: dict) -> None:
    seconds = 3.76
    times = np.linspace(0, 1, round(144 * seconds), endpoint=False)
    transfer = np.array([ease(t, 0, 0.235) - ease(t, 0.765, 1) for t in times])
    rise = np.array([ease(t, 0.214, 0.478) - ease(t, 0.522, 0.786) for t in times])
    poses = balance_heels(0.64 * rise, 0.061 + 0.101 * transfer, seconds)
    add_clip(library, "calf-raise", seconds, poses, (65, 7, 0.91, 0.10, 3.92),
             ["Stand tall", "Load the balls of both feet", "Pause with both heels up", "Lower without bouncing"],
             surface="floor", prop="pair")

    seconds = 0.748
    times = np.linspace(0, 1, round(144 * seconds), endpoint=False)
    angle = 0.024 + 0.34 * np.sin(np.pi * times)**2
    poses = balance_heels(angle, np.full_like(angle, 0.162), seconds)
    add_clip(library, "calf-bounce", seconds, poses, (123, 6, 0.93, 0.10, 3.92),
             ["Lift the heels slightly", "Spring from both ankles", "Keep the forefeet down", "Return softly"],
             surface="floor", prop="pair", pairSize="compact")
