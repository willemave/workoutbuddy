"""Crawl with the body balanced between opposite hand and forefoot contacts."""

from math import pi
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import FORWARD, RIGHT, UP, Demo, Points, add_clip, body, ease, sagittal
from momentum import center_of_mass, horizontal_center, plant_knees
from planks import bear

Action = Literal["crawl", "walk", "side"]
STEPS: dict[Action, tuple[int, float]] = {"crawl": (4, 0.140), "walk": (6, 0.104), "side": (4, 0.155)}
TORSO = [0, 1, 2, 3, 7, 13, 17]


def travel(count: int, steps: int, stride: float, lateral: bool) -> tuple[Points, Points, Points]:
    # Each column follows a diagonal pair. Reverse the same steps at the far end.
    frames = np.arange(count)
    clock = np.minimum(frames, count - frames) * (2 * steps / count)
    offset = np.zeros((count, 2))
    lift = np.zeros_like(offset)
    load = np.full(count, 0.5)

    def ramp(index: int, start: float, end: float) -> Points:
        return np.array([ease(t, start, end) for t in clock - index])

    for i in range(steps):
        # In forward travel the trailing foot passes the lead one, except at the ends.
        pair = i % 2
        span = stride if lateral or i in (0, steps - 1) else 2 * stride
        offset[:, pair] += span * ramp(i, 0.185, 0.815)
        lift[:, pair] += ramp(i, 0.091, 0.43) - ramp(i, 0.57, 0.909)
        transfer = ramp(i, 0 if i == 0 else -0.08, 0.08) - ramp(i, 0.92, 1 if i == steps - 1 else 1.08)
        load += (pair - 0.5) * transfer
    return offset - offset.max() / 2, lift, load


def balance(poses: Points, pressure: Points, step: float) -> Points:
    # Seed the trunk just behind the estimated centre of mass. Refit the limbs as
    # the accelerating hand and foot shift the pressure needed at the ground.
    pressure[:, 1] = 0.443
    initial = horizontal_center(pressure, step)
    poses[:, TORSO, 0] += initial[:, 0, None]
    poses[:, TORSO, 2] += initial[:, 1, None] - 0.200
    for _ in range(20):
        plant_knees(poses, np.array([0, -1, 1.4]))
        shoulders = poses[:, [7, 17]]
        arms = poses[:, [9, 19]] - shoulders
        length = np.linalg.norm(arms, axis=2, keepdims=True)
        if length.max() > 0.58:
            raise ValueError("Crawl step exceeds arm reach")
        axis = arms / length
        poles = np.array([[-0.36, 0, -1], [0.36, 0, -1]])
        bend = poles - axis * (poles * axis).sum(axis=2, keepdims=True)
        along = (length**2 + 0.30**2 - 0.28**2) / (2 * length)
        radius = np.sqrt(0.30**2 - along**2)
        poses[:, [8, 18]] = shoulders + along * axis + radius * bend / np.linalg.norm(bend, axis=2, keepdims=True)

        center = center_of_mass(poses)
        pressure[:, 1] = center[:, 1]
        shift = horizontal_center(pressure, step, poses) - center[:, [0, 2]]
        if np.max(np.abs(shift)) < 1e-8:
            return np.vstack([poses, poses[:1]])
        poses[:, TORSO, 0] += shift[:, 0, None]
        poses[:, TORSO, 2] += shift[:, 1, None]
    raise ValueError("Cannot balance the crawl between hand and foot")


def move_pairs(start: Points, offset: Points, lift: Points, load: Points, step: float, *,
               lateral: bool, pitch: float, hand_share: float) -> Points:
    direction = RIGHT if lateral else FORWARD
    poses = np.repeat(start[None], len(load), axis=0)
    poses[:, TORSO, 1] += 0.003 * lift.sum(axis=1)[:, None]
    angle = 0.052 * (lift[:, 0] - lift[:, 1]) if lateral else 0.66 * (offset[:, 0] - offset[:, 1])
    sweep = np.sin(angle)[:, None] * (UP if lateral else FORWARD)
    across = np.cos(angle)[:, None] * RIGHT
    for pair, sign in enumerate((-1, 1)):
        foot, hand = 10 * pair, 10 * (1 - pair)
        delta = offset[:, pair, None] * direction + 0.045 * lift[:, pair, None] * UP
        poses[:, 3 + foot] = poses[:, 0] + sign * 0.105 * (across - sweep)
        poses[:, 7 + hand] = poses[:, 1] - sign * 0.185 * (across + sweep)
        poses[:, 6 + foot] += delta
        poses[:, 5 + foot] = poses[:, 6 + foot] - forefoot(pitch)
        poses[:, 11 + foot] = RIGHT
        poses[:, 9 + hand] += delta
        palm_pitch = 1.743 + 0.132 * lift[:, pair, None]
        palm = np.cos(palm_pitch) * UP + np.sin(palm_pitch) * FORWARD
        poses[:, 10 + hand] = poses[:, 9 + hand] + 0.07 * palm
        poses[:, 12 + hand] = sign * RIGHT

    # Pressure runs along the remaining palm-to-toe diagonal while one pair swings.
    palms = poses[:, [9, 19]] + 0.065 * FORWARD
    toes = poses[:, [16, 6]] + 0.048 * FORWARD
    supports = hand_share * palms + (1 - hand_share) * toes
    pressure = supports[:, 0] * (1 - load[:, None]) + supports[:, 1] * load[:, None]
    return balance(poses, pressure, step)


def crawl(seconds: float, action: Action) -> Points:
    count = round(seconds * 144)
    lateral = action == "side"
    offset, lift, load = travel(count, *STEPS[action], lateral)
    start = bear()
    start[TORSO] = body([0, 0.538, 0], sagittal(pi / 2 - 0.097))[TORSO]
    start[[6, 16], 0] += [-0.046, 0.046]
    start[[6, 16], 1] += 0.0003
    return move_pairs(start, offset, lift, load, seconds / count, lateral=lateral, pitch=1.38, hand_share=0.64)


def add_crawl(library: dict, demo: Demo, *, action: Action) -> None:
    surface = "floor" if action == "side" else "mat"
    add_clip(library, demo.key, demo.seconds, crawl(demo.seconds, action), (demo.yaw, 16, 0.39, 0.1, 3.73),
             demo.cues, stops=demo.stops, surface=surface)
