"""Cyclic ground reactions and fixed foot plants for repeated jumps and steps."""

from math import cos, pi, radians, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from momentum import Flight, balance_jumps
from kinematics import (
    ANKLE, ELBOW, GRIP_AXIS, HAND, SHOE_AXIS, SHOULDER, TOE, UP, WRIST,
    Points, arm, bake, body, ease, sagittal, sides, unit,
)


RATE = 200


class Bound(NamedTuple):
    """One loading phase to the next, in seconds and metres."""
    period: float
    flight: float
    height: float
    spread_load: float = 0

    @property
    def release(self) -> float:
        return (1 - self.flight / self.period) / 2

    def altitude(self, phase: float) -> float:
        # During contact, use a raised cosine of force, zero at both ends.
        # Its impulse over the stance replaces a full step's weight. Between
        # contacts the centre travels at constant horizontal velocity under g.
        g = 9.80665
        ground = self.period - self.flight
        # A second harmonic spreads the impulse over the ground contact
        # without changing its integral or the velocity at takeoff.
        primary = 1 - self.spread_load
        time = min(phase, 1 - phase) * self.period
        if time < ground / 2:
            u = time / ground
            force_integral = primary * (1 - cos(2 * pi * u)) / (2 * pi)**2
            force_integral -= self.spread_load * (1 - cos(4 * pi * u)) / (4 * pi)**2
            dip = ground * (self.flight * (0.125 - u**2 / 2) + self.period * (0.5 * primary / pi**2 - force_integral))
            return self.height - g * dip
        air = time - ground / 2
        return self.height + 0.5 * g * air * (self.flight - air)


def plant(pose: Points, feet: list[tuple[Points, Points, Points]]) -> tuple[Points, Points]:
    for (_, side), (toe, foot, _) in zip(sides(pose), feet, strict=True):
        side[ANKLE] = toe - foot
        side[TOE] = toe
    return pose, np.stack([pole for _, _, pole in feet])


def jack_arms(side: Points, sign: int, lift: float) -> None:
    # Sweep slightly forward of the frontal plane. The elbow flexes as the
    # arm rises so the two hands can pass above the head without crossing.
    def direction(angle: float, forward: float) -> Points:
        return unit([sign * sin(angle), -cos(angle), forward])

    arm = direction(radians(18 + 110 * lift), -0.15 + 0.4 * lift)
    angle = radians(17 + 182 * lift)
    forearm = direction(angle, 0.39 - 0.11 * lift)
    side[ELBOW] = side[SHOULDER] + 0.30 * arm
    side[WRIST] = side[ELBOW] + 0.28 * forearm
    side[HAND] = side[WRIST] + 0.07 * forearm
    back = np.array([sign * cos(angle), sin(angle), 0])
    side[GRIP_AXIS] = sign * (cos(pi * lift) * np.cross(forearm, back) + sin(pi * lift) * back)


def running_arms(side: Points, sign: int, drive: float) -> None:
    angle = -0.22 + 0.37 * drive
    upper = unit([sign * 0.22, -cos(angle), sin(angle)])
    lower = -sagittal(-angle - radians(82 + 12 * drive))
    arm(side, upper, lower)


JACK = Bound(0.50, 0.25, 1.068, spread_load=0.22)
RUN = Bound(0.34, 0.14, 1.105)


def jack_stance(t: float, hop: Bound, *, closed: float = 0.113, up: Points = UP) -> tuple[Points, Points]:
    phase = 2 * min(t, 1 - t)
    spread = ease(phase, hop.release, 1 - hop.release)
    pose = body([0, 0, 0], up)
    roll = radians(21) * (sin(pi * phase)**2 + sin(2 * pi * phase)**2)
    air = (phase - hop.release) / (1 - 2 * hop.release)
    clearance = 0
    if 0 < air < 1:
        clearance = 0.072 * sin(pi * air)**1.85
    feet = []
    for sign in (-1, 1):
        toe = np.array([sign * (closed + (0.364 - closed) * spread), 0.036 + clearance, 0.16])
        feet.append((toe, forefoot(roll), np.array([0.26 * sign, 0, 1])))
    return plant(pose, feet)


def jack(t: float) -> tuple[Points, Points]:
    pose, poles = jack_stance(t, JACK)
    lift = sin(pi * (t - 0.025))**2
    for sign, side in sides(pose):
        jack_arms(side, sign, lift)
    return pose, poles


def high_knee(t: float) -> tuple[Points, Points]:
    pose = body([0, 0, 0], sagittal(0.15))
    feet = []
    for sign, side in sides(pose):
        phase = t if sign < 0 else 1 - t
        u = max(0, phase - RUN.release) / (1 - RUN.release)
        u += 0.10 * u * (1 - u)
        up = u**2 * (3 - 2 * u)
        roll = radians(33 - 17 * up) * ease(phase, 0, 0.43)
        toe = np.array([sign * 0.124, 0.036 + 0.305 * up, 0.16 + 0.186 * up])
        feet.append((toe, forefoot(roll), np.array([0.09 * sign, 0, 1])))
        running_arms(side, sign, -sign * cos(pi * t))
    return plant(pose, feet)


def fit_bounds(poses: Points, poles: Points, hop: Bound, alternating: bool, *,
               pull_z: float = 0) -> Points:
    """Shift pressure out to the forefoot for each takeoff and back as the heel settles."""
    stride = round(hop.period * RATE)
    release = round(hop.release * stride)
    altitude = np.array([hop.altitude(i / stride) for i in range(stride)])
    # Two contacts per cycle. Follow the ball of the shoe as the heel
    # rises. A flat stance can distribute pressure through the midfoot.
    ankle = poses[:-1, [5, 15], 1].min(axis=1)
    forward = poses[0, 6, 2] - 0.004 - 0.090 * np.exp(-(ankle - 0.08) / 0.007)
    if alternating:
        side = np.where(np.arange(stride) < stride / 2, poses[0, 6, 0], poses[-1, 16, 0])
        path = np.column_stack((side, altitude, forward))
    else:
        path = np.column_stack((np.zeros(2 * stride), np.tile(altitude, 2), forward))

    flights = [Flight(start + release, start + stride - release, release, release)
               for start in range(0, len(path), stride)]
    return balance_jumps(poses, poles, path, 1 / RATE, flights, alternating=alternating, pull_z=pull_z)


def add_bounds(library: dict) -> None:
    library["high-knee"]["cues"] = [
        "Drive the knee and opposite arm", "Push off the forefoot", "Switch in the air", "Land under your hips",
    ]
    for key, movement, hop, stops, camera in [
        ("jumping-jack", jack, JACK, [0, 0.25, 0.53, 0.77], [0, 1.024, 0, 3.68]),
        ("high-knee", high_knee, RUN, [0, 0.29, 0.5, 0.75], [0, 0.94, 0.046, 3.48]),
    ]:
        clip = library[key]
        seconds = hop.period if clip["alternating"] else 2 * hop.period
        clip.update(duration=seconds, stops=stops, relaxedHands=True)
        times = np.linspace(0, 1, round(seconds * RATE) + 1)
        poses, poles = zip(*(movement(t) for t in times))
        result = fit_bounds(np.stack(poses), np.stack(poles), hop, clip["alternating"])
        bake(clip, result, camera)
