"""Rebounding jumps with different ground contacts on the way out and back."""

from math import cos, exp, pi, radians, sin
from typing import Literal, NamedTuple

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, ELBOW, FORWARD, GRIP_AXIS, HAND, HIP, RIGHT, SHOE_AXIS, SHOULDER, TOE, UP, WRIST,
    Demo, Points, add_clip, arm, body, ease, joint, sagittal, sides, unit,
)
from locomotion import RATE, Bound, jack_arms
from lower_body import guard
from momentum import Flight, balance_jumps


Stance = tuple[Points, list[list[float]], list[float]]


class Landing(NamedTuple):
    width: float     # forefoot half-spacing in metres
    lean: float      # trunk degrees from vertical
    contact: float   # seconds from first contact to release


class Rebound(NamedTuple):
    start: Landing
    end: Landing
    flight: float
    height: float    # centre of mass at release
    heel: float      # pitch in radians at release
    clearance: float = 0.08

    def support(self, land: Landing, spread_load: float) -> Bound:
        return Bound(land.contact + self.flight, self.flight, self.height, spread_load)


# One stance and grip can change the timing of the whole cycle. In a
# squat jack the deeper plant absorbs the landing for longer than a tap.
JUMPS = {
    "calf": Rebound(Landing(0.122, 6, 0.21), Landing(0.29, 7, 0.30), 0.205, 1.073, 0.46),
    "power": Rebound(Landing(0.105, 4, 0.23), Landing(0.372, 38, 0.61), 0.24, 1.081, 0.50),
    "seal": Rebound(Landing(0.105, 7, 0.25), Landing(0.32, 7, 0.25), 0.235, 1.071, 0.50),
    "fly": Rebound(Landing(0.113, 7, 0.21), Landing(0.301, 6, 0.21), 0.22, 1.068, 0.50),
    "drop": Rebound(Landing(0.106, 7, 0.20), Landing(0.337, 38, 0.72), 0.22, 1.065, 0.49),
    "pop": Rebound(Landing(0.11, 6, 0.22), Landing(0.385, 59.2, 0.77), 0.245, 1.074, 0.56),
    "reach_back": Rebound(Landing(0.11, 6, 0.23), Landing(0.388, 57.4, 0.78), 0.235, 1.065, 0.535),
    "reach_out": Rebound(Landing(0.11, 6, 0.28), Landing(0.388, 58, 0.76), 0.235, 1.072, 0.535),
    "low": Rebound(Landing(0.11, 24, 0.40), Landing(0.335, 34, 0.43), 0.18, 0.947, 0.32, 0.051),
    "in_out": Rebound(Landing(0.128, 23, 0.40), Landing(0.331, 34, 0.52), 0.24, 1.073, 0.58),
    "adductor": Rebound(Landing(0.105, 7, 0.28), Landing(0.34, 29, 0.59), 0.24, 1.07, 0.58),
    "jack": Rebound(Landing(0.21, 30, 0.47), Landing(0.348, 6, 0.25), 0.25, 1.072, 0.55),
    "click": Rebound(Landing(0.324, 34, 0.40), Landing(0.132, 23, 0.40), 0.18, 0.947, 0.32, 0.051),
    "twist": Rebound(Landing(0.293, 32, 0.60), Landing(0.099, 9, 0.22), 0.22, 1.045, 0.54),
    "tuck": Rebound(Landing(0.157, 29, 0.24), Landing(0.157, 29, 0.24), 0.40, 1.069, 0.55, 0.611),
}
Tap = Literal["pop", "reach_out", "reach_back"]


def tap_arms(pose: Points, phase: float, style: Tap) -> None:
    sweep = ease(phase, 0.15, 0.93)
    for sign, side in sides(pose):
        upper = np.array([sign * 0.29, -0.935, 0.205])
        forearm = np.array([-sign * 0.52, 0.63, 0.57])
        if sign > 0:
            # Bring the elbow inside the knee only as the feet open.
            lower = ease(phase, 0.46, 0.84)
            upper = (1 - lower) * upper + lower * np.array([-0.37, -0.94, 0.20])
            forearm = (1 - sweep) * forearm + sweep * np.array([-0.24, -1, -0.08])
            forearm += sin(pi * sweep) * np.array([0.11, -0.21, 0.55])
        elif style == "reach_back":
            back = ease(phase, 0.12, 0.84)
            upper = (1 - back) * upper + back * np.array([-0.54, -0.13, -0.85])
            forearm = (1 - back) * forearm + back * np.array([-0.39, -0.52, -0.78])
            forearm += sin(pi * back) * np.array([-0.67, -0.64, 0.4])
        elif style == "reach_out":
            upper = (1 - sweep) * upper + sweep * np.array([-1, 0.15, -0.05])
            forearm = (1 - sweep) * forearm + sweep * np.array([-1, 0.12, -0.06])
        else:
            upper += sweep * np.array([-0.28, 0.43, 0.49])
            forearm += sweep * np.array([0.37, 0, 0.16])
        arm(side, unit(upper), unit(forearm))


def power_arms(side: Points, sign: int, lift: float) -> None:
    upper = 0.24 + 2.16 * lift
    lower = 0.11 + 2.41 * lift
    arm(side, unit([sign * sin(upper), -cos(upper), 0.03]),
        unit([sign * sin(lower), -cos(lower), 0.32]),
        np.array([sign * cos(lower), sin(lower), 0.23]))


def open_arms(pose: Points, phase: float, seal: bool) -> None:
    spread = sin(pi * phase / 2)**2
    level = -0.03 if seal else -0.116
    for sign, side in sides(pose):
        # The palms meet with the fingers straight ahead and the thumbs up.
        wrist = np.array([sign * (0.0359 - 0.185), level, 0.53])
        elbow = joint(np.zeros(3), wrist, [sign, -0.52, 0.16], 0.30, 0.28)
        upper = unit([sign, level, 0.05])
        lower = unit([sign, -0.01, 0.30])
        arm(side, unit(elbow * (1 - spread) + 0.30 * upper * spread),
            unit((wrist - elbow) * (1 - spread) + 0.28 * lower * spread), UP)
        fingers = unit((1 - spread) * FORWARD + spread * lower)
        side[HAND] = side[WRIST] + 0.07 * fingers
        side[GRIP_AXIS] = unit(UP - fingers[1] * fingers)


def drop_arms(pose: Points, phase: float) -> None:
    lift = ease(phase, 0.03, 0.78)
    for sign, side in sides(pose):
        shoulder = -0.52 + 1.123 * lift
        elbow = -0.36 + 2.793 * lift
        upper = unit([sign * (0.23 - 0.32 * lift), -cos(shoulder), sin(shoulder)])
        lower = unit([sign * (0.14 - 0.387 * lift), -cos(elbow), sin(elbow)])
        arm(side, upper, lower, sagittal(pi / 2 - elbow))


def sweep_arms(pose: Points, swing: float, bias: float) -> None:
    guard(pose)
    for sign, side in sides(pose):
        upper = unit(side[ELBOW] - side[SHOULDER])
        lower = unit(side[WRIST] - side[ELBOW])
        back = unit([sign * 0.315, -1, -0.36 - 0.19 * sign * bias])
        drop = unit([sign * 0.095, -1, 0.21 - 0.36 * sign * bias])
        sweep = swing * (1 - swing) * (1.94 * FORWARD + 0.62 * sign * RIGHT)
        arm(side, unit(upper + swing * (back - upper)), unit(lower + swing * (drop - lower) + sweep))


def hop_arms(pose: Points, phase: float, style: str) -> None:
    if style in ("pop", "reach_back", "reach_out"):
        tap_arms(pose, phase, style)
    elif style in ("seal", "fly"):
        open_arms(pose, phase, style == "seal")
    elif style == "drop":
        drop_arms(pose, phase)
    elif style in ("power", "calf"):
        lift = sin(pi * phase / 2)**2
        for sign, side in sides(pose):
            power_arms(side, sign, lift)
    elif style == "twist":
        sweep_arms(pose, ease(phase, 0.12, 0.895), 1)
    elif style == "click":
        sweep_arms(pose, 0, 0)
    elif style in ("in_out", "adductor"):
        guard(pose, 0.28 * ease(phase, 0.42, 1))
    else:
        for sign, side in sides(pose):
            if style == "tuck":
                arm(side, unit([sign * 0.64, -0.805, 0.50]), unit([-sign * 0.18, 0.32, 1]))
            elif style == "low":
                jack_arms(side, sign, 1 - ease(phase, 0.15, 0.93))
            else:
                jack_arms(side, sign, sin(pi * phase / 2)**2)
                lift = ease(phase, 0.08, 0.60)
                upper = (1 - lift) * unit([sign * 0.31, -0.79, 0.29])
                forearm = (1 - lift) * unit([-sign * 0.55, 0.58, 0.89])
                upper += lift * unit(side[ELBOW] - side[SHOULDER])
                forearm += lift * unit(side[WRIST] - side[ELBOW])
                arm(side, unit(upper), unit(forearm))


def rebound_pose(style: str, frame: int, leave: int, touch: int, half: int) -> Stance:
    jump = JUMPS[style]
    phase = frame / half
    if frame <= touch:
        support = jump.support(jump.start, 0.18)
        height = support.altitude(frame / (RATE * support.period))
    else:
        support = jump.support(jump.end, 0.16)
        height = support.altitude((half - frame) / (RATE * support.period))
    lean = jump.start.lean + (jump.end.lean - jump.start.lean) * ease(phase, 0.42, 1)
    if style == "tuck":
        lean = 10 + 19 * cos(pi * phase)**2
    pose = body([0, 0, 0], sagittal(radians(lean)))
    hop_arms(pose, phase, style)
    # Only rotate and separate the feet after leaving the ground.
    spread = ease(frame, leave, touch)
    width = jump.start.width + (jump.end.width - jump.start.width) * spread
    turn = 0.05 + 1.28 * (width - 0.11)
    roll = ease(frame, 0, leave) - ease(frame, touch, min(half, touch + 33))
    air = (frame - leave) / (touch - leave)
    arc = 4 * air * (1 - air) if 0 < air < 1 else 0
    lift = arc**1.55
    pitch = jump.heel * roll + 0.14 * arc - 0.18 * lift
    forward = 0.16
    if style == "tuck":
        lift = sin(pi * air)**2 if 0 < air < 1 else 0
        pitch = jump.heel * roll - 0.2 * lift
        forward += 0.125 * lift
    return landing_pose(pose, height, width, pitch, turn, lift=jump.clearance * lift,
                        forward=forward, knee_offset=0.012 * spread, yaw=0.548 * spread if style == "twist" else 0)


def landing_pose(pose: Points, height: float, width: float, pitch: float, turn: float, *,
                 lift: float, forward: float, knee_offset: float, yaw: float = 0) -> Stance:
    foot = forefoot(pitch)
    toe_height = 0.036 + lift
    across = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    for sign, side in sides(pose):
        angle = yaw + sign * turn
        side[HIP] = 0.105 * sign * across
        side[TOE] = [0, toe_height, forward] + sign * width * across
        side[ANKLE] = side[TOE] - [sin(angle) * foot[2], foot[1], cos(angle) * foot[2]]
        side[SHOE_AXIS] = [cos(angle), 0, -sin(angle)]
    heel = toe_height - foot[1] - 0.08
    path = [0, height, 0.156 - 0.093 * exp(-heel / 0.007)]
    knee = turn + knee_offset
    guides = [[sin(yaw) + sign * knee * cos(yaw), 0, cos(yaw) - sign * knee * sin(yaw)] for sign in (-1, 1)]
    return pose, guides, path


def add_heel_click(jump: Rebound, cycle: list[Stance]) -> Flight:
    rise, air = 0.22, 0.32
    # Match the depth and force at the low jack's wide stance. The longer
    # impulse from the same squat gives the heels time to meet above the mat.
    low = jump.support(jump.start, 0.18)
    period = 2 * rise + air
    spread = 1 - (1 - low.spread_load) * low.period / jump.start.contact * (2 * rise) / period
    dip = Bound(period, air, 0, spread).altitude(0)
    high = Bound(period, air, low.altitude(0) - dip, spread)
    half = round(RATE * period / 2)
    base = len(cycle) - 1
    for frame in range(1, half + 1):
        t = frame / RATE
        drive = ease(t, 0, rise + 0.048)
        pose = body([0, 0, 0], sagittal(radians(jump.start.lean - 25 * drive)))
        sweep_arms(pose, drive, 0)
        close = ease(t, rise, period / 2)
        # Turn the toes out slightly so the inner heels meet first.
        width = jump.start.width + (0.08135 - jump.start.width) * close
        turn = 0.05 + 1.28 * (jump.start.width - 0.11)
        turn += (0.20 - turn) * close
        frac = max(t - rise, 0) / air
        arc = 4 * frac * (1 - frac)
        pitch = 0.54 * ease(t, 0.026, rise) - 0.178 * close
        cycle.append(landing_pose(pose, high.altitude(t / period), width, pitch, turn,
                                  lift=0.174 * arc**1.55, forward=0.16, knee_offset=0))
    cycle.extend(cycle[base:base + half][::-1])
    leave = base + round(rise * RATE)
    brake = round(0.85 * rise * RATE)
    return Flight(leave, leave + round(air * RATE), brake, brake)


def calf_rise(landing: Points, base: list[float], phase: float) -> tuple[Points, list[float]]:
    rise = ease(phase, 0.23, 0.95)
    pose = landing.copy()
    foot = forefoot(0.58 * rise)
    for _, side in sides(pose):
        across = side[SHOE_AXIS]
        side[ANKLE] = side[TOE] - [-across[2] * foot[2], foot[1], across[0] * foot[2]]
    # Carry the upward acceleration from the landing into the rise.
    height = base[1] + (1.144 - base[1]) * (ease(phase, 0, 0.96) + 9.8 * phase**2 * (1 - phase)**7)
    return pose, [0, height, base[2] + (0.163 - base[2]) * ease(phase, 0, 0.32)]


def add_hops(library: dict, demo: Demo, *, style: str) -> None:
    jump = JUMPS[style]
    leave = round(jump.start.contact * RATE / 2)
    touch = leave + round(jump.flight * RATE)
    half = touch + round(jump.end.contact * RATE / 2)
    pause = round(0.48 * RATE) if style == "calf" else 0
    alternating = style in ("pop", "reach_back", "reach_out", "twist")
    frames = [rebound_pose(style, i, leave, touch, half) for i in range(half + 1)]
    if pause:
        landing, knees, base = frames[-1]
        for i in range(1, pause + 1):
            pose, center = calf_rise(landing, base, i / pause)
            frames.append((pose, knees, center))
    cycle = frames + frames[-2::-1]
    # A deep landing takes longer to absorb rotation than a short hop.
    # Reserve the middle of each stance for the authored squat or tap.
    drive = round(0.85 * leave)
    brake = round(0.85 * (half - touch))
    end = len(cycle) - 1
    flights = [Flight(leave, touch, drive, brake), Flight(end - touch, end - leave, brake, drive)]
    if style == "click":
        flights.append(add_heel_click(jump, cycle))
    duration = (len(cycle) - 1) / RATE
    if demo.seconds != duration:
        raise ValueError(f"The contacts and flights need {duration} seconds")
    poses, poles, path = zip(*cycle, strict=True)
    track = balance_jumps(np.stack(poses), np.array(poles), np.array(path[:-1]), 1 / RATE, flights, alternating=alternating)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 0.97, 0.08, 4), demo.cues,
             stops=demo.stops, surface="floor", relaxedHands=style not in ("seal", "fly"), alternating=alternating)
