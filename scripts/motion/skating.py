"""Single-leg bounds with the free foot tucked behind the stance leg."""

from math import cos, exp, pi, radians, sin
from typing import NamedTuple

import numpy as np

from dynamics import forefoot
from hops import hop_arms
from kinematics import (
    CHEST, ELBOW, FORWARD, RIGHT, SHOE_AXIS, SHOULDER, WRIST, Demo, Points, add_clip, arm, bake, body,
    ease, sagittal, sides, unit,
)
from locomotion import RATE, Bound, fit_bounds, plant
from lower_body import guard
from momentum import Flight, balance_jumps
from wide_stance import clasp


class Skate(NamedTuple):
    hop: Bound
    half_width: float
    behind: float
    crossover: float
    clearance: float
    pitch: float
    lean: float
    twist: float


SKATES = {
    "skater": Skate(Bound(0.70, 0.22, 1.01, 0.30), 0.425, 0.36, 0.17, 0.07, 0.34, 0.18, 0.36),
    "speed": Skate(Bound(0.72, 0.22, 0.999, 0.38), 0.416, 0.326, 0.16, 0.105, 0.645, 0.201, 0.489),
    "jump": Skate(Bound(0.68, 0.24, 1.009, 0.18), 0.448, 0.39, 0.125, 0.12, 0.393, 0.23, 0.34),
    "hop": Skate(Bound(0.59, 0.17, 1, 0.24), 0.365, 0.35, 0.112, 0.09, 0.37, 0.145, 0.16),
    "lunge": Skate(Bound(0.72, 0.16, 1.024, 0.18), 0.396, 0.369, -0.023, 0, 0.440, 0.097, 0.24),
}


def skater_foot(side: Points, sign: int, phase: float, style: Skate) -> tuple[Points, Points, Points]:
    # The lunge rests the back toe briefly. Other bounds roll the trailing
    # shoe with the bent knee and keep it off the ground.
    tap = style.clearance == 0
    u = max(0, phase - style.hop.release) / (1 - style.hop.release)
    if tap:
        u = min(u / 0.895, 1)
    follow = ease(u + 0.4 * u * (1 - u), 0, 1)
    lift = 0.14 * sin(pi * u)**2 + style.clearance * follow
    across = style.half_width - (2 * style.half_width + style.crossover) * follow
    toe = np.array([sign * across, 0.036 + lift, 0.16 - style.behind * follow * (2 - follow)])
    sole = forefoot(radians(32 * ease(phase, 0, 0.50) + (32 if tap else 18) * follow))
    turn = -sign * ease(u, 0.20, 0.80)
    toe_out = 0.398
    trailing_yaw = 0.18 if tap else -0.56
    yaw = sign * toe_out + (toe_out - trailing_yaw) * turn
    tilt = 0 if tap else 1.17 * turn
    foot = np.array([sin(yaw) * sole[2], sole[1], cos(yaw) * sole[2]])
    right = cos(yaw) * RIGHT - sin(yaw) * FORWARD
    side[SHOE_AXIS] = cos(tilt) * right + sin(tilt) * unit(np.cross(foot, right))
    # Align the knee with the planted shoe until it is free to cross behind.
    free = ease(u, 0, 0.41)
    outward = 0.32 + (0.06 if tap else 0.54) * follow
    pole = (1 - free) * unit(foot) + free * np.array([sign * outward, 0, 1])
    return toe, foot, pole


def swing_arm(side: Points, sign: int, drive: float, action: str) -> None:
    if action == "speed":
        swing = 0.661 * drive - 0.50
        upper = unit([sign * (0.448 - 0.26 * drive), -cos(swing), sin(swing)])
        reach = drive * (0.6 + 0.32 * drive)
        forearm = unit([-sign * reach, 0.32 - 0.13 * drive - 1.013 * drive**2, 0.73 + 0.02 * drive - 0.51 * drive**2])
    elif action == "jump":
        swing = 0.84 * drive - 0.31
        upper = unit([sign * (0.78 - 0.56 * drive), -cos(swing), sin(swing)])
        forearm = unit([-sign * (0.86 * drive - 0.24), 0.27 + 0.36 * drive - 0.08 * drive**2,
                        0.96 + 0.06 * drive - 0.45 * drive**2])
    else:
        swing = 0.70 * drive - 0.22
        upper = unit([sign * (0.25 - 0.15 * drive), -cos(swing), sin(swing)])
        reach = drive * (0.65 + 0.35 * drive)
        forearm = unit([-sign * reach, 0.18 + 0.16 * drive - 0.30 * drive**2, 1 + 0.18 * drive - 0.36 * drive**2])
    arm(side, upper, forearm)


def skate(action: str) -> Points:
    style = SKATES[action]
    frames = []
    poles = []
    for t in np.linspace(0, 1, round(style.hop.period * RATE) + 1):
        transfer = cos(pi * t)
        pitch = 0.18 + style.pitch * transfer**2
        up = unit(sagittal(pitch) - style.lean * transfer * RIGHT)
        pose = body([0, 0, 0], up)
        across = unit(np.cross(up, FORWARD - style.twist * transfer * RIGHT))
        feet = []
        for sign, side in sides(pose):
            feet.append(skater_foot(side, sign, t if sign < 0 else 1 - t, style))
            side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        if action == "hop":
            clasp(pose)
        elif action == "lunge":
            guard(pose, 0.074)
        else:
            for sign, side in sides(pose):
                swing_arm(side, sign, sign * transfer, action)
        stance, knees = plant(pose, feet)
        frames.append(stance)
        poles.append(knees)
    return fit_bounds(np.stack(frames), np.stack(poles), style.hop, True)


class Landing(NamedTuple):
    center: float
    support: int  # -1 or 1 for a single leg, 0 for both

    def toe_x(self, sign: int) -> float:
        if not self.support:
            return self.center + sign * 0.133
        return self.center if self.support == sign else self.center + sign * 0.162


# Land on one foot halfway across, then both feet. The return lands on the
# opposite foot at the origin, ready to repeat the sequence in the mirror.
HALF = Bound(0.64, 0.24, 1, 0.425)
TUCK_PATH = (
    (Landing(0.335, 1), HALF, 0.128),
    (Landing(0.67, 0), HALF, 0.128),
    (Landing(0.67, 0), Bound(0.74, 0.38, 1, 0.635), 0.596),
    (Landing(0, 1), Bound(0.66, 0.30, 1, 0.72), 0.205),
)


def tuck_arms(pose: Points, phase: float, lean: float, lift: float) -> None:
    hop_arms(pose, phase, "tuck")
    for sign, side in sides(pose):
        upper = side[ELBOW] - side[SHOULDER] + np.array([sign * 0.09, 0.062, 0.04]) * lift
        forearm = side[WRIST] - side[ELBOW]
        swing_arm(side, sign, -sign * lean, "skater")
        blend = abs(lean)
        arm(side, unit((1 - blend) * upper + blend * (side[ELBOW] - side[SHOULDER])),
            unit((1 - blend) * forearm + blend * (side[WRIST] - side[ELBOW])))


def lateral_tuck() -> Points:
    start = Landing(0, -1)
    frames, poles, pressure, flights = [], [], [], []
    for end, hop, height in TUCK_PATH:
        tuck = start == end
        count = round(hop.period * RATE)
        leave = round(hop.release * count)
        touch = count - leave
        flights.append(Flight(len(frames) + leave, len(frames) + touch, 31, 31))
        # Match the height of the centre of mass across unequal bounds.
        base = 0.838 - hop.altitude(0)
        for i in range(count + int(end.center == 0)):
            phase = i / count
            lean = start.support + (end.support - start.support) * ease(i, leave - 27, touch + 27)
            air = (i - leave) / (touch - leave)
            arc = sin(pi * air)**2 if 0 < air < 1 else 0
            travel = ease(i, leave + 3, touch - 3)
            roll = ease(min(i, count - i), 0, leave)
            pitch = 0.685 - (0.625 if tuck else 0.53) * sin(pi * phase)**2
            pose = body([0, 0, 0], unit(sagittal(pitch) + 0.167 * lean * RIGHT))
            tuck_arms(pose, phase, lean, arc if tuck else 0)
            feet = []
            for sign, side in sides(pose):
                free = (1 - travel) * (start.support == -sign) + travel * (end.support == -sign)
                x = start.toe_x(sign) + (end.toe_x(sign) - start.toe_x(sign)) * travel
                z = 0.16 - 0.249 * free + (0.085 * arc if tuck else 0)
                rise = 0.091 * free + height * arc**0.86
                angle = 0.588 * roll + (1 - 0.66 * roll) * 0.975 * free - (0.19 if tuck else 0.128) * arc
                yaw = sign * (0.172 - 0.11 * free)
                sole = forefoot(angle)
                vector = np.array([sin(yaw) * sole[2], sole[1], cos(yaw) * sole[2]])
                side[SHOE_AXIS] = cos(yaw) * RIGHT - sin(yaw) * FORWARD
                feet.append((np.array([x, 0.036 + rise, z]), vector, unit(vector)))
            frame, knees = plant(pose, feet)
            frames.append(frame)
            poles.append(knees)
            # Load the outer foot to push back from the two-foot landing.
            lateral = start.center + (end.center - start.center) * travel
            if tuck:
                lateral += 0.045 * ease(i, leave, touch)
            elif end.center == 0:
                lateral += 0.045 * (1 - travel)
            heel = min(frame[5, 1], frame[15, 1]) - 0.08
            pressure.append([lateral, base + hop.altitude(phase), 0.156 - 0.113 * exp(-heel / 0.007)])
        start = end
    return balance_jumps(np.stack(frames), np.stack(poles), np.array(pressure[:-1]), 1 / RATE, flights,
                         alternating=True)


def refine_skater(library: dict) -> None:
    clip = library["skater"]
    clip.update(duration=SKATES["skater"].hop.period, azimuth=0, stops=[0, 0.33, 0.67, 0.93], relaxedHands=True)
    bake(clip, skate("skater"), [0, 0.85, 0, 3.52])


def add_skate(library: dict, demo: Demo, *, action: str) -> None:
    if action == "tuck":
        poses = lateral_tuck()
        if len(poses) - 1 != round(demo.seconds * RATE):
            raise ValueError("The tuck needs two bounds, a jump and a return")
        add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 7, 1.0, 0.05, 4.1), demo.cues,
                 stops=demo.stops, surface="floor", relaxedHands=True, alternating=True)
        return
    if demo.seconds != SKATES[action].hop.period:
        raise ValueError("The skater's launch and landing must fill one transfer")
    add_clip(library, demo.key, demo.seconds, skate(action), (demo.yaw, 9, 0.9, 0, 3.98), demo.cues,
             stops=demo.stops, surface="floor", relaxedHands=True, alternating=True)
