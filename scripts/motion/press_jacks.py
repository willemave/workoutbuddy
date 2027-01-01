"""Loaded jacks. Keep the combined body and implement in free fall between contacts."""

from math import cos, exp, pi, radians, sin
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from arm_lifts import hold_short_bar
from dynamics import forefoot
from hops import Landing, Rebound, Stance, landing_pose
from kinematics import (
    ANKLE, FORWARD, HIP, RIGHT, SHOE_AXIS, TOE, UP, Demo, Points, add_clip, body, ease, reflect,
    sagittal, sides, unit,
)
from locomotion import RATE, Bound
from medicine_ball import press
from momentum import Flight, JumpLoad, balance_jumps
from upper_body import press_arm

Press = Literal["jack", "pair", "punch"]
Drop = Literal["ball", "squat", "slam", "touch", "finish"]
Action = Literal[Press, "ball", "squat", "slam", "touch", "twist", "reverse"]
SEQUENCES: dict[Action, tuple[Press | Drop, ...]] = {
    "jack": ("jack",), "pair": ("pair",), "punch": ("jack", "punch"),
    "twist": ("jack", "jack"), "reverse": ("jack", "jack"),
    "ball": ("ball",), "squat": ("squat",), "slam": ("slam",), "touch": ("touch", "finish"),
}
DROPS: dict[Drop, Rebound] = {
    "ball": Rebound(Landing(0.139, 8, 0.24), Landing(0.349, 33, 0.72), 0.20, 1.143, 0.47, 0.065),
    "squat": Rebound(Landing(0.137, 8, 0.24), Landing(0.394, 53, 0.88), 0.21, 1.134, 0.52, 0.075),
    "slam": Rebound(Landing(0.143, 9, 0.24), Landing(0.369, 47, 0.70), 0.20, 1.116, 0.52, 0.065),
    "touch": Rebound(Landing(0.153, 8, 0.32), Landing(0.379, 54, 0.86), 0.20, 1.066, 0.53, 0.067),
    "finish": Rebound(Landing(0.153, 8, 0.32), Landing(0.317, 6, 0.32), 0.20, 1.143, 0.53, 0.067),
}


def overhead(pose: Points, rise: float) -> None:
    hold_short_bar(pose, 2.305 - 2.21 * rise, 0.367 - 0.346 * rise + 0.124 * sin(pi * rise))


def press_pose(style: Press, hop: Bound, i: int, turn: float = 0) -> Stance:
    count = round(RATE * hop.period)
    leave = round(count * hop.release)
    touch = count - leave
    air = (i - leave) / (touch - leave)
    arc = sin(pi * air)**2 if 0 < air < 1 else 0
    pivot = sin(pi * turn)**2
    heel = ease(turn, 0, 0.341) - ease(turn, 0.66, 1)
    swivel = ease(turn, 0.112, 0.467) - ease(turn, 0.533, 0.887)
    spread = ease(i, leave + 2, touch - 2)
    rise = 0.5 - 0.5 * cos(pi * i / count)
    lean = 0.121 - 0.016 * rise
    pose = body([0, 0, 0], sagittal(lean))
    if style == "pair":
        for sign, side in sides(pose):
            press_arm(side, sign, rise, "forward", lean)
    elif style == "punch":
        hold_short_bar(pose, 2.305 - 0.7 * rise, 0.367 + 1.167 * rise)
    else:
        overhead(pose, rise)
    if turn:
        upper = [1, 2, 7, 8, 9, 10, 12, 17, 18, 19, 20, 22, 23]
        pose[upper] = Rotation.from_rotvec(1.194 * pivot * UP).apply(pose[upper])
    guides = []
    for sign, side in sides(pose):
        side[HIP] = 0.105 * sign * (cos(0.39 * swivel) * RIGHT - sin(0.39 * swivel) * FORWARD)
        pitch = 0.457 * ease(min(i, count - i), 17, leave) - 0.116 * arc
        yaw = sign * (0.042 + 0.114 * spread)
        if sign < 0:
            yaw += 0.522 * swivel
            pitch += 0.542 * heel
        sole = forefoot(pitch)
        vector = np.array([sin(yaw) * sole[2], sole[1], cos(yaw) * sole[2]])
        side[SHOE_AXIS] = cos(yaw) * RIGHT - sin(yaw) * FORWARD
        side[TOE] = [(0.18 + 0.12 * spread) * sign, 0.036 + 0.057 * arc**0.83, 0.16]
        side[ANKLE] = side[TOE] - vector
        guides.append(unit(vector).tolist())
    # Transfer pressure forward before the rear heel lifts for the turn.
    lift = min(pose[5, 1], pose[15, 1]) - 0.08
    pressure = 0.155 - 0.16 * exp(-lift / 0.0045) + 0.048 * ease(heel, 0, 0.11) + 0.035 * heel
    return pose, guides, [0.029 * pivot + 0.055 * heel, hop.altitude(i / count) + 0.012 * pivot, pressure]


def drop_pose(style: Drop, i: int, leave: int, touch: int, half: int) -> Stance:
    jump = DROPS[style]
    linked = style in ("touch", "finish")
    if i <= touch:
        height = jump.support(jump.start, 0.68 if linked else 0.61).altitude(i / (touch + leave))
        if linked and i < leave:
            # The second jump leaves the ground higher. Blend only during
            # double support, with zero velocity, acceleration and jerk at lift-off.
            other = DROPS["finish" if style == "touch" else "touch"]
            u = 0.5 * (1 - i / leave)
            height += (other.height - jump.height) * u**4 * (35 - 84 * u + 70 * u**2 - 20 * u**3)
    else:
        spread_load = {"touch": 0.1265, "finish": 0.714}.get(style, 0.18)
        height = jump.support(jump.end, spread_load).altitude((half - i) / (2 * half - touch - leave))
    t = i / half
    depth = ease(t, 0.36 if linked else 0.41, 1)
    lean = jump.start.lean + (jump.end.lean - jump.start.lean) * depth
    pose = body([0, 0, 0], sagittal(radians(lean)))
    if style == "finish":
        overhead(pose, 0.5 - 0.5 * cos(pi * t))
    elif style == "touch":
        reach = ease(t, 0.205, 0.985)
        hold_short_bar(pose, 2.305 + 0.82 * reach, 0.367 + 2.655 * reach)
    elif style == "ball":
        press(pose, 1 - ease(t, 0.116, 0.79))
    else:
        hold_short_bar(pose, 0.10 + 2.92 * ease(t, 0.03, 0.964), 0.032 + 2.868 * ease(t, 0.154, 0.986))
    spread = ease(i, leave + 2, touch - 2)
    width = jump.start.width + (jump.end.width - jump.start.width) * spread
    air = (i - leave) / (touch - leave)
    arc = sin(pi * air)**2 if 0 < air < 1 else 0
    roll = ease(i, leave - (16 if linked else 13), leave) - ease(i, touch, touch + (22 if linked else 27))
    toe_out = {"touch": 0.393, "finish": 0.125}.get(style, 0.325)
    knee_offset = 0.02 * spread + (0.044 * depth if style == "touch" else 0)
    stance, guides, level = landing_pose(
        pose, height, width, jump.heel * roll - 0.113 * arc, 0.052 + toe_out * spread,
        lift=jump.clearance * arc**0.8, forward=0.16, knee_offset=knee_offset,
    )
    level[2] = 0.155 - 0.161 * exp(-(stance[5, 1] - 0.08) / 0.0028)
    return stance, guides, level


def add_press_jack(library: dict, demo: Demo, *, action: Action) -> None:
    frames: list[Stance] = []
    flights = []
    hop = Bound(0.52, 0.20, 1.106 if action == "punch" else 1.143, 0.714)
    for style in SEQUENCES[action]:
        if style in ("jack", "pair", "punch"):
            half = round(RATE * hop.period)
            leave = round(half * hop.release)
            touch = half - leave
            outward = [press_pose(style, hop, i) for i in range(half + 1)]
        else:
            jump = DROPS[style]
            leave = round(RATE * jump.start.contact / 2)
            touch = leave + round(RATE * jump.flight)
            half = touch + round(RATE * jump.end.contact / 2)
            outward = [drop_pose(style, i, leave, touch, half) for i in range(half + 1)]
        drive, brake = round(0.85 * leave), round(0.85 * (half - touch))
        offset = len(frames)
        frames.extend(outward + outward[-2:0:-1])
        end = len(frames)
        flights.extend((Flight(offset + leave, offset + touch, drive, brake),
                        Flight(end - touch, end - leave, brake, drive)))
    turning = action in ("twist", "reverse")
    total = round(demo.seconds * RATE)
    if turning:
        count = total - len(frames)
        if count <= 0:
            raise ValueError("Leave time for the pivot after two presses")
        frames.extend(press_pose("jack", hop, 0, i / count) for i in range(count))
    if len(frames) != total:
        raise ValueError(f"The contacts and flights need {len(frames) / RATE} seconds")
    poses, guides, path = zip(*frames, strict=True)
    load = JumpLoad(0.09, (10, 20)) if action == "pair" else JumpLoad(0.09)
    motion = balance_jumps(np.stack(poses + poses[:1]), np.stack(guides + guides[:1]), np.stack(path),
                           1 / RATE, flights, alternating=turning, load=load)
    if action == "reverse":
        motion = reflect(motion)
    view = (demo.yaw, 7, 1.075, 0.054, 4.32)
    if action == "pair":
        add_clip(library, demo.key, demo.seconds, motion, view, demo.cues, stops=demo.stops,
                 prop="pair", pairSize="compact", surface="floor")
    else:
        add_clip(library, demo.key, demo.seconds, motion, view, demo.cues, stops=demo.stops,
                 prop="medicineBall" if action == "ball" else "shortBar", surface="floor", alternating=turning)
