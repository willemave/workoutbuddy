"""Standing leg sweeps and squat kicks with a supported weight transfer."""

from math import cos, pi, sin
from typing import Literal

import numpy as np

from kinematics import (
    FORWARD, HIP, RIGHT, SHOE_AXIS, UP, Demo, Points, add_clip, arm, ease, sagittal, sides, unit,
)
from lower_body import chest_hold, guard
from mobility import hands_at_ears, spine
from momentum import ROOT
from standing_targets import WIDTH, Lift, cycle, swing_foot, torso
from steps import foot

Kick = Literal["sweep", "rainbow", "weight", "prisoner", "low", "reach", "front",
               "side", "side_out", "touch", "kick"]


def reach_from_guard(pose: Points, action: Kick, lift: float) -> None:
    for sign, side in sides(pose):
        if action == "touch":
            # Rotate the opposite shoulder to meet the raised shoe.
            if sign < 0:
                upper, lower, elbow, hand = pi - 2.22, pi - 1.78, -0.19, -0.48
            else:
                upper, lower, elbow, hand = pi - 3.74, pi - 3.42, 0.22, 0.26
        elif action == "reach":
            upper, lower, elbow, hand = 2.80, 3.456, 0.17, 0.11
        else:
            upper, lower, elbow, hand = -0.41, -0.25, 0.339, 0.268
        angle = 0.46 + (upper - 0.46) * lift
        bend = 2.51 + (lower - 2.51) * lift
        out = 0.339 + (elbow - 0.339) * lift + 0.26 * sin(pi * lift)
        inward = -0.642 + (hand + 0.642) * lift
        arm(side, unit([sign * out, -cos(angle), sin(angle)]),
            unit([sign * inward, -cos(bend), sin(bend)]), -sign * RIGHT if action == "touch" else None)


def upper_body(action: Kick, depth: float, lift: float, turn: float) -> Points:
    if action == "touch":
        pose = (spine(np.zeros(3), 0.056 + 0.654 * depth, 0, 0.056 + 0.405 * depth)
                if depth else torso("touch", "kick", lift))
        reach_from_guard(pose, action, lift)
        return pose

    pitch = 0.054 + 0.654 * depth - (0.04 if action == "weight" else 0.148) * lift
    gaze = 0.62 * pitch
    pose = spine(np.zeros(3), pitch, 0, gaze)
    match action:
        case "sweep":
            angle = 0.19 + 0.51 * lift
            lower = 1.1 + 0.51 * lift
            for sign, side in sides(pose):
                arm(side, unit([sign * sin(angle), -cos(angle), 0.16 + 0.09 * sign * turn]),
                    unit([sign * (-0.36 + 0.55 * lift), -cos(lower), sin(lower)]))
        case "prisoner":
            hands_at_ears(pose, RIGHT, sagittal(gaze), 0, 0.27 * FORWARD - 0.29 * UP, FORWARD)
        case "weight":
            chest_hold(pose)
        case "kick" | "reach":
            reach_from_guard(pose, action, lift)
        case "side" | "side_out":
            guard(pose)
            # Tilt away from the lifted leg. Let the pelvis turn less than the shoulders.
            angle = (0.198 if action == "side" else 0.402) * lift
            pose[ROOT] = pose[ROOT] @ np.array([[cos(angle), sin(angle), 0], [-sin(angle), cos(angle), 0], [0, 0, 1]])
            for sign, side in sides(pose):
                side[HIP] = sign * 0.105 * (cos(0.25 * lift) * RIGHT + sin(0.25 * lift) * UP)
        case "low" | "front" | "rainbow":
            guard(pose)
        case _:
            raise ValueError(f"Unknown standing kick {action!r}")
    return pose


def kick_step(t: float, action: Kick) -> Lift:
    standing = action == "sweep"
    clock = (t + 0.5) % 1 if action == "front" else t
    kick = clock if standing else 2 * clock - 1
    phase = min(kick, 1 - kick)
    depth = 0 if standing else ease(clock, 0, 0.226) - ease(clock, 0.226, 0.49)
    lift = 0.5 - 0.5 * cos(pi * (phase - 0.096) / 0.404) if phase > 0.096 else 0
    turn = 0.0
    if action in ("sweep", "rainbow", "weight"):
        turn = (-0.45 + 1.23 * ease(kick, 0.335, 0.674)) * ease(phase, 0.12, 0.34)
    elif action == "reach":
        turn = -0.37 * lift
    pose = upper_body(action, depth, lift, turn)

    width = WIDTH if standing else 0.188
    bias = 0.12 if standing else 0.22
    foot(pose[3:13], -width)
    pose[3 + SHOE_AXIS] = RIGHT
    forward = sin(turn) * RIGHT + cos(turn) * FORWARD
    down = -UP
    hip = 0.26 + (0.735 if action == "low" else 1.527) * lift
    bend = 0.52 - 0.25 * lift
    point = 0.10 * lift
    if action == "touch":
        hip, bend, point = 0.26 + 1.44 * lift, 0.52 - 0.22 * lift, 0.06 * lift
    elif action in ("side", "side_out"):
        long_leg = action == "side"
        roll = (0.95 if long_leg else 1.27) * ease(phase, 0.153, 0.481)
        down = sin(roll) * RIGHT - cos(roll) * UP
        hip = 0.26 - 0.105 * lift
        bend = 0.52 + (0.52 if long_leg else 0.845) * sin(pi * lift) - (0.28 if long_leg else 0.31) * lift
        # Flex the ankle while the knee bends so the toe clears the floor first.
        point = -0.135 * lift - 0.115 * sin(pi * lift)

    free = ease(phase, 0.116, 0.257)
    clearance = 0.044 * sin(pi * ease(phase, 0.076, 0.345))
    pole = swing_foot(pose[13:23], down, forward, hip, bend, point, free, clearance, width=width, bias=bias)
    poles = np.stack([FORWARD - bias * RIGHT, pole])
    shift = ease(phase, 0, 0.096) if standing else ease(clock, 0.364, 0.549) - ease(clock, 0.952, 1)
    height = (0.902 if standing else 0.884) - 0.348 * depth + 0.012 * lift
    return Lift(pose, poles, np.array([0, free]), (-width * shift, height, 0.066 + 0.02 * lift))


def add_squat_kick(library: dict, demo: Demo, *, action: Kick) -> None:
    times = np.linspace(0, 1, round(144 * demo.seconds), endpoint=False)
    alternating = action not in ("rainbow", "prisoner")
    loaded = action == "weight"
    track = cycle([kick_step(t, action) for t in times], demo.seconds, alternating,
                  hand_load=0.10 if loaded else 0)
    if loaded:
        track[:, 23] = track[:, [10, 20]].mean(axis=1)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 6, 1.0, 0.12, 3.95), demo.cues,
             stops=demo.stops, alternating=alternating, surface="mat" if action in ("rainbow", "side") else "floor",
             prop="shared" if loaded else "none", relaxedHands=action not in ("weight", "prisoner"))
