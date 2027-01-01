"""Split squats share two fixed contacts. Reverse lunges need a moving rear foot."""

from math import cos, pi, sin
from typing import Literal

from dumbbells import TURN, curl_path
from dynamics import forefoot
from kinematics import (
    RIGHT, SHOE_AXIS, ClipOptions, Demo, Points, add_clip, arm, body, ease,
    sagittal, sample_cycle, sides, stance, unit,
)
from lower_body import guard, rear_lunge
from momentum import center_of_mass
from steps import Step, stride
from upper_body import press_arm, rise_and_fall


def split(depth: float, pitch: float) -> Points:
    # At depth the lead thigh approaches horizontal. Let the rear heel
    # rise around the same forefoot instead of shortening the stance.
    pelvis = [-0.036, 0.855 - 0.336 * depth, -0.322 - 0.048 * depth]
    pose = body(pelvis, sagittal(pitch))
    stance(pose[3:13], [-0.123, 0.08, 0], [-0.048, 0, 1])
    foot = forefoot(0.82 + 0.57 * depth)
    rear = pose[13:23]
    stance(rear, [0.112, 0.036, -0.745] - foot, [-0.04, 0, 1], foot)
    # The foot passes vertical, so a cross with world up would flip the shoe.
    rear[SHOE_AXIS] = RIGHT
    return pose


def curl_arms(pose: Points, lift: float, *, hammer: bool = False, wide: bool = False) -> None:
    # Let the plates clear the knee before rotating the palms upward.
    turn = 0 if hammer else TURN * ease(lift, 0.16, 0.9)
    for sign, side in sides(pose):
        upper, lower, axis = curl_path(sign, lift, turn, 0.21)
        if wide:
            upper = unit(upper + sign * 0.115 * (1 - lift) * RIGHT)
        arm(side, upper, lower, axis)


def planted(t: float, legs: str, arms: str) -> Points:
    lean = 0.246 if legs == "hinged" else 0.102
    depth = rise_and_fall(t, 0.545)
    if legs == "pulse":
        depth = 0.8 + 0.2 * depth
    elif legs == "hold":
        depth = 0.91
    pitch = 0.054 + lean * depth
    pose = split(depth, pitch)
    if arms == "guard":
        guard(pose)
    elif arms == "rack":
        for sign, side in sides(pose):
            press_arm(side, sign, 0, "neutral", pitch)
    elif arms == "two_curls":
        curl_arms(pose, sin(2 * pi * t)**2)
    elif arms == "hammer":
        curl_arms(pose, rise_and_fall(t, 0.47), hammer=True)
    else:
        curl_arms(pose, 0)
    return pose


def stepping(t: float, arms: str) -> Step:
    if arms == "curl_low":
        # Hold the bottom while both elbows bend and straighten.
        phase = min(0.5, t / 0.656) if t < 0.5 else max(0.5, 1 - (1 - t) / 0.656)
        lift = ease(t, 0.307, 0.486) - ease(t, 0.492, 0.697)
    else:
        phase = min(1, t / 0.64)
        lift = ease(t, 0.613, 0.797) - ease(t, 0.797, 1)
    step = rear_lunge(phase, "reverse")
    # Account for the lower arm mass before solving the stepping legs.
    before = center_of_mass(step.pose[None])[0, 1]
    curl_arms(step.pose, lift, wide=True)
    offset = center_of_mass(step.pose[None])[0, 1] - before
    x, y, z = step.support
    return Step(step.pose, (x, y + offset, z), step.knee_bias)


def elevated(depth: float, fold: float, lean: float) -> Points:
    height = 0.917 - 0.423 * depth - 0.092 * fold
    travel = 0.891 - 0.144 * depth - 0.221 * fold
    pose = body([-0.067, height, travel], sagittal(0.083 + lean * depth + 1.20 * fold))
    lead, rear = pose[3:13], pose[13:23]
    stance(lead, [-0.114, 0.08, 1.009], [0.086, 0, 1])
    lead[SHOE_AXIS] = RIGHT

    # Roll the instep over the pad. The last part of the turn moves
    # contact from the toe cap onto the curved upper of the shoe.
    pitch = 2.386 + 0.38 * depth + 0.219 * fold
    turn = pitch - 2.535
    y = 0.09455 * cos(turn) - 0.18426 * sin(turn) + 0.036 * max(turn, 0)**2
    z = 0.09455 * sin(turn) + 0.18426 * cos(turn)
    stance(rear, [0.081, 0.4405 + y, 0.086 + z], [0.062, -1, 0.18], forefoot(pitch))
    rear[SHOE_AXIS] = RIGHT

    # Weights clear the lead knee. On the unloaded hinge both hands
    # reach alongside the standing shin.
    for sign, side in sides(pose):
        upper = sign * (0.16 - 0.19 * fold) - 0.06 * fold
        lower = sign * (0.112 - 0.22 * fold) - 0.127 * fold
        arm(side, unit([upper, -1, -0.05 - 0.099 * fold]), unit([lower, -1, 0.054 - 0.28 * fold]))
    return pose


def add_elevated(library: dict, demo: Demo, *, action: Literal["split", "lean", "hinge"]) -> None:
    lean = {"split": 0.36, "lean": 0.48, "hinge": 0.32}[action]
    equipment: ClipOptions = {"prop": "pair", "pairSize": "regular"}
    if action == "hinge":
        equipment = {"relaxedHands": True}

    def pose(t: float) -> Points:
        if action == "hinge":
            squat = rise_and_fall(min(1, t * 2), 0.56)
            fold = rise_and_fall(max(0, t * 2 - 1), 0.55)
            return elevated(squat, fold, lean)
        return elevated(rise_and_fall(t, 0.545), 0, lean)

    add_clip(library, demo.key, demo.seconds, sample_cycle(pose, demo.seconds),
             (demo.yaw, 6, 0.94, 0.36, 4.2), demo.cues, surface="bench", stops=demo.stops, **equipment)


def add_split(library: dict, demo: Demo, *, legs: str, arms: str) -> None:
    choices = {
        "full": ("rack", "hang", "guard"), "hinged": ("hang",),
        "hold": ("two_curls", "hammer"), "pulse": ("guard",),
        "reverse": ("curl_low", "curl_high"),
    }
    if arms not in choices[legs]:
        raise ValueError(f"Unsupported lunge combination: {legs} / {arms}")
    prop: ClipOptions = {"prop": "pair", "pairSize": "compact"}
    if arms == "guard":
        prop = {"relaxedHands": True}
    if legs == "reverse":
        poses = stride(lambda t: stepping(t, arms), demo.seconds)
    else:
        poses = sample_cycle(lambda t: planted(t, legs, arms), demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 0.91, -0.27, 3.87), demo.cues,
             surface="floor", stops=demo.stops, alternating=legs == "reverse", **prop)
