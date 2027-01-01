"""Dumbbell presses, flies and triceps work on the mat or bench."""

from math import asin, cos, pi, sin, sqrt, tan
from typing import Literal, get_args

from core_floor import curl, raised_leg
from glute_bridges import press_bridge
from hollow import from_rest
from kinematics import (
    FORWARD, GRIP_AXIS, RIGHT, SHOULDER, UP, ClipOptions, Demo, Points,
    add_clip, arm, ease, reach, sagittal, sample_cycle, sides, unit,
)
from mobility import feet_planted_on_mat, supine
from upper_body import bench_support, rise_and_fall

Action = Literal["lift", "bridge_triceps", "bridge_fly", "close", "tuck", "static", "triceps", "single",
                 "fly_triceps", "eccentric", "fly", "alternate", "hug", "narrow", "change", "pulses",
                 "reverse", "angled", "hollow", "turn_press", "fly_close", "bench_series", "long_fly",
                 "pause", "bench_press", "bench_fly", "floor_pair", "empty_bridge", "cycle", "pedal"]
BENCH = ("bench_series", "pause", "bench_press", "bench_fly")
PAIRS: dict[Action, tuple[str, str]] = {
    "fly_triceps": ("fly", "triceps"), "bridge_fly": ("tuck", "fly"), "change": ("wide", "narrow"),
    "turn_press": ("turn", "wide"), "fly_close": ("fly", "close"), "floor_pair": ("fly", "narrow"),
}
# From the shoulder to where the inside edges of the two regular hex heads meet.
OFFSET = 0.185 - 0.0811
START = -0.106
FOREARM = asin((-OFFSET - 0.30 * sin(START)) / 0.35)
HOLLOW = 0.49
CYCLE_LIFT = 0.62


def extend_elbow(side: Points, outside: Points, depth: float, angle: float) -> None:
    upper = cos(START) * sagittal(angle) + sin(START) * outside
    lean = FOREARM * (1 - depth) + 0.061 * depth
    lower = cos(lean) * sagittal(angle - 2.21 * depth) + sin(lean) * outside
    arm(side, upper, lower)


def press(side: Points, sign: int, path: str, depth: float, t: float,
          sweep: float, pad: float = 0) -> None:
    outside = sign * RIGHT
    if path in ("triceps", "bridge_triceps", "angled"):
        extend_elbow(side, outside, depth, -0.19 if path == "angled" else 0)
        return

    # In the eccentric fly, clear the floor as the elbows tuck in for the press.
    flare = float(path in ("fly", "hug", "hollow", "long_fly", "bench_fly"))
    if path == "eccentric":
        flare = 1 - ease(t, 0.54, 0.76)
    # With less elbow bend the hex heads reach the floor before the elbows.
    elbow = 0.065 if path == "long_fly" else 0.045
    bottom = pi / 2 + asin((side[SHOULDER, 1] - pad - elbow) / 0.30)
    if path == "bench_fly":
        bottom = pi / 2
    elif path == "hollow":
        bottom = 1.675
    elif path == "close":
        # The joined bells must stop at chest height on the raised torso.
        bottom = 1.292
    angle = depth * bottom - 0.219 * sin(pi * flare)
    narrow = path in ("narrow", "close", "pulses", "eccentric")
    fixed = path in ("single", "static", "alternate", "reverse")
    yaw = 0.16 if narrow or path == "tuck" else {"wide": 1.132, "reverse": 0.312, "turn": 0.312}.get(path, 0.624)
    start = 0.06 if fixed else START

    def humerus(plane: float) -> Points:
        direction = sin(plane) * outside + cos(plane) * FORWARD
        return unit(cos(angle) * UP + sin(angle) * direction + tan(start) * (1 - depth) * outside)

    upper = humerus(yaw + (pi / 2 - sweep - yaw) * flare)
    inward = 0.0 if fixed else sin(FOREARM) * (1 - depth)
    if narrow:
        inward = (-OFFSET - 0.30 * sign * humerus(yaw)[0]) / 0.35
    lower = inward * outside + sqrt(1 - inward**2) * UP
    if flare:
        fold = {"hug": 1.055, "long_fly": 0.385}.get(path, 0.49)
        bend = angle + FOREARM * (1 - depth) - fold * depth
        plane = cos(sweep * depth) * outside + sin(sweep * depth) * FORWARD
        lower = unit((1 - flare) * lower + flare * (cos(bend) * UP + sin(bend) * plane))
    twist = {"wide": 1.312, "turn": -1.39}.get(path, 0.0) * depth
    if fixed:
        twist = -1.42 if path == "reverse" else 1.312
    arm(side, upper, lower, -cos(twist) * FORWARD - sin(twist) * outside)


def support(action: Action, lift: float) -> Points:
    if action in BENCH:
        return bench_support()
    if action in ("turn_press", "fly_close"):
        return press_bridge(half_width=0.163)
    if action == "empty_bridge":
        return press_bridge(lift, half_width=0.135)
    if action in ("lift", "bridge_triceps"):
        return press_bridge(lift)
    if action == "bridge_fly":
        # The single weight travels outside the shoulder. Broaden the base first.
        return press_bridge(half_width=0.261)
    if action in ("close", "tuck", "static"):
        return press_bridge(feet_z=0.334 if action == "tuck" else 0.346)
    if action == "hollow":
        pose, _ = curl(HOLLOW)
        for _, side in sides(pose):
            raised_leg(side, 1.215, 0.115)
        return pose
    return feet_planted_on_mat()


def arm_path(action: Action, sign: int, t: float, depth: float) -> tuple[str, float]:
    if action == "bench_series":
        # Hold one weight overhead through each press, then open both arms for the fly.
        if t >= 0.62:
            return "fly", rise_and_fall((t - 0.62) / 0.38, 0.53)
        working = 1 if t < 0.31 else -1
        return "wide", rise_and_fall((t % 0.31) / 0.31, 0.53) if sign == working else 0
    if sign < 0 and action in ("alternate", "static"):
        return action, 0
    if action in PAIRS:
        return PAIRS[action][int(t >= 0.5)], rise_and_fall(2 * t % 1, 0.53)
    if action == "lift":
        return action, 1 - depth
    if action == "empty_bridge":
        return "single", 1 - depth
    if action == "pulses":
        return action, 0.72 + 0.28 * depth
    if action == "eccentric":
        return action, ease(t, 0, 0.54) - ease(t, 0.76, 1)
    return action, depth


def free_arm(side: Points) -> None:
    reach(side, [-0.302, 0.0307, 0.015], [-1, -0.32, 0], FORWARD)
    side[GRIP_AXIS] = -RIGHT


def bench_press(side: Points, sign: int, depth: float, *, tucked: bool) -> None:
    yaw = 0.36 if tucked else 0.865
    outside = sign * RIGHT
    angle = depth * 1.832
    upper = cos(angle) * UP + sin(angle) * (sin(yaw) * outside + cos(yaw) * FORWARD)
    inward = (0.035 if tucked else 0.043) * (1 - depth)
    arm(side, unit(upper - inward * outside), unit(UP - inward * outside - depth * 0.209 * FORWARD),
        -outside - (1.12 if tucked else 0.28) * FORWARD)


def bicycle_press(t: float, *, continuous: bool) -> Points:
    pose = from_rest(CYCLE_LIFT)[0] if continuous else supine(-0.03055)
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.019
        if continuous:
            # Offset the knee and hip phases so each heel traces an oval.
            drive = sign * sin(2 * pi * t)
            hip = 0.473 - 0.81 * drive
            knee = 1.02 + 0.935 * sign * sin(2 * pi * t + 0.118)
            depth = 0.5 - 0.5 * drive
        else:
            # Return both knees to tabletop and both weights to chest height between sides.
            working = 1 if t < 0.5 else -1
            drive = rise_and_fall(2 * t % 1, 0.49)
            leg = drive if sign != working else 0
            hip, knee = 0.03 + 1.231 * leg, 1.477 - 1.333 * leg
            depth = 1 - drive if sign == working else 1
        raised_leg(side, hip, knee, 0.21)
        # Keep the elbows close enough to balance on the lower back with both feet raised.
        angle = 1.715 * depth
        outside = sign * RIGHT
        upper = cos(angle) * UP + sin(angle) * unit(FORWARD + 0.28 * outside) + 0.054 * (1 - depth) * outside
        arm(side, unit(upper), UP, -FORWARD)
    return pose


def floor_pose(t: float, action: Action) -> Points:
    if action in ("cycle", "pedal"):
        return bicycle_press(t, continuous=action == "cycle")
    lift = rise_and_fall(t, 0.55)
    pose = support(action, lift)
    pad = 0.4405 if action in BENCH else 0
    sweep = {"bridge_fly": 0.60, "fly_close": 0.725, "bench_fly": 0.2}.get(action, 0.16)
    for sign, side in sides(pose):
        # Set both shoulders against the supported chest, including on single-arm reaches.
        side[SHOULDER, 1] += 0.035 if action == "bridge_fly" else 0.027
        if sign < 0 and action in ("bridge_fly", "single"):
            free_arm(side)
        elif action in ("pause", "bench_press"):
            pause = action == "pause"
            depth = ease(t, 0, 0.58) - ease(t, 0.72, 1) if pause else lift
            bench_press(side, sign, depth, tucked=pause)
        else:
            path, depth = arm_path(action, sign, t, lift)
            press(side, sign, path, depth, t, sweep, pad)
    return pose


def add_mat_press(library: dict, demo: Demo, *, action: Action) -> None:
    if action not in get_args(Action):
        raise ValueError(f"Unknown dumbbell mat action {action}")
    poses = sample_cycle(lambda t: floor_pose(t, action), demo.seconds)
    options: ClipOptions = {"headOnMat": action not in ("hollow", "cycle") and action not in BENCH}
    view = (demo.yaw, 27, 0.29, -0.085, 3.25)
    if action in BENCH:
        options["surface"] = "bench"
        view = (demo.yaw, 18, 0.54, -0.18, 3.5) if action == "bench_series" else (demo.yaw, 21, 0.625, -0.17, 3.36)
    elif action == "hollow":
        options["spineBend"] = [curl(HOLLOW)[1]] * len(poses)
    elif action == "cycle":
        options["spineBend"] = [from_rest(CYCLE_LIFT)[1]] * len(poses)
    if action == "empty_bridge":
        options["relaxedHands"] = True
    else:
        options["prop"] = "single" if action in ("bridge_fly", "single") else "pair"
        options["pairSize"] = "regular"
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops,
             alternating=action == "alternate", **options)
