"""Stepping lunges with full-foot support, direction changes and linked hinges."""

from collections.abc import Callable
from math import cos, sin
from typing import Literal

from dynamics import ankle_offset, forefoot
from kinematics import ANKLE, HEAD, RIGHT, SHOE_AXIS, TOE, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit
from locomotion import running_arms
from lower_body import guard, hinge
from momentum import center_of_mass
from steps import StraightStep, foot, straight_steps

Arms = Literal["guard", "run", "reach", "sprint", "low", "fold"]


def torso(pitch: float, style: Arms, back: float, height: float) -> tuple[Points, float]:
    # Correct the prescribed centre height for the mass of the swinging arms.
    if style in ("low", "fold"):
        pitch += 0.012
    pose = body([0, 0, 0], sagittal(pitch))
    guard(pose)
    before = center_of_mass(pose[None])[0, 1]
    for sign, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
        if style == "run":
            running_arms(side, sign, sign * 1.54 * back)
        elif style == "reach":
            angle = 0.081 + 1.48 * back
            arm(side, unit([0.241 * sign, -cos(angle), sin(angle)]),
                unit([0.02 * sign, -cos(angle + 0.18), sin(angle + 0.18)]))
        elif style == "sprint":
            running_arms(side, sign, sign * 1.68 * back - 0.6 * back)
        elif style == "low":
            arm(side, unit([sign * 0.30, -1, 0.16 + sign * 0.12 * back]),
                unit([sign * 0.046, -1, 0.32 + sign * 0.14 * back]))
        elif style == "fold":
            bend = 2.11 * back
            arm(side, unit([0.30 * sign, -1, 0.16 + 0.36 * back]),
                unit([sign * (0.046 - 0.52 * back), -cos(bend) + 0.32 * sin(bend), sin(bend) + 0.32 * cos(bend)]))
    return pose, height + center_of_mass(pose[None])[0, 1] - before


def forward(t: float, style: Arms) -> StraightStep:
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.087)
    step = ease(phase, 0.133, 0.318)
    air = ease(phase, 0.079, 0.174) - ease(phase, 0.24, 0.331)
    heel = ease(phase, 0.146, 0.39)
    lower = ease(phase, 0.117, 0.435)
    pose, height = torso(0.032 + 0.145 * lower, style, -step, 1.032 - 0.355 * lower)
    foot(pose[3:13], -0.115, roll=1.31 * heel)

    # Plant the heel first and let the ball settle before full weight transfer.
    push = ease(phase, 0.094, 0.152) - ease(phase, 0.153, 0.239)
    land = ease(phase, 0.2, 0.303) - ease(phase, 0.329, 0.372)
    angle = 0.395 * push - 0.115 * land
    lift, roll = ankle_offset(angle)
    lead = pose[13:23]
    lead[ANKLE] = [0.115, lift + 0.084 * air, 0.827 * step + roll]
    lead[TOE] = lead[ANKLE] + forefoot(angle)

    share = 0.778 * ease(phase, 0.332, 0.373)
    rear = 0.025 + 0.143 * ease(phase, 0.076, 0.161)
    return pose, (-0.115 * shift + 0.23 * share, height, rear + (0.911 - rear) * share)


def backwards(t: float, style: Arms, depth: float = 0.355) -> StraightStep:
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.098)
    step = ease(phase, 0.128, 0.313)
    air = ease(phase, 0.098, 0.197) - ease(phase, 0.228, 0.342)
    share = 0.347 * ease(phase, 0.343, 0.397)
    lower = ease(phase, 0.117, 0.452)
    pitch = 0.032 + 0.23 * lower + 0.40 * (step - lower)
    pose, height = torso(pitch, style, step, 1.032 - depth * lower)
    foot(pose[3:13], -0.115)
    foot(pose[13:23], 0.115, 0.084 * air, 0.16 - 0.91 * step, 1.28 * step)
    return pose, (-0.115 * shift + 0.23 * share, height, 0.025 - 0.014 * shift - 0.761 * share)


def pendulum(t: float, mode: Literal["reset", "flow", "knee"]) -> StraightStep:
    local = (t * 2) % 1
    phase = min(local, 1 - local)
    style = "run" if mode == "flow" else "guard"
    pose, support = forward(local, style) if t < 0.5 else backwards(local, style, 0.328)
    if mode == "reset" or phase >= 0.232:
        return pose, support

    # Pass the same foot through centre without taking weight on it.
    _, height, z = support
    travel = 1 - ease(phase, 0, 0.232)
    direction = 1 if t < 0.5 else -1
    rise = 0.391 if mode == "knee" else 0.056
    sweep = 0.262 if mode == "knee" else direction * 1.061 * phase
    pose[[15, 16]] += [-0.055 * travel, rise * travel, sweep * travel]
    height += (0.112 * rise - 0.005) * travel
    if t >= 0.5:
        z += 0.014 * ease(phase, 0, 0.098) * travel
    return pose, (-0.115, height, z)


def with_hinge(t: float, *, front: bool) -> StraightStep:
    if t < 0.5:
        return forward(t * 2, "low") if front else backwards(t * 2, "fold")
    local = 2 * t - 1
    pose, (x, height, z), _ = hinge(local, deadlift=True)
    # Match the wider lunge stance, then shift onto the supporting foot.
    shift = ease(min(local, 1 - local), 0, 0.12)
    for sign, side in sides(pose):
        side[[ANKLE, TOE], 0] += sign * 0.007
        side[SHOE_AXIS] = RIGHT
    if shift < 1:
        _, start = torso(0.032, "low", 0, 1.032)
        height += (1 - shift) * (start - 1.022)
    return pose, (x - 0.007 * shift, height, 0.025 + (z - 0.025) * shift)


def heel_lift(t: float) -> StraightStep:
    rise = ease(min(t, 1 - t), 0.028, 0.473)
    pose, height = torso(0.177, "guard", 0, 0.696 + 0.017 * rise)
    foot(pose[3:13], -0.115, roll=1.31)
    foot(pose[13:23], 0.115, z=1.027, roll=0.533 * rise)
    # Keep pressure on the line between the two forefeet throughout the hold.
    share = (0.693 - 0.16) / 0.867
    return pose, (-0.115 + 0.23 * share, height, 0.693)


def low_step(t: float, *, tap: bool) -> StraightStep:
    phase = min(t, 1 - t)
    shift = 1 if tap else ease(phase, 0, 0.127)
    back = ease(phase, 0.152, 0.419)
    rise = ease(phase, 0.117, 0.25) - ease(phase, 0.293, 0.449)
    load = ease(phase, 0.449, 0.5)
    drop = ease(phase, 0.104, 0.48)
    if tap:
        pose, height = torso(0.272 + 0.721 * drop, "guard", back, 1.013 - 0.215 * drop)
    else:
        pose, height = torso(0.44 + 0.39 * drop, "sprint", back, 0.974 - 0.136 * drop)
    foot(pose[3:13], -0.115)
    foot(pose[13:23], 0.115, 0.069 * rise, 0.16 - 0.847 * back, 1.19 * back)
    return pose, (-0.115 * shift + 0.012 * load, height, 0.047 - 0.059 * load)


def staggered(t: float, style: Arms) -> StraightStep:
    if t < 0.5:
        return backwards(2 * t, style, 0.337)
    phase = min(2 * t - 1, 2 - 2 * t)
    shift = ease(phase, 0, 0.102)
    back = ease(phase, 0.138, 0.254)
    air = ease(phase, 0.102, 0.178) - ease(phase, 0.204, 0.291)
    load = ease(phase, 0.292, 0.371)
    lower = ease(phase, 0.206, 0.479)
    pose, height = torso(0.032 + 0.673 * lower, style, back, 1.032 - 0.266 * lower)
    foot(pose[3:13], -0.115)
    foot(pose[13:23], 0.115, 0.052 * air, 0.16 - 0.287 * back, 0.628 * back)
    return pose, (-0.115 * shift + 0.056 * load, height, 0.025 - 0.037 * load)


def add_lunge(library: dict, demo: Demo, *, action: str) -> None:
    steps: dict[str, tuple[Callable[[float], StraightStep], bool]] = {
        "forward": (lambda t: forward(t, "guard"), True),
        "low_arms": (lambda t: forward(t, "low"), True),
        "rear": (lambda t: backwards(t, "low"), True),
        "reach": (lambda t: backwards(t, "reach", 0.32), True),
        "switch": (lambda t: backwards(t, "run", 0.328), True),
        "step_back": (lambda t: low_step(t, tap=False), True),
        "tap": (lambda t: low_step(t, tap=True), False),
        "through": (lambda t: pendulum(t, "flow"), False),
        "reset": (lambda t: pendulum(t, "reset"), False),
        "knee": (lambda t: pendulum(t, "knee"), False),
        "rear_hinge": (lambda t: with_hinge(t, front=False), False),
        "front_hinge": (lambda t: with_hinge(t, front=True), False),
        "heel": (heel_lift, False),
        "stagger_guard": (lambda t: staggered(t, "guard"), False),
        "stagger_low": (lambda t: staggered(t, "low"), False),
    }
    motion, alternating = steps[action]
    track = straight_steps(motion, demo.seconds, alternating=alternating)
    # Include both ends of the stride without panning as the athlete lunges.
    shoe_z = track[:, [5, 6, 15, 16], 2]
    z = (shoe_z.min() + shoe_z.max()) / 2
    height = 0.5 * (track[:, HEAD, 1].max() + 0.13)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, height, z, 4), demo.cues,
             stops=demo.stops, surface="floor", alternating=alternating, relaxedHands=True)
