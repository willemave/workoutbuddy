"""Resisted knee openings with a short loop around the legs."""

from collections.abc import Callable
from math import cos, pi, sin

from core_floor import raised_leg, supported_legs, sweep_leg
from kinematics import (
    ANKLE, GRIP_AXIS, HIP, KNEE, RIGHT, SHOE_AXIS, ClipOptions, Demo, Points, add_clip, ease,
    joint, reach, sample_cycle, sides, stance,
)
from kneeling import extend, hydrant, lateral_pose, supported
from lower_body import guard
from mobility import bridge_palms, clamshell, rolling_back
from planks import bear
from seated_rises import pose_at
from situps import open_knees
from upper_body import rise_and_fall


def clam(t: float) -> Points:
    pose = clamshell(t)
    bottom = pose[3:13]
    bottom[KNEE] = joint(bottom[HIP], bottom[ANKLE], [-1, 0.009, 0], 0.43, 0.43)
    upper = pose[13:23]
    reach(upper, [-0.236, 0.047, -0.356], [-0.86, 0.25, 0.86], [-0.042, -0.012, -0.056])
    upper[GRIP_AXIS] = [0.8, 0, -0.6]
    return pose


def bridge(t: float, *, pulse: bool) -> Points:
    if pulse:
        lift = 0.687 + 0.248 * rise_and_fall(t, 0.45)
        spread = 0.09
    else:
        lift = ease(t, 0, 0.289) - ease(t, 0.68, 1)
        spread = 0.025 + 0.239 * (ease(t, 0.215, 0.462) - ease(t, 0.506, 0.749))
    pose = rolling_back(-0.029 + 0.506 * lift)
    bridge_palms(pose)
    for sign, side in sides(pose):
        stance(side, [sign * 0.134, 0.08, 0.354], [sign * spread, 1, 0.32])
        side[SHOE_AXIS] = RIGHT
    return pose


def frog(t: float) -> Points:
    lift = rise_and_fall(t, 0.477)
    pose = rolling_back(-0.029 + 0.469 * lift)
    bridge_palms(pose)
    open_knees(pose, 0.0652, 0.338, roll=0.26, spread=1.01, tilt=0.12)
    return pose


def kick(t: float) -> Points:
    lift = ease(t, 0.085, 0.451) - ease(t, 0.56, 0.915)
    leave = ease(t, 0, 0.189) - ease(t, 0.811, 1)
    pose = supported(forearms=True, phase=t)
    extend(pose[13:23], 1.48 * lift, pi / 2 + 0.093 + 0.137 * leave - 1.599 * lift, 0.46 + 0.612 * lift)
    return pose


def circles(t: float) -> Points:
    angle = 2 * pi * (ease(t, 0.10, 0.499) - ease(t, 0.501, 0.90))
    rise = ease(t, 0.034, 0.19) - ease(t, 0.81, 0.966)
    roll = 0.379 * rise + 0.215 * (1 - cos(angle))
    swing = -0.27 * sin(angle) - 0.073 * rise
    return lateral_pose(t, roll, swing, pi / 2 + 0.093 + 0.19 * rise, 0.46)


def seated(t: float) -> Points:
    opening = rise_and_fall(t, 0.472)
    # As the thighs rotate, the lowest point on the shorts moves away from the centre.
    height = 0.5824 - 0.018 * opening + 0.0075 * opening**2
    pose = pose_at("chair", height, 0.002, 0.06, 0)
    guard(pose)
    width = 0.028 + 0.414 * opening
    for sign, side in sides(pose):
        stance(side, [sign * 0.148, 0.08, 0.412], [sign * width, 0, 1])
    return pose


def hovering(t: float) -> Points:
    pose = bear()
    width = 0.425 * rise_and_fall(t, 0.449)
    for sign, side in sides(pose):
        side[KNEE] = joint(side[HIP], side[ANKLE], [sign * width, -1, 1], 0.43, 0.43)
    return pose


def abductor_pulse(t: float) -> Points:
    pose, _ = supported_legs(0)
    for sign, side in sides(pose):
        raised_leg(side, 0.228, 0.105, 0.142)
        sweep_leg(side, 0.28, -sign * (0.086 + 0.209 * sin(pi * t)**2))
    return pose


def lower(t: float) -> Points:
    pose, _ = supported_legs(0)
    drop = ease(t, 0, 0.317) - ease(t, 0.659, 1)
    spread = ease(t, 0.30, 0.48) - ease(t, 0.51, 0.69)
    hip = 0.05 + 1.126 * drop
    for sign, side in sides(pose):
        raised_leg(side, hip, 0.114, 0.189)
        sweep_leg(side, hip + 0.057, -sign * (0.014 + 0.244 * spread))
    return pose


def add_loop(library: dict, demo: Demo, *, action: str) -> None:
    paths: dict[str, Callable[[float], Points]] = {
        "frog": frog, "kick": kick, "circle": circles, "hydrant": hydrant,
        "clam": clam, "seated": seated, "hover": hovering, "lower": lower,
        "pulses": abductor_pulse,
        "bridge": lambda t: bridge(t, pulse=False), "pulse": lambda t: bridge(t, pulse=True),
    }
    poses = sample_cycle(paths[action], demo.seconds)
    view = (demo.yaw, 22, 0.39, -0.029, 3.39)
    props: ClipOptions = {}
    if action == "clam":
        view = (demo.yaw, 18, 0.15, -0.17, 3.27)
        props["matOffset"] = -0.25
    elif action == "seated":
        view = (demo.yaw, 12, 0.67, 0.074, 2.95)
        props.update(surface="chair", relaxedHands=True)
    elif action in ("kick", "circle", "hydrant"):
        view = (demo.yaw, 17, 0.365, -0.014, 3.45)
        props["alternating"] = True
    elif action == "hover":
        view = (demo.yaw, 20, 0.36, 0.046, 3.15)
    elif action in ("lower", "pulses"):
        view = (demo.yaw, 27, 0.45, -0.02, 3.65)
        props.update(spineBend=[0.09] * len(poses), headOnMat=True)
    else:
        props["headOnMat"] = True
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
             prop="calfBand" if action == "pulses" else "thighBand", stops=demo.stops, **props)
