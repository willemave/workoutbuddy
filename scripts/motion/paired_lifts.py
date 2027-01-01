"""Chain two-dumbbell lifts at a common stance and hanging grip."""

from collections.abc import Callable
from functools import partial
from math import cos, sin

import numpy as np

from dumbbell_hinges import HINGES
from dumbbells import STANCE, TURN, curl_path, front_path, upright_path
from kinematics import SHOULDER, Demo, Directions, Points, add_clip, arm, ease, sample_cycle, sides, unit
from momentum import balance_lift
from squats import SquatPath
from upper_body import lateral_path, rise_and_fall

SUMO = SquatPath(0.321, 0.52, 0.61, (0.90, 0.026, 0.014), (0.376, 0.161, 0.552))


def curl(t: float, *, mode: str, turn: float = 0, spread: float = 0) -> Points:
    lift = rise_and_fall(t, 0.47)
    if mode == "twist":
        turn = TURN * ease(lift, 0, 0.85)
    elif mode == "zottman":
        # Finish each turn before the weights start moving vertically.
        lift = ease(t, 0.105, 0.354) - ease(t, 0.516, 0.88)
        turn = TURN * (ease(t, 0, 0.105) - 2 * ease(t, 0.354, 0.516) + ease(t, 0.88, 1))
    elif mode == "isometric":
        lift = 0.581 * (1 - ease(t, 0, 0.231)) + ease(t, 0.231, 0.687) - 0.419 * ease(t, 0.687, 1)
    elif mode == "supinate":
        lift = ease(t, 0, 0.32) - ease(t, 0.46, 0.89)
        turn = TURN * (ease(t, 0.32, 0.46) - ease(t, 0.89, 1))
    pose = STANCE.pose(0)
    for sign, side in sides(pose):
        arm(side, *curl_path(sign, lift, turn, spread))
    return pose


def raise_weights(t: float, *, target: Callable[[int, float], Directions], underhand: bool = False) -> Points:
    pose = STANCE.pose(0)
    lift = rise_and_fall(t, 0.47)
    blend = ease(lift, 0, 0.64)
    for sign, side in sides(pose):
        side[SHOULDER, 1] += 0.012 * lift
        neutral = curl_path(sign, 0, TURN if underhand else 0, 0)
        upper, fore, thumb = target(sign, lift)
        goal = (upper, fore, -thumb if underhand else thumb)
        arm(side, *(unit((1 - blend) * a + blend * b) for a, b in zip(neutral, goal, strict=True)))
    return pose


def suitcase(t: float) -> Points:
    depth = rise_and_fall(t, 0.51)
    pose = STANCE.pose(depth)
    for sign, side in sides(pose):
        upper, fore, thumb = curl_path(sign, 0, 0, 0)
        arm(side, unit(upper + depth * np.array([0.087 * sign, 0, -0.14])),
            unit(fore + depth * np.array([0.018 * sign, 0, -0.305])), thumb)
    return pose


def inside_knees(t: float, *, squat: bool) -> Points:
    # In a wide stance the weights must hang inside the knees.
    depth = rise_and_fall(t, 0.51) if squat else 0
    lift = 0 if squat else rise_and_fall(t, 0.47)
    pose = SUMO.pose(depth)
    angle = 0.30 - 0.12 * lift - 0.04 * depth
    bend = 0.648 + 1.991 * lift - 0.608 * depth
    for sign, side in sides(pose):
        upper = unit([sign * (0.076 + 0.117 * lift - 0.207 * depth), -cos(angle), sin(angle)])
        fore = unit([sign * (-0.34 + 0.47 * lift + 0.282 * depth), -cos(bend), sin(bend)])
        arm(side, upper, fore)
    return pose


MOVES: dict[str, Callable[[float], Points]] = {
    **HINGES,
    "curl": partial(curl, mode="fixed", turn=TURN),
    "hammer": partial(curl, mode="fixed"),
    "isometric": partial(curl, mode="isometric", turn=TURN),
    "reverse": partial(curl, mode="fixed", turn=-TURN),
    "twist": partial(curl, mode="twist"),
    "zottman": partial(curl, mode="zottman"),
    "wide_curl": partial(curl, mode="fixed", turn=TURN, spread=0.68),
    "wide_turn": partial(curl, mode="supinate", spread=0.68),
    "row": partial(raise_weights, target=upright_path),
    "front": partial(raise_weights, target=front_path),
    "underhand": partial(raise_weights, target=front_path, underhand=True),
    "lateral": partial(raise_weights, target=lateral_path),
    "suitcase": suitcase,
    "sumo": partial(inside_knees, squat=True),
    "inside_curl": partial(inside_knees, squat=False),
}


def add_lifts(library: dict, demo: Demo, *, moves: list[str], alternating: bool = False) -> None:
    if not isinstance(moves, list) or not moves:
        raise ValueError("Supply a list of lifts")
    paths = [MOVES[name] for name in moves]
    single_arm = {"hammer", "twist", "curl", "isometric", "fixed_row", "fixed_wide"}
    if alternating and not single_arm.issuperset(moves):
        raise ValueError("Alternating lifts require a single-arm curl or row")
    for first, second in zip(paths, paths[1:] + paths[:1], strict=True):
        if not np.allclose(first(1), second(0), atol=1e-8):
            raise ValueError("Both the grip and stance must match between lifts")
    # A compound lift has two complete paths before reaching the common grip.
    durations = {"zottman": 1.5, "rdl_row": 2, "hinge_fly": 2, "curl_press": 2}
    lengths = [durations.get(name, 1) for name in moves]
    stops = np.cumsum(lengths) / sum(lengths)
    rest = paths[0](0)

    def sequence(t: float) -> Points:
        index = int(np.searchsorted(stops, t))
        start = 0 if index == 0 else stops[index - 1]
        pose = paths[index]((t - start) / (stops[index] - start))
        if alternating:
            pose[3:13] = rest[3:13]
        return pose

    legs = SUMO if moves[0] in {"sumo", "inside_curl"} else STANCE
    frames = sample_cycle(sequence, demo.seconds)
    # Centre the front-loaded hinges over the tread. At 1/6 body mass,
    # the weights' share of total mass is halfway between zero and 0.4/1.4.
    if HINGES.keys() & set(moves):
        poses = balance_lift(frames, demo.seconds, legs.knees, load=1 / 6, support_z=0.078)
    else:
        poses = balance_lift(frames, demo.seconds, legs.knees)
    view = (demo.yaw, 9, 0.95, 0.13, 3.72)
    if "curl_press" in moves:
        view = (demo.yaw, 7, 1.075, 0.08, 4.15)
    elif poses[:, 2, 1].max() < 1.30:
        view = (demo.yaw, 11, 0.642, 0.18, 3.15)
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues,
             surface="floor", prop="pair", pairSize="compact", alternating=alternating, stops=demo.stops)
