"""Supine bridges and curls with both heels in fixed-length foot cradles."""

from math import atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from core_floor import crunch
from kinematics import (
    ANKLE, HEAD, HIP, KNEE, PALM, PELVIS, SHOE_AXIS, SHOULDER, TOE, UP, Demo, Points,
    add_clip, arm, ease, reach, sample_cycle, sides, unit,
)
from mobility import bicycle, bridge_palms, rolling_back, spine
from suspension import TOP

ANCHOR = np.array([0, 2.25, 1.16])
STRAP = 1.466
LONG = 0.106
BENT = 1.49
NARROW = 0.113


def cradle(side: Points, bend: float, x: float, y: float, ring: Points) -> Points:
    dx, dy = x - side[HIP, 0], y - side[HIP, 1]
    reach = 0.86 * cos(bend / 2)
    dz = sqrt(reach**2 - dx**2 - dy**2)
    across = unit([dx, 0, dz])
    angle = atan2(dy, hypot(dx, dz)) + bend / 2
    side[KNEE] = side[HIP] + 0.43 * (sin(angle) * UP + cos(angle) * across)
    ankle = side[ANKLE] = side[HIP] + [dx, dy, dz]
    # Thread the toes along the strap. Roll the shoe around that axis
    # until its sole follows the shin, even when the legs spread.
    forward = unit(ring - ankle)
    up = unit(np.dot(forward, across) * UP - forward[1] * across)
    side[TOE] = ankle - 0.044 * up + 0.16 * forward
    side[SHOE_AXIS] = np.cross(up, forward)
    return ankle - 0.098 * up + 0.103 * forward


def suspend(pose: Points, left: float, right: float, width: float, *, length: float = STRAP) -> None:
    pose[23] = ANCHOR
    ring = ANCHOR - TOP * UP
    heights = [0.31, 0.31]
    # Moving either heel moves the shared ring. Recover the height of
    # each heel from its horizontal reach until both straps are taut.
    for _ in range(12):
        a = cradle(pose[3:13], left, -width, heights[0], ring)
        b = cradle(pose[13:23], right, width, heights[1], ring)
        prior = ring
        ring = ANCHOR + TOP * unit(0.5 * (a + b) - ANCHOR)
        # The heel heights can coincide for one iteration while the
        # shared ring is still moving, causing a snap in both ankles.
        error = float(np.linalg.norm(ring - prior))
        for i, center in enumerate((a, b)):
            x, y, z = ring - center
            delta = y - sqrt(length**2 - x**2 - z**2)
            heights[i] += delta
            error = max(error, abs(delta))
        if error < 1e-6:
            return
    raise ValueError("Suspended heels cannot reach both cradles")


def arms_up(pose: Points) -> None:
    for sign, side in sides(pose):
        arm(side, unit([0.07 * sign, 1, 0.053]), unit([-0.04 * sign, 1, 0.15]))


def curl_press(t: float) -> tuple[Points, float]:
    lift = ease(t, 0, 0.22) - ease(t, 0.245, 0.466)
    press = ease(t, 0.48, 0.715) - ease(t, 0.746, 1)
    # Both arms reach straight up. Fit the arc to the lumbar contact on the
    # crunch and the back of the shoulders on the following hip press.
    shift = ease(press, 0, 0.35) * (1 - ease(press, 0.91, 1))
    offset = -0.00065 - 0.00023 * shift
    pose = rolling_back(-0.029 + 0.552 * press, extra_height=offset)
    bend = 0.82 * lift
    # The head nods with the crunch, so allow for the chin's longer arc.
    pose[HEAD] += [0, 0.0016 * (1 - press), -0.012]
    if lift > 0:
        pelvis = pose[PELVIS] + (0.0107 * lift + 0.0046 * lift**2 - 0.00254 * ease(lift, 0, 0.086)) * UP
        curled = spine(pelvis, -pi / 2 + 0.029 + 0.158 * lift, bend, -pi / 2 - 0.04 + 1.02 * lift)
        curled[HEAD] = pose[HEAD] + ease(lift, 0, 0.21) * (curled[HEAD] - pose[HEAD])
        pose = curled
    arms_up(pose)
    suspend(pose, BENT, BENT, NARROW)
    return pose, bend


def crisscross(t: float) -> tuple[Points, float]:
    turn = sin(pi * t)**2
    pose, bend = bicycle(t, extra_height=0.00051 * turn**3)
    suspend(pose, 1.22 - 1.11 * turn, 1.22 + 0.63 * turn, 0.135)
    return pose, bend


def double_crunch(t: float) -> tuple[Points, float]:
    draw = ease(t, 0, 0.416) - ease(t, 0.54, 0.99)
    pose, bend = crunch(0.295 + 0.615 * draw)
    knee = BENT + 0.362 * draw
    suspend(pose, knee, knee, 0.145)
    return pose, bend


def imprint(t: float) -> tuple[Points, float]:
    # Roll the pelvis without raising the shoulders or the back of the head.
    press = ease(t, 0, 0.396) - ease(t, 0.524, 1)
    bend = -0.131 + 0.225 * press
    pitch = -pi / 2 + 0.01 + 0.0348 * press
    pose = spine(np.array([0, 0.1058 - 0.00475 * press, 0]), pitch, bend, -pi / 2)
    pose[HEAD] = [0, 0.110, -0.733]
    bridge_palms(pose)
    suspend(pose, LONG, LONG, 0.097, length=1.136)
    return pose, bend


def supported_lift(tilt: float) -> Points:
    # Follow the back of the shirt up to the point where the collar meets the mat.
    height = -0.00088 * ease(tilt, -0.029, 0.152) * (1 - ease(tilt, 0.469, 0.525))
    return rolling_back(tilt, extra_height=height)


def heel_cycle(t: float, action: str) -> Points:
    if action == "run":
        pose = supported_lift(0.222)
        arms_up(pose)
        stride = sin(pi * t)**2
        suspend(pose, LONG + 1.29 * stride, LONG + 1.29 * (1 - stride), 0.134)
        return pose
    u = min(t, 1 - t)
    amount = ease(u, 0, 0.459)
    width = NARROW
    bend = LONG
    tilt = -0.029
    if action == "bridge":
        tilt += 0.544 * (ease(t, 0, 0.423) - ease(t, 0.54, 1))
        bend = 1.731
        width = 0.114
    elif action == "press":
        tilt += 0.56 * amount
        bend = BENT
    elif action == "straight":
        tilt += 0.211 * amount
    elif action == "close":
        width += 0.202 * (1 - amount)
        tilt += 0.211 * amount
    elif action == "open":
        width += 0.21 * ease(u, 0.245, 0.48)
        tilt += 0.211 * ease(u, 0, 0.235)
    elif action == "alternate":
        tilt = 0.186
    elif action == "curl_open":
        pull = ease(t, 0, 0.24) - ease(t, 0.26, 0.511)
        tilt = 0.181 + 0.323 * pull
        bend += (BENT - LONG) * pull
        width += 0.21 * (ease(t, 0.525, 0.74) - ease(t, 0.771, 1))
    elif action in ("raise", "curl", "elbows", "low", "extend"):
        if action == "raise":
            tilt += 0.211 * ease(u, 0, 0.19)
            amount = ease(u, 0.2, 0.458)
        elif action == "extend":
            tilt = 0.062
        elif action != "low":
            tilt = 0.182
        if action != "low":
            tilt += (0.526 - tilt) * amount
        bend += (BENT - LONG) * amount
    else:
        raise ValueError("Unknown heel strap exercise")

    # With elbows wide, both forearms bear weight before the back meets the mat.
    if action in ("press", "elbows"):
        pose = rolling_back(tilt, extra_height=0.0093 * ease(tilt, 0.157, 0.446))
        for sign, side in sides(pose):
            dy = (0.0444 + 0.0056 * tilt - side[SHOULDER, 1]) / 0.30
            dz = (-0.479 - side[SHOULDER, 2]) / 0.30
            upper = np.array([sign * sqrt(1 - dy**2 - dz**2), dy, dz])
            arm(side, upper, unit([-0.22 * sign, -0.049 - 0.017 * tilt, -1]), np.array([-sign, 0, 0]))
    else:
        pose = supported_lift(tilt)
        if action == "low":
            for sign, side in sides(pose):
                reach(side, [sign * 0.525, 0.047, -0.049], [sign, -0.16, 0], PALM)
        else:
            bridge_palms(pose)
    left = bend + 1.19 * amount if action == "alternate" else bend
    suspend(pose, left, bend, width)
    return pose


def add_heel(library: dict, demo: Demo, *, action: str) -> None:
    view = (demo.yaw, 16, 0.36, 0.028, 3.28)
    curls = {"crunch": curl_press, "double": double_crunch, "crisscross": crisscross, "imprint": imprint}
    if action in curls:
        times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
        poses, bends = zip(*(curls[action](t) for t in times))
        add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, prop="heelStraps",
                 stops=demo.stops, spineBend=bends, headOnMat=action == "imprint",
                 alternating=action == "crisscross")
        return
    floor = action in ("press", "elbows", "low")
    track = sample_cycle(lambda t: heel_cycle(t, action), demo.seconds)
    add_clip(library, demo.key, demo.seconds, track, view, demo.cues, prop="heelStraps",
             stops=demo.stops, alternating=action == "alternate", surface="floor" if floor else "mat",
             headOnMat=True)
