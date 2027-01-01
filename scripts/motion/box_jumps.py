"""Two-foot jumps onto a raised tread and quick alternating forefoot taps."""

from math import cos, sin
from typing import Literal

import numpy as np
from scipy.interpolate import BPoly, CubicSpline

from dynamics import keyframes
from jogging import KNEES, runner
from kinematics import RIGHT, SHOE_AXIS, Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit
from locomotion import RATE, Bound, fit_bounds
from momentum import Flight, balance_jumps
from step_ups import PLATFORMS, Surface, forward
from steps import Step, foot


def jump_height(t: Points, height: float, launch: float, land: float) -> Points:
    """Match velocity and acceleration at both ends of the ballistic arc."""
    gravity = 9.80665
    flight = land - launch
    rise = 1.098
    catch = height + (0.957 if height > 0.2 else 0.982)
    speed = (catch - rise) / flight + gravity * flight / 2
    # Two-foot countermovement. Use the box-jump force and timing ranges
    # in PMC11166134, table 2, to check the push, not the step down.
    drive = BPoly.from_derivatives([0, 0.648, 0.802, launch], [
        (1.027, 0, 0), (0.743, 0, 8.1), (0.862, 1.77, 12.6), (rise, speed, -gravity, -280)])
    depth = 0.16 if height > 0.2 else 0.183
    brake = BPoly.from_derivatives([land, land + 0.18, land + 0.425, t[-1]], [
        (catch, speed - gravity * flight, -gravity, 330), (catch - depth, 0, 9.1),
        (height + 0.956, 0.47, -1.52), (height + 1.027, 0, 0)])
    air = t - launch
    y = rise + speed * air - 0.5 * gravity * air**2
    y[t < launch] = drive(t[t < launch])
    y[t > land] = brake(t[t > land])
    return y


def jump_posture(t: Points, launch: float, land: float) -> Points:
    # Torso pitch, upper arm and forearm. The arms reverse before the hips.
    keys = np.array([
        [0, 0.061, -0.10, 0.96], [0.275, 0.28, -0.60, 0.02], [0.507, 0.72, -1.112, -0.763],
        [0.656, 0.777, -0.428, -0.032], [0.804, 0.479, 0.684, 1.051], [launch, 0.146, 1.51, 1.91],
        [launch + 0.086, 0.227, 2.03, 2.24], [launch + 0.232, 0.331, 1.681, 2.06],
        [land - 0.05, 0.445, 1.126, 1.581], [land, 0.475, 0.83, 1.301],
        [land + 0.10, 0.571, 0.205, 0.738], [land + 0.236, 0.61, -0.4, 0.032],
        [land + 0.45, 0.31, -0.298, 0.61], [t[-1], 0.061, -0.10, 0.96]])
    return CubicSpline(keys[:, 0], keys[:, 1:], bc_type="clamped")(t)


def shoes(t: Points, height: float, launch: float, land: float) -> tuple[Points, Points]:
    # The heel rises before takeoff and settles after landing. Keep the ball
    # fixed through both contacts, raising the knees before crossing the lip.
    arc = np.array([
        [launch - 0.068, 0], [launch - 0.027, 0.135], [launch, 0.414], [launch + 0.025, 0.654],
        [launch + 0.063, 0.755], [launch + 0.158, 0.515], [land - 0.039, 0.319],
        [land, 0.289], [land + 0.071, 0]])
    roll = np.zeros_like(t)
    moving = (t > arc[0, 0]) & (t < arc[-1, 0])
    roll[moving] = CubicSpline(arc[:, 0], arc[:, 1], bc_type="clamped")(t[moving])
    lift = np.where(t >= land, height, 0)
    flight = land - launch
    air = (t > launch) & (t < land)
    tuck, peak = (0.29, 0.429) if height > 0.2 else (0.242, 0.346)
    lift[air] = CubicSpline([0, 0.038, 0.137, 0.202, flight - 0.055, flight],
                            [0, 0.036, tuck, peak, height + 0.069, height], bc_type="clamped")(t[air] - launch)
    return roll, lift


def jump(height: float, seconds: float) -> Points:
    launch = 0.91
    land = launch + (0.38 if height > 0.2 else 0.395)
    finish = land + 0.735
    descent = round((seconds - finish) * RATE)
    if descent < RATE:
        raise ValueError("Allow at least a second to step down")
    t = np.arange(round(finish * RATE) + 1) / RATE
    ready, _ = forward(0, height, "stand")
    top, _ = forward(0.5, height, "stand")
    start, end = ready.pose[5, 2], top.pose[5, 2]
    y = jump_height(t, height, launch, land)
    z = keyframes([
        [0, ready.support[2]], [0.17, start + 0.005], [0.56, start + 0.03], [0.77, start + 0.119],
        [0.849, start + 0.148], [launch, start + 0.16], [land, end + 0.16], [land + 0.078, end + 0.139],
        [land + 0.20, end + 0.073], [land + 0.42, end + 0.044], [finish, top.support[2]]], t)[:, 0]
    roll, lift = shoes(t, height, launch, land)
    samples = []
    for i, (tilt, upper, lower) in enumerate(jump_posture(t, launch, land)):
        pose = body([0, 0, 0], sagittal(tilt))
        phase = (t[i] - launch) / (land - launch)
        reach = start + 0.16 + (end - start) * ease(phase, 0.216, 0.96)
        for sign, side in sides(pose):
            arm(side, unit([sign * 0.24, -cos(upper), sin(upper)]), unit([sign * 0.057, -cos(lower), sin(lower)]))
            foot(side, sign * 0.109, lift[i], reach, roll[i])
            side[SHOE_AXIS] = RIGHT
        shift = top.support[0] * ease(t[i], land + 0.3, finish)
        samples.append((Step(pose, (shift, y[i], z[i]), ready.knee_bias), height * ease(t[i], launch, land)))

    # Step down one foot at a time, changing lead foot on the next rep.
    samples.extend(forward(0.5 + 0.5 * i / descent, height, "stand") for i in range(1, descent + 1))
    frames, levels = zip(*samples)
    poses, pressure, knees = map(np.stack, zip(*frames))
    poles = np.stack([knees, np.zeros_like(knees), np.ones_like(knees)], axis=2)
    flight = Flight(round(launch * RATE), round(land * RATE), 20, 20)
    return balance_jumps(poses, poles, pressure[:-1], 1 / RATE, [flight],
                         support_y=np.array(levels[:-1]), alternating=True)


def taps(seconds: float) -> Points:
    if round(seconds * RATE) % 2:
        raise ValueError("Use 10 ms steps for a symmetric toe tap")
    hop = Bound(seconds, 0.10, 1.084, 0.25)
    poses = []
    for t in np.linspace(0, 1, round(seconds * RATE) + 1):
        pose = runner(t, KNEES)
        for sign, side in sides(pose):
            phase = t if sign < 0 else 1 - t
            rise = (phase - hop.release) / (1 - hop.release)
            lift = PLATFORMS["box"][0] * ease(rise, 0, 0.76) + 0.068 * (ease(rise, 0.11, 0.62) - ease(rise, 0.62, 0.956))
            pitch = 0.191 + 0.53 * ease(phase, 0.04, 0.58) - 0.293 * ease(rise, 0.24, 0.91)
            foot(side, sign * 0.097, lift, -0.403 + 0.24 * ease(rise, 0.43, 0.93), pitch)
            side[SHOE_AXIS] = RIGHT
        poses.append(pose)
    # The high foot only brushes the box. The opposite foot drives the hop.
    poles = np.array([[-0.084, 0, 1], [0.084, 0, 1]])
    return fit_bounds(np.stack(poses), poles, hop, alternating=True)


def add_box_jump(library: dict, demo: Demo, *, action: Surface | Literal["tap"]) -> None:
    if demo.seconds != round(demo.seconds * RATE) / RATE:
        raise ValueError("Use 5 ms steps for jumps")
    if action == "tap":
        surface = "box"
        poses = taps(demo.seconds)
    else:
        surface = action
        poses = jump(PLATFORMS[surface][0], demo.seconds)
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 6, 1, 0, 4.5), demo.cues,
             stops=demo.stops, alternating=True, surface=surface, relaxedHands=True)
