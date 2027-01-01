"""Step into a lateral lunge before a two-foot jump or a single-knee drive."""

from math import cos, pi, sin

import numpy as np
from scipy.interpolate import BPoly

from dynamics import keyframes
from kinematics import Demo, Points, add_clip, arm, ease, phases, sides, unit
from locomotion import RATE, running_arms
from mobility import spine
from momentum import Flight, balance_jumps
from steps import foot, turn_foot
from wide_stance import clasp


# Brake the return on both legs for a brief hold before transferring to one shoe.
STUTTER = phases(*[(t / 3.43, x) for t, x in [
    (0, 0), (0.16, -0.098), (0.587, -0.098), (0.646, 0.639), (1.205, 0.639),
    (1.305, -0.130), (1.51, -0.130), (1.61, 0.193), (1.80, 0.193), (1.905, 0.644),
    (1.99, 0.644), (2.055, -0.098), (3.066, -0.098), (3.224, 0), (3.43, 0),
]])


def heights(times: Points, leave: float, touch: float, stutter: bool) -> Points:
    # The stance splines meet the ballistic arc with matching position, velocity
    # and acceleration. The deeper second dip supplies the takeoff impulse.
    gravity = 9.80665
    speed = gravity * (touch - leave) / 2
    height = 1.084 if stutter else 1.046
    load = [(0, (1.034, 0, 0)), (0.444, (0.943, -0.292, -0.1))]
    if stutter:
        load.extend([(1.04, (0.867, 0, 1.74)), (1.628, (0.901, 0, 0)), (1.866, (0.901, 0, 0))])
    else:
        load.append((0.91, (0.878, 0, 1.74)))
    load.extend([(leave - 0.285, (0.823, 0, 5.7)), (leave, (height, speed, -gravity, -164))])
    drive = BPoly.from_derivatives(*zip(*load))
    landing = BPoly.from_derivatives([touch, touch + 0.178, touch + 0.36, times[-1]], [
        (height, -speed, -gravity, 216), (0.935, 0, 8.22), (0.993, 0.31, -1.6), (1.034, 0, 0),
    ])
    air = times - leave
    return np.select([times < leave, times > touch], [drive(times), landing(times)],
                     height + air * (speed - gravity * air / 2))


def arms(pose: Points, action: str, t: float, leave: float, touch: float) -> None:
    if action == "hop":
        clasp(pose)
    elif action == "jump":
        pump = ease(t, 0.18, 0.67) - ease(t, leave - 0.234, leave + 0.04)
        for sign, side in sides(pose):
            running_arms(side, sign, 1.25 * pump - 0.745)
    else:
        drive = ease(t, leave - 0.316, leave + 0.106) - ease(t, touch + 0.016, touch + 0.407)
        reach = ease(t, 0.19, 0.72) - ease(t, 1.174, 1.542)
        for sign, side in sides(pose):
            power = sign * (0.95 * reach - 1.57 * drive)
            angle = -0.22 + 0.37 * power
            forearm = angle + 1.53 + 0.227 * power
            arm(side, unit([sign * 0.35, -cos(angle), sin(angle)]),
                unit([sign * 0.075, -cos(forearm), sin(forearm)]))


def add_lateral_jump(library: dict, demo: Demo, *, action: str) -> None:
    stutter = action == "stutter"
    leave = 2.42 if stutter else 1.745
    span = {"stutter": 0.23, "hop": 0.16, "jump": 0.22}[action]
    touch = leave + span
    times = np.arange(round(demo.seconds * RATE) + 1) / RATE
    altitude = heights(times, leave, touch, stutter)
    hinge = [(0, 0.062), (0.46, 0.32), (1.04 if stutter else 0.913, 0.697)]
    if stutter:
        hinge.extend([(1.63, 0.394), (1.863, 0.394)])
    hinge.extend([(leave - 0.27, 0.446), (leave, 0.115), (touch, 0.155),
                  (touch + 0.178, 0.396), (demo.seconds, 0.062)])
    roll = keyframes([(0, 0), (leave - 0.097, 0), (leave - 0.042, 0.092), (leave, 0.32),
                      (leave + 0.36 * span, 0.415), (touch, 0.235), (touch + 0.078, 0), (demo.seconds, 0)], times)
    frames = []
    pressure = []
    for t, height, pitch, heel in zip(times, altitude, keyframes(hinge, times)[:, 0], roll[:, 0]):
        pose = spine(np.zeros(3), pitch, 0, 0.64 * pitch)
        arms(pose, action, t, leave, touch)
        air = max(0, min(1, (t - leave) / span))
        lift = 0.069 * sin(pi * air)**2
        foot(pose[3:13], -0.115, lift, roll=heel)
        turn_foot(pose[3:13], 0)
        out = ease(t, 0.18, 0.558) - ease(t, leave - 0.31, leave + 0.103)
        toe = ease(t, 0.135, 0.375) - ease(t, 0.375, 0.584)
        step = ease(t, leave - 0.35, leave - 0.201) - ease(t, leave - 0.137, touch)
        if stutter:
            knee = ease(t, leave - 0.304, leave + 0.125) - ease(t, touch + 0.025, touch + 0.397)
            x = STUTTER(t / demo.seconds) - 0.009 * (ease(t, leave - 0.349, leave - 0.1)
                                                     - ease(t, touch + 0.132, touch + 0.389))
        else:
            knee = 0
            transfer = ease(t, 0.587, 0.636) - ease(t, leave - 0.495, leave - 0.371)
            x = 0.718 * transfer - 0.098 * (ease(t, 0, 0.16) - ease(t, leave, touch))
        rise = 0.064 * toe + 0.105 * step + 0.45 * knee + lift
        forward = 0.16 - 0.043 * toe - 0.032 * step + 0.30 * knee
        foot(pose[13:23], 0.115 + 0.545 * out - 0.061 * knee, rise, forward,
             heel * (1 - knee) + 0.117 * (toe + step) + 0.043 * knee)
        turn_foot(pose[13:23], 0.22 * out)
        frames.append(pose)
        pressure.append([x, height, 0.045 + 0.112 * (1 - np.exp(-heel / 0.038))])
    poses = np.stack(frames)
    poles = poses[:, [6, 16]] - poses[:, [5, 15]]
    jump = Flight(round(leave * RATE), round(touch * RATE), 38, 35)
    track = balance_jumps(poses, poles, np.array(pressure[:-1]), 1 / RATE, [jump], alternating=not stutter)
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 9, 0.90, 0, 4.1), demo.cues,
             stops=demo.stops, surface="floor", alternating=not stutter, relaxedHands=True)
