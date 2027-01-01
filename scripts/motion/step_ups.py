"""Transfer support between the floor and a step or box."""

from math import cos, sin
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import (ANKLE, CHEST, FORWARD, RIGHT, SHOE_AXIS, SHOULDER, SOLE, TOE, ClipOptions,
                        Demo, Points, add_clip, arm, body, ease, sagittal, sides, unit)
from lower_body import guard
from momentum import balance_stride
from steps import Step, Support, foot, turn_foot

Surface = Literal["step", "box"]
PLATFORMS: dict[Surface, tuple[float, float]] = {"step": (0.18, 0.46), "box": (0.30, 0.305)}
Finish = Literal["stand", "drive", "balance"]
Action = Literal[Finish, "lateral", "cross", "lower"]


def arc(t: float, start: float, peak: float, end: float) -> float:
    return ease(t, start, peak) - ease(t, peak, end)


def forward(t: float, height: float, finish: Finish) -> tuple[Step, float]:
    phase = min(t, 1 - t) * (1.19 if finish == "balance" else 1.052)
    width = 0.109
    start = -0.465 if height < 0.2 else -0.505
    end = -0.068
    shift = ease(phase, 0, 0.074)
    transfer = ease(phase, 0.223, 0.313)
    ascend = ease(phase, 0.249, 0.446)
    follow = ease(phase, 0.313, 0.476)
    drive = 0.0
    if finish == "drive":
        drive = ease(phase, 0.335, 0.489)
    elif finish == "balance":
        drive = 0.57 * ease(phase, 0.341, 0.472)
    press = arc(phase, 0.145, 0.254, 0.39)
    tilt = 0.061 + (0.197 if height < 0.2 else 0.253) * press
    pose = body([0, 0, 0], sagittal(tilt))
    for sign, side in sides(pose):
        swing = sign * 0.91 * (ease(phase, 0.06, 0.168) - follow - drive)
        pitch = -0.1 + 0.46 * swing
        upper = unit([sign * (0.24 - 0.10 * swing), -cos(pitch), sin(pitch)])
        lower = unit(-sagittal(-pitch - 1.06 - 0.39 * swing) + sign * 0.057 * RIGHT)
        arm(side, upper, lower)
        side[SHOE_AXIS] = RIGHT

    # Lift clear before advancing the toes. Keep the trailing foot in
    # contact until the lead foot has taken the load.
    lead, trail = pose[3:13], pose[13:23]
    rise = height * ease(phase, 0.074, 0.169) + 0.038 * arc(phase, 0.074, 0.165, 0.223)
    roll = (0.36 if height < 0.2 else 0.47) * arc(phase, 0.072, 0.145, 0.214)
    foot(lead, -width, rise, 0.16 + start + (end - start) * ease(phase, 0.133, 0.219), roll)
    clear = height * ease(phase, 0.313, 0.402) + 0.059 * arc(phase, 0.313, 0.395, 0.476)
    roll = 0.91 * arc(phase, 0.207, 0.325, 0.46)
    foot(trail, width - 0.08 * drive, clear + 0.40 * drive,
         0.16 + start + (end - start) * ease(phase, 0.353, 0.463) + 0.33 * drive, roll + 0.14 * drive)

    settle = 0.77 * ease(phase, 0.476, 0.522) if finish == "stand" else 0
    pressure_x = width * (shift - 2 * transfer + settle)
    rear = start + 0.057 + 0.097 * ease(phase, 0.135, 0.247)
    pressure_z = rear * (1 - transfer) + (end + 0.018 + 0.043 * ascend) * transfer
    center_y = 1.027 - 0.006 * press + height * ascend + 0.041 * drive
    return Step(pose, (pressure_x, center_y, pressure_z), (-0.072, 0.072)), height * transfer


def lateral(t: float, height: float, edge: float) -> tuple[Step, float]:
    phase = min(t, 1 - t) * 1.067
    shift = ease(phase, 0, 0.077)
    move = ease(phase, 0.12, 0.212)
    transfer = ease(phase, 0.224, 0.31)
    follow = ease(phase, 0.344, 0.46)
    ascend = ease(phase, 0.279, 0.464)
    press = arc(phase, 0.137, 0.26, 0.41)
    near, far = edge + 0.081, edge + 0.235
    top = edge - 0.246
    pose = body([0, 0, 0], sagittal(0.057 + 0.304 * press))
    guard(pose, press * 0.3)
    lead, trail = pose[3:13], pose[13:23]
    rise = height * ease(phase, 0.077, 0.153) + 0.05 * arc(phase, 0.077, 0.155, 0.224)
    foot(lead, near + (top - near) * move, rise, 0.072 + 0.063 * move, 0.424 * arc(phase, 0.078, 0.148, 0.206))
    clear = height * ease(phase, 0.31, 0.371) + 0.055 * arc(phase, 0.31, 0.392, 0.48)
    foot(trail, far + (top + 0.167 - far) * follow, clear, 0.072, 0.566 * arc(phase, 0.20, 0.325, 0.458))
    # Yaw about the flat ankle position so the ball of the foot stays
    # planted as the heel rises. Allow the sole to bank after toe-off.
    angles = (-0.022 - 0.116 * ease(phase, 0.09, 0.156),
              0.095 + 0.254 * ease(phase, 0.316, 0.37) - 0.266 * follow)
    for side, yaw in zip((lead, trail), angles):
        toe = side[TOE] + [0.16 * sin(yaw), 0, 0.16 * (cos(yaw) - 1)]
        turn_foot(side, yaw)
        side[[ANKLE, TOE]] += toe - side[TOE]
    bank = 0.247 * (ease(phase, 0.313, 0.351) - ease(phase, 0.348, 0.437))
    axis = trail[SHOE_AXIS]
    trail[SHOE_AXIS] = cos(bank) * axis + sin(bank) * unit(np.cross(trail[TOE] - trail[ANKLE], axis))
    pressure_x = (near + far) / 2 + (far - near) / 2 * shift + (top - far) * transfer
    pressure_x += 0.0835 * ease(phase, 0.48, 0.531)
    pressure_z = -0.043 - 0.019 * press + 0.023 * transfer + 0.113 * ease(phase, 0.14, 0.253) * (1 - transfer)
    center_y = 1.038 - 0.035 * press + height * ascend
    knees = (-0.075 - 0.15 * ascend, 0.094 - 0.064 * transfer + 0.063 * follow)
    return Step(pose, (pressure_x, center_y, pressure_z), knees), height * transfer


def crossover(t: float, height: float, edge: float) -> tuple[Points, Support, float]:
    phase = min(t, 1 - t) * 1.08
    move = ease(phase, 0.11, 0.231)
    transfer = ease(phase, 0.241, 0.308)
    follow = ease(phase, 0.324, 0.399)
    ascend = ease(phase, 0.28, 0.466)
    press = arc(phase, 0.144, 0.26, 0.411)
    near, far = edge + 0.101, edge + 0.273
    top = edge - 0.132
    start, end = -0.483, -0.084
    pose = body([0, 0, 0], sagittal(0.052 + 0.232 * press))
    guard(pose, press * 0.25)
    trail, lead = pose[3:13], pose[13:23]
    # Cross in front of the standing shin, then sweep the other foot behind.
    rise = height * ease(phase, 0.077, 0.179) + 0.058 * arc(phase, 0.077, 0.169, 0.241)
    foot(lead, far + (top - far) * move, rise, start + 0.16 + (end - start) * ease(phase, 0.082, 0.172),
         0.313 * arc(phase, 0.077, 0.136, 0.224))
    clear = height * ease(phase, 0.344, 0.423) + 0.068 * arc(phase, 0.308, 0.42, 0.496)
    foot(trail, near + (top - 0.205 - near) * follow, clear, start + 0.16 + (end - start) * ease(phase, 0.392, 0.479),
         1.022 * arc(phase, 0.2, 0.361, 0.473))
    # Face the corner so each knee can follow its own foot through
    # the crossover. Keep the trailing toe planted as the heel rises.
    angle = -0.46
    turn_foot(lead, angle * ease(phase, 0.139, 0.228))
    pivot = trail[TOE] + 0.16 * (1 - follow) * np.array([sin(angle), 0, cos(angle) - 1])
    turn_foot(trail, angle * (1 - follow))
    trail[ANKLE] += pivot - trail[TOE]
    trail[TOE] = pivot
    pressure_x = (near + far) / 2 + (near - far) / 2 * ease(phase, 0, 0.077)
    pressure_x += (top - near) * transfer - 0.1025 * ease(phase, 0.496, 0.539)
    rear = 0.055 + 0.096 * ease(phase, 0.139, 0.248)
    pressure_x += rear * sin(angle) * (1 - transfer)
    pressure_z = (start + rear * cos(angle)) * (1 - transfer) + (end + 0.028 + 0.036 * ascend) * transfer
    center_y = 1.031 - 0.015 * press + height * ascend
    return pose, (pressure_x, center_y, pressure_z), height * transfer


def lower(t: float, height: float, loaded: bool) -> tuple[Step, float]:
    phase = min(t, (1 - t) * 0.605 / 0.395)
    if loaded:
        # Hang the free foot beside the box, leaving room for both bells.
        depth = ease(phase, 0.023, 0.605)
        up = sagittal(0.063 + 0.39 * depth)
        pose = body([0, 0, 0], up, unit([1, -0.072 * depth, 0.09 * depth]))
        for sign, side in sides(pose):
            side[SHOULDER] = pose[CHEST] + sign * 0.185 * RIGHT
            arm(side, unit([sign * 0.29, -1, -0.053]), unit([sign * 0.211, -1, 0]), FORWARD)
        plant = [0.198, height + 0.08, -0.074]
        free = [0.412, height + 0.103 - (height + 0.0164) * depth, -0.047 + 0.071 * depth]
        foot_angle = -0.131
        path = (0.198, 1.014 + height - 0.301 * depth, -0.025 - 0.025 * depth)
        knees = (-0.088, 0.076)
    else:
        # From two planted feet, unload one and clear the lip before descending.
        rise = ease(phase, 0.098, 0.192)
        reach = ease(phase, 0.147, 0.314)
        depth = ease(phase, 0.244, 0.605)
        lift = rise - ease(phase, 0.313, 0.494)
        up = sagittal(0.06 + 0.058 * depth + 0.013 * reach)
        pose = body([0, 0, 0], up, unit([1, -0.079 * depth, 0.19 * depth]))
        for sign, side in sides(pose):
            side[SHOULDER] = pose[CHEST] + sign * 0.185 * RIGHT
            spread = 0.204 + 0.19 * depth + 0.1 * rise
            arm(side, unit([sign * spread, -1, -0.013]), unit([sign * 0.083, -1, 0.094]))
        plant = [-0.103, height + 0.08, -0.012]
        ankle_y = height + 0.08 + 0.062 * lift - (height - 0.01327) * depth
        free = [0.103 - 0.063 * reach, ankle_y, -0.012 + 0.30 * reach]
        foot_angle = -0.33 * ease(phase, 0.161, 0.314)
        pressure_z = 0.029 + 0.024 * depth - 0.021 * lift
        center_y = 1.024 + height + 0.003 * lift - 0.137 * depth - 0.051 * reach
        path = (-0.103 * ease(phase, 0, 0.098), center_y, pressure_z)
        knees = (-0.08, 0.08)

    support, trail = pose[3:13], pose[13:23]
    support[ANKLE] = plant
    support[TOE] = support[ANKLE] + SOLE
    trail[ANKLE] = free
    trail[TOE] = trail[ANKLE] + forefoot(foot_angle)
    support[SHOE_AXIS] = trail[SHOE_AXIS] = RIGHT
    return Step(pose, path, knees), height


def add_platform(library: dict, demo: Demo, *, action: Action, surface: Surface) -> None:
    height, edge = PLATFORMS[surface]
    if action in ("drive", "balance") and surface != "step":
        raise ValueError("The knee lift needs the low step")
    loaded = action == "lower" and surface == "box"
    alternating = action in ("stand", "drive", "balance") or (action == "lower" and not loaded)

    def sample(t: float) -> tuple[Step, float]:
        if action == "lateral":
            return lateral(t, height, edge)
        if action == "lower":
            return lower(t, height, loaded)
        if action in ("stand", "drive", "balance"):
            return forward(t, height, action)
        raise ValueError(f"Unknown step action {action}")

    times = np.linspace(0, 1, round(144 * demo.seconds), endpoint=False)
    if action == "cross":
        poses, support, levels = map(np.stack, zip(*(crossover(t, height, edge) for t in times)))
        knees = None
    else:
        samples, heights = zip(*(sample(t) for t in times))
        poses, support, knees = map(np.stack, zip(*samples))
        levels = np.array(heights)
    track = balance_stride(poses, support, knees, demo.seconds, support_y=levels, alternating=alternating)
    options: ClipOptions = {"prop": "bell", "pairedBells": True} if loaded else {"relaxedHands": True}
    add_clip(library, demo.key, demo.seconds, track, (demo.yaw, 7, 1, 0, 4.57), demo.cues,
             stops=demo.stops, alternating=alternating, surface=surface, **options)
