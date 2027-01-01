"""Side and reverse lunges, single-leg hinges and standing cross-body work."""

from math import cos, pi, sin
from typing import Literal

import numpy as np

from dynamics import forefoot
from kinematics import (
    ANKLE, CHEST, FORWARD, GRIP_AXIS, HIP, RIGHT, SHOE_AXIS, TOE, UP,
    Points, arm, bake, body, ease, grip, reach, sagittal, sides, stance, unit,
)
from mobility import hands_at_ears, spine
from momentum import center_of_mass
from steps import Step, foot, stride, turn_foot


def guard(pose: Points, extension: float = 0) -> None:
    for sign, side in sides(pose):
        wrist = pose[CHEST] + [sign * 0.112, -0.063 + 0.02 * extension, 0.258 + 0.135 * extension]
        reach(side, wrist, [sign * 0.18, -0.84, 0.2])
        side[GRIP_AXIS] = unit([-sign * 0.18, 0.42, -1])


def chest_hold(pose: Points) -> None:
    center = pose[CHEST] + [0, 0.034, 0.225]
    for sign, side in sides(pose):
        hand = unit([-0.07 * sign, 1, 0.22])
        wrist = center + [sign * 0.055, 0, 0] - 0.07 * hand
        reach(side, wrist, [sign * 0.053, -1, 0.12], hand)
        side[GRIP_AXIS] = sign * RIGHT


def side_lunge(t: float, *, sweep: bool, lift: float = 0) -> Step:
    # Separate the step from the deeper hinge so the trailing knee has
    # straightened by the low point, as in the UI-PRMD side lunges.
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.10)
    across = ease(phase, 0.115, 0.265)
    load = ease(phase, 0.27, 0.29)
    down = (ease(phase, 0.09, 0.27) + ease(phase, 0.25, 0.47)) / 2
    pitch = 0.062 + 0.635 * down
    pose = spine(np.zeros(3), pitch, 0, 0.64 * pitch)
    guard(pose, down if sweep else 0)
    # Clear the shoe before swinging out. Arc slightly back so the knee
    # stays soft until the stepping foot has taken the weight.
    air = ease(phase, 0.10, 0.21) - ease(phase, 0.21, 0.27)
    foot(pose[3:13], -0.115)
    foot(pose[13:23], 0.115 + 0.56 * across, 0.043 * air, 0.16 - 0.08 * air**1.5, 0.08 * air)
    turn_foot(pose[3:13], -0.11)
    lead = pose[13:23]
    if lift > 0:
        # Bring the ankle under the knee on the way up, then turn the toes forward.
        arc = sin(pi * lift)
        lead[ANKLE] += [-0.061 * lift, 0.442 * lift + 0.044 * arc, 0.314 * lift - 0.052 * arc]
        lead[TOE] = lead[ANKLE] + forefoot(0.08 * air - 0.005 * lift + 0.22 * arc)
    turn_foot(lead, 0.11 + 0.16 * across - 0.092 * lift)
    transfer = ease(phase, 0.18, 0.41)
    knees = (-0.10 + 0.82 * transfer, 0.10 - 0.31 * across + 0.26 * transfer)
    pressure = -0.087 * shift + 0.729 * load - 0.137 * ease(phase, 0.30, 0.44)
    height = 1.034 - 0.214 * down + 0.042 * lift
    return Step(pose, (pressure, height, 0.042), knees)


def curtsy_height(width: float, shift: float = 0, back: float = 0) -> float:
    # A wider stance needs softer knees so the rear foot can stay down
    # through the transfer to the front foot.
    return 1.033 - (width - 0.115) * (0.16 + 0.36 * shift) * (1 - back)


def rear_lunge(t: float, kind: Literal["reverse", "curtsy", "cross_side", "drive", "step_back"],
               *, width: float = 0.115) -> Step:
    cross = kind in ("curtsy", "cross_side")
    if kind == "drive":
        shift = ease(t, 0, 0.086) - ease(t, 0.935, 1)
        back = ease(t, 0.095, 0.249) - ease(t, 0.492, 0.681)
        load = ease(t, 0.25, 0.302) - ease(t, 0.437, 0.49)
        drop = ease(t, 0.09, 0.352) - ease(t, 0.393, 0.672)
        lift = ease(t, 0.636, 0.79) - ease(t, 0.803, 0.935)
        air = ease(t, 0.093, 0.19) - ease(t, 0.19, 0.25) + ease(t, 0.49, 0.573) - ease(t, 0.615, 0.79)
    else:
        phase = min(t, 1 - t)
        shift = ease(phase, 0, 0.11)
        # Lift the tread before traveling and stop the step before it lands.
        back = ease(phase, 0.119, 0.316)
        load = ease(phase, 0.325, 0.373)
        drop = ease(phase, 0.175, 0.46)
        air = ease(phase, 0.108, 0.206) - ease(phase, 0.23, 0.325)
        lift = 0

    if cross:
        travel, depth = 0.765, 0.35
    elif kind == "step_back":
        travel, depth = 0.587, 0.148
    else:
        travel, depth = 0.917, 0.37
    crossing = 2 * width + 0.166 if cross else 0
    # Hinge as the leg goes back, then settle into the lunge. Waiting for
    # the toe to land straightens the rear knee abruptly in mid-stride.
    pitch = 0.032 + 0.17 * drop + 0.46 * (back - drop)
    upright = 1 - shift
    if kind == "cross_side":
        # Meet the side lunge at the same stance without swiveling a planted shoe.
        pitch += 0.03 * upright
        pose = spine(np.zeros(3), pitch, 0, pitch * (1 - 0.36 * upright))
    else:
        pose = body([0, 0, 0], sagittal(pitch))
    if kind == "drive":
        chest_hold(pose)
    else:
        guard(pose)
    foot(pose[3:13], -width)
    toe_x = width - crossing * back - 0.05 * lift
    toe_z = 0.16 - travel * back + 0.308 * lift
    foot(pose[13:23], toe_x, 0.085 * air + 0.38 * lift, toe_z, 1.28 * back + 0.095 * lift)
    for _, side in sides(pose):
        side[SHOE_AXIS] = RIGHT
    # Keep most pressure on the front leg. Shift toward the rear toe only
    # once planted, then back toward the front heel before driving up.
    rear_share = 0.31 * load
    x = -width * shift + (2 * width - crossing) * rear_share
    if cross:
        x += 0.024 * load
    z = 0.025 + (0.16 - travel - 0.025) * rear_share - 0.05 * shift * (1 - load)
    start = curtsy_height(width, shift, back) if cross else 1.033
    height = start - depth * drop + 0.042 * lift
    # In a straight step the hip follows the front foot. Resist the
    # outward knee drift that the lateral pelvis shift would induce.
    front = -0.07 + (0.08 if cross else -0.024) * drop
    rear = 0.07 + (0.84 if cross else -0.28) * back
    if kind == "cross_side":
        turn_foot(pose[3:13], -0.11)
        turn_foot(pose[13:23], 0.11 * (1 - back))
        height += 0.001 * upright
        z += 0.017 * upright
        front -= 0.03 * upright
        rear += 0.03 * upright
    return Step(pose, (x, height, z), (front, rear))


def hinge(t: float, *, deadlift: bool) -> Step:
    phase = min(t, 1 - t)
    shift = ease(phase, 0.006, 0.12)
    # Lift the free foot before sending it back so the toes do not drag.
    lift = ease(t, 0.14, 0.494) - ease(t, 0.558, 0.86)
    sweep = sin(pi * lift)
    clearance = 0.006 * ease(phase, 0.098, 0.170) * (1 - lift)**3
    if deadlift:
        pose = body([0, 0, 0], sagittal(0.044 + 1.33 * lift))
        for sign, side in sides(pose):
            arm(side, unit([0.30 * sign - 0.28 * lift, -1, 0.16 - 0.23 * lift]),
                unit([0.046 * sign - 0.23 * lift, -1, 0.32 - 0.49 * lift]))
        heel = [0.108 - 0.107 * lift, 0.08 + 0.429 * lift**2 + 0.191 * lift + clearance,
                -0.985 * lift - 0.138 * sweep + 0.007 * sin(2 * pi * lift)]
        height = 1.022 - 0.193 * lift**2 - 0.008 * lift - 0.007 * sweep
    else:
        pose = body([0, 0, 0], sagittal(0.03 + 0.97 * lift))
        for sign, side in sides(pose):
            swing = sign * lift
            arm(side, unit([0.27 * sign, -1, 0.1 + 0.62 * swing]),
                unit([-0.12 * sign, 0.15 - 0.04 * lift, 0.87 + 0.33 * swing]))
        heel = [0.108 - 0.106 * lift, 0.08 + 0.229 * lift**2 + 0.175 * lift + clearance,
                -0.875 * lift - 0.089 * sweep]
        height = 1.030 - 0.114 * lift**2 + 0.008 * lift - 0.005 * sweep
    foot(pose[3:13], -0.108)
    rear = pose[13:23]
    rear[ANKLE] = heel
    rear[TOE] = rear[ANKLE] + forefoot((1.16 if deadlift else 0.94) * lift)
    return Step(pose, (-0.108 * shift, height, 0.061), (-0.09, 0.09 - 0.15 * lift))


def rotation(t: float) -> float:
    return ease(min(t, 1 - t), 0.14, 0.47)


def standing_crunch(t: float) -> Step:
    phase = min(t, 1 - t)
    shift = ease(phase, 0, 0.128)
    lift = ease(phase, 0.133, 0.444)
    twist = rotation(t)
    pitch = 0.034 + 0.433 * twist
    gaze = pitch + 0.41 * twist
    pose = spine(np.zeros(3), pitch, 0.65 * twist, gaze)
    facing = sagittal(pitch + pi / 2)
    across = cos(0.84 * twist) * RIGHT - sin(0.84 * twist) * facing
    hands_at_ears(pose, across, sagittal(gaze), twist, 0.25 * facing - 0.28 * UP, unit([0.41, -0.8, 0.13]))
    arch = sin(pi * lift)
    foot(pose[3:13], -0.161)
    foot(pose[13:23], 0.161 - 0.275 * lift, 0.53 * lift + 0.046 * arch,
         0.16 + 0.331 * lift - 0.087 * arch, 0.225 * lift + 0.21 * arch)
    # Let the body rise with the swinging leg, keeping the supporting knee soft.
    height = 1.050 + 0.064 * lift - 0.047 * twist
    return Step(pose, (-0.161 * shift, height, 0.072), (-0.11, 0.11 - 0.09 * twist))


def wood_chop(t: float) -> Step:
    down = ease(t, 0, 0.24) - ease(t, 0.26, 0.607)
    across = ease(t, 0.207, 0.622) - ease(t, 0.711, 1)
    low = ease(t, 0, 0.245) - ease(t, 0.26, 0.624)
    hips = -0.292 * down + 0.403 * across
    chest = -0.669 * low + ease(t, 0.15, 0.58) - ease(t, 0.7, 1)
    pitch = 0.057 + 0.454 * down - 0.052 * across
    forward = sin(chest) * RIGHT + cos(chest) * FORWARD
    lateral = cos(chest) * RIGHT - sin(chest) * FORWARD
    pelvis = [-0.075 * down + 0.086 * across, 0.879 - 0.259 * down + 0.009 * across,
              -0.015 - 0.169 * down + 0.04 * across]
    pose = body(pelvis, sin(pitch) * forward + cos(pitch) * UP, lateral)
    # Turn before raising the dumbbell. Keep both arms long, with soft elbows.
    lift = ease(t, 0.267, 0.675) - ease(t, 0.675, 1)
    sweep = -0.919 - 0.042 * low + 1.827 * lift
    weight = pose[CHEST] + 0.63 * (cos(sweep) * forward + sin(sweep) * UP)
    turn = ease(t, 0.51, 0.65) - ease(t, 0.685, 0.78)
    turnout = 0.31
    for sign, side in sides(pose):
        side[HIP] = pose[0] + sign * 0.105 * (cos(hips) * RIGHT - sin(hips) * FORWARD)
        pivot = turn if sign < 0 else 0
        roll = forefoot(0.777 * pivot)
        yaw = sign * turnout + (turnout + 0.61) * pivot
        shoe = roll[1] * UP + roll[2] * (sin(yaw) * RIGHT + cos(yaw) * FORWARD)
        ankle = [sign * (0.295 + 0.16 * sin(turnout)), 0.036, 0.16 * cos(turnout)] - shoe
        stance(side, ankle, [0.522 * sign + 0.18 * hips + 0.92 * pivot, 0, 1], shoe)
        pole = sin(sweep) * forward - cos(sweep) * UP + 0.61 * sign * lateral
        grip(side, weight + sign * 0.052 * lateral, pole, sign * lateral)

    # Transfer the load before pivoting. Counter the weight's forward moment
    # as it crosses the body in both directions while both heels are down.
    load = ease(t, 0, 0.237) - ease(t, 0.256, 0.537)
    shift = ease(t, 0.279, 0.492) - ease(t, 0.721, 1)
    brake = ease(t, 0.30, 0.38) - ease(t, 0.46, 0.545) + ease(t, 0.75, 0.82) - ease(t, 0.86, 0.955)
    # Decelerate the returning weight so both sides start at the midline.
    center = 1 - ease(t, 0, 0.138) - ease(t, 0.861, 1)
    x = 0.10 * (shift - load) + 0.023063 * center
    z = 0.02 + 0.04 * shift - 0.082 * brake
    support = (x, center_of_mass(pose[None])[0, 1], z)
    return Step(pose, support, (-0.04 + 1.04 * turn, 0.04))


def add_single_leg_work(library: dict) -> None:
    library["curtsy-lunge"].update(azimuth=-24)
    library["reverse-lunge"]["stops"] = [0, 0.25, 0.5, 0.75]
    library["wood-chop"]["stops"] = [0, 0.24, 0.51, 0.68]
    library["side-lunge"].update(cues=["Stand tall", "Step wide", "Keep the far leg long", "Return to centre"])
    library["reverse-lunge-to-knee-raise"].update(
        prop="shared", stops=[0, 0.21, 0.42, 0.76],
        cues=["Hold one weight at chest", "Step back", "Press through the front foot", "Drive the rear knee up"],
    )
    library["standing-elbow-to-knee"].update(azimuth=9)
    library["standing-elbow-to-knee"]["cues"][2] = "Turn elbow to opposite knee"
    for key, motion, seconds, camera in [
        ("side-lunge", lambda t: side_lunge(t, sweep=True), 4, [0, 0.87, 0, 3.75]),
        ("lateral-lunge", lambda t: side_lunge(t, sweep=False), 4, [0, 0.87, 0, 3.75]),
        ("reverse-lunge", lambda t: rear_lunge(t, "reverse"), 4.25, [0, 0.89, -0.31, 3.76]),
        ("curtsy-lunge", lambda t: rear_lunge(t, "curtsy"), 4.25, [0, 0.88, -0.23, 3.65]),
        ("reverse-lunge-to-knee-raise", lambda t: rear_lunge(t, "drive"), 4.5, [0, 0.90, -0.05, 3.71]),
        ("single-leg-deadlift", lambda t: hinge(t, deadlift=True), 4.5, [0, 0.87, -0.14, 3.6]),
        ("single-leg-hinge", lambda t: hinge(t, deadlift=False), 4, [0, 0.87, -0.11, 3.6]),
        ("standing-elbow-to-knee", standing_crunch, 1.8, [0, 0.87, 0.11, 3.74]),
        ("wood-chop", wood_chop, 6, [0, 0.985, 0.105, 3.98]),
    ]:
        clip = library[key]
        poses = stride(motion, seconds)
        clip.update(duration=seconds, alternating=True, relaxedHands=key not in ("standing-elbow-to-knee", "wood-chop"))
        if key in ("reverse-lunge-to-knee-raise", "wood-chop"):
            poses[:, 23] = poses[:, [10, 20]].mean(axis=1)
        if key == "standing-elbow-to-knee":
            clip["spineBend"] = [0.65 * rotation(t) for t in np.linspace(0, 1, len(poses))]
        bake(clip, poses, camera)
