"""Side planks facing +X. Solve the trunk between fixed supports."""

from math import acos, asin, atan2, cos, hypot, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PELVIS, RIGHT, SHOULDER,
    SHOE_AXIS, TOE, UP, WRIST, ClipOptions, Demo, Points, add_clip, arm, body, ease, joint, reach,
    sagittal, sample_cycle, sides, stance, unit,
)
from side_lying import foot

Base = Literal["hand", "elbow", "knee_hand", "knee_elbow"]
LEG = 0.859


def stacked(angle: float, roll: float, height: float) -> tuple[Points, Points, Points, Points]:
    # Tilt the trainers together, keeping the bottom one planted on its outer edge.
    foot = np.array([-0.10, height, -0.90])
    upper = foot + 0.105 * sagittal(-roll)
    bottom = foot + LEG * sagittal(pi / 2 - angle)
    # Two equal leg lengths and the fixed distance between hips determine pelvic tilt.
    delta = bottom - upper
    distance = np.linalg.norm(delta)
    cosine = (LEG**2 - distance**2 - 0.21**2) / (0.42 * distance)
    across = sagittal(asin(cosine) - atan2(delta[1], delta[2]))
    return bottom + 0.105 * across, across, foot, upper


def kneeling(high: bool, height: float) -> tuple[Points, Points, Points, Points]:
    angle = 0.69 if high else 0.37
    knee = np.array([0.11 if high else -0.060, 0.05825, -0.43])
    across = sagittal(-angle)
    pelvis = knee + 0.43 * sagittal(pi / 2 - angle) + 0.105 * across
    drop = pelvis[1] + 0.105 * across[1] - height
    upper = pelvis + 0.105 * across - [0, drop, sqrt(LEG**2 - drop**2)]
    return pelvis, across, knee, upper


def upper_body(pelvis: Points, anchor: Points, roll: float, high: bool) -> Points:
    # As the top shoulder rolls forward, turn the ribs around the support shoulder.
    span = sqrt((0.574 if high else 0.30)**2 - (pelvis[0] - anchor[0])**2)
    projected = anchor + (pelvis[0] - anchor[0]) * RIGHT
    shoulder = joint(pelvis, projected, UP, hypot(0.52, 0.185), span)
    forward = 0.185 * sin(roll)
    lean = atan2(forward, 0.52)
    angle = atan2(shoulder[1] - pelvis[1], shoulder[2] - pelvis[2])
    angle += atan2(0.185 * cos(roll), hypot(0.52, forward))
    trunk = sagittal(pi / 2 - angle)
    across = cos(roll) * sagittal(-angle) + sin(roll) * (cos(lean) * RIGHT - sin(lean) * trunk)
    pose = body(pelvis, cos(lean) * trunk + sin(lean) * RIGHT, across)
    side = pose[3:13]
    if high:
        reach(side, anchor, [-1, 0, -0.07], [0.069, -0.012, 0])
    else:
        side[ELBOW] = anchor
        side[WRIST] = anchor + 0.28 * unit([1, -0.0125, 0])
        side[HAND] = side[WRIST] + 0.07 * unit([1, -0.12, 0])
    side[GRIP_AXIS] = -FORWARD
    return pose


def shoe(side: Points, roll: float) -> None:
    edge = cos(0.03) * RIGHT + sin(0.03) * sagittal(-roll)
    shank = sagittal(pi / 2 - roll)
    side[TOE] = side[ANKLE] + 0.16 * edge - 0.044 * shank
    side[SHOE_AXIS] = np.cross(shank, edge)


def support(base: Base, *, dip: float = 0, roll: float = 0) -> Points:
    high = base in ("hand", "knee_hand")
    bent = base in ("knee_hand", "knee_elbow")
    # Heights measured at the outsole at each roll angle.
    if bent:
        tilt, height = (0.44, 0.0739) if high else (0.26, 0.0643)
        pelvis, axis, lower, foot = kneeling(high, height)
        anchor = [0.11, 0.047, 0.376] if high else [-0.063, 0.0443, 0.502]
    else:
        tilt, height = (0.32, 0.0674) if high else (0.20, 0.0609)
        pelvis, axis, lower, foot = stacked((0.48 if high else 0.27) - dip, tilt, height)
        anchor = [-0.139, 0.047, 0.45] if high else [-0.10, 0.0443, 0.46]
    pose = upper_body(pelvis, np.array(anchor), roll, high)
    for sign, leg in sides(pose):
        leg[HIP] = pelvis + 0.105 * sign * axis
        if sign < 0 and bent:
            leg[KNEE] = lower
            shank = RIGHT if high else unit([0.56, 0, 0.82849])
            leg[ANKLE] = lower - 0.43 * unit(shank + 0.022 * UP)
            tangent = cos(0.03) * np.cross(UP, shank) + sin(0.03) * UP
            leg[TOE] = leg[ANKLE] - 0.044 * shank + 0.16 * tangent
            leg[SHOE_AXIS] = np.cross(shank, tangent)
        else:
            stance(leg, lower if sign < 0 else foot, RIGHT)
            shoe(leg, tilt)
    return pose


def hip_hand(pose: Points, *, setback: float = 0.012) -> None:
    side = pose[13:23]
    # Follow the waist instead of letting a rigid torso offset cut into the shorts.
    hips = unit(side[HIP] - pose[PELVIS])
    spine = unit(pose[CHEST] - pose[PELVIS])
    across = unit(np.cross(spine, RIGHT) + 0.19 * hips)
    up = np.cross(RIGHT, across)
    waist = 0.193 + 0.011 * np.dot(up, hips)
    wrist = pose[PELVIS] - setback * RIGHT + waist * across + 0.086 * up
    reach(side, wrist, -RIGHT + 0.8 * across, RIGHT - 0.31 * across - 1.17 * up)
    side[GRIP_AXIS] = unit(1.17 * RIGHT + 0.28 * across - up)


def sweep(angle: float, pitch: float) -> Points:
    return cos(pitch) * (sin(angle) * RIGHT + cos(angle) * UP) - sin(pitch) * FORWARD


def rotate(base: Base, t: float, elbow: bool) -> Points:
    turn = ease(t, 0, 0.49) - ease(t, 0.51, 1)
    pose = support(base, roll=(1.18 if elbow else 0.99) * turn)
    side = pose[13:23]
    if elbow:
        up = unit(pose[CHEST] - pose[PELVIS])
        axis = unit(side[SHOULDER] - pose[CHEST])
        front = np.cross(axis, up)
        wrist = pose[HEAD] + 0.137 * front + 0.082 * axis - 0.1 * up
        pole = 0.96 * front + (0.3 - 0.6 * turn) * axis - 0.4 * up
        reach(side, wrist, pole, -0.94 * front + 0.35 * up)
        side[GRIP_AXIS] = unit(0.35 * front + 0.94 * up)
    else:
        # Fold the elbow early so the fingers clear the floor on the way through.
        arc = sin(pi * turn)
        upper = sweep(pi * turn - 0.57 * arc, 0.44 * turn + 0.42 * arc)
        lower = sweep(4.23 * turn + 0.62 * arc, 0.13 * turn + 0.32 * arc)
        arm(side, upper, lower, FORWARD)
    return pose


def free_leg(leg: Points, lift: float, drive: float, flex: float) -> None:
    # Bring the top foot clear of the lower shin before the knee moves forward.
    down = unit(leg[ANKLE] - leg[HIP])
    angle = atan2(-down[1], -down[2]) - 0.40 * lift
    lateral = sagittal(-angle)
    up = sagittal(pi / 2 - angle)

    def swing(flexion: float) -> Points:
        return sin(flexion) * RIGHT - cos(flexion) * up

    start = acos(LEG / 0.86)
    flexion = start + flex * drive
    bend = 2 * start + 1.91 * drive
    leg[KNEE] = leg[HIP] + 0.43 * unit(swing(flexion) + 0.26 * drive * lateral)
    leg[ANKLE] = leg[KNEE] + 0.43 * swing(flexion - bend)


def knee_drive(t: float, action: str) -> Points:
    if action == "dip_then_drive":
        dip = ease(t, 0, 0.21) - ease(t, 0.23, 0.46)
        pose = support("elbow", dip=0.20 * dip)
        arm(pose[13:23], UP, UP, FORWARD)
        drive = ease(t, 0.45, 0.725) - ease(t, 0.73, 1)
        lift = ease(t, 0.44, 0.60) - ease(t, 0.85, 1)
    else:
        drive = ease(t, 0.06, 0.46) - ease(t, 0.54, 0.94)
        lift = ease(t, 0, 0.23) - ease(t, 0.77, 1)
        pose = support("elbow")
        side = pose[13:23]
        if action == "crunch":
            wrist = pose[HEAD] + [0.138, 0.101, -0.132]
            reach(side, wrist, [0.64, 0.64 - 0.82 * drive, -0.11 - 0.35 * drive], [-0.72, -0.225, 0.70])
            side[GRIP_AXIS] = unit([0.70, 0.02, 0.72])
        else:
            axis = pi / 2 - 0.27
            upper = sin(0.95 * drive) * RIGHT + cos(0.95 * drive) * sagittal(axis - 3.24 * drive)
            lower = sin(0.06 * drive) * RIGHT + cos(0.06 * drive) * sagittal(axis - 0.26 * drive)
            arm(side, upper, lower, RIGHT)
    free_leg(pose[13:23], lift, drive, 2.25 if action == "crunch" else 2.18)
    shoe(pose[13:23], 0.20 * (1 - lift))
    return pose


def reach_across(t: float) -> Points:
    pose = support("knee_elbow")
    leg = pose[13:23]
    stance(leg, leg[HIP] - LEG * FORWARD, RIGHT, 0.16 * RIGHT - 0.044 * FORWARD)
    leg[SHOE_AXIS] = UP
    bend = sin(pi * t)**2
    upper = unit(sin(1.31 * bend) * RIGHT + cos(1.31 * bend) * UP - 0.35 * bend * FORWARD)
    lower = unit(sin(3.49 * bend) * RIGHT + cos(3.49 * bend) * UP + 0.24 * bend * FORWARD)
    arm(leg, upper, lower, FORWARD)
    return pose


def hip_dip(t: float, base: Base = "elbow", *, on_hip: bool = False) -> Points:
    depth = 0.235 if base == "hand" else 0.20
    pose = support(base, dip=depth * sin(pi * t)**2)
    if on_hip:
        hip_hand(pose)
    else:
        arm(pose[13:23], UP, UP, FORWARD)
    return pose


def overhead_dip(t: float) -> Points:
    dip = sin(pi * t)**2
    pose = support("elbow", dip=0.195 * dip)
    upper = sweep(0.12 + 0.51 * dip, -1.28 + 1.24 * dip)
    lower = sweep(0.20 + 0.77 * dip, -1.51 + 2.85 * dip)
    arm(pose[13:23], upper, lower, RIGHT)
    return pose


def side_leg_lift(t: float, base: Literal["elbow", "knee_hand"]) -> Points:
    pose = support(base)
    top = pose[13:23]
    lift = ease(t, 0, 0.443) - ease(t, 0.514, 1)
    if base == "elbow":
        hip_hand(pose)
        free_leg(top, 1.28 * lift, 0, 0)
        shoe(top, 0.20 * (1 - 1.28 * lift))
    else:
        arm(top, UP, UP, FORWARD)
        free_leg(top, 0.94 * lift, 0, 0)
        shoe(top, 0.44 - 0.376 * lift)
    return pose


def side_press(t: float) -> Points:
    pose = support("elbow")
    bend = 1.82 * (1 - ease(t, 0, 0.44) + ease(t, 0.505, 1))
    plane = unit([0.135, 0, -1])
    arm(pose[13:23], cos(bend) * UP + sin(bend) * plane, UP, FORWARD)
    return pose


def side_row(t: float) -> Points:
    lift = ease(t, 0, 0.435) - ease(t, 0.48, 1)
    pose = support("hand", roll=0.73 - 0.58 * lift)
    top = pose[13:23]
    # Plant the upper foot in front to counter the bell as the chest turns.
    step = 0.27
    drop = top[HIP, 1] - 0.075
    top_foot = top[HIP] + [step, -drop, -sqrt(LEG**2 - step**2 - drop**2)]
    stance(top, top_foot, RIGHT)
    shoe(top, 0.44)

    # Solve in the plane perpendicular to the handle to keep the wrist straight.
    handle = np.array([0.221 - 0.036 * lift, 0.2392 + 0.498 * lift, 0.246 - 0.187 * lift])
    offset = handle[0] - top[SHOULDER, 0]
    elbow = joint(top[SHOULDER] + offset * RIGHT, handle, -FORWARD, sqrt(0.30**2 - offset**2), 0.35)
    arm(top, unit(elbow - top[SHOULDER]), unit(handle - elbow), -RIGHT)
    return pose


def straight_crunch(t: float) -> Points:
    pose = support("hand")
    top = pose[13:23]
    fold = ease(t, 0, 0.475) - ease(t, 0.509, 1)
    lift = ease(t, 0, 0.254) - ease(t, 0.78, 1)
    # Lift clear of the planted shoe before swinging the whole leg forward.
    along = top[HIP] - top[ANKLE]
    lateral = sagittal(-atan2(along[1], along[2]))
    move = Rotation.from_rotvec(-lateral * 1.43 * fold) * Rotation.from_rotvec(RIGHT * 0.355 * lift)
    top[KNEE:TOE + 1] = top[HIP] + move.apply(top[KNEE:TOE + 1] - top[HIP])
    top[SHOE_AXIS] = move.apply(top[SHOE_AXIS])
    up = unit(pose[CHEST] - pose[PELVIS])
    arc = 2.427 * fold
    direction = cos(arc) * up + sin(arc) * RIGHT
    arm(top, direction, direction, unit(pose[7] - pose[17]))
    return pose


def elevated_clam(t: float) -> Points:
    lift = ease(t, 0.02, 0.44) - ease(t, 0.52, 0.99)
    angle = 0.305 + 0.38 * lift
    across = sagittal(-angle - 0.106 * (1 - lift))
    base = support("knee_hand")
    # The supporting knee rolls on the mat around a stationary ankle.
    roll = (0.028 - 0.005 * lift) * lift
    rise = base[4, 1] - 0.00073 * (1 - lift)**2 - base[5, 1]
    knee = base[5] + [sqrt(0.43**2 - roll**2 - rise**2), rise, -roll]
    hip = knee + 0.43 * sagittal(pi / 2 - angle)
    pose = upper_body(hip + 0.105 * across, base[9], 0, True)
    bottom, top = pose[3:13], pose[13:23]
    bottom[HIP], bottom[KNEE] = hip, knee
    bottom[ANKLE:TOE + 1] = base[5:7]
    bottom[SHOE_AXIS] = base[11]
    top[HIP] = hip + 0.21 * across
    hip_hand(pose, setback=0.011)
    # Keep the top knee bent as the whole leg lifts away from the bottom one.
    thigh = angle + 0.178 - 0.70 * lift
    shin = unit([1, 0.051 + 0.14 * lift, 0])
    top[KNEE] = top[HIP] - 0.43 * sagittal(pi / 2 - thigh)
    top[ANKLE] = top[KNEE] - 0.43 * shin
    top[SHOE_AXIS] = np.cross(shin, -FORWARD)
    foot(top)
    return pose


def paused_dip(t: float) -> Points:
    depth = ease(t, 0.102, 0.487) - ease(t, 0.496, 0.844)
    pose = support("elbow", dip=0.183 * depth)
    hip_hand(pose)
    return pose


def add_side(library: dict, demo: Demo, *, base: Base, action: str) -> None:
    if action == "hold" and base in ("elbow", "hand", "knee_hand"):
        pose = support(base)
        hip_hand(pose)
        poses = np.stack([pose, pose])
    else:
        paths = {
            ("elbow", "dip"): hip_dip,
            ("elbow", "weighted_dip"): hip_dip,
            ("elbow", "overhead_dip"): overhead_dip,
            ("elbow", "hip_raise"): lambda t: hip_dip(t, on_hip=True),
            ("elbow", "from_low"): lambda t: hip_dip(t + 0.5),
            ("elbow", "pause"): paused_dip,
            ("elbow", "band_lift"): lambda t: side_leg_lift(t, "elbow"),
            ("knee_hand", "band_lift"): lambda t: side_leg_lift(t, "knee_hand"),
            ("elbow", "press"): side_press,
            ("hand", "row"): side_row,
            ("hand", "straight_crunch"): straight_crunch,
            ("knee_hand", "clam"): elevated_clam,
            ("hand", "dip"): lambda t: hip_dip(t, "hand"),
            ("elbow", "rotate"): lambda t: rotate("elbow", t, False),
            ("knee_elbow", "rotate"): lambda t: rotate("knee_elbow", t, False),
            ("elbow", "twist"): lambda t: rotate("elbow", t, True),
            ("knee_elbow", "reach"): reach_across,
            ("elbow", "drive"): lambda t: knee_drive(t, "drive"),
            ("elbow", "crunch"): lambda t: knee_drive(t, "crunch"),
            ("elbow", "dip_then_drive"): lambda t: knee_drive(t, "dip_then_drive"),
        }
        poses = sample_cycle(paths[base, action], demo.seconds)
    high = base in ("hand", "knee_hand")
    view = (demo.yaw, 24 if action in ("crunch", "drive", "dip_then_drive") else 14, 0.67 if high else 0.57, -0.04, 3.82)
    options: ClipOptions = {}
    if action in ("weighted_dip", "press"):
        options.update(prop="single", pairSize="regular", relaxedHands=False)
    elif action == "row":
        options.update(prop="bell", relaxedHands=False)
    elif action == "band_lift":
        options.update(prop="thighBand")
    add_clip(library, demo.key, demo.seconds, poses, view, demo.cues, stops=demo.stops, **options)
