"""Mobility drills and the shorter ranges used in daily warm-ups."""

from math import cos, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import (
    ANKLE, CHEST, ELBOW, FORWARD, GRIP_AXIS, HAND, HEAD, HIP, KNEE, PELVIS,
    PALM, RIGHT, SHOULDER, SHOE_AXIS, SOLE, TOE, UP, WRIST,
    Demo, Points, add_clip, arm, bake, body, ease, kneel, reach, sagittal, sample_cycle, sides, stance, unit,
)


def spine(pelvis: Points, pitch: float, bend: float, gaze: float) -> Points:
    # A 52 cm spinal arc. Send its chord as ordinary chest landmarks so
    # the arm solver and curved skin refer to the same shoulder locations.
    chord = 0.52 * np.sinc(bend / (2 * pi))
    pose = body(pelvis, sagittal(pitch))
    pose[CHEST] = pelvis + chord * sagittal(pitch)
    neck = pose[CHEST] + 0.05 * sagittal(pitch + bend / 2)
    pose[HEAD] = neck + 0.168 * sagittal(gaze)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * RIGHT
    return pose


def cat_camel(t: float, *, warmup: bool) -> tuple[Points, float]:
    if warmup:
        rounded = ease(t, 0, 0.24) - ease(t, 0.27, 0.51)
        dipped = ease(t, 0.51, 0.74) - ease(t, 0.77, 1)
        bend = 0.84 * rounded - 0.48 * dipped
        gaze = 1.49 + 0.82 * bend
    else:
        rounded = ease(t, 0, 0.21) - ease(t, 0.28, 0.5)
        dipped = ease(t, 0.5, 0.73) - ease(t, 0.8, 1)
        bend = 0.96 * rounded - 0.57 * dipped
        gaze = 1.46 + 0.70 * bend - 0.24 * dipped
    pose = spine(np.array([0, 0.49, 0]), 1.314, bend, gaze)
    for sign, side in sides(pose):
        kneel(side, side[HIP] - 0.43 * UP)
        reach(side, [sign * 0.185, 0.047, 0.503], [sign * 0.3, 0, -1], PALM)
    return pose, bend


def hip_stretch(t: float) -> tuple[Points, float]:
    tuck = ease(t, 0, 0.17) - ease(t, 0.85, 1)
    advance = ease(t, 0.10, 0.32) - ease(t, 0.70, 0.94)
    # Posterior pelvic tilt precedes the small forward shift, without a twist.
    bend = 0.20 * tuck
    z = 0.014 + 0.067 * advance
    pose = spine(np.array([0, 0.06 + sqrt(0.43**2 - z**2), z]), 0.02, bend, 0.01)
    for sign, side in sides(pose):
        if sign < 0:
            kneel(side, np.array([-0.105, 0.06, 0]))
            reach(side, [-0.187, 0.614, z + 0.004], [-0.48, 0, -1], [0.22, -0.76, 0.64])
            side[GRIP_AXIS] = unit(np.cross(side[HAND] - side[WRIST], RIGHT))
        else:
            stance(side, [0.138, 0.08, 0.472], [0.1, 1, 1])
            reach(side, [0.158, 0.6215, z + 0.269], [0.9, -0.25, -1], [-0.11, -0.10, 1])
            side[GRIP_AXIS] = -RIGHT
    return pose, bend


def hip_switch(t: float) -> Points:
    # Roll around the edge of each sole. The knees turn together over the
    # stationary heel contacts while the hands support the torso behind.
    # Settle both soles before rolling onto the opposite edge.
    wave = sin(2 * pi * t)
    turn = wave * abs(wave)
    pitch = -0.392
    pose = body([0, 0.102 + 0.0016 * turn**2, 0], sagittal(pitch))
    pose[HEAD] = pose[CHEST] + 0.218 * sagittal(-0.15)
    roll = 0.98 * turn
    lateral = np.array([cos(roll), -sin(roll), 0])
    vertical = np.array([sin(roll), cos(roll), 0])
    for sign, side in sides(pose):
        # The rounded sole widens above the tread (43.5 to 46.9 mm per side).
        half_width = 0.0435 + 0.0034 * turn**4
        ankle = np.array([sign * 0.34, half_width * abs(sin(roll)), 0.55]) + 0.08 * vertical
        pole = np.array([sin(1.38 * turn), cos(1.38 * turn), 0])
        stance(side, ankle, pole, 0.16 * FORWARD - 0.044 * vertical)
        side[SHOE_AXIS] = lateral
        reach(side, [sign * 0.283, 0.044, -0.383], [sign * 0.4, 0, -1], [0, -0.17, -1])
        side[GRIP_AXIS] = sign * RIGHT
    return pose


def side_rest() -> Points:
    # Rest the lower deltoid and thigh on the mat with the head on the arm.
    tilt = 0.146
    pose = body([0, 0.185, 0], sagittal(-pi/2 + tilt), sagittal(tilt))
    pose[HEAD] = [0, 0.2178, -0.724]
    lower, upper = pose[3:13], pose[13:23]
    reach(lower, [0, 0.043, -1.11], [1, 0, 0], [0, -0.16, -1])
    lower[GRIP_AXIS] = -RIGHT
    # A hand on the hip makes any backward roll visible.
    reach(upper, [0.012, 0.3785, -0.09], [1, 0.8, 0], [-1, -0.31, 1.17])
    upper[GRIP_AXIS] = unit([-1.17, 0.28, -1])

    resting_leg(lower)
    return pose


def resting_leg(lower: Points) -> None:
    # Rest on the outer edge of the bottom shoe.
    sole = np.array([-sin(0.92), 0, -cos(0.92)])
    # The forefoot is wider than the heel. Tilt the shoe enough for both
    # parts of its outer edge to rest on the mat.
    lower[SHOE_AXIS] = unit(UP - 0.024 * np.cross(UP, sole))
    forward = np.cross(lower[SHOE_AXIS], sole)
    stance(lower, [0, 0.04845, 0.58], [-1, 0.002, 0], 0.16 * forward - 0.044 * sole)


def open_clam(upper: Points, t: float) -> float:
    # Roll the other heel against the lower one, keeping the ankle fixed.
    opening = ease(t, 0.04, 0.42) - ease(t, 0.55, 0.97)
    angle = -0.108 + 0.72 * opening
    stance(upper, [-0.002, 0.1616, 0.571], [-cos(angle), sin(angle), 0])
    shin = unit(upper[KNEE] - upper[ANKLE])
    across = unit(np.cross(upper[HIP] - upper[KNEE], shin))
    frame = np.column_stack([across, shin, np.cross(across, shin)])
    # Flexion, outward turn and roll fitted to the two heel surfaces.
    angles = [-6.75 + 4.5 * opening, 13.25 - 21.45 * opening, -14.28 + 27.53 * opening]
    shoe = frame @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    upper[SHOE_AXIS] = shoe[:, 0]
    upper[TOE] = upper[ANKLE] + shoe @ SOLE
    return opening


def clamshell(t: float) -> Points:
    pose = side_rest()
    open_clam(pose[13:23], t)
    return pose


def supported_back(tilt: float, shoulder_y: float, shoulder_z: float, head_z: float) -> Points:
    pelvis = [0, shoulder_y + 0.52 * sin(tilt), shoulder_z + 0.52 * cos(tilt)]
    pose = body(pelvis, sagittal(-pi / 2 - tilt))
    pose[HEAD] = [0, 0.110, head_z]
    return pose


def supine(tilt: float) -> Points:
    return supported_back(tilt, 0.1162 - 0.0845 * tilt + 0.068 * tilt**2, -0.52, head_z=-0.733)


def rolling_back(tilt: float, *, extra_height: float = 0, extra_travel: float = 0) -> Points:
    # Follow the changing radius of the upper back. The shirt rolls along
    # the mat toward the stationary head. Leave room under the chin at full lift.
    height = 0.11597 - 0.0833 * tilt + 0.068 * tilt**2
    travel = 0.1165 * tilt - 0.0395 * tilt**2
    return supported_back(tilt, height + extra_height, -0.499 - travel - extra_travel, head_z=-0.743)


Tabletop = Literal["sweep", "raise", "pump"]


def dead_bug(t: float, action: Tabletop | Literal["tap", "reach"]) -> tuple[Points, float]:
    if action == "tap":
        bend = 0.0
        pose = supine(-0.029)
    else:
        # Share support between the pelvis and low back under the longer lever.
        bend = 0.09
        pose = spine(np.array([0, 0.10132, 0]), -pi / 2 + 0.044, bend, -pi / 2)
        pose[HEAD] = [0, 0.110, -0.733]
    sweep = ease(t, 0, 0.48) - ease(t, 0.53, 1)
    extension = 0.0 if action == "pump" else sweep
    lift = 0.0
    if action == "raise":
        extension = ease(t, 0, 0.23) - ease(t, 0.78, 1)
        lift = ease(t, 0.235, 0.5) - ease(t, 0.5, 0.775)
    for sign, side in sides(pose):
        # Keep the bent knee through a tap and the extended knee through a raise.
        hip = (0.800 if action == "tap" else 1.435) * extension if sign > 0 else 0.0
        shin = pi / 2 + (hip if action == "tap" else 0.05 * hip)
        if sign > 0:
            hip -= 1.284 * lift
            shin -= 1.284 * lift
        side[KNEE] = side[HIP] + 0.43 * sagittal(hip)
        side[ANKLE] = side[KNEE] + 0.43 * sagittal(shin)
        side[TOE] = side[ANKLE] + 0.166 * sagittal(shin - pi / 2 + 0.268)
        side[SHOE_AXIS] = RIGHT
        if action == "pump":
            angle = 1.584 * sweep
            arm(side, unit(0.216 * sign * RIGHT + sagittal(angle)), sagittal(angle + 0.092), -sign * RIGHT)
        elif action in ("sweep", "raise"):
            angle = -1.10 * sweep if action == "sweep" else -0.085
            arm(side, unit(0.12 * sign * RIGHT + sagittal(angle)),
                unit(0.05 * sign * RIGHT + sagittal(angle + 0.099)), -sign * RIGHT)
        else:
            swing = extension if sign < 0 and action == "reach" else 0
            direction = sagittal(-1.52 * swing)
            pole = [sign * (0.16 + 0.84 * swing), 0, 1 - 0.7 * swing]
            reach(side, side[SHOULDER] + 0.577 * direction, pole, direction)
            side[GRIP_AXIS] = -sign * RIGHT
    return pose, bend


def add_tabletop(library: dict, demo: Demo, *, action: Tabletop) -> None:
    if action not in ("sweep", "raise", "pump"):
        raise ValueError(f"Unknown tabletop action: {action}")
    times = np.linspace(0, 1, round(144 * demo.seconds) + 1)
    poses, bends = zip(*(dead_bug(t, action) for t in times))
    add_clip(library, demo.key, demo.seconds, poses, (demo.yaw, 23, 0.38, -0.12, 3.69), demo.cues,
             stops=demo.stops, prop="none" if action == "pump" else "handBand", headOnMat=True,
             spineBend=bends, alternating=action != "pump")


def low_bridge_march(t: float) -> Points:
    lift = ease(t, 0, 0.436) - ease(t, 0.567, 1)
    pose = supine(0.165)
    for sign, side in sides(pose):
        rise = 0.0254 * lift if sign > 0 else 0
        stance(side, [sign * 0.136, 0.08 + rise, 0.426], [sign * 0.055, 1, 0.4])
        reach(side, [sign * 0.302, 0.047, 0.026], [sign, -0.24, 0], PALM)
    return pose


def bridge_palms(pose: Points) -> None:
    for sign, side in sides(pose):
        reach(side, [sign * 0.277, 0.047, 0.016], [sign, -0.15, 0], PALM)


def bridge(t: float) -> Points:
    lift = ease(t, 0, 0.436) - ease(t, 0.567, 1)
    pose = rolling_back(-0.029 + 0.560 * lift)
    for sign, side in sides(pose):
        stance(side, [sign * 0.136, 0.08, 0.319], [sign * 0.055, 1, 0.4])
    bridge_palms(pose)
    return pose


def bridge_march(t: float) -> Points:
    pose = supine(0.482)
    lift = ease(t, 0, 0.425) - ease(t, 0.56, 1)
    for sign, side in sides(pose):
        stance(side, [sign * 0.136, 0.08, 0.346], [sign * 0.055, 1, 0.4])
        if sign > 0:
            # Flex the free hip without changing the bend at the knee.
            side[KNEE:TOE + 1] = side[HIP] + Rotation.from_rotvec(-lift * 1.03 * RIGHT).apply(
                side[KNEE:TOE + 1] - side[HIP])
        side[SHOE_AXIS] = RIGHT
        reach(side, [sign * 0.302, 0.047, 0.026], [sign, -0.24, 0], PALM)
    return pose


def hands_at_ears(pose: Points, across: Points, crown: Points, turn: float,
                  open_elbows: Points, toward_knee: Points, *, working_side: Literal[-1, 1] = -1) -> None:
    gaze = unit(np.cross(across, crown))
    ear = np.cross(crown, gaze)
    for sign, side in sides(pose):
        side[SHOULDER] = pose[CHEST] + 0.185 * sign * across
        cross = turn if sign == working_side else 0
        wrist = pose[HEAD] + 0.147 * sign * ear + 0.015 * crown + 0.112 * gaze
        pole = (1 - cross) * (sign * across + open_elbows) + cross * toward_knee
        fingers = 0.32 * crown - 0.24 * sign * ear - gaze
        reach(side, wrist, pole, fingers)
        side[GRIP_AXIS] = unit(np.cross(fingers, ear))


def bicycle(t: float, *, extra_height: float = 0) -> tuple[Points, float]:
    # Fit the 52 cm arc to the mat at the lower back. As the shoulders
    # turn, pelvic tilt rolls the contact patch without lifting it.
    turn = sin(pi * t)**2
    pitch = -pi / 2 + 0.142 + 0.071 * turn
    bend = 0.49 + 0.31 * turn
    pose = spine(np.array([0, 0.1032 + 0.0084 * turn + extra_height, 0]), pitch, bend, pitch + 0.47)
    facing = sagittal(pitch + pi / 2)
    across = cos(0.58 * turn) * RIGHT - sin(0.58 * turn) * facing
    hands_at_ears(pose, across, sagittal(pitch + 0.47), turn,
                  0.25 * facing + 0.58 * FORWARD, unit([0.45, 0.41, 0.57]))
    for sign, side in sides(pose):
        thigh = (-0.68 if sign > 0 else 1.29) * turn
        shin = pi / 2 + (0.12 if sign > 0 else -0.05) * turn
        side[KNEE] = side[HIP] + 0.43 * sagittal(thigh)
        side[ANKLE] = side[KNEE] + 0.43 * sagittal(shin)
        side[TOE] = side[ANKLE] + 0.166 * sagittal(0.268 + shin - pi / 2)
        side[SHOE_AXIS] = RIGHT
    return pose, bend


def feet_planted_on_mat() -> Points:
    pose = supine(-0.029)
    for sign, side in sides(pose):
        stance(side, [sign * 0.17, 0.08, 0.464], [sign * 0.12, 1, 0.4])
    return pose


def floor_press(t: float, grip: Literal["bells", "neutral", "overhand"]) -> Points:
    lower = ease(t, 0, 0.466) - ease(t, 0.56, 1)
    pose = feet_planted_on_mat()
    angle = 0.048 + 1.788 * lower
    for sign, side in sides(pose):
        diagonal = unit([sign * (0.72 if grip == "neutral" else 1), 0, 1])
        side[ELBOW] = side[SHOULDER] + 0.30 * (cos(angle) * UP + sin(angle) * diagonal)
        side[WRIST] = side[ELBOW] + 0.28 * UP
        side[HAND] = side[WRIST] + 0.07 * UP
        if grip == "overhand":
            side[GRIP_AXIS] = unit([-sign, 0, -0.26 * lower])
        else:
            side[GRIP_AXIS] = -FORWARD
    return pose


def wall_swing(t: float) -> Points:
    # Lean toward the supporting hand while keeping the hips level.
    lean = Rotation.from_rotvec(0.13 * FORWARD).apply
    pose = body([0.174, 0.925, 0], lean(sagittal(0.05)), lean(RIGHT))
    support, moving = pose[3:13], pose[13:23]
    support[HIP] = pose[PELVIS] - 0.105 * RIGHT
    moving[HIP] = pose[PELVIS] + 0.105 * RIGHT
    stance(support, [0.211, 0.08, 0], FORWARD)
    fingers = unit(UP + 0.16 * FORWARD)
    reach(support, [-0.403, 1.335, 0.266], [0.15, -1, -1], fingers - 0.079 * RIGHT)
    support[GRIP_AXIS] = unit(np.cross(-fingers, RIGHT))
    wrist = pose[PELVIS] + lean([0.1822, 0.195, -0.04])
    reach(moving, wrist, [0.6, 0, -1], lean([-0.195, -0.5, 0.92]))
    moving[GRIP_AXIS] = unit(lean([0, 0.92, 0.5]))

    # The knee softens on the way through. Swing a little outside the stance foot.
    arc = Rotation.from_rotvec(0.145 * FORWARD).apply
    wave = sin(2 * pi * t)
    angle = 0.99 * wave + 0.348 * wave**2
    flex = 0.38 - 0.20 * wave**2 - 0.09 * wave
    moving[KNEE] = moving[HIP] - 0.43 * arc(sagittal(-angle - flex))
    moving[ANKLE] = moving[KNEE] - 0.43 * arc(sagittal(-angle + flex))
    moving[TOE] = moving[ANKLE] + 0.166 * arc(sagittal(2.029 - angle + 0.067 * wave**2))
    moving[SHOE_AXIS] = arc(RIGHT)
    # Face along the wall at +Z.
    return pose[:, [2, 1, 0]] * [1, 1, -1]


def supported(t: float, swing: bool) -> Points:
    # Balance over the stance foot so the rail only needs a light touch.
    pose = body([-0.122, 0.923, 0])
    left = pose[3:13]
    stance(left, [-0.132, 0.08, 0], [0, 0, 1])
    reach(left, [-0.485, 1.061, 0.086], [-0.3, 0, -1], PALM)
    left[GRIP_AXIS] = RIGHT
    moving = pose[13:23]
    reach(moving, [0.128, 0.915, 0.052], [0.8, 0, -1])
    moving[GRIP_AXIS] = unit(np.cross(moving[HAND] - moving[WRIST], RIGHT))
    if swing:
        angle = 0.452 * sin(2 * pi * t) + 0.096 * sin(2 * pi * t)**2
        flex = 0.32 - 0.135 * sin(2 * pi * t)**2
        moving[KNEE] = moving[HIP] - 0.43 * sagittal(-angle - flex)
        moving[ANKLE] = moving[KNEE] - 0.43 * sagittal(-angle + flex)
        moving[TOE] = moving[ANKLE] + 0.166 * sagittal(1.839 - 0.56 * angle)
        moving[SHOE_AXIS] = RIGHT
    else:
        lift = ease(t, 0.02, 0.4) - ease(t, 0.57, 0.98)
        ankle = np.array([0.126, 0.08, 0])
        target = moving[HIP] - 0.43 * (sagittal(-1.43) + sagittal(0.09))
        stance(moving, ankle + lift * (target - ankle) - 0.08 * sin(pi * lift) * FORWARD, [0.07, 0, 1])
    return pose


def add_mobility(library: dict) -> None:
    times = np.linspace(0, 1, 241)

    cycle, bends = zip(*(bicycle(t) for t in times))
    library["bicycle-crunch"].update(duration=1.65, spineBend=bends, azimuth=70, elevation=48)
    bake(library["bicycle-crunch"], np.stack(cycle), [0, 0.40, 0.10, 2.91])
    press = library["floor-press"]
    press.update(pairedBells=True, headOnMat=True, azimuth=142, elevation=39, duration=3.2,
                 cues=["Both bells over shoulders", "Lower with wrists stacked", "Upper arms touch the mat", "Press straight up"],
                 stops=[0, 0.25, 0.50, 0.75])
    bake(press, np.stack([floor_press(t, "bells") for t in times]), [0, 0.18, -0.13, 2.82])

    # Neither dumbbell-only catalog entry requires a bench.
    neutral = library["dumbbell-chest-press"]
    neutral.update(surface="mat", headOnMat=True, azimuth=139, elevation=30, duration=3.2,
                   cues=["Face palms together", "Keep wrists stacked", "Touch upper arms down", "Press over shoulders"])
    bake(neutral, np.stack([floor_press(t, "neutral") for t in times]), [0, 0.19, -0.13, 2.85])
    add_clip(library, "chest-press", 3.2, [floor_press(t, "overhand") for t in times],
             (135, 29, 0.19, -0.13, 2.85),
             ["Plant both feet", "Lower with control", "Touch elbows to the mat", "Press straight up"],
             prop="pair", headOnMat=True)

    cat_times = np.linspace(0, 1, 481)
    cat, bends = zip(*(cat_camel(t, warmup=False) for t in cat_times))
    add_clip(library, "cat-camel", 8, cat, (69, 15, 0.32, 0.17, 2.49),
        ["Set your hands under your shoulders", "Exhale and round your back",
         "Pass slowly through neutral", "Inhale and lift your gaze gently"], spineBend=bends)
    cat, bends = zip(*(cat_camel(t, warmup=True) for t in cat_times))
    add_clip(library, "easy-cat-camel", 8, cat, (60, 19, 0.32, 0.17, 2.49),
        ["Hands under shoulders", "Round and relax the head", "Pass through neutral", "Ease the chest forward"],
        spineBend=bends, warmupFor="cat-camel")
    kneeling, tilts = zip(*(hip_stretch(t) for t in np.linspace(0, 1, 601)))
    add_clip(library, "half-kneeling-hip-flexor-stretch", 10, kneeling, (53, 17, 0.60, 0.08, 2.99),
        ["Knee padded, front foot flat", "Tuck the pelvis slightly", "Stay tall and ease forward", "Switch sides halfway"],
        stops=[0, 0.14, 0.41, 0.86], spineBend=tilts, sideSet="hold",
        warmupFor="half-kneeling-hip-flexor-stretch")
    add_clip(library, "supported-90-90-hip-switch", 6, [hip_switch(t) for t in np.linspace(0, 1, 361)], (0, 33, 0.39, 0.15, 2.37),
        ["Hands behind for support", "Ease both knees over", "Return through centre", "Rotate the other way"],
        warmupFor="supported-90-90-hip-switch")
    add_clip(library, "bodyweight-clamshell", 4, [clamshell(t) for t in times], (-59, 18, 0.15, -0.17, 3.21),
        ["Stack hips and shoulders", "Keep the heels together", "Open the top knee", "Switch sides halfway"],
        matOffset=-0.25, sideSet="reps", warmupFor="bodyweight-clamshell")
    taps, _ = zip(*(dead_bug(t, "tap") for t in times))
    add_clip(library, "supine-heel-tap", 4, taps, (116, 18, 0.37, -0.08, 2.55),
        ["Hips and knees at 90°", "Lower one bent leg", "Tap the heel lightly", "Return and switch"],
        alternating=True, headOnMat=True, warmupFor="dead-bug")
    extensions, bends = zip(*(dead_bug(t, "reach") for t in times))
    add_clip(library, "dead-bug", 4, extensions, (62, 20, 0.32, -0.16, 3.33),
        ["Hips and knees at 90°", "Reach opposite arm and leg", "Keep your low back on the mat", "Return and switch"],
        alternating=True, headOnMat=True, spineBend=bends)
    add_clip(library, "glute-bridge-march", 3.2, [bridge_march(t) for t in times], (54, 17, 0.32, -0.06, 2.64),
        ["Hold the bridge", "Lift one bent knee", "Keep hips level", "Lower and switch"],
        alternating=True, headOnMat=True)
    add_clip(library, "low-glute-bridge-march", 3.2, [low_bridge_march(t) for t in times], (44, 14, 0.19, 0.07, 2.69),
        ["Hold a low bridge", "Lift one foot an inch", "Keep both hips level", "Set it down and switch"],
        alternating=True, headOnMat=True, warmupFor="glute-bridge-march")
    add_clip(library, "glute-bridge", 4, [bridge(t) for t in times], (72, 14, 0.22, -0.10, 2.53),
        ["Plant both heels", "Push through the heels", "Stop before arching", "Lower with control"],
        headOnMat=True)
    add_clip(library, "leg-swing", 1.82, sample_cycle(wall_swing, 1.82), (154, 8, 0.91, -0.05, 3.83),
        ["Steady yourself against the wall", "Swing the outside leg forward",
         "Soften the knee as it returns", "Swing back. Switch sides after the set"], surface="wall")
    add_clip(library, "easy-leg-swing", 2.1, [supported(t, True) for t in times], (56, 10, 0.90, 0.02, 3.5),
        ["Hold a steady support", "Swing gently forward", "Keep the ribs down", "Switch sides halfway"],
        supported=True, surface="floor", sideSet="reps", warmupFor="leg-swing")
    add_clip(library, "bent-knee-hip-flexor-lift", 4, [supported(t, False) for t in times], (46, 10, 0.90, 0.02, 3.5),
        ["Hold a steady support", "Lift a bent knee", "Pause with hips level", "Switch sides halfway"],
        supported=True, surface="floor", sideSet="reps", warmupFor="bent-knee-hip-flexor-lift")
