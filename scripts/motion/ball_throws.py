"""Two-handed throws at a wall. Positive Z points from the athlete to the wall."""

from math import acos, atan2, cos, hypot, pi, sin
from typing import Literal, NamedTuple

import numpy as np
from scipy.interpolate import BPoly

from dynamics import forefoot
from kinematics import (
    CHEST, FORWARD, RIGHT, SHOE_AXIS, UP, ClipOptions, Demo, Points, add_clip, body, ease, sides, stance,
)
from medicine_ball import GRIP, PALM_OFFSET, arm_lengths, hold
from momentum import ROOT, acceleration, center_of_mass, horizontal_center, plant_knees
from rolling_situps import supported_roll
from situps import rolling_phase
from squats import planted

G = 9.80665
IMPACT_Z = 0.45 - 0.115
FRAMES = 576
POSITIONS = [*range(11), *range(13, 21), 23]  # Leave the shoe and grip directions unchanged.
OPEN = 0.055
REST = (0.0, 0.0, 0.0)
Action = Literal["chest", "split", "wall_ball", "overhead", "scoop", "sit_up", "rotational", "split_overhead", "stagger"]


def flight_arc(ball: Points, step: float) -> None:
    """Join release and arrival under gravity, in world coordinates."""
    t = np.arange(len(ball))[:, None] * step
    ball[:] = ball[0] + (ball[-1] - ball[0]) * t / t[-1] + 0.5 * G * t * (t[-1] - t) * UP


class Flight(NamedTuple):
    release: int
    impact: int
    catch: int

    def rebound(self, poses: Points, step: float) -> None:
        # At the wall the normal velocity reverses. Gravity acts through the entire flight.
        ball = poses[self.release:self.catch + 1, 23]
        flight_arc(ball, step)
        hit = self.impact - self.release
        ball[:hit + 1, 2] = np.linspace(ball[0, 2], IMPACT_Z, hit + 1)
        ball[hit:, 2] = np.linspace(IMPACT_Z, ball[-1, 2], len(ball) - hit)


def aim(y: float, z: float, flare: float, *, opening: float = 0) -> Points:
    """Solve both elbow angles given the ball position relative to the shoulders."""
    _, upper, reach = arm_lengths(flare, GRIP + opening)
    lower = hypot(reach, PALM_OFFSET)
    distance = hypot(y, z)
    axis = atan2(z, y)
    shoulder = acos((distance**2 + upper**2 - lower**2) / (2 * upper * distance))
    elbow = acos((distance**2 + lower**2 - upper**2) / (2 * lower * distance))
    return np.array([axis + shoulder, axis - elbow - atan2(PALM_OFFSET, reach), flare])


class Stroke(NamedTuple):
    drive: int
    follow: int
    velocity: tuple[float, float, float]


class Pass(NamedTuple):
    flight: Flight
    ready: tuple[float, float, float]
    release: tuple[float, float, float]
    finish: tuple[float, float, float]
    push: Stroke
    receive: Stroke

    def arms(self, poses: Points, step: float, turns: Points | None = None) -> None:
        # First fit the palms to the ball. After release, follow through at the
        # same joint speeds while the hands open to either side of its path.
        rest = aim(*self.ready)
        finish = aim(*self.finish, opening=OPEN)
        r, _, c = self.flight
        angles = np.tile(rest, (len(poses), 1))
        angles[r + 1:c] = finish
        gaps = np.zeros(len(poses))
        gaps[r + 1:c] = OPEN
        for edge, direction, stroke in ((r, 1, self.push), (c, -1, self.receive)):
            drive, follow, velocity = stroke
            path = BPoly.from_derivatives([0, drive * step], [
                [self.ready, REST, REST],
                [self.release, direction * np.array(velocity), (-G, 0, 0)],
            ])
            for i, target in enumerate(path(np.arange(drive + 1) * step)):
                angles[edge + direction * (i - drive)] = aim(*target)
            start = angles[edge]
            speed = (3 * start - 4 * angles[edge - direction] + angles[edge - 2 * direction]) / (2 * step)
            arc = BPoly.from_derivatives([0, follow * step], [[start, speed, REST], [finish, REST, REST]])
            for i in range(1, follow):
                frame = edge + direction * i
                angles[frame] = arc(i * step)
                gaps[frame] = OPEN * (1 - (1 - i / follow)**3)**2
        for i, pose in enumerate(poses):
            turn = 0.0 if turns is None else turns[i]
            hold(pose, UP, turn, *angles[i], clearance=GRIP + gaps[i])


def balance_planted(poses: Points, step: float, flight: Flight, ankle_z: float, knees: float,
                    pressure: Points, *, lateral: Points | None = None) -> Points:
    poles = np.array([[-knees, 0, 1], [knees, 0, 1]])
    return balance_throw(poses, step, flight, ankle_z, poles, pressure, lateral=lateral)


def balance_throw(poses: Points, step: float, flight: Flight, ankle_z: float, poles: Points,
                  pressure: Points, *, lateral: Points | None = None) -> Points:
    """Solve the pelvis shift that keeps pressure under the feet through release and catch."""
    cycle = poses.copy()
    cycle[:, POSITIONS, 2] += ankle_z
    targets = {2: ankle_z + pressure}
    if lateral is not None:
        targets[0] = lateral
    for _ in range(20):
        flight.rebound(cycle, step)
        center = center_of_mass(cycle)
        force = G + acceleration(center[:, 1], step)
        ball = cycle[:, 23]
        reaction = 0.045 * (acceleration(ball, step) + G * UP)
        # The wall impulse belongs to the wall, never to the athlete.
        reaction[flight.release + 1:flight.catch] = 0
        if (force + reaction[:, 1]).min() <= 0:
            raise ValueError("Throw loses floor support")
        path = center.copy()
        for axis, support in targets.items():
            torque = ball[:, 1] * reaction[:, axis] + (support - ball[:, axis]) * reaction[:, 1]
            path[:, axis] = support + torque / force
        shift = horizontal_center(path, step, cycle) - center[:, [0, 2]]
        if lateral is None:
            shift[:, 0] = 0
        if np.max(np.abs(shift)) < 1e-8:
            return np.vstack([cycle, cycle[:1]])
        cycle[:, ROOT + [23], 2] += shift[:, 1, None]
        cycle[:, ROOT + [23], 0] += shift[:, 0, None]
        plant_knees(cycle, poles)
    raise ValueError("Cannot balance the throw over the feet")


def stagger_feet(pose: Points, offset: float) -> None:
    for sign, side in sides(pose):
        sole = [sign * 0.16 * sin(0.18), -0.044, 0.16 * cos(0.18)]
        stance(side, [sign * 0.154, 0.08, -sign * offset], [sign * 0.18, 0, 1], sole)

def chest_pass(step: float, *, split: bool) -> Points:
    # Match a 90-degree start and ~4.2 m/s peak (static 8 lb throw, doi:10.17338/trainology.7.1_16).
    throw = Pass(Flight(204, 236, 276), (-0.047, 0.389, 0.57), (0.026, 0.535, 0.176), (0.077, 0.630, -0.008),
                 Stroke(24, 19, (1.405, 4.065 if split else 4.165, -4.6)),
                 Stroke(30, 24, (-1.44, -3.25 if split else -3.35, 3.67)))
    pressure = np.full(FRAMES, 0.067)
    frames = []
    for i in range(FRAMES):
        drive = ease(i, 124, 219) - ease(i, 266, 387)
        height = 0.874 + 0.018 * drive
        pose = planted(height, 0.05 - 0.046 * drive, 0.108 - 0.01 * drive, 0.201, 0.18, 0.18)
        if split:
            pressure[i] += 0.038 * (ease(i, 90, 210) - ease(i, 285, 430) - 0.35)
            stagger_feet(pose, 0.176)
        frames.append(pose)
    poses = np.array(frames)
    throw.arms(poses, step)
    return balance_planted(poses, step, throw.flight, -0.802, 0.18, pressure)


def wall_ball(step: float) -> Points:
    throw = Pass(Flight(284, 376, 480), (0.022, 0.304, 0.36), (0.397, 0.322, 0.17), (0.529, 0.343, -0.005),
                 Stroke(45, 22, (3.805, 1.295, -2.98)), Stroke(46, 22, (-3.875, -1.118, 3.04)))
    frames = []
    pressure = np.empty(FRAMES)
    for i in range(FRAMES):
        down = ease(i, 0, 140)
        depth = 0.1 + 0.9 * down - ease(i, 141, 303) + 0.1 * ease(i, 466, 535)
        pressure[i] = 0.067 - 0.032 * (down - ease(i, 141, 285))
        frames.append(planted(0.921 - 0.511 * depth, 0.053 + 0.172 * depth, 0.035 + 0.625 * depth,
                              0.235, 0.342, 0.396))
    poses = np.array(frames)
    throw.arms(poses, step)
    return balance_planted(poses, step, throw.flight, -0.563, 0.396, pressure)


def overhead(step: float, *, split: bool) -> Points:
    throw = Pass(Flight(204, 243, 291), (0.519, -0.144, 0.159), (0.534, 0.185, 0.114), (0.553, 0.306, -0.01),
                 Stroke(40 if split else 33, 20, (1.69, 4.62, -0.91)),
                 Stroke(47 if split else 40, 20, (-1.72, -3.78, 0.74)))
    frames = []
    lateral = np.empty(FRAMES) if split else None
    for i in range(FRAMES):
        forward = ease(i, 139, 233) - ease(i, 271, 401)
        pose = planted((0.872 if split else 0.856) + 0.035 * forward, 0.062 - 0.022 * forward,
                       -0.085 + 0.266 * forward, 0.197, 0.19, 0.19)
        if lateral is not None:
            stagger_feet(pose, 0.138)
            # Load the rear foot against the forward acceleration of the ball.
            lateral[i] = 0.032 * (ease(i, 110, 179) - ease(i, 188, 240))
        frames.append(pose)
    poses = np.array(frames)
    throw.arms(poses, step)
    return balance_planted(poses, step, throw.flight, -0.719, 0.19, np.full(FRAMES, 0.044 if split else 0.063),
                           lateral=lateral)


def scoop(step: float) -> Points:
    throw = Pass(Flight(233, 302, 386), (-0.599, 0.05, 0.092), (-0.14, 0.554, 0.073), (0.14, 0.594, -0.008),
                 Stroke(76, 30, (2.49, 2.92, -0.36)), Stroke(82, 35, (-2.49, -2.39, 0.29)))
    frames = []
    pressure = np.empty(FRAMES)
    for i in range(FRAMES):
        depth = ease(i, 0, 120) - ease(i, 121, 267) + 0.6 * (ease(i, 353, 467) - ease(i, 475, 576))
        pressure[i] = 0.067 - 0.025 * depth
        frames.append(planted(0.893 - 0.305 * depth, 0.058 + 0.14 * depth, 0.19 + 0.51 * depth,
                              0.31, 0.412, 0.5))
    poses = np.array(frames)
    throw.arms(poses, step)
    # Only bring the ball between the knees once there is room for both forearms.
    carry = np.array([-0.563, 0.194, 0.153])
    for i, pose in enumerate(poses):
        low = ease(i, 0, 114) - ease(i, 468, FRAMES)
        if low < 1:
            target = carry + low * (throw.ready - carry)
            hold(pose, UP, 0, *aim(*target))
    return balance_planted(poses, step, throw.flight, -1.058, 0.5, pressure)


def rotational(seconds: float, *, stagger: float) -> Points:
    throw = Pass(Flight(282, 320, 367), (-0.077, 0.389, 0.57), (0.015, 0.535, 0.176), (0.077, 0.630, -0.008),
                 Stroke(25, 19, (1.735, 3.98, -4.48)), Stroke(31, 24, (-1.735, -3.24, 3.58)))
    frames = 648
    step = seconds / frames
    poses = np.empty((frames, 24, 3))
    pressure = np.empty((frames, 2))
    turns = np.empty(frames)
    for i in range(frames):
        dip = ease(i, 0, 135) - ease(i, 121, 246)
        pivot = ease(i, 122, 246) - ease(i, 429, 609)
        hips = ease(i, 125, 263) - ease(i, 422, 617)
        shoulders = ease(i, 143, 282) - ease(i, 412, 638)
        yaw = pi / 2 + 0.16 * dip - 1.01 * hips
        turns[i] = pi / 2 * (1 - shoulders) + 0.69 * dip
        # Carry the pressure toward the rear forefoot before the heel starts to lift.
        pressure[i] = [0.039 + 0.065 * hips + (0.047 - 0.11 * stagger) * dip, -0.075 * dip + 0.081 * hips]
        pose = body([0.04 + 0.067 * hips, 0.862 - 0.066 * dip + 0.018 * hips, 0.08 * hips - 0.04 * dip],
                    UP, cos(yaw) * RIGHT - sin(yaw) * FORWARD)

        # Start side-on. The rear heel swings around the ball of the foot.
        for sign, side in sides(pose):
            initial = 1.12 if sign < 0 else 1.59
            toe = np.array([sign * stagger + 0.16 * sin(initial), 0.036, -sign * 0.208 + 0.16 * cos(initial)])
            turn = pivot if sign > 0 else 0
            angle = initial - 1.187 * turn
            foot = forefoot(0.625 * turn**1.5)
            sole = foot[2] * (sin(angle) * RIGHT + cos(angle) * FORWARD) + foot[1] * UP
            side[SHOE_AXIS] = cos(angle) * RIGHT - sin(angle) * FORWARD
            stance(side, toe - sole, pole=sole, foot=sole)
        poses[i] = pose

    throw.arms(poses, step, turns)
    for i in range(36, 251):
        low = ease(i, 36, 139) - ease(i, 149, 250)
        target = throw.ready + low * np.array([-0.19, 0.075, -0.24])
        hold(poses[i], UP, turns[i], *aim(*target))
    poles = poses[:, [6, 16]] - poses[:, [5, 15]]
    return balance_throw(poses, step, throw.flight, -0.852, poles, pressure[:, 1], lateral=pressure[:, 0])


# Squared roll speed fitted for the changing leverage of the ball. The initial
# swing brings it over the chest before the back leaves the floor.
ROLL_RATES = (
    0.91535, 0.89365, 0.89317, 0.96150, 1.17360, 1.61171, 2.32342, 3.17072,
    3.80668, 4.09707, 3.56692, 3.10930, 2.78143, 2.53382, 2.02593, 1.67641,
    1.44752, 1.32624, 1.29475, 1.36497, 1.54291, 1.88437, 2.42558, 2.97288,
    2.77793, 2.69854, 2.22780, 1.60369, 1.11740, 0.74858, 0.47855, 0.29041,
    0.16985, 0.10898, 0.10562, 0.16220, 0.28631, 0.49116, 0.73228, 0.89580,
    0.98712, 1.02365, 1.02980, 1.02305, 1.01370, 1.00621, 1.00164, 0.99950,
    0.99888, 0.99899, 0.99933, 0.99965, 0.99987, 1.00000, 1.00006, 1.00009,
)


def seated_pass(seconds: float) -> tuple[Points, Points]:
    throw = Pass(Flight(32, 74, 124), (0.11, 0.373, 0.442), (0.158, 0.475, 0.196), (0.198, 0.551, 0.058),
                 Stroke(32, 21, (1.88, 2.194, -3.30)), Stroke(38, 24, (-1.88, -1.843, 2.78)))
    first = aim(0.042, -0.615, 0.04)
    middle = np.array([1.28, 1.18, 0.026])
    ready = aim(*throw.ready)
    frames = 540
    phases = rolling_phase(np.linspace(0, 0.5, frames + 1), ROLL_RATES)
    rise = np.empty((len(phases), 24, 3))
    bends = np.empty(len(phases))
    for i, phase in enumerate(phases):
        pose, bends[i], t = supported_roll(phase, "flat")
        for sign, side in sides(pose):
            side[SHOE_AXIS] = RIGHT
            stance(side, [sign * 0.131, 0.08, 0.655], [sign * 0.036, 1, 0.10])
        swing = 1 - max(0, 1 - (t / 0.305)**2)**3
        angles = first + (middle - first) * swing + (ready - middle) * ease(t, 0.13, 0.375)
        # Protract the shoulders while the rib cage rests on the floor.
        lift = 0.022 * (1 - ease(phase, 0.07, 0.187))
        pose[CHEST, 1] += lift
        hold(pose, UP, 0, *angles)
        pose[CHEST, 1] -= lift
        rise[i] = pose

    # Place the feet just short of the wall. Stay seated through the catch.
    rise[:, POSITIONS, 2] -= 0.598
    duration = throw.flight.catch + throw.receive.drive
    step = seconds / (2 * frames + duration)
    shot = np.tile(rise[-1], (duration + 1, 1, 1))
    throw.arms(shot, step)
    throw.flight.rebound(shot, step)
    poses = np.concatenate([rise[:-1], shot, rise[-2::-1]])
    return poses, np.concatenate([bends[:-1], np.full(len(shot), bends[-1]), bends[-2::-1]])


def add_throw(library: dict, demo: Demo, *, action: Action) -> None:
    options: ClipOptions = {}
    step = demo.seconds / FRAMES
    if action in ("chest", "split"):
        poses = chest_pass(step, split=action == "split")
        camera = (demo.yaw, 7, 0.96, -0.26, 3.99)
    elif action in ("overhead", "split_overhead"):
        poses = overhead(step, split=action == "split_overhead")
        camera = (demo.yaw, 7, 1.17, -0.19, 4.5)
    elif action == "scoop":
        poses = scoop(step)
        camera = (demo.yaw, 7, 1.0, -0.4, 4.53)
    elif action in ("rotational", "stagger"):
        poses = rotational(demo.seconds, stagger=-0.079 if action == "stagger" else 0.0)
        camera = (demo.yaw, 12, 0.974, -0.254, 4.57)
    elif action == "sit_up":
        poses, bends = seated_pass(demo.seconds)
        options["spineBend"] = bends.tolist()
        camera = (demo.yaw, 12, 0.515, -0.94, 4.82)
    elif action == "wall_ball":
        poses = wall_ball(step)
        camera = (demo.yaw, 5, 1.42, -0.17, 5.1)
    else:
        raise ValueError("Unknown wall throw")
    add_clip(library, demo.key, demo.seconds, poses, camera, demo.cues, stops=demo.stops,
             surface="wall", prop="freeMedicineBall", **options)
