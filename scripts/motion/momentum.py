"""Balance lifts, steps and jumps while preserving the planted and swinging feet."""

from typing import Literal, NamedTuple

import numpy as np
from scipy.sparse import diags_array
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from kinematics import CHEST, HEAD, PELVIS, Points, reflect

ROOT = [PELVIS, CHEST, HEAD, 3, 7, 8, 9, 10, 13, 17, 18, 19, 20]
# Dempster/Winter table 4.1. Proximal landmark, mass fraction, centre along
# the segment, transverse radius of gyration as a fraction of segment length.
# Approximate trunk radius from the combined trunk/head radius (0.503) and
# our shoulder-to-ear distance using the parallel axis theorem.
LIMBS = (
    (0, 0.100, 0.433, 0.323), (1, 0.0465, 0.433, 0.302), (2, 0.0145, 0.50, 0.475),
    (4, 0.028, 0.436, 0.322), (5, 0.016, 0.430, 0.303), (6, 0.006, 0.506, 0.297),
)
SEGMENTS = [
    (PELVIS, 0.497, 0.5, 0.410),
    (CHEST, 0.081, 1.0, 0.495),
    *((hip + joint, mass, fraction, radius)
      for hip in (3, 13) for joint, mass, fraction, radius in LIMBS),
]
START, MASS, FRACTION, RADIUS = map(np.array, zip(*SEGMENTS))
WEIGHTS = np.tile(MASS / 2, 2)


def center_of_mass(poses: Points) -> Points:
    start = poses[:, START]
    centers = start + FRACTION[:, None] * (poses[:, START + 1] - start)
    return np.einsum("nki,k->ni", centers, MASS)


def particles(poses: Points, *, origin: Points | None = None) -> Points:
    """Two equal masses reproduce each segment's centre and transverse inertia."""
    start = poses[:, START]
    bone = poses[:, START + 1] - start
    if origin is None:
        origin = center_of_mass(poses)
    center = start + FRACTION[:, None] * bone - origin[:, None]
    offset = RADIUS[:, None] * bone
    return np.concatenate((center - offset, center + offset), axis=1)


def plant_knees(poses: Points, poles: Points) -> None:
    """Fit each knee between its hip and planted ankle, preserving both lengths."""
    hips = poses[:, [3, 13]]
    legs = poses[:, [5, 15]] - hips
    length = np.linalg.norm(legs, axis=2, keepdims=True)
    if length.min() < 1e-6 or length.max() > 0.86:
        raise ValueError("Cannot reach the feet without changing leg length")
    axis = legs / length
    bend = poles - axis * (poles * axis).sum(axis=2, keepdims=True)
    radius = np.sqrt(0.43**2 - (length / 2)**2)
    poses[:, [4, 14]] = hips + legs / 2 + radius * bend / np.linalg.norm(bend, axis=2, keepdims=True)


class JumpLoad(NamedTuple):
    """A carried mass in units of body mass, shared equally by its grip locations."""
    mass: float = 0.0
    grips: tuple[Literal[23]] | tuple[Literal[10], Literal[20]] = (23,)

    @property
    def carried(self) -> list[int]:
        # The hands already move with the torso. A shared weight has its own landmark.
        return [23] if self.mass and self.grips == (23,) else []

    def center(self, poses: Points) -> Points:
        body = center_of_mass(poses)
        if not self.mass:
            return body
        return (body + self.mass * poses[:, self.grips].mean(axis=1)) / (1 + self.mass)

    def particles(self, poses: Points) -> Points:
        if not self.mass:
            return particles(poses)
        center = self.center(poses)
        segments = particles(poses, origin=center)
        return np.concatenate((segments, poses[:, self.grips] - center[:, None]), axis=1)

    def moment(self, positions: Points, velocities: Points) -> Points:
        if not self.mass:
            return moment(positions, velocities)
        body = moment(positions[:, :len(WEIGHTS)], velocities[:, :len(WEIGHTS)])
        load = np.cross(positions[:, len(WEIGHTS):], velocities[:, len(WEIGHTS):]).mean(axis=1)
        return (body + self.mass * load) / (1 + self.mass)


def balance(poses: Points, targets: Points, poles: Points, load: JumpLoad = JumpLoad()) -> None:
    """Fit the pelvis and knees to the desired centre without moving the shoes."""
    for _ in range(16):
        plant_knees(poses, poles)
        error = targets - load.center(poses)
        if np.max(np.abs(error)) < 1e-9:
            return
        poses[:, ROOT + load.carried] += error[:, None]
    raise ValueError("Unreachable centre of mass")


def counterturn(poses: Points, angles: Points, load: JumpLoad) -> Points:
    rotation = Rotation.from_rotvec(angles).as_matrix().swapaxes(1, 2)
    trunk = [CHEST, HEAD, 7, 8, 9, 10, 17, 18, 19, 20] + load.carried
    result = poses.copy()
    origin = poses[:, PELVIS, None]
    result[:, trunk] = (poses[:, trunk] - origin) @ rotation + origin
    result[:, [12, 22]] = poses[:, [12, 22]] @ rotation
    poles = poses[:, [4, 14]] - (poses[:, [3, 13]] + poses[:, [5, 15]]) / 2
    balance(result, load.center(poses), poles, load)
    return result


def moment(positions: Points, velocities: Points) -> Points:
    return np.einsum("nki,k->ni", np.cross(positions, velocities), WEIGHTS)


def acceleration(points: Points, step: float) -> Points:
    """Second difference on a full looping cycle without a repeated endpoint."""
    return (np.roll(points, 1, axis=0) - 2 * points + np.roll(points, -1, axis=0)) / step**2


def horizontal_center(cycle: Points, step: float, poses: Points | None = None, *,
                      support_y: Points | float = 0, pull_z: float = 0, load: JumpLoad = JumpLoad()) -> Points:
    """Solve centre X and Z given rows of pressure X, centre height and pressure Z."""
    height = cycle[:, 1]
    force = 9.80665 + acceleration(height, step)
    # About the ground origin, F_y P_x = F_y C_x - C_y C_x'' + H'_z.
    # Use periodic second differences and the opposite moment sign in Z.
    # On stairs the pressure point rises with the load transfer, reducing
    # the lever arm without changing the acceleration due to gravity.
    edge = -(height - support_y) / step**2
    operator = diags_array(
        [edge[-1:], edge[1:], force - 2 * edge, edge[:-1], edge[:1]],
        offsets=[1 - len(cycle), -1, 0, 1, len(cycle) - 1], format="csc",
    )
    pressure_moment = cycle[:, [0, 2]] * force[:, None]
    if poses is not None:
        points = load.particles(poses)
        torque = load.moment(points, acceleration(points, step))
        pressure_moment -= torque[:, [2, 0]] * [1, -1]
        if pull_z:
            # Subtract the external moment about the ground contact.
            pressure_moment[:, 1] -= pull_z * (poses[:, [10, 20], 1].mean(axis=1) - support_y)
    return splu(operator).solve(pressure_moment)


def loaded_center(poses: Points, step: float, handles: Points, load: float) -> tuple[Points, Points]:
    """Combined mass centre and the X/Z pressure offset from changing angular momentum."""
    body = center_of_mass(poses)
    center = (body + load * handles.mean(axis=1)) / (1 + load)
    segments = particles(poses) + (body - center)[:, None]
    weights = handles - center[:, None]
    torque = moment(segments, acceleration(segments, step))
    torque += load * np.cross(weights, acceleration(weights, step)).mean(axis=1)
    force = (1 + load) * (9.80665 + acceleration(center[:, 1], step))
    if force.min() <= 0:
        raise ValueError("Lift loses ground support")
    return center, torque[:, [2, 0]] * [-1, 1] / force[:, None]


def loaded_shift(poses: Points, step: float, handles: Points, load: float, support: Points) -> Points:
    """Horizontal correction for a full cycle at the current loaded height."""
    center, offset = loaded_center(poses, step, handles, load)
    target = support.copy()
    target[:, 1] = center[:, 1]
    target[:, [0, 2]] += offset
    return horizontal_center(target, step) - center[:, [0, 2]]


def balance_carry(poses: Points, seconds: float, path: Points, grips: tuple[int, ...], poles: Points,
                  *, load: float, alternating: bool) -> Points:
    """Shift the torso under the load, preserving knee direction and shoe contacts."""
    count = len(poses)
    moving = sorted(set(ROOT).union(grips))
    targets = np.vstack([path, path * [-1, 1, 1]]) if alternating else path
    for _ in range(20):
        cycle = np.vstack([poses, reflect(poses)]) if alternating else poses
        shift = loaded_shift(cycle, seconds / count, cycle[:, grips], load, targets)[:count]
        if np.max(np.abs(shift)) < 1e-8:
            return cycle[:count + 1] if alternating else np.vstack([poses, poses[:1]])
        poses[:, moving, 0] += shift[:, 0, None]
        poses[:, moving, 2] += shift[:, 1, None]
        plant_knees(poses, poles)
    raise ValueError("Cannot balance carried load")


def balance_lift(track: Points, seconds: float, knees: float | None, *,
                 grips: tuple[int, ...] = (10, 20), load: float = 0.09,
                 support_z: float | Points = 0.062) -> Points:
    """Move the hips fore and aft without changing squat depth or foot contacts."""
    poses = track[:-1].copy()
    step = seconds / len(poses)
    if knees is None:
        # Follow a pivoting shoe's heading without aiming the knee down as the heel lifts.
        poles = poses[:, [6, 16]] - poses[:, [5, 15]]
        poles[:, :, 1] = 0
    else:
        poles = np.array([[-knees, 0, 1], [knees, 0, 1]])
    # A shared weight has its own centre. Move it with the hands.
    moving = sorted(set(ROOT).union(grips))
    for _ in range(24):
        center, offset = loaded_center(poses, step, poses[:, grips], load)
        path = center.copy()
        path[:, 2] = support_z + offset[:, 1]
        shift = horizontal_center(path, step)[:, 1] - center[:, 2]
        if np.max(np.abs(shift)) < 1e-8:
            return np.vstack([poses, poses[:1]])
        poses[:, moving, 2] += shift[:, None]
        plant_knees(poses, poles)
    raise ValueError("Cannot balance the lift over both feet")


def stride_poles(poses: Points, bias: Points) -> Points:
    """Aim the bent knee with the ankle as pressure shifts onto one foot."""
    poles = np.zeros((len(poses), 2, 3))
    poles[:, :, 0] = bias + 1.85 * (poses[:, [5, 15], 0] - poses[:, [3, 13], 0])
    poles[:, :, 2] = 1
    return poles


def balance_stride(poses: Points, path: Points, knees: Points | None, seconds: float, *,
                   support_y: Points | None = None, alternating: bool = True) -> Points:
    """Include the next stride to anticipate weight transfer across the loop seam."""
    count = len(poses)
    step = seconds / count
    cycle = np.vstack([path, path * [-1, 1, 1]]) if alternating else path
    level = 0 if support_y is None else np.tile(support_y, 2 if alternating else 1)

    def full_cycle() -> Points:
        return np.vstack([poses, reflect(poses)]) if alternating else poses

    if acceleration(cycle[:, 1], step).min() <= -9.80665:
        raise ValueError("Step lost ground support")

    # A long reach can put an ankle out of range at the point-mass estimate.
    # Include the initial arm swing and a bent-knee guess before requiring IK.
    targets = path.copy()
    targets[:, [0, 2]] = horizontal_center(cycle, step, support_y=level)[:count]
    poses[:, ROOT] += (targets - poses[:, PELVIS] - [0, 0.18, 0.21])[:, None]
    # A pelvis shift carries only part of the mass. Recompute the knee
    # midpoints and inertia after the first shift before solving exact lengths.
    for _ in range(2):
        poses[:, [4, 14]] = (poses[:, [3, 13]] + poses[:, [5, 15]]) / 2 + [0, 0, 0.11]
        horizontal = horizontal_center(cycle, step, full_cycle(), support_y=level)
        targets[:, [0, 2]] = horizontal[:count]
        poses[:, ROOT] += (targets - center_of_mass(poses))[:, None] - [0, 0.013, 0]
    # A straight step can use each shoe's long axis to keep the knee in the
    # hip–ankle–toe plane. Steps with an authored bias can turn away from it.
    poles = poses[:, [6, 16]] - poses[:, [5, 15]]
    for _ in range(16):
        if knees is not None:
            poles = stride_poles(poses, knees)
        balance(poses, targets, poles)
        stride = full_cycle()
        updated = horizontal_center(cycle, step, stride, support_y=level)
        if np.max(np.abs(updated - horizontal)) < 1e-8:
            return stride[:count + 1] if alternating else np.vstack([poses, poses[:1]])
        horizontal = updated
        targets[:, [0, 2]] = horizontal[:count]
    raise ValueError("Cannot balance step over its supports")


class Flight(NamedTuple):
    launch: int
    landing: int
    drive_frames: int
    brake_frames: int


def conserve_rotation(poses: Points, step: float, flight: Flight, pull_z: float, load: JumpLoad) -> None:
    """A free jumper cannot gain angular momentum by swinging the arms or legs.

    Conserve momentum except for any external pull. Fit the launch so the
    torso returns to the authored orientation after impact, keeping both
    shoe trajectories and the rest of the clip unchanged.
    """
    def contact(frames: int) -> Points:
        return np.cos((np.arange(frames) + 0.5) * np.pi / (2 * frames))**3

    launch, landing, drive, brake = flight
    span = poses[launch - drive:landing + brake + 1]
    ground = np.concatenate((contact(drive), np.zeros(landing - launch), contact(brake)[::-1]))[:, None]
    angles = np.zeros((len(span), 3))
    source = load.particles(span)
    grounded = ground * load.moment(source[:-1], np.diff(source, axis=0) / step)
    for _ in range(12):
        trial = counterturn(span, angles, load)
        points = load.particles(trial)
        momentum = load.moment(points[:-1], np.diff(points, axis=0) / step)
        # Estimate how one radian of roll, pitch or yaw changes the mass
        # distribution, including the compensating knee and hip adjustments.
        columns = []
        for axis in np.eye(3):
            moved = load.particles(counterturn(span, angles + axis * 1e-6, load))
            columns.append(load.moment(points[:-1], (moved[1:] - points[1:]) / 1e-6))
        inverse = np.linalg.inv(np.stack(columns, axis=2))
        target = grounded
        if pull_z:
            # About the centre of mass a horizontal rope pull changes
            # pitch momentum by the integral of T times the hand height offset.
            offset = trial[:-1, [10, 20], 1].mean(axis=1) - load.center(trial[:-1])[:, 1]
            target = grounded.copy()
            target[:, 0] += (1 - ground[:, 0]) * pull_z * step * np.cumsum(offset)
        drift = np.einsum("nij,nj->i", inverse, momentum - target)
        constant = np.linalg.solve((inverse * (1 - ground[:, :, None])).sum(axis=0), drift)
        error = target + (1 - ground) * constant - momentum
        if np.max(np.abs(error)) < 0.0001:
            span[:] = trial
            return
        velocity = np.einsum("nij,nj->ni", inverse, error)
        angles[1:] += step * np.cumsum(velocity, axis=0)
    raise ValueError("No balanced flight for these limb paths")


def balance_jumps(poses: Points, poles: Points, path: Points, step: float,
                  flights: list[Flight], *, alternating: bool = False,
                  support_y: Points | None = None, pull_z: float = 0, load: JumpLoad = JumpLoad()) -> Points:
    """Balance takeoffs and landings without introducing midair forces.

    Each flight gives launch, landing and both blend lengths in frames. The body is
    hip-relative, feet are world-space and the pressure path omits the loop end.
    pull_z is a horizontal force in N/kg divided evenly between the hands.
    The load moves with the hands and contributes to both translation and rotation.
    """
    cycle = np.vstack([path, path * [-1, 1, 1]]) if alternating else path
    level = 0 if support_y is None else np.tile(support_y, 2 if alternating else 1)

    def centers(track: Points | None = None) -> Points:
        target = cycle.copy()
        target[:, [0, 2]] = horizontal_center(cycle, step, track, support_y=level, pull_z=pull_z, load=load)
        return np.vstack([target, target[0]])[:len(poses)]

    target = centers()
    # Seed IK with the pelvis below the centre, leaving both shoes fixed.
    poses[:, ROOT + load.carried] += target[:, None] - [0, 0.20, 0.04]
    for _ in range(12):
        result = poses.copy()
        balance(result, target, poles, load)
        for flight in flights:
            conserve_rotation(result, step, flight, pull_z, load)
        full = result[:-1]
        if alternating:
            full = np.vstack([full, reflect(full)])
        updated = centers(full)
        if np.max(np.abs(updated - target)) < 1e-8:
            return result
        target = updated
    raise ValueError("Cannot balance the landing over the supporting shoe")
