"""WBMP landmarks in metres, Y up, athlete facing positive Z."""

from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from math import cos, pi, sin
from typing import Literal, NamedTuple, TypedDict, Unpack

import numpy as np
from numpy.typing import ArrayLike, NDArray

Points = NDArray[np.float64]
Directions = tuple[Points, Points, Points]
PELVIS, CHEST, HEAD = range(3)
HIP, KNEE, ANKLE, TOE, SHOULDER, ELBOW, WRIST, HAND, SHOE_AXIS, GRIP_AXIS = range(10)
RIGHT, UP, FORWARD = np.eye(3)
SOLE = np.array([0, -0.044, 0.160])
PALM = np.array([0, -0.012, 0.069])


def unit(v: ArrayLike) -> Points:
    length = np.linalg.norm(v)
    if length < 1e-7:
        raise ValueError("Degenerate joint direction")
    return v / length


def joint(start: Points, end: Points, pole: ArrayLike, upper: float, lower: float) -> Points:
    direction = unit(end - start)
    distance = np.linalg.norm(end - start)
    if not abs(upper - lower) < distance <= upper + lower + 0.0001:
        raise ValueError(f"Unreachable endpoint {end}, distance {distance}")
    along = (upper**2 - lower**2 + distance**2) / (2 * distance)
    bend = unit(pole - direction * np.dot(direction, pole))
    return start + along * direction + np.sqrt(max(0, upper**2 - along**2)) * bend


def sagittal(radians: float) -> Points:
    return np.array([0, cos(radians), sin(radians)])


def ease(t: float, start: float, end: float) -> float:
    """Minimum-jerk reach between two stationary poses."""
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u**3 * (10 - 15 * u + 6 * u**2)


def glide(t: float, *, ramp: float) -> float:
    """Ramp speed smoothly at both ends of a unit interval, holding it steady in between."""
    edge = max(0.0, min(t, 1 - t))
    if edge < ramp:
        u = edge / ramp
        travel = ramp * u**3 * (1 - 0.5 * u)
    else:
        travel = edge - 0.5 * ramp
    phase = travel / (1 - ramp)
    return phase if t <= 0.5 else 1 - phase


def sides(pose: Points) -> Iterator[tuple[int, Points]]:
    yield -1, pose[3:13]
    yield 1, pose[13:23]


def body(pelvis: ArrayLike, up: Points = UP, across: Points = RIGHT) -> Points:
    pose = np.zeros((24, 3))
    pose[PELVIS] = pelvis
    pose[CHEST] = pose[PELVIS] + 0.52 * up
    pose[HEAD] = pose[CHEST] + 0.218 * up
    for sign, side in sides(pose):
        side[HIP] = pose[PELVIS] + sign * 0.105 * across
        side[SHOULDER] = pose[CHEST] + sign * 0.185 * across
    return pose


def arm(side: Points, upper: Points, lower: Points, thumb: Points | None = None) -> None:
    """Place the arm along unit directions. Specify a thumb for sideways reaches."""
    side[ELBOW] = side[SHOULDER] + 0.30 * upper
    side[WRIST] = side[ELBOW] + 0.28 * lower
    side[HAND] = side[WRIST] + 0.07 * lower
    axis = np.cross(lower, RIGHT) if thumb is None else thumb - np.dot(thumb, lower) * lower
    side[GRIP_AXIS] = unit(axis)


def reach(side: Points, wrist: ArrayLike, pole: ArrayLike, hand: Points | None = None) -> None:
    side[WRIST] = wrist
    side[ELBOW] = joint(side[SHOULDER], side[WRIST], pole, 0.30, 0.28)
    direction = hand if hand is not None else side[WRIST] - side[ELBOW]
    side[HAND] = side[WRIST] + 0.07 * unit(direction)


def grip(side: Points, center: ArrayLike, pole: ArrayLike, axis: ArrayLike) -> None:
    """Solve to the bar through a straight wrist, including the 7 cm palm."""
    side[HAND] = center
    side[ELBOW] = joint(side[SHOULDER], side[HAND], pole, 0.30, 0.35)
    side[WRIST] = side[ELBOW] + 0.8 * (side[HAND] - side[ELBOW])
    side[GRIP_AXIS] = unit(axis)


def stance(side: Points, ankle: ArrayLike, pole: ArrayLike, foot: Points = SOLE) -> None:
    side[ANKLE] = ankle
    side[KNEE] = joint(side[HIP], side[ANKLE], pole, 0.43, 0.43)
    side[TOE] = side[ANKLE] + foot


def kneel(side: Points, knee: Points, *, heel_lift: float = 0, toe_drop: float = 0) -> None:
    """Angles relative to a resting shin with the instep touching the mat."""
    side[KNEE] = knee
    side[ANKLE] = knee - 0.43 * sagittal(pi / 2 + 0.093 + heel_lift)
    side[TOE] = side[ANKLE] - np.linalg.norm(SOLE) * sagittal(pi / 2 - 0.367 - toe_drop)
    side[SHOE_AXIS] = RIGHT


def reflect(track: Points) -> Points:
    mirrored = track[:, [0, 1, 2, *range(13, 23), *range(3, 13), 23]] * [-1, 1, 1]
    # Shoe axes always point along the model's transverse axis, independent of side.
    mirrored[:, [11, 21]] *= -1
    return mirrored


def phases(*stops: tuple[float, float]) -> Callable[[float], float]:
    """Blend phase/value pairs with zero velocity and acceleration at each stop."""
    segments = tuple(pairwise(stops))
    if not segments or stops[0][0] != 0 or stops[-1][0] != 1:
        raise ValueError("A motion must span the full cycle")
    if any(start >= end for (start, _), (end, _) in segments):
        raise ValueError("Motion phases must increase")

    def value(t: float) -> float:
        for (start, a), (end, b) in segments:
            if t <= end:
                return a + (b - a) * ease(t, start, end)
        raise ValueError(f"Invalid phase: {t}")

    return value


def sample_cycle(motion: Callable[[float], Points], seconds: float) -> Points:
    """Bake one full phase, including the final contact for the loop check."""
    return np.stack([motion(t) for t in np.linspace(0, 1, round(144 * seconds) + 1)])


def bake(clip: dict, track: Points, camera: list[float]) -> None:
    def frames(poses: Points) -> list[list[float]]:
        return np.column_stack((poses.reshape(len(poses), 72), np.tile(camera, (len(poses), 1)))).tolist()

    clip["frames"] = frames(track)
    clip.pop("mirrored", None)
    if clip["alternating"] or "sideSet" in clip:
        clip["mirrored"] = frames(reflect(track))


QUARTERS = (0, 0.25, 0.50, 0.75)


class Demo(NamedTuple):
    key: str
    seconds: float
    yaw: float
    cues: list[str]
    stops: Sequence[float] = QUARTERS


class ClipOptions(TypedDict, total=False):
    prop: Literal["none", "single", "freeDumbbell", "pair", "shared", "shortBar", "hanging", "swing", "horns", "rack", "bell", "turnover",
                  "straps", "palmStraps", "heelStraps", "toeStraps", "rearCradle", "medicineBall", "freeMedicineBall", "battleRopes", "invertedRopes",
                  "thighBand", "calfBand", "ankleBand", "barbell", "hipDumbbell", "bandedHipDumbbell",
                  "resistanceTube", "splitTube", "jumpRope", "handBand", "rollingBall", "slamBall"]
    pairedBells: bool
    pairSize: Literal["compact", "regular", "large"]
    surface: Literal["mat", "floor", "bench", "incline", "reclined", "wall", "rower", "bike", "airBike", "step", "box",
                     "tallBox", "chair", "crossBench", "sealBench", "declineBench", "feetUpBoard", "headUpBoard",
                     "pullUpBar"]
    alternating: bool
    stepLength: float
    relaxedHands: bool
    fists: bool
    headOnMat: bool
    headTurn: Sequence[float]
    matOffset: float
    sideSet: Literal["hold", "reps"]
    spineBend: Sequence[float]
    lateralBend: Sequence[float]
    supported: bool
    warmupFor: str


def add_clip(
    library: dict, key: str, duration: float, poses: Sequence[Points] | Points,
    view: tuple[float, float, float, float, float], cues: list[str], *,
    stops: Sequence[float] = QUARTERS, **options: Unpack[ClipOptions],
) -> None:
    if key in library:
        raise ValueError(f"Duplicate motion ID: {key}")
    yaw, pitch, y, z, distance = view
    clip = {
        "id": key, "duration": duration, "cues": cues, "stops": stops,
        "azimuth": yaw, "elevation": pitch, "rearMargin": 0, "prop": "none",
        "matOffset": 0, "surface": "mat", "alternating": False,
        **options,
    }
    bake(clip, np.asarray(poses), [0, y, z, distance])
    library[key] = clip
