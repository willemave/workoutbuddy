"""Plan unweighted flight in SI units. All computation happens before packing."""

from math import cos, sin

import numpy as np
from scipy.interpolate import BPoly, CubicHermiteSpline, PchipInterpolator

from kinematics import Points, ease


def keyframes(keys: list, times: Points) -> Points:
    """Monotone through each interval, with stationary start and finish."""
    table = np.array(keys)
    knots = table[:, 0]
    values = table[:, 1:]
    slopes = PchipInterpolator(knots, values).derivative()(knots)
    slopes[[0, -1]] = 0
    samples = CubicHermiteSpline(knots, values, slopes, extrapolate=False)(times)
    # Evaluation at the far end of the last cubic can round away from the
    # authored endpoint. Keep a closed loop bit-identical at the join.
    samples[times == knots[-1]] = values[-1]
    return samples


def forefoot(angle: float) -> Points:
    """The metatarsal stays planted while the heel rises through angle radians."""
    return np.array([0, -0.044 * cos(angle) - 0.16 * sin(angle), 0.16 * cos(angle) - 0.044 * sin(angle)])


def ankle_offset(angle: float) -> tuple[float, float]:
    """Height and forward travel of the ankle as the shoe rocks on the ground."""
    if angle < 0:
        # The last flat tread vertex is 53 mm behind the ankle.
        return 0.08 * cos(angle) - 0.053 * sin(angle), 0.08 * sin(angle) + 0.053 * (cos(angle) - 1)
    _, y, z = forefoot(angle)
    return 0.036 - y, 0.16 - z


def crouch_pole(sign: int, tilt: float, spread: float) -> Points:
    # Open the knees as the trunk folds between the thighs.
    outward = 0.25 + (spread - 0.25) * ease(tilt, 36, 87)
    return np.array([sign * outward, -0.55, 1])


def jump_height(times: Points, release: float, catch: float) -> Points:
    # Force-plate peaks occur about 106 ms before release and 96 ms after
    # contact. Match height, velocity and acceleration to free flight at both
    # ends, with separate rates of unloading and braking (last derivative).
    gravity = 9.80665
    duration = catch - release
    launch, landing = 1.11, 1.08
    velocity = (landing - launch) / duration + gravity * duration / 2
    drive = BPoly.from_derivatives([0, 0.56, 0.89, release], [
        (1.023, 0, 0), (0.795, 0, 1.4), (0.9196, 1.011, 6.8), (launch, velocity, -gravity, -48),
    ])
    brake = BPoly.from_derivatives([catch, 1.45, 1.65, 2], [
        (landing, velocity - gravity * duration, -gravity, 323),
        (0.935, 0, 9.55), (0.994, 0.18, -1.6), (1.023, 0, 0),
    ])
    air = times - release
    y = launch + velocity * air - gravity * air**2 / 2
    y[times < release] = drive(times[times < release])
    y[times > catch] = brake(times[times > catch])
    return y
