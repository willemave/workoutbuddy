"""Contact-delimited keyframes for symmetric floor exercises."""

import numpy as np
from scipy.interpolate import CubicSpline

from dynamics import crouch_pole, forefoot
from kinematics import RIGHT, SHOE_AXIS, Points, body, reach, sagittal, sides, stance


def channel(segments: list[list[list[float]]], count: int, times: Points) -> Points:
    """Interpolate each moving phase separately so a planted limb stays still."""
    held = segments[0][0][1:]
    samples = np.tile(np.array(held, dtype=float), (len(times), 1))
    previous = 0
    for keys in segments:
        start, stop = keys[0][0], keys[-1][0]
        if not previous <= start < stop < count:
            raise ValueError("Overlapping or out-of-range motion phases")
        if held != keys[0][1:]:
            raise ValueError(f"Discontinuous contact at sample {start}")
        values = np.array(keys)
        curve = CubicSpline(values[:, 0], values[:, 1:], bc_type="clamped")
        moving = (times >= start) & (times < stop)
        samples[moving] = curve(times[moving])
        held = keys[-1][1:]
        samples[times >= stop] = held
        previous = stop
    return samples


def floor_channels(spec: dict, times: Points | None = None) -> Points:
    count = round(100 * spec["duration"]) + 1
    if times is None:
        times = np.arange(count)
    return np.column_stack([channel(spec[name], count, times) for name in ("pelvis", "toes", "heel", "wrists")])


def floor_pose(spec: dict, row: Points) -> Points:
    y, z, tilt, x, toe_y, toe_z, roll, wx, wy, wz, palm = row
    pose = body([0, y, z], sagittal(np.radians(tilt)))
    foot = forefoot(np.radians(roll))
    for sign, side in sides(pose):
        reflect = np.array([sign, 1, 1])
        toe = np.array([x * sign, toe_y, toe_z])
        stance(side, toe - foot, crouch_pole(sign, tilt, spec["kneeOut"]), foot)
        # The foot passes vertical during the hop. Its lateral axis stays fixed.
        side[SHOE_AXIS] = RIGHT
        wrist = [sign * wx, wy, wz]
        reach(side, wrist, spec["elbowPole"] * reflect, sagittal(np.radians(90 - palm)))
    return pose


def floor_track(spec: dict) -> Points:
    return np.stack([floor_pose(spec, row) for row in floor_channels(spec)])
