"""Two dumbbells from the same stance, with the pull either side of standing up."""

from collections.abc import Callable
from functools import partial
from math import cos, pi, sin, sqrt

from bench import rear_fly, spider_curl, wide_row
from dumbbells import STANCE, curl_path
from kinematics import (
    ELBOW, FORWARD, GRIP_AXIS, RIGHT, SHOULDER, WRIST,
    Points, arm, ease, phases, sagittal, sides, unit,
)
from squats import SquatPath, planted
from upper_body import press_arm, rise_and_fall

ArmPath = Callable[[Points, int, float], None]
RDL = STANCE._replace(travel=(0.045, 0.20, 1.205))
DEEP = STANCE._replace(travel=(0.209, 0.194, 0.989))
FIXED = STANCE._replace(travel=(0.088, 0.183, 1.13))

pulse = phases((0, 0), (0.371, 1), (0.509, 0.808), (0.642, 1), (1, 0))
three = phases((0, 0), (0.21, 1), (0.352, 0.626), (0.487, 1), (0.623, 0.626), (0.765, 1), (1, 0))


def draw(side: Points, sign: int, lift: float) -> None:
    # MM-Fit, 516 interior rows. The wrist travels about half an arm
    # length up as the elbows separate by about a quarter of their span.
    angle = 0.121 + lift * 1.451
    upper = unit([sign * (0.274 + 0.257 * lift), -cos(angle), -sin(angle)])
    lower = unit([sign * (0.194 - 0.18 * lift), -1, 0.055 + 0.041 * lift])
    arm(side, upper, lower, FORWARD)


def underhand(side: Points, sign: int, lift: float) -> None:
    angle = 0.136 + 1.274 * lift
    upper = unit([sign * (0.218 + 0.138 * lift), -cos(angle), -sin(angle)])
    lower = unit([sign * (0.069 - 0.084 * lift), -1, 0.064 + 0.475 * lift + 0.132 * sin(pi * lift)])
    arm(side, upper, lower, sign * RIGHT + 0.095 * FORWARD)


def toward_waist(side: Points, sign: int, lift: float) -> None:
    # The underhand grip brings the inner plates past the knees before the elbows draw back.
    angle = -0.068 + 1.487 * lift
    upper = unit([sign * 0.34, -cos(angle), -sin(angle)])
    lower = unit([sign * 0.185, -1, 0.225 + 0.508 * lift + 0.332 * sin(pi * lift)])
    arm(side, upper, lower, sign * RIGHT + 0.095 * FORWARD)


def along_shins(side: Points, sign: int, _: float) -> None:
    arm(side, unit([sign * 0.033, -1, -0.214]), unit([sign * -0.07, -1, -0.102]), -sign * RIGHT + 0.11 * FORWARD)


def outside_knees(side: Points, sign: int, _: float, *, width: float = 0.272) -> None:
    arm(side, unit([sign * width, -1, -0.192]), unit([sign * 0.193, -1, -0.081]), FORWARD)


def from_hang(side: Points, sign: int, amount: float, curl: float = 0) -> None:
    # Match the shared grip exactly where consecutive lifts meet.
    neutral = curl_path(sign, curl, 0, 0)
    target = unit(side[ELBOW] - side[SHOULDER]), unit(side[WRIST] - side[ELBOW]), side[GRIP_AXIS]
    arm(side, *(unit((1 - amount) * a + amount * b) for a, b in zip(neutral, target, strict=True)))


def hinged(base: SquatPath, depth: float, pull: ArmPath, lift: float) -> Points:
    pitch = base.standing[2] + base.travel[2] * depth
    pose = base.pose(depth)
    for sign, side in sides(pose):
        side[SHOULDER] += 0.017 * lift * sagittal(pitch - pi / 2)
        pull(side, sign, lift)
        if depth < 1:
            from_hang(side, sign, depth)
    return pose


def stiff_leg(t: float) -> Points:
    # Solve the height for a constant small bend in both knees.
    depth = rise_and_fall(t, 0.525)
    pitch = 0.016 + 1.342 * depth
    back = 0.276 * sin(pitch) - 0.049
    height = 0.08 + sqrt((0.86 * cos(0.12))**2 - (STANCE.width - 0.105)**2 - back**2)
    pose = planted(height, back, pitch, STANCE.width, STANCE.turnout, STANCE.knees)
    for sign, side in sides(pose):
        along_shins(side, sign, 0)
        from_hang(side, sign, depth)
    return pose


def hold(t: float, *, pull: ArmPath, base: SquatPath = FIXED) -> Points:
    return hinged(base, 1, pull, rise_and_fall(t, 0.457))


def lower(t: float, *, base: SquatPath, hands: ArmPath, pulsing: bool = False) -> Points:
    return hinged(base, pulse(t) if pulsing else rise_and_fall(t, 0.525), hands, 0)


def pull_low(t: float, *, base: SquatPath, pull: ArmPath, triple: bool = False) -> Points:
    # Allow extra time in the hinge for three separate contractions.
    start, end = (0.193, 0.82) if triple else (0.28, 0.74)
    depth = ease(t, 0, start) - ease(t, end, 1)
    lift = 0.0
    if start <= t <= end:
        portion = (t - start) / (end - start)
        lift = three(portion) if triple else rise_and_fall(portion, 0.457)
    return hinged(base, depth, pull, lift)


def overhead(t: float) -> Points:
    pose = STANCE.pose(0)
    # Four distinct arcs with a stop at the shoulders on the way up and down.
    half = 2 * min(t, 1 - t)
    remaining = 1 - rise_and_fall(half, 0.5)
    lift = -remaining if half < 0.5 else remaining
    for sign, side in sides(pose):
        press_arm(side, sign, lift, "neutral")
        if lift < 0:
            from_hang(side, sign, ease(lift, -1, 0), 1 + lift)
    return pose


def bend_knees(t: float) -> Points:
    # Keep the bells outside the legs while changing from hinge to squat.
    if t < 0.38:
        return hinged(RDL, ease(t, 0, 0.38), outside_knees, 0)
    if t > 0.65:
        return hinged(STANCE, 1 - ease(t, 0.65, 1), outside_knees, 0)
    squat = ease(t, 0.38, 0.65)
    travel = tuple(a * (1 - squat) + b * squat for a, b in zip(RDL.travel, STANCE.travel, strict=True))
    return hinged(STANCE._replace(travel=travel), 1, outside_knees, 0)


HINGES: dict[str, Callable[[float], Points]] = {
    "rdl": partial(lower, base=RDL, hands=along_shins),
    "deadlift": partial(lower, base=DEEP, hands=outside_knees),
    "deadlift_squat": partial(lower, base=STANCE._replace(travel=(0.353, 0.206, 0.94)),
                              hands=partial(outside_knees, width=0.341)),
    "pulse_deadlift": partial(lower, base=DEEP, hands=outside_knees, pulsing=True),
    "rdl_row": partial(pull_low, base=RDL, pull=draw),
    "reverse_row": partial(pull_low, base=RDL, pull=underhand),
    "rdl_wide": partial(pull_low, base=RDL, pull=wide_row),
    "rdl_pulses": partial(pull_low, base=RDL, pull=draw, triple=True),
    "deadlift_row": partial(pull_low, base=DEEP, pull=draw),
    "hinge_fly": partial(pull_low, base=RDL, pull=rear_fly),
    "fixed_fly": partial(hold, pull=rear_fly),
    "fixed_curl": partial(hold, pull=spider_curl),
    "fixed_row": partial(hold, pull=draw),
    "reverse_hold": partial(hold, base=STANCE._replace(travel=(0.12, 0.184, 0.829)), pull=toward_waist),
    "fixed_wide": partial(hold, pull=wide_row),
    "curl_press": overhead,
    "hinge_squat": bend_knees,
}
