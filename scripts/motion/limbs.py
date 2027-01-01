"""Generate the athlete's arm and leg contours around each joint."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from footwear import footwear
from hands import hand_shell
from mesh_shapes import PALETTE, MeshPart, bell, make_loft, tint


def _upper_arm(x: np.ndarray, side: np.ndarray, front: np.ndarray) -> np.ndarray:
    # Biceps and brachialis taper into the elbow at different heights.
    biceps = bell(x - 0.385, 0.041) * bell(side - 0.09, 0.56)
    brachialis = bell(x - 0.424, 0.027) * bell(front - 0.13, 0.34)
    groove = bell(x - 0.405, 0.051) * bell(abs(side) - 0.73, 0.18)
    triceps = bell(x - 0.396 - 0.019 * side, 0.037) * bell(abs(side) - 0.55, 0.24)
    tendon = bell(x - 0.442, 0.023) * bell(side, 0.4)
    return (np.maximum(front, 0) * (0.006 * biceps - 0.0036 * groove)
            + np.maximum(side, 0) * 0.0028 * brachialis
            + np.maximum(-front, 0) * (0.005 * triceps - 0.0022 * tendon))


def _forearm(x: np.ndarray, side: np.ndarray, front: np.ndarray) -> np.ndarray:
    # The brachioradialis runs diagonally from above the elbow towards
    # the thumb. The extensor mass lies behind it, tapering at midshaft.
    condyle = bell(x - 0.472 - 0.003 * side, 0.014) * bell(front + 0.30, 0.36)
    ridge = bell(x - 0.542, 0.053) * bell(side - 0.71 + 4 * (x - 0.54), 0.29)
    flexor = bell(x - 0.545, 0.044) * bell(side + 0.43, 0.4)
    extensor = bell(x - 0.562, 0.052) * bell(front + 0.77 - 1.5 * (x - 0.535), 0.2)
    ulna = bell(x - 0.598, 0.072) * bell(side + 0.48, 0.21)
    return (0.003 * condyle
            + np.maximum(front, 0) * (0.005 * ridge + 0.0032 * flexor)
            + np.maximum(side, 0) * 0.0027 * extensor
            - np.maximum(-front, 0) * 0.0032 * ulna)


def build_arm_and_hand(sign: float, female: bool = False) -> list[MeshPart]:
    # Distance, vertical and forward offsets, then radii in mm.
    profile = np.array([
        [308, 0, 0, 35, 35], [335, 3, 2, 45, 44],
        [365, 6, 5, 49, 49], [385, 6, 4, 50, 49], [412, 4, 3, 46, 46],
        [438, 4, 1, 42, 41], [460, 1, 0, 41, 40],
        [474, 0, -1, 41, 40], [485, 0, -2, 40, 39],
        [502, 1, -1, 40, 40], [522, 2, 1, 43, 41],
        [545, 3, 3, 45, 43], [566, 3, 3, 44, 42],
        [615, 1, 3, 39, 37], [664, 0, 0, 34, 32],
        [690, 0, 0, 32, 31], [707, 0, 0, 30, 30],
        [714, 0, 0, 29.5, 29.5], [721, 0, 0, 27, 27],
    ])
    if female:
        # Slimmer upper arms while keeping forearm/elbow radii intact for wall-slide,
        # diagonal-getup, side-plank-dip, trx-runner, kettlebell-rack, and hand grips.
        scales = np.array([
            0.94, 0.91, 0.90, 0.90, 0.91, 0.94, 0.97,
            0.99, 1.00, 1.00, 1.00, 1.00, 1.00,
            1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
        ])
        profile[:, 3:] *= scales[:, None]
        profile[:, 1:3] *= np.where(profile[:, 0:1] < 470, 0.72, 1.0)
    lengths = np.r_[308, 320, np.arange(335, 437, 8), np.arange(443, 528, 6),
                    np.arange(531, 689, 8), 690, 699, 707, 714, 721]
    x = lengths[:, None] * 0.001
    dy, dz, ry, rz = PchipInterpolator(profile[:, 0], profile[:, 1:])(lengths).T[:, :, None] * 0.001
    angle = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    side, front = np.sin(angle), np.cos(angle)
    if female:
        depth = 0.45 * _upper_arm(x, side, front) + 0.95 * _forearm(x, side, front)
    else:
        depth = _upper_arm(x, side, front) + _forearm(x, side, front)
    y = 1.450 + dy + (ry + depth) * side
    z = dz + (rz + depth) * front
    rings = np.stack(np.broadcast_arrays(sign * x, y, z), axis=-1)
    tag = "arm_neg" if sign < 0 else "arm_pos"
    points, faces, colors, _ = make_loft(rings, PALETTE["skin"], tag)
    x, _, z = points.T
    elbow = bell(abs(x) - 0.486, 0.031) * np.clip(-z / 0.04, 0, 1)
    tint(colors, (0.80, 0.412, 0.305), 0.34 * elbow)
    return [(points, faces, colors, tag), hand_shell(sign)]


def _calf(y: np.ndarray, outside: np.ndarray, front: np.ndarray) -> np.ndarray:
    # The inner calf belly hangs lower. Leave a groove between the
    # heads of the gastrocnemius and a narrower ridge at the Achilles.
    inner = bell(y - 0.333, 0.065) * bell(outside + 0.63, 0.43)
    outer = bell(y - 0.365, 0.046) * bell(outside - 0.54, 0.4)
    groove = bell(y - 0.367, 0.058) * bell(outside + 0.12, 0.26)
    soleus = bell(y - 0.266, 0.04) * bell(abs(outside) - 0.86, 0.27)
    achilles = bell(y - 0.21, 0.051) * (bell(outside, 0.20) - 0.70)
    posterior = 0.007 * inner + 0.0058 * outer - 0.0016 * groove + 0.005 * achilles
    ridge = bell(y - 0.31, 0.093) * bell(outside + 0.12, 0.15)
    tibialis = bell(y - 0.339, 0.062) * bell(outside - 0.60, 0.31)
    return (np.maximum(-front, 0) * posterior + 0.003 * soleus
            + np.maximum(front, 0) * (0.0024 * ridge + 0.0026 * tibialis))


def _knee(y: np.ndarray, outside: np.ndarray, front: np.ndarray) -> np.ndarray:
    # The inner quad meets the upper edge of the kneecap. The outer
    # quad reaches its widest point farther up the thigh.
    medial = bell(y - 0.568, 0.033) * bell(outside + 0.57, 0.31)
    lateral = bell(y - 0.592, 0.044) * bell(outside - 0.82, 0.26)
    pole = 0.43 + 3.6 * (y - 0.503)
    edges = bell(y - 0.506, 0.025) * bell(abs(outside) - pole, 0.176)
    tendon = bell(y - 0.556, 0.029) * bell(outside - 0.17, 0.25)
    hamstrings = bell(y - 0.564, 0.054) * bell(abs(outside) - 0.62, 0.3)
    crease = bell(y - 0.503, 0.023) * bell(outside, 0.42)
    patella = 0.0038 * edges + 0.0004 * bell(y - 0.467, 0.016)
    anterior = 0.0067 * medial + 0.005 * lateral - 0.0024 * tendon - patella
    return (np.maximum(front, 0) * anterior
            + np.maximum(-front, 0) * (0.007 * hamstrings - 0.0022 * crease))


def build_leg_sock_shoe(sign: float, female: bool = False) -> list[MeshPart]:
    # Height, forward offset and radii in mm. Keep the knee contact
    # landmarks at 475 and 535 and the top ring inside the shorts.
    profile = np.array([
        [108, 0, 33, 34], [155, -2, 35, 37], [225, -7, 39, 44],
        [300, -13, 52, 56], [350, -14, 57, 59], [380, -12, 56, 58],
        [421, -3, 50, 51], [440, 0, 48, 51], [462, 5, 49, 52],
        [475, 6, 50, 53], [490, 6, 53, 54], [505, 6, 54, 56],
        [518, 8, 54, 56], [535, 8.5, 55, 59.5], [560, 8, 58, 61],
        [590, 7, 62, 65.5], [630, 7, 68, 70], [665, 6, 71, 74],
        [680, 5, 69, 72], [695, 4, 66, 70], [710, 4, 62, 64],
    ])
    if female:
        # Slimmer ankles and calves with smooth athletic thighs; preserve knee contact
        # landmarks at 475..535 mm and LegBand thigh sections.
        rx_scale = np.array([
            0.89, 0.88, 0.87, 0.87, 0.87, 0.88, 0.90, 0.92, 0.96,
            1.00, 1.00, 1.00, 1.00, 1.00, 0.99, 1.00, 1.01, 1.01,
            1.01, 1.01, 1.00,
        ])
        rz_scale = np.array([
            0.90, 0.89, 0.88, 0.88, 0.88, 0.89, 0.91, 0.93, 0.97,
            1.00, 1.00, 1.00, 1.00, 1.00, 0.98, 0.99, 1.00, 1.00,
            1.00, 1.00, 1.00,
        ])
        profile[:, 2] *= rx_scale
        profile[:, 3] *= rz_scale
    heights = np.r_[np.arange(108, 455, 10), 462, 469, 475, np.arange(481, 536, 6),
                    np.arange(543, 665, 9), 665, 673, 680, 688, 695, 702, 710][::-1]
    y = heights[:, None] * 0.001
    offset, rx, rz = PchipInterpolator(profile[:, 0], profile[:, 1:])(heights).T[:, :, None] * 0.001
    angle = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    outside, front = np.sin(angle), np.cos(angle)
    relief = 0.42 if female else 1.0
    depth = relief * (_calf(y, outside, front) + _knee(y, outside, front))
    # Continue the outer quad past the kneecap, then taper under the side seam.
    depth -= 0.004 * bell(y - 0.678, 0.031) * np.maximum(outside, 0)**2
    lateral = 0.004 * bell(y - 0.542, 0.036) * np.maximum(outside, 0)**2
    x = sign * (0.105 + (rx + depth) * outside + lateral)
    z = offset + (rz + depth) * front
    rings = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    tag = "leg_neg" if sign < 0 else "leg_pos"
    points, faces, colors, _ = make_loft(rings, PALETTE["skin"], tag)
    _, y, z = points.T
    cap = bell(y - 0.505, 0.034) * np.clip(z / 0.052, 0, 1)
    tint(colors, (0.84, 0.441, 0.324), 0.32 * cap)
    return [(points, faces, colors, tag), *footwear(sign, female=female)]
