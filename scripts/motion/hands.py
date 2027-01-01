"""Shape the back of the hand separately from the pads that contact a bar or mat."""

import numpy as np

from mesh_shapes import PALETTE, MeshPart, bell, extract_sdf_shell, sd_box_round, sd_capsule, smax, smin, tint

# Spread, tip centre, relative breadth. The two outer digits narrow
# progressively (Rogers et al., Ergonomics 2008, tables 1 and 3).
FINGERS = (
    (0.029, 0.911, 1.00),
    (0.010, 0.921, 1.01),
    (-0.010, 0.915, 0.94),
    (-0.029, 0.900, 0.84),
)


def _distance(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    # The metacarpals fan out from a rounded wrist. Curve the dorsum
    # across them, leaving palm depth unchanged along the handle.
    fan = np.clip((x - 0.775) / 0.060, 0, 1)
    arch = (0.003 + 0.003 * fan) * (z / 0.040) ** 2
    arch += 0.009 * np.clip((x - 0.809) / 0.038, 0, 1) ** 2
    top = np.clip((y - 1.437) / 0.020, 0, 1)
    palm = sd_box_round(x, y + top * arch, z, 0.809, 1.442, 0,
                        0.025, 0.006, 0.015 + 0.009 * fan, 0.017)
    heel = sd_capsule(x, y, z, 0.765, 1.448, 0, 0.799, 1.4404, 0, 0.030, 0.024)
    wrist = sd_capsule(x, y, z, 0.690, 1.45, 0, 0.765, 1.45, 0, 0.0304, 0.028)
    heel = smin(heel, smax(wrist, 0.697 - x, 0.006), 0.006)
    thumb = sd_capsule(x, y, z, 0.789, 1.438, 0.023, 0.836, 1.429, 0.064, 0.016, 0.011)
    hand = smin(smin(palm, heel, 0.009), thumb, 0.012)
    for offset, tip, width in FINGERS:
        lateral = offset * (1 + 0.08 * np.clip((x - 0.833) / 0.032, 0, 1)
                             + 0.20 * np.clip((x - 0.865) / (tip - 0.865), 0, 1))
        finger_z = (z - lateral) / width
        base = sd_capsule(x, y, finger_z, 0.833, 1.441, 0, 0.865, 1.436, 0, 0.013, 0.010)
        digit = sd_capsule(x, y, finger_z, 0.865, 1.436, 0, tip, 1.442, 0, 0.010, 0.008)
        hand = smin(hand, smin(base, digit, 0.004), 0.004)
    return hand


def hand_shell(sign: float) -> MeshPart:
    points, faces, colors, tag = extract_sdf_shell(
        _distance,
        bounds=((0.68, 0.95), (1.39, 1.50), (-0.06, 0.095)),
        voxel=0.0025,
        reduction=0.53,
        color=PALETTE["skin"],
        tag="hand_neg" if sign < 0 else "hand_pos",
        smooth_iters=6,
    )
    x, y, z = points.T
    # Round out the hypothenar pad on the outer edge of the palm.
    pad = bell(x - 0.799, 0.019) * bell(z + 0.017, 0.009)
    y -= 0.0013 * pad * np.clip((1.427 - y) / 0.007, 0, 1)
    dorsal = np.clip((y - 1.439) / 0.010, 0, 1)
    # Extensor tendons converge at the wrist and widen over the knuckles.
    for offset, tip, width in FINGERS:
        ridge = z - offset * np.clip((x - 0.716) / 0.13, 0, 1.05)
        knuckle = bell(ridge, 0.009) * bell(x - 0.845, 0.011)
        y += dorsal * (0.0042 * knuckle + 0.0018 * bell(ridge, 0.0045) * bell(x - 0.812, 0.037))
        tint(colors, (0.87, 0.43, 0.32), 0.38 * dorsal * knuckle)
        joint = bell(x - 0.883, 0.003) * bell(z - 1.16 * offset, 0.008)
        y += 0.0008 * joint * np.clip((y - 1.440) / 0.004, 0, 1)
        tint(colors, (0.76, 0.36, 0.27), 0.35 * joint)
        nail = ((x - tip + 0.001) / 0.007) ** 4 + ((z - offset * 1.26) / (0.006 * width)) ** 2
        tint(colors, (0.965, 0.688, 0.522), np.clip((y - 1.444) / 0.003, 0, 1) * np.clip(2 - nail, 0, 1))
    edge = np.clip((y - 1.434) / 0.006, 0, 1)
    thumb_nail = ((x - 0.833) / 0.008) ** 2 + ((z - 0.063) / 0.0085) ** 2
    tint(colors, (0.965, 0.688, 0.522), edge * np.clip(1.7 - thumb_nail, 0, 1))
    tint(colors, (0.92, 0.550, 0.385), np.clip((1.438 - y) / 0.019, 0, 1))
    if sign < 0:
        x *= -1
        faces = faces[:, [0, 2, 1]]
    return points, faces, colors, tag


def smooth_wrist_normals(vertices: np.ndarray, normals: np.ndarray) -> None:
    """Match the forearm's radial normal across the circular rolling seam."""
    x, y, z = vertices.T
    distance = np.abs(x)
    turn = (distance > 0.703) & (distance < 0.727)
    radial = np.column_stack([y[turn].astype(float) - 1.45, z[turn]])
    radius = np.linalg.norm(radial, axis=1)
    outward = radial / np.maximum(radius[:, None], 1e-7)
    target = np.column_stack([0.064 * np.sign(x[turn]), outward])
    weight = np.clip((radius - 0.016) / 0.013, 0, 1) * np.clip((0.727 - distance[turn]) / 0.009, 0, 1)
    normals[turn] += weight[:, None] * (target - normals[turn])
    normals[turn] /= np.linalg.norm(normals[turn], axis=1, keepdims=True)
