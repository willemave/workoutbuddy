"""Shape the shoe over the same rolling contact patch used by the step solver."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from mesh_shapes import (
    PALETTE, MeshPart, bell, extract_sdf_shell, make_loft,
    sd_capsule, sd_ellipsoid, smax, smin, stitch, tint,
)

NAVY = (0.087, 0.124, 0.204)
ORANGE = (0.984, 0.399, 0.081)
CORAL = (0.920, 0.330, 0.380)


def _sock(cx: float, tag: str) -> MeshPart:
    # Narrow the ribbing into the leg, then turn the binding over the edge.
    profile = np.array([
        [43, 0, 11, 11], [49, 0, 23, 23], [58, 0, 32, 32],
        [69, 0, 37, 37], [80, 0, 40, 40], [89, 0, 40, 42],
        [94, 0, 40, 42], [96, 0, 39, 42],
        [97, 0, 38, 41], [100, 0, 38, 40], [115, -1, 39, 40],
        [119, -1, 40, 41], [121, -1, 40, 41], [126, -1, 40, 41],
        [128, -1, 40, 41], [133, -1, 40, 41], [137, -1, 37, 39],
    ]) * 0.001
    angle = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rings = [np.column_stack((cx + rx * np.sin(angle), np.full_like(angle, y), z + rz * np.cos(angle)))
             for y, z, rx, rz in profile]
    points, faces, colors, tag = make_loft(rings, PALETTE["sock"], tag)
    y = points[:, 1]
    tint(colors, NAVY, (0.097 - y) / 0.001)
    tint(colors, NAVY, (0.0045 - abs(y - 0.1235)) / 0.002)
    return points, faces, colors, tag


def _sole(cx: float, tag: str, accent: tuple[float, float, float] = ORANGE) -> MeshPart:
    def sole_sdf(x, y, z):
        mid = sd_capsule(x, y, z, cx, 0.015, -0.010, cx, 0.015, 0.162, 0.044, 0.049)
        heel = sd_ellipsoid(x, y, z, cx, 0.016, -0.016, 0.044, 0.017, 0.046)
        toe = sd_ellipsoid(x, y, z, cx, 0.015, 0.168, 0.048, 0.016, 0.048)
        s = smin(smin(mid, heel, 0.016), toe, 0.016)
        s = smax(s, -y, 0.002)
        return smax(s, y - 0.028, 0.004)

    points, faces, _, _ = extract_sdf_shell(
        sole_sdf, bounds=((cx - 0.08, cx + 0.08), (-0.015, 0.045), (-0.080, 0.240)),
        voxel=0.0045, reduction=0.74, color=PALETTE["shoe_sole"], tag=tag, smooth_iters=6,
    )
    # The rubber rises around the toe and heel. Insert the edge in
    # the sidewall so no material seam changes a planted vertex.
    height = points[:, 1] - 0.010 * bell(points[:, 2] - 0.222, 0.025)
    height -= 0.005 * bell(points[:, 2] + 0.066, 0.023)
    points, faces, _ = stitch(points, faces, height, [0.005, 0.008])
    # Angle the lateral forefoot grooves towards the fifth metatarsal.
    across = (points[:, 0] - cx) * np.sign(cx)
    field = points[:, 2] + 0.32 * np.maximum(across, 0)
    slots = [0.01, 0.109, 0.140, 0.171]
    levels = [s + delta for s in slots for delta in (-0.004, 0, 0.004)]
    points, faces, tread = stitch(points, faces, field, levels)
    _, y, z = points.T
    edge = y - 0.010 * bell(z - 0.222, 0.025) - 0.005 * bell(z + 0.066, 0.023)
    colors = np.tile(PALETTE["shoe_sole"], (len(points), 1))
    rubber = np.clip((0.008 - edge) / 0.003, 0, 1)
    tint(colors, (0.166, 0.189, 0.262), rubber)
    tint(colors, accent, rubber * np.clip((0.014 - tread) / 0.006, 0, 1))
    gaps = np.min(abs(tread[:, None] - slots), axis=1)
    tint(colors, (0.58, 0.54, 0.47), rubber * np.clip((0.004 - gaps) / 0.003, 0, 1))
    return points, faces, colors, tag


def _upper(cx: float, tag: str, accent: tuple[float, float, float] = ORANGE) -> MeshPart:
    # Distance forward, half-width, instep and base heights in millimetres.
    # The dorsal toe cap supports the foot in kneeling poses.
    profile = np.array([
        [-60, 5, 60, 52], [-57, 18, 73, 37], [-49, 29, 89, 24],
        [-34, 39, 98, 21], [-18, 43, 99, 21], [4, 43, 95, 21],
        [25, 42, 106, 21], [40, 42, 111, 21], [65, 42, 102, 21],
        [96, 43, 91, 21], [129, 45, 78, 21], [154, 46, 68, 21],
        [178, 44, 62, 21], [194, 38, 58, 21], [205, 28, 52, 22],
        [211, 18, 46, 24], [215, 5, 39, 30],
    ])
    # Densest at the eyelets. Each diagonal lace sits proud of the tongue.
    depth = np.r_[-60, -59, -57, -54, np.arange(-50, 44, 5), np.arange(44, 136, 2),
                  np.arange(136, 195, 5), 195, 200, 205, 208, 211, 213, 215]
    width, top, bottom = PchipInterpolator(profile[:, 0], profile[:, 1:])(depth).T
    section = np.array([
        [0, 1], [0.08, 0.997], [0.16, 0.99], [0.24, 0.978], [0.32, 0.958],
        [0.40, 0.934], [0.48, 0.90], [0.55, 0.87], [0.60, 0.84], [0.65, 0.81],
        [0.72, 0.755], [0.81, 0.675], [0.90, 0.56], [0.97, 0.43], [1, 0.27],
        [0.99, 0.16], [0.95, 0.08], [0.88, 0.026], [0.72, 0.004], [0, 0],
    ])
    side, rise = np.vstack([section, section[-2:0:-1] * [-1, 1]]).T
    x = width[:, None] * side
    y = bottom[:, None] + (top - bottom)[:, None] * rise
    z = np.broadcast_to(depth[:, None], x.shape)
    rings = np.stack((cx + x * 0.001, y * 0.001, z * 0.001), axis=-1).astype(np.float32)
    points, faces, _, _ = make_loft(rings, PALETTE["shoe_upper"], tag)
    heel = points[:, 2] + 0.63 * (points[:, 1] - 0.04)
    points, faces, heel = stitch(points, faces, heel, [0.037, 0.040, 0.050, 0.053])
    x, y, z = points.T
    x = np.abs(x - cx)
    colors = np.tile(PALETTE["shoe_upper"], (len(points), 1))
    tint(colors, NAVY, (0.043 - heel) / 0.005)
    collar = np.clip((y - 0.053 - 0.14 * z) / 0.008, 0, 1) * np.clip((0.055 - z) / 0.020, 0, 1)
    tint(colors, NAVY, collar)
    tint(colors, accent, (0.008 - abs(heel - 0.045)) / 0.003)
    toe = z + 0.37 * (0.06 - y) + 0.35 * x
    tint(colors, (0.81, 0.78, 0.735), (toe - 0.197) / 0.006)

    facing = np.clip((0.033 - x) / 0.006, 0, 1) * np.clip((y - 0.048) / 0.01, 0, 1)
    facing *= np.clip((z - 0.032) / 0.014, 0, 1) * np.clip((0.140 - z) / 0.016, 0, 1)
    tint(colors, (0.39, 0.40, 0.45), facing)
    lace = np.zeros(len(points))
    for row in (0.058, 0.076, 0.094, 0.112):
        lace = np.maximum(lace, np.clip((0.004 - abs(abs(z - row) - 0.29 * x)) / 0.0025, 0, 1))
    lace *= facing * np.clip((0.027 - x) / 0.004, 0, 1)
    y += 0.0029 * lace
    eyelets = np.hypot(x - 0.025, (z - 0.050 + 0.009) % 0.018 - 0.009)
    tint(colors, NAVY, facing * np.clip((0.005 - eyelets) / 0.003, 0, 1))
    tint(colors, (1, 0.984, 0.903), lace)
    return points, faces, colors, tag


def footwear(sign: float, female: bool = False) -> list[MeshPart]:
    cx = sign * 0.105
    leg = "leg_neg" if sign < 0 else "leg_pos"
    shoe = "shoe_neg" if sign < 0 else "shoe_pos"
    accent = CORAL if female else ORANGE
    return [_sock(cx, leg), _sole(cx, shoe, accent), _upper(cx, shoe, accent)]
