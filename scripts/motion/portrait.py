"""Original character sculpt. Local measurements are millimetres from the head pivot."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from mesh_shapes import PALETTE, MeshPart, bell, make_loft, tint

# Height, half breadth, front and back. Facial proportions use Zhuang &
# Bradtmiller, table VI (https://doi.org/10.1080/15459620500324727).
PROFILE = np.array([
    (-110,  5, 56,  42), (-106, 20, 73,  14), (-99, 34, 79,  -3),
    ( -89, 46, 81, -21), ( -78, 55, 78, -39), (-62, 61, 82, -55),
    ( -42, 67, 82, -69), ( -25, 71, 82, -78), (-11, 72, 80, -84),
    (   5, 72, 78, -90), (  22, 74, 83, -94), ( 39, 76, 84, -93),
    (  59, 73, 78, -88), (  76, 65, 69, -78), ( 89, 50, 53, -62),
    ( 100, 29, 31, -39), ( 105,  8,  6, -16),
])
section = PchipInterpolator(PROFILE[:, 0], PROFILE[:, 1:])


def _part(x: np.ndarray, y: np.ndarray, z: np.ndarray, color: str = "skin") -> MeshPart:
    rings = np.stack(np.broadcast_arrays(x, y + 1668, z), axis=-1)
    return make_loft(rings / 1000, PALETTE[color], "head")


def _lip_height(x: np.ndarray) -> np.ndarray:
    return -63 + 3.6 * (x / 25) ** 2 + 0.68 * bell(x - 6, 4.5)


def _front(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    width, front, back = np.moveaxis(section(y), -1, 0)
    lateral = x / width
    cosine = np.sqrt(np.maximum(0, 1 - lateral ** 2))
    depth = (front + back + (front - back) * cosine) / 2
    depth += 30 * lateral ** 2 * cosine ** 2
    depth += 3.95 * bell(x - 41, 24) * bell(y + 21, 24)
    depth += 1.28 * bell(x - 32, 16) * bell(y + 4, 2.1)
    depth += 1.65 * bell(x - 32, 16) * bell(y - 8, 2.2)
    depth += 1.95 * bell(x - 26, 29) * bell(y - 18, 12)
    depth -= 3.9 * bell(x - 31, 21) * bell(y - 2, 11)
    depth -= 0.85 * bell(x - 43, 22) * bell(y + 45, 20)
    depth += 1.36 * bell(x - 49, 16) * bell(y + 58, 24)
    # Bridge, tip, alar wings and philtrum.
    depth += 9.8 * bell(x, 9.7) * bell(y + 13, 23)
    depth += 14.25 * bell(x, 10.9) * bell(y + 30, 10.8)
    depth += 9.15 * bell(x - 12.9, 5.8) * bell(y + 33.8, 6.7)
    depth += 2.8 * bell(x, 4.4) * bell(y + 38, 4.4)
    depth -= 2.7 * bell(x - 8.7, 3.2) * bell(y + 38, 2.9)
    depth += 2.45 * bell(x, 18) * bell(y + 90, 13)
    depth -= 2.72 * bell(x, 9) * bell(y + 44, 4.6)
    depth += 1.65 * bell(x - 4, 3.5) * bell(y + 52, 7)
    lip = y - _lip_height(x)
    depth += (4.1 * bell(lip - 3.6, 4.8) + 3.8 * bell(lip + 4.2, 4.7)) * bell(x, 16)
    depth += 0.7 * bell(lip - 4, 2.4) * bell(x - 5, 3.2)
    depth -= 1.1 * bell(lip, 3.1) * bell(x - 24, 3.6)
    depth -= 0.5 * bell(lip, 1.5) * bell(x, 25)
    return depth


def _face(female: bool) -> MeshPart:
    # Concentrate rings at the eyelids and lips, where the relief is millimetres.
    angle = np.linspace(-np.pi, np.pi, 94, endpoint=False)
    angle -= 0.60 * np.sin(angle)
    y = np.r_[np.arange(-110, -82, 4), np.arange(-82, -69, 3), np.arange(-68, -57),
              np.arange(-56, -40, 3), np.arange(-38, 23, 2), np.arange(25, 106, 6)][:, None]
    width, front, back = np.moveaxis(section(y), -1, 0)
    x = width * np.sin(angle)
    cosine = np.cos(angle)
    z = (front + back + (front - back) * cosine) / 2
    z = np.where(cosine > 0, _front(np.abs(x), y), z)
    points, faces, colors, tag = _part(x, y, z)
    x, y, z = (points * 1000).T
    x = np.abs(x)
    y = y - 1668
    visible = np.clip((z - 10) / 25, 0, 1)
    if not female:
        jaw = np.clip((x * 0.62 - y - 73) / 17, 0, 1)
        chin = np.clip((-y - 72) / 9, 0, 1)
        stubble = 0.28 * np.maximum(jaw, chin) + 0.13 * bell(y + 52, 6) * bell(x, 24)
        tint(colors, (0.29, 0.21, 0.18), visible * stubble)
    tint(colors, (0.33, 0.16, 0.12), 0.14 * visible * bell(x - 14, 11) * bell(y + 50, 8))
    tint(colors, (0.89, 0.526, 0.401), 0.52 * visible * bell(x - 11, 11) * bell(y + 34, 5.6))
    tint(colors, (0.42, 0.21, 0.18), 0.22 * visible * bell(x - 31, 16) * bell(y + 7, 2.5))
    tint(colors, (0.72, 0.33, 0.24), 0.21 * visible * bell(x - 44, 27) * bell(y + 20, 20))
    tint(colors, (0.39, 0.15, 0.09), 0.44 * visible * bell(x - 31, 22) * bell(y - 5, 11))
    tint(colors, (0.31, 0.11, 0.08), 0.90 * visible * bell(x - 9, 3.4) * bell(y + 38.4, 2.1))
    lip = y - _lip_height(x)
    tint(colors, (0.635, 0.244, 0.17), 0.9 * visible * bell(lip, 6.25) * bell(x, 24))
    tint(colors, (0.88, 0.493, 0.37), 0.54 * visible * bell(lip + 3.3, 1.62) * bell(x, 13))
    tint(colors, (0.205, 0.069, 0.041), visible * bell(lip, 0.96) * np.clip((27 - x) / 6, 0, 1))
    tint(colors, (0.44, 0.20, 0.13), 0.33 * visible * bell(x - 24, 2.95) * bell(lip, 2.3))
    tint(colors, (0.38, 0.20, 0.16), 0.12 * visible * bell(y + 76, 3) * bell(x, 16))
    return points, faces, colors, tag


def _eye(side: float, female: bool) -> tuple[MeshPart, MeshPart, MeshPart]:
    # The 28 mm opening follows the socket. Corneal width is about 12 mm
    # (https://pmc.ncbi.nlm.nih.gov/articles/PMC13161299/).
    u = np.linspace(-0.981, 0.981, 35)[:, None]
    angle = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    x = 32 + 14.4 * u
    arc = (1 - u ** 2) ** 0.83
    y = 1 + 0.96 * u + arc * (0.43 + (4.7 - 0.74 * u) * np.sin(angle))
    z = _front(x, y) + 3.40 * arc * np.cos(angle) - 0.21
    eye = _part(side * x, y, z)
    points, _, colors, _ = eye
    horizontal = side * points[:, 0] * 1000 - 32
    vertical = points[:, 1] * 1000 - 1669.5
    radial = np.hypot(horizontal, vertical)
    colors[:] = (0.791, 0.750, 0.70)
    tint(colors, (0.67, 0.46, 0.36), 0.87 * np.clip((np.abs(horizontal) - 6.9) / 6.5, 0, 1))
    tint(colors, (0.54, 0.37, 0.28), 0.52 * np.clip((vertical + 1.5) / 6, 0, 1))
    tint(colors, (0.14, 0.081, 0.063), np.clip(6.22 - radial, 0, 1))
    tint(colors, (0.56, 0.316, 0.131), bell(radial - 4.45, 1.15) * np.clip((4 - vertical) / 9, 0, 1))
    tint(colors, (0.048, 0.031, 0.023), np.clip(3.32 - radial, 0, 1))
    tint(colors, (1, 1, 0.96), bell(horizontal + side * 1.91, 1.36) * bell(vertical - 1.48, 1.7))

    angle = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    y = 1 + 0.96 * u + (5.03 - 0.74 * u) * arc + (0.27 + 0.55 * arc) * np.sin(angle)
    z = _front(x, y) + 1.15 * arc + 0.93 * np.cos(angle)
    lid = _part(side * x, y, z, "hair")

    tint(lid[2], (0.44, 0.213, 0.14), 0.47)

    u = np.linspace(0, 1, 22)[:, None]
    x = 12.6 + 41 * u
    arch = 14.5 + 3.57 * np.sin(2.76 * u ** 1.4) - 2.8 * u ** 5
    radius = 0.32 + 2.57 * (1 - u ** 3) * (0.28 + np.sin(3.02 * u ** 0.63) * 0.92)
    if female:
        arch += 2 + 2.4 * bell(u - 0.69, 0.25)
        radius *= 0.72
    y = arch + radius * np.sin(angle)
    z = _front(x, y) + radius * 0.68 * np.cos(angle)
    brow = _part(side * x, y, z, "hair")
    tint(brow[2], (0.32, 0.184, 0.113), 0.73 + 0.25 * bell(np.abs(brow[0][:, 0]) - 0.012, 0.005))
    return eye, lid, brow


def _ear(side: float) -> MeshPart:
    # Helix outside the concha, with a softer earlobe below.
    angle = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    r = np.linspace(0.055, 1, 13)[:, None]
    y = -12 + 30 * r * np.sin(angle)
    z = -6 + (16.4 + 0.12 * (y + 12)) * r * np.cos(angle) - 0.23 * (y + 12)
    x = 77.35 - 0.295 * z + 3.64 * bell(r - 0.79, 0.111) - 5.3 * bell(r, 0.28) - 6.9 * r ** 6
    x += 3.35 * bell(y + 7, 14) * bell(z + 11 + 0.065 * (y + 9), 3.6)
    x += 4.8 * bell(y + 18, 5) * bell(z - 3, 4)
    edge = np.linspace(0.16, 1.0, 5)[:, None]
    rings = _part(side * np.vstack([x, x[-1:] - 16 * edge]),
                  np.vstack([y, -12 + (y[-1:] + 12) * (1 - 0.48 * edge ** 2)]),
                  np.vstack([z, -6 + (z[-1:] + 6) * (1 - 0.8 * edge ** 2)]))
    pts, _, colors, _ = rings
    y, z = pts[:, 1:].T * 1000
    tint(colors, (0.50, 0.22, 0.13), 0.85 * bell(y - 1654, 9) * bell(z + 4, 5))
    tint(colors, (0.61, 0.35, 0.225), 0.57 * bell(y - 1664, 15) * bell(z + 13, 4.0))
    return rings


def _hair(female: bool) -> MeshPart:
    a = np.linspace(-np.pi, np.pi, 148 if female else 184, endpoint=False)
    a -= 0.28 * np.sin(a)
    u = np.abs(a)
    hairline = PchipInterpolator(
        [0, 0.40, 0.66, 0.94, 1.16, 1.27, 1.50, 1.78, 1.99, 2.4, np.pi],
        [54, 57, 53, 43, 20, -10, 18, 9, -29, -63, -72],
    )(u)
    hairline += 5 * np.sin(3 * a) * bell(a, 1.0)
    hairline += (1.2 * np.sin(13 * a - 0.3) + 0.69 * np.sin(25 * a + 2)) * bell(a, 0.95)
    t = np.linspace(0, 1, 38)[:, None]
    height = 105 - (105 - hairline) * (1 - t) ** 1.52
    width, front, back = np.moveaxis(section(height), -1, 0)
    # Sweep the top away from a short part at the temple. The side fade lies close to the ear.
    ridge = a + (0.84 + 0.69 * np.cos(a)) * t + 0.09 * np.sin(4 * a + 4 * t) * bell(t, 0.65)
    crest = bell(a + 0.3, 1.3)
    part = bell(ridge - 0.73, 0.055) * bell(t, 0.46)
    locks = 21 * ridge + 1.06 * np.sin(5 * ridge) + 0.54 * np.sin(7 * ridge + 3 * t)
    texture = 0.49 * np.cos(locks) + 0.78 * np.cos(11 * ridge + 2 * t)
    relief = texture * np.sin(t * np.pi) * (0.19 + 1.35 * crest) - 3.2 * part
    volume = 1 - np.exp(-t * (8.75 + 8.25 * crest))
    sides = (6 + 4 * t + relief + 2.40 * bell(u - np.pi, 0.9)) * volume * bell(t, 1.35)
    sides -= 3.08 * bell(u - 1.63, 0.51) * bell(height - 46, 34) * volume
    x = (width + sides) * np.sin(a) - 8 * t ** 3
    y = height + (16.5 + 0.64 * relief) * t + 19.8 * crest * np.sin(np.pi * t) ** 1.5
    z = 0.5 * (front + back) + ((front - back) / 2 + 1.7 * sides) * np.cos(a)
    z += 26 * np.cos(a) * np.sin(a) ** 2 * np.maximum(np.cos(a), 0) * (1 - t)
    z += 10.8 * crest * volume * (1 - t) ** 2
    if female:
        # Pull the sides toward the crown and leave the nape clear of the neck.
        x += 8 * t ** 3
        y -= 13 * crest * np.sin(np.pi * t) ** 1.5 + 10 * t ** 2
        z -= 11 * t ** 3 * crest
    x = np.vstack([0.85 * x[:1], x])
    y = np.vstack([hairline, y])
    z = np.vstack([0.85 * z[:1], z])
    hair = _part(x, y, z, "hair")
    sheen = 0.22 * np.cos(27 * ridge + 1.3 * np.sin(5 * ridge)) + 0.31 * texture
    strand = (0.14 + 0.34 * crest + (0.29 + 0.71 * crest) * sheen - 0.68 * part) * volume
    tint(hair[2][1 + len(a):-1], (0.34, 0.235, 0.174), strand.ravel())
    fade = 0.68 * (1 - crest) * bell(t, 0.32)
    if not female:
        tint(hair[2][1 + len(a):-1], (0.66, 0.437, 0.305), fade.ravel())
    return hair


def _bun() -> MeshPart:
    # Keep the knot high enough to clear the mat in supine poses.
    a = np.linspace(-np.pi, np.pi, 48, endpoint=False)
    t = np.linspace(-1.49, 1.49, 25)[:, None]
    twist = 9 * a + 3 * t
    radius = np.cos(t) * (1 + 0.055 * np.cos(twist))
    knot = _part(47 * radius * np.sin(a), 82 + 32 * np.sin(t),
                 -73 + 31 * radius * np.cos(a), "hair")
    tint(knot[2][1:-1], (0.38, 0.24, 0.15), (0.22 + 0.2 * np.cos(twist)).ravel())
    return knot


def build_head_and_face(female: bool) -> list[MeshPart]:
    parts = [_face(female)]
    for side in (-1, 1):
        parts.extend([_ear(side), *_eye(side, female)])
    parts.append(_hair(female))
    if female:
        for points, _, _, _ in parts:
            x, y, z = points.T
            x *= 0.97 - 0.095 * bell(y - 1.59, 0.042)
            y += 0.006 * bell(y - 1.557, 0.052)
            z -= 0.004 * bell(y - 1.64, 0.026) * bell(z - 0.10, 0.019)
        parts.append(_bun())
    return parts


def build_neck_shell() -> MeshPart:
    # The jaw overhangs the throat. In profile the nape runs up to the
    # base of the skull. Rings give half breadth, front and back in mm.
    angle = np.linspace(-np.pi, np.pi, 48, endpoint=False)
    y = np.linspace(1432, 1622, 18)[:, None]
    profile = PchipInterpolator(
        [1432, 1475, 1504, 1534, 1567, 1594, 1622],
        [[66, 53, -57], [75, 57, -62], [68, 55, -63], [62, 49, -62],
         [57, 38, -60], [52, 46, -55], [43, 36, -45]],
    )
    width, front, back = np.moveaxis(profile(y), -1, 0)
    # The two heads of the sternocleidomastoid merge on the way to the mastoid.
    rise = (y - 1491) / 130
    path = np.abs(angle) - 0.16 - 1.54 * rise
    cord = bell(path, 0.19) + 0.60 * bell(path - 0.44 * (1 - rise), 0.21)
    relief = 5.9 * cord * bell(y - 1546, 51)
    relief += 4.5 * bell(angle, 0.21) * bell(y - 1542, 12)
    relief += 3.2 * bell(np.abs(angle) - 2.56, 0.33) * bell(y - 1533, 47)
    x = (width + relief) * np.sin(angle)
    z = (front + back) / 2 + ((front - back) / 2 + relief) * np.cos(angle)
    points = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    part = make_loft(points / 1000, PALETTE["skin"], "neck")
    colors = part[2]
    tint(colors, (0.41, 0.20, 0.14), 0.45 * bell(part[0][:, 1] - 1.583, 0.045))
    tint(colors[1:-1], (0.96, 0.688, 0.514), 0.39 * (cord * bell(y - 1545, 54)).ravel())
    tint(colors[1:-1], (0.41, 0.216, 0.14), 0.17 * (bell(path + 0.25, 0.19) * bell(y - 1546, 50)).ravel())
    return part
