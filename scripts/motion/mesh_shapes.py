"""Geometry and colour shared by the offline athlete sculpt."""

import fast_simplification
import numpy as np
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes

MeshPart = tuple[np.ndarray, np.ndarray, np.ndarray, str]

# Stylized matte palette matching Lunge-Style.png (sRGB 0-1).
PALETTE = {
    "skin":        np.array([0.855, 0.565, 0.375], dtype=np.float32),
    "shirt":       np.array([0.945, 0.365, 0.060], dtype=np.float32),
    "shirt_trim":  np.array([0.855, 0.305, 0.048], dtype=np.float32),
    "shorts":      np.array([0.115, 0.155, 0.285], dtype=np.float32),
    "sock":        np.array([0.930, 0.910, 0.860], dtype=np.float32),
    "shoe_upper":  np.array([0.950, 0.922, 0.858], dtype=np.float32),
    "shoe_sole":   np.array([0.860, 0.825, 0.755], dtype=np.float32),
    "hair":        np.array([0.155, 0.110, 0.098], dtype=np.float32),
}


# ---------------------------------------------------------------------------
# Vectorized SDF & mesh helpers
# ---------------------------------------------------------------------------

def smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -smin(-a, -b, k)


def sd_ellipsoid(x, y, z, cx, cy, cz, rx, ry, rz):
    dx, dy, dz = (x - cx) / rx, (y - cy) / ry, (z - cz) / rz
    k0 = np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
    dx2, dy2, dz2 = dx / rx, dy / ry, dz / rz
    k1 = np.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2 + 1e-12)
    return k0 * (k0 - 1.0) / k1


def sd_capsule(x, y, z, ax, ay, az, bx, by, bz, ra, rb):
    pax, pay, paz = x - ax, y - ay, z - az
    bax, bay, baz = bx - ax, by - ay, bz - az
    ba_sq = bax * bax + bay * bay + baz * baz
    t = np.clip((pax * bax + pay * bay + paz * baz) / ba_sq, 0.0, 1.0)
    dx, dy, dz = pax - bax * t, pay - bay * t, paz - baz * t
    r = ra + (rb - ra) * t
    return np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12) - r


def sd_elliptic_capsule(x, y, z, ax, ay, az, bx, by, bz, rxa, rxb, rza, rzb):
    pax, pay, paz = x - ax, y - ay, z - az
    bax, bay, baz = bx - ax, by - ay, bz - az
    ba_sq = bax * bax + bay * bay + baz * baz
    t = np.clip((pax * bax + pay * bay + paz * baz) / ba_sq, 0.0, 1.0)
    dx, dy, dz = pax - bax * t, pay - bay * t, paz - baz * t
    rx = rxa + (rxb - rxa) * t
    rz = rza + (rzb - rza) * t
    rm = 0.5 * (rx + rz)
    nx, ny, nz = dx / rx, dy / rm, dz / rz
    return (np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12) - 1.0) * rm


def sd_box_round(x, y, z, cx, cy, cz, hx, hy, hz, r):
    qx = np.abs(x - cx) - hx
    qy = np.abs(y - cy) - hy
    qz = np.abs(z - cz) - hz
    out = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2 + 1e-12)
    ins = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
    return out + ins - r


def ensure_outward(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1 - v0, v2 - v0))) / 6.0)
    if vol < 0.0:
        return faces[:, [0, 2, 1]].copy()
    return faces


def taubin_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 8,
                  lam: float = 0.50, mu: float = -0.525) -> np.ndarray:
    n = len(verts)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    inv_deg = (1.0 / np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)).astype(np.float32)

    v = verts.astype(np.float32).copy()
    for _ in range(iterations):
        v = v + lam * ((adj @ v) * inv_deg[:, None] - v)
        v = v + mu * ((adj @ v) * inv_deg[:, None] - v)
    return v


def extract_sdf_shell(
    sdf_fn,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    voxel: float,
    reduction: float,
    color: np.ndarray,
    tag: str,
    smooth_iters: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract a closed, watertight, outward-wound single-color shell from an SDF."""
    (x0, x1), (y0, y1), (z0, z1) = bounds
    xs = np.arange(x0, x1 + voxel, voxel, dtype=np.float32)
    ys = np.arange(y0, y1 + voxel, voxel, dtype=np.float32)
    zs = np.arange(z0, z1 + voxel, voxel, dtype=np.float32)

    vol = np.empty((len(xs), len(ys), len(zs)), dtype=np.float32)
    XX, ZZ = np.meshgrid(xs, zs, indexing="ij")
    for iy, yv in enumerate(ys):
        vol[:, iy, :] = sdf_fn(XX, np.full_like(XX, yv), ZZ)

    # Assert the SDF is strictly positive on every outer grid boundary so marching cubes never clips a hole.
    boundary_min = min(
        float(vol[0, :, :].min()), float(vol[-1, :, :].min()),
        float(vol[:, 0, :].min()), float(vol[:, -1, :].min()),
        float(vol[:, :, 0].min()), float(vol[:, :, -1].min()),
    )
    if boundary_min <= 0.0:
        raise ValueError(f"SDF shell '{tag}' touches its bounding box (min={boundary_min:.5f}); widen bounds!")

    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(voxel, voxel, voxel))
    verts = verts.astype(np.float32)
    verts[:, 0] += x0
    verts[:, 1] += y0
    verts[:, 2] += z0

    verts = taubin_smooth(verts, faces, iterations=smooth_iters)
    if reduction > 0.0:
        verts_s, faces_s = fast_simplification.simplify(
            verts.astype(np.float32), faces.astype(np.int32), target_reduction=reduction, agg=5
        )
        verts = np.asarray(verts_s, dtype=np.float32)
        faces = np.asarray(faces_s, dtype=np.int32)

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    valid = (areas > 1e-10) & (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = ensure_outward(verts, faces[valid])
    cols = np.tile(color, (len(verts), 1))
    return verts, faces, cols, tag


def make_loft(rings: list[np.ndarray] | np.ndarray, color: np.ndarray, tag: str) -> MeshPart:
    m = len(rings)
    s = len(rings[0])
    verts = [rings[0].mean(axis=0)]
    for r in rings:
        verts.extend(r)
    verts.append(rings[-1].mean(axis=0))
    verts_arr = np.asarray(verts, dtype=np.float32)

    faces = []
    for j in range(s):
        jn = (j + 1) % s
        faces.append([0, 1 + jn, 1 + j])
    for i in range(m - 1):
        r0 = 1 + i * s
        r1 = 1 + (i + 1) * s
        for j in range(s):
            jn = (j + 1) % s
            faces.append([r0 + j, r0 + jn, r1 + jn])
            faces.append([r0 + j, r1 + jn, r1 + j])
    top_idx = len(verts_arr) - 1
    last = 1 + (m - 1) * s
    for j in range(s):
        jn = (j + 1) % s
        faces.append([last + j, last + jn, top_idx])

    faces_arr = ensure_outward(verts_arr, np.asarray(faces, dtype=np.int32))
    cols = np.tile(color, (len(verts_arr), 1))
    return verts_arr, faces_arr, cols, tag


def tint(colors: np.ndarray, rgb: tuple[float, float, float], amount: np.ndarray) -> None:
    colors += np.clip(amount, 0, 1)[..., None] * (np.asarray(rgb) - colors)


def smoothstep(edge0: float, edge1: float, val: np.ndarray) -> np.ndarray:
    t = np.clip((val - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bell(distance: np.ndarray, width: float) -> np.ndarray:
    return np.exp(-np.square(distance / width))


def stitch(
    points: np.ndarray, faces: np.ndarray, field: np.ndarray, seams: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Insert shared edge vertices at each colour stop, before computing skin weights."""
    for level in seams:
        height = field - level
        height[np.abs(height) < 0.0008] = 0
        signed = height[faces]
        crosses = (signed.min(axis=1) < 0) & (signed.max(axis=1) > 0)
        edges = {}
        inserts = []
        pieces = []
        for tri in faces[crosses]:
            front, back = [], []
            for start, end in zip(tri, np.roll(tri, -1), strict=True):
                if height[start] >= 0:
                    front.append(start)
                if height[start] <= 0:
                    back.append(start)
                if height[start] * height[end] < 0:
                    key = (min(start, end), max(start, end))
                    if key not in edges:
                        edges[key] = len(points) + len(inserts)
                        t = height[start] / (height[start] - height[end])
                        inserts.append((1 - t) * points[start] + t * points[end])
                    front.append(edges[key])
                    back.append(edges[key])
            for polygon in (front, back):
                pieces.append(polygon[:3])
                if len(polygon) == 4:
                    pieces.append([polygon[0], polygon[2], polygon[3]])
        points = np.vstack([points, inserts])
        faces = np.vstack([faces[~crosses], np.asarray(pieces, dtype=np.int32)])
        field = np.append(field, np.full(len(inserts), level))
    return points, faces, field
