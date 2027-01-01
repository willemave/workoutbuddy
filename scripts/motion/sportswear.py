"""Cut and shade the athlete's warm-up kit in bind coordinates."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from mesh_shapes import PALETTE, MeshPart, bell, ensure_outward, smoothstep, stitch, taubin_smooth, tint


def collar(female: bool = False) -> MeshPart:
    # A ribbed crew neck for male, or a lower sleek scoop neckline for female.
    angle = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    cross = np.linspace(0, 2 * np.pi, 12, endpoint=False)[:, None]
    back = np.maximum(-np.cos(angle), 0) ** 4
    if female:
        # Wider, lower scoop opening in front showing the collarbone while keeping
        # the side collar height at |x| in 0.060..0.075 (side-arm-raise) and rear collar
        # depth z_min >= -0.070 (trx-crunch-to-hip-press) matched to the male collar.
        front_arc = np.maximum(np.cos(angle), 0) ** 1.6
        radius = 0.0705 + 0.008 * front_arc + 0.0145 * np.cos(cross) - 0.0155 * back * (0.5 + 0.5 * np.cos(cross))
        rise = PchipInterpolator(
            [-1, -0.95, -0.82, -0.58, -0.28, 0, 0.25, 0.52, 0.78, 0.92, 1],
            [1506, 1510, 1519, 1526, 1524, 1515, 1497, 1473, 1451, 1440, 1437],
        )
        height = rise(np.cos(angle)) / 1000 - 0.006 * back
        x = radius * np.sin(angle)
        y = height + 0.0085 * np.sin(cross) - (0.002 + 0.006 * np.sin(angle) ** 6) * np.cos(cross)
        z = 0.003 - 0.004 * front_arc + radius * np.cos(angle) * (1.0 - 0.14 * front_arc)
        grid = np.arange(x.size).reshape(x.shape)
        vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
        across = np.roll(grid, -1, axis=1)
        below = np.roll(grid, -1, axis=0)
        next_below = np.roll(across, -1, axis=0)
        faces = np.stack([grid, across, next_below, grid, next_below, below], -1).reshape(-1, 3)
        colors = np.tile([0.62, 0.17, 0.24], (len(vertices), 1))
        tint(colors, (0.94, 0.36, 0.42), np.clip((radius[:, 0] - 0.070) / 0.007, 0, 1).repeat(len(angle)))
        return vertices, ensure_outward(vertices, faces.astype(np.int32)), colors, "collar"
    radius = 0.066 + 0.019 * np.cos(cross) - 0.012 * back * (0.5 + 0.5 * np.cos(cross))
    # Follow the neckline over the trapezius to the narrower nape.
    rise = PchipInterpolator(
        [-1, -0.97, -0.89, -0.70, -0.45, -0.20, 0, 0.22, 0.44, 0.63, 0.8, 0.91, 1],
        [1507, 1510, 1521, 1529, 1533, 1533, 1531, 1527, 1518, 1507, 1495, 1487, 1485],
    )
    height = rise(np.cos(angle)) / 1000 - 0.007 * back
    x = radius * np.sin(angle)
    y = height + 0.007 * np.sin(cross) - (0.003 + 0.009 * np.sin(angle)**6) * np.cos(cross)
    z = 0.003 + radius * np.cos(angle)
    grid = np.arange(x.size).reshape(x.shape)
    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
    across = np.roll(grid, -1, axis=1)
    below = np.roll(grid, -1, axis=0)
    next_below = np.roll(across, -1, axis=0)
    faces = np.stack([grid, across, next_below, grid, next_below, below], -1).reshape(-1, 3)
    colors = np.tile([0.51, 0.128, 0.039], (len(vertices), 1))
    tint(colors, (0.96, 0.43, 0.1), np.clip((radius[:, 0] - 0.067) / 0.006, 0, 1).repeat(len(angle)))
    return vertices, ensure_outward(vertices, faces.astype(np.int32)), colors, "collar"


def jersey(shell: MeshPart, female: bool = False) -> MeshPart:
    points, faces, _, tag = shell
    x, y, _ = points.T
    seam = np.abs(x) - 0.064 - 0.68 * (1.515 - y)
    points, faces, _ = stitch(points, faces, seam, [-0.003, 0, 0.005, 0.008])
    points, faces, cuff = stitch(points, faces, np.abs(points[:, 0]), [0.308, 0.311, 0.318, 0.321])
    if female:
        x, y, _ = points.T
        rise = 1.053 + 0.024 * (x / 0.15) ** 2 - 0.017 * bell(x, 0.065)
        points, faces, hem = stitch(points, faces, y - rise, [-0.002, 0.002])
    x, y, z = points.T
    side = np.abs(x)
    # Taper the outer sleeve between the deltoid and cuff. A tube
    # here runs through a racked kettlebell as the torso tips forward.
    y -= 0.0036 * bell(side - 0.275, 0.056) * np.clip((y - 1.455) / 0.041, 0, 1)
    waist = bell(y - 1.047, 0.108) * np.clip((y - 0.929) / 0.018, 0, 1)
    ripple = 0.0029 * np.sin(85 * y + 4 * np.sin(11 * x)) + 0.0011 * np.sin(135 * y - 21 * x)
    folds = (0.55 if female else 1.0) * ripple * waist * np.clip((side - 0.022) / 0.081, 0, 1)
    x += x / 0.15 * folds
    z += z / 0.11 * folds
    if female:
        base = np.array([0.92, 0.33, 0.38], dtype=np.float32)
        colors = np.tile(base, (len(points), 1))
        panel = side - 0.064 - 0.68 * (1.515 - y)
        tint(colors, (0.80, 0.24, 0.31), np.clip(panel / 0.006, 0, 1))
        tint(colors, (0.98, 0.56, 0.60), np.clip((0.0045 - abs(panel - 0.0025)) / 0.003, 0, 1))
        flank = np.clip((side - 0.084) / 0.032, 0, 1) * bell(z - 0.004, 0.044)
        tint(colors, (0.64, 0.16, 0.24), flank * np.clip((1.34 - y) / 0.067, 0, 1))
        tint(colors, (0.58, 0.15, 0.22), np.clip((side - 0.308) / 0.006, 0, 1))
        tint(colors, (0.99, 0.84, 0.82), np.clip((0.0055 - abs(side - 0.3145)) / 0.0025, 0, 1))
        # Continue the high-rise shorts across the moving waist seam.
        tint(colors, PALETTE["shorts"], smoothstep(0.002, -0.002, hem))
        return points, faces, colors, tag
    colors = np.tile(PALETTE["shirt"], (len(points), 1))
    panel = side - 0.064 - 0.68 * (1.515 - y)
    tint(colors, (0.84, 0.249, 0.052), np.clip(panel / 0.006, 0, 1))
    tint(colors, (1, 0.527, 0.145), np.clip((0.005 - abs(panel - 0.0025)) / 0.003, 0, 1))
    flank = np.clip((side - 0.096) / 0.035, 0, 1) * bell(z - 0.009, 0.044)
    tint(colors, (0.64, 0.15, 0.040), flank * np.clip((1.40 - y) / 0.067, 0, 1))
    tint(colors, (0.56, 0.121, 0.028), np.clip((cuff - 0.308) / 0.006, 0, 1))
    tint(colors, (1, 0.793, 0.473), np.clip((0.006 - abs(cuff - 0.3145)) / 0.0025, 0, 1))
    tint(colors, (0.64, 0.152, 0.034), np.clip((0.943 - y) / 0.012, 0, 1))
    return points, faces, colors, tag


def drape(points: np.ndarray, female: bool = False) -> np.ndarray:
    # Drop from the neck over the acromion. The old round sleeve lifted
    # the shoulder above the collar even with the arms at rest.
    x, y, z = points.T
    side = np.abs(x)
    slope = PchipInterpolator(
        [0, 0.055, 0.076, 0.083, 0.095, 0.11, 0.135, 0.155, 0.179, 0.21, 0.235, 0.28, 0.342],
        [28, 28, 23, 14, -4, -11, -19, -24, -28, -24, -14, -2, -1],
    )
    crown = smoothstep(1.416, 1.52, y) * (0.3 + 0.7 * bell(z + 0.006, 0.073))
    y += crown * slope(side) / 1000
    rear = smoothstep(-0.022, -0.065, z)
    y -= 0.011 * rear * bell(side, 0.047) * smoothstep(1.42, 1.49, y)
    z -= 0.020 * rear * bell(side - 0.137, 0.063) * bell(y - 1.47, 0.051)
    z += 0.0017 * rear * bell(side - 0.081, 0.033) * bell(y - 1.354, 0.046)
    y -= 0.004 * bell(side - 0.174, 0.041) * smoothstep(1.423, 1.493, y)
    cuff = smoothstep(0.183, 0.31, side)
    y -= 0.0025 * cuff
    z -= 0.058 * cuff * z
    x += 0.0016 * np.sign(x) * smoothstep(0.30, 0.342, side)

    if female:
        # Fit the outer sleeve to the deltoid, tapering into the upper arm.
        # Keep the medial cuff where it meets the ribs in a shrug.
        sleeve = smoothstep(0.260, 0.325, side)
        y -= 0.014 * sleeve * smoothstep(1.44, 1.51, y)
        z -= 0.14 * sleeve * z
        # Blend the costal arch into the obliques and the iliac crest.
        spread = PchipInterpolator(
            [0.927, 0.98, 1.05, 1.115, 1.18, 1.224, 1.29],
            [0, 6, 2, -2, -9, -12, 0],
        )
        x += x / 0.14 * spread(np.clip(y, 0.927, 1.29)) * 0.001
        # Shape the flanks while preserving the back and abdomen contact planes.
        front = smoothstep(0.04, 0.089, z)
        z -= front * 0.009 * bell(y - 1.255, 0.054) * smoothstep(1.19, 1.245, y)
    else:
        # Broaden from the waist over the ribs, keeping the side seam close at the hip.
        spread = PchipInterpolator(
            [0.92, 1.15, 1.21, 1.25, 1.29, 1.33, 1.372, 1.54],
            [0, 0, 7, 8, 7, 2, 0, 0],
        )
        x += x / 0.146 * (spread(y) * 0.001) * smoothstep(0.212, 0.155, side)

        # Shape the sternum and the lower edge of the pectoral under the fabric.
        front = smoothstep(0.048, 0.092, z)
        lower_edge = 1.315 + 0.026 * (side / 0.13) ** 2
        z += front * (
            0.0011 * bell(side - 0.096, 0.052) * bell(y - 1.368, 0.068)
            - 0.0022 * bell(x, 0.016) * bell(y - 1.391, 0.073)
            - 0.0037 * bell(y - lower_edge, 0.021) * bell(side - 0.071, 0.087)
        )
        groove = 0.174 - 0.195 * (y - 1.365) - 0.042 * bell(y - 1.467, 0.041)
        z -= 0.0035 * smoothstep(0.025, 0.073, z) * bell(side - groove, 0.022) * bell(y - 1.442, 0.047)
        z += 0.002 * smoothstep(0.025, 0.054, z) * bell(side - 0.204, 0.042) * bell(y - 1.452, 0.057)
        z -= 0.004 * front * bell(y - 1.454 + 0.21 * side, 0.014) * bell(side - 0.048, 0.046)
        z += front * (
            0.0016 * bell(x, 0.072) * bell(y - 1.220, 0.061)
            - 0.0026 * bell(side - 0.082, 0.021) * bell(y - 1.165, 0.106)
        )

    # Let the shirt bridge the spine and shoulder blades, with enough
    # clearance to roll from a shoulder onto the elbow on the mat.
    z += 0.0029 * smoothstep(-0.046, -0.082, z) * bell(side - 0.115, 0.039) * bell(y - 1.354, 0.046)
    scapula = 0.091 - 0.34 * (y - 1.413)
    z += smoothstep(-0.042, -0.081, z) * (
        0.003 * bell(x, 0.024) * bell(y - 1.349, 0.13)
        - 0.00052 * bell(side - 0.05, 0.031) * bell(y - 1.352, 0.043)
        + 0.0018 * bell(side - scapula, 0.023) * bell(y - 1.355, 0.068)
        + 0.0135 * bell(side - 0.157, 0.050) * bell(y - 1.457, 0.043)
    )
    y += 0.0026 * bell(side - 0.197, 0.033) * smoothstep(1.453, 1.51, y)
    return points


def shorts(shell: MeshPart, female: bool = False) -> MeshPart:
    points, faces, _, tag = shell

    # Even out the long, thin triangles left by decimation before
    # stitching. Otherwise the side seam can invert in a deep bend.
    points = taubin_smooth(points, faces, iterations=1, lam=0.20, mu=0)

    def panel(vertices: np.ndarray) -> np.ndarray:
        x, y, z = vertices.T
        # Raglan stripe continues into the front edge of a side insert.
        return z + 0.006 - 0.036 * bell(y - 0.885, 0.10) - 2 * np.maximum(0.134 - abs(x), 0)

    points, faces, _ = stitch(points, faces, panel(points), [-0.006, -0.003, 0.003, 0.006])
    points, faces, _ = stitch(points, faces, points[:, 1], [0.678, 0.681, 0.685])
    line = panel(points)
    x, y, z = points.T
    side = np.clip((abs(x) - 0.129) / 0.025, 0, 1)
    stripe = side * np.clip((0.923 - y) / 0.034, 0, 1)
    hem = np.clip((0.686 - y) / 0.006, 0, 1)
    colors = np.tile(PALETTE["shorts"], (len(points), 1))
    trim = (0.065, 0.09, 0.166)
    accent = (0.92, 0.33, 0.38) if female else (0.95, 0.36, 0.077)
    tint(colors, trim, stripe * np.clip(-line / 0.006, 0, 1))
    tint(colors, accent, stripe * np.clip((0.006 - abs(line)) / 0.003, 0, 1))
    tint(colors, trim, hem)
    tint(colors, (0.24, 0.31, 0.465), np.clip((0.003 - abs(y - 0.681)) / 0.003, 0, 1))
    # Drape from the side seam towards the front of each thigh.
    ripple = 0.0021 * np.sin(106 * y + 33 * abs(x) + 7 * z)
    z += ripple * np.clip((z - 0.044) / 0.021, 0, 1) * bell(y - 0.795, 0.049)
    # Ease the outside of the hem so a turning thigh can slide inside it.
    edge = side * np.clip((0.728 - y) / 0.05, 0, 1)
    y += 0.0035 * edge * bell(z, 0.045)
    x += 0.0012 * np.sign(x) * edge
    if female:
        # Round the upper seat without moving the lower saddle contact.
        x += np.sign(x) * 0.006 * smoothstep(0.08, 0.16, abs(x)) * bell(y - 0.886, 0.032)
    return points, faces, colors, tag


def shorts_weights(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Bind the shorts to pelvis, thighs and the seat volume correction."""
    points = points.astype(np.float64)
    x, y, z = points.T
    right = smoothstep(-0.06, 0.06, x)
    right[y < 0.746] = x[y < 0.746] > 0
    thighs = 1 - smoothstep(0.86, 0.948, y)
    thighs *= 1 - 0.4 * smoothstep(0.11, 0, abs(x)) * smoothstep(0.76, 0.90, y)
    thighs *= 1 - smoothstep(0.78, 0.87, y) * smoothstep(0.02, 0.08, -z)
    weights = np.column_stack([1 - thighs, thighs * (1 - right), thighs * right])

    # Cotangent diffusion (Baran & Popović, 2007). Area weights keep
    # narrow stitched triangles from pinning a fold to the side stripe.
    i, j, k = (np.roll(faces, n, axis=1).ravel() for n in range(3))
    u, v = points[i] - points[k], points[j] - points[k]
    area = np.linalg.norm(np.cross(u, v), axis=1) / 2
    mass = np.bincount(i, weights=area / 3)
    edge = np.einsum("ij,ij->i", u, v) / (4 * area)
    half = coo_matrix((edge, (i, j)), shape=(len(x), len(x))).tocsr()
    adjacency = half + half.T
    laplace = diags(adjacency.sum(axis=1).A1) - adjacency
    # Preserve the lower seat where it touches the mat. Keep both
    # hems tied to their own thigh while the legs rotate apart.
    seat = smoothstep(0.853, 0.893, y) * smoothstep(-0.02, -0.065, z)
    source = mass / 0.06**2
    contact = mass * seat / 0.002**2
    matrix = laplace + diags(source + contact)
    target = weights * source[:, None]
    target[:, 0] += contact
    free = y >= 0.726
    target = target[free] - matrix[free][:, ~free] @ weights[~free]
    weights[free] = spsolve(matrix[free][:, free], target)
    weights[weights < 1e-4] = 0
    weights /= weights.sum(axis=1, keepdims=True)

    # Restore the back of the bend where linear skinning loses volume.
    pelvis = weights[:, 0]
    contour = np.sqrt(pelvis * (1 - pelvis)) * smoothstep(-0.008, -0.086, z)
    restore = np.minimum(pelvis, contour)
    pelvis -= restore

    # The waistband spans both hips. A thigh pulling across the whole
    # front panel pinches it shut when the opposite knee rises.
    weights = np.column_stack([weights, restore])

    def panel(half_width: float, legs: np.ndarray, amount: np.ndarray) -> None:
        right = smoothstep(-half_width, half_width, x)
        target = np.column_stack([1 - legs, legs * (1 - right), legs * right, np.zeros_like(x)])
        weights[:] += (target - weights) * amount[:, None]

    panel(0.155, np.full_like(x, 0.55), smoothstep(0.805, 0.92, y) * smoothstep(-0.083, 0.01, z))
    gusset = smoothstep(0.125, 0.03, abs(x)) * smoothstep(0.859, 0.72, y)
    gusset *= smoothstep(0.730, 0.780, y) * smoothstep(-0.083, -0.051, z)
    panel(0.065, 1 - 0.79 * smoothstep(0.716, 0.843, y), gusset)

    # Preserve the rounded rear away from the floor. Smooth across the
    # small triangles on the two hems before selecting four influences.
    volume = np.minimum(weights[:, 0], smoothstep(-0.009, -0.07, z) * smoothstep(0.985, 0.889, y))
    weights[:, 0] -= volume
    finish = mass / 0.003**2
    return spsolve(laplace + diags(finish), np.column_stack([weights, volume]) * finish[:, None])
