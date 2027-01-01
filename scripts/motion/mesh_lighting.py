"""Bake short-range occlusion and smooth normals into the offline mesh."""
import numpy as np
from scipy.spatial import cKDTree


def shade(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces].astype(np.float64)
    a, b, c = triangles.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cross, axis=1)
    if (twice_area == 0).any():
        raise ValueError("Degenerate triangle in athlete")
    face_normals = cross / twice_area[:, None]

    # Weight by corner angle. Area weighting lets a long triangle on a
    # brow or finger reverse the normal at its much smaller neighbour.
    normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        origin, first, second = np.roll(triangles, -corner, axis=1).transpose(1, 0, 2)
        dot = np.sum((first - origin) * (second - origin), axis=1)
        angle = np.arctan2(twice_area, dot)
        np.add.at(normals, faces[:, corner], face_normals * angle[:, None])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    # Approximate each nearby triangle by a disk facing the receiving
    # vertex. Keep this local to creases. Moving limbs cast shadows at runtime.
    centers = triangles.mean(axis=1)
    tree = cKDTree(centers)
    shaded = colors.copy()
    radius = 0.033
    for start in range(0, len(vertices), 1024):
        points = vertices[start:start + 1024]
        near = cKDTree(points).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        i, j, distance = near.row, near.col, near.data
        ray = centers[j] - points[i]
        incidence = np.einsum("ij,ij->i", normals[start + i], ray)
        facing = -np.einsum("ij,ij->i", face_normals[j], ray)
        mutual = (incidence > 0) & (facing > 0)
        area = twice_area[j[mutual]] / 2
        squared = distance[mutual] ** 2
        fraction = area / (np.pi * squared + area)
        projection = incidence[mutual] * facing[mutual] / squared
        blocked = fraction * projection * (1 - squared / radius ** 2) ** 2
        occlusion = np.bincount(i[mutual], blocked, minlength=len(points))
        shaded[start:start + len(points)] *= 1 - 0.42 * np.minimum(occlusion[:, None], 0.78)
    return normals, shaded
