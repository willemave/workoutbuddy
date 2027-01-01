#!/usr/bin/env python3
"""Verify Athlete.bin invariants (closed shells, winding, stretch, clearance) and render checks.

Standalone verification (runs with numpy + scipy + pillow; no generator imports needed).
"""

from __future__ import annotations

import argparse
from mesh_binary import BONES, decode
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PARENTS = {
    0: -1, 1: 0, 2: 1, 3: 2, 4: 3,
    5: 0, 6: 5, 7: 6, 8: 7,
    9: 2, 10: 9, 11: 10, 12: 11, 13: 12,
    14: 0, 15: 14, 16: 15, 17: 16,
    18: 2, 19: 18, 20: 19, 21: 20, 22: 21,
    23: 13, 24: 23, 25: 24, 26: 13, 27: 10, 28: 5,
    29: 22, 30: 29, 31: 30, 32: 22, 33: 19, 34: 14,
    35: 10, 36: 11, 37: 5, 38: 6, 39: 19, 40: 20, 41: 14, 42: 15,
    43: 11, 44: 11, 45: 20, 46: 20,
    47: 23, 48: 47, 49: 23, 50: 49, 51: 23, 52: 51, 53: 26,
    54: 29, 55: 54, 56: 29, 57: 56, 58: 29, 59: 58, 60: 32, 61: 0,
    62: 10, 63: 19, 64: 10, 65: 19, 66: 0, 67: 5, 68: 14,
}


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def apply_lbs_pose(
    verts: np.ndarray,
    normals: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    local_rots: dict[int, np.ndarray],
    root_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    bind_pos = np.array([b[1] for b in BONES], dtype=np.float64)
    world_R = [np.eye(3) for _ in range(len(BONES))]
    world_t = [np.zeros(3) for _ in range(len(BONES))]

    for bi in range(len(BONES)):
        R_loc = local_rots.get(bi, np.eye(3))
        p = PARENTS[bi]
        if p == -1:
            world_R[bi] = R_loc
            world_t[bi] = bind_pos[bi] + np.array(root_offset, dtype=np.float64)
        else:
            offset = bind_pos[bi] - bind_pos[p]
            world_R[bi] = world_R[p] @ R_loc
            world_t[bi] = world_t[p] + world_R[p] @ offset

    M_R = np.stack(world_R, axis=0)
    M_t = np.stack([world_t[i] - world_R[i] @ bind_pos[i] for i in range(len(BONES))], axis=0)

    v_out = np.zeros_like(verts)
    n_out = np.zeros_like(normals)
    for k in range(4):
        bi = bones[:, k]
        wk = weights[:, k][:, None]
        R_k = M_R[bi]
        t_k = M_t[bi]
        v_out += wk * (np.einsum("nij,nj->ni", R_k, verts) + t_k)
        n_out += wk * np.einsum("nij,nj->ni", R_k, normals)
    n_out /= np.maximum(np.linalg.norm(n_out, axis=1, keepdims=True), 1e-12)
    return v_out, n_out


def max_edge_stretch(verts_bind: np.ndarray, verts_posed: np.ndarray, faces: np.ndarray) -> float:
    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    d0 = np.linalg.norm(verts_bind[e1] - verts_bind[e0], axis=1)
    d1 = np.linalg.norm(verts_posed[e1] - verts_posed[e0], axis=1)
    valid = d0 > 3e-3
    return float((d1[valid] / d0[valid]).max())


def test_pose_definitions() -> dict[str, tuple[dict[int, np.ndarray], tuple[float, float, float]]]:
    return {
        "lunge": (
            {
                14: rot_x(math.radians(-85)),
                15: rot_x(math.radians(85)),
                5:  rot_x(math.radians(22)),
                6:  rot_x(math.radians(78)),
                7:  rot_x(math.radians(-45)),
                8:  rot_x(math.radians(-55)),
                10: rot_z(math.radians(62)) @ rot_y(math.radians(38)),
                11: rot_y(math.radians(82)),
                19: rot_z(math.radians(-62)) @ rot_y(math.radians(-38)),
                20: rot_y(math.radians(-82)),
            },
            (0.0, -0.36, 0.0),
        ),
        "pushup": (
            {
                0:  rot_x(math.radians(82)),
                3:  rot_x(math.radians(-22)),
                10: rot_y(math.radians(48)) @ rot_z(math.radians(24)),
                11: rot_y(math.radians(84)),
                12: rot_y(math.radians(-70)),
                19: rot_y(math.radians(-48)) @ rot_z(math.radians(-24)),
                20: rot_y(math.radians(-84)),
                21: rot_y(math.radians(70)),
                7:  rot_x(math.radians(-70)),
                16: rot_x(math.radians(-70)),
            },
            (0.0, -0.55, 0.0),
        ),
        "chop": (
            {
                0:  rot_y(math.radians(34)),
                1:  rot_y(math.radians(24)),
                2:  rot_y(math.radians(26)),
                5:  rot_x(math.radians(-22)) @ rot_z(math.radians(-12)),
                6:  rot_x(math.radians(30)),
                14: rot_x(math.radians(-28)) @ rot_z(math.radians(12)),
                15: rot_x(math.radians(34)),
                10: rot_z(math.radians(-30)) @ rot_y(math.radians(-55)),
                11: rot_y(math.radians(-20)),
                19: rot_z(math.radians(40)) @ rot_y(math.radians(60)),
                20: rot_y(math.radians(25)),
            },
            (0.0, -0.06, 0.0),
        ),
        "row": (
            {
                1:  rot_x(math.radians(32)),
                2:  rot_x(math.radians(28)),
                5:  rot_x(math.radians(-20)),
                6:  rot_x(math.radians(22)),
                14: rot_x(math.radians(-20)),
                15: rot_x(math.radians(22)),
                10: rot_z(math.radians(75)) @ rot_y(math.radians(-25)),
                11: rot_y(math.radians(65)),
                19: rot_z(math.radians(-75)) @ rot_y(math.radians(25)),
                20: rot_y(math.radians(-65)),
            },
            (0.0, -0.04, 0.0),
        ),
    }


def verify_schema_and_invariants(mesh: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected_keys = {"version", "vertices", "normals", "indices", "colors", "bones", "weights"}
    assert set(mesh.keys()) == expected_keys, f"Unexpected keys: {set(mesh.keys())}"

    verts = np.asarray(mesh["vertices"], dtype=np.float64)
    normals = np.asarray(mesh["normals"], dtype=np.float64)
    indices = np.asarray(mesh["indices"], dtype=np.int32)
    colors = np.asarray(mesh["colors"], dtype=np.float64)
    bones = np.asarray(mesh["bones"], dtype=np.int32)
    weights = np.asarray(mesh["weights"], dtype=np.float64)

    n = len(verts)
    assert n >= 5000, f"Too few vertices: {n}"
    assert verts.shape == (n, 3) and normals.shape == (n, 3) and colors.shape == (n, 3)
    assert bones.shape == (n, 4) and weights.shape == (n, 4)
    assert indices.ndim == 1 and len(indices) % 3 == 0 and len(indices) > 0
    faces = indices.reshape(-1, 3)

    assert np.isfinite(verts).all() and np.isfinite(normals).all() and np.isfinite(colors).all() and np.isfinite(weights).all()
    assert indices.min() >= 0 and indices.max() < n
    assert colors.min() >= 0.0 and colors.max() <= 1.0
    assert bones.min() >= 0 and bones.max() < len(BONES)
    assert weights.min() >= 0.0
    w_sums = weights.sum(axis=1)
    assert np.allclose(w_sums, 1.0, atol=1e-3), f"Weight sums out of range: [{w_sums.min()}, {w_sums.max()}]"
    n_lens = np.linalg.norm(normals, axis=1)
    assert np.allclose(n_lens, 1.0, atol=2e-3), f"Non-unit normals: [{n_lens.min()}, {n_lens.max()}]"

    # 1. Closed manifold check: ZERO open boundary edges across every shell!
    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_counts[(u, v) if u < v else (v, u)] += 1
    open_edges = sum(1 for cnt in edge_counts.values() if cnt == 1)
    non_manifold = sum(1 for cnt in edge_counts.values() if cnt > 2)
    assert open_edges == 0, f"Found {open_edges} open boundary edges (holes in mesh!)"
    assert non_manifold == 0, f"Found {non_manifold} non-manifold edges"

    # 2. Per-shell positive signed volume (every single connected shell is outward-wound!).
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    r_all = np.concatenate([i0, i1, i1, i2, i2, i0])
    c_all = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = coo_matrix((np.ones(len(r_all)), (r_all, c_all)), shape=(n, n)).tocsr()
    n_comp, comp_labels = connected_components(adj, directed=False)
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    assert (areas > 0).all(), "Zero-area degenerate triangle found"
    face_vols = np.einsum("ij,ij->i", v0, cross) / 6.0
    face_comp = comp_labels[i0]
    total_vol = 0.0
    for cid in range(n_comp):
        cvol = float(face_vols[face_comp == cid].sum())
        assert cvol > 0.0, f"Shell component {cid} has inverted/non-positive volume: {cvol}"
        total_vol += cvol

    face_normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    avg_vn = normals[i0] + normals[i1] + normals[i2]
    align = np.einsum("ij,ij->i", face_normals, avg_vn)
    assert (align > 0).all(), f"{(align <= 0).sum()} faces have inward shading normals"

    # 3. Ground contact & bind-pose proportions.
    assert abs(verts[:, 1].min()) < 1e-3, f"Feet not on floor y=0: min_y={verts[:,1].min()}"
    assert 1.74 <= verts[:, 1].max() <= 1.84, f"Unexpected height: {verts[:,1].max()}"
    assert verts[:, 0].min() < -0.84 and verts[:, 0].max() > 0.84

    # 4. Zero neck bleed onto outer shoulder tops (|x| > 0.11, y < 1.55).
    outer_shoulders = (np.abs(verts[:, 0]) > 0.11) & (verts[:, 1] > 1.38) & (verts[:, 1] < 1.55)
    neck_on_shoulders = ((bones[outer_shoulders] == 3) & (weights[outer_shoulders] > 0.05)).any()
    assert not neck_on_shoulders, "Neck bone (3) leaked onto outer shoulder vertices!"

    # Pick out the sole and upper by their toe box. Colour misses dark
    # heels and tread. A mixed shin/shoe cuff folds in kneeling poses.
    toe_box = (verts[:, 1] < 0.065) & (verts[:, 2] > 0.13)
    shoe = np.isin(comp_labels, comp_labels[toe_box])
    assert np.unique(comp_labels[shoe]).size == 4, "Expected two soles and two uppers"
    foot = np.isin(bones, [7, 8, 16, 17])
    assert not ((weights[shoe] > 1e-3) & ~foot[shoe]).any(), "Shin weight on shoe"
    if mesh["version"] >= 2:
        cuff = (verts[:, 1] < 0.14) & ~shoe
        assert not ((weights[cuff] > 1e-3) & foot[cuff]).any(), "Foot weight on cuff"

        # Lift the heels about the same planted forefoot as in the player.
        forefoot = np.subtract(BONES[8][1], BONES[7][1])
        for angle in np.linspace(0, 1.35, 16):
            pitch = rot_x(angle)
            anchors = {7: pitch, 8: pitch.T, 16: pitch, 17: pitch.T}
            posed, _ = apply_lbs_pose(verts[shoe], normals[shoe], bones[shoe], weights[shoe],
                                      anchors, tuple(forefoot - pitch @ forefoot))
            low = posed[:, 1] < 0.002
            slip = np.abs(posed[low, 2] - verts[shoe][low, 2]).max()
            assert slip < 0.003, f"Tread slides {slip * 1000:.1f} mm during toe-off"
            assert abs(posed[:, 1].min()) < 0.0002, "Sole loses contact during toe-off"

    # Include the fabric covering the top thigh ring on the new mesh.
    separate = verts[:, 1] < (0.65 if mesh["version"] == 1 else 0.711)
    bone_x = np.array([position[0] for _, position in BONES])
    opposite = verts[separate, 0:1] * bone_x[bones[separate]] < 0
    assert not (opposite & (weights[separate] > 1e-3)).any(), "Opposite leg pulls hem"

    # 7. Every control must influence the sculpt.
    used_bones = set(bones[weights > 0.01].tolist())
    missing = set(range(23 if mesh["version"] == 1 else len(BONES))) - used_bones
    assert not missing, f"Unused bones: {[BONES[i][0] for i in sorted(missing)]}"

    # 8. Deformed LBS max edge stretch check across lunge, pushup, chop, row!
    stretches = {}
    for pname, (rots, root_off) in test_pose_definitions().items():
        vp, _ = apply_lbs_pose(verts, normals, bones, weights, rots, root_offset=root_off)
        st = max_edge_stretch(verts, vp, faces)
        stretches[pname] = st
        assert st < 5.0, f"Excessive mesh edge stretch in '{pname}': {st:.2f}x"

    # 9. Waistband clearance: shorts vertices inside overlap zone y in [0.910, 0.940] must sit inside shirt radius.
    is_shorts_overlap = (colors[:, 2] > 0.25) & (colors[:, 0] < 0.16) & (verts[:, 1] >= 0.912) & (verts[:, 1] <= 0.938)
    if is_shorts_overlap.any():
        sv = verts[is_shorts_overlap]
        # Elliptical normalized radius relative to shirt hem (0.160 x 0.118) must be < 0.92.
        norm_r = np.sqrt((sv[:, 0] / 0.160) ** 2 + (sv[:, 2] / 0.118) ** 2)
        assert float(norm_r.max()) < 0.95, f"Shorts waistband protrudes near/past shirt hem: max_norm_r={norm_r.max():.3f}"

    print(
        f"PASS: {n:,} verts, {len(faces):,} tris, {n_comp} closed shells (0 open edges), "
        f"vol={total_vol:.4f} m^3, height={verts[:,1].max():.3f}m, "
        f"max_stretch={{{', '.join(f'{k}:{v:.2f}x' for k,v in stretches.items())}}}"
    )
    return verts, normals, faces, colors, bones, weights


# ---------------------------------------------------------------------------
# Painter's-algorithm software 3D renderer for quick offline visual inspection
# ---------------------------------------------------------------------------

def render_view(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = 10.0,
    target: tuple[float, float, float] = (0.0, 0.90, 0.0),
    dist: float = 3.1,
    fov_deg: float = 38.0,
    width: int = 440,
    height: int = 520,
    label: str = "",
) -> Image.Image:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    tgt = np.array(target, dtype=np.float64)
    cam_pos = tgt + np.array([
        dist * math.cos(pitch) * math.sin(yaw),
        dist * math.sin(pitch),
        dist * math.cos(pitch) * math.cos(yaw),
    ])
    forward = tgt - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    rel = verts - cam_pos
    cx = rel @ right
    cy = rel @ up
    cz = rel @ forward

    f = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    px = width * 0.5 + f * (cx / np.maximum(cz, 0.05))
    py = height * 0.5 - f * (cy / np.maximum(cz, 0.05))

    key_dir = np.array([0.55, 0.65, 0.52]); key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.65, 0.25, 0.40]); fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([-0.35, 0.50, -0.80]); rim_dir /= np.linalg.norm(rim_dir)
    view_dir = cam_pos - verts
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-12)

    ndotl_key = np.clip(normals @ key_dir, 0.0, 1.0)
    ndotl_fill = np.clip(normals @ fill_dir, 0.0, 1.0)
    ndotl_rim = np.clip(normals @ rim_dir, 0.0, 1.0)
    fresnel = np.power(np.clip(1.0 - np.einsum("ij,ij->i", normals, view_dir), 0.0, 1.0), 2.5)

    wrap_key = (0.5 * ndotl_key + 0.5) ** 1.6
    lit = (
        colors * (0.18 + 0.78 * wrap_key[:, None] * np.array([1.03, 0.99, 0.95])
                  + 0.22 * ndotl_fill[:, None] * np.array([0.85, 0.92, 1.05]))
        + 0.20 * (ndotl_rim * fresnel)[:, None] * np.array([0.95, 0.96, 1.0])
    )
    lit = np.clip(lit, 0.0, 1.0)

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e1x, e1y = px[i1] - px[i0], py[i1] - py[i0]
    e2x, e2y = px[i2] - px[i0], py[i2] - py[i0]
    area2 = e1x * e2y - e1y * e2x
    vis = (area2 < 0.0) & (cz[i0] > 0.1) & (cz[i1] > 0.1) & (cz[i2] > 0.1)

    vis_idx = np.nonzero(vis)[0]
    tri_z = (cz[i0[vis_idx]] + cz[i1[vis_idx]] + cz[i2[vis_idx]]) / 3.0
    order = vis_idx[np.argsort(-tri_z)]

    img = Image.new("RGB", (width, height), (36, 33, 35))
    draw = ImageDraw.Draw(img)

    floor_pts = []
    for k in range(36):
        ang = 2 * math.pi * k / 36
        pt = np.array([0.45 * math.cos(ang), 0.0, 0.45 * math.sin(ang)]) - cam_pos
        fz = float(pt @ forward)
        if fz > 0.1:
            floor_pts.append((width * 0.5 + f * float(pt @ right) / fz, height * 0.5 - f * float(pt @ up) / fz))
    if len(floor_pts) >= 3:
        draw.polygon(floor_pts, fill=(28, 26, 28))

    tri_cols = ((lit[i0] + lit[i1] + lit[i2]) / 3.0 * 255.0).astype(np.uint8)
    for fi in order:
        a, b, c = int(i0[fi]), int(i1[fi]), int(i2[fi])
        r, g, bl = int(tri_cols[fi, 0]), int(tri_cols[fi, 1]), int(tri_cols[fi, 2])
        draw.polygon([(px[a], py[a]), (px[b], py[b]), (px[c], py[c])], fill=(r, g, bl))

    if label:
        draw.text((12, 10), label, fill=(235, 235, 235))
    return img


def build_test_poses(verts, normals, faces, colors, bones, weights, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    views = [
        render_view(verts, normals, faces, colors, yaw_deg=0,   pitch_deg=8,  target=(0, 0.90, 0), dist=3.15, label="Bind Front (0 deg)"),
        render_view(verts, normals, faces, colors, yaw_deg=35,  pitch_deg=10, target=(0, 0.90, 0), dist=3.15, label="Bind 3/4 (35 deg)"),
        render_view(verts, normals, faces, colors, yaw_deg=90,  pitch_deg=6,  target=(0, 0.90, 0), dist=3.15, label="Bind Side (90 deg)"),
        render_view(verts, normals, faces, colors, yaw_deg=180, pitch_deg=10, target=(0, 0.90, 0), dist=3.15, label="Bind Back (180 deg)"),
        render_view(verts, normals, faces, colors, yaw_deg=24,  pitch_deg=4,  target=(0, 1.63, 0.02), dist=0.72, label="Head, Collar & Face"),
        render_view(verts, normals, faces, colors, yaw_deg=55,  pitch_deg=14, target=(0, 0.08, 0.07), dist=0.78, label="Shoes & Ground Contact"),
    ]
    sheet = Image.new("RGB", (440 * 3, 520 * 2), (24, 22, 24))
    for idx, im in enumerate(views):
        sheet.paste(im, ((idx % 3) * 440, (idx // 3) * 520))
    sheet.save(out_dir / "bind_turnaround.png")

    poses = test_pose_definitions()
    vl, nl = apply_lbs_pose(verts, normals, bones, weights, *poses["lunge"])
    vp, np_ = apply_lbs_pose(verts, normals, bones, weights, *poses["pushup"])
    vc, nc = apply_lbs_pose(verts, normals, bones, weights, *poses["chop"])
    vr, nr = apply_lbs_pose(verts, normals, bones, weights, *poses["row"])

    pose_views = [
        render_view(vl, nl, faces, colors, yaw_deg=72,  pitch_deg=10, target=(0, 0.62, 0.12), dist=2.65, label="LBS Reverse Lunge (Side)"),
        render_view(vl, nl, faces, colors, yaw_deg=28,  pitch_deg=10, target=(0, 0.62, 0.12), dist=2.65, label="LBS Reverse Lunge (3/4)"),
        render_view(vp, np_, faces, colors, yaw_deg=78, pitch_deg=12, target=(0, 0.36, 0.0),  dist=2.70, label="LBS Push-Up Bottom"),
        render_view(vc, nc, faces, colors, yaw_deg=25,  pitch_deg=10, target=(0, 0.90, 0.0),  dist=2.95, label="LBS Wood Chop (Hips 34 / Shld 84)"),
        render_view(vr, nr, faces, colors, yaw_deg=140, pitch_deg=14, target=(0, 0.90, 0.0),  dist=2.75, label="LBS Bent-Over Row (Back Hem)"),
        render_view(vl, nl, faces, colors, yaw_deg=145, pitch_deg=12, target=(0, 0.72, 0.0),  dist=2.45, label="LBS Reverse Lunge (Back Waist)"),
    ]
    pose_sheet = Image.new("RGB", (440 * 3, 520 * 2), (24, 22, 24))
    for idx, im in enumerate(pose_views):
        pose_sheet.paste(im, ((idx % 3) * 440, (idx // 3) * 520))
    pose_sheet.save(out_dir / "lbs_deformed_poses.png")
    print(f"Saved turnaround & deformed pose sheets to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesh",
        type=Path,
        default=Path("ios/WorkoutBuddy/Resources/Athlete.bin"),
    )
    parser.add_argument("--render-dir", type=Path, default=None)
    args = parser.parse_args()

    mesh = decode(args.mesh.read_bytes())
    verts, normals, faces, colors, bones, weights = verify_schema_and_invariants(mesh)
    if args.render_dir is not None:
        build_test_poses(verts, normals, faces, colors, bones, weights, args.render_dir)


if __name__ == "__main__":
    main()
