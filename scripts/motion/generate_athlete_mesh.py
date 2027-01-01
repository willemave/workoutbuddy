#!/usr/bin/env python3
"""Generate an offline sculpted, skinned 3D stylized athlete mesh in bind T-pose.

Uses a clean multi-shell architecture so every clothing boundary (crew-neck collar,
short-sleeve cuffs, shirt hem, shorts hems, sock cuffs, sneaker midsole/upper,
hairline, eyebrows, and eyes) is a crisp 3D geometric surface with zero sawtooth
vertex-color bleed, while branching regions (torso+sleeves, pelvis+shorts) use
smooth organic SDFs with Taubin smoothing.

Run via:
    uv run --with numpy --with scipy --with scikit-image --with fast-simplification --with pillow \
        python3 scripts/motion/generate_athlete_mesh.py

Outputs:
    ios/WorkoutBuddy/Resources/Athlete.bin
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from hands import smooth_wrist_normals
from limbs import build_arm_and_hand, build_leg_sock_shoe
from mesh_binary import BONES, encode
from mesh_lighting import shade
from mesh_shapes import (
    PALETTE, bell, extract_sdf_shell,
    sd_capsule, sd_ellipsoid, sd_elliptic_capsule, smax, smin, smoothstep,
)
from portrait import build_head_and_face, build_neck_shell
from sportswear import collar, drape, jersey, shorts, shorts_weights

# ---------------------------------------------------------------------------
# Crisp single-material anatomical & clothing shells
# ---------------------------------------------------------------------------

def build_shirt_shell(female: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Athletic jersey shell with dedicated anatomical proportions for male and female."""
    def sdf(x, y, z):
        ax = np.abs(x)
        if female:
            # Feminine ribcage keeping ribs width at y=1.30 inside [0.275, 0.320] (side-arm-raise)
            # and shrug cuff-to-rib gap <= 10 mm, while locking the rear mid-back on the exact male
            # supine/bench plane (-0.1078 at y=1.21..1.27, -0.1145 at y=1.33..1.39).
            chest = sd_elliptic_capsule(x, y, z, 0.0, 1.24, 0.0000, 0.0, 1.400, -0.0098, 0.1465, 0.158, 0.1035, 0.0992)
            # Hourglass waist pinching laterally to 0.105 at y~1.10 while keeping rear lumbar
            # (-0.098) and prone midline (+0.120) aligned with the exact mat planes.
            waist_upper = sd_elliptic_capsule(x, y, z, 0.0, 1.10, 0.0050, 0.0, 1.24, 0.0000, 0.105, 0.1465, 0.0967, 0.1035)
            waist_lower = sd_elliptic_capsule(x, y, z, 0.0, 0.93, 0.0012, 0.0, 1.10, 0.0050, 0.144, 0.105, 0.0960, 0.0967)
            # Natural athletic jersey drape over a sculpted female bust raised to anatomical
            # mid-chest height (y~1.348) so prone chest contact (dead-stop/hand-release push-up)
            # hits the mat cleanly while preserving a crisp collarbone slope & under-bust line.
            bust_main = sd_ellipsoid(ax, y, z, 0.058, 1.348, 0.0602, 0.070, 0.056, 0.065)
            bust_bridge = sd_ellipsoid(x, y, z, 0.0, 1.348, 0.0522, 0.066, 0.046, 0.058)
            bust_upper = sd_ellipsoid(ax, y, z, 0.054, 1.386, 0.0420, 0.060, 0.042, 0.048)
            bust = smin(smin(bust_main, bust_bridge, 0.032), bust_upper, 0.028)
            # Upper-back shoulder-blade support matching the exact male supine/bench/wall plane.
            back = sd_ellipsoid(ax, y, z, 0.072, 1.360, -0.0544, 0.080, 0.080, 0.0590)
            # Softer traps keeping y > 1.50 shoulder marker (side-arm-raise) and barbell rest line.
            traps = sd_capsule(ax, y, z, 0.046, 1.494, -0.014, 0.176, 1.454, -0.003, 0.042, 0.058)
            # Smooth athletic front core plane keeping prone superman & reverse-snow-angel grounded
            # while pulling lower belly (y<0.99) back to +0.104 so bone 0 never dips below mat.
            abdomen = sd_ellipsoid(x, y, z, 0.0, 1.115, 0.0315, 0.084, 0.112, 0.085)

            torso = smin(waist_lower, waist_upper, 0.034)
            torso = smin(torso, chest, 0.030)
            torso = smin(torso, bust, 0.030)
            torso = smin(torso, back, 0.034)
            torso = smin(torso, traps, 0.026)
            torso = smin(torso, abdomen, 0.030)

            # Fitted athletic short sleeves keeping clamshell, back-squat, front-squat, and plank-shoulder-tap contacts.
            sleeve = sd_capsule(ax, y, z, 0.150, 1.450, 0.0015, 0.345, 1.450, 0.000, 0.074, 0.063)
            sleeve = smax(sleeve, ax - 0.342, 0.005)

            shirt = smin(torso, sleeve, 0.024)
            shirt = smax(shirt, 0.927 - y, 0.005)
            # Wider, lower feminine scoop neckline tucked cleanly inside the collar trim (zero seam).
            radius = np.hypot(x, (z + 0.001) * 1.04)
            opening = np.minimum(0.067 - radius, y - 1.425)
            height = 1.504 - 0.073 * np.clip((z + 0.005) / 0.072, 0.0, 1.0) ** 1.6
            edge = height + 0.065 * np.clip((radius - 0.077) / 0.08, 0, 1)
            return smax(smax(shirt, opening, 0.006), y - edge, 0.007)

        # Leave room for the upper arms when both hands share a handle.
        chest = sd_elliptic_capsule(x, y, z, 0.0, 1.24, 0.004, 0.0, 1.390, 0.006, 0.130, 0.163, 0.108, 0.118)
        waist = sd_elliptic_capsule(x, y, z, 0.0, 0.93, 0.006, 0.0, 1.24, 0.004, 0.142, 0.125, 0.098, 0.106)
        pecs = sd_ellipsoid(ax, y, z, 0.071, 1.355, 0.056, 0.088, 0.064, 0.056)
        back = sd_ellipsoid(ax, y, z, 0.076, 1.355, -0.048, 0.084, 0.080, 0.064)
        traps = sd_capsule(ax, y, z, 0.047, 1.492, -0.012, 0.177, 1.448, -0.002, 0.046, 0.060)
        abdomen = sd_ellipsoid(x, y, z, 0.0, 1.115, 0.024, 0.124, 0.150, 0.094)

        torso = smin(chest, waist, 0.027)
        torso = smin(torso, pecs, 0.036)
        torso = smin(torso, back, 0.036)
        torso = smin(torso, traps, 0.026)
        torso = smin(torso, abdomen, 0.034)

        # Short sleeves wrapping deltoid & upper bicep cleanly out to |x| = 0.342.
        sleeve = sd_capsule(ax, y, z, 0.150, 1.450, 0.000, 0.345, 1.450, 0.000, 0.074, 0.063)
        sleeve = smax(sleeve, ax - 0.342, 0.005)

        shirt = smin(torso, sleeve, 0.024)
        shirt = smax(shirt, 0.927 - y, 0.005)
        radius = np.hypot(x, z - 0.003)
        opening = np.minimum(0.062 - radius, y - 1.450)
        height = 1.509 - 0.034 * np.clip(z / 0.065, 0.0, 1.0) ** 2
        edge = height + 0.065 * np.clip((radius - 0.074) / 0.08, 0, 1)
        return smax(smax(shirt, opening, 0.006), y - edge, 0.007)

    return jersey(extract_sdf_shell(
        sdf,
        bounds=((-0.38, 0.38), (0.88, 1.58), (-0.16, 0.17)),
        voxel=0.0115,
        reduction=0.0,
        color=PALETTE["shirt"],
        tag="shirt",
        smooth_iters=8,
    ), female=female)


def build_shorts_shell(female: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Deep navy athletic shorts with a continuous seat and independent legs."""
    def sdf(x, y, z):
        ax = np.abs(x)
        if female:
            # Preserve the exact lower seat/pelvis base for saddle, box, hip-abduction,
            # and clamshell contacts while curving fuller through the upper hips into the slim waist.
            pelvis = sd_elliptic_capsule(x, y, z, 0.0, 0.864, -0.002, 0.0, 0.946, 0.000, 0.163, 0.141, 0.099, 0.089)
            glutes = sd_ellipsoid(ax, y, z, 0.074, 0.865, -0.044, 0.080, 0.078, 0.058)
            leg_short = sd_capsule(ax, y, z, 0.106, 0.845, 0.000, 0.106, 0.672, 0.004, 0.076, 0.077)
            shorts = smin(smin(pelvis, glutes, 0.018), leg_short, 0.014)
            taper = smoothstep(0.829, 0.949, y)
            radius = np.hypot(x / (0.176 - 0.036 * taper), z / (0.117 - 0.035 * taper))
            shorts = smax(shorts, (radius - 1) * 0.10, 0.004)
            opening = np.hypot(x, np.maximum(y - 0.776, 0)) - 0.033
            shorts = smax(shorts, -opening, 0.016)
            shorts = smax(shorts, 0.672 - y, 0.005)
            shorts = smax(shorts, y - 0.946, 0.006)
            return shorts
        pelvis = sd_elliptic_capsule(x, y, z, 0.0, 0.864, -0.002, 0.0, 0.946, 0.000, 0.161, 0.132, 0.099, 0.087)
        glutes = sd_ellipsoid(ax, y, z, 0.074, 0.865, -0.044, 0.079, 0.078, 0.058)
        leg_short = sd_capsule(ax, y, z, 0.106, 0.845, 0.000, 0.106, 0.672, 0.004, 0.076, 0.080)
        shorts = smin(smin(pelvis, glutes, 0.018), leg_short, 0.014)
        # Taper the waistband inside the hem without flattening the seat.
        taper = smoothstep(0.829, 0.949, y)
        radius = np.hypot(x / (0.176 - 0.047 * taper), z / (0.117 - 0.037 * taper))
        shorts = smax(shorts, (radius - 1) * 0.10, 0.004)
        # Round the gusset between the two legs. A rectangular cut
        # leaves a flat bridge that flips when one thigh lifts.
        opening = np.hypot(x, np.maximum(y - 0.776, 0)) - 0.033
        shorts = smax(shorts, -opening, 0.016)
        shorts = smax(shorts, 0.672 - y, 0.005)
        shorts = smax(shorts, y - 0.946, 0.006)
        return shorts

    return extract_sdf_shell(
        sdf,
        bounds=((-0.22, 0.22), (0.65, 0.97), (-0.14, 0.14)),
        voxel=0.0060,
        reduction=0.75,
        color=PALETTE["shorts"],
        tag="shorts",
        smooth_iters=8,
    )


# ---------------------------------------------------------------------------
# Normal & shell-aware smooth LBS skinning
# ---------------------------------------------------------------------------

def compute_skinning_weights(
    verts: np.ndarray, faces: np.ndarray, tags: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute skinning weights using shell tags and smooth spatial blends.

    Key invariants enforced:
    - Head/face/hair/eyes/brows are 100% rigid bone 4 (head).
    - The collar and shirt share the upper chest, clavicle and arm weight field.
    - The shorts blend across the center seam above the independent cuffs.
    - Shoes use only ankle and toe weights. The bottom flexes behind the ball of the foot.
      (blend over z in [0.115, 0.205]), zero shin/knee shear.
    """
    n = len(verts)
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    ax = np.abs(x)
    w = np.zeros((n, len(BONES)), dtype=np.float64)

    is_head = tags == "head"
    is_shoe_neg = tags == "shoe_neg"
    is_shoe_pos = tags == "shoe_pos"
    is_shoe = is_shoe_neg | is_shoe_pos
    is_shorts = tags == "shorts"
    is_arm_neg = (tags == "arm_neg") | (tags == "hand_neg")
    is_arm_pos = (tags == "arm_pos") | (tags == "hand_pos")
    is_leg_neg = tags == "leg_neg"
    is_leg_pos = tags == "leg_pos"

    # 1. Rigid head (100% bone 4).
    w[is_head, 4] = 1.0

    # The tread must already be anchored at the ball of the foot. The
    # upper folds over it, so place its crease farther forward.
    upper = smoothstep(0, 0.046, y)
    toe_t = smoothstep(0, 1, (z - 0.075 - 0.040 * upper) / (0.085 + 0.005 * upper))
    w[is_shoe_neg, 7] = 1.0 - toe_t[is_shoe_neg]
    w[is_shoe_neg, 8] = toe_t[is_shoe_neg]
    w[is_shoe_pos, 16] = 1.0 - toe_t[is_shoe_pos]
    w[is_shoe_pos, 17] = toe_t[is_shoe_pos]

    body_mask = ~(is_head | is_shoe | is_leg_neg | is_leg_pos | is_shorts)

    # A continuous field crosses the stitched raglan seams. Diffusing
    # weights along those narrow triangles can buckle a raised shoulder.
    is_shirt = np.isin(tags, ("shirt", "collar"))
    shoulder = is_shirt * smoothstep(1.21, 1.32, y) * smoothstep(0.056, 0.093, ax)
    arm = smoothstep(0.015, 0.378, ax)
    arm_blend = shoulder * (arm + (1 - arm) * 0.5 * smoothstep(0.317, 0.342, ax))
    # The scapula glides under the back of the jersey. Below it the
    # cloth stays on the ribs, even when the elbow crosses the chest.
    scapula = smoothstep(0.132, 0.084, ax) * smoothstep(-0.026, -0.068, z) * smoothstep(1.41, 1.48, y)
    arm_blend *= 1 - 0.31 * scapula
    arm_blend *= 1 - 0.49 * smoothstep(-0.023, -0.080, z) * smoothstep(1.374, 1.245, y)
    deltoid = smoothstep(0.143, 0.233, ax) * smoothstep(0.338, 0.258, ax)
    arm_blend += 0.048 * is_shirt * deltoid * smoothstep(1.414, 1.505, y)
    arm_blend[is_arm_neg | is_arm_pos] = 1.0

    trunk_blend = 1.0 - arm_blend

    # Trunk + Neck (bones 0, 1, 2, 3, 4) — restrict neck bone radially to neck/collar only!
    neck_radial = 1.0 - smoothstep(0.062, 0.088, np.sqrt(x * x + z * z))
    b_pelvis_to_l = smoothstep(0.93, 1.08, y)
    b_l_to_u = smoothstep(1.09, 1.29, y)
    b_u_to_neck = smoothstep(1.435, 1.505, y) * neck_radial
    b_u_to_neck[is_shirt] *= 0.35
    b_neck_to_head = smoothstep(1.515, 1.575, y) * neck_radial

    w0 = 1.0 - b_pelvis_to_l
    w1 = b_pelvis_to_l * (1.0 - b_l_to_u)
    w2 = b_l_to_u * (1.0 - b_u_to_neck)
    w3 = b_u_to_neck * (1.0 - b_neck_to_head)
    w4 = b_neck_to_head

    cap = shoulder * smoothstep(0.033, 0.183, ax) * (0.4 + 0.6 * smoothstep(1.30, 1.505, y))
    w[body_mask, 0] = (trunk_blend * w0)[body_mask]
    w[body_mask, 1] = (trunk_blend * w1)[body_mask]
    w[body_mask, 2] = (trunk_blend * w2 * (1.0 - cap))[body_mask]
    w[body_mask, 3] = (trunk_blend * w3)[body_mask]
    w[body_mask, 4] = (trunk_blend * w4)[body_mask]

    # Arms (Left 9..13, Right 18..22).
    elbow = smoothstep(0.425, 0.545, ax)
    for half, clavicle in [(x < 0, 9), (x >= 0, 18)]:
        w[half, clavicle] = (trunk_blend * w2 * cap)[half]
        w[half, clavicle + 1] = (arm_blend * (1.0 - elbow))[half]
        w[half, clavicle + 2] = (arm_blend * elbow)[half]

    # Split the inner sleeve from the lifting arm. The outer seam and
    # the cuffs follow the arm through the full range.
    panel = is_shirt * smoothstep(1.51, 1.35, y) * smoothstep(0.306, 0.14, ax)
    panel *= 1 - 0.47 * smoothstep(-0.002, -0.11, z)
    for arm, underarm in [(10, 62), (19, 63)]:
        w[:, underarm] = panel * w[:, arm]
        w[:, arm] -= w[:, underarm]

    # The thumb opposes the fingers. Blend in rest coordinates to avoid
    # pulling the knuckles through the bar on tiny decimated triangles.
    for tag, palm, first, roll, index in [("hand_neg", 13, 23, 43, 47), ("hand_pos", 22, 29, 45, 54)]:
        mask = tags == tag
        distance = ax[mask]
        # Longer blend across the back of the hand for an angled wrist.
        hand = smoothstep(0.755, 0.832, distance + 0.26 * (y[mask] - 1.44))
        knuckle = smoothstep(0.836, 0.867, distance)
        middle = smoothstep(0.868, 0.905, distance)
        tip = smoothstep(0.895, 0.918, distance)
        thumb = smoothstep(0.019, 0.068, z[mask]) * smoothstep(0.865, 0.843, distance)
        thumb *= smoothstep(0.759, 0.791, distance)
        w[mask] = 0
        roll_in = smoothstep(0.709, 0.766, distance)
        roll_out = smoothstep(0.766, 0.804, distance)
        w[mask, roll] = (1 - hand) * (1 - roll_in)
        w[mask, roll + 1] = (1 - hand) * (roll_in - roll_out)
        w[mask, palm - 1] = (1 - hand) * roll_out
        w[mask, palm] = hand - knuckle
        w[mask, first] = knuckle - middle
        # The four fingers separate before their second joints. Keep the
        # original hinge pair for the central, longest finger.
        digit = np.digitize(z[mask], [-0.0225, 0, 0.0225])
        joint = np.choose(digit, [index + 4, index + 2, first + 1, index])
        w[mask, joint] = middle - tip
        w[mask, joint + 1] = tip
        w[mask] *= 1 - thumb[:, None]
        # Start the thumb pad beyond the wrist fold to keep even the
        # web within the four influences available to each vertex.
        pad = thumb * smoothstep(0.036, 0.055, z[mask]) * smoothstep(0.804, 0.817, distance)
        w[mask, first + 3] = thumb - pad
        w[mask, index + 6] = pad

    # The sock follows the shin, so kneeling cannot invert the cuff.
    for leg, bone in ((is_leg_neg, 5), (is_leg_pos, 14)):
        thigh = smoothstep(0.450, 0.560, y[leg])
        w[leg, bone] = thigh
        w[leg, bone + 1] = 1 - thigh

    garment = np.flatnonzero(is_shorts)
    triangles = faces[is_shorts[faces[:, 0]]]
    panels = np.searchsorted(garment, triangles)
    w[np.ix_(garment, [0, 67, 68, 61, 66])] = shorts_weights(verts[is_shorts], panels)

    # A ring at distance d loses up to one radius of clearance as it
    # bends. Blend the part that would cross the crease onto the bisector.
    def envelope(distance: np.ndarray, radius: float, cosine: float) -> np.ndarray:
        gap = radius - cosine * distance
        return np.maximum(gap, 0) / (gap + distance)

    # Keep the widest part of the forearm on its own axis as the
    # biceps shortens, so the inner elbow closes without a hollow.
    flexors = smoothstep(-0.033, 0.032, z + 0.28 * (y - 1.455))
    forearm = 0.36 * bell(ax - 0.599, 0.036) * flexors * (is_arm_neg | is_arm_pos)
    for mask, offset, pivot, flank, inner, outer in [
        (is_arm_neg, ax - 0.485, 27, 35, 0.031, 0.059),
        (is_leg_neg, 0.505 - y, 28, 37, 0.040, 0.065),
        (is_arm_pos, ax - 0.485, 33, 39, 0.031, 0.059),
        (is_leg_pos, 0.505 - y, 34, 41, 0.040, 0.065),
    ]:
        along = offset[mask]
        distance = np.abs(along)
        shallow = envelope(distance, inner, 0.78)
        deep = envelope(distance, outer, 0.26)
        # Fade the crease before it can pull the skin through a cuff.
        deep *= 1 - smoothstep(0.12, 0.17, -along)
        deep -= forearm[mask] * (deep - shallow)
        w[mask] *= 1 - deep[:, None]
        w[mask, pivot] = shallow
        w[mask, flank] = (deep - shallow) * (along < 0)
        w[mask, flank + 1] = (deep - shallow) * (along >= 0)

    # Only the front of the upper arm shortens into the bend. Taper
    # the belly before the sleeve edge and the distal tendon.
    belly = 0.91 * bell(ax - 0.382, 0.054) * smoothstep(0.329, 0.378, ax)
    belly *= smoothstep(0.435, 0.406, ax) * flexors
    for mask, arm, muscle in [(is_arm_neg, 10, 64), (is_arm_pos, 19, 65)]:
        w[mask, muscle] = belly[mask] * w[mask, arm]
        w[mask, arm] -= w[mask, muscle]

    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    # Light Laplacian smoothing ONLY within each shell, keeping head, shoes, and shorts crotch crisp.
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    r_all = np.concatenate([i0, i1, i1, i2, i2, i0])
    c_all = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = coo_matrix((np.ones(len(r_all), dtype=np.float64), (r_all, c_all)), shape=(n, n)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    pin_mask = is_head | is_shoe | is_shirt | is_shorts | np.isin(tags, ("hand_neg", "hand_pos")) | (y < 0.085)

    for _ in range(2):
        w_avg = (adj @ w) / deg[:, None]
        w_new = 0.72 * w + 0.28 * w_avg
        w_new[pin_mask] = w[pin_mask]
        w = w_new

    # Keep top 4 bones per vertex, sorted descending, normalized to 1.0.
    top4_idx = np.argpartition(-w, 4, axis=1)[:, :4]
    top4_w = np.take_along_axis(w, top4_idx, axis=1)
    order = np.argsort(-top4_w, axis=1)
    bones = np.take_along_axis(top4_idx, order, axis=1).astype(np.int32)
    weights = np.maximum(np.take_along_axis(top4_w, order, axis=1), 0.0)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    weights[weights < 1e-4] = 0.0
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    return bones, weights.astype(np.float32)


def generate_mesh(female: bool = False) -> dict:
    """Assemble all crisp single-material shells into one unified skinned mesh."""
    print("Building sculpted shells (tee, collar, shorts, neck, head+face+hair, arms+hands, legs+socks+sneakers)...")
    shells: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = [
        build_shirt_shell(female),
        collar(female),
        shorts(build_shorts_shell(female), female=female),
        build_neck_shell(female),
        *build_head_and_face(female),
        *build_arm_and_hand(-1.0, female=female),
        *build_arm_and_hand(+1.0, female=female),
        *build_leg_sock_shoe(-1.0, female=female),
        *build_leg_sock_shoe(+1.0, female=female),
    ]

    all_v, all_f, all_c, all_tags = [], [], [], []
    offset = 0
    for v, f, c, tag in shells:
        all_v.append(v)
        all_f.append(f + offset)
        all_c.append(c)
        all_tags.extend([tag] * len(v))
        offset += len(v)

    verts = np.vstack(all_v).astype(np.float32)
    faces = np.vstack(all_f).astype(np.int32)
    colors = np.vstack(all_c).astype(np.float32)
    tags = np.asarray(all_tags)

    # Ensure sneaker soles rest cleanly on y = 0.000.
    min_y = float(verts[:, 1].min())
    verts[:, 1] -= min_y
    verts[:, 1] = np.where(verts[:, 1] < 0.0015, 0.0, verts[:, 1])

    bones, weights = compute_skinning_weights(verts, faces, tags)
    # Drape after binding so the cloth pattern, including the sleeve
    # seam, follows the same arm landmarks as the shirt is tailored.
    verts[tags == "shirt"] = drape(verts[tags == "shirt"], female=female)
    # Bake the normals at the uncompressed standing depth.
    standing = verts.copy()
    standing[:, 2] -= 0.024 * np.sum(weights * np.isin(bones, (61, 66)), axis=1)
    normals, colors = shade(standing, faces, colors)
    smooth_wrist_normals(verts, normals)

    print(
        f"Assembled mesh: {len(verts):,} verts, {len(faces):,} tris, "
        f"y in [{verts[:,1].min():.4f}, {verts[:,1].max():.4f}], "
        f"x in [{verts[:,0].min():.4f}, {verts[:,0].max():.4f}]"
    )

    return {
        "vertices": verts, "normals": normals, "indices": faces.ravel(),
        "colors": colors, "bones": bones, "weights": weights,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
    )
    parser.add_argument("--female", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        name = "AthleteFemale.bin" if args.female else "Athlete.bin"
        args.out = Path("ios/WorkoutBuddy/Resources") / name

    mesh = generate_mesh(args.female)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = encode(mesh)
    args.out.write_bytes(text)
    print(f"Wrote {args.out} ({len(text) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
