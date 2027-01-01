"""Little-endian arrays in SceneKit source order. No SIMD padding."""

import struct

import numpy as np

# Match AthleteRig.bind in metres. The first 23 entries are the original WBAT skeleton.
BONES = [
    ("pelvis",       ( 0.000, 0.930, 0.000)),  # 0
    ("lower_spine",  ( 0.000, 1.080, 0.000)),  # 1
    ("upper_spine",  ( 0.000, 1.290, 0.000)),  # 2
    ("neck",         ( 0.000, 1.500, 0.000)),  # 3
    ("head",         ( 0.000, 1.668, 0.000)),  # 4
    ("hip_neg",      (-0.105, 0.930, 0.000)),  # 5
    ("knee_neg",     (-0.105, 0.505, 0.000)),  # 6
    ("ankle_neg",    (-0.105, 0.080, 0.000)),  # 7
    ("toe_neg",      (-0.105, 0.036, 0.160)),  # 8
    ("clavicle_neg", (-0.080, 1.450, 0.000)),  # 9
    ("shoulder_neg", (-0.185, 1.450, 0.000)),  # 10
    ("elbow_neg",    (-0.485, 1.450, 0.000)),  # 11
    ("wrist_neg",    (-0.765, 1.450, 0.000)),  # 12
    ("hand_neg",     (-0.835, 1.450, 0.000)),  # 13
    ("hip_pos",      ( 0.105, 0.930, 0.000)),  # 14
    ("knee_pos",     ( 0.105, 0.505, 0.000)),  # 15
    ("ankle_pos",    ( 0.105, 0.080, 0.000)),  # 16
    ("toe_pos",      ( 0.105, 0.036, 0.160)),  # 17
    ("clavicle_pos", ( 0.080, 1.450, 0.000)),  # 18
    ("shoulder_pos", ( 0.185, 1.450, 0.000)),  # 19
    ("elbow_pos",    ( 0.485, 1.450, 0.000)),  # 20
    ("wrist_pos",    ( 0.765, 1.450, 0.000)),  # 21
    ("hand_pos",     ( 0.835, 1.450, 0.000)),  # 22
    ("knuckle_neg",  (-0.8495, 1.4335, 0.000)),
    ("finger_neg",   (-0.8825, 1.4335, 0.000)),
    ("tip_neg",      (-0.9025, 1.4335, 0.000)),
    ("thumb_neg",    (-0.793, 1.439, 0.028)),
    ("elbow_fold_neg", (-0.485, 1.450, 0.000)),
    ("knee_fold_neg",  (-0.105, 0.505, 0.000)),
    ("knuckle_pos",  ( 0.8495, 1.4335, 0.000)),
    ("finger_pos",   ( 0.8825, 1.4335, 0.000)),
    ("tip_pos",      ( 0.9025, 1.4335, 0.000)),
    ("thumb_pos",    ( 0.793, 1.439, 0.028)),
    ("elbow_fold_pos", ( 0.485, 1.450, 0.000)),
    ("knee_fold_pos",  ( 0.105, 0.505, 0.000)),
]

for side, elbow, knee in [("neg", 27, 28), ("pos", 33, 34)]:
    for joint, pivot in [("elbow", elbow), ("knee", knee)]:
        for portion in ("proximal", "distal"):
            BONES.append((f"{joint}_{portion}_{side}", BONES[pivot][1]))

for side, wrist in [("neg", 12), ("pos", 21)]:
    BONES.append((f"forearm_roll_{side}", BONES[wrist][1]))
    BONES.append((f"wrist_fold_{side}", BONES[wrist][1]))

for side, first, sign in [("neg", 23, -1), ("pos", 29, 1)]:
    for finger in ("index", "ring", "little"):
        BONES.append((f"{finger}_{side}", BONES[first + 1][1]))
        BONES.append((f"{finger}_tip_{side}", BONES[first + 2][1]))
    BONES.append((f"thumb_tip_{side}", (sign * 0.81791, 1.43321, 0.04885)))

BONES.append(("seat", BONES[0][1]))
BONES.append(("underarm_neg", BONES[10][1]))
BONES.append(("underarm_pos", BONES[19][1]))
BONES.append(("biceps_neg", BONES[10][1]))
BONES.append(("biceps_pos", BONES[19][1]))
BONES.append(("seat_volume", BONES[0][1]))
BONES.append(("shorts_neg", BONES[5][1]))
BONES.append(("shorts_pos", BONES[14][1]))

HEADER = struct.Struct("<4sIII")
RIG_VERSION = 2
FIELDS = [
    ("vertices", 3, "<f4"),
    ("normals", 3, "<f4"),
    ("colors", 3, "<f4"),
    ("weights", 4, "<f4"),
    ("bones", 4, "<u2"),
    ("indices", 1, "<u2"),
]


def encode(mesh):
    count = len(mesh["vertices"])
    indices = len(mesh["indices"])
    if count > 65535 or indices % 3:
        raise ValueError("Invalid vertex or index count")
    data = bytearray(HEADER.pack(b"WBAT", RIG_VERSION, count, indices))
    for key, width, dtype in FIELDS:
        values = np.asarray(mesh[key], dtype=dtype)
        if values.size != (indices if key == "indices" else count * width):
            raise ValueError(key)
        if key == "colors":
            values = np.where(
                values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4
            )
        data.extend(values.tobytes())
    return data


def decode(data):
    magic, version, count, indices = HEADER.unpack_from(data)
    if magic != b"WBAT" or version not in (1, RIG_VERSION) or len(
        data
    ) != HEADER.size + count * 60 + indices * 2:
        raise ValueError("Invalid athlete header")
    offset = HEADER.size
    mesh = {"version": version}
    for key, width, dtype in FIELDS:
        size = indices if key == "indices" else count * width
        values = np.frombuffer(data, dtype, size, offset)
        offset += values.nbytes
        if key == "colors":
            values = np.where(
                values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055
            )
        mesh[key] = values.reshape(count, width) if width > 1 else values
    if mesh["bones"].max() >= (23 if version == 1 else len(BONES)):
        raise ValueError("Bone outside athlete skeleton")
    return mesh
