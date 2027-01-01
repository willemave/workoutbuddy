"""WBMP exercise metadata and lossless little-endian Float32 samples."""

import hashlib
import json
import struct
import zlib

HEADER = struct.Struct("<4sII")
FRAME = struct.Struct("<76f")
LENGTH = struct.Struct("<I")


def index(data: bytes) -> dict[str, tuple[dict, int]]:
    if not HEADER.size + 32 <= len(data) <= 64 << 20:
        raise ValueError("Invalid motion pack size")
    magic, version, length = HEADER.unpack_from(data)
    offset = HEADER.size + length
    end = len(data) - 32
    if magic != b"WBMP" or version not in (1, 2) or length % 4 or offset > end:
        raise ValueError("Invalid motion header")
    if hashlib.sha256(memoryview(data)[:end]).digest() != data[end:]:
        raise ValueError("Invalid motion checksum")
    entries = json.loads(data[HEADER.size:offset])
    result = {}
    expanded = 0
    for entry in entries:
        key = entry["id"]
        if key in result or not 2 <= entry["count"] <= 3601:
            raise ValueError(key)
        result[key] = (entry, offset)
        size = FRAME.size * entry["count"]
        if version == 1:
            offset += size * (1 + entry["hasMirror"])
        else:
            expanded += size
            if expanded > 512 << 20 or offset + LENGTH.size > end:
                raise ValueError(f"Invalid motion size for {key}")
            length, = LENGTH.unpack_from(data, offset)
            if not length or offset + LENGTH.size + length > end:
                raise ValueError(f"Invalid compressed motion for {key}")
            offset += LENGTH.size + length
    if not result or offset != end:
        raise ValueError("Invalid motion payload")
    return result


def inflate(data: bytes, offset: int, count: int) -> bytes:
    length, = LENGTH.unpack_from(data, offset)
    start = offset + LENGTH.size
    stream = zlib.decompressobj()
    expected = FRAME.size * count
    try:
        planes = stream.decompress(data[start:start + length], expected + 1)
    except zlib.error as error:
        raise ValueError("Invalid compressed samples") from error
    if not stream.eof or stream.unused_data or len(planes) != expected:
        raise ValueError("Incorrect motion frame count or trailing bytes")
    return planes


def workout_ids(data: bytes) -> set[str]:
    # Content ingestion uses just the standard library. A shortened warm-up
    # variant cannot stand in for a loaded exercise.
    entries = index(data)
    if HEADER.unpack_from(data)[1] == 2:
        for entry, offset in entries.values():
            inflate(data, offset, entry["count"])
    return {key for key, (entry, _) in entries.items() if not entry.get("warmupFor")}


def compress(entry: dict, frames: list, other: list) -> bytes:
    import numpy as np
    from kinematics import reflect

    samples = np.asarray(frames, dtype="<f4")
    if samples.shape != (entry["count"], FRAME.size // 4):
        raise ValueError(f"Invalid frame width for {entry['id']}")
    if entry["hasMirror"]:
        # Only the landmarks change sides. Never discard a separately
        # authored track or a camera correction when folding a reflection.
        mirror = samples.copy()
        mirror[:, :72] = reflect(samples[:, :72].reshape(-1, 24, 3)).reshape(-1, 72)
        if mirror.tobytes() != np.asarray(other, dtype="<f4").tobytes():
            raise ValueError(f"Non-reflected second track for {entry['id']}")
    # Unsigned differences on the bit patterns preserve even signed zero.
    # Group by byte plane, then channel, then time, before deflating.
    bits = samples.view("<u4")
    delta = np.diff(bits, axis=0, prepend=np.zeros_like(bits[:1])).T.copy()
    stream = zlib.compress(delta.view("u1").reshape(-1, 4).T.tobytes())
    return LENGTH.pack(len(stream)) + stream


def encode(clips, *, legacy: bool = False) -> bytes:
    entries = []
    payload = bytearray()
    for clip in sorted(clips, key=lambda c: c["id"]):
        entry = dict(clip)
        frames = entry.pop("frames")
        other = entry.pop("mirrored", frames)
        entry.setdefault("duration", 3)
        entry.update(count=len(frames), hasMirror=frames != other)
        if len(frames) != len(other):
            raise ValueError(entry["id"])
        entries.append(entry)
        if legacy:
            for frame in frames + (other if entry["hasMirror"] else []):
                payload.extend(FRAME.pack(*frame))
        else:
            payload.extend(compress(entry, frames, other))
    return serialize(entries, payload, 1 if legacy else 2)


def serialize(entries: list[dict], payload: bytearray, version: int) -> bytes:
    meta = json.dumps(
        entries, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    meta += b" " * (-len(meta) % 4)
    data = HEADER.pack(b"WBMP", version, len(meta)) + meta + payload
    data += hashlib.sha256(data).digest()
    index(data)
    return data
