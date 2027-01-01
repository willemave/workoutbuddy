"""Choose the offline demos in the assembled iOS app before code signing."""

import base64
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from motion_pack import HEADER, LENGTH, index, serialize

CORE = Path(__file__).resolve().parents[2] / "ios/WorkoutCore/Sources/WorkoutCore/Resources"


def starter(data: bytes) -> bytes:
    bank = json.loads((CORE / "UnifiedRules.json").read_bytes())
    day = json.loads((CORE / "DayRules.json").read_bytes())
    required = {row["exerciseID"] for row in bank["moves"]} | {
        row["exerciseID"] for row in day if row.get("kinds")
    }
    required.update(bank["zone2IDs"])
    # Additional IDs in RoutineCardMetadata and the pinned fallback rules.
    required.update({"jog-in-place", "dead-bug", "dumbbell-row", "glute-bridge-march", "lateral-raise", "wall-push-up"})
    tracks = index(data)
    if HEADER.unpack_from(data)[1] != 2:
        raise ValueError("A WBMP 2 pack is required to build the offline subset")
    regular = {key for key, (entry, _) in tracks.items() if not entry.get("warmupFor")}
    if missing := required - regular:
        raise ValueError(f"Missing offline workout demos: {sorted(missing)}")
    entries = []
    payload = bytearray()
    for key, (entry, offset) in tracks.items():
        if key in required or entry.get("warmupFor"):
            entries.append(entry)
            length, = LENGTH.unpack_from(data, offset)
            payload.extend(data[offset:offset + LENGTH.size + length])
    return serialize(entries, payload, 2)


def embed(app: Path, download: str, key: str) -> None:
    if download not in ("YES", "NO"):
        raise ValueError("WORKOUT_DOWNLOAD_MOTIONS must be YES or NO")
    if download == "YES" and len(base64.b64decode(key, validate=True)) != 32:
        raise ValueError("Downloading demos requires WORKOUT_CONTENT_PUBLIC_KEY")
    source = CORE / "MotionsPack.bin"
    pack = app / "WorkoutCore_WorkoutCore.bundle/MotionsPack.bin"
    if app.suffix != ".app" or not pack.is_file() or not pack.resolve().is_relative_to(app.resolve()):
        raise ValueError("Expected the motion resource inside the built app")
    # Never modify the package product. Replace the app's own copy atomically,
    # including when the same build folder switches back to fully offline.
    data = source.read_bytes()
    if download == "YES":
        data = starter(data)
    if data != pack.read_bytes():
        with NamedTemporaryFile(dir=pack.parent, delete=False) as out:
            out.write(data)
        staged = Path(out.name)
        staged.chmod(0o644)
        staged.replace(pack)


if __name__ == "__main__":
    bundle = Path(os.environ["TARGET_BUILD_DIR"]) / os.environ["UNLOCALIZED_RESOURCES_FOLDER_PATH"]
    embed(bundle, os.environ.get("WORKOUT_DOWNLOAD_MOTIONS", "NO"), os.environ.get("WORKOUT_CONTENT_PUBLIC_KEY", ""))
