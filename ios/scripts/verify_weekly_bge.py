"""Check the ordered Core ML index, weekly adapters and Head 1 projection."""

import hashlib
import json
import struct
import sys
from pathlib import Path


def tensors(path: Path, dtype: str) -> dict[str, tuple[int, ...]]:
    data = path.read_bytes()
    if len(data) < 8:
        raise SystemExit(f"Missing safetensors header in {path}")
    size = struct.unpack_from("<Q", data)[0]
    if size > len(data) - 8:
        raise SystemExit(f"Safetensors header out of bounds in {path}")
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__", None)
    if not header or any(tensor.get("dtype") != dtype for tensor in header.values()):
        raise SystemExit(f"Expected only {dtype} tensors in {path}")
    return {name: tuple(tensor["shape"]) for name, tensor in header.items()}


assets = Path(sys.argv[1])
manifest = json.loads((assets / "WeeklyCatalog/manifest.json").read_text())
weights = assets.parent / "WorkoutCore/Sources/WorkoutCore/Resources/Weekly"
head_data = (weights / "head.json").read_bytes()
if hashlib.sha256(head_data).hexdigest() != manifest["head"]:
    raise SystemExit("BGE index and weekly preference head differ")
head = json.loads(head_data)
for filename, key in [
    ("adapters.safetensors", "adapterSHA256"),
    ("adapter_config.json", "configSHA256"),
]:
    if hashlib.sha256((weights / filename).read_bytes()).hexdigest() != head[key]:
        raise SystemExit(f"Weekly adapter checksum mismatch: {filename}")
release_path = Path(sys.argv[2])
release = json.loads(release_path.read_text()) if release_path.exists() else None
if release is not None:
    if release["model"]["revision"] != head["revision"]:
        raise SystemExit("Qwen release and weekly weights use different base revisions")
    catalog = release["catalog"]
    if (catalog["catalogVersion"], catalog["exerciseCount"]) != (
        manifest["catalogVersion"],
        manifest["exercises"],
    ):
        raise SystemExit("Rebuild the weekly BGE index for this catalog release")
for name, expected in manifest["modelFiles"].items():
    file = assets / "WorkoutBGE.mlpackage" / name
    if file.exists():
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"BGE compiler input checksum mismatch: {name}")
if release is not None and "bgeModel" in release:
    bge = release["bgeModel"]
    if bge["revision"] != manifest["revision"] or bge["checkpoint"] != manifest["checkpoint"]:
        raise SystemExit("R2 BGE model and WeeklyCatalog manifest use different checkpoints")
    bge_by_name = {entry["name"]: entry["sha256"] for entry in bge["files"]}
    for rel_path, expected in manifest["modelFiles"].items():
        leaf = Path(rel_path).name
        if bge_by_name.get(leaf) != expected:
            raise SystemExit(f"R2 BGE model checksum mismatch for {rel_path}")
elif not (assets / "WorkoutBGE.mlpackage").exists():
    raise SystemExit("Missing both bundled WorkoutBGE.mlpackage and release_manifest bgeModel")

decision = weights / "Decision"
manifest_data = (decision / "manifest.json").read_bytes()
bundle = json.loads(manifest_data)
if bundle["candidate"] != "jointmix16-2":
    raise SystemExit("Unknown Head 1 reader")
if bundle["role"] != "coach_decision" or bundle["revision"] != head["revision"]:
    raise SystemExit("Head 1 must match the bundled weekly Qwen release")
if set(bundle["files"]) != {"adapter_config.json", "adapters.safetensors", "head.safetensors", "labels.json"}:
    raise SystemExit("Incomplete Head 1 manifest")
for name, expected in bundle["files"].items():
    if hashlib.sha256((decision / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Head 1 checksum mismatch: {name}")
config = json.loads((decision / "adapter_config.json").read_text())
labels = json.loads((decision / "labels.json").read_text())
if config["pool"] != "post" or config["num_layers"] != 16 or config["lora_parameters"]["rank"] != 8:
    raise SystemExit("Unexpected Head 1 adapter or pooling configuration")
if len(tensors(decision / "adapters.safetensors", "BF16")) != 144:
    raise SystemExit("Expected 144 Head 1 adapter tensors")
if not isinstance(labels, list) or len(labels) != 96 or len(set(labels)) != 96:
    raise SystemExit("Expected 96 unique Head 1 labels")
if tensors(decision / "head.safetensors", "F32") != {
    "projection.weight": (96, 1024),
    "projection.bias": (96,),
}:
    raise SystemExit("Invalid Head 1 projection")
if hashlib.sha256(manifest_data).hexdigest() != (weights / "decision.sha256").read_text().strip():
    raise SystemExit("Head 1 manifest differs from the release digest")
