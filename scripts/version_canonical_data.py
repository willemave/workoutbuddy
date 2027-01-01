#!/usr/bin/env python3
"""Write the version/checksum manifest for canonical exercise catalog JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from canonical_catalog import (
    DEFAULT_CANONICAL_DIR,
    SOURCE_FILES,
    SUPPORTED_SCHEMA_VERSION,
    load_catalog,
    read_json,
    sha256,
)


def build_manifest(canonical_dir: Path, data_version: str) -> dict[str, object]:
    paths = {name: canonical_dir / filename for name, filename in SOURCE_FILES.items()}
    data: dict[str, list[object]] = {}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(path)
        value = read_json(path)
        if not isinstance(value, list):
            raise ValueError(f"canonical source must be a JSON list: {name}")
        data[name] = value
    return {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "data_version": data_version,
        "description": "Canonical exercise catalog for the shipped WorkoutBuddy SQLite database.",
        "counts": {name: len(data[name]) for name in sorted(data)},
        "sources": {
            name: {"path": path.name, "sha256": sha256(path)}
            for name, path in sorted(paths.items())
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Human-readable data revision, for example 2026.08.08.1.")
    parser.add_argument("--canonical-dir", type=Path, default=DEFAULT_CANONICAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.version.strip():
        raise ValueError("--version cannot be blank")
    manifest = build_manifest(args.canonical_dir, args.version)
    output = args.canonical_dir / "catalog.json"
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    load_catalog(output)
    print(json.dumps({"catalog": str(output), **manifest}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
