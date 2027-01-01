#!/usr/bin/env python3
"""Deduplicate exact one-move exercise-source records in the manifest.

Use cluster_exercise_sources_qwen.py for semantic alias/near-duplicate review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from build_exercise_library import normalize_name, slugify


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
DEFAULT_REPORT = ROOT / "data" / "archive" / "exercise_source_dedupe_report.json"

EXERCISE_SOURCE_BATCHES = {
    "curated_equipment_2026_05_13",
    "curated_conditioning_2026_05_13",
    "curated_exercise_library_expansion_2026_05_22",
    "web_discovered_equipment_exercises_2026_05_22",
}


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def move_name(record: dict[str, Any]) -> str | None:
    moves = record.get("moves") or []
    if len(moves) != 1:
        return None
    move = moves[0]
    if isinstance(move, dict):
        return str(move.get("name") or "").strip() or None
    return str(move).strip() or None


def is_exercise_source(record: dict[str, Any]) -> bool:
    if not move_name(record):
        return False
    batch = record.get("collection_batch")
    source_type = record.get("source_type")
    moves_source = record.get("moves_source")
    category_path = record.get("category_path") or []
    return (
        batch in EXERCISE_SOURCE_BATCHES
        or source_type in {"web_library", "library"}
        or moves_source in {
            "web_discovered_equipment_exercises",
            "curated_exercise_library_expansion",
            "equipment_single_move",
            "conditioning_single_move",
        }
        or category_path[:1] == ["Exercise Library"]
    )


def quality_rank(record: dict[str, Any]) -> tuple[int, int, str]:
    """Higher is better."""
    source_type = record.get("source_type") or ""
    batch = record.get("collection_batch") or ""
    source_url = record.get("source_url") or ""
    has_timestamp = bool((record.get("moves") or [{}])[0].get("timestamp")) if isinstance((record.get("moves") or [{}])[0], dict) else False

    score = 0
    if source_type == "youtube":
        score += 100
    if has_timestamp:
        score += 20
    if batch == "web_discovered_equipment_exercises_2026_05_22":
        score += 60
    if source_type == "web_library":
        score += 45
    if batch == "curated_exercise_library_expansion_2026_05_22":
        score += 10
    if source_url:
        score += 5
    if "youtube.com" in source_url:
        score += 10
    return (score, len(json.dumps(record, ensure_ascii=False, sort_keys=True)), source_url)


def dedupe(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    best_by_exercise: dict[str, tuple[int, dict[str, Any]]] = {}
    duplicate_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    for index, record in enumerate(records):
        if not is_exercise_source(record):
            continue
        raw_move = move_name(record)
        if not raw_move:
            continue
        canonical = normalize_name(raw_move)
        if not canonical:
            continue
        key = slugify(canonical)
        duplicate_groups.setdefault(key, []).append((index, record))
        current = best_by_exercise.get(key)
        candidate = (index, record)
        if current is None or quality_rank(record) > quality_rank(current[1]):
            best_by_exercise[key] = candidate

    remove_indexes: set[int] = set()
    removed: list[dict[str, Any]] = []
    for key, group in duplicate_groups.items():
        if len(group) < 2:
            continue
        keep_index, keep_record = best_by_exercise[key]
        for index, record in group:
            if index == keep_index:
                continue
            remove_indexes.add(index)
            removed.append(
                {
                    "canonical_exercise": key,
                    "removed_title": record.get("title"),
                    "removed_batch": record.get("collection_batch"),
                    "removed_source": record.get("source_url"),
                    "kept_title": keep_record.get("title"),
                    "kept_batch": keep_record.get("collection_batch"),
                    "kept_source": keep_record.get("source_url"),
                }
            )

    retained = [record for index, record in enumerate(records) if index not in remove_indexes]
    return retained, removed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.manifest)
    retained, removed = dedupe(records)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "dry_run": args.dry_run,
                "input_records": len(records),
                "removed_records": len(removed),
                "retained_records": len(retained),
                "removed": removed,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not args.dry_run:
        write_manifest(args.manifest, retained)
    print(
        json.dumps(
            {
                "removed": len(removed),
                "retained": len(retained),
                "report": str(args.report),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
