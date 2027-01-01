#!/usr/bin/env python3
"""Remove obvious resource/promo records that are not usable workout sources."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
DEFAULT_REPORT = ROOT / "data" / "archive" / "non_workout_prune_report.json"

NON_WORKOUT_PATTERNS = [
    r"^\s*[🔍📌👉✅⭐🎯]\s*check out these resources",
    r"\bcheck out these resources\b",
    r"\bresources mentioned\b",
    r"\bmore resources\b",
    r"\bwatch next\b",
    r"\bsubscribe\b",
    r"\bfollow me\b",
    r"\bbusiness inquiries?\b",
    r"\baffiliate\b",
    r"\bpromo code\b",
    r"\bdiscount code\b",
    r"\bshop (?:my|our)\b",
    r"\bdownload my\b",
    r"\bmeal plan\b",
    r"\bnot a workout\b",
    r"\bhow to build ai authority\b",
]

WORKOUT_SIGNAL_PATTERNS = [
    r"\bworkout\b",
    r"\broutine\b",
    r"\bfollow along\b",
    r"\bexercise(?:s)?\b",
    r"\bcircuit\b",
    r"\bsets?\b",
    r"\breps?\b",
    r"\bphysical therapy\b",
    r"\brehab\b",
]


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def has_move_signal(record: dict[str, Any]) -> bool:
    return bool(record.get("moves"))


def should_remove(record: dict[str, Any]) -> tuple[bool, str | None]:
    title = str(record.get("title") or "")
    original_title = str(record.get("original_title") or "")
    description = str(record.get("description") or "")
    haystack = f"{title}\n{original_title}\n{description}"
    lowered = haystack.lower()

    matched_pattern = next((pattern for pattern in NON_WORKOUT_PATTERNS if re.search(pattern, lowered)), None)
    if not matched_pattern:
        return False, None

    if has_move_signal(record):
        return False, None
    if any(re.search(pattern, lowered) for pattern in WORKOUT_SIGNAL_PATTERNS):
        return False, None
    return True, matched_pattern


def write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.manifest)
    retained: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []

    for record in records:
        remove, reason = should_remove(record)
        if remove:
            removed.append(
                {
                    "title": record.get("title"),
                    "source_url": record.get("source_url"),
                    "category_path": record.get("category_path"),
                    "reason": reason,
                    "record": record,
                }
            )
        else:
            retained.append(record)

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
    print(json.dumps({"removed": len(removed), "retained": len(retained), "report": str(args.report)}, indent=2))


if __name__ == "__main__":
    main()
