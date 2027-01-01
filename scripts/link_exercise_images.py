#!/usr/bin/env python3
"""Attach hosted exercise illustration URLs to the canonical exercise catalog."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXERCISES = ROOT / "data" / "canonical" / "exercises.json"
DEFAULT_CARDS = ROOT / "data" / "exercise_illustrations" / "luna-four-up" / "cards"
def image_url(base_url: str, exercise_id: str) -> str:
    return f"{base_url.rstrip('/')}/{quote(exercise_id, safe='-._~')}.png"


def link_images(exercises_path: Path, cards_path: Path, base_url: str) -> dict[str, object]:
    exercises = json.loads(exercises_path.read_text(encoding="utf-8"))
    if not isinstance(exercises, list):
        raise ValueError(f"canonical exercises must be a JSON list: {exercises_path}")

    exercise_ids = {str(record.get("id") or "") for record in exercises}
    expected_card_ids = exercise_ids
    card_ids = {path.stem for path in cards_path.glob("*.png") if path.is_file()}
    missing = sorted(expected_card_ids - card_ids)
    unexpected = sorted(card_ids - expected_card_ids)
    if missing or unexpected:
        raise ValueError(
            "exercise/card mismatch: "
            f"missing={len(missing)} first={missing[:5]}, "
            f"unexpected={len(unexpected)} first={unexpected[:5]}"
        )

    linked = 0
    for exercise in exercises:
        exercise_id = str(exercise["id"])
        display_name = str(exercise.get("name") or exercise_id)
        exercise["image_url"] = image_url(base_url, exercise_id)
        exercise["image_alt"] = f"Illustration demonstrating {display_name}"
        linked += 1

    temporary = exercises_path.with_suffix(exercises_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(exercises, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, exercises_path)
    return {
        "exercises": len(exercises),
        "linked_images": linked,
        "base_url": base_url.rstrip("/"),
        "exercises_path": str(exercises_path),
        "cards_path": str(cards_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        required=True,
        help="Public URL prefix containing the PNG cards, without a trailing slash.",
    )
    parser.add_argument("--exercises", type=Path, default=DEFAULT_EXERCISES)
    parser.add_argument("--cards", type=Path, default=DEFAULT_CARDS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.base_url.startswith("https://"):
        raise ValueError("--base-url must be an HTTPS URL")
    print(
        json.dumps(
            link_images(args.exercises, args.cards, args.base_url),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
