#!/usr/bin/env python3
"""Build a normalized exercise library linked to workout records."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from exercise_pipeline_common import is_reviewed_non_exercise_text

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
DATABASE = ROOT / ".cache" / "workoutbuddy" / "curation.sqlite"
EXERCISE_LIBRARY = ROOT / "data" / "canonical" / "exercises.json"
WORKOUT_EXERCISES = ROOT / "data" / "canonical" / "workout_exercises.json"

ALIASES = {
    "kb swing": "kettlebell swing",
    "kb swings": "kettlebell swing",
    "kettlebell swings": "kettlebell swing",
    "push ups": "push up",
    "pushups": "push up",
    "push up": "push up",
    "jumping jacks": "jumping jack",
    "mountain climbers": "mountain climber",
    "burpees": "burpee",
    "squats": "squat",
    "lunges": "lunge",
    "skaters": "skater",
    "butt kicks": "butt kick",
    "high knees": "high knee",
    "planks": "plank",
}

EQUIPMENT_TERMS = {
    "dumbbell": ["dumbbell", "db"],
    "kettlebell": ["kettlebell", "kb"],
    "trx": ["trx", "suspension"],
    "barbell": ["barbell"],
    "medicine ball": ["medicine ball", "med ball"],
    "slam ball": ["slam ball"],
    "resistance band": ["band"],
    "battle ropes": ["battle rope", "battle ropes"],
    "air bike": ["air bike", "assault bike", "fan bike"],
    "step block": ["step block", "step-up block", "step up block", "low box", "plyo box", "box"],
    "incline bench": ["incline bench"],
    "decline bench": ["decline bench"],
    "bench": ["bench"],
}

BAD_EXERCISE_RE = re.compile(
    r"\b(?:stay connected|subscribe|instagram|youtube|playlist|more workouts|"
    r"shop|promo|codes|discount|affiliate|link|program|challenge|"
    r"gmail|mail|business inquiries?|contact|"
    r"workout|workout time|total workout|warm ?up|cool ?down|intro|introduction|"
    r"demo|circuit|superset|set|round|finisher|rest|break|tabata hiit)\b",
    re.IGNORECASE,
)

GENERIC_LABELS = {
    "abs",
    "arms",
    "back",
    "biceps",
    "cardio",
    "chest",
    "core",
    "legs",
    "shoulders",
    "triceps",
    "upper body",
    "lower body",
    "full body",
}

REHAB_EXERCISES = {
    "quad set",
}

# Static yoga poses are intentionally outside WorkoutBuddy's exercise catalog.
# Keep this exact-name based so strength and HIIT movements that merely pass
# through a yoga-shaped position (for example, Downward Dog to Push Up) remain.
YOGA_POSE_EXERCISES = {
    "boat pose",
    "bound angle pose",
    "bridge pose",
    "camel pose",
    "cat cow",
    "chair pose",
    "child s pose",
    "cobra pose",
    "corpse pose",
    "cow face pose",
    "dancer pose",
    "downward dog",
    "downward facing dog",
    "eagle pose",
    "extended side angle pose",
    "fish pose",
    "frog pose",
    "garland pose",
    "happy baby pose",
    "half moon pose",
    "headstand pose",
    "hero pose",
    "legs up the wall pose",
    "locust pose",
    "lotus pose",
    "mountain pose",
    "pigeon hold",
    "pigeon pose",
    "plow pose",
    "puppy pose",
    "seated forward fold pose",
    "shoulder stand pose",
    "sphinx pose",
    "staff pose",
    "standing forward fold pose",
    "tree pose",
    "triangle pose",
    "upward facing dog",
    "warrior i pose",
    "warrior ii pose",
    "warrior iii pose",
    "warrior one pose",
    "warrior three pose",
    "warrior two pose",
    "wheel pose",
}

YOGA_POSE_NAME_RE = re.compile(r"\bpose\b", re.IGNORECASE)
CAT_COW_RE = re.compile(r"\bcat\s+(?:and|&)\s+cow\b|\bcat\s+cow\b", re.IGNORECASE)


def is_excluded_yoga_pose(raw_name: str, normalized: str) -> bool:
    """Return true for yoga-pose entries, without filtering compound exercises."""
    raw_text = str(raw_name).strip()
    normalized_text = str(normalized).strip()
    if normalized_text in YOGA_POSE_EXERCISES:
        return True
    # Pose variants often append laterality, reaches, squeezes, or transitions.
    # Superman Pose is a conventional strength-exercise alias, not a yoga pose.
    if YOGA_POSE_NAME_RE.search(raw_text) and "superman" not in normalized_text:
        return True
    return bool(CAT_COW_RE.search(raw_text)) or normalized_text == "pigeon hold"

MUSCLE_HINTS = {
    "core": ["plank", "crunch", "abs", "sit up", "mountain climber", "russian twist", "dead bug", "toe tap"],
    "lower body": ["squat", "lunge", "glute", "bridge", "deadlift", "rdl", "calf", "leg", "skater", "swing"],
    "upper body": ["push up", "row", "press", "curl", "tricep", "shoulder", "chest", "fly"],
    "cardio": ["jump", "jack", "burpee", "high knee", "fast feet", "run", "shuffle", "hop", "skater", "swing"],
}


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slugify(value: str) -> str:
    value = normalize_name(value)
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value or "exercise"


def normalize_name(value: str) -> str:
    text = value.lower()
    text = re.sub(r"\bdb\b", "dumbbell", text)
    text = re.sub(r"^\s*(?:\(?\d+\)?\s*[-–.:]\s*)", "", text)
    text = re.sub(r"^\s*(?:next\s+(?:up\s+)?(?:exercise\s+)?|now\s+|coming\s+up\s+)", "", text)
    text = re.sub(r"^\s*exercise\s*#?\s*\d*\s*[:.-]?\s*", "", text)
    text = re.sub(r"\b(?:left|right|l|r)\b", "", text)
    text = re.sub(r"\b(?:alt|alternating)\b", "alternating", text)
    text = re.sub(r"\b(?:x\d+|\d+x)\b", "", text)
    text = re.sub(r"\b\d+\b", "", text)
    text = re.sub(r"[^a-z0-9+ ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return ALIASES.get(text, text)


def is_valid_exercise(raw_name: str, normalized: str) -> bool:
    if not normalized or len(normalized) < 4:
        return False
    if is_excluded_yoga_pose(raw_name, normalized):
        return False
    if is_reviewed_non_exercise_text(raw_name) or is_reviewed_non_exercise_text(normalized):
        return False
    if normalized in REHAB_EXERCISES:
        return True
    if normalized in GENERIC_LABELS:
        return False
    if BAD_EXERCISE_RE.search(raw_name) or BAD_EXERCISE_RE.search(normalized):
        return False
    return not (
        len(normalized.split()) == 1
        and normalized
        not in {
            "burpee",
            "squat",
            "lunge",
            "plank",
            "pushup",
            "skater",
            "crunch",
            "deadlift",
            "row",
        }
    )


def display_name(name: str) -> str:
    return " ".join(part.capitalize() if part not in {"to", "and", "with"} else part for part in name.split())


def infer_equipment(name: str) -> list[str]:
    found = set()
    haystack = name.lower()
    for label, terms in EQUIPMENT_TERMS.items():
        if any(term in haystack for term in terms):
            found.add(label)
    return sorted(found)


def infer_focus(name: str, category_path: list[str]) -> list[str]:
    haystack = f"{name.lower()} {' '.join(category_path).lower()}"
    focus = []
    for label, terms in MUSCLE_HINTS.items():
        if any(term in haystack for term in terms):
            focus.append(label)
    return focus or [category_path[-1].lower() if category_path else "general"]


def move_names(record: dict[str, Any]) -> list[str]:
    names = []
    for move in record.get("moves") or []:
        name = move.get("name") if isinstance(move, dict) else str(move)
        if name:
            names.append(name)
    return names


def workout_id(record: dict[str, Any]) -> str:
    if record.get("id"):
        return str(record["id"])
    file_path = record.get("file_path")
    if file_path:
        return Path(file_path).parent.name
    return slugify(record.get("title") or record.get("source_url") or "workout")


def build(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    exercise_rows: dict[str, dict[str, Any]] = {}
    workout_links = []

    for record in records:
        workout_key = workout_id(record)
        category_path = record.get("category_path") or []
        links = []
        for index, raw_name in enumerate(move_names(record), start=1):
            normalized = normalize_name(raw_name)
            if not is_valid_exercise(raw_name, normalized):
                continue
            exercise_id = slugify(normalized)
            row = exercise_rows.setdefault(
                exercise_id,
                {
                    "id": exercise_id,
                    "name": display_name(normalized),
                    "canonical_name": normalized,
                    "raw_names": Counter(),
                    "workout_count": 0,
                    "categories": Counter(),
                    "equipment": Counter(),
                    "focus": Counter(),
                    "examples": [],
                },
            )
            row["raw_names"][raw_name] += 1
            row["categories"][" / ".join(category_path)] += 1
            for equipment in infer_equipment(raw_name):
                row["equipment"][equipment] += 1
            for focus in infer_focus(raw_name, category_path):
                row["focus"][focus] += 1
            if len(row["examples"]) < 5:
                row["examples"].append({"workout_title": record.get("title"), "raw_name": raw_name})
            links.append({"exercise_id": exercise_id, "raw_name": raw_name, "order": index})

        seen_exercises = {link["exercise_id"] for link in links}
        for exercise_id in seen_exercises:
            exercise_rows[exercise_id]["workout_count"] += 1
        workout_links.append(
            {
                "workout_id": workout_key,
                "title": record.get("title"),
                "category": " / ".join(category_path),
                "duration_minutes": record.get("duration_minutes"),
                "equipment": record.get("equipment") or [],
                "source_url": record.get("source_url"),
                "file_path": record.get("file_path"),
                "exercises": links,
            }
        )

    library = []
    for row in exercise_rows.values():
        library.append(
            {
                "id": row["id"],
                "name": row["name"],
                "canonical_name": row["canonical_name"],
                "workout_count": row["workout_count"],
                "raw_names": [name for name, _ in row["raw_names"].most_common(12)],
                "categories": [name for name, _ in row["categories"].most_common(8)],
                "equipment": [name for name, _ in row["equipment"].most_common()],
                "focus": [name for name, _ in row["focus"].most_common()],
                "examples": row["examples"],
            }
        )
    library.sort(key=lambda item: (item["workout_count"], item["name"]), reverse=True)
    return library, workout_links


def json_list(value: str | None) -> list[str]:
    return [str(item) for item in json.loads(value or "[]")]


def build_from_database(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Export the canonical pipeline identities rather than re-normalizing raw names."""
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        exercise_rows = connection.execute(
            """
            SELECT id, canonical_name, display_name, difficulty,
                   difficulty_confidence, workout_count, occurrence_count,
                   category_json, equipment_json, focus_json
            FROM exercises
            ORDER BY workout_count DESC, display_name DESC
            """
        ).fetchall()
        occurrences = connection.execute(
            """
            SELECT we.exercise_id, we.raw_name, we.position, we.timestamp,
                   we.timestamp_seconds, we.duration_seconds, we.youtube_move_url,
                   we.source_kind, we.conditioning_score, we.conditioning_reasons_json,
                   w.id AS workout_id, w.title AS workout_title,
                   w.category, w.duration_minutes, w.equipment_json,
                   w.source_url, w.file_path
            FROM workout_exercises we
            JOIN workouts w ON w.id = we.workout_id
            ORDER BY w.id, we.position, we.id
            """
        ).fetchall()
        workouts = connection.execute(
            """
            SELECT id, title, category, duration_minutes, equipment_json,
                   source_url, file_path
            FROM workouts
            ORDER BY id
            """
        ).fetchall()
    finally:
        connection.close()

    raw_names: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    links_by_workout: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in occurrences:
        exercise_id = str(row["exercise_id"])
        raw_name = str(row["raw_name"])
        raw_names[exercise_id][raw_name] += 1
        if len(examples[exercise_id]) < 5:
            examples[exercise_id].append({"workout_title": row["workout_title"], "raw_name": raw_name})
        links_by_workout[str(row["workout_id"])].append(
            {
                "exercise_id": exercise_id,
                "raw_name": raw_name,
                "order": int(row["position"]),
                "timestamp": row["timestamp"],
                "timestamp_seconds": row["timestamp_seconds"],
                "duration_seconds": row["duration_seconds"],
                "youtube_move_url": row["youtube_move_url"],
                "source_kind": row["source_kind"],
                "conditioning_score": int(row["conditioning_score"] or 0),
                "conditioning_reasons": json_list(row["conditioning_reasons_json"]),
            }
        )

    library = [
        {
            "id": str(row["id"]),
            "name": str(row["display_name"]),
            "canonical_name": str(row["canonical_name"]),
            "difficulty": str(row["difficulty"]),
            "difficulty_confidence": float(row["difficulty_confidence"] or 0),
            "workout_count": int(row["workout_count"]),
            "occurrence_count": int(row["occurrence_count"]),
            "raw_names": [name for name, _ in raw_names[str(row["id"])].most_common(12)],
            "categories": json_list(row["category_json"]),
            "equipment": json_list(row["equipment_json"]),
            "focus": json_list(row["focus_json"]),
            "examples": examples[str(row["id"])],
        }
        for row in exercise_rows
    ]
    workout_links = [
        {
            "workout_id": str(row["id"]),
            "title": row["title"],
            "category": row["category"],
            "duration_minutes": row["duration_minutes"],
            "equipment": json_list(row["equipment_json"]),
            "source_url": row["source_url"],
            "file_path": row["file_path"],
            "exercises": links_by_workout[str(row["id"])],
        }
        for row in workouts
    ]
    return library, workout_links


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--legacy-manifest-normalization",
        action="store_true",
        help="Use the pre-pipeline raw-manifest normalizer instead of canonical SQLite identities.",
    )
    parser.add_argument("--library", type=Path, default=EXERCISE_LIBRARY)
    parser.add_argument("--links", type=Path, default=WORKOUT_EXERCISES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.legacy_manifest_normalization:
        library, links = build(load_records(args.manifest))
    else:
        library, links = build_from_database(args.database)
    args.library.parent.mkdir(parents=True, exist_ok=True)
    args.links.parent.mkdir(parents=True, exist_ok=True)
    args.library.write_text(json.dumps(library, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.links.write_text(json.dumps(links, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "workouts": len(links),
                "unique_exercises": len(library),
                "exercise_links": sum(len(link["exercises"]) for link in links),
                "library": str(args.library),
                "links": str(args.links),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
