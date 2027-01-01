#!/usr/bin/env python3
"""Migrate the canonical WorkoutBuddy corpus to an exercise-only catalog.

The legacy workout records are treated only as migration inputs. The generated
canonical v2 sources contain unique exercises, normalized facets and aliases,
and source provenance without retaining workout or routine structure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANONICAL_DIR = ROOT / "data" / "canonical"
DEFAULT_EXERCISES = DEFAULT_CANONICAL_DIR / "exercises.json"
DEFAULT_WORKOUTS = DEFAULT_CANONICAL_DIR / "workouts.jsonl"
DEFAULT_WORKOUT_EXERCISES = DEFAULT_CANONICAL_DIR / "workout_exercises.json"
EXCLUDED_EXERCISE_IDS = {"non-exercise-noise"}
SOURCE_TYPE_PRIORITY = {
    "library": 80,
    "web_library": 75,
    "exercise_library": 75,
    "article": 65,
    "web": 60,
    "youtube": 40,
    "video": 40,
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def display_label(value: str) -> str:
    acronyms = {"hiit": "HIIT", "trx": "TRX"}
    words = value.strip().split()
    return " ".join(acronyms.get(word.casefold(), word.capitalize()) for word in words)


def source_id(url: str) -> str:
    return f"source-{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}"


def category_text(workout: dict[str, Any]) -> str:
    explicit = str(workout.get("category") or "").strip()
    if explicit:
        return explicit
    return " / ".join(str(part).strip() for part in workout.get("category_path") or [] if str(part).strip())


def human_list(values: Iterable[str]) -> str:
    cleaned = [value for value in values if value]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"


def equipment_phrase(values: list[str]) -> str:
    labels = {
        "bodyweight": "bodyweight",
        "dumbbell": "a dumbbell",
        "kettlebell": "a kettlebell",
        "barbell": "a barbell",
        "bench": "a bench",
        "mat": "a mat",
        "resistance band": "a resistance band",
        "trx": "TRX straps",
        "medicine ball": "a medicine ball",
        "slam ball": "a slam ball",
        "battle ropes": "battle ropes",
    }
    return human_list([labels.get(value.lower(), value) for value in values])


def exercise_description(exercise: dict[str, Any]) -> str:
    name = str(exercise["name"])
    categories = [str(value).lower() for value in exercise.get("categories") or []]
    equipment = [str(value).lower() for value in exercise.get("equipment") or []]
    focus = [str(value).lower() for value in exercise.get("focus") or []]
    category = human_list(categories) or "training"
    description = f"{name} is a {category} movement"
    if equipment:
        description += f" using {equipment_phrase(equipment)}"
    if focus:
        description += f" that emphasizes {human_list(focus)}"
    return description + "."


def best_text(values: Iterable[str]) -> str | None:
    counts = Counter(value.strip() for value in values if value and value.strip())
    if not counts:
        return None
    return sorted(counts, key=lambda value: (-counts[value], len(value), value.casefold()))[0]


def make_source_record(url: str, workouts: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(workouts, key=lambda row: str(row.get("id") or ""))
    return {
        "id": source_id(url),
        "url": url,
        "title": best_text(
            str(row.get("original_title") or row.get("title") or "") for row in ordered
        ),
        "domain": best_text(str(row.get("source_domain") or "") for row in ordered),
        "source_type": best_text(str(row.get("source_type") or "") for row in ordered),
        "author": best_text(str(row.get("instructor_or_author") or "") for row in ordered),
    }


def source_priority(
    exercise: dict[str, Any],
    workout: dict[str, Any],
    occurrence: dict[str, Any],
) -> int:
    source_type = str(workout.get("source_type") or "").lower()
    score = SOURCE_TYPE_PRIORITY.get(source_type, 50)
    if occurrence.get("youtube_move_url"):
        score += 45
    canonical = normalize_text(str(exercise.get("canonical_name") or exercise["name"]))
    raw = normalize_text(str(occurrence.get("raw_name") or ""))
    if canonical and raw:
        score += round(SequenceMatcher(None, canonical, raw).ratio() * 30)
        if canonical == raw:
            score += 25
    return score


def ensure_facet(
    facets: dict[str, dict[str, Any]],
    facet_type: str,
    path: str,
    *,
    parent_id: str | None = None,
) -> str:
    cleaned_path = " / ".join(
        display_label(part) for part in path.split("/") if part.strip()
    )
    facet_id = f"{facet_type}:{slugify(cleaned_path)}"
    label = cleaned_path.rsplit(" / ", 1)[-1]
    candidate = {
        "id": facet_id,
        "type": facet_type,
        "slug": slugify(cleaned_path),
        "label": label,
        "path": cleaned_path,
        "parent_id": parent_id,
    }
    existing = facets.get(facet_id)
    if existing and existing != candidate:
        raise ValueError(f"facet collision for {facet_id}: {existing} != {candidate}")
    facets[facet_id] = candidate
    return facet_id


def ensure_category_path(facets: dict[str, dict[str, Any]], path: str) -> str | None:
    parts = [part.strip() for part in path.split("/") if part.strip()]
    if not parts or parts[0].casefold() == "exercise library":
        return None
    parent_id: str | None = None
    for index in range(len(parts)):
        parent_id = ensure_facet(
            facets,
            "category",
            " / ".join(parts[: index + 1]),
            parent_id=parent_id,
        )
    return parent_id


def migrate(
    exercises_path: Path,
    workouts_path: Path,
    workout_exercises_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    legacy_exercises = read_json(exercises_path)
    workouts = read_jsonl(workouts_path)
    workout_links = read_json(workout_exercises_path)
    if not isinstance(legacy_exercises, list) or not isinstance(workout_links, list):
        raise ValueError("legacy exercises and workout links must be JSON lists")

    workouts_by_id = {str(row["id"]): row for row in workouts}
    links_by_workout_id = {str(row["workout_id"]): row for row in workout_links}
    retained_exercises = {
        str(row["id"]): row
        for row in legacy_exercises
        if str(row["id"]) not in EXCLUDED_EXERCISE_IDS
    }
    if set(workouts_by_id) != set(links_by_workout_id):
        raise ValueError("legacy workout records and link records do not have identical IDs")

    source_workouts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for workout in workouts:
        url = str(workout.get("source_url") or "").strip()
        if not url:
            raise ValueError(f"workout has no source URL: {workout.get('id')}")
        source_workouts[url].append(workout)
    sources = [
        make_source_record(url, source_workouts[url])
        for url in sorted(source_workouts)
    ]
    source_ids_by_url = {str(row["url"]): str(row["id"]) for row in sources}

    facets: dict[str, dict[str, Any]] = {}
    exercise_facets: dict[tuple[str, str], dict[str, Any]] = {}
    alias_counts: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    source_candidates: dict[tuple[str, str, str], dict[str, Any]] = {}

    for exercise_id, exercise in retained_exercises.items():
        for facet_type, field in (
            ("category", "categories"),
            ("equipment", "equipment"),
            ("focus", "focus"),
        ):
            for raw_value in exercise.get(field) or []:
                value = str(raw_value).strip()
                if not value:
                    continue
                facet_id = ensure_facet(facets, facet_type, value)
                exercise_facets[(exercise_id, facet_id)] = {
                    "exercise_id": exercise_id,
                    "facet_id": facet_id,
                    "confidence": 1.0,
                    "origin": "canonical",
                }
        for alias in exercise.get("raw_names") or []:
            normalized = normalize_text(str(alias))
            if normalized:
                alias_counts[exercise_id][normalized][str(alias).strip()] += 1

    for workout_id in sorted(links_by_workout_id):
        workout = workouts_by_id[workout_id]
        source_url = str(workout["source_url"]).strip()
        current_source_id = source_ids_by_url[source_url]
        current_category = category_text(workout)
        category_facet_id = ensure_category_path(facets, current_category) if current_category else None
        for occurrence in links_by_workout_id[workout_id].get("exercises") or []:
            exercise_id = str(occurrence.get("exercise_id") or "")
            if exercise_id not in retained_exercises:
                continue
            exercise = retained_exercises[exercise_id]
            raw_name = str(occurrence.get("raw_name") or "").strip()
            normalized_alias = normalize_text(raw_name)
            if normalized_alias:
                alias_counts[exercise_id][normalized_alias][raw_name] += 1
            if category_facet_id:
                exercise_facets[(exercise_id, category_facet_id)] = {
                    "exercise_id": exercise_id,
                    "facet_id": category_facet_id,
                    "confidence": 1.0,
                    "origin": "source-category",
                }
            direct_url = str(occurrence.get("youtube_move_url") or source_url).strip()
            candidate = {
                "exercise_id": exercise_id,
                "source_id": current_source_id,
                "direct_url": direct_url,
                "raw_name": raw_name or None,
                "start_seconds": occurrence.get("timestamp_seconds"),
                "duration_seconds": occurrence.get("duration_seconds"),
                "is_primary": False,
                "priority": source_priority(exercise, workout, occurrence),
            }
            key = (exercise_id, current_source_id, direct_url)
            old = source_candidates.get(key)
            if old is None or (candidate["priority"], raw_name) > (
                old["priority"],
                str(old.get("raw_name") or ""),
            ):
                source_candidates[key] = candidate

    exercise_sources = list(source_candidates.values())
    sources_by_exercise: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in exercise_sources:
        sources_by_exercise[str(row["exercise_id"])].append(row)
    for exercise_id in retained_exercises:
        candidates = sources_by_exercise.get(exercise_id) or []
        if not candidates:
            raise ValueError(f"exercise has no source provenance: {exercise_id}")
        primary = sorted(
            candidates,
            key=lambda row: (
                -int(row["priority"]),
                str(row["source_id"]),
                str(row["direct_url"]),
            ),
        )[0]
        primary["is_primary"] = True

    canonical_exercises = []
    for exercise_id in sorted(retained_exercises):
        exercise = retained_exercises[exercise_id]
        display_name = str(exercise["name"])
        canonical_exercises.append(
            {
                "id": exercise_id,
                "canonical_name": str(exercise["canonical_name"]),
                "name": display_name,
                "description": exercise_description(exercise),
                "difficulty": str(exercise.get("difficulty") or "medium"),
                "difficulty_confidence": float(exercise.get("difficulty_confidence") or 0),
                "image_url": str(exercise.get("image_url") or ""),
                "image_alt": f"Illustration demonstrating {display_name}",
            }
        )

    aliases = []
    for exercise_id in sorted(alias_counts):
        canonical = normalize_text(str(retained_exercises[exercise_id]["canonical_name"]))
        for normalized_alias in sorted(alias_counts[exercise_id]):
            if normalized_alias == canonical:
                continue
            spellings = alias_counts[exercise_id][normalized_alias]
            alias = sorted(
                spellings,
                key=lambda value: (-spellings[value], len(value), value.casefold()),
            )[0]
            aliases.append(
                {
                    "exercise_id": exercise_id,
                    "alias": alias,
                    "normalized_alias": normalized_alias,
                    "occurrence_count": sum(spellings.values()),
                }
            )

    output_values = {
        "exercises.json": canonical_exercises,
        "facets.json": sorted(facets.values(), key=lambda row: str(row["id"])),
        "exercise_facets.json": sorted(
            exercise_facets.values(),
            key=lambda row: (str(row["exercise_id"]), str(row["facet_id"])),
        ),
        "exercise_aliases.json": aliases,
        "sources.json": sources,
        "exercise_sources.json": sorted(
            exercise_sources,
            key=lambda row: (
                str(row["exercise_id"]),
                not bool(row["is_primary"]),
                -int(row["priority"]),
                str(row["source_id"]),
                str(row["direct_url"]),
            ),
        ),
    }
    for filename, value in output_values.items():
        write_json(output_dir / filename, value)
    return {
        "output_dir": str(output_dir),
        "excluded_exercises": sorted(EXCLUDED_EXERCISE_IDS),
        "counts": {
            filename.removesuffix(".json"): len(value)
            for filename, value in output_values.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercises", type=Path, default=DEFAULT_EXERCISES)
    parser.add_argument("--workouts", type=Path, default=DEFAULT_WORKOUTS)
    parser.add_argument("--workout-exercises", type=Path, default=DEFAULT_WORKOUT_EXERCISES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CANONICAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = migrate(
        args.exercises,
        args.workouts,
        args.workout_exercises,
        args.output_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
