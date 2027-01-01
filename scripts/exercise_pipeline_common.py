#!/usr/bin/env python3
"""Shared helpers for the ML-driven exercise pipeline."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MANIFEST = DATA_DIR / "canonical" / "workouts.jsonl"
PIPELINE_DIR = DATA_DIR / "pipeline"
EVAL_DIR = DATA_DIR / "evals" / "exercise_pipeline"

DEFAULT_SOURCE_TEXTS = PIPELINE_DIR / "00_source_texts.jsonl"
DEFAULT_EXTRACTION_DATASET = PIPELINE_DIR / "00_extraction_dataset.jsonl"
DEFAULT_CANDIDATES = PIPELINE_DIR / "01_exercise_candidates.jsonl"
DEFAULT_EXTRACTION_EVAL = PIPELINE_DIR / "01_extraction_eval.json"
DEFAULT_CLUSTER_REPORT = PIPELINE_DIR / "02_qwen_clusters.json"

GOLD_EXTRACTION = EVAL_DIR / "gold_extraction.jsonl"
GOLD_CLUSTERS = EVAL_DIR / "gold_clusters.jsonl"
GOLD_METADATA = EVAL_DIR / "gold_metadata.jsonl"

EXERCISE_SOURCE_BATCHES = {
    "curated_equipment_2026_05_13",
    "curated_conditioning_2026_05_13",
    "curated_exercise_library_expansion_2026_05_22",
    "web_discovered_equipment_exercises_2026_05_22",
}

MODEL_VERSION = "2026-05-23"
REQUIRED_CANDIDATE_FIELDS = {
    "candidate_id",
    "source_text_id",
    "span_text",
    "clean_name",
    "model_name",
    "model_version",
    "confidence",
    "accepted",
}

REVIEWED_NON_EXERCISE_EXAMPLES = (
    "D I S C A I M E",
    "D I S C L A I M E R",
    "I N K S",
    "L I N K S",
    "More WALK & TONE WORKOUTS",
    "Thanks for watching!",
    "Check out these resources",
    "Connect with Me",
    "Support My Channel",
    "Useful Playlists",
    "Calorie Burn: 300 - 350 calories",
    "Calorie Burn: 250 - 300 calories",
    "Calorie Burn 300-350 calories",
    "More BURN & TONE",
    "Features: All standing, no jumping, no repeat",
    "Features: All-standing, no jumping, no repeat",
    "Hang out with the community and get all the 4-1-1!",
    "More METABOLIC STRENGTH & CONDITIONING",
)

REVIEWED_NON_EXERCISE_RE = re.compile(
    r"\b(?:"
    r"thanks for watching|"
    r"round \d+|"
    r"workout moves|"
    r"cool ?down|"
    r"take .*?break|"
    r"rest \d+ seconds?|"
    r"intro|"
    r"check out (?:these )?resources|"
    r"connect with me|"
    r"support my channel|"
    r"useful playlists|"
    r"calorie burn|"
    r"hang out with (?:the )?community|"
    r"more .*?(?:walk|tone|burn|metabolic|conditioning|workouts?)|"
    r"features .*?(?:all standing|no jumping|no repeat)"
    r")\b",
    re.IGNORECASE,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stable_id(prefix: str, payload: Any, length: int = 16) -> str:
    digest = hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:length]}"


def slugify(value: str) -> str:
    text = normalize_for_match(value)
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "exercise"


def normalize_for_match(value: str) -> str:
    text = html.unescape(str(value or "")).lower()
    text = re.sub(r"\bdb\b", "dumbbell", text)
    text = re.sub(r"[^a-z0-9+ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_exercise_abbreviations(value: str) -> str:
    text = str(value or "")
    return re.sub(r"\bdb\b", "Dumbbell", text, flags=re.IGNORECASE)


def compact_letter_spaced_text(value: str) -> str:
    text = html.unescape(str(value or "")).lower()
    text = re.sub(r"[^a-z ]+", " ", text)
    return re.sub(r"\s+", "", text)


def is_reviewed_non_exercise_text(value: str) -> bool:
    text = normalize_for_match(value)
    compact = compact_letter_spaced_text(value)
    if compact in {"disclaimer", "discaime", "links", "inks"}:
        return True
    return bool(REVIEWED_NON_EXERCISE_RE.search(text))


def display_name(value: str) -> str:
    small_words = {"and", "or", "to", "with", "of", "for"}
    return " ".join(part if part in small_words else part.capitalize() for part in normalize_for_match(value).split())


def move_name(move: Any) -> str:
    if isinstance(move, dict):
        return str(move.get("name") or "").strip()
    return str(move or "").strip()


def workout_id(record: dict[str, Any]) -> str:
    if record.get("id"):
        return str(record["id"])
    file_path = record.get("file_path")
    if file_path:
        return Path(file_path).parent.name
    return slugify(record.get("title") or record.get("source_url") or "workout")


def is_exercise_source_record(record: dict[str, Any]) -> bool:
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


def record_category(record: dict[str, Any]) -> str:
    return " / ".join(record.get("category_path") or [])


def surface_clean_name(value: str) -> str:
    """Clean presentation noise without applying exercise alias rules."""

    text = html.unescape(str(value or "")).strip()
    text = re.sub(r"^\s*\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s*", "", text)
    text = re.sub(r"^\s*(?:[-*]+|\(?\d+\)?[.):-]?|exercise\s*#?\s*\d*[.: -]*)\s*", "", text, flags=re.I)
    text = re.sub(
        r"^\s*(?:next up|then|now|coming up|primary move|main move|exercise name|related|name|exercise|move)\s*[:.-]?\s*",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"\s+(?:x\s*)?\d+\s*(?:reps?|seconds?|secs?|sec|min|minutes?)\s*$", "", text, flags=re.I)
    text = re.sub(r"\s+x\s*\d+\s*$", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" -:|")
    return expand_exercise_abbreviations(text)


def segment_source_text(raw_text: str) -> list[dict[str, Any]]:
    """Split raw source text into candidate spans.

    This is intentionally conservative. It creates candidate spans for the ML
    classifier; the accept/reject decision belongs to the model.
    """

    spans: list[dict[str, Any]] = []
    for match in re.finditer(r"[^|\n\r;]+", raw_text or ""):
        original = match.group(0).strip()
        cleaned = surface_clean_name(original)
        if not cleaned:
            continue
        start = (raw_text or "").find(original, match.start(), match.end())
        if start < 0:
            start = match.start()
        spans.append(
            {
                "span_text": cleaned,
                "span_start": start,
                "span_end": start + len(original),
                "raw_segment": original,
            }
        )
    return spans


def source_text_for_record(record: dict[str, Any], record_index: int) -> dict[str, Any]:
    moves = [move_name(move) for move in record.get("moves") or [] if move_name(move)]
    lines = [
        f"Title: {record.get('title') or ''}",
        f"Description: {record.get('description') or ''}",
        f"Category: {record_category(record)}",
        f"Equipment: {', '.join(record.get('equipment') or [])}",
        "Moves:",
        *[f"- {name}" for name in moves],
    ]
    return {
        "source_text_id": stable_id(
            "src",
            {
                "record_index": record_index,
                "source_url": record.get("source_url"),
                "title": record.get("title"),
            },
        ),
        "record_index": record_index,
        "workout_id": workout_id(record),
        "source_text_kind": "manifest_structured_moves",
        "raw_text": "\n".join(lines),
        "title": record.get("title") or "",
        "category": record_category(record),
        "equipment": record.get("equipment") or [],
        "focus": record.get("focus") or [],
        "source_url": record.get("source_url") or "",
        "source_type": record.get("source_type") or "",
        "source_domain": record.get("source_domain") or "",
        "collection_batch": record.get("collection_batch") or "",
        "moves_source": record.get("moves_source") or "",
        "duration_minutes": record.get("duration_minutes"),
        "exercise_source_record": is_exercise_source_record(record),
        "one_move_record": len(record.get("moves") or []) == 1,
    }


def split_for_key(value: str) -> str:
    bucket = int(hashlib.sha1(value.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket < 7:
        return "train"
    if bucket < 8:
        return "dev"
    return "test"


def validate_candidate_row(row: dict[str, Any]) -> list[str]:
    missing = sorted(field for field in REQUIRED_CANDIDATE_FIELDS if field not in row)
    errors = [f"missing:{field}" for field in missing]
    if "confidence" in row and not isinstance(row["confidence"], (float, int)):
        errors.append("confidence:not_number")
    if "accepted" in row and not isinstance(row["accepted"], bool):
        errors.append("accepted:not_bool")
    return errors
