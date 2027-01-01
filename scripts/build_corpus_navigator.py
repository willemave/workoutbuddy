#!/usr/bin/env python3
"""Build a static WorkoutBuddy corpus navigator."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_exercise_library import (
    BAD_EXERCISE_RE,
    GENERIC_LABELS,
    infer_equipment,
    infer_focus,
    is_excluded_yoga_pose,
    is_valid_exercise,
    normalize_name,
    slugify,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
DEFAULT_OUTPUT = ROOT / "navigator.html"
DEFAULT_CANDIDATES = ROOT / "data" / "pipeline" / "01_exercise_candidates.jsonl"
DEFAULT_METADATA = ROOT / "data" / "pipeline" / "03_exercise_metadata.jsonl"
DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_pipeline_difficulty(
    candidates_path: Path = DEFAULT_CANDIDATES,
    metadata_path: Path = DEFAULT_METADATA,
) -> dict[tuple[int, int], dict[str, Any]]:
    if not candidates_path.exists() or not metadata_path.exists():
        return {}
    candidates = {
        row.get("candidate_id"): row
        for row in load_records(candidates_path)
        if row.get("candidate_id") and row.get("accepted")
    }
    by_move: dict[tuple[int, int], dict[str, Any]] = {}
    for metadata in load_records(metadata_path):
        difficulty = str(metadata.get("difficulty") or "medium")
        if difficulty not in DIFFICULTY_ORDER:
            difficulty = "medium"
        payload = {
            "exercise_id": metadata.get("exercise_id") or "",
            "canonical_name": metadata.get("canonical_name") or "",
            "name": metadata.get("name") or "",
            "difficulty": difficulty,
            "difficulty_confidence": metadata.get("difficulty_confidence") or 0,
        }
        for candidate_id in metadata.get("member_ids") or []:
            candidate = candidates.get(candidate_id)
            if not candidate or candidate.get("origin") != "manifest":
                continue
            record_index = candidate.get("record_index")
            move_index = candidate.get("move_index")
            if isinstance(record_index, int) and isinstance(move_index, int):
                by_move[(record_index, move_index)] = payload
    return by_move


def as_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def move_name(move: Any) -> str:
    if isinstance(move, dict):
        return str(move.get("name") or "").strip()
    return str(move or "").strip()


def parse_timestamp_to_seconds(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = int(value)
        return seconds if seconds >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    if not all(part.isdigit() for part in parts):
        return None
    if len(parts) == 2:
        minutes, seconds = (int(part) for part in parts)
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = (int(part) for part in parts)
        return hours * 3600 + minutes * 60 + seconds
    return None


def youtube_move_url(source_url: str, timestamp_seconds: int | None) -> str | None:
    if timestamp_seconds is None:
        return None
    parsed = urllib.parse.urlparse(source_url or "")
    host = parsed.netloc.lower()
    host = host.removeprefix("www.")

    video_id = None
    if host in {"youtube.com", "m.youtube.com"}:
        video_id = urllib.parse.parse_qs(parsed.query).get("v", [None])[0]
    elif host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]

    if not video_id:
        return None
    return f"https://www.youtube.com/watch?v={video_id}&t={timestamp_seconds}s"


def youtube_video_url(source_url: str) -> str:
    parsed = urllib.parse.urlparse(source_url or "")
    host = parsed.netloc.lower()
    host = host.removeprefix("www.")

    video_id = None
    if host in {"youtube.com", "m.youtube.com"}:
        video_id = urllib.parse.parse_qs(parsed.query).get("v", [None])[0]
    elif host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]

    return f"https://www.youtube.com/watch?v={video_id}" if video_id else ""


def workout_id(record: dict[str, Any], index: int) -> str:
    if record.get("id"):
        return str(record["id"])
    file_path = record.get("file_path")
    if file_path:
        parent = Path(str(file_path)).parent.name
        if parent:
            return parent
    basis = record.get("title") or record.get("source_url") or f"workout-{index + 1}"
    return f"{slugify(str(basis))}-{index + 1}"


def category_text(record: dict[str, Any]) -> str:
    return " / ".join(as_list(record.get("category_path")))


def top_category(record: dict[str, Any]) -> str:
    path = as_list(record.get("category_path"))
    return path[0] if path else "Uncategorized"


def short_text(value: Any, limit: int = 320) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "..."


def public_text(value: Any, limit: int = 320) -> str:
    text = short_text(value, limit)
    replacements = {
        "move source": "exercise source",
        "Move source": "Exercise source",
        "move links": "exercise links",
        "Move links": "Exercise links",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def public_source_kind(value: Any) -> str:
    return {
        "equipment_single_move": "equipment exercise source",
        "conditioning_single_move": "conditioning exercise source",
        "curated_exercise_library_expansion": "curated exercise library",
        "web_discovered_equipment_exercises": "web discovered exercise library",
    }.get(str(value or ""), str(value or "").replace("_", " "))


def display_name(canonical_name: str) -> str:
    return " ".join(part.capitalize() if part not in {"to", "and", "with", "or"} else part for part in canonical_name.split())


def invalid_reason(raw_name: str, normalized: str) -> str:
    if not normalized:
        return "blank normalized name"
    if len(normalized) < 4:
        return "too short"
    if normalized in GENERIC_LABELS:
        return "generic body-part label"
    if BAD_EXERCISE_RE.search(raw_name) or BAD_EXERCISE_RE.search(normalized):
        return "promo or workout-structure label"
    if len(normalized.split()) == 1 and normalized not in {
        "burpee",
        "squat",
        "lunge",
        "plank",
        "pushup",
        "skater",
        "crunch",
        "deadlift",
        "row",
    }:
        return "ambiguous single-word label"
    return "filtered by exercise validator"


def search_blob(*parts: Any) -> str:
    values: list[str] = []
    for part in parts:
        if part is None:
            continue
        if isinstance(part, list):
            values.extend(str(item) for item in part)
        elif isinstance(part, dict):
            values.extend(str(item) for item in part.values())
        else:
            values.append(str(part))
    return " ".join(values).lower()


def add_counter_values(counter: Counter[str], values: list[str]) -> None:
    for value in values:
        if value:
            counter[value] += 1


def build_data(records: list[dict[str, Any]]) -> dict[str, Any]:
    pipeline_difficulty = load_pipeline_difficulty()
    title_counts = Counter(str(record.get("title") or "") for record in records)
    workouts: list[dict[str, Any]] = []
    moves: list[dict[str, Any]] = []
    cleanup: list[dict[str, Any]] = []
    workout_by_id: dict[str, dict[str, Any]] = {}
    exercise_rows: dict[str, dict[str, Any]] = {}
    single_move_groups: dict[str, list[str]] = defaultdict(list)

    category_counts: Counter[str] = Counter()
    equipment_counts: Counter[str] = Counter()
    focus_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    source_type_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    batch_counts: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()

    for record_index, record in enumerate(records):
        wid = workout_id(record, record_index)
        category = category_text(record)
        category_top = top_category(record)
        equipment = as_list(record.get("equipment"))
        focus = as_list(record.get("focus"))
        source_url = str(record.get("source_url") or "")
        video_url = str(record.get("youtube_url") or "") or youtube_video_url(source_url)
        source_domain = str(record.get("source_domain") or "")
        source_type = str(record.get("source_type") or "")
        collection_batch = str(record.get("collection_batch") or "")
        raw_moves = record.get("moves") or []
        flags: list[str] = []
        workout_difficulty: Counter[str] = Counter()

        if not source_url:
            flags.append("missing source")
        if not source_domain:
            flags.append("missing domain")
        if not category:
            flags.append("missing category")
        if not equipment:
            flags.append("missing equipment")
        if not focus:
            flags.append("missing focus")
        if not raw_moves:
            flags.append("no extracted exercises")
        if title_counts[str(record.get("title") or "")] > 1:
            flags.append("duplicate title")

        valid_move_ids: list[str] = []
        invalid_moves = 0
        for position, move in enumerate(raw_moves, start=1):
            raw_name = move_name(move)
            normalized = normalize_name(raw_name)
            timestamp = move.get("timestamp") if isinstance(move, dict) else None
            timestamp_seconds = parse_timestamp_to_seconds(timestamp)
            duration_seconds = move.get("duration_seconds") if isinstance(move, dict) else None
            if isinstance(duration_seconds, str) and duration_seconds.isdigit():
                duration_seconds = int(duration_seconds)
            if not isinstance(duration_seconds, int):
                duration_seconds = None
            direct_url = youtube_move_url(source_url, timestamp_seconds) or source_url
            pipeline_meta = pipeline_difficulty.get((record_index, position - 1), {})
            difficulty = str(pipeline_meta.get("difficulty") or "medium")
            if difficulty not in DIFFICULTY_ORDER:
                difficulty = "medium"

            # Yoga poses are an intentional catalog exclusion, not cleanup
            # defects that should remain visible in the navigator.
            if is_excluded_yoga_pose(raw_name, normalized):
                continue

            if not is_valid_exercise(raw_name, normalized):
                invalid_moves += 1
                reason = invalid_reason(raw_name, normalized)
                cleanup.append(
                    {
                        "id": f"invalid-{record_index}-{position}",
                        "type": "Invalid exercise label",
                        "severity": "medium",
                        "title": raw_name or "(blank exercise)",
                        "detail": reason,
                        "workout_id": wid,
                        "workout_title": record.get("title") or "",
                        "category": category,
                        "top_category": category_top,
                        "equipment": equipment,
                        "focus": focus,
                        "difficulty": difficulty,
                        "source_type": source_type,
                        "source_domain": source_domain,
                        "collection_batch": collection_batch,
                        "source_url": source_url,
                        "video_url": video_url,
                        "flags": [reason],
                    }
                )
                continue

            canonical_name = str(pipeline_meta.get("canonical_name") or normalized)
            eid = str(pipeline_meta.get("exercise_id") or slugify(canonical_name))
            inferred_equipment = sorted(set(equipment) | set(infer_equipment(raw_name)))
            inferred_focus = sorted(set(focus) | set(infer_focus(raw_name, as_list(record.get("category_path")))))
            move_id = f"occurrence-{len(moves) + 1}"
            move_row = {
                "id": move_id,
                "raw_name": raw_name,
                "exercise_id": eid,
                "exercise_name": str(pipeline_meta.get("name") or display_name(canonical_name)),
                "canonical_name": canonical_name,
                "workout_id": wid,
                "workout_title": record.get("title") or "",
                "category": category,
                "top_category": category_top,
                "equipment": inferred_equipment,
                "focus": inferred_focus,
                "difficulty": difficulty,
                "difficulty_confidence": pipeline_meta.get("difficulty_confidence") or 0,
                "source_type": source_type,
                "source_domain": source_domain,
                "collection_batch": collection_batch,
                "source_url": source_url,
                "video_url": video_url,
                "direct_url": direct_url,
                "timestamp": timestamp,
                "timestamp_seconds": timestamp_seconds,
                "duration_seconds": duration_seconds,
                "position": position,
                "flags": [],
            }
            move_row["search"] = search_blob(
                raw_name,
                normalized,
                record.get("title"),
                category,
                inferred_equipment,
                inferred_focus,
                source_domain,
                source_type,
                collection_batch,
                record.get("description"),
                difficulty,
            )
            moves.append(move_row)
            valid_move_ids.append(move_id)
            difficulty_counts[difficulty] += 1
            workout_difficulty[difficulty] += 1

            exercise = exercise_rows.setdefault(
                eid,
                {
                    "id": eid,
                    "name": display_name(normalized),
                    "canonical_name": normalized,
                    "occurrence_count": 0,
                    "workout_ids": set(),
                    "raw_names": Counter(),
                    "categories": Counter(),
                    "equipment": Counter(),
                    "focus": Counter(),
                    "difficulty": Counter(),
                    "source_types": Counter(),
                    "source_domains": Counter(),
                    "collection_batches": Counter(),
                    "examples": [],
                    "flags": [],
                },
            )
            exercise["occurrence_count"] += 1
            exercise["workout_ids"].add(wid)
            exercise["raw_names"][raw_name] += 1
            exercise["categories"][category] += 1
            add_counter_values(exercise["equipment"], inferred_equipment)
            add_counter_values(exercise["focus"], inferred_focus)
            exercise["difficulty"][difficulty] += 1
            add_counter_values(exercise["source_types"], [source_type or "unknown"])
            add_counter_values(exercise["source_domains"], [source_domain or "unknown"])
            add_counter_values(exercise["collection_batches"], [collection_batch or "none"])
            if len(exercise["examples"]) < 8:
                exercise["examples"].append(
                    {
                        "workout_title": record.get("title") or "",
                        "raw_name": raw_name,
                        "source_url": direct_url,
                        "video_url": video_url,
                        "category": category,
                        "difficulty": difficulty,
                    }
                )

        if raw_moves and not valid_move_ids:
            flags.append("no valid exercises")
        if invalid_moves:
            flags.append("invalid exercise labels")
        if len(raw_moves) == 1 and valid_move_ids:
            single_move_groups[moves[-1]["canonical_name"]].append(wid)

        workout_row = {
            "id": wid,
            "title": record.get("title") or "",
            "original_title": record.get("original_title") or "",
            "category": category,
            "top_category": category_top,
            "duration_minutes": record.get("duration_minutes"),
            "equipment": equipment,
            "focus": focus,
            "difficulty": max(workout_difficulty, key=lambda item: DIFFICULTY_ORDER.get(item, 1)) if workout_difficulty else "",
            "source_type": source_type,
            "source_domain": source_domain,
            "source_url": source_url,
            "youtube_url": record.get("youtube_url") or "",
            "video_url": video_url,
            "extraction_source": public_source_kind(record.get("moves_source")),
            "collection_batch": collection_batch,
            "collected_at": record.get("collected_at") or "",
            "instructor_or_author": record.get("instructor_or_author") or "",
            "description": public_text(record.get("description")),
            "exercise_count": len(raw_moves),
            "valid_exercise_count": len(valid_move_ids),
            "invalid_exercise_count": invalid_moves,
            "occurrence_ids": valid_move_ids,
            "flags": flags,
        }
        workout_row["search"] = search_blob(
            workout_row["title"],
            workout_row["original_title"],
            workout_row["category"],
            workout_row["equipment"],
            workout_row["focus"],
            workout_row["difficulty"],
            workout_row["source_domain"],
            workout_row["source_type"],
            workout_row["collection_batch"],
            workout_row["instructor_or_author"],
            workout_row["description"],
            workout_row["flags"],
        )
        workouts.append(workout_row)
        workout_by_id[wid] = workout_row

        category_counts[category_top] += 1
        add_counter_values(equipment_counts, equipment)
        add_counter_values(focus_counts, focus)
        source_type_counts[source_type or "unknown"] += 1
        domain_counts[source_domain or "unknown"] += 1
        batch_counts[collection_batch or "none"] += 1
        add_counter_values(flag_counts, flags)

    for canonical_name, workout_ids in sorted(single_move_groups.items()):
        if len(workout_ids) < 2:
            continue
        label = "duplicate single-exercise source"
        titles = [workout_by_id[wid]["title"] for wid in workout_ids[:8] if wid in workout_by_id]
        for wid in workout_ids:
            if wid in workout_by_id and label not in workout_by_id[wid]["flags"]:
                workout_by_id[wid]["flags"].append(label)
                flag_counts[label] += 1
        cleanup.append(
            {
                "id": f"duplicate-{slugify(canonical_name)}",
                "type": "Duplicate single-exercise source",
                "severity": "high" if len(workout_ids) > 4 else "medium",
                "title": display_name(canonical_name),
                "detail": f"{len(workout_ids)} one-exercise source records share this canonical exercise",
                "workout_ids": workout_ids,
                "workout_title": ", ".join(titles),
                "category": "",
                "top_category": "",
                "equipment": [],
                "focus": [],
                "difficulty": "",
                "source_type": "",
                "source_domain": "",
                "collection_batch": "",
                "source_url": "",
                "video_url": "",
                "flags": [label],
            }
        )

    for workout in workouts:
        if workout["flags"]:
            cleanup.append(
                {
                    "id": f"workout-flags-{workout['id']}",
                    "type": "Workout metadata flag",
                    "severity": "high" if "no valid exercises" in workout["flags"] or "no extracted exercises" in workout["flags"] else "low",
                    "title": workout["title"],
                    "detail": ", ".join(workout["flags"]),
                    "workout_id": workout["id"],
                    "workout_title": workout["title"],
                    "category": workout["category"],
                    "top_category": workout["top_category"],
                    "equipment": workout["equipment"],
                    "focus": workout["focus"],
                    "difficulty": "",
                    "source_type": workout["source_type"],
                    "source_domain": workout["source_domain"],
                    "collection_batch": workout["collection_batch"],
                    "source_url": workout["source_url"],
                    "video_url": workout["video_url"],
                    "flags": workout["flags"],
                }
            )
        workout["search"] = search_blob(workout["search"], workout["flags"])

    exercise_list: list[dict[str, Any]] = []
    for exercise in exercise_rows.values():
        raw_names = [name for name, _ in exercise["raw_names"].most_common(16)]
        categories = [name for name, _ in exercise["categories"].most_common(10)]
        equipment = [name for name, _ in exercise["equipment"].most_common()]
        focus = [name for name, _ in exercise["focus"].most_common()]
        difficulty = exercise["difficulty"].most_common(1)[0][0] if exercise["difficulty"] else "medium"
        source_types = [name for name, _ in exercise["source_types"].most_common()]
        source_domains = [name for name, _ in exercise["source_domains"].most_common()]
        collection_batches = [name for name, _ in exercise["collection_batches"].most_common()]
        flags = []
        if len(raw_names) >= 10:
            flags.append("many raw variants")
        if not equipment:
            flags.append("missing equipment")
        row = {
            "id": exercise["id"],
            "name": exercise["name"],
            "canonical_name": exercise["canonical_name"],
            "occurrence_count": exercise["occurrence_count"],
            "workout_count": len(exercise["workout_ids"]),
            "raw_names": raw_names,
            "categories": categories,
            "equipment": equipment,
            "focus": focus,
            "difficulty": difficulty,
            "source_types": source_types,
            "source_domains": source_domains,
            "collection_batches": collection_batches,
            "examples": exercise["examples"],
            "flags": flags,
        }
        row["search"] = search_blob(
            row["name"],
            row["canonical_name"],
            row["raw_names"],
            row["categories"],
            row["equipment"],
            row["focus"],
            row["difficulty"],
            row["source_types"],
            row["source_domains"],
            row["collection_batches"],
            row["flags"],
        )
        exercise_list.append(row)
        add_counter_values(flag_counts, flags)

    for item in cleanup:
        item["search"] = search_blob(
            item.get("title"),
            item.get("detail"),
            item.get("workout_title"),
            item.get("category"),
            item.get("equipment"),
            item.get("focus"),
            item.get("difficulty"),
            item.get("source_domain"),
            item.get("source_type"),
            item.get("collection_batch"),
            item.get("flags"),
        )

    workouts.sort(key=lambda item: (item["top_category"], item["title"].lower()))
    moves.sort(key=lambda item: (item["exercise_name"].lower(), item["workout_title"].lower(), item["position"]))
    exercise_list.sort(key=lambda item: (-int(item["occurrence_count"]), item["name"].lower()))
    severity_order = {"high": 0, "medium": 1, "low": 2}
    cleanup.sort(key=lambda item: (severity_order.get(str(item.get("severity")), 9), item["type"], item["title"].lower()))

    return {
        "summary": {
            "generated_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
            "workouts": len(workouts),
            "exercises": len(exercise_list),
            "occurrences": len(moves),
            "cleanup_items": len(cleanup),
            "source_domains": len(domain_counts),
            "categories": len(category_counts),
        },
        "facets": {
            "categories": sorted(category_counts),
            "equipment": sorted(equipment_counts),
            "focus": sorted(focus_counts),
            "difficulty": [label for label in DIFFICULTY_ORDER if difficulty_counts.get(label)],
            "source_types": sorted(source_type_counts),
            "domains": sorted(domain_counts),
            "batches": sorted(batch_counts),
            "flags": sorted(flag_counts),
        },
        "counts": {
            "categories": category_counts,
            "equipment": equipment_counts,
            "focus": focus_counts,
            "difficulty": difficulty_counts,
            "source_types": source_type_counts,
            "domains": domain_counts,
            "batches": batch_counts,
            "flags": flag_counts,
        },
        "workouts": workouts,
        "exercises": exercise_list,
        "occurrences": moves,
        "cleanup": cleanup,
    }


def safe_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def build_html(data: dict[str, Any]) -> str:
    payload = safe_json(data)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>WorkoutBuddy Corpus Navigator</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f5f6f2;
      --surface: #ffffff;
      --surface-2: #fbfbf7;
      --ink: #161b18;
      --muted: #68716c;
      --line: #dde2db;
      --green: #11634f;
      --blue: #315f8f;
      --rust: #9a4b28;
      --amber: #f3eadb;
      --red: #9f2f2f;
      --shadow: 0 10px 30px rgba(32, 38, 34, .08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-width: 320px;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 14px;
      letter-spacing: 0;
    }}
    button, input, select {{ font: inherit; }}
    button {{ cursor: pointer; }}
    .app {{
      display: grid;
      grid-template-rows: auto 1fr;
      min-height: 100vh;
    }}
    .topbar {{
      border-bottom: 1px solid var(--line);
      background: var(--surface);
      padding: 14px 18px 12px;
      position: sticky;
      top: 0;
      z-index: 20;
      box-shadow: 0 1px 0 rgba(20, 25, 20, .02);
    }}
    .topline {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 12px;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      line-height: 1.15;
      letter-spacing: 0;
    }}
    .generated {{
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }}
    .tabs {{
      display: flex;
      align-items: center;
      gap: 6px;
      overflow-x: auto;
      padding-bottom: 1px;
    }}
    .tab {{
      border: 1px solid transparent;
      background: transparent;
      color: #3b443f;
      border-radius: 7px;
      min-height: 34px;
      padding: 0 11px;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      white-space: nowrap;
    }}
    .tab[aria-selected="true"] {{
      border-color: var(--line);
      background: #eef3ee;
      color: var(--green);
      font-weight: 700;
    }}
    .dot {{
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--blue);
    }}
    .tab:nth-child(2) .dot {{ background: var(--green); }}
    .tab:nth-child(3) .dot {{ background: var(--rust); }}
    .tab:nth-child(4) .dot {{ background: var(--red); }}
    .tab:nth-child(5) .dot {{ background: #5f5a42; }}
    .shell {{
      display: grid;
      grid-template-columns: 280px minmax(0, 1fr);
      min-height: 0;
    }}
    aside {{
      border-right: 1px solid var(--line);
      background: var(--surface-2);
      padding: 16px;
      min-height: calc(100vh - 98px);
      position: sticky;
      top: 98px;
      align-self: start;
    }}
    .filter-group {{
      display: grid;
      gap: 8px;
      margin-bottom: 12px;
    }}
    label {{
      display: block;
      color: #424c46;
      font-size: 12px;
      font-weight: 700;
    }}
    input, select {{
      width: 100%;
      height: 36px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #fff;
      color: var(--ink);
      padding: 0 10px;
      outline: none;
    }}
    input:focus, select:focus {{
      border-color: #92b0a3;
      box-shadow: 0 0 0 3px rgba(17, 99, 79, .12);
    }}
    .clear {{
      border: 1px solid var(--line);
      background: #fff;
      min-height: 34px;
      border-radius: 7px;
      color: #37413b;
    }}
    main {{
      padding: 16px 18px 24px;
      min-width: 0;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(6, minmax(96px, 1fr));
      gap: 8px;
      margin-bottom: 14px;
    }}
    .stat {{
      border: 1px solid var(--line);
      background: var(--surface);
      border-radius: 8px;
      padding: 10px 11px;
      min-width: 0;
    }}
    .stat strong {{
      display: block;
      font-size: 20px;
      line-height: 1.05;
      font-variant-numeric: tabular-nums;
    }}
    .stat span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      margin-top: 3px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .workspace {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 14px;
      align-items: start;
    }}
    .results, .details {{
      border: 1px solid var(--line);
      background: var(--surface);
      border-radius: 8px;
      min-width: 0;
      box-shadow: var(--shadow);
    }}
    .results-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 11px 12px;
      border-bottom: 1px solid var(--line);
    }}
    .results-title {{
      font-weight: 750;
    }}
    .selection-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 9px 12px;
      border-bottom: 1px solid var(--line);
      background: #fbfcf8;
    }}
    .selection-bar[hidden] {{
      display: none;
    }}
    .selection-summary {{
      min-width: 0;
    }}
    .selection-summary strong {{
      display: block;
      line-height: 1.25;
    }}
    .selection-status {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-top: 2px;
    }}
    .selection-actions {{
      display: flex;
      align-items: center;
      gap: 7px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }}
    .selection-actions button {{
      min-height: 30px;
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 7px;
      color: #303a34;
      padding: 0 9px;
    }}
    .selection-actions button:disabled {{
      opacity: .45;
      cursor: default;
    }}
    .pager {{
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 12px;
    }}
    .pager button {{
      width: 30px;
      height: 30px;
      border: 1px solid var(--line);
      background: #fff;
      border-radius: 7px;
      color: #303a34;
    }}
    .pager button:disabled {{
      opacity: .4;
      cursor: default;
    }}
    .table-wrap {{
      overflow: auto;
      max-height: calc(100vh - 214px);
    }}
    .table-wrap[hidden], .graph-panel[hidden], .pager[hidden] {{
      display: none;
    }}
    .graph-panel {{
      padding: 12px;
      overflow: auto;
      max-height: calc(100vh - 214px);
    }}
    .graph-stage {{
      border: 1px solid #e8ece5;
      border-radius: 8px;
      background: #fbfcf8;
      padding: 10px;
    }}
    .graph-svg {{
      display: block;
      width: 100%;
      height: auto;
    }}
    .graph-node rect {{
      fill: #fff;
      stroke: #cfd7cf;
    }}
    .graph-node text {{
      font-size: 12px;
      fill: var(--ink);
    }}
    .graph-node .count {{
      fill: var(--muted);
      font-size: 11px;
    }}
    .graph-node[data-graph-kind] {{
      cursor: pointer;
    }}
    .graph-node:hover rect {{
      stroke: var(--green);
    }}
    .graph-node.selected rect {{
      fill: #f3f8f4;
      stroke: var(--green);
      stroke-width: 2;
    }}
    .graph-edge {{
      stroke: #9aa69d;
      stroke-opacity: .28;
    }}
    .graph-empty {{
      color: var(--muted);
      padding: 40px;
      text-align: center;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }}
    th, td {{
      border-bottom: 1px solid #e8ece5;
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      position: sticky;
      top: 0;
      background: #eef2ec;
      color: #445048;
      z-index: 2;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0;
    }}
    th.select-head, td.select-cell {{
      width: 48px;
      padding-left: 10px;
      padding-right: 6px;
      text-align: center;
    }}
    .reject-check {{
      width: 18px;
      height: 18px;
      padding: 0;
      margin: 0;
      accent-color: var(--green);
    }}
    tbody tr {{
      min-height: 58px;
    }}
    tbody tr:hover, tbody tr[aria-selected="true"] {{
      background: #fbfcf8;
    }}
    .primary {{
      display: block;
      color: var(--ink);
      font-weight: 740;
      line-height: 1.25;
      overflow-wrap: anywhere;
    }}
    .secondary {{
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
      margin-top: 4px;
      overflow-wrap: anywhere;
    }}
    .tagline {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-top: 7px;
    }}
    .tag {{
      display: inline-flex;
      align-items: center;
      min-height: 22px;
      max-width: 100%;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #fbfcf8;
      color: #3d4741;
      padding: 2px 7px;
      font-size: 11px;
      line-height: 1.2;
      overflow-wrap: anywhere;
    }}
    .tag.flag {{ border-color: #e8c9bc; background: #fbefe9; color: var(--rust); }}
    .tag.high {{ border-color: #e1b2b2; background: #f9e7e7; color: var(--red); }}
    .tag.medium {{ border-color: #e6d0a1; background: var(--amber); color: #80581b; }}
    .num {{
      font-variant-numeric: tabular-nums;
      font-weight: 740;
      color: var(--green);
    }}
    .link {{
      color: var(--rust);
      text-decoration: none;
      font-weight: 700;
    }}
    .link:hover {{ text-decoration: underline; }}
    .details {{
      position: sticky;
      top: 114px;
      max-height: calc(100vh - 132px);
      overflow: auto;
    }}
    .details-inner {{
      padding: 14px;
    }}
    .details h2 {{
      margin: 0 0 8px;
      font-size: 18px;
      line-height: 1.2;
      overflow-wrap: anywhere;
      letter-spacing: 0;
    }}
    .detail-section {{
      border-top: 1px solid var(--line);
      margin-top: 13px;
      padding-top: 12px;
    }}
    .kv {{
      display: grid;
      grid-template-columns: 116px minmax(0, 1fr);
      gap: 8px;
      font-size: 12px;
      margin: 7px 0;
    }}
    .kv span:first-child {{
      color: var(--muted);
      font-weight: 700;
    }}
    .list {{
      display: grid;
      gap: 8px;
    }}
    .list-item {{
      border: 1px solid #e8ece5;
      background: #fbfcf8;
      border-radius: 7px;
      padding: 8px;
      overflow-wrap: anywhere;
    }}
    .empty {{
      padding: 42px 18px;
      text-align: center;
      color: var(--muted);
    }}
    @media (max-width: 1180px) {{
      .workspace {{ grid-template-columns: 1fr; }}
      .details {{ position: static; max-height: none; }}
    }}
    @media (max-width: 860px) {{
      .topbar {{ position: static; }}
      .topline {{ align-items: flex-start; flex-direction: column; }}
      .generated {{ white-space: normal; }}
      .shell {{ grid-template-columns: 1fr; }}
      aside {{ position: static; min-height: auto; border-right: 0; border-bottom: 1px solid var(--line); }}
      .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .table-wrap {{ max-height: none; }}
      th {{ position: static; }}
      table {{ min-width: 760px; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <header class="topbar">
      <div class="topline">
        <h1>WorkoutBuddy Corpus Navigator</h1>
        <div class="generated" id="generatedAt"></div>
      </div>
      <nav class="tabs" aria-label="Corpus views">
        <button class="tab" data-view="workouts" aria-selected="true"><span class="dot"></span>Workouts</button>
        <button class="tab" data-view="exercises" aria-selected="false"><span class="dot"></span>Exercises</button>
        <button class="tab" data-view="cleanup" aria-selected="false"><span class="dot"></span>Cleanup</button>
        <button class="tab" data-view="graph" aria-selected="false"><span class="dot"></span>Graph</button>
      </nav>
    </header>
    <div class="shell">
      <aside>
        <div class="filter-group">
          <label for="search">Search</label>
          <input id="search" type="search" autocomplete="off">
        </div>
        <div class="filter-group">
          <label for="categoryFilter">Category</label>
          <select id="categoryFilter"></select>
        </div>
        <div class="filter-group">
          <label for="equipmentFilter">Equipment</label>
          <select id="equipmentFilter"></select>
        </div>
        <div class="filter-group">
          <label for="focusFilter">Focus</label>
          <select id="focusFilter"></select>
        </div>
        <div class="filter-group">
          <label for="difficultyFilter">Difficulty</label>
          <select id="difficultyFilter"></select>
        </div>
        <div class="filter-group">
          <label for="sourceFilter">Source</label>
          <select id="sourceFilter"></select>
        </div>
        <div class="filter-group">
          <label for="domainFilter">Domain</label>
          <select id="domainFilter"></select>
        </div>
        <div class="filter-group">
          <label for="batchFilter">Batch</label>
          <select id="batchFilter"></select>
        </div>
        <div class="filter-group">
          <label for="flagFilter">Flag</label>
          <select id="flagFilter"></select>
        </div>
        <div class="filter-group">
          <label for="graphMode">Graph</label>
          <select id="graphMode">
            <option value="equipment">Category to equipment</option>
            <option value="focus">Category to focus</option>
            <option value="difficulty">Category to difficulty</option>
            <option value="source_domain">Category to source domain</option>
            <option value="collection_batch">Category to batch</option>
            <option value="flag">Category to flag</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="pageSize">Rows</label>
          <select id="pageSize">
            <option value="100">100</option>
            <option value="250" selected>250</option>
            <option value="500">500</option>
          </select>
        </div>
        <button class="clear" id="clearFilters">Clear filters</button>
      </aside>
      <main>
        <section class="stats" id="stats"></section>
        <section class="workspace">
          <div class="results">
            <div class="results-head">
              <div class="results-title" id="resultsTitle"></div>
              <div class="pager">
                <button id="prevPage" aria-label="Previous page">&lt;</button>
                <span id="pageLabel"></span>
                <button id="nextPage" aria-label="Next page">&gt;</button>
              </div>
            </div>
            <div class="selection-bar" id="selectionBar" hidden>
              <div class="selection-summary">
                <strong id="selectionCount">0 selected</strong>
                <span class="selection-status" id="selectionStatus">0 eval rows</span>
              </div>
              <div class="selection-actions">
                <button id="copyEvalRows" type="button">Copy JSONL</button>
                <button id="downloadEvalRows" type="button">Download</button>
                <button id="clearSelections" type="button">Clear</button>
              </div>
            </div>
            <div class="table-wrap">
              <table>
                <thead id="tableHead"></thead>
                <tbody id="tableBody"></tbody>
              </table>
            </div>
            <div class="graph-panel" id="graphPanel" hidden></div>
          </div>
          <section class="details" id="details"></section>
        </section>
      </main>
    </div>
  </div>
  <script type="application/json" id="corpus-data">{payload}</script>
  <script>
    const DATA = JSON.parse(document.getElementById('corpus-data').textContent);
    const REJECT_STORAGE_KEY = 'workoutbuddy.navigator.falseMatchSelections.v1';
    function loadRejectSelections() {{
      try {{
        const raw = localStorage.getItem(REJECT_STORAGE_KEY);
        const values = raw ? JSON.parse(raw) : [];
        const valid = new Set(DATA.exercises.map((item) => item.id));
        return new Set(Array.isArray(values) ? values.filter((id) => valid.has(id)) : []);
      }} catch {{
        return new Set();
      }}
    }}
    const state = {{
      view: 'workouts',
      page: 1,
      pageSize: 250,
      selectedId: null,
      graphMode: 'equipment',
      graphSelection: null,
      rejectSelections: loadRejectSelections(),
      filters: {{ q: '', category: '', equipment: '', focus: '', difficulty: '', source: '', domain: '', batch: '', flag: '' }}
    }};
    const views = {{
      workouts: DATA.workouts,
      exercises: DATA.exercises,
      cleanup: DATA.cleanup,
      graph: DATA.workouts
    }};
    const labels = {{
      workouts: 'Workouts',
      exercises: 'Exercises',
      cleanup: 'Cleanup',
      graph: 'Graph'
    }};
    const requestedView = window.location.hash.replace('#', '');
    if (views[requestedView]) {{
      state.view = requestedView;
    }}
    const occurrencesByWorkout = new Map();
    for (const occurrence of DATA.occurrences) {{
      if (!occurrencesByWorkout.has(occurrence.workout_id)) occurrencesByWorkout.set(occurrence.workout_id, []);
      occurrencesByWorkout.get(occurrence.workout_id).push(occurrence);
    }}
    const els = {{
      generatedAt: document.getElementById('generatedAt'),
      stats: document.getElementById('stats'),
      tabs: Array.from(document.querySelectorAll('.tab')),
      search: document.getElementById('search'),
      category: document.getElementById('categoryFilter'),
      equipment: document.getElementById('equipmentFilter'),
      focus: document.getElementById('focusFilter'),
      difficulty: document.getElementById('difficultyFilter'),
      source: document.getElementById('sourceFilter'),
      domain: document.getElementById('domainFilter'),
      batch: document.getElementById('batchFilter'),
      flag: document.getElementById('flagFilter'),
      graphMode: document.getElementById('graphMode'),
      pageSize: document.getElementById('pageSize'),
      clear: document.getElementById('clearFilters'),
      title: document.getElementById('resultsTitle'),
      pager: document.querySelector('.pager'),
      selectionBar: document.getElementById('selectionBar'),
      selectionCount: document.getElementById('selectionCount'),
      selectionStatus: document.getElementById('selectionStatus'),
      copyEvalRows: document.getElementById('copyEvalRows'),
      downloadEvalRows: document.getElementById('downloadEvalRows'),
      clearSelections: document.getElementById('clearSelections'),
      pageLabel: document.getElementById('pageLabel'),
      prev: document.getElementById('prevPage'),
      next: document.getElementById('nextPage'),
      tableWrap: document.querySelector('.table-wrap'),
      graphPanel: document.getElementById('graphPanel'),
      head: document.getElementById('tableHead'),
      body: document.getElementById('tableBody'),
      details: document.getElementById('details')
    }};

    function escapeHtml(value) {{
      return String(value ?? '').replace(/[&<>"']/g, (char) => ({{
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }}[char]));
    }}
    function arr(value) {{ return Array.isArray(value) ? value : []; }}
    function persistRejectSelections() {{
      try {{
        localStorage.setItem(REJECT_STORAGE_KEY, JSON.stringify(Array.from(state.rejectSelections).sort()));
      }} catch {{}}
    }}
    function selectedRejectItems() {{
      return DATA.exercises.filter((item) => state.rejectSelections.has(item.id));
    }}
    function nameKey(value) {{
      return String(value || '').trim().toLowerCase();
    }}
    function evalRowsForSelection() {{
      const rows = [];
      for (const item of selectedRejectItems()) {{
        const anchor = item.name || item.canonical_name || '';
        const anchorKey = nameKey(anchor);
        const canonicalKey = nameKey(item.canonical_name);
        const candidates = new Set();
        arr(item.raw_names).forEach((name) => candidates.add(name));
        arr(item.examples).forEach((example) => candidates.add(example.raw_name));
        for (const candidate of candidates) {{
          const right = String(candidate || '').trim();
          const rightKey = nameKey(right);
          if (!right || rightKey === anchorKey || rightKey === canonicalKey) continue;
          rows.push({{
            split: 'test',
            left: anchor,
            right,
            same_exercise: false,
            source: 'navigator_false_match_review',
            exercise_id: item.id,
            canonical_name: item.canonical_name || '',
            should_drop_from_match: true,
          }});
        }}
      }}
      return rows;
    }}
    function evalJsonlForSelection() {{
      return evalRowsForSelection().map((row) => JSON.stringify(row)).join('\\n');
    }}
    function setSelectionStatus(message) {{
      els.selectionStatus.textContent = message;
    }}
    function renderSelectionBar() {{
      els.selectionBar.hidden = state.view !== 'exercises';
      if (state.view !== 'exercises') return;
      const selectedCount = state.rejectSelections.size;
      const evalCount = evalRowsForSelection().length;
      els.selectionCount.textContent = `${{selectedCount}} selected`;
      els.selectionStatus.textContent = `${{evalCount}} eval rows`;
      els.copyEvalRows.disabled = selectedCount === 0 || evalCount === 0;
      els.downloadEvalRows.disabled = selectedCount === 0 || evalCount === 0;
      els.clearSelections.disabled = selectedCount === 0;
    }}
    function toggleRejectSelection(id, checked) {{
      if (!id) return;
      if (checked) {{
        state.rejectSelections.add(id);
      }} else {{
        state.rejectSelections.delete(id);
      }}
      persistRejectSelections();
      render();
    }}
    async function copyEvalRows() {{
      const text = evalJsonlForSelection();
      if (!text) {{
        setSelectionStatus('0 eval rows');
        return;
      }}
      try {{
        await navigator.clipboard.writeText(text);
        setSelectionStatus(`${{evalRowsForSelection().length}} rows copied`);
      }} catch {{
        const textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.setAttribute('readonly', '');
        textarea.style.position = 'fixed';
        textarea.style.left = '-9999px';
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        textarea.remove();
        setSelectionStatus(`${{evalRowsForSelection().length}} rows copied`);
      }}
    }}
    function downloadEvalRows() {{
      const text = evalJsonlForSelection();
      if (!text) {{
        setSelectionStatus('0 eval rows');
        return;
      }}
      const blob = new Blob([text + '\\n'], {{ type: 'application/x-ndjson' }});
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `navigator_false_matches_${{new Date().toISOString().slice(0, 10)}}.jsonl`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setSelectionStatus(`${{evalRowsForSelection().length}} rows downloaded`);
    }}
    function hasValue(list, needle) {{
      return !needle || arr(list).some((item) => String(item).toLowerCase() === needle.toLowerCase());
    }}
    function hasText(list, needle) {{
      return !needle || arr(list).some((item) => String(item).toLowerCase().includes(needle.toLowerCase()));
    }}
    function tags(values, extraClass = '') {{
      return arr(values).slice(0, 8).map((value) => `<span class="tag ${{extraClass}}">${{escapeHtml(value)}}</span>`).join('');
    }}
    function optionList(select, values, allLabel) {{
      select.innerHTML = `<option value="">${{allLabel}}</option>` + values
        .map((value) => `<option value="${{escapeHtml(value)}}">${{escapeHtml(value || 'none')}}</option>`)
        .join('');
    }}
    function setupFacets() {{
      optionList(els.category, DATA.facets.categories, 'All categories');
      optionList(els.equipment, DATA.facets.equipment, 'All equipment');
      optionList(els.focus, DATA.facets.focus, 'All focus');
      optionList(els.difficulty, DATA.facets.difficulty, 'All difficulty');
      optionList(els.source, DATA.facets.source_types, 'All sources');
      optionList(els.domain, DATA.facets.domains, 'All domains');
      optionList(els.batch, DATA.facets.batches, 'All batches');
      optionList(els.flag, DATA.facets.flags, 'All flags');
      els.generatedAt.textContent = `Generated ${{DATA.summary.generated_at}}`;
    }}
    function itemMatches(item) {{
      const f = state.filters;
      if (f.q && !String(item.search || '').includes(f.q)) return false;
      if (f.category && item.top_category !== f.category && item.category !== f.category && !hasText(item.categories, f.category)) return false;
      if (f.equipment && !hasValue(item.equipment, f.equipment)) return false;
      if (f.focus && !hasValue(item.focus, f.focus)) return false;
      if (f.difficulty && item.difficulty !== f.difficulty) return false;
      if (f.source && item.source_type !== f.source && !hasValue(item.source_types, f.source)) return false;
      if (f.domain && item.source_domain !== f.domain && !hasValue(item.source_domains, f.domain)) return false;
      if (f.batch && (item.collection_batch || 'none') !== f.batch && !hasValue(item.collection_batches, f.batch)) return false;
      if (f.flag && !hasValue(item.flags, f.flag)) return false;
      return true;
    }}
    function filteredItems() {{
      return views[state.view].filter(itemMatches);
    }}
    function stat(label, value) {{
      return `<div class="stat"><strong>${{escapeHtml(value)}}</strong><span>${{escapeHtml(label)}}</span></div>`;
    }}
    function renderStats(visible) {{
      const s = DATA.summary;
      els.stats.innerHTML = [
        stat('visible', visible.length),
        stat('workouts', s.workouts),
        stat('exercises', s.exercises),
        stat('occurrences', s.occurrences),
        stat('cleanup', s.cleanup_items),
        stat('domains', s.source_domains)
      ].join('');
    }}
    function columns() {{
      if (state.view === 'workouts') return ['Workout', 'Category', 'Corpus', 'Source'];
      if (state.view === 'exercises') return ['Drop', 'Exercise', 'Use', 'Categories', 'Metadata'];
      return ['Issue', 'Scope', 'Metadata', 'Source'];
    }}
    function renderHead() {{
      els.head.innerHTML = `<tr>${{columns().map((name) => `<th${{name === 'Drop' ? ' class="select-head"' : ''}}>${{escapeHtml(name)}}</th>`).join('')}}</tr>`;
    }}
    function sourceLinks(item) {{
      const direct = item.direct_url || item.source_url;
      const video = item.video_url || item.youtube_url || '';
      const source = item.source_url || '';
      const links = [];
      if (direct) {{
        const directLabel = video ? (direct === video ? 'video' : 'clip') : (source && direct === source ? 'source' : 'open');
        links.push(`<a class="link" href="${{escapeHtml(direct)}}" target="_blank" rel="noreferrer">${{directLabel}}</a>`);
      }}
      if (video && video !== direct) {{
        links.push(`<a class="link" href="${{escapeHtml(video)}}" target="_blank" rel="noreferrer">video</a>`);
      }}
      if (source && source !== direct && source !== video) {{
        links.push(`<a class="link" href="${{escapeHtml(source)}}" target="_blank" rel="noreferrer">source</a>`);
      }}
      return links.length ? links.join(' ') : '<span class="secondary">No link</span>';
    }}
    function flags(item) {{
      return tags(item.flags || [], 'flag');
    }}
    function rowFor(item) {{
      const selected = item.id === state.selectedId ? ' aria-selected="true"' : '';
      if (state.view === 'workouts') {{
        return `<tr data-id="${{escapeHtml(item.id)}}"${{selected}}>
          <td><span class="primary">${{escapeHtml(item.title)}}</span><div class="secondary">${{escapeHtml(item.description)}}</div>${{flags(item)}}</td>
          <td><span class="primary">${{escapeHtml(item.category || 'Uncategorized')}}</span><div class="tagline">${{tags(item.focus)}}${{tags(item.difficulty ? [item.difficulty] : [])}}</div></td>
          <td><span class="num">${{item.valid_exercise_count}}</span><span class="secondary"> exercises</span><div class="secondary">${{item.duration_minutes || ''}} min</div><div class="tagline">${{tags(item.equipment)}}</div></td>
          <td><span class="primary">${{escapeHtml(item.source_domain || item.source_type || 'unknown')}}</span><div class="secondary">${{escapeHtml(item.collection_batch || item.source_type || '')}}</div>${{sourceLinks(item)}}</td>
        </tr>`;
      }}
      if (state.view === 'exercises') {{
        const checked = state.rejectSelections.has(item.id) ? ' checked' : '';
        return `<tr data-id="${{escapeHtml(item.id)}}"${{selected}}>
          <td class="select-cell"><input class="reject-check" type="checkbox" data-reject-id="${{escapeHtml(item.id)}}" aria-label="Drop ${{escapeHtml(item.name)}} from matched exercise eval"${{checked}}></td>
          <td><span class="primary">${{escapeHtml(item.name)}}</span><div class="secondary">${{escapeHtml(item.canonical_name)}}</div>${{flags(item)}}</td>
          <td><span class="num">${{item.occurrence_count}}</span><span class="secondary"> occurrences</span><div class="secondary">${{item.workout_count}} workouts</div></td>
          <td><span class="secondary">${{escapeHtml(arr(item.categories).slice(0, 4).join(' | '))}}</span></td>
          <td><div class="tagline">${{tags(item.difficulty ? [item.difficulty] : [])}}${{tags(item.equipment)}}${{tags(item.focus)}}</div><div class="secondary">${{escapeHtml(arr(item.raw_names).slice(0, 3).join(', '))}}</div></td>
        </tr>`;
      }}
      const severityClass = item.severity === 'high' ? 'high' : item.severity === 'medium' ? 'medium' : 'flag';
      return `<tr data-id="${{escapeHtml(item.id)}}"${{selected}}>
        <td><span class="primary">${{escapeHtml(item.title)}}</span><div class="secondary">${{escapeHtml(item.detail)}}</div><span class="tag ${{severityClass}}">${{escapeHtml(item.severity)}}</span></td>
        <td><span class="primary">${{escapeHtml(item.type)}}</span><div class="secondary">${{escapeHtml(item.workout_title || '')}}</div></td>
        <td><span class="secondary">${{escapeHtml(item.category || '')}}</span><div class="tagline">${{tags(item.flags, 'flag')}}</div></td>
        <td><span class="primary">${{escapeHtml(item.source_domain || item.source_type || '')}}</span><div class="secondary">${{escapeHtml(item.collection_batch || '')}}</div>${{sourceLinks(item)}}</td>
      </tr>`;
    }}
    function examples(item) {{
      const rows = arr(item.examples).map((example) => `<div class="list-item">
        <span class="primary">${{escapeHtml(example.raw_name || example.workout_title)}}</span>
        <div class="secondary">${{escapeHtml(example.workout_title || example.category || '')}}</div>
        ${{sourceLinks(example)}}
      </div>`).join('');
      return rows ? `<div class="detail-section"><div class="list">${{rows}}</div></div>` : '';
    }}
    function detailRow(label, value) {{
      if (value === undefined || value === null || value === '' || (Array.isArray(value) && !value.length)) return '';
      const body = Array.isArray(value) ? tags(value) : escapeHtml(value);
      return `<div class="kv"><span>${{escapeHtml(label)}}</span><div>${{body}}</div></div>`;
    }}
    function relatedExercises(workout) {{
      if (!workout || !workout.occurrence_ids) return '';
      const byId = new Map(DATA.occurrences.map((occurrence) => [occurrence.id, occurrence]));
      const rows = workout.occurrence_ids.slice(0, 80).map((id) => byId.get(id)).filter(Boolean).map((occurrence) => `<div class="list-item">
        <span class="primary">${{escapeHtml(occurrence.raw_name)}}</span>
        <div class="secondary">${{escapeHtml(occurrence.canonical_name)}}${{occurrence.timestamp ? ' | ' + escapeHtml(occurrence.timestamp) : ''}}</div>
        ${{sourceLinks(occurrence)}}
      </div>`).join('');
      return rows ? `<div class="detail-section"><div class="list">${{rows}}</div></div>` : '';
    }}
    function graphValues(item) {{
      if (state.graphMode === 'equipment') return arr(item.equipment).length ? arr(item.equipment) : ['unknown'];
      if (state.graphMode === 'focus') return arr(item.focus).length ? arr(item.focus) : ['unknown'];
      if (state.graphMode === 'difficulty') return [item.difficulty || 'unknown'];
      if (state.graphMode === 'source_domain') return [item.source_domain || 'unknown'];
      if (state.graphMode === 'collection_batch') return [item.collection_batch || 'none'];
      if (state.graphMode === 'flag') return arr(item.flags).length ? arr(item.flags) : ['clean'];
      return ['unknown'];
    }}
    function graphModeLabel() {{
      return {{
        equipment: 'equipment',
        focus: 'focus',
        difficulty: 'difficulty',
        source_domain: 'source domain',
        collection_batch: 'batch',
        flag: 'flag'
      }}[state.graphMode] || 'group';
    }}
    function truncateGraphText(value, limit = 30) {{
      const text = String(value || '');
      return text.length > limit ? `${{text.slice(0, limit - 3)}}...` : text;
    }}
    function graphFilter(kind, value) {{
      state.graphSelection = {{ kind, value, mode: state.graphMode }};
      if (kind === 'category') {{
        state.filters.category = value;
        els.category.value = value;
      }} else if (state.graphMode === 'equipment') {{
        state.filters.equipment = value === 'unknown' ? '' : value;
        els.equipment.value = state.filters.equipment;
      }} else if (state.graphMode === 'focus') {{
        state.filters.focus = value === 'unknown' ? '' : value;
        els.focus.value = state.filters.focus;
      }} else if (state.graphMode === 'difficulty') {{
        state.filters.difficulty = value === 'unknown' ? '' : value;
        els.difficulty.value = state.filters.difficulty;
      }} else if (state.graphMode === 'source_domain') {{
        state.filters.domain = value === 'unknown' ? '' : value;
        els.domain.value = state.filters.domain;
      }} else if (state.graphMode === 'collection_batch') {{
        state.filters.batch = value;
        els.batch.value = value;
      }} else if (state.graphMode === 'flag') {{
        state.filters.flag = value === 'clean' ? '' : value;
        els.flag.value = state.filters.flag;
      }}
      state.page = 1;
      render();
    }}
    function occurrenceMatchesGraphSelection(occurrence, workout, selection) {{
      if (!selection) return false;
      if (selection.kind === 'category') return (workout.top_category || 'Uncategorized') === selection.value;
      if (selection.mode === 'equipment') return hasValue(occurrence.equipment, selection.value) || hasValue(workout.equipment, selection.value);
      if (selection.mode === 'focus') return hasValue(occurrence.focus, selection.value) || hasValue(workout.focus, selection.value);
      if (selection.mode === 'difficulty') return (occurrence.difficulty || workout.difficulty || 'unknown') === selection.value;
      if (selection.mode === 'source_domain') return (occurrence.source_domain || workout.source_domain || 'unknown') === selection.value;
      if (selection.mode === 'collection_batch') return (occurrence.collection_batch || workout.collection_batch || 'none') === selection.value;
      if (selection.mode === 'flag') {{
        if (selection.value === 'clean') return !arr(workout.flags).length;
        return hasValue(workout.flags, selection.value);
      }}
      return false;
    }}
    function graphSelectionExerciseRows(selection, items) {{
      const byExercise = new Map();
      for (const workout of items) {{
        const workoutOccurrences = occurrencesByWorkout.get(workout.id) || [];
        for (const occurrence of workoutOccurrences) {{
          if (!occurrenceMatchesGraphSelection(occurrence, workout, selection)) continue;
          const key = occurrence.exercise_id || occurrence.canonical_name || occurrence.raw_name;
          if (!byExercise.has(key)) {{
            byExercise.set(key, {{
              id: key,
              name: occurrence.exercise_name || occurrence.raw_name,
              canonical_name: occurrence.canonical_name || '',
              count: 0,
              workouts: new Set(),
              difficulty: new Set(),
              equipment: new Set(),
              focus: new Set(),
              example: occurrence,
            }});
          }}
          const row = byExercise.get(key);
          row.count += 1;
          row.workouts.add(workout.id);
          if (occurrence.difficulty) row.difficulty.add(occurrence.difficulty);
          arr(occurrence.equipment).forEach((item) => row.equipment.add(item));
          arr(occurrence.focus).forEach((item) => row.focus.add(item));
        }}
      }}
      return Array.from(byExercise.values()).sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
    }}
    function renderGraphSelectionDetails(selection, items) {{
      const rows = graphSelectionExerciseRows(selection, items);
      const title = selection.kind === 'category'
        ? selection.value
        : `${{selection.value}} in ${{graphModeLabel()}}`;
      const list = rows.slice(0, 80).map((row) => `<div class="list-item">
        <span class="primary">${{escapeHtml(row.name)}}</span>
        <div class="secondary">${{row.count}} occurrences across ${{row.workouts.size}} workouts</div>
        <div class="tagline">${{tags(Array.from(row.difficulty).slice(0, 3))}}${{tags(Array.from(row.equipment).slice(0, 5))}}${{tags(Array.from(row.focus).slice(0, 5))}}</div>
        ${{sourceLinks(row.example)}}
      </div>`).join('');
      els.details.innerHTML = `<div class="details-inner">
        <h2>${{escapeHtml(title)}}</h2>
        <div class="secondary">${{rows.length}} exercises in ${{items.length}} filtered workouts.</div>
        <div class="detail-section">${{list || '<div class="empty">No exercises for this node.</div>'}}</div>
      </div>`;
    }}
    function renderGraph(items) {{
      if (!items.length) {{
        els.graphPanel.innerHTML = '<div class="graph-empty">No graph data for the current filters.</div>';
        renderDetails(null);
        return;
      }}
      const categoryCounts = new Map();
      const groupCounts = new Map();
      const edgeCounts = new Map();
      for (const item of items) {{
        const category = item.top_category || 'Uncategorized';
        categoryCounts.set(category, (categoryCounts.get(category) || 0) + 1);
        for (const group of graphValues(item)) {{
          groupCounts.set(group, (groupCounts.get(group) || 0) + 1);
          const key = `${{category}}\\u0000${{group}}`;
          edgeCounts.set(key, (edgeCounts.get(key) || 0) + 1);
        }}
      }}
      const categories = Array.from(categoryCounts, ([name, count]) => ({{ name, count }}))
        .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name))
        .slice(0, 8);
      const groups = Array.from(groupCounts, ([name, count]) => ({{ name, count }}))
        .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name))
        .slice(0, 14);
      const categorySet = new Set(categories.map((item) => item.name));
      const groupSet = new Set(groups.map((item) => item.name));
      const edges = Array.from(edgeCounts, ([key, count]) => {{
        const [category, group] = key.split('\\u0000');
        return {{ category, group, count }};
      }}).filter((edge) => categorySet.has(edge.category) && groupSet.has(edge.group));
      const rowHeight = 42;
      const gap = 12;
      const height = Math.max(360, Math.max(categories.length, groups.length) * (rowHeight + gap) + 44);
      const leftX = 26;
      const rightX = 660;
      const nodeWidth = 260;
      const nodeHeight = 36;
      const maxEdge = Math.max(...edges.map((edge) => edge.count), 1);
      const yFor = (index, total) => 24 + index * (rowHeight + gap) + (height - 48 - total * (rowHeight + gap)) / 2;
      const categoryY = new Map(categories.map((item, index) => [item.name, yFor(index, categories.length)]));
      const groupY = new Map(groups.map((item, index) => [item.name, yFor(index, groups.length)]));
      const edgeMarkup = edges.map((edge) => {{
        const y1 = categoryY.get(edge.category) + nodeHeight / 2;
        const y2 = groupY.get(edge.group) + nodeHeight / 2;
        const width = Math.max(1, Math.min(10, 1 + (edge.count / maxEdge) * 9));
        return `<line class="graph-edge" x1="${{leftX + nodeWidth}}" y1="${{y1}}" x2="${{rightX}}" y2="${{y2}}" stroke-width="${{width}}"><title>${{escapeHtml(edge.category)}} -> ${{escapeHtml(edge.group)}}: ${{edge.count}}</title></line>`;
      }}).join('');
      const nodeMarkup = (rows, x, yMap, kind) => rows.map((item) => {{
        const y = yMap.get(item.name);
        const selected = state.graphSelection &&
          state.graphSelection.kind === kind &&
          state.graphSelection.value === item.name &&
          state.graphSelection.mode === state.graphMode;
        return `<g class="graph-node${{selected ? ' selected' : ''}}" data-graph-kind="${{kind}}" data-graph-value="${{escapeHtml(item.name)}}" transform="translate(${{x}} ${{y}})">
          <rect width="${{nodeWidth}}" height="${{nodeHeight}}" rx="7"></rect>
          <text x="10" y="15">${{escapeHtml(truncateGraphText(item.name))}}</text>
          <text class="count" x="10" y="29">${{item.count}} workouts</text>
        </g>`;
      }}).join('');
      els.graphPanel.innerHTML = `<div class="graph-stage">
        <svg class="graph-svg" viewBox="0 0 946 ${{height}}" role="img" aria-label="Category to ${{escapeHtml(graphModeLabel())}} graph">
          ${{edgeMarkup}}
          ${{nodeMarkup(categories, leftX, categoryY, 'category')}}
          ${{nodeMarkup(groups, rightX, groupY, 'group')}}
        </svg>
      </div>`;
      if (state.graphSelection && state.graphSelection.mode === state.graphMode) {{
        renderGraphSelectionDetails(state.graphSelection, items);
      }} else {{
        renderDetails({{
          title: `Category to ${{graphModeLabel()}}`,
          description: `${{items.length}} filtered workouts.`,
          flags: [],
        }});
      }}
    }}
    function renderDetails(item) {{
      if (!item) {{
        els.details.innerHTML = '<div class="empty">No rows match the current filters.</div>';
        return;
      }}
      const title = item.title || item.name || item.raw_name || item.exercise_name || item.type;
      const details = [
        detailRow('category', item.category || arr(item.categories).join(' | ')),
        detailRow('equipment', item.equipment),
        detailRow('focus', item.focus),
        detailRow('difficulty', item.difficulty),
        detailRow('source', item.source_domain || item.source_type),
        detailRow('source types', item.source_types),
        detailRow('domains', item.source_domains),
        detailRow('batch', item.collection_batch),
        detailRow('extraction', item.extraction_source),
        detailRow('batches', item.collection_batches),
        detailRow('duration', item.duration_minutes ? `${{item.duration_minutes}} min` : ''),
        detailRow('exercise entries', item.valid_exercise_count !== undefined ? `${{item.valid_exercise_count}} valid / ${{item.exercise_count}} total` : ''),
        detailRow('occurrences', item.occurrence_count),
        detailRow('workouts', item.workout_count),
        detailRow('raw names', item.raw_names),
        detailRow('flags', item.flags)
      ].join('');
      const source = item.source_url || item.direct_url
        ? `<div class="detail-section">${{sourceLinks(item)}}</div>`
        : '';
      els.details.innerHTML = `<div class="details-inner">
        <h2>${{escapeHtml(title)}}</h2>
        <div class="secondary">${{escapeHtml(item.description || item.detail || item.canonical_name || item.workout_title || '')}}</div>
        <div class="detail-section">${{details}}</div>
        ${{source}}
        ${{state.view === 'workouts' ? relatedExercises(item) : examples(item)}}
      </div>`;
    }}
    function renderRows(visible) {{
      const totalPages = Math.max(1, Math.ceil(visible.length / state.pageSize));
      if (state.page > totalPages) state.page = totalPages;
      const start = (state.page - 1) * state.pageSize;
      const pageItems = visible.slice(start, start + state.pageSize);
      if (!pageItems.some((item) => item.id === state.selectedId)) {{
        state.selectedId = pageItems[0]?.id || null;
      }}
      els.body.innerHTML = pageItems.map(rowFor).join('') || `<tr><td colspan="${{columns().length}}"><div class="empty">No rows</div></td></tr>`;
      els.pageLabel.textContent = `${{state.page}} / ${{totalPages}}`;
      els.prev.disabled = state.page <= 1;
      els.next.disabled = state.page >= totalPages;
      const selected = visible.find((item) => item.id === state.selectedId) || pageItems[0];
      renderDetails(selected);
    }}
    function render() {{
      const visible = filteredItems();
      renderStats(visible);
      if (state.view === 'graph') {{
        els.tableWrap.hidden = true;
        els.graphPanel.hidden = false;
        els.pager.hidden = true;
        els.selectionBar.hidden = true;
        els.head.innerHTML = '';
        els.body.innerHTML = '';
        els.title.textContent = `Graph: ${{visible.length}} workouts`;
        els.tabs.forEach((tab) => tab.setAttribute('aria-selected', String(tab.dataset.view === state.view)));
        renderGraph(visible);
        return;
      }}
      els.tableWrap.hidden = false;
      els.graphPanel.hidden = true;
      els.pager.hidden = false;
      renderSelectionBar();
      renderHead();
      els.title.textContent = `${{labels[state.view]}}: ${{visible.length}}`;
      els.tabs.forEach((tab) => tab.setAttribute('aria-selected', String(tab.dataset.view === state.view)));
      renderRows(visible);
    }}
    function setFilter(key, value) {{
      state.filters[key] = key === 'q' ? String(value || '').toLowerCase() : String(value || '');
      state.graphSelection = null;
      state.page = 1;
      render();
    }}
    function bind() {{
      els.tabs.forEach((tab) => tab.addEventListener('click', () => {{
        state.view = tab.dataset.view;
        window.location.hash = state.view;
        state.page = 1;
        state.selectedId = null;
        render();
      }}));
      els.search.addEventListener('input', () => setFilter('q', els.search.value.trim().toLowerCase()));
      els.category.addEventListener('input', () => setFilter('category', els.category.value));
      els.equipment.addEventListener('input', () => setFilter('equipment', els.equipment.value));
      els.focus.addEventListener('input', () => setFilter('focus', els.focus.value));
      els.difficulty.addEventListener('input', () => setFilter('difficulty', els.difficulty.value));
      els.source.addEventListener('input', () => setFilter('source', els.source.value));
      els.domain.addEventListener('input', () => setFilter('domain', els.domain.value));
      els.batch.addEventListener('input', () => setFilter('batch', els.batch.value));
      els.flag.addEventListener('input', () => setFilter('flag', els.flag.value));
      els.graphMode.addEventListener('input', () => {{ state.graphMode = els.graphMode.value; state.graphSelection = null; state.page = 1; render(); }});
      els.pageSize.addEventListener('input', () => {{ state.pageSize = Number(els.pageSize.value); state.page = 1; render(); }});
      els.clear.addEventListener('click', () => {{
        state.filters = {{ q: '', category: '', equipment: '', focus: '', difficulty: '', source: '', domain: '', batch: '', flag: '' }};
        state.graphSelection = null;
        [els.search, els.category, els.equipment, els.focus, els.difficulty, els.source, els.domain, els.batch, els.flag].forEach((el) => el.value = '');
        state.page = 1;
        render();
      }});
      els.prev.addEventListener('click', () => {{ if (state.page > 1) {{ state.page -= 1; render(); }} }});
      els.next.addEventListener('click', () => {{ state.page += 1; render(); }});
      els.copyEvalRows.addEventListener('click', copyEvalRows);
      els.downloadEvalRows.addEventListener('click', downloadEvalRows);
      els.clearSelections.addEventListener('click', () => {{
        state.rejectSelections.clear();
        persistRejectSelections();
        render();
      }});
      els.body.addEventListener('change', (event) => {{
        const input = event.target.closest('.reject-check');
        if (!input) return;
        toggleRejectSelection(input.dataset.rejectId, input.checked);
      }});
      els.body.addEventListener('click', (event) => {{
        if (event.target.closest('.reject-check')) return;
        const row = event.target.closest('tr[data-id]');
        if (!row) return;
        state.selectedId = row.dataset.id;
        render();
      }});
      els.graphPanel.addEventListener('click', (event) => {{
        const node = event.target.closest('[data-graph-kind]');
        if (!node) return;
        graphFilter(node.dataset.graphKind, node.dataset.graphValue);
      }});
    }}
    setupFacets();
    bind();
    render();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.manifest)
    data = build_data(records)
    args.output.write_text(build_html(data), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                **data["summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
