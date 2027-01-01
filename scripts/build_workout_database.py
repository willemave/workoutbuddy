#!/usr/bin/env python3
"""Build a SQLite database for workouts, exercises, exact move links, and search."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import urllib.parse
from collections import Counter
from pathlib import Path
from typing import Any

from build_exercise_library import (
    infer_equipment,
    infer_focus,
    is_excluded_yoga_pose,
    is_valid_exercise,
    normalize_name,
    slugify,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
DEFAULT_DB = ROOT / ".cache" / "workoutbuddy" / "curation.sqlite"
DEFAULT_CANDIDATES = ROOT / "data" / "pipeline" / "01_exercise_candidates.jsonl"
DEFAULT_CLUSTERS = ROOT / "data" / "pipeline" / "02_qwen_clusters_calibrated.json"
DEFAULT_METADATA = ROOT / "data" / "pipeline" / "03_exercise_metadata.jsonl"
DEFAULT_LEGACY_MOVE_LABELS = ROOT / "data" / "legacy_move_family_labels.json"


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
        query = urllib.parse.parse_qs(parsed.query)
        video_id = query.get("v", [None])[0]
    elif host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]

    if not video_id:
        return None
    return f"https://www.youtube.com/watch?v={video_id}&t={timestamp_seconds}s"


def category_text(record: dict[str, Any]) -> str:
    return " / ".join(record.get("category_path") or [])


def json_text(value: Any) -> str:
    return json.dumps(value if value is not None else [], ensure_ascii=False, sort_keys=True)


def load_pipeline_index(candidates_path: Path, clusters_path: Path, metadata_path: Path) -> dict[str, Any] | None:
    if not candidates_path.exists() or not metadata_path.exists():
        return None

    candidates = load_records(candidates_path)
    metadata_rows = load_records(metadata_path)
    cluster_report = json.loads(clusters_path.read_text(encoding="utf-8")) if clusters_path.exists() else {}
    candidate_rows = {row["candidate_id"]: row for row in candidates if row.get("candidate_id")}
    move_to_candidate: dict[tuple[int, int], dict[str, Any]] = {}
    metadata_by_candidate: dict[str, dict[str, Any]] = {}

    for row in candidates:
        if not row.get("accepted") or row.get("origin") != "manifest":
            continue
        record_index = row.get("record_index")
        move_index = row.get("move_index")
        if not isinstance(record_index, int) or not isinstance(move_index, int):
            continue
        move_to_candidate[(record_index, move_index)] = row

    for row in metadata_rows:
        for candidate_id in row.get("member_ids") or []:
            metadata_by_candidate[candidate_id] = row

    legacy_move_labels = (
        json.loads(DEFAULT_LEGACY_MOVE_LABELS.read_text(encoding="utf-8"))
        if DEFAULT_LEGACY_MOVE_LABELS.exists()
        else {}
    )
    metadata_by_canonical = {
        normalize_name(str(row.get("canonical_name") or "")): row
        for row in metadata_rows
        if row.get("canonical_name")
    }

    return {
        "candidate_artifact": str(candidates_path),
        "cluster_artifact": str(clusters_path) if clusters_path.exists() else None,
        "metadata_artifact": str(metadata_path),
        "cluster_report": cluster_report,
        "candidate_rows": candidate_rows,
        "move_to_candidate": move_to_candidate,
        "metadata_by_candidate": metadata_by_candidate,
        "metadata_by_canonical": metadata_by_canonical,
        "legacy_move_labels": legacy_move_labels,
        "metadata_rows": metadata_rows,
    }


CONDITIONING_KEYWORDS: tuple[tuple[str, int, str], ...] = (
    ("conditioning", 4, "conditioning text"),
    ("cardio", 3, "cardio text"),
    ("hiit", 3, "hiit category"),
    ("interval", 3, "interval text"),
    ("tabata", 4, "tabata text"),
    ("amrap", 2, "amrap text"),
    ("emom", 2, "emom text"),
    ("sprint", 5, "sprint"),
    ("shuttle", 5, "shuttle run"),
    ("run", 3, "running"),
    ("rowing machine", 5, "rowing machine"),
    ("rower", 5, "rower"),
    ("ski erg", 5, "ski erg"),
    ("skierg", 5, "ski erg"),
    ("bike erg", 5, "bike erg"),
    ("air bike", 5, "air bike"),
    ("assault bike", 5, "air bike"),
    ("sled", 5, "sled"),
    ("battle rope", 5, "battle rope"),
    ("jump rope", 5, "jump rope"),
    ("double under", 5, "jump rope"),
    ("burpee", 4, "burpee"),
    ("box jump", 4, "box jump"),
    ("broad jump", 4, "broad jump"),
    ("jumping jack", 4, "jumping jack"),
    ("high knee", 4, "high knees"),
    ("mountain climber", 4, "mountain climber"),
    ("skater", 3, "skater"),
    ("slam", 4, "ball slam"),
    ("wall ball", 4, "wall ball"),
    ("carry", 3, "loaded carry"),
    ("farmer", 4, "farmer carry"),
    ("sandbag", 3, "sandbag"),
    ("kettlebell swing", 3, "kettlebell swing"),
    ("thruster", 3, "thruster"),
    ("dumbbell snatch", 3, "dumbbell snatch"),
)


def conditioning_reasons(record: dict[str, Any], raw_name: str) -> tuple[int, list[str]]:
    category = category_text(record)
    haystack = " ".join(
        [
            raw_name,
            record.get("title") or "",
            category,
            " ".join(record.get("equipment") or []),
            " ".join(record.get("focus") or []),
        ]
    ).lower()
    reasons: list[str] = []
    score = 0
    for keyword, weight, reason in CONDITIONING_KEYWORDS:
        pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"s?(?![a-z0-9])"
        if re.search(pattern, haystack) and reason not in reasons:
            reasons.append(reason)
            score += weight
    if category.startswith("Conditioning") and "explicit conditioning category" not in reasons:
        reasons.insert(0, "explicit conditioning category")
        score += 6
    if category.startswith("HIIT") and "hiit category" not in reasons:
        reasons.insert(0, "hiit category")
        score += 3
    return min(score, 20), reasons


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE workouts (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            original_title TEXT,
            source_type TEXT,
            source_domain TEXT,
            source_url TEXT,
            youtube_url TEXT,
            category TEXT,
            category_path_json TEXT NOT NULL DEFAULT '[]',
            duration_minutes INTEGER,
            equipment_json TEXT NOT NULL DEFAULT '[]',
            focus_json TEXT NOT NULL DEFAULT '[]',
            instructor_or_author TEXT,
            published_date TEXT,
            file_path TEXT,
            description TEXT,
            moves_json TEXT NOT NULL DEFAULT '[]',
            moves_source TEXT,
            collection_batch TEXT,
            collected_at TEXT,
            raw_record_json TEXT NOT NULL
        );

        CREATE TABLE exercises (
            id TEXT PRIMARY KEY,
            canonical_name TEXT NOT NULL UNIQUE,
            display_name TEXT NOT NULL,
            difficulty TEXT NOT NULL DEFAULT 'medium' CHECK (difficulty IN ('easy', 'medium', 'hard')),
            difficulty_confidence REAL NOT NULL DEFAULT 0,
            workout_count INTEGER NOT NULL DEFAULT 0,
            occurrence_count INTEGER NOT NULL DEFAULT 0,
            category_json TEXT NOT NULL DEFAULT '[]',
            equipment_json TEXT NOT NULL DEFAULT '[]',
            focus_json TEXT NOT NULL DEFAULT '[]'
        );

        CREATE TABLE workout_exercises (
            id INTEGER PRIMARY KEY,
            workout_id TEXT NOT NULL REFERENCES workouts(id) ON DELETE CASCADE,
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            raw_name TEXT NOT NULL,
            position INTEGER NOT NULL,
            timestamp TEXT,
            timestamp_seconds INTEGER,
            duration_seconds INTEGER,
            youtube_move_url TEXT,
            source_kind TEXT,
            conditioning_score INTEGER NOT NULL DEFAULT 0,
            conditioning_reasons_json TEXT NOT NULL DEFAULT '[]',
            UNIQUE(workout_id, position, raw_name)
        );

        CREATE TABLE pipeline_runs (
            id TEXT PRIMARY KEY,
            candidate_artifact TEXT,
            cluster_artifact TEXT,
            metadata_artifact TEXT,
            candidate_count INTEGER NOT NULL DEFAULT 0,
            cluster_count INTEGER NOT NULL DEFAULT 0,
            metadata_count INTEGER NOT NULL DEFAULT 0,
            settings_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE exercise_clusters (
            cluster_id TEXT PRIMARY KEY,
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            canonical_name TEXT NOT NULL,
            member_count INTEGER NOT NULL DEFAULT 0,
            confidence REAL NOT NULL DEFAULT 0,
            review_status TEXT NOT NULL DEFAULT 'auto_accept',
            aliases_json TEXT NOT NULL DEFAULT '[]',
            model_versions_json TEXT NOT NULL DEFAULT '{}',
            raw_cluster_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE exercise_aliases (
            id INTEGER PRIMARY KEY,
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            cluster_id TEXT NOT NULL REFERENCES exercise_clusters(cluster_id) ON DELETE CASCADE,
            alias TEXT NOT NULL,
            normalized_alias TEXT NOT NULL,
            candidate_count INTEGER NOT NULL DEFAULT 0,
            UNIQUE(exercise_id, normalized_alias)
        );

        CREATE TABLE exercise_occurrences (
            id INTEGER PRIMARY KEY,
            candidate_id TEXT NOT NULL UNIQUE,
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            cluster_id TEXT NOT NULL REFERENCES exercise_clusters(cluster_id) ON DELETE CASCADE,
            workout_id TEXT REFERENCES workouts(id) ON DELETE CASCADE,
            workout_exercise_id INTEGER REFERENCES workout_exercises(id) ON DELETE SET NULL,
            raw_name TEXT NOT NULL,
            clean_name TEXT NOT NULL,
            source_url TEXT,
            source_type TEXT,
            record_index INTEGER,
            move_index INTEGER,
            confidence REAL NOT NULL DEFAULT 0,
            candidate_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE exercise_tags (
            id INTEGER PRIMARY KEY,
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            namespace TEXT NOT NULL,
            tag TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0,
            support_count INTEGER NOT NULL DEFAULT 0,
            UNIQUE(exercise_id, namespace, tag)
        );

        CREATE TABLE exercise_tag_evidence (
            id INTEGER PRIMARY KEY,
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            namespace TEXT NOT NULL,
            tag TEXT NOT NULL,
            candidate_id TEXT REFERENCES exercise_occurrences(candidate_id) ON DELETE SET NULL,
            workout_id TEXT REFERENCES workouts(id) ON DELETE CASCADE,
            source_url TEXT,
            evidence_text TEXT,
            confidence REAL NOT NULL DEFAULT 0
        );

        CREATE INDEX idx_workout_exercises_workout ON workout_exercises(workout_id, position);
        CREATE INDEX idx_workout_exercises_exercise ON workout_exercises(exercise_id);
        CREATE INDEX idx_workout_exercises_timestamp ON workout_exercises(timestamp_seconds);
        CREATE INDEX idx_workout_exercises_conditioning ON workout_exercises(conditioning_score);
        CREATE INDEX idx_workouts_category ON workouts(category);
        CREATE INDEX idx_workouts_source_type ON workouts(source_type);
        CREATE INDEX idx_exercise_clusters_exercise ON exercise_clusters(exercise_id);
        CREATE INDEX idx_exercise_aliases_alias ON exercise_aliases(normalized_alias);
        CREATE INDEX idx_exercise_occurrences_exercise ON exercise_occurrences(exercise_id);
        CREATE INDEX idx_exercise_occurrences_workout ON exercise_occurrences(workout_id);
        CREATE INDEX idx_exercise_tags_lookup ON exercise_tags(namespace, tag);
        CREATE INDEX idx_exercise_tag_evidence_tag ON exercise_tag_evidence(namespace, tag);

        CREATE VIRTUAL TABLE workout_fts USING fts5(
            title,
            category,
            equipment,
            description,
            content='workouts',
            content_rowid='rowid'
        );

        CREATE VIRTUAL TABLE exercise_fts USING fts5(
            display_name,
            canonical_name,
            raw_names,
            categories,
            equipment,
            focus,
            difficulty,
            content=''
        );

        CREATE VIEW move_links AS
        SELECT
            we.id,
            w.title AS workout_title,
            e.display_name AS exercise_name,
            e.difficulty,
            we.raw_name,
            we.position,
            we.timestamp,
            we.timestamp_seconds,
            we.duration_seconds,
            we.youtube_move_url,
            we.conditioning_score,
            we.conditioning_reasons_json,
            w.source_url,
            w.category
        FROM workout_exercises we
        JOIN workouts w ON w.id = we.workout_id
        JOIN exercises e ON e.id = we.exercise_id;
        """
    )


def workout_id(record: dict[str, Any]) -> str:
    if record.get("id"):
        return str(record["id"])
    file_path = record.get("file_path") or ""
    if file_path:
        parent = Path(file_path).parent.name
        if parent:
            return parent
    return slugify(record.get("title") or record.get("source_url") or "workout")


def display_name(canonical_name: str) -> str:
    return " ".join(part.capitalize() if part not in {"to", "and", "with", "or"} else part for part in canonical_name.split())


def pipeline_exercise_for_move(
    pipeline_index: dict[str, Any] | None,
    record_index: int,
    move_index: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not pipeline_index:
        return None
    candidate = pipeline_index["move_to_candidate"].get((record_index, move_index))
    if not candidate:
        return None
    metadata = pipeline_index["metadata_by_candidate"].get(candidate["candidate_id"])
    if not metadata:
        return None
    return candidate, metadata


def normalized_alias(value: str) -> str:
    return slugify(normalize_name(value))


def row_labels(metadata: dict[str, Any], namespace: str) -> list[str]:
    value = metadata.get(namespace)
    if isinstance(value, str):
        return [value] if value.strip() else []
    return sorted(str(item) for item in value or [] if str(item).strip())


def candidate_evidence_text(candidate: dict[str, Any]) -> str:
    parts = [
        candidate.get("span_text") or candidate.get("clean_name") or "",
        candidate.get("title") or "",
        candidate.get("category") or "",
        " ".join(candidate.get("equipment") or []),
        " ".join(candidate.get("focus") or []),
    ]
    return " | ".join(part for part in parts if part)


def insert_pipeline_tables(
    conn: sqlite3.Connection,
    pipeline_index: dict[str, Any] | None,
    occurrence_links: list[dict[str, Any]],
) -> dict[str, int]:
    if not pipeline_index:
        return {
            "pipeline_clusters": 0,
            "pipeline_aliases": 0,
            "pipeline_occurrences": 0,
            "pipeline_tags": 0,
            "pipeline_tag_evidence": 0,
        }

    existing_exercise_ids = {
        row[0] for row in conn.execute("SELECT id FROM exercises").fetchall()
    }
    metadata_rows = [
        row
        for row in pipeline_index.get("metadata_rows") or []
        if row.get("exercise_id") in existing_exercise_ids
    ]
    candidate_rows: dict[str, dict[str, Any]] = pipeline_index.get("candidate_rows") or {}
    occurrence_by_candidate = {row["candidate_id"]: row for row in occurrence_links}
    cluster_report = pipeline_index.get("cluster_report") or {}

    run_settings = {
        "cluster_settings": cluster_report.get("settings") or {},
    }
    conn.execute(
        """
        INSERT INTO pipeline_runs (
            id, candidate_artifact, cluster_artifact, metadata_artifact,
            candidate_count, cluster_count, metadata_count, settings_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "ml_pipeline_2026_05_23",
            pipeline_index.get("candidate_artifact"),
            pipeline_index.get("cluster_artifact"),
            pipeline_index.get("metadata_artifact"),
            len(candidate_rows),
            len(cluster_report.get("clusters") or []),
            len(pipeline_index.get("metadata_rows") or []),
            json.dumps(run_settings, ensure_ascii=False, sort_keys=True),
        ),
    )

    alias_rows: list[tuple[Any, ...]] = []
    occurrence_rows: list[tuple[Any, ...]] = []
    tag_rows: list[tuple[Any, ...]] = []
    evidence_rows: list[tuple[Any, ...]] = []

    for metadata in metadata_rows:
        exercise_id = metadata["exercise_id"]
        cluster_id = metadata.get("cluster_id") or f"cluster_{exercise_id}"
        member_ids = [candidate_id for candidate_id in metadata.get("member_ids") or [] if candidate_id in candidate_rows]
        aliases: dict[str, int] = {}
        for candidate_id in member_ids:
            candidate = candidate_rows[candidate_id]
            for alias in {
                candidate.get("span_text") or "",
                candidate.get("clean_name") or "",
                metadata.get("canonical_name") or "",
            }:
                alias = str(alias).strip()
                if alias:
                    aliases[alias] = aliases.get(alias, 0) + 1
        if metadata.get("name"):
            aliases[str(metadata["name"])] = max(aliases.get(str(metadata["name"]), 0), 1)

        conn.execute(
            """
            INSERT INTO exercise_clusters (
                cluster_id, exercise_id, canonical_name, member_count, confidence,
                review_status, aliases_json, model_versions_json, raw_cluster_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cluster_id,
                exercise_id,
                metadata.get("canonical_name") or "",
                int(metadata.get("member_count") or len(member_ids)),
                float(metadata.get("confidence") or 0.0),
                "auto_accept",
                json_text(sorted(aliases)),
                json.dumps(
                    {
                        "metadata_model": metadata.get("model_name"),
                        "metadata_version": metadata.get("model_version"),
                        "difficulty_model": metadata.get("difficulty_model_name"),
                        "difficulty_version": metadata.get("difficulty_model_version"),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            ),
        )

        for alias, count in sorted(aliases.items(), key=lambda item: normalized_alias(item[0])):
            alias_rows.append((exercise_id, cluster_id, alias, normalized_alias(alias), count))

        for candidate_id in member_ids:
            candidate = candidate_rows[candidate_id]
            occurrence = occurrence_by_candidate.get(candidate_id, {})
            occurrence_rows.append(
                (
                    candidate_id,
                    exercise_id,
                    cluster_id,
                    occurrence.get("workout_id"),
                    occurrence.get("workout_exercise_id"),
                    candidate.get("span_text") or "",
                    candidate.get("clean_name") or "",
                    candidate.get("source_url") or "",
                    candidate.get("source_type") or "",
                    candidate.get("record_index"),
                    candidate.get("move_index"),
                    float(candidate.get("confidence") or 0.0),
                    json.dumps(candidate, ensure_ascii=False, sort_keys=True),
                )
            )

        for namespace in ["equipment", "category", "focus", "difficulty"]:
            support = metadata.get("support", {}).get(namespace, {})
            scores = metadata.get("scores", {}).get(namespace, {})
            for tag in row_labels(metadata, namespace):
                confidence = float(scores.get(tag, metadata.get("confidence") or 0.0))
                tag_rows.append((exercise_id, namespace, tag, confidence, int(support.get(tag) or 0)))
                for candidate_id in member_ids[:25]:
                    candidate = candidate_rows[candidate_id]
                    occurrence = occurrence_by_candidate.get(candidate_id, {})
                    evidence_rows.append(
                        (
                            exercise_id,
                            namespace,
                            tag,
                            candidate_id if candidate_id in occurrence_by_candidate else None,
                            occurrence.get("workout_id"),
                            candidate.get("source_url") or "",
                            candidate_evidence_text(candidate),
                            confidence,
                        )
                    )

    conn.executemany(
        """
        INSERT OR IGNORE INTO exercise_aliases (
            exercise_id, cluster_id, alias, normalized_alias, candidate_count
        ) VALUES (?, ?, ?, ?, ?)
        """,
        alias_rows,
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO exercise_occurrences (
            candidate_id, exercise_id, cluster_id, workout_id, workout_exercise_id,
            raw_name, clean_name, source_url, source_type, record_index, move_index,
            confidence, candidate_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        occurrence_rows,
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO exercise_tags (
            exercise_id, namespace, tag, confidence, support_count
        ) VALUES (?, ?, ?, ?, ?)
        """,
        tag_rows,
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO exercise_tags (
            exercise_id, namespace, tag, confidence, support_count
        )
        SELECT id, 'difficulty', difficulty, difficulty_confidence, occurrence_count
        FROM exercises
        """
    )
    conn.executemany(
        """
        INSERT INTO exercise_tag_evidence (
            exercise_id, namespace, tag, candidate_id, workout_id, source_url,
            evidence_text, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        evidence_rows,
    )

    def table_count(table_name: str) -> int:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])

    return {
        "pipeline_clusters": table_count("exercise_clusters"),
        "pipeline_aliases": table_count("exercise_aliases"),
        "pipeline_occurrences": table_count("exercise_occurrences"),
        "pipeline_tags": table_count("exercise_tags"),
        "pipeline_tag_evidence": table_count("exercise_tag_evidence"),
    }


def insert_records(
    conn: sqlite3.Connection,
    records: list[dict[str, Any]],
    *,
    pipeline_index: dict[str, Any] | None = None,
) -> dict[str, int]:
    exercise_stats: dict[str, dict[str, Any]] = {}
    rows: list[tuple[Any, ...]] = []
    skipped_moves = 0
    timestamped_moves = 0
    linked_moves = 0
    pipeline_linked_moves = 0
    pipeline_row_links: list[dict[str, Any]] = []

    for record_index, record in enumerate(records):
        wid = workout_id(record)
        conn.execute(
            """
            INSERT INTO workouts (
                id, title, original_title, source_type, source_domain, source_url, youtube_url,
                category, category_path_json, duration_minutes, equipment_json, focus_json,
                instructor_or_author, published_date, file_path, description, moves_json,
                moves_source, collection_batch, collected_at, raw_record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                wid,
                record.get("title") or "",
                record.get("original_title"),
                record.get("source_type"),
                record.get("source_domain"),
                record.get("source_url"),
                record.get("youtube_url"),
                category_text(record),
                json_text(record.get("category_path") or []),
                record.get("duration_minutes"),
                json_text(record.get("equipment") or []),
                json_text(record.get("focus") or []),
                record.get("instructor_or_author"),
                record.get("published_date"),
                record.get("file_path"),
                record.get("description"),
                json_text(record.get("moves") or []),
                record.get("moves_source"),
                record.get("collection_batch"),
                record.get("collected_at"),
                json.dumps(record, ensure_ascii=False, sort_keys=True),
            ),
        )

        seen_in_workout: set[str] = set()
        for position, move in enumerate(record.get("moves") or [], start=1):
            raw_name = move_name(move)
            original_canonical_name = normalize_name(raw_name)
            # Pipeline-backed moves normally bypass the legacy validity filter,
            # but static yoga poses are an explicit catalog exclusion.
            if is_excluded_yoga_pose(raw_name, original_canonical_name):
                skipped_moves += 1
                continue
            pipeline_match = pipeline_exercise_for_move(pipeline_index, record_index, position - 1)
            candidate = None
            if pipeline_match:
                candidate, metadata = pipeline_match
                canonical_name = metadata.get("canonical_name") or candidate.get("clean_name") or normalize_name(raw_name)
                eid = metadata.get("exercise_id") or slugify(canonical_name)
                exercise_display_name = metadata.get("name") or display_name(canonical_name)
                exercise_equipment = set(metadata.get("equipment") or [])
                exercise_focus = set(metadata.get("focus") or [])
                exercise_category_labels = set(metadata.get("category") or [])
                exercise_difficulty = str(metadata.get("difficulty") or "medium")
                exercise_difficulty_confidence = float(metadata.get("difficulty_confidence") or 0.0)
                pipeline_linked_moves += 1
            else:
                if not is_valid_exercise(raw_name, original_canonical_name):
                    skipped_moves += 1
                    continue
                legacy_label = (pipeline_index or {}).get("legacy_move_labels", {}).get(raw_name)
                legacy_kind = str((legacy_label or {}).get("kind") or "")
                if legacy_kind == "non_exercise_noise":
                    canonical_name = "non exercise noise"
                elif legacy_kind == "transition_or_instruction":
                    canonical_name = "workout instruction"
                else:
                    canonical_name = normalize_name((legacy_label or {}).get("canonical_base") or raw_name)
                metadata = (pipeline_index or {}).get("metadata_by_canonical", {}).get(canonical_name)
                if metadata:
                    eid = metadata.get("exercise_id") or slugify(canonical_name)
                    exercise_display_name = metadata.get("name") or display_name(canonical_name)
                    exercise_equipment = set(metadata.get("equipment") or [])
                    exercise_focus = set(metadata.get("focus") or [])
                    exercise_category_labels = set(metadata.get("category") or [])
                    exercise_difficulty = str(metadata.get("difficulty") or "medium")
                    exercise_difficulty_confidence = float(metadata.get("difficulty_confidence") or 0.0)
                else:
                    eid = slugify(canonical_name)
                    exercise_display_name = display_name(canonical_name)
                    exercise_equipment = set(infer_equipment(raw_name))
                    exercise_focus = set(infer_focus(raw_name, record.get("category_path") or []))
                    exercise_category_labels = set()
                    exercise_difficulty = "medium"
                    exercise_difficulty_confidence = 0.0
            timestamp = move.get("timestamp") if isinstance(move, dict) else None
            timestamp_seconds = parse_timestamp_to_seconds(timestamp)
            duration_seconds = move.get("duration_seconds") if isinstance(move, dict) else None
            if isinstance(duration_seconds, str) and duration_seconds.isdigit():
                duration_seconds = int(duration_seconds)
            if not isinstance(duration_seconds, int):
                duration_seconds = None
            move_url = youtube_move_url(record.get("source_url") or "", timestamp_seconds)
            if timestamp_seconds is not None:
                timestamped_moves += 1
            if move_url:
                linked_moves += 1
            conditioning_score, conditioning_reason_list = conditioning_reasons(record, raw_name)

            stats = exercise_stats.setdefault(
                eid,
                {
                    "canonical_name": canonical_name,
                    "display_name": exercise_display_name,
                    "occurrence_count": 0,
                    "workouts": set(),
                    "raw_names": set(),
                    "categories": set(),
                    "category_labels": set(),
                    "equipment": set(),
                    "focus": set(),
                    "difficulty": Counter(),
                    "difficulty_confidence": {},
                },
            )
            stats["occurrence_count"] += 1
            stats["raw_names"].add(raw_name)
            stats["categories"].add(category_text(record))
            stats["category_labels"].update(exercise_category_labels)
            stats["workouts"].add(wid)
            stats["equipment"].update(exercise_equipment)
            stats["focus"].update(exercise_focus)
            if exercise_difficulty not in {"easy", "medium", "hard"}:
                exercise_difficulty = "medium"
            stats["difficulty"][exercise_difficulty] += 1
            stats["difficulty_confidence"][exercise_difficulty] = max(
                stats["difficulty_confidence"].get(exercise_difficulty, 0.0),
                exercise_difficulty_confidence,
            )
            seen_in_workout.add(eid)

            if candidate is not None:
                pipeline_row_links.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "workout_id": wid,
                        "position": position,
                        "raw_name": raw_name,
                    }
                )

            rows.append(
                (
                    wid,
                    eid,
                    raw_name,
                    position,
                    timestamp,
                    timestamp_seconds,
                    duration_seconds,
                    move_url,
                    record.get("moves_source"),
                    conditioning_score,
                    json_text(conditioning_reason_list),
                )
            )

    for eid, stats in exercise_stats.items():
        difficulty = stats["difficulty"].most_common(1)[0][0] if stats["difficulty"] else "medium"
        conn.execute(
            """
            INSERT INTO exercises (
                id, canonical_name, display_name, difficulty, difficulty_confidence, workout_count, occurrence_count,
                category_json, equipment_json, focus_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eid,
                stats["canonical_name"],
                stats["display_name"],
                difficulty,
                float(stats["difficulty_confidence"].get(difficulty, 0.0)),
                len(stats["workouts"]),
                stats["occurrence_count"],
                json_text(sorted(stats["category_labels"])),
                json_text(sorted(stats["equipment"])),
                json_text(sorted(stats["focus"])),
            ),
        )

    conn.executemany(
        """
        INSERT INTO workout_exercises (
            workout_id, exercise_id, raw_name, position, timestamp, timestamp_seconds,
            duration_seconds, youtube_move_url, source_kind, conditioning_score,
            conditioning_reasons_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    occurrence_links: list[dict[str, Any]] = []
    for link in pipeline_row_links:
        row = conn.execute(
            """
            SELECT id
            FROM workout_exercises
            WHERE workout_id = ? AND position = ? AND raw_name = ?
            """,
            (link["workout_id"], link["position"], link["raw_name"]),
        ).fetchone()
        if row:
            occurrence_links.append({**link, "workout_exercise_id": row[0]})

    pipeline_stats = insert_pipeline_tables(conn, pipeline_index, occurrence_links)

    conn.execute(
        """
        INSERT INTO workout_fts(rowid, title, category, equipment, description)
        SELECT rowid, title, category, equipment_json, COALESCE(description, '')
        FROM workouts
        """
    )

    for eid, stats in exercise_stats.items():
        conn.execute(
            """
            INSERT INTO exercise_fts(
                rowid, display_name, canonical_name, raw_names, categories, equipment, focus, difficulty
            ) VALUES (
                (SELECT rowid FROM exercises WHERE id = ?), ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                eid,
                stats["display_name"],
                stats["canonical_name"],
                " ".join(sorted(stats["raw_names"])),
                " ".join(sorted([*stats["categories"], *stats["category_labels"]])),
                " ".join(sorted(stats["equipment"])),
                " ".join(sorted(stats["focus"])),
                stats["difficulty"].most_common(1)[0][0] if stats["difficulty"] else "medium",
            ),
        )

    return {
        "workouts": len(records),
        "exercises": len(exercise_stats),
        "workout_exercise_rows": len(rows),
        "skipped_moves": skipped_moves,
        "timestamped_moves": timestamped_moves,
        "youtube_move_links": linked_moves,
        "pipeline_linked_moves": pipeline_linked_moves,
        **pipeline_stats,
    }


def write_readme(path: Path) -> None:
    readme = path.parent / "README.md"
    readme.write_text(
        f"""# Workout SQLite Database

Generated database: `{path.name}`

Useful queries:

```sql
-- BM25 exercise search
SELECT e.id, e.display_name, e.workout_count, bm25(exercise_fts) AS score
FROM exercise_fts
JOIN exercises e ON e.rowid = exercise_fts.rowid
WHERE exercise_fts MATCH 'push press'
ORDER BY score
LIMIT 20;

-- Exact YouTube move links for an exercise
SELECT workout_title, raw_name, timestamp, youtube_move_url
FROM move_links
WHERE exercise_name LIKE '%Push Press%'
  AND youtube_move_url IS NOT NULL
ORDER BY workout_title, timestamp_seconds
LIMIT 50;

-- Likely conditioning moves from any source category
SELECT exercise_name, workout_title, category, conditioning_score, conditioning_reasons_json
FROM move_links
WHERE conditioning_score > 0
ORDER BY conditioning_score DESC, exercise_name
LIMIT 50;

-- Search workouts
SELECT w.title, w.category, w.source_url, bm25(workout_fts) AS score
FROM workout_fts
JOIN workouts w ON w.rowid = workout_fts.rowid
WHERE workout_fts MATCH 'kettlebell core'
ORDER BY score
LIMIT 20;
```
""",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_DB)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--clusters", type=Path, default=DEFAULT_CLUSTERS)
    parser.add_argument("--exercise-metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--disable-pipeline", action="store_true", help="Use the legacy normalizer instead of staged ML artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.manifest)
    pipeline_index = None if args.disable_pipeline else load_pipeline_index(args.candidates, args.clusters, args.exercise_metadata)
    conn = connect(args.output)
    try:
        create_schema(conn)
        stats = insert_records(conn, records, pipeline_index=pipeline_index)
        conn.commit()
    finally:
        conn.close()
    write_readme(args.output)
    print(json.dumps({"database": str(args.output), "used_pipeline": pipeline_index is not None, **stats}, indent=2))


if __name__ == "__main__":
    main()
