#!/usr/bin/env python3
"""Validate the shipped exercise-only WorkoutBuddy database."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


DEFAULT_DB = Path("skills/workoutbuddy/data/exercise_catalog.sqlite")
REQUIRED_OBJECTS = {
    "catalog_metadata",
    "exercises",
    "facet_values",
    "exercise_facets",
    "exercise_aliases",
    "exercise_fts",
    "exercise_catalog",
}
FORBIDDEN_LEGACY_OBJECTS = {
    "workouts",
    "workout_exercises",
    "workout_fts",
    "move_links",
    "sources",
    "exercise_sources",
}


def scalar(connection: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> Any:
    return connection.execute(sql, params).fetchone()[0]


def validate(path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(path)
    try:
        objects = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        missing_objects = sorted(REQUIRED_OBJECTS - objects)
        legacy_objects = sorted(FORBIDDEN_LEGACY_OBJECTS & objects)
        if missing_objects:
            return {
                "database": str(path),
                "missing_objects": missing_objects,
                "legacy_objects": legacy_objects,
                "ok": False,
            }

        integrity = scalar(connection, "PRAGMA integrity_check")
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        exercises = scalar(connection, "SELECT COUNT(*) FROM exercises")
        exercises_without_category = scalar(
            connection,
            """
            SELECT COUNT(*) FROM exercises e
            WHERE NOT EXISTS (
                SELECT 1 FROM exercise_facets ef
                JOIN facet_values f ON f.id = ef.facet_id
                WHERE ef.exercise_id = e.id AND f.facet_type = 'category'
            )
            """,
        )
        exercises_without_focus = scalar(
            connection,
            """
            SELECT COUNT(*) FROM exercises e
            WHERE NOT EXISTS (
                SELECT 1 FROM exercise_facets ef
                JOIN facet_values f ON f.id = ef.facet_id
                WHERE ef.exercise_id = e.id AND f.facet_type = 'focus'
            )
            """,
        )
        invalid_exercises = scalar(
            connection,
            """
            SELECT COUNT(*) FROM exercises
            WHERE id = 'non-exercise-noise'
               OR description = ''
               OR difficulty NOT IN ('easy', 'medium', 'hard')
               OR image_url NOT LIKE 'https://%'
               OR image_alt = ''
               OR lower(image_alt) LIKE '%four-panel%'
               OR lower(image_alt) LIKE '%four panel%'
            """,
        )
        duplicate_image_urls = scalar(
            connection,
            """
            SELECT COUNT(*) FROM (
                SELECT image_url FROM exercises GROUP BY image_url HAVING COUNT(*) > 1
            )
            """,
        )
        stats = {
            "database": str(path),
            "data_version": scalar(
                connection,
                "SELECT value FROM catalog_metadata WHERE key = 'data_version'",
            ),
            "schema_version": scalar(
                connection,
                "SELECT value FROM catalog_metadata WHERE key = 'schema_version'",
            ),
            "exercises": exercises,
            "facets": scalar(connection, "SELECT COUNT(*) FROM facet_values"),
            "exercise_facets": scalar(connection, "SELECT COUNT(*) FROM exercise_facets"),
            "aliases": scalar(connection, "SELECT COUNT(*) FROM exercise_aliases"),
            "exercise_catalog_rows": scalar(connection, "SELECT COUNT(*) FROM exercise_catalog"),
            "exercise_fts_rows": scalar(connection, "SELECT COUNT(*) FROM exercise_fts"),
            "integrity_check": integrity,
            "foreign_key_errors": len(foreign_key_errors),
            "missing_objects": missing_objects,
            "legacy_objects": legacy_objects,
            "exercises_without_category": exercises_without_category,
            "exercises_without_focus": exercises_without_focus,
            "invalid_exercises": invalid_exercises,
            "duplicate_image_urls": duplicate_image_urls,
        }
        stats["ok"] = (
            exercises > 0
            and stats["exercise_catalog_rows"] == exercises
            and stats["exercise_fts_rows"] == exercises
            and integrity == "ok"
            and not foreign_key_errors
            and not missing_objects
            and not legacy_objects
            and exercises_without_category == 0
            and exercises_without_focus == 0
            and invalid_exercises == 0
            and duplicate_image_urls == 0
        )
        return stats
    finally:
        connection.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate(args.db)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
