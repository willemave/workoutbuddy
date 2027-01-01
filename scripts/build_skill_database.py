#!/usr/bin/env python3
"""Build the shipped exercise-only WorkoutBuddy SQLite database."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from canonical_catalog import DEFAULT_CATALOG, load_catalog


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "skills" / "workoutbuddy" / "data" / "exercise_catalog.sqlite"


def create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE catalog_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE exercises (
            id TEXT PRIMARY KEY,
            canonical_name TEXT NOT NULL UNIQUE,
            display_name TEXT NOT NULL,
            description TEXT NOT NULL,
            difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
            difficulty_confidence REAL NOT NULL DEFAULT 0,
            image_url TEXT NOT NULL UNIQUE,
            image_alt TEXT NOT NULL
        );

        CREATE TABLE facet_values (
            id TEXT PRIMARY KEY,
            facet_type TEXT NOT NULL CHECK (facet_type IN ('category', 'equipment', 'focus')),
            slug TEXT NOT NULL,
            label TEXT NOT NULL,
            path TEXT NOT NULL,
            parent_id TEXT REFERENCES facet_values(id),
            UNIQUE(facet_type, slug)
        );

        CREATE TABLE exercise_facets (
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            facet_id TEXT NOT NULL REFERENCES facet_values(id) ON DELETE CASCADE,
            confidence REAL NOT NULL DEFAULT 1,
            origin TEXT NOT NULL DEFAULT 'canonical',
            PRIMARY KEY (exercise_id, facet_id)
        );

        CREATE TABLE exercise_aliases (
            exercise_id TEXT NOT NULL REFERENCES exercises(id) ON DELETE CASCADE,
            alias TEXT NOT NULL,
            normalized_alias TEXT NOT NULL,
            occurrence_count INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (exercise_id, normalized_alias)
        );

        CREATE INDEX idx_exercise_facets_facet ON exercise_facets(facet_id, exercise_id);
        CREATE INDEX idx_facet_values_type_path ON facet_values(facet_type, path);
        CREATE INDEX idx_exercise_aliases_alias ON exercise_aliases(normalized_alias);

        CREATE VIRTUAL TABLE exercise_fts USING fts5(
            display_name,
            canonical_name,
            aliases,
            description,
            categories,
            equipment,
            focus,
            source_titles,
            content='',
            tokenize='porter unicode61 remove_diacritics 2'
        );

        CREATE VIEW exercise_catalog AS
        SELECT
            e.rowid AS rowid,
            e.id,
            e.canonical_name,
            e.display_name,
            e.description,
            e.difficulty,
            e.difficulty_confidence,
            e.image_url,
            e.image_alt,
            COALESCE((
                SELECT json_group_array(path)
                FROM (
                    SELECT DISTINCT f.path
                    FROM exercise_facets ef
                    JOIN facet_values f ON f.id = ef.facet_id
                    WHERE ef.exercise_id = e.id AND f.facet_type = 'category'
                    ORDER BY f.path
                )
            ), '[]') AS categories_json,
            COALESCE((
                SELECT json_group_array(path)
                FROM (
                    SELECT DISTINCT f.path
                    FROM exercise_facets ef
                    JOIN facet_values f ON f.id = ef.facet_id
                    WHERE ef.exercise_id = e.id AND f.facet_type = 'equipment'
                    ORDER BY f.path
                )
            ), '[]') AS equipment_json,
            COALESCE((
                SELECT json_group_array(path)
                FROM (
                    SELECT DISTINCT f.path
                    FROM exercise_facets ef
                    JOIN facet_values f ON f.id = ef.facet_id
                    WHERE ef.exercise_id = e.id AND f.facet_type = 'focus'
                    ORDER BY f.path
                )
            ), '[]') AS focus_json,
            COALESCE((
                SELECT json_group_array(alias)
                FROM (
                    SELECT a.alias
                    FROM exercise_aliases a
                    WHERE a.exercise_id = e.id
                    ORDER BY a.occurrence_count DESC, a.alias
                )
            ), '[]') AS aliases_json,
            NULL AS source_url,
            NULL AS source_title,
            NULL AS source_domain,
            NULL AS source_type,
            0 AS source_count
        FROM exercises e;
        """
    )


def joined(values: list[str]) -> str:
    return " ".join(sorted({str(value).strip() for value in values if str(value).strip()}))


def build_database(catalog_path: Path, output: Path) -> dict[str, Any]:
    catalog, data = load_catalog(catalog_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = DELETE")
        create_schema(connection)
        metadata = {
            "schema_version": str(catalog["schema_version"]),
            "data_version": str(catalog["data_version"]),
            **{
                f"source_{name}_sha256": str(source["sha256"])
                for name, source in sorted((catalog.get("sources") or {}).items())
                if name not in {"sources", "exercise_sources"}
            },
        }
        connection.executemany(
            "INSERT INTO catalog_metadata (key, value) VALUES (?, ?)",
            sorted(metadata.items()),
        )

        connection.executemany(
            """
            INSERT INTO exercises (
                id, canonical_name, display_name, description, difficulty,
                difficulty_confidence, image_url, image_alt
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["id"],
                    row["canonical_name"],
                    row["name"],
                    row["description"],
                    row["difficulty"],
                    float(row.get("difficulty_confidence") or 0),
                    row["image_url"],
                    row["image_alt"],
                )
                for row in data["exercises"]
            ],
        )
        connection.executemany(
            """
            INSERT INTO facet_values (id, facet_type, slug, label, path, parent_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["id"],
                    row["type"],
                    row["slug"],
                    row["label"],
                    row["path"],
                    row.get("parent_id"),
                )
                for row in data["facets"]
            ],
        )
        connection.executemany(
            """
            INSERT INTO exercise_facets (exercise_id, facet_id, confidence, origin)
            VALUES (?, ?, ?, ?)
            """,
            [
                (
                    row["exercise_id"],
                    row["facet_id"],
                    float(row.get("confidence") or 0),
                    row.get("origin") or "canonical",
                )
                for row in data["exercise_facets"]
            ],
        )
        connection.executemany(
            """
            INSERT INTO exercise_aliases (
                exercise_id, alias, normalized_alias, occurrence_count
            ) VALUES (?, ?, ?, ?)
            """,
            [
                (
                    row["exercise_id"],
                    row["alias"],
                    row["normalized_alias"],
                    int(row.get("occurrence_count") or 1),
                )
                for row in data["exercise_aliases"]
            ],
        )

        aliases_by_exercise: dict[str, list[str]] = {}
        for row in data["exercise_aliases"]:
            aliases_by_exercise.setdefault(str(row["exercise_id"]), []).append(str(row["alias"]))
        facets_by_id = {str(row["id"]): row for row in data["facets"]}
        facet_text: dict[str, dict[str, list[str]]] = {}
        for row in data["exercise_facets"]:
            exercise_id = str(row["exercise_id"])
            facet = facets_by_id[str(row["facet_id"])]
            facet_text.setdefault(exercise_id, {}).setdefault(str(facet["type"]), []).append(
                str(facet["path"])
            )

        for exercise in data["exercises"]:
            exercise_id = str(exercise["id"])
            current_facets = facet_text.get(exercise_id, {})
            connection.execute(
                """
                INSERT INTO exercise_fts (
                    rowid, display_name, canonical_name, aliases, description,
                    categories, equipment, focus, source_titles
                ) VALUES ((SELECT rowid FROM exercises WHERE id = ?), ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exercise_id,
                    exercise["name"],
                    exercise["canonical_name"],
                    joined(aliases_by_exercise.get(exercise_id, [])),
                    exercise["description"],
                    joined(current_facets.get("category", [])),
                    joined(current_facets.get("equipment", [])),
                    joined(current_facets.get("focus", [])),
                    "",
                ),
            )

        connection.commit()
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        if foreign_key_errors:
            raise ValueError(f"generated database has foreign key errors: {foreign_key_errors[:3]}")
        connection.execute("INSERT INTO exercise_fts(exercise_fts) VALUES ('optimize')")
        connection.commit()
        connection.execute("VACUUM")
        connection.execute("PRAGMA optimize")
    finally:
        connection.close()

    os.replace(temporary, output)
    return {
        "output": str(output),
        "schema_version": catalog["schema_version"],
        "data_version": catalog["data_version"],
        **catalog["counts"],
        "size_bytes": output.stat().st_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(build_database(args.catalog, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
