#!/usr/bin/env python3
"""Discover, search, or sample the exercise-only WorkoutBuddy catalog."""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent


def default_database_path() -> Path:
    candidates = [
        SCRIPT_DIR / "skills" / "workoutbuddy" / "data" / "exercise_catalog.sqlite",
        SCRIPT_DIR.parent / "data" / "exercise_catalog.sqlite",
    ]
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


DEFAULT_DB = default_database_path()
FACET_FILTERS = {
    "category": "category",
    "equipment": "equipment",
    "focus": "focus",
}


def connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"WorkoutBuddy catalog does not exist: {path}")
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def fts_query(value: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", value.casefold())
    if not tokens:
        raise ValueError("search query must contain at least one letter or number")
    return " AND ".join(f'"{token}"*' for token in tokens)


def facet_filter_sql() -> str:
    return """
        EXISTS (
            SELECT 1
            FROM exercise_facets filter_link
            JOIN facet_values filter_value ON filter_value.id = filter_link.facet_id
            WHERE filter_link.exercise_id = catalog.id
              AND filter_value.facet_type = ?
              AND (
                  lower(filter_value.path) = ?
                  OR lower(filter_value.label) = ?
                  OR filter_value.slug = ?
                  OR (? = 'category' AND lower(filter_value.path) LIKE ?)
              )
        )
    """


def facet_filter_parameters(facet_type: str, value: str) -> tuple[str, str, str, str, str, str]:
    segments = [
        " ".join(re.findall(r"[a-z0-9]+", segment.casefold()))
        for segment in value.split("/")
    ]
    segments = [segment for segment in segments if segment]
    path = " / ".join(segments)
    label = segments[-1] if segments else ""
    slug = "-".join(re.findall(r"[a-z0-9]+", path))
    return facet_type, path, label, slug, facet_type, f"{path} / %"


def select_candidates(
    connection: sqlite3.Connection,
    args: argparse.Namespace,
    *,
    limit: int | None,
) -> list[sqlite3.Row]:
    parameters: list[Any] = []
    if args.query:
        from_sql = """
            FROM exercise_fts
            JOIN exercise_catalog catalog ON catalog.rowid = exercise_fts.rowid
        """
        clauses = ["exercise_fts MATCH ?"]
        parameters.append(fts_query(args.query))
        score_sql = "bm25(exercise_fts, 10.0, 8.0, 7.0, 4.0, 3.0, 2.0, 2.0, 0.5)"
        order_sql = "score ASC, catalog.display_name ASC"
    else:
        from_sql = "FROM exercise_catalog catalog"
        clauses = ["1 = 1"]
        score_sql = "NULL"
        order_sql = "catalog.display_name ASC"

    if args.difficulty:
        clauses.append("catalog.difficulty = ?")
        parameters.append(args.difficulty)
    for argument, facet_type in FACET_FILTERS.items():
        value = getattr(args, argument)
        if value:
            clauses.append(facet_filter_sql())
            parameters.extend(facet_filter_parameters(facet_type, value))

    sql = f"""
        SELECT catalog.*, {score_sql} AS score
        {from_sql}
        WHERE {' AND '.join(clauses)}
        ORDER BY {order_sql}
    """
    if limit is not None:
        sql += " LIMIT ?"
        parameters.append(limit)
    return connection.execute(sql, parameters).fetchall()


def source_rows(
    connection: sqlite3.Connection,
    exercise_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    if not exercise_ids:
        return {}
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    if not {"sources", "exercise_sources"} <= tables:
        return {exercise_id: [] for exercise_id in exercise_ids}
    placeholders = ",".join("?" for _ in exercise_ids)
    rows = connection.execute(
        f"""
        SELECT
            es.exercise_id,
            es.direct_url AS url,
            s.url AS page_url,
            s.title,
            s.domain,
            s.source_type AS type,
            s.author,
            es.raw_name,
            es.start_seconds,
            es.duration_seconds,
            es.is_primary,
            es.priority
        FROM exercise_sources es
        JOIN sources s ON s.id = es.source_id
        WHERE es.exercise_id IN ({placeholders})
        ORDER BY es.exercise_id, es.is_primary DESC, es.priority DESC, s.title, es.direct_url
        """,
        exercise_ids,
    ).fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {exercise_id: [] for exercise_id in exercise_ids}
    for row in rows:
        item = dict(row)
        exercise_id = str(item.pop("exercise_id"))
        item["is_primary"] = bool(item["is_primary"])
        item.pop("priority")
        if item["page_url"] == item["url"]:
            item.pop("page_url")
        grouped[exercise_id].append(item)
    return grouped


def hydrate(
    connection: sqlite3.Connection,
    rows: list[sqlite3.Row],
    *,
    source_limit: int,
) -> list[dict[str, Any]]:
    exercise_ids = [str(row["id"]) for row in rows]
    sources = source_rows(connection, exercise_ids)
    results: list[dict[str, Any]] = []
    for row in rows:
        values = dict(row)
        exercise_id = str(values["id"])
        all_sources = sources[exercise_id]
        selected_sources = all_sources if source_limit == 0 else all_sources[:source_limit]
        primary_source = all_sources[0] if all_sources else None
        result = {
            "id": exercise_id,
            "name": values["display_name"],
            "canonical_name": values["canonical_name"],
            "description": values["description"],
            "difficulty": values["difficulty"],
            "difficulty_confidence": values["difficulty_confidence"],
            "categories": json.loads(values["categories_json"]),
            "equipment": json.loads(values["equipment_json"]),
            "focus": json.loads(values["focus_json"]),
            "aliases": json.loads(values["aliases_json"]),
            "image_url": values["image_url"],
            "image_alt": values["image_alt"],
            "source_url": primary_source["url"] if primary_source else None,
            "source_title": primary_source["title"] if primary_source else None,
            "source_count": len(all_sources),
            "sources": selected_sources,
            "sources_truncated": len(selected_sources) < len(all_sources),
            "score": round(-float(values["score"]), 6) if values["score"] is not None else None,
        }
        results.append(result)
    return results


def emit(results: list[dict[str, Any]], json_output: bool) -> None:
    if json_output:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    if not results:
        print("No exercises found.")
        return
    for result in results:
        metadata = ", ".join(result["equipment"] + result["focus"])
        print(f"{result['name']} [{result['difficulty']}] — {metadata}")
        print(f"  {result['description']}")
        if result["source_url"]:
            print(f"  Source: {result['source_url']}")
        print(f"  Image:  {result['image_url']}")


def search(connection: sqlite3.Connection, args: argparse.Namespace) -> None:
    rows = select_candidates(connection, args, limit=args.limit)
    emit(hydrate(connection, rows, source_limit=args.source_limit), args.json)


def random_exercises(connection: sqlite3.Connection, args: argparse.Namespace) -> None:
    candidates = select_candidates(connection, args, limit=None)
    generator = random.Random(args.seed)
    selected = generator.sample(candidates, k=min(args.count, len(candidates)))
    emit(hydrate(connection, selected, source_limit=args.source_limit), args.json)


def categories(connection: sqlite3.Connection, args: argparse.Namespace) -> None:
    rows = connection.execute(
        """
        SELECT facet_type, path
        FROM facet_values
        WHERE facet_type IN ('category', 'equipment')
        ORDER BY facet_type, path
        """
    ).fetchall()
    vocabulary = {
        "categories": [row["path"] for row in rows if row["facet_type"] == "category"],
        "equipment": [row["path"] for row in rows if row["facet_type"] == "equipment"],
    }
    if args.json:
        print(json.dumps(vocabulary, ensure_ascii=False, indent=2))
        return
    print("Categories:")
    for value in vocabulary["categories"]:
        print(f"  {value}")
    print("\nEquipment:")
    for value in vocabulary["equipment"]:
        print(f"  {value}")


def add_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("query", nargs="?", help="Optional free-text search within the filtered pool.")
    parser.add_argument("--category", help="Filter by category path, for example 'Physical Therapy'.")
    parser.add_argument("--equipment", help="Filter by equipment, for example 'kettlebell'.")
    parser.add_argument("--focus", help="Filter by focus, for example 'core' or 'lower body'.")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    parser.add_argument(
        "--source-limit",
        type=int,
        default=5,
        help="Maximum source records per exercise; use 0 for all sources.",
    )
    parser.add_argument("--json", action="store_true", help="Emit native JSON for agent parsing.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    subparsers = parser.add_subparsers(dest="command", required=True)

    categories_parser = subparsers.add_parser(
        "categories",
        help="List every available category path and equipment value.",
    )
    categories_parser.add_argument("--json", action="store_true", help="Emit native JSON for agent parsing.")
    categories_parser.set_defaults(func=categories)

    search_parser = subparsers.add_parser("search", help="Search the unique exercise catalog.")
    add_filters(search_parser)
    search_parser.add_argument("--limit", type=int, default=20)
    search_parser.set_defaults(func=search)

    random_parser = subparsers.add_parser("random", help="Sample exercises from a filtered pool.")
    add_filters(random_parser)
    random_parser.add_argument("--count", type=int, default=1)
    random_parser.add_argument("--seed", type=int)
    random_parser.set_defaults(func=random_exercises)
    return parser


def validate_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if hasattr(args, "source_limit") and args.source_limit < 0:
        parser.error("--source-limit must be zero or greater")
    if hasattr(args, "limit") and args.limit < 1:
        parser.error("--limit must be at least one")
    if hasattr(args, "count") and args.count < 1:
        parser.error("--count must be at least one")
    for argument in FACET_FILTERS:
        value = getattr(args, argument, None)
        if value and not re.search(r"[a-z0-9]", value.casefold()):
            parser.error(f"--{argument} must contain at least one letter or number")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_arguments(parser, args)
    with connect(args.db) as connection:
        args.func(connection, args)


if __name__ == "__main__":
    main()
