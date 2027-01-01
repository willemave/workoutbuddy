#!/usr/bin/env python3
"""Shared loading and validation for WorkoutBuddy's exercise-only catalog."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANONICAL_DIR = ROOT / "data" / "canonical"
DEFAULT_CATALOG = DEFAULT_CANONICAL_DIR / "catalog.json"
SUPPORTED_SCHEMA_VERSION = 2
SOURCE_FILES = {
    "exercises": "exercises.json",
    "facets": "facets.json",
    "exercise_facets": "exercise_facets.json",
    "exercise_aliases": "exercise_aliases.json",
    "sources": "sources.json",
    "exercise_sources": "exercise_sources.json",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_sources(catalog_path: Path, catalog: dict[str, Any]) -> dict[str, Path]:
    sources = catalog.get("sources") or {}
    if set(sources) != set(SOURCE_FILES):
        raise ValueError(f"catalog sources must be exactly {sorted(SOURCE_FILES)}")
    resolved: dict[str, Path] = {}
    for name, expected_filename in sorted(SOURCE_FILES.items()):
        relative = Path(str(sources[name].get("path") or ""))
        if relative.name != expected_filename or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid canonical source path for {name}: {relative}")
        resolved[name] = catalog_path.parent / relative
    return resolved


def unique_nonblank(records: list[dict[str, Any]], field: str, label: str) -> set[str]:
    values = [str(record.get(field) or "").strip() for record in records]
    if "" in values or len(set(values)) != len(values):
        raise ValueError(f"canonical {label} contain blank or duplicate {field} values")
    return set(values)


def validate_exercises(exercises: list[dict[str, Any]]) -> set[str]:
    exercise_ids = unique_nonblank(exercises, "id", "exercises")
    unique_nonblank(exercises, "canonical_name", "exercises")
    if "non-exercise-noise" in exercise_ids:
        raise ValueError("exercise-only catalog must not contain non-exercise-noise")
    image_urls: list[str] = []
    for exercise in exercises:
        exercise_id = str(exercise["id"])
        if not str(exercise.get("name") or "").strip():
            raise ValueError(f"exercise has no display name: {exercise_id}")
        if not str(exercise.get("description") or "").strip():
            raise ValueError(f"exercise has no description: {exercise_id}")
        if str(exercise.get("difficulty") or "") not in {"easy", "medium", "hard"}:
            raise ValueError(f"exercise has invalid difficulty: {exercise_id}")
        image_url = str(exercise.get("image_url") or "").strip()
        image_alt = str(exercise.get("image_alt") or "").strip()
        if not image_url.startswith("https://"):
            raise ValueError(f"exercise has no HTTPS image URL: {exercise_id}")
        if not image_alt or "four-panel" in image_alt.casefold() or "four panel" in image_alt.casefold():
            raise ValueError(f"exercise has invalid image description: {exercise_id}")
        image_urls.append(image_url)
    if len(image_urls) != len(set(image_urls)):
        raise ValueError("canonical exercises contain duplicate image URLs")
    return exercise_ids


def validate_facets(
    facets: list[dict[str, Any]],
    exercise_facets: list[dict[str, Any]],
    exercise_ids: set[str],
) -> set[str]:
    facet_ids = unique_nonblank(facets, "id", "facets")
    facets_by_id = {str(row["id"]): row for row in facets}
    for facet in facets:
        facet_id = str(facet["id"])
        if str(facet.get("type") or "") not in {"category", "equipment", "focus"}:
            raise ValueError(f"facet has unsupported type: {facet_id}")
        for field in ("slug", "label", "path"):
            if not str(facet.get(field) or "").strip():
                raise ValueError(f"facet has blank {field}: {facet_id}")
        parent_id = facet.get("parent_id")
        if parent_id is not None:
            parent = facets_by_id.get(str(parent_id))
            if parent is None or parent["type"] != facet["type"]:
                raise ValueError(f"facet has invalid parent: {facet_id}")

    pairs: set[tuple[str, str]] = set()
    types_by_exercise: dict[str, set[str]] = {exercise_id: set() for exercise_id in exercise_ids}
    for link in exercise_facets:
        exercise_id = str(link.get("exercise_id") or "")
        facet_id = str(link.get("facet_id") or "")
        pair = (exercise_id, facet_id)
        if exercise_id not in exercise_ids or facet_id not in facet_ids:
            raise ValueError(f"exercise facet has invalid reference: {pair}")
        if pair in pairs:
            raise ValueError(f"duplicate exercise facet: {pair}")
        pairs.add(pair)
        types_by_exercise[exercise_id].add(str(facets_by_id[facet_id]["type"]))
    for exercise_id, facet_types in types_by_exercise.items():
        if "category" not in facet_types or "focus" not in facet_types:
            raise ValueError(f"exercise lacks category or focus metadata: {exercise_id}")
    return facet_ids


def validate_aliases(aliases: list[dict[str, Any]], exercise_ids: set[str]) -> None:
    pairs: set[tuple[str, str]] = set()
    for alias in aliases:
        exercise_id = str(alias.get("exercise_id") or "")
        normalized_alias = str(alias.get("normalized_alias") or "").strip()
        pair = (exercise_id, normalized_alias)
        if exercise_id not in exercise_ids or not normalized_alias or not str(alias.get("alias") or "").strip():
            raise ValueError(f"invalid exercise alias: {pair}")
        if pair in pairs:
            raise ValueError(f"duplicate exercise alias: {pair}")
        pairs.add(pair)


def validate_sources(
    sources: list[dict[str, Any]],
    exercise_sources: list[dict[str, Any]],
    exercise_ids: set[str],
) -> set[str]:
    source_ids = unique_nonblank(sources, "id", "sources")
    source_urls = [str(source.get("url") or "").strip() for source in sources]
    if "" in source_urls or len(set(source_urls)) != len(source_urls):
        raise ValueError("canonical sources contain blank or duplicate URLs")
    triples: set[tuple[str, str, str]] = set()
    primary_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for link in exercise_sources:
        exercise_id = str(link.get("exercise_id") or "")
        source_id = str(link.get("source_id") or "")
        direct_url = str(link.get("direct_url") or "").strip()
        triple = (exercise_id, source_id, direct_url)
        if exercise_id not in exercise_ids or source_id not in source_ids:
            raise ValueError(f"exercise source has invalid reference: {triple}")
        if not direct_url.startswith(("https://", "http://")):
            raise ValueError(f"exercise source has invalid direct URL: {triple}")
        if triple in triples:
            raise ValueError(f"duplicate exercise source: {triple}")
        triples.add(triple)
        source_counts[exercise_id] += 1
        if bool(link.get("is_primary")):
            primary_counts[exercise_id] += 1
    for exercise_id in exercise_ids:
        if source_counts[exercise_id] < 1 or primary_counts[exercise_id] != 1:
            raise ValueError(f"exercise must have sources and exactly one primary: {exercise_id}")
    return source_ids


def load_catalog(catalog_path: Path = DEFAULT_CATALOG) -> tuple[dict[str, Any], dict[str, Any]]:
    catalog = read_json(catalog_path)
    if int(catalog.get("schema_version") or 0) != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported canonical schema_version={catalog.get('schema_version')}; "
            f"expected {SUPPORTED_SCHEMA_VERSION}"
        )
    paths = resolve_sources(catalog_path, catalog)
    data: dict[str, Any] = {}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"missing canonical source {name}: {path}")
        expected_hash = str(catalog["sources"][name].get("sha256") or "")
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"canonical source checksum mismatch for {name}: "
                f"catalog={expected_hash} actual={actual_hash}"
            )
        value = read_json(path)
        if not isinstance(value, list):
            raise ValueError(f"canonical source must be a JSON list: {name}")
        data[name] = value

    counts = {name: len(data[name]) for name in sorted(SOURCE_FILES)}
    if counts != (catalog.get("counts") or {}):
        raise ValueError(f"canonical counts mismatch: catalog={catalog.get('counts')} actual={counts}")

    exercise_ids = validate_exercises(data["exercises"])
    validate_facets(data["facets"], data["exercise_facets"], exercise_ids)
    validate_aliases(data["exercise_aliases"], exercise_ids)
    validate_sources(data["sources"], data["exercise_sources"], exercise_ids)
    data["paths"] = paths
    return catalog, data
