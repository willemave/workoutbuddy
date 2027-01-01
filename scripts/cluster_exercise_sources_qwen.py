#!/usr/bin/env python3
"""Cluster exercise candidates with Qwen embeddings and optional reranking.

Default mode is review-only. Use `--apply` only after inspecting the report; it
removes duplicate one-move exercise-source records and leaves multi-move
workouts intact.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from build_exercise_library import infer_equipment, infer_focus, normalize_name, slugify


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
DEFAULT_INPUT_CANDIDATES = ROOT / "data" / "pipeline" / "01_exercise_candidates.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "import_reviews" / "qwen_exercise_clusters.json"
DEFAULT_EMBEDDING_CACHE = ROOT / "data" / "qwen_embedding_cache"

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
EMBEDDING_TEXT_PROFILE = "name_only"
RERANKER_TEXT_PROFILE = "full"
EMBEDDING_THRESHOLD = 0.94
EMBEDDING_CLUSTER_THRESHOLD = 0.94
RERANKER_THRESHOLD = 0.95
RERANKER_INSTRUCTION = (
    "Given two exercise candidates, decide whether they are the same exercise "
    "or direct aliases of the same exercise. Do not match broad workout types, "
    "shared equipment, or legitimate variations with different setup, stance, "
    "load position, direction, or movement pattern."
)

EXERCISE_SOURCE_BATCHES = {
    "curated_equipment_2026_05_13",
    "curated_conditioning_2026_05_13",
    "curated_exercise_library_expansion_2026_05_22",
    "web_discovered_equipment_exercises_2026_05_22",
}


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    record_index: int
    move_index: int
    raw_name: str
    canonical_name: str
    normalized_key: str
    title: str
    category: str
    equipment: tuple[str, ...]
    focus: tuple[str, ...]
    source_domain: str
    source_url: str
    source_type: str
    collection_batch: str
    moves_source: str
    duration_minutes: int | None
    one_move_record: bool
    exercise_source_record: bool


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def move_name(move: Any) -> str:
    if isinstance(move, dict):
        return str(move.get("name") or "").strip()
    return str(move or "").strip()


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


def alias_normalize(value: str) -> str:
    text = normalize_name(value)
    replacements = [
        (r"\bkb\b", "kettlebell"),
        (r"\bdb\b", "dumbbell"),
        (r"\bmed ball\b", "medicine ball"),
        (r"\bd ball\b", "slam ball"),
        (r"\boh\b", "overhead"),
        (r"\bone arm\b", "single arm"),
        (r"\b1 arm\b", "single arm"),
        (r"\btwo arm\b", "double arm"),
        (r"\b2 arm\b", "double arm"),
        (r"\btwo hand\b", "double arm"),
        (r"\b2 hand\b", "double arm"),
        (r"\bsitup\b", "sit up"),
        (r"\bpushup\b", "push up"),
        (r"\btricep\b", "triceps"),
        (r"\bextensions\b", "extension"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    return " ".join(text.split())


def candidate_text(candidate: Candidate) -> str:
    return "\n".join(
        [
            f"Exercise: {candidate.raw_name}",
            f"Canonical: {candidate.canonical_name}",
            f"Category: {candidate.category}",
            f"Equipment: {', '.join(candidate.equipment) or 'unknown'}",
            f"Focus: {', '.join(candidate.focus) or 'unknown'}",
            f"Source title: {candidate.title}",
            f"Source domain: {candidate.source_domain}",
            f"Source type: {candidate.source_type}",
        ]
    )


TEXT_PROFILES = {
    "full",
    "name_only",
    "name_equipment",
    "name_category_equipment",
    "name_category_equipment_focus",
    "no_source",
    "source_context",
}


def candidate_text_for_profile(candidate: Candidate, profile: str) -> str:
    if profile == "full":
        return candidate_text(candidate)
    if profile not in TEXT_PROFILES:
        valid = ", ".join(sorted(TEXT_PROFILES))
        raise ValueError(f"unknown text profile {profile!r}; valid profiles: {valid}")
    lines = [
        f"Exercise: {candidate.raw_name}",
        f"Canonical: {candidate.canonical_name}",
    ]
    if profile in {
        "name_category_equipment",
        "name_category_equipment_focus",
        "no_source",
        "source_context",
    }:
        lines.append(f"Category: {candidate.category}")
    if profile in {
        "name_equipment",
        "name_category_equipment",
        "name_category_equipment_focus",
        "no_source",
        "source_context",
    }:
        lines.append(f"Equipment: {', '.join(candidate.equipment) or 'unknown'}")
    if profile in {"name_category_equipment_focus", "no_source", "source_context"}:
        lines.append(f"Focus: {', '.join(candidate.focus) or 'unknown'}")
    if profile == "source_context":
        lines.extend(
            [
                f"Source title: {candidate.title}",
                f"Source domain: {candidate.source_domain}",
                f"Source type: {candidate.source_type}",
            ]
        )
    return "\n".join(lines)


def candidate_summary(candidate: Candidate) -> dict[str, Any]:
    return {
        "id": candidate.candidate_id,
        "record_index": candidate.record_index,
        "move_index": candidate.move_index,
        "raw_name": candidate.raw_name,
        "canonical_name": candidate.canonical_name,
        "normalized_key": candidate.normalized_key,
        "title": candidate.title,
        "category": candidate.category,
        "equipment": list(candidate.equipment),
        "focus": list(candidate.focus),
        "source_domain": candidate.source_domain,
        "source_url": candidate.source_url,
        "source_type": candidate.source_type,
        "collection_batch": candidate.collection_batch,
        "moves_source": candidate.moves_source,
        "duration_minutes": candidate.duration_minutes,
        "one_move_record": candidate.one_move_record,
        "exercise_source_record": candidate.exercise_source_record,
    }


def build_candidates(
    records: list[dict[str, Any]],
    *,
    batches: set[str] | None,
    exercise_sources_only: bool,
    one_move_only: bool,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for record_index, record in enumerate(records):
        if batches is not None and record.get("collection_batch") not in batches:
            continue
        exercise_source = is_exercise_source_record(record)
        if exercise_sources_only and not exercise_source:
            continue
        moves = record.get("moves") or []
        if one_move_only and len(moves) != 1:
            continue

        category_path = record.get("category_path") or []
        category = " / ".join(category_path)
        record_equipment = tuple(record.get("equipment") or [])
        record_focus = tuple(record.get("focus") or [])
        for move_index, move in enumerate(moves):
            raw_name = move_name(move)
            if not raw_name:
                continue
            canonical_name = alias_normalize(raw_name)
            if not canonical_name:
                continue
            equipment = tuple(dict.fromkeys([*record_equipment, *infer_equipment(raw_name)]))
            focus = tuple(dict.fromkeys([*record_focus, *infer_focus(raw_name, category_path)]))
            seed = json.dumps(
                {
                    "record_index": record_index,
                    "move_index": move_index,
                    "raw_name": raw_name,
                    "source_url": record.get("source_url"),
                    "title": record.get("title"),
                },
                sort_keys=True,
            )
            candidates.append(
                Candidate(
                    candidate_id=hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12],
                    record_index=record_index,
                    move_index=move_index,
                    raw_name=raw_name,
                    canonical_name=canonical_name,
                    normalized_key=slugify(canonical_name),
                    title=record.get("title") or "",
                    category=category,
                    equipment=equipment,
                    focus=focus,
                    source_domain=record.get("source_domain") or "",
                    source_url=record.get("source_url") or "",
                    source_type=record.get("source_type") or "",
                    collection_batch=record.get("collection_batch") or "",
                    moves_source=record.get("moves_source") or "",
                    duration_minutes=record.get("duration_minutes"),
                    one_move_record=len(moves) == 1,
                    exercise_source_record=exercise_source,
                )
            )
    return candidates


def int_or_default(value: Any, default: int) -> int:
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_candidates_from_pipeline(path: Path, *, accepted_only: bool = True) -> list[Candidate]:
    rows = load_records(path)
    candidates: list[Candidate] = []
    for row_index, row in enumerate(rows):
        if accepted_only and not row.get("accepted"):
            continue
        raw_name = str(row.get("span_text") or row.get("clean_name") or "").strip()
        if not raw_name:
            continue
        canonical_name = alias_normalize(str(row.get("clean_name") or raw_name))
        if not canonical_name:
            continue
        category = row.get("category") or " / ".join(row.get("category_path") or [])
        equipment = tuple(row.get("equipment") or infer_equipment(raw_name))
        focus = tuple(row.get("focus") or infer_focus(raw_name, category.split(" / ") if category else []))
        candidate_id = row.get("candidate_id")
        if not candidate_id:
            candidate_id = hashlib.sha1(
                json.dumps(
                    {
                        "row_index": row_index,
                        "source_text_id": row.get("source_text_id"),
                        "raw_name": raw_name,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:12]
        candidates.append(
            Candidate(
                candidate_id=str(candidate_id),
                record_index=int_or_default(row.get("record_index"), -1),
                move_index=int_or_default(row.get("move_index"), -1),
                raw_name=raw_name,
                canonical_name=canonical_name,
                normalized_key=slugify(canonical_name),
                title=row.get("title") or "",
                category=category,
                equipment=equipment,
                focus=focus,
                source_domain=row.get("source_domain") or "",
                source_url=row.get("source_url") or "",
                source_type=row.get("source_type") or "",
                collection_batch=row.get("collection_batch") or "",
                moves_source=row.get("moves_source") or "",
                duration_minutes=row.get("duration_minutes"),
                one_move_record=bool(row.get("one_move_record")),
                exercise_source_record=bool(row.get("exercise_source_record")),
            )
        )
    return candidates


def token_set(candidate: Candidate) -> set[str]:
    text = " ".join(
        [
            candidate.canonical_name,
            candidate.category,
            " ".join(candidate.equipment),
            " ".join(candidate.focus),
        ]
    )
    return {token for token in re.sub(r"[^a-z0-9]+", " ", text.lower()).split() if len(token) > 2}


def add_pair(
    pairs: dict[tuple[int, int], dict[str, Any]],
    left: int,
    right: int,
    reason: str,
    score: float,
) -> None:
    if left == right:
        return
    key = (min(left, right), max(left, right))
    existing = pairs.get(key)
    if existing is None:
        pairs[key] = {"left": key[0], "right": key[1], "reasons": [reason], "score": score}
        return
    if reason not in existing["reasons"]:
        existing["reasons"].append(reason)
    existing["score"] = max(existing["score"], score)


def deterministic_pairs(candidates: list[Candidate], lexical_threshold: float) -> dict[tuple[int, int], dict[str, Any]]:
    pairs: dict[tuple[int, int], dict[str, Any]] = {}
    by_key: dict[str, list[int]] = defaultdict(list)
    by_block: dict[tuple[str, str], list[int]] = defaultdict(list)
    tokens = [token_set(candidate) for candidate in candidates]

    for index, candidate in enumerate(candidates):
        by_key[candidate.normalized_key].append(index)
        equipment_key = ",".join(sorted(candidate.equipment[:3]))
        top_category = candidate.category.split(" / ", 1)[0]
        by_block[(top_category, equipment_key)].append(index)

    for group in by_key.values():
        for offset, left in enumerate(group):
            for right in group[offset + 1 :]:
                add_pair(pairs, left, right, "same_normalized_exercise", 1.0)

    for group in by_block.values():
        if len(group) < 2:
            continue
        for offset, left in enumerate(group):
            left_tokens = tokens[left]
            if not left_tokens:
                continue
            for right in group[offset + 1 :]:
                right_tokens = tokens[right]
                if not right_tokens:
                    continue
                overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
                if overlap >= lexical_threshold:
                    add_pair(pairs, left, right, "high_lexical_overlap", overlap)
    return pairs


def embedding_pairs(
    candidates: list[Candidate],
    pairs: dict[tuple[int, int], dict[str, Any]],
    *,
    model_name: str,
    threshold: float,
    top_k: int,
    batch_size: int,
    cache_dir: Path,
    text_profile: str,
) -> None:
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("Install sentence-transformers, transformers, torch, and numpy to use --use-embeddings") from exc

    texts = [candidate_text_for_profile(candidate, text_profile) for candidate in candidates]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha1(
        json.dumps(
            {
                "model": model_name,
                "text_profile": text_profile,
                "texts": [hashlib.sha1(text.encode("utf-8")).hexdigest() for text in texts],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    cache_path = cache_dir / f"exercise-embeddings-{text_profile}-{cache_key}.npy"

    if cache_path.exists():
        matrix = np.load(cache_path)
    else:
        model = SentenceTransformer(model_name, trust_remote_code=True)
        embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        matrix = np.asarray(embeddings, dtype=np.float32)
        np.save(cache_path, matrix)

    for left in range(len(candidates)):
        scores = matrix @ matrix[left]
        scores[left] = -math.inf
        if top_k < len(candidates):
            neighbors = np.argpartition(scores, -top_k)[-top_k:]
        else:
            neighbors = np.arange(len(candidates))
        for right in neighbors:
            score = float(scores[right])
            if score >= threshold:
                add_pair(pairs, left, int(right), "qwen_embedding_similarity", score)


def rerank_pairs(
    candidates: list[Candidate],
    pairs: dict[tuple[int, int], dict[str, Any]],
    *,
    model_name: str,
    threshold: float,
    batch_size: int,
    text_profile: str,
) -> None:
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise SystemExit("Install sentence-transformers, transformers, and torch to use --use-reranker") from exc

    model = CrossEncoder(
        model_name,
        prompts={"dedupe": RERANKER_INSTRUCTION},
        default_prompt_name="dedupe",
        trust_remote_code=True,
    )
    keys = list(pairs)
    model_pairs = [
        (candidate_text_for_profile(candidates[left], text_profile), candidate_text_for_profile(candidates[right], text_profile))
        for left, right in keys
    ]
    scores = model.predict(model_pairs, batch_size=batch_size, activation_fn=torch.nn.Sigmoid(), show_progress_bar=True)
    for key, score in zip(keys, scores, strict=True):
        numeric_score = float(score)
        pairs[key]["reranker_score"] = numeric_score
        if numeric_score >= threshold:
            pairs[key]["reasons"].append("qwen_reranker_match")
            pairs[key]["score"] = max(float(pairs[key]["score"]), numeric_score)


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def should_union(pair: dict[str, Any], *, embedding_cluster_threshold: float, use_reranker: bool) -> bool:
    reasons = set(pair["reasons"])
    if "same_normalized_exercise" in reasons:
        return True
    if "qwen_reranker_match" in reasons:
        return True
    if use_reranker:
        return False
    return "qwen_embedding_similarity" in reasons and float(pair["score"]) >= embedding_cluster_threshold


def quality_rank(candidate: Candidate) -> tuple[int, int, int, int, str]:
    score = 0
    if candidate.source_type == "youtube":
        score += 100
    if candidate.moves_source in {"youtube_chapters", "youtube_description"}:
        score += 30
    if candidate.collection_batch == "web_discovered_equipment_exercises_2026_05_22":
        score += 60
    if candidate.source_type == "web_library":
        score += 45
    if candidate.source_url:
        score += 5
    if candidate.equipment:
        score += 5
    if candidate.focus:
        score += 3
    return (score, len(candidate.title), len(candidate.equipment), len(candidate.focus), candidate.source_url)


def build_report(
    candidates: list[Candidate],
    pairs: dict[tuple[int, int], dict[str, Any]],
    *,
    embedding_cluster_threshold: float,
    use_reranker: bool,
) -> dict[str, Any]:
    uf = UnionFind(len(candidates))
    for pair in pairs.values():
        if should_union(pair, embedding_cluster_threshold=embedding_cluster_threshold, use_reranker=use_reranker):
            uf.union(pair["left"], pair["right"])

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(candidates)):
        grouped[uf.find(index)].append(index)

    clusters = []
    removable_record_indexes: set[int] = set()
    auto_apply_record_indexes: set[int] = set()
    for group in grouped.values():
        if len(group) < 2:
            continue
        keeper = max(group, key=lambda index: quality_rank(candidates[index]))
        group_pairs = [
            pair
            for pair in pairs.values()
            if pair["left"] in group and pair["right"] in group
        ]
        removable = []
        for index in group:
            candidate = candidates[index]
            if index == keeper:
                continue
            if candidate.one_move_record and candidate.exercise_source_record:
                removable.append(candidate.record_index)
                removable_record_indexes.add(candidate.record_index)
        normalized_keys = {candidates[index].normalized_key for index in group}
        auto_apply = len(normalized_keys) == 1
        if auto_apply:
            auto_apply_record_indexes.update(removable)
        clusters.append(
            {
                "size": len(group),
                "keeper": candidates[keeper].candidate_id,
                "keeper_record_index": candidates[keeper].record_index,
                "auto_apply": auto_apply,
                "removable_one_move_record_indexes": sorted(set(removable)),
                "records": [candidate_summary(candidates[index]) for index in group],
                "pairs": sorted(group_pairs, key=lambda item: float(item["score"]), reverse=True),
            }
        )

    clusters.sort(
        key=lambda item: (
            len(item["removable_one_move_record_indexes"]),
            item["size"],
            max(float(pair["score"]) for pair in item["pairs"]) if item["pairs"] else 0.0,
        ),
        reverse=True,
    )
    return {
        "candidate_count": len(candidates),
        "candidate_pair_count": len(pairs),
        "cluster_count": len(clusters),
        "candidates_in_clusters": sum(cluster["size"] for cluster in clusters),
        "removable_one_move_records": len(removable_record_indexes),
        "auto_apply_removable_one_move_records": len(auto_apply_record_indexes),
        "clusters": clusters,
    }


def backup_manifest(path: Path) -> Path:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = ROOT / "data" / "archive" / "backups" / f"qwen-exercise-cluster-{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    target = backup_dir / path.name
    shutil.copy2(path, target)
    return target


def apply_report(
    records: list[dict[str, Any]],
    report: dict[str, Any],
    manifest: Path,
    *,
    apply_qwen_clusters: bool,
) -> dict[str, Any]:
    remove_indexes = {
        index
        for cluster in report["clusters"]
        if cluster["auto_apply"] or apply_qwen_clusters
        for index in cluster["removable_one_move_record_indexes"]
    }
    backup_path = backup_manifest(manifest)
    retained = [record for index, record in enumerate(records) if index not in remove_indexes]
    write_manifest(manifest, retained)
    return {
        "backup": str(backup_path),
        "removed_records": len(remove_indexes),
        "retained_records": len(retained),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--input-candidates",
        type=Path,
        default=None,
        help="Read accepted Stage 1 exercise candidates instead of extracting moves from the manifest.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch", action="append", dest="batches", help="Restrict to a collection_batch; repeatable.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-workout-moves", action="store_true", help="Also cluster moves from multi-move workout records for review.")
    parser.add_argument("--include-all-source-types", action="store_true", help="Include non-exercise-library records in the candidate set.")
    parser.add_argument("--lexical-threshold", type=float, default=0.86)
    parser.add_argument("--qwen-only", action="store_true", help="Skip deterministic same-name and lexical candidate pairs.")
    parser.add_argument("--use-embeddings", action="store_true")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-text-profile", default=EMBEDDING_TEXT_PROFILE, choices=sorted(TEXT_PROFILES))
    parser.add_argument("--embedding-threshold", type=float, default=EMBEDDING_THRESHOLD)
    parser.add_argument("--embedding-cluster-threshold", type=float, default=EMBEDDING_CLUSTER_THRESHOLD)
    parser.add_argument("--embedding-top-k", type=int, default=16)
    parser.add_argument("--embedding-cache-dir", type=Path, default=DEFAULT_EMBEDDING_CACHE)
    parser.add_argument("--use-reranker", action="store_true")
    parser.add_argument("--reranker-model", default=RERANKER_MODEL)
    parser.add_argument("--reranker-text-profile", default=RERANKER_TEXT_PROFILE, choices=sorted(TEXT_PROFILES))
    parser.add_argument("--reranker-threshold", type=float, default=RERANKER_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--apply", action="store_true", help="Remove duplicate one-move exercise-source records selected by clusters.")
    parser.add_argument(
        "--apply-qwen-clusters",
        action="store_true",
        help="When applying, also remove non-keeper records from Qwen/reranker clusters whose canonical names differ.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = load_records(args.manifest)
    batches = set(args.batches) if args.batches else None
    if args.input_candidates:
        candidates = build_candidates_from_pipeline(args.input_candidates)
    else:
        candidates = build_candidates(
            records,
            batches=batches,
            exercise_sources_only=not args.include_all_source_types,
            one_move_only=not args.include_workout_moves,
        )
    if args.limit is not None:
        candidates = candidates[: args.limit]

    pairs = {} if args.qwen_only else deterministic_pairs(candidates, args.lexical_threshold)
    if args.use_embeddings:
        embedding_pairs(
            candidates,
            pairs,
            model_name=args.embedding_model,
            threshold=args.embedding_threshold,
            top_k=args.embedding_top_k,
            batch_size=args.batch_size,
            cache_dir=args.embedding_cache_dir,
            text_profile=args.embedding_text_profile,
        )
    if args.use_reranker:
        rerank_pairs(
            candidates,
            pairs,
            model_name=args.reranker_model,
            threshold=args.reranker_threshold,
            batch_size=args.batch_size,
            text_profile=args.reranker_text_profile,
        )

    report = build_report(
        candidates,
        pairs,
        embedding_cluster_threshold=args.embedding_cluster_threshold,
        use_reranker=args.use_reranker,
    )
    report["settings"] = {
        "manifest": str(args.manifest),
        "input_candidates": str(args.input_candidates) if args.input_candidates else None,
        "batches": sorted(batches) if batches else None,
        "include_workout_moves": args.include_workout_moves,
        "include_all_source_types": args.include_all_source_types,
        "qwen_only": args.qwen_only,
        "use_embeddings": args.use_embeddings,
        "embedding_model": args.embedding_model if args.use_embeddings else None,
        "embedding_text_profile": args.embedding_text_profile if args.use_embeddings else None,
        "embedding_threshold": args.embedding_threshold,
        "embedding_cluster_threshold": args.embedding_cluster_threshold,
        "embedding_top_k": args.embedding_top_k,
        "use_reranker": args.use_reranker,
        "reranker_model": args.reranker_model if args.use_reranker else None,
        "reranker_text_profile": args.reranker_text_profile if args.use_reranker else None,
        "reranker_threshold": args.reranker_threshold,
        "apply": args.apply,
        "apply_qwen_clusters": args.apply_qwen_clusters,
    }
    if args.apply:
        report["apply_result"] = apply_report(
            records,
            report,
            args.manifest,
            apply_qwen_clusters=args.apply_qwen_clusters,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {key: report[key] for key in report if key not in {"clusters"}}
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
