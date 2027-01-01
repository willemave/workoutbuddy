#!/usr/bin/env python3
"""Run Qwen exercise-clustering ablations with train/test/new holdouts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cluster_exercise_sources_qwen import (
    DEFAULT_EMBEDDING_CACHE,
    DEFAULT_MANIFEST,
    RERANKER_INSTRUCTION,
    RERANKER_MODEL,
    build_candidates,
    candidate_summary,
    candidate_text,
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "import_reviews" / "qwen_exercise_ablation_report.json"
NEW_BATCH = "web_discovered_equipment_exercises_2026_05_22"
TEXT_PROFILES = {
    "full",
    "name_only",
    "name_equipment",
    "name_category_equipment",
    "name_category_equipment_focus",
    "no_source",
    "source_context",
}


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def candidate_text_for_profile(candidate: Any, profile: str) -> str:
    if profile == "full":
        return candidate_text(candidate)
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
    if profile in {"source_context"}:
        lines.extend(
            [
                f"Source title: {candidate.title}",
                f"Source domain: {candidate.source_domain}",
                f"Source type: {candidate.source_type}",
            ]
        )
    if profile not in TEXT_PROFILES:
        valid = ", ".join(sorted(TEXT_PROFILES))
        raise ValueError(f"unknown text profile {profile!r}; valid profiles: {valid}")
    return "\n".join(lines)


def key_split(keys: list[str], train_fraction: float, rng: random.Random) -> tuple[set[str], set[str]]:
    shuffled = list(keys)
    rng.shuffle(shuffled)
    split_at = int(len(shuffled) * train_fraction)
    return set(shuffled[:split_at]), set(shuffled[split_at:])


def candidate_block(candidate: Any) -> tuple[str, str]:
    top_category = candidate.category.split(" / ", 1)[0]
    equipment = ",".join(sorted(candidate.equipment[:2])) if candidate.equipment else "unknown"
    return (top_category, equipment)


def sample_positive_pairs(
    by_key: dict[str, list[int]],
    keys: set[str],
    *,
    max_pairs_per_key: int,
    rng: random.Random,
) -> list[tuple[int, int, int]]:
    pairs: list[tuple[int, int, int]] = []
    for key in sorted(keys):
        indexes = by_key[key]
        if len(indexes) < 2:
            continue
        all_pairs = list(itertools.combinations(indexes, 2))
        if len(all_pairs) > max_pairs_per_key:
            all_pairs = rng.sample(all_pairs, max_pairs_per_key)
        pairs.extend((left, right, 1) for left, right in all_pairs)
    rng.shuffle(pairs)
    return pairs


def sample_negative_pairs(
    candidates: list[Any],
    allowed_keys: set[str] | None,
    positive_count: int,
    *,
    negative_ratio: int,
    rng: random.Random,
) -> list[tuple[int, int, int]]:
    target = positive_count * negative_ratio
    if target <= 0:
        return []

    allowed_indexes = [
        index
        for index, candidate in enumerate(candidates)
        if allowed_keys is None or candidate.normalized_key in allowed_keys
    ]
    by_block: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in allowed_indexes:
        by_block[candidate_block(candidates[index])].append(index)

    pairs: set[tuple[int, int]] = set()
    attempts = 0
    while len(pairs) < target and attempts < target * 80:
        attempts += 1
        left = rng.choice(allowed_indexes)
        block = candidate_block(candidates[left])
        block_indexes = by_block.get(block) or allowed_indexes
        right = rng.choice(block_indexes)
        if left == right:
            continue
        if candidates[left].normalized_key == candidates[right].normalized_key:
            continue
        key = (min(left, right), max(left, right))
        pairs.add(key)
    return [(left, right, 0) for left, right in sorted(pairs)]


def build_holdouts(
    candidates: list[Any],
    *,
    train_fraction: float,
    max_pairs_per_key: int,
    negative_ratio: int,
    new_negative_floor: int,
    seed: int,
) -> dict[str, list[tuple[int, int, int]]]:
    rng = random.Random(seed)
    by_key: dict[str, list[int]] = defaultdict(list)
    for index, candidate in enumerate(candidates):
        by_key[candidate.normalized_key].append(index)

    positive_keys = [key for key, indexes in by_key.items() if len(indexes) >= 2]
    train_keys, test_keys = key_split(positive_keys, train_fraction, rng)
    train_pos = sample_positive_pairs(by_key, train_keys, max_pairs_per_key=max_pairs_per_key, rng=rng)
    test_pos = sample_positive_pairs(by_key, test_keys, max_pairs_per_key=max_pairs_per_key, rng=rng)
    train_neg = sample_negative_pairs(candidates, train_keys, len(train_pos), negative_ratio=negative_ratio, rng=rng)
    test_neg = sample_negative_pairs(candidates, test_keys, len(test_pos), negative_ratio=negative_ratio, rng=rng)

    new_indexes = [
        index
        for index, candidate in enumerate(candidates)
        if candidate.collection_batch == NEW_BATCH
    ]
    non_new_by_key: dict[str, list[int]] = defaultdict(list)
    non_new_indexes: list[int] = []
    for index, candidate in enumerate(candidates):
        if candidate.collection_batch == NEW_BATCH:
            continue
        non_new_indexes.append(index)
        non_new_by_key[candidate.normalized_key].append(index)

    new_pos = []
    for index in new_indexes:
        matches = non_new_by_key.get(candidates[index].normalized_key, [])
        for match in matches[:max_pairs_per_key]:
            new_pos.append((index, match, 1))

    new_target_negatives = max(len(new_pos) * negative_ratio, min(new_negative_floor, len(new_indexes) * 3))
    new_neg: set[tuple[int, int]] = set()
    by_block: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in non_new_indexes:
        by_block[candidate_block(candidates[index])].append(index)
    attempts = 0
    while len(new_neg) < new_target_negatives and attempts < new_target_negatives * 100:
        attempts += 1
        left = rng.choice(new_indexes)
        block = candidate_block(candidates[left])
        pool = by_block.get(block) or non_new_indexes
        right = rng.choice(pool)
        if candidates[left].normalized_key == candidates[right].normalized_key:
            continue
        new_neg.add((left, right))

    return {
        "train": train_pos + train_neg,
        "test": test_pos + test_neg,
        "new_exercises": new_pos + [(left, right, 0) for left, right in sorted(new_neg)],
    }


def pair_label_stats(pairs: list[tuple[int, int, int]]) -> dict[str, int]:
    positives = sum(label for _, _, label in pairs)
    negatives = len(pairs) - positives
    return {"pairs": len(pairs), "positives": positives, "negatives": negatives}


def cache_path_for(model_name: str, text_profile: str, texts: list[str], cache_dir: Path) -> Path:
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
    return cache_dir / f"ablation-embeddings-{text_profile}-{cache_key}.npy"


def load_embeddings(
    candidates: list[Any],
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    text_profile: str,
) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("Install sentence-transformers, transformers, and torch in .venv-qwen") from exc

    texts = [candidate_text_for_profile(candidate, text_profile) for candidate in candidates]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_path_for(model_name, text_profile, texts, cache_dir)
    if cache_path.exists():
        return np.load(cache_path)

    model = SentenceTransformer(model_name, trust_remote_code=True)
    embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    matrix = np.asarray(embeddings, dtype=np.float32)
    np.save(cache_path, matrix)
    return matrix


def score_pairs(matrix: np.ndarray, pairs: list[tuple[int, int, int]]) -> list[tuple[float, int]]:
    return [(float(matrix[left] @ matrix[right]), label) for left, right, label in pairs]


def metrics_at(scores: list[tuple[float, int]], threshold: float) -> dict[str, float | int]:
    tp = fp = tn = fn = 0
    for score, label in scores:
        predicted = score >= threshold
        if predicted and label:
            tp += 1
        elif predicted and not label:
            fp += 1
        elif not predicted and label:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def best_threshold(rows: list[dict[str, float | int]]) -> float:
    best = max(rows, key=lambda row: (float(row["f1"]), float(row["precision"]), float(row["recall"])))
    return float(best["threshold"])


def cluster_stats(candidates: list[Any], matrix: np.ndarray, thresholds: list[float], top_k: int) -> list[dict[str, Any]]:
    stats = []
    size = matrix.shape[0]
    for threshold in thresholds:
        parent = list(range(size))

        def find(item: int) -> int:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        edge_count = 0
        for left in range(size):
            scores = matrix @ matrix[left]
            scores[left] = -math.inf
            if top_k < size:
                neighbors = np.argpartition(scores, -top_k)[-top_k:]
            else:
                neighbors = np.arange(size)
            for right in neighbors:
                if right <= left:
                    continue
                if float(scores[right]) >= threshold:
                    edge_count += 1
                    union(left, int(right))
        clusters: dict[int, list[int]] = defaultdict(list)
        for index in range(size):
            clusters[find(index)].append(index)
        clustered_indexes = [indexes for indexes in clusters.values() if len(indexes) >= 2]
        cluster_sizes = sorted([len(indexes) for indexes in clustered_indexes], reverse=True)
        pure_cluster_count = 0
        mixed_cluster_count = 0
        largest_mixed_cluster = 0
        majority_sum = 0
        overmerged_candidates = 0
        for indexes in clustered_indexes:
            key_counts: dict[str, int] = defaultdict(int)
            for index in indexes:
                key_counts[candidates[index].normalized_key] += 1
            majority_count = max(key_counts.values())
            majority_sum += majority_count
            overmerged_candidates += len(indexes) - majority_count
            if len(key_counts) == 1:
                pure_cluster_count += 1
            else:
                mixed_cluster_count += 1
                largest_mixed_cluster = max(largest_mixed_cluster, len(indexes))
        candidates_in_clusters = sum(cluster_sizes)
        stats.append(
            {
                "threshold": threshold,
                "top_k": top_k,
                "candidate_edges": edge_count,
                "cluster_count": len(cluster_sizes),
                "candidates_in_clusters": candidates_in_clusters,
                "largest_cluster": cluster_sizes[0] if cluster_sizes else 0,
                "median_cluster": cluster_sizes[len(cluster_sizes) // 2] if cluster_sizes else 0,
                "pure_cluster_count": pure_cluster_count,
                "mixed_cluster_count": mixed_cluster_count,
                "largest_mixed_cluster": largest_mixed_cluster,
                "overmerged_candidates": overmerged_candidates,
                "weighted_cluster_purity": round(majority_sum / candidates_in_clusters, 4)
                if candidates_in_clusters
                else 0.0,
            }
        )
    return stats


def load_reranker_scores(
    candidates: list[Any],
    holdouts: dict[str, list[tuple[int, int, int]]],
    *,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    text_profile: str,
) -> dict[str, list[tuple[float, int]]]:
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise SystemExit("Install sentence-transformers, transformers, and torch in .venv-qwen") from exc

    all_pairs: list[tuple[str, int, int, int]] = []
    for split_name, pairs in holdouts.items():
        for left, right, label in pairs:
            all_pairs.append((split_name, left, right, label))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha1(
        json.dumps(
            {
                "model": model_name,
                "prompt": RERANKER_INSTRUCTION,
                "text_profile": text_profile,
                "pairs": [
                    (split, candidates[left].candidate_id, candidates[right].candidate_id, label)
                    for split, left, right, label in all_pairs
                ],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    cache_path = cache_dir / f"ablation-reranker-{cache_key}.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {
            split: [(float(score), int(label)) for score, label in values]
            for split, values in raw.items()
        }

    model = CrossEncoder(
        model_name,
        prompts={"dedupe": RERANKER_INSTRUCTION},
        default_prompt_name="dedupe",
        trust_remote_code=True,
    )
    model_pairs = [
        (candidate_text_for_profile(candidates[left], text_profile), candidate_text_for_profile(candidates[right], text_profile))
        for _, left, right, _ in all_pairs
    ]
    scores = model.predict(model_pairs, batch_size=batch_size, activation_fn=torch.nn.Sigmoid(), show_progress_bar=True)
    grouped: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for (split_name, _, _, label), score in zip(all_pairs, scores, strict=True):
        grouped[split_name].append((float(score), label))
    cache_path.write_text(json.dumps(grouped, indent=2) + "\n", encoding="utf-8")
    return grouped


def run_embedding_ablation(
    candidates: list[Any],
    holdouts: dict[str, list[tuple[int, int, int]]],
    *,
    model_name: str,
    thresholds: list[float],
    cluster_thresholds: list[float],
    cluster_top_k: int,
    cache_dir: Path,
    batch_size: int,
    text_profile: str,
) -> dict[str, Any]:
    matrix = load_embeddings(candidates, model_name, cache_dir, batch_size, text_profile)
    split_scores = {split: score_pairs(matrix, pairs) for split, pairs in holdouts.items()}
    split_metrics = {
        split: [metrics_at(scores, threshold) for threshold in thresholds]
        for split, scores in split_scores.items()
    }
    best_train = best_threshold(split_metrics["train"])
    best_by_train = {
        split: metrics_at(scores, best_train)
        for split, scores in split_scores.items()
    }
    return {
        "model": model_name,
        "text_profile": text_profile,
        "embedding_dimensions": int(matrix.shape[1]),
        "threshold_metrics": split_metrics,
        "best_train_threshold": best_train,
        "best_train_threshold_metrics": best_by_train,
        "cluster_stats": cluster_stats(candidates, matrix, cluster_thresholds, cluster_top_k),
    }


def run_reranker_ablation(
    candidates: list[Any],
    holdouts: dict[str, list[tuple[int, int, int]]],
    *,
    model_name: str,
    thresholds: list[float],
    cache_dir: Path,
    batch_size: int,
    text_profile: str,
) -> dict[str, Any]:
    split_scores = load_reranker_scores(
        candidates,
        holdouts,
        model_name=model_name,
        cache_dir=cache_dir,
        batch_size=batch_size,
        text_profile=text_profile,
    )
    split_metrics = {
        split: [metrics_at(scores, threshold) for threshold in thresholds]
        for split, scores in split_scores.items()
    }
    best_train = best_threshold(split_metrics["train"])
    return {
        "model": model_name,
        "text_profile": text_profile,
        "threshold_metrics": split_metrics,
        "best_train_threshold": best_train,
        "best_train_threshold_metrics": {
            split: metrics_at(scores, best_train)
            for split, scores in split_scores.items()
        },
    }


def combined_metrics_at(
    embedding_scores: list[tuple[float, int]],
    reranker_scores: list[tuple[float, int]],
    *,
    embedding_threshold: float,
    reranker_threshold: float,
) -> dict[str, float | int]:
    tp = fp = tn = fn = 0
    for (embedding_score, embedding_label), (reranker_score, reranker_label) in zip(
        embedding_scores,
        reranker_scores,
        strict=True,
    ):
        if embedding_label != reranker_label:
            raise ValueError("embedding/reranker score labels are not aligned")
        predicted = embedding_score >= embedding_threshold and reranker_score >= reranker_threshold
        if predicted and embedding_label:
            tp += 1
        elif predicted and not embedding_label:
            fp += 1
        elif not predicted and embedding_label:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else 0.0
    return {
        "embedding_threshold": embedding_threshold,
        "reranker_threshold": reranker_threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def run_combined_qwen_ablation(
    candidates: list[Any],
    holdouts: dict[str, list[tuple[int, int, int]]],
    *,
    embedding_model_name: str,
    reranker_model_name: str,
    embedding_thresholds: list[float],
    reranker_thresholds: list[float],
    cache_dir: Path,
    batch_size: int,
    embedding_text_profile: str,
    reranker_text_profile: str,
) -> dict[str, Any]:
    matrix = load_embeddings(candidates, embedding_model_name, cache_dir, batch_size, embedding_text_profile)
    embedding_scores = {
        split: score_pairs(matrix, pairs)
        for split, pairs in holdouts.items()
    }
    reranker_scores = load_reranker_scores(
        candidates,
        holdouts,
        model_name=reranker_model_name,
        cache_dir=cache_dir,
        batch_size=batch_size,
        text_profile=reranker_text_profile,
    )
    threshold_grid_metrics = {
        split: [
            combined_metrics_at(
                embedding_scores[split],
                reranker_scores[split],
                embedding_threshold=embedding_threshold,
                reranker_threshold=reranker_threshold,
            )
            for embedding_threshold in embedding_thresholds
            for reranker_threshold in reranker_thresholds
        ]
        for split in holdouts
    }
    best_train = max(
        threshold_grid_metrics["train"],
        key=lambda row: (float(row["f1"]), float(row["precision"]), float(row["recall"])),
    )
    best_embedding_threshold = float(best_train["embedding_threshold"])
    best_reranker_threshold = float(best_train["reranker_threshold"])
    best_by_train = {
        split: combined_metrics_at(
            embedding_scores[split],
            reranker_scores[split],
            embedding_threshold=best_embedding_threshold,
            reranker_threshold=best_reranker_threshold,
        )
        for split in holdouts
    }
    return {
        "embedding_model": embedding_model_name,
        "reranker_model": reranker_model_name,
        "text_profile": embedding_text_profile if embedding_text_profile == reranker_text_profile else None,
        "embedding_text_profile": embedding_text_profile,
        "reranker_text_profile": reranker_text_profile,
        "threshold_grid_metrics": threshold_grid_metrics,
        "best_train_embedding_threshold": best_embedding_threshold,
        "best_train_reranker_threshold": best_reranker_threshold,
        "best_train_threshold_metrics": best_by_train,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--embedding-model", action="append", dest="embedding_models", default=[])
    parser.add_argument(
        "--text-profile",
        action="append",
        dest="text_profiles",
        default=[],
        help=f"Embedding text profile; repeatable or comma-separated. Valid: {', '.join(sorted(TEXT_PROFILES))}",
    )
    parser.add_argument("--embedding-thresholds", default="0.84,0.86,0.88,0.90,0.92,0.94,0.96")
    parser.add_argument("--cluster-thresholds", default="0.90,0.92,0.94,0.96")
    parser.add_argument("--cluster-top-k", type=int, default=16)
    parser.add_argument("--use-reranker", action="store_true")
    parser.add_argument("--reranker-model", default=RERANKER_MODEL)
    parser.add_argument(
        "--reranker-text-profile",
        default=None,
        choices=sorted(TEXT_PROFILES),
        help="Text profile for reranker scoring. Defaults to the matching embedding text profile.",
    )
    parser.add_argument("--reranker-thresholds", default="0.50,0.75,0.90,0.95,0.99")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--max-pairs-per-key", type=int, default=8)
    parser.add_argument("--negative-ratio", type=int, default=3)
    parser.add_argument("--new-negative-floor", type=int, default=400)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_EMBEDDING_CACHE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = load_records(args.manifest)
    candidates = build_candidates(
        records,
        batches=None,
        exercise_sources_only=False,
        one_move_only=False,
    )
    holdouts = build_holdouts(
        candidates,
        train_fraction=args.train_fraction,
        max_pairs_per_key=args.max_pairs_per_key,
        negative_ratio=args.negative_ratio,
        new_negative_floor=args.new_negative_floor,
        seed=args.seed,
    )
    embedding_models = args.embedding_models or ["Qwen/Qwen3-Embedding-0.6B"]
    text_profiles = [
        profile
        for value in (args.text_profiles or ["full"])
        for profile in parse_str_list(value)
    ]
    unknown_profiles = sorted(set(text_profiles) - TEXT_PROFILES)
    if unknown_profiles:
        valid = ", ".join(sorted(TEXT_PROFILES))
        raise SystemExit(f"Unknown text profile(s): {', '.join(unknown_profiles)}. Valid profiles: {valid}")
    combined_text_profiles = [
        (text_profile, args.reranker_text_profile or text_profile)
        for text_profile in text_profiles
    ]
    reranker_text_profiles = sorted({reranker_profile for _, reranker_profile in combined_text_profiles})
    embedding_thresholds = parse_float_list(args.embedding_thresholds)
    cluster_thresholds = parse_float_list(args.cluster_thresholds)
    reranker_thresholds = parse_float_list(args.reranker_thresholds)

    report: dict[str, Any] = {
        "settings": {
            "manifest": str(args.manifest),
            "embedding_models": embedding_models,
            "text_profiles": text_profiles,
            "embedding_thresholds": embedding_thresholds,
            "cluster_thresholds": cluster_thresholds,
            "cluster_top_k": args.cluster_top_k,
            "use_reranker": args.use_reranker,
            "reranker_model": args.reranker_model if args.use_reranker else None,
            "reranker_text_profile": args.reranker_text_profile if args.use_reranker else None,
            "reranker_thresholds": reranker_thresholds if args.use_reranker else None,
            "train_fraction": args.train_fraction,
            "max_pairs_per_key": args.max_pairs_per_key,
            "negative_ratio": args.negative_ratio,
            "new_negative_floor": args.new_negative_floor,
            "seed": args.seed,
        },
        "corpus": {
            "records": len(records),
            "candidates": len(candidates),
            "unique_normalized_exercises": len({candidate.normalized_key for candidate in candidates}),
            "new_batch_candidates": sum(1 for candidate in candidates if candidate.collection_batch == NEW_BATCH),
        },
        "holdouts": {split: pair_label_stats(pairs) for split, pairs in holdouts.items()},
        "sample_pairs": {
            split: [
                {
                    "left": candidate_summary(candidates[left]),
                    "right": candidate_summary(candidates[right]),
                    "label": label,
                }
                for left, right, label in pairs[:10]
            ]
            for split, pairs in holdouts.items()
        },
        "embedding_ablations": [],
    }

    for model_name in embedding_models:
        for text_profile in text_profiles:
            report["embedding_ablations"].append(
                run_embedding_ablation(
                    candidates,
                    holdouts,
                    model_name=model_name,
                    thresholds=embedding_thresholds,
                    cluster_thresholds=cluster_thresholds,
                    cluster_top_k=args.cluster_top_k,
                    cache_dir=args.cache_dir,
                    batch_size=args.batch_size,
                    text_profile=text_profile,
                )
            )

    if args.use_reranker:
        report["reranker_ablations"] = [
            run_reranker_ablation(
                candidates,
                holdouts,
                model_name=args.reranker_model,
                thresholds=reranker_thresholds,
                cache_dir=args.cache_dir,
                batch_size=args.batch_size,
                text_profile=text_profile,
            )
            for text_profile in reranker_text_profiles
        ]
        if len(report["reranker_ablations"]) == 1:
            report["reranker_ablation"] = report["reranker_ablations"][0]
        report["combined_qwen_ablations"] = [
            run_combined_qwen_ablation(
                candidates,
                holdouts,
                embedding_model_name=model_name,
                reranker_model_name=args.reranker_model,
                embedding_thresholds=embedding_thresholds,
                reranker_thresholds=reranker_thresholds,
                cache_dir=args.cache_dir,
                batch_size=args.batch_size,
                embedding_text_profile=text_profile,
                reranker_text_profile=reranker_text_profile,
            )
            for model_name in embedding_models
            for text_profile, reranker_text_profile in combined_text_profiles
        ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "corpus": report["corpus"],
        "holdouts": report["holdouts"],
        "embedding_best": [
            {
                "model": ablation["model"],
                "text_profile": ablation["text_profile"],
                "best_train_threshold": ablation["best_train_threshold"],
                "metrics": ablation["best_train_threshold_metrics"],
            }
            for ablation in report["embedding_ablations"]
        ],
        "reranker_best": [
            {
                "model": ablation["model"],
                "text_profile": ablation["text_profile"],
                "best_train_threshold": ablation["best_train_threshold"],
                "metrics": ablation["best_train_threshold_metrics"],
            }
            for ablation in report.get("reranker_ablations", [])
        ],
        "combined_qwen_best": [
            {
                "embedding_model": ablation["embedding_model"],
                "reranker_model": ablation["reranker_model"],
                "embedding_text_profile": ablation["embedding_text_profile"],
                "reranker_text_profile": ablation["reranker_text_profile"],
                "best_train_embedding_threshold": ablation["best_train_embedding_threshold"],
                "best_train_reranker_threshold": ablation["best_train_reranker_threshold"],
                "metrics": ablation["best_train_threshold_metrics"],
            }
            for ablation in report.get("combined_qwen_ablations", [])
        ],
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
