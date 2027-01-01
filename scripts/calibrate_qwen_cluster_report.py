#!/usr/bin/env python3
"""Calibrate Qwen reranker pairs before forming final exercise clusters."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cluster_exercise_sources_qwen import build_candidates_from_pipeline, build_report, candidate_summary, token_set
from exercise_pipeline_common import (
    DEFAULT_CANDIDATES,
    GOLD_CLUSTERS,
    MODEL_VERSION,
    normalize_for_match,
    read_jsonl,
)


MODEL_NAME = "sklearn-pair-calibrator"
DEFAULT_THRESHOLD = 0.82
LOW_INFORMATION_NAMES = {
    "press",
    "row",
    "curl",
    "extension",
    "raise",
    "fly",
    "squat",
    "lunge",
    "plank",
    "bridge",
    "triceps",
    "biceps",
}
BODY_REGION_TOKENS = {
    "chest",
    "shoulder",
    "shoulders",
    "triceps",
    "biceps",
    "back",
    "glute",
    "glutes",
    "quad",
    "quads",
    "hamstring",
    "hamstrings",
    "calf",
    "calves",
    "core",
    "abs",
}
LOW_INFORMATION_PHRASES = {
    "burpee",
    "dumbbell swing",
    "jumping jack",
    "kettlebell swing",
    "mountain climber",
    "plank",
    "push up",
    "pull up",
    "romanian deadlift",
    "sit up",
    "squat",
}
WEAK_SHARED_NAME_TOKENS = {
    "alternate",
    "alternating",
    "arm",
    "arms",
    "down",
    "high",
    "hold",
    "iso",
    "leg",
    "legs",
    "left",
    "low",
    "modified",
    "right",
    "side",
    "single",
    "the",
    "toe",
    "toes",
    "up",
    "with",
}


def pair_text(left: Any, right: Any) -> str:
    left_tokens = token_set(left)
    right_tokens = token_set(right)
    left_only = " ".join(sorted(left_tokens - right_tokens))
    right_only = " ".join(sorted(right_tokens - left_tokens))
    shared = " ".join(sorted(left_tokens & right_tokens))
    return "\n".join(
        [
            f"left exercise: {left.canonical_name}",
            f"right exercise: {right.canonical_name}",
            f"left raw: {left.raw_name}",
            f"right raw: {right.raw_name}",
            f"shared tokens: {shared}",
            f"left only tokens: {left_only}",
            f"right only tokens: {right_only}",
            f"left equipment: {', '.join(left.equipment)}",
            f"right equipment: {', '.join(right.equipment)}",
            f"left focus: {', '.join(left.focus)}",
            f"right focus: {', '.join(right.focus)}",
        ]
    )


def synthetic_candidate(name: str) -> Any:
    class SyntheticCandidate:
        raw_name = name
        canonical_name = normalize_for_match(name)
        category = ""
        equipment: tuple[str, ...] = ()
        focus: tuple[str, ...] = ()

    return SyntheticCandidate()


def collect_report_pairs(report: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    pairs: dict[tuple[int, int], dict[str, Any]] = {}
    for cluster in report.get("clusters") or []:
        for pair in cluster.get("pairs") or []:
            key = (min(int(pair["left"]), int(pair["right"])), max(int(pair["left"]), int(pair["right"])))
            pairs[key] = pair
    return pairs


def add_current_same_normalized_pairs(candidates: list[Any], pairs: dict[tuple[int, int], dict[str, Any]]) -> None:
    by_key: dict[str, list[int]] = defaultdict(list)
    for index, candidate in enumerate(candidates):
        by_key[candidate.normalized_key].append(index)
    for group in by_key.values():
        for offset, left in enumerate(group):
            for right in group[offset + 1 :]:
                key = (left, right)
                pair = pairs.setdefault(key, {"left": left, "right": right, "reasons": [], "score": 1.0})
                if "same_normalized_exercise" not in pair["reasons"]:
                    pair["reasons"].append("same_normalized_exercise")
                pair["score"] = max(float(pair.get("score") or 0.0), 1.0)


def name_tokens(candidate: Any) -> set[str]:
    return {token for token in normalize_for_match(candidate.canonical_name).split() if token}


def is_low_information_name(candidate: Any) -> bool:
    name = normalize_for_match(candidate.canonical_name)
    if name in LOW_INFORMATION_PHRASES:
        return True
    tokens = name_tokens(candidate)
    return bool(tokens) and tokens <= LOW_INFORMATION_NAMES


def body_region_tokens(candidate: Any) -> set[str]:
    return name_tokens(candidate) & BODY_REGION_TOKENS


def high_risk_bridge_pair(left: Any, right: Any) -> str | None:
    if left.normalized_key == right.normalized_key:
        return None
    left_tokens = name_tokens(left)
    right_tokens = name_tokens(right)
    shared_tokens = left_tokens & right_tokens
    informative_shared_tokens = shared_tokens - WEAK_SHARED_NAME_TOKENS
    if not informative_shared_tokens:
        return "no_shared_informative_name_tokens"
    if left_tokens < right_tokens or right_tokens < left_tokens:
        return "base_name_with_modifiers"
    if is_low_information_name(left) or is_low_information_name(right):
        return "low_information_name_bridge"
    left_regions = body_region_tokens(left)
    right_regions = body_region_tokens(right)
    if left_regions and right_regions and left_regions.isdisjoint(right_regions):
        return "conflicting_body_region_tokens"
    return None


def sampled_weak_training_pairs(
    candidates: list[Any],
    report_pairs: dict[tuple[int, int], dict[str, Any]],
    *,
    max_positive: int,
    max_negative: int,
    seed: int,
) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    positive: list[tuple[int, int]] = []
    negative: list[tuple[int, int]] = []
    for left, right in report_pairs:
        if candidates[left].normalized_key == candidates[right].normalized_key:
            positive.append((left, right))
        else:
            negative.append((left, right))

    if len(positive) > max_positive:
        positive = rng.sample(positive, max_positive)
    if len(negative) > max_negative:
        negative = rng.sample(negative, max_negative)

    texts = [pair_text(candidates[left], candidates[right]) for left, right in positive + negative]
    labels = [1] * len(positive) + [0] * len(negative)
    return texts, labels


def add_gold_training(texts: list[str], labels: list[int], gold_rows: list[dict[str, Any]]) -> None:
    for row in gold_rows:
        if row.get("split") == "test":
            continue
        left = synthetic_candidate(row["left"])
        right = synthetic_candidate(row["right"])
        texts.append(pair_text(left, right))
        labels.append(1 if row.get("same_exercise") else 0)


def train_model(texts: list[str], labels: list[int]) -> Pipeline:
    if len(set(labels)) < 2:
        raise SystemExit("pair calibrator needs positive and negative training examples")
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    lowercase=True,
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=4.0,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=29,
                ),
            ),
        ]
    )
    model.fit(texts, labels)
    return model


def score_pair(model: Pipeline, left: Any, right: Any) -> float:
    classes = list(model.named_steps["classifier"].classes_)
    positive_index = classes.index(1)
    return float(model.predict_proba([pair_text(left, right)])[0][positive_index])


def calibrate_pairs(
    candidates: list[Any],
    report_pairs: dict[tuple[int, int], dict[str, Any]],
    model: Pipeline,
    *,
    threshold: float,
) -> tuple[dict[tuple[int, int], dict[str, Any]], list[dict[str, Any]]]:
    kept: dict[tuple[int, int], dict[str, Any]] = {}
    dropped: list[dict[str, Any]] = []
    for key, pair in report_pairs.items():
        left, right = key
        reasons = set(pair.get("reasons") or [])
        same_normalized = candidates[left].normalized_key == candidates[right].normalized_key
        probability = score_pair(model, candidates[left], candidates[right])
        calibrated_pair = dict(pair)
        calibrated_pair["pair_calibrator_score"] = round(probability, 6)

        if same_normalized:
            calibrated_pair.setdefault("reasons", [])
            if "pair_calibrator_same_normalized" not in calibrated_pair["reasons"]:
                calibrated_pair["reasons"].append("pair_calibrator_same_normalized")
            kept[key] = calibrated_pair
            continue
        risk_reason = high_risk_bridge_pair(candidates[left], candidates[right])
        if risk_reason:
            dropped.append(
                {
                    "left": candidate_summary(candidates[left]),
                    "right": candidate_summary(candidates[right]),
                    "reasons": sorted([*reasons, risk_reason]),
                    "score": pair.get("score"),
                    "reranker_score": pair.get("reranker_score"),
                    "pair_calibrator_score": round(probability, 6),
                }
            )
            continue
        if "qwen_reranker_match" in reasons and probability >= threshold:
            calibrated_pair.setdefault("reasons", [])
            calibrated_pair["reasons"].append("pair_calibrator_match")
            kept[key] = calibrated_pair
            continue

        if "qwen_reranker_match" in reasons or "qwen_embedding_similarity" in reasons:
            dropped.append(
                {
                    "left": candidate_summary(candidates[left]),
                    "right": candidate_summary(candidates[right]),
                    "reasons": sorted(reasons),
                    "score": pair.get("score"),
                    "reranker_score": pair.get("reranker_score"),
                    "pair_calibrator_score": round(probability, 6),
                }
            )
    return kept, dropped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--clusters", type=Path, default=Path("data/pipeline/02_qwen_clusters_full_flow.json"))
    parser.add_argument("--gold-clusters", type=Path, default=GOLD_CLUSTERS)
    parser.add_argument("--output", type=Path, default=Path("data/pipeline/02_qwen_clusters_calibrated.json"))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-positive", type=int, default=5000)
    parser.add_argument("--max-negative", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=29)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = build_candidates_from_pipeline(args.input_candidates)
    source_report = json.loads(args.clusters.read_text(encoding="utf-8"))
    report_pairs = collect_report_pairs(source_report)
    add_current_same_normalized_pairs(candidates, report_pairs)
    texts, labels = sampled_weak_training_pairs(
        candidates,
        report_pairs,
        max_positive=args.max_positive,
        max_negative=args.max_negative,
        seed=args.seed,
    )
    add_gold_training(texts, labels, read_jsonl(args.gold_clusters))
    model = train_model(texts, labels)
    kept_pairs, dropped_pairs = calibrate_pairs(candidates, report_pairs, model, threshold=args.threshold)
    calibrated_report = build_report(
        candidates,
        kept_pairs,
        embedding_cluster_threshold=source_report.get("settings", {}).get("embedding_cluster_threshold", 0.94),
        use_reranker=True,
    )
    calibrated_report["settings"] = {
        **(source_report.get("settings") or {}),
        "source_clusters": str(args.clusters),
        "pair_calibrator_model": MODEL_NAME,
        "pair_calibrator_version": MODEL_VERSION,
        "pair_calibrator_threshold": args.threshold,
        "pair_calibrator_training_examples": len(texts),
        "pair_calibrator_training_labels": dict(sorted(Counter(labels).items())),
        "pair_calibrator_report_pairs": len(report_pairs),
        "pair_calibrator_kept_pairs": len(kept_pairs),
        "pair_calibrator_dropped_pairs": len(dropped_pairs),
    }
    calibrated_report["dropped_pair_samples"] = dropped_pairs[:200]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calibrated_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {key: value for key, value in calibrated_report.items() if key not in {"clusters", "dropped_pair_samples"}}
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
