#!/usr/bin/env python3
"""Train a cheap Luna-distilled exercise matcher and prepare active-learning pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from cluster_exercise_sources_qwen import (
    EMBEDDING_MODEL,
    alias_normalize,
    build_candidates_from_pipeline,
    candidate_text_for_profile,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = ROOT / "data" / "pipeline" / "01_exercise_candidates.jsonl"
DEFAULT_CLUSTERS = ROOT / "data" / "pipeline" / "02_qwen_clusters_calibrated.json"
DEFAULT_LUNA = ROOT / "data" / "pipeline" / "llm_dedupe" / "full" / "luna_consensus.jsonl"
DEFAULT_TIEBREAK = (
    ROOT / "data" / "pipeline" / "llm_dedupe" / "aggressive-tiebreak" / "tiebreak_results.jsonl"
)
DEFAULT_GAPS = ROOT / "data" / "pipeline" / "llm_dedupe" / "singleton-gap" / "results.jsonl"
DEFAULT_RECORD_LABELS = ROOT / "data" / "pipeline" / "llm_dedupe" / "full" / "luna_record_labels.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "pipeline" / "llm_dedupe" / "student-v1"
DEFAULT_CACHE_DIR = ROOT / "data" / "qwen_embedding_cache"

FAMILY_RELATIONSHIPS = {
    "exact_alias",
    "same_family_variant",
    "left_contains_right",
    "right_contains_left",
}
EXPLICIT_EQUIPMENT = {
    "barbell",
    "dumbbell",
    "kettlebell",
    "band",
    "cable",
    "trx",
    "machine",
    "medicine ball",
    "slam ball",
    "bosu",
    "bench",
    "chair",
}
SIDE_TOKENS = {"left", "right", "bilateral", "alternating"}
STANCE_TOKENS = {"split", "staggered", "b stance", "sumo", "narrow", "wide", "single leg"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def normalized_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", alias_normalize(value))


def ngrams(value: str, size: int = 3) -> set[str]:
    compact = f"  {' '.join(normalized_tokens(value))}  "
    return {compact[index : index + size] for index in range(max(0, len(compact) - size + 1))}


def named_markers(value: str, markers: set[str]) -> set[str]:
    normalized = f" {' '.join(normalized_tokens(value))} "
    return {marker for marker in markers if f" {marker} " in normalized}


def feature_vector(left_name: str, right_name: str, cosine: float) -> list[float]:
    left_norm = " ".join(normalized_tokens(left_name))
    right_norm = " ".join(normalized_tokens(right_name))
    left_tokens = set(left_norm.split())
    right_tokens = set(right_norm.split())
    token_union = left_tokens | right_tokens
    char_left = ngrams(left_name)
    char_right = ngrams(right_name)
    char_union = char_left | char_right
    min_tokens = min(len(left_tokens), len(right_tokens)) or 1
    equipment_left = named_markers(left_name, EXPLICIT_EQUIPMENT)
    equipment_right = named_markers(right_name, EXPLICIT_EQUIPMENT)
    side_left = named_markers(left_name, SIDE_TOKENS)
    side_right = named_markers(right_name, SIDE_TOKENS)
    stance_left = named_markers(left_name, STANCE_TOKENS)
    stance_right = named_markers(right_name, STANCE_TOKENS)
    left_numbers = set(re.findall(r"\d+", left_norm))
    right_numbers = set(re.findall(r"\d+", right_norm))
    return [
        cosine,
        SequenceMatcher(None, left_norm, right_norm).ratio(),
        len(left_tokens & right_tokens) / len(token_union) if token_union else 1.0,
        len(left_tokens & right_tokens) / min_tokens,
        len(char_left & char_right) / len(char_union) if char_union else 1.0,
        min(len(left_norm), len(right_norm)) / max(len(left_norm), len(right_norm), 1),
        float(left_norm == right_norm),
        float(bool(left_norm) and (left_norm in right_norm or right_norm in left_norm)),
        float(equipment_left == equipment_right),
        float(bool(equipment_left ^ equipment_right)),
        float(side_left == side_right),
        float(bool(side_left ^ side_right)),
        float(stance_left == stance_right),
        float(bool(stance_left ^ stance_right)),
        float(left_numbers == right_numbers),
        float(bool(left_numbers ^ right_numbers)),
        float(any(token in f" {left_norm} " for token in (" to ", " with ", " and ", " + "))),
        float(any(token in f" {right_norm} " for token in (" to ", " with ", " and ", " + "))),
        float(len(left_tokens)),
        float(len(right_tokens)),
    ]


def embedding_cache_path(candidates: list[Any], cache_dir: Path) -> Path:
    texts = [candidate_text_for_profile(candidate, "name_only") for candidate in candidates]
    key = hashlib.sha1(
        json.dumps(
            {
                "model": EMBEDDING_MODEL,
                "text_profile": "name_only",
                "texts": [hashlib.sha1(text.encode("utf-8")).hexdigest() for text in texts],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return cache_dir / f"exercise-embeddings-name_only-{key}.npy"


def candidate_names(candidates: list[Any]) -> list[str]:
    return [str(candidate.raw_name) for candidate in candidates]


def pair_key(left_id: str, right_id: str) -> tuple[str, str]:
    return tuple(sorted((left_id, right_id)))  # type: ignore[return-value]


def load_teacher_rows(paths: list[Path], id_to_index: dict[str, int]) -> list[dict[str, Any]]:
    labels: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            left_id = str(row.get("left_candidate_id") or "")
            right_id = str(row.get("right_candidate_id") or "")
            if left_id not in id_to_index or right_id not in id_to_index or left_id == right_id:
                continue
            relationship = str(row.get("relationship") or row.get("canonical_relationship") or "")
            if not relationship and isinstance(row.get("merge"), bool):
                relationship = "exact_alias" if row["merge"] else "not_exact"
            if relationship in {"disagreement", "unsure", ""}:
                continue
            labels[pair_key(left_id, right_id)] = {
                "left_candidate_id": left_id,
                "right_candidate_id": right_id,
                "relationship": relationship,
                "source": str(path),
            }
    return list(labels.values())


def candidate_partition(candidate_id: str) -> int:
    return int(hashlib.sha1(candidate_id.encode("utf-8")).hexdigest()[:8], 16) % 5


def metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", zero_division=0
    )
    return {
        "pairs": len(y_true),
        "positives": int(y_true.sum()),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 6),
    }


def precision_threshold(y_true: np.ndarray, probabilities: np.ndarray, target: float) -> float:
    for threshold in np.linspace(0.5, 0.999, 500):
        predicted = probabilities >= threshold
        positives = int(predicted.sum())
        if positives and float(y_true[predicted].mean()) >= target:
            return float(threshold)
    return 0.999


def build_training_matrix(
    teacher_rows: list[dict[str, Any]], candidates: list[Any], embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    id_to_index = {candidate.candidate_id: index for index, candidate in enumerate(candidates)}
    names = candidate_names(candidates)
    features = []
    exact = []
    family = []
    partitions = []
    for row in teacher_rows:
        left = id_to_index[row["left_candidate_id"]]
        right = id_to_index[row["right_candidate_id"]]
        cosine = float(embeddings[left] @ embeddings[right])
        features.append(feature_vector(names[left], names[right], cosine))
        relationship = row["relationship"]
        exact.append(relationship == "exact_alias")
        family.append(-1 if relationship == "not_exact" else int(relationship in FAMILY_RELATIONSHIPS))
        partitions.append((candidate_partition(row["left_candidate_id"]), candidate_partition(row["right_candidate_id"])))
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(exact, dtype=np.int8),
        np.asarray(family, dtype=np.int8),
        np.asarray(partitions, dtype=np.int8),
    )


def train_models(args: argparse.Namespace) -> dict[str, Any]:
    candidates = build_candidates_from_pipeline(args.candidates)
    embeddings_path = embedding_cache_path(candidates, args.cache_dir)
    if not embeddings_path.exists():
        raise SystemExit(f"Qwen embedding cache not found: {embeddings_path}")
    embeddings = np.load(embeddings_path)
    id_to_index = {candidate.candidate_id: index for index, candidate in enumerate(candidates)}
    teacher_rows = load_teacher_rows(args.teacher_labels, id_to_index)
    x, y_exact, y_family, partitions = build_training_matrix(teacher_rows, candidates, embeddings)
    base_train_mask = np.all(partitions != 0, axis=1)
    base_test_mask = np.all(partitions == 0, axis=1)
    if int(base_test_mask.sum()) < 100:
        raise SystemExit("candidate-disjoint validation split is unexpectedly small")

    models: dict[str, HistGradientBoostingClassifier] = {}
    report: dict[str, Any] = {
        "teacher_pairs": len(teacher_rows),
        "training_pairs": int(base_train_mask.sum()),
        "candidate_disjoint_validation_pairs": int(base_test_mask.sum()),
        "embedding_cache": str(embeddings_path),
        "labels": {},
    }
    for label, target in (("exact", y_exact), ("family", y_family)):
        known_mask = target >= 0
        train_mask = base_train_mask & known_mask
        test_mask = base_test_mask & known_mask
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=240,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            l2_regularization=2.0,
            random_state=args.seed,
            class_weight="balanced",
        )
        model.fit(x[train_mask], target[train_mask])
        probabilities = model.predict_proba(x[test_mask])[:, 1]
        threshold = precision_threshold(target[test_mask], probabilities, args.target_precision)
        report["labels"][label] = {
            "at_0_5": metrics(target[test_mask], probabilities),
            "precision_target": args.target_precision,
            "precision_threshold": round(threshold, 6),
            "at_precision_threshold": metrics(target[test_mask], probabilities, threshold),
        }
        models[label] = model

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "student_models.pkl").open("wb") as handle:
        pickle.dump({"models": models, "report": report}, handle)
    write_json(args.output_dir / "training_report.json", report)
    write_jsonl(args.output_dir / "teacher_labels.jsonl", teacher_rows)
    return {"candidates": candidates, "embeddings": embeddings, "models": models, "report": report}


def identity_groups(candidates: list[Any], cluster_path: Path) -> tuple[list[list[int]], dict[int, int]]:
    id_to_index = {candidate.candidate_id: index for index, candidate in enumerate(candidates)}
    groups = []
    assigned: set[int] = set()
    for cluster in read_json(cluster_path).get("clusters") or []:
        indexes = sorted(
            id_to_index[record["id"]]
            for record in cluster.get("records") or []
            if record.get("id") in id_to_index
        )
        if indexes:
            groups.append(indexes)
            assigned.update(indexes)
    groups.extend([[index] for index in range(len(candidates)) if index not in assigned])
    group_by_index = {index: group_index for group_index, group in enumerate(groups) for index in group}
    return groups, group_by_index


def representative_index(group: list[int], names: list[str]) -> int:
    return min(group, key=lambda index: (len(alias_normalize(names[index])), alias_normalize(names[index]), index))


def broader_pairs(
    candidates: list[Any],
    embeddings: np.ndarray,
    groups: list[list[int]],
    top_k: int,
    minimum_cosine: float,
) -> list[tuple[int, int, float]]:
    names = candidate_names(candidates)
    representatives = [representative_index(group, names) for group in groups]
    centroids = np.asarray([embeddings[group].mean(axis=0) for group in groups], dtype=np.float32)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9)
    found: dict[tuple[int, int], float] = {}
    for start in range(0, len(groups), 128):
        scores = centroids[start : start + 128] @ centroids.T
        for offset, row in enumerate(scores):
            anchor_group = start + offset
            row[anchor_group] = -math.inf
            count = min(top_k, len(row) - 1)
            neighbors = np.argpartition(row, -count)[-count:]
            for candidate_group in neighbors:
                score = float(row[candidate_group])
                if score < minimum_cosine:
                    continue
                left, right = sorted((representatives[anchor_group], representatives[int(candidate_group)]))
                found[(left, right)] = max(found.get((left, right), -1.0), score)
    return [(left, right, score) for (left, right), score in sorted(found.items())]


def select_active_learning_pairs(args: argparse.Namespace, trained: dict[str, Any]) -> dict[str, Any]:
    candidates = trained["candidates"]
    embeddings = trained["embeddings"]
    models = trained["models"]
    groups, _ = identity_groups(candidates, args.clusters)
    names = candidate_names(candidates)
    exercise_kinds = {"atomic_exercise", "compound_exercise"}
    known_kinds = {
        str(row["candidate_id"]): str(row.get("kind") or "")
        for row in read_jsonl(args.record_labels)
    }
    teacher_keys = {
        pair_key(row["left_candidate_id"], row["right_candidate_id"])
        for row in read_jsonl(args.output_dir / "teacher_labels.jsonl")
    }
    proposed = broader_pairs(candidates, embeddings, groups, args.top_k, args.minimum_cosine)
    unreviewed = []
    feature_rows = []
    for left, right, cosine in proposed:
        if known_kinds.get(candidates[left].candidate_id, "atomic_exercise") not in exercise_kinds:
            continue
        if known_kinds.get(candidates[right].candidate_id, "atomic_exercise") not in exercise_kinds:
            continue
        key = pair_key(candidates[left].candidate_id, candidates[right].candidate_id)
        if key in teacher_keys:
            continue
        unreviewed.append((left, right, cosine))
        feature_rows.append(feature_vector(names[left], names[right], cosine))
    score_matrix = np.asarray(feature_rows, dtype=np.float32)
    exact_probabilities = models["exact"].predict_proba(score_matrix)[:, 1]
    family_probabilities = models["family"].predict_proba(score_matrix)[:, 1]
    scored = []
    for (left, right, cosine), exact_probability, family_probability in zip(
        unreviewed, exact_probabilities, family_probabilities, strict=True
    ):
        scored.append(
            {
                "left": left,
                "right": right,
                "left_candidate_id": candidates[left].candidate_id,
                "right_candidate_id": candidates[right].candidate_id,
                "left_name": names[left],
                "right_name": names[right],
                "cosine": round(cosine, 6),
                "exact_probability": round(exact_probability, 6),
                "family_probability": round(family_probability, 6),
            }
        )

    high_exact = sorted(
        (row for row in scored if row["exact_probability"] >= args.high_exact_probability),
        key=lambda row: (row["exact_probability"], row["cosine"]),
        reverse=True,
    )[: args.max_high_exact]
    uncertain = sorted(
        (
            row
            for row in scored
            if args.uncertain_low <= row["exact_probability"] <= args.uncertain_high
        ),
        key=lambda row: abs(row["exact_probability"] - 0.5),
    )[: args.max_uncertain]
    family = sorted(
        (
            row
            for row in scored
            if row["family_probability"] >= args.high_family_probability
            and row["exact_probability"] < args.high_exact_probability
        ),
        key=lambda row: (row["exact_probability"], row["cosine"], row["family_probability"]),
        reverse=True,
    )[: args.max_family]
    selected_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for bucket, rows in (("high_exact", high_exact), ("uncertain_exact", uncertain), ("high_family", family)):
        for row in rows:
            key = (row["left"], row["right"])
            selected_by_key.setdefault(key, {**row, "selection_reasons": []})["selection_reasons"].append(bucket)
    selected = sorted(selected_by_key.values(), key=lambda row: (row["left"], row["right"]))
    pair_report = {
        "candidate_count": len(candidates),
        "candidate_pair_count": len(selected),
        "cluster_count": 1 if selected else 0,
        "candidates_in_clusters": 0,
        "clusters": [{"pairs": [{"left": row["left"], "right": row["right"]} for row in selected]}] if selected else [],
        "settings": {
            "kind": "luna_distilled_active_learning",
            "top_k": args.top_k,
            "minimum_cosine": args.minimum_cosine,
        },
    }
    write_json(args.output_dir / "active_learning_pair_report.json", pair_report)
    write_jsonl(args.output_dir / "active_learning_candidates.jsonl", selected)
    summary = {
        "identity_groups": len(groups),
        "broader_unreviewed_pairs": len(scored),
        "selected_pairs": len(selected),
        "selection_counts_before_overlap": {
            "high_exact": len(high_exact),
            "uncertain_exact": len(uncertain),
            "high_family": len(family),
        },
        "pair_report": str(args.output_dir / "active_learning_pair_report.json"),
    }
    write_json(args.output_dir / "active_learning_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--clusters", type=Path, default=DEFAULT_CLUSTERS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--teacher-labels",
        type=Path,
        nargs="+",
        default=[DEFAULT_LUNA, DEFAULT_TIEBREAK, DEFAULT_GAPS],
    )
    parser.add_argument("--record-labels", type=Path, default=DEFAULT_RECORD_LABELS)
    parser.add_argument("--target-precision", type=float, default=0.99)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--minimum-cosine", type=float, default=0.80)
    parser.add_argument("--high-exact-probability", type=float, default=0.80)
    parser.add_argument("--uncertain-low", type=float, default=0.30)
    parser.add_argument("--uncertain-high", type=float, default=0.70)
    parser.add_argument("--high-family-probability", type=float, default=0.80)
    parser.add_argument("--max-high-exact", type=int, default=2500)
    parser.add_argument("--max-uncertain", type=int, default=1200)
    parser.add_argument("--max-family", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=260802)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trained = train_models(args)
    active_learning = select_active_learning_pairs(args, trained)
    print(json.dumps({"training": trained["report"], "active_learning": active_learning}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
