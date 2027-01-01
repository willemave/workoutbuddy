#!/usr/bin/env python3
"""Build exercise metadata tags with corpus-trained multi-label models."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from build_exercise_library import display_name, slugify
from cluster_exercise_sources_qwen import alias_normalize
from exercise_pipeline_common import (
    DEFAULT_CANDIDATES,
    GOLD_METADATA,
    MODEL_VERSION,
    normalize_for_match,
    read_jsonl,
    write_jsonl,
)


MODEL_NAME = "sklearn-corpus-multilabel-tagger"
DIFFICULTY_MODEL_NAME = "qualitative-difficulty-rubric"
DIFFICULTY_LABELS = ("easy", "medium", "hard")
DEFAULT_OUTPUT = Path("data/pipeline/03_exercise_metadata.jsonl")


def normalize_equipment(values: list[str]) -> set[str]:
    labels: set[str] = set()
    for value in values or []:
        text = normalize_for_match(value)
        if not text:
            continue
        if "trx" in text or "suspension" in text:
            labels.add("trx")
        if "kettlebell" in text or text == "kb":
            labels.add("kettlebell")
        if "dumbbell" in text or text in {"db", "dumbbells"}:
            labels.add("dumbbell")
        if "barbell" in text:
            labels.add("barbell")
        if "medicine ball" in text or "med ball" in text:
            labels.add("medicine ball")
        if "slam ball" in text:
            labels.add("slam ball")
        if "battle rope" in text:
            labels.add("battle ropes")
        if "band" in text:
            labels.add("resistance band")
        if "bench" in text:
            labels.add("bench")
        if "mat" in text:
            labels.add("mat")
        if "bodyweight" in text or "no equipment" in text:
            labels.add("bodyweight")
        if any(term in text for term in ["plank", "push up", "pushup", "dead bug", "crunch"]):
            labels.add("bodyweight")
        if any(term in text for term in ["plank", "dead bug", "crunch", "floor"]):
            labels.add("mat")
    return labels


def category_labels(text: str) -> set[str]:
    value = normalize_for_match(text)
    labels: set[str] = set()
    if any(
        token in value
        for token in [
            "hiit",
            "conditioning",
            "cardio",
            "tabata",
            "circuit",
            "swing",
            "battle rope",
            "burpee",
            "jump",
            "mountain climber",
            "high knee",
        ]
    ):
        labels.add("conditioning")
    if any(
        token in value
        for token in [
            "strength",
            "weight training",
            "kettlebell",
            "dumbbell",
            "barbell",
            "trx",
            "bodyweight strength",
            "resistance",
        ]
    ):
        labels.add("strength")
    if any(token in value for token in ["mobility", "physical therapy", "rehab", "stretch"]):
        labels.add("mobility")
    return labels


def focus_labels(text: str) -> set[str]:
    value = normalize_for_match(text)
    labels: set[str] = set()
    checks = [
        ("core", ["core", "abs", "abdominal", "plank", "dead bug", "crunch", "mountain climber", "push up", "halo"]),
        (
            "upper body",
            ["upper body", "push up", "press", "row", "curl", "tricep", "shoulder", "chest", "battle rope", "halo", "y fly"],
        ),
        ("lower body", ["lower body", "squat", "lunge", "deadlift", "hinge", "glute", "hamstring", "quad", "leg", "swing"]),
        ("legs", ["legs", "leg", "squat", "lunge", "quad", "hamstring", "calf"]),
        ("glutes", ["glute", "bridge", "hip thrust"]),
        ("back", ["row", "lat", "y fly", "back extension", "pull up", "pullup"]),
        ("shoulders", ["shoulder", "lateral raise", "y fly", "halo"]),
        ("arms", ["arm", "bicep", "tricep", "curl", "hammer curl", "extension"]),
        ("chest", ["chest", "push up", "press", "fly"]),
        ("cardio", ["cardio", "hiit", "jump", "burpee", "battle rope", "conditioning", "mountain climber", "high knee"]),
        ("hinge", ["hinge", "swing", "deadlift", "rdl", "romanian deadlift"]),
        ("power", ["power", "swing", "snatch", "clean", "box jump", "broad jump", "slam"]),
    ]
    for label, terms in checks:
        if any(term in value for term in terms):
            labels.add(label)
    if "y fly" in value:
        labels.discard("chest")
    return labels


def difficulty_for_text(text: str, *, category: set[str] | None = None, focus: set[str] | None = None) -> tuple[str, float, list[str]]:
    """Qualitative easy/medium/hard exercise difficulty rubric."""
    value = normalize_for_match(text)
    category = category or set()
    focus = focus or set()
    reasons: list[str] = []
    score = 1.0

    easy_terms = [
        "breathing",
        "cat cow",
        "chin tuck",
        "dead bug",
        "heel slide",
        "jumping jack",
        "march",
        "mobility",
        "pelvic tilt",
        "rehab",
        "scapular",
        "stretch",
        "wall angel",
        "wall slide",
        "walk",
        "warm up",
        "wrist circle",
    ]
    hard_terms = [
        "battle rope",
        "box jump",
        "broad jump",
        "burpee",
        "clean",
        "devil press",
        "double under",
        "handstand",
        "jump lunge",
        "jump squat",
        "man maker",
        "mountain climber",
        "pistol",
        "pull up",
        "pullup",
        "renegade",
        "shuttle",
        "snatch",
        "sprint",
        "thruster",
        "tuck jump",
        "turkish get up",
    ]
    loaded_hard_terms = [
        "back squat",
        "barbell squat",
        "barbell deadlift",
        "front squat",
        "overhead squat",
    ]
    medium_terms = [
        "curl",
        "deadlift",
        "fly",
        "goblet squat",
        "halo",
        "kettlebell swing",
        "lunge",
        "plank",
        "press",
        "push up",
        "row",
        "romanian deadlift",
        "side plank",
        "squat",
        "swing",
    ]

    for term in easy_terms:
        if term in value:
            score -= 0.8
            reasons.append(f"easy:{term}")
            break
    for term in medium_terms:
        if term in value:
            reasons.append(f"medium:{term}")
            break
    for term in hard_terms:
        if term in value:
            score += 1.0
            reasons.append(f"hard:{term}")
            break
    for term in loaded_hard_terms:
        if term in value:
            score += 1.0
            reasons.append(f"hard:{term}")
            break
    if "mobility" in category:
        score -= 0.4
        reasons.append("easy:mobility-category")
    if "power" in focus:
        score += 0.25
        reasons.append("hard:power-focus")
    if "cardio" in focus and any(term in value for term in ["burpee", "mountain climber", "battle rope", "sprint", "jump"]):
        score += 0.25
        reasons.append("hard:high-intensity-cardio")

    if score <= 0.45:
        return "easy", 0.82, reasons or ["easy:qualitative-default"]
    if score >= 1.85:
        return "hard", 0.84, reasons or ["hard:qualitative-default"]
    return "medium", 0.76, reasons or ["medium:qualitative-default"]


def row_text(row: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"exercise: {row.get('clean_name') or row.get('span_text') or ''}",
            f"raw: {row.get('span_text') or ''}",
            f"title: {row.get('title') or ''}",
            f"category context: {row.get('category') or ''}",
            f"source type: {row.get('source_type') or ''}",
        ]
    )


def labels_for_row(row: dict[str, Any]) -> dict[str, set[str]]:
    name_context = " ".join([str(row.get("clean_name") or ""), str(row.get("span_text") or "")])
    name_equipment = normalize_equipment([name_context])
    context_equipment = normalize_equipment(row.get("equipment") or [])
    category_equipment = normalize_equipment([row.get("category") or ""])
    equipment = set(name_equipment)
    if not equipment:
        if category_equipment:
            equipment.update(category_equipment)
        elif (
            row.get("one_move_record")
            or row.get("exercise_source_record")
            or row.get("origin") == "gold"
            or len(context_equipment) <= 2
        ):
            equipment.update(context_equipment)
    focus = focus_labels(name_context)
    category = category_labels(name_context)
    if not category and focus:
        category.add("conditioning" if focus == {"cardio"} else "strength")
    if row.get("one_move_record") or row.get("exercise_source_record"):
        category.update(category_labels(row.get("category") or ""))
    return {
        "equipment": equipment,
        "category": category,
        "focus": focus,
    }


def difficulty_for_row(row: dict[str, Any]) -> tuple[str, float, list[str]]:
    labels = labels_for_row(row)
    text = " ".join(
        [
            str(row.get("clean_name") or ""),
            str(row.get("span_text") or ""),
            str(row.get("title") or ""),
            str(row.get("category") or ""),
            " ".join(row.get("equipment") or []),
            " ".join(row.get("focus") or []),
        ]
    )
    return difficulty_for_text(text, category=labels["category"], focus=labels["focus"])


def train_namespace_model(
    rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
    namespace: str,
) -> tuple[Pipeline, MultiLabelBinarizer]:
    texts: list[str] = []
    labels: list[set[str]] = []
    for row in rows:
        if row.get("origin") == "gold":
            continue
        row_labels = labels_for_row(row)[namespace]
        if not row_labels:
            continue
        texts.append(row_text(row))
        labels.append(row_labels)

    for gold in gold_rows:
        if gold.get("split") != "train":
            continue
        expected = set(gold.get(namespace) or [])
        if not expected:
            continue
        texts.append(f"exercise: {gold.get('exercise_name') or ''}")
        labels.append(expected)

    mlb = MultiLabelBinarizer()
    target = mlb.fit_transform(labels)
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
                OneVsRestClassifier(
                    LogisticRegression(
                        C=4.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=41,
                    )
                ),
            ),
        ]
    )
    model.fit(texts, target)
    return model, mlb


def predict_labels(
    model: Pipeline,
    mlb: MultiLabelBinarizer,
    text: str,
    threshold: float,
    *,
    allow_fallback: bool,
) -> tuple[set[str], dict[str, float]]:
    probabilities = model.predict_proba([text])[0]
    scores = {label: float(score) for label, score in zip(mlb.classes_, probabilities, strict=True)}
    labels = {label for label, score in scores.items() if score >= threshold}
    if allow_fallback and not labels and scores:
        labels = {max(scores, key=scores.get)}
    return labels, scores


def load_candidate_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in read_jsonl(path):
        if row.get("accepted"):
            rows[row["candidate_id"]] = row
    return rows


def canonical_for_records(records: list[dict[str, Any]]) -> str:
    counts = Counter(record.get("canonical_name") or record.get("raw_name") or "" for record in records)
    value = counts.most_common(1)[0][0] if counts else ""
    return alias_normalize(value)


def grouped_exercises(cluster_report: dict[str, Any], candidate_rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    assigned: set[str] = set()
    for index, cluster in enumerate(cluster_report.get("clusters") or []):
        records = cluster.get("records") or []
        member_ids = [record["id"] for record in records if record.get("id") in candidate_rows]
        if not member_ids:
            continue
        assigned.update(member_ids)
        canonical = canonical_for_records(records)
        groups.append(
            {
                "cluster_id": f"cluster_{index:05d}",
                "canonical_name": canonical,
                "member_ids": member_ids,
            }
        )

    for candidate_id, row in candidate_rows.items():
        if candidate_id in assigned:
            continue
        canonical = alias_normalize(row.get("clean_name") or row.get("span_text") or "")
        groups.append(
            {
                "cluster_id": f"singleton_{candidate_id}",
                "canonical_name": canonical,
                "member_ids": [candidate_id],
            }
        )
    return groups


def group_text(group: dict[str, Any], candidate_rows: dict[str, dict[str, Any]]) -> str:
    rows = [candidate_rows[candidate_id] for candidate_id in group["member_ids"] if candidate_id in candidate_rows]
    parts = [f"canonical exercise: {group['canonical_name']}"]
    for row in rows[:40]:
        parts.append(row_text(row))
    return "\n".join(parts)


def support_labels(group: dict[str, Any], candidate_rows: dict[str, dict[str, Any]], namespace: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for candidate_id in group["member_ids"]:
        row = candidate_rows.get(candidate_id)
        if not row:
            continue
        counts.update(labels_for_row(row)[namespace])
    return dict(counts)


def difficulty_for_group(
    group: dict[str, Any],
    candidate_rows: dict[str, dict[str, Any]],
    category: set[str],
    focus: set[str],
) -> dict[str, Any]:
    support: Counter[str] = Counter()
    evidence: Counter[str] = Counter()
    for candidate_id in group["member_ids"]:
        row = candidate_rows.get(candidate_id)
        if not row:
            continue
        label, _, reasons = difficulty_for_row(row)
        support[label] += 1
        evidence.update(reasons[:2])

    text_label, text_confidence, text_reasons = difficulty_for_text(
        group_text(group, candidate_rows),
        category=category,
        focus=focus,
    )
    evidence.update(text_reasons[:3])
    support_denominator = max(1, len(group["member_ids"]))
    if support:
        label, count = support.most_common(1)[0]
        support_ratio = count / support_denominator
        if support_ratio < 0.5 and text_label:
            label = text_label
    else:
        label = text_label
        support_ratio = 0.0

    confidence = max(text_confidence, 0.66 + min(0.22, support[label] / support_denominator * 0.22))
    scores = {item: 0.08 for item in DIFFICULTY_LABELS}
    scores[label] = round(confidence, 6)
    for item in DIFFICULTY_LABELS:
        if item != label and support.get(item):
            scores[item] = round(max(scores[item], support[item] / support_denominator * 0.5), 6)
    return {
        "label": label,
        "confidence": round(confidence, 6),
        "scores": scores,
        "support": dict(support),
        "evidence": dict(evidence.most_common(8)),
    }


def metadata_rows(
    groups: list[dict[str, Any]],
    candidate_rows: dict[str, dict[str, Any]],
    models: dict[str, tuple[Pipeline, MultiLabelBinarizer]],
    *,
    threshold: float,
    support_ratio: float,
) -> list[dict[str, Any]]:
    rows = []
    for group in groups:
        text = group_text(group, candidate_rows)
        namespace_labels: dict[str, set[str]] = {}
        namespace_scores: dict[str, dict[str, float]] = {}
        namespace_support: dict[str, dict[str, int]] = {}
        support_denominator = max(1, len(group["member_ids"]))
        for namespace, model_bundle in models.items():
            model, mlb = model_bundle
            support = support_labels(group, candidate_rows, namespace)
            supported = {label for label, count in support.items() if count / support_denominator >= support_ratio}
            labels, scores = predict_labels(model, mlb, text, threshold, allow_fallback=not supported)
            evidence_backed_model_labels = {label for label in labels if support.get(label, 0) > 0}
            if namespace == "category" and support.get("mobility", 0) > 0:
                evidence_backed_model_labels.add("mobility")
            namespace_labels[namespace] = (supported | evidence_backed_model_labels) if supported else labels
            namespace_scores[namespace] = {label: round(score, 6) for label, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:12]}
            namespace_support[namespace] = support

        difficulty = difficulty_for_group(
            group,
            candidate_rows,
            namespace_labels["category"],
            namespace_labels["focus"],
        )
        namespace_scores["difficulty"] = difficulty["scores"]
        namespace_support["difficulty"] = difficulty["support"]

        canonical = group["canonical_name"]
        confidence_values = [
            score
            for namespace, labels in namespace_labels.items()
            for label, score in namespace_scores[namespace].items()
            if label in labels
        ]
        confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
        rows.append(
            {
                "exercise_id": slugify(canonical),
                "cluster_id": group["cluster_id"],
                "canonical_name": canonical,
                "name": display_name(canonical),
                "equipment": sorted(namespace_labels["equipment"]),
                "category": sorted(namespace_labels["category"]),
                "focus": sorted(namespace_labels["focus"]),
                "difficulty": difficulty["label"],
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "difficulty_model_name": DIFFICULTY_MODEL_NAME,
                "difficulty_model_version": MODEL_VERSION,
                "confidence": round(confidence, 6),
                "difficulty_confidence": difficulty["confidence"],
                "member_count": len(group["member_ids"]),
                "member_ids": group["member_ids"],
                "scores": namespace_scores,
                "support": namespace_support,
                "difficulty_evidence": difficulty["evidence"],
            }
        )
    rows.sort(key=lambda row: (row["member_count"], row["canonical_name"]), reverse=True)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--clusters", type=Path, default=Path("data/pipeline/02_qwen_clusters_calibrated.json"))
    parser.add_argument("--gold-metadata", type=Path, default=GOLD_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=0.42)
    parser.add_argument("--support-ratio", type=float, default=0.34)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidate_rows = load_candidate_rows(args.input_candidates)
    train_rows = list(candidate_rows.values())
    gold_rows = read_jsonl(args.gold_metadata)
    models = {
        namespace: train_namespace_model(train_rows, gold_rows, namespace)
        for namespace in ["equipment", "category", "focus"]
    }
    cluster_report = json.loads(args.clusters.read_text(encoding="utf-8"))
    groups = grouped_exercises(cluster_report, candidate_rows)
    rows = metadata_rows(
        groups,
        candidate_rows,
        models,
        threshold=args.threshold,
        support_ratio=args.support_ratio,
    )
    write_jsonl(args.output, rows)
    summary = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "groups": len(groups),
        "rows": len(rows),
        "threshold": args.threshold,
        "support_ratio": args.support_ratio,
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
