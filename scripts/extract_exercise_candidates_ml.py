#!/usr/bin/env python3
"""Extract exercise candidates with an ML accept/reject model."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from build_exercise_library import normalize_name
from exercise_pipeline_common import (
    DEFAULT_CANDIDATES,
    DEFAULT_EXTRACTION_DATASET,
    GOLD_EXTRACTION,
    MANIFEST,
    MODEL_VERSION,
    REVIEWED_NON_EXERCISE_EXAMPLES,
    display_name,
    is_reviewed_non_exercise_text,
    move_name,
    read_jsonl,
    record_category,
    segment_source_text,
    source_text_for_record,
    stable_id,
    surface_clean_name,
    validate_candidate_row,
    write_jsonl,
)


MODEL_NAME = "sklearn-char-tfidf-logreg"
DEFAULT_ACCEPTANCE_THRESHOLD = 0.55


def training_examples(weak_rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    structural_negatives: set[str] = {
        "Core block",
        "Strength block",
        "Conditioning block",
        "Finisher block",
        "Workout moves",
        "Round 2",
        "Rest 20 seconds",
        "Take a short break",
        "Take a quick break",
        "Subscribe for more workouts",
    }
    for row in weak_rows:
        if row.get("split") != "train":
            continue
        text = str(row.get("candidate_text") or "").strip()
        if not text:
            continue
        texts.append(text)
        labels.append(int(row.get("label") or 0))
        if row.get("label"):
            structural_negatives.add(f"{text} Exercise Source")
        for value in row.get("equipment") or []:
            if value:
                structural_negatives.add(f"Equipment: {value}")
        for value in row.get("focus") or []:
            if value:
                structural_negatives.add(f"Focus: {value}")
        if row.get("category"):
            structural_negatives.add(f"Category label: {row['category']}")

    for row in gold_rows:
        if row.get("split") != "train":
            continue
        for text in row.get("expected_accept") or []:
            cleaned = surface_clean_name(text)
            if cleaned:
                texts.append(cleaned)
                labels.append(1)
        for text in row.get("expected_reject") or []:
            cleaned = surface_clean_name(text)
            if cleaned:
                texts.append(cleaned)
                labels.append(0)
    for text in sorted(structural_negatives):
        cleaned = surface_clean_name(text)
        if cleaned:
            texts.append(cleaned)
            labels.append(0)
    for text in REVIEWED_NON_EXERCISE_EXAMPLES:
        cleaned = surface_clean_name(text)
        if cleaned:
            texts.append(cleaned)
            labels.append(0)
    return texts, labels


def train_model(texts: list[str], labels: list[int]) -> Pipeline:
    if len(set(labels)) < 2:
        raise SystemExit("training data must contain both accepted and rejected examples")
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=4.0,
                    random_state=17,
                ),
            ),
        ]
    )
    model.fit(texts, labels)
    return model


def model_score(model: Pipeline, text: str) -> float:
    proba = model.predict_proba([text])[0]
    classes = list(model.named_steps["classifier"].classes_)
    positive_index = classes.index(1)
    return float(proba[positive_index])


def clean_name_for_pipeline(span_text: str) -> str:
    normalized = normalize_name(span_text)
    return normalized or surface_clean_name(span_text).lower()


def candidate_row(
    *,
    origin: str,
    source_text_id: str,
    source_text_kind: str,
    raw_text: str,
    span_text: str,
    span_start: int,
    span_end: int,
    confidence: float,
    threshold: float,
    context: dict[str, Any],
    record_index: int | None = None,
    move_index: int | None = None,
    gold_split: str | None = None,
) -> dict[str, Any]:
    reviewed_reject = is_reviewed_non_exercise_text(span_text)
    accepted = confidence >= threshold and not reviewed_reject
    clean_name = clean_name_for_pipeline(span_text)
    row = {
        "candidate_id": stable_id(
            "cand",
            {
                "origin": origin,
                "source_text_id": source_text_id,
                "span_start": span_start,
                "span_text": span_text,
            },
        ),
        "origin": origin,
        "workout_id": context.get("workout_id"),
        "record_index": record_index,
        "move_index": move_index,
        "source_text_id": source_text_id,
        "source_text_kind": source_text_kind,
        "raw_text": raw_text,
        "span_text": span_text,
        "span_start": span_start,
        "span_end": span_end,
        "clean_name": clean_name,
        "display_name": display_name(clean_name),
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "confidence": round(confidence, 6),
        "accepted": accepted,
        "rejection_reason": None
        if accepted
        else ("reviewed_non_exercise_text" if reviewed_reject else "below_ml_acceptance_threshold"),
        "category": context.get("category") or "",
        "equipment": context.get("equipment") or [],
        "focus": context.get("focus") or [],
        "title": context.get("title") or "",
        "source_url": context.get("source_url") or "",
        "source_type": context.get("source_type") or "",
        "source_domain": context.get("source_domain") or "",
        "collection_batch": context.get("collection_batch") or "",
        "moves_source": context.get("moves_source") or "",
        "duration_minutes": context.get("duration_minutes"),
        "exercise_source_record": bool(context.get("exercise_source_record")),
        "one_move_record": bool(context.get("one_move_record")),
    }
    if gold_split:
        row["gold_split"] = gold_split
    return row


def manifest_candidates(
    records: list[dict[str, Any]],
    model: Pipeline,
    threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record_index, record in enumerate(records):
        context = source_text_for_record(record, record_index)
        for move_index, move in enumerate(record.get("moves") or []):
            raw_name = move_name(move)
            span_text = surface_clean_name(raw_name)
            if not span_text:
                continue
            confidence = model_score(model, span_text)
            rows.append(
                candidate_row(
                    origin="manifest",
                    source_text_id=f"{context['source_text_id']}:move:{move_index}",
                    source_text_kind="manifest_structured_move",
                    raw_text=raw_name,
                    span_text=span_text,
                    span_start=0,
                    span_end=len(raw_name),
                    confidence=confidence,
                    threshold=threshold,
                    context=context,
                    record_index=record_index,
                    move_index=move_index,
                )
            )
    return rows


def gold_candidates(gold_rows: list[dict[str, Any]], model: Pipeline, threshold: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in gold_rows:
        context = {
            "category": row.get("category") or "",
            "equipment": row.get("equipment") or [],
            "focus": row.get("focus") or [],
            "title": row.get("source_text_id") or "",
            "source_type": "gold",
            "source_domain": "local_eval",
        }
        raw_text = row.get("raw_text") or ""
        for span in segment_source_text(raw_text):
            span_text = span["span_text"]
            confidence = model_score(model, span_text)
            rows.append(
                candidate_row(
                    origin="gold",
                    source_text_id=row["source_text_id"],
                    source_text_kind=row.get("source_text_kind") or "gold_notes",
                    raw_text=raw_text,
                    span_text=span_text,
                    span_start=int(span["span_start"]),
                    span_end=int(span["span_end"]),
                    confidence=confidence,
                    threshold=threshold,
                    context=context,
                    gold_split=row.get("split"),
                )
            )
    return rows


def weak_dev_report(model: Pipeline, weak_rows: list[dict[str, Any]]) -> dict[str, Any]:
    dev_rows = [row for row in weak_rows if row.get("split") == "dev" and row.get("candidate_text")]
    if not dev_rows:
        return {"available": False}
    texts = [str(row["candidate_text"]) for row in dev_rows]
    labels = [int(row.get("label") or 0) for row in dev_rows]
    predictions = [int(model_score(model, text) >= 0.5) for text in texts]
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    return {
        "available": True,
        "examples": len(dev_rows),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "positive_rate": round(sum(labels) / len(labels), 6),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--training-data", type=Path, default=DEFAULT_EXTRACTION_DATASET)
    parser.add_argument("--gold-extraction", type=Path, default=GOLD_EXTRACTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--threshold", type=float, default=DEFAULT_ACCEPTANCE_THRESHOLD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weak_rows = read_jsonl(args.training_data)
    gold_rows = read_jsonl(args.gold_extraction)
    train_texts, train_labels = training_examples(weak_rows, gold_rows)
    model = train_model(train_texts, train_labels)

    records = read_jsonl(args.manifest)
    rows = manifest_candidates(records, model, args.threshold) + gold_candidates(gold_rows, model, args.threshold)
    errors = {row["candidate_id"]: validate_candidate_row(row) for row in rows}
    errors = {key: value for key, value in errors.items() if value}
    if errors:
        raise SystemExit(f"candidate schema validation failed: {json.dumps(errors, indent=2)[:2000]}")
    write_jsonl(args.output, rows)

    counts = Counter((row["origin"], row["accepted"]) for row in rows)
    summary = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "threshold": args.threshold,
        "training_examples": len(train_texts),
        "training_labels": dict(sorted(Counter(train_labels).items())),
        "weak_dev_report": weak_dev_report(model, weak_rows),
        "rows": len(rows),
        "accepted": sum(1 for row in rows if row["accepted"]),
        "rejected": sum(1 for row in rows if not row["accepted"]),
        "counts": {f"{origin}:{accepted}": count for (origin, accepted), count in sorted(counts.items())},
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
