#!/usr/bin/env python3
"""Evaluate Stage 1 exercise candidate extraction against gold labels."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from exercise_pipeline_common import (
    DEFAULT_CANDIDATES,
    DEFAULT_EXTRACTION_EVAL,
    GOLD_EXTRACTION,
    normalize_for_match,
    read_jsonl,
    surface_clean_name,
    write_json,
)


def norm_set(values: list[str]) -> set[str]:
    return {normalize_for_match(surface_clean_name(value)) for value in values if normalize_for_match(surface_clean_name(value))}


def evaluate(gold_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        if row.get("origin") != "gold":
            continue
        if row.get("gold_split") != split:
            continue
        by_source[row["source_text_id"]].append(row)

    details = []
    tp = fp = fn = 0
    reject_total = reject_correct = 0
    for gold in [row for row in gold_rows if row.get("split") == split]:
        source_id = gold["source_text_id"]
        expected = norm_set(gold.get("expected_accept") or [])
        expected_reject = norm_set(gold.get("expected_reject") or [])
        rows = by_source.get(source_id, [])
        predicted = {normalize_for_match(row["span_text"]) for row in rows if row.get("accepted")}
        observed_rejects = {normalize_for_match(row["span_text"]): row for row in rows}

        source_tp = len(expected & predicted)
        source_fp = len(predicted - expected)
        source_fn = len(expected - predicted)
        tp += source_tp
        fp += source_fp
        fn += source_fn

        for value in expected_reject:
            reject_total += 1
            row = observed_rejects.get(value)
            if value not in predicted or (row is not None and not row.get("accepted")):
                reject_correct += 1

        details.append(
            {
                "source_text_id": source_id,
                "expected": sorted(expected),
                "predicted": sorted(predicted),
                "false_positives": sorted(predicted - expected),
                "false_negatives": sorted(expected - predicted),
                "reject_expected": sorted(expected_reject),
                "rows": [
                    {
                        "span_text": row["span_text"],
                        "confidence": row["confidence"],
                        "accepted": row["accepted"],
                    }
                    for row in rows
                ],
            }
        )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "split": split,
        "source_texts": len(details),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "reject_accuracy": round(reject_correct / reject_total, 6) if reject_total else None,
        "reject_correct": reject_correct,
        "reject_total": reject_total,
        "details": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-extraction", type=Path, default=GOLD_EXTRACTION)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXTRACTION_EVAL)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--min-f1", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate(read_jsonl(args.gold_extraction), read_jsonl(args.candidates), args.split)
    write_json(args.output, report)
    summary = {key: value for key, value in report.items() if key != "details"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.min_f1 is not None and report["f1"] < args.min_f1:
        raise SystemExit(f"F1 {report['f1']:.3f} is below required {args.min_f1:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
