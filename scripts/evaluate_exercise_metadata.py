#!/usr/bin/env python3
"""Evaluate exercise metadata tags against gold labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from cluster_exercise_sources_qwen import alias_normalize
from exercise_pipeline_common import GOLD_METADATA, normalize_for_match, read_jsonl, write_json


DEFAULT_METADATA = Path("data/pipeline/03_exercise_metadata.jsonl")
DEFAULT_OUTPUT = Path("data/pipeline/03_metadata_eval.json")
NAMESPACES = ["equipment", "category", "focus", "difficulty"]


def key(value: str) -> str:
    return normalize_for_match(alias_normalize(value))


def index_metadata(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index = {}
    for row in rows:
        values = [row.get("canonical_name") or "", row.get("name") or ""]
        for value in values:
            if value:
                index[key(value)] = row
    return index


def score_namespace(expected: set[str], predicted: set[str]) -> dict[str, Any]:
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def label_set(value: Any) -> set[str]:
    if not value:
        return set()
    if isinstance(value, list):
        return {str(item) for item in value if str(item).strip()}
    return {str(value)}


def evaluate(gold_rows: list[dict[str, Any]], metadata_rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    index = index_metadata(metadata_rows)
    totals = {namespace: {"tp": 0, "fp": 0, "fn": 0} for namespace in NAMESPACES}
    details = []
    for gold in [row for row in gold_rows if row.get("split") == split]:
        row = index.get(key(gold["exercise_name"]))
        detail = {"exercise_name": gold["exercise_name"], "found": row is not None, "namespaces": {}}
        for namespace in NAMESPACES:
            expected = label_set(gold.get(namespace))
            predicted = label_set(row.get(namespace)) if row else set()
            score = score_namespace(expected, predicted)
            for metric in ["tp", "fp", "fn"]:
                totals[namespace][metric] += score[metric]
            detail["namespaces"][namespace] = {
                "expected": sorted(expected),
                "predicted": sorted(predicted),
                "false_positives": sorted(predicted - expected),
                "false_negatives": sorted(expected - predicted),
            }
        details.append(detail)

    namespace_scores = {}
    overall = {"tp": 0, "fp": 0, "fn": 0}
    for namespace, counts in totals.items():
        namespace_score = score_namespace(set(), set())
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        namespace_scores[namespace] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        overall["tp"] += tp
        overall["fp"] += fp
        overall["fn"] += fn

    precision = overall["tp"] / (overall["tp"] + overall["fp"]) if overall["tp"] + overall["fp"] else 0.0
    recall = overall["tp"] / (overall["tp"] + overall["fn"]) if overall["tp"] + overall["fn"] else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "split": split,
        "exercises": len(details),
        "found": sum(1 for detail in details if detail["found"]),
        "overall": {
            **overall,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        },
        "namespaces": namespace_scores,
        "details": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-metadata", type=Path, default=GOLD_METADATA)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--min-f1", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate(read_jsonl(args.gold_metadata), read_jsonl(args.metadata), args.split)
    write_json(args.output, report)
    summary = {key_: value for key_, value in report.items() if key_ != "details"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.min_f1 is not None and report["overall"]["f1"] < args.min_f1:
        raise SystemExit(f"F1 {report['overall']['f1']:.3f} is below required {args.min_f1:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
