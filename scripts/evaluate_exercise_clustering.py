#!/usr/bin/env python3
"""Evaluate exercise clustering against pairwise gold labels."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from cluster_exercise_sources_qwen import alias_normalize
from exercise_pipeline_common import DEFAULT_CLUSTER_REPORT, GOLD_CLUSTERS, normalize_for_match, read_jsonl, write_json


def name_keys(value: str) -> set[str]:
    keys = {
        normalize_for_match(value),
        normalize_for_match(alias_normalize(value)),
    }
    return {key for key in keys if key}


def cluster_index(report: dict[str, Any]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for cluster_number, cluster in enumerate(report.get("clusters") or []):
        cluster_id = f"cluster:{cluster_number}:{cluster.get('keeper') or ''}"
        for record in cluster.get("records") or []:
            values = [
                record.get("raw_name") or "",
                record.get("canonical_name") or "",
                record.get("normalized_key") or "",
            ]
            for value in values:
                for key in name_keys(value):
                    index[key].add(cluster_id)
    return index


def predicted_same(index: dict[str, set[str]], left: str, right: str) -> bool:
    left_clusters: set[str] = set()
    right_clusters: set[str] = set()
    for key in name_keys(left):
        left_clusters.update(index.get(key) or set())
    for key in name_keys(right):
        right_clusters.update(index.get(key) or set())
    return bool(left_clusters & right_clusters)


def evaluate(report: dict[str, Any], gold_rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    index = cluster_index(report)
    rows = [row for row in gold_rows if row.get("split") == split]
    tp = fp = fn = tn = 0
    details = []
    for row in rows:
        expected = bool(row.get("same_exercise"))
        predicted = predicted_same(index, row["left"], row["right"])
        if expected and predicted:
            tp += 1
        elif expected and not predicted:
            fn += 1
        elif not expected and predicted:
            fp += 1
        else:
            tn += 1
        details.append(
            {
                "left": row["left"],
                "right": row["right"],
                "expected": expected,
                "predicted": predicted,
            }
        )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0
    return {
        "split": split,
        "pairs": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
        "details": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=Path, default=DEFAULT_CLUSTER_REPORT)
    parser.add_argument("--gold-clusters", type=Path, default=GOLD_CLUSTERS)
    parser.add_argument("--output", type=Path, default=Path("data/pipeline/02_cluster_eval.json"))
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--min-f1", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = json.loads(args.clusters.read_text(encoding="utf-8"))
    eval_report = evaluate(report, read_jsonl(args.gold_clusters), args.split)
    write_json(args.output, eval_report)
    summary = {key: value for key, value in eval_report.items() if key != "details"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.min_f1 is not None and eval_report["f1"] < args.min_f1:
        raise SystemExit(f"F1 {eval_report['f1']:.3f} is below required {args.min_f1:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
