#!/usr/bin/env python3
"""Build Stage 0 source texts and weak extraction examples.

The weak labels bootstrap the ML extractor from the current manifest. They are
kept separate from hand-labeled gold evals so the eval metrics are not just
measuring the old heuristic builder.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from build_exercise_library import is_valid_exercise, normalize_name
from exercise_pipeline_common import (
    DEFAULT_EXTRACTION_DATASET,
    DEFAULT_SOURCE_TEXTS,
    MANIFEST,
    is_reviewed_non_exercise_text,
    move_name,
    read_jsonl,
    source_text_for_record,
    split_for_key,
    stable_id,
    surface_clean_name,
    write_jsonl,
)


def build_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_texts: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    for record_index, record in enumerate(records):
        source_text = source_text_for_record(record, record_index)
        source_texts.append(source_text)
        for move_index, move in enumerate(record.get("moves") or []):
            raw_name = move_name(move)
            if not raw_name:
                continue
            span_text = surface_clean_name(raw_name)
            if not span_text:
                continue
            normalized = normalize_name(span_text)
            accepted = is_valid_exercise(span_text, normalized) and not is_reviewed_non_exercise_text(span_text)
            label_key = f"{source_text['source_text_id']}:{move_index}:{span_text}"
            examples.append(
                {
                    "example_id": stable_id("weak_ex", label_key),
                    "source_text_id": source_text["source_text_id"],
                    "source_text_kind": source_text["source_text_kind"],
                    "workout_id": source_text["workout_id"],
                    "record_index": record_index,
                    "move_index": move_index,
                    "candidate_text": span_text,
                    "raw_name": raw_name,
                    "normalized_name": normalized,
                    "accepted": accepted,
                    "label": 1 if accepted else 0,
                    "label_source": "weak_manifest_builder_v1",
                    "split": split_for_key(normalized or span_text),
                    "category": source_text["category"],
                    "equipment": source_text["equipment"],
                    "focus": source_text["focus"],
                    "source_url": source_text["source_url"],
                    "source_type": source_text["source_type"],
                    "source_domain": source_text["source_domain"],
                    "collection_batch": source_text["collection_batch"],
                    "moves_source": source_text["moves_source"],
                    "exercise_source_record": source_text["exercise_source_record"],
                    "one_move_record": source_text["one_move_record"],
                }
            )
    return source_texts, examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--source-texts", type=Path, default=DEFAULT_SOURCE_TEXTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXTRACTION_DATASET)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = read_jsonl(args.manifest)
    source_texts, examples = build_rows(records)
    write_jsonl(args.source_texts, source_texts)
    write_jsonl(args.output, examples)

    label_counts = Counter(row["label"] for row in examples)
    split_counts = Counter(row["split"] for row in examples)
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "source_texts": len(source_texts),
                "examples": len(examples),
                "positives": label_counts[1],
                "negatives": label_counts[0],
                "splits": dict(sorted(split_counts.items())),
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
