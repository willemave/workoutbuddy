#!/usr/bin/env python3
"""Run the ML-driven exercise pipeline end to end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "canonical" / "workouts.jsonl")
    parser.add_argument("--db", type=Path, default=ROOT / ".cache" / "workoutbuddy" / "curation.sqlite")
    parser.add_argument("--data-version", required=True, help="New canonical data version to publish after all eval gates pass.")
    parser.add_argument("--reuse-qwen-report", action="store_true", help="Reuse an existing full-flow Qwen report for fast local validation.")
    parser.add_argument("--extraction-min-f1", type=float, default=0.99)
    parser.add_argument("--cluster-min-f1", type=float, default=0.99)
    parser.add_argument("--metadata-min-f1", type=float, default=0.99)
    parser.add_argument("--qwen-batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    full_qwen_report = ROOT / "data" / "pipeline" / "02_qwen_clusters_full_flow.json"
    calibrated_report = ROOT / "data" / "pipeline" / "02_qwen_clusters_calibrated.json"

    run([PYTHON, "scripts/build_exercise_extraction_dataset.py", "--manifest", str(args.manifest)])
    run([PYTHON, "scripts/extract_exercise_candidates_ml.py", "--manifest", str(args.manifest)])
    run([PYTHON, "scripts/evaluate_exercise_extraction.py", "--min-f1", str(args.extraction_min_f1)])

    if not args.reuse_qwen_report or not full_qwen_report.exists():
        run(
            [
                PYTHON,
                "scripts/cluster_exercise_sources_qwen.py",
                "--input-candidates",
                "data/pipeline/01_exercise_candidates.jsonl",
                "--output",
                str(full_qwen_report),
                "--use-embeddings",
                "--embedding-threshold",
                "0.94",
                "--embedding-cluster-threshold",
                "0.94",
                "--use-reranker",
                "--reranker-threshold",
                "0.95",
                "--batch-size",
                str(args.qwen_batch_size),
            ]
        )

    run(
        [
            PYTHON,
            "scripts/calibrate_qwen_cluster_report.py",
            "--clusters",
            str(full_qwen_report),
            "--output",
            str(calibrated_report),
            "--threshold",
            "0.82",
        ]
    )
    run(
        [
            PYTHON,
            "scripts/evaluate_exercise_clustering.py",
            "--clusters",
            str(calibrated_report),
            "--output",
            "data/pipeline/02_cluster_eval_calibrated.json",
            "--min-f1",
            str(args.cluster_min_f1),
        ]
    )
    run([PYTHON, "scripts/tag_exercise_metadata_ml.py", "--threshold", "0.65", "--support-ratio", "0.67"])
    run([PYTHON, "scripts/evaluate_exercise_metadata.py", "--min-f1", str(args.metadata_min_f1)])
    args.db.parent.mkdir(parents=True, exist_ok=True)
    run([PYTHON, "scripts/build_workout_database.py", "--manifest", str(args.manifest), "--output", str(args.db)])
    run([PYTHON, "scripts/build_exercise_library.py", "--database", str(args.db)])
    run([PYTHON, "scripts/migrate_exercise_catalog.py"])
    run([PYTHON, "scripts/version_canonical_data.py", "--version", args.data_version])
    run([PYTHON, "scripts/build_skill_database.py"])
    run([PYTHON, "scripts/validate_production_database.py"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
