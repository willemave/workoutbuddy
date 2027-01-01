#!/usr/bin/env python3
"""Run a PR-AUC sweep for the exercise dedupe scoring flow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from ablate_exercise_clustering import build_holdouts, pair_label_stats
from cluster_exercise_sources_qwen import (
    DEFAULT_EMBEDDING_CACHE,
    DEFAULT_INPUT_CANDIDATES,
    EMBEDDING_MODEL,
    EMBEDDING_TEXT_PROFILE,
    RERANKER_INSTRUCTION,
    RERANKER_MODEL,
    RERANKER_TEXT_PROFILE,
    build_candidates_from_pipeline,
    candidate_text_for_profile,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_JSON = ROOT / "data" / "import_reviews" / "qwen_prauc_sweep.json"
DEFAULT_OUTPUT_CSV = ROOT / "data" / "import_reviews" / "qwen_prauc_sweep.csv"
DEFAULT_OUTPUT_SVG = ROOT / "data" / "import_reviews" / "qwen_prauc_sweep.svg"
DEFAULT_THRESHOLDS = [round(index / 200, 3) for index in range(201)]
DEFAULT_EMBEDDING_GATES = [round(value, 3) for value in np.arange(0.84, 0.985, 0.005)]


def cache_key(payload: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def embedding_cache_path(candidates: list[Any], model_name: str, text_profile: str, cache_dir: Path) -> Path:
    texts = [candidate_text_for_profile(candidate, text_profile) for candidate in candidates]
    key = cache_key(
        {
            "model": model_name,
            "text_profile": text_profile,
            "texts": [hashlib.sha1(text.encode("utf-8")).hexdigest() for text in texts],
        }
    )
    return cache_dir / f"exercise-embeddings-{text_profile}-{key}.npy"


def load_embedding_matrix(
    candidates: list[Any],
    *,
    model_name: str,
    text_profile: str,
    cache_dir: Path,
    batch_size: int,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = embedding_cache_path(candidates, model_name, text_profile, cache_dir)
    if cache_path.exists():
        return np.load(cache_path)

    from sentence_transformers import SentenceTransformer

    texts = [candidate_text_for_profile(candidate, text_profile) for candidate in candidates]
    model = SentenceTransformer(model_name, trust_remote_code=True)
    embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    matrix = np.asarray(embeddings, dtype=np.float32)
    np.save(cache_path, matrix)
    return matrix


def score_embedding_pairs(matrix: np.ndarray, pairs: list[tuple[int, int, int]]) -> list[tuple[float, int]]:
    return [(float(matrix[left] @ matrix[right]), label) for left, right, label in pairs]


def reranker_cache_path(
    candidates: list[Any],
    holdouts: dict[str, list[tuple[int, int, int]]],
    *,
    model_name: str,
    text_profile: str,
    cache_dir: Path,
) -> Path:
    pair_ids = {
        split: [
            (candidates[left].candidate_id, candidates[right].candidate_id, label)
            for left, right, label in pairs
        ]
        for split, pairs in holdouts.items()
    }
    key = cache_key(
        {
            "model": model_name,
            "prompt": RERANKER_INSTRUCTION,
            "text_profile": text_profile,
            "pairs": pair_ids,
        }
    )
    return cache_dir / f"prauc-reranker-{text_profile}-{key}.json"


def load_reranker_scores(
    candidates: list[Any],
    holdouts: dict[str, list[tuple[int, int, int]]],
    *,
    model_name: str,
    text_profile: str,
    cache_dir: Path,
    batch_size: int,
) -> dict[str, list[tuple[float, int]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = reranker_cache_path(candidates, holdouts, model_name=model_name, text_profile=text_profile, cache_dir=cache_dir)
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {split: [(float(score), int(label)) for score, label in rows] for split, rows in raw.items()}

    import torch
    from sentence_transformers import CrossEncoder

    all_pairs: list[tuple[str, int, int, int]] = []
    for split, pairs in holdouts.items():
        all_pairs.extend((split, left, right, label) for left, right, label in pairs)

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
    grouped: dict[str, list[tuple[float, int]]] = {split: [] for split in holdouts}
    for (split, _, _, label), score in zip(all_pairs, scores, strict=True):
        grouped[split].append((float(score), label))
    cache_path.write_text(json.dumps(grouped, indent=2) + "\n", encoding="utf-8")
    return grouped


def labels_and_scores(rows: list[tuple[float, int]]) -> tuple[list[int], list[float]]:
    scores = [score for score, _ in rows]
    labels = [label for _, label in rows]
    return labels, scores


def metrics_at(rows: list[tuple[float, int]], threshold: float) -> dict[str, float | int]:
    tp = fp = tn = fn = 0
    for score, label in rows:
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
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def curve_summary(rows: list[tuple[float, int]]) -> dict[str, Any]:
    labels, scores = labels_and_scores(rows)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    recall_for_auc = list(recall)
    precision_for_auc = list(precision)
    if recall_for_auc and recall_for_auc[0] > recall_for_auc[-1]:
        recall_for_auc.reverse()
        precision_for_auc.reverse()
    return {
        "average_precision": round(float(average_precision_score(labels, scores)), 6),
        "trapezoid_pr_auc": round(float(auc(recall_for_auc, precision_for_auc)), 6),
        "positive_count": int(sum(labels)),
        "negative_count": int(len(labels) - sum(labels)),
        "curve": [
            {
                "recall": round(float(rec), 6),
                "precision": round(float(prec), 6),
                "threshold": None if index == len(precision) - 1 else round(float(thresholds[index]), 6),
            }
            for index, (prec, rec) in enumerate(zip(precision, recall, strict=True))
        ],
    }


def gated_reranker_scores(
    embedding_rows: list[tuple[float, int]],
    reranker_rows: list[tuple[float, int]],
    embedding_gate: float,
) -> list[tuple[float, int]]:
    gated = []
    for (embedding_score, embedding_label), (reranker_score, reranker_label) in zip(
        embedding_rows,
        reranker_rows,
        strict=True,
    ):
        if embedding_label != reranker_label:
            raise ValueError("embedding and reranker labels are not aligned")
        gated_score = reranker_score if embedding_score >= embedding_gate else -1.0
        gated.append((gated_score, embedding_label))
    return gated


def best_row(rows: Iterable[dict[str, float | int]]) -> dict[str, float | int]:
    return max(rows, key=lambda row: (float(row["f1"]), float(row["precision"]), float(row["recall"])))


def write_csv(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "scorer",
        "embedding_gate",
        "threshold",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
        "average_precision",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split, split_report in report["splits"].items():
            for scorer, scorer_report in split_report["scorers"].items():
                for row in scorer_report["threshold_metrics"]:
                    writer.writerow(
                        {
                            "split": split,
                            "scorer": scorer,
                            "embedding_gate": scorer_report.get("embedding_gate"),
                            "threshold": row["threshold"],
                            "precision": row["precision"],
                            "recall": row["recall"],
                            "f1": row["f1"],
                            "tp": row["tp"],
                            "fp": row["fp"],
                            "tn": row["tn"],
                            "fn": row["fn"],
                            "average_precision": scorer_report["average_precision"],
                        }
                    )


def line_points(curve: list[dict[str, Any]], x: float, y: float, width: float, height: float) -> str:
    points = []
    for point in sorted(curve, key=lambda item: (float(item["recall"]), float(item["precision"]))):
        px = x + float(point["recall"]) * width
        py = y + (1.0 - float(point["precision"])) * height
        points.append(f"{px:.1f},{py:.1f}")
    return " ".join(points)


def render_svg(path: Path, report: dict[str, Any]) -> None:
    colors = {
        "embedding": "#2563eb",
        "reranker": "#059669",
        "full_flow_gate_0.94": "#dc2626",
    }
    scorer_labels = {
        "embedding": "Embedding",
        "reranker": "Reranker",
        "full_flow_gate_0.94": "Full flow emb>=0.94",
    }
    width = 1220
    height = 760
    panel_w = 350
    panel_h = 250
    margin_x = 70
    top_y = 92
    gap = 38
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;fill:#111827} .muted{fill:#6b7280} .axis{stroke:#d1d5db;stroke-width:1} .grid{stroke:#e5e7eb;stroke-width:1} .line{fill:none;stroke-width:2.5;stroke-linejoin:round;stroke-linecap:round}</style>',
        '<text x="70" y="42" font-size="24" font-weight="700">Qwen Exercise Dedupe PR-AUC Sweep</text>',
        '<text x="70" y="68" font-size="13" class="muted">Accepted pipeline candidates, normalized-key holdouts, full flow uses embedding gate then reranker score.</text>',
    ]

    for panel_index, split in enumerate(["train", "test", "new_exercises"]):
        x = margin_x + panel_index * (panel_w + gap)
        y = top_y
        parts.append(f'<text x="{x}" y="{y - 18}" font-size="16" font-weight="700">{html.escape(split.replace("_", " ").title())}</text>')
        for tick in [0, 0.25, 0.5, 0.75, 1.0]:
            gx = x + tick * panel_w
            gy = y + (1.0 - tick) * panel_h
            parts.append(f'<line class="grid" x1="{gx:.1f}" y1="{y}" x2="{gx:.1f}" y2="{y + panel_h}"/>')
            parts.append(f'<line class="grid" x1="{x}" y1="{gy:.1f}" x2="{x + panel_w}" y2="{gy:.1f}"/>')
            parts.append(f'<text x="{gx - 7:.1f}" y="{y + panel_h + 20}" font-size="11" class="muted">{tick:g}</text>')
            parts.append(f'<text x="{x - 33}" y="{gy + 4:.1f}" font-size="11" class="muted">{tick:g}</text>')
        parts.append(f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" fill="none" class="axis"/>')
        parts.append(f'<text x="{x + panel_w / 2 - 18:.1f}" y="{y + panel_h + 42}" font-size="12" class="muted">Recall</text>')
        parts.append(f'<text x="{x - 50}" y="{y + panel_h / 2:.1f}" font-size="12" class="muted" transform="rotate(-90 {x - 50},{y + panel_h / 2:.1f})">Precision</text>')
        legend_y = y + panel_h + 62
        for scorer_index, scorer in enumerate(["embedding", "reranker", "full_flow_gate_0.94"]):
            scorer_report = report["splits"][split]["scorers"][scorer]
            points = line_points(scorer_report["curve"], x, y, panel_w, panel_h)
            label_x = x + scorer_index * 112
            parts.append(f'<polyline class="line" stroke="{colors[scorer]}" points="{points}"/>')
            parts.append(f'<line x1="{label_x}" y1="{legend_y}" x2="{label_x + 18}" y2="{legend_y}" stroke="{colors[scorer]}" stroke-width="3" stroke-linecap="round"/>')
            parts.append(
                f'<text x="{label_x + 24}" y="{legend_y + 4}" font-size="10.5" class="muted">'
                f'{html.escape(scorer_labels[scorer])} {scorer_report["average_precision"]:.3f}</text>'
            )

    gate_x = 92
    gate_y = 475
    gate_w = 1040
    gate_h = 205
    gate_rows = report["embedding_gate_sweep"]
    all_ap = [float(row["average_precision"]) for row in gate_rows]
    min_y = max(0.0, min(all_ap) - 0.04)
    max_y = min(1.0, max(all_ap) + 0.04)
    if max_y <= min_y:
        max_y = min(1.0, min_y + 0.1)
    parts.append(f'<text x="{gate_x}" y="{gate_y - 24}" font-size="17" font-weight="700">Full Flow PR-AUC by Embedding Gate</text>')
    parts.append(f'<rect x="{gate_x}" y="{gate_y}" width="{gate_w}" height="{gate_h}" fill="none" class="axis"/>')
    for tick in [0.84, 0.88, 0.92, 0.94, 0.96, 0.98]:
        px = gate_x + (tick - 0.84) / (0.98 - 0.84) * gate_w
        parts.append(f'<line class="grid" x1="{px:.1f}" y1="{gate_y}" x2="{px:.1f}" y2="{gate_y + gate_h}"/>')
        parts.append(f'<text x="{px - 12:.1f}" y="{gate_y + gate_h + 20}" font-size="11" class="muted">{tick:.2f}</text>')
    for tick in [min_y, (min_y + max_y) / 2, max_y]:
        py = gate_y + (1.0 - ((tick - min_y) / (max_y - min_y))) * gate_h
        parts.append(f'<line class="grid" x1="{gate_x}" y1="{py:.1f}" x2="{gate_x + gate_w}" y2="{py:.1f}"/>')
        parts.append(f'<text x="{gate_x - 48}" y="{py + 4:.1f}" font-size="11" class="muted">{tick:.2f}</text>')

    split_colors = {"train": "#7c3aed", "test": "#ea580c", "new_exercises": "#0891b2"}
    for split in ["train", "test", "new_exercises"]:
        points = []
        for row in [item for item in gate_rows if item["split"] == split]:
            px = gate_x + (float(row["embedding_gate"]) - 0.84) / (0.98 - 0.84) * gate_w
            py = gate_y + (1.0 - ((float(row["average_precision"]) - min_y) / (max_y - min_y))) * gate_h
            points.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<polyline class="line" stroke="{split_colors[split]}" points="{" ".join(points)}"/>')

    legend_x = gate_x
    legend_y = gate_y + gate_h + 48
    for index, split in enumerate(["train", "test", "new_exercises"]):
        label_x = legend_x + index * 132
        parts.append(f'<line x1="{label_x}" y1="{legend_y}" x2="{label_x + 22}" y2="{legend_y}" stroke="{split_colors[split]}" stroke-width="3" stroke-linecap="round"/>')
        parts.append(f'<text x="{label_x + 30}" y="{legend_y + 4}" font-size="12" class="muted">{html.escape(split.replace("_", " ").title())}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-candidates", type=Path, default=DEFAULT_INPUT_CANDIDATES)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-svg", type=Path, default=DEFAULT_OUTPUT_SVG)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--reranker-model", default=RERANKER_MODEL)
    parser.add_argument("--embedding-text-profile", default=EMBEDDING_TEXT_PROFILE)
    parser.add_argument("--reranker-text-profile", default=RERANKER_TEXT_PROFILE)
    parser.add_argument("--embedding-gate", type=float, default=0.94)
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
    candidates = build_candidates_from_pipeline(args.input_candidates, accepted_only=True)
    holdouts = build_holdouts(
        candidates,
        train_fraction=args.train_fraction,
        max_pairs_per_key=args.max_pairs_per_key,
        negative_ratio=args.negative_ratio,
        new_negative_floor=args.new_negative_floor,
        seed=args.seed,
    )
    matrix = load_embedding_matrix(
        candidates,
        model_name=args.embedding_model,
        text_profile=args.embedding_text_profile,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
    )
    embedding_scores = {split: score_embedding_pairs(matrix, pairs) for split, pairs in holdouts.items()}
    reranker_scores = load_reranker_scores(
        candidates,
        holdouts,
        model_name=args.reranker_model,
        text_profile=args.reranker_text_profile,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
    )

    report: dict[str, Any] = {
        "settings": {
            "input_candidates": str(args.input_candidates),
            "embedding_model": args.embedding_model,
            "reranker_model": args.reranker_model,
            "embedding_text_profile": args.embedding_text_profile,
            "reranker_text_profile": args.reranker_text_profile,
            "embedding_gate": args.embedding_gate,
            "thresholds": DEFAULT_THRESHOLDS,
            "embedding_gate_sweep": DEFAULT_EMBEDDING_GATES,
            "train_fraction": args.train_fraction,
            "max_pairs_per_key": args.max_pairs_per_key,
            "negative_ratio": args.negative_ratio,
            "new_negative_floor": args.new_negative_floor,
            "seed": args.seed,
        },
        "corpus": {
            "candidates": len(candidates),
            "unique_normalized_exercises": len({candidate.normalized_key for candidate in candidates}),
            "new_batch_candidates": sum(
                1 for candidate in candidates if candidate.collection_batch == "web_discovered_equipment_exercises_2026_05_22"
            ),
        },
        "holdouts": {split: pair_label_stats(pairs) for split, pairs in holdouts.items()},
        "splits": {},
        "embedding_gate_sweep": [],
    }

    for split in holdouts:
        full_flow_scores = gated_reranker_scores(embedding_scores[split], reranker_scores[split], args.embedding_gate)
        scorer_rows = {
            "embedding": embedding_scores[split],
            "reranker": reranker_scores[split],
            f"full_flow_gate_{args.embedding_gate:.2f}": full_flow_scores,
        }
        split_report = {"scorers": {}}
        for scorer, rows in scorer_rows.items():
            summary = curve_summary(rows)
            threshold_metrics = [metrics_at(rows, threshold) for threshold in DEFAULT_THRESHOLDS]
            split_report["scorers"][scorer] = {
                **summary,
                "best_threshold": best_row(threshold_metrics)["threshold"],
                "best_threshold_metrics": best_row(threshold_metrics),
                "threshold_metrics": threshold_metrics,
                "embedding_gate": args.embedding_gate if scorer.startswith("full_flow") else None,
            }
        report["splits"][split] = split_report

        for embedding_gate in DEFAULT_EMBEDDING_GATES:
            rows = gated_reranker_scores(embedding_scores[split], reranker_scores[split], embedding_gate)
            report["embedding_gate_sweep"].append(
                {
                    "split": split,
                    "embedding_gate": embedding_gate,
                    "average_precision": curve_summary(rows)["average_precision"],
                    "best_threshold_metrics": best_row([metrics_at(rows, threshold) for threshold in DEFAULT_THRESHOLDS]),
                }
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(args.output_csv, report)
    render_svg(args.output_svg, report)

    summary = {
        "corpus": report["corpus"],
        "holdouts": report["holdouts"],
        "average_precision": {
            split: {
                scorer: round(float(scorer_report["average_precision"]), 6)
                for scorer, scorer_report in split_report["scorers"].items()
            }
            for split, split_report in report["splits"].items()
        },
        "outputs": {
            "json": str(args.output_json),
            "csv": str(args.output_csv),
            "svg": str(args.output_svg),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
