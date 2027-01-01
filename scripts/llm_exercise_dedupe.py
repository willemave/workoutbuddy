#!/usr/bin/env python3
"""Prepare, submit, collect, and audit report-only LLM exercise deduplication runs."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = ROOT / "data" / "pipeline" / "01_exercise_candidates.jsonl"
DEFAULT_PAIR_REPORT = ROOT / "data" / "pipeline" / "02_qwen_clusters_full_flow.json"
DEFAULT_GOLD_CLUSTERS = ROOT / "data" / "evals" / "exercise_pipeline" / "gold_clusters.jsonl"
SCHEMA_DIR = ROOT / "data" / "pipeline" / "schemas"
RECORD_SCHEMA_PATH = SCHEMA_DIR / "llm_exercise_record_labels.schema.json"
PAIR_SCHEMA_PATH = SCHEMA_DIR / "llm_exercise_pair_judgments.schema.json"
DEFAULT_RUNS_DIR = ROOT / "data" / "pipeline" / "llm_dedupe"
DEFAULT_BASELINE_RECORD_LABELS = DEFAULT_RUNS_DIR / "full" / "luna_record_labels.jsonl"
DEFAULT_APPLIED_CLUSTERS = ROOT / "data" / "pipeline" / "02_qwen_clusters_calibrated.json"
DEFAULT_REVIEW_SAMPLE = ROOT / "data" / "import_reviews" / "llm_exercise_review_sample.json"
DEFAULT_BACKUPS_DIR = ROOT / "data" / "archive" / "backups"
DEFAULT_DOTENV = ROOT / ".env"
DEFAULT_CURATION_DB = ROOT / ".cache" / "workoutbuddy" / "curation.sqlite"
DEFAULT_RELEASE_DB = ROOT / "skills" / "workoutbuddy" / "data" / "exercise_catalog.sqlite"

PROMPT_VERSION = "2026-08-01-v3"
SCHEMA_VERSION = "2026-08-01-v1"
LUNA_MODEL = "gpt-5.6-luna"
DEEPSEEK_MODEL = "deepseek-v4-flash"
OPENROUTER_DEEPSEEK_MODEL = "deepseek/deepseek-v4-flash"
OPENAI_BASE_URL = "https://api.openai.com/v1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

LUNA_BATCH_INPUT_PRICE = 0.10
LUNA_BATCH_OUTPUT_PRICE = 0.60
DEEPSEEK_INPUT_PRICE = 0.14
DEEPSEEK_OUTPUT_PRICE = 0.28
# Conservative guard across current OpenRouter DeepSeek V4 Flash providers.
OPENROUTER_INPUT_PRICE = 0.14
OPENROUTER_OUTPUT_PRICE = 0.28

RELATIONSHIPS = {
    "exact_alias",
    "same_family_variant",
    "anchor_contains_candidate",
    "candidate_contains_anchor",
    "unrelated",
    "unsure",
}

POLICY_PROMPT = """You resolve exercise identities for a workout library.

An exact alias is interchangeable without losing a prescribed movement,
equipment, stance, direction, laterality, load-position, tempo, or impact
distinction. Spelling, punctuation, abbreviations, and singular/plural changes
may be exact aliases. Related exercises with meaningful prescription changes
are same-family variants, not aliases. Compounds retain their component
relationships and are never flattened into one component. Instructions,
navigation, promotion, social text, and disclaimers are not exercises. Even
when two non-exercise strings paraphrase or normalize to the same text, they
are unrelated for exercise identity and must never be labeled exact_alias.

An explicit movement modifier is not interchangeable with an unmodified name
unless it is only spelling, punctuation, number, or a standard abbreviation.
Do not assume the generic name silently includes the modifier. For example,
TRX Inverted Row and TRX Row are same-family variants, while DB RDL and
Dumbbell Romanian Deadlift may be exact aliases.

Use only the supplied evidence. Shared workout source, category, focus, or
equipment alone does not establish identity. Prefer unsure over an unsafe exact
alias. Preserve the candidate IDs exactly."""

RECORD_TASK_PROMPT = """Classify every supplied occurrence. canonical_base is
the concise base movement family, while components lists each atomic component
of a compound in performance order. Do not erase meaningful modifiers from the
other structured fields. For instructions or noise, canonical_base must be
null and components must be empty. Return exactly one label for every input
candidate."""

PAIR_TASK_PROMPT = """Compare the anchor against every candidate as one
neighborhood. Return exactly one judgment per candidate. exact_alias is the
only identity-merging relation and is valid only when both items are exercises.
Equivalent promotional, navigational, instructional, social, metadata, or
other non-exercise strings are unrelated, never exact aliases.
same_family_variant preserves a meaningful exercise variant.
anchor_contains_candidate and candidate_contains_anchor are directional
compound/component exercise relations. Use unrelated when no listed
relationship applies and unsure when evidence is insufficient."""

DEEPSEEK_AUDIT_PROMPT = """Independently audit one proposed exercise relation.
Apply the exact same strict identity policy: equipment, stance, direction,
laterality, load-position, tempo, impact, compound structure, or a different
base movement prevents exact_alias. Return a JSON object with relationship,
confidence, and decisive_difference. Do not defer to the other model's vote."""

EXPLICIT_NAME_MODIFIERS = {
    "equipment": {
        "barbell": (r"\bbarbell\b", r"\bbb\b"),
        "dumbbell": (r"\bdumbbell\b", r"\bdb\b"),
        "kettlebell": (r"\bkettlebell\b", r"\bkb\b"),
        "band": (r"\bband(?:ed)?\b", r"\bresistance band\b"),
        "cable": (r"\bcable\b",),
        "trx": (r"\btrx\b",),
        "machine": (r"\bmachine\b",),
        "medicine_ball": (r"\bmedicine ball\b", r"\bmed ball\b"),
        "slam_ball": (r"\bslam ball\b",),
        "bosu": (r"\bbosu\b",),
    },
    "laterality": {
        "left": (r"\bleft\b", r"(?:^|[,( /-])l(?:$|[,) /-])"),
        "right": (r"\bright\b", r"(?:^|[,( /-])r(?:$|[,) /-])"),
    },
    "stance": {
        "b_stance": (r"\bb[ -]?stance\b",),
        "staggered": (r"\bstaggered\b",),
        "split": (r"\bsplit stance\b",),
        "sumo": (r"\bsumo\b",),
        "wide": (r"\bwide\b",),
        "narrow": (r"\bnarrow\b",),
        "single_leg": (r"\bsingle[ -]leg\b", r"\bone[ -]leg\b"),
    },
    "load_position": {
        "goblet": (r"\bgoblet\b",),
        "front_rack": (r"\bfront[ -]rack(?:ed)?\b",),
        "overhead": (r"\boverhead\b", r"\boh\b"),
        "suitcase": (r"\bsuitcase\b",),
        "bottoms_up": (r"\bbottoms?[ -]up\b",),
    },
    "tempo_impact": {
        "slow": (r"\bslow\b",),
        "pulse": (r"\bpuls(?:e|es|ing)\b",),
        "jump": (r"\bjump(?:ing|s)?\b", r"\bplyo(?:metric)?\b"),
        "isometric": (r"\bisometric\b", r"\bhold\b"),
    },
}


def utc_timestamp() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def stable_id(prefix: str, payload: Any, length: int = 16) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return f"{prefix}_{hashlib.sha1(raw).hexdigest()[:length]}"


def explicit_name_conflicts(left_name: str, right_name: str) -> list[str]:
    """Return identity-bearing modifiers explicitly present in only one name."""
    left = left_name.casefold()
    right = right_name.casefold()
    conflicts = []
    for field, values in EXPLICIT_NAME_MODIFIERS.items():
        left_values = {
            value for value, patterns in values.items() if any(re.search(pattern, left) for pattern in patterns)
        }
        right_values = {
            value for value, patterns in values.items() if any(re.search(pattern, right) for pattern in patterns)
        }
        if left_values != right_values:
            conflicts.append(f"explicit_{field}_mismatch")
    if (
        (left.endswith("il") and right.endswith("ir") and left[:-2] == right[:-2])
        or (left.endswith("ir") and right.endswith("il") and left[:-2] == right[:-2])
    ) and "explicit_laterality_mismatch" not in conflicts:
        conflicts.append("explicit_laterality_mismatch")
    left_numbers = set(re.findall(r"\d+(?:\.\d+)?", left))
    right_numbers = set(re.findall(r"\d+(?:\.\d+)?", right))
    if left_numbers != right_numbers:
        conflicts.append("explicit_number_mismatch")
    return conflicts


def chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    if size < 1:
        raise ValueError("chunk size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def int_or_default(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_env_value(name: str, dotenv: Path = DEFAULT_DOTENV) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if not dotenv.exists():
        return None
    for raw_line in dotenv.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip('"').strip("'") or None
    return None


def accepted_candidates(path: Path) -> list[dict[str, Any]]:
    return [row for row in read_jsonl(path) if row.get("accepted")]


def candidate_context(
    candidate: dict[str, Any], nearby: dict[int, list[dict[str, Any]]], *, candidate_id: str | None = None
) -> dict[str, Any]:
    record_index = int_or_default(candidate.get("record_index"))
    move_index = int_or_default(candidate.get("move_index"))
    neighbors = []
    for other in nearby.get(record_index, []):
        other_move_index = int_or_default(other.get("move_index"))
        if other.get("candidate_id") == candidate.get("candidate_id"):
            continue
        if move_index >= 0 and other_move_index >= 0 and abs(other_move_index - move_index) > 2:
            continue
        neighbors.append(str(other.get("span_text") or other.get("clean_name") or ""))
    return {
        "candidate_id": candidate_id or str(candidate["candidate_id"]),
        "name": str(candidate.get("span_text") or candidate.get("clean_name") or ""),
        "clean_name": str(candidate.get("clean_name") or ""),
        "workout_title": str(candidate.get("title") or ""),
        "duration_minutes": candidate.get("duration_minutes"),
        "category": str(candidate.get("category") or ""),
        "equipment_context": list(candidate.get("equipment") or []),
        "focus_context": list(candidate.get("focus") or []),
        "nearby_moves": neighbors[:4],
        "source_type": str(candidate.get("source_type") or ""),
    }


def pair_context(candidate: dict[str, Any], *, candidate_id: str | None = None) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id or str(candidate["candidate_id"]),
        "name": str(candidate.get("span_text") or candidate.get("clean_name") or ""),
        "clean_name": str(candidate.get("clean_name") or ""),
        "workout_title": str(candidate.get("title") or ""),
        "duration_minutes": candidate.get("duration_minutes"),
        "category": str(candidate.get("category") or ""),
        "equipment_context": list(candidate.get("equipment") or []),
        "focus_context": list(candidate.get("focus") or []),
    }


def synthetic_pair_context(candidate_id: str, name: str) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "name": name,
        "clean_name": name.lower(),
        "workout_title": "",
        "duration_minutes": None,
        "category": "",
        "equipment_context": [],
        "focus_context": [],
    }


def collect_report_pairs(report: dict[str, Any]) -> list[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for cluster in report.get("clusters") or []:
        for pair in cluster.get("pairs") or []:
            left = int(pair["left"])
            right = int(pair["right"])
            if left == right:
                continue
            pairs.add((min(left, right), max(left, right)))
    return sorted(pairs)


def pilot_candidate_indexes(candidates: list[dict[str, Any]], limit: int, seed: int) -> set[int]:
    if limit <= 0 or limit >= len(candidates):
        return set(range(len(candidates)))
    rng = random.Random(seed)
    connectors = (" + ", " to ", " with ", " and ")
    ranked = []
    for index, row in enumerate(candidates):
        name = f" {str(row.get('span_text') or row.get('clean_name') or '').lower()} "
        score = 0
        if (row.get("duration_minutes") or 0) >= 30:
            score += 3
        if any(token in name for token in connectors):
            score += 3
        if row.get("one_move_record"):
            score += 1
        ranked.append((score, rng.random(), index))
    ranked.sort(reverse=True)
    return {index for _, _, index in ranked[:limit]}


def pilot_pairs(
    pairs: list[tuple[int, int]],
    candidates: list[dict[str, Any]],
    limit: int,
    seed: int,
) -> list[tuple[int, int]]:
    if limit <= 0 or limit >= len(pairs):
        return pairs
    rng = random.Random(seed)
    ranked = []
    for left, right in pairs:
        left_row = candidates[left]
        right_row = candidates[right]
        left_name = str(left_row.get("clean_name") or left_row.get("span_text") or "").lower()
        right_name = str(right_row.get("clean_name") or right_row.get("span_text") or "").lower()
        score = 0
        if left_name != right_name:
            score += 4
        if (left_row.get("duration_minutes") or 0) >= 30 or (right_row.get("duration_minutes") or 0) >= 30:
            score += 2
        if any(token in f" {left_name} {right_name} " for token in (" + ", " to ", " with ", " and ")):
            score += 2
        ranked.append((score, rng.random(), (left, right)))
    ranked.sort(reverse=True)
    return [pair for _, _, pair in ranked[:limit]]


def response_format(schema: dict[str, Any], name: str) -> dict[str, Any]:
    schema = {key: value for key, value in schema.items() if key != "$schema"}
    return {"type": "json_schema", "name": name, "strict": True, "schema": schema}


def response_request(
    *,
    custom_id: str,
    developer_prompt: str,
    user_payload: dict[str, Any],
    schema: dict[str, Any],
    schema_name: str,
    effort: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    body = {
        "model": LUNA_MODEL,
        "input": [
            {"role": "developer", "content": developer_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True)},
        ],
        "reasoning": {"effort": effort},
        "text": {"format": response_format(schema, schema_name), "verbosity": "low"},
        "max_output_tokens": max_output_tokens,
        "store": False,
    }
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/responses", "body": body}


def group_pairs(pairs: list[tuple[int, int]], anchor_side: int, size: int, seed: int) -> list[tuple[int, list[int]]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for left, right in pairs:
        anchor, candidate = (left, right) if anchor_side == 0 else (right, left)
        grouped[anchor].append(candidate)
    rng = random.Random(seed)
    result = []
    for anchor in sorted(grouped):
        neighbors = sorted(set(grouped[anchor]))
        rng.shuffle(neighbors)
        for group in chunks(neighbors, size):
            result.append((anchor, group))
    return result


def estimate_batch_cost(requests: list[dict[str, Any]]) -> dict[str, Any]:
    estimated_input_tokens = sum((len(json.dumps(row["body"], ensure_ascii=False)) + 3) // 4 for row in requests)
    maximum_output_tokens = sum(int(row["body"].get("max_output_tokens") or 0) for row in requests)
    estimated_input_cost = estimated_input_tokens / 1_000_000 * LUNA_BATCH_INPUT_PRICE
    maximum_output_cost = maximum_output_tokens / 1_000_000 * LUNA_BATCH_OUTPUT_PRICE
    return {
        "estimated_input_tokens": estimated_input_tokens,
        "maximum_output_tokens": maximum_output_tokens,
        "estimated_input_cost_usd": round(estimated_input_cost, 4),
        "maximum_output_cost_usd": round(maximum_output_cost, 4),
        "pessimistic_total_cost_usd": round(estimated_input_cost + maximum_output_cost, 4),
    }


def prepare(args: argparse.Namespace) -> int:
    candidates = accepted_candidates(args.candidates)
    report = read_json(args.pair_report)
    pairs = collect_report_pairs(report)
    if report.get("candidate_count") != len(candidates):
        raise SystemExit(
            f"candidate/report mismatch: {len(candidates)} accepted candidates vs {report.get('candidate_count')} report candidates"
        )

    if args.gold_only:
        selected_indexes: set[int] = set()
        selected_pairs: list[tuple[int, int]] = []
    else:
        selected_indexes = pilot_candidate_indexes(candidates, args.max_records, args.seed)
        selected_pairs = pilot_pairs(pairs, candidates, args.max_pairs, args.seed)
        selected_indexes.update(index for pair in selected_pairs for index in pair)
    nearby: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        nearby[int_or_default(row.get("record_index"))].append(row)
    for rows in nearby.values():
        rows.sort(key=lambda row: int_or_default(row.get("move_index")))

    record_schema = read_json(RECORD_SCHEMA_PATH)
    pair_schema = read_json(PAIR_SCHEMA_PATH)
    requests: list[dict[str, Any]] = []
    request_map: list[dict[str, Any]] = []

    selected_records = (
        []
        if getattr(args, "skip_records", False)
        else [candidates[index] for index in sorted(selected_indexes)]
    )
    for number, group in enumerate(chunks(selected_records, args.record_chunk_size)):
        custom_id = f"record-{number:05d}"
        local_ids = [f"r{index}" for index in range(len(group))]
        payload = {
            "candidates": [
                candidate_context(row, nearby, candidate_id=local_id)
                for row, local_id in zip(group, local_ids, strict=True)
            ]
        }
        requests.append(
            response_request(
                custom_id=custom_id,
                developer_prompt=f"{POLICY_PROMPT}\n\n{RECORD_TASK_PROMPT}",
                user_payload=payload,
                schema=record_schema,
                schema_name="exercise_record_labels",
                effort="none",
                max_output_tokens=max(800, 220 * len(group)),
            )
        )
        request_map.append(
            {
                "custom_id": custom_id,
                "kind": "record",
                "candidate_ids": [row["candidate_id"] for row in group],
                "local_id_map": dict(zip(local_ids, [row["candidate_id"] for row in group], strict=True)),
            }
        )

    for pass_name, anchor_side, pass_seed, effort in (
        ("a", 0, args.seed + 11, "none"),
        ("b", 1, args.seed + 29, "low"),
    ):
        groups = group_pairs(selected_pairs, anchor_side, args.pair_neighborhood_size, pass_seed)
        for number, (anchor_index, neighbor_indexes) in enumerate(groups):
            custom_id = f"pair-{pass_name}-{number:05d}"
            anchor = candidates[anchor_index]
            neighbors = [candidates[index] for index in neighbor_indexes]
            local_ids = [f"p{index}" for index in range(len(neighbors))]
            payload = {
                "anchor": pair_context(anchor, candidate_id="a"),
                "candidates": [
                    pair_context(row, candidate_id=local_id)
                    for row, local_id in zip(neighbors, local_ids, strict=True)
                ],
            }
            requests.append(
                response_request(
                    custom_id=custom_id,
                    developer_prompt=f"{POLICY_PROMPT}\n\n{PAIR_TASK_PROMPT}",
                    user_payload=payload,
                    schema=pair_schema,
                    schema_name="exercise_pair_judgments",
                    effort=effort,
                    max_output_tokens=max(900, (170 if effort == "low" else 110) * len(neighbors)),
                )
            )
            request_map.append(
                {
                    "custom_id": custom_id,
                    "kind": "pair",
                    "pass": pass_name,
                    "anchor_index": anchor_index,
                    "anchor_candidate_id": anchor["candidate_id"],
                    "candidate_indexes": neighbor_indexes,
                    "candidate_ids": [row["candidate_id"] for row in neighbors],
                    "local_anchor_id": "a",
                    "local_id_map": dict(
                        zip(local_ids, [row["candidate_id"] for row in neighbors], strict=True)
                    ),
                    "canonical_pairs": [sorted((anchor_index, index)) for index in neighbor_indexes],
                }
            )

    gold_rows = [] if args.skip_gold else read_jsonl(args.gold_clusters)
    for gold_index, gold in enumerate(gold_rows):
        left_id = f"gold-{gold_index:05d}-left"
        right_id = f"gold-{gold_index:05d}-right"
        for pass_name, anchor_id, anchor_name, candidate_id, candidate_name, effort in (
            ("a", left_id, str(gold["left"]), right_id, str(gold["right"]), "none"),
            ("b", right_id, str(gold["right"]), left_id, str(gold["left"]), "low"),
        ):
            custom_id = f"gold-{pass_name}-{gold_index:05d}"
            payload = {
                "anchor": synthetic_pair_context(anchor_id, anchor_name),
                "candidates": [synthetic_pair_context(candidate_id, candidate_name)],
            }
            requests.append(
                response_request(
                    custom_id=custom_id,
                    developer_prompt=f"{POLICY_PROMPT}\n\n{PAIR_TASK_PROMPT}",
                    user_payload=payload,
                    schema=pair_schema,
                    schema_name="exercise_pair_judgments",
                    effort=effort,
                    max_output_tokens=900,
                )
            )
            request_map.append(
                {
                    "custom_id": custom_id,
                    "kind": "gold_pair",
                    "pass": pass_name,
                    "gold_index": gold_index,
                    "split": gold.get("split"),
                    "expected_same": bool(gold.get("same_exercise")),
                    "left_name": gold["left"],
                    "right_name": gold["right"],
                    "anchor_candidate_id": anchor_id,
                    "candidate_ids": [candidate_id],
                }
            )

    costs = estimate_batch_cost(requests)
    if costs["pessimistic_total_cost_usd"] > args.max_luna_cost:
        raise SystemExit(
            f"pessimistic Luna cost ${costs['pessimistic_total_cost_usd']:.2f} exceeds --max-luna-cost ${args.max_luna_cost:.2f}"
        )
    if len(requests) > 50_000:
        raise SystemExit(f"Batch API request limit exceeded: {len(requests)} > 50000")

    run_dir = args.run_dir.resolve()
    if (run_dir / "openai_submission.json").exists():
        raise SystemExit(f"submitted run is immutable: {run_dir}; choose a new --run-dir")
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"run directory is not empty: {run_dir}; pass --overwrite to replace generated preparation files")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "luna_batch_input.jsonl", requests)
    write_jsonl(run_dir / "request_map.jsonl", request_map)
    manifest = {
        "run_id": run_dir.name,
        "created_at": utc_timestamp(),
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "model": LUNA_MODEL,
        "endpoint": "/v1/responses",
        "candidates_path": str(args.candidates.resolve()),
        "pair_report_path": str(args.pair_report.resolve()),
        "candidate_count": len(candidates),
        "selected_record_count": len(selected_records),
        "available_pair_count": len(pairs),
        "selected_pair_count": len(selected_pairs),
        "request_count": len(requests),
        "record_request_count": sum(row["kind"] == "record" for row in request_map),
        "pair_request_count": sum(row["kind"] == "pair" for row in request_map),
        "gold_request_count": sum(row["kind"] == "gold_pair" for row in request_map),
        "gold_pair_count": len(gold_rows),
        "seed": args.seed,
        "cost_guard_usd": args.max_luna_cost,
        "cost_estimate": costs,
        "status": "prepared",
    }
    write_json(run_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def api_request(
    method: str,
    url: str,
    *,
    api_key: str,
    json_body: dict[str, Any] | None = None,
    data: bytes | None = None,
    content_type: str | None = None,
    timeout: int = 120,
) -> tuple[bytes, dict[str, str]]:
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        content_type = "application/json"
    headers = {"Authorization": f"Bearer {api_key}"}
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), dict(response.headers.items())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}: {detail[:2000]}") from exc


def multipart_file(field_name: str, path: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = f"----WorkoutBuddy{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode(),
                b"\r\n",
            ]
        )
    parts.extend(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{field_name}"; filename="{path.name}"\r\n'.encode(),
            b"Content-Type: application/jsonl\r\n\r\n",
            path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def submit_luna(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    manifest = read_json(run_dir / "run_manifest.json")
    if manifest["cost_estimate"]["pessimistic_total_cost_usd"] > args.max_luna_cost:
        raise SystemExit("prepared run exceeds the submission cost guard")
    existing = run_dir / "openai_submission.json"
    if existing.exists() and not args.resubmit:
        raise SystemExit(f"submission already exists: {existing}; refusing accidental duplicate spend")
    api_key = load_env_value("OPENAI_API_KEY", args.dotenv)
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set and was not found in the configured dotenv file")
    batch_path = run_dir / "luna_batch_input.jsonl"
    body, content_type = multipart_file("file", batch_path, {"purpose": "batch"})
    raw_file, _ = api_request(
        "POST", f"{OPENAI_BASE_URL}/files", api_key=api_key, data=body, content_type=content_type, timeout=300
    )
    file_object = json.loads(raw_file)
    raw_batch, _ = api_request(
        "POST",
        f"{OPENAI_BASE_URL}/batches",
        api_key=api_key,
        json_body={
            "input_file_id": file_object["id"],
            "endpoint": "/v1/responses",
            "completion_window": "24h",
            "metadata": {"workoutbuddy_run_id": manifest["run_id"], "prompt_version": PROMPT_VERSION},
        },
    )
    batch = json.loads(raw_batch)
    submission = {
        "submitted_at": utc_timestamp(),
        "input_file_id": file_object["id"],
        "batch": batch,
    }
    write_json(existing, submission)
    print(json.dumps(submission, indent=2, sort_keys=True))
    return 0


def run_luna_direct(args: argparse.Namespace) -> int:
    """Run a prepared Luna JSONL synchronously when Batch output is unavailable."""
    run_dir = args.run_dir.resolve()
    manifest = read_json(run_dir / "run_manifest.json")
    estimated_cost = float(manifest["cost_estimate"]["pessimistic_total_cost_usd"]) * 2
    if estimated_cost > args.max_luna_cost:
        raise SystemExit(
            f"estimated direct cost ${estimated_cost:.2f} exceeds ${args.max_luna_cost:.2f} guard"
        )
    output_path = run_dir / "luna_batch_output.jsonl"
    if output_path.exists() and not args.resubmit:
        raise SystemExit(f"output already exists: {output_path}; refusing accidental duplicate spend")
    api_key = load_env_value("OPENAI_API_KEY", args.dotenv)
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is unavailable")
    requests = read_jsonl(run_dir / "luna_batch_input.jsonl")

    def execute(row: dict[str, Any]) -> dict[str, Any]:
        last_error = "unknown error"
        for attempt in range(args.retries + 1):
            try:
                raw, headers = api_request(
                    "POST",
                    f"{OPENAI_BASE_URL}/responses",
                    api_key=api_key,
                    json_body=row["body"],
                    timeout=300,
                )
                return {
                    "custom_id": row["custom_id"],
                    "response": {
                        "status_code": 200,
                        "request_id": headers.get("x-request-id"),
                        "body": json.loads(raw),
                    },
                    "error": None,
                }
            except (RuntimeError, TimeoutError, urllib.error.URLError) as exc:
                last_error = str(exc)
                if attempt < args.retries:
                    time.sleep(min(2**attempt, 8))
        return {"custom_id": row["custom_id"], "response": None, "error": last_error}

    results = []
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(execute, row): row["custom_id"] for row in requests}
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            completed += 1
            if completed % 100 == 0 or completed == len(requests):
                print(f"Luna direct: {completed}/{len(requests)}", flush=True)
    results.sort(key=lambda row: str(row["custom_id"]))
    write_jsonl(output_path, results)
    usage = collect_luna(run_dir)
    print(json.dumps(usage, indent=2, sort_keys=True))
    return 0


def get_luna_batch(run_dir: Path, api_key: str) -> dict[str, Any]:
    submission = read_json(run_dir / "openai_submission.json")
    batch_id = submission["batch"]["id"]
    raw, _ = api_request("GET", f"{OPENAI_BASE_URL}/batches/{batch_id}", api_key=api_key)
    batch = json.loads(raw)
    write_json(run_dir / "openai_status.json", {"checked_at": utc_timestamp(), "batch": batch})
    return batch


def status_luna(args: argparse.Namespace) -> int:
    api_key = load_env_value("OPENAI_API_KEY", args.dotenv)
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is unavailable")
    batch = get_luna_batch(args.run_dir.resolve(), api_key)
    print(json.dumps(batch, indent=2, sort_keys=True))
    return 0


def extract_response_text(body: dict[str, Any]) -> str:
    parts = []
    for item in body.get("output") or []:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if content.get("type") == "output_text":
                parts.append(str(content.get("text") or ""))
    return "".join(parts)


def canonical_relationship(relationship: str, anchor_index: int, candidate_index: int) -> str:
    if relationship not in RELATIONSHIPS:
        return "unsure"
    if relationship in {"exact_alias", "same_family_variant", "unrelated", "unsure"}:
        return relationship
    left_is_anchor = anchor_index < candidate_index
    if relationship == "anchor_contains_candidate":
        return "left_contains_right" if left_is_anchor else "right_contains_left"
    return "right_contains_left" if left_is_anchor else "left_contains_right"


def collect_luna(run_dir: Path) -> dict[str, Any]:
    mapping = {row["custom_id"]: row for row in read_jsonl(run_dir / "request_map.jsonl")}
    manifest = read_json(run_dir / "run_manifest.json")
    candidates = accepted_candidates(Path(manifest["candidates_path"]))
    candidate_index_by_id = {str(row["candidate_id"]): index for index, row in enumerate(candidates)}
    record_labels = (
        read_jsonl(DEFAULT_BASELINE_RECORD_LABELS)
        if not manifest.get("selected_record_count") and DEFAULT_BASELINE_RECORD_LABELS.exists()
        else []
    )
    pair_votes = []
    gold_votes = []
    failures = []
    usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "responses": 0}
    for line in read_jsonl(run_dir / "luna_batch_output.jsonl"):
        custom_id = line.get("custom_id")
        request_meta = mapping.get(custom_id)
        response = line.get("response") or {}
        if not request_meta or response.get("status_code") != 200:
            failures.append(line)
            continue
        body = response.get("body") or {}
        body_usage = body.get("usage") or {}
        usage["input_tokens"] += int(body_usage.get("input_tokens") or 0)
        usage["output_tokens"] += int(body_usage.get("output_tokens") or 0)
        usage["reasoning_tokens"] += int((body_usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        usage["responses"] += 1
        try:
            payload = json.loads(extract_response_text(body))
        except (json.JSONDecodeError, TypeError) as exc:
            failures.append({"custom_id": custom_id, "error": f"invalid structured output: {exc}", "body": body})
            continue
        if request_meta["kind"] == "record":
            local_id_map = request_meta.get("local_id_map") or {
                candidate_id: candidate_id for candidate_id in request_meta["candidate_ids"]
            }
            expected = set(local_id_map)
            returned = {str(row.get("candidate_id")) for row in payload.get("labels") or []}
            if returned != expected:
                failures.append({"custom_id": custom_id, "error": "record candidate IDs did not match", "expected": sorted(expected), "returned": sorted(returned)})
                continue
            for label in payload["labels"]:
                record_labels.append(
                    {
                        **label,
                        "candidate_id": local_id_map[str(label["candidate_id"])],
                        "custom_id": custom_id,
                        "model": body.get("model"),
                        "response_id": body.get("id"),
                    }
                )
            continue

        if request_meta["kind"] == "gold_pair":
            anchor_id = str(payload.get("anchor_candidate_id") or "")
            judgments = payload.get("judgments") or []
            if anchor_id != str(request_meta["anchor_candidate_id"]) or len(judgments) != 1:
                failures.append({"custom_id": custom_id, "error": "gold pair IDs did not match"})
                continue
            judgment = judgments[0]
            if str(judgment.get("candidate_id")) not in set(request_meta["candidate_ids"]):
                failures.append({"custom_id": custom_id, "error": "gold pair candidate ID did not match"})
                continue
            gold_votes.append(
                {
                    **judgment,
                    "custom_id": custom_id,
                    "pass": request_meta["pass"],
                    "gold_index": request_meta["gold_index"],
                    "split": request_meta["split"],
                    "expected_same": request_meta["expected_same"],
                    "left_name": request_meta["left_name"],
                    "right_name": request_meta["right_name"],
                    "model": body.get("model"),
                    "response_id": body.get("id"),
                }
            )
            continue

        returned_anchor_id = str(payload.get("anchor_candidate_id") or "")
        expected_anchor_id = str(request_meta.get("local_anchor_id") or request_meta["anchor_candidate_id"])
        if returned_anchor_id != expected_anchor_id:
            failures.append({"custom_id": custom_id, "error": "pair anchor ID did not match"})
            continue
        local_id_map = request_meta.get("local_id_map") or {
            candidate_id: candidate_id for candidate_id in request_meta["candidate_ids"]
        }
        expected = set(local_id_map)
        returned = {str(row.get("candidate_id")) for row in payload.get("judgments") or []}
        if returned != expected:
            failures.append({"custom_id": custom_id, "error": "pair candidate IDs did not match", "expected": sorted(expected), "returned": sorted(returned)})
            continue
        anchor_id = str(request_meta["anchor_candidate_id"])
        anchor_index = candidate_index_by_id[anchor_id]
        for judgment in payload["judgments"]:
            candidate_id = str(local_id_map[str(judgment["candidate_id"])])
            candidate_index = candidate_index_by_id[candidate_id]
            left, right = sorted((anchor_index, candidate_index))
            pair_votes.append(
                {
                    **judgment,
                    "candidate_id": candidate_id,
                    "custom_id": custom_id,
                    "pass": request_meta["pass"],
                    "anchor_candidate_id": anchor_id,
                    "left_index": left,
                    "right_index": right,
                    "left_candidate_id": candidates[left]["candidate_id"],
                    "right_candidate_id": candidates[right]["candidate_id"],
                    "canonical_relationship": canonical_relationship(judgment["relationship"], anchor_index, candidate_index),
                    "model": body.get("model"),
                    "response_id": body.get("id"),
                }
            )

    labels_by_id = {str(row["candidate_id"]): row for row in record_labels}
    votes_by_pair: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for vote in pair_votes:
        votes_by_pair[(vote["left_index"], vote["right_index"])].append(vote)
    consensus = []
    for (left, right), votes in sorted(votes_by_pair.items()):
        relationships = [vote["canonical_relationship"] for vote in votes]
        relationship = relationships[0] if len(votes) >= 2 and len(set(relationships)) == 1 else "disagreement"
        high_confidence = len(votes) == 2 and all(vote.get("confidence") == "high" for vote in votes)
        violations = structural_violations(
            labels_by_id.get(str(candidates[left]["candidate_id"])),
            labels_by_id.get(str(candidates[right]["candidate_id"])),
            relationship,
        )
        tier = "silver" if relationship != "disagreement" and not violations and high_confidence else "bronze"
        consensus.append(
            {
                "left_index": left,
                "right_index": right,
                "left_candidate_id": candidates[left]["candidate_id"],
                "right_candidate_id": candidates[right]["candidate_id"],
                "left_name": candidates[left].get("span_text") or candidates[left].get("clean_name"),
                "right_name": candidates[right].get("span_text") or candidates[right].get("clean_name"),
                "relationship": relationship,
                "high_confidence": high_confidence,
                "tier": tier,
                "structural_violations": violations,
                "needs_deepseek": relationship == "exact_alias" or relationship == "disagreement" or bool(violations),
                "votes": votes,
            }
        )
    write_jsonl(run_dir / "luna_record_labels.jsonl", record_labels)
    write_jsonl(run_dir / "luna_pair_votes.jsonl", pair_votes)
    write_jsonl(run_dir / "luna_gold_votes.jsonl", gold_votes)
    write_jsonl(run_dir / "luna_consensus.jsonl", consensus)
    write_json(run_dir / "luna_failures.json", failures)
    actual_cost = usage["input_tokens"] / 1_000_000 * LUNA_BATCH_INPUT_PRICE + usage["output_tokens"] / 1_000_000 * LUNA_BATCH_OUTPUT_PRICE
    usage["actual_batch_cost_usd"] = round(actual_cost, 6)
    usage["record_labels"] = len(record_labels)
    usage["pair_votes"] = len(pair_votes)
    usage["gold_votes"] = len(gold_votes)
    usage["consensus_pairs"] = len(consensus)
    usage["failures"] = len(failures)
    usage["gold_eval"] = evaluate_gold_votes(gold_votes)
    write_json(run_dir / "luna_usage.json", usage)
    return usage


def evaluate_gold_votes(votes: list[dict[str, Any]]) -> dict[str, Any]:
    by_gold: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for vote in votes:
        by_gold[int(vote["gold_index"])].append(vote)
    tp = fp = fn = tn = disagreements = 0
    details = []
    for gold_index, group in sorted(by_gold.items()):
        exact_votes = [vote.get("relationship") == "exact_alias" for vote in group]
        agreed = len(group) == 2 and len(set(exact_votes)) == 1
        predicted = agreed and exact_votes[0]
        expected = bool(group[0]["expected_same"])
        if not agreed:
            disagreements += 1
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1
        else:
            tn += 1
        details.append(
            {
                "gold_index": gold_index,
                "split": group[0]["split"],
                "left": group[0]["left_name"],
                "right": group[0]["right_name"],
                "expected_same": expected,
                "predicted_same": predicted,
                "agreed": agreed,
                "relationships": [vote.get("relationship") for vote in group],
            }
        )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pairs": len(by_gold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "disagreements": disagreements,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "details": details,
    }


def structural_violations(left: dict[str, Any] | None, right: dict[str, Any] | None, relationship: str) -> list[str]:
    if relationship != "exact_alias":
        return []
    if left is None or right is None:
        return ["missing_record_label"]
    violations = []
    exercise_kinds = {"atomic_exercise", "compound_exercise"}
    if left.get("kind") not in exercise_kinds or right.get("kind") not in exercise_kinds:
        violations.append("non_exercise_identity")
    if left.get("kind") != right.get("kind"):
        violations.append("kind_mismatch")
    if left.get("kind") == "compound_exercise" and set(left.get("components") or []) != set(right.get("components") or []):
        violations.append("compound_components_mismatch")
    for field in ("body_position", "stance", "laterality", "load_position", "tempo", "impact"):
        left_value = left.get(field)
        right_value = right.get(field)
        unknown = {None, "", "unspecified", "unknown"}
        if left_value not in unknown and right_value not in unknown and left_value != right_value:
            violations.append(f"{field}_mismatch")
    return violations


def retrieve_luna(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    api_key = load_env_value("OPENAI_API_KEY", args.dotenv)
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is unavailable")
    batch = get_luna_batch(run_dir, api_key)
    if batch.get("status") not in {"completed", "cancelled"}:
        print(json.dumps(batch, indent=2, sort_keys=True))
        return 2
    output_id = batch.get("output_file_id")
    if not output_id:
        raise SystemExit(f"{batch.get('status')} batch has no output_file_id")
    output, _ = api_request("GET", f"{OPENAI_BASE_URL}/files/{output_id}/content", api_key=api_key, timeout=300)
    (run_dir / "luna_batch_output.jsonl").write_bytes(output)
    error_id = batch.get("error_file_id")
    if error_id:
        errors, _ = api_request("GET", f"{OPENAI_BASE_URL}/files/{error_id}/content", api_key=api_key, timeout=300)
        (run_dir / "luna_batch_errors.jsonl").write_bytes(errors)
    usage = collect_luna(run_dir)
    print(json.dumps(usage, indent=2, sort_keys=True))
    return 0


def deepseek_relationship_schema() -> dict[str, Any]:
    return {
        "relationship": "exact_alias | same_family_variant | anchor_contains_candidate | candidate_contains_anchor | unrelated | unsure",
        "confidence": "high | medium | low",
        "decisive_difference": "short string or null",
    }


def judge_provider_config(provider: str) -> dict[str, Any]:
    if provider == "openrouter":
        return {
            "api_key_name": "OPENROUTER_API_KEY",
            "base_url": OPENROUTER_BASE_URL,
            "model": OPENROUTER_DEEPSEEK_MODEL,
            "input_price": OPENROUTER_INPUT_PRICE,
            "output_price": OPENROUTER_OUTPUT_PRICE,
            "mode": {"reasoning": {"enabled": False, "exclude": True}},
        }
    return {
        "api_key_name": "DEEPSEEK_API_KEY",
        "base_url": DEEPSEEK_BASE_URL,
        "model": DEEPSEEK_MODEL,
        "input_price": DEEPSEEK_INPUT_PRICE,
        "output_price": DEEPSEEK_OUTPUT_PRICE,
        "mode": {"thinking": {"type": "disabled"}},
    }


def prepare_deepseek(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    provider = judge_provider_config(args.provider)
    candidates = accepted_candidates(Path(read_json(run_dir / "run_manifest.json")["candidates_path"]))
    consensus = read_jsonl(run_dir / "luna_consensus.jsonl")
    selected = [row for row in consensus if row.get("needs_deepseek")]
    requests = []
    mapping = []
    for number, row in enumerate(selected):
        left = candidates[int(row["left_index"])]
        right = candidates[int(row["right_index"])]
        custom_id = f"deepseek-{number:05d}"
        user_payload = {
            "anchor": pair_context(left),
            "candidate": pair_context(right),
            "required_json_shape": deepseek_relationship_schema(),
        }
        requests.append(
            {
                "custom_id": custom_id,
                "body": {
                    "model": provider["model"],
                    "messages": [
                        {"role": "system", "content": f"{POLICY_PROMPT}\n\n{DEEPSEEK_AUDIT_PROMPT}"},
                        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True)},
                    ],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 220,
                    **provider["mode"],
                },
            }
        )
        mapping.append(
            {
                "custom_id": custom_id,
                "pair_key": [str(row["left_candidate_id"]), str(row["right_candidate_id"])],
                "representative": row,
            }
        )
    estimated_input = sum((len(json.dumps(row["body"], ensure_ascii=False)) + 3) // 4 for row in requests)
    maximum_output = sum(int(row["body"]["max_tokens"]) for row in requests)
    estimate = (
        estimated_input / 1_000_000 * provider["input_price"]
        + maximum_output / 1_000_000 * provider["output_price"]
    )
    if estimate > args.max_deepseek_cost:
        raise SystemExit(f"DeepSeek maximum estimated cost ${estimate:.2f} exceeds guard ${args.max_deepseek_cost:.2f}")
    write_jsonl(run_dir / "deepseek_requests.jsonl", requests)
    write_jsonl(run_dir / "deepseek_request_map.jsonl", mapping)
    summary = {
        "provider": args.provider,
        "model": provider["model"],
        "request_count": len(requests),
        "source_pairs": len(selected),
        "maximum_estimated_cost_usd": round(estimate, 4),
    }
    write_json(run_dir / "deepseek_prepare_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def call_deepseek(
    request_row: dict[str, Any], api_key: str, base_url: str, retries: int
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw, _ = api_request(
                "POST",
                f"{base_url}/chat/completions",
                api_key=api_key,
                json_body=request_row["body"],
                timeout=180,
            )
            return {"custom_id": request_row["custom_id"], "response": json.loads(raw), "error": None}
        except Exception as exc:  # noqa: BLE001 - serialized for resumable batch work
            last_error = exc
            if attempt < retries:
                time.sleep(2**attempt)
    return {"custom_id": request_row["custom_id"], "response": None, "error": str(last_error)}


def run_deepseek(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    prepared = read_json(run_dir / "deepseek_prepare_summary.json")
    provider = judge_provider_config(str(prepared.get("provider") or "deepseek"))
    if prepared["maximum_estimated_cost_usd"] > args.max_deepseek_cost:
        raise SystemExit("prepared DeepSeek run exceeds the execution cost guard")
    api_key = load_env_value(provider["api_key_name"], args.dotenv)
    if not api_key:
        raise SystemExit(
            f"{provider['api_key_name']} is not set and was not found in the configured dotenv file"
        )
    output_path = run_dir / "deepseek_output.jsonl"
    if output_path.exists() and not args.resubmit:
        raise SystemExit(f"DeepSeek output already exists: {output_path}; refusing accidental duplicate spend")
    requests = read_jsonl(run_dir / "deepseek_requests.jsonl")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(call_deepseek, row, api_key, provider["base_url"], args.retries)
            for row in requests
        ]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    write_jsonl(output_path, sorted(results, key=lambda row: row["custom_id"]))
    failures = sum(bool(row.get("error")) for row in results)
    prompt_tokens = sum(int(((row.get("response") or {}).get("usage") or {}).get("prompt_tokens") or 0) for row in results)
    completion_tokens = sum(int(((row.get("response") or {}).get("usage") or {}).get("completion_tokens") or 0) for row in results)
    reported_provider_cost = sum(
        float(((row.get("response") or {}).get("usage") or {}).get("cost") or 0)
        for row in results
    )
    estimated_token_cost = (
        prompt_tokens / 1_000_000 * provider["input_price"]
        + completion_tokens / 1_000_000 * provider["output_price"]
    )
    usage = {
        "provider": prepared.get("provider", "deepseek"),
        "model": prepared.get("model", provider["model"]),
        "requests": len(results),
        "failures": failures,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reported_provider_cost_usd": round(reported_provider_cost, 6),
        "actual_cost_usd": round(reported_provider_cost or estimated_token_cost, 6),
        "output": str(output_path),
    }
    write_json(run_dir / "deepseek_usage.json", usage)
    print(json.dumps(usage, indent=2))
    return 1 if failures else 0


def normalize_deepseek_judgment(content: str) -> dict[str, Any] | None:
    try:
        judgment = json.loads(content)
        if isinstance(judgment, dict) and isinstance(judgment.get(".json"), str):
            judgment = json.loads(judgment[".json"])
        elif isinstance(judgment, dict) and isinstance(judgment.get("object"), dict):
            judgment = judgment["object"]
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(judgment, dict):
        return None
    for dotted_key in (".relationship", ".confidence"):
        if dotted_key in judgment:
            judgment[dotted_key[1:]] = judgment.pop(dotted_key)
    if judgment.get("relationship") not in RELATIONSHIPS:
        return None
    if judgment.get("confidence") not in {"high", "medium", "low"}:
        return None
    difference = judgment.get("decisive_difference")
    if difference is not None and not isinstance(difference, str):
        return None
    return {
        "relationship": judgment["relationship"],
        "confidence": judgment["confidence"],
        "decisive_difference": difference,
    }


def combined_deepseek_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = {row["custom_id"]: row for row in read_jsonl(run_dir / "deepseek_output.jsonl")}
    retry_path = run_dir / "deepseek_retry_output.jsonl"
    if retry_path.exists():
        rows.update({row["custom_id"]: row for row in read_jsonl(retry_path)})
    return [rows[custom_id] for custom_id in sorted(rows)]


def deepseek_coverage(run_dir: Path) -> dict[str, Any]:
    expected = {row["custom_id"] for row in read_jsonl(run_dir / "deepseek_request_map.jsonl")}
    rows = combined_deepseek_rows(run_dir)
    returned = {row["custom_id"] for row in rows}
    valid = 0
    transport_errors = 0
    invalid_ids = []
    for row in rows:
        if row.get("error") or not row.get("response"):
            transport_errors += 1
            invalid_ids.append(row["custom_id"])
            continue
        try:
            content = row["response"]["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            invalid_ids.append(row["custom_id"])
            continue
        if normalize_deepseek_judgment(content) is None:
            invalid_ids.append(row["custom_id"])
        else:
            valid += 1
    return {
        "expected": len(expected),
        "returned": len(returned),
        "valid_judgments": valid,
        "transport_errors": transport_errors,
        "missing_ids": sorted(expected - returned),
        "unexpected_ids": sorted(returned - expected),
        "invalid_ids": sorted(invalid_ids),
    }


def retry_invalid_deepseek(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    prepared = read_json(run_dir / "deepseek_prepare_summary.json")
    if prepared["maximum_estimated_cost_usd"] > args.max_deepseek_cost:
        raise SystemExit("prepared DeepSeek run exceeds the retry cost guard")
    provider = judge_provider_config(str(prepared.get("provider") or "deepseek"))
    api_key = load_env_value(provider["api_key_name"], args.dotenv)
    if not api_key:
        raise SystemExit(f"{provider['api_key_name']} is unavailable")
    coverage = deepseek_coverage(run_dir)
    invalid_ids = set(coverage["missing_ids"] + coverage["invalid_ids"])
    requests = [
        row for row in read_jsonl(run_dir / "deepseek_requests.jsonl") if row["custom_id"] in invalid_ids
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(call_deepseek, row, api_key, provider["base_url"], args.retries)
            for row in requests
        ]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    write_jsonl(run_dir / "deepseek_retry_output.jsonl", sorted(results, key=lambda row: row["custom_id"]))
    usage_rows = [((row.get("response") or {}).get("usage") or {}) for row in results]
    usage = {
        "requests": len(results),
        "failures": sum(bool(row.get("error")) for row in results),
        "reported_provider_cost_usd": round(sum(float(row.get("cost") or 0) for row in usage_rows), 6),
        "coverage": deepseek_coverage(run_dir),
    }
    write_json(run_dir / "deepseek_retry_usage.json", usage)
    print(json.dumps(usage, indent=2, sort_keys=True))
    return 0 if not usage["coverage"]["invalid_ids"] else 1


def parse_deepseek_outputs(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    mapping = {row["custom_id"]: row for row in read_jsonl(run_dir / "deepseek_request_map.jsonl")}
    parsed = {}
    for row in combined_deepseek_rows(run_dir):
        if row.get("error") or not row.get("response"):
            continue
        try:
            content = row["response"]["choices"][0]["message"]["content"]
            judgment = normalize_deepseek_judgment(content)
        except (KeyError, IndexError, TypeError):
            continue
        if judgment is None:
            continue
        key = tuple(mapping[row["custom_id"]]["pair_key"])
        parsed[key] = {**judgment, "custom_id": row["custom_id"]}
    return parsed


def build_safe_identity_clusters(
    decisions: list[dict[str, Any]], max_cluster_size: int = 12
) -> tuple[list[dict[str, Any]], set[frozenset[str]]]:
    parent: dict[str, str] = {}
    members: dict[str, set[str]] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        members.setdefault(item, {item})
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    observed = {
        frozenset((str(row["left_candidate_id"]), str(row["right_candidate_id"]))): row
        for row in decisions
    }
    approved = sorted(
        (row for row in decisions if row["decision_status"] == "approved_exact_alias"),
        key=lambda row: (int(row["left_index"]), int(row["right_index"])),
    )
    rejected_edges: set[frozenset[str]] = set()
    for row in approved:
        left_id = str(row["left_candidate_id"])
        right_id = str(row["right_candidate_id"])
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root == right_root:
            continue
        combined = members[left_root] | members[right_root]
        blocked = len(combined) > max_cluster_size
        if not blocked:
            for left_member in members[left_root]:
                for right_member in members[right_root]:
                    known = observed.get(frozenset((left_member, right_member)))
                    if known and known["decision_status"] != "approved_exact_alias":
                        blocked = True
                        break
                if blocked:
                    break
        edge_key = frozenset((left_id, right_id))
        if blocked:
            rejected_edges.add(edge_key)
            continue
        parent[right_root] = left_root
        members[left_root] = combined
        members.pop(right_root, None)

    clusters = []
    for component in sorted((group for group in members.values() if len(group) > 1), key=lambda group: sorted(group)):
        clusters.append(
            {
                "cluster_id": stable_id("llm_cluster", sorted(component)),
                "candidate_ids": sorted(component),
                "size": len(component),
            }
        )
    return clusters, rejected_edges


def finalize(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    consensus = read_jsonl(run_dir / "luna_consensus.jsonl")
    record_labels = {
        str(row["candidate_id"]): row for row in read_jsonl(run_dir / "luna_record_labels.jsonl")
    }
    deepseek_path = run_dir / "deepseek_output.jsonl"
    deepseek = parse_deepseek_outputs(run_dir) if deepseek_path.exists() else {}
    audit_coverage = deepseek_coverage(run_dir) if deepseek_path.exists() else None
    decisions = []
    for row in consensus:
        key = (str(row["left_candidate_id"]), str(row["right_candidate_id"]))
        audit = deepseek.get(key)
        relationship = row["relationship"]
        acceptance_violations = list(row["structural_violations"])
        if args.accept_high_confidence_luna:
            left_label = record_labels.get(str(row["left_candidate_id"])) or {}
            right_label = record_labels.get(str(row["right_candidate_id"])) or {}
            exercise_kinds = {"atomic_exercise", "compound_exercise"}
            acceptance_violations = explicit_name_conflicts(
                str(row.get("left_name") or ""), str(row.get("right_name") or "")
            )
            if left_label.get("kind") not in exercise_kinds or right_label.get("kind") not in exercise_kinds:
                acceptance_violations.append("non_exercise_identity")
        if relationship == "exact_alias":
            if acceptance_violations:
                status = "review"
                reason = "explicit_identity_modifier_conflict"
            elif not row.get("high_confidence"):
                status = "review"
                reason = "low_luna_confidence"
            elif args.accept_high_confidence_luna:
                status = "approved_exact_alias"
                reason = "high_confidence_two_pass_luna"
            elif audit and audit.get("relationship") == "exact_alias" and audit.get("confidence") == "high":
                status = "approved_exact_alias"
                reason = "cross_model_consensus"
            elif audit:
                status = "review"
                reason = "cross_model_disagreement"
            else:
                status = "awaiting_deepseek"
                reason = "independent_audit_required"
        elif relationship == "disagreement":
            status = "review"
            reason = "luna_role_reversal_disagreement"
        else:
            status = "typed_relation"
            reason = "luna_consensus"
        decisions.append(
            {
                **row,
                "acceptance_violations": acceptance_violations,
                "deepseek_audit": audit,
                "decision_status": status,
                "decision_reason": reason,
            }
        )
    proposed_clusters, rejected_edges = build_safe_identity_clusters(decisions, args.max_cluster_size)
    for row in decisions:
        edge_key = frozenset((str(row["left_candidate_id"]), str(row["right_candidate_id"])))
        if edge_key in rejected_edges and row["decision_status"] == "approved_exact_alias":
            row["decision_status"] = "review"
            row["decision_reason"] = "dangerous_cluster_bridge"
    counts: dict[str, int] = defaultdict(int)
    for row in decisions:
        counts[row["decision_status"]] += 1
    report = {
        "run_id": read_json(run_dir / "run_manifest.json")["run_id"],
        "created_at": utc_timestamp(),
        "prompt_version": PROMPT_VERSION,
        "report_only": True,
        "approval_mode": (
            "high_confidence_two_pass_luna"
            if args.accept_high_confidence_luna
            else "luna_plus_independent_audit"
        ),
        "deepseek_complete": bool(
            audit_coverage
            and audit_coverage["valid_judgments"] == audit_coverage["expected"]
            and not audit_coverage["missing_ids"]
            and not audit_coverage["unexpected_ids"]
        ),
        "deepseek_coverage": audit_coverage,
        "max_cluster_size": args.max_cluster_size,
        "proposed_identity_clusters": proposed_clusters,
        "summary": dict(sorted(counts.items())),
        "decisions": decisions,
    }
    write_json(run_dir / "dedupe_report.json", report)
    print(json.dumps({**report["summary"], "report": str(run_dir / "dedupe_report.json")}, indent=2, sort_keys=True))
    return 0


def applied_candidate_summary(candidate: dict[str, Any], canonical_name: str) -> dict[str, Any]:
    return {
        "id": candidate["candidate_id"],
        "record_index": candidate.get("record_index"),
        "move_index": candidate.get("move_index"),
        "raw_name": candidate.get("span_text") or candidate.get("clean_name") or "",
        "canonical_name": canonical_name,
        "normalized_key": canonical_name.replace(" ", "-"),
        "title": candidate.get("title") or "",
        "category": candidate.get("category") or "",
        "equipment": candidate.get("equipment") or [],
        "focus": candidate.get("focus") or [],
        "source_domain": candidate.get("source_domain") or "",
        "source_url": candidate.get("source_url") or "",
        "source_type": candidate.get("source_type") or "",
        "collection_batch": candidate.get("collection_batch") or "",
        "moves_source": candidate.get("moves_source") or "",
        "duration_minutes": candidate.get("duration_minutes"),
        "one_move_record": bool(candidate.get("one_move_record")),
        "exercise_source_record": bool(candidate.get("exercise_source_record")),
    }


def canonical_name_for_cluster(
    candidate_ids: list[str],
    candidates: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    baseline_names: dict[str, str] | None = None,
) -> str:
    baseline_names = baseline_names or {}
    existing = [
        str(baseline_names.get(candidate_id) or candidates[candidate_id].get("clean_name") or "").strip()
        for candidate_id in candidate_ids
    ]
    existing = [name for name in existing if name]
    if existing:
        counts: dict[str, int] = defaultdict(int)
        for name in existing:
            counts[name] += 1
        forms = set(existing)
        singulars = {
            name
            for name in forms
            if f"{name}s" in forms
            or f"{name}es" in forms
            or (name.endswith("y") and f"{name[:-1]}ies" in forms)
        }
        if singulars:
            return min(singulars, key=lambda name: (-counts[name], -len(name), name))
        return min(counts, key=lambda name: (-counts[name], -len(name), name))
    names = [str(candidates[candidate_id].get("clean_name") or "").strip() for candidate_id in candidate_ids]
    names = [name for name in names if name]
    if names:
        counts: dict[str, int] = defaultdict(int)
        for name in names:
            counts[name] += 1
        # Keep identity-bearing modifiers. canonical_base is deliberately a
        # movement-family label and would flatten distinctions such as
        # single-arm, goblet, or loaded versus unloaded variants.
        return min(counts, key=lambda name: (-counts[name], -len(name), name))
    bases = [
        str(labels[candidate_id].get("canonical_base") or "").strip()
        for candidate_id in candidate_ids
        if candidate_id in labels
    ]
    return min((base for base in bases if base), key=lambda base: (-len(base), base))


def build_applied_cluster_report(
    report: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    baseline_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidates = {str(row["candidate_id"]): row for row in candidate_rows if row.get("accepted")}
    labels = {str(row["candidate_id"]): row for row in label_rows}
    baseline_names = {
        str(record["id"]): str(record.get("canonical_name") or "")
        for cluster in (baseline_report or {}).get("clusters") or []
        for record in cluster.get("records") or []
        if record.get("id")
    }
    parent = {candidate_id: candidate_id for candidate_id in candidates}

    def find(candidate_id: str) -> str:
        while parent[candidate_id] != candidate_id:
            parent[candidate_id] = parent[parent[candidate_id]]
            candidate_id = parent[candidate_id]
        return candidate_id

    def union(candidate_ids: list[str]) -> None:
        if len(candidate_ids) < 2:
            return
        root = find(candidate_ids[0])
        for candidate_id in candidate_ids[1:]:
            other_root = find(candidate_id)
            if other_root != root:
                parent[other_root] = root

    approved_members: set[str] = set()
    llm_memberships: dict[str, list[str]] = defaultdict(list)
    for proposed in report.get("proposed_identity_clusters") or []:
        candidate_ids = [str(value) for value in proposed.get("candidate_ids") or []]
        if len(candidate_ids) < 2 or any(candidate_id not in candidates for candidate_id in candidate_ids):
            raise ValueError(f"invalid proposed cluster {proposed.get('cluster_id')}")
        overlap = approved_members.intersection(candidate_ids)
        if overlap:
            raise ValueError(f"candidate appears in multiple clusters: {sorted(overlap)}")
        approved_members.update(candidate_ids)
        union(candidate_ids)
        for candidate_id in candidate_ids:
            llm_memberships[candidate_id].append(str(proposed["cluster_id"]))

    exact_name_groups: dict[str, list[str]] = defaultdict(list)
    for candidate_id, canonical_name in baseline_names.items():
        label = labels.get(candidate_id) or {}
        if candidate_id in candidates and label.get("kind") in {"atomic_exercise", "compound_exercise"}:
            exact_name_groups[canonical_name].append(candidate_id)
    for candidate_ids in exact_name_groups.values():
        union(candidate_ids)

    components: dict[str, list[str]] = defaultdict(list)
    for candidate_id in candidates:
        components[find(candidate_id)].append(candidate_id)

    clusters = []
    assigned: set[str] = set()
    for candidate_ids in components.values():
        if len(candidate_ids) < 2:
            continue
        candidate_ids = sorted(candidate_ids)
        assigned.update(candidate_ids)
        canonical_name = canonical_name_for_cluster(candidate_ids, candidates, labels, baseline_names)
        records = [applied_candidate_summary(candidates[candidate_id], canonical_name) for candidate_id in candidate_ids]
        keeper = min(records, key=lambda row: (len(str(row["raw_name"])), str(row["raw_name"]), str(row["id"])))
        llm_cluster_ids = sorted(
            {cluster_id for candidate_id in candidate_ids for cluster_id in llm_memberships.get(candidate_id, [])}
        )
        clusters.append(
            {
                "size": len(records),
                "keeper": keeper["id"],
                "keeper_record_index": keeper["record_index"],
                "auto_apply": True,
                "removable_one_move_record_indexes": [],
                "records": records,
                "pairs": [],
                "llm_cluster_ids": llm_cluster_ids,
                "deterministic_exact_name": any(
                    len(exact_name_groups.get(baseline_names.get(candidate_id, ""), [])) > 1
                    for candidate_id in candidate_ids
                ),
            }
        )
    clusters.sort(key=lambda row: (-int(row["size"]), str(row["llm_cluster_ids"])))
    return {
        "candidate_count": len(candidates),
        "candidate_pair_count": len(report.get("decisions") or []),
        "cluster_count": len(clusters),
        "candidates_in_clusters": len(assigned),
        "removable_one_move_records": 0,
        "auto_apply_removable_one_move_records": 0,
        "clusters": clusters,
        "settings": {
            "source": "llm_exercise_dedupe",
            "source_run_id": report.get("run_id"),
            "source_created_at": report.get("created_at"),
            "prompt_version": report.get("prompt_version"),
            "policy": "deterministic_exact_name_plus_approved_exact_alias",
            "proposed_cluster_count": len(report.get("proposed_identity_clusters") or []),
            "canonical_exact_consolidation": True,
            "deterministic_record_gate": "luna_atomic_or_compound_exercise",
        },
    }


def build_review_sample(report: dict[str, Any], per_reason: int = 2) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report.get("decisions") or []:
        if row.get("decision_status") == "review" and row.get("tier") != "gold":
            grouped[str(row.get("decision_reason") or "unknown")].append(row)
    cases = []
    for reason in sorted(grouped):
        ranked = sorted(
            grouped[reason],
            key=lambda row: hashlib.sha1(
                f"{row.get('left_candidate_id')}:{row.get('right_candidate_id')}".encode()
            ).hexdigest(),
        )
        for row in ranked[:per_reason]:
            audit = row.get("deepseek_audit") or {}
            cases.append(
                {
                    "case_id": stable_id("review", [row.get("left_candidate_id"), row.get("right_candidate_id")]),
                    "reason": reason,
                    "left": row.get("left_name"),
                    "right": row.get("right_name"),
                    "left_candidate_id": row.get("left_candidate_id"),
                    "right_candidate_id": row.get("right_candidate_id"),
                    "luna_relationship": row.get("relationship"),
                    "deepseek_relationship": audit.get("relationship"),
                    "decisive_difference": audit.get("decisive_difference"),
                    "feedback": None,
                }
            )
    return {
        "source_run_id": report.get("run_id"),
        "instructions": "Set feedback to merge, keep_separate, or unsure, and optionally add notes.",
        "cases": cases,
    }


def apply_approved_clusters(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    report = read_json(run_dir / "dedupe_report.json")
    coverage = report.get("deepseek_coverage") or {}
    luna_only = report.get("approval_mode") == "high_confidence_two_pass_luna"
    if not report.get("report_only") or (not luna_only and not report.get("deepseek_complete")):
        raise ValueError("dedupe report is not a complete report-only run")
    if not luna_only and (
        coverage.get("expected") != coverage.get("valid_judgments") or coverage.get("invalid_ids")
    ):
        raise ValueError("dedupe report does not have complete valid judge coverage")
    if any(row.get("decision_status") == "awaiting_deepseek" for row in report.get("decisions") or []):
        raise ValueError("dedupe report still contains decisions awaiting independent audit")

    candidates_path = args.candidates.resolve()
    labels_path = run_dir / "luna_record_labels.jsonl"
    output_path = args.output.resolve()
    review_path = args.review_sample.resolve()
    canonical_source = args.canonical_source.resolve() if args.canonical_source else output_path
    baseline_report = read_json(canonical_source) if canonical_source.exists() else None
    applied = build_applied_cluster_report(
        report,
        read_jsonl(candidates_path),
        read_jsonl(labels_path),
        baseline_report,
    )
    review = build_review_sample(report, per_reason=args.review_per_reason)

    backup_dir = args.backups_dir.resolve() / f"llm-exercise-dedupe-{utc_timestamp()}"
    backup_targets = [
        output_path,
        ROOT / "data" / "pipeline" / "03_exercise_metadata.jsonl",
        DEFAULT_RELEASE_DB,
        ROOT / "data" / "canonical" / "catalog.json",
        ROOT / "data" / "canonical" / "exercises.json",
        ROOT / "data" / "canonical" / "workout_exercises.json",
        ROOT / "summary.html",
        ROOT / "index.html",
        ROOT / "navigator.html",
    ]
    backup_dir.mkdir(parents=True, exist_ok=False)
    backed_up = []
    for path in backup_targets:
        if path.exists():
            relative = path.resolve().relative_to(ROOT)
            destination = backup_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            backed_up.append(str(relative))
    write_json(backup_dir / "backup_manifest.json", {"created_at": utc_timestamp(), "files": backed_up})
    write_json(output_path, applied)
    write_json(review_path, review)
    print(
        json.dumps(
            {
                "backup_dir": str(backup_dir),
                "clusters_applied": applied["cluster_count"],
                "candidates_clustered": applied["candidates_in_clusters"],
                "output": str(output_path),
                "review_cases": len(review["cases"]),
                "review_sample": str(review_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def normalized_family_name(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def apply_family_catalog(args: argparse.Namespace) -> int:
    """Replace prescription-level identities with Luna's compact movement-family catalog."""
    candidates = accepted_candidates(args.candidates)
    labels = {str(row["candidate_id"]): row for row in read_jsonl(args.labels)}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    exercise_kinds = {"atomic_exercise", "compound_exercise"}
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        label = labels.get(candidate_id) or {}
        family_name = normalized_family_name(label.get("canonical_base"))
        kind = str(label.get("kind") or "unlabeled")
        if kind in exercise_kinds and family_name:
            key = ("exercise", family_name)
        elif kind == "non_exercise_noise":
            key = (kind, "non exercise noise")
        elif kind == "transition_or_instruction":
            key = (kind, "workout instruction")
        else:
            fallback = normalized_family_name(candidate.get("clean_name") or candidate.get("span_text"))
            key = (kind, fallback or candidate_id)
        groups[key].append(candidate)

    clusters = []
    exercise_family_count = 0
    fallback_group_counts: dict[str, int] = defaultdict(int)
    for (kind, canonical_name), members in sorted(groups.items()):
        if kind == "exercise":
            exercise_family_count += 1
        else:
            fallback_group_counts[kind] += 1
        candidate_ids = sorted(str(row["candidate_id"]) for row in members)
        records = [applied_candidate_summary(row, canonical_name) for row in members]
        keeper = min(records, key=lambda row: (len(str(row["raw_name"])), str(row["raw_name"]), str(row["id"])))
        clusters.append(
            {
                "size": len(records),
                "keeper": keeper["id"],
                "keeper_record_index": keeper["record_index"],
                "auto_apply": True,
                "removable_one_move_record_indexes": [],
                "records": records,
                "pairs": [],
                "llm_cluster_ids": [stable_id("family", [kind, canonical_name])],
                "deterministic_exact_name": False,
                "catalog_kind": kind,
                "candidate_ids": candidate_ids,
            }
        )
    clusters.sort(key=lambda row: (-int(row["size"]), str(row["llm_cluster_ids"])))
    report = {
        "candidate_count": len(candidates),
        "candidate_pair_count": 0,
        "cluster_count": len(clusters),
        "candidates_in_clusters": len(candidates),
        "removable_one_move_records": 0,
        "auto_apply_removable_one_move_records": 0,
        "clusters": clusters,
        "settings": {
            "source": "luna_canonical_base_family_catalog",
            "identity_level": "movement_family",
            "exercise_family_count": exercise_family_count,
            "fallback_group_counts": dict(sorted(fallback_group_counts.items())),
            "workout_occurrences_preserved": True,
            "raw_move_names_preserved": True,
            "transitive_same_family_union": False,
        },
    }

    output_path = args.output.resolve()
    backup_dir = args.backups_dir.resolve() / f"exercise-family-catalog-{utc_timestamp()}"
    backup_targets = [
        output_path,
        ROOT / "data" / "pipeline" / "03_exercise_metadata.jsonl",
        DEFAULT_RELEASE_DB,
        ROOT / "data" / "canonical" / "catalog.json",
        ROOT / "data" / "canonical" / "exercises.json",
        ROOT / "data" / "canonical" / "workout_exercises.json",
        ROOT / "summary.html",
        ROOT / "index.html",
        ROOT / "navigator.html",
    ]
    backup_dir.mkdir(parents=True, exist_ok=False)
    backed_up = []
    for path in backup_targets:
        if path.exists():
            relative = path.resolve().relative_to(ROOT)
            destination = backup_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            backed_up.append(str(relative))
    write_json(backup_dir / "backup_manifest.json", {"created_at": utc_timestamp(), "files": backed_up})
    write_json(output_path, report)
    print(
        json.dumps(
            {
                "backup_dir": str(backup_dir),
                "catalog_groups": len(clusters),
                "exercise_families": exercise_family_count,
                "fallback_groups": dict(sorted(fallback_group_counts.items())),
                "output": str(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def validate_family_catalog(args: argparse.Namespace) -> int:
    candidates = accepted_candidates(args.candidates)
    labels = {str(row["candidate_id"]): row for row in read_jsonl(args.labels)}
    report = read_json(args.clusters)
    accepted_ids = {str(row["candidate_id"]) for row in candidates}
    seen: dict[str, str] = {}
    duplicate_ids = []
    family_mismatches = []
    for cluster in report.get("clusters") or []:
        for record in cluster.get("records") or []:
            candidate_id = str(record.get("id") or "")
            if candidate_id in seen:
                duplicate_ids.append(candidate_id)
            seen[candidate_id] = str(record.get("canonical_name") or "")
            label = labels.get(candidate_id) or {}
            expected = normalized_family_name(label.get("canonical_base"))
            if label.get("kind") in {"atomic_exercise", "compound_exercise"} and expected:
                actual = normalized_family_name(record.get("canonical_name"))
                if actual != expected:
                    family_mismatches.append(
                        {"candidate_id": candidate_id, "expected": expected, "actual": actual}
                    )
    missing_ids = sorted(accepted_ids - set(seen))
    unexpected_ids = sorted(set(seen) - accepted_ids)
    expected_families = {
        normalized_family_name(row.get("canonical_base"))
        for row in labels.values()
        if row.get("kind") in {"atomic_exercise", "compound_exercise"}
        and normalized_family_name(row.get("canonical_base"))
    }

    with sqlite3.connect(args.database) as database:
        database_counts = {
            "workouts": int(database.execute("SELECT COUNT(*) FROM workouts").fetchone()[0]),
            "exercises": int(database.execute("SELECT COUNT(*) FROM exercises").fetchone()[0]),
            "workout_exercises": int(database.execute("SELECT COUNT(*) FROM workout_exercises").fetchone()[0]),
        }
        foreign_key_errors = len(database.execute("PRAGMA foreign_key_check").fetchall())

    workout_preservation = None
    if args.baseline_database:
        def workout_snapshot(path: Path) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
            with sqlite3.connect(path) as database:
                workouts = database.execute(
                    "SELECT id, title, moves_json FROM workouts ORDER BY id"
                ).fetchall()
                occurrences = database.execute(
                    """SELECT workout_id, position, raw_name FROM workout_exercises
                    ORDER BY workout_id, position, raw_name"""
                ).fetchall()
            return workouts, occurrences

        baseline_workouts, baseline_occurrences = workout_snapshot(args.baseline_database)
        current_workouts, current_occurrences = workout_snapshot(args.database)
        workout_preservation = {
            "workouts_identical": baseline_workouts == current_workouts,
            "raw_occurrences_identical": baseline_occurrences == current_occurrences,
            "baseline_workouts": len(baseline_workouts),
            "current_workouts": len(current_workouts),
            "baseline_occurrences": len(baseline_occurrences),
            "current_occurrences": len(current_occurrences),
        }

    settings = report.get("settings") or {}
    checks = {
        "family_mode": settings.get("identity_level") == "movement_family",
        "candidate_coverage": not missing_ids and not unexpected_ids and not duplicate_ids,
        "canonical_base_fidelity": not family_mismatches,
        "exercise_family_count": int(settings.get("exercise_family_count") or 0) == len(expected_families),
        "foreign_keys": foreign_key_errors == 0,
        "workouts_preserved": workout_preservation is None
        or (
            workout_preservation["workouts_identical"]
            and workout_preservation["raw_occurrences_identical"]
        ),
    }
    result = {
        "ok": all(checks.values()),
        "checks": checks,
        "accepted_candidates": len(accepted_ids),
        "catalog_groups": len(report.get("clusters") or []),
        "exercise_families": len(expected_families),
        "database": database_counts,
        "foreign_key_errors": foreign_key_errors,
        "missing_candidate_ids": missing_ids[:20],
        "unexpected_candidate_ids": unexpected_ids[:20],
        "duplicate_candidate_ids": sorted(set(duplicate_ids))[:20],
        "family_mismatches": family_mismatches[:20],
        "workout_preservation": workout_preservation,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


def add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dotenv", type=Path, default=DEFAULT_DOTENV)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Build a cost-guarded Luna Batch JSONL file.")
    prepare_parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    prepare_parser.add_argument("--pair-report", type=Path, default=DEFAULT_PAIR_REPORT)
    prepare_parser.add_argument("--gold-clusters", type=Path, default=DEFAULT_GOLD_CLUSTERS)
    prepare_parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUNS_DIR / f"run-{utc_timestamp()}")
    prepare_parser.add_argument("--record-chunk-size", type=int, default=8)
    prepare_parser.add_argument("--pair-neighborhood-size", type=int, default=12)
    prepare_parser.add_argument("--max-records", type=int, default=0, help="Pilot limit; zero means all accepted records.")
    prepare_parser.add_argument("--max-pairs", type=int, default=0, help="Pilot limit; zero means all report pairs.")
    prepare_parser.add_argument("--seed", type=int, default=260801)
    prepare_parser.add_argument("--max-luna-cost", type=float, default=12.0)
    prepare_parser.add_argument("--gold-only", action="store_true")
    prepare_parser.add_argument("--skip-gold", action="store_true")
    prepare_parser.add_argument(
        "--skip-records",
        action="store_true",
        help="Skip occurrence labeling when an active-learning round only needs pair judgments.",
    )
    prepare_parser.add_argument("--overwrite", action="store_true")
    prepare_parser.set_defaults(func=prepare)

    submit_parser = subparsers.add_parser("submit-luna", help="Upload and submit the prepared OpenAI Batch job.")
    add_common_run_args(submit_parser)
    submit_parser.add_argument("--max-luna-cost", type=float, default=12.0)
    submit_parser.add_argument("--resubmit", action="store_true")
    submit_parser.set_defaults(func=submit_luna)

    direct_parser = subparsers.add_parser(
        "run-luna-direct", help="Run a prepared Luna job synchronously with bounded concurrency."
    )
    add_common_run_args(direct_parser)
    direct_parser.add_argument("--concurrency", type=int, default=12)
    direct_parser.add_argument("--retries", type=int, default=2)
    direct_parser.add_argument("--max-luna-cost", type=float, default=6.0)
    direct_parser.add_argument("--resubmit", action="store_true")
    direct_parser.set_defaults(func=run_luna_direct)

    status_parser = subparsers.add_parser("status-luna", help="Fetch the current OpenAI Batch status.")
    add_common_run_args(status_parser)
    status_parser.set_defaults(func=status_luna)

    retrieve_parser = subparsers.add_parser("retrieve-luna", help="Download and parse a completed Luna Batch job.")
    add_common_run_args(retrieve_parser)
    retrieve_parser.set_defaults(func=retrieve_luna)

    deepseek_prepare_parser = subparsers.add_parser("prepare-deepseek", help="Prepare independent audits for risky Luna decisions.")
    add_common_run_args(deepseek_prepare_parser)
    deepseek_prepare_parser.add_argument("--max-deepseek-cost", type=float, default=6.0)
    deepseek_prepare_parser.add_argument(
        "--provider", choices=("deepseek", "openrouter"), default="deepseek"
    )
    deepseek_prepare_parser.set_defaults(func=prepare_deepseek)

    deepseek_run_parser = subparsers.add_parser("run-deepseek", help="Run prepared DeepSeek audits with bounded concurrency.")
    add_common_run_args(deepseek_run_parser)
    deepseek_run_parser.add_argument("--concurrency", type=int, default=8)
    deepseek_run_parser.add_argument("--retries", type=int, default=2)
    deepseek_run_parser.add_argument("--max-deepseek-cost", type=float, default=6.0)
    deepseek_run_parser.add_argument("--resubmit", action="store_true")
    deepseek_run_parser.set_defaults(func=run_deepseek)

    deepseek_retry_parser = subparsers.add_parser(
        "retry-deepseek-invalid", help="Retry only missing or structurally invalid judge outputs."
    )
    add_common_run_args(deepseek_retry_parser)
    deepseek_retry_parser.add_argument("--concurrency", type=int, default=4)
    deepseek_retry_parser.add_argument("--retries", type=int, default=2)
    deepseek_retry_parser.add_argument("--max-deepseek-cost", type=float, default=6.0)
    deepseek_retry_parser.set_defaults(func=retry_invalid_deepseek)

    finalize_parser = subparsers.add_parser("finalize", help="Combine Luna consensus and optional DeepSeek audits into a report.")
    finalize_parser.add_argument("--run-dir", type=Path, required=True)
    finalize_parser.add_argument("--max-cluster-size", type=int, default=12)
    finalize_parser.add_argument(
        "--accept-high-confidence-luna",
        action="store_true",
        help="Approve structurally safe, high-confidence two-pass Luna exact aliases without a second provider.",
    )
    finalize_parser.set_defaults(func=finalize)

    apply_parser = subparsers.add_parser("apply", help="Back up generated artifacts and apply approved identity clusters.")
    apply_parser.add_argument("--run-dir", type=Path, required=True)
    apply_parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    apply_parser.add_argument("--output", type=Path, default=DEFAULT_APPLIED_CLUSTERS)
    apply_parser.add_argument(
        "--canonical-source",
        type=Path,
        help="Optional prior cluster report whose deterministic canonical names should be preserved.",
    )
    apply_parser.add_argument("--review-sample", type=Path, default=DEFAULT_REVIEW_SAMPLE)
    apply_parser.add_argument("--backups-dir", type=Path, default=DEFAULT_BACKUPS_DIR)
    apply_parser.add_argument("--review-per-reason", type=int, default=2)
    apply_parser.set_defaults(func=apply_approved_clusters)

    family_parser = subparsers.add_parser(
        "apply-family-catalog",
        help="Back up and replace canonical exercise identities with Luna movement families.",
    )
    family_parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    family_parser.add_argument("--labels", type=Path, default=DEFAULT_BASELINE_RECORD_LABELS)
    family_parser.add_argument("--output", type=Path, default=DEFAULT_APPLIED_CLUSTERS)
    family_parser.add_argument("--backups-dir", type=Path, default=DEFAULT_BACKUPS_DIR)
    family_parser.set_defaults(func=apply_family_catalog)

    family_validate_parser = subparsers.add_parser(
        "validate-family-catalog",
        help="Validate movement-family coverage and prove workouts were not slimmed.",
    )
    family_validate_parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    family_validate_parser.add_argument("--labels", type=Path, default=DEFAULT_BASELINE_RECORD_LABELS)
    family_validate_parser.add_argument("--clusters", type=Path, default=DEFAULT_APPLIED_CLUSTERS)
    family_validate_parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_CURATION_DB,
    )
    family_validate_parser.add_argument("--baseline-database", type=Path)
    family_validate_parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "pipeline" / "04_family_catalog_eval.json",
    )
    family_validate_parser.set_defaults(func=validate_family_catalog)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
