from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("llm_exercise_dedupe", ROOT / "scripts" / "llm_exercise_dedupe.py")
assert SPEC and SPEC.loader
dedupe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dedupe)


def candidate(candidate_id: str, name: str, index: int, *, duration: int = 30) -> dict[str, object]:
    return {
        "accepted": True,
        "candidate_id": candidate_id,
        "span_text": name,
        "clean_name": name.lower(),
        "record_index": index,
        "move_index": 0,
        "title": f"Workout {index}",
        "duration_minutes": duration,
        "category": "Strength",
        "equipment": [],
        "focus": ["full body"],
        "source_type": "youtube",
        "one_move_record": False,
    }


class LlmExerciseDedupeTests(unittest.TestCase):
    def test_role_reversal_normalizes_directional_relationships(self) -> None:
        self.assertEqual(dedupe.canonical_relationship("anchor_contains_candidate", 2, 5), "left_contains_right")
        self.assertEqual(dedupe.canonical_relationship("candidate_contains_anchor", 5, 2), "left_contains_right")
        self.assertEqual(dedupe.canonical_relationship("exact_alias", 5, 2), "exact_alias")

    def test_exact_alias_structural_conflicts_are_blocked(self) -> None:
        left = {
            "kind": "atomic_exercise",
            "components": [],
            "laterality": "left",
            "body_position": "standing",
            "stance": None,
            "load_position": None,
            "tempo": None,
            "impact": "low",
        }
        right = {**left, "laterality": "right"}
        self.assertEqual(dedupe.structural_violations(left, right, "exact_alias"), ["laterality_mismatch"])
        self.assertEqual(dedupe.structural_violations(left, right, "same_family_variant"), [])

    def test_non_exercise_records_cannot_form_identity_edges(self) -> None:
        noise = {
            "kind": "non_exercise_noise",
            "components": [],
            "laterality": None,
            "body_position": None,
            "stance": None,
            "load_position": None,
            "tempo": None,
            "impact": None,
        }
        self.assertIn("non_exercise_identity", dedupe.structural_violations(noise, noise, "exact_alias"))

    def test_safe_clusters_reject_a_variant_bridge(self) -> None:
        def decision(left: int, right: int, status: str) -> dict[str, object]:
            return {
                "left_index": left,
                "right_index": right,
                "left_candidate_id": f"cand-{left}",
                "right_candidate_id": f"cand-{right}",
                "decision_status": status,
            }

        decisions = [
            decision(0, 1, "approved_exact_alias"),
            decision(1, 2, "approved_exact_alias"),
            decision(0, 2, "typed_relation"),
        ]
        clusters, rejected = dedupe.build_safe_identity_clusters(decisions)
        self.assertEqual(clusters[0]["candidate_ids"], ["cand-0", "cand-1"])
        self.assertIn(frozenset(("cand-1", "cand-2")), rejected)

    def test_null_candidate_indexes_are_normalized(self) -> None:
        row = candidate("cand-null", "Switch Sides", 0)
        row["record_index"] = None
        row["move_index"] = None
        context = dedupe.candidate_context(row, {-1: [row]})
        self.assertEqual(context["candidate_id"], "cand-null")
        self.assertEqual(context["nearby_moves"], [])

    def test_prepare_builds_record_and_role_reversed_pair_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            candidates_path = temp / "candidates.jsonl"
            report_path = temp / "report.json"
            gold_path = temp / "gold.jsonl"
            run_dir = temp / "run"
            rows = [
                candidate("cand-a", "Glute Bridge", 0),
                candidate("cand-b", "Glute Bridges", 1),
                candidate("cand-c", "B-Stance Glute Bridge", 2),
            ]
            dedupe.write_jsonl(candidates_path, rows)
            dedupe.write_json(
                report_path,
                {
                    "candidate_count": 3,
                    "clusters": [
                        {
                            "pairs": [
                                {"left": 0, "right": 1},
                                {"left": 0, "right": 2},
                            ]
                        }
                    ],
                },
            )
            dedupe.write_jsonl(gold_path, [])
            args = argparse.Namespace(
                candidates=candidates_path,
                pair_report=report_path,
                gold_clusters=gold_path,
                run_dir=run_dir,
                record_chunk_size=2,
                pair_neighborhood_size=2,
                max_records=0,
                max_pairs=0,
                seed=7,
                max_luna_cost=1.0,
                provider="deepseek",
                gold_only=False,
                skip_gold=False,
                overwrite=False,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(dedupe.prepare(args), 0)
            manifest = dedupe.read_json(run_dir / "run_manifest.json")
            request_map = dedupe.read_jsonl(run_dir / "request_map.jsonl")
            requests = dedupe.read_jsonl(run_dir / "luna_batch_input.jsonl")
            self.assertEqual(manifest["selected_record_count"], 3)
            self.assertEqual(manifest["selected_pair_count"], 2)
            self.assertEqual({row.get("pass") for row in request_map if row["kind"] == "pair"}, {"a", "b"})
            pair_request = next(row for row in requests if row["custom_id"].startswith("pair-a-"))
            pair_payload = json.loads(pair_request["body"]["input"][1]["content"])
            self.assertEqual(pair_payload["anchor"]["candidate_id"], "a")
            self.assertTrue(all(row["candidate_id"].startswith("p") for row in pair_payload["candidates"]))
            self.assertLess(manifest["cost_estimate"]["pessimistic_total_cost_usd"], 1.0)

    def test_openrouter_judge_uses_the_newsbuddy_model_route(self) -> None:
        provider = dedupe.judge_provider_config("openrouter")
        self.assertEqual(provider["api_key_name"], "OPENROUTER_API_KEY")
        self.assertEqual(provider["model"], "deepseek/deepseek-v4-flash")
        self.assertFalse(provider["mode"]["reasoning"]["enabled"])

    def test_normalizes_openrouter_json_wrappers_conservatively(self) -> None:
        wrapped = json.dumps(
            {
                ".json": json.dumps(
                    {
                        "relationship": "exact_alias",
                        "confidence": "high",
                        "decisive_difference": None,
                    }
                )
            }
        )
        self.assertEqual(dedupe.normalize_deepseek_judgment(wrapped)["relationship"], "exact_alias")
        self.assertIsNone(dedupe.normalize_deepseek_judgment('{"type":"json_object"}'))
        self.assertIsNone(dedupe.normalize_deepseek_judgment('{"confidence":"high"}'))

    def test_collect_luna_requires_deepseek_for_exact_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            candidates_path = temp / "candidates.jsonl"
            run_dir = temp / "run"
            run_dir.mkdir()
            rows = [candidate("cand-a", "Glute Bridge", 0), candidate("cand-b", "Glute Bridges", 1)]
            dedupe.write_jsonl(candidates_path, rows)
            dedupe.write_json(run_dir / "run_manifest.json", {"candidates_path": str(candidates_path)})
            dedupe.write_jsonl(
                run_dir / "request_map.jsonl",
                [
                    {
                        "custom_id": "pair-a-00000",
                        "kind": "pair",
                        "pass": "a",
                        "anchor_candidate_id": "cand-a",
                        "candidate_ids": ["cand-b"],
                    },
                    {
                        "custom_id": "pair-b-00000",
                        "kind": "pair",
                        "pass": "b",
                        "anchor_candidate_id": "cand-b",
                        "candidate_ids": ["cand-a"],
                    },
                ],
            )

            def response(custom_id: str, anchor: str, other: str) -> dict[str, object]:
                payload = {
                    "anchor_candidate_id": anchor,
                    "judgments": [
                        {
                            "candidate_id": other,
                            "relationship": "exact_alias",
                            "confidence": "high",
                            "decisive_difference": None,
                        }
                    ],
                }
                return {
                    "custom_id": custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "id": f"resp-{custom_id}",
                            "model": "gpt-5.6-luna",
                            "usage": {"input_tokens": 100, "output_tokens": 20},
                            "output": [
                                {
                                    "type": "message",
                                    "content": [{"type": "output_text", "text": json.dumps(payload)}],
                                }
                            ],
                        },
                    },
                }

            dedupe.write_jsonl(
                run_dir / "luna_batch_output.jsonl",
                [response("pair-a-00000", "cand-a", "cand-b"), response("pair-b-00000", "cand-b", "cand-a")],
            )
            usage = dedupe.collect_luna(run_dir)
            consensus = dedupe.read_jsonl(run_dir / "luna_consensus.jsonl")
            self.assertEqual(usage["consensus_pairs"], 1)
            self.assertEqual(consensus[0]["relationship"], "exact_alias")
            self.assertTrue(consensus[0]["needs_deepseek"])

    def test_applied_report_contains_only_approved_cluster_members(self) -> None:
        rows = [candidate("cand-a", "DB RDL", 0), candidate("cand-b", "Dumbbell Romanian Deadlift", 1)]
        report = {
            "run_id": "test",
            "created_at": "now",
            "prompt_version": "test",
            "decisions": [{"decision_status": "approved_exact_alias"}],
            "proposed_identity_clusters": [
                {"cluster_id": "llm-1", "candidate_ids": ["cand-a", "cand-b"], "size": 2}
            ],
        }
        labels = [
            {"candidate_id": "cand-a", "canonical_base": "dumbbell romanian deadlift"},
            {"candidate_id": "cand-b", "canonical_base": "dumbbell romanian deadlift"},
        ]
        applied = dedupe.build_applied_cluster_report(report, rows, labels)
        self.assertEqual(applied["cluster_count"], 1)
        self.assertEqual(applied["candidates_in_clusters"], 2)
        self.assertEqual(
            {record["canonical_name"] for record in applied["clusters"][0]["records"]},
            {"dumbbell romanian deadlift"},
        )
        self.assertEqual(applied["clusters"][0]["removable_one_move_record_indexes"], [])

    def test_applied_report_consolidates_disconnected_exact_canonical_groups(self) -> None:
        rows = [candidate("cand-a", "Jumping Jack", 0), candidate("cand-b", "Jumping Jacks", 1), candidate("cand-c", "Jumping Jack", 2), candidate("cand-d", "Jumping Jacks", 3)]
        report = {
            "run_id": "test",
            "proposed_identity_clusters": [
                {"cluster_id": "llm-1", "candidate_ids": ["cand-a", "cand-b"]},
                {"cluster_id": "llm-2", "candidate_ids": ["cand-c", "cand-d"]},
            ],
        }
        baseline = {
            "clusters": [
                {"records": [{"id": candidate_id, "canonical_name": "jumping jack"} for candidate_id in ["cand-a", "cand-b", "cand-c", "cand-d"]]}
            ]
        }
        labels = [{"candidate_id": candidate_id, "kind": "atomic_exercise"} for candidate_id in ["cand-a", "cand-b", "cand-c", "cand-d"]]
        applied = dedupe.build_applied_cluster_report(report, rows, labels, baseline)
        self.assertEqual(applied["cluster_count"], 1)
        self.assertEqual(applied["clusters"][0]["size"], 4)

    def test_review_sample_excludes_typed_relations_and_approved_edges(self) -> None:
        report = {
            "run_id": "test",
            "decisions": [
                {"decision_status": "review", "decision_reason": "low_luna_confidence", "left_name": "A", "right_name": "B"},
                {"decision_status": "typed_relation", "decision_reason": "luna_consensus", "left_name": "C", "right_name": "D"},
                {"decision_status": "approved_exact_alias", "decision_reason": "cross_model_consensus", "left_name": "E", "right_name": "F"},
            ],
        }
        sample = dedupe.build_review_sample(report)
        self.assertEqual(len(sample["cases"]), 1)
        self.assertEqual(sample["cases"][0]["reason"], "low_luna_confidence")


if __name__ == "__main__":
    unittest.main()
