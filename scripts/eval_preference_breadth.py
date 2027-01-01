#!/usr/bin/env python3
"""Score and compare end-to-end preference alignment, exercise breadth, differentiation, and refresh randomness."""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "motion"))
import motion_pack  # noqa: E402


def load_metadata(repo: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    with open(repo / "ios/WorkoutCore/Sources/WorkoutCore/Resources/UnifiedRules.json") as f:
        unified_raw = json.load(f)
    unified = {m["exerciseID"]: m for m in unified_raw["moves"]}
    with open(repo / "ios/WorkoutBuddy/Resources/generation_rules.json") as f:
        gen_raw = json.load(f)
    gen_rules = {r["exerciseID"]: r for r in gen_raw["rules"]}
    with open(repo / "ios/WorkoutCore/Sources/WorkoutCore/Resources/DayRules.json") as f:
        day_rules = {r["exerciseID"]: r for r in json.load(f)}
    # Merge metadata for scoring, unioning exclusionTags like DayPlan.init
    merged: dict[str, dict[str, Any]] = {}
    for eid in set(gen_rules) | set(day_rules) | set(unified):
        m: dict[str, Any] = {}
        tags: set[str] = set()
        for src in (gen_rules.get(eid), day_rules.get(eid), unified.get(eid)):
            if src:
                m.update(src)
                tags.update(src.get("exclusionTags") or [])
        m["exclusionTags"] = sorted(tags)
        merged[eid] = m
    pack = (repo / "ios/WorkoutCore/Sources/WorkoutCore/Resources/MotionsPack.bin").read_bytes()
    demo_ids = set(motion_pack.workout_ids(pack))
    return unified, merged, demo_ids


def jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def shannon_perplexity(counts: collections.Counter[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return math.exp(h)


def check_prompt(
    prompt_spec: dict[str, Any],
    result: dict[str, Any],
    meta: dict[str, dict[str, Any]],
    results_by_id: dict[str, dict[str, Any]],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if result.get("error"):
        return False, [f"error:{result['error']}"]
    sessions = result.get("sessions", [])
    if len(sessions) != 4:
        return False, [f"expected_4_sessions_got_{len(sessions)}"]

    checks = prompt_spec.get("checks", {})
    strength_sessions = [s for s in sessions if s["kind"] == "strength"]
    hiit_sessions = [s for s in sessions if s["kind"] == "hiit"]
    z2_sessions = [s for s in sessions if s["kind"] == "zone2"]

    all_workout_ids = [item["id"] for s in sessions for item in s["items"]]
    all_warmup_ids = [wid for s in sessions for wid in s.get("warmupIDs", [])]
    strength_ids = [item["id"] for s in strength_sessions for item in s["items"]]
    hiit_ids = [item["id"] for s in hiit_sessions for item in s["items"]]
    z2_ids = [item["id"] for s in z2_sessions for item in s["items"]]

    # Hard tag exclusions (workouts + warmups)
    for tag in checks.get("forbidTags", []):
        bad_w = [eid for eid in all_workout_ids if tag in meta.get(eid, {}).get("exclusionTags", [])]
        bad_wu = [eid for eid in all_warmup_ids if tag in meta.get(eid, {}).get("exclusionTags", [])]
        if bad_w:
            reasons.append(f"workout_tag_leak({tag}):{bad_w}")
        if bad_wu:
            reasons.append(f"warmup_tag_leak({tag}):{bad_wu}")

    # Hard pattern exclusions
    for pat in checks.get("forbidPatterns", []):
        bad_w = [eid for eid in all_workout_ids if meta.get(eid, {}).get("pattern") == pat]
        bad_wu = [eid for eid in all_warmup_ids if meta.get(eid, {}).get("pattern") == pat]
        if bad_w:
            reasons.append(f"workout_pattern_leak({pat}):{bad_w}")
        if bad_wu:
            reasons.append(f"warmup_pattern_leak({pat}):{bad_wu}")

    # High-impact exclusion
    if checks.get("forbidHighImpact"):
        bad_w = [eid for eid in all_workout_ids if meta.get(eid, {}).get("impact") == "high"]
        bad_wu = [eid for eid in all_warmup_ids if meta.get(eid, {}).get("impact") == "high"]
        if bad_w:
            reasons.append(f"high_impact_workout_leak:{bad_w}")
        if bad_wu:
            reasons.append(f"high_impact_warmup_leak:{bad_wu}")

    # Allowed equipment subset
    if "allowedEquipment" in checks:
        allowed = set(checks["allowedEquipment"])
        for s in sessions:
            for item in s["items"]:
                eq = set(meta.get(item["id"], {}).get("requiredEquipment", item.get("equipment", [])))
                if not eq.issubset(allowed):
                    reasons.append(f"equipment_leak({s['day']}:{item['id']}:{sorted(eq)})")
            for wid in s.get("warmupIDs", []):
                eq = set(meta.get(wid, {}).get("requiredEquipment", ["Bodyweight"]))
                if not eq.issubset(allowed):
                    reasons.append(f"warmup_equipment_leak({s['day']}:{wid}:{sorted(eq)})")

    if "requireStrengthEquipment" in checks:
        req = checks["requireStrengthEquipment"]
        if not any(req in meta.get(eid, {}).get("requiredEquipment", []) for eid in strength_ids):
            reasons.append(f"missing_strength_equipment({req})")

    if "requireAnyEquipment" in checks:
        req = checks["requireAnyEquipment"]
        if not any(req in meta.get(eid, {}).get("requiredEquipment", []) for eid in all_workout_ids):
            reasons.append(f"missing_requested_equipment({req})")

    # Focus ratio on strength
    if "strengthFocusTag" in checks:
        tag = checks["strengthFocusTag"]
        min_ratio = checks.get("minFocusRatio", 0.5)
        matched = sum(1 for eid in strength_ids if tag in meta.get(eid, {}).get("focus", []))
        ratio = matched / max(1, len(strength_ids))
        if ratio < min_ratio:
            reasons.append(f"low_focus_ratio({tag}:{matched}/{len(strength_ids)}<{min_ratio})")

    # Pattern count per strength day
    if "strengthPattern" in checks:
        pat = checks["strengthPattern"]
        min_per_day = checks.get("minPatternCountPerDay", 1)
        for s in strength_sessions:
            cnt = sum(1 for item in s["items"] if meta.get(item["id"], {}).get("pattern") == pat)
            if cnt < min_per_day:
                reasons.append(f"low_pattern({s['day']}:{pat}={cnt}<{min_per_day})")

    # Per-day focus split
    for day_name, tag in checks.get("dayFocus", {}).items():
        day_s = next((s for s in sessions if s["day"] == day_name), None)
        if not day_s:
            reasons.append(f"missing_day({day_name})")
        else:
            d_ids = [item["id"] for item in day_s["items"]]
            matched = sum(1 for eid in d_ids if tag in meta.get(eid, {}).get("focus", []))
            if matched / max(1, len(d_ids)) < 0.5:
                reasons.append(f"day_focus_miss({day_name}:{tag}={matched}/{len(d_ids)})")

    # HIIT style checks
    if "hiitAnyIDs" in checks:
        target = set(checks["hiitAnyIDs"])
        cnt = sum(1 for eid in hiit_ids if eid in target)
        need = checks.get("minHiitMatches", 2)
        if cnt < need:
            reasons.append(f"hiit_style_miss({cnt}<{need},got={hiit_ids})")
    if "hiitMinHighImpact" in checks:
        cnt = sum(1 for eid in hiit_ids if meta.get(eid, {}).get("impact") == "high")
        need = checks["hiitMinHighImpact"]
        if cnt < need:
            reasons.append(f"hiit_athletic_miss(high_impact={cnt}<{need},got={hiit_ids})")

    # Zone 2 modality check
    if "zone2IDs" in checks:
        allowed_z2 = set(checks["zone2IDs"])
        if not z2_ids or any(eid not in allowed_z2 for eid in z2_ids):
            reasons.append(f"zone2_miss(got={z2_ids},want={sorted(allowed_z2)})")

    # Effort paired comparison against baseline-balanced
    if "effortComparison" in checks and "baseline-balanced" in results_by_id:
        base = results_by_id["baseline-balanced"]
        base_sets = sum(
            item.get("prescribedSets") or 0
            for s in base.get("sessions", [])
            if s["kind"] == "strength"
            for item in s["items"]
        )
        cur_sets = sum(item.get("prescribedSets") or 0 for s in strength_sessions for item in s["items"])
        cur_weighted = sum(
            1
            for eid in strength_ids
            if set(meta.get(eid, {}).get("requiredEquipment", [])) & {"Dumbbell", "Kettlebell"}
        )
        if checks["effortComparison"] == "harder":
            if cur_sets <= base_sets:
                reasons.append(f"effort_harder_sets({cur_sets}<={base_sets})")
        elif checks["effortComparison"] == "easier":
            if cur_sets >= base_sets:
                reasons.append(f"effort_easier_sets({cur_sets}>={base_sets})")
            if cur_weighted > 2:
                reasons.append(f"effort_easier_too_weighted({cur_weighted})")

    # Nuanced differentiation check
    if "differFrom" in checks and checks["differFrom"] in results_by_id:
        other = results_by_id[checks["differFrom"]]
        other_str = {item["id"] for s in other.get("sessions", []) if s["kind"] == "strength" for item in s["items"]}
        dist = jaccard_distance(set(strength_ids), other_str)
        if dist < 0.35:
            reasons.append(f"collapsed_with_{checks['differFrom']}(jaccard_dist={dist:.2f})")

    return len(reasons) == 0, reasons


def check_single_day_retention(
    prompt_spec: dict[str, Any],
    day_name: str,
    kind: str,
    session: dict[str, Any],
    meta: dict[str, dict[str, Any]],
) -> bool:
    checks = prompt_spec.get("checks", {})
    ids = [item["id"] for item in session["items"]]
    wids = session.get("warmupIDs", [])
    if not ids:
        return False
    for tag in checks.get("forbidTags", []):
        if any(tag in meta.get(eid, {}).get("exclusionTags", []) for eid in ids + wids):
            return False
    for pat in checks.get("forbidPatterns", []):
        if any(meta.get(eid, {}).get("pattern") == pat for eid in ids + wids):
            return False
    if checks.get("forbidHighImpact"):
        if any(meta.get(eid, {}).get("impact") == "high" for eid in ids + wids):
            return False
    if "allowedEquipment" in checks:
        allowed = set(checks["allowedEquipment"])
        for eid in ids + wids:
            eq = set(meta.get(eid, {}).get("requiredEquipment", ["Bodyweight"]))
            if not eq.issubset(allowed):
                return False
    if kind == "strength":
        if "strengthFocusTag" in checks:
            tag = checks["strengthFocusTag"]
            matched = sum(1 for eid in ids if tag in meta.get(eid, {}).get("focus", []))
            if matched / len(ids) < checks.get("minFocusRatio", 0.5):
                return False
        if "strengthPattern" in checks:
            pat = checks["strengthPattern"]
            if sum(1 for eid in ids if meta.get(eid, {}).get("pattern") == pat) < checks.get("minPatternCountPerDay", 1):
                return False
        if "requireStrengthEquipment" in checks:
            req = checks["requireStrengthEquipment"]
            if not any(req in meta.get(eid, {}).get("requiredEquipment", []) for eid in ids):
                return False
        if day_name in checks.get("dayFocus", {}):
            tag = checks["dayFocus"][day_name]
            matched = sum(1 for eid in ids if tag in meta.get(eid, {}).get("focus", []))
            if matched / len(ids) < 0.5:
                return False
    if kind == "hiit" and "hiitAnyIDs" in checks:
        target = set(checks["hiitAnyIDs"])
        if sum(1 for eid in ids if eid in target) < checks.get("minHiitMatches", 2):
            return False
    if kind == "zone2" and "zone2IDs" in checks:
        allowed_z2 = set(checks["zone2IDs"])
        if any(eid not in allowed_z2 for eid in ids):
            return False
    return True


def summarize(suite: dict[str, Any], report: dict[str, Any], repo: Path) -> dict[str, Any]:
    unified, meta, demo_ids = load_metadata(repo)
    specs_by_id = {p["id"]: p for p in suite["prompts"]}
    results_by_id = {r["id"]: r for r in report["prompts"]}

    # 1. Alignment
    alignment_rows = []
    for p in suite["prompts"]:
        r = results_by_id[p["id"]]
        ok, reasons = check_prompt(p, r, meta, results_by_id)
        alignment_rows.append(
            {
                "id": p["id"],
                "category": p["category"],
                "passed": ok,
                "reasons": reasons,
                "directive": r.get("rawDirective"),
                "strengthMoves": [
                    item["id"] for s in r.get("sessions", []) if s["kind"] == "strength" for item in s["items"]
                ],
                "hiitMoves": [
                    item["id"] for s in r.get("sessions", []) if s["kind"] == "hiit" for item in s["items"]
                ],
                "z2Moves": [
                    item["id"] for s in r.get("sessions", []) if s["kind"] == "zone2" for item in s["items"]
                ],
            }
        )

    # 2. Breadth across all prompt runs (and combined with refreshes)
    counts_by_kind_prompts: dict[str, collections.Counter[str]] = {
        "strength": collections.Counter(),
        "hiit": collections.Counter(),
        "zone2": collections.Counter(),
    }
    counts_by_kind_all: dict[str, collections.Counter[str]] = {
        "strength": collections.Counter(),
        "hiit": collections.Counter(),
        "zone2": collections.Counter(),
    }
    for r in report["prompts"]:
        for s in r.get("sessions", []):
            for item in s["items"]:
                counts_by_kind_prompts[s["kind"]][item["id"]] += 1
                counts_by_kind_all[s["kind"]][item["id"]] += 1
    for t in report["refreshTrials"]:
        for rnd in t["weekRounds"]:
            for s in rnd.get("sessions", []):
                for item in s["items"]:
                    counts_by_kind_all[s["kind"]][item["id"]] += 1
        for series in t["singleDaySeries"]:
            for rnd in series["rounds"]:
                for s in rnd.get("sessions", []):
                    for item in s["items"]:
                        counts_by_kind_all[s["kind"]][item["id"]] += 1

    # Eligible pools in UnifiedRules
    eligible_unified = {
        "strength": {
            eid for eid, m in unified.items() if "strength" in m["kinds"] and m["hasDemo"] and eid != "jump-squat"
        },
        "hiit": {
            eid
            for eid, m in unified.items()
            if "hiit" in m["kinds"] and m["hasDemo"] and (m["hiitDemands"] or m["hiitFloorFinishOnly"])
        },
        "zone2": {eid for eid, m in unified.items() if "zone2" in m["kinds"]},
    }
    all_prompt_moves = set().union(*(c.keys() for c in counts_by_kind_prompts.values()))
    all_combined_moves = set().union(*(c.keys() for c in counts_by_kind_all.values()))

    breadth: dict[str, Any] = {
        "uniqueMovesPrompts": len(all_prompt_moves),
        "uniqueMovesAllRuns": len(all_combined_moves),
        "unifiedPoolTotal": len(set().union(*eligible_unified.values())),
        "bundledDemosTotal": len(demo_ids),
        "perKind": {},
    }
    for kind in ("strength", "hiit", "zone2"):
        c_p = counts_by_kind_prompts[kind]
        c_a = counts_by_kind_all[kind]
        total_p = sum(c_p.values())
        top5_p = sum(v for _, v in c_p.most_common(5)) / max(1, total_p)
        unused_unified = sorted(eligible_unified[kind] - set(c_a.keys()))
        breadth["perKind"][kind] = {
            "uniquePrompts": len(c_p),
            "uniqueAllRuns": len(c_a),
            "unifiedEligible": len(eligible_unified[kind]),
            "top5SharePrompts": round(top5_p, 4),
            "perplexityPrompts": round(shannon_perplexity(c_p), 2),
            "perplexityAllRuns": round(shannon_perplexity(c_a), 2),
            "top5": c_p.most_common(5),
            "unusedUnifiedCount": len(unused_unified),
            "unusedUnifiedSample": unused_unified[:10],
        }

    # 3. Cross-prompt differentiation (on the 27 prompt runs)
    move_sets = {
        r["id"]: {item["id"] for s in r.get("sessions", []) for item in s["items"]}
        for r in report["prompts"]
        if r.get("sessions")
    }
    str_sets = {
        r["id"]: {item["id"] for s in r.get("sessions", []) if s["kind"] == "strength" for item in s["items"]}
        for r in report["prompts"]
        if r.get("sessions")
    }
    ids = list(move_sets.keys())
    pair_dists = []
    collapsed_pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            d = jaccard_distance(move_sets[ids[i]], move_sets[ids[j]])
            pair_dists.append(d)
            if d <= 0.25:
                collapsed_pairs.append((ids[i], ids[j], round(d, 3)))
    base_set = move_sets.get("baseline-balanced", set())
    base_str = str_sets.get("baseline-balanced", set())
    dists_from_base = [jaccard_distance(move_sets[pid], base_set) for pid in ids if pid != "baseline-balanced"]
    str_dists_from_base = [jaccard_distance(str_sets[pid], base_str) for pid in ids if pid != "baseline-balanced"]
    differentiation = {
        "pairCount": len(pair_dists),
        "meanPairwiseJaccardDistance": round(sum(pair_dists) / max(1, len(pair_dists)), 4),
        "collapsedPairCount": len(collapsed_pairs),
        "collapsedPairRate": round(len(collapsed_pairs) / max(1, len(pair_dists)), 4),
        "collapsedPairsSample": collapsed_pairs[:12],
        "meanDistanceFromBaseline": round(sum(dists_from_base) / max(1, len(dists_from_base)), 4),
        "meanStrengthDistanceFromBaseline": round(sum(str_dists_from_base) / max(1, len(str_dists_from_base)), 4),
    }

    # 4. Refresh randomness & preference retention
    def analyze_series(lineups: list[set[str]], error_count: int = 0) -> dict[str, Any]:
        n = len(lineups)
        unique_lineups = len({frozenset(s) for s in lineups if s})
        consec = [jaccard_distance(lineups[i], lineups[i - 1]) for i in range(1, n)]
        min_prior = [min(jaccard_distance(lineups[i], lineups[j]) for j in range(i)) for i in range(1, n)]
        ping_pongs = sum(1 for i in range(2, n) if lineups[i] == lineups[i - 2])
        exact_repeats = sum(1 for i in range(1, n) if any(lineups[i] == lineups[j] for j in range(i)))
        cum_moves = len(set().union(*lineups)) if lineups else 0
        return {
            "rounds": n,
            "errorCount": error_count,
            "uniqueLineups": unique_lineups,
            "pingPongs": ping_pongs,
            "exactRepeats": exact_repeats,
            "meanConsecutiveDist": round(sum(consec) / max(1, len(consec)), 4),
            "meanNoveltyVsAllPrior": round(sum(min_prior) / max(1, len(min_prior)), 4),
            "cumulativeUniqueMoves": cum_moves,
        }

    week_refresh_stats = []
    single_day_stats: dict[str, list[dict[str, Any]]] = {"strength": [], "hiit": [], "zone2": []}
    retention_checks = []

    for trial in report["refreshTrials"]:
        pid = trial["promptId"]
        spec = specs_by_id[pid]
        w_lineups = [{item["id"] for s in rnd["sessions"] for item in s["items"]} for rnd in trial["weekRounds"]]
        w_errors = sum(1 for rnd in trial["weekRounds"] if rnd.get("error"))
        w_stat = analyze_series(w_lineups, error_count=w_errors)
        w_stat["promptId"] = pid
        week_refresh_stats.append(w_stat)

        for series in trial["singleDaySeries"]:
            kind = series["kind"]
            day = series["day"]
            d_lineups = [
                {item["id"] for s in rnd["sessions"] for item in s["items"]} for rnd in series["rounds"]
            ]
            d_errors = sum(1 for rnd in series["rounds"] if rnd.get("error"))
            d_stat = analyze_series(d_lineups, error_count=d_errors)
            d_stat["promptId"] = pid
            d_stat["day"] = day
            single_day_stats[kind].append(d_stat)

            # Check preference retention across single-day refreshes (rounds 1..5) for non-baseline prompts
            if pid != "baseline-balanced":
                retained = 0
                total_r = 0
                for rnd in series["rounds"][1:]:
                    if rnd["sessions"]:
                        total_r += 1
                        if check_single_day_retention(spec, day, kind, rnd["sessions"][0], meta):
                            retained += 1
                retention_checks.append(
                    {"promptId": pid, "day": day, "kind": kind, "retained": retained, "total": total_r}
                )

    def agg_refresh(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        return {
            "trials": len(rows),
            "totalErrors": sum(r.get("errorCount", 0) for r in rows),
            "meanUniqueLineupsOutOf6": round(sum(r["uniqueLineups"] for r in rows) / len(rows), 2),
            "totalPingPongs": sum(r["pingPongs"] for r in rows),
            "totalExactRepeats": sum(r["exactRepeats"] for r in rows),
            "meanConsecutiveDist": round(sum(r["meanConsecutiveDist"] for r in rows) / len(rows), 4),
            "meanNoveltyVsAllPrior": round(sum(r["meanNoveltyVsAllPrior"] for r in rows) / len(rows), 4),
            "meanCumulativeUniqueMoves": round(sum(r["cumulativeUniqueMoves"] for r in rows) / len(rows), 2),
        }

    refresh_summary = {
        "weekRefresh": agg_refresh(week_refresh_stats),
        "singleDayByKind": {k: agg_refresh(v) for k, v in single_day_stats.items()},
        "singleDayRetention": {
            "passed": sum(r["retained"] for r in retention_checks),
            "total": sum(r["total"] for r in retention_checks),
            "details": retention_checks,
        },
        "weekDetails": week_refresh_stats,
        "singleDayDetails": single_day_stats,
    }

    passed_n = sum(1 for row in alignment_rows if row["passed"])
    return {
        "alignment": {
            "passed": passed_n,
            "total": len(alignment_rows),
            "passRate": round(passed_n / max(1, len(alignment_rows)), 4),
            "failures": [r for r in alignment_rows if not r["passed"]],
            "all": alignment_rows,
        },
        "breadth": breadth,
        "differentiation": differentiation,
        "refresh": refresh_summary,
    }


def print_summary(label: str, s: dict[str, Any]) -> None:
    print(f"\n================ {label} ================")
    al = s["alignment"]
    print(f"1. ALIGNMENT: {al['passed']}/{al['total']} ({al['passRate']*100:.1f}%)")
    for f in al["failures"]:
        print(f"   FAIL [{f['id']}] ({f['category']}): {f['reasons']}")
        print(f"        dir={f['directive']}")
        print(f"        str={f['strengthMoves']} | hiit={f['hiitMoves']} | z2={f['z2Moves']}")

    b = s["breadth"]
    print(
        f"\n2. EXERCISE BREADTH: {b['uniqueMovesPrompts']} unique across prompts, "
        f"{b['uniqueMovesAllRuns']} across all runs "
        f"(curated UnifiedRules={b['unifiedPoolTotal']}, bundled 3D demos={b['bundledDemosTotal']})"
    )
    for kind, k in b["perKind"].items():
        print(
            f"   {kind:8s}: prompts={k['uniquePrompts']} unique "
            f"(all={k['uniqueAllRuns']}, curatedPool={k['unifiedEligible']}), "
            f"top5Share={k['top5SharePrompts']*100:.1f}%, "
            f"perplexity={k['perplexityPrompts']} (all={k['perplexityAllRuns']})"
        )
        print(f"            top5={k['top5']}")

    d = s["differentiation"]
    print(
        f"\n3. CROSS-PROMPT DIFFERENTIATION ({d['pairCount']} pairs): "
        f"meanPairwiseDist={d['meanPairwiseJaccardDistance']:.3f}, "
        f"collapsed(<=0.25)={d['collapsedPairCount']}/{d['pairCount']} ({d['collapsedPairRate']*100:.1f}%), "
        f"meanDistFromBaseline={d['meanDistanceFromBaseline']:.3f} (strength={d['meanStrengthDistanceFromBaseline']:.3f})"
    )
    if d["collapsedPairsSample"]:
        print(f"   collapsed sample: {d['collapsedPairsSample'][:6]}")

    rf = s["refresh"]
    wr = rf["weekRefresh"]
    print(
        f"\n4. REFRESH RANDOMNESS (6 rounds = initial + 5 refreshes):"
        f"\n   Week rebuild: unique={wr['meanUniqueLineupsOutOf6']}/6, errors={wr['totalErrors']}, "
        f"pingPongs={wr['totalPingPongs']}, exactRepeats={wr['totalExactRepeats']}, "
        f"consecDist={wr['meanConsecutiveDist']:.3f}, noveltyVsPrior={wr['meanNoveltyVsAllPrior']:.3f}, "
        f"cumMoves={wr['meanCumulativeUniqueMoves']}"
    )
    for kind, st in rf["singleDayByKind"].items():
        print(
            f"   Single-day {kind:8s}: unique={st['meanUniqueLineupsOutOf6']}/6, errors={st['totalErrors']}, "
            f"pingPongs={st['totalPingPongs']}, exactRepeats={st['totalExactRepeats']}, "
            f"consecDist={st['meanConsecutiveDist']:.3f}, noveltyVsPrior={st['meanNoveltyVsAllPrior']:.3f}, "
            f"cumMoves={st['meanCumulativeUniqueMoves']}"
        )
    ret = rf["singleDayRetention"]
    print(f"   Single-day preference retention: {ret['passed']}/{ret['total']}")
    for row in ret["details"]:
        if row["retained"] < row["total"]:
            print(f"     LOST PREF: {row['promptId']} {row['day']} ({row['kind']}): {row['retained']}/{row['total']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default=str(REPO / "scripts/evals/preference_breadth_suite.json"))
    parser.add_argument("--report", required=True)
    parser.add_argument("--baseline", help="Optional baseline report JSON to compare against")
    parser.add_argument("--out-summary", help="Optional path to write scored summary JSON")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text())
    report = json.loads(Path(args.report).read_text())
    summary = summarize(suite, report, REPO)

    if args.baseline:
        base_report = json.loads(Path(args.baseline).read_text())
        base_summary = summarize(suite, base_report, REPO)
        print_summary("BASELINE", base_summary)
        print_summary("CANDIDATE", summary)
    else:
        print_summary("REPORT", summary)

    if args.out_summary:
        Path(args.out_summary).write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
