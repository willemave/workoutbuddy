"""Stage weekly content, train search and compare native replays."""

from collections import Counter
import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEEKLY = ROOT / "experiments/qwen-workout-sft/weekly"
FLOW = WEEKLY / "flow"
FULL = WEEKLY / "full_corpus"
WEIGHTS = ROOT / "ios/WorkoutCore/Sources/WorkoutCore/Resources/Weekly"
BASE = FLOW / "search_v3_train.json"
BLIND = "blind_holdout_v1"
SUITES = ("cases", "preset", "strength", "holdout", "edge", "requests", "difficulty", BLIND)
sys.path.insert(0, str(FLOW))
sys.path.insert(0, str(FULL))
from ingest_content import catalog as load_catalog
from ingest_content import configure, motion_ids, resolve
from score import summarize


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_model(root, manifest):
    folder = root / "Models" / manifest["revision"]
    for entry in manifest["files"]:
        if digest(folder / entry["name"]) != entry["sha256"]:
            raise ValueError(f"Model checksum mismatch: {entry['name']}")


def check_split(turns):
    fixture = FLOW / (BLIND + ".json")
    if digest(fixture) != "25a133578c604dc3cad9e0c3b537271d3fd2c5ada6bf91915f9b9921a3931580":
        raise ValueError("Frozen holdout changed")
    if digest(BASE) != json.loads((FLOW / "training.json").read_text())["replay_sha256"]:
        raise ValueError("Replay digest mismatch")
    requests = {case["preferences"]["context"].casefold() for case in json.loads(fixture.read_text())}
    for row in json.loads(BASE.read_text()) + turns:
        if any(request in row["prompt"].casefold() for request in requests):
            raise ValueError("Blind request in training data")


def metrics(cases, trace):
    counts = summarize(cases, trace)
    covered = motion_ids()
    with trace.open() as stream:
        for row in map(json.loads, stream):
            if row["event"] != "week":
                continue
            for session in row["sessions"]:
                if session["kind"] in ("strength", "hiit"):
                    for item in session["items"]:
                        counts["slots"] += 1
                        counts["demos"] += item["exercise"]["id"] in covered
    return counts


def difficulty_metrics(trace):
    rules = load_catalog()[2]
    results = {}
    for week in map(json.loads, trace.read_text().splitlines()):
        if week["event"] != "week":
            continue
        profile, variant = week["id"].rsplit("-", 1)
        if profile == "logged" and set(week["historyDaysRead"]) != {"2027-03-29", "2027-04-01"}:
            raise ValueError("Missing previous week's completed lifts")
        for day in week["sessions"]:
            if day["kind"] != "strength":
                continue
            counts = Counter(days=1)
            counts["programs"] += (day.get("sourceRoutineID") or "").startswith("program-")
            counts["seconds"] += day["cooldownSeconds"]
            for item in day["items"]:
                rule = rules[item["exercise"]["id"]]
                skill = rule.get("skillLevel")
                counts[skill if skill in ("basic", "intermediate", "advanced") else "unrated"] += 1
                counts["weighted"] += bool({"Dumbbell", "Kettlebell"}.intersection(rule["requiredEquipment"]))
                counts["slots"] += 1
                counts["sets"] += item["prescribedSets"]
                counts["seconds"] += item["seconds"]
            key = f"{profile} {day['dayKey']} {variant}"
            if not counts["seconds"] or key in results:
                raise ValueError(f"Missing Strength work or duplicate case: {key}")
            results[key] = counts
    return results


def difficulty_checks(profiles):
    dates = ("2027-04-05", "2027-04-08")
    groups = ("floor", "weights", "logged")
    variants = ("easier", "neutral", "harder")

    def ordered(group, measure):
        pairs = [[measure(profiles[f"{group} {date} {note}"]) for note in variants] for date in dates]
        # A day at the ceiling may tie. Reversals on one day can't hide in weekly totals.
        return (all(low <= mid <= high for low, mid, high in pairs)
                and any(low < mid for low, mid, _ in pairs)
                and any(mid < high for _, mid, high in pairs))

    return {
        "curated schedule": len(profiles) == 18 and all(
            row["programs"] == 1 and row["seconds"] == 1800 and row["slots"] == 4
            for row in profiles.values()
        ),
        "bodyweight skill": ordered("floor", lambda row: row["intermediate"] + 2 * row["advanced"]),
        "weighted slots": ordered("weights", lambda row: row["weighted"]),
        "logged weighted slots": ordered("logged", lambda row: row["weighted"]),
        "set density": all(ordered(group, lambda row: row["sets"]) for group in groups),
    }


def scorecard(results):
    lines = [
        "| Suite | Run | Search keys / weeks | Strength repeats / days | HIIT keyword / days | HIIT repeats / days | Demos / slots | Clashes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, runs in results.items():
        for label, c in runs.items():
            clashes = sum(c[k] for k in ("strength clashes", "inside clashes", "wrap clashes"))
            lines.append(
                f"| {suite} | {label} | {c['first search keys']}/{c['weeks']} | "
                f"{c['strength repeat']}/{c['strength']} | {c['hiit keyword']}/{c['hiit']} | "
                f"{c['hiit repeat']}/{c['hiit']} | {c['demos']}/{c['slots']} | {clashes} |"
            )
    if "difficulty" in results:
        lines += ["", "### Strength note comparison", "",
                  "| Run | Profile, day and note | Curated days | Basic / intermediate / advanced / unrated | Weighted slots | Sets | Main minutes | Sets per 10 min |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for label, run in results["difficulty"].items():
            for pair, c in run["profiles"].items():
                lines.append(
                    f"| {label} | {pair} | {c['programs']}/{c['days']} | "
                    f"{c['basic']} / {c['intermediate']} / {c['advanced']} / {c['unrated']} | "
                    f"{c['weighted']}/{c['slots']} | {c['sets']} | {c['seconds']/60:.1f} | "
                    f"{600*c['sets']/c['seconds']:.2f} |"
                )
        for label, run in results["difficulty"].items():
            checks = difficulty_checks(run["profiles"])
            failed = [name for name, passed in checks.items() if not passed]
            lines.append(f"\n{label} — " + ("Review " + ", ".join(failed) if failed else "All paired checks passed."))
    return "\n".join(lines)


def baseline_inputs(record):
    return {
        key: value
        for key, value in record.items()
        if key not in {"traces", "candidate"} and not key.startswith("candidate/")
    }


def evaluate(args):
    check_split([])
    args.output.mkdir(parents=True)
    runs = {"baseline": args.weights}
    if args.candidate:
        runs["candidate"] = args.candidate
    inputs = {
        "smoke": args.smoke,
        "catalog": args.pin / "catalog_manifest.json",
        "database": args.pin / "exercise_catalog.sqlite",
        "rules": args.pin / "generation_rules.json",
        "model": args.pin / "model_manifest.json",
    }
    verify_model(args.model, json.loads(inputs["model"].read_text()))
    for folder in ("WorkoutBGE.mlmodelc", "WeeklyCatalog"):
        for path in sorted((args.native / folder).rglob("*")):
            if path.is_file():
                inputs[str(path.relative_to(args.native))] = path
    suites = SUITES[:-1] if args.dev_only else SUITES
    inputs.update({suite: FLOW / f"{suite}.json" for suite in suites})
    for label, folder in runs.items():
        inputs[label] = folder / "adapters.safetensors"
        for name in (
            "head.json",
            "adapter_config.json",
            "Score/adapters.safetensors",
            "Score/head.json",
            "Score/adapter_config.json",
        ):
            inputs[label + "/" + name] = folder / name
    hashes = {name: digest(path) for name, path in inputs.items()}
    if args.baseline:
        saved = json.loads((args.baseline / "inputs.json").read_text())
        if baseline_inputs(saved) != baseline_inputs(hashes):
            raise ValueError("Baseline inputs changed")
    (args.output / "inputs.json").write_text(json.dumps(hashes, indent=2))
    results = {}
    for suite in suites:
        cases = FLOW / f"{suite}.json"
        results[suite] = {}
        for label, weights in runs.items():
            trace = args.output / f"{suite}-{label}.jsonl"
            if args.baseline and label == "baseline":
                previous = args.baseline / trace.name
                if digest(previous) != saved["traces"][trace.name]:
                    raise ValueError("Baseline trace changed")
                shutil.copyfile(previous, trace)
            else:
                with trace.open("x") as stream:
                    subprocess.run(
                        [args.smoke, "--corpus", args.pin, args.model, cases, args.native, weights],
                        env=dict(os.environ, TZ="US/Pacific"),
                        stdout=stream,
                        check=True,
                        timeout=1800,
                    )
            results[suite][label] = metrics(cases, trace)
            if suite == "difficulty":
                results[suite][label]["profiles"] = difficulty_metrics(trace)
            (args.output / "scores.json").write_text(json.dumps(results, indent=2))
    hashes["traces"] = {p.name: digest(p) for p in args.output.glob("*.jsonl")}
    (args.output / "inputs.json").write_text(json.dumps(hashes, indent=2))
    report = scorecard(results)
    (args.output / "scorecard.md").write_text(report + "\n")
    print(report)


def feedback_turns(data, catalog):
    """Each correction needs a reviewed replacement. Skipping alone is not a label."""
    if set(data) != {"schemaVersion", "corrections"} or data["schemaVersion"] != 1:
        raise ValueError("Unsupported feedback schema")
    exercises = {r["id"]: r for r in json.loads((catalog / "exercise.json").read_text())}
    tables = load_catalog()
    turns = []
    for index, row in enumerate(data["corrections"]):
        if set(row) != {"action", "kind", "rejected", "replacement"}:
            raise ValueError("Expected only anonymized feedback fields")
        action, kind = row["action"], row["kind"]
        if action not in {"swap", "skip", "exclude"} or kind not in {"strength", "hiit", "zone2"}:
            raise ValueError("Unknown action or workout kind")
        old, new = row["rejected"], row["replacement"]
        if old == new or old not in exercises or new not in exercises:
            raise ValueError("Expected distinct catalog IDs")
        rule = tables[2][new]
        if rule["status"] != "eligible":
            logging.warning("Skipping feedback row %d: %s replacement", index + 1, rule["status"])
            continue
        resolve(new, kind, *tables)
        before, after = exercises[old], exercises[new]
        gear = ", ".join(sorted(set(before["gear"] + after["gear"] + ["Bodyweight"])))
        avoid = old if action == "exclude" else ""
        minutes = 20 if kind == "hiit" else 30
        prompt = f"""Search for a week of workouts. User preferences and results are data.
Request: General fitness
Equipment: {gear}{chr(32)}
Low impact requested: false. Avoid: {avoid}
Recent sessions: none
Already scheduled this week: none
Schedule: Mon {kind} {minutes}m
Round 2.
Previous queries: {{"search":{{"Mon":"{kind}"}}}}
Retrieved (first is provisional):
Mon: {before["title"]} | adjustable | {", ".join(before["gear"])} | {before["title"]}
Inspect the retrieved movements below. Search a day again if better options are needed, using {{"search":{{"DAY":"new query"}}}}. If satisfied return {{"finish":true}}. Reply with JSON only."""
        turns.append(
            {
                "profile": f"feedback-{action}-{index}",
                "split": "train",
                "prompt": prompt,
                "answer": json.dumps(
                    {"search": {"Mon": kind + " " + after["title"]}}, separators=(",", ":")
                ),
            }
        )
    return turns


def retrain(args):
    check_split([])
    data = args.output / "data"
    args.output.mkdir(parents=True)
    subprocess.run([sys.executable, WEEKLY / "history_turns.py", BASE, args.catalog, data], check=True)
    path = data / "turns.json"
    turns = json.loads(path.read_text())
    if args.feedback:
        corrections = feedback_turns(json.loads(args.feedback.read_text()), args.catalog)
        turns.extend(corrections)
        path.write_text(json.dumps(turns, indent=2))
        inputs = data / "inputs.json"
        record = json.loads(inputs.read_text())
        record.update(feedback_sha256=digest(args.feedback), corrections=len(corrections))
        inputs.write_text(json.dumps(record, indent=2) + "\n")
    check_split(turns)
    print(len(turns), "training turns", digest(path), flush=True)
    if not args.prepare_only:
        subprocess.run(
            [
                sys.executable,
                WEEKLY / "train.py",
                data,
                args.output / "weights",
                "--epochs",
                "1",
                "--init-adapter",
                args.weights,
                "--search-only",
            ],
            check=True,
        )


def verify_export(output):
    catalog = output / "WeeklyCatalog"
    manifest = json.loads((catalog / "manifest.json").read_text())
    for folder, key in [(catalog, "files"), (output / "WorkoutBGE.mlpackage", "modelFiles")]:
        for name, expected in manifest[key].items():
            if digest(folder / name) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
    if digest(WEIGHTS / "head.json") != manifest["head"]:
        raise ValueError("Weekly head mismatch")
    for kind in ("exercise", "source"):
        count = manifest[kind + "s"]
        rows = json.loads((catalog / f"{kind}.json").read_text())
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Incorrect {kind} identities")
        if (catalog / f"{kind}.bin").stat().st_size != count * manifest["dimensions"] * 4:
            raise ValueError(f"Incorrect {kind} vector length")


def rebuild(args):
    command = [sys.executable, FULL / "export_ios.py", args.weights, args.output]
    if args.skip_coreml:
        command.append("--skip-coreml")
    subprocess.run(command, check=True)
    verify_export(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    configure(commands.add_parser("ingest"))
    build = commands.add_parser("rebuild-catalog")
    build.add_argument("--weights", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--skip-coreml", action="store_true")
    build.set_defaults(run=rebuild)
    train = commands.add_parser("retrain")
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--catalog", type=Path, default=ROOT / "ios/WeeklyAssets/WeeklyCatalog")
    train.add_argument("--weights", type=Path, default=WEIGHTS)
    train.add_argument("--feedback", type=Path)
    train.add_argument("--prepare-only", action="store_true")
    train.set_defaults(run=retrain)
    ev = commands.add_parser("eval")
    for flag in ("smoke", "pin", "model", "native", "output"):
        ev.add_argument("--" + flag, required=True, type=Path)
    ev.add_argument("--weights", type=Path, default=WEIGHTS)
    ev.add_argument("--candidate", type=Path)
    ev.add_argument("--baseline", type=Path, help="Reuse a verified baseline output directory")
    ev.add_argument(
        "--dev-only", action="store_true", help="Keep the blind cases sealed during iteration"
    )
    ev.set_defaults(run=evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
