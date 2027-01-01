"""Run from repo root with ModelSmoke, resources, model cache and output JSON paths."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).parent
CASES = ("no-jumps", "no-dumbbells", "rowing")


def main(binary: str, resources: str, cache: str, report: str) -> None:
    suite = json.loads((HERE / "preference_breadth_suite_1274.json").read_text())
    inputs = json.loads((HERE / "planning_notes.json").read_text())
    prompts = [
        dict(id=f"{language}/{case}", language=language, category=case,
             context=text if case == "rowing" else "",
             weekNote="" if case == "rowing" else text)
        for language, notes in inputs.items()
        for case, text in zip(CASES, notes, strict=True)
    ]
    suite.update(version="planning-notes-v1", prompts=prompts, refreshTrials=[])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "suite.json"
        path.write_text(json.dumps(suite))
        subprocess.run([binary, "--head1-breadth", resources, cache, str(path), report], check=True)
    output = json.loads(Path(report).read_text())["prompts"]
    plans = {row["id"]: row["sessions"] for row in output}
    if len(output) != len(prompts) or plans.keys() != {p["id"] for p in prompts}:
        raise ValueError("Incomplete or duplicate results")
    assets = Path("ios/WorkoutCore/Sources/WorkoutCore/Resources")
    rules = {r["exerciseID"]: r for r in json.loads((assets / "BundledGenerationRules.json").read_text())["rules"]}
    failures = []
    for key, sessions in plans.items():
        _, case = key.split("/")
        if len(sessions) != len(suite["schedule"]) or any(not s["items"] for s in sessions):
            raise ValueError(f"Incomplete week for {key}")
        ids = [item["id"] for s in sessions for item in s["items"]]
        warmups = [move for s in sessions for move in s["warmupIDs"]]
        if case == "no-jumps":
            met = all(rules[i]["impact"] == "low" for i in ids + warmups)
        elif case == "no-dumbbells":
            met = all("Dumbbell" not in rules[i]["requiredEquipment"] for i in ids + warmups)
        else:
            met = any(item["id"] == "rowing" for s in sessions if s["kind"] == "zone2" for item in s["items"])
        matched = sessions == plans[f"en/{case}"]
        print(key, "goal", met, "same saved plan", matched)
        if not met or not matched:
            failures.append(key)
    if failures:
        raise SystemExit(f"Misses: {failures}")


if __name__ == "__main__":
    main(*sys.argv[1:])
