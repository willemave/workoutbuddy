"""Validate a batch of reviewed drafts or YouTube chapters before changing the bank."""

import argparse
import itertools
import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "experiments/qwen-workout-sft/weekly/full_corpus"
sys.path.insert(0, str(FULL))
from programming import compile_programs
from sequencing import circuit_fits, strength_clash

PROGRAMS = FULL / "programs.json"


sys.path.insert(0, str(ROOT / "scripts/motion"))
from motion_pack import workout_ids


def motion_ids():
    path = ROOT / "ios/WorkoutCore/Sources/WorkoutCore/Resources/MotionsPack.bin"
    return workout_ids(path.read_bytes())


def normalize(name):
    return " ".join(re.findall(r"[a-z0-9]+", name.casefold()))


def catalog():
    db = ROOT / "skills/workoutbuddy/data/exercise_catalog.sqlite"
    aliases = defaultdict(set)
    hits = {}
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
        for key, title, gear, names in connection.execute(
            "SELECT id, display_name, equipment_json, aliases_json FROM exercise_catalog"
        ):
            hits[key] = {"title": title, "gear": json.loads(gear)}
            for name in [key, title, *json.loads(names)]:
                aliases[normalize(name)].add(key)
    connection.close()
    with (ROOT / "data/ios/catalog_classification.jsonl").open() as stream:
        rules = {row["exerciseID"]: row for row in map(json.loads, stream)}
    if hits.keys() != rules.keys():
        raise ValueError("Catalog and classifications differ")
    return hits, aliases, rules


def resolve(name, kind, hits, aliases, rules):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Empty exercise")
    matches = {name} if name in hits else aliases.get(normalize(name), set())
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous exercise {name}: {sorted(matches)}")
    key = next(iter(matches))
    rule = rules[key]
    if rule["status"] != "eligible" or kind not in rule["kinds"]:
        raise ValueError(f"{key} is {rule['status']} or unsuitable for {kind}")
    return key


def read_drafts(source, kind):
    if source.startswith("https://"):
        if urlparse(source).hostname not in {
            "www.youtube.com",
            "youtube.com",
            "youtu.be",
            "m.youtube.com",
        }:
            raise ValueError("Expected a YouTube video URL")
        result = subprocess.run(
            ["yt-dlp", "--ignore-config", "--no-playlist", "--dump-json", "--", source],
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        )
        data = json.loads(result.stdout)
    else:
        data = json.loads(Path(source).read_text())
    for draft in data if isinstance(data, list) else [data]:
        if not isinstance(draft, dict):
            raise TypeError("Each draft must be an object")
        if "chapters" in draft or "webpage_url" in draft:
            if not kind or not draft.get("chapters"):
                raise ValueError("Provide --kind and chapter titles or supply a reviewed draft")
            yield {
                "kind": kind,
                "id": draft["id"],
                "title": draft["title"],
                "moves": [c["title"] for c in draft["chapters"]],
                "source_url": "https://www.youtube.com/watch?v=" + draft["id"],
                "source_channel": draft.get("channel") or draft["uploader"],
            }
        else:
            yield draft


def validate_order(kind, moves, rules):
    if len(set(moves)) != len(moves):
        raise ValueError("Duplicate exercise")
    if kind == "strength":
        if not 3 <= len(moves) <= 4:
            raise ValueError("Provide 3–4 strength exercises so none are dropped")
        if any(strength_clash(a, b) for a, b in itertools.pairwise(moves)):
            raise ValueError("Grip or bracing clash")
        if any(rules[m]["pattern"] == "core" for m in moves[:-1]):
            raise ValueError("Core must finish the session")
    else:
        # Build 8 defaults: three minutes prep, two cool-down, one minute per station.
        if not 3 <= len(moves) <= 15 or not circuit_fits(tuple(moves)):
            raise ValueError("HIIT exceeds 20 minutes or has a transition clash")


def ingest(drafts, apply=False, path=PROGRAMS):
    original = path.read_bytes()
    banks = json.loads(original)
    tables = catalog()
    existing = compile_programs(ROOT, tables[0], banks=banks)
    seen = {(r["programKind"], frozenset(m["id"] for m in r["moves"])) for r in existing}
    ids = {row[0] for rows in banks.values() for row in rows}
    gaps = Counter()
    covered = motion_ids()
    programs = []
    for draft in drafts:
        required = {"kind", "id", "title", "moves"}
        if not required.issubset(draft):
            raise ValueError(f"Missing draft fields: {sorted(required - draft.keys())}")
        meta = dict(draft)
        kind, key, title, names = (meta.pop(k) for k in ("kind", "id", "title", "moves"))
        if not all(isinstance(v, str) and v.strip() for v in (kind, key, title)):
            raise ValueError("Expected nonempty kind, id and title")
        if kind not in banks or not re.fullmatch(r"(?:coach-[a-z0-9-]+|[\w-]{11})", key, re.ASCII):
            raise ValueError("Expected strength/hiit and coach-slug or video ID")
        if key in ids:
            raise ValueError(f"Duplicate program ID: {key}")
        if not isinstance(names, list):
            raise TypeError("Expected an array of moves")
        moves = [resolve(name, kind, *tables) for name in names]
        gaps.update(m for m in moves if m not in covered)
        validate_order(kind, moves, tables[2])
        signature = kind, frozenset(moves)
        if signature in seen:
            raise ValueError("Duplicate program")
        row = [key, title, " ".join(moves)]
        if meta:
            row.append(json.dumps(meta, sort_keys=True, ensure_ascii=False))
        (compiled,) = compile_programs(ROOT, tables[0], banks={kind: [row]})
        programs.append({"id": key, "kind": kind, "order": [m["id"] for m in compiled["moves"]]})
        banks[kind].append(row)
        ids.add(key)
        seen.add(signature)
    if not programs:
        raise ValueError("Empty batch")
    if apply and not gaps:
        with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
            stream.write(
                "{\n"
                + ",\n".join(
                    f'  "{kind}": [\n    '
                    + ",\n    ".join(json.dumps(r, ensure_ascii=False) for r in rows)
                    + "\n  ]"
                    for kind, rows in banks.items()
                )
                + "\n}\n"
            )
        temp = Path(stream.name)
        if path.read_bytes() != original:
            temp.unlink()
            raise ValueError("Bank changed during validation")
        temp.chmod(0o644)
        temp.replace(path)
    return {
        "applied": apply and not gaps,
        "programs": programs,
        "motion_gaps": [{"exercise_id": k, "frequency": v} for k, v in sorted(gaps.items())],
    }


def configure(parser):
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--kind", choices=("strength", "hiit"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.set_defaults(run=run)


def run(args):
    try:
        report = ingest((d for s in args.sources for d in read_drafts(s, args.kind)), args.apply)
    except (TypeError, ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Ingestion failed: {error}") from error
    print(json.dumps(report, indent=2))
    if args.apply and not report["applied"]:
        raise SystemExit("Missing motions. No programs changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    run(parser.parse_args())
