"""Report exact demo matches and the next missing catalog IDs to review."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import TypedDict

from motion_pack import workout_ids

IOS = Path(__file__).resolve().parents[2] / "ios"
CORE = IOS / "WorkoutCore/Sources/WorkoutCore/Resources"


class Move(TypedDict):
    id: str
    label: str


class Routine(TypedDict):
    id: str
    moves: list[Move]


class Gap(TypedDict):
    id: str
    completes_multi: int
    multi: int
    slots: int
    labels: dict[str, int]


class Reference(TypedDict):
    name: str
    equipment: list[str]
    source: str | None
    url: str | None


def coverage(routines: list[Routine], demos: set[str]) -> tuple[dict[str, int], list[Gap]]:
    """Count repeated slots but only credit a routine once per missing exercise."""
    if len({row["id"] for row in routines}) != len(routines):
        raise ValueError("Duplicate routine ID")
    labels: dict[str, Counter[str]] = defaultdict(Counter)
    closes: Counter[str] = Counter()
    uses: Counter[str] = Counter()
    totals = dict(empty=0, routines=0, complete=0, multi=0, complete_multi=0, slots=0, matched=0)
    for row in routines:
        moves = row["moves"]
        if not moves:
            totals["empty"] += 1
            continue
        missing: set[str] = set()
        for move in moves:
            key = move["id"]
            totals["slots"] += 1
            if key in demos:
                totals["matched"] += 1
            else:
                labels[key][move["label"]] += 1
                missing.add(key)
        totals["routines"] += 1
        totals["complete"] += not missing
        if len(moves) > 1:
            totals["multi"] += 1
            totals["complete_multi"] += not missing
            uses.update(missing)
            if len(missing) == 1:
                closes.update(missing)

    queue = [
        Gap(id=key, completes_multi=closes[key], multi=uses[key], slots=names.total(),
            labels=dict(names.most_common()))
        for key, names in labels.items()
    ]
    queue.sort(key=lambda item: (-item["completes_multi"], -item["multi"], -item["slots"], item["id"]))
    return totals, queue


def catalog() -> dict[str, Reference]:
    database = (IOS / "WorkoutBuddy/Resources/exercise_catalog.sqlite").as_uri()
    with closing(sqlite3.connect(database + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT c.id, c.display_name, c.equipment_json, s.raw_name, s.direct_url
            FROM exercise_catalog c LEFT JOIN exercise_sources s
              ON s.exercise_id = c.id AND s.is_primary = 1
        """)
        entries = {}
        for key, name, gear, source, url in rows:
            if key in entries:
                raise ValueError(f"Multiple primary sources for {key}")
            entries[key] = Reference(name=name, equipment=json.loads(gear), source=source, url=url)
        return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=CORE / "MotionsPack.bin")
    parser.add_argument("--queue", action="store_true",
                        help="Print ranked gaps with labels and primary references as JSON lines")
    args = parser.parse_args()
    demos = workout_ids(args.pack.read_bytes())
    routines = json.loads((IOS / "WeeklyAssets/WeeklyCatalog/source.json").read_text())
    totals, queue = coverage(routines, demos)
    entries = catalog()
    unknown = demos.union(item["id"] for item in queue) - entries.keys()
    if unknown:
        parser.error(f"Unknown catalog IDs: {sorted(unknown)}")
    if args.queue:
        for item in queue:
            print(json.dumps(item | entries[item["id"]], ensure_ascii=False))
    else:
        print(json.dumps(dict(catalog=len(entries), demos=len(demos), **totals), indent=2))


if __name__ == "__main__":
    main()
