"""Compile reviewed tracks and sagittal keyframes. Run from the repository root."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from core_floor import add_core_floor
from dumbbells import add_dumbbells
from floor_keyframes import floor_track
from floor_work import refine_floor
from heel_raises import add_heel_raises
from jogging import add_jogs
from kinematics import bake
from locomotion import add_bounds
from lower_body import add_single_leg_work
from mesh_binary import RIG_VERSION
from mobility import add_mobility
from motion_pack import encode, index
from rowing import add_rower
from cycling import add_bikes
from rows import add_rows
from situps import add_situps
from squats import add_squats
from skating import refine_skater
from steps import add_steps
from strikes import refine_strikes
from upper_body import add_upper_body
from variants import add_variants
from vertical import refine_jump_squat
from walking import add_walk
from walkouts import add_walkouts

HERE = Path(__file__).resolve().parent
CORE = Path("ios/WorkoutCore/Sources/WorkoutCore")
PACK = CORE / "Resources/MotionsPack.bin"
SWIFTC = ["swiftc", "-explicit-module-build", "-cache-compile-job", "-cas-path", Path(".cache/workoutbuddy/motion").resolve()]


def author(spec, library):
    clip = {"prop": "none", "matOffset": spec.get("matOffset", 0), "rearMargin": 0, "alternating": False}
    clip.update(
        {
            key: spec[key]
            for key in ("id", "azimuth", "duration", "stops", "cues", "surface")
        }
    )
    if "hold" in spec:
        source, time = spec["hold"]
        frames = library[source]["frames"]
        clip["frames"] = [
            frames[round(time * (len(frames) - 1))][:72] + spec["camera"]
        ] * 2
    else:
        bake(clip, floor_track(spec), spec["camera"])
    return clip


def build_reference(tmp):
    binary = tmp / "reference"
    subprocess.run(
        [*SWIFTC, *sorted((HERE / "reference").glob("*.swift")), "-o", binary],
        check=True,
    )
    reference = tmp / "build8.json"
    reference.write_bytes(subprocess.check_output([binary]))
    return reference


def validate(tmp, args, library):
    checker = tmp / "check"
    review = []
    if args.sheet:
        views = Path("ios/WorkoutBuddy/Views")
        review = [
            "-D", "MOTION_REVIEW",
            views / "AthleteScene.swift",
            views / "EquipmentNodes.swift",
            views / "CardioEquipment.swift",
            views / "RopeNodes.swift",
            HERE / "check/ContactSheet.swift",
        ]
    subprocess.run(
        [
            *SWIFTC,
            "-O", "-D", "MOTION_CHECK",
            CORE / "ExerciseMotion.swift",
            CORE / "MotionSamples.swift",
            CORE / "MotionEquipment.swift",
            CORE / "BattleRopes.swift",
            CORE / "LegBand.swift",
            CORE / "AthleteRig.swift",
            CORE / "AthleteMesh.swift",
            HERE / "check/main.swift",
            *review,
            "-o",
            checker,
        ],
        check=True,
    )
    selection = ["--preview", *args.ids] if args.preview else []

    def framing(*options: str) -> dict[str, list[list[float]]]:
        subprocess.run([checker, tmp, *options, *selection], check=True)
        return json.loads((tmp / "framing.json").read_text())

    male = framing()
    female = framing("--female")
    for key, clip in library.items():
        # One camera per orbit must fit either silhouette.
        clip["viewSlopes"] = [
            [max(ax, bx), max(ay, by)]
            for (ax, ay), (bx, by) in zip(male[key], female[key], strict=True)
        ]


def build_library(library: dict, drafts: list[Path]) -> None:
    # Build 8 held the last frame. In a continuous loop, teach the return
    # while it is happening, before the next repetition starts.
    for clip in library.values():
        if clip["stops"] == [0, 0.25, 0.5, 1]:
            clip["stops"][-1] = 0.75
    # Holds inherit their source's final contacts, including both forearms.
    refine_floor(library)
    add_walkouts(library)
    extra = [
        author(row, library)
        for row in json.loads((HERE / "moves.json").read_text())
    ]
    reviewed = sorted((HERE / "clips").glob("*.json"))
    for clip in extra + [json.loads(path.read_text()) for path in reviewed + drafts]:
        if clip["id"] in library:
            raise ValueError("Duplicate motion ID")
        library[clip["id"]] = clip
    refine_jump_squat(library)
    refine_strikes(library)
    add_mobility(library)
    add_core_floor(library)
    add_situps(library)
    add_bounds(library)
    refine_skater(library)
    add_steps(library)
    add_single_leg_work(library)
    add_squats(library)
    add_rows(library)
    add_upper_body(library)
    add_dumbbells(library)
    add_variants(library, HERE / "variants.json")
    add_heel_raises(library)
    add_walk(library)
    add_jogs(library)
    add_rower(library)
    add_bikes(library)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=PACK)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--female", action="store_true", help="Render the female athlete on the review sheet")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--preview", action="store_true",
                        help="Check and export only --ids to a scratch --output")
    parser.add_argument("--variants", type=Path,
                        help="Preview a JSON array of new exercise variants in a scratch --output")
    args = parser.parse_args()
    if args.variants:
        if args.ids or args.clip:
            parser.error("--variants selects all rows in the batch, without --ids or --clip")
        args.preview = True
    elif (args.preview or args.sheet) and not args.ids:
        parser.error("--preview and --sheet require --ids")
    inputs = {path.resolve() for path in args.clip}
    if args.variants:
        inputs.add(args.variants.resolve())
    if args.preview or args.clip:
        inputs.add(PACK.resolve())
    if args.output.resolve() in inputs:
        parser.error("Use a scratch --output for previews and video drafts")
    if args.sheet and args.sheet.resolve() in inputs | {PACK.resolve(), args.output.resolve()}:
        parser.error("Choose a separate --sheet path")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        reference = build_reference(tmp)
        library = {row["id"]: row for row in json.loads(reference.read_text())}
        originals = set(library)
        # Preserve an independent codec round trip for the frozen Build 8 poses.
        (tmp / "original").mkdir()
        (tmp / "original/MotionsPack.bin").write_bytes(encode(library.values(), legacy=True))
        if args.variants:
            # A draft batch stands alone. Check its IDs against the shipped
            # index without re-solving the rest of the catalog on every edit.
            published = index(PACK.read_bytes())
            library = {}
            try:
                args.ids = add_variants(library, args.variants)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            duplicates = library.keys() & published.keys()
            if duplicates:
                parser.error(f"Already published: {sorted(duplicates)}")
        else:
            build_library(library, args.clip)
            published = library
        if missing := originals - published.keys():
            parser.error(f"Missing published reference IDs: {sorted(missing)}")
        for clip in library.values():
            clip["rigVersion"] = RIG_VERSION
            if clip["prop"] == "pair":
                clip.setdefault("pairSize", "regular")
        pack = tmp / "MotionsPack.bin"
        pack.write_bytes(encode(library.values()))
        missing = set(args.ids or []) - library.keys()
        if missing:
            parser.error(f"Unknown motion IDs: {sorted(missing)}")
        if args.preview:
            library = {key: library[key] for key in args.ids}
        validate(tmp, args, library)
        encoded = encode(library.values())
        if args.sheet:
            pack.write_bytes(encoded)
            avatar = ["--female"] if args.female else []
            subprocess.run([tmp / "check", tmp, *avatar, "--sheet", args.sheet, *args.ids], check=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent, delete=False
        ) as stream:
            stream.write(encoded)
        staged = Path(stream.name)
        staged.chmod(0o644)
        staged.replace(args.output)


if __name__ == "__main__":
    main()
