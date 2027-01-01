#!/usr/bin/env python3
"""Generate exercise GIFs with the built-in image tool in signed-in Codex CLI."""

from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import sqlite3
import subprocess
import time
from decimal import Decimal
from pathlib import Path

from PIL import Image

from generate_exercise_gifs import CARD_DIR, ILLUSTRATIONS, RUN_DIR, atomic_json, atomic_write, validated_gif

OUTPUT = ILLUSTRATIONS / "codex-gif-v1"
IMAGE_ROOT = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).resolve() / "generated_images"
MIN_DISK_BYTES = 3 * 1024**3
MAX_INCLUDED_USED = 90
AUTH_OVERRIDES = {"OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"}
THREAD_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
PROMPT = """Use the attached four-panel WorkoutBuddy card as pose and style reference.
{exercise}
Make exactly one call to Codex's built-in still-image tool. Generate a square sprite sheet with
exactly 3 equal columns and 3 equal rows, nine cells total, in reading order. Show one full-body
athlete across nine ordered frames of one complete repetition or an isometric hold with subtle
breathing. Match the reference athlete, camera, clothing, and equipment. Keep relevant contact
points fixed. The end connects back to the start. Use a plain light studio background and leave
blank margins around every cell so that the whole person and equipment fit inside the cell. No
grid lines, captions, labels, or arrows. Use the attachment as the image tool's reference. Return
only the absolute path emitted by the built-in tool. Use no shell commands, network utilities,
API keys, subagents, or external services. Stop after one image call, even if it fails.
"""


def cli_environment() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name not in AUTH_OVERRIDES}


def codex_usage(cli: Path, cwd: Path) -> tuple[int, int | None, Decimal | None]:
    with subprocess.Popen([cli, "app-server", "--stdio"], cwd=cwd, env=cli_environment(), bufsize=0,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        def call(request_id: int, method: str, params: dict | None = None) -> dict:
            request = {"id": request_id, "method": method}
            if params is not None:
                request["params"] = params
            proc.stdin.write((json.dumps(request) + "\n").encode())
            deadline = time.monotonic() + 15
            while (remaining := deadline - time.monotonic()) > 0:
                if not select.select([proc.stdout], [], [], remaining)[0]:
                    break
                line = proc.stdout.readline()
                if not line:
                    break
                message = json.loads(line)
                if message.get("id") == request_id:
                    if "result" not in message:
                        raise ValueError(f"Codex rejected {method}")
                    return message["result"]
            raise TimeoutError(f"No Codex response for {method}")

        try:
            call(0, "initialize", {"clientInfo": {
                "name": "workoutbuddy_cli", "title": "WorkoutBuddy CLI", "version": "1.0",
            }})
            proc.stdin.write(b'{"method":"initialized"}\n')
            account = call(1, "account/read", {"refreshToken": False}).get("account") or {}
            if account.get("type") != "chatgpt":
                raise ValueError("The CLI must use a saved ChatGPT login")
            limits = call(2, "account/rateLimits/read")
        finally:
            if proc.poll() is None:
                proc.terminate()
    metered = limits.get("rateLimitsByLimitId") or {}
    bucket = metered.get("codex") or limits.get("rateLimits") or {}
    use = [
        (meter.get(window) or {}).get("usedPercent")
        for meter in (bucket, *metered.values())
        for window in ("primary", "secondary")
    ]
    known = [value for value in use if type(value) is int]
    if not known:
        raise ValueError("The included Codex usage window is unavailable")
    credits = (bucket.get("credits") or {}).get("balance")
    balance = Decimal(credits) if isinstance(credits, str) else None
    return max(known), (limits.get("rateLimitResetCredits") or {}).get("availableCount"), balance


def event_thread(log: Path) -> str:
    with log.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "thread.started":
                thread = event.get("thread_id") or ""
                if THREAD_ID.fullmatch(thread):
                    return thread
                break
    raise ValueError("The CLI event log has no valid thread ID")


def sheet_in_thread(thread: str) -> Path:
    folder = IMAGE_ROOT / thread
    if folder.is_symlink():
        raise ValueError("Unexpected generated-image directory symlink")
    paths = list(folder.glob("*.png"))
    if len(paths) != 1 or paths[0].is_symlink():
        raise ValueError(f"Expected one built-in image output, found {len(paths)}")
    return paths[0]


def gif_from_sheet(sheet: Image.Image) -> bytes:
    if sheet.width != sheet.height or not 768 <= sheet.width <= 4096:
        raise ValueError(f"Expected a square sprite sheet, received {sheet.size}")
    palette = sheet.resize((384, 384)).quantize(colors=128, method=Image.Quantize.FASTOCTREE)
    frames = []
    side = sheet.width
    margin = max(4, side // 200)
    for row in range(3):
        for col in range(3):
            cell = sheet.crop((col * side // 3 + margin, row * side // 3 + margin,
                               (col+1) * side // 3 - margin, (row+1) * side // 3 - margin))
            histogram = cell.convert("L").histogram()
            if sum(histogram[:208]) < cell.width * cell.height * 0.008:
                raise ValueError(f"Storyboard cell {len(frames) + 1} appears empty")
            frame = cell.resize((512, 512), Image.Resampling.LANCZOS)
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    encoded = io.BytesIO()
    frames[0].save(encoded, format="GIF", save_all=True, append_images=frames[1:],
                   duration=200, loop=0, disposal=1, optimize=True)
    raw = encoded.getvalue()
    # Check the final encoded file, including merged/repeated frames and playback timing.
    return validated_gif({"data": [{"b64_json": base64.b64encode(raw)}]})


def finish_job(job: Path, target: Path) -> None:
    thread = event_thread(job / "events.jsonl")
    archive = job / "storyboard.webp"
    original = None
    if not archive.is_file():
        original = sheet_in_thread(thread)
    with Image.open(original or archive) as opened:
        if "A" in opened.getbands() or "transparency" in opened.info:
            rgba = opened.convert("RGBA")
            if rgba.getchannel("A").getextrema() != (255, 255):
                raise ValueError("Storyboard has genuine transparency; original retained for review")
        sheet = opened.convert("RGB")
    sheet.info.clear()
    output = gif_from_sheet(sheet)
    if original:
        encoded = io.BytesIO()
        sheet.save(encoded, format="WEBP", lossless=True, method=4)
        with Image.open(io.BytesIO(encoded.getvalue())) as check:
            if check.convert("RGB").tobytes() != sheet.tobytes():
                raise ValueError("Storyboard archive failed the lossless round trip")
        atomic_write(archive, encoded.getvalue())
    atomic_write(target, output)
    atomic_json(job / "result.json", {"status": "complete", "thread_id": thread,
                                      "gif_sha256": hashlib.sha256(output).hexdigest()})
    if original:
        original.unlink(missing_ok=True)


def send(cli: Path, cwd: Path, job: Path, source: Path, source_hash: str, template: str) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError(f"Source PNG changed: {source.name}")
    job.mkdir(exist_ok=True)
    prompt = PROMPT.format(exercise=template.splitlines()[0])
    atomic_write(job / "prompt.txt", prompt.encode())
    login = subprocess.run(
        [cli, "login", "status"], capture_output=True, text=True, timeout=10, env=cli_environment(),
        check=True,
    )
    if "Logged in using ChatGPT" not in login.stdout + login.stderr:
        raise ValueError("Codex CLI login is not ChatGPT")
    atomic_json(job / "attempt.json", {"source_sha256": source_hash, "started": time.time()})
    with (job / "events.jsonl").open("xb") as events, (job / "stderr.log").open("xb") as errors:
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run([cli, "exec", "--ignore-user-config", "--ephemeral", "--json", "--enable",
                            "image_generation", "-c", 'model_reasoning_effort="low"', "-c",
                            'agents.enabled=false', "--sandbox", "read-only", "--skip-git-repo-check",
                            "--cd", cwd, f"--image={source}", "--", "-"],
                           input=prompt.encode(), stdout=events, stderr=errors, timeout=240,
                           env=cli_environment())
        os.fsync(events.fileno())


def render(cli: Path, output: Path, max_new: int | None) -> int:
    cards, jobs, cwd = (output / name for name in ("cards", "jobs", "cli-work"))
    for path in (cards, jobs, cwd):
        path.mkdir(exist_ok=True)
    version = subprocess.check_output([cli, "--version"], text=True, timeout=10).strip()
    with cli.open("rb") as executable:
        digest = hashlib.file_digest(executable, "sha256").hexdigest()
    spec = {"cli_version": version, "cli_sha256": digest,
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest()}
    configuration = output / "configuration.json"
    if configuration.exists() and json.loads(configuration.read_text()) != spec:
        raise ValueError("The pinned Codex CLI or prompt changed")
    atomic_json(configuration, spec)
    manifest = (RUN_DIR / "manifest.sqlite").as_uri()
    with contextlib.closing(sqlite3.connect(f"{manifest}?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT exercise_id, source_sha256, prompt, state, output_sha256
                             FROM jobs ORDER BY priority""").fetchall()
    if not rows:
        raise ValueError("The pinned source catalog is empty")
    existing, done, parked = set(), set(), set()
    for exercise, _, _, state, digest in rows:
        if state == "complete":
            api_asset = RUN_DIR / "cards" / f"{exercise}.gif"
            if hashlib.sha256(api_asset.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Earlier GIF changed: {exercise}")
            existing.add(exercise)
    for exercise, _, _, _, _ in rows:
        if exercise in existing:
            continue
        job = jobs / exercise
        marker = job / "result.json"
        target = cards / f"{exercise}.gif"
        if marker.is_file():
            recorded = json.loads(marker.read_text())
            if recorded["status"] == "complete":
                if hashlib.sha256(target.read_bytes()).hexdigest() != recorded["gif_sha256"]:
                    raise ValueError(f"Completed CLI GIF changed: {exercise}")
                done.add(exercise)
            else:
                parked.add(exercise)
        elif (job / "events.jsonl").exists() or (job / "attempt.json").exists():
            try:
                finish_job(job, target)
                done.add(exercise)
            except (OSError, ValueError, EOFError) as error:
                atomic_json(marker, {"status": "review", "detail": str(error)})
                parked.add(exercise)

    pending = [row for row in rows if row[0] not in existing | done | parked]
    used, resets, starting_credits = codex_usage(cli, cwd)
    attempted, consecutive_review = 0, 0
    stop_requested = False

    def stop_after_current(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop_after_current)
    signal.signal(signal.SIGINT, stop_after_current)

    def report(status: str, detail: str | None = None, current: str | None = None) -> None:
        result = {"status": status, "detail": detail, "current": current, "total": len(rows),
                  "prior_api_gifs": len(existing), "codex_cli_gifs": len(done), "review": len(parked),
                  "pending": len(rows) - len(existing) - len(done) - len(parked),
                  "included_codex_used_percent": used, "available_resets": resets,
                  "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        atomic_json(output / "progress.json", result)
        print(json.dumps(result), flush=True)

    for exercise, source_hash, template, _, _ in pending:
        if stop_requested or max_new is not None and attempted >= max_new:
            report("paused", "Stopped after the current CLI attempt")
            return 0
        if attempted:
            try:
                used, resets, credits = codex_usage(cli, cwd)
            except (OSError, ValueError, ArithmeticError) as error:
                report("paused", str(error))
                return 1
            if starting_credits is not None and (credits is None or credits < starting_credits):
                report("paused", "The account credit balance fell or became unavailable")
                return 0
        if used >= MAX_INCLUDED_USED:
            report("paused", "Included Codex usage reached the banked-reset threshold")
            return 0
        if shutil.disk_usage(output).free < MIN_DISK_BYTES:
            report("paused", "Free disk space fell below 3 GiB")
            return 0
        report("running", current=exercise)
        job = jobs / exercise
        started = time.monotonic()
        try:
            send(cli, cwd, job, CARD_DIR / f"{exercise}.png", source_hash, template)
            finish_job(job, cards / f"{exercise}.gif")
        except (OSError, ValueError, EOFError, subprocess.SubprocessError) as error:
            if not (job / "attempt.json").exists():
                report("paused", str(error))
                return 1
            atomic_json(job / "result.json", {"status": "review", "detail": str(error)})
            parked.add(exercise)
            consecutive_review += 1
        else:
            done.add(exercise)
            consecutive_review = 0
        attempted += 1
        print(f"{exercise} completed attempt in {time.monotonic() - started:.1f}s", flush=True)
        if consecutive_review >= 3:
            report("paused", "Three consecutive CLI outputs need review")
            return 1
    report("finished_with_gaps" if parked else "complete")
    return int(bool(parked))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--max-new", type=int)
    args = parser.parse_args()
    if args.max_new is not None and args.max_new < 0:
        parser.error("The request limit must be nonnegative")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The CLI GIF run is already active")
        return render(args.cli.resolve(strict=True), OUTPUT, args.max_new)


if __name__ == "__main__":
    raise SystemExit(main())
