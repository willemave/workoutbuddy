#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow==13.0.0"]
# ///
"""Render standalone exercise GIFs with the OpenAI Images API."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import fcntl
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import signal
import sqlite3
import time
import uuid
from email.utils import parsedate_to_datetime
from pathlib import Path

from PIL import Image, ImageSequence

ROOT = Path(__file__).resolve().parents[1]
ILLUSTRATIONS = ROOT / "data" / "exercise_illustrations"
CARD_DIR = ILLUSTRATIONS / "luna-four-up" / "cards"
RUN_DIR = ILLUSTRATIONS / "flare-gif-v1"
CATALOG = ROOT / "skills" / "workoutbuddy" / "data" / "exercise_catalog.sqlite"
SETTINGS = {
    "model": "gpt-image-2.6-flare",
    "output_format": "gif",
    "size": "512x512",
    "quality": "low",
    "complexity": "low",
    "frame_count": "9",
    "frame_duration_ms": "200",
}
RATES = {"input_text": 5, "input_image": 8, "output_image": 30}
RESERVE_MICROUSD = 65_000
MIN_FREE_BYTES = 2 * 1024**3
WORKERS = 2
MAX_RATE_LIMIT_ATTEMPTS = 3
RATE_LIMIT_ERRORS = {"rate_limit_exceeded", "rate_limit_error"}
CARD_ERRORS = {"moderation_blocked", "invalid_image", "image_parse_error", "invalid_image_format"}
CANARIES = ("bodyweight-squat", "jumping-jack", "kettlebell-swing", "wall-push-up")


def exercise_prompt(exercise_id: str, name: str, description: str) -> str:
    instruction = (
        f"Demonstrate {name}. Catalog description: {description}\n"
        "Use the supplied four-panel illustration as pose, athlete, equipment, and style "
        "reference for a single exercise demonstration. Follow the relevant illustrated "
        "checkpoints in reading order and add coherent intermediate poses. Animate one "
        "complete repeating movement from the starting pose back to it, or a steady hold "
        "with subtle breathing for an isometric exercise. Show one full-body athlete in a "
        "single scene per frame with a stationary camera and consistent anatomy, scale, "
        "background, and clothing. Keep the illustrated equipment, grip, and support surfaces "
        "consistent throughout. Keep planted contact points fixed except where the exercise "
        "requires moving them. Show the main movement clearly. No grid, labels, or added props."
    )
    if exercise_id == "kettlebell-swing":
        return instruction + (
            " The first reference panel shows setup only. Begin the GIF at the chest-height "
            "position in the lower-left panel with both hands on the one kettlebell. Let it "
            "swing down between the thighs as the athlete hinges, then swing it back up to "
            "chest height as the hips extend. Keep the kettlebell visible in the hands in "
            "every frame, including the start and end."
        )
    return instruction


def catalog_inputs(catalog: Path, cards: Path) -> list[tuple[str, str, str]]:
    with contextlib.closing(sqlite3.connect(f"{catalog.as_uri()}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id, display_name, description FROM exercises ORDER BY id").fetchall()
    expected = {row[0] for row in rows}
    observed = {path.stem for path in cards.glob("*.png")}
    if not rows or expected != observed:
        raise ValueError(f"Catalog and PNGs disagree: {len(expected - observed)} missing, "
                         f"{len(observed - expected)} extra, {len(rows)} catalog rows")
    sources = []
    for exercise_id, name, description in rows:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", exercise_id):
            raise ValueError(f"Invalid exercise ID: {exercise_id!r}")
        path = cards / f"{exercise_id}.png"
        with Image.open(path) as image:
            if image.format != "PNG" or not all(0 < side <= 1254 for side in image.size):
                raise ValueError(f"Unexpected source format or size: {path}")
        sources.append((exercise_id, hashlib.sha256(path.read_bytes()).hexdigest(),
                        exercise_prompt(exercise_id, name, description)))
    order = {exercise_id: i for i, exercise_id in enumerate(CANARIES)}
    return sorted(sources, key=lambda row: order.get(row[0], len(CANARIES)))


def api_key() -> str:
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    with (ROOT / ".env").open() as env_file:
        for line in env_file:
            field, _, value = line.strip().partition("=")
            if field == "OPENAI_API_KEY" and value.strip():
                return value.strip().strip("\"'")
    raise ValueError("OPENAI_API_KEY is required")


def atomic_write(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def atomic_json(path: Path, data: dict) -> None:
    atomic_write(path, (json.dumps(data, ensure_ascii=False) + "\n").encode())


def post_edit(key: str, source: bytes, prompt: str, client_id: str) -> dict:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in {**SETTINGS, "prompt": prompt}.items()
    ]
    parts.extend((
        f'--{boundary}\r\nContent-Disposition: form-data; name="image[]"; filename="reference.png"\r\n'
        "Content-Type: image/png\r\n\r\n".encode(),
        source,
        f"\r\n--{boundary}--\r\n".encode(),
    ))
    started = time.monotonic()
    with contextlib.closing(http.client.HTTPSConnection("api.openai.com", timeout=120)) as connection:
        connection.request("POST", "/v1/images/edits", b"".join(parts), {
            "Authorization": f"Bearer {key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-Client-Request-Id": client_id,
        })
        response = connection.getresponse()
        raw = response.read(16 * 1024**2 + 1)
        return {
            "status": response.status,
            "request_id": response.getheader("x-request-id"),
            "retry_after": response.getheader("Retry-After"),
            "seconds": round(time.monotonic() - started, 3),
            "body": base64.b64encode(raw).decode("ascii") if len(raw) <= 16 * 1024**2 else "",
        }


def usage_cost(content: dict) -> int:
    usage = content["usage"]
    inputs = usage["input_tokens_details"]
    outputs = usage["output_tokens_details"]
    image_input, text_input = inputs["image_tokens"], inputs["text_tokens"]
    image_output = outputs["image_tokens"]
    if any(type(count) is not int or count < 0 for count in (image_input, text_input, image_output)):
        raise ValueError("Invalid billable token counts")
    if (image_input + text_input != usage["input_tokens"] or image_output != usage["output_tokens"]
            or image_input == 0 or image_output == 0):
        raise ValueError("Unexpected usage breakdown")
    return (image_input * RATES["input_image"] + text_input * RATES["input_text"]
            + image_output * RATES["output_image"])


def validated_gif(content: dict) -> bytes:
    assets = content["data"]
    if len(assets) != 1:
        raise ValueError("Expected one GIF")
    data = base64.b64decode(assets[0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(data)) as gif:
        if gif.format != "GIF" or gif.size != (512, 512) or gif.info.get("loop") != 0:
            raise ValueError("Unexpected GIF format, dimensions, or loop count")
        frames = 0
        distinct_frames = set()
        for frame in ImageSequence.Iterator(gif):
            rgb = frame.convert("RGB")
            if frame.info.get("duration") != 200:
                raise ValueError("Unexpected GIF frame duration")
            if all(low == high for low, high in rgb.getextrema()):
                raise ValueError("Blank GIF frame")
            distinct_frames.add(hashlib.sha256(rgb.tobytes()).digest())
            frames += 1
        if frames != 9:
            raise ValueError("Unexpected GIF frame count")
        if len(distinct_frames) < 2:
            raise ValueError("GIF frames are identical")
    return data


class GifRun:
    def __init__(self, db: sqlite3.Connection, output: Path, cards: Path, budget: int):
        self.db = db
        self.output = output
        self.cards = cards
        self.budget = budget
        self.assets = output / "cards"
        self.spool = output / "responses"
        self.assets.mkdir(exist_ok=True)
        self.spool.mkdir(exist_ok=True)

    def prepare(self, catalog: Path) -> None:
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS configuration (spec TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                exercise_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL, prompt TEXT NOT NULL,
                priority INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
                sends INTEGER NOT NULL DEFAULT 0, accounted INTEGER NOT NULL DEFAULT 0,
                client_id TEXT, request_id TEXT, response_model TEXT, seconds REAL,
                output_sha256 TEXT, detail TEXT
            );
        """)
        spec = json.dumps({"version": 1, "api": SETTINGS, "rates": RATES,
                           "catalog": str(catalog), "cards": str(self.cards)}, sort_keys=True)
        prior = self.db.execute("SELECT spec FROM configuration").fetchone()
        if prior:
            if prior[0] != spec:
                raise ValueError("Catalog path, source path, or pinned API settings changed")
            return
        sources = catalog_inputs(catalog, self.cards)
        with self.db:
            self.db.execute("INSERT INTO configuration VALUES (?)", (spec,))
            self.db.executemany(
                "INSERT INTO jobs (priority, exercise_id, source_sha256, prompt) VALUES (?, ?, ?, ?)",
                ((index, *source) for index, source in enumerate(sources)),
            )

    def usage(self) -> int:
        return self.db.execute("SELECT coalesce(sum(accounted), 0) FROM jobs").fetchone()[0]

    def progress(self, status: str, detail: str | None = None) -> None:
        counts = dict(self.db.execute("SELECT state, count(*) FROM jobs GROUP BY state"))
        report = {
            "status": status, "detail": detail, "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "target": sum(counts.values()), "counts": counts, "accounted_usd": self.usage() / 1_000_000,
            "budget_usd": self.budget / 1_000_000,
        }
        atomic_json(self.output / "progress.json", report)
        print(json.dumps(report), flush=True)

    def update(self, job: sqlite3.Row, state: str, cost: int, result: dict,
               detail: str | None = None, digest: str | None = None) -> None:
        with self.db:
            self.db.execute("""
                UPDATE jobs SET state=?, accounted=?, request_id=?, response_model=?, seconds=?,
                    output_sha256=?, detail=?
                WHERE exercise_id=?
            """, (state, cost, result.get("request_id"), result.get("response_model"),
                  result.get("seconds"), digest, detail, job["exercise_id"]))
        print(f"{job['exercise_id']} {state} ${cost / 1_000_000:.5f} "
              f"{result.get('seconds', '-')}s {detail or ''}", flush=True)

    def response_path(self, job: sqlite3.Row) -> Path:
        return self.spool / f"{job['exercise_id']}.{job['client_id']}.json"

    def submit(self, key: str, job: sqlite3.Row) -> dict:
        try:
            source = (self.cards / f"{job['exercise_id']}.png").read_bytes()
            if hashlib.sha256(source).hexdigest() != job["source_sha256"]:
                raise ValueError("source hash mismatch")
        except (OSError, ValueError) as error:
            result = {"status": 0, "detail": f"Local source read failed ({type(error).__name__})"}
        else:
            try:
                result = post_edit(key, source, job["prompt"], job["client_id"])
            except (OSError, http.client.HTTPException) as error:
                result = {"status": -1, "detail": f"Transport error ({type(error).__name__})"}
        atomic_json(self.response_path(job), result)
        return result

    def settle(self, job: sqlite3.Row, result: dict) -> tuple[str | None, float]:
        status = result["status"]
        try:
            content = json.loads(base64.b64decode(result.get("body", ""), validate=True))
        except (ValueError, UnicodeError):
            content = {}
        if not isinstance(content, dict):
            content = {}
        if isinstance(content.get("model"), str):
            result["response_model"] = content["model"]
        problem = content.get("error")
        code = (problem.get("code") or problem.get("type")) if isinstance(problem, dict) else None
        if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,100}", code):
            code = "unknown"
        path = self.response_path(job)
        if status == 200:
            try:
                cost = usage_cost(content)
            except (ValueError, KeyError, TypeError):
                self.update(job, "uncertain", RESERVE_MICROUSD, result, "Missing or unexpected usage")
                return "Unreconciled API usage", 0
            try:
                gif = validated_gif(content)
            except (ValueError, KeyError, TypeError, OSError, EOFError) as error:
                self.update(job, "paid_invalid", cost, result, f"GIF validation: {error}")
            else:
                digest = hashlib.sha256(gif).hexdigest()
                atomic_write(self.assets / f"{job['exercise_id']}.gif", gif)
                self.update(job, "complete", cost, result, digest=digest)
                path.unlink(missing_ok=True)
            if cost > RESERVE_MICROUSD:
                return "An output exceeded its cost reservation", 0
            return None, 0
        if status == 429 and code in RATE_LIMIT_ERRORS:
            exhausted = job["sends"] >= MAX_RATE_LIMIT_ATTEMPTS
            state = "failed" if exhausted else "pending"
            self.update(job, state, 0, result, f"HTTP 429 ({code})")
            raw_delay = result.get("retry_after")
            delay = 15 * (2 ** (job["sends"] - 1))
            if raw_delay:
                try:
                    delay = max(delay, float(raw_delay))
                except ValueError:
                    with contextlib.suppress(ValueError, TypeError, OverflowError):
                        delay = max(delay, parsedate_to_datetime(raw_delay).timestamp() - time.time())
            if exhausted or delay > 300:
                return "Repeated or extended API rate limit", 0
            return None, delay
        if status == -1 or status == 408 or status >= 500 or 200 <= status < 300:
            detail = result.get("detail", f"Ambiguous HTTP {status} ({code})")
            self.update(job, "uncertain", RESERVE_MICROUSD, result, detail)
            return detail, 0
        detail = result.get("detail", f"HTTP {status} ({code})")
        self.update(job, "failed", 0, result, detail)
        return (None if code in CARD_ERRORS else detail), 0

    def recover(self) -> str | None:
        issue = None
        for job in self.db.execute("SELECT * FROM jobs WHERE state='sending'").fetchall():
            path = self.response_path(job)
            if path.exists():
                stop, _ = self.settle(job, json.loads(path.read_text()))
                issue = issue or stop
            else:
                detail = "Previous request interrupted before a response was persisted"
                self.update(job, "uncertain", RESERVE_MICROUSD, {}, detail)
                issue = issue or detail
        for exercise_id, digest in self.db.execute(
            "SELECT exercise_id, output_sha256 FROM jobs WHERE state='complete'"
        ):
            asset = self.assets / f"{exercise_id}.gif"
            if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != digest:
                return f"Completed output missing or changed: {exercise_id}"
        return issue

    def reserve(self, job: sqlite3.Row) -> sqlite3.Row:
        with self.db:
            self.db.execute("""
                UPDATE jobs SET state='sending', sends=sends+1, accounted=?, client_id=?, detail=NULL
                WHERE exercise_id=?
            """, (RESERVE_MICROUSD, str(uuid.uuid4()), job["exercise_id"]))
        return self.db.execute("SELECT * FROM jobs WHERE exercise_id=?", (job["exercise_id"],)).fetchone()

    def generate(self, key: str, limit: int | None) -> int:
        if issue := self.recover():
            self.progress("stopped", issue)
            return 1
        self.progress("running")
        attempted = 0
        consecutive_errors = 0
        stopping = False

        def stop_after_batch(_number, _frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop_after_batch)
        signal.signal(signal.SIGINT, stop_after_batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            while not stopping and (limit is None or attempted < limit):
                if shutil.disk_usage(self.output).free < MIN_FREE_BYTES:
                    self.progress("stopped", "Available disk space fell below 2 GiB")
                    return 1
                slots = WORKERS if limit is None else min(WORKERS, limit - attempted)
                queued = self.db.execute("""
                    SELECT * FROM jobs WHERE state='pending' ORDER BY priority LIMIT ?
                """, (slots,)).fetchall()
                if not queued:
                    missing = self.db.execute("SELECT count(*) FROM jobs WHERE state!='complete'").fetchone()[0]
                    self.progress("finished_with_gaps" if missing else "complete")
                    return int(bool(missing))
                available = max(0, self.budget - self.usage()) // RESERVE_MICROUSD
                reserved = [self.reserve(job) for job in queued[:available]]
                if not reserved:
                    self.progress("stopped", "Next request would exceed the internal accounting budget")
                    return 1
                futures = [pool.submit(self.submit, key, job) for job in reserved]
                attempted += len(reserved)
                stop, delay = None, 0
                for job, future in zip(reserved, futures):
                    reason, wait = self.settle(job, future.result())
                    stop, delay = stop or reason, max(delay, wait)
                    state = self.db.execute("SELECT state FROM jobs WHERE exercise_id=?",
                                            (job["exercise_id"],)).fetchone()[0]
                    if state in {"failed", "paid_invalid"}:
                        consecutive_errors += 1
                    elif state == "complete":
                        consecutive_errors = 0
                if consecutive_errors >= 6:
                    stop = stop or "Six consecutive outputs failed"
                self.progress("stopped" if stop else "running", stop)
                if stop:
                    return 1
                if delay:
                    self.progress("backing_off", f"Rate limit; retry in {delay:.1f}s")
                    deadline = time.monotonic() + delay
                    while not stopping and (remaining := deadline - time.monotonic()) > 0:
                        time.sleep(min(remaining, 1))
        self.progress("paused", "Stopped after current requests" if stopping else "Request limit reached")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--cards", type=Path, default=CARD_DIR)
    parser.add_argument("--output", type=Path, default=RUN_DIR)
    parser.add_argument("--budget-usd", type=int, default=165)
    parser.add_argument("--max-new", type=int, help="Stop after this many submitted requests")
    parser.add_argument("--dry-run", action="store_true", help="Verify and hash the local inputs without generation")
    args = parser.parse_args()
    if args.budget_usd <= 0 or (args.max_new is not None and args.max_new <= 0):
        parser.error("Budget and request limit must be positive")
    catalog, cards, output = args.catalog.resolve(), args.cards.resolve(), args.output.resolve()
    if output == cards or output.is_relative_to(cards) or cards.is_relative_to(output):
        parser.error("Output directory and source card directory must be separate")
    if args.dry_run:
        inputs = catalog_inputs(catalog, cards)
        print(f"Verified {len(inputs)} catalog rows and matching source PNG hashes")
        return 0
    key = api_key()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A worker is already running against this output directory")
        with contextlib.closing(sqlite3.connect(output / "manifest.sqlite")) as db:
            db.row_factory = sqlite3.Row
            run = GifRun(db, output, cards, args.budget_usd * 1_000_000)
            run.prepare(catalog)
            return run.generate(key, args.max_new)


if __name__ == "__main__":
    raise SystemExit(main())
