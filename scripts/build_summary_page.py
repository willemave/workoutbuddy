#!/usr/bin/env python3
"""Build a static HTML move index for the workout database."""

from __future__ import annotations

import html
import json
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from build_exercise_library import is_valid_exercise, normalize_name


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "canonical" / "workouts.jsonl"
OUTPUT = ROOT / "summary.html"
INDEX_OUTPUT = ROOT / "index.html"


def load_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def rel_link(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.relative_to(ROOT).as_posix()
    return candidate.as_posix()


def truncate_text(value: object, limit: int = 260) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "..."


def parse_timestamp_to_seconds(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = int(value)
        return seconds if seconds >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    if not all(part.isdigit() for part in parts):
        return None
    if len(parts) == 2:
        minutes, seconds = (int(part) for part in parts)
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = (int(part) for part in parts)
        return hours * 3600 + minutes * 60 + seconds
    return None


def youtube_move_url(source_url: str, timestamp_seconds: int | None) -> str | None:
    if timestamp_seconds is None:
        return None
    parsed = urllib.parse.urlparse(source_url or "")
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    video_id = None
    if host in {"youtube.com", "m.youtube.com"}:
        video_id = urllib.parse.parse_qs(parsed.query).get("v", [None])[0]
    elif host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]

    if not video_id:
        return None
    return f"https://www.youtube.com/watch?v={video_id}&t={timestamp_seconds}s"


def top_counts(counter: Counter[str], limit: int | None = None) -> str:
    return "\n".join(
        f'<div class="bar-row"><span>{esc(label)}</span><strong>{count}</strong></div>'
        for label, count in counter.most_common(limit)
    )


def move_name(move: Any) -> str:
    if isinstance(move, dict):
        return str(move.get("name") or "").strip()
    return str(move or "").strip()


def build_move_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        moves = record.get("moves") or []
        if not moves:
            continue
        category_path = record.get("category_path") or []
        category = " / ".join(category_path)
        equipment = record.get("equipment") or []
        focus = record.get("focus") or []
        description = truncate_text(record.get("description"))
        instructor = record.get("instructor_or_author") or record.get("source_domain") or ""

        for position, move in enumerate(moves, start=1):
            name = move_name(move)
            if not name:
                continue
            normalized = normalize_name(name)
            if not is_valid_exercise(name, normalized):
                continue
            timestamp = move.get("timestamp") if isinstance(move, dict) else None
            timestamp_seconds = parse_timestamp_to_seconds(timestamp)
            duration_seconds = move.get("duration_seconds") if isinstance(move, dict) else None
            if isinstance(duration_seconds, str) and duration_seconds.isdigit():
                duration_seconds = int(duration_seconds)
            if not isinstance(duration_seconds, int):
                duration_seconds = None
            source_url = record.get("source_url") or ""
            direct_url = youtube_move_url(source_url, timestamp_seconds) or source_url
            rows.append(
                {
                    "move": name,
                    "workout_title": record.get("title") or "",
                    "category_top": category_path[0] if category_path else "",
                    "category": category,
                    "equipment": equipment,
                    "focus": focus,
                    "source_type": record.get("source_type") or "",
                    "source_domain": record.get("source_domain") or "",
                    "source_url": source_url,
                    "direct_url": direct_url,
                    "timestamp": timestamp,
                    "duration_seconds": duration_seconds,
                    "position": position,
                    "instructor": instructor,
                    "description": description,
                }
            )
    return rows


def build_page(records: list[dict[str, Any]]) -> str:
    moves = build_move_rows(records)
    total_moves = len(moves)
    source_counts = Counter(row["source_type"] for row in moves)
    top_counts_by_category = Counter(row["category_top"] for row in moves)
    path_counts = Counter(row["category"] for row in moves)
    equipment_counts = Counter(equipment for row in moves for equipment in row["equipment"])
    focus_counts = Counter(focus for row in moves for focus in row["focus"])
    domain_counts = Counter(row["source_domain"] for row in moves)
    pt_count = top_counts_by_category.get("Physical Therapy", 0)

    category_tree: dict[str, Counter[str]] = defaultdict(Counter)
    for path, count in path_counts.items():
        top, _, rest = path.partition(" / ")
        category_tree[top][rest or top] += count

    cards = []
    for top, count in top_counts_by_category.most_common():
        cards.append(
            f"""
            <section class="category-card">
              <div class="category-head">
                <h2>{esc(top)}</h2>
                <span>{count} exercise entries</span>
              </div>
              <div class="bar-list">{top_counts(category_tree[top], 10)}</div>
            </section>
            """
        )

    table_rows = []
    for row in moves:
        equipment_text = ", ".join(row["equipment"])
        focus_text = ", ".join(row["focus"])
        equipment_tags = "".join(f'<span class="tag">{esc(item)}</span>' for item in row["equipment"])
        focus_tags = "".join(f'<span class="tag focus">{esc(item)}</span>' for item in row["focus"][:5])
        if not equipment_tags:
            equipment_tags = '<span class="muted">No equipment listed</span>'
        timestamp_label = f'@ {row["timestamp"]}' if row["timestamp"] else "source start"
        duration_label = f'{row["duration_seconds"]}s' if row["duration_seconds"] else ""
        details = "".join(
            f'<span class="pill">{esc(label)}</span>'
            for label in [timestamp_label, duration_label, row["source_type"].title()]
            if label
        )
        search_text = " ".join(
            [
                row["move"],
                row["workout_title"],
                row["category"],
                equipment_text,
                focus_text,
                row["source_domain"],
                row["instructor"],
                row["description"],
            ]
        ).lower()
        table_rows.append(
            f"""
            <tr data-category="{esc(row['category_top'])}" data-source="{esc(row['source_type'])}"
                data-equipment="{esc(equipment_text.lower())}" data-search="{esc(search_text)}">
              <td class="exercise-cell">
                <a class="title-link" href="{esc(row['direct_url'])}" target="_blank" rel="noreferrer">{esc(row['move'])}</a>
                <div class="meta-line">
                  <span>{esc(row['workout_title'])}</span>
                  <span>{esc(row['instructor'])}</span>
                </div>
                <p class="description">{esc(row['description']) or '<span class="muted">No description yet.</span>'}</p>
              </td>
              <td>
                <div class="category-path">{esc(row['category'])}</div>
                <div class="tag-list">{focus_tags}</div>
              </td>
              <td>
                <div class="detail-pills">{details}</div>
                <div class="tag-list">{equipment_tags}</div>
              </td>
              <td class="link-actions">
                <a href="{esc(row['direct_url'])}" target="_blank" rel="noreferrer">clip</a>
                <a href="{esc(row['source_url'])}" target="_blank" rel="noreferrer">source</a>
              </td>
            </tr>
            """
        )

    category_options = "\n".join(
        f'<option value="{esc(category)}">{esc(category)}</option>' for category in sorted(top_counts_by_category)
    )
    source_options = "\n".join(
        f'<option value="{esc(source)}">{esc(source.title())}</option>' for source in sorted(source_counts)
    )
    equipment_options = "\n".join(
        f'<option value="{esc(equipment.lower())}">{esc(equipment.title())}</option>'
        for equipment in sorted(equipment_counts)
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Workout Exercise Index</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7f3;
      --panel: #ffffff;
      --ink: #17201a;
      --muted: #667068;
      --line: #dfe5dc;
      --accent: #166c52;
      --accent-2: #9d4b24;
      --soft: #e9f1ed;
      --focus: #f3eee5;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
    }}
    header {{
      padding: 28px 32px 22px;
      border-bottom: 1px solid var(--line);
      background: #fbfcf8;
      position: sticky;
      top: 0;
      z-index: 10;
    }}
    .topline {{
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 22px;
    }}
    h1 {{
      font-size: 32px;
      line-height: 1.1;
      margin: 0 0 6px;
      letter-spacing: 0;
    }}
    .muted {{ color: var(--muted); font-size: 13px; }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
      gap: 10px;
    }}
    .stat {{
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 12px 14px;
    }}
    .stat strong {{ display: block; font-size: 22px; line-height: 1.1; }}
    .stat span {{ display: block; color: var(--muted); font-size: 12px; margin-top: 4px; }}
    main {{ padding: 24px 32px 40px; }}
    .grid {{
      display: grid;
      grid-template-columns: 1.2fr .8fr;
      gap: 18px;
      align-items: start;
      margin-bottom: 20px;
    }}
    .category-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }}
    .category-card, .panel {{
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 14px;
    }}
    .category-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: baseline;
      margin-bottom: 12px;
    }}
    h2 {{ margin: 0; font-size: 17px; letter-spacing: 0; }}
    .category-head span {{ color: var(--muted); font-size: 13px; white-space: nowrap; }}
    .bar-list {{ display: grid; gap: 8px; }}
    .bar-row {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      border-bottom: 1px solid #edf1eb;
      padding-bottom: 7px;
      font-size: 13px;
    }}
    .bar-row strong {{ color: var(--accent); font-variant-numeric: tabular-nums; }}
    .filters {{
      display: grid;
      grid-template-columns: 1fr 170px 170px 160px;
      gap: 10px;
      margin: 20px 0 12px;
    }}
    input, select {{
      width: 100%;
      height: 38px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: var(--panel);
      padding: 0 10px;
      color: var(--ink);
      font: inherit;
      font-size: 14px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      table-layout: fixed;
    }}
    th, td {{
      text-align: left;
      vertical-align: top;
      border-bottom: 1px solid var(--line);
      padding: 13px 14px;
      font-size: 13px;
    }}
    th {{
      background: #eef2ec;
      font-size: 12px;
      color: #3c473f;
      position: sticky;
      top: 159px;
      z-index: 5;
    }}
    tbody tr:hover {{ background: #fbfcf8; }}
    tr[hidden] {{ display: none; }}
    .exercise-cell {{ min-width: 420px; }}
    .title-link {{ color: var(--ink); font-weight: 700; text-decoration: none; font-size: 14px; }}
    .title-link:hover {{ color: var(--accent); text-decoration: underline; }}
    .description {{
      margin: 6px 0 0;
      max-width: 920px;
      color: #3e4941;
      font-size: 13px;
      line-height: 1.45;
    }}
    .meta-line {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px 12px;
      color: var(--muted);
      font-size: 12px;
      margin-top: 5px;
    }}
    .category-path {{
      color: #2d3830;
      line-height: 1.4;
      margin-bottom: 8px;
    }}
    .detail-pills, .tag-list {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 8px;
    }}
    .tag {{
      display: inline-flex;
      align-items: center;
      min-height: 23px;
      padding: 3px 8px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fbfcf8;
      color: #3c473f;
      font-size: 12px;
      line-height: 1.2;
    }}
    .tag.focus {{ background: var(--focus); }}
    .pill {{
      display: inline-flex;
      align-items: center;
      min-height: 24px;
      padding: 3px 8px;
      border-radius: 999px;
      background: var(--soft);
      color: var(--accent);
      font-size: 12px;
      font-weight: 650;
    }}
    .link-actions a {{
      display: block;
      margin-bottom: 7px;
      white-space: nowrap;
    }}
    .table-head {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
      margin-top: 10px;
    }}
    .table-head h2 {{ font-size: 20px; }}
    a {{ color: var(--accent-2); }}
    @media (max-width: 980px) {{
      header, main {{ padding-left: 16px; padding-right: 16px; }}
      .stats, .category-grid, .grid, .filters {{ grid-template-columns: 1fr; }}
      header {{ position: static; }}
      th {{ position: static; }}
      table {{ display: block; overflow-x: auto; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="topline">
      <div>
        <h1>Workout Exercise Index</h1>
        <div class="muted">Exercise-first index generated from <code>data/canonical/workouts.jsonl</code></div>
      </div>
      <div class="muted" id="visibleCount">{total_moves} visible</div>
    </div>
    <div class="stats">
      <div class="stat"><strong>{total_moves}</strong><span>Exercise entries</span></div>
      <div class="stat"><strong>{pt_count}</strong><span>Physical therapy entries</span></div>
      <div class="stat"><strong>{source_counts.get('youtube', 0)}</strong><span>YouTube clips</span></div>
      <div class="stat"><strong>{len(path_counts)}</strong><span>Exercise subcategories</span></div>
    </div>
  </header>
  <main>
    <div class="grid">
      <div class="category-grid">
        {''.join(cards)}
      </div>
      <aside class="panel">
        <h2>Focus</h2>
        <div class="bar-list">{top_counts(focus_counts, 12)}</div>
        <h2 style="margin-top:18px">Equipment</h2>
        <div class="bar-list">{top_counts(equipment_counts, 12)}</div>
        <h2 style="margin-top:18px">Top Domains</h2>
        <div class="bar-list">{top_counts(domain_counts, 10)}</div>
      </aside>
    </div>

    <div class="table-head">
      <h2>Exercise Index</h2>
      <div class="muted">Workouts are source context; rows are exercise occurrences with direct links where timestamps exist.</div>
    </div>
    <div class="filters">
      <input id="search" type="search" placeholder="Search exercise, focus, source context, category, equipment, domain">
      <select id="category"><option value="">All categories</option>{category_options}</select>
      <select id="source"><option value="">All sources</option>{source_options}</select>
      <select id="equipment">
        <option value="">All equipment</option>
        {equipment_options}
      </select>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:36%">Exercise</th>
          <th style="width:22%">Category / Focus</th>
          <th style="width:26%">Details</th>
          <th style="width:8%">Links</th>
        </tr>
      </thead>
      <tbody id="rows">
        {''.join(table_rows)}
      </tbody>
    </table>
  </main>
  <script>
    const search = document.getElementById('search');
    const category = document.getElementById('category');
    const source = document.getElementById('source');
    const equipment = document.getElementById('equipment');
    const visibleCount = document.getElementById('visibleCount');
    const rows = Array.from(document.querySelectorAll('#rows tr'));

    function applyFilters() {{
      const q = search.value.trim().toLowerCase();
      const cat = category.value;
      const src = source.value;
      const eq = equipment.value;
      let visible = 0;
      for (const row of rows) {{
        const ok =
          (!q || row.dataset.search.includes(q)) &&
          (!cat || row.dataset.category === cat) &&
          (!src || row.dataset.source === src) &&
          (!eq || row.dataset.equipment.includes(eq));
        row.hidden = !ok;
        if (ok) visible += 1;
      }}
      visibleCount.textContent = `${{visible}} visible`;
    }}

    [search, category, source, equipment].forEach((el) => el.addEventListener('input', applyFilters));
  </script>
</body>
</html>
"""


def main() -> None:
    records = load_records()
    move_count = len(build_move_rows(records))
    page = build_page(records)
    OUTPUT.write_text(page, encoding="utf-8")
    INDEX_OUTPUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUTPUT} and {INDEX_OUTPUT} with {move_count} exercise entries")


if __name__ == "__main__":
    main()
