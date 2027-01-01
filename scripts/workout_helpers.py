#!/usr/bin/env python3
"""Small shared helpers for curated manifest maintenance."""

from __future__ import annotations

import re
import urllib.parse


def slugify(value: str, fallback: str = "workout") -> str:
    value = value.lower()
    value = re.sub(r"https?://", "", value)
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-{2,}", "-", value).strip("-")
    return value[:90] or fallback


def canonical_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    if host in {"youtube.com", "m.youtube.com"}:
        query = urllib.parse.parse_qs(parsed.query)
        video_id = query.get("v", [None])[0]
        if video_id:
            return f"https://www.youtube.com/watch?v={video_id}"
        if parsed.path.startswith("/shorts/"):
            short_id = parsed.path.split("/", 2)[2].split("/", 1)[0]
            return f"https://www.youtube.com/shorts/{short_id}"

    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
        if video_id:
            return f"https://www.youtube.com/watch?v={video_id}"

    clean_path = re.sub(r"/{2,}", "/", parsed.path).rstrip("/")
    return urllib.parse.urlunparse((parsed.scheme or "https", host, clean_path, "", "", ""))
