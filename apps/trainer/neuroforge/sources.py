"""Fetch text from Creative-Commons / public sources for training data.

Only curated source types are accepted. Each fetched dataset carries its
origin URL and a license note so attribution stays visible in the UI.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass


@dataclass
class FetchedSource:
    source: str
    license: str
    records: list[str]


ALLOWED_HOSTS = ("wikipedia.org", "github.com", "raw.githubusercontent.com")


def fetch(url: str) -> FetchedSource:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    if parsed.scheme not in ("http", "https") or not any(host.endswith(h) for h in ALLOWED_HOSTS):
        raise ValueError("Only Wikipedia, GitHub and other allowlisted public sources are supported.")

    req = urllib.request.Request(url, headers={"User-Agent": "NeuroForge/0.1 (educational data fetch)"})
    with urllib.request.urlopen(req, timeout=20) as response:
        raw = response.read(2_000_000).decode("utf-8", errors="replace")

    if "wikipedia.org" in host:
        text = _strip_html(raw)
        license_note = "CC BY-SA (Wikipedia)"
    elif "github.com" in host or "raw.githubusercontent.com" in host:
        text = raw
        license_note = "Repository license - verify before commercial use"
    else:
        text = _strip_html(raw)
        license_note = "Public page - verify license"

    records = [line.strip() for line in text.splitlines() if len(line.strip()) > 40]
    if not records:
        records = [text[:2000]] if text.strip() else []
    return FetchedSource(source=url, license=license_note, records=records[:500])


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", html)


def save(source: FetchedSource, data_dir: str) -> str:
    from pathlib import Path

    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", urllib.parse.urlparse(source.source).path)[-60:] or "source"
    path = root / f"{safe}.jsonl"
    with path.open("w") as handle:
        for record in source.records:
            handle.write(json.dumps({"text": record, "source": source.source, "license": source.license}) + "\n")
    return str(path)
