#!/usr/bin/env python3
"""Turn the archive.org advancedsearch pages into the item list the pre-1930 harvest walks.

Input:  scrape/urdu-pre1930/pages.jsonl. Each row's "text" is a fenced block
        (opening and closing triple backticks) whose body is the JSON of an
        archive.org advancedsearch response: {"response": {"numFound", "start", "docs": [...]}}.
Output: scrape/urdu-pre1930/items.jsonl, one row per doc in page order then doc order,
        de-duplicated by identifier (first occurrence wins), and a report JSON.

A page whose fence, JSON, or response.docs shape is unusable is counted as failed and
listed by line number and url (stderr and report). Nothing is inferred: year is an int or
a 4-digit numeric string, else null; title is stripped, null when empty.

Pure stdlib. No network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PAGES = Path("scrape/urdu-pre1930/pages.jsonl")
DEFAULT_OUT = Path("scrape/urdu-pre1930/items.jsonl")
DEFAULT_REPORT = Path("scrape/urdu-pre1930/items-report.json")
FENCE = "```"
YEAR_RE = re.compile(r"[0-9]{4}")


class PageError(ValueError):
    """A page whose fence, JSON, or response shape is unusable."""


@dataclass
class Summary:
    pages_total: int = 0
    pages_read: int = 0
    failed_pages: list[dict] = field(default_factory=list)  # {"line", "url", "reason"}
    num_found: list[int | None] = field(default_factory=list)
    docs_seen: int = 0
    duplicates: int = 0
    skipped_missing_identifier: int = 0
    year_missing: int = 0
    rows: list[dict] = field(default_factory=list)


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def fence_body(text: object) -> str:
    """Return the body between the opening and closing fence of a row's text."""
    if not isinstance(text, str):
        raise PageError("text is not a string")
    lines = text.strip().splitlines()
    if len(lines) < 2 or not lines[0].startswith(FENCE) or lines[-1].strip() != FENCE:
        raise PageError("broken fence")
    return "\n".join(lines[1:-1])


def parse_page(text: object) -> tuple[int | None, list]:
    """Return (numFound, docs) from a fenced advancedsearch body.

    Raises ValueError (json.JSONDecodeError included) when the page is unusable.
    """
    payload = json.loads(fence_body(text))
    response = payload.get("response") if isinstance(payload, dict) else None
    docs = response.get("docs") if isinstance(response, dict) else None
    if not isinstance(docs, list):
        raise PageError("no response.docs list")
    num_found = response.get("numFound")
    if isinstance(num_found, bool) or not isinstance(num_found, int):
        num_found = None
    return num_found, docs


def _load_row(raw: bytes) -> dict:
    row = json.loads(raw.decode("utf-8"))
    if not isinstance(row, dict):
        raise PageError("row is not a JSON object")
    return row


def _year(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and YEAR_RE.fullmatch(value.strip()):
        return int(value.strip())
    return None


def _title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip() or None


def collect(pages: Path) -> Summary:
    """Read every page line and return the de-duplicated item rows and counts."""
    summary = Summary()
    seen: set[str] = set()
    with pages.open("rb") as src:
        for line_no, raw in enumerate(src, start=1):
            if not raw.strip():
                continue
            summary.pages_total += 1
            row: dict = {}
            try:
                row = _load_row(raw)
                num_found, docs = parse_page(row.get("text"))
            except ValueError as exc:
                summary.failed_pages.append(
                    {"line": line_no, "url": _str(row.get("url")), "reason": str(exc)})
                continue
            summary.pages_read += 1
            summary.num_found.append(num_found)
            for doc in docs:
                summary.docs_seen += 1
                identifier = doc.get("identifier") if isinstance(doc, dict) else None
                if not isinstance(identifier, str) or not identifier.strip():
                    summary.skipped_missing_identifier += 1
                    continue
                if identifier in seen:
                    summary.duplicates += 1
                    continue
                seen.add(identifier)
                year = _year(doc.get("year"))
                if year is None:
                    summary.year_missing += 1
                summary.rows.append({
                    "identifier": identifier,
                    "title": _title(doc.get("title")),
                    "year": year,
                    "source_page": line_no,
                    "source_url": _str(row.get("url")),
                    "fetched_at": _str(row.get("fetched_at")),
                })
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES, help="input pages.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output items.jsonl")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="output report JSON")
    args = parser.parse_args(argv)
    try:
        summary = collect(args.pages)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as dst:
            for item in summary.rows:
                dst.write(json.dumps(item, ensure_ascii=False) + "\n")
        out_sha256 = hashlib.sha256(args.out.read_bytes()).hexdigest()
        years = [row["year"] for row in summary.rows if row["year"] is not None]
        report = {
            "pages_read": summary.pages_read,
            "pages_failed": len(summary.failed_pages),
            "failed_pages": summary.failed_pages,
            "num_found": summary.num_found,
            "docs_seen": summary.docs_seen,
            "unique_identifiers": len(summary.rows),
            "duplicates": summary.duplicates,
            "skipped_missing_identifier": summary.skipped_missing_identifier,
            "year_missing": summary.year_missing,
            "out_sha256": out_sha256,
            "first_year": years[0] if years else None,
            "last_year": years[-1] if years else None,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for failed in summary.failed_pages:
        print(f"skipped page line {failed['line']}: {failed['url'] or '<no url>'} "
              f"({failed['reason']})", file=sys.stderr)
    print(f"archive_search_items: pages={summary.pages_total} docs={summary.docs_seen} "
          f"unique={len(summary.rows)} dup={summary.duplicates} -> {args.out}")
    if not summary.rows:
        print("error: zero identifiers survived", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
