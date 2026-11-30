#!/usr/bin/env python3
"""Convert the archive.org scrape (pages.jsonl) into a licence-ledger JSONL.

Input:  scrape/urdu-pd-items/pages.jsonl. Each row's "text" is a fenced block
        whose body is the JSON of https://archive.org/metadata/<identifier>.
Output: scrape/urdu-pd-items/items.jsonl, one item per parsable input row.

Values are copied from the payload, never inferred. Missing or unusable fields
become null (False for has_djvu_*). Rows whose fence or JSON cannot be parsed
are skipped and reported with their url.

Licence: copyright_status is archive.org's own metadata, kept as a ledger field.
It is not a licence grant; check each item before any training use.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DJVU_XML_SUFFIX = "_djvu.xml"
DJVU_TXT_SUFFIX = "_djvu.txt"


@dataclass
class Summary:
    rows_read: int = 0
    written: int = 0
    skipped: list[tuple[int, str | None, str]] = field(default_factory=list)  # (line, url, reason)
    with_djvu_xml: int = 0
    ocr_scripts: Counter = field(default_factory=Counter)


def _fence_body(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


def parse_payload(text: object) -> dict:
    """Return the archive.org metadata payload inside a fenced row body.

    Raises ValueError (json.JSONDecodeError is one) when the body is unusable.
    """
    if not isinstance(text, str):
        raise ValueError("text is not a string")
    payload = json.loads(_fence_body(text))
    if not isinstance(payload, dict):
        raise ValueError("payload is not a JSON object")
    return payload


def _load_row(raw: bytes) -> dict:
    row = json.loads(raw.decode("utf-8"))
    if not isinstance(row, dict):
        raise ValueError("row is not a JSON object")
    return row


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _file_name(files: list, suffix: str) -> str | None:
    """Return the first files[] name ending with suffix, or None."""
    for entry in files:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.endswith(suffix):
            return name
    return None


def _page_count(payload: dict) -> int | None:
    """Count the pages listed in page_numbers (its "pages" array, or the list itself)."""
    page_numbers = payload.get("page_numbers")
    if isinstance(page_numbers, dict):
        page_numbers = page_numbers.get("pages")
    return len(page_numbers) if isinstance(page_numbers, list) else None


def build_item(row: dict, payload: dict) -> dict:
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
    files = payload.get("files")
    if not isinstance(files, list):
        files = []
    language = meta.get("language")
    if not isinstance(language, (str, list)):
        language = None
    djvu_xml = _file_name(files, DJVU_XML_SUFFIX)
    djvu_txt = _file_name(files, DJVU_TXT_SUFFIX)
    return {
        "identifier": _str(meta.get("identifier")),
        "title": _str(meta.get("title")),
        "date": _str(meta.get("date")),
        "imagecount": _int(meta.get("imagecount")),
        "language": language,
        "copyright_status": _str(meta.get("possible-copyright-status")),
        "source": _str(meta.get("source")),
        "scanner": _str(meta.get("scanner")),
        "ocr_script": _str(meta.get("ocr_detected_script")),
        "ocr_script_conf": _float(meta.get("ocr_detected_script_conf")),
        "has_djvu_xml": djvu_xml is not None,
        "djvu_xml": djvu_xml,
        "has_djvu_txt": djvu_txt is not None,
        "djvu_txt": djvu_txt,
        "page_count": _page_count(payload),
        "item_size": _int(payload.get("item_size")),
        "url": _str(row.get("url")),
    }


def convert(pages: Path, out: Path) -> Summary:
    summary = Summary()
    out.parent.mkdir(parents=True, exist_ok=True)
    with pages.open("rb") as src, out.open("w", encoding="utf-8") as dst:
        for line_no, raw in enumerate(src, start=1):
            if not raw.strip():
                continue
            summary.rows_read += 1
            row: dict = {}
            try:
                row = _load_row(raw)
                item = build_item(row, parse_payload(row.get("text")))
            except ValueError as exc:
                url = _str(row.get("url"))
                summary.skipped.append((line_no, url, str(exc)))
                continue
            dst.write(json.dumps(item, ensure_ascii=False) + "\n")
            summary.written += 1
            summary.with_djvu_xml += item["has_djvu_xml"]
            summary.ocr_scripts[item["ocr_script"]] += 1
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=Path, required=True, help="input pages.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="output items.jsonl")
    args = parser.parse_args(argv)
    try:
        summary = convert(args.pages, args.out)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"rows written: {summary.written} of {summary.rows_read} -> {args.out}")
    for line_no, url, reason in summary.skipped:
        print(f"skipped malformed row at line {line_no}: {url or '<no url>'} ({reason})")
    print(f"has_djvu_xml true: {summary.with_djvu_xml}")
    print("ocr_script counts:")
    for script, count in sorted(summary.ocr_scripts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        print(f"  {script if script is not None else 'null'}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
