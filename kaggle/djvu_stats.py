#!/usr/bin/env python3
"""Measure the native line height of archive.org items from their DjVu XML alone.

Input: --items, JSONL with one object per line. Each object needs a non-empty string
"identifier"; "djvu_name" (str) optionally names the item's DjVu XML file. Lines that
are not JSON objects, or that lack an identifier, are skipped.
Output: --out, JSONL appended with one row per measured item (rows from earlier runs
stay): {"identifier", "ok", "pages", "lines", "median_h", "p10_h", "p90_h",
"median_w", "median_dpi", "error"}. A failed item has ok false, every measurement
null and "error" = the reason ("timeout", "fetch: <Exc>: <msg>",
"parse: <Exc>: <msg>"). No page image is ever downloaded: only the DjVu XML is fetched.

Measurements are in native scan pixels, so they rank items by expected readability
before any image is harvested. "pages" counts the pages parse_djvu returns (a usable
PAGE parameter and an integer size); "lines" counts LINE boxes with at least one
non-empty WORD. h is y2 - y1 and w is x2 - x1 of the union of a line's word boxes.
median_h, median_w and median_dpi are statistics.median cast to float; p10_h and
p90_h are nearest-rank percentiles of the heights (ascending, index ceil(q*n) - 1).
median_dpi is the median of the integer <PARAM name="DPI" value="N"> values in the
XML, null when the XML has none; it is read from the XML, never from page geometry.
A grooved column gutter is not split: a LINE with words on both sides stays one box.
A page that cannot be measured is skipped, never aborting the item; an item with no
measurable line is ok true with lines 0 and every height/width percentile null.

Resume: every identifier already present in --out (ok or failed) is skipped, so a
re-run continues where it stopped. A row cut short by a kill is closed first and its
item is measured again. Duplicate identifiers in the input are measured once.

Fetch: <archive>/download/<identifier>/<djvu_name url-quoted> when djvu_name is
given, else <archive>/download/<identifier>/<identifier>_djvu.xml.
archive_lines.TIMEOUT_S is set to --timeout for the duration of a run and restored
afterwards. Run this as "python kaggle/djvu_stats.py": archive_lines is imported from
the same directory.

Concurrency: --workers threads fetch and parse in parallel; the main thread appends
each row as it completes.

Exit status: 0 on success (failed items do not change it); 2 on bad arguments or a
missing --items file; 1 on an I/O error while writing --out.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import urllib.error
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import quote

import archive_lines
from archive_lines import ARCHIVE_BASE, fetch_djvu_xml, line_box, parse_djvu

DEFAULT_WORKERS = 6
DEFAULT_TIMEOUT = 60.0
MAX_ERROR = 200
DPI_RE = re.compile(rb'<PARAM\b[^>]*\bname="DPI"[^>]*\bvalue="(\d+)"', re.IGNORECASE)

Row = dict[str, Any]
Fetch = Callable[[str, str | None], bytes]


def _fail(message: str) -> NoReturn:
    print(f"djvu_stats: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def _short(text: str) -> str:
    return " ".join(text.split())[:MAX_ERROR]


def _identifier(obj: object) -> str | None:
    if not isinstance(obj, dict):
        return None
    value = obj.get("identifier")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _djvu_name(obj: object) -> str | None:
    if not isinstance(obj, dict):
        return None
    value = obj.get("djvu_name")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def dpi_values(xml_bytes: bytes) -> list[int]:
    """Integer DPI PARAM values in XML order; archive.org writes one per OBJECT."""
    return [int(value) for value in DPI_RE.findall(xml_bytes)]


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile of an ascending list: index ceil(q * n) - 1."""
    if not values:
        return None
    return values[max(0, math.ceil(fraction * len(values)) - 1)]


def line_heights(pages: list[Any]) -> tuple[list[int], list[int]]:
    """Heights and widths of every line box with a word, page by page.

    A page that raises is skipped on its own: one bad page never aborts the item.
    """
    heights: list[int] = []
    widths: list[int] = []
    for page in pages:
        page_heights: list[int] = []
        page_widths: list[int] = []
        try:
            for words in page.lines:
                if not words:
                    continue
                x1, y1, x2, y2 = line_box(words)
                page_heights.append(y2 - y1)
                page_widths.append(x2 - x1)
        except Exception: # one bad page must not abort the item
            continue
        heights.extend(page_heights)
        widths.extend(page_widths)
    return heights, widths


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)


def _failure_row(identifier: str, reason: str) -> Row:
    return {
        "identifier": identifier,
        "ok": False,
        "pages": None,
        "lines": None,
        "median_h": None,
        "p10_h": None,
        "p90_h": None,
        "median_w": None,
        "median_dpi": None,
        "error": _short(reason),
    }


def _measure_one(identifier: str, djvu_url: str | None, fetch: Fetch) -> Row:
    """Measure one item. Never raises: every failure becomes an ok:false row."""
    try:
        xml_bytes = fetch(identifier, djvu_url)
    except Exception as exc: # one item must never stop the run
        if _is_timeout(exc):
            return _failure_row(identifier, "timeout")
        return _failure_row(identifier, f"fetch: {type(exc).__name__}: {exc}")
    try:
        pages = parse_djvu(xml_bytes)
    except Exception as exc: # malformed XML fails the item, not the run
        return _failure_row(identifier, f"parse: {type(exc).__name__}: {exc}")
    heights, widths = line_heights(pages)
    try:
        dpi = dpi_values(xml_bytes)
    except Exception: # a DPI that cannot be read is unknown, not fatal
        dpi = []
    heights.sort()
    widths.sort()
    return {
        "identifier": identifier,
        "ok": True,
        "pages": len(pages),
        "lines": len(heights),
        "median_h": float(statistics.median(heights)) if heights else None,
        "p10_h": percentile(heights, 0.1),
        "p90_h": percentile(heights, 0.9),
        "median_w": float(statistics.median(widths)) if widths else None,
        "median_dpi": float(statistics.median(dpi)) if dpi else None,
        "error": None,
    }


def _read_seen(path: Path) -> set[str]:
    seen: set[str] = set()
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            identifier = _identifier(row)
            if identifier is not None:
                seen.add(identifier)
    return seen


def _terminate_partial_line(path: Path) -> None:
    """Add a missing newline after a row cut short by a kill, so the next append starts a fresh line."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        last = fh.read(1)
    if last != b"\n":
        with path.open("a", encoding="utf-8") as fh:
            fh.write("\n")


def _append_row(path: Path, row: Row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _djvu_url(identifier: str, name: str | None) -> str | None:
    """None keeps fetch_djvu_xml's default <identifier>_djvu.xml URL."""
    if name is None:
        return None
    return f"{ARCHIVE_BASE}/{identifier}/{quote(name, safe='')}"


def read_items(path: Path) -> list[dict]:
    """Every line that is a JSON object with a usable identifier; other lines are skipped."""
    items: list[dict] = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if _identifier(item) is not None:
                items.append(item)
    return items


def _check_args(workers: int, limit: int | None, timeout: float) -> None:
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    if not timeout > 0:
        raise ValueError("timeout must be > 0")


def run(items: Iterable[dict], out: str | Path, *, fetch: Fetch = fetch_djvu_xml,
        workers: int = DEFAULT_WORKERS, limit: int | None = None,
        timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Measure items not yet present in out; append one JSONL row per item.

    Returns {"done", "ok", "fail", "median_h"} for this run only.
    """
    _check_args(workers, limit, timeout)
    out_path = Path(out)
    seen = _read_seen(out_path) if out_path.is_file() else set()
    queue: list[tuple[str, str | None]] = []
    for item in items:
        if limit is not None and len(queue) >= limit:
            break
        identifier = _identifier(item)
        if identifier is None or identifier in seen:
            continue
        seen.add(identifier)
        queue.append((identifier, _djvu_url(identifier, _djvu_name(item))))
    if queue:
        _terminate_partial_line(out_path)

    rows: list[Row] = []
    previous_timeout = archive_lines.TIMEOUT_S
    archive_lines.TIMEOUT_S = timeout
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures: list[Future[Row]] = [
                pool.submit(_measure_one, identifier, djvu_url, fetch)
                for identifier, djvu_url in queue
            ]
            for future in as_completed(futures):
                row = future.result()
                _append_row(out_path, row)
                rows.append(row)
    finally:
        archive_lines.TIMEOUT_S = previous_timeout

    ok_rows = [row for row in rows if row["ok"]]
    medians = [float(row["median_h"]) for row in ok_rows if row["median_h"] is not None]
    return {
        "done": len(rows),
        "ok": len(ok_rows),
        "fail": len(rows) - len(ok_rows),
        "median_h": statistics.median(medians) if medians else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True, help="input JSONL, one item per line")
    parser.add_argument("--out", type=Path, required=True, help="output JSONL, appended")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"parallel XML fetches and parses (default {DEFAULT_WORKERS})")
    parser.add_argument("--limit", type=int, default=None,
                        help="measure at most N not-yet-seen items (default: all)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help="seconds per HTTP request (default 60)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.items.is_file():
        _fail(f"items file not found: {args.items}")
    try:
        _check_args(args.workers, args.limit, args.timeout)
    except ValueError as exc:
        _fail(str(exc))
    try:
        summary = run(read_items(args.items), args.out, fetch=fetch_djvu_xml,
                      workers=args.workers, limit=args.limit, timeout=args.timeout)
    except OSError as exc:
        print(f"djvu_stats: error: {exc}", file=sys.stderr)
        return 1
    median_text = "n/a" if summary["median_h"] is None else f"{summary['median_h']:.1f}"
    print(f"DJVU done={summary['done']} ok={summary['ok']} fail={summary['fail']} "
          f"median_h={median_text} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
