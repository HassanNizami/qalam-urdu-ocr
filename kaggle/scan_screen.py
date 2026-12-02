#!/usr/bin/env python3
"""Cheap, resumable sharpness screen for archive.org scan items.

Input:  --items, JSONL with one object per line. Each object needs a non-empty string
        "identifier"; "imagecount" (int), "item_size" (int) and "year" are optional. Lines that
        are not JSON objects, or that lack an identifier, are skipped and not counted in "items".
Output: --out, JSONL appended with one row per screened item (rows from earlier runs stay):
        {"identifier", "ok", "width", "height", "lap_var", "ink", "std", "bytes_per_page",
        "leaf", "error"}. A failed item has ok false, null measurements and "error" = the reason
        ("not_found", "timeout", "fetch: <Exc>: <msg>", "decode: <msg>"). bytes_per_page is
        int(item_size / imagecount) when both are known and imagecount > 0, else null.
        --report, optional JSON summary of THIS run: items, screened, ok, failed,
        median_lap_var, p90_lap_var, median_ink, elapsed_s.

Fetch: one page JPEG per item, GET https://archive.org/download/<identifier>/page/n<leaf>_w800.jpg.
        The leaf is int(imagecount * --page-frac) clamped to [0, imagecount - 1]; without a usable
        imagecount it is 5. Leaves are tried in order [leaf, 5, 0] (deduplicated). A 404 moves on
        to the next leaf; any other HTTP or network error fails the item at once.

Measurements (measure_features): the page is converted to grayscale and, only when wider than
        800 px, scaled to 800 px wide with INTER_AREA (never upscaled). Then:
        lap_var  variance of the Laplacian of the grey image (higher = sharper)
        ink      fraction of pixels below grey level 128
        std      population standard deviation of the grey values, divided by 255 (0..1)
        The screen applies no pass/fail threshold; it records these numbers so that thresholds
        can be chosen afterwards. lap_var and std are rounded to 2 places, ink to 4.

Resume: every identifier already present in --out (ok or failed row) is skipped, so a re-run
        continues where it stopped. A row cut short by a kill is ignored and its item is screened
        again. Duplicate identifiers in the input are screened once.

Concurrency: --workers threads fetch in parallel; the main thread appends each row as it completes.

Exit status: 0 on success (failed items do not change it); 2 on bad arguments or a missing
--items file.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NoReturn

import cv2
import numpy as np
from PIL import Image

BASE_URL = "https://archive.org/download/{identifier}/page/n{leaf}_w800.jpg"
USER_AGENT = "qalam-ocr-research/1.0"
TARGET_WIDTH = 800
INK_LEVEL = 128
DEFAULT_LEAF = 5
MAX_REASON = 120
DEFAULT_WORKERS = 8
DEFAULT_TIMEOUT = 45.0

Row = dict[str, Any]
Fetch = Callable[[str, int, float], "Image.Image | None"]


class DecodeError(Exception):
    """The downloaded bytes do not decode as an image."""


def _fail(message: str) -> NoReturn:
    print(f"scan_screen: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def measure_features(image: Image.Image | np.ndarray) -> dict[str, int | float]:
    """Width, height, lap_var, ink and std of a 2-D grayscale page (see module docstring)."""
    if isinstance(image, Image.Image):
        gray = np.ascontiguousarray(image.convert("L"))
    else:
        gray = np.ascontiguousarray(image)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"expected a non-empty 2-D grayscale image, got shape {gray.shape}")
    if gray.dtype != np.uint8:
        raise ValueError(f"expected uint8 grey values, got {gray.dtype}")
    height, width = gray.shape
    if width > TARGET_WIDTH:
        new_height = max(1, round(height * TARGET_WIDTH / width))
        gray = cv2.resize(gray, (TARGET_WIDTH, new_height), interpolation=cv2.INTER_AREA)
        height, width = gray.shape
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    ink = float(np.count_nonzero(gray < INK_LEVEL)) / gray.size
    std = float(gray.astype(np.float64).std()) / 255.0
    return {"width": int(width), "height": int(height), "lap_var": lap_var, "ink": ink, "std": std}


def fetch_page(identifier: str, leaf: int, timeout: float) -> Image.Image | None:
    """Download one page as grayscale; None when the server answers 404."""
    url = BASE_URL.format(identifier=identifier, leaf=leaf)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            exc.close()
            return None
        raise
    try:
        with Image.open(io.BytesIO(data)) as src:
            src.load()
            return src.convert("L")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise DecodeError(str(exc)) from exc


def _as_int(value: object) -> int | None:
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


def _identifier(item: object) -> str | None:
    if not isinstance(item, dict):
        return None
    value = item.get("identifier")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _leaf_for(item: dict, page_frac: float) -> int:
    count = _as_int(item.get("imagecount"))
    if count is None or count <= 0:
        return DEFAULT_LEAF
    return min(max(int(count * page_frac), 0), count - 1)


def _short(text: str) -> str:
    return " ".join(text.split())[:MAX_REASON]


def _failure_row(identifier: str, reason: str) -> Row:
    return {
        "identifier": identifier,
        "ok": False,
        "width": None,
        "height": None,
        "lap_var": None,
        "ink": None,
        "std": None,
        "bytes_per_page": None,
        "leaf": None,
        "error": _short(reason),
    }


def _success_row(identifier: str, item: dict, leaf: int, features: dict[str, int | float]) -> Row:
    count = _as_int(item.get("imagecount"))
    size = _as_int(item.get("item_size"))
    bytes_per_page = int(size / count) if count is not None and count > 0 and size is not None else None
    return {
        "identifier": identifier,
        "ok": True,
        "width": features["width"],
        "height": features["height"],
        "lap_var": round(float(features["lap_var"]), 2),
        "ink": round(float(features["ink"]), 4),
        "std": round(float(features["std"]), 2),
        "bytes_per_page": bytes_per_page,
        "leaf": leaf,
        "error": None,
    }


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)


def _screen_one(identifier: str, item: dict, fetch: Fetch, page_frac: float, timeout: float) -> Row:
    """Screen one item. Never raises: every failure becomes an ok:false row."""
    leaves = list(dict.fromkeys([_leaf_for(item, page_frac), DEFAULT_LEAF, 0]))
    for leaf in leaves:
        try:
            page = fetch(identifier, leaf, timeout)
        except DecodeError as exc:
            return _failure_row(identifier, f"decode: {exc}")
        except Exception as exc:  # one item must never stop the run
            if _is_timeout(exc):
                return _failure_row(identifier, "timeout")
            return _failure_row(identifier, f"fetch: {type(exc).__name__}: {exc}")
        if page is None:
            continue
        try:
            features = measure_features(page)
        except Exception as exc:  # an unusable image is a decode failure for this item
            return _failure_row(identifier, f"decode: {exc}")
        return _success_row(identifier, item, leaf, features)
    return _failure_row(identifier, "not_found")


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


def _check_args(out: str | Path | None, workers: int, page_frac: float,
                limit: int | None, timeout: float) -> None:
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if not 0.0 <= page_frac <= 1.0:
        raise ValueError("page_frac must be in [0, 1]")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    if not timeout > 0:
        raise ValueError("timeout must be > 0")
    if out is None and limit != 0:
        raise ValueError("out is required unless limit is 0")


def _screen_rows(items: Iterable[dict], out: str | Path | None, *, fetch: Fetch, workers: int,
                 page_frac: float, limit: int | None, timeout: float) -> tuple[dict[str, Any], list[Row]]:
    _check_args(out, workers, page_frac, limit, timeout)
    out_path = None if out is None else Path(out)
    seen = _read_seen(out_path) if out_path is not None and out_path.is_file() else set()

    queue: list[tuple[str, dict]] = []
    for item in items:
        if limit is not None and len(queue) >= limit:
            break
        identifier = _identifier(item)
        if identifier is None or identifier in seen:
            continue
        seen.add(identifier)
        queue.append((identifier, item))

    if queue and out_path is not None:
        _terminate_partial_line(out_path)

    rows: list[Row] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: list[Future[Row]] = [
            pool.submit(_screen_one, identifier, item, fetch, page_frac, timeout)
            for identifier, item in queue
        ]
        for future in as_completed(futures):
            row = future.result()
            if out_path is not None:
                _append_row(out_path, row)
            rows.append(row)

    lap_values = [row["lap_var"] for row in rows if row["ok"]]
    ok = len(lap_values)
    summary = {
        "done": len(rows),
        "ok": ok,
        "failed": len(rows) - ok,
        "median_lap_var": round(statistics.median(lap_values), 2) if lap_values else None,
    }
    return summary, rows


def screen_items(items: Iterable[dict], out: str | Path | None, *, fetch: Fetch = fetch_page,
                 workers: int = 1, page_frac: float = 0.5, limit: int | None = None,
                 timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Screen items not yet present in out; append one JSONL row per item.

    Returns {"done", "ok", "failed", "median_lap_var"} for this run only.
    """
    summary, _ = _screen_rows(items, out, fetch=fetch, workers=workers, page_frac=page_frac,
                              limit=limit, timeout=timeout)
    return summary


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


def _p90(sorted_values: list[float]) -> float | None:
    if not sorted_values:
        return None
    return sorted_values[math.ceil(0.9 * len(sorted_values)) - 1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True, help="input JSONL, one item per line")
    parser.add_argument("--out", type=Path, default=None, help="output JSONL, appended (required unless --limit 0)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel HTTP fetches")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N not-yet-screened items (default: all)")
    parser.add_argument("--page-frac", type=float, default=0.5, help="leaf position as a fraction of imagecount")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per HTTP request")
    parser.add_argument("--report", type=Path, default=None, help="optional output JSON summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.items.is_file():
        _fail(f"items file not found: {args.items}")
    try:
        _check_args(args.out, args.workers, args.page_frac, args.limit, args.timeout)
    except ValueError as exc:
        _fail(str(exc))

    started = time.monotonic()
    items = read_items(args.items)
    summary, rows = _screen_rows(items, args.out, fetch=fetch_page, workers=args.workers,
                                 page_frac=args.page_frac, limit=args.limit, timeout=args.timeout)
    elapsed = time.monotonic() - started

    ok_rows = [row for row in rows if row["ok"]]
    lap_sorted = sorted(float(row["lap_var"]) for row in ok_rows)
    median_ink = round(statistics.median(float(row["ink"]) for row in ok_rows), 4) if ok_rows else None
    report = {
        "items": len(items),
        "screened": summary["done"],
        "ok": summary["ok"],
        "failed": summary["failed"],
        "median_lap_var": summary["median_lap_var"],
        "p90_lap_var": _p90(lap_sorted),
        "median_ink": median_ink,
        "elapsed_s": round(elapsed, 2),
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    median_text = "n/a" if summary["median_lap_var"] is None else f"{summary['median_lap_var']:.2f}"
    out_text = "None" if args.out is None else str(args.out)
    print(f"SCREEN done={summary['done']} ok={summary['ok']} fail={summary['failed']} "
          f"median_lap_var={median_text} out={out_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
