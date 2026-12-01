#!/usr/bin/env python3
"""Mechanical quality gate for the public-domain line-crop pool (data/pd-lines3).

Input:  --root, a directory of <book-slug>/<file>.png line crops (default data/pd-lines3).
        --ledger, optional JSONL of {"identifier": ..., "ocr_scripts": {script: count}} rows.
        kaggle/archive_items.py writes one {"identifier", "ocr_script": <string>} row per item;
        that single "ocr_script" form is also read, as {script: 1}.
Output: --out, JSONL with one row per kept crop {"image", "book", "width", "height", "std", "ink"},
        where image is "<book>/<file>" and rows follow sorted image order.
        --report, JSON: input, kept, dropped, drops (every reason, zero-filled), books (books with
        a processed crop), thresholds, and books_fewest_kept (the 10 books with the fewest kept,
        as {"book", "kept", "total"}).

Per crop: open with PIL, convert to L, then measure width, height, population std (from the
256-bin histogram) and ink = fraction of pixels < 128. A crop is kept only if height == --height,
width >= --min-width, std >= --min-std and --min-ink <= ink <= --max-ink. The first failing check
gives its reason, checked in this order: too_short (height != --height), too_thin (width),
low_contrast (std), ink_low, ink_high, unreadable (the file does not open as an image).

Book gate: a book whose ledger row has zero Arabic entries and at least one Latin entry is
dropped whole with reason latin_book. Its crops are not opened.

Nothing is deleted or moved. --limit N keeps the first N crops in sorted image order.
Exit status: 0 on success; 2 on bad arguments, a missing root or ledger, or a malformed ledger;
1 when the root has no book directories.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NoReturn

from PIL import Image

DEFAULT_ROOT = Path("data/pd-lines3")
REASONS = ("too_short", "too_thin", "low_contrast", "ink_low", "ink_high", "latin_book", "unreadable")
INK_LEVEL = 128        # a pixel counts as ink when its grey value is below this
FEWEST_BOOKS = 10      # books listed in the report, lowest kept count first
CHUNK = 64             # crops per pool task


@dataclass(frozen=True)
class Thresholds:
    height: int
    min_width: int
    min_std: float
    min_ink: float
    max_ink: float


@dataclass(frozen=True)
class Task:
    path: str
    image: str
    book: str
    thresholds: Thresholds


@dataclass(frozen=True)
class Verdict:
    image: str
    book: str
    width: int | None
    height: int | None
    std: float | None
    ink: float | None
    reason: str | None  # None means kept


def _fail(message: str) -> NoReturn:
    print(f"filter_pd_pool: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def measure(gray: Image.Image) -> tuple[int, int, float, float]:
    """Width, height, population std and ink fraction of an L-mode image."""
    width, height = gray.size
    hist = gray.histogram()
    n = sum(hist)
    if n == 0:
        raise ValueError("empty image")
    mean = sum(value * count for value, count in enumerate(hist)) / n
    var = sum(count * (value - mean) ** 2 for value, count in enumerate(hist)) / n
    ink = sum(hist[:INK_LEVEL]) / n
    return width, height, var ** 0.5, ink


def classify(width: int, height: int, std: float, ink: float, t: Thresholds) -> str | None:
    """The first failing reason for a measured crop, or None when it is kept."""
    if height != t.height:
        return "too_short"
    if width < t.min_width:
        return "too_thin"
    if std < t.min_std:
        return "low_contrast"
    if ink < t.min_ink:
        return "ink_low"
    if ink > t.max_ink:
        return "ink_high"
    return None


def check_crop(task: Task) -> Verdict:
    try:
        with Image.open(task.path) as src:
            gray = src.convert("L")
            width, height, std, ink = measure(gray)
    except (OSError, ValueError, SyntaxError):
        return Verdict(task.image, task.book, None, None, None, None, "unreadable")
    reason = classify(width, height, std, ink, task.thresholds)
    return Verdict(task.image, task.book, width, height, std, ink, reason)


def _row_scripts(row: dict, line_no: int) -> dict[str, int]:
    scripts = row.get("ocr_scripts")
    if scripts is None:
        script = row.get("ocr_script")
        return {script: 1} if isinstance(script, str) else {}
    if not isinstance(scripts, dict) or not all(
        isinstance(count, int) and not isinstance(count, bool) and count >= 0
        for count in scripts.values()
    ):
        _fail(f"ledger line {line_no}: ocr_scripts must map script names to counts")
    return {str(name): count for name, count in scripts.items()}


def load_ledger(path: Path) -> dict[str, dict[str, int]]:
    """identifier -> merged script counts, from a JSONL ledger."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        _fail(f"cannot read ledger {path}: {exc.strerror or exc}")
    found: dict[str, dict[str, int]] = {}
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            _fail(f"ledger line {line_no}: invalid JSON ({exc.msg})")
        if not isinstance(row, dict) or not isinstance(row.get("identifier"), str):
            _fail(f"ledger line {line_no}: needs a string identifier")
        bucket = found.setdefault(row["identifier"], {})
        for name, count in _row_scripts(row, line_no).items():
            bucket[name] = bucket.get(name, 0) + count
    return found


def is_latin_book(scripts: dict[str, int]) -> bool:
    return scripts.get("Arabic", 0) == 0 and scripts.get("Latin", 0) >= 1


def list_books(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def list_crops(books: list[Path]) -> list[tuple[str, Path]]:
    """(image, path) for every *.png directly inside a book directory, sorted by image."""
    entries = [
        (f"{book.name}/{crop.name}", crop)
        for book in books
        for crop in book.glob("*.png")
        if crop.is_file()
    ]
    return sorted(entries, key=lambda entry: entry[0])


def run_checks(tasks: list[Task], workers: int) -> list[Verdict]:
    if workers == 1:
        return [check_crop(task) for task in tasks]
    with multiprocessing.Pool(workers) as pool:
        return pool.map(check_crop, tasks, chunksize=CHUNK)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="directory of book dirs")
    parser.add_argument("--ledger", type=Path, default=None, help="optional items JSONL for the book gate")
    parser.add_argument("--out", type=Path, required=True, help="output kept-crops JSONL")
    parser.add_argument("--report", type=Path, required=True, help="output report JSON")
    parser.add_argument("--height", type=int, default=64, help="required crop height in pixels")
    parser.add_argument("--min-width", type=int, default=250)
    parser.add_argument("--min-std", type=float, default=25.0)
    parser.add_argument("--min-ink", type=float, default=0.02)
    parser.add_argument("--max-ink", type=float, default=0.60)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N crops (smoke runs)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.height < 1 or args.min_width < 0 or args.min_std < 0:
        _fail("--height must be >= 1; --min-width and --min-std must be >= 0")
    if not 0.0 <= args.min_ink <= args.max_ink <= 1.0:
        _fail("need 0 <= --min-ink <= --max-ink <= 1")
    if args.workers < 1:
        _fail("--workers must be >= 1")
    if args.limit is not None and args.limit < 1:
        _fail("--limit must be >= 1")
    if not args.root.is_dir():
        _fail(f"root is not a directory: {args.root}")

    books = list_books(args.root)
    if not books:
        print(f"filter_pd_pool: no book directories under {args.root}", file=sys.stderr)
        return 1
    ledger = load_ledger(args.ledger) if args.ledger is not None else {}

    entries = list_crops(books)
    if args.limit is not None:
        entries = entries[: args.limit]
    thresholds = Thresholds(args.height, args.min_width, args.min_std, args.min_ink, args.max_ink)
    latin = {
        book for book in {image.split("/", 1)[0] for image, _ in entries}
        if is_latin_book(ledger.get(book, {}))
    }

    verdicts: list[Verdict] = []
    tasks: list[Task] = []
    for image, path in entries:
        book = image.split("/", 1)[0]
        if book in latin:
            verdicts.append(Verdict(image, book, None, None, None, None, "latin_book"))
        else:
            tasks.append(Task(str(path), image, book, thresholds))
    verdicts.extend(run_checks(tasks, args.workers))
    verdicts.sort(key=lambda verdict: verdict.image)

    drops = {reason: 0 for reason in REASONS}
    per_book: dict[str, list[int]] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with args.out.open("w", encoding="utf-8") as dst:
        for verdict in verdicts:
            counts = per_book.setdefault(verdict.book, [0, 0])
            counts[1] += 1
            if verdict.reason is not None:
                drops[verdict.reason] += 1
                continue
            kept += 1
            counts[0] += 1
            row = {
                "image": verdict.image,
                "book": verdict.book,
                "width": verdict.width,
                "height": verdict.height,
                "std": round(verdict.std, 4),
                "ink": round(verdict.ink, 4),
            }
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    fewest = sorted(per_book.items(), key=lambda item: (item[1][0], item[0]))[:FEWEST_BOOKS]
    report = {
        "input": len(verdicts),
        "kept": kept,
        "dropped": len(verdicts) - kept,
        "drops": drops,
        "books": len(per_book),
        "thresholds": asdict(thresholds),
        "books_fewest_kept": [
            {"book": book, "kept": counts[0], "total": counts[1]} for book, counts in fewest
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"filter_pd_pool: input={len(verdicts)} kept={kept} dropped={len(verdicts) - kept} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
