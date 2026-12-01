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

Text gate (only with --text-ledger): a JSONL of {"image": "<book>/<file>.png", "text": <OCR text>}
rows, read once before the worker pool. For a crop that passed the geometry checks, latin fraction =
ASCII letters / all letters in its ledger text. The crop is dropped with reason latin_line when the
fraction is > --latin-max and the text has >= --latin-min-letters letters. A crop with no ledger row,
or with fewer letters, is not dropped by this rule. The report then gains latin_line in drops and a
latin_gate block (ledger_rows, crops_with_ledger = text-gate crops with a ledger row, dropped_latin,
latin_max, latin_min_letters). Without --text-ledger neither appears.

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
TEXT_REASON = "latin_line"  # added to the reasons only when --text-ledger is given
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
class LatinGate:
    max_fraction: float
    min_letters: int


@dataclass(frozen=True)
class LatinCount:
    latin: int    # ASCII letters in the ledger text
    letters: int  # all letters in the ledger text


@dataclass(frozen=True)
class Task:
    path: str
    image: str
    book: str
    thresholds: Thresholds
    latin: LatinCount | None = None
    latin_gate: LatinGate | None = None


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


def count_letters(text: str) -> LatinCount:
    letters = [ch for ch in text if ch.isalpha()]
    return LatinCount(sum(1 for ch in letters if ch.isascii()), len(letters))


def is_latin_line(count: LatinCount, gate: LatinGate) -> bool:
    """True when the ledger text has enough letters and more ASCII letters than the gate allows."""
    if count.letters == 0 or count.letters < gate.min_letters:
        return False
    return count.latin / count.letters > gate.max_fraction


def check_crop(task: Task) -> Verdict:
    try:
        with Image.open(task.path) as src:
            gray = src.convert("L")
            width, height, std, ink = measure(gray)
    except (OSError, ValueError, SyntaxError):
        return Verdict(task.image, task.book, None, None, None, None, "unreadable")
    reason = classify(width, height, std, ink, task.thresholds)
    if reason is None and task.latin is not None and task.latin_gate is not None:
        if is_latin_line(task.latin, task.latin_gate):
            reason = TEXT_REASON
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


def load_text_ledger(path: Path) -> tuple[dict[str, LatinCount], int]:
    """image -> letter counts of its ledger text, and the number of ledger rows read."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        _fail(f"cannot read text ledger {path}: {exc.strerror or exc}")
    found: dict[str, LatinCount] = {}
    rows = 0
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            _fail(f"text ledger line {line_no}: invalid JSON ({exc.msg})")
        if not isinstance(row, dict) or not isinstance(row.get("image"), str):
            _fail(f"text ledger line {line_no}: needs a string image")
        if not isinstance(row.get("text"), str):
            _fail(f"text ledger line {line_no}: needs a string text")
        found[row["image"]] = count_letters(row["text"])
        rows += 1
    return found, rows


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
    parser.add_argument("--text-ledger", type=Path, default=None,
                        help="optional JSONL {image, text} enabling the latin_line gate")
    parser.add_argument("--latin-max", type=float, default=0.5,
                        help="latin_line: drop when ASCII letters / letters is above this")
    parser.add_argument("--latin-min-letters", type=int, default=3,
                        help="latin_line: the ledger text needs at least this many letters")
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
    if not 0.0 <= args.latin_max <= 1.0 or args.latin_min_letters < 0:
        _fail("need 0 <= --latin-max <= 1 and --latin-min-letters >= 0")
    if not args.root.is_dir():
        _fail(f"root is not a directory: {args.root}")

    books = list_books(args.root)
    if not books:
        print(f"filter_pd_pool: no book directories under {args.root}", file=sys.stderr)
        return 1
    ledger = load_ledger(args.ledger) if args.ledger is not None else {}
    text_ledger: dict[str, LatinCount] = {}
    text_rows = 0
    gate: LatinGate | None = None
    if args.text_ledger is not None:
        text_ledger, text_rows = load_text_ledger(args.text_ledger)
        gate = LatinGate(args.latin_max, args.latin_min_letters)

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
            tasks.append(Task(str(path), image, book, thresholds, text_ledger.get(image), gate))
    verdicts.extend(run_checks(tasks, args.workers))
    verdicts.sort(key=lambda verdict: verdict.image)

    reasons = (*REASONS, TEXT_REASON) if gate is not None else REASONS
    drops = {reason: 0 for reason in reasons}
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
    if gate is not None:
        report["latin_gate"] = {
            "ledger_rows": text_rows,
            "crops_with_ledger": sum(1 for task in tasks if task.latin is not None),
            "dropped_latin": drops[TEXT_REASON],
            "latin_max": args.latin_max,
            "latin_min_letters": args.latin_min_letters,
        }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"filter_pd_pool: input={len(verdicts)} kept={kept} dropped={len(verdicts) - kept} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
