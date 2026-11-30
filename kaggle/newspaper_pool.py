#!/usr/bin/env python3
"""Clean the mined newspaper line pool into a training pool plus a human-audit sample.

Input:  --pool, a JSONL file of {"image": <path>, "text": <label>} rows. Image paths are
        relative to --root (e.g. qaari-lines/train/<hash>-L<nnn>.png under data/train-lines).
Output: <out-dir>/news-train.jsonl       surviving rows as {"image", "text"}, input order, unchanged
        <out-dir>/news-audit-300.jsonl   audit sample as {"image", "text", "source_page"}
        <out-dir>/news-report.json       counts, label lengths, page counts, label density, sha256 of news-train

Filters run in this order; each row is dropped by the first filter it fails, and counted there:
  split_filter    --split train or val keeps only rows whose image path has a "/train/" or
                  "/val/" component; the default --split any keeps every row
  missing_image   the image path does not exist under --root
  label_length    len(text.strip()) < 15 or > 300 characters
  script_purity   the stripped label is empty, or fewer than 80 percent of its non-space
                  characters are in the Arabic block U+0600-U+06FF
  repeated_label  the exact stripped label occurs more than 2 times among the rows that
                  passed the filters above: the first 2 are kept, the rest are dropped
  word_count      fewer than 2 or more than 40 whitespace-separated words
  label_density   len(text) * 100 / image width in px is above --max-chars-per-100px (default
                  8.0); an image PIL cannot open is dropped here too, and is also counted
                  under unreadable_image in the report

Labels are copied as read; nothing is repaired and no image is rewritten. The source page of a
row is the image file stem before its last "-L" (the stem of qaari-lines/train/<hash>-L000.png
is <hash>). The audit sample is drawn with random.Random(20261130) from the survivors, with at
most 3 rows per source page; the sample is written back in input order.

Exit status: 0 on success (dropped rows do not fail the run); 2 on an I/O, decoding or JSON error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from PIL import Image

TRAIN_FILE = "news-train.jsonl"
AUDIT_FILE = "news-audit-300.jsonl"
REPORT_FILE = "news-report.json"
AUDIT_SEED = 20261130
AUDIT_SIZE = 300
AUDIT_PER_PAGE_CAP = 3
MIN_CHARS, MAX_CHARS = 15, 300
ARABIC_LO, ARABIC_HI = 0x0600, 0x06FF
MIN_ARABIC_NUM, MIN_ARABIC_DEN = 4, 5  # arabic share must be >= 4/5 (80 percent)
REPEAT_KEEP = 2
MIN_WORDS, MAX_WORDS = 2, 40
DEFAULT_MAX_CHARS_PER_100PX = 8.0

SPLITS = ("any", "train", "val")
SPLIT_FILTER = "split_filter"
MISSING_IMAGE = "missing_image"
LABEL_LENGTH = "label_length"
SCRIPT_PURITY = "script_purity"
REPEATED_LABEL = "repeated_label"
WORD_COUNT = "word_count"
LABEL_DENSITY = "label_density"
UNREADABLE_IMAGE = "unreadable_image"  # sub-count of LABEL_DENSITY, not a filter of its own
FILTERS = (SPLIT_FILTER, MISSING_IMAGE, LABEL_LENGTH, SCRIPT_PURITY, REPEATED_LABEL,
           WORD_COUNT, LABEL_DENSITY)


@dataclass(frozen=True)
class Row:
    image: str
    text: str

    @property
    def stripped(self) -> str:
        return self.text.strip()

    @property
    def source_page(self) -> str:
        stem = Path(self.image).stem
        head, sep, _ = stem.rpartition("-L")
        return head if sep else stem


def read_pool(path: Path) -> list[Row]:
    """Return the rows of a pool JSONL in file order. Blank lines are ignored."""
    rows = []
    with path.open(encoding="utf-8") as src:
        for number, raw in enumerate(src, start=1):
            line = raw.strip()
            if not line:
                continue
            data = json.loads(line)
            image, text = data.get("image"), data.get("text")
            if not isinstance(image, str) or not isinstance(text, str):
                raise ValueError(f"{path}:{number}: row needs string 'image' and 'text'")
            rows.append(Row(image, text))
    return rows


def arabic_share_ok(text: str) -> bool:
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return False
    arabic = sum(ARABIC_LO <= ord(ch) <= ARABIC_HI for ch in chars)
    return arabic * MIN_ARABIC_DEN >= len(chars) * MIN_ARABIC_NUM


def _filter(rows: list[Row], name: str, keep, dropped: Counter) -> list[Row]:
    """Return the rows that pass keep(row), in order, counting the rest under name."""
    kept = []
    for row in rows:
        if keep(row):
            kept.append(row)
        else:
            dropped[name] += 1
    return kept


def _drop_repeats(rows: list[Row], dropped: Counter) -> list[Row]:
    """Keep the first REPEAT_KEEP rows of each stripped label that occurs more than REPEAT_KEEP times."""
    totals = Counter(row.stripped for row in rows)
    seen: Counter = Counter()
    kept = []
    for row in rows:
        key = row.stripped
        seen[key] += 1
        if totals[key] > REPEAT_KEEP and seen[key] > REPEAT_KEEP:
            dropped[REPEATED_LABEL] += 1
        else:
            kept.append(row)
    return kept


def _in_split(row: Row, split: str) -> bool:
    """True if split is 'any', or the image path has a '/<split>/' path component."""
    return split == "any" or f"/{split}/" in f"/{row.image}"


def _image_width(path: Path) -> int | None:
    """Return the pixel width of the image at path, or None if PIL cannot read it."""
    try:
        with Image.open(path) as image:
            width = image.width
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return width if width > 0 else None


def _drop_dense(rows: list[Row], root: Path, limit: float,
                dropped: Counter) -> tuple[list[Row], list[float], int]:
    """Drop rows whose chars_per_100px is above limit or whose image cannot be opened.

    Return the survivors (input order), their chars_per_100px (parallel list), and the number of
    unreadable images. Every drop is counted under LABEL_DENSITY.
    """
    kept, densities, unreadable = [], [], 0
    for row in rows:
        width = _image_width(root / row.image)
        if width is None:
            unreadable += 1
            dropped[LABEL_DENSITY] += 1
            continue
        # Multiply before dividing so 40 chars on 1000 px is exactly 4.0.
        density = len(row.text) * 100 / width
        if density > limit:
            dropped[LABEL_DENSITY] += 1
        else:
            kept.append(row)
            densities.append(density)
    return kept, densities, unreadable


class Screened(NamedTuple):
    survivors: list[Row]
    dropped: Counter
    densities: list[float]  # chars_per_100px of each survivor, parallel to survivors
    unreadable: int


def screen(rows: list[Row], root: Path, split: str = "any",
           max_chars_per_100px: float = DEFAULT_MAX_CHARS_PER_100PX) -> Screened:
    """Apply the filters in order; return the survivors (input order), drops by filter, densities."""
    dropped: Counter = Counter({name: 0 for name in FILTERS})
    stage = _filter(rows, SPLIT_FILTER, lambda row: _in_split(row, split), dropped)
    stage = _filter(stage, MISSING_IMAGE, lambda row: (root / row.image).is_file(), dropped)
    stage = _filter(stage, LABEL_LENGTH,
                    lambda row: MIN_CHARS <= len(row.stripped) <= MAX_CHARS, dropped)
    stage = _filter(stage, SCRIPT_PURITY, lambda row: arabic_share_ok(row.stripped), dropped)
    stage = _drop_repeats(stage, dropped)
    stage = _filter(stage, WORD_COUNT,
                    lambda row: MIN_WORDS <= len(row.stripped.split()) <= MAX_WORDS, dropped)
    stage, densities, unreadable = _drop_dense(stage, root, max_chars_per_100px, dropped)
    return Screened(stage, dropped, densities, unreadable)


def _percentile(values: list[float], pct: int) -> float | None:
    """Nearest-rank percentile of values; None when values is empty."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


def _round2(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def sample_audit(survivors: list[Row], size: int = AUDIT_SIZE,
                 per_page: int = AUDIT_PER_PAGE_CAP, seed: int = AUDIT_SEED) -> list[Row]:
    """Draw up to size rows with at most per_page rows from any source page; input order."""
    rng = random.Random(seed)
    order = list(range(len(survivors)))
    rng.shuffle(order)
    taken: Counter = Counter()
    picked: list[int] = []
    for index in order:
        if len(picked) == size:
            break
        page = survivors[index].source_page
        if taken[page] < per_page:
            taken[page] += 1
            picked.append(index)
    return [survivors[index] for index in sorted(picked)]


def length_stats(rows: list[Row]) -> dict:
    if not rows:
        return {"min": None, "median": None, "max": None}
    lengths = [len(row.stripped) for row in rows]
    return {"min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(pool: Path, root: Path, out_dir: Path, split: str = "any",
        train_name: str = TRAIN_FILE, audit_name: str = AUDIT_FILE,
        report_name: str = REPORT_FILE,
        max_chars_per_100px: float = DEFAULT_MAX_CHARS_PER_100PX) -> dict:
    """Write the three output files under out_dir and return the report dict."""
    rows = read_pool(pool)
    screened = screen(rows, root, split, max_chars_per_100px)
    survivors, dropped = screened.survivors, screened.dropped

    train_path = out_dir / train_name
    with train_path.open("w", encoding="utf-8") as dst:
        for row in survivors:
            dst.write(json.dumps({"image": row.image, "text": row.text}, ensure_ascii=False) + "\n")

    audit = sample_audit(survivors)
    audit_path = out_dir / audit_name
    with audit_path.open("w", encoding="utf-8") as dst:
        for row in audit:
            dst.write(json.dumps({"image": row.image, "text": row.text,
                                  "source_page": row.source_page}, ensure_ascii=False) + "\n")

    report = {
        "input_rows": len(rows),
        "survivors": len(survivors),
        "dropped": {name: dropped[name] for name in FILTERS},
        "label_density": {
            "max_chars_per_100px": max_chars_per_100px,
            "dropped": dropped[LABEL_DENSITY],
            "unreadable_image": screened.unreadable,
            "chars_per_100px": {"p50": _round2(_percentile(screened.densities, 50)),
                                "p99": _round2(_percentile(screened.densities, 99))},
        },
        "label_length_chars": {"before": length_stats(rows), "after": length_stats(survivors)},
        "distinct_pages": {"before": len({row.source_page for row in rows}),
                           "after": len({row.source_page for row in survivors})},
        "audit": {"file": audit_name, "rows": len(audit), "requested": AUDIT_SIZE,
                  "seed": AUDIT_SEED, "per_page_cap": AUDIT_PER_PAGE_CAP,
                  "pages": len({row.source_page for row in audit})},
        "train_file": train_name,
        "train_sha256": _sha256(train_path),
    }
    (out_dir / report_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"report": report, "out_dir": out_dir}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", type=Path, required=True,
                        help="mined newspaper pool JSONL with image and text per row")
    parser.add_argument("--root", type=Path, required=True,
                        help="directory the pool's image paths are relative to")
    parser.add_argument("--out-dir", dest="out_dir", type=Path, required=True,
                        help="directory for the output files")
    parser.add_argument("--split", choices=SPLITS, default="any",
                        help="keep only rows whose image path has this /train/ or /val/ "
                             "component; the default keeps all rows")
    parser.add_argument("--max-chars-per-100px", dest="max_chars_per_100px", type=float,
                        default=DEFAULT_MAX_CHARS_PER_100PX,
                        help="drop rows whose len(text) per 100 px of image width is above "
                             f"this (default: {DEFAULT_MAX_CHARS_PER_100PX})")
    parser.add_argument("--out-name", default=TRAIN_FILE,
                        help=f"train file name under --out-dir (default: {TRAIN_FILE})")
    parser.add_argument("--audit-name", default=AUDIT_FILE,
                        help=f"audit file name under --out-dir (default: {AUDIT_FILE})")
    parser.add_argument("--report-name", default=REPORT_FILE,
                        help=f"report file name under --out-dir (default: {REPORT_FILE})")
    args = parser.parse_args(argv)
    if not args.max_chars_per_100px > 0:  # also rejects nan
        parser.error("--max-chars-per-100px must be a positive number")
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        result = run(args.pool, args.root, args.out_dir, split=args.split,
                     train_name=args.out_name, audit_name=args.audit_name,
                     report_name=args.report_name,
                     max_chars_per_100px=args.max_chars_per_100px)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = result["report"]
    out_dir = result["out_dir"]
    print(f"input rows: {report['input_rows']}")
    for name in FILTERS:
        print(f"{name}: dropped {report['dropped'][name]}")
    print(f"  unreadable_image: {report['label_density']['unreadable_image']}")
    print(f"survivors: {report['survivors']} -> {out_dir / report['train_file']}")
    print(f"audit: {report['audit']['rows']} rows from {report['audit']['pages']} pages "
          f"-> {out_dir / report['audit']['file']}")
    print(f"report: {out_dir / args.report_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
