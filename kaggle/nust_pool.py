#!/usr/bin/env python3
"""Convert the NUST-UHWR corpus into {image, text} pool JSONL for kaggle/owned_finetune.py.

Input:  <root>/train.txt and <root>/val.txt. Each line is <relative image path><TAB><Urdu label>;
        the image path is relative to <root> (e.g. Dataset/images/10136.jpg).
Output: <out-dir>/nust-train.jsonl and <out-dir>/nust-val.jsonl, one
        {"image": <absolute POSIX path>, "text": <label>} object per kept row.

A row is skipped, and counted by reason, when it has no tab separator, its label is empty
after .strip(), or its image file is missing. Labels are copied as read (outer whitespace
stripped only); nothing is repaired. test.txt is not converted. Fully blank lines are ignored.

Exit status: 0 on success (skipped rows do not fail the run); 2 on an I/O or decoding error.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from qalam_ocr.engine.hrnet_ctc import build_charset

SPLITS = ("train", "val")
TOP_OUT_OF_CHARSET = 20
REASON_NO_TAB = "no tab separator"
REASON_EMPTY_LABEL = "empty label"
REASON_MISSING_IMAGE = "missing image"


@dataclass
class SplitSummary:
    rows_read: int = 0
    skipped: Counter = field(default_factory=Counter)
    texts: list[str] = field(default_factory=list)

    @property
    def written(self) -> int:
        return len(self.texts)


def convert_split(root: Path, split: str, out_dir: Path) -> SplitSummary:
    """Write out_dir/nust-<split>.jsonl from root/<split>.txt and return the counts."""
    summary = SplitSummary()
    list_path = root / f"{split}.txt"
    out_path = out_dir / f"nust-{split}.jsonl"
    with list_path.open(encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        for raw in src:
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            summary.rows_read += 1
            rel, sep, label = line.partition("\t")
            text = label.strip()
            image = root / rel
            if not sep:
                reason = REASON_NO_TAB
            elif not text:
                reason = REASON_EMPTY_LABEL
            elif not image.is_file():
                reason = REASON_MISSING_IMAGE
            else:
                reason = None
            if reason is not None:
                summary.skipped[reason] += 1
                continue
            row = {"image": image.resolve().as_posix(), "text": text}
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary.texts.append(text)
    return summary


def label_length_summary(texts: list[str]) -> str:
    if not texts:
        return "n/a (no labels written)"
    lengths = [len(text) for text in texts]
    return (f"min={min(lengths)} median={statistics.median(lengths):g} "
            f"max={max(lengths)}")


def out_of_charset(texts: list[str]) -> tuple[Counter, int]:
    """(counts of characters not in the owned charset, number of rows containing any)."""
    allowed = set(build_charset()[1:])  # index 0 is the CTC blank, not a character
    outside: Counter = Counter()
    rows = 0
    for text in texts:
        bad = [ch for ch in text if ch not in allowed]
        if bad:
            rows += 1
            outside.update(bad)
    return outside, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True,
                        help="UHWR directory holding train.txt, val.txt and Dataset/")
    parser.add_argument("--out-dir", dest="out_dir", type=Path, required=True,
                        help="directory for nust-train.jsonl and nust-val.jsonl")
    args = parser.parse_args(argv)
    root, out_dir = args.root, args.out_dir
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        results = {split: convert_split(root, split, out_dir) for split in SPLITS}
    except (OSError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    all_texts: list[str] = []
    for split in SPLITS:
        summary = results[split]
        all_texts.extend(summary.texts)
        reasons = ", ".join(f"{reason}: {count}"
                            for reason, count in sorted(summary.skipped.items())) or "none"
        print(f"{split}: rows read {summary.rows_read}, written {summary.written} "
              f"-> {out_dir / f'nust-{split}.jsonl'}")
        print(f"{split}: skipped {sum(summary.skipped.values())} ({reasons})")
    print(f"label length in characters (written rows): {label_length_summary(all_texts)}")
    outside, rows = out_of_charset(all_texts)
    print(f"characters outside owned charset: {sum(outside.values())} occurrences in "
          f"{rows} rows, {len(outside)} distinct")
    for ch, count in outside.most_common(TOP_OUT_OF_CHARSET):
        print(f"  U+{ord(ch):04X} {ascii(ch)} x{count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
