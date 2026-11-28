"""Build a clean validation jsonl from human-transcribed UTRSet-Real lines.

The mined newspaper dev set is noisy (cross-line spill), so it is a poor checkpoint selector.
This writes N rows {"image": <abs path>, "text": <label>} from data/train-lines/utrset-real:
the val/ images when at least N of them have usable labels, otherwise a seeded sample of
train/. Empty labels and labels under --min-chars characters are skipped.

Pass the output to kaggle/owned_finetune.py or kaggle/qalam_utrnet_ft.py via --val-jsonl;
those scripts also drop these images from their UTRSet training source.

Usage:
  .venv/bin/python kaggle/make_clean_dev.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SEED = 0


def usable_rows(root: Path, split: str, min_chars: int, counts: dict[str, int]
                ) -> list[tuple[str, str]]:
    """(stem, label) for every labels/<stem>.txt whose <split>/<stem>.jpg exists and is usable."""
    rows: list[tuple[str, str]] = []
    for label in sorted((root / "labels").glob("*.txt")):
        image = root / split / (label.stem + ".jpg")
        if not image.exists():
            continue
        text = label.read_text(encoding="utf-8").split("\n")[0].strip()
        if not text:
            counts["empty"] += 1
        elif len(text) < min_chars:
            counts["short"] += 1
        else:
            rows.append((label.stem, text))
    return rows


def build_rows(root: Path, rows: int, min_chars: int) -> tuple[str, list[dict[str, str]], dict]:
    counts = {"empty": 0, "short": 0}
    split = "val"
    candidates = usable_rows(root, "val", min_chars, counts)
    if len(candidates) < rows:
        counts = {"empty": 0, "short": 0}
        split = "train"
        candidates = usable_rows(root, "train", min_chars, counts)
    if len(candidates) < rows:
        raise SystemExit(f"only {len(candidates)} usable lines in {root}; need {rows}")
    chosen = sorted(random.Random(SEED).sample(candidates, rows))
    out = [{"image": str((root / split / (stem + ".jpg")).resolve()), "text": text}
           for stem, text in chosen]
    return split, out, {"split": split, "usable": len(candidates), **counts}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=PROJECT / "data/train-lines/utrset-real")
    parser.add_argument("--out", type=Path, default=PROJECT / "data/train-lines/utrset-dev.jsonl")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--min-chars", dest="min_chars", type=int, default=20)
    args = parser.parse_args(argv)
    if args.rows < 1:
        raise SystemExit("--rows must be >= 1")

    split, rows, info = build_rows(args.root, args.rows, args.min_chars)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"split={info['split']} usable={info['usable']} skipped_empty={info['empty']} "
          f"skipped_under_{args.min_chars}_chars={info['short']} written={len(rows)} "
          f"-> {args.out}", flush=True)
    for row in rows[:2]:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
