"""Frozen scoring and grouped-split contract for the base-model comparison.

The sweep is 5 base models x 4 datasets x 3 learning rates. Before this module
every script averaged per-example CER, so a model that won on short lines could
lose on the corpus and two runs were not rankable; and no split grouped by book,
so a dev line could come from the same book the model trained on.

This module is the single contract:

* ``group_key`` groups whole items, never lines. Newspaper crops named
  ``<24-hex>-L<n>.png`` belong to their archive.org item; every other path
  belongs to its parent directory (the book slug under ``data/pd-lines3/<book>/``).
* ``grouped_split`` moves whole groups to dev with a frozen seed, stopping at the
  first group that would push dev above ``dev_frac * len(rows)``.
* ``score`` normalizes both sides with ``normalization.EVAL`` and reports
  corpus-pooled micro CER/WER next to per-line median, tail share and mean.
* ``format_block`` prints those numbers once, in a fixed order, two decimals.

Usage:
  python kaggle/protocol.py --split POOL.jsonl --dev-out DEV.jsonl --train-out TRAIN.jsonl --summary SPLIT.json
  python kaggle/protocol.py --score PREDS.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NEWSPAPER_CROP = re.compile(r"^(?P<item>[0-9a-f]{24})-L\d+$")
DEFAULT_DEV_FRAC = 0.10
DEFAULT_SEED = 20261202

Row = TypeVar("Row")


def group_key(image: str) -> str:
    """Return the whole-item group for an image path, without touching the filesystem.

    A newspaper crop stem is ``<24-hex archive.org item>-L<line>``, so every line
    of that item maps to the same 24-hex id. Any other path maps to its parent
    directory name, which is the book slug for ``data/pd-lines3/<book>/``.

    >>> group_key("data/pd-lines3/history/line-01.png")
    'history'
    >>> group_key("data/news/0123456789abcdef01234567/0123456789abcdef01234567-L01.png")
    '0123456789abcdef01234567'
    """
    if not isinstance(image, str):
        raise TypeError(f"group_key() expects str, got {type(image).__name__}")
    path = PurePosixPath(image.replace("\\", "/"))
    match = NEWSPAPER_CROP.fullmatch(path.stem)
    if match is not None:
        return match.group("item")
    return path.parent.name


def _row_group(row: Any, key: Callable[[Any], str]) -> str:
    """Apply *key*, letting the default group_key also accept pool dicts with "image"."""
    if key is group_key and isinstance(row, Mapping):
        image = row.get("image")
        if not isinstance(image, str):
            raise ValueError("pool row needs a string 'image'")
        return group_key(image)
    return key(row)


def grouped_split(
    rows: Sequence[Row],
    dev_frac: float = DEFAULT_DEV_FRAC,
    seed: int = DEFAULT_SEED,
    key: Callable[[Any], str] = group_key,
) -> tuple[list[Row], list[Row]]:
    """Split *rows* into (train, dev), moving whole groups and never splitting one.

    Groups are shuffled with ``random.Random(seed)``. They are added to dev in
    that order until the next group would push ``len(dev)`` above
    ``dev_frac * len(rows)``; the walk stops there rather than skipping ahead.
    Both returned lists keep the input order of their rows. The default *key*
    also accepts pool rows shaped like ``{"image": str, "text": str}``.
    """
    if not rows:
        raise ValueError("cannot split an empty pool")
    if not 0.0 < dev_frac < 1.0:
        raise ValueError(f"dev_frac must be in (0, 1), got {dev_frac!r}")

    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(_row_group(row, key), []).append(index)

    order = list(groups)
    random.Random(seed).shuffle(order)

    budget = dev_frac * len(rows)
    dev_indices: set[int] = set()
    for name in order:
        members = groups[name]
        if len(dev_indices) + len(members) > budget:
            break
        dev_indices.update(members)

    train_rows = [row for index, row in enumerate(rows) if index not in dev_indices]
    dev_rows = [row for index, row in enumerate(rows) if index in dev_indices]

    dev_groups = {_row_group(row, key) for row in dev_rows}
    train_groups = {_row_group(row, key) for row in train_rows}
    assert dev_groups.isdisjoint(train_groups), (
        f"group leaked into both sides: {sorted(dev_groups & train_groups)}")
    return train_rows, dev_rows


def score(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float | int]:
    """Score paired references and hypotheses after ``normalize(..., EVAL)``.

    ``micro_cer`` and ``micro_wer`` pool edit distances over corpus totals and
    are percentages. ``median_line_cer``, ``mean_line_cer`` and
    ``share_over_50`` are percentages over lines with a non-empty reference;
    empty reference lines are skipped there but still counted in ``n``. An empty
    hypothesis against a non-empty reference is 100 %.
    """
    from qalam_ocr.metrics import edit_distance
    from qalam_ocr.normalization import EVAL, normalize

    if len(refs) != len(hyps):
        raise ValueError(
            f"references ({len(refs)}) and hypotheses ({len(hyps)}) must have the same length")

    refs_n = [normalize(ref, EVAL) for ref in refs]
    hyps_n = [normalize(hyp, EVAL) for hyp in hyps]

    total_ref_chars = sum(len(ref) for ref in refs_n)
    char_errors = sum(
        edit_distance(ref, hyp) for ref, hyp in zip(refs_n, hyps_n, strict=True))
    micro_cer = 100.0 * char_errors / total_ref_chars if total_ref_chars else 0.0

    ref_tokens = [ref.split() for ref in refs_n]
    hyp_tokens = [hyp.split() for hyp in hyps_n]
    total_ref_words = sum(len(tokens) for tokens in ref_tokens)
    word_errors = sum(
        edit_distance(ref, hyp)
        for ref, hyp in zip(ref_tokens, hyp_tokens, strict=True))
    micro_wer = 100.0 * word_errors / total_ref_words if total_ref_words else 0.0

    line_cers = [
        100.0 * edit_distance(ref, hyp) / len(ref)
        for ref, hyp in zip(refs_n, hyps_n, strict=True)
        if ref
    ]
    if line_cers:
        median_line_cer = float(statistics.median(line_cers))
        mean_line_cer = float(statistics.fmean(line_cers))
        share_over_50 = 100.0 * sum(1 for cer in line_cers if cer > 50.0) / len(line_cers)
    else:
        median_line_cer = mean_line_cer = share_over_50 = 0.0

    return {
        "n": len(refs_n),
        "micro_cer": micro_cer,
        "micro_wer": micro_wer,
        "median_line_cer": median_line_cer,
        "share_over_50": share_over_50,
        "mean_line_cer": mean_line_cer,
    }


_BLOCK_ORDER = (
    "micro_cer",
    "micro_wer",
    "median_line_cer",
    "share_over_50",
    "mean_line_cer",
)


def format_block(m: dict[str, float | int]) -> str:
    """Render one score dict as fixed-order ``name=value`` lines, two decimals."""
    from qalam_ocr.normalization import EVAL

    lines = [f"n={int(m['n'])}"]
    lines.extend(f"{name}={float(m[name]):.2f}" for name in _BLOCK_ORDER)
    lines.append(f"normalizer={EVAL.name}")
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    with handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: row must be a JSON object")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_split(args: argparse.Namespace) -> int:
    from qalam_ocr.normalization import EVAL

    rows = _read_jsonl(args.split)
    train_rows, dev_rows = grouped_split(rows, dev_frac=args.dev_frac, seed=args.seed)

    _write_jsonl(args.dev_out, dev_rows)
    _write_jsonl(args.train_out, train_rows)

    dev_groups = {_row_group(row, group_key) for row in dev_rows}
    train_groups = {_row_group(row, group_key) for row in train_rows}
    all_groups = dev_groups | train_groups
    summary = {
        "dev_frac": args.dev_frac,
        "seed": args.seed,
        "normalizer": EVAL.name,
        "groups": {
            "total": len(all_groups),
            "dev": len(dev_groups),
            "train": len(train_groups),
        },
        "rows": {
            "total": len(rows),
            "dev": len(dev_rows),
            "train": len(train_rows),
        },
        "files": {
            "dev": {
                "path": str(args.dev_out),
                "rows": len(dev_rows),
                "sha256": _sha256(args.dev_out),
            },
            "train": {
                "path": str(args.train_out),
                "rows": len(train_rows),
                "sha256": _sha256(args.train_out),
            },
        },
    }
    _write_json(args.summary, summary)
    print(
        f"split groups={len(all_groups)} rows={len(rows)} dev={len(dev_rows)} "
        f"train={len(train_rows)} -> {args.summary}",
        flush=True,
    )
    return 0


def _run_score(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.score)
    refs: list[str] = []
    hyps: list[str] = []
    for number, row in enumerate(rows, start=1):
        ref, hyp = row.get("ref"), row.get("hyp")
        if not isinstance(ref, str) or not isinstance(hyp, str):
            raise ValueError(f"{args.score}:{number}: row needs string 'ref' and 'hyp'")
        refs.append(ref)
        hyps.append(hyp)
    print(json.dumps(score(refs, hyps), ensure_ascii=False, indent=2))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", type=Path, metavar="POOL.jsonl",
                      help="pool rows to split into dev and train")
    mode.add_argument("--score", type=Path, metavar="PREDS.jsonl",
                      help="rows with ref and hyp to score")
    parser.add_argument("--dev-out", type=Path, default=None,
                        help="dev output JSONL (--split)")
    parser.add_argument("--train-out", type=Path, default=None,
                        help="train output JSONL (--split)")
    parser.add_argument("--summary", type=Path, default=None,
                        help="split summary JSON (--split)")
    parser.add_argument("--dev-frac", type=float, default=DEFAULT_DEV_FRAC,
                        help=f"target dev fraction (default {DEFAULT_DEV_FRAC})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"group-shuffle seed (default {DEFAULT_SEED})")
    args = parser.parse_args(argv)
    if args.split is not None:
        missing = [name for name in ("dev_out", "train_out", "summary")
                   if getattr(args, name) is None]
        if missing:
            parser.error("--split requires --dev-out, --train-out and --summary")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.split is not None:
            return _run_split(args)
        return _run_score(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"protocol: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
