#!/usr/bin/env python3
"""Stacked contact sheets for the public-domain line-crop pool, and the split back to labels.

Build (default mode):
  Input:  --pool, a JSONL of {"image": "<book>/<file>.png", ...} rows (default
          data/pd-lines3/kept-v2.jsonl). Image paths resolve against --root (default data/pd-lines3).
          Rows are taken in pool order: --start M skips the first M, --limit N keeps the next N.
  Output: --out-dir (default data/pd-lines3/sheets) receives sheet-0001.png, sheet-0002.png, ...
          Each sheet is an 8-bit greyscale ("L") PNG. Crops are converted to L and keep their native
          size. The canvas is white, 56 px wide gutter on the left, then the crops stacked top to
          bottom in order: 8 px white, a 1 px mid-grey (160) rule, 8 px white between crops. The top
          and bottom margins are 8 px. Canvas width = 56 + widest crop + 8. The gutter holds the 1-based
          index of each row in large dark digits (PIL load_default(size=28) when supported, otherwise
          the default bitmap font), vertically centred on its crop.
          --per-sheet N (default 10) crops per sheet.
          --manifest (default <out-dir>/manifest.jsonl) gets one row per sheet:
          {"sheet": "<path>", "items": [{"index": 1, "image": "<book>/<file>.png", "y": <top px>}]}.
          A crop that fails to open, or has zero size, is skipped and counted; the rest of its sheet is
          numbered densely from 1. Sheets are numbered from 1 in each run, so use a fresh --out-dir per run.
          Prints "pd_sheets: crops=N sheets=M -> <out-dir>" and "pd_sheets: skipped=K unreadable".

Split (--split):
  Input:  --transcript, a JSONL of {"sheet": "<sheet path or basename>", "lines": {"1": "<text>", ...}},
          and --manifest (default <out-dir>/manifest.jsonl).
  Output: --labels, a JSONL with one row per crop {"image", "text", "sheet", "index"}.
          Sheets match by basename. Text is stripped; a missing, blank or non-string text is empty.
          Duplicate indices take the first occurrence. Transcript rows for an unknown sheet are counted and ignored.
          Prints "pd_sheets: sheets=S crops=N filled=F missing=M" (missing = crops with empty text)
          and "pd_sheets: unknown_sheets=U".

Exit status: 0 on success; 2 on bad arguments, a missing input, or malformed JSON or rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NoReturn

from PIL import Image, ImageDraw, ImageFont

DEFAULT_ROOT = Path("data/pd-lines3")
DEFAULT_POOL = DEFAULT_ROOT / "kept-v2.jsonl"
DEFAULT_OUT_DIR = DEFAULT_ROOT / "sheets"
GUTTER = 56  # px, left strip for the row numbers
GAP = 8  # px, white margin above and below the rule and at the sheet edges
RULE_PX = 1  # px, separator between crops
RULE_GREY = 160  # separator grey value (L mode)
WHITE = 255
INK = 0  # gutter digit colour (L mode)
DIGIT_FONT_SIZE = 28
BETWEEN = GAP + RULE_PX + GAP  # px between consecutive crops


def _fail(message: str) -> NoReturn:
    print(f"pd_sheets: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def _digit_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=DIGIT_FONT_SIZE)
    except TypeError:  # Pillow < 10.1 has no sized default font
        return ImageFont.load_default()


def _read_jsonl(path: Path, what: str) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        _fail(f"cannot read {what} {path}: {exc.strerror or exc}")
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            _fail(f"{what} line {line_no}: invalid JSON ({exc.msg})")
        if not isinstance(row, dict):
            _fail(f"{what} line {line_no}: expected a JSON object")
        rows.append(row)
    return rows


def _load_pool(path: Path) -> list[str]:
    images: list[str] = []
    for line_no, row in enumerate(_read_jsonl(path, "pool"), start=1):
        if not isinstance(row.get("image"), str):
            _fail(f"pool row {line_no}: needs a string image")
        images.append(row["image"])
    return images


def _load_crop(path: Path) -> Image.Image | None:
    """The crop as an L-mode image, or None when it does not open or has no pixels."""
    try:
        with Image.open(path) as src:
            gray = src.convert("L")
    except (OSError, ValueError, SyntaxError):
        return None
    if gray.width == 0 or gray.height == 0:
        return None
    return gray


def render_sheet(
    crops: list[Image.Image], font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> tuple[Image.Image, list[int]]:
    """One sheet for non-empty crops in order, and the top y of each crop."""
    width = GUTTER + max(crop.width for crop in crops) + GAP
    ys: list[int] = []
    y = GAP
    for position, crop in enumerate(crops):
        ys.append(y)
        y += crop.height
        if position < len(crops) - 1:
            y += BETWEEN
    sheet = Image.new("L", (width, y + GAP), WHITE)
    draw = ImageDraw.Draw(sheet)
    for number, (crop, top) in enumerate(zip(crops, ys, strict=True), start=1):
        sheet.paste(crop, (GUTTER, top))
        if number < len(crops):
            rule_y = top + crop.height + GAP
            draw.line([(0, rule_y), (width - 1, rule_y)], fill=RULE_GREY, width=RULE_PX)
        label = str(number)
        left, upper, right, lower = draw.textbbox((0, 0), label, font=font)
        x = (GUTTER - (right - left)) // 2 - left
        y_text = top + (crop.height - (lower - upper)) // 2 - upper
        draw.text((x, y_text), label, fill=INK, font=font)
    return sheet, ys


def build_sheets(
    images: list[str], root: Path, per_sheet: int, out_dir: Path, manifest: Path
) -> tuple[int, int, int]:
    """Write the sheets and manifest. Returns (crops placed, sheets written, crops skipped)."""
    font = _digit_font()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    crops = sheets = skipped = 0
    with manifest.open("w", encoding="utf-8") as dst:
        for start in range(0, len(images), per_sheet):
            loaded: list[Image.Image] = []
            names: list[str] = []
            for image in images[start : start + per_sheet]:
                crop = _load_crop(root / image)
                if crop is None:
                    skipped += 1
                    continue
                loaded.append(crop)
                names.append(image)
            if not loaded:
                continue
            sheets += 1
            path = out_dir / f"sheet-{sheets:04d}.png"
            sheet, ys = render_sheet(loaded, font)
            sheet.save(path)
            items = [
                {"index": index, "image": name, "y": top}
                for index, (name, top) in enumerate(zip(names, ys, strict=True), start=1)
            ]
            dst.write(json.dumps({"sheet": str(path), "items": items}, ensure_ascii=False) + "\n")
            crops += len(items)
    return crops, sheets, skipped


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    entries = _read_jsonl(path, "manifest")
    for line_no, entry in enumerate(entries, start=1):
        items = entry.get("items")
        if not isinstance(entry.get("sheet"), str) or not isinstance(items, list):
            _fail(f"manifest row {line_no}: needs a string sheet and an items list")
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("index"), int)
                or not isinstance(item.get("image"), str)
            ):
                _fail(f"manifest row {line_no}: each item needs an int index and a string image")
    return entries


def split_labels(transcript: Path, manifest: Path, labels: Path) -> tuple[int, int, int, int, int]:
    """Write per-crop labels. Returns (sheets, crops, filled, missing, unknown sheet rows)."""
    entries = _load_manifest(manifest)
    by_name = {Path(entry["sheet"]).name: entry for entry in entries}
    texts: dict[tuple[str, int], str] = {}
    unknown = 0
    for line_no, row in enumerate(_read_jsonl(transcript, "transcript"), start=1):
        sheet = row.get("sheet")
        lines = row.get("lines")
        if not isinstance(sheet, str) or not isinstance(lines, dict):
            _fail(f"transcript line {line_no}: needs a string sheet and a lines object")
        name = Path(sheet).name
        if name not in by_name:
            unknown += 1
            continue
        for key, value in lines.items():
            try:
                index = int(key)
            except ValueError:
                continue
            texts.setdefault((name, index), value.strip() if isinstance(value, str) else "")
    crops = filled = 0
    labels.parent.mkdir(parents=True, exist_ok=True)
    with labels.open("w", encoding="utf-8") as dst:
        for entry in entries:
            name = Path(entry["sheet"]).name
            for item in entry["items"]:
                text = texts.get((name, item["index"]), "")
                crops += 1
                filled += bool(text)
                row = {
                    "image": item["image"],
                    "text": text,
                    "sheet": entry["sheet"],
                    "index": item["index"],
                }
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(entries), crops, filled, crops - filled, unknown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true", help="build sheets (the default)")
    parser.add_argument("--split", action="store_true", help="expand a transcript back into labels")
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="directory that image paths resolve against"
    )
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL, help="pool JSONL, build mode")
    parser.add_argument("--per-sheet", type=int, default=10, help="crops per sheet")
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="sheet output directory"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest path (default <out-dir>/manifest.jsonl)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="build: keep the first N crops after --start"
    )
    parser.add_argument("--start", type=int, default=0, help="build: skip the first M crops")
    parser.add_argument(
        "--transcript", type=Path, default=None, help="split: JSONL of {sheet, lines}"
    )
    parser.add_argument("--labels", type=Path, default=None, help="split: output labels JSONL")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.build and args.split:
        _fail("choose one of --build or --split")
    manifest = args.manifest if args.manifest is not None else args.out_dir / "manifest.jsonl"

    if args.split:
        if args.transcript is None or args.labels is None:
            _fail("--split needs --transcript and --labels")
        for path in (args.transcript, manifest):
            if not path.is_file():
                _fail(f"missing input: {path}")
        sheets, crops, filled, missing, unknown = split_labels(
            args.transcript, manifest, args.labels
        )
        print(f"pd_sheets: sheets={sheets} crops={crops} filled={filled} missing={missing}")
        print(f"pd_sheets: unknown_sheets={unknown}")
        return 0

    if args.per_sheet < 1:
        _fail("--per-sheet must be >= 1")
    if args.start < 0:
        _fail("--start must be >= 0")
    if args.limit is not None and args.limit < 1:
        _fail("--limit must be >= 1")
    if not args.pool.is_file():
        _fail(f"missing pool: {args.pool}")
    if not args.root.is_dir():
        _fail(f"root is not a directory: {args.root}")
    images = _load_pool(args.pool)[args.start :]
    if args.limit is not None:
        images = images[: args.limit]
    crops, sheets, skipped = build_sheets(images, args.root, args.per_sheet, args.out_dir, manifest)
    print(f"pd_sheets: crops={crops} sheets={sheets} -> {args.out_dir}")
    print(f"pd_sheets: skipped={skipped} unreadable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
