#!/usr/bin/env python3
"""Convert PUCIT-OHUL handwritten Urdu lines into writer-disjoint {image, text} pool JSONL.

Input:  <root>/train_labels_v2.xlsx and <root>/train_lines/<Num>.png. Sheet1 row 1 is the header
        Num | Caption | Revised; each data row names its image by Num (1-1 -> 1-1.png).
        <root>/test_labels_v2.xlsx is only counted; test_lines/ is never converted.
Output: <out-dir>/pucit-train.jsonl and <out-dir>/pucit-val.jsonl, one
        {"image": <absolute POSIX path>, "text": <label>} object per kept row, plus
        <out-dir>/pucit-split.json with the writer ids, row counts and sha256 of each JSONL.

Label is the Revised column when non-empty, else Caption. Normalisation strips outer whitespace
and folds each run of newlines (with the spaces around it) into one space; nothing is repaired.
Writer id is the integer before the dash in Num and must be in 1..100. Val writers are the
sorted writer set taken every fifth (sorted[::5]); all other writers are train, so no writer
appears in both splits. A row is skipped, and counted by reason, when Num is missing or has no
writer id, the writer id is out of range, the label is empty, or the image file is missing.

Exit status: 0 on success (skipped rows do not fail the run); 2 on an I/O, decoding or workbook
error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from qalam_ocr.engine.hrnet_ctc import build_charset

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
HEADER = ("Num", "Caption", "Revised")
TRAIN_SHEET = "train_labels_v2.xlsx"
TEST_SHEET = "test_labels_v2.xlsx"
IMAGE_DIR = "train_lines"
SPLIT_FILE = "pucit-split.json"
SPLITS = ("train", "val")
WRITER_MIN, WRITER_MAX = 1, 100
VAL_STRIDE = 5
TOP_OUT_OF_CHARSET = 20
NEWLINES = re.compile(r"[ \t]*[\r\n]+[ \t]*")
REASON_MISSING_NUM = "missing Num"
REASON_BAD_NUM = "Num has no writer id"
REASON_WRITER_RANGE = "writer id outside 1..100"
REASON_EMPTY_LABEL = "empty label"
REASON_MISSING_IMAGE = "missing image"


@dataclass(frozen=True)
class Line:
    writer: int
    image: Path
    text: str


def _shared_strings(z: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    strings = []
    for si in root.iter(NS + "si"):
        parts = []
        for child in si:
            if child.tag == NS + "t":
                parts.append(child.text or "")
            elif child.tag == NS + "r":
                parts.extend(t.text or "" for t in child.findall(NS + "t"))
        strings.append("".join(parts))
    return strings


def _cell_value(cell: ET.Element, shared: list[str]) -> str:
    kind = cell.get("t")
    if kind == "s":
        index = cell.findtext(NS + "v") or ""
        if not index.isdigit() or int(index) >= len(shared):
            raise ValueError(f"cell {cell.get('r')}: shared string index {index!r} out of range")
        return shared[int(index)]
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(NS + "t"))
    return cell.findtext(NS + "v") or ""


def read_sheet(path: Path) -> list[dict[str, str]]:
    """Return the data rows of Sheet1 as {"Num", "Caption", "Revised"} dicts in sheet order.

    Blank rows are ignored. Raises ValueError when row 1 is not the expected header.
    """
    with zipfile.ZipFile(path) as z:
        shared = _shared_strings(z)
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(NS + "row"):
        values = dict.fromkeys("ABC", "")
        for cell in row.findall(NS + "c"):
            column = "".join(ch for ch in cell.get("r", "") if ch.isalpha())
            if column in values:
                values[column] = _cell_value(cell, shared)
        rows.append({name: values[col] for col, name in zip("ABC", HEADER, strict=True)})
    if not rows or tuple(rows[0].values()) != HEADER:
        found = tuple(rows[0].values()) if rows else ()
        raise ValueError(f"{path}: row 1 is {found}, expected {HEADER}")
    return [row for row in rows[1:] if any(value.strip() for value in row.values())]


def normalise_label(value: str) -> str:
    return NEWLINES.sub(" ", value).strip()


def pick_label(row: dict[str, str]) -> str:
    revised = normalise_label(row["Revised"])
    return revised if revised else normalise_label(row["Caption"])


def writer_of(num: str) -> int | None:
    head, sep, _ = num.partition("-")
    return int(head) if sep and head.isascii() and head.isdigit() else None


def screen_rows(rows: list[dict[str, str]], image_dir: Path) -> tuple[list[Line], Counter]:
    """Return the kept rows (in sheet order) and the skip counts by reason."""
    kept: list[Line] = []
    skipped: Counter = Counter()
    for row in rows:
        num = row["Num"].strip()
        text = pick_label(row)
        writer = writer_of(num) if num else None
        image = image_dir / f"{num}.png"
        if not num:
            reason = REASON_MISSING_NUM
        elif writer is None:
            reason = REASON_BAD_NUM
        elif not WRITER_MIN <= writer <= WRITER_MAX:
            reason = REASON_WRITER_RANGE
        elif not text:
            reason = REASON_EMPTY_LABEL
        elif not image.is_file():
            reason = REASON_MISSING_IMAGE
        else:
            kept.append(Line(writer, image.resolve(), text))
            continue
        skipped[reason] += 1
    return kept, skipped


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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(root: Path, out_dir: Path) -> dict:
    """Write the split JSONL files and pucit-split.json; return what main() reports."""
    train_rows = read_sheet(root / TRAIN_SHEET)
    test_rows = read_sheet(root / TEST_SHEET)
    lines, skipped = screen_rows(train_rows, root / IMAGE_DIR)
    writers = sorted({line.writer for line in lines})
    val_writers = writers[::VAL_STRIDE]
    val_set = set(val_writers)
    split_writers = {"train": [w for w in writers if w not in val_set], "val": val_writers}

    splits = {}
    for split in SPLITS:
        out_path = out_dir / f"pucit-{split}.jsonl"
        chosen = [line for line in lines if (line.writer in val_set) == (split == "val")]
        with out_path.open("w", encoding="utf-8") as dst:
            for line in chosen:
                row = {"image": line.image.as_posix(), "text": line.text}
                dst.write(json.dumps(row, ensure_ascii=False) + "\n")
        splits[split] = {
            "file": out_path.name,
            "rows": len(chosen),
            "writers": split_writers[split],
            "sha256": _sha256(out_path),
            "texts": [line.text for line in chosen],
            "out_path": out_path,
        }

    split_doc = {
        "val_rule": f"sorted writer ids [::{VAL_STRIDE}]",
        "test_rows_ignored": len(test_rows),
        "splits": {split: {key: splits[split][key]
                           for key in ("file", "rows", "writers", "sha256")}
                   for split in SPLITS},
    }
    (out_dir / SPLIT_FILE).write_text(json.dumps(split_doc, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    return {"splits": splits, "skipped": skipped, "rows_read": len(train_rows),
            "test_rows": len(test_rows), "out_dir": out_dir}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True,
                        help="Pucit directory holding train_lines/, train_labels_v2.xlsx "
                             "and test_labels_v2.xlsx")
    parser.add_argument("--out-dir", dest="out_dir", type=Path, required=True,
                        help="directory for pucit-train.jsonl, pucit-val.jsonl and "
                             "pucit-split.json")
    args = parser.parse_args(argv)
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        result = convert(args.root, args.out_dir)
    except (OSError, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    splits = result["splits"]
    skipped = result["skipped"]
    reasons = ", ".join(f"{reason}: {count}"
                        for reason, count in sorted(skipped.items())) or "none"
    print(f"{TRAIN_SHEET}: rows read {result['rows_read']}, kept "
          f"{sum(splits[s]['rows'] for s in SPLITS)}, skipped {sum(skipped.values())} "
          f"({reasons})")
    for split in SPLITS:
        info = splits[split]
        print(f"{split}: rows written {info['rows']}, writers {len(info['writers'])} "
              f"-> {info['out_path']} sha256={info['sha256']}")
        print(f"{split} writers: {info['writers']}")
    print(f"{TEST_SHEET}: rows {result['test_rows']} counted, not used for training "
          f"or validation")
    all_texts = [text for split in SPLITS for text in splits[split]["texts"]]
    print(f"label length in characters (written rows): {label_length_summary(all_texts)}")
    outside, rows = out_of_charset(all_texts)
    print(f"characters outside owned charset: {sum(outside.values())} occurrences in "
          f"{rows} rows, {len(outside)} distinct")
    for ch, count in outside.most_common(TOP_OUT_OF_CHARSET):
        print(f"  U+{ord(ch):04X} {ascii(ch)} x{count}")
    print(f"split manifest: {result['out_dir'] / SPLIT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
