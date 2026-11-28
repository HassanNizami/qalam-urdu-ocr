#!/usr/bin/env python3
"""Convert jugaadcolab ALTO v4 page pairs into line crops and transcripts.

Input:  <repo-root>/ur/baseline/<book>/<page>.jpg + <page>.xml
Output: <out>/<book>/<page>_L<nnn>.png + <page>_L<nnn>.txt

nnn is the 1-based document-order index of the TextLine within its page and
counts skipped lines too, so gaps in the numbering mark lines not written.

Licence: jugaadcolab/TrainingData declares no licence. Research and evaluation
only; do not use these outputs in the commercial model until the authors
grant a licence.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

MARGIN_X = 2  # horizontal padding in px on each side of a line crop
MIN_HEIGHT = 10  # ALTO HEIGHT below this is skipped as too short


@dataclass(frozen=True)
class AltoLine:
    index: int  # 1-based document-order position among all TextLine elements
    geometry: tuple[int, int, int, int] | None  # hpos, vpos, width, height
    text: str


@dataclass
class Stats:
    books: int = 0
    pages: int = 0
    lines_seen: int = 0
    lines_written: int = 0
    text_chars: int = 0
    line_skips: Counter = field(default_factory=Counter)
    page_skips: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict:
        mean = round(self.text_chars / self.lines_written, 2) if self.lines_written else 0.0
        return {
            "books": self.books,
            "pages": self.pages,
            "lines_seen": self.lines_seen,
            "lines_written": self.lines_written,
            "mean_text_chars": mean,
            "line_skips": dict(sorted(self.line_skips.items())),
            "page_skips": dict(sorted(self.page_skips.items())),
        }


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _geometry(el: ET.Element) -> tuple[int, int, int, int] | None:
    try:
        hpos, vpos, width, height = (
            round(float(el.attrib[k])) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")
        )
    except (KeyError, ValueError, OverflowError):
        return None
    return (hpos, vpos, width, height)


def parse_alto(xml_path: Path) -> list[AltoLine]:
    """Return every TextLine in document order with its geometry and text."""
    root = ET.parse(xml_path).getroot()
    text_lines = [el for el in root.iter() if _local(el.tag) == "TextLine"]
    lines = []
    for index, line in enumerate(text_lines, start=1):
        words = [
            s.attrib.get("CONTENT", "").strip() for s in line.iter() if _local(s.tag) == "String"
        ]
        text = " ".join(w for w in words if w)
        lines.append(AltoLine(index, _geometry(line), text))
    return lines


def line_skip_reason(line: AltoLine) -> str | None:
    if line.geometry is None:
        return "missing_geometry"
    if not line.text:
        return "empty_text"
    if line.geometry[3] < MIN_HEIGHT:
        return "short_height"
    return None


def crop_box(geometry: tuple[int, int, int, int], img_w: int, img_h: int):
    """Return (left, top, right, bottom) with horizontal margin, clamped to the image."""
    hpos, vpos, width, height = geometry
    left = max(0, hpos - MARGIN_X)
    right = min(img_w, hpos + width + MARGIN_X)
    top = max(0, vpos)
    bottom = min(img_h, vpos + height)
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def convert_book(book_dir: Path, out_root: Path, max_pages: int, stats: Stats) -> None:
    out_dir = out_root / book_dir.name
    processed = 0
    for xml_path in sorted(book_dir.glob("*.xml")):
        if processed >= max_pages:
            break
        img_path = xml_path.with_suffix(".jpg")
        if not img_path.is_file():
            stats.page_skips["no_image"] += 1
            continue
        try:
            lines = parse_alto(xml_path)
        except ET.ParseError:
            stats.page_skips["parse_error"] += 1
            continue
        processed += 1
        stats.pages += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(img_path) as page:
            img_w, img_h = page.size
            for line in lines:
                stats.lines_seen += 1
                reason = line_skip_reason(line)
                box = None
                if reason is None:
                    box = crop_box(line.geometry, img_w, img_h)
                    if box is None:
                        reason = "empty_crop"
                if reason is not None:
                    stats.line_skips[reason] += 1
                    continue
                stem = f"{xml_path.stem}_L{line.index:03d}"
                page.crop(box).save(out_dir / f"{stem}.png")
                (out_dir / f"{stem}.txt").write_text(line.text, encoding="utf-8")
                stats.lines_written += 1
                stats.text_chars += len(line.text)


def convert(repo_root: Path, out_root: Path, max_books: int, max_pages: int) -> dict:
    baseline = repo_root / "ur" / "baseline"
    if not baseline.is_dir():
        raise FileNotFoundError(f"missing {baseline}")
    stats = Stats()
    for book_dir in sorted(p for p in baseline.iterdir() if p.is_dir())[:max_books]:
        stats.books += 1
        convert_book(book_dir, out_root, max_pages, stats)
    return stats.to_dict()


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, required=True,
                        help="clone root containing ur/baseline/")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--max-books", type=_positive, required=True)
    parser.add_argument("--max-pages-per-book", type=_positive, required=True)
    args = parser.parse_args(argv)
    try:
        summary = convert(args.repo_root, args.out, args.max_books, args.max_pages_per_book)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
