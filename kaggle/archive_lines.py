#!/usr/bin/env python3
"""Convert archive.org DjVu XML word boxes into line crops, PNG + TXT, and a ledger.

Input:  https://archive.org/download/<id>/<id>_djvu.xml (word boxes and text) and
        https://archive.org/download/<id>/page/n<N>.jpg (page images, 1:1 with the XML).
Output: <out>/<id>/<page>_L<nnn>.png + <page>_L<nnn>.txt, where <page> is the
        4-digit page number from the XML (0002) and nnn is the 1-based document-order
        index of the LINE within its page. Skipped lines still count, so gaps mark
        lines not written. A LINE split at a column gutter is written as one crop per
        segment, <page>_L<nnn>_C<k>.png (k 1-based); unsplit lines keep <page>_L<nnn>.png.
        Crops whose grayscale stddev is below --min-std are dropped (near_blank).
        <out>/ledger.jsonl: one row per written crop.

Text is archive.org's own OCR: a draft label (ocr_origin "djvu"), never human-verified.
Licence: rights is the --rights value passed by the caller (the item's copyright_status).
It is recorded, not granted; check each item before any training use.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TextIO
from urllib.error import HTTPError, URLError

from PIL import Image, ImageStat

MARGIN_PX = 2  # padding in px on each side of a line crop
MIN_STD_DEFAULT = 8.0  # grayscale stddev below this is near-blank (CLI --min-std)
COLUMN_GAP_RATIO_DEFAULT = 0.06  # gap / page width that splits a line (CLI --column-gap-ratio)
USER_AGENT = "qalam-ocr/0.1"
TIMEOUT_S = 60
ATTEMPTS = 2
RETRY_DELAY_S = 2.0
ARCHIVE_BASE = "https://archive.org/download"
SOURCE = "archive.org-djvu"
OCR_ORIGIN = "djvu"
PAGE_RE = re.compile(r"_(\d+)\.djvu$")
ID_RE = re.compile(r"[A-Za-z0-9._-]+")


class FetchError(Exception):
    """A download failed on every attempt (a 404 is not an error)."""


class Word(NamedTuple):
    text: str
    x1: int
    y1: int
    x2: int
    y2: int
    conf: int | None


@dataclass
class Page:
    page_number: int
    width: int
    height: int
    lines: list[list[Word]]  # document order; a line with no usable words is []


@dataclass
class BookStats:
    item: str
    pages_parsed: int = 0
    pages_used: int = 0
    lines_seen: int = 0
    lines_kept: int = 0
    images_fetched: int = 0
    not_found: list[int] = field(default_factory=list)
    fetch_errors: int = 0
    pngs_written: int = 0
    already_present: int = 0
    line_skips: Counter = field(default_factory=Counter)
    page_skips: Counter = field(default_factory=Counter)
    split_counts: Counter = field(default_factory=Counter)  # segments per split line

    def summary(self) -> str:
        return (
            f"{self.item}: pages={self.pages_used} pages_parsed={self.pages_parsed} "
            f"lines_kept={self.lines_kept} images_fetched={self.images_fetched} "
            f"404s={len(self.not_found)} {self.not_found} fetch_errors={self.fetch_errors} "
            f"pngs_written={self.pngs_written} already_present={self.already_present} "
            f"line_skips={dict(sorted(self.line_skips.items()))} "
            f"near_blank={self.line_skips['near_blank']} "
            f"split_counts={dict(sorted(self.split_counts.items()))} "
            f"page_skips={dict(sorted(self.page_skips.items()))}"
        )


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _page_number(obj: ET.Element) -> int | None:
    for param in obj.iter():
        if _local(param.tag) == "PARAM" and param.attrib.get("name") == "PAGE":
            match = PAGE_RE.search(param.attrib.get("value", ""))
            return int(match.group(1)) if match else None
    return None


def _parse_coords(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = value.split(",")
    if len(parts) != 4:
        return None
    try:
        a, b, c, d = (int(part) for part in parts)
    except ValueError:
        return None
    # The measured XML lists y1 > y2 for many words, so take the extremes of each axis.
    x1, x2 = sorted((a, c))
    y1, y2 = sorted((b, d))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _parse_line(line: ET.Element) -> list[Word]:
    """Return the line's non-empty words in document order.

    A word with a non-empty text but an unusable box makes the whole line unusable:
    its text could not be matched to pixels, so the line returns [].
    """
    words: list[Word] = []
    for el in line.iter():
        if _local(el.tag) != "WORD":
            continue
        text = "".join(el.itertext()).strip()
        if not text:
            continue
        coords = _parse_coords(el.attrib.get("coords"))
        if coords is None:
            return []
        words.append(Word(text, *coords, _int_or_none(el.attrib.get("x-confidence"))))
    return words


def parse_djvu(xml_bytes: bytes) -> list[Page]:
    """Return every page with a PAGE parameter and integer width/height, in XML order.

    OBJECT elements without a usable PAGE value or size are left out.
    """
    root = ET.fromstring(xml_bytes)
    pages: list[Page] = []
    for obj in root.iter():
        if _local(obj.tag) != "OBJECT":
            continue
        page_number = _page_number(obj)
        width = _int_or_none(obj.attrib.get("width"))
        height = _int_or_none(obj.attrib.get("height"))
        if page_number is None or width is None or height is None or width < 1 or height < 1:
            continue
        lines = [_parse_line(el) for el in obj.iter() if _local(el.tag) == "LINE"]
        pages.append(Page(page_number, width, height, lines))
    return pages


def line_text(words: list[Word]) -> str:
    return " ".join(w.text for w in words).strip()


def line_box(words: list[Word]) -> tuple[int, int, int, int]:
    """Union of the word boxes. Requires at least one word."""
    return (
        min(w.x1 for w in words),
        min(w.y1 for w in words),
        max(w.x2 for w in words),
        max(w.y2 for w in words),
    )


def clamped_box(
    box: tuple[int, int, int, int], width: int, height: int, margin: int = MARGIN_PX
) -> tuple[int, int, int, int] | None:
    """Grow the box by margin on every side, clamp to the page; None when empty."""
    x1, y1, x2, y2 = box
    left = max(0, x1 - margin)
    top = max(0, y1 - margin)
    right = min(width, x2 + margin)
    bottom = min(height, y2 + margin)
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def crop_line(
    page_image: Image.Image, box: tuple[int, int, int, int], margin: int = MARGIN_PX
) -> Image.Image:
    crop = clamped_box(box, page_image.size[0], page_image.size[1], margin)
    if crop is None:
        raise ValueError(f"box {box} lies outside the page {page_image.size}")
    return page_image.crop(crop)


def line_skip_reason(words: list[Word], width: int, height: int) -> str | None:
    if not line_text(words):
        return "no_usable_words"
    if clamped_box(line_box(words), width, height) is None:
        return "empty_crop"
    return None


class Segment(NamedTuple):
    line_index: int
    stem: str
    words: list[Word]
    segment: int  # 0-based
    segments: int


def split_columns(words: list[Word], page_width: int, gap_ratio: float) -> list[list[Word]]:
    """Split a line's words (at least one) into column segments.

    Words are taken in x1 order. The gap before a word is its x1 minus the furthest
    right edge seen so far, so one wide word cannot hide a gutter. A split needs a gap
    wider than gap_ratio * page_width, at least 2 words already in the current segment,
    and at least 2 words from the gap onward.
    """
    ordered = sorted(words, key=lambda w: w.x1)
    threshold = gap_ratio * page_width
    segments: list[list[Word]] = [[ordered[0]]]
    right = ordered[0].x2
    for i in range(1, len(ordered)):
        word = ordered[i]
        if (
            word.x1 - right > threshold
            and len(segments[-1]) >= 2
            and len(ordered) - i >= 2
        ):
            segments.append([])
        segments[-1].append(word)
        right = max(right, word.x2)
    return segments


def segment_stem(page_number: int, line_index: int, segment: int, segments: int) -> str:
    stem = f"{page_number:04d}_L{line_index:03d}"
    return stem if segments == 1 else f"{stem}_C{segment + 1}"


def _get(url: str) -> bytes | None:
    """Return the body, None on HTTP 404, or raise FetchError after ATTEMPTS tries."""
    last: Exception | None = None
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(RETRY_DELAY_S)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code == 404:
                return None
            last = exc
        except (URLError, OSError, http.client.HTTPException) as exc:
            last = exc
    raise FetchError(f"{url}: {last}")


def fetch_djvu_xml(item: str) -> bytes:
    body = _get(f"{ARCHIVE_BASE}/{item}/{item}_djvu.xml")
    if body is None:
        raise FetchError(f"{item}: djvu xml not found (404)")
    return body


def fetch_page_image(item: str, page_number: int) -> Image.Image | None:
    """Return the page image, or None when archive.org has no page (404)."""
    body = _get(f"{ARCHIVE_BASE}/{item}/page/n{page_number}.jpg")
    if body is None:
        return None
    try:
        image = Image.open(io.BytesIO(body))
        image.load()
    except OSError as exc:
        raise FetchError(f"{item} page {page_number}: undecodable image: {exc}") from exc
    return image.convert("RGB")


def ledger_row(
    *,
    item: str,
    rights: str,
    page: Page,
    stem: str,
    text: str,
    line_index: int,
    words: list[Word],
    crop: tuple[int, int, int, int],
    crop_std: float,
    segment: int,
    segments: int,
) -> dict:
    x1, y1, x2, y2 = crop
    confs = [w.conf for w in words if w.conf is not None]
    return {
        "image": f"{item}/{stem}.png",
        "text": text,
        "item": item,
        "page": page.page_number,
        "line_index": line_index,
        "x": x1,
        "y": y1,
        "w": x2 - x1,
        "h": y2 - y1,
        "word_count": len(words),
        "min_conf": min(confs) if confs else None,
        "mean_conf": round(sum(confs) / len(confs), 2) if confs else None,
        "image_w": page.width,
        "image_h": page.height,
        "source": SOURCE,
        "rights": rights,
        "ocr_origin": OCR_ORIGIN,
        "crop_std": crop_std,
        "segment": segment,
        "segments": segments,
    }


def convert_book(
    item: str,
    pages: list[Page],
    rights: str,
    out_root: Path,
    ledger: TextIO | None,
    max_pages: int,
    *,
    min_std: float = 0.0,
    column_gap_ratio: float = COLUMN_GAP_RATIO_DEFAULT,
) -> BookStats:
    """Write crops and ledger rows for the first max_pages pages.

    ledger None means dry run: nothing is fetched or written, so the near_blank
    test (which needs pixels) is not applied; column splits are still counted.
    min_std 0 disables the near_blank test; the CLI default is MIN_STD_DEFAULT.
    A segment whose PNG already exists is counted as already_present and not rewritten.
    """
    stats = BookStats(item, pages_parsed=len(pages))
    scope = pages[:max_pages]
    stats.pages_used = len(scope)
    item_dir = out_root / item
    for page in scope:
        pending: list[Segment] = []
        for index, words in enumerate(page.lines, start=1):
            stats.lines_seen += 1
            reason = line_skip_reason(words, page.width, page.height)
            if reason is not None:
                stats.line_skips[reason] += 1
                continue
            stats.lines_kept += 1
            segments = split_columns(words, page.width, column_gap_ratio)
            if len(segments) > 1:
                stats.split_counts[len(segments)] += 1
            for segment, seg_words in enumerate(segments):
                stem = segment_stem(page.page_number, index, segment, len(segments))
                if (item_dir / f"{stem}.png").exists():
                    stats.already_present += 1
                    continue
                pending.append(Segment(index, stem, seg_words, segment, len(segments)))
        if ledger is None or not pending:
            continue
        try:
            image = fetch_page_image(item, page.page_number)
        except FetchError as exc:
            stats.fetch_errors += 1
            print(f"warning: {exc}", file=sys.stderr)
            continue
        if image is None:
            stats.not_found.append(page.page_number)
            continue
        stats.images_fetched += 1
        if image.size != (page.width, page.height):
            stats.page_skips["size_mismatch"] += 1
            continue
        item_dir.mkdir(parents=True, exist_ok=True)
        for seg in pending:
            text = line_text(seg.words)
            box = line_box(seg.words)
            crop = clamped_box(box, page.width, page.height)
            if crop is None:  # cannot happen: checked by line_skip_reason
                raise AssertionError(f"{item} {seg.stem}: empty crop after filtering")
            piece = crop_line(image, box)
            crop_std = round(float(ImageStat.Stat(piece.convert("L")).stddev[0]), 1)
            if min_std > 0 and crop_std < min_std:
                stats.line_skips["near_blank"] += 1
                continue
            piece.save(item_dir / f"{seg.stem}.png")
            (item_dir / f"{seg.stem}.txt").write_text(text, encoding="utf-8")
            row = ledger_row(
                item=item, rights=rights, page=page, stem=seg.stem, text=text,
                line_index=seg.line_index, words=seg.words, crop=crop,
                crop_std=crop_std, segment=seg.segment, segments=seg.segments,
            )
            ledger.write(json.dumps(row, ensure_ascii=False) + "\n")
            ledger.flush()
            stats.pngs_written += 1
    return stats


def load_ids(ids_file: Path | None, ids: list[str]) -> list[str]:
    raw: list[str] = []
    if ids_file is not None:
        raw.extend(ids_file.read_text(encoding="utf-8").splitlines())
    raw.extend(ids)
    found: list[str] = []
    for value in (v.strip() for v in raw):
        if not value or value.startswith("#") or value in found:
            continue
        found.append(value)
    return found


def run(
    ids: list[str], out: Path, rights: str, max_pages: int, dry_run: bool, resume: bool,
    *, min_std: float = 0.0, column_gap_ratio: float = COLUMN_GAP_RATIO_DEFAULT,
) -> int:
    failed = 0
    ledger: TextIO | None = None
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        ledger = (out / "ledger.jsonl").open("a", encoding="utf-8")
    try:
        for item in ids:
            if resume and (out / item).is_dir():
                print(f"{item}: skipped (resume: directory exists)")
                continue
            try:
                pages = parse_djvu(fetch_djvu_xml(item))
            except (FetchError, ET.ParseError) as exc:
                failed += 1
                print(f"{item}: failed: {exc}", file=sys.stderr)
                continue
            stats = convert_book(
                item, pages, rights, out, ledger, max_pages,
                min_std=min_std, column_gap_ratio=column_gap_ratio,
            )
            print(stats.summary())
    finally:
        if ledger is not None:
            ledger.close()
    return 1 if failed else 0


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def _non_negative_float(value: str) -> float:
    number = float(value)
    if not number >= 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not number > 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", type=Path, help="file with one archive.org identifier per line")
    parser.add_argument("--id", action="append", default=[], metavar="ID",
                        help="archive.org identifier; may repeat")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--max-pages", type=_positive, default=1000,
                        help="pages per book, in XML order (default 1000)")
    parser.add_argument("--rights", required=True,
                        help="copyright_status recorded in every ledger row")
    parser.add_argument("--dry-run", action="store_true",
                        help="parse the XML and count lines; fetch no page images")
    parser.add_argument("--resume", action="store_true",
                        help="skip books whose output directory already exists")
    parser.add_argument("--min-std", type=_non_negative_float, default=MIN_STD_DEFAULT,
                        help="drop a line crop whose grayscale stddev is below this "
                             f"(default {MIN_STD_DEFAULT}; 0 disables); counted as "
                             "line_skips near_blank")
    parser.add_argument("--column-gap-ratio", type=_positive_float,
                        default=COLUMN_GAP_RATIO_DEFAULT,
                        help="split a LINE where the gap between consecutive words (by x) "
                             "exceeds this fraction of the page width, with at least 2 words "
                             "on each side (default "
                             f"{COLUMN_GAP_RATIO_DEFAULT}); each segment becomes its own "
                             "crop <page>_L<nnn>_C<k>.png; unsplit lines keep <page>_L<nnn>.png")
    args = parser.parse_args(argv)
    ids = load_ids(args.ids, args.id)
    if not ids:
        parser.error("no identifiers: give --ids FILE or --id ID")
    for item in ids:
        if not ID_RE.fullmatch(item):
            parser.error(f"invalid identifier: {item!r}")
    try:
        return run(
            ids, args.out, args.rights, args.max_pages, args.dry_run, args.resume,
            min_std=args.min_std, column_gap_ratio=args.column_gap_ratio,
        )
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
