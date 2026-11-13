"""Right-to-left layout segmentation via projection profiles.

A whole newspaper page squeezed into a 2B VLM's vision token budget renders each
Nastaliq glyph only a few pixels tall. Cutting the page into line-level regions
and reading them right-to-left (Urdu column order) is what makes full-page input
usable at this model size.

The segmenter is intentionally classical — column profile, then row profile per
column — because it is deterministic, fast, dependency-free beyond numpy, and
easy to unit test. A learned detector can replace it later behind the same
interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .deskew import ink_mask, to_gray

__all__ = [
    "TextRegion",
    "LayoutResult",
    "runs",
    "merge_close",
    "detect_columns",
    "detect_layout",
    "crop",
]


@dataclass(frozen=True)
class TextRegion:
    """An axis-aligned text region in image pixel coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int
    column: int = 0
    order: int = 0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    def to_dict(self) -> dict[str, object]:
        return {
            "bbox": [self.x0, self.y0, self.x1, self.y1],
            "column": self.column,
            "order": self.order,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class LayoutResult:
    regions: list[TextRegion]
    columns: list[tuple[int, int]]
    width: int
    height: int

    @property
    def is_multi_column(self) -> bool:
        return len(self.columns) > 1

    def to_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "columns": [list(c) for c in self.columns],
            "is_multi_column": self.is_multi_column,
            "region_count": len(self.regions),
            "regions": [r.to_dict() for r in self.regions],
        }


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as half-open ``[start, end)`` intervals."""
    if flags.size == 0:
        return []
    padded = np.concatenate(([False], flags.astype(bool), [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def merge_close(run_list: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    """Merge intervals whose gap is at most *max_gap* pixels."""
    if not run_list:
        return []
    merged: list[tuple[int, int]] = [run_list[0]]
    for start, end in run_list[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def detect_columns(
    mask: np.ndarray,
    min_gap_ratio: float = 0.012,
    min_width_ratio: float = 0.03,
    min_ink_ratio: float = 0.0005,
) -> list[tuple[int, int]]:
    """Split a page into vertical column spans using the column ink profile."""
    height, width = mask.shape
    if width == 0 or height == 0:
        return []
    column_ink = mask.sum(axis=0)
    active = column_ink > max(1, min_ink_ratio * height)
    found = runs(active)
    if not found:
        return []
    merged = merge_close(found, max_gap=max(2, int(min_gap_ratio * width)))
    min_width = max(4, int(min_width_ratio * width))
    return [(s, e) for s, e in merged if (e - s) >= min_width]


def detect_layout(
    image: Image.Image,
    min_gap_ratio: float = 0.012,
    line_gap_ratio: float = 0.15,
    min_line_ink_ratio: float = 0.0008,
    line_threshold_ratio: float = 0.25,
    max_regions: int = 400,
    min_region_height_ratio: float = 0.5,
    max_region_height_ratio: float = 2.5,
) -> LayoutResult:
    """Segment *image* into text line regions, ordered for Urdu reading.

    Regions come back in reading order: rightmost column first, then top to
    bottom within each column. Each region carries its column index and order so
    downstream code can rebuild paragraphs.
    """
    gray = to_gray(image)
    mask = ink_mask(gray)
    height, width = mask.shape

    columns = detect_columns(mask, min_gap_ratio=min_gap_ratio)
    if not columns:
        return LayoutResult(regions=[], columns=[], width=width, height=height)

    found: list[TextRegion] = []
    stop = False
    for col_idx, (cx0, cx1) in enumerate(columns):
        band = mask[:, cx0:cx1]
        col_width = max(1, cx1 - cx0)
        profile = band.sum(axis=1).astype(float)
        # Nastaliq descenders keep almost every row of a dense page non-zero, so
        # an absolute "any ink" threshold collapses the whole page into one
        # region (observed on real UNB pages). Text rows carry far more ink than
        # the inter-line valleys; threshold relative to the upper quartile of
        # occupied rows to find those valleys.
        occupied = profile[profile > 0]
        reference_ink = float(np.percentile(occupied, 75)) if occupied.size else 0.0
        threshold = max(1.0, min_line_ink_ratio * col_width * 4,
                        line_threshold_ratio * reference_ink)
        active = profile > threshold
        line_bands = runs(active)
        if not line_bands:
            continue

        heights = [e - s for s, e in line_bands if e > s]
        median_h = float(np.median(heights)) if heights else 1.0
        line_bands = merge_close(line_bands, max_gap=max(1, int(line_gap_ratio * median_h)))

        for y0, y1 in line_bands:
            if y1 <= y0:
                continue
            sub = band[y0:y1, :]
            ink_cols = np.flatnonzero(sub.any(axis=0))
            if ink_cols.size == 0:
                continue
            ink_rows = np.flatnonzero(sub.any(axis=1))
            if ink_rows.size == 0:
                continue
            found.append(TextRegion(
                x0=cx0 + int(ink_cols[0]),
                y0=y0 + int(ink_rows[0]),
                x1=cx0 + int(ink_cols[-1]) + 1,
                y1=y0 + int(ink_rows[-1]) + 1,
                column=col_idx,
            ))
            if len(found) >= max_regions:
                stop = True
                break
        if stop:
            break

    # A newspaper page also contains rules, underlines, photo edges and halftone
    # fragments. They are not text, and a 2B VLM asked to transcribe a 5 px rule
    # often answers in chat mode instead. Drop regions that are too thin or too
    # tall relative to the page's own line height; if nothing survives, return no
    # regions so the caller can fall back to whole-page decoding.
    candidates = [region for region in found if region.height >= 8]
    if len(candidates) >= 3:
        median_h = float(np.median([region.height for region in candidates]))
        min_h = max(8.0, min_region_height_ratio * median_h)
        max_h = max(80.0, max_region_height_ratio * median_h)
        filtered = [
            region for region in candidates
            if min_h <= region.height <= max_h and region.width >= 1.2 * region.height
        ]
        if not filtered:
            return LayoutResult(regions=[], columns=columns, width=width, height=height)
        found = filtered

    # Urdu reads right-to-left: rightmost column first, then top-to-bottom
    # within that column. Sorting by x0 alone interleaves columns whenever a
    # line starts further right than its neighbours; column index is stable.
    found.sort(key=lambda r: (-r.column, r.y0))
    ordered = [
        TextRegion(r.x0, r.y0, r.x1, r.y1, column=r.column, order=i)
        for i, r in enumerate(found)
    ]
    return LayoutResult(regions=ordered, columns=columns, width=width, height=height)


def crop(
    image: Image.Image,
    region: TextRegion | tuple[int, int, int, int],
    pad: int = 6,
) -> Image.Image:
    """Crop a region with padding, clamped to the image bounds."""
    box = region.bbox if isinstance(region, TextRegion) else region
    x0, y0, x1, y1 = box
    x0 = max(0, min(x0, x1) - pad)
    y0 = max(0, min(y0, y1) - pad)
    x1 = min(image.width, max(x0, x1) + pad)
    y1 = min(image.height, max(y0, y1) + pad)
    if x1 <= x0 or y1 <= y0:
        return Image.new("RGB", (1, 1), "white")
    return image.crop((x0, y0, x1, y1))
