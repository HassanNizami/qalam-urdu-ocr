"""Turn page scans into line crops with width- and hypothesis-aligned labels.

The real training pages (Qaari) ship one transcript per page and no line boxes.
Serving, however, is per line. This module cuts the page with the same detector
used at inference and assigns reference words to those crops in reading order.
The alignment is deliberately conservative: a page is skipped when the detected
line count and the transcript do not support a clean monotonic split, because a
wrong line label teaches the model to hallucinate adjacent text.

Round-2 self-training adds the Fable upgrades on top of the width baseline:
OCR hypotheses per detected line are aligned to the reference with a monotonic
word-level alignment (difflib SequenceMatcher), out-of-order matches are
removed with a longest-increasing-subsequence filter, each candidate boundary
is scored by its ink gap plus its width plausibility, and lines that fail
(coverage too low or too few characters) are merged into a neighbour instead
of teaching the model a hallucinated label.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..normalization import EVAL, normalize
from ..preprocess.deskew import deskew, trim_dark_border
from ..preprocess.layout_rtl import TextRegion, detect_layout
from ..preprocess.upscale import ensure_min_line_height

__all__ = [
    "MineConfig",
    "MineReport",
    "char_cer",
    "line_quality",
    "keep_line",
    "page_line_crops",
    "page_geometry",
    "split_label_by_width",
    "split_with_boundary_scoring",
    "align_by_hypotheses",
    "align_by_hypothesis_counts",
    "merge_short_lines",
    "mine_page",
    "mine_dataset",
]

LABEL_DIR = "labels"


@dataclass(frozen=True)
class MineConfig:
    """Geometry and label guards for one mining pass."""

    min_lines: int = 4
    min_region_height: int = 8
    min_region_width: int = 24
    pad_x: int = 4
    pad_y_ratio: float = 0.18
    min_line_height: int = 48
    max_line_height: int = 256
    min_chars_per_line: int = 4
    max_chars_per_line: int = 400
    image_format: str = "png"
    # Guards against degenerate line-like regions; see _line_regions.
    max_aspect_ratio: float = 150.0
    # Fable round-2 upgrades (self-training). All are off by default so the
    # CPU width-only path stays byte-identical.
    use_hypothesis_align: bool = False
    min_line_coverage: float = 0.55
    boundary_weight: float = 0.35
    merge_failed_lines: bool = True
    # Fable's line filter: a line whose page-derived label disagrees with what
    # the recogniser read is a split error, so drop it rather than train on it.
    # Pages losing too much are dropped whole instead of keeping a biased
    # remainder.
    # Cut labels at the CROP's own hypothesis boundary instead of at transcript
    # line breaks. Crops from a projection-profile segmenter sit a word off the
    # true break; anchoring labels to those breaks displaces ~half the lines
    # (measured: median per-line CER 0.470, keep-rate 38%). Following the crop's
    # own hypothesis moves the label with the image: median CER 0.222, keep-rate
    # 75%. Applies only when use_hypothesis_align is on.
    hypothesis_cut_labels: bool = False
    max_line_cer: float = 0.40
    min_len_ratio: float = 0.7
    max_len_ratio: float = 1.4
    min_page_keep: float = 0.70


@dataclass
class MineReport:
    pages_seen: int = 0
    pages_written: int = 0
    lines_written: int = 0
    chars_written: int = 0
    skipped: dict[str, int] | None = None
    # Round-2 telemetry: without it there is no way to tell whether the
    # hypothesis-guided split actually engaged or quietly fell back to width
    # splitting, which is the difference between better labels and identical
    # ones.
    pages_hypothesis_aligned: int = 0
    pages_merged_failed_lines: int = 0
    pages_filtered_lines: int = 0
    keep_share_sum: float = 0.0
    keep_share_pages: int = 0
    # K_all: keep-share over EVERY hypothesis-aligned page, including the ones
    # dropped for falling under the page minimum. Without this the report can
    # only show K_kept, and a pass that rejects most pages looks identical to a
    # pass that barely engaged.
    lines_detected_all: int = 0
    lines_kept_all: int = 0

    def skip(self, reason: str) -> None:
        if self.skipped is None:
            self.skipped = {}
        self.skipped[reason] = self.skipped.get(reason, 0) + 1

    def to_dict(self) -> dict[str, object]:
        return {
            "pages_seen": self.pages_seen,
            "pages_written": self.pages_written,
            "lines_written": self.lines_written,
            "chars_written": self.chars_written,
            "pages_hypothesis_aligned": self.pages_hypothesis_aligned,
            "pages_merged_failed_lines": self.pages_merged_failed_lines,
            "pages_filtered_lines": self.pages_filtered_lines,
            "mean_line_keep_share": round(
                self.keep_share_sum / self.keep_share_pages, 3)
            if self.keep_share_pages else None,
            "keep_share_all": round(
                self.lines_kept_all / self.lines_detected_all, 3)
            if self.lines_detected_all else None,
            "skipped": dict(sorted((self.skipped or {}).items())),
        }


def _word_ends(words: list[str]) -> list[int]:
    """Cumulative character offset after each word, including one separator."""
    ends: list[int] = []
    total = 0
    for word in words:
        total += len(word) + 1
        ends.append(total)
    return ends


def _lis_indices(values: Sequence[int]) -> list[int]:
    """Indices of a longest increasing subsequence (strict)."""
    if not values:
        return []
    tails: list[int] = []
    tail_idx: list[int] = []
    prev = [-1] * len(values)
    for i, value in enumerate(values):
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < value:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0:
            prev[i] = tail_idx[lo - 1]
        if lo == len(tails):
            tails.append(value)
            tail_idx.append(i)
        else:
            tails[lo] = value
            tail_idx[lo] = i
    out: list[int] = []
    idx = tail_idx[-1] if tail_idx else -1
    while idx != -1:
        out.append(idx)
        idx = prev[idx]
    out.reverse()
    return out


def _region_gaps(regions: list[TextRegion]) -> list[float]:
    """Vertical ink gap before each region (larger = more likely a boundary)."""
    gaps: list[float] = []
    for i, region in enumerate(regions):
        if i == 0:
            gaps.append(0.0)
        else:
            gaps.append(float(region.y0 - regions[i - 1].y1))
    return gaps


def _score_word_boundary(n_words: int, target_offset: float, ends: list[int],
                         gap: float, boundary_weight: float) -> float:
    """Cost of cutting after word ``n_words``: width error minus gap bonus."""
    offset = ends[n_words - 1] if 0 < n_words <= len(ends) else 0.0
    width_err = abs(offset - target_offset)
    bonus = boundary_weight * max(0.0, gap) * 4.0
    return width_err - bonus


def split_with_boundary_scoring(
    label: str,
    widths: list[int],
    gaps: list[float] | None = None,
    boundary_weight: float = 0.35,
    max_chars_per_line: int = 400,
) -> list[str] | None:
    """Width-proportional split refined by DOCX-style boundary scoring.

    Same coverage contract as :func:`split_label_by_width` (all words kept,
    every line non-empty), but each candidate boundary is scored with
    ``width_error - boundary_weight * gap_bonus`` so a wide ink gap between
    two regions is preferred over a tight valley. ``gaps`` is the vertical
    distance before each region; when omitted it falls back to the plain cost.
    """
    words = label.split()
    lines = [max(1, int(width)) for width in widths]
    n_gaps = gaps if gaps is not None and len(gaps) >= len(lines) else [0.0] * len(lines)
    if len(lines) < 2 or not words or len(lines) > len(words):
        return None
    total_width = float(sum(lines))
    total_chars = float(sum(len(word) + 1 for word in words) - 1)
    ends = _word_ends(words)
    boundaries = [0]
    for index in range(1, len(lines)):
        target = total_chars * sum(lines[:index]) / total_width
        low = boundaries[-1] + 1
        high = len(words) - (len(lines) - index)
        if low > high:
            return None
        gap = float(n_gaps[index]) if index < len(n_gaps) else 0.0
        best = min(range(low, high + 1),
                   key=lambda c: _score_word_boundary(c, target, ends, gap, boundary_weight))
        start = boundaries[-1]
        before = ends[start - 1] if start > 0 else 0
        while best > low + 1 and ends[best - 1] - before > max_chars_per_line:
            best -= 1
        boundaries.append(best)
    boundaries.append(len(words))
    texts: list[str] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        text = " ".join(words[start:end]).strip()
        if not text:
            return None
        texts.append(text)
    return texts


def align_by_hypotheses(
    label: str,
    hypotheses_per_line: Sequence[str],
    n_lines: int | None = None,
) -> tuple[list[str], list[float]] | None:
    """Assign reference words to lines via OCR-hypothesis alignment.

    ``hypotheses_per_line`` holds the per-line OCR output in reading order
    (from a round-1 adapter or the zero-shot model on Kaggle). A monotonic
    word-level alignment between the flattened hypotheses and the reference
    assigns each matched reference word to the line whose recognized word
    matched it; unmatched reference words go to the nearest line by
    interpolated position. Out-of-order matches are removed with a longest
    increasing subsequence filter (column jumps). Returns ``(line_texts,
    coverages)`` or ``None`` when coverage is too low to trust.
    coverages[i] is matched/total words for line i.
    """
    ref_words = label.split()
    n = n_lines if n_lines is not None else len(hypotheses_per_line)
    if n < 2 or not ref_words or len(hypotheses_per_line) != n:
        return None
    flat_hyp: list[tuple[str, int]] = []
    for line_idx, text in enumerate(hypotheses_per_line):
        for word in text.split():
            flat_hyp.append((word, line_idx))
    hyp_words = [word for word, _ in flat_hyp]
    matcher = difflib.SequenceMatcher(None, ref_words, hyp_words, autojunk=False)
    matched: dict[int, int] = {}  # ref index -> line index
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            ref_idx = block.a + offset
            hyp_idx = block.b + offset
            if hyp_idx < len(flat_hyp):
                matched[ref_idx] = flat_hyp[hyp_idx][1]
    if not matched:
        return None
    # LIS filter: keep only the longest increasing run of (ref_idx -> line_idx)
    # so a word hallucinated from the wrong column cannot pull text across.
    items = sorted(matched.items())
    ref_order = [ref_idx for ref_idx, _ in items]
    subseq = _lis_indices(ref_order)
    keep_ref = set(items[i][0] for i in subseq)
    matched = {k: v for k, v in matched.items() if k in keep_ref}
    coverage = len(matched) / max(1, len(ref_words))
    if coverage < 0.35:
        return None
    # Unmatched reference words join the nearest matched neighbour.
    anchor = sorted(matched.items())
    line_of_word: dict[int, int] = dict(matched)
    for ref_idx in range(len(ref_words)):
        if ref_idx in line_of_word:
            continue
        prev_line = next((ln for idx, ln in reversed(anchor) if idx < ref_idx), None)
        next_line = next((ln for idx, ln in anchor if idx > ref_idx), None)
        if prev_line is not None:
            line_of_word[ref_idx] = prev_line
        elif next_line is not None:
            line_of_word[ref_idx] = next_line
        else:
            return None
    texts: list[list[str]] = [[] for _ in range(n)]
    for ref_idx, line_idx in line_of_word.items():
        texts[line_idx].append(ref_words[ref_idx])
    counts: list[int] = [0] * n
    for _ref_idx, line_idx in matched.items():
        counts[line_idx] += 1
    line_texts = [" ".join(words).strip() for words in texts]
    if any(not text for text in line_texts):
        return None
    coverages = [counts[i] / max(1, len(texts[i])) if texts[i] else 0.0 for i in range(n)]
    overall = float(coverage)
    coverages = [overall if all(c == 0.0 for c in coverages) else c for c in coverages]
    return line_texts, coverages


def _char_edit_distance(left: str, right: str) -> int:
    """Levenshtein distance over characters (lines are short; plain DP is fine)."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, lch in enumerate(left, 1):
        current = [i]
        for j, rch in enumerate(right, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (lch != rch),
            ))
        previous = current
    return previous[-1]


def char_cer(reference: str, hypothesis: str) -> float:
    """Character error rate between two strings (both EVAL-normalized)."""
    ref = normalize(reference, EVAL)
    hyp = normalize(hypothesis, EVAL)
    return _char_edit_distance(ref, hyp) / max(1, len(ref))


def line_quality(text: str, hypothesis: str) -> tuple[float, float]:
    """``(CER, length ratio)`` of a label line against its OCR hypothesis.

    A line whose label disagrees with what the recogniser actually saw is a split
    error, not an OCR error: that is the signal the round-2 filter keys on.
    """
    ref = normalize(text, EVAL)
    hyp = normalize(hypothesis, EVAL)
    cer = _char_edit_distance(ref, hyp) / max(1, len(ref))
    ratio = len(ref) / max(1, len(hyp))
    return cer, ratio


def keep_line(text: str, hypothesis: str, max_cer: float = 0.40,
              min_len_ratio: float = 0.7,
              max_len_ratio: float = 1.4) -> bool:
    """Should this hypothesis-aligned line be kept as training data?"""
    cer, ratio = line_quality(text, hypothesis)
    return cer <= max_cer and min_len_ratio <= ratio <= max_len_ratio


def align_by_hypothesis_counts(
    label: str,
    hypotheses_per_line: Sequence[str],
) -> list[str] | None:
    """Assign transcript words to lines by each line's OWN word count.

    The transcript is flattened first, so transcript line breaks are ignored
    entirely; boundaries are placed proportionally to how many words the
    recogniser read on each crop. That is the whole point: the label follows the
    image, not the page's typography. If crop i physically contains one word more
    than the transcript's line i, the recogniser read that word, so the count
    carries it into crop i's label and the displacement stops mattering.
    """
    ref = normalize(label, EVAL).split()
    counts = [max(1, len(normalize(text, EVAL).split()))
              for text in hypotheses_per_line]
    total_ref, total_hyp = len(ref), sum(counts)
    if not total_ref or not total_hyp:
        return None
    bounds = [0]
    running = 0
    for count in counts:
        running += count
        bounds.append(min(total_ref, round(running * total_ref / total_hyp)))
    for index in range(1, len(bounds)):
        bounds[index] = max(bounds[index], bounds[index - 1])
    texts = [" ".join(ref[bounds[i]:bounds[i + 1]]) for i in range(len(counts))]
    if any(not text for text in texts):
        return None
    return texts


def merge_short_lines(
    texts: list[str],
    min_chars: int = 4,
    max_chars_per_line: int = 400,
) -> list[str]:
    """Merge under-filled lines into a neighbour (or neighbour into them)."""
    if len(texts) < 2:
        return texts
    out = list(texts)
    merged: list[str] = []
    i = 0
    while i < len(out):
        if len(out[i]) >= min_chars:
            merged.append(out[i])
            i += 1
            continue
        if i + 1 < len(out) and len(out[i]) + len(out[i + 1]) + 1 <= max_chars_per_line:
            merged.append((out[i] + " " + out[i + 1]).strip())
            i += 2
        elif merged and len(merged[-1]) + len(out[i]) + 1 <= max_chars_per_line:
            merged[-1] = (merged[-1] + " " + out[i]).strip()
            i += 1
        else:
            merged.append(out[i])
            i += 1
    return merged


def split_label_by_width(
    label: str,
    widths: list[int],
    max_chars_per_line: int = 400,
) -> list[str] | None:
    """Assign transcript words to lines proportionally to crop width.

    All words are kept and every line gets at least one word. Returns ``None``
    when the page has more lines than words or fewer than two usable lines.
    """
    words = label.split()
    lines = [max(1, int(width)) for width in widths]
    if len(lines) < 2 or not words or len(lines) > len(words):
        return None

    total_width = float(sum(lines))
    total_chars = float(sum(len(word) + 1 for word in words) - 1)
    ends = _word_ends(words)
    boundaries = [0]
    for index in range(1, len(lines)):
        # Target character offset at the end of the previous line.
        target = total_chars * sum(lines[:index]) / total_width
        low = boundaries[-1] + 1
        high = len(words) - (len(lines) - index)
        if low > high:
            return None
        best = low
        best_delta = abs(ends[best - 1] - target)
        for candidate in range(low, high + 1):
            delta = abs(ends[candidate - 1] - target)
            if delta < best_delta:
                best, best_delta = candidate, delta
        # Keep a single overlong line from swallowing the rest of the page.
        start = boundaries[-1]
        before = ends[start - 1] if start > 0 else 0
        while best > low + 1 and ends[best - 1] - before > max_chars_per_line:
            best -= 1
        boundaries.append(best)
    boundaries.append(len(words))

    texts: list[str] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        text = " ".join(words[start:end]).strip()
        if not text:
            return None
        texts.append(text)
    return texts


def _line_regions(image: Image.Image, config: MineConfig) -> list[TextRegion]:
    layout = detect_layout(image)
    regions = [
        region for region in layout.regions
        if region.height >= config.min_region_height
        and region.width >= config.min_region_width
        and region.height <= config.max_line_height
        # A rule, underline or speck the detector read as a line yields a crop
        # hundreds of pixels wide and a few tall. Qwen's image preprocessor
        # rejects aspect ratios above 200 ("absolute aspect ratio must be smaller
        # than 200, got 564.0"), which crashed a whole baseline run at page 48.
        # Such a region cannot contain a line of text, so drop it here.
        and region.width / max(1, region.height) <= config.max_aspect_ratio
    ]
    if len(regions) < config.min_lines:
        return []
    return regions


def _crop_line(image: Image.Image, region: TextRegion, config: MineConfig) -> Image.Image:
    pad_y = max(2, int(region.height * config.pad_y_ratio))
    box = (
        max(0, region.x0 - config.pad_x),
        max(0, region.y0 - pad_y),
        min(image.width, region.x1 + config.pad_x),
        min(image.height, region.y1 + pad_y),
    )
    piece = image.crop(box).convert("RGB")
    piece, _ = ensure_min_line_height(
        piece, min_line_height=config.min_line_height, max_factor=4.0)
    return piece


def _prepare_page(image_path: str | Path,
                  config: MineConfig) -> tuple[Image.Image, list[TextRegion], float]:
    """Load, de-border, deskew and segment one page into line regions.

    Round-2 hypothesis generation MUST see exactly these regions, otherwise the
    per-line guesses cannot be aligned back onto the crops. Keeping the pipeline
    in one function is what keeps the two passes identical.
    """
    with Image.open(image_path) as handle:
        page = handle.convert("RGB")
    page = trim_dark_border(page)
    page, angle = deskew(page, max_angle=12.0)
    return page, _line_regions(page, config), float(angle)


def page_geometry(image_path: str | Path,
                  config: MineConfig | None = None) -> dict[str, float]:
    """Skew and line-shape summary for one page.

    Used to test whether the label filter silently keeps the easy pages: if the
    dropped pages are systematically more tilted, denser, or wider-lined than the
    kept ones, then a dev win is partly a data-selection artefact rather than a
    recognition gain.
    """
    config = config or MineConfig()
    _page, regions, angle = _prepare_page(image_path, config)
    widths = sorted(region.width for region in regions)
    return {
        "angle": float(angle),
        "abs_angle": abs(float(angle)),
        "lines": float(len(regions)),
        "width_median": float(widths[len(widths) // 2]) if widths else 0.0,
        "width_max": float(widths[-1]) if widths else 0.0,
    }


def page_line_crops(image_path: str | Path,
                    config: MineConfig | None = None) -> list[Image.Image]:
    """Line crops in reading order, using the same segmentation as ``mine_page``."""
    config = config or MineConfig()
    page, regions, _angle = _prepare_page(image_path, config)
    if not regions:
        return []
    return [_crop_line(page, region, config) for region in regions]


def mine_page(
    image_path: str | Path,
    label: str,
    config: MineConfig | None = None,
    hypotheses: list[str] | None = None,
    hypotheses_dir: str | Path | None = None,
    stats: dict[str, object] | None = None,
) -> tuple[list[Image.Image], list[str], list[dict[str, object]]] | None:
    """Cut one page into ``(crops, line_texts, regions)`` or return ``None``.

    ``hypotheses`` holds one OCR string per detected line (reading order) from
    a round-1 adapter or the zero-shot model. When supplied and
    ``config.use_hypothesis_align`` is true, the split follows those
    hypotheses (monotonic alignment + LIS filter) instead of width alone.
    ``hypotheses_dir`` loads hypotheses from ``<dir>/<stem>.json`` (list of
    strings) on a per-page basis; useful for Kaggle round-2 mining.
    ``stats`` is filled in-place with which path was taken.
    """
    config = config or MineConfig()
    page, regions, angle = _prepare_page(image_path, config)
    if stats is not None:
        stats["lines_detected"] = len(regions)
        stats["lines_kept"] = 0
    if not regions:
        return None

    text = normalize(label, EVAL)
    hydrated = hypotheses
    if hydrated is None and hypotheses_dir is not None:
        hyp_path = Path(hypotheses_dir) / f"{Path(image_path).stem}.json"
        if hyp_path.exists():
            try:
                raw = json.loads(hyp_path.read_text(encoding="utf-8"))
                if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
                    hydrated = list(raw)
            except (OSError, json.JSONDecodeError):
                hydrated = None

    use_hyp = bool(config.use_hypothesis_align and hydrated and len(hydrated) == len(regions))
    if use_hyp and config.hypothesis_cut_labels:
        assert hydrated is not None
        cut_texts = align_by_hypothesis_counts(text, hydrated)
        if cut_texts is None:
            return None
        if stats is not None:
            stats["hypothesis_aligned"] = True
            stats["hypothesis_cut"] = True
            stats["lines_detected"] = len(regions)
        texts = cut_texts
        quality = [
            keep_line(text_i, hyp_i, config.max_line_cer,
                      config.min_len_ratio, config.max_len_ratio)
            for text_i, hyp_i in zip(texts, hydrated, strict=True)
        ]
        kept_share = sum(quality) / max(1, len(quality))
        if stats is not None:
            stats["line_keep_share"] = kept_share
            stats["lines_kept"] = int(sum(quality))
        if kept_share < config.min_page_keep:
            return None
        if not all(quality):
            regions = [region for region, ok in zip(regions, quality, strict=True) if ok]
            texts = [text_i for text_i, ok in zip(texts, quality, strict=True) if ok]
            if stats is not None:
                stats["filtered_lines"] = True
            if len(texts) < config.min_lines:
                return None
        # Fall through to the shared crop/keep loop below.
        kept: list[str] = []
        kept_regions: list[dict[str, object]] = []
        crops: list[Image.Image] = []
        for region, line_text in zip(regions, texts, strict=True):
            if not line_text.strip():
                continue
            crops.append(_crop_line(page, region, config))
            kept.append(line_text)
            kept_regions.append({
                "bbox": [region.x0, region.y0, region.x1, region.y1],
                "chars": len(line_text),
                "deskew_angle": round(angle, 3),
            })
        if len(kept) < config.min_lines:
            return None
        if stats is not None:
            stats["lines_kept"] = len(kept)
        return crops, kept, kept_regions
    if use_hyp:
        assert hydrated is not None
        aligned = align_by_hypotheses(text, hydrated, n_lines=len(regions))
        if aligned is None:
            return None
        texts, coverages = aligned
        if stats is not None:
            stats["hypothesis_aligned"] = True
        # Fable's filter: drop lines whose label disagrees with the recogniser.
        # Apply it BEFORE the merge step so merging only ever joins lines that
        # already look correct.
        quality = [
            keep_line(text_i, hyp_i, config.max_line_cer,
                      config.min_len_ratio, config.max_len_ratio)
            for text_i, hyp_i in zip(texts, hydrated, strict=True)
        ]
        kept_share = sum(quality) / max(1, len(quality))
        if stats is not None:
            stats["line_keep_share"] = kept_share
            stats["lines_kept"] = int(sum(quality))
        if kept_share < config.min_page_keep:
            # Too many lines disagree: the page's split (or its tilt) is bad.
            return None
        if not all(quality):
            regions = [region for region, ok in zip(regions, quality, strict=True) if ok]
            texts = [text_i for text_i, ok in zip(texts, quality, strict=True) if ok]
            coverages = [c for c, ok in zip(coverages, quality, strict=True) if ok]
            if stats is not None:
                stats["filtered_lines"] = True
            if len(texts) < config.min_lines:
                return None
        if min(coverages) < config.min_line_coverage:
            # Merge failed lines whose alignment coverage is too low.
            texts = merge_short_lines(
                texts, min_chars=config.min_chars_per_line,
                max_chars_per_line=config.max_chars_per_line)
            if stats is not None:
                stats["merged_failed_lines"] = True
            if len(texts) < config.min_lines:
                return None
            # Region boxes merge pairwise with their text (kept order).
            merged_regions: list[TextRegion] = []
            texts_iter = iter(texts)
            merged_texts: list[str] = []
            idx = 0
            while idx < len(regions):
                nxt = next(texts_iter, None)
                if nxt is None:
                    break
                piece = regions[idx]
                # Absorb into the previous merged box when the text joined it.
                if merged_regions and piece.width > 0:
                    prev_region = merged_regions[-1]
                    merged_regions[-1] = TextRegion(
                        min(prev_region.x0, piece.x0), min(prev_region.y0, piece.y0),
                        max(prev_region.x1, piece.x1), max(prev_region.y1, piece.y1),
                        column=prev_region.column, order=prev_region.order)
                else:
                    merged_regions.append(piece)
                merged_texts.append(nxt)
                idx += 1
            regions = merged_regions
            texts = merged_texts
    else:
        gaps = _region_gaps(regions)
        texts = split_with_boundary_scoring(
            text, [region.width for region in regions], gaps=gaps,
            boundary_weight=config.boundary_weight,
            max_chars_per_line=config.max_chars_per_line)
        if texts is None:
            return None
        if config.merge_failed_lines:
            before = len(texts)
            texts = merge_short_lines(
                texts, min_chars=config.min_chars_per_line,
                max_chars_per_line=config.max_chars_per_line)
            if len(texts) < before:
                # Keep the tallest regions aligned with the merged texts by
                # dropping the shortest surplus regions (gaps stay monotonic).
                span = len(regions) - len(texts)
                if span > 0:
                    regions = list(regions)
                    for _ in range(span):
                        smallest = min(range(len(regions)), key=lambda k: regions[k].height)
                        del regions[smallest]
    if len(regions) != len(texts):
        return None
    crops: list[Image.Image] = []
    kept: list[str] = []
    kept_regions: list[dict[str, object]] = []
    for region, line_text in zip(regions, texts, strict=True):
        if len(line_text) < config.min_chars_per_line:
            continue
        crops.append(_crop_line(page, region, config))
        kept.append(line_text)
        kept_regions.append({
            "bbox": [region.x0, region.y0, region.x1, region.y1],
            "chars": len(line_text),
            "deskew_angle": round(angle, 3),
        })
    if len(kept) < config.min_lines:
        return None
    if stats is not None:
        stats["lines_kept"] = len(kept)
    return crops, kept, kept_regions


def _write_page(
    out_root: Path,
    dataset: str,
    split: str,
    stem: str,
    crops: list[Image.Image],
    texts: list[str],
    regions: list[dict[str, object]],
    config: MineConfig,
) -> list[dict[str, object]]:
    label_dir = out_root / dataset / LABEL_DIR
    split_dir = out_root / dataset / split
    label_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, object]] = []
    for index, (crop, text, region) in enumerate(zip(crops, texts, regions, strict=True)):
        uid = f"{stem}-L{index:03d}"
        suffix = ".png" if config.image_format == "png" else ".jpg"
        image_path = split_dir / f"{uid}{suffix}"
        if suffix == ".png":
            crop.save(image_path, format="PNG", optimize=True)
        else:
            crop.save(image_path, format="JPEG", quality=92, optimize=True)
        (label_dir / f"{uid}.txt").write_text(text + "\n", encoding="utf-8")
        entries.append({
            "uid": uid,
            "dataset": dataset,
            "split": split,
            "page": stem,
            "line": index,
            "image": str(image_path.relative_to(out_root)),
            "label": str((label_dir / f"{uid}.txt").relative_to(out_root)),
            "chars": len(text),
            "width": crop.width,
            "height": crop.height,
            **region,
        })
    return entries


def mine_dataset(
    source_root: str | Path,
    out_root: str | Path,
    dataset: str = "qaari-lines",
    splits: tuple[str, ...] = ("train", "val"),
    limit: int | None = None,
    config: MineConfig | None = None,
    hypotheses_dir: str | Path | None = None,
    require_hypotheses: bool = False,
) -> MineReport:
    """Mine every page under ``source_root/<split>`` into line crops.

    ``require_hypotheses`` restricts the pass to pages that have a hypothesis
    file. The page corpus is far larger than the set we ran the recogniser over,
    and without this a re-mine with new label rules would re-derive width-split
    labels for tens of thousands of pages we never read.
    """
    config = config or MineConfig()
    source = Path(source_root).expanduser()
    out = Path(out_root).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    report = MineReport()
    manifest_path = out / "mine-manifest.jsonl"
    # Resume after a corrupt image or a killed CPU session: keep pages already
    # represented in the manifest and append the rest.
    done: set[tuple[str, str]] = set()
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                done.add((str(entry["split"]), str(entry["page"])))
            except (json.JSONDecodeError, KeyError):
                continue
    written = 0
    # One row per hypothesis-aligned page: the exact numbers the pre-registered
    # decision rule consumes, so it never has to re-segment the corpus.
    diagnostics_path = out / dataset / "page-diagnostics.jsonl"
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as manifest, \
            diagnostics_path.open("a", encoding="utf-8") as diagnostics:
        for split in splits:
            split_dir = source / split
            if not split_dir.is_dir():
                continue
            for image_path in sorted(split_dir.glob("*.png")):
                if limit is not None and written >= limit:
                    break
                report.pages_seen += 1
                if (split, image_path.stem) in done:
                    continue
                if require_hypotheses and hypotheses_dir is not None:
                    if not (Path(hypotheses_dir) / f"{image_path.stem}.json").exists():
                        continue
                label_path = source / LABEL_DIR / f"{image_path.stem}.txt"
                if not label_path.exists():
                    report.skip("missing_label")
                    continue
                try:
                    label = label_path.read_text(encoding="utf-8-sig")
                    stats: dict[str, object] = {}
                    mined = mine_page(image_path, label, config,
                                      hypotheses_dir=hypotheses_dir, stats=stats)
                except (OSError, ValueError):
                    report.skip("bad_image")
                    continue
                if stats:
                    diagnostics.write(json.dumps({
                        "page": image_path.stem,
                        "split": split,
                        "lines_detected": stats.get("lines_detected"),
                        "lines_kept": stats.get("lines_kept"),
                        "keep_share": stats.get("line_keep_share"),
                        "aligned": bool(stats.get("hypothesis_aligned")),
                        "written": mined is not None,
                        "filtered_lines": bool(stats.get("filtered_lines")),
                    }, ensure_ascii=False) + "\n")
                    diagnostics.flush()
                if mined is None:
                    report.skip("unalignable_page")
                    continue
                crops, texts, regions = mined
                entries = _write_page(
                    out, dataset, split, image_path.stem, crops, texts, regions, config)
                for entry in entries:
                    manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
                report.pages_written += 1
                report.lines_written += len(entries)
                report.chars_written += sum(len(text) for text in texts)
                if stats.get("hypothesis_aligned"):
                    report.pages_hypothesis_aligned += 1
                    detected = stats.get("lines_detected")
                    kept = stats.get("lines_kept")
                    if isinstance(detected, int) and isinstance(kept, int):
                        report.lines_detected_all += detected
                        report.lines_kept_all += kept
                if stats.get("merged_failed_lines"):
                    report.pages_merged_failed_lines += 1
                if stats.get("filtered_lines"):
                    report.pages_filtered_lines += 1
                share = stats.get("line_keep_share")
                if isinstance(share, float):
                    report.keep_share_sum += share
                    report.keep_share_pages += 1
                written += 1
            if limit is not None and written >= limit:
                break
    (out / "mine-report.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return report
