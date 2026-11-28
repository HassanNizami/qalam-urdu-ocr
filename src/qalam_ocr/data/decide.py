"""Pre-registered decision rule for round-2 training data.

The question this answers is not "is the data good?" but "which of four
pre-committed actions do I take, given numbers I measured before spending any
GPU?" The rule was fixed in advance (Carbon's thresholds, after a two-adviser
disagreement) precisely so it cannot be bent once the numbers are in front of us.

Definitions, all computed from cached artifacts on CPU:

``P``       aligned-page share  = pages with hypotheses / pages considered
``N``       surviving lines     = lines kept after the per-line filter
``K_all``   keep-share over every page with hypotheses (including pages later
            dropped), i.e. how often the filter accepts a line *before* dropping
            whole pages
``K_kept``  keep-share restricted to pages that survive the page-minimum
``C_page``  median whole-page CER between the concatenated per-line hypotheses
            and the page label. This is the diagnostic that separates two very
            different failures: if the page text is well recognised as a whole
            (low ``C_page``) but few lines pass, the *line mapping* is broken;
            if the page text itself is wrong (high ``C_page``), the page labels
            are bad and the filter did its job.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from ..normalization import EVAL, normalize
from .mine import (
    LABEL_DIR,
    MineConfig,
    align_by_hypotheses,
    char_cer,
    keep_line,
    page_geometry,
)

__all__ = [
    "PageDiagnostics",
    "Round2Metrics",
    "page_diagnostics",
    "round2_metrics",
    "metrics_from_diagnostics",
    "bias_check",
    "decide",
]

# Thresholds are the pre-registered ones. Changing them after seeing the numbers
# would void the whole point of the exercise, so they live here as constants
# rather than as tunables.
LOW_K_ALL = 0.65
ALIGNMENT_BUG_C_PAGE = 0.30
MIN_LINES_TO_TRAIN = 2500
MIN_ALIGNED_SHARE = 0.15
GOOD_ALIGNED_SHARE = 0.50
GOOD_KEPT_SHARE = 0.80
FULL_MIX_LINES = 8500


@dataclass
class PageDiagnostics:
    """What one page contributes to the decision."""

    page: str
    lines_detected: int = 0
    lines_kept: int = 0
    has_hypotheses: bool = False
    page_cer: float | None = None

    @property
    def keep_share(self) -> float | None:
        if not self.has_hypotheses or self.lines_detected <= 0:
            return None
        return self.lines_kept / self.lines_detected

    def survives(self, config: MineConfig) -> bool:
        share = self.keep_share
        return (
            self.has_hypotheses
            and share is not None
            and share >= config.min_page_keep
            and self.lines_kept >= config.min_lines
        )


@dataclass
class Round2Metrics:
    """The five numbers the decision rule consumes, plus what they were built from."""

    pages_considered: int = 0
    pages_with_hypotheses: int = 0
    lines_detected: int = 0
    lines_kept: int = 0
    lines_kept_on_kept_pages: int = 0
    lines_detected_on_kept_pages: int = 0
    page_cers: list[float] = field(default_factory=list)
    dropped_page_cers: list[float] = field(default_factory=list)

    @property
    def aligned_share(self) -> float:
        return self.pages_with_hypotheses / max(1, self.pages_considered)

    @property
    def lines_surviving(self) -> int:
        return self.lines_kept_on_kept_pages

    @property
    def keep_share_all(self) -> float:
        return self.lines_kept / max(1, self.lines_detected)

    @property
    def keep_share_kept(self) -> float:
        return self.lines_kept_on_kept_pages / max(1, self.lines_detected_on_kept_pages)

    @property
    def c_page(self) -> float | None:
        return statistics.median(self.page_cers) if self.page_cers else None

    @property
    def c_page_dropped(self) -> float | None:
        return statistics.median(self.dropped_page_cers) if self.dropped_page_cers else None

    def to_dict(self) -> dict[str, object]:
        return {
            "pages_considered": self.pages_considered,
            "pages_with_hypotheses": self.pages_with_hypotheses,
            "aligned_share_P": round(self.aligned_share, 4),
            "lines_surviving_N": self.lines_surviving,
            "keep_share_all_K_all": round(self.keep_share_all, 4),
            "keep_share_kept_K_kept": round(self.keep_share_kept, 4),
            "c_page_all_pages": None if self.c_page is None else round(self.c_page, 4),
            "c_page_dropped_pages": (
                None if self.c_page_dropped is None
                else round(self.c_page_dropped, 4)),
            "pages_scored_for_c_page": len(self.page_cers),
            "dropped_pages_scored": len(self.dropped_page_cers),
        }


def _load_hypotheses(path: Path) -> list[str] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return raw
    return None


def page_diagnostics(
    image_path: Path,
    label: str,
    hypotheses: list[str] | None,
    config: MineConfig,
) -> PageDiagnostics:
    """Score one page exactly as ``mine_page`` would split it.

    The detected-line count and the per-line filter both come from the same
    helpers the miner uses, so these numbers cannot drift away from what mining
    actually produces.
    """
    # Imported lazily: mining touches PIL/torch-free code but this keeps the
    # module importable in the decision path without pulling image deps early.
    from .mine import page_line_crops

    diagnostics = PageDiagnostics(page=image_path.stem)
    if hypotheses is None:
        try:
            diagnostics.lines_detected = len(page_line_crops(image_path, config))
        except Exception:  # noqa: BLE001 - unreadable scan, counted as no lines
            diagnostics.lines_detected = 0
        return diagnostics

    diagnostics.has_hypotheses = True
    reference = normalize(label, EVAL)
    # Whole-page CER of the recogniser itself: low means the model read the page
    # correctly and only the line segmentation is suspect.
    diagnostics.page_cer = char_cer(reference, " ".join(hypotheses))

    try:
        crops = page_line_crops(image_path, config)
    except Exception:  # noqa: BLE001
        crops = []
    diagnostics.lines_detected = len(crops)
    if not crops or len(hypotheses) != len(crops):
        # Without a one-to-one hypothesis/region match, mining would fall back to
        # width splitting, which is exactly the failure this pass exists to fix.
        diagnostics.lines_kept = 0
        return diagnostics

    aligned = align_by_hypotheses(reference, hypotheses, n_lines=len(crops))
    if aligned is None:
        diagnostics.lines_kept = 0
        return diagnostics
    texts, coverages = aligned
    kept = sum(
        1
        for text_i, hyp_i, coverage in zip(texts, hypotheses, coverages, strict=True)
        if coverage >= config.min_line_coverage
        and keep_line(text_i, hyp_i, config.max_line_cer,
                      config.min_len_ratio, config.max_len_ratio)
    )
    diagnostics.lines_kept = kept
    return diagnostics


def round2_metrics(
    page_root: str | Path,
    hypotheses_dir: str | Path,
    config: MineConfig | None = None,
    splits: tuple[str, ...] = ("train", "val"),
    limit: int | None = None,
) -> Round2Metrics:
    """Walk the page corpus and aggregate the decision numbers."""
    config = config or MineConfig(use_hypothesis_align=True)
    root = Path(page_root).expanduser()
    hyps_dir = Path(hypotheses_dir).expanduser()
    metrics = Round2Metrics()

    seen = 0
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        images = sorted(split_dir.glob("*.png")) + sorted(split_dir.glob("*.jpg"))
        for image_path in images:
            if limit is not None and seen >= limit:
                break
            label_path = root / LABEL_DIR / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            seen += 1
            try:
                label = label_path.read_text(encoding="utf-8-sig")
            except OSError:
                continue
            hypotheses = _load_hypotheses(hyps_dir / f"{image_path.stem}.json")
            diagnostics = page_diagnostics(image_path, label, hypotheses, config)
            metrics.pages_considered += 1
            if not diagnostics.has_hypotheses:
                continue
            metrics.pages_with_hypotheses += 1
            metrics.lines_detected += diagnostics.lines_detected
            metrics.lines_kept += diagnostics.lines_kept
            if diagnostics.page_cer is not None:
                metrics.page_cers.append(diagnostics.page_cer)
            if diagnostics.survives(config):
                metrics.lines_detected_on_kept_pages += diagnostics.lines_detected
                metrics.lines_kept_on_kept_pages += diagnostics.lines_kept
            elif diagnostics.page_cer is not None:
                metrics.dropped_page_cers.append(diagnostics.page_cer)
    return metrics


def metrics_from_diagnostics(
    diagnostics_path: str | Path,
    page_cer_path: str | Path | None = None,
    min_page_keep: float = 0.70,
    min_lines: int = 4,
) -> Round2Metrics:
    """Build the decision numbers from the miner's own output.

    The miner already computed every per-page quantity while doing the work, so
    re-segmenting 1,600 pages to recompute them would cost minutes for no new
    information. ``page-diagnostics.jsonl`` covers P/N/K_all/K_kept (including
    pages that were dropped), and ``page-cer.json`` covers the whole-page CER
    diagnostic.
    """
    path = Path(diagnostics_path).expanduser()
    metrics = Round2Metrics()
    if not path.exists():
        return metrics
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        metrics.pages_considered += 1
        if not row.get("aligned"):
            continue
        metrics.pages_with_hypotheses += 1
        detected = int(row.get("lines_detected") or 0)
        kept = int(row.get("lines_kept") or 0)
        metrics.lines_detected += detected
        metrics.lines_kept += kept
        share = row.get("keep_share")
        share = float(share) if isinstance(share, (int, float)) else None
        survives = bool(row.get("written")) and share is not None and \
            share >= min_page_keep and kept >= min_lines
        if survives:
            metrics.lines_detected_on_kept_pages += detected
            metrics.lines_kept_on_kept_pages += kept
    if page_cer_path is not None:
        cer_path = Path(page_cer_path).expanduser()
        if cer_path.exists():
            try:
                payload = json.loads(cer_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
            written_pages = {
                row["page"] for row in map(json.loads, filter(None, (
                    line.strip() for line in path.read_text(encoding="utf-8").splitlines())))
                if row.get("written")}
            for page, value in payload.items():
                if not isinstance(value, (int, float)):
                    continue
                metrics.page_cers.append(float(value))
                if page not in written_pages:
                    metrics.dropped_page_cers.append(float(value))
    return metrics


# A kept/dropped difference this large is worth reporting even though the verdict
# itself stays pre-registered: it says the training set is the easy half.
BIAS_ANGLE_DEG = 2.0
BIAS_LINES_PCT = 20.0
BIAS_WIDTH_PCT = 10.0


def _compare_groups(kept: list[dict[str, float]],
                    dropped: list[dict[str, float]]) -> dict[str, object]:
    """Median geometry for kept vs dropped pages, plus flags when they differ."""
    def medians(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            key: round(statistics.median(row[key] for row in rows), 3)
            for key in ("abs_angle", "lines", "width_median")
        }

    kept_med = medians(kept)
    dropped_med = medians(dropped)
    flags: list[str] = []
    if kept_med and dropped_med:
        if dropped_med["abs_angle"] - kept_med["abs_angle"] > BIAS_ANGLE_DEG:
            flags.append(
                f"dropped pages are more skewed "
                f"({dropped_med['abs_angle']}° vs {kept_med['abs_angle']}°)")
        for key, pct, label in (("lines", BIAS_LINES_PCT, "line count"),
                                ("width_median", BIAS_WIDTH_PCT, "line width")):
            if kept_med[key] > 0:
                delta = 100.0 * (dropped_med[key] - kept_med[key]) / kept_med[key]
                if abs(delta) >= pct:
                    flags.append(
                        f"dropped pages differ in {label} by {delta:+.0f}% "
                        f"({dropped_med[key]} vs {kept_med[key]})")
    return {
        "pages_kept": len(kept),
        "pages_dropped": len(dropped),
        "median_kept": kept_med,
        "median_dropped": dropped_med,
        "selection_bias_flags": flags,
        "selection_bias_detected": bool(flags),
    }


def bias_check(page_root: str | Path,
               diagnostics_path: str | Path,
               config: MineConfig | None = None,
               splits: tuple[str, ...] = ("train", "val"),
               limit: int | None = None) -> dict[str, object]:
    """Are the pages the filter kept systematically easier than the ones it dropped?

    The verdict rule only measures how *much* survives. This measures *which*
    pages survive, because a filter that keeps straight, sparse pages and drops
    the tilted, dense ones produces a training set that flatters itself on dev and
    fails on hard finals. Costs CPU only.
    """
    config = config or MineConfig()
    root = Path(page_root).expanduser()
    written: dict[str, bool] = {}
    diag = Path(diagnostics_path).expanduser()
    if diag.exists():
        for line in diag.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            written[str(row.get("page"))] = bool(row.get("written"))

    kept: list[dict[str, float]] = []
    dropped: list[dict[str, float]] = []
    seen = 0
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for image_path in sorted(split_dir.glob("*.png")):
            if limit is not None and seen >= limit:
                break
            if image_path.stem not in written:
                continue
            seen += 1
            try:
                geometry = page_geometry(image_path, config)
            except Exception:  # noqa: BLE001 - unreadable scan
                continue
            (kept if written[image_path.stem] else dropped).append(geometry)
    return _compare_groups(kept, dropped)


def decide(metrics: Round2Metrics) -> tuple[str, str]:
    """Apply the pre-registered rule; return ``(action, explanation)``.

    Actions: ``"d"`` do not train, ``"a"`` train 1:1, ``"b"`` train
    UTRSet-heavy. ``"c"`` (width-split fallback) is never returned: against a
    ~19% zero-shot baseline and 11k true-boundary UTRSet lines, drifted line
    boundaries corrupt start/end-of-line behaviour worse than domain shift does.
    """
    n = metrics.lines_surviving
    p = metrics.aligned_share
    k_all = metrics.keep_share_all
    k_kept = metrics.keep_share_kept
    c_page = metrics.c_page

    alignment_suspect = (
        (k_all < LOW_K_ALL or p < GOOD_ALIGNED_SHARE)
        and c_page is not None
        and c_page <= ALIGNMENT_BUG_C_PAGE
    )
    if alignment_suspect:
        return "d", (
            f"alignment/line-order bug suspected: K_all={k_all:.2f} and/or "
            f"P={p:.2f} are low while whole-page CER is only {c_page:.2f}, so the "
            "page text was read but the per-line mapping failed. Fix on CPU - "
            "re-aligning costs no GPU time.")
    if n < MIN_LINES_TO_TRAIN:
        return "d", (
            f"only {n} surviving lines (< {MIN_LINES_TO_TRAIN}); survivors would "
            "be a small, survivorship-biased tail of the corpus.")
    if p < MIN_ALIGNED_SHARE:
        return "d", (
            f"aligned-page share {p:.2f} below {MIN_ALIGNED_SHARE}; the pass "
            "barely engaged.")
    if c_page is None:
        return "d", "no page could be scored for whole-page CER; cannot diagnose"
    if n >= FULL_MIX_LINES and p >= GOOD_ALIGNED_SHARE and k_kept >= GOOD_KEPT_SHARE:
        return "a", (
            f"{n} clean lines from {p:.0%} of pages (K_kept={k_kept:.2f}): enough "
            "for a 1:1 mix with UTRSet-Real.")
    return "b", (
        f"{n} clean lines, P={p:.2f}, K_kept={k_kept:.2f}: survivors look clean "
        "but too scarce for 1:1, so train UTRSet-heavy (all UTRSet + 1x Qaari).")
