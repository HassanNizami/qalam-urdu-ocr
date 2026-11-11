"""Quality gate for labels and images entering training.

Two independent checks, both cheap enough to run on every sample:

* **Label QA** repairs encoding damage (Arabic-keyboard letters, presentation
  forms) and rejects content that cannot be fixed (empty, Latin-only, control
  noise). Repair and rejection are reported separately so the pipeline can log how
  much of a source was damaged — a source that is 40% repaired is a source worth
  investigating, not a source worth trusting.
* **Image QA** rejects blank crops, near-empty ink and flat contrast, which are
  the usual result of a bad bounding box in the source dataset.
"""

from __future__ import annotations

import re

import numpy as np
from PIL import Image

from ..normalization import (
    EVAL,
    Diagnostic,
    NormalizationConfig,
    diagnose,
    normalize,
)
from .schema import ImageQa, QaReport

__all__ = [
    "qa_label",
    "qa_image",
    "QaStats",
    "MAX_CHARS",
    "MIN_CHARS",
    "LabelOutcome",
]

MIN_CHARS = 1
MAX_CHARS = 6000

# Codepoints from diagnose() that are repaired automatically by normalization.
_REPAIRABLE = {"arabic_variant", "presentation_form", "bom", "format_char"}
# Codepoints that need a human decision; kept, but counted.
_ADVISORY = {"review_char", "no_arabic_script"}

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class LabelOutcome(tuple):
    """``(normalized_text, report)`` — tuple subclass keeps call sites terse."""

    @property
    def text(self) -> str:
        return self[0]

    @property
    def report(self) -> QaReport:
        return self[1]

    @property
    def ok(self) -> bool:
        return not self[1].blocking


def qa_label(text: str, min_chars: int = MIN_CHARS, max_chars: int = MAX_CHARS,
             config: NormalizationConfig = EVAL) -> LabelOutcome:
    """Validate and canonicalize one label.

    Returns the normalized text plus a :class:`QaReport`. ``report.blocking`` is
    True when the sample must be dropped; ``report.repaired`` lists the encoding
    problems that canonicalization fixed.
    """
    reasons: list[str] = []
    repaired: list[str] = []
    warnings: list[str] = []

    if not isinstance(text, str):
        return LabelOutcome(("", QaReport(blocking=True, reasons=("not_a_string",))))

    original = text
    findings: list[Diagnostic] = diagnose(text)
    codes = {finding.code for finding in findings}

    if "empty" in codes:
        reasons.append("empty")
    if "no_arabic_script" in codes:
        reasons.append("no_arabic_script")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if _CONTROL_RE.search(text):
        text = _CONTROL_RE.sub("", text)
        repaired.append("control_chars")

    normalized = normalize(text, config)

    for finding in findings:
        if finding.code in _REPAIRABLE:
            repaired.append(finding.code)
        elif finding.code in _ADVISORY and finding.code in codes:
            warnings.append(finding.code)

    if len(normalized.strip()) < min_chars:
        reasons.append("too_short")
    if len(normalized) > max_chars:
        reasons.append("too_long")

    # A label that is mostly one repeated word is a scraping artifact, not text.
    words = normalized.split()
    if len(words) >= 8 and len(set(words)) / len(words) < 0.12:
        reasons.append("degenerate_repetition")

    # Diacritic spam: real Urdu prose rarely exceeds ~15% harakat.
    if normalized:
        from ..normalization import DIACRITICS
        marks = sum(1 for ch in normalized if ch in DIACRITICS)
        if marks / len(normalized) > 0.35:
            warnings.append("diacritic_spam")

    if normalized == original and not repaired and not reasons:
        repaired = []  # nothing changed and nothing wrong

    report = QaReport(
        blocking=bool(reasons),
        reasons=tuple(dict.fromkeys(reasons)),
        repaired=tuple(dict.fromkeys(repaired)),
        warnings=tuple(dict.fromkeys(warnings)),
    )
    return LabelOutcome((normalized, report))


def qa_image(image: Image.Image, min_side: int = 8, max_ink: float = 0.75,
             min_ink: float = 0.002) -> tuple[bool, ImageQa, tuple[str, ...]]:
    """Reject blank, nearly-blank or inverted images."""
    if image.width < min_side or image.height < min_side:
        return (False, ImageQa(image.width, image.height, 0.0, 0.0), ("too_small",))

    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    # Ink is "any deviation from the page background", where the background is the
    # median luminance. Using the median instead of a fixed 128 survives
    # over/under-exposed scans, and taking absolute deviation also survives
    # inverted (light-on-dark) microfilm captures instead of silently dropping them.
    background = float(np.median(gray))
    ink = np.abs(gray.astype(np.int16) - int(background)) > 24
    ink_ratio = float(ink.mean())
    contrast = float(gray.max() - gray.min())
    stats = ImageQa(image.width, image.height, ink_ratio, contrast)

    reasons: list[str] = []
    if ink_ratio < min_ink:
        reasons.append("no_ink")
    if ink_ratio > max_ink:
        reasons.append("inverted_or_overflowing_ink")
    if contrast < 24:
        reasons.append("flat_contrast")
    return (not reasons, stats, tuple(reasons))


class QaStats:
    """Running counters so a data build can report what it threw away."""

    __slots__ = ("kept", "blocked", "repaired", "dropped_images", "reasons")

    def __init__(self) -> None:
        self.kept = 0
        self.blocked = 0
        self.repaired = 0
        self.dropped_images = 0
        self.reasons: dict[str, int] = {}

    def record_label(self, report: QaReport) -> None:
        if report.blocking:
            self.blocked += 1
            for reason in report.reasons:
                self.reasons[reason] = self.reasons.get(reason, 0) + 1
        else:
            self.kept += 1
            if report.repaired:
                self.repaired += 1

    def record_image(self, reasons: tuple[str, ...]) -> None:
        if reasons:
            self.dropped_images += 1
            for reason in reasons:
                self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def to_dict(self) -> dict[str, object]:
        total = self.kept + self.blocked
        return {
            "kept": self.kept,
            "blocked": self.blocked,
            "blocked_ratio": round(self.blocked / total, 4) if total else 0.0,
            "labels_repaired": self.repaired,
            "images_dropped": self.dropped_images,
            "reasons": dict(sorted(self.reasons.items(), key=lambda kv: -kv[1])),
        }

    def __repr__(self) -> str:
        return f"QaStats({self.to_dict()})"
