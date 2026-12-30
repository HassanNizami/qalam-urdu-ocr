"""Per-image checkpoint router for ``model="auto"``.

v0 PLACEHOLDER: the rules below are hand-set heuristics, not a trained model. They
exist so ``auto`` can run before any labelled data exists. Replace
:meth:`Router.route` with a trained MobileNetV3 head once labelled data exists
(newsprint pages, clean documents, line/character crops); keep the public methods
``route``, ``confidence`` and ``route_available`` so callers do not change.

Labels
------
``newsprint``    dense ink, several dark horizontal text bands, dim background.
``handwriting``  very wide, short strip (aspect > 8), sparse ink, ink reaches the
                 page edges (a line crop with no margins).
``docs``         everything else (clean documents, renders, blank pages).

Every threshold is a module constant so it can be tuned against data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import models

__all__ = ["LABELS", "Router", "DEFAULT_MODEL"]

LABELS = ("newsprint", "docs", "handwriting")

# Model used when nothing is installed; keeps the pre-router behaviour.
DEFAULT_MODEL = "newsprint"

# Analysis runs on a thumbnail (aspect ratio is kept) so routing stays cheap.
ANALYSIS_MAX_SIDE = 512
# A pixel is ink when its grey level differs from the median background by more than this.
INK_CONTRAST = 60
# Rows where at least this fraction of pixels is ink count as text-band rows.
BAND_ROW_INK = 0.05
# Edge strip (fraction of width) used for the margin test, and its allowed ink fraction.
MARGIN_FRACTION = 0.02
MARGIN_MAX_INK = 0.01

HANDWRITING_MIN_ASPECT = 8.0  # width / height
HANDWRITING_MAX_INK = 0.08

NEWSPRINT_MIN_INK = 0.12
NEWSPRINT_MIN_BANDS = 3
NEWSPRINT_MAX_BACKGROUND = 170  # median grey level; low means dim or yellowed paper

DOCS_MIN_BACKGROUND = 200

# Registry models to try for each router label, in order. The final fallback is
# the first installed registry model so callers still get a working backend when
# only one model is configured.
_ROUTED_PREFERENCES = {
    "newsprint": ("newsprint", "newspaper"),
    "docs": ("docs", "print"),
    "handwriting": ("handwriting", "docs"),
}


@dataclass(frozen=True)
class _Analysis:
    aspect: float
    ink: float
    background: float
    bands: int
    left_ink: float
    right_ink: float


def _analyse(image: Image.Image) -> _Analysis:
    width, height = image.size
    grey_image = image.convert("L")
    scale = min(1.0, ANALYSIS_MAX_SIDE / max(width, height))
    if scale < 1.0:
        grey_image = grey_image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BILINEAR)
    grey = np.asarray(grey_image, dtype=np.float32)
    background = float(np.median(grey))
    ink_mask = np.abs(grey - background) > INK_CONTRAST

    padded = np.concatenate(([False], ink_mask.mean(axis=1) >= BAND_ROW_INK, [False]))
    bands = int(np.count_nonzero(~padded[:-1] & padded[1:]))  # run starts

    strip = max(1, round(grey.shape[1] * MARGIN_FRACTION))
    return _Analysis(
        aspect=width / max(1, height),
        ink=float(ink_mask.mean()),
        background=background,
        bands=bands,
        left_ink=float(ink_mask[:, :strip].mean()),
        right_ink=float(ink_mask[:, -strip:].mean()),
    )


def _conditions(a: _Analysis) -> dict[str, list[bool]]:
    """Per-label rule conditions. A label's score is the share of its conditions met."""
    no_margin = a.left_ink > MARGIN_MAX_INK or a.right_ink > MARGIN_MAX_INK
    return {
        "handwriting": [
            a.aspect > HANDWRITING_MIN_ASPECT,
            a.ink <= HANDWRITING_MAX_INK,
            no_margin,  # ink touches at least one page edge
        ],
        "newsprint": [
            a.ink >= NEWSPRINT_MIN_INK,
            a.bands >= NEWSPRINT_MIN_BANDS,
            a.background <= NEWSPRINT_MAX_BACKGROUND,
        ],
        "docs": [
            a.ink < NEWSPRINT_MIN_INK,
            a.background >= DOCS_MIN_BACKGROUND,
            a.aspect <= HANDWRITING_MIN_ASPECT,
        ],
    }


class Router:
    """v0 deterministic router. See the module docstring for its status."""

    def route(self, image: Image.Image) -> str:
        """Return ``newsprint``, ``docs`` or ``handwriting`` for *image*.

        Rules are checked in order: all handwriting conditions, then all newsprint
        conditions, otherwise ``docs``.
        """
        conditions = _conditions(_analyse(image))
        if all(conditions["handwriting"]):
            return "handwriting"
        if all(conditions["newsprint"]):
            return "newsprint"
        return "docs"

    def confidence(self, image: Image.Image) -> float:
        """Margin in [0, 1] between the top two rule scores (1 = clear, 0 = unsure).

        Each label's rule score is the share of its conditions met, so the margin is
        0 when two labels fit equally well.
        """
        conditions = _conditions(_analyse(image))
        scores = sorted(
            (sum(checks) / len(checks) for checks in conditions.values()), reverse=True)
        return float(min(1.0, max(0.0, scores[0] - scores[1])))

    def route_available(self, image: Image.Image) -> str:
        """Routed model, a domain alias, or the first installed model.

        The router label is tried first (``docs`` -> ``docs`` -> ``print``;
        ``newsprint`` -> ``newsprint`` -> ``newspaper``; ``handwriting`` ->
        ``handwriting`` -> ``docs``), then any installed model. Falls back to
        :data:`DEFAULT_MODEL` when no checkpoint is installed, which leaves the
        single-model backend in charge as before.
        """
        routed = self.route(image)
        installed = models.available()
        for name in _ROUTED_PREFERENCES.get(routed, (routed,)):
            if name in installed:
                return name
        if installed:
            return next(iter(installed))
        return DEFAULT_MODEL
