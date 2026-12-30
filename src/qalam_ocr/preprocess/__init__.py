"""Page preparation for Urdu OCR: binarization, deskew, RTL layout, upscaling.

numpy + Pillow only, so the same code runs on a CPU data worker and inside the
MCP server. See :mod:`qalam_ocr.preprocess.layout_rtl` for the segmentation
approach and :mod:`qalam_ocr.preprocess.deskew` for the skew estimator.
"""

from __future__ import annotations

from .deskew import (
    deskew,
    estimate_skew_angle,
    ink_mask,
    otsu_threshold,
    to_gray,
    trim_dark_border,
)
from .layout_rtl import (
    LayoutResult,
    TextRegion,
    crop,
    detect_columns,
    detect_layout,
    merge_close,
    runs,
)
from .upscale import ensure_min_line_height, prepare_direct, should_deskew

__all__ = [
    "deskew",
    "estimate_skew_angle",
    "ink_mask",
    "otsu_threshold",
    "to_gray",
    "LayoutResult",
    "TextRegion",
    "crop",
    "detect_columns",
    "detect_layout",
    "merge_close",
    "runs",
    "ensure_min_line_height",
    "prepare_direct",
    "should_deskew",
    "trim_dark_border",
]
