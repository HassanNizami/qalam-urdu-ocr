"""Qalam Urdu OCR — text canonicalization, evaluation, page pipeline and MCP server.

Phase 1 (this code) provides the parts that do not need a GPU:

* :mod:`qalam_ocr.normalization` — Urdu Unicode canonicalization + label QA
* :mod:`qalam_ocr.metrics` — CER/WER/chrF with paired bootstrap intervals
* :mod:`qalam_ocr.calibration` — confidence calibration (temperature/isotonic)
  and abstention thresholds
* :mod:`qalam_ocr.preprocess` — binarization, deskew, RTL layout segmentation
* :mod:`qalam_ocr.engine` — backend protocol and the page→text pipeline
* :mod:`qalam_ocr.mcp_server` — MCP tools clients can install

Model training and export land in later phases; the OCR tools raise a clear
:class:`qalam_ocr.engine.BackendUnavailable` until weights exist.
"""

from __future__ import annotations

__version__ = "0.1.2"

from .calibration import Calibrator, expected_calibration_error
from .metrics import (
    CorpusReport,
    character_error_rate,
    chr_f,
    compare_systems,
    edit_distance,
    evaluate,
    evaluate_all_presets,
    format_table,
    paired_bootstrap,
    word_error_rate,
)
from .normalization import (
    EVAL,
    LENIENT,
    RAW,
    NormalizationConfig,
    diagnose,
    normalize,
    normalize_digits,
)

__all__ = [
    "__version__",
    "EVAL",
    "LENIENT",
    "RAW",
    "NormalizationConfig",
    "diagnose",
    "normalize",
    "normalize_digits",
    "Calibrator",
    "expected_calibration_error",
    "CorpusReport",
    "character_error_rate",
    "chr_f",
    "compare_systems",
    "edit_distance",
    "evaluate",
    "evaluate_all_presets",
    "format_table",
    "paired_bootstrap",
    "word_error_rate",
]
