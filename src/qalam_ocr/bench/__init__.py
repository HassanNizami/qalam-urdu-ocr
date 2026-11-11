"""Baseline benchmark harness: run candidate models, score them, publish a table."""

from __future__ import annotations

from .models import (
    MODELS,
    PROMPT_OURS,
    PROMPT_QAARI,
    EchoPredictor,
    ModelSpec,
    TesseractPredictor,
    TransformerVLPredictor,
    build_predictor,
    list_models,
)
from .report import ScoredRun, build_report, collect_runs, markdown_table, score_run, write_report
from .runner import RunOutcome, predictions_path, read_predictions, run_eval
from .sets import EvalSample, EvalSet, list_eval_sets, load_eval_set

__all__ = [
    "MODELS",
    "PROMPT_OURS",
    "PROMPT_QAARI",
    "EchoPredictor",
    "ModelSpec",
    "TesseractPredictor",
    "TransformerVLPredictor",
    "build_predictor",
    "list_models",
    "ScoredRun",
    "build_report",
    "collect_runs",
    "markdown_table",
    "score_run",
    "write_report",
    "RunOutcome",
    "predictions_path",
    "read_predictions",
    "run_eval",
    "EvalSample",
    "EvalSet",
    "list_eval_sets",
    "load_eval_set",
]
