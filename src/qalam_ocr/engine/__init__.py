"""Inference engine: backend protocol plus the page pipeline."""

from __future__ import annotations

from .backend import (
    DEFAULT_MODEL_ID,
    URDU_OCR_PROMPT,
    BackendUnavailable,
    EchoBackend,
    OcrBackend,
    TransformersBackend,
    build_backend,
)
from .owned_backend import OwnedBackend
from .pipeline import (
    INSTRUCTIONS,
    OcrBlock,
    OcrResult,
    OutputFormat,
    PagePipeline,
    PipelineMode,
    render_output,
)

__all__ = [
    "DEFAULT_MODEL_ID",
    "URDU_OCR_PROMPT",
    "BackendUnavailable",
    "EchoBackend",
    "OcrBackend",
    "OwnedBackend",
    "TransformersBackend",
    "build_backend",
    "INSTRUCTIONS",
    "OcrBlock",
    "OcrResult",
    "OutputFormat",
    "PagePipeline",
    "PipelineMode",
    "render_output",
]
