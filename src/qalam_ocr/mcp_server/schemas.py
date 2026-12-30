"""Response schemas for the MCP tools.

Structured (schema-carrying) responses rather than free text, so MCP clients can
render blocks, bounding boxes and scores without re-parsing strings. Every tool
returns ``ok`` plus either data or a human-readable ``error``; a missing GPU or
checkpoint is reported as data, never as a traceback.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = [
    "OcrBlockModel",
    "OcrResponse",
    "NormalizeResponse",
    "FormatTextResponse",
    "ModelInfoModel",
    "ModelsResponse",
    "ScoreReportModel",
    "ScoreResponse",
    "BatchItemModel",
    "BatchResponse",
]


class OcrBlockModel(BaseModel):
    """One decoded region, in Urdu reading order."""

    order: int = Field(description="Position in right-to-left reading order")
    bbox: list[int] | None = Field(
        default=None, description="[x0, y0, x1, y1] in image pixels, if the region was cropped")
    column: int = Field(default=0, description="Detected column index")
    text: str = Field(description="Normalized transcription of this region")
    confidence: float | None = Field(
        default=None,
        description=(
            "Raw backend confidence for this region in (0, 1]; null when the backend "
            "cannot report one. Calibrate before comparing against a threshold."))


class OcrResponse(BaseModel):
    """Result of an image/PDF OCR call."""

    ok: bool = Field(description="False when the backend or input could not be used")
    text: str = Field(default="", description="Full transcription, blocks joined in reading order")
    raw_text: str = Field(
        default="",
        description="Backend transcription before Unicode normalization and formatting cleanup")
    format: str = Field(default="text", description="text | markdown | json_lines")
    mode: str = Field(default="auto", description="Requested pipeline mode")
    resolved_mode: str = Field(default="", description="Mode actually used: direct | columns")
    backend: dict[str, object] = Field(default_factory=dict)
    preprocessing: dict[str, object] = Field(default_factory=dict)
    formatting: dict[str, object] = Field(
        default_factory=dict,
        description="Formatting-cleanup metadata: format_output flag and whether text changed")
    processing_ms: int = 0
    block_count: int = 0
    blocks: list[OcrBlockModel] = Field(default_factory=list)
    confidence: float | None = Field(
        default=None,
        description=(
            "Page confidence in (0, 1]: the minimum over scored regions. null when "
            "the backend reports no scores."))
    abstained: bool = Field(
        default=False,
        description=(
            "True when confidence was below abstain_threshold, i.e. the text should be "
            "routed to human review rather than trusted."))
    abstain_threshold: float | None = Field(
        default=None,
        description="Threshold that was applied, or null when abstention was not requested")
    model: str | None = Field(
        default=None,
        description="Checkpoint that produced the result: newsprint | docs | print | handwriting | newspaper (auto is resolved)")
    routed_by: str | None = Field(
        default=None,
        description=(
            "How model was chosen: explicit (named by the caller) | router (model='auto' "
            "picked the routed checkpoint) | fallback (routed checkpoint not installed)"))
    error: str | None = None


class NormalizeResponse(BaseModel):
    """Canonicalized text plus label-quality diagnostics."""

    ok: bool = True
    input: str
    normalized: str
    preset: str
    changed: bool = Field(description="True when normalization altered the input")
    diagnostics: list[dict[str, object]] = Field(
        default_factory=list,
        description="Encoding/QA problems found, e.g. arabic_variant or presentation_form")
    error: str | None = None


class FormatTextResponse(BaseModel):
    """OCR formatting cleanup result (whitespace/punctuation spacing only)."""

    ok: bool = True
    input: str
    formatted: str
    changed: bool = Field(description="True when formatting cleanup altered the input")
    error: str | None = None


class ModelInfoModel(BaseModel):
    """One entry of the MCP model registry."""

    name: str = Field(description="Model name accepted by the OCR tools")
    configured: bool = Field(
        description="True when an env var, QALAM_MODELS_DIR filename, or default supplies a path")
    available: bool = Field(description="True when the resolved checkpoint file exists")
    env: str = Field(description="Environment variable that configures this model")
    backend_kind: str = Field(description="Backend kind: utrnet | owned | transformers")
    license: str = Field(description="Licence/evidence note for this checkpoint")
    notes: str = Field(description="What the model is for")
    path: str | None = Field(default=None, description="Resolved checkpoint path, if any")
    error: str | None = Field(
        default=None,
        description="Why a configured model cannot be resolved (missing file, bad dir)")


class ModelsResponse(BaseModel):
    """Registry inventory for every model this server can serve."""

    ok: bool = True
    default_model: str = Field(default="newsprint")
    models: list[ModelInfoModel] = Field(default_factory=list)
    error: str | None = None


class ScoreReportModel(BaseModel):
    """Aggregate scores for one split under one normalization preset."""

    split: str
    preset: str
    n: int
    cer: float
    cer_percent: float
    cer_ci: list[float]
    wer: float
    wer_percent: float
    chrf: float
    length_ratio: float
    repetition_rate: float
    hallucination_rate: float


class ScoreResponse(BaseModel):
    """Evaluation output; ``reports`` is keyed by preset name."""

    ok: bool = True
    reports: dict[str, ScoreReportModel] = Field(default_factory=dict)
    table: str = Field(default="", description="Markdown table of all reports")
    worst_examples: list[dict[str, object]] = Field(
        default_factory=list, description="Highest-CER pairs, for error analysis")
    error: str | None = None


class BatchItemModel(BaseModel):
    path: str
    ok: bool
    resolved_mode: str = ""
    processing_ms: int = 0
    text: str = ""
    error: str | None = None


class BatchResponse(BaseModel):
    ok: bool = True
    processed: int = 0
    failed: int = 0
    output_jsonl: str | None = None
    items: list[BatchItemModel] = Field(default_factory=list)
    model: str | None = None
    routed_by: str | None = Field(
        default=None, description="explicit | router | fallback (see OcrResponse.routed_by)")
    error: str | None = None
