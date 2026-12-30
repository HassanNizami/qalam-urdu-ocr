"""Page → text pipeline: prepare, segment, batch-decode, normalize, assemble."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from PIL import Image

from ..formatting import clean_formatting
from ..normalization import EVAL, DigitStyle, NormalizationConfig, normalize
from ..preprocess.deskew import deskew
from ..preprocess.layout_rtl import crop, detect_layout
from ..preprocess.upscale import ensure_min_line_height, prepare_direct
from .backend import URDU_OCR_PROMPT, OcrBackend

__all__ = [
    "OcrBlock",
    "OcrResult",
    "PagePipeline",
    "PipelineMode",
    "OutputFormat",
    "INSTRUCTIONS",
]


PipelineMode = Literal["auto", "direct", "columns"]
OutputFormat = Literal["text", "markdown", "json_lines"]

# A single text-line crop is short in height; the column-profile segmenter can
# mistake its glyph gaps for page columns, so auto mode must decode it directly.
LINE_LIKE_MAX_HEIGHT = 96

INSTRUCTIONS: dict[OutputFormat, str] = {
    "text": URDU_OCR_PROMPT,
    "markdown": (
        "Convert this Urdu document image into Markdown. Keep right-to-left paragraph "
        "order, headings as #, and tables as Markdown tables. Output only the Markdown."
    ),
    "json_lines": (
        'Transcribe this Urdu image line by line as a JSON array of strings in reading '
        'order. Output only the JSON.'
    ),
}


def _page_confidence(blocks: Sequence[OcrBlock]) -> float | None:
    """Page confidence: the minimum over scored regions (the weakest link).

    Averaging would let strong regions mask one badly read column, which is
    exactly the failure a reviewer needs to see. ``None`` when no region scored.
    """
    scores = [b.confidence for b in blocks if b.confidence is not None]
    return min(scores) if scores else None


def _coerce_confidence(value: object) -> float | None:
    """Normalize a backend score to ``(0, 1]``, or ``None`` when it is unusable."""
    if value is None:
        return None
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if score != score or score <= 0.0:  # NaN or non-positive
        return None
    return 1.0 if score > 1.0 else score


@dataclass
class OcrBlock:
    """One decoded region of a page.

    ``confidence`` is the backend's raw score for this region, or ``None`` when the
    backend cannot produce one (see :class:`~qalam_ocr.engine.backend.OcrBackend`).
    Region-level scores matter because a dense newspaper page routinely mixes
    clean print with a smudged or skewed strip; a page-level average hides that.
    """

    order: int
    bbox: tuple[int, int, int, int] | None
    text: str
    raw_text: str
    column: int = 0
    upscale_factor: float = 1.0
    confidence: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "order": self.order,
            "bbox": list(self.bbox) if self.bbox else None,
            "column": self.column,
            "upscale_factor": self.upscale_factor,
            "text": self.text,
            "confidence": self.confidence,
        }


@dataclass
class OcrResult:
    text: str
    raw_text: str
    blocks: list[OcrBlock]
    mode: PipelineMode
    resolved_mode: str
    output_format: OutputFormat
    prompt: str
    backend: dict[str, object]
    preprocessing: dict[str, object] = field(default_factory=dict)
    processing_ms: int = 0
    confidence: float | None = None
    abstained: bool = False
    abstain_threshold: float | None = None
    formatting: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "formatting": self.formatting,
            "format": self.output_format,
            "mode": self.mode,
            "resolved_mode": self.resolved_mode,
            "prompt": self.prompt,
            "backend": self.backend,
            "preprocessing": self.preprocessing,
            "processing_ms": self.processing_ms,
            "block_count": len(self.blocks),
            "blocks": [b.to_dict() for b in self.blocks],
            "confidence": self.confidence,
            "abstained": self.abstained,
            "abstain_threshold": self.abstain_threshold,
        }


class PagePipeline:
    """Runs one backend over one page, with layout-aware batching.

    Two modes:

    * ``direct``  — deskew, optional upscale, one decode. Right for lines,
      paragraphs, screenshots and clean single-column book pages.
    * ``columns`` — detect right-to-left line regions, upscale small ones, decode
      the batch, reassemble in reading order. Right for newspapers and dense pages.

    ``auto`` picks ``columns`` when segmentation finds more than one column or a
    page taller than ``auto_column_min_height``; otherwise ``direct``.
    """

    def __init__(
        self,
        backend: OcrBackend,
        auto_column_min_height: int = 1200,
        min_line_height: int = 28,
        do_deskew: bool = True,
        batch_size: int = 8,
    ) -> None:
        self.backend = backend
        self.auto_column_min_height = auto_column_min_height
        self.min_line_height = min_line_height
        self.do_deskew = do_deskew
        self.batch_size = max(1, batch_size)

    # -- public API --------------------------------------------------------
    def run(
        self,
        image: Image.Image,
        mode: PipelineMode = "auto",
        output_format: OutputFormat = "text",
        normalize_output: bool = True,
        digit_style: DigitStyle = "preserve",
        config: NormalizationConfig = EVAL,
        instruction: str | None = None,
        abstain_threshold: float | None = None,
        format_output: bool = False,
    ) -> OcrResult:
        """Decode one page.

        ``abstain_threshold`` compares against the *page* confidence (the minimum
        over the regions that produced a score), because a transcription is only
        as trustworthy as its worst region. Passing ``None`` disables abstention
        entirely and leaves ``abstained`` False, which keeps the pre-confidence
        behaviour for callers that do not opt in.

        ``format_output`` applies :func:`qalam_ocr.formatting.clean_formatting`
        after Unicode normalization (whitespace/punctuation spacing only; raw_text
        stays untouched). It defaults to False so existing pipelines and benchmark
        scoring are unchanged; the MCP OCR tools opt in.
        """
        started = time.perf_counter()
        if image.mode not in {"RGB", "L"}:
            image = image.convert("RGB")

        prompt = instruction or INSTRUCTIONS[output_format]
        resolved = self._resolve_mode(image, mode)
        cfg = config if digit_style == "preserve" else config.with_(digit_style=digit_style)

        if resolved == "columns":
            blocks, preprocessing, formatting = self._run_columns(
                image, prompt, cfg, normalize_output, format_output)
            raw_text = "\n".join(b.raw_text for b in blocks if b.raw_text.strip())
            text = "\n".join(b.text for b in blocks if b.text.strip())
        else:
            prepared, meta = prepare_direct(
                image, do_deskew=self.do_deskew, min_line_height=self.min_line_height)
            (raw, region_confidence), = self._decode([prepared], prompt)
            clean = normalize(raw, cfg) if normalize_output else raw
            formatted = clean_formatting(clean) if format_output else clean
            blocks = [OcrBlock(
                order=0,
                bbox=(0, 0, image.width, image.height),
                text=formatted,
                raw_text=raw,
                upscale_factor=float(meta.get("upscale_factor", 1.0)),
                confidence=region_confidence,
            )]
            raw_text, text = raw, formatted
            preprocessing = {**meta, "regions": 1}
            formatting = {"format_output": format_output, "changed": formatted != clean}

        confidence = _page_confidence(blocks)
        return OcrResult(
            text=text,
            raw_text=raw_text,
            blocks=blocks,
            mode=mode,
            resolved_mode=resolved,
            output_format=output_format,
            prompt=prompt,
            backend=self.backend.describe(),
            preprocessing=preprocessing,
            processing_ms=int((time.perf_counter() - started) * 1000),
            confidence=confidence,
            abstained=(
                abstain_threshold is not None
                and confidence is not None
                and confidence < abstain_threshold
            ),
            abstain_threshold=abstain_threshold,
            formatting=formatting,
        )

    # -- internals ---------------------------------------------------------
    def _decode(
        self,
        images: Sequence[Image.Image],
        prompt: str,
    ) -> list[tuple[str, float | None]]:
        """Decode a batch, keeping per-image confidence when the backend has it.

        ``generate_scored`` is optional (not part of the backend protocol), so it
        is probed rather than required: a backend without it still works and
        simply reports unknown confidence instead of a made-up number.
        """
        scored = getattr(self.backend, "generate_scored", None)
        if callable(scored):
            pairs = list(scored(images, prompt))
            if len(pairs) != len(images):
                raise ValueError(
                    f"backend {getattr(self.backend, 'name', '?')!r} returned "
                    f"{len(pairs)} scored results for {len(images)} images")
            return [(str(text), _coerce_confidence(score)) for text, score in pairs]
        texts = list(self.backend.generate(images, prompt))
        return [(str(text), None) for text in texts]

    def _resolve_mode(self, image: Image.Image, mode: PipelineMode) -> str:
        if mode != "auto":
            return mode
        if image.height <= LINE_LIKE_MAX_HEIGHT:
            return "direct"
        layout = detect_layout(image)
        if layout.is_multi_column:
            return "columns"
        if image.height >= self.auto_column_min_height:
            return "columns"
        return "direct"

    def _run_columns(
        self,
        image: Image.Image,
        prompt: str,
        config: NormalizationConfig,
        normalize_output: bool,
        format_output: bool = False,
    ) -> tuple[list[OcrBlock], dict[str, object], dict[str, object]]:
        page = image
        skew = 0.0
        if self.do_deskew:
            page, skew = deskew(image)
        layout = detect_layout(page)
        if not layout.regions:
            prepared, meta = prepare_direct(
                image, do_deskew=self.do_deskew, min_line_height=self.min_line_height)
            (raw, confidence), = self._decode([prepared], prompt)
            clean = normalize(raw, config) if normalize_output else raw
            formatted = clean_formatting(clean) if format_output else clean
            return (
                [OcrBlock(order=0, bbox=None, text=formatted, raw_text=raw,
                          confidence=confidence)],
                {**meta, "regions": 0, "note": "no text regions detected"},
                {"format_output": format_output, "changed": formatted != clean},
            )

        crops: list[Image.Image] = []
        factors: list[float] = []
        for region in layout.regions:
            piece = crop(page, region, pad=8)
            piece, factor = ensure_min_line_height(piece, min_line_height=self.min_line_height)
            crops.append(piece.convert("RGB"))
            factors.append(factor)

        decoded: list[tuple[str, float | None]] = []
        for start in range(0, len(crops), self.batch_size):
            batch = crops[start:start + self.batch_size]
            decoded.extend(self._decode(batch, prompt))

        blocks: list[OcrBlock] = []
        changed_blocks = 0
        for region, (raw, confidence) in zip(layout.regions, decoded, strict=True):
            clean = normalize(raw, config) if normalize_output else raw
            formatted = clean_formatting(clean) if format_output else clean
            if formatted != clean:
                changed_blocks += 1
            blocks.append(OcrBlock(
                order=region.order,
                bbox=region.bbox,
                text=formatted,
                raw_text=raw,
                column=region.column,
                upscale_factor=float(factors[region.order]),
                confidence=confidence,
            ))
        preprocessing = {
            "regions": len(blocks),
            "columns": len(layout.columns),
            "deskew_angle": skew,
            "is_multi_column": layout.is_multi_column,
            "upscaled_regions": sum(1 for f in factors if f > 1.0),
        }
        formatting = {"format_output": format_output, "changed_blocks": changed_blocks}
        return blocks, preprocessing, formatting


def render_output(result: OcrResult, output_format: OutputFormat | None = None) -> str:
    """Serialize an :class:`OcrResult` as text, Markdown or JSON-lines text."""
    fmt = output_format or result.output_format
    if fmt == "json_lines":
        import json
        return json.dumps([b.text for b in result.blocks if b.text.strip()],
                          ensure_ascii=False)
    if fmt == "markdown":
        return result.text
    return result.text
