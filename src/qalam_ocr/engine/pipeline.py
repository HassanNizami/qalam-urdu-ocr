"""Page → text pipeline: prepare, segment, batch-decode, normalize, assemble."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from PIL import Image

from ..normalization import EVAL, DigitStyle, NormalizationConfig, normalize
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


@dataclass
class OcrBlock:
    """One decoded region of a page."""

    order: int
    bbox: tuple[int, int, int, int] | None
    text: str
    raw_text: str
    column: int = 0
    upscale_factor: float = 1.0

    def to_dict(self) -> dict[str, object]:
        return {
            "order": self.order,
            "bbox": list(self.bbox) if self.bbox else None,
            "column": self.column,
            "upscale_factor": self.upscale_factor,
            "text": self.text,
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

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "format": self.output_format,
            "mode": self.mode,
            "resolved_mode": self.resolved_mode,
            "prompt": self.prompt,
            "backend": self.backend,
            "preprocessing": self.preprocessing,
            "processing_ms": self.processing_ms,
            "block_count": len(self.blocks),
            "blocks": [b.to_dict() for b in self.blocks],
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
    ) -> OcrResult:
        started = time.perf_counter()
        if image.mode not in {"RGB", "L"}:
            image = image.convert("RGB")

        prompt = instruction or INSTRUCTIONS[output_format]
        resolved = self._resolve_mode(image, mode)
        cfg = config if digit_style == "preserve" else config.with_(digit_style=digit_style)

        if resolved == "columns":
            blocks, preprocessing = self._run_columns(image, prompt, cfg, normalize_output)
            raw_text = "\n".join(b.raw_text for b in blocks if b.raw_text.strip())
            text = "\n".join(b.text for b in blocks if b.text.strip())
        else:
            prepared, meta = prepare_direct(
                image, do_deskew=self.do_deskew, min_line_height=self.min_line_height)
            raw = self.backend.generate([prepared], prompt)[0]
            clean = normalize(raw, cfg) if normalize_output else raw
            blocks = [OcrBlock(
                order=0,
                bbox=(0, 0, image.width, image.height),
                text=clean,
                raw_text=raw,
                upscale_factor=float(meta.get("upscale_factor", 1.0)),
            )]
            raw_text, text = raw, clean
            preprocessing = {**meta, "regions": 1}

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
        )

    # -- internals ---------------------------------------------------------
    def _resolve_mode(self, image: Image.Image, mode: PipelineMode) -> str:
        if mode != "auto":
            return mode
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
    ) -> tuple[list[OcrBlock], dict[str, object]]:
        layout = detect_layout(image)
        if not layout.regions:
            prepared, meta = prepare_direct(
                image, do_deskew=self.do_deskew, min_line_height=self.min_line_height)
            raw = self.backend.generate([prepared], prompt)[0]
            clean = normalize(raw, config) if normalize_output else raw
            return (
                [OcrBlock(order=0, bbox=None, text=clean, raw_text=raw)],
                {**meta, "regions": 0, "note": "no text regions detected"},
            )

        crops: list[Image.Image] = []
        factors: list[float] = []
        for region in layout.regions:
            piece = crop(image, region, pad=8)
            piece, factor = ensure_min_line_height(piece, min_line_height=self.min_line_height)
            crops.append(piece.convert("RGB"))
            factors.append(factor)

        raw_texts: list[str] = []
        for start in range(0, len(crops), self.batch_size):
            batch = crops[start:start + self.batch_size]
            raw_texts.extend(self.backend.generate(batch, prompt))

        blocks = [
            OcrBlock(
                order=region.order,
                bbox=region.bbox,
                text=normalize(raw, config) if normalize_output else raw,
                raw_text=raw,
                column=region.column,
                upscale_factor=float(factors[region.order]),
            )
            for region, raw in zip(layout.regions, raw_texts, strict=True)
        ]
        preprocessing = {
            "regions": len(blocks),
            "columns": len(layout.columns),
            "is_multi_column": layout.is_multi_column,
            "upscaled_regions": sum(1 for f in factors if f > 1.0),
        }
        return blocks, preprocessing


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
