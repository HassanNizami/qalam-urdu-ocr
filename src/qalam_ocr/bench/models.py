"""Predictor registry for the Urdu OCR benchmark.

Every entry carries the *exact* prompt and decoding settings it is evaluated with,
because the most common way published OCR numbers become misleading is a prompt
change between systems. The Qaari comparison, in particular, is only fair if it is
run with the prompt its own model card specifies.

Heavy dependencies (torch, transformers, peft) are imported inside the predict
methods, so the registry can be listed - and the harness unit-tested - on a machine
with no ML stack at all.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from PIL import Image

from ..engine.backend import URDU_OCR_PROMPT
from ..preprocess.deskew import deskew
from ..preprocess.layout_rtl import crop, detect_layout
from ..preprocess.upscale import ensure_min_line_height

__all__ = [
    "ModelSpec",
    "MODELS",
    "PROMPT_OURS",
    "PROMPT_QAARI",
    "Predictor",
    "EchoPredictor",
    "TransformerVLPredictor",
    "LineSegmentedPredictor",
    "TesseractPredictor",
    "build_predictor",
    "list_models",
]

PROMPT_OURS = URDU_OCR_PROMPT

# Verbatim from the Qaari-0.1 model card, so their model is not handicapped by a
# different instruction format than the one it was trained on.
PROMPT_QAARI = (
    "Below is the image of one page of a document, as well as some raw textual "
    "content that was previously extracted for it. Just return the plain text "
    "representation of this document as if you were reading it naturally. "
    "Do not hallucinate."
)


class Predictor(Protocol):
    """Anything that turns images into transcriptions."""

    name: str

    def predict(self, images: Sequence[Image.Image]) -> list[str]:  # pragma: no cover - Protocol
        ...

    def close(self) -> None:  # pragma: no cover - Protocol
        ...


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    kind: str                      # transformers | peft | tesseract
    model_id: str | None = None
    adapter_id: str | None = None
    prompt: str = PROMPT_OURS
    max_new_tokens: int = 1024
    batch_size: int = 1
    license: str | None = None
    params_hint: str = ""
    notes: str = ""
    segment_lines: bool = False
    line_min_height: int = 40
    line_pad: int = 6
    line_vertical_pad_ratio: float = 0.0
    line_horizontal_pad: int = 6
    strip_loops: bool = False
    repetition_penalty: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "kind": self.kind,
            "model_id": self.model_id,
            "adapter_id": self.adapter_id,
            "max_new_tokens": self.max_new_tokens,
            "batch_size": self.batch_size,
            "license": self.license,
            "params_hint": self.params_hint,
            "notes": self.notes,
            "segment_lines": self.segment_lines,
            "line_min_height": self.line_min_height,
            "line_pad": self.line_pad,
            "line_vertical_pad_ratio": self.line_vertical_pad_ratio,
            "line_horizontal_pad": self.line_horizontal_pad,
            "strip_loops": self.strip_loops,
            "repetition_penalty": self.repetition_penalty,
        }


MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        ModelSpec(
            key="qwen35-2b",
            name="Qwen3.5-2B (zero-shot)",
            kind="transformers",
            model_id="Qwen/Qwen3.5-2B",
            license="apache-2.0",
            params_hint="~2.3B (24 layers, hybrid linear/full attention, ViT depth 24)",
            notes="Our chosen base model, evaluated before any fine-tuning.",
        ),
        ModelSpec(
            key="qwen35-2b-lines",
            name="Qwen3.5-2B + line segmentation (zero-shot)",
            kind="transformers",
            model_id="Qwen/Qwen3.5-2B",
            license="apache-2.0",
            params_hint="~2.3B + projection line detector",
            segment_lines=True,
            max_new_tokens=192,
            batch_size=4,
            repetition_penalty=1.05,
            notes=(
                "Per-line crops from the RTL projection segmenter, decoded independently. "
                "This is the architecture the baseline was missing: the page model was "
                "being asked to emit a whole newspaper page in one sequence."
            ),
        ),
        ModelSpec(
            key="qwen35-2b-lines-fast",
            name="Qwen3.5-2B + per-line (fast profile)",
            kind="transformers",
            model_id="Qwen/Qwen3.5-2B",
            license="apache-2.0",
            params_hint="~2.3B + projection line detector",
            segment_lines=True,
            max_new_tokens=128,
            batch_size=8,
            repetition_penalty=1.02,
            line_min_height=64,
            line_vertical_pad_ratio=0.12,
            line_horizontal_pad=10,
            strip_loops=True,
            notes=(
                "Width-sorted 8-crop batches, 64 px line height, dynamic 128-token cap "
                "and loop stripping. Same model as qwen35-2b-lines; this profile targets "
                "throughput and repetition, not a different checkpoint."
            ),
        ),
        ModelSpec(
            key="qwen3vl-2b",
            name="Qwen3-VL-2B-Instruct (zero-shot)",
            kind="transformers",
            model_id="Qwen/Qwen3-VL-2B-Instruct",
            license="apache-2.0",
            params_hint="~2.1B",
            notes="Fallback base; same size class, image-token budget differs.",
        ),
        ModelSpec(
            key="qwen25vl-3b",
            name="Qwen2.5-VL-3B-Instruct (zero-shot)",
            kind="transformers",
            model_id="Qwen/Qwen2.5-VL-3B-Instruct",
            license="apache-2.0",
            params_hint="~3.8B",
            notes="Larger, non-Apache-unstated card; reference point for scale.",
            max_new_tokens=1024,
        ),
        ModelSpec(
            key="qaari",
            name="Qaari-0.1 Urdu OCR (2B LoRA)",
            kind="peft",
            model_id="Qwen/Qwen2-VL-2B-Instruct",
            adapter_id="oddadmix/Qaari-0.1-Urdu-OCR-VL-2B-Instruct",
            prompt=PROMPT_QAARI,
            max_new_tokens=2000,
            notes=(
                "The published Urdu OCR checkpoint we are measured against. Trained on "
                "four-bit Qwen2-VL-2B with a LoRA adapter; evaluated here with the prompt "
                "from its own model card and against its own reported test split."
            ),
        ),
        ModelSpec(
            key="qalam-ft",
            name="Qalam Urdu OCR (fine-tuned LoRA)",
            kind="peft",
            model_id=os.environ.get("QALAM_FT_BASE", "Qwen/Qwen3.5-2B"),
            adapter_id=os.environ.get("QALAM_FT_ADAPTER") or None,
            prompt=PROMPT_OURS,
            max_new_tokens=1024,
            notes=(
                "Our fine-tuned adapter. Set QALAM_FT_BASE to the base checkpoint and "
                "QALAM_FT_ADAPTER to the saved LoRA directory before running."
            ),
        ),
        ModelSpec(
            key="qalam-ft-lines",
            name="Qalam Urdu OCR + line segmentation (fine-tuned LoRA)",
            kind="peft",
            model_id=os.environ.get("QALAM_FT_BASE", "Qwen/Qwen3.5-2B"),
            adapter_id=os.environ.get("QALAM_FT_ADAPTER") or None,
            prompt=PROMPT_OURS,
            segment_lines=True,
            max_new_tokens=192,
            batch_size=4,
            line_min_height=96,
            line_vertical_pad_ratio=0.12,
            line_horizontal_pad=10,
            repetition_penalty=1.02,
            strip_loops=True,
            notes=(
                "The fine-tuned adapter scored the way it will be served: 96 px "
                "line crops from the RTL segmenter. Set QALAM_FT_BASE/"
                "QALAM_FT_ADAPTER first."
            ),
        ),
        ModelSpec(
            key="tesseract",
            name="Tesseract 5 (urd)",
            kind="tesseract",
            license="apache-2.0",
            notes="Classical floor. Needs the tesseract-ocr-urd traineddata.",
        ),
    )
}


def list_models() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in MODELS.values()]


class EchoPredictor:
    """Deterministic stand-in used by tests and dry runs (no torch)."""

    name = "echo"

    def __init__(self, transform=None):
        self.transform = transform or (lambda image: f"<echo {image.width}x{image.height}>")
        self.calls = 0

    def predict(self, images: Sequence[Image.Image]) -> list[str]:
        self.calls += 1
        return [self.transform(image) for image in images]

    def close(self) -> None:
        return None


class TransformerVLPredictor:
    """Greedy decoding with a Qwen-style vision-language processor.

    Works for the whole Qwen2/2.5/3/3.5-VL family through ``AutoProcessor`` +
    ``AutoModelForImageTextToText``: the families differ in architecture but share
    the chat-template + image-token contract. fp16 is the safe default on T4
    (sm_75 has no bf16), with bf16 used automatically on Ampere and newer.
    """

    def __init__(self, spec: ModelSpec, device: str | None = None,
                 dtype: str | None = None):
        self.spec = spec
        self.name = spec.key
        self.device = device or ("cuda" if self._has_cuda() else "cpu")
        self.dtype_name = dtype or os.environ.get("QALAM_BENCH_DTYPE", "auto")
        self._model = None
        self._processor = None
        self.params: int | None = None

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch
        except ImportError:
            return False
        return torch.cuda.is_available()

    # `--dtype fp16` is friendlier than `float16`; torch only knows the latter.
    _DTYPE_ALIASES = {
        "fp16": "float16",
        "half": "float16",
        "bf16": "bfloat16",
        "fp32": "float32",
        "float": "float32",
    }

    def _resolve_dtype(self):
        import torch

        if self.dtype_name != "auto":
            name = self._DTYPE_ALIASES.get(self.dtype_name, self.dtype_name)
            try:
                return getattr(torch, name)
            except AttributeError as exc:
                raise ValueError(
                    f"unknown dtype {self.dtype_name!r}; use auto|fp16|bf16|fp32"
                ) from exc
        if self.device == "cuda":
            capability = torch.cuda.get_device_capability(0)
            return torch.bfloat16 if capability[0] >= 8 else torch.float16
        return torch.float32

    def load(self):
        if self._model is not None:
            return self._model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = self._resolve_dtype()
        model_id = self.spec.model_id
        assert model_id is not None
        processor = AutoProcessor.from_pretrained(model_id)
        # Decoder-only batched generation needs left padding, otherwise the first
        # batch element's padding sits between prompt and answer.
        if getattr(processor, "tokenizer", None) is not None:
            processor.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype, device_map=None, low_cpu_mem_usage=True)
        if self.spec.adapter_id:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.spec.adapter_id)
        model = model.to(self.device)
        model.eval()
        self._model, self._processor = model, processor
        self.params = sum(p.numel() for p in model.parameters())
        return model

    def _build_inputs(self, images: Sequence[Image.Image]):
        processor = self._processor
        texts = [
            processor.apply_chat_template(
                [{"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.spec.prompt},
                ]}],
                tokenize=False, add_generation_prompt=True)
            for image in images
        ]
        return processor(text=texts, images=list(images), return_tensors="pt", padding=True)

    def predict(self, images: Sequence[Image.Image]) -> list[str]:
        import torch

        self.load()
        assert self._model is not None
        outputs: list[str] = []
        for start in range(0, len(images), max(1, self.spec.batch_size)):
            chunk = list(images[start:start + max(1, self.spec.batch_size)])
            inputs = self._build_inputs(chunk).to(self.device)
            generation: dict[str, Any] = {
                "max_new_tokens": self.spec.max_new_tokens,
                "do_sample": False,
            }
            if self.spec.repetition_penalty != 1.0:
                generation["repetition_penalty"] = float(self.spec.repetition_penalty)
            with torch.inference_mode():
                generated = self._model.generate(**inputs, **generation)
            prompt_length = inputs["input_ids"].shape[1]
            decoded = self._processor.batch_decode(
                generated[:, prompt_length:], skip_special_tokens=True)
            outputs.extend(text.strip() for text in decoded)
        return outputs

    def close(self) -> None:
        import torch
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _strip_loop(text: str, n: int = 4, repeats: int = 3) -> str:
    """Cut an autoregressive loop at its third immediate repetition."""
    span = n * repeats
    if len(text) < span:
        return text
    for start in range(len(text) - span + 1):
        gram = text[start:start + n]
        if text[start:start + span] == gram * repeats:
            return text[:start + n]
    return text


class LineSegmentedPredictor:
    """Wrap a page predictor with right-to-left line segmentation.

    The page model is only asked to read one line at a time, which keeps the
    output sequence short enough that autoregressive loops are rare and makes the
    vision encoder spend its token budget on glyphs instead of whitespace between
    columns. Reading order comes from the segmenter, not from the language model.
    """

    def __init__(self, inner: Predictor, spec: ModelSpec) -> None:
        self.inner = inner
        self.spec = spec
        self.name = inner.name

    @property
    def device(self) -> str:
        return getattr(self.inner, "device", "cpu")

    @property
    def dtype_name(self) -> str:
        return getattr(self.inner, "dtype_name", "auto")

    @property
    def params(self) -> int | None:
        return getattr(self.inner, "params", None)

    def predict(self, images: Sequence[Image.Image]) -> list[str]:
        pages: list[str] = []
        for image in images:
            page, _ = deskew(image.convert("RGB"))
            layout = detect_layout(page)
            if not layout.regions:
                pages.extend(self.inner.predict([page]))
                continue
            crops: list[Image.Image] = []
            for region in layout.regions:
                # Same degenerate-region guard as the miner: an extreme aspect
                # ratio is rejected by Qwen's image preprocessor and aborts the
                # whole set ("absolute aspect ratio must be smaller than 200").
                if region.height <= 0 or region.width / region.height > 150:
                    continue
                if self.spec.line_vertical_pad_ratio > 0:
                    vpad = int(region.height * self.spec.line_vertical_pad_ratio)
                    box = (region.x0 - self.spec.line_horizontal_pad,
                           region.y0 - vpad,
                           region.x1 + self.spec.line_horizontal_pad,
                           region.y1 + vpad)
                    piece = crop(page, box, pad=0)
                else:
                    piece = crop(page, region, pad=self.spec.line_pad)
                piece, _ = ensure_min_line_height(
                    piece, min_line_height=self.spec.line_min_height,
                    max_factor=6.0)
                crops.append(piece.convert("RGB"))
            if not crops:
                pages.extend(self.inner.predict([page]))
                continue
            # Width-sorted batches waste fewer padding tokens; restore reading
            # order afterwards so the transcript is unchanged.
            indexed = sorted(enumerate(crops), key=lambda pair: pair[1].width)
            decoded = self.inner.predict([piece for _, piece in indexed])
            ordered: list[str] = [""] * len(crops)
            for (index, _), text in zip(indexed, decoded, strict=True):
                ordered[index] = text
            if self.spec.strip_loops:
                ordered = [_strip_loop(text) for text in ordered]
            pages.append("\n".join(text.strip() for text in ordered if text.strip()))
        return pages

    def close(self) -> None:
        self.inner.close()


class TesseractPredictor:
    """Classical baseline through the ``tesseract`` binary."""

    name = "tesseract"

    def __init__(self, lang: str = "urd"):
        self.lang = lang
        binary = shutil.which("tesseract")
        if binary is None:
            raise RuntimeError(
                "tesseract binary not found; install it (Debian: `apt-get install -y "
                "tesseract-ocr tesseract-ocr-urd`) or skip the baseline")
        self.binary = binary

    def predict(self, images: Sequence[Image.Image]) -> list[str]:
        texts: list[str] = []
        for image in images:
            with tempfile.NamedTemporaryFile(suffix=".png") as handle:
                image.save(handle.name)
                result = subprocess.run(  # noqa: S603 - fixed binary, list args
                    [self.binary, handle.name, "stdout", "-l", self.lang, "--psm", "6"],
                    capture_output=True, text=True, timeout=120, check=False)
            texts.append(result.stdout.strip())
        return texts

    def close(self) -> None:
        return None


def build_predictor(key: str, device: str | None = None,
                    dtype: str | None = None) -> Predictor:
    if key not in MODELS:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(sorted(MODELS))}")
    spec = MODELS[key]
    if spec.kind == "tesseract":
        return TesseractPredictor()
    predictor: Predictor = TransformerVLPredictor(spec, device=device, dtype=dtype)
    if spec.segment_lines:
        return LineSegmentedPredictor(predictor, spec)
    return predictor


def timed_predict(predictor: Predictor, images: Sequence[Image.Image]) -> tuple[list[str], float]:
    """Predict and return wall-clock seconds, so latency is reported honestly."""
    start = time.perf_counter()
    texts = predictor.predict(images)
    return texts, time.perf_counter() - start
