"""Inference backends for the fine-tuned Urdu OCR model.

The pipeline talks to one small protocol so the same server can run on a CUDA
box (transformers), a laptop CPU (llama.cpp with the exported GGUF + mmproj), or
a hosted endpoint, without the MCP layer knowing the difference.

Phase 1 ships the protocol, a deterministic :class:`EchoBackend` for tests, and a
lazily-imported transformers backend. Model weights arrive in Phase 4; the
transformers backend therefore raises an actionable error when torch or the
checkpoint is missing rather than failing with an import traceback.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image

__all__ = [
    "OcrBackend",
    "EchoBackend",
    "TransformersBackend",
    "build_backend",
    "DEFAULT_MODEL_ID",
    "URDU_OCR_PROMPT",
]

# Placeholder until the fine-tuned checkpoint is published in Phase 4/5.
DEFAULT_MODEL_ID = os.environ.get("QALAM_MODEL_ID", "Qwen/Qwen3.5-2B")

# One instruction, used for both training and inference. Keeping the prompt fixed
# is what makes the benchmark numbers comparable across systems.
URDU_OCR_PROMPT = (
    "Transcribe all text in this image verbatim in Urdu, preserving line breaks. "
    "Output only the transcription."
)


@runtime_checkable
class OcrBackend(Protocol):
    """Minimal contract: turn images plus an instruction into transcriptions."""

    name: str

    def generate(self, images: Sequence[Image.Image], prompt: str) -> list[str]:
        """Return one transcription per image, in the same order."""
        ...

    def describe(self) -> dict[str, object]:
        """Backend/model metadata for responses and logs."""
        ...


@dataclass
class EchoBackend:
    """Deterministic backend for tests and dry runs.

    Returns the prompt-echoed marker plus image dimensions, so pipeline wiring can
    be verified without a GPU or model.
    """

    name: str = "echo"

    def generate(self, images: Sequence[Image.Image], prompt: str) -> list[str]:
        return [f"[echo {img.width}x{img.height}]" for img in images]

    def describe(self) -> dict[str, object]:
        return {"backend": self.name, "model": None, "device": None}


class BackendUnavailable(RuntimeError):
    """Raised when a backend's dependencies or weights are missing."""


class TransformersBackend:
    """Qwen-VL style inference through transformers (CUDA, MPS or CPU).

    Loads lazily on first call so importing this module never imports torch. This
    path is exercised on Kaggle in Phase 3/4; here it is only contract-tested.
    """

    name = "transformers"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        load_in_4bit: bool = False,
        max_pixels: int = 1280 * 28 * 28,
        min_pixels: int = 256 * 28 * 28,
        max_new_tokens: int = 1024,
    ) -> None:
        self.model_id = model_id
        self.device = device or os.environ.get("QALAM_DEVICE", "auto")
        self.load_in_4bit = load_in_4bit
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None
        self._torch = None

    # -- lazy loading ------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoProcessor
        except ImportError as exc:  # pragma: no cover - depends on host
            raise BackendUnavailable(
                "transformers backend needs torch + transformers; install with "
                "`pip install qalam-urdu-ocr[transformers]` or use the llamacpp backend. "
                f"(import error: {exc})"
            ) from exc

        AutoModel = None
        for candidate in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            factory = getattr(transformers, candidate, None)
            if factory is not None:
                AutoModel = factory
                break
        if AutoModel is None:  # pragma: no cover - very old transformers
            raise BackendUnavailable(
                "installed transformers has no vision-language model class; "
                "upgrade with `pip install -U transformers>=4.45`")

        kwargs: dict[str, object] = {"device_map": self.device}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)

        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_id,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )
            try:
                self._model = AutoModel.from_pretrained(
                    self.model_id, dtype="auto", **kwargs)
            except TypeError:  # older transformers spell it torch_dtype
                self._model = AutoModel.from_pretrained(
                    self.model_id, torch_dtype="auto", **kwargs)
            self._model.eval()
        except Exception as exc:  # pragma: no cover - network/weights
            raise BackendUnavailable(f"could not load {self.model_id!r}: {exc}") from exc
        self._torch = torch

    # -- inference ---------------------------------------------------------
    def generate(self, images: Sequence[Image.Image], prompt: str) -> list[str]:
        self._load()
        assert self._model is not None and self._processor is not None and self._torch is not None
        torch = self._torch
        outputs: list[str] = []
        for image in images:
            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }]
            text = self._processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            inputs = self._processor(
                text=[text], images=[image.convert("RGB")], return_tensors="pt")
            inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v
                      for k, v in inputs.items()}
            with torch.inference_mode():
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.08,
                )
            trimmed = generated[:, inputs["input_ids"].shape[1]:]
            outputs.append(self._processor.batch_decode(
                trimmed, skip_special_tokens=True)[0].strip())
        return outputs

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "model": self.model_id,
            "device": self.device,
            "load_in_4bit": self.load_in_4bit,
        }


def build_backend(kind: str | None = None, **kwargs) -> OcrBackend:
    """Construct a backend from ``QALAM_BACKEND`` or *kind*.

    Known kinds: ``echo`` (tests), ``transformers``, ``llamacpp`` (Phase 4),
    ``vllm`` (Phase 4). Unknown kinds fail loudly instead of silently falling back
    to a wrong model.
    """
    kind = (kind or os.environ.get("QALAM_BACKEND", "transformers")).lower()
    if kind == "echo":
        return EchoBackend()
    if kind == "transformers":
        return TransformersBackend(**kwargs)
    if kind in {"llamacpp", "vllm"}:
        raise BackendUnavailable(
            f"{kind} backend is not implemented yet (scheduled with model export in "
            "Phase 4). Use QALAM_BACKEND=transformers for now."
        )
    raise ValueError(f"unknown backend: {kind!r}")
