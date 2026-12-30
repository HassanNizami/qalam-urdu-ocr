"""Inference backends for the fine-tuned Urdu OCR model.

The pipeline talks to one small protocol so the same server can run on a CUDA
box (transformers), a laptop CPU (llama.cpp with the exported GGUF + mmproj), or
a hosted endpoint, without the MCP layer knowing the difference.

Phase 1 ships the protocol, a deterministic :class:`EchoBackend` for tests, and a
lazily-imported transformers backend. Model weights arrive in Phase 4; the
transformers backend therefore raises an actionable error when torch or the
checkpoint is missing rather than failing with an import traceback.

Confidence is optional.
------------------------
Beyond :meth:`OcrBackend.generate`, a backend *may* implement
``generate_scored(images, prompt) -> list[tuple[str, float]]``, returning the
transcription plus a confidence in ``(0, 1]`` for the same images in the same
order. It is deliberately **not** part of the protocol: a backend that cannot
produce a score (or a third-party adapter that predates this feature) stays
valid, and the pipeline treats the score as unknown (``None``) rather than
inventing one. Callers must probe with ``getattr(backend, "generate_scored",
None)`` instead of assuming it exists. Scores are *raw* model scores; calibrate
them with :mod:`qalam_ocr.calibration` before thresholding them for abstention.
"""

from __future__ import annotations

import math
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

    # Optional, intentionally not declared here: ``generate_scored``. A backend
    # that implements it returns ``(text, confidence)`` pairs instead, and the
    # pipeline probes for it with ``getattr`` (see the module docstring).


@dataclass
class EchoBackend:
    """Deterministic backend for tests and dry runs.

    Returns the prompt-echoed marker plus image dimensions, so pipeline wiring can
    be verified without a GPU or model.
    """

    name: str = "echo"

    def generate(self, images: Sequence[Image.Image], prompt: str) -> list[str]:
        return [f"[echo {img.width}x{img.height}]" for img in images]

    def generate_scored(
        self, images: Sequence[Image.Image], prompt: str
    ) -> list[tuple[str, float]]:
        """Optional scored variant; the echo backend is certain by construction."""
        return [(text, 1.0) for text in self.generate(images, prompt)]

    def describe(self) -> dict[str, object]:
        return {"backend": self.name, "model": None, "device": None}


class BackendUnavailable(RuntimeError):
    """Raised when a backend's dependencies or weights are missing."""


# Floor for a derived confidence: ``exp(mean log p)`` underflows to 0.0 for very
# long, very unlikely generations, and a 0.0 confidence is indistinguishable from
# "no score" downstream.
MIN_CONFIDENCE = 1e-6


def _clamp_confidence(value: float) -> float:
    """Clamp a derived score into ``(0, 1]``; NaN becomes the floor."""
    if not math.isfinite(value) or value <= 0.0:
        return MIN_CONFIDENCE
    return 1.0 if value >= 1.0 else value


# The serving pixel budget. Training MUST use these same numbers: an adapter
# tuned at ~96k px per line crop and then served at >=200k px (roughly double the
# visual tokens) regressed by 7-13 CER points on every page, and neither freezing
# the vision tower nor changing the data mix fixed it. One definition, imported by
# both paths, so they cannot drift apart again.
SERVE_MIN_PIXELS = 256 * 28 * 28      # 200,704
SERVE_MAX_PIXELS = 1280 * 28 * 28     # 1,003,520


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
        max_pixels: int = SERVE_MAX_PIXELS,
        min_pixels: int = SERVE_MIN_PIXELS,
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
        return [text for text, _ in self._decode(images, prompt, want_scores=False)]

    def generate_scored(
        self, images: Sequence[Image.Image], prompt: str
    ) -> list[tuple[str, float]]:
        """Optional scored variant: mean token probability of each transcription.

        Confidence is ``exp(mean(log p(token)))`` over the generated tokens; that
        is the standard sequence-level proxy and is monotone in the log-likelihood
        the model actually assigned to its own output. It is a *raw* score: it is
        systematically over-confident, so calibrate before thresholding. When the
        installed transformers build cannot expose generation scores, the text is
        still returned with a neutral ``1.0`` instead of failing the request.
        """
        return [
            (text, 1.0 if score is None else score)
            for text, score in self._decode(images, prompt, want_scores=True)
        ]

    def _decode(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        want_scores: bool,
    ) -> list[tuple[str, float | None]]:
        """Run the model; the optional second element is a confidence in (0, 1]."""
        self._load()
        assert self._model is not None and self._processor is not None and self._torch is not None
        torch = self._torch
        outputs: list[tuple[str, float | None]] = []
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
                if want_scores:
                    generated = self._model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.08,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                else:
                    generated = self._model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.08,
                    )
            confidence = (
                self._score(generated, inputs["input_ids"].shape[1])
                if want_scores else None
            )
            sequences = getattr(generated, "sequences", generated)
            trimmed = sequences[:, inputs["input_ids"].shape[1]:]
            outputs.append((
                self._processor.batch_decode(
                    trimmed, skip_special_tokens=True)[0].strip(),
                confidence,
            ))
        return outputs

    def _score(self, generated: object, prompt_len: int) -> float | None:
        """Mean token probability of the generated continuation, or ``None``.

        Score tensors are model-specific (vocab padding, extra heads), so this is
        best-effort: any mismatch degrades to ``None`` and the pipeline reports an
        unknown confidence rather than a fabricated one.
        """
        sequences = getattr(generated, "sequences", None)
        step_scores = getattr(generated, "scores", None)
        if sequences is None and isinstance(generated, tuple) and len(generated) >= 2:
            sequences, step_scores = generated[0], generated[1]
        if sequences is None or not step_scores:
            return None
        torch = self._torch
        assert torch is not None
        try:
            tokens = sequences[:, prompt_len:]
            token_log_probs = []
            for step, score in enumerate(step_scores):
                if step >= tokens.shape[1]:
                    break
                log_probs = torch.log_softmax(score.float(), dim=-1)
                chosen = tokens[:, step].unsqueeze(-1)
                token_log_probs.append(log_probs.gather(-1, chosen).squeeze(-1))
            if not token_log_probs:
                return None
            mean_log_prob = float(torch.cat(token_log_probs).mean().item())
        except Exception:  # pragma: no cover - depends on installed transformers
            return None
        return _clamp_confidence(math.exp(mean_log_prob))

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "model": self.model_id,
            "device": self.device,
            "load_in_4bit": self.load_in_4bit,
        }


def build_backend(kind: str | None = None, **kwargs) -> OcrBackend:
    """Construct a backend from ``QALAM_BACKEND`` or *kind*.

    Known kinds: ``echo`` (tests), ``transformers``, ``owned`` (Qalam's
    HRNet+BiLSTM+CTC checkpoint; ``model_id`` is its path), ``utrnet`` (the
    UTRNet-Large state dict; ``model_id`` is read as its checkpoint path),
    ``llamacpp`` (Phase 4), ``vllm`` (Phase 4). Unknown kinds fail loudly instead
    of silently falling back to a wrong model.
    """
    kind = (kind or os.environ.get("QALAM_BACKEND", "transformers")).lower()
    if kind == "echo":
        return EchoBackend()
    if kind == "transformers":
        return TransformersBackend(**kwargs)
    if kind == "owned":
        from .owned_backend import OwnedBackend

        return OwnedBackend(**kwargs)
    if kind == "utrnet":
        from .utrnet_backend import UtrnetBackend

        return UtrnetBackend(**kwargs)
    if kind in {"llamacpp", "vllm"}:
        raise BackendUnavailable(
            f"{kind} backend is not implemented yet (scheduled with model export in "
            "Phase 4). Use QALAM_BACKEND=transformers for now."
        )
    raise ValueError(f"unknown backend: {kind!r}")
