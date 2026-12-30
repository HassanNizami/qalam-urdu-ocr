"""Backend adapter for Qalam's owned HRNet+BiLSTM+CTC clean-room checkpoint.

The page pipeline passes image crops (lines) to a backend. This adapter loads an
owned ``torch.save`` checkpoint lazily, preprocesses each crop with the exact
line pipeline used for r4 training (height 32, horizontally mirrored, left-padded
to ``img_w``), runs greedy CTC decoding, and reports an optional raw confidence.

Environment:
  QALAM_MODEL_ID / QALAM_MODEL_OWNED  checkpoint path (when not passed in)
  QALAM_DEVICE                        auto (default), cpu, cuda, ...
  QALAM_OWNED_IMGW                    minimum input width, default 160 (r4 training)
  QALAM_OWNED_MAXW                    maximum adaptive input width, default 800
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from .backend import BackendUnavailable

__all__ = ["OwnedBackend"]

_BATCH = 8
_MIN_CONFIDENCE = 1e-6


def _clamp_confidence(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return _MIN_CONFIDENCE
    return 1.0 if value >= 1.0 else value


class OwnedBackend:
    """OcrBackend for an owned HRNet+BiLSTM+CTC line checkpoint."""

    name = "owned"

    def __init__(
        self,
        model_id: str = "",
        device: str | None = None,
        img_w: int | None = None,
        max_w: int | None = None,
    ) -> None:
        self.model_id = str(
            model_id or os.environ.get("QALAM_MODEL_ID")
            or os.environ.get("QALAM_MODEL_OWNED", "")
        ).strip()
        self.device = device or os.environ.get("QALAM_DEVICE", "auto")
        if img_w is not None:
            raw_width = img_w
            self._img_w_explicit = True
        elif "QALAM_OWNED_IMGW" in os.environ:
            raw_width = os.environ["QALAM_OWNED_IMGW"]
            self._img_w_explicit = True
        else:
            raw_width = "160"
            self._img_w_explicit = False
        self.img_w = int(raw_width)
        raw_max = max_w if max_w is not None else os.environ.get("QALAM_OWNED_MAXW", "800")
        self.max_w = int(raw_max)
        if self.img_w < 1:
            raise ValueError("img_w must be >= 1")
        if self.max_w < 1:
            raise ValueError("max_w must be >= 1")
        if self.max_w % 32 != 0:
            raise ValueError("max_w must be a multiple of 32")
        if self.max_w < self.img_w:
            raise ValueError("max_w must be >= img_w")
        self._model = None
        self._charset: list[str] | None = None
        self._torch = None
        self._preprocess = None
        self._decode = None
        self._line_width = None
        self._device = None

    # -- lazy loading ------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_id:
            raise BackendUnavailable(
                "owned backend needs a checkpoint path: set QALAM_MODEL_DOCS "
                "(for model='docs') or QALAM_MODEL_ID / QALAM_MODEL_OWNED")
        path = Path(self.model_id).expanduser()
        if not path.is_file():
            raise BackendUnavailable(f"owned checkpoint not found at {path}")
        try:
            import torch

            from .hrnet_ctc import decode_greedy
            from .owned_recogniser import (
                line_input_width,
                load_owned_checkpoint,
                preprocess_line,
            )
        except ImportError as exc:
            raise BackendUnavailable(
                "owned backend needs torch + timm; install the model extra "
                f"({exc})") from exc
        if self.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.device)
        try:
            model, charset = load_owned_checkpoint(path, device)
        except Exception as exc:
            raise BackendUnavailable(
                f"could not load owned checkpoint {path}: {exc}") from exc
        if not self._img_w_explicit and getattr(model, "img_w", 0) > 0:
            self.img_w = min(int(model.img_w), self.max_w)
        self._torch = torch
        self._model = model
        self._charset = charset
        self._device = device
        self._preprocess = preprocess_line
        self._decode = decode_greedy
        self._line_width = line_input_width

    # -- inference ---------------------------------------------------------
    def _run(
        self, images: Sequence[Image.Image], want_scores: bool
    ) -> list[tuple[str, float | None]]:
        self._load()
        torch = self._torch
        assert torch is not None and self._model is not None
        assert self._charset is not None and self._preprocess is not None
        assert self._decode is not None and self._device is not None
        assert self._line_width is not None
        img_h = int(self._model.img_h)
        outputs: list[tuple[str, float | None]] = []
        items = list(images)
        for start in range(0, len(items), _BATCH):
            chunk = items[start:start + _BATCH]
            batch_width = max(
                self._line_width(
                    image, img_h=img_h, min_w=self.img_w, max_w=self.max_w
                )
                for image in chunk
            )
            batch = torch.stack(
                [self._preprocess(image, batch_width, img_h=img_h) for image in chunk]
            ).to(self._device)
            with torch.inference_mode():
                logits = self._model(batch).float()
            texts = self._decode(logits, self._charset)
            if want_scores:
                log_probs = logits.log_softmax(-1)
                frame_lp = log_probs.max(dim=-1).values.mean(dim=-1)
                scores = [_clamp_confidence(math.exp(float(value)))
                          for value in frame_lp]
                outputs.extend(zip(texts, scores, strict=True))
            else:
                outputs.extend((text, None) for text in texts)
        return outputs

    def generate(self, images: Sequence[Image.Image], prompt: str) -> list[str]:
        return [text for text, _ in self._run(images, want_scores=False)]

    def generate_scored(
        self, images: Sequence[Image.Image], prompt: str
    ) -> list[tuple[str, float]]:
        """Greedy decode plus a raw geometric-mean max-probability score in (0, 1].

        The score is uncalibrated and lives only as a relative signal; calibrate
        it before using it as an abstention threshold.
        """
        return [(text, float(score if score is not None else _MIN_CONFIDENCE))
                for text, score in self._run(images, want_scores=True)]

    def describe(self) -> dict[str, object]:
        return {
            "backend": "owned-hrnet-ctc",
            "model": self.model_id or None,
            "device": self.device,
            "img_w": self.img_w,
            "max_w": self.max_w,
            "img_h": getattr(self._model, "img_h", None) if self._model else None,
            "charset_classes": len(self._charset) if self._charset else None,
        }
