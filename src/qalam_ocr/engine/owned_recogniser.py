"""Load an owned HRNet+BiLSTM+CTC checkpoint and preprocess one text line for it.

Both functions are copies of the training-side code in kaggle/owned_pretrain.py, which is not
importable from src/. Keep them in step with that file:

* preprocess_line mirrors kaggle/owned_pretrain.preprocess (the same PIL operations in the same
  order, and the same float32 / 255 tensor).
* load_owned_checkpoint mirrors kaggle/owned_finetune.model_from_payload, which is what
  kaggle/owned_eval.py uses to load a checkpoint.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, charset_extras

__all__ = [
    "IMG_H",
    "BACKBONES",
    "DEFAULT_BACKBONE",
    "line_input_width",
    "load_owned_checkpoint",
    "preprocess_line",
]

IMG_H = 32                       # line height in pixels; kaggle/owned_pretrain.IMG_H
BACKBONES = ("hrnet_w32", "hrnet_w40", "hrnet_w48", "hrnet_w64")  # owned_pretrain.BACKBONES
DEFAULT_BACKBONE = "hrnet_w32"   # owned_pretrain.DEFAULT_BACKBONE


def preprocess_line(
    image: Image.Image, img_w: int = 800, img_h: int = IMG_H
) -> torch.Tensor:
    """Turn one text-line image into a model input of shape [1, img_h, img_w] in [0, 1].

    This mirrors kaggle/owned_pretrain.preprocess: convert to L, mirror horizontally, resize to
    height img_h keeping the aspect ratio (bicubic), then paste left-aligned onto a white
    canvas of width img_w. Kaggle returns None for a line wider than img_w; here such a line
    is first shrunk to img_w, as kaggle/owned_eval.fit_line does, so it is never dropped.
    """
    if img_w < 1:
        raise ValueError("img_w must be >= 1")
    if img_h < 1:
        raise ValueError("img_h must be >= 1")
    w, h = image.size
    if h < 1 or w < 1:
        raise ValueError(f"empty line image of size {image.size}")
    if round(img_h * w / h) > img_w:
        image = image.resize((max(1, int(img_w * h / img_h)), h), Image.Resampling.BICUBIC)
    gray = image.convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = gray.size
    new_w = max(1, round(img_h * w / h))
    gray = gray.resize((new_w, img_h), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (img_w, img_h), 255)
    canvas.paste(gray, (0, 0))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0)


def line_input_width(
    image: Image.Image,
    img_h: int = IMG_H,
    min_w: int = 160,
    max_w: int = 800,
    step: int = 32,
) -> int:
    """Choose a model input width for one line: rounded up to ``step``, capped at max_w."""
    if img_h < 1:
        raise ValueError("img_h must be >= 1")
    if min_w < 1 or max_w < 1:
        raise ValueError("min_w and max_w must be >= 1")
    if step < 1:
        raise ValueError("step must be >= 1")
    if min_w > max_w:
        raise ValueError("min_w must be <= max_w")
    if max_w % step != 0:
        raise ValueError("max_w must be a multiple of step")
    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError(f"empty line image of size {image.size}")
    content = max(1, round(img_h * w / h))
    width = max(math.ceil(min_w / step) * step, math.ceil(content / step) * step)
    return max_w if width > max_w else width


def load_owned_checkpoint(path: str | Path, device: torch.device | str
                          ) -> tuple[nn.Module, list[str]]:
    """Load a torch.save payload {model, charset, backbone, ...} as an eval-mode recogniser.

    Raises ValueError if the charset is not build_charset() plus valid appended extras,
    or the backbone is unknown. Weights are loaded with weights_only=True, so the file
    can hold only tensors and plain data.
    """
    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    charset = list(payload["charset"])
    charset_extras(charset)
    backbone = payload.get("backbone", DEFAULT_BACKBONE)
    if backbone not in BACKBONES:
        raise ValueError(f"checkpoint backbone {backbone!r} is not one of {BACKBONES}")
    model = HrnetCtcRecogniser(len(charset), pretrained=False, backbone=backbone)
    model.load_state_dict(payload["model"])
    img_h = int(payload.get("img_h", IMG_H))
    img_w = int(payload.get("img_w", 0))
    if img_h < 1:
        raise ValueError(f"checkpoint img_h must be >= 1, got {img_h}")
    if img_w < 0:
        raise ValueError(f"checkpoint img_w must be >= 0, got {img_w}")
    model.img_h = img_h
    model.img_w = img_w
    model = model.to(device)
    model.eval()
    return model, charset
