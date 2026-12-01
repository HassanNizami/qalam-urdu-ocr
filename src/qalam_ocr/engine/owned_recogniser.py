"""Load an owned HRNet+BiLSTM+CTC checkpoint and preprocess one text line for it.

Both functions are copies of the training-side code in kaggle/owned_pretrain.py, which is not
importable from src/. Keep them in step with that file:

* preprocess_line mirrors kaggle/owned_pretrain.preprocess (the same PIL operations in the same
  order, and the same float32 / 255 tensor).
* load_owned_checkpoint mirrors kaggle/owned_finetune.model_from_payload, which is what
  kaggle/owned_eval.py uses to load a checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset

__all__ = ["IMG_H", "BACKBONES", "DEFAULT_BACKBONE", "load_owned_checkpoint", "preprocess_line"]

IMG_H = 32                       # line height in pixels; kaggle/owned_pretrain.IMG_H
BACKBONES = ("hrnet_w32", "hrnet_w40", "hrnet_w48", "hrnet_w64")  # owned_pretrain.BACKBONES
DEFAULT_BACKBONE = "hrnet_w32"   # owned_pretrain.DEFAULT_BACKBONE


def preprocess_line(image: Image.Image, img_w: int = 800) -> torch.Tensor:
    """Turn one text-line image into a model input of shape [1, IMG_H, img_w] in [0, 1].

    This mirrors kaggle/owned_pretrain.preprocess: convert to L, mirror horizontally, resize to
    height IMG_H keeping the aspect ratio (bicubic), then paste left-aligned onto a white
    canvas of width img_w. Kaggle returns None for a line wider than img_w; here such a line
    is first shrunk to img_w, as kaggle/owned_eval.fit_line does, so it is never dropped.
    """
    if img_w < 1:
        raise ValueError("img_w must be >= 1")
    w, h = image.size
    if h < 1 or w < 1:
        raise ValueError(f"empty line image of size {image.size}")
    if round(IMG_H * w / h) > img_w:
        image = image.resize((max(1, int(img_w * h / IMG_H)), h), Image.Resampling.BICUBIC)
    gray = image.convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = gray.size
    new_w = max(1, round(IMG_H * w / h))
    gray = gray.resize((new_w, IMG_H), Image.Resampling.BICUBIC)
    canvas = Image.new("L", (img_w, IMG_H), 255)
    canvas.paste(gray, (0, 0))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).unsqueeze(0)


def load_owned_checkpoint(path: str | Path, device: torch.device | str
                          ) -> tuple[nn.Module, list[str]]:
    """Load a torch.save payload {model, charset, backbone, ...} as an eval-mode recogniser.

    Raises ValueError if the charset differs from build_charset(), or the backbone is unknown.
    Weights are loaded with weights_only=True, so the file can hold only tensors and plain data.
    """
    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    charset = list(payload["charset"])
    if charset != build_charset():
        raise ValueError("checkpoint charset differs from build_charset()")
    backbone = payload.get("backbone", DEFAULT_BACKBONE)
    if backbone not in BACKBONES:
        raise ValueError(f"checkpoint backbone {backbone!r} is not one of {BACKBONES}")
    model = HrnetCtcRecogniser(len(charset), pretrained=False, backbone=backbone)
    model.load_state_dict(payload["model"])
    model = model.to(device)
    model.eval()
    return model, charset
