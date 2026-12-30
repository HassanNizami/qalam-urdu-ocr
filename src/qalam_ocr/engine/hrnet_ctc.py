"""Clean-room HRNet + BiLSTM + CTC line recogniser (Apache-2.0 backbone from timm).

The backbone is ``timm`` HRNet, taken from its first feature map. Its height is
average-pooled to 1, the channels are projected to 256, and a 2-layer bidirectional
LSTM runs over the width. A linear head then gives per-column CTC logits. Input is a
single-channel line image of shape ``[B, 1, 32, W]``; output is ``[B, T, C]``.

No vendor code is used here. Weights come from timm (ImageNet, Apache-2.0) only when
``pretrained=True``; the default is random init and performs no download.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import timm
import torch
from torch import nn

__all__ = ["BLANK", "build_charset", "charset_extras", "HrnetCtcRecogniser", "decode_greedy"]

BLANK = "<blank>"
PROJ_DIM = 256
LSTM_HIDDEN = 256
LSTM_LAYERS = 2


def build_charset(extra: Iterable[str] = ()) -> list[str]:
    """Return the CTC class list: blank at index 0, then space, then Urdu characters.

    Order: blank, space, every code point U+0600..U+06FF, then the extra marks
    U+200C, U+200D, U+06D4, U+061F, U+060C, U+061B and digits U+06F0..U+06F9. Several
    of the extras already sit inside U+0600..U+06FF, so they are deduplicated.
    Optional ``extra`` appends single-character classes not already present, in
    first-seen order. With no argument the frozen 260-class list is returned.
    """
    codepoints = [0x20, *range(0x0600, 0x0700), 0x200C, 0x200D, 0x06D4, 0x061F,
                  0x060C, 0x061B, *range(0x06F0, 0x06FA)]
    chars: list[str] = [BLANK]
    seen: set[int] = set()
    for cp in codepoints:
        if cp not in seen:
            seen.add(cp)
            chars.append(chr(cp))
    for ch in extra:
        if not isinstance(ch, str) or len(ch) != 1:
            raise ValueError(f"extra charset entries must be single characters, got {ch!r}")
        cp = ord(ch)
        if cp not in seen:
            seen.add(cp)
            chars.append(ch)
    return chars


def charset_extras(charset: Sequence[str]) -> list[str]:
    """Validate a checkpoint charset and return any appended extra classes.

    The charset must begin with the frozen build_charset() list; entries after it
    must be distinct single characters not already in the base list. Raises
    ValueError for a missing or reordered base, duplicates, or malformed extras.
    """
    base = build_charset()
    if list(charset[: len(base)]) != base:
        raise ValueError("checkpoint charset differs from build_charset()")
    extras = list(charset[len(base):])
    seen = set(base)
    for ch in extras:
        if not isinstance(ch, str) or len(ch) != 1 or ch in seen:
            raise ValueError(f"checkpoint charset has invalid extra entry {ch!r}")
        seen.add(ch)
    return extras


class HrnetCtcRecogniser(nn.Module):
    """HRNet feature extractor, width-wise BiLSTM, and a CTC linear head."""

    def __init__(self, num_classes: int, pretrained: bool = False,
                 backbone: str = "hrnet_w32") -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, in_chans=1,
            out_indices=(0,))
        in_ch = self.backbone.feature_info.channels()[0]
        self.pool = nn.AdaptiveAvgPool2d((1, None))
        self.proj = nn.Linear(in_ch, PROJ_DIM)
        self.rnn = nn.LSTM(PROJ_DIM, LSTM_HIDDEN, num_layers=LSTM_LAYERS,
                           bidirectional=True, batch_first=True)
        self.head = nn.Linear(2 * LSTM_HIDDEN, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)[0]                # [B, C, H', W']
        feat = self.pool(feat).squeeze(2)         # [B, C, W']
        seq = self.proj(feat.transpose(1, 2))     # [B, T, 256]
        seq, _ = self.rnn(seq)                    # [B, T, 512]
        return self.head(seq)                     # [B, T, num_classes]

    def describe(self) -> dict[str, object]:
        return {"backbone": self.backbone_name, "num_classes": self.num_classes,
                "fake_height": 1}


def decode_greedy(logits: torch.Tensor, charset: Sequence[str]) -> list[str]:
    """Greedy CTC decode: argmax per step, merge repeats, drop blank (index 0).

    Accepts ``[B, T, C]`` or a single sequence ``[T, C]``; returns one string per batch item.
    """
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    paths = logits.detach().argmax(dim=-1).cpu().tolist()
    out: list[str] = []
    for path in paths:
        chars: list[str] = []
        prev = -1
        for idx in path:
            if idx != prev and idx != 0:
                chars.append(charset[idx])
            prev = idx
        out.append("".join(chars))
    return out
