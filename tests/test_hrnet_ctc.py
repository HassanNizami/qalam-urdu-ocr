"""HRNet+BiLSTM+CTC recogniser: shapes, greedy CTC decode, charset. CPU only, no weights."""

from __future__ import annotations

import pytest
import torch

from qalam_ocr.engine.hrnet_ctc import (
    BLANK,
    HrnetCtcRecogniser,
    build_charset,
    charset_extras,
    decode_greedy,
)


def _model() -> tuple[HrnetCtcRecogniser, list[str]]:
    charset = build_charset()
    torch.manual_seed(0)
    model = HrnetCtcRecogniser(len(charset), pretrained=False).eval()
    return model, charset


def test_forward_800_shape_and_T():
    model, charset = _model()
    with torch.no_grad():
        out = model(torch.zeros(1, 1, 32, 800))
    assert out.dim() == 3
    assert out.shape[0] == 1
    assert out.shape[2] == len(charset)
    assert out.shape[1] > 100


def test_forward_320_scales_with_width():
    model, _ = _model()
    with torch.no_grad():
        t800 = model(torch.zeros(1, 1, 32, 800)).shape[1]
        t320 = model(torch.zeros(1, 1, 32, 320)).shape[1]
    assert abs(t320 - t800 * 320 / 800) <= 2


def test_decode_greedy_collapses_repeats_and_drops_blank():
    charset = build_charset()
    a = charset.index("\u0627")  # alef
    b = charset.index("\u0628")  # beh
    # Path: blank, a, a, blank, a, b, b, blank -> "a a b" (blank separates the a-runs).
    path = [0, a, a, 0, a, b, b, 0]
    logits = torch.full((1, len(path), len(charset)), -10.0)
    for t, idx in enumerate(path):
        logits[0, t, idx] = 10.0
    assert decode_greedy(logits, charset) == ["\u0627\u0627\u0628"]


def test_build_charset_deterministic_and_well_formed():
    first = build_charset()
    assert first == build_charset()
    assert first[0] == BLANK
    assert first[1] == " "
    assert len(first) == len(set(first))
    for cp in (0x200C, 0x200D, 0x06D4, 0x061F, 0x060C, 0x061B, 0x06F0, 0x06F9):
        assert chr(cp) in first


def test_build_charset_extra_appends_unique_single_chars():
    base = build_charset()
    assert len(base) == 260
    extended = build_charset(["1", "\u0627", "1", "("])
    assert extended[:len(base)] == base
    assert extended[len(base):] == ["1", "("]
    assert len(extended) == len(set(extended))
    with pytest.raises(ValueError, match="single characters"):
        build_charset(["12"])


def test_charset_extras_validates_base_and_extras():
    base = build_charset()
    assert charset_extras(base) == []
    assert charset_extras(base + ["1", "A"]) == ["1", "A"]
    for bad in (
        base[:-1],
        base[:-1] + ["x"],
        base + ["\u0627"],
        base + ["1", "1"],
        base + [""],
        base + ["<blank>"],
    ):
        with pytest.raises(ValueError):
            charset_extras(bad)
