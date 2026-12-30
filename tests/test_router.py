"""Regression tests for the v0 heuristic router behind ``model="auto"``.

The expected labels are what the current rules return for these synthetic pages.
They pin behaviour rather than ideals, so a threshold change in ``router.py`` should
fail here on purpose and be reviewed.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from qalam_ocr.mcp_server import models
from qalam_ocr.mcp_server.router import DEFAULT_MODEL, LABELS, Router

SPEC = {"path": "x"}


def _page(array: np.ndarray) -> Image.Image:
    return Image.fromarray(array.astype(np.uint8), mode="L")


def _text_bands() -> np.ndarray:
    # White page with 8 dark horizontal text bands.
    arr = np.full((700, 512), 255)
    for i in range(8):
        arr[40 + i * 70:50 + i * 70, 40:472] = 0
    return arr


def _strip() -> np.ndarray:
    # 2000x100 strip with one 4-px line; ink reaches both edges.
    arr = np.full((100, 2000), 255)
    arr[47:51, :] = 0
    return arr


def _dense_dark() -> np.ndarray:
    # Dark page with 10 light bands, so ink is dense and the background is dim.
    arr = np.zeros((700, 512))
    for i in range(10):
        arr[i * 70:i * 70 + 35, :] = 255
    return arr


def _three_lines() -> np.ndarray:
    # Clean white page with three thin rules.
    arr = np.full((700, 512), 255)
    for y in (200, 350, 500):
        arr[y:y + 2, 40:472] = 0
    return arr


def _blank() -> np.ndarray:
    return np.full((700, 512), 255)


def _black() -> np.ndarray:
    # All black: the median background is 0, so no pixel differs from it and there
    # is no ink. The rules return docs here, not newsprint.
    return np.zeros((700, 512))


CASES = {
    "text_bands": (_text_bands, "docs"),
    "strip": (_strip, "handwriting"),
    "dense_dark": (_dense_dark, "newsprint"),
    "three_lines": (_three_lines, "docs"),
    "blank": (_blank, "docs"),
    "black": (_black, "docs"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_route_matches_recorded_label(name: str) -> None:
    builder, expected = CASES[name]
    assert Router().route(_page(builder())) == expected


@pytest.mark.parametrize("name", list(CASES))
def test_confidence_is_unit_interval(name: str) -> None:
    builder, _ = CASES[name]
    confidence = Router().confidence(_page(builder()))
    assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize("name", list(CASES))
def test_route_returns_known_label(name: str) -> None:
    builder, _ = CASES[name]
    assert Router().route(_page(builder())) in LABELS


@pytest.mark.parametrize(
    ("name", "installed", "expected"),
    [
        ("dense_dark", {"newsprint": SPEC}, "newsprint"),
        ("dense_dark", {"docs": SPEC}, "docs"),  # routed model missing: fall back
        ("blank", {"docs": SPEC}, "docs"),
        ("blank", {"newsprint": SPEC}, "newsprint"),  # routed model missing: fall back
        ("blank", {"newsprint": SPEC, "docs": SPEC}, "docs"),  # router choice wins
        ("strip", {"newsprint": SPEC}, "newsprint"),  # routed model missing: fall back
        ("dense_dark", {}, DEFAULT_MODEL),  # nothing installed
        ("dense_dark", {"newspaper": SPEC}, "newspaper"),  # newsprint alias
        ("blank", {"print": SPEC}, "print"),  # docs alias
        ("strip", {"handwriting": SPEC}, "handwriting"),
        ("strip", {"docs": SPEC}, "docs"),  # handwriting alias
        ("blank", {"docs": SPEC, "print": SPEC}, "docs"),  # exact match before alias
    ],
)
def test_route_available_respects_router_when_installed(
    monkeypatch: pytest.MonkeyPatch, name: str, installed: dict, expected: str,
) -> None:
    monkeypatch.setattr(models, "available", lambda: dict(installed))
    builder, _ = CASES[name]
    assert Router().route_available(_page(builder())) == expected
