"""Segmentation helpers for kaggle/owned_eval.py --segment: no model, no decode, no network, CPU only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_eval.py"
BAND_TOPS = (40, 170, 300)
BAND_HEIGHT = 30


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _synthetic_page() -> Image.Image:
    """White 800x400 page with three solid dark bands, text-like in size, separated by gaps."""
    page = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(page)
    for top in BAND_TOPS:
        draw.rectangle((100, top, 700, top + BAND_HEIGHT - 1), fill=(0, 0, 0))
    return page


def test_segment_lines_are_bands_in_top_to_bottom_order():
    module = _load_script()
    page = _synthetic_page()

    regions = module.segment_regions(page)
    tops = [region.y0 for region in regions]
    assert len(regions) >= 2, tops
    assert tops == sorted(tops), tops

    lines = module.segment_lines(page)
    assert len(lines) == len(regions)
    assert len(lines) >= 2
    for image in lines:
        assert image.height < page.height
        assert image.convert("L").getextrema()[0] < 128  # each crop holds a dark band


def test_join_segments_normalises_whitespace_and_skips_empty_lines():
    module = _load_script()
    assert module.join_segments(["  a  b ", "", "   ", "c\td"]) == "a b c d"


def test_segment_flag_defaults_off():
    module = _load_script()
    assert module.parse_args([]).segment is False
    assert module.parse_args(["--segment"]).segment is True


def test_no_segment_flag_defaults_off():
    module = _load_script()
    assert module.parse_args([]).no_segment is False
    assert module.parse_args(["--no-segment"]).no_segment is True


def test_block_line_images_no_segment_is_the_whole_page():
    module = _load_script()
    page = _synthetic_page()

    images = module.block_line_images(page, no_segment=True)
    assert len(images) == 1
    assert images[0] is page


def test_block_line_images_segmented_yields_several_lines():
    module = _load_script()
    page = _synthetic_page()

    images = module.block_line_images(page, no_segment=False)
    assert len(images) > 1
    assert images == module.segment_lines(page)


def test_cli_rejects_segment_with_no_segment(capsys):
    module = _load_script()
    with pytest.raises(SystemExit) as raised:
        module.main(["--checkpoint", "unused.pt", "--segment", "--no-segment"])
    assert raised.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err
