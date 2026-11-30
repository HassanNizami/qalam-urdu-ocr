"""kaggle/baseline_eval.py EasyOCR input: RGB arrays, paragraph off by default. No network, no models."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "baseline_eval.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("baseline_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _palette_png(path: Path) -> Path:
    img = Image.new("P", (9, 4), 2)
    img.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255] + [0] * (768 - 9))
    img.save(path)
    return path


def _bilevel_png(path: Path) -> Path:
    Image.new("1", (7, 5), 1).save(path)
    return path


def test_load_rgb_array_palette_png(tmp_path):
    module = _load_script()
    arr = module.load_rgb_array(_palette_png(tmp_path / "palette.png"))
    assert arr.dtype == np.uint8
    assert arr.shape == (4, 9, 3)  # (height, width, channels): size unchanged


def test_load_rgb_array_1bit_png(tmp_path):
    module = _load_script()
    arr = module.load_rgb_array(_bilevel_png(tmp_path / "bilevel.png"))
    assert arr.dtype == np.uint8
    assert arr.shape == (5, 7, 3)
    assert arr.max() == 255  # bit 1 becomes white in RGB


def test_cli_easyocr_paragraph_flag_defaults_off(tmp_path, monkeypatch):
    module = _load_script()
    image = tmp_path / "line.png"
    Image.new("RGB", (6, 3), (255, 255, 255)).save(image)
    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text(json.dumps({"image": str(image), "text": "x"}) + "\n", encoding="utf-8")

    seen: list[bool] = []

    def fake_loader(threads, paragraph=False):
        seen.append(paragraph)
        return lambda path: ""

    monkeypatch.setattr(module, "_load_easyocr", fake_loader)
    for extra, expected in (([], False), (["--easyocr-paragraph"], True)):
        argv = ["baseline_eval.py", "--engine", "easyocr", "--jsonl", str(jsonl),
                "--out", str(tmp_path / "out.json"), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        assert module.main() == 0
        assert seen[-1] is expected


def test_easyocr_reader_gets_array_not_path(tmp_path, monkeypatch):
    module = _load_script()
    image = _palette_png(tmp_path / "palette.png")

    calls: list[dict] = []

    class FakeReader:
        def __init__(self, *args, **kwargs):
            pass

        def readtext(self, image, **kwargs):
            calls.append({"image": image, **kwargs})
            return ["a", "b"]

    fake_easyocr = types.ModuleType("easyocr")
    fake_easyocr.Reader = FakeReader
    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "easyocr", fake_easyocr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    run = module._load_easyocr(1)
    assert run(str(image)) == "a b"
    assert isinstance(calls[0]["image"], np.ndarray)
    assert calls[0]["image"].dtype == np.uint8
    assert calls[0]["paragraph"] is False
    assert calls[0]["detail"] == 0
