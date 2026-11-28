"""In-process smoke test for kaggle/owned_pretrain.py: no network, no GPU, no files written."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_pretrain.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_pretrain", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def test_smoke_two_finite_losses_and_one_decode(monkeypatch, capsys):
    module = _load_script()
    # Random images come from torch.rand; seed it so the test is deterministic and offline.
    real_rand = torch.rand
    generator = torch.Generator().manual_seed(0)

    def seeded_rand(*size, **kwargs):
        kwargs.setdefault("generator", generator)
        return real_rand(*size, **kwargs)

    monkeypatch.setattr(torch, "rand", seeded_rand)
    assert module.main(["--smoke", "--imgW", "160"]) == 0

    out = capsys.readouterr().out
    match = re.search(r"smoke losses=\[([^,]+), ([^\]]+)\] decoded=('.*?'|\".*?\")", out)
    assert match, out
    losses = [float(match.group(1)), float(match.group(2))]
    assert all(math.isfinite(x) for x in losses), losses
    assert isinstance(match.group(3), str)


def test_train_runs_past_one_pass_of_the_stream(monkeypatch):
    """4 steps over a fake stream that holds only 2 batches: no StopIteration, pass rebuilt."""
    module = _load_script()
    charset = module.build_charset()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    text = "".join(charset[1:4])
    image = Image.new("L", (100, 40), color=255)
    one_pass = [module.make_sample(image, text, 160, index) for _ in range(4)]  # 2 batches of 2
    assert all(one_pass)
    passes: list[int] = []
    messages: list[str] = []

    def fake_train_samples(args, index):
        passes.append(1)
        return iter(one_pass)

    monkeypatch.setattr(module, "load_validation", lambda args, index: one_pass[:1])
    monkeypatch.setattr(module, "train_samples", fake_train_samples)
    monkeypatch.setattr(module, "save_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(module, "log", lambda path, message: messages.append(message))
    args = module.parse_args(["--steps", "4", "--batch", "2", "--imgW", "160", "--device", "cpu"])
    module.train(args)
    assert any(m.startswith("done steps=4") for m in messages), messages
    assert len(passes) >= 2, passes


def test_cycling_batches_rejects_an_empty_source():
    module = _load_script()
    with pytest.raises(RuntimeError):
        next(module.cycling_batches(lambda: iter([])))
