"""In-process smoke test for kaggle/owned_pretrain.py: no network, no GPU, no files written."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import torch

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
