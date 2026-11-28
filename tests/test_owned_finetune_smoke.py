"""In-process smoke test for kaggle/owned_finetune.py: no data, no network, no GPU, no files written."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_finetune.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_finetune", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def test_smoke_one_finite_loss_and_valid_cer(capsys):
    module = _load_script()
    assert module.main(["--smoke", "--imgW", "160"]) == 0

    out = capsys.readouterr().out
    match = re.search(r"smoke loss=(\S+) cer=(\S+) steps=1 .*seconds=", out)
    assert match, out
    loss, cer = float(match.group(1)), float(match.group(2))
    assert math.isfinite(loss), loss
    assert math.isfinite(cer) and cer >= 0, cer


def test_batch_mixer_keeps_cycling_past_two_line_sources():
    """4 steps over 2-line sources: the mixer never runs dry, offsets wrap."""
    module = _load_script()
    sources = {"newspaper": [("a.jpg", "x"), ("b.jpg", "y")],
               "utrset": [("c.jpg", "z"), ("d.jpg", "w")]}
    mixer = module.BatchMixer(sources, {"newspaper": 0.5, "utrset": 0.5}, 2)
    for _ in range(4):
        keys = mixer.next_keys()
        assert len(keys) == 2, keys
        assert all(0 <= offset < len(sources[name]) for name, offset in keys), keys
