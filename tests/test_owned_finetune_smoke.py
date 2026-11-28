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
