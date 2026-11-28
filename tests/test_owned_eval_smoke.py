"""In-process smoke test for kaggle/owned_eval.py: no data, no network, no GPU, no files written."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_eval.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def test_smoke_decode_and_score_are_valid(capsys):
    module = _load_script()
    assert module.main(["--smoke"]) == 0

    out = capsys.readouterr().out
    match = re.search(r"smoke blocks=3 lines=8 macro_cer=(\S+) macro_wer=(\S+) "
                      r"len_ratio=(\S+) seconds=", out)
    assert match, out
    cer, wer, ratio = (float(g) for g in match.groups())
    assert all(math.isfinite(x) and x >= 0 for x in (cer, wer, ratio)), (cer, wer, ratio)
