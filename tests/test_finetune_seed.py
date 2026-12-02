"""--seed for kaggle/owned_finetune.py: parsed, applied to module SEED in main, default unchanged."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_finetune.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_finetune", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _run_main_without_smoke(module, monkeypatch, argv):
    """Run main's seed handling only: the smoke body is stubbed, no model is built."""
    monkeypatch.setattr(module, "run_smoke", lambda img_w: None)
    assert module.main(["--smoke", *argv]) == 0


def test_parse_seed_7():
    module = _load_script()
    assert module.parse_args(["--seed", "7"]).seed == 7


def test_seed_default_is_module_seed_when_omitted(monkeypatch):
    module = _load_script()
    assert module.SEED == 0
    assert module.parse_args([]).seed == 0
    _run_main_without_smoke(module, monkeypatch, [])
    assert module.SEED == 0


def test_main_with_seed_7_sets_module_seed(monkeypatch):
    module = _load_script()
    _run_main_without_smoke(module, monkeypatch, ["--seed", "7"])
    assert module.SEED == 7


def test_different_seeds_give_different_random_sequences(monkeypatch):
    seven = _load_script()
    _run_main_without_smoke(seven, monkeypatch, ["--seed", "7"])
    zero = _load_script()
    _run_main_without_smoke(zero, monkeypatch, [])
    rng_seven = random.Random(seven.SEED)
    rng_zero = random.Random(zero.SEED)
    assert [rng_seven.random() for _ in range(5)] != [rng_zero.random() for _ in range(5)]
