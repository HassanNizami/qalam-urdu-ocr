"""window_gain and the finetune argv of the pro-news kernel: no network, no torch."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "kaggle-push" / "pro-news" / "run.py"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def kernel(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.delenv("QALAM_STEPS", raising=False)
    return _load("pro_news_run_default")


def _history(cers: list[float]) -> list[tuple[int, float]]:
    return [(500 * (index + 1), cer) for index, cer in enumerate(cers)]


def test_window_gain_sees_a_clear_improvement(kernel: ModuleType) -> None:
    history = _history([40.0, 38.0, 36.0, 34.0, 32.0, 30.0, 28.0,
                        26.0, 24.0, 22.0, 20.0, 18.0, 16.0])
    assert kernel.window_gain(history) > 0.3


def test_window_gain_is_small_when_the_curve_is_flat(kernel: ModuleType) -> None:
    gain = kernel.window_gain(_history([25.0] * 13))
    assert gain is not None and gain < 0.3


def test_window_gain_needs_two_full_windows(kernel: ModuleType) -> None:
    assert kernel.window_gain(_history([40.0, 39.0, 38.0])) is None
    assert kernel.window_gain(_history([40.0, 39.0, 38.0, 37.0, 36.0])) is None


def test_steps_defaults_to_36000_and_keeps_the_argv(kernel: ModuleType) -> None:
    assert kernel.STEPS == 36000
    assert kernel.WINDOW_STEPS == 1500
    cmd = kernel.finetune_cmd(Path("/k/ckpt.pt"), Path("/k/train.jsonl"),
                              Path("/k/dev.jsonl"), Path("/k/out.pt"), 7)
    assert cmd == [
        sys.executable, "kaggle/owned_finetune.py",
        "--init", "/k/ckpt.pt",
        "--backbone", "hrnet_w48",
        "--pool-jsonl", "/k/train.jsonl",
        "--val-jsonl", "/k/dev.jsonl",
        "--val-every", "500",
        "--steps", "36000",
        "--seed", "7",
        "--batch", "8",
        "--lr", "3e-5",
        "--max-hours", "3.0",
        "--save-every", "3000",
        "--out", "/k/out.pt",
        "--device", "cuda",
    ]


def test_qalam_steps_overrides_the_step_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QALAM_STEPS", "30000")
    kernel = _load("pro_news_run_30000")
    assert kernel.STEPS == 30000
    cmd = kernel.finetune_cmd(Path("/k/ckpt.pt"), Path("/k/train.jsonl"),
                              Path("/k/dev.jsonl"), Path("/k/out.pt"), 13)
    assert cmd[cmd.index("--steps") + 1] == "30000"
    assert cmd[cmd.index("--seed") + 1] == "13"
