"""save_resume / load_resume round trip for kaggle/owned_finetune.py: tiny model, no network, no training loop."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "owned_finetune.py"
CHARSET = ["<blank>", "a", "b"]


def _load_script():
    spec = importlib.util.spec_from_file_location("owned_finetune", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _trained_pair():
    """Linear model with AdamW + LambdaLR, stepped twice so the optimiser has state."""
    torch.manual_seed(0)
    model = nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (s + 1))
    x = torch.ones(1, 2)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        model(x).sum().backward()
        opt.step()
        sched.step()
    return model, opt, sched


def test_resume_round_trip_restores_step_best_model_and_optimizer(tmp_path):
    module = _load_script()
    model, opt, sched = _trained_pair()
    saved_weights = {k: v.clone() for k, v in model.state_dict().items()}
    saved_exp_avg = opt.state_dict()["state"][0]["exp_avg"].clone()
    path = tmp_path / "owned_finetune.pt.last.pt"

    module.save_resume(path, model, CHARSET, 2, 0.25, 1, opt, sched)

    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)
    assert not torch.equal(model.weight, saved_weights["weight"])

    loaded = module.load_resume(path)
    assert loaded["step"] == 2
    assert loaded["best"] == 0.25
    assert loaded["best_step"] == 1
    assert loaded["charset"] == CHARSET

    restored = nn.Linear(2, 2)
    restored.load_state_dict(loaded["model"])
    for key, value in saved_weights.items():
        assert torch.equal(restored.state_dict()[key], value), key

    fresh_opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    fresh_opt.load_state_dict(loaded["optimizer"])
    assert torch.equal(fresh_opt.state_dict()["state"][0]["exp_avg"], saved_exp_avg)
    opt.load_state_dict(loaded["optimizer"])

    fresh_sched = torch.optim.lr_scheduler.LambdaLR(fresh_opt, lambda s: 1.0 / (s + 1))
    fresh_sched.load_state_dict(loaded["scheduler"])
    assert fresh_sched.last_epoch == 2


def test_save_resume_leaves_no_tmp_file_behind(tmp_path):
    module = _load_script()
    model, opt, sched = _trained_pair()
    path = tmp_path / "run.pt.last.pt"

    module.save_resume(path, model, CHARSET, 2, 0.5, 2, opt, sched)

    assert path.is_file()
    assert not list(tmp_path.glob("*.tmp"))


def test_load_resume_refuses_payload_without_optimizer(tmp_path):
    module = _load_script()
    model, _, _ = _trained_pair()
    path = tmp_path / "owned_pretrain.pt"
    torch.save({"model": model.state_dict(), "charset": CHARSET, "step": 2, "val_cer": 0.5},
               path)

    with pytest.raises(SystemExit, match="not a resume checkpoint"):
        module.load_resume(path)


def test_save_without_keep_steps_leaves_no_step_file_next_to_last(tmp_path):
    module = _load_script()
    model, opt, sched = _trained_pair()
    out = tmp_path / "run.pt"

    written = module.write_resume_files(out, 4000, False, model, CHARSET, 0.5, 2, opt, sched)

    assert [p.name for p in written] == ["run.pt.last.pt"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.pt.last.pt"]
