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


def test_val_skip_selects_every_nth_heldout_row(monkeypatch):
    module = _load_script()
    monkeypatch.setattr(module, "VAL_STRIDE", 2)
    image = Image.new("L", (64, 32), color=255)
    rows = [(image, "ا" * (idx + 1)) for idx in range(12)]
    monkeypatch.setattr(module, "raw_rows", lambda data, config: iter(rows))
    args = module.parse_args(["--val-skip", "2", "--val-size", "3", "--imgW", "160"])
    index = {ch: i for i, ch in enumerate(module.build_charset()) if i > 0}
    val = module.load_validation(args, index)
    assert [s.ref for s in val] == [rows[i][1] for i in (0, 4, 8)]


def test_global_shuffle_keeps_holdout_excluded_and_covers_all_rows(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    module = _load_script()
    monkeypatch.setattr(module, "VAL_STRIDE", 2)
    from io import BytesIO

    buffer = BytesIO()
    Image.new("L", (64, 32), color=255).save(buffer, format="PNG")
    png = buffer.getvalue()
    texts = ["ا" * (idx + 1) for idx in range(12)]
    table = pa.table({
        "image": pa.array([{"bytes": png} for _ in texts],
                          type=pa.struct([("bytes", pa.binary())])),
        "text": texts,
    })
    path = tmp_path / "tiny.parquet"
    pq.write_table(table, path)
    args = module.parse_args([
        "--data", str(path), "--imgW", "160", "--shuffle", "global", "--subset", "6",
    ])
    index = {ch: i for i, ch in enumerate(module.build_charset()) if i > 0}
    records = module._local_records(str(path), "default")
    assert [idx for idx, _, _ in records] == list(range(12))
    samples = list(module.train_samples(args, index))
    assert len(samples) == 6
    assert {s.ref for s in samples} == {texts[idx] for idx in (1, 3, 5, 7, 9, 11)}


def test_global_shuffle_rejects_remote_dataset():
    module = _load_script()
    args = module.parse_args(["--data", "some/hf-dataset", "--shuffle", "global"])
    index = {ch: i for i, ch in enumerate(module.build_charset()) if i > 0}
    with pytest.raises(RuntimeError, match="local parquet"):
        next(module.train_samples(args, index))


def test_load_charset_extra_file_appends_and_make_sample_keeps_digits(tmp_path):
    module = _load_script()
    base = module.build_charset()
    assert module.load_charset(None) == base
    extra_file = tmp_path / "charset-extra.txt"
    extra_file.write_text("012\u0627", encoding="utf-8")
    charset = module.load_charset(extra_file)
    assert charset[:len(base)] == base
    assert charset[len(base):] == ["0", "1", "2"]
    args = module.parse_args(["--charset-extra-file", str(extra_file)])
    assert args.charset_extra_file == extra_file
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    image = Image.new("L", (128, 32), color=255)
    sample = module.make_sample(image, "12\u0627", 160, index)
    assert sample is not None
    assert sample.target == [index["1"], index["2"], index["\u0627"]]


def test_warm_start_expands_head_and_preserves_shared_rows(tmp_path):
    module = _load_script()
    base = module.build_charset()
    extended = module.build_charset(["1", "2"])
    state = {
        "head.weight": torch.arange(len(base) * 3, dtype=torch.float32).reshape(len(base), 3),
        "head.bias": torch.linspace(-0.5, 0.5, len(base)),
        "other": torch.ones(2),
    }
    init_path = tmp_path / "init.pt"
    torch.save({"model": state, "charset": base, "step": 5, "val_cer": 0.1,
                "backbone": "hrnet_w32"}, init_path)
    loaded = module.load_init_state(init_path, extended, "hrnet_w32")
    assert loaded["head.weight"].shape == (len(extended), 3)
    assert torch.equal(loaded["head.weight"][:len(base)], state["head.weight"])
    assert torch.equal(loaded["head.bias"][:len(base)], state["head.bias"])
    assert torch.equal(loaded["head.weight"][len(base):], torch.zeros(2, 3))
    assert torch.all(loaded["head.bias"][len(base):] < state["head.bias"].min())
    assert torch.equal(loaded["other"], state["other"])


def test_load_init_state_rejects_bad_prefix_and_backbone(tmp_path):
    module = _load_script()
    base = module.build_charset()
    extended = module.build_charset(["1"])
    state = {
        "head.weight": torch.zeros(len(extended), 3),
        "head.bias": torch.zeros(len(extended)),
    }
    init_path = tmp_path / "init.pt"
    torch.save({"model": state, "charset": extended, "step": 1, "val_cer": 0.5,
                "backbone": "hrnet_w32"}, init_path)
    with pytest.raises(ValueError, match="prefix"):
        module.load_init_state(init_path, base, "hrnet_w32")
    with pytest.raises(ValueError, match="backbone"):
        module.load_init_state(init_path, extended, "hrnet_w48")
    args = module.parse_args(["--init", str(init_path)])
    assert args.init == init_path

def test_make_sample_img_h_64_and_checkpoint_metadata(tmp_path):
    module = _load_script()
    charset = module.load_charset(None)
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    image = Image.new("L", (128, 32), color=255)
    sample = module.make_sample(image, "ا", 288, index, img_h=64)
    assert sample is not None and tuple(sample.image.shape) == (1, 64, 288)
    args = module.parse_args(["--imgH", "64", "--imgW", "288"])
    assert args.imgH == 64
    with pytest.raises(SystemExit):
        module.main(["--steps", "1", "--imgH", "48"])
    model = module.HrnetCtcRecogniser(len(charset), pretrained=False)
    out = tmp_path / "meta.pt"
    module.save_checkpoint(out, model, charset, 7, 0.5, img_h=64, img_w=288)
    payload = torch.load(out, map_location="cpu", weights_only=True)
    assert payload["img_h"] == 64 and payload["img_w"] == 288


def test_exclude_text_file_and_digit_oversample_in_global_shuffle(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    module = _load_script()
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(module, "VAL_STRIDE", 2)
        from io import BytesIO

        buffer = BytesIO()
        Image.new("L", (64, 32), color=255).save(buffer, format="PNG")
        png = buffer.getvalue()
        texts = ["1", "2", "ا", "3", "1", "2", "ا", "3"]
        table = pa.table({
            "image": pa.array([{"bytes": png, "path": ""} for _ in texts],
                              type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            "text": texts,
        })
        path = tmp_path / "tiny.parquet"
        pq.write_table(table, path)
        excluded = tmp_path / "excluded.txt"
        excluded.write_text("3\n", encoding="utf-8")
        args = module.parse_args([
            "--data", str(path), "--imgW", "160", "--shuffle", "global",
            "--exclude-text-file", str(excluded), "--digit-oversample", "2",
            "--subset", "4",
        ])
        index = {ch: i for i, ch in enumerate(module.build_charset()) if i > 0}
        samples = list(module.train_samples(args, index))
        refs = [s.ref for s in samples]
        # stream holdout keeps odd indices here: train rows are 1,3,5,7 = "2","3","2","3";
        # "3" is excluded, digit rows "2" are duplicated.
        assert sorted(refs) == ["2", "2", "2", "2"]
        assert all("3" != ref for ref in refs)
    finally:
        monkeypatch.undo()

