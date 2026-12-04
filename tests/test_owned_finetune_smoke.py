"""In-process smoke test for kaggle/owned_finetune.py: no data, no network, no GPU, no files written."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import torch

from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset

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


def test_payload_without_backbone_loads_as_hrnet_w32():
    module = _load_script()
    charset = build_charset()
    payload = {"model": HrnetCtcRecogniser(len(charset), pretrained=False).state_dict(),
               "charset": charset}
    model, _ = module.model_from_payload(payload, torch.device("cpu"))
    assert model.backbone_name == "hrnet_w32"


def test_payload_backbone_hrnet_w48_rebuilds_larger_model():
    module = _load_script()
    charset = build_charset()
    seed = HrnetCtcRecogniser(len(charset), pretrained=False, backbone="hrnet_w48")
    payload = {"model": seed.state_dict(), "charset": charset, "backbone": "hrnet_w48"}
    del seed
    model, _ = module.model_from_payload(payload, torch.device("cpu"))
    assert model.backbone_name == "hrnet_w48"
    assert sum(p.numel() for p in model.parameters()) > 60e6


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


def test_val_jsonl_is_parsed_and_used_as_validation(tmp_path, monkeypatch):
    """--val-jsonl replaces the mined newspaper slice; its images leave the UTRSet train source."""
    module = _load_script()
    dev = tmp_path / "dev.jsonl"
    dev.write_text("\n".join(json.dumps({"image": f"/clean/v{i}.jpg", "text": f"سطر {i}"})
                             for i in range(3)) + "\n", encoding="utf-8")
    args = module.parse_args(["--val-jsonl", str(dev), "--utrset-dir", str(tmp_path)])
    assert args.val_jsonl == dev

    monkeypatch.setattr(module, "collect_sources", lambda pool, utrset, *_: {
        "newspaper": [(f"/news/{i}.jpg", f"خبر {i}") for i in range(5)],
        "utrset": [("/clean/v0.jpg", "سطر 0"), ("/utr/train/t.jpg", "تربیت")],
    })
    seen = {}

    def fake_build_validation(rows, img_w, index, img_h=None):
        seen["rows"] = list(rows)
        return ["sample"] * len(rows)

    monkeypatch.setattr(module, "build_validation", fake_build_validation)
    sources, val = module.prepare_data(args, {})

    assert seen["rows"] == [(f"/clean/v{i}.jpg", f"سطر {i}") for i in range(3)]
    assert val == ["sample"] * 3
    assert len(sources["newspaper"]) == 5          # no newspaper holdout with --val-jsonl
    assert sources["utrset"] == [("/utr/train/t.jpg", "تربیت")]


def test_without_val_jsonl_newspaper_slice_is_still_the_validation(tmp_path, monkeypatch):
    module = _load_script()
    args = module.parse_args(["--val-lines", "2", "--utrset-dir", str(tmp_path)])
    assert args.val_jsonl is None

    monkeypatch.setattr(module, "collect_sources", lambda pool, utrset, *_: {
        "newspaper": [(f"/news/{i}.jpg", f"خبر {i}") for i in range(5)],
    })
    seen = {}

    def fake_build_validation(rows, img_w, index, img_h=None):
        seen["rows"] = list(rows)
        return ["sample"] * len(rows)

    monkeypatch.setattr(module, "build_validation", fake_build_validation)
    sources, _ = module.prepare_data(args, {})

    assert len(seen["rows"]) == 2
    assert len(sources["newspaper"]) == 3


def test_resolve_pool_image_finds_prefixed_and_bare_paths(tmp_path):
    module = _load_script()
    target = tmp_path / "qaari-lines" / "train" / "x.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"png")
    assert module.resolve_pool_image(tmp_path, "qaari-lines/train/x.png") == target
    assert module.resolve_pool_image(tmp_path, "train/x.png") == target


def test_resolve_pool_image_missing_name_raises_with_diagnostics(tmp_path):
    import pytest

    module = _load_script()
    (tmp_path / "sub").mkdir()
    with pytest.raises(FileNotFoundError) as info:
        module.resolve_pool_image(tmp_path, "train/missing.png")
    message = str(info.value)
    assert str(tmp_path) in message
    assert "sub/" in message


def _pool_fixture(tmp_path, monkeypatch):
    """Pool row 'qaari-lines/train/x.png' under a root that contains that file."""
    import numpy as np
    from PIL import Image

    module = _load_script()
    image = tmp_path / "qaari-lines" / "train" / "x.png"
    image.parent.mkdir(parents=True)
    Image.fromarray(np.full((32, 120), 128, dtype=np.uint8)).save(image)
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps({"image": "qaari-lines/train/x.png",
                                "text": module.SMOKE_TEXTS[0]}) + "\n", encoding="utf-8")
    monkeypatch.setenv("QALAM_NEWSPAPER_ROOT", str(tmp_path))
    index = {ch: i for i, ch in enumerate(module.build_charset()) if i > 0}
    return module, image, pool, index


def test_loader_stores_absolute_path_and_sampling_never_touches_root(tmp_path, monkeypatch):
    import random

    module, image, pool, index = _pool_fixture(tmp_path, monkeypatch)
    sources = module.collect_sources(pool, None)
    stored = Path(sources["newspaper"][0].path)
    assert stored.is_absolute() and stored == image, stored

    monkeypatch.setenv("QALAM_NEWSPAPER_ROOT", str(tmp_path / "gone"))
    assert not (tmp_path / "gone").exists()

    def no_resolve(*args, **kwargs):
        raise AssertionError("sample_for must not re-resolve a stored path")

    monkeypatch.setattr(module, "resolve_pool_image", no_resolve)
    sample = module.sample_for(sources, ("newspaper", 0), 800, index, random.Random(0))
    assert sample.target


def test_sample_for_re_resolves_once_when_stored_path_is_gone(tmp_path, monkeypatch):
    import random

    module, image, pool, index = _pool_fixture(tmp_path, monkeypatch)
    sources = module.collect_sources(pool, None)
    moved = tmp_path / "moved"
    (moved / "qaari-lines" / "train").mkdir(parents=True)
    image.rename(moved / "qaari-lines" / "train" / "x.png")
    monkeypatch.setenv("QALAM_NEWSPAPER_ROOT", str(moved))

    sample = module.sample_for(sources, ("newspaper", 0), 800, index, random.Random(0))
    assert sample.target


def test_sample_for_raises_with_path_when_missing_everywhere(tmp_path, monkeypatch):
    import random

    import pytest

    module, image, pool, index = _pool_fixture(tmp_path, monkeypatch)
    sources = module.collect_sources(pool, None)
    image.unlink()
    with pytest.raises(FileNotFoundError) as info:
        module.sample_for(sources, ("newspaper", 0), 800, index, random.Random(0))
    assert str(image) in str(info.value)


def _line_image(tmp_path, width, value=0, name="line.png"):
    """32-high grayscale line image of the given width, filled with value."""
    import numpy as np
    from PIL import Image

    path = tmp_path / name
    Image.fromarray(np.full((32, width), value, dtype=np.uint8)).save(path)
    return path


def test_too_wide_line_is_fitted_not_dropped(tmp_path, monkeypatch):
    import numpy as np

    module, _, _, index = _pool_fixture(tmp_path, monkeypatch)
    text = module.SMOKE_TEXTS[0]
    path = _line_image(tmp_path, 2000, value=0, name="wide.png")

    stats = {}
    sample = module.read_sample(str(path), text, 800, index, stats)
    assert sample is not None
    assert tuple(sample.image.shape) == (1, 32, 800)
    assert stats == {"drawn": 1, "wide_fit": 1}

    # 2000x32 -> 800x13, centred: white above and below, dark band in rows 9..21.
    pixels = sample.image[0].numpy()
    assert np.all(pixels[0] == 1.0) and np.all(pixels[31] == 1.0)
    assert np.all(pixels[:9] == 1.0) and np.all(pixels[22:] == 1.0)
    assert np.all(pixels[9:22, :] < 0.5)

    expected = len([ch for ch in text if ch in index])
    assert len(sample.target) == expected > 0
    assert sample.ref == text


def test_narrow_line_still_right_pads_to_img_w(tmp_path, monkeypatch):
    import numpy as np

    module, _, _, index = _pool_fixture(tmp_path, monkeypatch)
    text = module.SMOKE_TEXTS[0]
    path = _line_image(tmp_path, 400, value=128, name="narrow.png")

    stats = {}
    sample = module.read_sample(str(path), text, 800, index, stats)
    assert sample is not None
    assert tuple(sample.image.shape) == (1, 32, 800)
    assert stats == {"drawn": 1, "wide_fit": 0}

    pixels = sample.image[0].numpy()
    assert np.allclose(pixels[:, :400], 128 / 255.0)
    assert np.all(pixels[:, 400:] == 1.0)

    expected = len([ch for ch in text if ch in index])
    assert len(sample.target) == expected > 0


def test_wide_and_narrow_keep_the_same_text_length(tmp_path, monkeypatch):
    module, _, _, index = _pool_fixture(tmp_path, monkeypatch)
    text = module.SMOKE_TEXTS[1]
    wide = module.read_sample(str(_line_image(tmp_path, 2000, name="w.png")), text, 800, index)
    narrow = module.read_sample(str(_line_image(tmp_path, 300, name="n.png")), text, 800, index)
    assert wide is not None and narrow is not None
    assert wide.target == narrow.target
    assert wide.ref == narrow.ref == text


def test_sample_for_logs_wide_fit_counter_every_500_samples(tmp_path, monkeypatch, capsys):
    import random

    module, _, _, index = _pool_fixture(tmp_path, monkeypatch)
    path = _line_image(tmp_path, 2000, name="wide2.png")
    sources = {"newspaper": [module.Line(str(path), module.SMOKE_TEXTS[0], "")]}
    stats = {"drawn": 499, "wide_fit": 7}
    module.sample_for(sources, ("newspaper", 0), 800, index, random.Random(0), stats)
    out = capsys.readouterr().out
    assert "samples=500 wide_fit=8" in out, out


def test_pool_any_split_keeps_rows_outside_train(tmp_path, monkeypatch):
    """ALTO-style rows (book_a/x.png) are dropped by default and kept with pool_any_split."""
    import numpy as np
    from PIL import Image

    module = _load_script()
    rows = []
    for name in ("x", "y"):
        image = tmp_path / "book_a" / f"{name}.png"
        image.parent.mkdir(exist_ok=True)
        Image.fromarray(np.full((32, 120), 128, dtype=np.uint8)).save(image)
        rows.append({"image": f"book_a/{name}.png", "text": module.SMOKE_TEXTS[0]})
    rows.append({"image": "book_a/z.png", "text": ""})  # empty text: dropped either way
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setenv("QALAM_NEWSPAPER_ROOT", str(tmp_path))

    default = module.collect_sources(pool, None)
    assert "newspaper" not in default

    any_split = module.collect_sources(pool, None, pool_any_split=True)
    assert len(any_split["newspaper"]) == 2

    args = module.parse_args(["--pool-jsonl", str(pool), "--pool-any-split"])
    assert args.pool_any_split is True
    assert module.parse_args(["--pool-jsonl", str(pool)]).pool_any_split is False
