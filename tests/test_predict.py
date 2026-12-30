"""qalam-predict: checkpoint loading, line preprocessing, and CLI argument handling.

CPU only, no network, no shipped weights: the checkpoints are tiny random models written to tmp_path.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset
from qalam_ocr.engine.owned_recogniser import IMG_H, load_owned_checkpoint, preprocess_line
from qalam_ocr.predict import main, prepare_line, round_up_width

KAGGLE_PRETRAIN = Path(__file__).resolve().parents[1] / "kaggle" / "owned_pretrain.py"


def _kaggle_pretrain():
    """The kaggle training script as a module, or None if it is not present."""
    if not KAGGLE_PRETRAIN.is_file():
        return None
    spec = importlib.util.spec_from_file_location("owned_pretrain_reference", KAGGLE_PRETRAIN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _random_line(width: int, height: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    data = bytes(rng.getrandbits(8) for _ in range(width * height * 3))
    return Image.frombytes("RGB", (width, height), data)


def _save_checkpoint(path: Path, charset: list[str]) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    model = HrnetCtcRecogniser(len(charset), pretrained=False, backbone="hrnet_w32")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": state, "charset": charset, "step": 1, "val_cer": 1.0,
                "backbone": "hrnet_w32"}, path)
    return state


def test_checkpoint_round_trip_loads_charset_and_eval_mode(tmp_path):
    path = tmp_path / "tiny.pt"
    saved = _save_checkpoint(path, build_charset())
    model, charset = load_owned_checkpoint(path, torch.device("cpu"))
    assert charset == build_charset()
    assert not model.training
    loaded = model.state_dict()
    assert loaded.keys() == saved.keys()
    assert all(torch.equal(loaded[k].cpu(), saved[k]) for k in saved)


def test_checkpoint_with_other_charset_is_refused(tmp_path):
    path = tmp_path / "other.pt"
    _save_checkpoint(path, build_charset()[:-1])
    with pytest.raises(ValueError, match="charset differs"):
        load_owned_checkpoint(path, torch.device("cpu"))


def test_checkpoint_with_extended_charset_is_accepted(tmp_path):
    path = tmp_path / "extended.pt"
    extended = build_charset(["1", "A"])
    saved = _save_checkpoint(path, extended)
    model, charset = load_owned_checkpoint(path, torch.device("cpu"))
    assert charset == extended
    loaded = model.state_dict()
    assert all(torch.equal(loaded[k].cpu(), saved[k]) for k in saved)


def test_checkpoint_with_duplicate_extra_charset_is_refused(tmp_path):
    path = tmp_path / "duplicate.pt"
    _save_checkpoint(path, build_charset() + ["1", "1"])
    with pytest.raises(ValueError, match="invalid extra"):
        load_owned_checkpoint(path, torch.device("cpu"))


@pytest.mark.parametrize("size,img_w", [((300, 50), 800), ((700, 40), 800), ((120, 60), 100)])
def test_preprocess_line_matches_kaggle_preprocess(size, img_w):
    kaggle = _kaggle_pretrain()
    if kaggle is None:
        pytest.skip(f"kaggle/owned_pretrain.py not found at {KAGGLE_PRETRAIN}")
    image = _random_line(*size, seed=0)
    ours = preprocess_line(image, img_w)
    theirs = kaggle.preprocess(image, img_w)
    assert theirs is not None, "reference preprocess dropped a line that fits"
    assert ours.shape == (1, IMG_H, img_w)
    assert theirs.shape == ours.shape
    assert ours.dtype == theirs.dtype == torch.float32
    assert torch.equal(ours, theirs)


def test_preprocess_line_shape_and_shrink_for_wide_lines():
    fits = preprocess_line(_random_line(200, 40, seed=1), 400)
    assert fits.shape == (1, IMG_H, 400)
    wide = preprocess_line(_random_line(3000, 40, seed=2), 200)  # 2400 px at height 32: shrunk
    assert wide.shape == (1, IMG_H, 200)
    assert float(wide.min()) >= 0.0 and float(wide.max()) <= 1.0


@pytest.mark.parametrize("imgw,expected", [(345, 352), (348, 352), (690, 704), (800, 800)])
def test_round_up_width_to_model_multiple(imgw, expected):
    assert round_up_width(imgw) == expected


def test_prepare_line_non_multiple_width_runs_through_model(tmp_path):
    path = tmp_path / "tiny.pt"
    _save_checkpoint(path, build_charset())
    model, _ = load_owned_checkpoint(path, torch.device("cpu"))
    tensor = prepare_line(_random_line(300, 40, seed=7), 345)
    assert tensor.shape == (1, IMG_H, 352)
    with torch.inference_mode():
        logits = model(tensor.unsqueeze(0))  # raised a size mismatch at 345 before the rounding
    assert logits.shape[1] == 176


def test_cli_non_multiple_imgw_runs_and_reports_width(tmp_path, capsys):
    checkpoint = tmp_path / "tiny.pt"
    _save_checkpoint(checkpoint, build_charset())
    image = tmp_path / "line.png"
    _random_line(300, 40, seed=8).save(image)
    assert main(["--checkpoint", str(checkpoint), "--image", str(image), "--device", "cpu",
                 "--imgw", "345"]) == 0
    assert "imgw 345 rounded up to 352" in capsys.readouterr().err


def test_cli_missing_checkpoint_exits_2(tmp_path, capsys):
    image = tmp_path / "line.png"
    _random_line(120, 32, seed=3).save(image)
    with pytest.raises(SystemExit) as exc:
        main(["--image", str(image)])
    assert exc.value.code == 2
    assert "--checkpoint" in capsys.readouterr().err


def test_cli_nonexistent_image_exits_2(tmp_path, capsys):
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"not loaded: the image is checked first")
    missing = tmp_path / "nope.png"
    with pytest.raises(SystemExit) as exc:
        main(["--checkpoint", str(checkpoint), "--image", str(missing)])
    assert exc.value.code == 2
    assert str(missing) in capsys.readouterr().err


def test_cli_beam_lm_without_lm_file_exits_2(tmp_path, capsys):
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"unused")
    image = tmp_path / "line.png"
    _random_line(120, 32, seed=4).save(image)
    params = tmp_path / "beam.json"
    params.write_text(json.dumps({"alpha": 0.2, "beta": 0.0, "beam": 4}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--checkpoint", str(checkpoint), "--image", str(image), "--decoder", "beam_lm",
              "--beam-params", str(params), "--lm", str(tmp_path / "missing.json")])
    assert exc.value.code == 2
    assert "char LM" in capsys.readouterr().err


def test_cli_directory_predicts_sorted_images_and_writes_jsonl(tmp_path, capsys):
    checkpoint = tmp_path / "tiny.pt"
    _save_checkpoint(checkpoint, build_charset())
    lines = tmp_path / "lines"
    lines.mkdir()
    _random_line(160, 32, seed=5).save(lines / "b.png")
    _random_line(160, 32, seed=6).save(lines / "a.jpg")
    (lines / "notes.txt").write_text("not an image", encoding="utf-8")  # ignored: not png/jpg
    out = tmp_path / "preds.jsonl"
    assert main(["--checkpoint", str(checkpoint), "--image", str(lines), "--device", "cpu",
                 "--imgw", "320", "--out", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert [row.split("\t")[0] for row in printed] == [str(lines / "a.jpg"), str(lines / "b.png")]
    records = [json.loads(row) for row in out.read_text(encoding="utf-8").splitlines()]
    assert [r["image"] for r in records] == [str(lines / "a.jpg"), str(lines / "b.png")]
    assert all(set(r) == {"image", "text"} for r in records)
