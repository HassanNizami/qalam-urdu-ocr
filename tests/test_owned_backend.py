"""Tests for the owned HRNet+BiLSTM+CTC MCP backend adapter."""

from __future__ import annotations

import functools

import pytest
from PIL import Image

from qalam_ocr.engine.backend import BackendUnavailable, build_backend
from qalam_ocr.engine.owned_backend import OwnedBackend


def test_missing_checkpoint_is_actionable():
    backend = OwnedBackend(model_id="/nonexistent/owned.pt", device="cpu", img_w=64)
    with pytest.raises(BackendUnavailable, match="not found"):
        backend.generate([Image.new("L", (64, 32), "white")], "prompt")


def test_empty_checkpoint_path_is_actionable(monkeypatch):
    monkeypatch.delenv("QALAM_MODEL_ID", raising=False)
    monkeypatch.delenv("QALAM_MODEL_OWNED", raising=False)
    backend = OwnedBackend(model_id="", device="cpu", img_w=64)
    with pytest.raises(BackendUnavailable, match="QALAM_MODEL"):
        backend.generate([Image.new("L", (64, 32), "white")], "prompt")


def test_invalid_checkpoint_is_backend_unavailable(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    backend = OwnedBackend(model_id=str(bad), device="cpu", img_w=64)
    with pytest.raises(BackendUnavailable, match="could not load owned checkpoint"):
        backend.generate([Image.new("L", (64, 32), "white")], "prompt")


def test_owned_backend_decodes_and_scores(tmp_path):
    pytest.importorskip("torch")
    from qalam_ocr.engine.hrnet_ctc import build_charset

    charset = build_charset()
    state, _ = _tiny_model_state()
    checkpoint = tmp_path / "owned.pt"
    _save_tiny_checkpoint(checkpoint, state, charset)

    backend = build_backend(kind="owned", model_id=str(checkpoint))
    assert isinstance(backend, OwnedBackend)
    assert backend.describe()["backend"] == "owned-hrnet-ctc"
    assert backend.describe()["img_w"] == 160

    backend = OwnedBackend(model_id=str(checkpoint), device="cpu", img_w=64)
    image = Image.new("L", (64, 32), "white")
    texts = backend.generate([image], "prompt")
    assert len(texts) == 1 and isinstance(texts[0], str)
    scored = backend.generate_scored([image], "prompt")
    assert len(scored) == 1
    assert isinstance(scored[0][0], str)
    assert 0.0 < scored[0][1] <= 1.0
    assert backend.describe()["charset_classes"] == len(charset)


def _tiny_model_state():
    return _cached_tiny_model_state()


@functools.lru_cache(maxsize=1)
def _cached_tiny_model_state():
    torch = pytest.importorskip("torch")
    from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset

    charset = build_charset()
    torch.manual_seed(0)
    model = HrnetCtcRecogniser(len(charset), pretrained=False, backbone="hrnet_w32")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return state, charset


def _save_tiny_checkpoint(path, state, charset, **metadata):
    torch = pytest.importorskip("torch")
    payload = {
        "model": state,
        "charset": charset,
        "step": 1,
        "val_cer": 1.0,
        "backbone": "hrnet_w32",
    }
    payload.update(metadata)
    torch.save(payload, path)


def test_line_input_width_short_wide_cap_and_alignment():
    pytest.importorskip("torch")
    from qalam_ocr.engine.owned_recogniser import line_input_width

    short = Image.new("L", (64, 32), "white")
    assert line_input_width(short) == 160
    assert line_input_width(short, img_h=64) == 160

    wide = Image.new("L", (300, 32), "white")
    assert line_input_width(wide) == 320
    assert line_input_width(wide, img_h=64) == 608
    assert line_input_width(wide, min_w=288, max_w=640) == 320
    assert line_input_width(Image.new("L", (5000, 32), "white")) == 800
    assert line_input_width(Image.new("L", (5000, 32), "white"), max_w=640) == 640

    for width in (short, wide, Image.new("L", (5000, 32), "white")):
        chosen = line_input_width(width, img_h=64, min_w=288, max_w=800)
        assert chosen % 32 == 0
        assert 288 <= chosen <= 800


@pytest.mark.parametrize(
    "kwargs",
    [
        {"img_h": 0},
        {"min_w": 0},
        {"max_w": 0},
        {"step": 0},
        {"min_w": 200, "max_w": 160},
        {"max_w": 700},
    ],
)
def test_line_input_width_invalid(kwargs):
    pytest.importorskip("torch")
    from qalam_ocr.engine.owned_recogniser import line_input_width

    with pytest.raises(ValueError):
        line_input_width(Image.new("L", (64, 32), "white"), **kwargs)


def test_preprocess_line_img_h_64_shape_and_mirror():
    torch = pytest.importorskip("torch")
    from qalam_ocr.engine.owned_recogniser import IMG_H, preprocess_line

    image = Image.new("L", (16, 32), 255)
    image.paste(0, (0, 0, 8, 32))  # black left half, white right half
    out = preprocess_line(image, 64, img_h=64)
    assert out.shape == (1, 64, 64)
    assert out.dtype == torch.float32
    # Mirrored: content moves right, left padding stays white.
    assert float(out[0, :, :12].min()) > 0.99
    assert float(out[0, :, 20:28].max()) < 0.01
    assert float(out[0, :, 36:].min()) > 0.99

    default = preprocess_line(image, 64)
    explicit_default = preprocess_line(image, 64, img_h=IMG_H)
    assert default.shape == (1, IMG_H, 64)
    assert torch.equal(default, explicit_default)

    wide = Image.new("L", (3000, 32), 255)
    assert preprocess_line(wide, 320, img_h=64).shape == (1, 64, 320)
    with pytest.raises(ValueError):
        preprocess_line(image, 64, img_h=0)


class _StubRecogniser:
    def __init__(self, num_classes, pretrained=False, backbone="hrnet_w32"):
        self.num_classes = num_classes
        self.backbone = backbone
        self.img_h = None
        self.img_w = None

    def load_state_dict(self, state):
        return self

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


def _stub_checkpoint(monkeypatch, path, charset, **metadata):
    torch = pytest.importorskip("torch")
    import qalam_ocr.engine.owned_recogniser as owned_recogniser

    monkeypatch.setattr(owned_recogniser, "HrnetCtcRecogniser", _StubRecogniser)
    payload = {
        "model": {"placeholder": torch.zeros(1)},
        "charset": charset,
        "step": 1,
        "val_cer": 1.0,
        "backbone": "hrnet_w32",
    }
    payload.update(metadata)
    torch.save(payload, path)


def test_load_owned_checkpoint_metadata_and_defaults(tmp_path, monkeypatch):
    from qalam_ocr.engine.hrnet_ctc import build_charset
    from qalam_ocr.engine.owned_recogniser import IMG_H, load_owned_checkpoint

    charset = build_charset()
    meta_path = tmp_path / "meta.pt"
    _stub_checkpoint(monkeypatch, meta_path, charset, img_h=64, img_w=288)
    model, loaded_charset = load_owned_checkpoint(meta_path, "cpu")
    assert loaded_charset == charset
    assert model.img_h == 64
    assert model.img_w == 288

    plain_path = tmp_path / "plain.pt"
    _stub_checkpoint(monkeypatch, plain_path, charset)
    model, _ = load_owned_checkpoint(plain_path, "cpu")
    assert model.img_h == IMG_H
    assert model.img_w == 0


@pytest.mark.parametrize(
    "metadata",
    [{"img_h": 0}, {"img_h": -4}, {"img_w": -1}],
)
def test_load_owned_checkpoint_rejects_invalid_metadata(tmp_path, monkeypatch, metadata):
    from qalam_ocr.engine.hrnet_ctc import build_charset
    from qalam_ocr.engine.owned_recogniser import load_owned_checkpoint

    charset = build_charset()
    path = tmp_path / "bad_meta.pt"
    _stub_checkpoint(monkeypatch, path, charset, **metadata)
    with pytest.raises(ValueError, match="checkpoint img_"):
        load_owned_checkpoint(path, "cpu")


def test_owned_backend_width_configuration(monkeypatch):
    monkeypatch.delenv("QALAM_OWNED_IMGW", raising=False)
    monkeypatch.delenv("QALAM_OWNED_MAXW", raising=False)
    for kwargs in (
        {"img_w": 0},
        {"max_w": 0},
        {"max_w": 100},
        {"img_w": 192, "max_w": 160},
    ):
        with pytest.raises(ValueError):
            OwnedBackend(**kwargs)
    backend = OwnedBackend(img_w=192, max_w=640)
    assert backend.describe()["img_w"] == 192
    assert backend.describe()["max_w"] == 640
    assert backend.describe()["img_h"] is None

    monkeypatch.setenv("QALAM_OWNED_IMGW", "224")
    monkeypatch.setenv("QALAM_OWNED_MAXW", "512")
    backend = OwnedBackend()
    assert backend.describe()["img_w"] == 224
    assert backend.describe()["max_w"] == 512


def test_owned_backend_adaptive_variable_width_batch(tmp_path, monkeypatch):
    monkeypatch.delenv("QALAM_OWNED_IMGW", raising=False)
    monkeypatch.delenv("QALAM_OWNED_MAXW", raising=False)

    state, charset = _tiny_model_state()
    checkpoint = tmp_path / "adaptive.pt"
    _save_tiny_checkpoint(checkpoint, state, charset, img_h=64, img_w=288)

    backend = OwnedBackend(model_id=str(checkpoint), device="cpu")
    before = backend.describe()
    assert before["img_w"] == 160
    assert before["max_w"] == 800
    assert before["img_h"] is None

    short = Image.new("L", (96, 64), "white")
    wide = Image.new("L", (400, 64), "white")
    texts = backend.generate([short, wide], "prompt")
    assert len(texts) == 2 and all(isinstance(text, str) for text in texts)
    scored = backend.generate_scored([wide], "prompt")
    assert len(scored) == 1
    assert isinstance(scored[0][0], str)
    assert 0.0 < scored[0][1] <= 1.0

    after = backend.describe()
    assert after["img_w"] == 288
    assert after["max_w"] == 800
    assert after["img_h"] == 64
    assert after["charset_classes"] == len(charset)
