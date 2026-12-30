"""Offline tests for kaggle/eval_mmu_dev.py: slice selection, per-font CER, smoke."""

from __future__ import annotations

import importlib.util
import sys
from io import BytesIO
from pathlib import Path

import pytest
import torch
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "eval_mmu_dev.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_mmu_dev", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_smoke():
    module = _load_script()
    assert module.main(["--smoke"]) == 0


def test_load_rows_uses_val_skip_and_keeps_fonts(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    module = _load_script()
    op = module.op
    buffer = BytesIO()
    Image.new("L", (128, 32), color=255).save(buffer, format="PNG")
    png = buffer.getvalue()
    n = 12
    texts = ["ا" * (idx + 1) for idx in range(n)]
    fonts = ["A", "A", "B", "B", "C", "C"] * 2
    table = pa.table({
        "image": pa.array([{"bytes": png} for _ in range(n)],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "text": texts,
        "FontWebName": fonts,
    })
    path = tmp_path / "tiny.parquet"
    pq.write_table(table, path)
    charset = op.build_charset()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    rows = module.load_rows(path, 160, index, val_stride=2, val_skip=2, val_size=3)
    # val_stride 2 holds out indices 0,2,4,6,8,10; val_skip 2 keeps every 2nd holdout: 0,4,8
    assert [sample.ref for sample, _ in rows] == [texts[0], texts[4], texts[8]]
    assert [font for _, font in rows] == [fonts[0], fonts[4], fonts[8]]


def test_evaluate_reports_per_font_corpus_cer():
    module = _load_script()
    op = module.op
    charset = op.build_charset()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    image = Image.new("L", (128, 32), color=255)

    class FakeModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Always predict blank: empty hypothesis for every row.
            return torch.zeros(x.size(0), 80, len(charset))

    rows = [
        (op.make_sample(image, "ا ب", 160, index), "A"),
        (op.make_sample(image, "ا", 160, index), "B"),
    ]
    result = module.evaluate(FakeModel(), rows, charset, torch.device("cpu"), 2)
    assert result["rows"] == 2
    assert result["corpus_cer"] == 1.0
    assert result["per_font"]["A"]["reference_chars"] == 3
    assert result["per_font"]["B"]["reference_chars"] == 1
    assert result["per_font"]["A"]["corpus_cer"] == 1.0


def test_extended_charset_checkpoint_evaluates_end_to_end(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from qalam_ocr.engine.hrnet_ctc import HrnetCtcRecogniser, build_charset

    module = _load_script()
    buffer = BytesIO()
    Image.new("L", (128, 32), color=255).save(buffer, format="PNG")
    png = buffer.getvalue()
    table = pa.table({
        "image": pa.array([{"bytes": png}],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "text": ["12"],
        "FontWebName": ["SmokeFont"],
    })
    data = tmp_path / "tiny.parquet"
    pq.write_table(table, data)
    charset = build_charset(["1", "2"])
    model = HrnetCtcRecogniser(len(charset), pretrained=False).eval()
    checkpoint = tmp_path / "extended.pt"
    torch.save({"model": model.state_dict(), "charset": charset, "step": 3,
                "val_cer": 0.5, "backbone": "hrnet_w32"}, checkpoint)
    out = tmp_path / "result.json"
    assert module.main(["--checkpoint", str(checkpoint), "--data", str(data),
                        "--imgW", "160", "--val-size", "1", "--batch", "1",
                        "--device", "cpu", "--out", str(out)]) == 0
    import json
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["slice"]["rows"] == 1
    assert result["slice"]["fonts"] == {"SmokeFont": 1}

def test_load_rows_accepts_img_h_64(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    module = _load_script()
    buffer = BytesIO()
    Image.new("L", (128, 32), color=255).save(buffer, format="PNG")
    png = buffer.getvalue()
    table = pa.table({
        "image": pa.array([{"bytes": png, "path": ""}],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "text": ["ا"],
        "FontWebName": ["SmokeFont"],
    })
    path = tmp_path / "tiny64.parquet"
    pq.write_table(table, path)
    charset = module.op.build_charset()
    index = {ch: i for i, ch in enumerate(charset) if i > 0}
    rows = module.load_rows(path, 288, index, val_stride=1, val_skip=1, val_size=1, img_h=64)
    assert len(rows) == 1
    assert tuple(rows[0][0].image.shape) == (1, 64, 288)

