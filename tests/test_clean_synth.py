"""Offline tests for the clean multi-font synthetic generator and evaluator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from conftest import requires_fonts
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAKE_SCRIPT = ROOT / "kaggle" / "make_clean_synth.py"
EVAL_SCRIPT = ROOT / "kaggle" / "eval_clean_synth.py"

TRAIN_TEXTS = [
    "سلام", "سلام علیکم", "یہ ایک سطر ہے", "اردو زبان", "کتاب اور قلم",
    "صبح بخیر", "دنیا خوبصورت ہے", "ہم سب پڑھتے ہیں", "میرا نام علی ہے",
    "آج موسم اچھا ہے", "والد اور والدہ", "بچے کھیل رہے ہیں",
]
EXCLUDED_TEXTS = ["دریا کا پانی", "پہاڑ بلند ہیں", "چاند رات",
                  "سورج نکلا", "شہر بڑا ہے", "گاؤں چھوٹا ہے"]


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_mmu_parquet(path: Path, texts: list[str]) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import io

    buffer = io.BytesIO()
    Image.new("L", (128, 32), 255).save(buffer, format="PNG")
    png = buffer.getvalue()
    table = pa.table({
        "image": pa.array([{"bytes": png, "path": ""} for _ in texts],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "text": pa.array(texts, type=pa.string()),
    })
    pq.write_table(table, path)


def _read_clean_parquet(path: Path) -> list[dict[str, object]]:
    pq = pytest.importorskip("pyarrow.parquet")
    table = pq.ParquetFile(path).read()
    images = table.column("image").to_pylist()
    texts = table.column("text").to_pylist()
    fonts = table.column("FontWebName").to_pylist()
    rows = []
    for image, text, font in zip(images, texts, fonts, strict=True):
        import io

        with Image.open(io.BytesIO(image["bytes"])) as pil:
            size = pil.size
        rows.append({"size": size, "text": text, "font": font})
    return rows


@requires_fonts
def test_make_clean_synth_writes_disjoint_balanced_parquets(tmp_path: Path):
    from qalam_ocr.data import fonts as font_mod

    module = _load_script(MAKE_SCRIPT, "make_clean_synth_test")
    if set(module.FONT_KEYS) - set(font_mod.available_fonts()):
        pytest.skip("not all six cached OFL fonts are installed")
    data = tmp_path / "mmu.parquet"
    _write_mmu_parquet(data, TRAIN_TEXTS + EXCLUDED_TEXTS)
    excluded = tmp_path / "excluded.txt"
    excluded.write_text("\n".join(EXCLUDED_TEXTS) + "\n", encoding="utf-8")
    train = tmp_path / "train.parquet"
    evalset = tmp_path / "eval.parquet"

    original_font = font_mod.load_font
    assert module.main([
        "--data", str(data), "--excluded-text-file", str(excluded),
        "--out-train", str(train), "--out-eval", str(evalset),
        "--train-lines", "12", "--eval-per-font", "1", "--seed", "11",
    ]) == 0
    assert font_mod.load_font is original_font

    train_rows = _read_clean_parquet(train)
    eval_rows = _read_clean_parquet(evalset)
    assert len(train_rows) == 12
    assert len(eval_rows) == 6
    assert all(row["size"][1] == 64 for row in train_rows + eval_rows)
    assert {row["text"] for row in eval_rows} <= set(EXCLUDED_TEXTS)
    assert {row["text"] for row in train_rows}.isdisjoint(set(EXCLUDED_TEXTS))
    assert len({row["text"] for row in train_rows}) == 12
    for font in module.FONT_KEYS:
        assert sum(1 for row in train_rows if row["font"] == font) == 2
        assert sum(1 for row in eval_rows if row["font"] == font) == 1

    manifest = json.loads(evalset.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_rows"] == 12
    assert manifest["eval_rows"] == 6
    assert manifest["excluded_texts"] == len(EXCLUDED_TEXTS)
    assert manifest["img_h"] == 64
    assert manifest["locked_test_access"] is False
    assert manifest["out_train_sha256"] == module.sha256_file(train)
    assert manifest["out_eval_sha256"] == module.sha256_file(evalset)


@requires_fonts
def test_make_clean_synth_is_deterministic(tmp_path: Path):
    from qalam_ocr.data import fonts as font_mod

    module = _load_script(MAKE_SCRIPT, "make_clean_synth_repro")
    if set(module.FONT_KEYS) - set(font_mod.available_fonts()):
        pytest.skip("not all six cached OFL fonts are installed")
    data = tmp_path / "mmu.parquet"
    _write_mmu_parquet(data, TRAIN_TEXTS + EXCLUDED_TEXTS)
    excluded = tmp_path / "excluded.txt"
    excluded.write_text("\n".join(EXCLUDED_TEXTS) + "\n", encoding="utf-8")
    outputs = []
    for index in range(2):
        train = tmp_path / f"train-{index}.parquet"
        evalset = tmp_path / f"eval-{index}.parquet"
        assert module.main([
            "--data", str(data), "--excluded-text-file", str(excluded),
            "--out-train", str(train), "--out-eval", str(evalset),
            "--train-lines", "6", "--eval-per-font", "1", "--seed", "23",
        ]) == 0
        outputs.append((module.sha256_file(train), module.sha256_file(evalset)))
    assert outputs[0] == outputs[1]


def test_eval_clean_synth_uses_checkpoint_metadata_and_adaptive_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from qalam_ocr.engine.hrnet_ctc import build_charset

    module = _load_script(EVAL_SCRIPT, "eval_clean_synth_test")
    charset = build_charset()

    class _BlankModel(torch.nn.Module):
        img_h = 64
        img_w = 160

        def forward(self, batch):
            width = max(1, batch.shape[3] // 4)
            logits = torch.zeros(batch.shape[0], width, len(charset))
            logits[:, :, 0] = 1.0
            return logits

    import qalam_ocr.engine.owned_recogniser as owned_recogniser

    monkeypatch.setattr(
        owned_recogniser, "load_owned_checkpoint",
        lambda path, device: (_BlankModel(), charset))
    checkpoint = tmp_path / "tiny.pt"
    checkpoint.write_bytes(b"stub checkpoint; loader monkeypatched")

    import io

    buffer = io.BytesIO()
    Image.new("L", (300, 64), 255).save(buffer, format="PNG")
    table = pa.table({
        "image": pa.array([{"bytes": buffer.getvalue(), "path": ""}],
                          type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "text": ["ا"],
        "FontWebName": ["TestFont"],
    })
    data = tmp_path / "eval.parquet"
    pq.write_table(table, data)
    out = tmp_path / "result.json"
    assert module.main([
        "--checkpoint", str(checkpoint), "--data", str(data), "--out", str(out),
    ]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["imgH"] == 64
    assert result["imgW"] == 160
    assert result["adaptive_width"] is True
    assert result["rows"] == 1
    assert result["skipped_rows"] == 0
    assert result["max_batch_width"] == 320
    assert result["per_font"]["TestFont"]["rows"] == 1
    assert result["locked_test_access"] is False
