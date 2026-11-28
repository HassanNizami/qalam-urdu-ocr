"""kaggle/make_clean_dev.py on a fake UTRSet-Real fixture: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "make_clean_dev.py"

GOOD = "یہ ایک مکمل سطر ہے جو بیس حروف سے لمبی ہے"  # over 20 characters
SHORT = "چھوٹی سطر"


def _load_script():
    spec = importlib.util.spec_from_file_location("make_clean_dev", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fixture(root: Path, split: str, labels: dict[str, str]) -> None:
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / split).mkdir(parents=True, exist_ok=True)
    for stem, text in labels.items():
        (root / "labels" / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")
        Image.new("L", (40, 32), 255).save(root / split / f"{stem}.jpg")


def _twelve_lines(root: Path) -> None:
    """val/ has 8 usable lines (2 empty, 2 short) plus 2 more so 12 labels exist in total."""
    val = {f"v-{i:02d}_0": GOOD + f" {i}" for i in range(8)}
    val.update({"v-08_0": "", "v-09_0": "", "v-10_0": SHORT, "v-11_0": SHORT})
    _fixture(root, "val", val)


def test_make_clean_dev_writes_rows_with_existing_images(tmp_path):
    module = _load_script()
    root = tmp_path / "utrset-real"
    _twelve_lines(root)
    out = tmp_path / "dev.jsonl"

    assert module.main(["--root", str(root), "--out", str(out), "--rows", "5"]) == 0

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5
    assert len({row["image"] for row in rows}) == 5
    for row in rows:
        assert Path(row["image"]).is_absolute()
        assert Path(row["image"]).exists(), row
        assert len(row["text"]) >= 20, row
        assert "/val/" in row["image"]


def test_make_clean_dev_falls_back_to_train_when_val_is_short(tmp_path):
    module = _load_script()
    root = tmp_path / "utrset-real"
    _twelve_lines(root)  # val: 8 usable < 9 requested
    _fixture(root, "train", {f"t-{i:02d}_0": GOOD + f" t{i}" for i in range(10)})
    out = tmp_path / "dev.jsonl"

    assert module.main(["--root", str(root), "--out", str(out), "--rows", "9"]) == 0

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 9
    assert all("/train/" in row["image"] and Path(row["image"]).exists() for row in rows)


def test_make_clean_dev_refuses_too_few_usable_lines(tmp_path):
    module = _load_script()
    root = tmp_path / "utrset-real"
    _twelve_lines(root)
    with pytest.raises(SystemExit, match="need 50"):
        module.main(["--root", str(root), "--out", str(tmp_path / "x.jsonl"), "--rows", "50"])
