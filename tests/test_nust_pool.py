"""kaggle/nust_pool.py on a synthetic 3-row tree: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "nust_pool.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("nust_pool", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_tree(root: Path) -> None:
    images = root / "Dataset" / "images"
    images.mkdir(parents=True)
    Image.new("L", (16, 8), 255).save(images / "0001.jpg")
    rows = [
        "Dataset/images/0001.jpg\tانکار نہیں\r\n",   # valid
        "Dataset/images/9999.jpg\tہمارے دفاتر\r\n",  # image missing
        "Dataset/images/0001.jpg\t   \r\n",          # empty label after strip
    ]
    (root / "train.txt").write_bytes("".join(rows).encode("utf-8"))
    (root / "val.txt").write_bytes(b"")


def test_convert_writes_valid_rows_and_skips_the_rest(tmp_path, capsys):
    root, out = tmp_path / "UHWR", tmp_path / "out"
    _make_tree(root)
    module = _load_script()

    assert module.main(["--root", str(root), "--out-dir", str(out)]) == 0

    stdout = capsys.readouterr().out
    assert "train: rows read 3, written 1" in stdout
    assert "missing image: 1" in stdout
    assert "empty label: 1" in stdout
    lines = (out / "nust-train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert list(row) == ["image", "text"]
    assert row["text"] == "انکار نہیں"
    assert Path(row["image"]).is_absolute()
    assert row["image"] == (root / "Dataset" / "images" / "0001.jpg").resolve().as_posix()
    assert (out / "nust-val.jsonl").read_text(encoding="utf-8") == ""


def test_missing_input_is_an_io_error(tmp_path, capsys):
    module = _load_script()
    code = module.main(["--root", str(tmp_path / "absent"), "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert "error:" in capsys.readouterr().err
