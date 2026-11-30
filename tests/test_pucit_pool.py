"""kaggle/pucit_pool.py on a synthetic minimal workbook tree: no real data, no network."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "pucit_pool.py"
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _load_script():
    spec = importlib.util.spec_from_file_location("pucit_pool", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_xlsx(path: Path, rows: list[list[str]]) -> None:
    """Write a minimal workbook: shared strings plus Sheet1; row 1 is the header."""
    strings: list[str] = []
    sheet_rows = []
    for number, values in enumerate(rows, start=1):
        cells = []
        for col, value in zip("ABC", values, strict=True):
            if not value:
                continue
            if value not in strings:
                strings.append(value)
            cells.append(f'<c r="{col}{number}" t="s"><v>{strings.index(value)}</v></c>')
        sheet_rows.append(f'<row r="{number}">{"".join(cells)}</row>')
    sst = "".join(f'<si><t xml:space="preserve">{escape(s)}</t></si>' for s in strings)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml",
                   f'<workbook xmlns="{MAIN_NS}"><sheets>'
                   '<sheet name="Sheet1" sheetId="1" r:id="rId1" '
                   'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
                   "</sheets></workbook>")
        z.writestr("xl/sharedStrings.xml",
                   f'<sst xmlns="{MAIN_NS}" count="{len(strings)}" uniqueCount="{len(strings)}">'
                   f"{sst}</sst>")
        z.writestr("xl/worksheets/sheet1.xml",
                   f'<worksheet xmlns="{MAIN_NS}"><sheetData>{"".join(sheet_rows)}'
                   "</sheetData></worksheet>")


def _make_tree(root: Path) -> None:
    lines = root / "train_lines"
    lines.mkdir(parents=True)
    for name in ("1-1.png", "2-1.png", "3-1.png", "99-1.png"):
        Image.new("L", (16, 8), 255).save(lines / name)
    _write_xlsx(root / "train_labels_v2.xlsx", [
        ["Num", "Caption", "Revised"],
        ["1-1", "caption one", "revised one"],       # Revised preferred over Caption
        ["2-1", "fallback caption\n", ""],           # Revised empty -> Caption fallback
        ["3-1", "caption three", "revised three"],
        ["3-2", "caption missing", "revised missing"],  # image 3-2.png does not exist
    ])
    _write_xlsx(root / "test_labels_v2.xlsx", [
        ["Num", "Caption", "Revised"],
        ["99-1", "test caption", "test revised"],     # test split is counted, never converted
    ])


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_convert_is_writer_disjoint_and_prefers_revised(tmp_path, capsys):
    root, out = tmp_path / "Pucit", tmp_path / "out"
    _make_tree(root)
    module = _load_script()

    assert module.main(["--root", str(root), "--out-dir", str(out)]) == 0

    stdout = capsys.readouterr().out
    assert "rows read 4, kept 3, skipped 1 (missing image: 1)" in stdout
    assert "rows 1 counted" in stdout

    train = _read_jsonl(out / "pucit-train.jsonl")
    val = _read_jsonl(out / "pucit-val.jsonl")
    # Writers 1, 2, 3 kept -> sorted[::5] = [1] is val; 2 and 3 are train.
    assert [row["text"] for row in val] == ["revised one"]
    assert [row["text"] for row in train] == ["fallback caption", "revised three"]
    for row in train + val:
        assert list(row) == ["image", "text"]
        assert Path(row["image"]).is_absolute()
    assert val[0]["image"] == (root / "train_lines" / "1-1.png").resolve().as_posix()

    split = json.loads((out / "pucit-split.json").read_text(encoding="utf-8"))
    val_writers = set(split["splits"]["val"]["writers"])
    train_writers = set(split["splits"]["train"]["writers"])
    assert val_writers == {1}
    assert train_writers == {2, 3}
    assert not val_writers & train_writers
    assert split["test_rows_ignored"] == 1
    assert 99 not in val_writers | train_writers
    for name, key in (("pucit-train.jsonl", "train"), ("pucit-val.jsonl", "val")):
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert split["splits"][key]["sha256"] == digest
        assert split["splits"][key]["rows"] == len((out / name).read_text().splitlines())


def test_missing_input_is_an_io_error(tmp_path, capsys):
    module = _load_script()
    code = module.main(["--root", str(tmp_path / "absent"), "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert "error:" in capsys.readouterr().err
