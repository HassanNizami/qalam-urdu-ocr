"""kaggle/archive_lines.py on a hand-written DjVu XML fixture: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "archive_lines.py"

LEDGER_KEYS = {
    "image", "text", "item", "page", "line_index", "x", "y", "w", "h", "word_count",
    "min_conf", "mean_conf", "image_w", "image_h", "source", "rights", "ocr_origin",
}

# Page 2: two real lines. Page 3: an empty-text line, a line whose box is
# unusable (x2 == x1), and one real two-word line. Page size 200 x 300.
DJVU_XML = """<?xml version="1.0" encoding="UTF-8"?>
<DjVuXML>
<BODY>
<OBJECT data="fixture_0002.djvu" type="image/x.djvu" width="200" height="300">
<PARAM name="PAGE" value="fixture_0002.djvu"/>
<HIDDENTEXT><PAGECOLUMN><REGION><PARAGRAPH>
<LINE><WORD coords="10,20,60,40" x-confidence="90">سلام</WORD><WORD coords="70,22,120,41" x-confidence="48">دنیا</WORD><WORD coords="130,20,180,40" x-confidence="70">ب</WORD></LINE>
<LINE><WORD coords="10,60,80,75" x-confidence="30">چھوٹی</WORD><WORD coords="90,60,150,76" x-confidence="20">لائن</WORD></LINE>
</PARAGRAPH></REGION></PAGECOLUMN></HIDDENTEXT>
</OBJECT>
<OBJECT data="fixture_0003.djvu" type="image/x.djvu" width="200" height="300">
<PARAM name="PAGE" value="fixture_0003.djvu"/>
<HIDDENTEXT><PAGECOLUMN><REGION><PARAGRAPH>
<LINE><WORD coords="0,0,10,10">   </WORD></LINE>
<LINE><WORD coords="5,5,5,9">bad</WORD></LINE>
<LINE><WORD coords="10,100,50,120" x-confidence="80">ایک</WORD><WORD coords="55,120,90,100" x-confidence="90">سطر</WORD></LINE>
</PARAGRAPH></REGION></PAGECOLUMN></HIDDENTEXT>
</OBJECT>
</BODY>
</DjVuXML>
"""


def _load_script():
    spec = importlib.util.spec_from_file_location("archive_lines", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


archive_lines = _load_script()


def _white_page(page) -> Image.Image:
    return Image.new("RGB", (page.width, page.height), "white")


def _fake_fetch(monkeypatch, missing_pages=(3,)):
    """Serve a white page image for every page except the 404 ones."""

    def fake(item, page_number):
        if page_number in missing_pages:
            return None
        return Image.new("RGB", (200, 300), "white")

    monkeypatch.setattr(archive_lines, "fetch_page_image", fake)


def test_parse_djvu_pages_lines_and_words():
    pages = archive_lines.parse_djvu(DJVU_XML.encode("utf-8"))

    assert [p.page_number for p in pages] == [2, 3]
    assert all((p.width, p.height) == (200, 300) for p in pages)
    page2, page3 = pages
    assert len(page2.lines) == 2
    assert [w.text for w in page2.lines[0]] == ["سلام", "دنیا", "ب"]
    assert page2.lines[0][0][1:5] == (10, 20, 60, 40)
    assert page2.lines[0][1].conf == 48
    assert archive_lines.line_text(page2.lines[0]) == "سلام دنیا ب"
    assert archive_lines.line_text(page2.lines[1]) == "چھوٹی لائن"
    # Line index stays aligned with the XML: the whitespace line and the bad-box line are [].
    assert len(page3.lines) == 3
    assert page3.lines[0] == [] and page3.lines[1] == []
    assert archive_lines.line_text(page3.lines[2]) == "ایک سطر"
    # y1 > y2 in the XML is normalised to the geometric box.
    assert page3.lines[2][1][1:5] == (55, 100, 90, 120)


def test_crop_line_grows_by_margin_and_clamps():
    img = Image.new("RGB", (100, 100), "white")
    assert archive_lines.crop_line(img, (10, 10, 30, 40)).size == (24, 34)
    assert archive_lines.crop_line(img, (0, 0, 20, 20)).size == (22, 22)
    assert archive_lines.crop_line(img, (90, 95, 100, 100)).size == (12, 7)
    with pytest.raises(ValueError):
        archive_lines.crop_line(img, (150, 150, 160, 160))


def test_writer_rows_match_files_and_404_is_skipped(tmp_path, monkeypatch):
    _fake_fetch(monkeypatch, missing_pages=(3,))
    pages = archive_lines.parse_djvu(DJVU_XML.encode("utf-8"))
    ledger_path = tmp_path / "ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as ledger:
        stats = archive_lines.convert_book("fixture", pages, "NOT_IN_COPYRIGHT", tmp_path, ledger, 10)

    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    pngs = sorted((tmp_path / "fixture").glob("*.png"))
    txts = sorted((tmp_path / "fixture").glob("*.txt"))

    assert stats.not_found == [3]
    assert stats.pngs_written == len(rows) == len(pngs) == 2
    assert [p.stem for p in pngs] == [t.stem for t in txts] == ["0002_L001", "0002_L002"]
    for txt in txts:
        assert txt.read_text(encoding="utf-8").strip() != ""
    assert [r["text"] for r in rows] == ["سلام دنیا ب", "چھوٹی لائن"]
    assert all((tmp_path / r["image"]).is_file() for r in rows)
    assert all(set(r) == LEDGER_KEYS for r in rows)
    assert rows[0]["rights"] == "NOT_IN_COPYRIGHT"
    assert rows[0]["ocr_origin"] == "djvu"
    assert rows[0]["source"] == "archive.org-djvu"
    assert rows[0]["page"] == 2 and rows[0]["line_index"] == 1
    assert rows[0]["word_count"] == 3
    assert rows[0]["min_conf"] == 48 and rows[0]["mean_conf"] == round((90 + 48 + 70) / 3, 2)
    assert (rows[0]["image_w"], rows[0]["image_h"]) == (200, 300)


def test_rerun_does_not_duplicate_ledger_rows(tmp_path, monkeypatch):
    _fake_fetch(monkeypatch, missing_pages=(3,))
    pages = archive_lines.parse_djvu(DJVU_XML.encode("utf-8"))
    ledger_path = tmp_path / "ledger.jsonl"
    for _ in range(2):
        with ledger_path.open("a", encoding="utf-8") as ledger:
            stats = archive_lines.convert_book("fixture", pages, "NOT_IN_COPYRIGHT", tmp_path, ledger, 10)
    assert stats.already_present == 2 and stats.pngs_written == 0
    assert len(ledger_path.read_text(encoding="utf-8").splitlines()) == 2


def test_dry_run_fetches_nothing(tmp_path, monkeypatch):
    def boom(item, page_number):
        raise AssertionError("dry run must not fetch page images")

    monkeypatch.setattr(archive_lines, "fetch_page_image", boom)
    pages = archive_lines.parse_djvu(DJVU_XML.encode("utf-8"))
    stats = archive_lines.convert_book("fixture", pages, "NOT_IN_COPYRIGHT", tmp_path, None, 10)
    assert stats.lines_kept == 3 and stats.images_fetched == 0 and stats.pngs_written == 0
    assert not (tmp_path / "fixture").exists()


def test_main_writes_ledger_then_resume_skips(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(archive_lines, "fetch_djvu_xml", lambda item: DJVU_XML.encode("utf-8"))
    _fake_fetch(monkeypatch, missing_pages=(3,))
    out = tmp_path / "out"
    argv = ["--id", "fixture", "--out", str(out), "--rights", "NOT_IN_COPYRIGHT", "--max-pages", "5"]

    assert archive_lines.main(argv) == 0
    assert len((out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert archive_lines.main(argv + ["--resume"]) == 0
    assert len((out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "skipped (resume" in capsys.readouterr().out


def test_main_returns_1_when_xml_fetch_fails(tmp_path, monkeypatch):
    def fail(item):
        raise archive_lines.FetchError(f"{item}: boom")

    monkeypatch.setattr(archive_lines, "fetch_djvu_xml", fail)
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X"])
    assert code == 1
