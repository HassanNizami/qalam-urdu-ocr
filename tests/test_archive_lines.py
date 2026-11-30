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
    "crop_std", "segment", "segments",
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
    # The white fixture has crop_std 0, so the CLI's default --min-std 8 would drop it.
    argv = ["--id", "fixture", "--out", str(out), "--rights", "NOT_IN_COPYRIGHT", "--max-pages", "5",
            "--min-std", "0"]

    assert archive_lines.main(argv) == 0
    assert len((out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert archive_lines.main(argv + ["--resume"]) == 0
    assert len((out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "skipped (resume" in capsys.readouterr().out


def _page_xml(width: int, lines: list[list[tuple]], page_number: int = 5, height: int = 300) -> bytes:
    """One DjVu page; each line is a list of (text, x1, y1, x2, y2) word boxes."""
    body = "".join(
        "<LINE>" + "".join(
            f'<WORD coords="{x1},{y1},{x2},{y2}" x-confidence="90">{text}</WORD>'
            for text, x1, y1, x2, y2 in words
        ) + "</LINE>"
        for words in lines
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<DjVuXML><BODY>'
        f'<OBJECT data="x" type="image/x.djvu" width="{width}" height="{height}">'
        f'<PARAM name="PAGE" value="fixture_{page_number:04d}.djvu"/>'
        f"<HIDDENTEXT>{body}</HIDDENTEXT></OBJECT></BODY></DjVuXML>"
    ).encode()


def _ledger_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_wide_gap_splits_line_into_segments(tmp_path, monkeypatch):
    _fake_fetch(monkeypatch, missing_pages=())
    # Two 2-word clusters on a 200 px page. Cluster A ends at x=90; cluster B starts gap px later.
    # 0.2 * 200 = 40 px gap must split; 0.01 * 200 = 2 px gap must not.
    for gap, name in ((40, "wide"), (2, "narrow")):
        start = 90 + gap
        xml = _page_xml(200, [[("ا", 10, 20, 50, 40), ("ب", 60, 20, 90, 40),
                               ("ج", start, 20, start + 30, 40), ("د", start + 35, 20, start + 65, 40)]])
        pages = archive_lines.parse_djvu(xml)
        out = tmp_path / name
        ledger_path = out / "ledger.jsonl"
        out.mkdir()
        with ledger_path.open("a", encoding="utf-8") as ledger:
            stats = archive_lines.convert_book(name, pages, "NOT_IN_COPYRIGHT", out, ledger, 10)
        rows = _ledger_rows(ledger_path)
        pngs = sorted(p.name for p in (out / name).glob("*.png"))
        if gap == 40:
            assert stats.split_counts == {2: 1}
            assert [r["text"] for r in rows] == ["ا ب", "ج د"]
            assert [(r["segment"], r["segments"]) for r in rows] == [(0, 2), (1, 2)]
            assert pngs == ["0005_L001_C1.png", "0005_L001_C2.png"]
            assert all(r["line_index"] == 1 for r in rows)
        else:
            assert stats.split_counts == {}
            assert [r["text"] for r in rows] == ["ا ب ج د"]
            assert [(r["segment"], r["segments"]) for r in rows] == [(0, 1)]
            assert pngs == ["0005_L001.png"]


def test_uniform_white_line_is_near_blank(tmp_path, monkeypatch):
    _fake_fetch(monkeypatch, missing_pages=())
    xml = _page_xml(200, [[("گھ", 10, 20, 60, 40), ("ک", 70, 20, 100, 40)]])
    pages = archive_lines.parse_djvu(xml)

    skip_dir = tmp_path / "skip"
    skip_dir.mkdir()
    with (skip_dir / "ledger.jsonl").open("a", encoding="utf-8") as ledger:
        stats = archive_lines.convert_book("blank", pages, "NOT_IN_COPYRIGHT", skip_dir, ledger, 10,
                                           min_std=8.0)
    assert stats.line_skips["near_blank"] == 1
    assert stats.pngs_written == 0
    assert list(skip_dir.glob("**/*.png")) == []
    assert _ledger_rows(skip_dir / "ledger.jsonl") == []

    keep_dir = tmp_path / "keep"
    keep_dir.mkdir()
    with (keep_dir / "ledger.jsonl").open("a", encoding="utf-8") as ledger:
        stats = archive_lines.convert_book("blank", pages, "NOT_IN_COPYRIGHT", keep_dir, ledger, 10,
                                           min_std=0.0)
    assert stats.line_skips["near_blank"] == 0
    assert stats.pngs_written == 1
    assert [p.name for p in (keep_dir / "blank").glob("*.png")] == ["0005_L001.png"]


def test_ledger_row_records_crop_std(tmp_path, monkeypatch):
    xml = _page_xml(200, [[("سلام", 10, 20, 60, 40), ("دنیا", 70, 20, 120, 40)]])
    pages = archive_lines.parse_djvu(xml)

    monkeypatch.setattr(archive_lines, "fetch_page_image",
                        lambda item, n: Image.effect_noise((200, 300), 64).convert("RGB"))
    out = tmp_path / "noisy"
    out.mkdir()
    with (out / "ledger.jsonl").open("a", encoding="utf-8") as ledger:
        archive_lines.convert_book("noisy", pages, "NOT_IN_COPYRIGHT", out, ledger, 10)
    (noisy,) = _ledger_rows(out / "ledger.jsonl")
    assert isinstance(noisy["crop_std"], float)
    assert round(noisy["crop_std"], 1) == noisy["crop_std"]
    assert noisy["crop_std"] > 8.0

    _fake_fetch(monkeypatch, missing_pages=())
    out = tmp_path / "white"
    out.mkdir()
    with (out / "ledger.jsonl").open("a", encoding="utf-8") as ledger:
        archive_lines.convert_book("white", pages, "NOT_IN_COPYRIGHT", out, ledger, 10)
    (white,) = _ledger_rows(out / "ledger.jsonl")
    assert white["crop_std"] == 0.0


def test_main_returns_1_when_xml_fetch_fails(tmp_path, monkeypatch):
    def fail(item):
        raise archive_lines.FetchError(f"{item}: boom")

    monkeypatch.setattr(archive_lines, "fetch_djvu_xml", fail)
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X"])
    assert code == 1
