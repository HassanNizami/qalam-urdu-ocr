"""kaggle/archive_lines.py on a hand-written DjVu XML fixture: no real data, no network."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from urllib.parse import quote, unquote

import pytest
from PIL import Image, ImageDraw

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "archive_lines.py"

LEDGER_KEYS = {
    "image", "text", "item", "page", "line_index", "x", "y", "w", "h", "word_count",
    "min_conf", "mean_conf", "image_w", "image_h", "source", "rights", "ocr_origin",
    "crop_std", "segment", "segments", "stored_w", "stored_h",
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


def _book_xml(pages: list[tuple[int, list[list[tuple]]]], width: int = 200, height: int = 300) -> bytes:
    """DjVu XML with one OBJECT per (page_number, lines); each line is a list of
    (text, x1, y1, x2, y2) word boxes."""
    objects = ""
    for page_number, lines in pages:
        body = "".join(
            "<LINE>" + "".join(
                f'<WORD coords="{x1},{y1},{x2},{y2}" x-confidence="90">{text}</WORD>'
                for text, x1, y1, x2, y2 in words
            ) + "</LINE>"
            for words in lines
        )
        objects += (
            f'<OBJECT data="x" type="image/x.djvu" width="{width}" height="{height}">'
            f'<PARAM name="PAGE" value="fixture_{page_number:04d}.djvu"/>'
            f"<HIDDENTEXT>{body}</HIDDENTEXT></OBJECT>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<DjVuXML><BODY>' + objects + "</BODY></DjVuXML>"
    ).encode()


def _page_xml(width: int, lines: list[list[tuple]], page_number: int = 5, height: int = 300) -> bytes:
    """One DjVu page; each line is a list of (text, x1, y1, x2, y2) word boxes."""
    return _book_xml([(page_number, lines)], width, height)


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


def _ink_fetch(item, page_number):
    """Page image with one black block at the top left; page 4 is a 404."""
    if page_number == 4:
        return None
    img = Image.new("RGB", (200, 300), "white")
    ImageDraw.Draw(img).rectangle((12, 22, 40 + page_number, 38), fill="black")
    return img


PARITY_XML = _book_xml([
    (2, [[("سلام", 10, 20, 50, 40), ("دنیا", 60, 20, 90, 40)],
         [("چھوٹی", 10, 60, 60, 80)]]),  # line 2 sits on white: near_blank
    (3, [[("ایک", 10, 20, 50, 40), ("سطر", 60, 20, 90, 40)],
         [("خالی", 10, 200, 60, 215)]]),  # on white: near_blank
    (4, [[("صفحہ", 10, 20, 50, 40)]]),  # 404 from _ink_fetch
])


def _files(root: Path, pattern: str) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob(pattern))}


def _row_key(row: dict) -> str:
    return json.dumps(row, sort_keys=True)


def test_workers_4_matches_sequential_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(archive_lines, "fetch_djvu_xml", lambda item: PARITY_XML)
    monkeypatch.setattr(archive_lines, "fetch_page_image", _ink_fetch)
    runs = {}
    for workers in (1, 4):
        out = tmp_path / f"w{workers}"
        assert archive_lines.run(["fixture"], out, "NOT_IN_COPYRIGHT", 10, False, False,
                                 min_std=8.0, workers=workers) == 0
        runs[workers] = (out, capsys.readouterr().out)
    (seq, seq_summary), (par, par_summary) = runs[1], runs[4]

    assert seq_summary == par_summary
    assert "pngs_written=2" in seq_summary and "near_blank=2" in seq_summary
    assert "404s=1 [4]" in seq_summary
    assert sorted(_files(seq, "*.png")) == ["fixture/0002_L001.png", "fixture/0003_L001.png"]
    assert _files(seq, "*.png") == _files(par, "*.png")
    assert _files(seq, "*.txt") == _files(par, "*.txt")

    seq_rows = _ledger_rows(seq / "ledger.jsonl")
    par_rows = _ledger_rows(par / "ledger.jsonl")
    assert len(seq_rows) == 2
    assert sorted(seq_rows, key=_row_key) == sorted(par_rows, key=_row_key)
    assert par_rows == seq_rows  # the calling thread writes rows in page order


def test_shard_splits_ids_and_writes_shard_ledgers(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(archive_lines, "fetch_djvu_xml", lambda item: PARITY_XML)
    monkeypatch.setattr(archive_lines, "fetch_page_image", _ink_fetch)
    ids = ["fx-a", "fx-b", "fx-c", "fx-d", "fx-e"]
    id_args = [arg for item in ids for arg in ("--id", item)]
    out = tmp_path / "out"
    shard_items = {}
    for k, expected_count in ((1, 3), (2, 2)):
        argv = id_args + ["--out", str(out), "--rights", "NOT_IN_COPYRIGHT", "--shard", f"{k}/2"]
        assert archive_lines.main(argv) == 0
        assert f"shard {k}/2: {expected_count} ids" in capsys.readouterr().out
        shard_items[k] = {r["item"] for r in _ledger_rows(out / f"ledger-shard{k}.jsonl")}
    assert shard_items == {1: {"fx-a", "fx-c", "fx-e"}, 2: {"fx-b", "fx-d"}}
    assert not (out / "ledger.jsonl").exists()


@pytest.mark.parametrize("bad", ["0/2", "3/2", "1", "a/b", "1/0"])
def test_shard_argument_rejects_bad_values(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        archive_lines._shard(bad)


def _half_black_page(width: int, height: int) -> Image.Image:
    """Left half black, right half white: a line crop over it has a large grayscale stddev."""
    img = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(img).rectangle((0, 0, width // 2, height), fill="black")
    return img


def _cli_book(tmp_path, monkeypatch, xml: bytes, page_image: Image.Image, extra: list[str]) -> Path:
    monkeypatch.setattr(archive_lines, "fetch_djvu_xml", lambda item: xml)
    monkeypatch.setattr(archive_lines, "fetch_page_image", lambda item, n: page_image)
    out = tmp_path / "out"
    argv = ["--id", "fixture", "--out", str(out), "--rights", "NOT_IN_COPYRIGHT",
            "--min-std", "8", *extra]
    assert archive_lines.main(argv) == 0
    return out


# Word boxes (12,22)-(308,138) grow by MARGIN_PX=2 to a 300 x 120 crop at (10,20)-(310,140).
TALL_XML = _page_xml(400, [[("متن", 12, 22, 308, 138)]])
# Word boxes (12,22)-(108,58) give a 100 x 40 crop, shorter than the target height.
SHORT_XML = _page_xml(200, [[("چھوٹا", 12, 22, 108, 58)]])


def test_save_height_downscales_keeps_aspect(tmp_path, monkeypatch):
    out = _cli_book(tmp_path, monkeypatch, TALL_XML, _half_black_page(400, 300),
                    ["--save-height", "64"])
    (row,) = _ledger_rows(out / "ledger.jsonl")
    stored = Image.open(out / row["image"])
    assert stored.size == (160, 64)
    assert (stored.width, stored.height) == (row["stored_w"], row["stored_h"]) == (160, 64)
    # The canvas fields keep the native crop size; only the stored image shrinks.
    assert (row["w"], row["h"]) == (300, 120)
    assert row["image"] == "fixture/0005_L001.png"
    assert row["crop_std"] > 8.0


def test_save_height_never_upscales(tmp_path, monkeypatch):
    out = _cli_book(tmp_path, monkeypatch, SHORT_XML, _half_black_page(200, 300),
                    ["--save-height", "64"])
    (row,) = _ledger_rows(out / "ledger.jsonl")
    assert (row["w"], row["h"]) == (100, 40)
    assert Image.open(out / row["image"]).size == (100, 40)
    assert (row["stored_w"], row["stored_h"]) == (100, 40)


def test_default_save_height_keeps_native_size(tmp_path, monkeypatch):
    out = _cli_book(tmp_path, monkeypatch, TALL_XML, _half_black_page(400, 300), [])
    (row,) = _ledger_rows(out / "ledger.jsonl")
    assert Image.open(out / row["image"]).size == (300, 120)
    assert (row["stored_w"], row["stored_h"]) == (300, 120)
    assert row["image"].endswith(".png")


def test_save_format_jpg_writes_readable_rgb_jpeg(tmp_path, monkeypatch):
    out = _cli_book(tmp_path, monkeypatch, TALL_XML, _half_black_page(400, 300),
                    ["--save-height", "64", "--save-format", "jpg"])
    (row,) = _ledger_rows(out / "ledger.jsonl")
    assert row["image"] == "fixture/0005_L001.jpg"
    assert sorted(p.name for p in (out / "fixture").iterdir()) == ["0005_L001.jpg", "0005_L001.txt"]
    with Image.open(out / row["image"]) as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"
        assert img.size == (160, 64)
        img.load()
    assert (row["stored_w"], row["stored_h"]) == (160, 64)


def test_save_format_jpg_ignores_existing_png(tmp_path, monkeypatch):
    out = _cli_book(tmp_path, monkeypatch, TALL_XML, _half_black_page(400, 300), [])
    assert [p.name for p in (out / "fixture").glob("*.png")] == ["0005_L001.png"]
    # A jpg run keys "already present" on .jpg files, so the PNG does not stop it.
    argv = ["--id", "fixture", "--out", str(out), "--rights", "NOT_IN_COPYRIGHT",
            "--min-std", "8", "--save-format", "jpg"]
    assert archive_lines.main(argv) == 0
    assert (out / "fixture" / "0005_L001.jpg").is_file()
    assert len(_ledger_rows(out / "ledger.jsonl")) == 2


def test_save_height_rejects_negative(capsys):
    with pytest.raises(SystemExit):
        archive_lines.main(["--id", "fixture", "--out", "x", "--rights", "X", "--save-height", "-1"])
    assert "must be >= 0" in capsys.readouterr().err


def test_save_height_keeps_near_blank_test_on_native_pixels(tmp_path, monkeypatch):
    # Uniform white crop: dropped as near_blank at native size, with or without --save-height.
    xml = _page_xml(200, [[("گھ", 10, 20, 60, 40), ("ک", 70, 20, 100, 40)]])
    pages = archive_lines.parse_djvu(xml)
    monkeypatch.setattr(archive_lines, "fetch_page_image",
                        lambda item, n: Image.new("RGB", (200, 300), "white"))
    for height in (0, 16):
        out = tmp_path / f"h{height}"
        out.mkdir()
        with (out / "ledger.jsonl").open("a", encoding="utf-8") as ledger:
            stats = archive_lines.convert_book("blank", pages, "NOT_IN_COPYRIGHT", out, ledger, 10,
                                               min_std=8.0, save_height=height)
        assert stats.line_skips["near_blank"] == 1
        assert list(out.glob("**/*.png")) == []


DJVU_NAME = "10=Begmaat e Bhopal.Urdu،، بھوپال کی دس بیگمات ،، اردو, 1860_djvu.xml"


def _record_djvu_gets(monkeypatch, missing: bool = False) -> list[str]:
    """Record every XML URL requested; serve DJVU_XML, or None (404) when missing."""
    urls: list[str] = []

    def fake_get(url):
        urls.append(url)
        return None if missing else DJVU_XML.encode("utf-8")

    monkeypatch.setattr(archive_lines, "_get", fake_get)
    return urls


def test_default_djvu_url_is_id_named(tmp_path, monkeypatch):
    urls = _record_djvu_gets(monkeypatch)
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X", "--dry-run"])
    assert code == 0
    assert urls == [f"{archive_lines.ARCHIVE_BASE}/fixture/fixture_djvu.xml"]


def test_djvu_url_is_used_verbatim(tmp_path, monkeypatch):
    urls = _record_djvu_gets(monkeypatch)
    url = "https://example.org/some dir/a%20b.xml?x=1&y=2"
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X",
                               "--dry-run", "--djvu-url", url])
    assert code == 0
    assert urls == [url]


def test_djvu_name_is_url_quoted_into_download_url(tmp_path, monkeypatch):
    urls = _record_djvu_gets(monkeypatch)
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X",
                               "--dry-run", "--djvu-name", DJVU_NAME])
    assert code == 0
    (url,) = urls
    assert url == f"{archive_lines.ARCHIVE_BASE}/fixture/{quote(DJVU_NAME, safe='')}"
    assert unquote(url) == f"{archive_lines.ARCHIVE_BASE}/fixture/{DJVU_NAME}"
    assert " " not in url and "%3D" in url and "%2C" in url and "%20" in url


def test_djvu_url_and_name_together_exit_2(tmp_path, monkeypatch, capsys):
    urls = _record_djvu_gets(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X",
                            "--dry-run", "--djvu-url", "https://example.org/a.xml",
                            "--djvu-name", "a.xml"])
    assert excinfo.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert urls == []


def test_djvu_flag_with_two_ids_exit_2(tmp_path, monkeypatch, capsys):
    urls = _record_djvu_gets(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        archive_lines.main(["--id", "fx-a", "--id", "fx-b", "--out", str(tmp_path), "--rights", "X",
                            "--dry-run", "--djvu-name", "a.xml"])
    assert excinfo.value.code == 2
    assert "exactly one --id" in capsys.readouterr().err
    assert urls == []


def test_resolved_djvu_url_is_logged_in_summary(tmp_path, monkeypatch, capsys):
    urls = _record_djvu_gets(monkeypatch)
    _fake_fetch(monkeypatch, missing_pages=())
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X",
                               "--max-pages", "1", "--min-std", "0", "--djvu-name", DJVU_NAME])
    assert code == 0
    (url,) = urls
    assert f"fixture: djvu_xml={url} " in capsys.readouterr().out


def test_missing_djvu_xml_failure_names_the_url(tmp_path, monkeypatch, capsys):
    urls = _record_djvu_gets(monkeypatch, missing=True)
    code = archive_lines.main(["--id", "fixture", "--out", str(tmp_path), "--rights", "X",
                               "--dry-run", "--djvu-url", "https://example.org/missing.xml"])
    assert code == 1
    assert urls == ["https://example.org/missing.xml"]
    assert "404) at https://example.org/missing.xml" in capsys.readouterr().err
