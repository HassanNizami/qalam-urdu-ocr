"""kaggle/alto_lines.py on a hand-written ALTO fixture: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "alto_lines.py"

ALTO = """<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Layout><Page WIDTH="100" HEIGHT="100">
    <PrintSpace>
      <TextBlock>
        <TextLine HPOS="10" VPOS="20" WIDTH="50" HEIGHT="30">
          <String CONTENT="سلام" HPOS="10" VPOS="20" WIDTH="20" HEIGHT="30"/>
          <String CONTENT="دنیا" HPOS="35" VPOS="20" WIDTH="25" HEIGHT="30"/>
        </TextLine>
        <TextLine HPOS="10" VPOS="60" WIDTH="50" HEIGHT="5">
          <String CONTENT="چھوٹی" HPOS="10" VPOS="60" WIDTH="50" HEIGHT="5"/>
        </TextLine>
        <TextLine HPOS="10" VPOS="70" WIDTH="50" HEIGHT="20">
          <String CONTENT="" HPOS="10" VPOS="70" WIDTH="50" HEIGHT="20"/>
        </TextLine>
        <TextLine HPOS="0" VPOS="0" WIDTH="20" HEIGHT="12">
          <String CONTENT="ب" HPOS="0" VPOS="0" WIDTH="20" HEIGHT="12"/>
        </TextLine>
      </TextBlock>
    </PrintSpace>
  </Page></Layout>
</alto>
"""


def _load_script():
    spec = importlib.util.spec_from_file_location("alto_lines", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_pair(book_dir: Path, stem: str) -> None:
    book_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), "white").save(book_dir / f"{stem}.jpg", "JPEG")
    (book_dir / f"{stem}.xml").write_text(ALTO, encoding="utf-8")


def test_parse_alto_text_and_geometry(tmp_path):
    mod = _load_script()
    _make_pair(tmp_path, "page_0001")
    lines = mod.parse_alto(tmp_path / "page_0001.xml")
    assert [line.index for line in lines] == [1, 2, 3, 4]
    assert lines[0].text == "سلام دنیا"
    assert lines[0].geometry == (10, 20, 50, 30)
    assert lines[2].text == ""


def test_skip_reasons(tmp_path):
    mod = _load_script()
    _make_pair(tmp_path, "page_0001")
    lines = mod.parse_alto(tmp_path / "page_0001.xml")
    reasons = [mod.line_skip_reason(line) for line in lines]
    assert reasons == [None, "short_height", "empty_text", None]


def test_crop_has_margin_and_clamps(tmp_path):
    mod = _load_script()
    # 2 px horizontal margin on both sides: hpos 10, width 50 -> x 8..62.
    assert mod.crop_box((10, 20, 50, 30), 100, 100) == (8, 20, 62, 50)
    # Clamped at the left and top edges.
    assert mod.crop_box((0, -3, 20, 12), 100, 100) == (0, 0, 22, 9)


def test_convert_writes_crop_and_transcript(tmp_path):
    mod = _load_script()
    repo = tmp_path / "repo"
    out = tmp_path / "out"
    _make_pair(repo / "ur" / "baseline" / "book_a", "page_0001")
    _make_pair(repo / "ur" / "baseline" / "book_a", "page_0002")
    stats = mod.convert(repo, out, max_books=1, max_pages=1)

    assert stats["books"] == 1
    assert stats["pages"] == 1  # page_0002 is beyond --max-pages-per-book
    assert stats["lines_seen"] == 4
    assert stats["lines_written"] == 2
    assert stats["line_skips"] == {"empty_text": 1, "short_height": 1}
    assert stats["mean_text_chars"] == 5.0  # "سلام دنیا" (9 chars) and "ب" (1 char)
    assert not (out / "book_a" / "page_0002_L001.png").exists()

    png = out / "book_a" / "page_0001_L001.png"
    assert Image.open(png).size == (54, 30)  # 50 + 2*2 wide, 30 tall
    txt = (out / "book_a" / "page_0001_L001.txt").read_text(encoding="utf-8")
    assert txt == "سلام دنیا"
    assert (out / "book_a" / "page_0001_L004.txt").read_text(encoding="utf-8") == "ب"


def test_main_prints_json_summary(tmp_path, capsys):
    mod = _load_script()
    repo = tmp_path / "repo"
    _make_pair(repo / "ur" / "baseline" / "book_a", "page_0001")
    rc = mod.main([
        "--repo-root", str(repo), "--out", str(tmp_path / "out"),
        "--max-books", "1", "--max-pages-per-book", "1",
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["lines_written"] == 2
