"""kaggle/djvu_stats.py on hand-written DjVu XML: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.parse
from pathlib import Path

KAGGLE = Path(__file__).resolve().parents[1] / "kaggle"
if str(KAGGLE) not in sys.path:
    sys.path.insert(0, str(KAGGLE))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


djvu_stats = _load_script("djvu_stats")

# Two usable pages. Page 1: line boxes h=40 w=90 and h=60 w=190, a blank-text line
# and a line whose only word has an unusable box (both dropped by parse_djvu).
# Page 2: one two-word line, boxes 10,10..60,90 and 70,20..110,80, union h=80 w=100.
# DPI 300 on page 1 and 600 on page 2 (median 450).
DJVU_XML = """<?xml version="1.0" encoding="UTF-8"?>
<DjVuXML>
<BODY>
<OBJECT data="fixture_0001.djvu" type="image/x.djvu" width="1000" height="1000">
<PARAM name="PAGE" value="fixture_0001.djvu"/>
<PARAM name="DPI" value="300"/>
<HIDDENTEXT><PAGECOLUMN><REGION><PARAGRAPH>
<LINE><WORD coords="10,10,100,50" x-confidence="90">ایک</WORD></LINE>
<LINE><WORD coords="10,100,200,160" x-confidence="80">دوسری</WORD></LINE>
<LINE><WORD coords="0,0,10,10"> </WORD></LINE>
<LINE><WORD coords="5,5,5,9">bad</WORD></LINE>
</PARAGRAPH></REGION></PAGECOLUMN></HIDDENTEXT>
</OBJECT>
<OBJECT data="fixture_0002.djvu" type="image/x.djvu" width="1000" height="1000">
<PARAM name="PAGE" value="fixture_0002.djvu"/>
<PARAM name="DPI" value="600"/>
<HIDDENTEXT><PAGECOLUMN><REGION><PARAGRAPH>
<LINE><WORD coords="10,10,60,90">کتاب</WORD><WORD coords="70,20,110,80">ہے</WORD></LINE>
</PARAGRAPH></REGION></PAGECOLUMN></HIDDENTEXT>
</OBJECT>
</BODY>
</DjVuXML>
"""

# One page with a size, a DPI and no LINE at all.
NO_LINE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<DjVuXML>
<BODY>
<OBJECT data="blank.djvu" type="image/x.djvu" width="800" height="1000">
<PARAM name="PAGE" value="blank_0001.djvu"/>
<PARAM name="DPI" value="400"/>
<HIDDENTEXT/>
</OBJECT>
</BODY>
</DjVuXML>
"""

NULL_ROW = {
    "identifier": "seen", "ok": False, "pages": None, "lines": None, "median_h": None,
    "p10_h": None, "p90_h": None, "median_w": None, "median_dpi": None, "error": "timeout",
}


def _fake_fetch(xml_bytes: bytes):
    calls: list[tuple[str, str | None]] = []

    def fetch(identifier: str, djvu_url: str | None = None) -> bytes:
        calls.append((identifier, djvu_url))
        return xml_bytes

    return fetch, calls


def test_known_line_boxes_give_known_medians(tmp_path):
    out = tmp_path / "out.jsonl"
    fetch, calls = _fake_fetch(DJVU_XML.encode())
    summary = djvu_stats.run([{"identifier": "book"}], out, fetch=fetch, workers=1)
    assert calls == [("book", None)]
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["identifier"] == "book"
    assert row["ok"] is True
    assert row["error"] is None
    assert (row["pages"], row["lines"]) == (2, 3)
    assert row["median_h"] == 60.0
    assert row["p10_h"] == 40
    assert row["p90_h"] == 80
    assert row["median_w"] == 100.0
    assert row["median_dpi"] == 450.0
    assert summary == {"done": 1, "ok": 1, "fail": 0, "median_h": 60.0}


def test_item_without_lines_is_ok_with_null_height(tmp_path):
    out = tmp_path / "out.jsonl"
    fetch, _ = _fake_fetch(NO_LINE_XML.encode())
    summary = djvu_stats.run([{"identifier": "blank"}], out, fetch=fetch, workers=1)
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["ok"] is True
    assert (row["pages"], row["lines"]) == (1, 0)
    assert row["median_h"] is None
    assert row["p10_h"] is None
    assert row["p90_h"] is None
    assert row["median_w"] is None
    assert row["median_dpi"] == 400.0
    assert summary["median_h"] is None


def test_resume_skips_identifier_already_in_out(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps(NULL_ROW) + "\n", encoding="utf-8")
    fetch, calls = _fake_fetch(DJVU_XML.encode())
    summary = djvu_stats.run([{"identifier": "seen"}, {"identifier": "new"}], out,
                             fetch=fetch, workers=2)
    assert calls == [("new", None)]
    assert summary["done"] == 1
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["identifier"] for row in rows] == ["seen", "new"]
    assert rows[1]["ok"] is True


def test_failure_row_has_null_measurements(tmp_path):
    out = tmp_path / "out.jsonl"

    def fetch(identifier: str, djvu_url: str | None = None) -> bytes:
        raise TimeoutError("90 s")

    summary = djvu_stats.run([{"identifier": "slow"}], out, fetch=fetch, workers=1)
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row == {**NULL_ROW, "identifier": "slow", "error": "timeout"}
    assert summary == {"done": 1, "ok": 0, "fail": 1, "median_h": None}


def test_cli_prints_the_djvu_line(tmp_path, monkeypatch, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"identifier": "book", "djvu_name": "کتاب_djvu.xml"}) + "\n",
                     encoding="utf-8")
    out = tmp_path / "out.jsonl"
    urls: list[str | None] = []

    def fetch(identifier: str, djvu_url: str | None = None) -> bytes:
        urls.append(djvu_url)
        return DJVU_XML.encode()

    monkeypatch.setattr(djvu_stats, "fetch_djvu_xml", fetch)
    code = djvu_stats.main(["--items", str(items), "--out", str(out), "--workers", "1"])
    assert code == 0
    assert urls == ["https://archive.org/download/book/" + urllib.parse.quote("کتاب_djvu.xml", safe="")]
    assert capsys.readouterr().out.strip() == (
        f"DJVU done=1 ok=1 fail=0 median_h=60.0 out={out}")
