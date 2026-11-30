"""kaggle/archive_items.py on a synthetic two-row fixture: no real data, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "archive_items.py"
GOOD_URL = "https://archive.org/metadata/book01"
BAD_URL = "https://archive.org/metadata/broken01"

PAYLOAD = {
    "item_size": 1234,
    "files": [
        {"name": "book_djvu.txt", "format": "DjVuTXT"},
        {"name": "book_djvu.xml", "format": "Djvu XML"},
        {"name": "book.pdf", "format": "Text PDF"},
    ],
    "metadata": {
        "identifier": "book01",
        "title": "A Book",
        "date": "1900",
        "imagecount": "12",
        "language": "urd",
        "possible-copyright-status": "NOT_IN_COPYRIGHT",
        "source": "https://example.org/src",
        "scanner": "scan",
        "ocr_detected_script": "Arabic",
        "ocr_detected_script_conf": "0.9587",
    },
    "page_numbers": {"pages": [{"leafNum": 0}, {"leafNum": 1}]},
}

ITEM_KEYS = [
    "identifier", "title", "date", "imagecount", "language", "copyright_status",
    "source", "scanner", "ocr_script", "ocr_script_conf", "has_djvu_xml", "djvu_xml",
    "has_djvu_txt", "djvu_txt", "page_count", "item_size", "url",
]


def _load_script():
    spec = importlib.util.spec_from_file_location("archive_items", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_pages(tmp_path: Path) -> Path:
    good = {"url": GOOD_URL, "text": "```\n" + json.dumps(PAYLOAD) + "\n```"}
    bad = {"url": BAD_URL, "text": "```\n{\"metadata\": {\"identifier\": \n```"}
    pages = tmp_path / "pages.jsonl"
    pages.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (good, bad)) + "\n",
        encoding="utf-8",
    )
    return pages


def test_convert_keeps_valid_row_and_skips_malformed(tmp_path):
    mod = _load_script()
    pages = _make_pages(tmp_path)
    assert mod.parse_payload("```\n" + json.dumps(PAYLOAD) + "\n```")["metadata"]["identifier"] == "book01"

    out = tmp_path / "items.jsonl"
    summary = mod.convert(pages, out)

    assert summary.rows_read == 2
    assert summary.written == 1
    assert [(line, url) for line, url, _ in summary.skipped] == [(2, BAD_URL)]
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    item = json.loads(lines[0])
    assert list(item) == ITEM_KEYS
    assert item["has_djvu_xml"] is True
    assert item["djvu_xml"] == "book_djvu.xml"
    assert item["has_djvu_txt"] is True
    assert item["djvu_txt"] == "book_djvu.txt"
    assert item["imagecount"] == 12
    assert item["ocr_script_conf"] == 0.9587
    assert item["page_count"] == 2
    assert item["item_size"] == 1234
    assert item["url"] == GOOD_URL


def test_main_reports_skips_and_counts(tmp_path, capsys):
    mod = _load_script()
    out = tmp_path / "items.jsonl"
    assert mod.main(["--pages", str(_make_pages(tmp_path)), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert BAD_URL in printed
    assert "has_djvu_xml true: 1" in printed
    assert "Arabic: 1" in printed


def test_main_returns_nonzero_on_missing_input(tmp_path):
    mod = _load_script()
    assert mod.main(["--pages", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o.jsonl")]) == 2
