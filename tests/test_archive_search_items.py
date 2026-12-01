"""kaggle/archive_search_items.py on a synthetic four-line fixture: no real data, no network."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "archive_search_items.py"
URL_1 = "https://archive.org/advancedsearch.php?page=1"
URL_2 = "https://archive.org/advancedsearch.php?page=2"
URL_3 = "https://archive.org/advancedsearch.php?page=3"
URL_4 = "https://archive.org/advancedsearch.php?page=4"


def _load_module():
    spec = importlib.util.spec_from_file_location("archive_search_items", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fenced(payload: dict) -> str:
    return "```\n" + json.dumps(payload) + "\n```"


def _row(url: str, text: str) -> str:
    return json.dumps({"url": url, "fetched_at": "2026-01-01T00:00:00Z", "text": text})


PAGE_1 = {
    "responseHeader": {"status": 0},
    "response": {"numFound": 5, "start": 0, "docs": [
        {"identifier": "urd-a", "title": "  Alpha  ", "year": 1900},
        {"identifier": "urd-b", "title": "", "year": "1910"},
        {"identifier": "urd-c", "title": "Gamma"},
        {"identifier": "urd-a", "title": "Dup", "year": 1901},
        {"title": "No identifier", "year": 1902},
    ]},
}
PAGE_2 = {
    "responseHeader": {"status": 0},
    "response": {"numFound": 5, "start": 5, "docs": [
        {"identifier": "urd-d", "title": "Delta", "year": "19x"},
        {"identifier": "urd-b", "title": "B again", "year": 1950},
        {"identifier": 42, "title": "Integer identifier", "year": 1920},
        {"identifier": "urd-e", "title": "Epsilon", "year": 1930},
    ]},
}


def _write_pages(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _four_line_pages(tmp_path: Path) -> Path:
    lines = [
        _row(URL_1, _fenced(PAGE_1)),
        _row(URL_2, _fenced(PAGE_2)),
        _row(URL_3, "```\n" + json.dumps(PAGE_1)),  # broken fence: no closing fence
        _row(URL_4, "```\n{not json\n```"),  # broken JSON inside a good fence
    ]
    return _write_pages(tmp_path / "pages.jsonl", lines)


def test_report_counts_order_and_hash(tmp_path):
    module = _load_module()
    pages = _four_line_pages(tmp_path)
    out = tmp_path / "items.jsonl"
    report_path = tmp_path / "report.json"

    code = module.main(["--pages", str(pages), "--out", str(out), "--report", str(report_path)])

    assert code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["pages_read"] == 2
    assert report["pages_failed"] == 2
    assert report["failed_pages"][0] == {"line": 3, "url": URL_3, "reason": "broken fence"}
    assert report["failed_pages"][1]["line"] == 4
    assert report["failed_pages"][1]["url"] == URL_4
    assert report["failed_pages"][1]["reason"].startswith("Expecting")
    assert report["num_found"] == [5, 5]
    assert report["docs_seen"] == 9
    assert report["unique_identifiers"] == 5
    assert report["duplicates"] == 2
    assert report["skipped_missing_identifier"] == 2
    assert report["year_missing"] == 2
    assert report["first_year"] == 1900
    assert report["last_year"] == 1930

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["identifier"] for row in rows] == ["urd-a", "urd-b", "urd-c", "urd-d", "urd-e"]
    assert rows[0] == {
        "identifier": "urd-a", "title": "Alpha", "year": 1900, "source_page": 1,
        "source_url": URL_1, "fetched_at": "2026-01-01T00:00:00Z",
    }
    assert rows[1]["title"] is None and rows[1]["year"] == 1910
    assert rows[2]["year"] is None and rows[2]["title"] == "Gamma"
    assert rows[3]["year"] is None and rows[3]["source_page"] == 2
    assert rows[4]["year"] == 1930

    assert report["out_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


def test_empty_result_exits_one_and_still_writes_outputs(tmp_path):
    module = _load_module()
    pages = _write_pages(tmp_path / "pages.jsonl", [
        _row(URL_1, _fenced({"response": {"numFound": 1, "docs": [{"title": "x"}]}})),
        _row(URL_2, "not a fence"),
    ])
    out = tmp_path / "items.jsonl"
    report_path = tmp_path / "report.json"

    code = module.main(["--pages", str(pages), "--out", str(out), "--report", str(report_path)])

    assert code == 1
    assert out.read_text(encoding="utf-8") == ""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["unique_identifiers"] == 0
    assert report["skipped_missing_identifier"] == 1
    assert report["pages_failed"] == 1
    assert report["first_year"] is None and report["last_year"] is None


def test_missing_pages_file_exits_two(tmp_path):
    module = _load_module()
    report_path = tmp_path / "report.json"

    code = module.main([
        "--pages", str(tmp_path / "absent.jsonl"),
        "--out", str(tmp_path / "items.jsonl"),
        "--report", str(report_path),
    ])

    assert code == 2
    assert not report_path.exists()
