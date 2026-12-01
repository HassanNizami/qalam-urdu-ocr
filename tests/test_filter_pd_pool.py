"""kaggle/filter_pd_pool.py on synthetic PNG crops built in tmp_path: no real data."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

KAGGLE = Path(__file__).resolve().parents[1] / "kaggle"


def _load():
    # Pool workers unpickle the worker function by module name, so kaggle/ must be importable.
    if str(KAGGLE) not in sys.path:
        sys.path.insert(0, str(KAGGLE))
    return importlib.import_module("filter_pd_pool")


fpp = _load()


def _bars(path: Path, width: int = 300, height: int = 64) -> None:
    """White page with 3px black bars every 8px: ink ~0.38, std ~124."""
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 8):
        draw.rectangle([x, 0, x + 2, height - 1], fill=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _flat(path: Path, value: int, width: int = 300, height: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (width, height), value).save(path)


def _nearly_black(path: Path, width: int = 300, height: int = 64) -> None:
    """Black page with a white column every 10px: ink ~0.90, std ~76."""
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 10):
        draw.rectangle([x, 0, x, height - 1], fill=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _fixture_book(root: Path, book: str = "bookA") -> Path:
    """One crop per required case: good line, sliver, flat grey, black page, white page, thin, garbage."""
    d = root / book
    _bars(d / "0001_good.png")
    _bars(d / "0002_sliver.png", width=15, height=18)
    _flat(d / "0003_grey.png", 128)
    _nearly_black(d / "0004_black.png")
    _flat(d / "0005_white.png", 255)
    _bars(d / "0006_thin.png", width=200)
    (d / "0007_garbage.png").write_bytes(b"not a png")
    return d


def _run(tmp_path: Path, root: Path, *extra: str):
    out = tmp_path / "out" / "kept.jsonl"
    report = tmp_path / "out" / "report.json"
    argv = ["--root", str(root), "--out", str(out), "--report", str(report), "--workers", "1", *extra]
    rc = fpp.main(argv)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    data = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
    return rc, rows, data


def _exit_code(argv: list[str]) -> int:
    try:
        return fpp.main(argv)
    except SystemExit as exc:
        return int(exc.code)


def _thresholds() -> fpp.Thresholds:
    return fpp.Thresholds(height=64, min_width=250, min_std=25.0, min_ink=0.02, max_ink=0.60)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("0001_good.png", None),
        ("0002_sliver.png", "too_short"),
        ("0003_grey.png", "low_contrast"),
        ("0004_black.png", "ink_high"),
        ("0005_white.png", "low_contrast"),
        ("0006_thin.png", "too_thin"),
        ("0007_garbage.png", "unreadable"),
    ],
)
def test_each_fixture_gets_expected_reason(tmp_path: Path, name: str, expected: str | None) -> None:
    _fixture_book(tmp_path)
    task = fpp.Task(str(tmp_path / "bookA" / name), f"bookA/{name}", "bookA", _thresholds())
    assert fpp.check_crop(task).reason == expected


def test_report_keys_and_counts(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _fixture_book(root)
    _bars(root / "bookB" / "0001_good.png")
    rc, rows, report = _run(tmp_path, root)

    assert rc == 0
    assert [row["image"] for row in rows] == ["bookA/0001_good.png", "bookB/0001_good.png"]
    assert set(rows[0]) == {"image", "book", "width", "height", "std", "ink"}
    assert rows[0]["width"] == 300 and rows[0]["height"] == 64
    assert set(report) == {"input", "kept", "dropped", "drops", "books", "thresholds", "books_fewest_kept"}
    assert report["input"] == 8
    assert report["kept"] == 2
    assert report["dropped"] == 6
    assert report["drops"] == {
        "too_short": 1,
        "too_thin": 1,
        "low_contrast": 2,
        "ink_low": 0,
        "ink_high": 1,
        "latin_book": 0,
        "unreadable": 1,
    }
    assert report["books"] == 2
    assert report["books_fewest_kept"] == [
        {"book": "bookA", "kept": 1, "total": 7},
        {"book": "bookB", "kept": 1, "total": 1},
    ]


def test_summary_line_and_no_deletion(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "pool"
    d = _fixture_book(root)
    before = sorted(p.name for p in d.iterdir())
    _run(tmp_path, root)
    line = capsys.readouterr().out.strip()
    assert line.startswith("filter_pd_pool: input=7 kept=1 dropped=6 -> ")
    assert sorted(p.name for p in d.iterdir()) == before


def test_latin_book_drops_whole_book(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    for book in ("bookL", "bookM", "bookK", "bookN"):
        _bars(root / book / "0001_good.png")
        _bars(root / book / "0002_good.png")
    ledger = tmp_path / "items.jsonl"
    ledger.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"identifier": "bookL", "ocr_scripts": {"Latin": 12, "Arabic": 0}},
                {"identifier": "bookM", "ocr_script": "Latin"},
                {"identifier": "bookK", "ocr_scripts": {"Latin": 2, "Arabic": 4}},
                {"identifier": "bookN", "ocr_scripts": {}},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc, rows, report = _run(tmp_path, root, "--ledger", str(ledger))

    assert rc == 0
    assert {row["book"] for row in rows} == {"bookK", "bookN"}
    assert len(rows) == 4
    assert report["drops"]["latin_book"] == 4
    assert report["kept"] == 4


def test_limit_takes_first_sorted_crops(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    for name in ("0003.png", "0001.png", "0002.png"):
        _bars(root / "alpha" / name)
    _bars(root / "beta" / "0001.png")
    rc, rows, report = _run(tmp_path, root, "--limit", "2")

    assert rc == 0
    assert report["input"] == 2
    assert [row["image"] for row in rows] == ["alpha/0001.png", "alpha/0002.png"]


def test_output_sorted_and_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    for book in ("zeta", "Mid-x", "alpha"):
        for name in ("0002.png", "0001.png"):
            _bars(root / book / name)
    out1 = tmp_path / "one.jsonl"
    out3 = tmp_path / "three.jsonl"
    base = ["--root", str(root), "--report", str(tmp_path / "r.json")]
    assert fpp.main([*base, "--out", str(out1), "--workers", "1"]) == 0
    assert fpp.main([*base, "--out", str(out3), "--workers", "3"]) == 0
    assert out1.read_bytes() == out3.read_bytes()
    images = [json.loads(line)["image"] for line in out1.read_text(encoding="utf-8").splitlines()]
    assert len(images) == 6
    assert images == sorted(images)


def test_exit_codes(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "stray.txt").write_text("x", encoding="utf-8")
    base = ["--out", str(tmp_path / "o.jsonl"), "--report", str(tmp_path / "r.json")]

    assert _exit_code(["--root", str(tmp_path / "missing"), *base]) == 2
    assert _exit_code(["--root", str(empty), *base]) == 1
    assert _exit_code(["--root", str(empty), *base, "--workers", "0"]) == 2
    assert _exit_code(["--root", str(empty), *base, "--min-ink", "0.9", "--max-ink", "0.1"]) == 2


def test_measure_uses_population_std(tmp_path: Path) -> None:
    img = Image.new("L", (2, 1))
    img.putpixel((0, 0), 0)
    img.putpixel((1, 0), 255)
    width, height, std, ink = fpp.measure(img)
    assert (width, height) == (2, 1)
    assert std == pytest.approx(127.5)
    assert ink == pytest.approx(0.5)


def test_classify_reports_first_failing_check() -> None:
    t = _thresholds()
    assert fpp.classify(300, 18, 1.0, 0.99, t) == "too_short"
    assert fpp.classify(200, 64, 1.0, 0.99, t) == "too_thin"
    assert fpp.classify(300, 64, 10.0, 0.9, t) == "low_contrast"
    assert fpp.classify(300, 64, 50.0, 0.01, t) == "ink_low"
    assert fpp.classify(300, 64, 50.0, 0.9, t) == "ink_high"
    assert fpp.classify(300, 64, 50.0, 0.38, t) is None


LATIN_TEXT = "The quick brown fox jumps"
URDU_TEXT = "اردو زبان کا جملہ"


def _text_ledger(tmp_path: Path, rows: dict[str, str]) -> Path:
    path = tmp_path / "text_ledger.jsonl"
    path.write_text(
        "".join(json.dumps({"image": image, "text": text}, ensure_ascii=False) + "\n" for image, text in rows.items()),
        encoding="utf-8",
    )
    return path


def test_latin_line_dropped_urdu_kept_and_geometry_first(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_latin.png")
    _bars(root / "bookT" / "0002_urdu.png")
    _bars(root / "bookT" / "0003_sliver.png", width=300, height=18)
    ledger = _text_ledger(tmp_path, {
        "bookT/0001_latin.png": LATIN_TEXT,
        "bookT/0002_urdu.png": URDU_TEXT,
        "bookT/0003_sliver.png": LATIN_TEXT,
    })
    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger))

    assert rc == 0
    assert [row["image"] for row in rows] == ["bookT/0002_urdu.png"]
    assert report["drops"]["latin_line"] == 1
    assert report["drops"]["too_short"] == 1
    assert report["latin_gate"]["dropped_latin"] == 1


def test_two_latin_letters_below_min_letters_kept(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_ab.png")
    ledger = _text_ledger(tmp_path, {"bookT/0001_ab.png": "ab"})
    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger))

    assert [row["image"] for row in rows] == ["bookT/0001_ab.png"]
    assert report["drops"]["latin_line"] == 0
    assert report["latin_gate"]["dropped_latin"] == 0


def test_crop_missing_from_text_ledger_kept(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_unlisted.png")
    ledger = _text_ledger(tmp_path, {"bookT/0009_other.png": LATIN_TEXT})
    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger))

    assert [row["image"] for row in rows] == ["bookT/0001_unlisted.png"]
    assert report["latin_gate"]["crops_with_ledger"] == 0
    assert report["latin_gate"]["ledger_rows"] == 1


def test_latin_max_0_9_keeps_mostly_latin(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_mixed.png")
    # 8 ASCII letters out of 12 letters: fraction 0.67
    ledger = _text_ledger(tmp_path, {"bookT/0001_mixed.png": "abcdefgh " + "اردو"})

    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger))
    assert rows == []
    assert report["drops"]["latin_line"] == 1

    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger), "--latin-max", "0.9")
    assert [row["image"] for row in rows] == ["bookT/0001_mixed.png"]
    assert report["drops"]["latin_line"] == 0
    assert report["latin_gate"]["latin_max"] == 0.9


def test_latin_gate_report_block_counts(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_latin.png")
    _bars(root / "bookT" / "0002_urdu.png")
    _bars(root / "bookT" / "0003_unlisted.png")
    _bars(root / "bookT" / "0004_ab.png")
    ledger = _text_ledger(tmp_path, {
        "bookT/0001_latin.png": LATIN_TEXT,
        "bookT/0002_urdu.png": URDU_TEXT,
        "bookT/0004_ab.png": "ab",
    })
    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger))

    assert rc == 0
    assert report["drops"] == {
        "too_short": 0,
        "too_thin": 0,
        "low_contrast": 0,
        "ink_low": 0,
        "ink_high": 0,
        "latin_book": 0,
        "unreadable": 0,
        "latin_line": 1,
    }
    assert report["latin_gate"] == {
        "ledger_rows": 3,
        "crops_with_ledger": 3,
        "dropped_latin": 1,
        "latin_max": 0.5,
        "latin_min_letters": 3,
    }
    assert report["kept"] == 3
    assert report["dropped"] == 1

    rc, rows, report = _run(tmp_path, root, "--text-ledger", str(ledger), "--latin-min-letters", "2")
    assert report["latin_gate"]["dropped_latin"] == 2
    assert report["latin_gate"]["latin_min_letters"] == 2
    assert [row["image"] for row in rows] == ["bookT/0002_urdu.png", "bookT/0003_unlisted.png"]


def test_without_text_ledger_no_gate_and_same_keeps(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_latin.png")
    _bars(root / "bookT" / "0002_urdu.png")
    ledger = _text_ledger(tmp_path, {
        "bookT/0001_latin.png": LATIN_TEXT,
        "bookT/0002_urdu.png": URDU_TEXT,
    })
    rc, plain_rows, plain = _run(tmp_path, root)
    assert rc == 0
    assert "latin_gate" not in plain
    assert "latin_line" not in plain["drops"]
    assert [row["image"] for row in plain_rows] == ["bookT/0001_latin.png", "bookT/0002_urdu.png"]

    rc, gated_rows, gated = _run(tmp_path, root, "--text-ledger", str(ledger))
    assert [row["image"] for row in gated_rows] == ["bookT/0002_urdu.png"]
    assert gated["kept"] + gated["drops"]["latin_line"] == plain["kept"]


def test_latin_book_takes_precedence_over_latin_line(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookL" / "0001_latin.png")
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"identifier": "bookL", "ocr_scripts": {"Latin": 5, "Arabic": 0}}) + "\n", encoding="utf-8")
    ledger = _text_ledger(tmp_path, {"bookL/0001_latin.png": LATIN_TEXT})
    rc, rows, report = _run(tmp_path, root, "--ledger", str(items), "--text-ledger", str(ledger))

    assert rows == []
    assert report["drops"]["latin_book"] == 1
    assert report["drops"]["latin_line"] == 0
    assert report["latin_gate"]["crops_with_ledger"] == 0


def test_latin_gate_bad_arguments_exit_2(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    _bars(root / "bookT" / "0001_good.png")
    base = ["--root", str(root), "--out", str(tmp_path / "o.jsonl"), "--report", str(tmp_path / "r.json")]
    assert _exit_code([*base, "--latin-max", "1.5"]) == 2
    assert _exit_code([*base, "--latin-min-letters", "-1"]) == 2
    bad = _text_ledger(tmp_path, {})
    bad.write_text("{\"image\": \"bookT/0001_good.png\"}\n", encoding="utf-8")
    assert _exit_code([*base, "--text-ledger", str(bad)]) == 2
