"""kaggle/newspaper_pool.py on a synthetic pool in tmp_path: no real data, no network."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "newspaper_pool.py"

GOOD_A = "یہ بات تو تقریبا سب ہی کے علم ہے کہ معروف سوئیڈش گلوکارہ"
GOOD_B = "ایلی فنٹ نے رواں سال اسلام باد کا دورہ کیا جہاں انہوں نے"
SHORT = "کیا ہے"
LONG = "کیا " * 80
LATIN = "this is a latin only label line for the test"
SINGLE_WORD = "ایکبہتلمبالفظیہاںصرفایکہے"
DUPLICATE = "ایکبہتلمبالفظیہہےیہاںدوبارہ"
VAL_TEXT = "یہ ایک اور مختلف جملہ ہے جو توثیق کے لیے رکھا گیا ہے"
DENSE_WIDE = "اس نے کہا کہ وہ کل صبح لاہور روانہ ہو گا"       # 40 chars
DENSE_NARROW = "معروف گلوکارہ نے نیا البم جاری کیا ہے کہ"     # 40 chars
DENSE_UNREADABLE = "یہ بات تو تقریبا سب ہی کے علم میں ہے کہہ"  # 40 chars


def _write_png(path: Path, width: int, height: int = 100) -> None:
    """Write a blank grayscale PNG so PIL can read its width."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (width, height), 255).save(path, format="PNG")


def _load_script():
    spec = importlib.util.spec_from_file_location("newspaper_pool", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stem(page: str, line: int) -> str:
    return f"qaari-lines/train/{page}-L{line:03d}.png"


def _make_pool(tmp_path: Path) -> tuple[Path, Path]:
    """Return (pool path, root). Images exist for every row except the one marked missing."""
    root = tmp_path / "train-lines"
    (root / "qaari-lines" / "train").mkdir(parents=True)
    rows = [
        (_stem("pageA", 0), GOOD_A),
        (_stem("pageB", 0), GOOD_B),
        (_stem("pageC", 0), GOOD_A),           # missing image: not created below
        (_stem("pageD", 0), SHORT),            # label_length: 6 characters
        (_stem("pageE", 0), LONG),             # label_length: over 300 characters
        (_stem("pageF", 0), LATIN),            # script_purity
        (_stem("pageG", 0), DUPLICATE),        # repeated_label (third copy)
        (_stem("pageH", 0), DUPLICATE),        # kept by repeated_label, then word_count
        (_stem("pageI", 0), DUPLICATE),        # kept by repeated_label, then word_count
        (_stem("pageJ", 0), SINGLE_WORD),      # word_count: one word
    ]
    lines = []
    for image, text in rows:
        if image != _stem("pageC", 0):
            _write_png(root / image, 1000)
        lines.append(json.dumps({"image": image, "text": text}, ensure_ascii=False))
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pool, root


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_each_filter_drops_its_synthetic_rows(tmp_path):
    module = _load_script()
    pool, root = _make_pool(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    result = module.run(pool, root, out)
    report = result["report"]

    assert report["input_rows"] == 10
    assert report["survivors"] == 2
    assert report["dropped"] == {
        "split_filter": 0,
        "missing_image": 1,
        "label_length": 2,
        "script_purity": 1,
        "repeated_label": 1,
        "word_count": 3,
        "label_density": 0,
    }
    assert sum(report["dropped"].values()) + report["survivors"] == report["input_rows"]

    train = _read_jsonl(out / "news-train.jsonl")
    assert train == [
        {"image": _stem("pageA", 0), "text": GOOD_A},
        {"image": _stem("pageB", 0), "text": GOOD_B},
    ]


def test_survivors_match_report_and_train_hash(tmp_path):
    module = _load_script()
    pool, root = _make_pool(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    report = module.run(pool, root, out)["report"]
    train_path = out / "news-train.jsonl"
    report_on_disk = json.loads((out / "news-report.json").read_text(encoding="utf-8"))

    assert report_on_disk == report
    assert report["survivors"] == len(train_path.read_text(encoding="utf-8").splitlines())
    assert report["train_sha256"] == hashlib.sha256(train_path.read_bytes()).hexdigest()
    assert report["distinct_pages"] == {"before": 10, "after": 2}
    lengths = [len(GOOD_A), len(GOOD_B)]
    assert report["label_length_chars"]["after"] == {
        "min": min(lengths), "median": statistics.median(lengths), "max": max(lengths),
    }


def test_audit_sample_caps_three_rows_per_page(tmp_path):
    module = _load_script()
    survivors = [module.Row(_stem(f"page{p:02d}", line), GOOD_A)
                 for p in range(20) for line in range(5)]

    audit = module.sample_audit(survivors, size=300)

    per_page: dict[str, int] = {}
    for row in audit:
        per_page[row.source_page] = per_page.get(row.source_page, 0) + 1
    assert len(audit) == 60
    assert max(per_page.values()) == 3
    assert len(per_page) == 20
    assert module.sample_audit(survivors, size=300) == audit


def test_audit_file_has_source_page_and_is_capped(tmp_path):
    module = _load_script()
    pool, root = _make_pool(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    report = module.run(pool, root, out)["report"]
    audit = _read_jsonl(out / "news-audit-300.jsonl")

    assert report["audit"]["rows"] == len(audit) == 2
    assert [row["source_page"] for row in audit] == ["pageA", "pageB"]
    assert all(set(row) == {"image", "text", "source_page"} for row in audit)


def test_cli_exit_codes(tmp_path, capsys):
    module = _load_script()
    pool, root = _make_pool(tmp_path)
    out = tmp_path / "out"

    assert module.main(["--pool", str(pool), "--root", str(root), "--out-dir", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "survivors: 2" in printed
    assert "word_count: dropped 3" in printed

    missing = tmp_path / "no-such-pool.jsonl"
    assert module.main(["--pool", str(missing), "--root", str(root),
                        "--out-dir", str(out)]) == 2


def test_split_filter_keeps_one_split(tmp_path, capsys):
    module = _load_script()
    root = tmp_path / "train-lines"
    (root / "qaari-lines" / "train").mkdir(parents=True)
    (root / "qaari-lines" / "val").mkdir(parents=True)
    rows = [
        (_stem("pageA", 0), GOOD_A),
        (_stem("pageB", 0), GOOD_B),
        ("qaari-lines/val/pageV-L000.png", VAL_TEXT),
    ]
    for image, _ in rows:
        _write_png(root / image, 1000)
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps({"image": image, "text": text}, ensure_ascii=False)
                             for image, text in rows) + "\n", encoding="utf-8")

    out_train = tmp_path / "out-train"
    out_train.mkdir()
    report = module.run(pool, root, out_train, split="train")["report"]
    assert report["survivors"] == 2
    assert report["dropped"]["split_filter"] == 1
    assert [row["image"] for row in _read_jsonl(out_train / "news-train.jsonl")] == [
        _stem("pageA", 0), _stem("pageB", 0)]

    out_any = tmp_path / "out-any"
    out_any.mkdir()
    report = module.run(pool, root, out_any)["report"]
    assert report["survivors"] == 3
    assert report["dropped"]["split_filter"] == 0

    out_cli = tmp_path / "out-cli"
    assert module.main(["--pool", str(pool), "--root", str(root), "--out-dir", str(out_cli),
                        "--split", "val", "--out-name", "news-val.jsonl",
                        "--audit-name", "news-audit-val.jsonl",
                        "--report-name", "news-report-val.json"]) == 0
    printed = capsys.readouterr().out
    assert "split_filter: dropped 2" in printed
    assert [row["image"] for row in _read_jsonl(out_cli / "news-val.jsonl")] == [
        "qaari-lines/val/pageV-L000.png"]
    assert json.loads((out_cli / "news-report-val.json").read_text(encoding="utf-8"))[
        "audit"]["file"] == "news-audit-val.jsonl"


def test_label_density_uses_image_width_and_counts_unreadable(tmp_path, capsys):
    module = _load_script()
    root = tmp_path / "train-lines"
    wide, narrow, broken = _stem("pageW", 0), _stem("pageN", 0), _stem("pageU", 0)
    _write_png(root / wide, 1000)     # 40 chars / 1000 px -> 4.0, kept
    _write_png(root / narrow, 200)    # 40 chars / 200 px -> 20.0, dropped at 8.0
    (root / broken).parent.mkdir(parents=True, exist_ok=True)
    (root / broken).write_bytes(b"not an image")  # exists, but PIL cannot open it
    texts = [DENSE_WIDE, DENSE_NARROW, DENSE_UNREADABLE]
    assert [len(text) for text in texts] == [40, 40, 40]
    rows = [(wide, DENSE_WIDE), (narrow, DENSE_NARROW), (broken, DENSE_UNREADABLE)]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps({"image": image, "text": text}, ensure_ascii=False)
                             for image, text in rows) + "\n", encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()
    report = module.run(pool, root, out)["report"]
    assert report["dropped"]["label_density"] == 2
    assert report["survivors"] == 1
    assert report["label_density"] == {
        "max_chars_per_100px": 8.0,
        "dropped": 2,
        "unreadable_image": 1,
        "chars_per_100px": {"p50": 4.0, "p99": 4.0},
    }
    assert _read_jsonl(out / "news-train.jsonl") == [{"image": wide, "text": DENSE_WIDE}]

    out_loose = tmp_path / "out-loose"
    out_loose.mkdir()
    loose = module.run(pool, root, out_loose, max_chars_per_100px=25.0)["report"]
    assert loose["dropped"]["label_density"] == 1
    assert loose["label_density"]["unreadable_image"] == 1
    assert loose["label_density"]["chars_per_100px"] == {"p50": 4.0, "p99": 20.0}

    out_cli = tmp_path / "out-cli"
    assert module.main(["--pool", str(pool), "--root", str(root), "--out-dir", str(out_cli),
                        "--max-chars-per-100px", "25"]) == 0
    printed = capsys.readouterr().out
    assert "label_density: dropped 1" in printed
    assert "unreadable_image: 1" in printed
