"""kaggle/pd_sheets.py on synthetic PNG crops built in tmp_path: no real data."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

KAGGLE = Path(__file__).resolve().parents[1] / "kaggle"


def _load():
    if str(KAGGLE) not in sys.path:
        sys.path.insert(0, str(KAGGLE))
    return importlib.import_module("pd_sheets")


ps = _load()

HEIGHT = 64


def _name(i: int) -> str:
    return f"{'bookA' if i % 2 == 0 else 'bookB'}/line-{i:02d}.png"


def _crop(path: Path, width: int) -> None:
    """White line with 3 px black bars every 8 px, so the crop is not blank."""
    img = Image.new("L", (width, HEIGHT), 255)
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 8):
        draw.rectangle([x, 10, x + 2, HEIGHT - 10], fill=0)
    img.save(path)


def _fixture(tmp_path: Path, n: int = 13) -> tuple[Path, list[str]]:
    """A pool root with n crops of widths 200, 210, ... and the pool rows' image names."""
    root = tmp_path / "pool"
    images = [_name(i) for i in range(n)]
    for i, image in enumerate(images):
        path = root / image
        path.parent.mkdir(parents=True, exist_ok=True)
        _crop(path, 200 + 10 * i)
    return root, images


def _write_pool(tmp_path: Path, images: list[str]) -> Path:
    pool = tmp_path / "kept.jsonl"
    pool.write_text(
        "".join(json.dumps({"image": image}) + "\n" for image in images), encoding="utf-8"
    )
    return pool


def _manifest(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _build(tmp_path: Path, root: Path, pool: Path, out: Path, *extra: str) -> list[dict]:
    rc = ps.main(["--root", str(root), "--pool", str(pool), "--out-dir", str(out), *extra])
    assert rc == 0
    return _manifest(out / "manifest.jsonl")


def test_build_two_sheets_from_13_crops(tmp_path, capsys):
    root, images = _fixture(tmp_path)
    pool = _write_pool(tmp_path, images)
    out = tmp_path / "sheets"
    rows = _build(tmp_path, root, pool, out, "--per-sheet", "10")

    assert len(rows) == 2
    assert [item["index"] for item in rows[0]["items"]] == list(range(1, 11))
    assert [item["index"] for item in rows[1]["items"]] == list(range(1, 4))
    assert [item["image"] for item in rows[0]["items"]] == images[:10]
    assert [item["image"] for item in rows[1]["items"]] == images[10:]
    assert rows[0]["sheet"] == str(out / "sheet-0001.png")
    assert rows[1]["sheet"] == str(out / "sheet-0002.png")

    first = Image.open(out / "sheet-0001.png")
    second = Image.open(out / "sheet-0002.png")
    assert first.mode == "L" and second.mode == "L"
    # 8 top + 10 * 64 crops + 9 * (8 + 1 + 8) between + 8 bottom
    assert first.height == 8 + 10 * HEIGHT + 9 * 17 + 8 == 809
    assert second.height == 8 + 3 * HEIGHT + 2 * 17 + 8 == 242
    assert first.height > second.height
    # canvas width = gutter + widest crop in that sheet + 8
    assert first.width == ps.GUTTER + 290 + ps.GAP == 354  # crop 9 is 290 px
    assert second.width == ps.GUTTER + 320 + ps.GAP == 384  # crop 12 is 320 px

    # crops keep native size and sit right of the gutter at their manifest y
    for item in rows[0]["items"]:
        src = Image.open(root / item["image"]).convert("L")
        box = (ps.GUTTER, item["y"], ps.GUTTER + src.width, item["y"] + src.height)
        assert first.crop(box).tobytes() == src.tobytes()

    # the gutter holds dark digits, and the rule between crops is mid-grey
    gutter = first.crop((0, rows[0]["items"][0]["y"], ps.GUTTER, rows[0]["items"][0]["y"] + HEIGHT))
    assert min(gutter.tobytes()) < 128
    rule_y = rows[0]["items"][0]["y"] + HEIGHT + ps.GAP
    assert first.getpixel((first.width - 1, rule_y)) == ps.RULE_GREY

    assert f"pd_sheets: crops=13 sheets=2 -> {out}" in capsys.readouterr().out


def test_limit_and_start_take_the_right_slice(tmp_path):
    root, images = _fixture(tmp_path)
    pool = _write_pool(tmp_path, images)

    rows = _build(tmp_path, root, pool, tmp_path / "a", "--start", "2", "--limit", "5")
    assert len(rows) == 1
    assert [item["image"] for item in rows[0]["items"]] == images[2:7]
    assert [item["index"] for item in rows[0]["items"]] == [1, 2, 3, 4, 5]

    rows = _build(tmp_path, root, pool, tmp_path / "b", "--start", "11")
    assert [item["image"] for item in rows[0]["items"]] == images[11:]
    assert [item["index"] for item in rows[0]["items"]] == [1, 2]


def test_split_expands_transcript_and_counts_missing(tmp_path, capsys):
    root, images = _fixture(tmp_path)
    pool = _write_pool(tmp_path, images)
    out = tmp_path / "sheets"
    _build(tmp_path, root, pool, out, "--per-sheet", "10")

    transcript = tmp_path / "transcript.jsonl"
    rows = [
        # basename match; index 4 absent, index 5 empty, index 3 padded
        {
            "sheet": "sheet-0001.png",
            "lines": {
                "1": "a1",
                "2": "b2",
                "3": " c3 ",
                "5": "",
                "6": "f6",
                "7": "g7",
                "8": "h8",
                "9": "i9",
                "10": "j10",
            },
        },
        # later duplicate of index 2 must lose to the first occurrence
        {"sheet": "sheet-0001.png", "lines": {"2": "DUP"}},
        # full path match; index 3 absent
        {"sheet": str(out / "sheet-0002.png"), "lines": {"1": "x1", "2": "x2"}},
        {"sheet": str(out / "sheet-0002.png"), "lines": {"2": "dup"}},
        # unknown sheet: counted and ignored
        {"sheet": "sheet-9999.png", "lines": {"1": "zzz"}},
    ]
    transcript.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    labels_path = tmp_path / "labels.jsonl"

    rc = ps.main(
        [
            "--split",
            "--transcript",
            str(transcript),
            "--manifest",
            str(out / "manifest.jsonl"),
            "--labels",
            str(labels_path),
        ]
    )
    assert rc == 0
    labels = _manifest(labels_path)
    assert len(labels) == 13
    assert [label["image"] for label in labels] == images
    assert labels[0] == {
        "image": images[0],
        "text": "a1",
        "sheet": str(out / "sheet-0001.png"),
        "index": 1,
    }
    assert labels[1]["text"] == "b2"
    assert labels[2]["text"] == "c3"
    assert labels[3]["text"] == ""  # index 4 absent
    assert labels[4]["text"] == ""  # index 5 empty
    assert labels[10]["text"] == "x1" and labels[11]["text"] == "x2"
    assert labels[12]["text"] == ""  # index 3 of sheet 2 absent

    out_text = capsys.readouterr().out
    assert "pd_sheets: sheets=2 crops=13 filled=10 missing=3" in out_text
    assert "pd_sheets: unknown_sheets=1" in out_text


def test_unreadable_crop_is_skipped_and_counted(tmp_path, capsys):
    root, images = _fixture(tmp_path)
    (root / "bookA").mkdir(exist_ok=True)
    (root / "bookA" / "broken.png").write_bytes(b"not an image at all")
    # the pool lists one corrupt file and one missing file among the good rows
    pool_images = images[:5] + ["bookA/broken.png", "bookB/missing.png"] + images[5:]
    pool = _write_pool(tmp_path, pool_images)
    out = tmp_path / "sheets"
    rows = _build(tmp_path, root, pool, out, "--per-sheet", "10")

    assert len(rows) == 2
    built = [item["image"] for row in rows for item in row["items"]]
    assert built == images
    assert [item["index"] for item in rows[0]["items"]] == list(range(1, 9))
    assert [item["index"] for item in rows[1]["items"]] == list(range(1, 6))
    out_text = capsys.readouterr().out
    assert "pd_sheets: crops=13 sheets=2" in out_text
    assert "pd_sheets: skipped=2 unreadable" in out_text
