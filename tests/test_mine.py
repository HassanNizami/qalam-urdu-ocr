"""CPU-only tests for mining page scans into line crops."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from qalam_ocr.data.mine import (
    MineConfig,
    mine_dataset,
    mine_page,
    page_line_crops,
    split_label_by_width,
)

TEXT = "ایک دو تین چار پانچ چھ سات آٹھ نو دس"


def page_with_lines(path: Path, lines: int = 4) -> None:
    """A white page with evenly spaced black text-like bars."""
    image = Image.new("RGB", (600, 34 + lines * 50), "white")
    draw = ImageDraw.Draw(image)
    for index in range(lines):
        top = 20 + index * 50
        draw.rectangle((50, top, 550, top + 20), fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


class SplitLabelTests(unittest.TestCase):
    def test_preserves_every_word(self):
        words = TEXT.split()
        lines = split_label_by_width(TEXT, [500, 500, 500])
        assert lines is not None
        self.assertEqual(len(lines), 3)
        self.assertEqual(" ".join(lines).split(), words)

    def test_more_lines_than_words_is_rejected(self):
        self.assertIsNone(split_label_by_width("ایک دو", [100, 100, 100]))

    def test_widths_move_the_boundary(self):
        wide_first = split_label_by_width(TEXT, [700, 100, 100])
        even = split_label_by_width(TEXT, [300, 300, 300])
        assert wide_first is not None and even is not None
        self.assertGreater(len(wide_first[0]), len(even[0]))

    def test_single_line_is_rejected(self):
        self.assertIsNone(split_label_by_width(TEXT, [500]))


class MinePageTests(unittest.TestCase):
    def test_cuts_and_aligns_a_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.png"
            page_with_lines(path)
            mined = mine_page(path, TEXT, MineConfig(min_lines=4))
            assert mined is not None
            crops, texts, regions = mined
            self.assertEqual(len(crops), 4)
            self.assertEqual(len(texts), 4)
            self.assertEqual(len(regions), 4)
            self.assertEqual(" ".join(texts).split(), TEXT.split())
            self.assertTrue(all(crop.height >= 40 for crop in crops))

    def test_rejects_a_page_with_too_few_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.png"
            page_with_lines(path, lines=2)
            self.assertIsNone(mine_page(path, TEXT, MineConfig(min_lines=4)))

    def test_page_line_crops_matches_mining_regions(self):
        # Round-2 hypotheses are produced from page_line_crops and aligned onto
        # mine_page's regions, so the two passes must cut the same lines or the
        # alignment silently degrades to width-only splitting.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.png"
            page_with_lines(path)
            config = MineConfig(min_lines=4)
            mined = mine_page(path, TEXT, config)
            assert mined is not None
            crops, _texts, _regions = mined
            hypotheses_crops = page_line_crops(path, config)
            self.assertEqual(len(hypotheses_crops), len(crops))
            for left, right in zip(hypotheses_crops, crops):
                self.assertEqual(left.size, right.size)


class MineDatasetTests(unittest.TestCase):
    def test_writes_split_crops_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            labels = source / "labels"
            labels.mkdir(parents=True)
            (labels / "page.txt").write_text(TEXT + "\n", encoding="utf-8")
            page_with_lines(source / "train" / "page.png")

            out = Path(tmp) / "out"
            report = mine_dataset(
                source, out, splits=("train",), limit=1,
                config=MineConfig(min_lines=4))
            self.assertEqual(report.pages_written, 1)
            self.assertEqual(report.lines_written, 4)
            self.assertEqual(len(list((out / "qaari-lines" / "train").glob("*.png"))), 4)
            self.assertEqual(len(list((out / "qaari-lines" / "labels").glob("*.txt"))), 4)
            self.assertTrue((out / "mine-manifest.jsonl").exists())
            self.assertTrue((out / "mine-report.json").exists())
