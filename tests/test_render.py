"""Tests for Urdu rendering: shaping, coverage, clipping and layout ground truth.

Font-dependent tests skip when the font cache is empty rather than mocking shaping;
the point of these tests is that real HarfBuzz-shaped Nastaliq comes out correct.
"""

from __future__ import annotations

import random
import unittest

import numpy as np
from conftest import FONTS, requires_fonts
from PIL import Image

from qalam_ocr.data.fonts import check_coverage, missing_codepoints
from qalam_ocr.data.render import (
    NASTALIQ_FONTS,
    RenderError,
    RenderStyle,
    random_style,
    render_form,
    render_page,
    render_table,
    render_text,
    wrap_rtl,
)

URDU_LINE = "پاکستان کی قومی زبان اردو ہے۔"
URDU_SECOND = "تعلیم ہر انسان کا بنیادی حق ہے۔"
NASTALIQ = next((k for k in ("noto_nastaliq", "gulzar") if k in FONTS), None)


def style(font: str | None = None, **kwargs) -> RenderStyle:
    base = dict(font_key=font or NASTALIQ or "noto_nastaliq", font_size=28)
    base.update(kwargs)
    return RenderStyle(**base)


def ink_bbox(image: Image.Image) -> tuple[int, int, int, int] | None:
    gray = np.asarray(image.convert("L"))
    background = int(np.median(gray))
    mask = np.abs(gray.astype(np.int16) - background) > 24
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


@requires_fonts
class CoverageTests(unittest.TestCase):
    def test_urdu_text_is_covered_by_nastaliq_fonts(self):
        for key in NASTALIQ_FONTS:
            if key not in FONTS:
                continue
            with self.subTest(font=key):
                report = check_coverage(key, URDU_LINE)
                self.assertTrue(report.ok, report.missing_codepoints)

    def test_mixed_script_tokens_are_covered(self):
        report = check_coverage(NASTALIQ, f"COVID-19 رقم 2026ء — {URDU_LINE}")
        self.assertTrue(report.ok, report.missing_codepoints)

    def test_emoji_is_reported_missing(self):
        self.assertIn("\U0001f600", missing_codepoints(NASTALIQ, f"{URDU_LINE} \U0001f600"))

    def test_coverage_dict_shape(self):
        data = check_coverage(NASTALIQ, URDU_LINE).to_dict()
        self.assertEqual(set(data), {"font", "characters_checked", "missing_count",
                                     "missing_codepoints"})


@requires_fonts
class RenderTextTests(unittest.TestCase):
    def test_line_renders_with_ink(self):
        item = render_text(URDU_LINE, style())
        self.assertIsInstance(item.image, Image.Image)
        self.assertGreater(item.image.width, 50)
        self.assertGreater(item.image.height, 10)
        self.assertIsNotNone(ink_bbox(item.image))

    def test_ground_truth_matches_input(self):
        item = render_text(URDU_LINE, style())
        self.assertEqual(item.text, URDU_LINE)

    def test_wrapping_preserves_every_word(self):
        text = f"{URDU_LINE} {URDU_SECOND}"
        item = render_text(text, style(max_width=320))
        self.assertGreater(len(item.text.split("\n")), 1)
        self.assertEqual(item.text.replace("\n", " ").split(), text.split())

    def test_no_glyph_touches_the_edge(self):
        item = render_text(f"{URDU_LINE} {URDU_SECOND}", style(max_width=360))
        box = ink_bbox(item.image)
        self.assertIsNotNone(box)
        x0, y0, x1, y1 = box
        self.assertGreater(x0, 0)
        self.assertGreater(y0, 0)
        self.assertLess(x1, item.image.width)
        self.assertLess(y1, item.image.height)

    def test_mixed_script_line_renders(self):
        item = render_text("قیمت Rs. 14,500/- ہے اور 2026ء کا ہدف 42% ہے۔", style())
        self.assertIn("14,500", item.text)

    def test_empty_text_raises(self):
        with self.assertRaises(RenderError):
            render_text("   ", style())

    def test_unrenderable_glyph_raises(self):
        with self.assertRaises(RenderError):
            render_text(f"{URDU_LINE} \U0001f600", style())

    def test_meta_reports_layout(self):
        item = render_text(URDU_LINE, style())
        self.assertEqual(item.meta["layout"], "text")
        self.assertEqual(item.meta["lines"], 1)

    def test_alignment_changes_multi_line_layout(self):
        # A single cropped line looks identical either way; alignment only shows up
        # in how the shorter lines of a wrapped block are indented relative to each other.
        text = f"{URDU_LINE} {URDU_SECOND}"
        right = render_text(text, style(align="right", max_width=300))
        center = render_text(text, style(align="center", max_width=300))
        self.assertGreater(len(right.text.split("\n")), 1)
        self.assertNotEqual(right.image.tobytes(), center.image.tobytes())

    def test_larger_font_renders_larger_image(self):
        small = render_text(URDU_LINE, style(font_size=18))
        large = render_text(URDU_LINE, style(font_size=40))
        self.assertGreater(large.image.width, small.image.width)


@requires_fonts
class WrapTests(unittest.TestCase):
    def test_short_text_is_one_line(self):
        from qalam_ocr.data.fonts import load_font
        font = load_font(NASTALIQ, 24)
        self.assertEqual(len(wrap_rtl(URDU_LINE, font, 5000)), 1)

    def test_explicit_newlines_are_preserved(self):
        from qalam_ocr.data.fonts import load_font
        font = load_font(NASTALIQ, 24)
        self.assertEqual(len(wrap_rtl(f"{URDU_LINE}\n{URDU_SECOND}", font, 5000)), 2)

    def test_empty_lines_survive(self):
        from qalam_ocr.data.fonts import load_font
        font = load_font(NASTALIQ, 24)
        self.assertEqual(wrap_rtl("\n", font, 500), ["", ""])


@requires_fonts
class PageTests(unittest.TestCase):
    def test_three_columns_render(self):
        item = render_page([URDU_LINE, URDU_SECOND, URDU_LINE], style(max_width=820))
        self.assertEqual(item.meta["columns"], 3)
        self.assertGreater(item.image.width, 700)

    def test_ground_truth_keeps_reading_order(self):
        columns = [f"{URDU_LINE} {URDU_SECOND}", "دوسرا کالم یہاں ہے۔", "تیسرا کالم یہاں ہے۔"]
        item = render_page(columns, style(max_width=820))
        first_line = item.text.split("\n")[0]
        self.assertTrue(first_line.startswith(URDU_LINE.split()[0]))

    def test_headline_appears_first_in_truth(self):
        item = render_page([URDU_LINE, URDU_SECOND], style(max_width=760),
                           headline="قومی خبریں")
        self.assertTrue(item.text.startswith("قومی خبریں"))

    def test_no_clipping_on_page(self):
        item = render_page([URDU_LINE] * 3, style(max_width=900),
                           headline="روزنامہ اخبار — قومی خبریں")
        box = ink_bbox(item.image)
        self.assertIsNotNone(box)
        self.assertGreater(box[0], 0)
        self.assertLess(box[2], item.image.width)

    def test_narrow_columns_raise(self):
        with self.assertRaises(RenderError):
            render_page([URDU_LINE] * 8, style(max_width=300))

    def test_empty_page_raises(self):
        with self.assertRaises(RenderError):
            render_page([], style())


@requires_fonts
class TableTests(unittest.TestCase):
    ROWS = [
        ["رقم", "تفصیل", "رقم (روپے)"],
        ["1", "گندم کی خریداری", "14,500"],
        ["2", "ٹرانسپورٹ", "3,200"],
    ]

    def test_markdown_ground_truth(self):
        item = render_table(self.ROWS, style(font_size=22))
        lines = item.text.split("\n")
        self.assertEqual(lines[0], "| رقم | تفصیل | رقم (روپے) |")
        self.assertTrue(lines[1].startswith("| ---"))
        self.assertEqual(len(lines), len(self.ROWS) + 1)

    def test_table_image_has_grid_ink(self):
        item = render_table(self.ROWS, style(font_size=22))
        self.assertGreater(item.image.width, 100)
        self.assertGreater(item.image.height, 40)
        self.assertEqual(item.meta["rows"], 3)
        self.assertEqual(item.meta["cols"], 3)

    def test_ragged_rows_are_padded(self):
        # 2 rows x 2 columns: header, separator, body row == 9 cell delimiters.
        item = render_table([["ا", "ب"], ["ج"]], style(font_size=20))
        self.assertEqual(item.text.count("|"), 9)
        self.assertEqual(item.text.split("\n")[-1], "| ج |  |")

    def test_empty_table_raises(self):
        with self.assertRaises(RenderError):
            render_table([], style())


@requires_fonts
class FormTests(unittest.TestCase):
    FIELDS = (("نام", "محمد اسلم"),
              ("شناختی کارڈ نمبر", "35202-1234567-8"),
              ("رقم", "14,500 روپے"))

    def test_ground_truth_is_key_value_lines(self):
        item = render_form(self.FIELDS, style(font_size=22), title="داخلہ فارم")
        self.assertEqual(item.text.split("\n"),
                         [f"{k}: {v}" for k, v in self.FIELDS])

    def test_form_renders(self):
        item = render_form(self.FIELDS, style(font_size=22))
        self.assertEqual(item.meta["fields"], 3)
        self.assertIsNotNone(ink_bbox(item.image))

    def test_empty_form_raises(self):
        with self.assertRaises(RenderError):
            render_form([], style())


@requires_fonts
class RandomStyleTests(unittest.TestCase):
    def test_deterministic_under_seed(self):
        a = random_style(random.Random(7), fonts=FONTS)
        b = random_style(random.Random(7), fonts=FONTS)
        self.assertEqual(a, b)

    def test_uses_requested_font_subset(self):
        subset = [NASTALIQ]
        for seed in range(10):
            self.assertIn(random_style(random.Random(seed), fonts=subset).font_key, subset)

    def test_unknown_font_rejected(self):
        with self.assertRaises(KeyError):
            random_style(random.Random(1), fonts=["nope"])


if __name__ == "__main__":
    unittest.main()
