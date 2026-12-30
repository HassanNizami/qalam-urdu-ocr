"""Tests for binarization, deskew and right-to-left layout segmentation.

Images are synthesized so expected geometry is known exactly: we can assert on
column counts, line counts and reading order rather than eyeballing crops.
"""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from qalam_ocr.preprocess import (
    TextRegion,
    crop,
    deskew,
    detect_columns,
    detect_layout,
    ensure_min_line_height,
    estimate_skew_angle,
    ink_mask,
    merge_close,
    otsu_threshold,
    prepare_direct,
    runs,
    to_gray,
)


def two_column_page(width: int = 700, height: int = 420, lines_per_column: int = 3) -> Image.Image:
    """White page with two columns of dark text-like bars (right column first)."""
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    line_h, gap, col_w = 22, 26, 220
    left_x0 = 40
    right_x0 = width - 40 - col_w
    for x0 in (left_x0, right_x0):
        y = 40
        for _ in range(lines_per_column):
            draw.rectangle([x0, y, x0 + col_w, y + line_h], fill=0)
            y += line_h + gap
    return image


class BinarizationTests(unittest.TestCase):
    def test_to_gray_shape(self):
        arr = to_gray(Image.new("RGB", (10, 5), "white"))
        self.assertEqual(arr.shape, (5, 10))
        self.assertEqual(arr.dtype, np.uint8)

    def test_otsu_on_bimodal_image(self):
        arr = np.zeros((20, 20), dtype=np.uint8)
        arr[:, :10] = 30
        arr[:, 10:] = 230
        threshold = otsu_threshold(arr)
        self.assertGreater(threshold, 30)
        self.assertLess(threshold, 230)

    def test_ink_mask_selects_dark_pixels(self):
        arr = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        mask = ink_mask(arr, threshold=128)
        self.assertEqual(mask.tolist(), [[True, False], [False, True]])

    def test_blank_image_has_no_ink(self):
        mask = ink_mask(to_gray(Image.new("L", (32, 32), 255)))
        self.assertFalse(mask.any())


class IntervalTests(unittest.TestCase):
    def test_runs_half_open(self):
        flags = np.array([False, True, True, False, True], dtype=bool)
        self.assertEqual(runs(flags), [(1, 3), (4, 5)])

    def test_runs_empty(self):
        self.assertEqual(runs(np.array([], dtype=bool)), [])

    def test_merge_close_gap(self):
        self.assertEqual(merge_close([(0, 5), (7, 10)], max_gap=3), [(0, 10)])

    def test_merge_keeps_distant_runs(self):
        self.assertEqual(merge_close([(0, 5), (20, 25)], max_gap=3), [(0, 5), (20, 25)])


class ColumnDetectionTests(unittest.TestCase):
    def test_two_columns_found(self):
        mask = ink_mask(to_gray(two_column_page()))
        columns = detect_columns(mask)
        self.assertEqual(len(columns), 2)

    def test_single_column_page(self):
        image = Image.new("L", (400, 300), 255)
        draw = ImageDraw.Draw(image)
        draw.rectangle([40, 40, 360, 60], fill=0)
        draw.rectangle([40, 90, 360, 110], fill=0)
        self.assertEqual(len(detect_columns(ink_mask(to_gray(image)))), 1)

    def test_blank_page_has_no_columns(self):
        self.assertEqual(detect_columns(ink_mask(to_gray(Image.new("L", (300, 300), 255)))), [])


class LayoutTests(unittest.TestCase):
    def test_line_regions_detected(self):
        layout = detect_layout(two_column_page(lines_per_column=3))
        self.assertEqual(len(layout.regions), 6)
        self.assertTrue(layout.is_multi_column)

    def test_reading_order_is_right_to_left(self):
        layout = detect_layout(two_column_page(lines_per_column=2))
        first, second = layout.regions[0], layout.regions[1]
        # First regions come from the right column and go top to bottom.
        self.assertGreater(first.x0, layout.width / 2)
        self.assertLess(first.y0, second.y0)
        self.assertGreater(layout.regions[0].x0, layout.regions[-1].x0)

    def test_columns_do_not_interleave(self):
        layout = detect_layout(two_column_page(lines_per_column=4))
        columns = [region.column for region in layout.regions]
        # Rightmost column (highest index) is read first, and all of its lines
        # precede the next column; sorting by x0 alone would interleave them.
        self.assertEqual(columns, sorted(columns, reverse=True))

    def test_orders_are_sequential(self):
        layout = detect_layout(two_column_page())
        self.assertEqual([r.order for r in layout.regions], list(range(len(layout.regions))))

    def test_region_boxes_are_within_image(self):
        page = two_column_page()
        layout = detect_layout(page)
        for region in layout.regions:
            self.assertGreaterEqual(region.x0, 0)
            self.assertGreaterEqual(region.y0, 0)
            self.assertLessEqual(region.x1, page.width)
            self.assertLessEqual(region.y1, page.height)
            self.assertGreater(region.width, 0)
            self.assertGreater(region.height, 0)

    def test_blank_page_returns_no_regions(self):
        layout = detect_layout(Image.new("L", (300, 300), 255))
        self.assertEqual(layout.regions, [])
        self.assertFalse(layout.is_multi_column)

    def test_layout_dict_is_json_shaped(self):
        layout = detect_layout(two_column_page())
        data = layout.to_dict()
        self.assertIn("regions", data)
        self.assertIn("bbox", data["regions"][0])
        self.assertEqual(len(data["regions"][0]["bbox"]), 4)

    def test_single_column_paragraph_is_not_multi_column(self):
        image = Image.new("L", (500, 400), 255)
        draw = ImageDraw.Draw(image)
        for y in range(40, 360, 40):
            draw.rectangle([40, y, 460, y + 20], fill=0)
        layout = detect_layout(image)
        self.assertFalse(layout.is_multi_column)
        self.assertGreaterEqual(len(layout.regions), 5)


class CropTests(unittest.TestCase):
    def test_crop_returns_region_size_plus_padding(self):
        page = Image.new("RGB", (100, 100), "white")
        piece = crop(page, TextRegion(30, 30, 60, 50), pad=5)
        self.assertEqual(piece.size, (40, 30))

    def test_crop_clamps_to_bounds(self):
        page = Image.new("RGB", (100, 100), "white")
        piece = crop(page, (95, 95, 120, 120), pad=10)
        self.assertLessEqual(piece.width, 100)
        self.assertLessEqual(piece.height, 100)

    def test_crop_accepts_tuple(self):
        page = Image.new("RGB", (100, 100), "white")
        self.assertEqual(crop(page, (10, 10, 50, 40), pad=0).size, (40, 30))


class ResolutionTests(unittest.TestCase):
    def test_small_crop_is_upscaled(self):
        piece = Image.new("RGB", (100, 10), "white")
        out, factor = ensure_min_line_height(piece, min_line_height=30)
        self.assertGreater(factor, 1.0)
        self.assertGreaterEqual(out.height, 28)

    def test_large_crop_is_untouched(self):
        piece = Image.new("RGB", (100, 60), "white")
        out, factor = ensure_min_line_height(piece, min_line_height=28)
        self.assertEqual(factor, 1.0)
        self.assertIs(out, piece)

    def test_upscale_is_capped(self):
        piece = Image.new("RGB", (100, 2), "white")
        _, factor = ensure_min_line_height(piece, min_line_height=1000, max_factor=4.0)
        self.assertLessEqual(factor, 4.0)

    def test_prepare_direct_reports_metadata(self):
        _, meta = prepare_direct(Image.new("RGB", (100, 10), "white"))
        self.assertIn("deskew_angle", meta)
        self.assertGreater(meta["upscale_factor"], 1.0)

    def test_prepare_direct_skips_deskew_when_disabled(self):
        _, meta = prepare_direct(Image.new("RGB", (200, 80), "white"), do_deskew=False)
        self.assertEqual(meta["deskew_angle"], 0.0)

    def test_prepare_direct_does_not_rotate_line_crops(self):
        from unittest import mock
        with mock.patch("qalam_ocr.preprocess.upscale.deskew",
                        side_effect=AssertionError("deskew called on line crop")):
            out, meta = prepare_direct(Image.new("RGB", (128, 32), "white"))
        self.assertEqual(out.size, (128, 32))
        self.assertEqual(meta["deskew_angle"], 0.0)
        with mock.patch("qalam_ocr.preprocess.upscale.deskew",
                        return_value=(Image.new("RGB", (400, 300), "white"), 0.0)) as desk:
            prepare_direct(Image.new("RGB", (400, 300), "white"))
        desk.assert_called_once()

    def test_should_deskew_rejects_wide_strips_and_short_lines(self):
        from qalam_ocr.preprocess.upscale import should_deskew
        self.assertFalse(should_deskew(Image.new("RGB", (128, 32), "white")))
        self.assertFalse(should_deskew(Image.new("RGB", (900, 60), "white")))
        self.assertTrue(should_deskew(Image.new("RGB", (400, 300), "white")))


class DeskewTests(unittest.TestCase):
    def _tilted_page(self, angle: float) -> Image.Image:
        page = two_column_page(width=600, height=300, lines_per_column=3).convert("L")
        return page.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=255)

    def test_level_page_reports_zero(self):
        self.assertAlmostEqual(estimate_skew_angle(two_column_page()), 0.0, places=6)

    def test_tilted_page_is_detected(self):
        tilted = self._tilted_page(-3.0)
        angle = estimate_skew_angle(tilted)
        # Correction must be roughly the opposite of the applied tilt.
        self.assertGreater(angle, 1.5)
        self.assertLess(angle, 4.5)

    def test_deskew_returns_angle_and_image(self):
        tilted = self._tilted_page(2.0)
        fixed, angle = deskew(tilted)
        self.assertIsInstance(fixed, Image.Image)
        self.assertNotEqual(angle, 0.0)

    def test_deskew_is_noop_for_level_page(self):
        page = two_column_page()
        fixed, angle = deskew(page)
        self.assertEqual(angle, 0.0)
        self.assertIs(fixed, page)


if __name__ == "__main__":
    unittest.main()
