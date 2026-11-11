"""Tests for the label and image QA gate.

These encode the decisions that keep a corpus honest: encoding damage is repaired,
content damage is rejected, and the difference is reported.
"""

from __future__ import annotations

import unittest

from PIL import Image, ImageDraw

from qalam_ocr.data.qa import qa_image, qa_label
from qalam_ocr.data.schema import QaReport

URDU_KAF = "\u06a9"
ARABIC_KAF = "\u0643"
URDU_YEH = "\u06cc"
ARABIC_YEH = "\u064a"
ZABAR = "\u064e"


class LabelQaTests(unittest.TestCase):
    def test_clean_urdu_passes(self):
        outcome = qa_label("\u06a9\u06d2 \u0644\u06cc\u06d2 \u06cc\u06c1 \u0628\u06be\u06cc")
        self.assertFalse(outcome.report.blocking)
        self.assertEqual(outcome.report.repaired, ())

    def test_arabic_variant_is_repaired_not_rejected(self):
        outcome = qa_label(f"{ARABIC_KAF}{ARABIC_YEH}")
        self.assertFalse(outcome.report.blocking)
        self.assertIn("arabic_variant", outcome.report.repaired)
        self.assertEqual(outcome.text, f"{URDU_KAF}{URDU_YEH}")

    def test_presentation_form_is_repaired(self):
        outcome = qa_label("\ufefb")  # LAM-ALEF ligature
        self.assertFalse(outcome.report.blocking)
        self.assertIn("presentation_form", outcome.report.repaired)
        self.assertEqual(outcome.text, "\u0644\u0627")

    def test_empty_label_is_blocked(self):
        outcome = qa_label("   \n ")
        self.assertTrue(outcome.report.blocking)
        self.assertIn("empty", outcome.report.reasons)

    def test_latin_only_label_is_blocked(self):
        outcome = qa_label("hello world")
        self.assertTrue(outcome.report.blocking)
        self.assertIn("no_arabic_script", outcome.report.reasons)

    def test_control_characters_are_stripped(self):
        outcome = qa_label("\u06a9\x07\u06cc")
        self.assertFalse(outcome.report.blocking)
        self.assertNotIn("\x07", outcome.text)
        self.assertIn("control_chars", outcome.report.repaired)

    def test_degenerate_repetition_is_blocked(self):
        outcome = qa_label(" ".join(["\u06cc\u06c1"] * 20))
        self.assertTrue(outcome.report.blocking)
        self.assertIn("degenerate_repetition", outcome.report.reasons)

    def test_too_long_is_blocked(self):
        outcome = qa_label("\u0627\u0628\u067e " * 4000)
        self.assertTrue(outcome.report.blocking)
        self.assertIn("too_long", outcome.report.reasons)

    def test_diacritic_spam_warns_only(self):
        text = "\u0645" + ZABAR * 6 + "\u062d" + ZABAR * 6
        outcome = qa_label(text)
        self.assertFalse(outcome.report.blocking)
        self.assertIn("diacritic_spam", outcome.report.warnings)

    def test_non_string_is_blocked(self):
        outcome = qa_label(None)  # type: ignore[arg-type]
        self.assertTrue(outcome.report.blocking)
        self.assertIn("not_a_string", outcome.report.reasons)

    def test_normalization_is_applied_to_output(self):
        outcome = qa_label("  \u06a9\u06d2\u00a0\u0644\u06cc\u06d2  ")
        self.assertEqual(outcome.text, "\u06a9\u06d2 \u0644\u06cc\u06d2")

    def test_report_serialises(self):
        outcome = qa_label(ARABIC_KAF)
        data = outcome.report.to_dict()
        self.assertTrue(data["ok"])
        self.assertFalse(data["blocking"])
        self.assertEqual(data["repaired"], ["arabic_variant"])


class ImageQaTests(unittest.TestCase):
    def _texty(self, width=200, height=60) -> Image.Image:
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle([10, 20, width - 10, 30], fill="black")
        draw.rectangle([10, 36, width - 40, 45], fill="black")
        return image

    def test_text_image_passes(self):
        ok, stats, reasons = qa_image(self._texty())
        self.assertTrue(ok, reasons)
        self.assertGreater(stats.ink_ratio, 0.0)
        self.assertAlmostEqual(stats.width, 200)

    def test_blank_image_is_rejected(self):
        ok, _, reasons = qa_image(Image.new("RGB", (200, 60), "white"))
        self.assertFalse(ok)
        self.assertIn("no_ink", reasons)

    def test_too_small_is_rejected(self):
        ok, _, reasons = qa_image(Image.new("RGB", (4, 4), "white"))
        self.assertFalse(ok)
        self.assertIn("too_small", reasons)

    def test_inverted_page_still_passes(self):
        # A dark scan with light text: median-based ink detection should cope.
        image = Image.new("RGB", (200, 60), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle([10, 20, 190, 30], fill="white")
        ok, stats, reasons = qa_image(image)
        self.assertTrue(ok, f"{reasons} ink={stats.ink_ratio}")

    def test_flat_contrast_is_rejected(self):
        ok, _, reasons = qa_image(Image.new("RGB", (200, 60), (128, 128, 128)))
        self.assertFalse(ok)
        self.assertTrue("flat_contrast" in reasons or "no_ink" in reasons)

    def test_stats_serialise(self):
        _, stats, _ = qa_image(self._texty())
        data = stats.to_dict()
        self.assertEqual(set(data), {"width", "height", "ink_ratio", "contrast"})


class QaStatsTests(unittest.TestCase):
    def test_counts_and_reasons(self):
        from qalam_ocr.data.qa import QaStats
        stats = QaStats()
        stats.record_label(QaReport(blocking=False))
        stats.record_label(QaReport(blocking=True, reasons=("empty",)))
        stats.record_label(QaReport(blocking=False, repaired=("arabic_variant",)))
        stats.record_image(("no_ink",))
        data = stats.to_dict()
        self.assertEqual(data["kept"], 2)
        self.assertEqual(data["blocked"], 1)
        self.assertEqual(data["labels_repaired"], 1)
        self.assertEqual(data["images_dropped"], 1)
        self.assertEqual(data["reasons"]["no_ink"], 1)
        self.assertAlmostEqual(data["blocked_ratio"], 1 / 3, places=4)


if __name__ == "__main__":
    unittest.main()
