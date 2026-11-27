"""Tests for the pre-registered round-2 data decision rule."""

from __future__ import annotations

import unittest

from qalam_ocr.data.decide import Round2Metrics, _compare_groups, decide


def metrics(n: int, p: float, k_all: float, k_kept: float,
            c_page: float) -> Round2Metrics:
    m = Round2Metrics(pages_considered=100,
                      pages_with_hypotheses=int(p * 100))
    m.lines_detected = 10_000
    m.lines_kept = int(k_all * 10_000)
    m.lines_detected_on_kept_pages = 10_000
    m.lines_kept_on_kept_pages = n
    m.page_cers = [c_page] * 10
    return m


class DecideTests(unittest.TestCase):
    def test_enough_clean_lines_trains_one_to_one(self):
        action, _ = decide(metrics(9000, 0.85, 0.85, 0.88, 0.18))
        self.assertEqual(action, "a")

    def test_scarce_clean_lines_train_utrset_heavy(self):
        action, _ = decide(metrics(6000, 0.80, 0.80, 0.85, 0.18))
        self.assertEqual(action, "b")

    def test_low_keep_share_with_good_page_ocr_is_an_alignment_bug(self):
        # The recogniser read the page fine (low page CER) but few lines survived:
        # that is OUR mapping failing, so do not spend GPU time on it.
        action, reason = decide(metrics(900, 0.40, 0.30, 0.75, 0.22))
        self.assertEqual(action, "d")
        self.assertIn("alignment", reason)

    def test_low_keep_share_with_bad_page_ocr_is_bad_labels(self):
        # Here the labels themselves are wrong (high page CER), so the filter did
        # its job and the survivors are usable.
        action, _ = decide(metrics(6000, 0.90, 0.55, 0.85, 0.45))
        self.assertEqual(action, "b")

    def test_tiny_tail_is_refused(self):
        action, reason = decide(metrics(1200, 0.90, 0.90, 0.95, 0.18))
        self.assertEqual(action, "d")
        self.assertIn("surviving lines", reason)

    def test_width_split_fallback_is_never_offered(self):
        for args in ((9000, 0.85, 0.85, 0.88, 0.18),
                     (6000, 0.80, 0.80, 0.85, 0.18),
                     (900, 0.40, 0.30, 0.75, 0.22),
                     (1200, 0.90, 0.90, 0.95, 0.18)):
            action, _ = decide(metrics(*args))
            self.assertNotEqual(action, "c")


class BiasCheckTests(unittest.TestCase):
    KEPT = [{"abs_angle": 0.2, "lines": 15, "width_median": 450},
            {"abs_angle": 0.4, "lines": 16, "width_median": 455},
            {"abs_angle": 0.1, "lines": 14, "width_median": 445}]

    def test_clean_comparison_reports_no_bias(self):
        dropped = [{"abs_angle": 0.3, "lines": 15, "width_median": 450},
                   {"abs_angle": 0.2, "lines": 15, "width_median": 448}]
        payload = _compare_groups(self.KEPT, dropped)
        self.assertFalse(payload["selection_bias_detected"])
        self.assertEqual(payload["selection_bias_flags"], [])

    def test_skewed_and_denser_dropped_pages_are_flagged(self):
        dropped = [{"abs_angle": 5.0, "lines": 22, "width_median": 380},
                   {"abs_angle": 6.0, "lines": 24, "width_median": 375}]
        payload = _compare_groups(self.KEPT, dropped)
        self.assertTrue(payload["selection_bias_detected"])
        joined = " ".join(payload["selection_bias_flags"])
        self.assertIn("skewed", joined)
        self.assertIn("line count", joined)

    def test_empty_groups_do_not_crash(self):
        payload = _compare_groups(self.KEPT, [])
        self.assertFalse(payload["selection_bias_detected"])


if __name__ == "__main__":
    unittest.main()
