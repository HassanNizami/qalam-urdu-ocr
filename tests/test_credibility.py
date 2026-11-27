"""Tests for the post-training credibility battery."""

from __future__ import annotations

import unittest

from qalam_ocr.bench.credibility import (
    build_credibility_report,
    check_drop_best_pages,
    check_error_types,
    check_length_ratio,
    check_line_edges,
    check_win_rate,
    credibility_verdict,
)

REFS = ["الف ب ج د ہ", "ایک دو تین چار", "پانچ چھ سات", "نو دس گیارہ"]
# Zero-shot truncates the tail of every line: pure deletions, no substitutions.
BASE = ["الف ب ج", "ایک دو تین", "پانچ چھ", "نو دس"]
# A genuine improvement: full lines recovered.
GOOD = ["الف ب ج د ہ", "ایک دو تین چار", "پانچ چھ سات", "نو دس گیارہ"]
# A fake improvement: shorter output scores better CER per character but drops text.
DROP = ["الف", "ایک", "پانچ", "نو"]


class WinRateTests(unittest.TestCase):
    def test_counts_pages_the_adapter_improves(self):
        payload = check_win_rate(REFS, BASE, GOOD, min_wins=3)
        self.assertEqual(payload["wins"], 4)
        self.assertTrue(payload["pass"])

    def test_fails_when_the_adapter_never_wins(self):
        payload = check_win_rate(REFS, BASE, DROP, min_wins=3)
        self.assertEqual(payload["wins"], 0)
        self.assertFalse(payload["pass"])


class DropBestPagesTests(unittest.TestCase):
    def test_gain_survives_removing_the_best_pages(self):
        payload = check_drop_best_pages(REFS, BASE, GOOD, drop=1)
        self.assertTrue(payload["pass"])
        self.assertGreater(payload["mean_gain_without_best"], 0.0)


class ErrorTypeTests(unittest.TestCase):
    def test_dropped_words_are_caught(self):
        # The adapter deletes more than the baseline, so the "gain" is omission.
        payload = check_error_types(REFS, BASE, DROP)
        self.assertFalse(payload["pass"])
        self.assertGreater(payload["deletions_adapter"], payload["deletions_base"])

    def test_real_recovery_is_not_penalised(self):
        payload = check_error_types(REFS, BASE, GOOD)
        self.assertTrue(payload["pass"])
        self.assertLess(payload["deletions_adapter"], payload["deletions_base"])


class LineEdgeTests(unittest.TestCase):
    def test_edge_errors_must_not_rise(self):
        self.assertTrue(check_line_edges(REFS, BASE, GOOD)["pass"])

    def test_detects_worse_edges(self):
        # Same overall content, wrong first/last words: boundary drift.
        drifted = ["ج ب ج د ہ", "دو دو تین چار", "چھ چھ سات", "دس دس گیارہ"]
        payload = check_line_edges([r.replace("\n", " ") for r in REFS], BASE, drifted)
        self.assertGreaterEqual(payload["edge_error_adapter"],
                                payload["edge_error_base"])


class LengthRatioTests(unittest.TestCase):
    def test_truncated_output_fails(self):
        self.assertFalse(check_length_ratio(REFS, BASE, DROP)["pass"])

    def test_matching_length_passes(self):
        payload = check_length_ratio(REFS, BASE, GOOD)
        self.assertTrue(payload["pass"])
        self.assertAlmostEqual(payload["median_ratio"], 1.0, places=3)


class VerdictTests(unittest.TestCase):
    def test_any_failing_check_fails_the_win(self):
        report = build_credibility_report(REFS, BASE, DROP)
        passed, reason = credibility_verdict(report)
        self.assertFalse(passed)
        self.assertIn("error_types", reason)

    def test_report_is_serialisable(self):
        report = build_credibility_report(REFS, BASE, GOOD)
        payload = report.to_dict()
        self.assertIn("checks", payload)
        self.assertIn("win_rate", payload["checks"])
        self.assertIsInstance(report.to_markdown(), str)

    def test_preset_signs_are_recorded(self):
        report = build_credibility_report(
            REFS, BASE, GOOD, presets={"eval": (BASE, GOOD)})
        self.assertIn("preset_signs", report.checks)
        self.assertTrue(report.checks["preset_signs"]["pass"])


if __name__ == "__main__":
    unittest.main()
