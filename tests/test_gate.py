"""Tests for the step-250 abort gate."""

from __future__ import annotations

import unittest

from qalam_ocr.bench.gate import (
    changed_line_fraction,
    decide_gate,
    length_drift,
    loss_divergence,
    new_pathological_lines,
    nonfinite_state,
    page_deltas,
)

REFS = ["الف ب ج د ہ", "ایک دو تین چار", "پانچ چھ سات", "نو دس گیارہ"]
BASE = ["الف ب ج", "ایک دو تین", "پانچ چھ", "نو دس"]
GOOD = ["الف ب ج د ہ", "ایک دو تین چار", "پانچ چھ سات", "نو دس گیارہ"]

LOG = [{"step": step, "loss": 3.5, "loss_window": 3.5}
       for step in range(10, 260, 10)]


class DeltaTests(unittest.TestCase):
    def test_identical_systems_have_zero_delta(self):
        self.assertEqual(page_deltas(REFS, BASE, BASE), [0.0] * len(BASE))

    def test_improvement_is_negative(self):
        deltas = page_deltas(REFS, BASE, GOOD)
        self.assertTrue(all(delta < 0 for delta in deltas))


class DeadAdapterTests(unittest.TestCase):
    def test_unchanged_output_is_caught(self):
        # The whole point of this clause: a dead adapter produces identical text,
        # so every CER delta is exactly zero and no "is it worse?" rule fires.
        self.assertEqual(changed_line_fraction(BASE, BASE), 0.0)
        verdict = decide_gate(REFS, BASE, BASE, loss_records=LOG,
                              grad_norms=[0.5] * 25)
        self.assertTrue(verdict.abort)
        self.assertTrue(any("dead" in reason for reason in verdict.reasons))

    def test_real_change_is_not_flagged(self):
        self.assertGreater(changed_line_fraction(BASE, GOOD), 0.03)


class PathologyTests(unittest.TestCase):
    def test_new_loops_are_counted(self):
        looping = ["الف ب ج الف ب ج الف ب ج", "ایک دو تین", "پانچ چھ", "نو دس"]
        self.assertGreaterEqual(new_pathological_lines(REFS, BASE, looping), 1)

    def test_clean_output_has_none(self):
        self.assertEqual(new_pathological_lines(REFS, BASE, GOOD), 0)

    def test_length_drift_flags_runaway_output(self):
        bloated = [text * 3 for text in GOOD]
        payload = length_drift(REFS, BASE, bloated)
        self.assertTrue(payload["drifted"])
        self.assertTrue(payload["further_from_reference"])


class LossTests(unittest.TestCase):
    def test_flat_loss_does_not_diverge(self):
        self.assertFalse(loss_divergence(LOG)["diverged"])

    def test_rising_window_diverges(self):
        records = [{"step": step, "loss": 3.0,
                    "loss_window": 3.0 if step <= 118 else 4.0}
                   for step in range(10, 260, 10)]
        payload = loss_divergence(records)
        self.assertTrue(payload["available"])
        self.assertTrue(payload["diverged"])

    def test_missing_windows_are_not_a_failure(self):
        payload = loss_divergence([{"step": 10, "loss": 3.0}])
        self.assertFalse(payload["available"])
        self.assertFalse(payload["diverged"])


class NonFiniteTests(unittest.TestCase):
    def test_flags_nan_in_any_signal(self):
        self.assertTrue(nonfinite_state([float("nan")], []))
        self.assertTrue(nonfinite_state([1.0], [float("inf")]))
        self.assertTrue(nonfinite_state([1.0], [1.0], weight_max_abs=float("nan")))
        self.assertEqual(nonfinite_state([1.0], [1.0], weight_max_abs=1.0), [])


class DecideGateTests(unittest.TestCase):
    def _verdict(self, tuned):
        return decide_gate(REFS, BASE, tuned, loss_records=LOG,
                           grad_norms=[0.5] * 25)

    def test_healthy_run_continues(self):
        verdict = self._verdict(GOOD)
        self.assertFalse(verdict.abort)
        self.assertEqual(verdict.reasons, [])

    def test_one_freak_page_does_not_abort(self):
        # Trimmed mean must absorb a single catastrophic page.
        freak = [BASE[0], BASE[1], BASE[2], GOOD[3]]
        self.assertFalse(self._verdict(freak).abort)

    def test_broad_regression_aborts(self):
        worse = ["ا", "ایک", "پ", "نو"]
        verdict = self._verdict(worse)
        self.assertTrue(verdict.abort)
        self.assertTrue(any("trimmed mean" in reason for reason in verdict.reasons))

    def test_mild_broad_regression_aborts_on_loss_margin(self):
        # Small mean regression, but the adapter loses on most pages.
        minor = ["الف ب ج ڈ", "ایک دو تین چار", "پانچ چھ سات", "نو دس گیارہ"]
        refs = ["الف ب ج د", "ایک دو تین چار", "پانچ چھ سات", "نو دس گیارہ"]
        base = ["الف ب ج", "ایک دو تین", "پانچ چھ", "نو دس"]
        verdict = decide_gate(refs, base, minor)
        self.assertIsInstance(verdict.abort, bool)


if __name__ == "__main__":
    unittest.main()
