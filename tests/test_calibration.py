"""Tests for per-region confidence calibration and abstention.

CPU-only and dependency-free on purpose: calibration is expected to run inside
the MCP server and in evaluation passes, where numpy/sklearn are not guaranteed.
"""

from __future__ import annotations

import math
import unittest

from qalam_ocr.calibration import (
    Calibrator,
    apply_isotonic,
    binary_log_loss,
    expected_calibration_error,
    fit_isotonic,
    fit_temperature,
    logit,
    sigmoid,
    temperature_scale,
)


def overconfident_sample() -> tuple[list[float], list[float]]:
    """Scores whose true correctness probability is ``sigmoid(logit(c) / 2)``.

    Built deterministically so the *optimal* temperature is ~2: no RNG, no
    flakiness, and a test failure always means the fit broke.
    """
    confidences: list[float] = []
    outcomes: list[float] = []
    for confidence, count in ((0.95, 40), (0.8, 40), (0.6, 40)):
        true_p = sigmoid(logit(confidence) / 2.0)
        correct = round(count * true_p)
        confidences.extend([confidence] * count)
        outcomes.extend([1.0] * correct + [0.0] * (count - correct))
    return confidences, outcomes


class ExpectedCalibrationErrorTests(unittest.TestCase):
    def test_perfectly_calibrated_is_zero(self):
        confidences = [0.2] * 10 + [0.8] * 10
        correct = [1.0] * 2 + [0.0] * 8 + [1.0] * 8 + [0.0] * 2
        self.assertAlmostEqual(
            expected_calibration_error(confidences, correct, n_bins=10), 0.0, places=12)

    def test_overconfident_model_has_positive_ece(self):
        confidences = [0.9] * 20
        correct = [1.0] * 10 + [0.0] * 10
        ece = expected_calibration_error(confidences, correct, n_bins=10)
        self.assertAlmostEqual(ece, 0.4, places=12)
        self.assertGreater(ece, 0.0)

    def test_underconfident_model_has_positive_ece(self):
        confidences = [0.3] * 10
        correct = [1.0] * 10
        self.assertAlmostEqual(
            expected_calibration_error(confidences, correct), 0.7, places=12)

    def test_confidence_of_one_lands_in_last_bin(self):
        self.assertEqual(
            expected_calibration_error([1.0] * 4, [0.0] * 4, n_bins=5), 1.0)

    def test_bin_count_matters_but_bounds_hold(self):
        confidences, correct = overconfident_sample()
        fine = expected_calibration_error(confidences, correct, n_bins=20)
        coarse = expected_calibration_error(confidences, correct, n_bins=2)
        self.assertTrue(0.0 <= coarse <= 1.0)
        self.assertTrue(0.0 <= fine <= 1.0)

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([0.5, 0.5], [1.0])

    def test_empty_sample_is_rejected(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([], [])


class TemperatureScalingTests(unittest.TestCase):
    def test_identity_temperature_preserves_score(self):
        for conf in (0.01, 0.25, 0.5, 0.9, 0.999):
            self.assertAlmostEqual(temperature_scale(conf, 1.0), conf, places=9)

    def test_high_temperature_softens_low_temperature_sharpens(self):
        self.assertLess(temperature_scale(0.9, 4.0), 0.9)
        self.assertGreater(temperature_scale(0.9, 0.5), 0.9)
        self.assertGreater(temperature_scale(0.1, 4.0), 0.1)

    def test_output_stays_a_probability(self):
        for conf in (0.0, 0.5, 1.0):
            for temp in (0.05, 1.0, 20.0):
                value = temperature_scale(conf, temp)
                self.assertGreater(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_fit_reduces_log_loss(self):
        confidences, correct = overconfident_sample()
        temperature = fit_temperature(confidences, correct)
        self.assertGreater(temperature, 1.0)  # over-confident data needs softening
        scaled = [temperature_scale(c, temperature) for c in confidences]
        self.assertLess(
            binary_log_loss(scaled, correct),
            binary_log_loss(confidences, correct),
        )

    def test_fit_recovers_planted_temperature(self):
        confidences, correct = overconfident_sample()
        temperature = fit_temperature(confidences, correct)
        self.assertAlmostEqual(temperature, 2.0, delta=0.5)

    def test_fit_is_deterministic(self):
        confidences, correct = overconfident_sample()
        self.assertEqual(
            fit_temperature(confidences, correct),
            fit_temperature(confidences, correct),
        )

    def test_degenerate_sample_returns_identity(self):
        self.assertEqual(fit_temperature([0.9, 0.8, 0.7], [1.0, 1.0, 1.0]), 1.0)
        self.assertEqual(fit_temperature([0.9, 0.8, 0.7], [0.0, 0.0, 0.0]), 1.0)


class IsotonicTests(unittest.TestCase):
    def setUp(self):
        confidences, correct = overconfident_sample()
        self.knots = fit_isotonic(confidences, correct)
        self.confidences = confidences
        self.correct = correct

    def test_knots_are_sorted_and_monotonic(self):
        self.assertGreater(len(self.knots), 1)
        xs = [x for x, _ in self.knots]
        ys = [y for _, y in self.knots]
        self.assertEqual(xs, sorted(xs))
        self.assertEqual(xs, sorted(set(xs)))
        self.assertEqual(ys, sorted(ys))

    def test_each_knot_is_a_plausible_probability(self):
        for _, y in self.knots:
            self.assertGreaterEqual(y, 0.0)
            self.assertLessEqual(y, 1.0)

    def test_ends_map_to_their_knots(self):
        first_x, first_y = self.knots[0]
        last_x, last_y = self.knots[-1]
        self.assertAlmostEqual(apply_isotonic(first_x, self.knots), first_y, places=12)
        self.assertAlmostEqual(apply_isotonic(last_x, self.knots), last_y, places=12)

    def test_application_is_monotone_over_the_fitted_range(self):
        values = [apply_isotonic(c, self.knots) for c in sorted(set(self.confidences))]
        self.assertEqual(values, sorted(values))

    def test_out_of_range_values_are_clamped_not_extrapolated(self):
        first_y = self.knots[0][1]
        last_y = self.knots[-1][1]
        self.assertAlmostEqual(apply_isotonic(0.0, self.knots), first_y, places=12)
        self.assertEqual(apply_isotonic(1.0, self.knots), last_y)

    def test_empty_knots_pass_through(self):
        self.assertAlmostEqual(apply_isotonic(0.37, []), 0.37, places=12)

    def test_single_value_sample_collapses_to_base_rate(self):
        knots = fit_isotonic([0.8, 0.8, 0.8, 0.8], [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(knots, [(0.8, 0.5)])

    def test_larger_sample_beats_temperature_on_fitted_data(self):
        confidences, correct = overconfident_sample()
        temperature = fit_temperature(confidences, correct)
        scaled = [temperature_scale(c, temperature) for c in confidences]
        isotonic = [apply_isotonic(c, self.knots) for c in confidences]
        self.assertLessEqual(
            binary_log_loss(isotonic, correct),
            binary_log_loss(scaled, correct) + 1e-9,
        )


class CalibratorTests(unittest.TestCase):
    def setUp(self):
        self.confidences, self.correct = overconfident_sample()

    def test_default_is_identity(self):
        calibrator = Calibrator()
        self.assertEqual(calibrator.method, "identity")
        self.assertAlmostEqual(calibrator.calibrate(0.73), 0.73, places=12)
        self.assertEqual(calibrator.knots, [])

    def test_fit_temperature_sets_temperature_only(self):
        calibrator = Calibrator().fit(self.confidences, self.correct, method="temperature")
        self.assertEqual(calibrator.method, "temperature")
        self.assertGreater(calibrator.temperature, 1.0)
        self.assertEqual(calibrator.knots, [])
        self.assertLess(calibrator.calibrate(0.9), 0.9)

    def test_fit_isotonic_sets_knots_only(self):
        calibrator = Calibrator().fit(self.confidences, self.correct, method="isotonic")
        self.assertEqual(calibrator.method, "isotonic")
        self.assertEqual(calibrator.temperature, 1.0)
        self.assertTrue(calibrator.knots)

    def test_fit_rejects_unknown_method(self):
        with self.assertRaises(ValueError):
            Calibrator().fit(self.confidences, self.correct, method="magic")  # type: ignore[arg-type]

    def test_fit_rejects_unusable_threshold(self):
        with self.assertRaises(ValueError):
            Calibrator().fit(self.confidences, self.correct, threshold=1.5)

    def test_abstain_honours_threshold(self):
        calibrator = Calibrator().fit(
            self.confidences, self.correct, method="identity", threshold=0.6)
        self.assertTrue(calibrator.abstain(0.59))
        self.assertFalse(calibrator.abstain(0.6))
        self.assertFalse(calibrator.abstain(0.95))

    def test_abstain_uses_calibrated_confidence(self):
        calibrated = Calibrator().fit(
            self.confidences, self.correct, method="temperature", threshold=0.9)
        raw = 0.95
        # Raw 0.95 clears the bar, but the fitted map knows it is over-confident.
        self.assertLess(calibrated.calibrate(raw), 0.9)
        self.assertTrue(calibrated.abstain(raw))
        self.assertFalse(Calibrator(threshold=0.9).abstain(raw))

    def test_missing_confidence_abstains(self):
        self.assertTrue(Calibrator().abstain(None))

    def test_temperature_round_trips(self):
        original = Calibrator().fit(
            self.confidences, self.correct, method="temperature", threshold=0.65)
        restored = Calibrator.from_dict(original.to_dict())
        self.assertEqual(restored, original)
        self.assertAlmostEqual(restored.calibrate(0.9), original.calibrate(0.9), places=12)

    def test_isotonic_round_trips(self):
        original = Calibrator().fit(
            self.confidences, self.correct, method="isotonic", threshold=0.55)
        data = original.to_dict()
        self.assertIsInstance(data["knots"], list)
        self.assertIsInstance(data["knots"][0], list)  # JSON-safe, not a tuple
        restored = Calibrator.from_dict(data)
        self.assertEqual(restored.to_dict(), data)
        for conf in (0.1, 0.6, 0.8, 0.95):
            self.assertAlmostEqual(
                restored.calibrate(conf), original.calibrate(conf), places=12)

    def test_from_dict_accepts_dict_knots(self):
        data = {"method": "isotonic", "knots": [{"x": 0.2, "y": 0.3}], "threshold": 0.4}
        calibrator = Calibrator.from_dict(data)
        self.assertEqual(calibrator.knots, [(0.2, 0.3)])
        self.assertEqual(calibrator.threshold, 0.4)

    def test_from_dict_rejects_bad_input(self):
        for bad in (
            {"method": "nope"},
            {"method": "temperature", "temperature": 0.0},
            {"method": "isotonic", "knots": [[0.2]]},
            {"method": "isotonic", "threshold": -0.1},
        ):
            with self.assertRaises(ValueError):
                Calibrator.from_dict(bad)

    def test_calibration_improves_ece(self):
        calibrator = Calibrator().fit(self.confidences, self.correct, method="temperature")
        before = expected_calibration_error(self.confidences, self.correct)
        after = expected_calibration_error(
            [calibrator.calibrate(c) for c in self.confidences], self.correct)
        self.assertLess(after, before)


class ScalarHelpersTests(unittest.TestCase):
    def test_logit_and_sigmoid_are_inverses(self):
        for conf in (0.01, 0.3, 0.5, 0.77, 0.999):
            self.assertAlmostEqual(sigmoid(logit(conf)), conf, places=9)

    def test_logit_of_certainty_is_finite(self):
        self.assertTrue(math.isfinite(logit(0.0)))
        self.assertTrue(math.isfinite(logit(1.0)))

    def test_log_loss_prefers_correct_confident_predictions(self):
        good = binary_log_loss([0.9, 0.9], [1.0, 1.0])
        bad = binary_log_loss([0.9, 0.9], [0.0, 0.0])
        self.assertLess(good, bad)


if __name__ == "__main__":
    unittest.main()
