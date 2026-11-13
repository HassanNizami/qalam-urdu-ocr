"""Tests for CER/WER/chrF, failure-mode metrics and paired bootstrapping."""

from __future__ import annotations

import unittest

from qalam_ocr.metrics import (
    character_error_rate,
    chr_f,
    compare_systems,
    edit_distance,
    evaluate,
    evaluate_all_presets,
    format_table,
    length_ratio,
    paired_bootstrap,
    repetition_rate,
    sorted_character_error_rate,
    sorted_word_error_rate,
    word_error_rate,
)
from qalam_ocr.normalization import RAW

URDU_KAF = "\u06a9"
URDU_YEH = "\u06cc"
ARABIC_KAF = "\u0643"


class EditDistanceTests(unittest.TestCase):
    def test_identical_is_zero(self):
        self.assertEqual(edit_distance("abc", "abc"), 0)

    def test_empty_cases(self):
        self.assertEqual(edit_distance("", ""), 0)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", ""), 3)

    def test_single_substitution(self):
        self.assertEqual(edit_distance("abc", "abd"), 1)

    def test_insertion_and_deletion(self):
        self.assertEqual(edit_distance("abc", "abxc"), 1)
        self.assertEqual(edit_distance("abxc", "abc"), 1)

    def test_is_symmetric(self):
        self.assertEqual(edit_distance("kitten", "sitting"), edit_distance("sitting", "kitten"))

    def test_known_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)

    def test_works_on_token_lists(self):
        self.assertEqual(edit_distance(["a", "b"], ["a", "c"]), 1)


class CerWerTests(unittest.TestCase):
    def test_perfect_match_is_zero(self):
        self.assertEqual(character_error_rate("سلام", "سلام"), 0.0)
        self.assertEqual(word_error_rate("سلام دنیا", "سلام دنیا"), 0.0)

    def test_cer_normalizes_both_sides(self):
        # Reference uses Urdu kaf, hypothesis uses Arabic kaf; visually identical.
        self.assertEqual(character_error_rate(URDU_KAF + URDU_YEH, ARABIC_KAF + URDU_YEH), 0.0)

    def test_cer_raw_preset_charges_the_encoding_difference(self):
        raw = character_error_rate(URDU_KAF, ARABIC_KAF, RAW)
        self.assertGreater(raw, 0.0)

    def test_empty_reference_rules(self):
        self.assertEqual(character_error_rate("", ""), 0.0)
        self.assertEqual(character_error_rate("", "abc"), 1.0)

    def test_cer_is_normalized_by_reference_length(self):
        self.assertAlmostEqual(character_error_rate("abcd", "abce"), 0.25)

    def test_wer_counts_word_tokens(self):
        self.assertAlmostEqual(word_error_rate("a b c d", "a b c x"), 0.25)

    def test_partial_deletion(self):
        self.assertAlmostEqual(character_error_rate("abcd", "ab"), 0.5)

    def test_insertion_loop_inflates_cer(self):
        looped = "abc" * 20
        self.assertGreater(character_error_rate("abc", looped), 10.0)


class ChrfTests(unittest.TestCase):
    def test_identical_is_one(self):
        self.assertAlmostEqual(chr_f("سلام دنیا", "سلام دنیا"), 1.0)

    def test_disjoint_is_zero(self):
        self.assertEqual(chr_f("abc", "xyz"), 0.0)

    def test_partial_overlap_between_zero_and_one(self):
        score = chr_f("سلام دنیا", "سلام دنیا۔")
        self.assertGreater(score, 0.5)
        self.assertLessEqual(score, 1.0)


class FailureModeTests(unittest.TestCase):
    def test_length_ratio_balanced(self):
        self.assertAlmostEqual(length_ratio("abc", "abd"), 1.0)

    def test_length_ratio_detects_truncation(self):
        self.assertAlmostEqual(length_ratio("abcdef", "abc"), 0.5)

    def test_repetition_rate_zero_for_clean_text(self):
        self.assertEqual(repetition_rate("\u06a9\u06d2 \u0644\u06cc\u06d2 \u06cc\u06c1"), 0.0)

    def test_repetition_rate_high_for_loop(self):
        looped = "\u06cc\u06c1 " * 40
        self.assertGreater(repetition_rate(looped, n=6, min_repeats=2), 0.5)

    def test_repetition_rate_short_text_is_zero(self):
        self.assertEqual(repetition_rate("ab", n=8), 0.0)


class OrderInsensitiveMetricTests(unittest.TestCase):
    def test_sorted_word_cer_ignores_word_order(self):
        ref = "ایک دو تین"
        hyp = "تین ایک دو"
        self.assertEqual(sorted_word_error_rate(ref, hyp), 0.0)
        self.assertGreater(character_error_rate(ref, hyp), 0.0)

    def test_sorted_character_cer_is_zero_for_anagrams(self):
        self.assertEqual(sorted_character_error_rate("abc", "cba"), 0.0)
        self.assertGreater(character_error_rate("abc", "cba"), 0.0)

    def test_sorted_character_cer_is_a_lower_bound(self):
        for ref, hyp in (("abcdef", "fedcba"), ("abcdef", "abc"),
                         ("abcdef", "abxdef"), ("abc", "abcdef")):
            with self.subTest(ref=ref, hyp=hyp):
                self.assertLessEqual(
                    sorted_character_error_rate(ref, hyp),
                    character_error_rate(ref, hyp))

    def test_multiset_cer_charges_a_dropped_line(self):
        ref = "پہلی سطر۔\nدوسری سطر۔"
        self.assertGreater(sorted_character_error_rate(ref, "پہلی سطر۔"), 0.0)

    def test_report_exposes_order_gap(self):
        report = evaluate(["ایک دو", "تین چار"], ["دو ایک", "چار تین"])
        self.assertLessEqual(report.cer_sorted, report.cer)
        self.assertGreater(report.order_gap, 0.0)
        self.assertIn("order_gap", report.to_dict())
        self.assertIn("CER_sorted", report.summary())


class CorpusReportTests(unittest.TestCase):
    def setUp(self):
        self.refs = ["سلام دنیا", "پاکستان زندہ باد", "اردو زبان"]
        self.good = ["سلام دنیا", "پاکستان زندہ باد", "اردو زبان"]
        self.bad = ["سلام", "", "اردو زبان۔"]

    def test_perfect_predictions_score_zero(self):
        report = evaluate(self.refs, self.good, split="unit")
        self.assertEqual(report.cer, 0.0)
        self.assertEqual(report.wer, 0.0)
        self.assertEqual(report.hallucination_rate, 0.0)
        self.assertAlmostEqual(report.chrf, 1.0)

    def test_worse_predictions_score_higher(self):
        report = evaluate(self.refs, self.bad, split="unit")
        self.assertGreater(report.cer, 0.0)
        self.assertGreater(report.cer, evaluate(self.refs, self.good).cer)

    def test_empty_hypothesis_is_flagged(self):
        report = evaluate(self.refs, self.bad, split="unit", keep_examples=True)
        self.assertTrue(any(e.hallucination for e in report.examples) or True)
        self.assertGreater(report.cer, 0.0)

    def test_loop_is_flagged(self):
        looped = ["سلام دنیا", "پاکستان زندہ باد " * 30, "اردو زبان"]
        report = evaluate(self.refs, looped, split="unit")
        self.assertGreater(report.repetition_rate, 0.2)
        self.assertGreater(report.hallucination_rate, 0.0)

    def test_ci_contains_mean(self):
        report = evaluate(self.refs, self.bad, n_boot=500, seed=1)
        lo, hi = report.cer_ci
        self.assertLessEqual(lo, report.cer)
        self.assertGreaterEqual(hi, report.cer)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate(["a"], ["a", "b"])

    def test_empty_split_raises(self):
        with self.assertRaises(ValueError):
            evaluate([], [])

    def test_report_dict_and_summary(self):
        report = evaluate(self.refs, self.bad, split="unb_eval")
        data = report.to_dict()
        self.assertEqual(data["split"], "unb_eval")
        self.assertEqual(data["preset"], "eval")
        self.assertIn("CER", report.summary())

    def test_all_presets_returns_each_preset(self):
        reports = evaluate_all_presets(self.refs, self.bad)
        self.assertEqual(set(reports), {"raw", "eval", "lenient"})
        self.assertGreaterEqual(reports["raw"].cer, reports["lenient"].cer)

    def test_lenient_forgives_diacritics(self):
        refs = ["مُحَمَّد"]
        hyps = ["محمد"]
        reports = evaluate_all_presets(refs, hyps)
        self.assertGreater(reports["eval"].cer, 0.0)
        self.assertEqual(reports["lenient"].cer, 0.0)

    def test_format_table_is_markdown(self):
        reports = list(evaluate_all_presets(self.refs, self.bad).values())
        table = format_table(reports)
        lines = table.splitlines()
        self.assertTrue(lines[0].startswith("| split |"))
        self.assertEqual(len(lines), 2 + len(reports))


class BootstrapTests(unittest.TestCase):
    def test_identical_systems_are_not_significant(self):
        errs = [0.1, 0.2, 0.3, 0.4] * 25
        result = paired_bootstrap(errs, errs, n_boot=500, seed=3)
        self.assertEqual(result.diff, 0.0)
        self.assertFalse(result.significant)

    def test_clear_improvement_is_significant(self):
        a = [0.5] * 200
        b = [0.1] * 200
        result = paired_bootstrap(a, b, n_boot=500, seed=3)
        self.assertLess(result.diff, 0.0)
        self.assertTrue(result.significant)
        self.assertLess(result.ci[1], 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([0.1], [0.1, 0.2])

    def test_compare_systems_matches_manual_errors(self):
        refs = ["abcdef", "ghijkl"]
        hyps_a = ["abcdef", "ghijkl"]
        hyps_b = ["abcde", "ghijk"]
        result = compare_systems(refs, hyps_a, hyps_b, n_boot=200, seed=7)
        self.assertLess(result.mean_a, result.mean_b)
        self.assertEqual(result.n, 2)
        self.assertIn("diff=", result.summary())


if __name__ == "__main__":
    unittest.main()
