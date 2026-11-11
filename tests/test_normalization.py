"""Tests for Urdu canonicalization.

Strings are written with explicit escapes where the whole point is which
codepoint is present, so the test cannot be broken by copy/paste normalization.
"""

from __future__ import annotations

import unittest

from qalam_ocr.normalization import (
    BOM,
    EVAL,
    LENIENT,
    RAW,
    TATWEEL,
    ZWNJ,
    diagnose,
    fold_arabic_variants,
    is_canonical,
    normalize,
    normalize_digits,
)

URDU_YEH = "\u06cc"       # ی
ARABIC_YEH = "\u064a"     # ي
URDU_KAF = "\u06a9"       # ک
ARABIC_KAF = "\u0643"     # ك
URDU_HEH = "\u06c1"       # ہ
ARABIC_HEH = "\u0647"     # ه
DO_CHASHMI = "\u06be"     # ھ
BARREE_YEH = "\u06d2"     # ے
NOON_GHUNNA = "\u06ba"    # ں
ZABAR = "\u064e"          # َ


class ArabicVariantTests(unittest.TestCase):
    def test_arabic_keyboard_letters_fold_to_urdu(self):
        self.assertEqual(fold_arabic_variants(ARABIC_YEH + ARABIC_KAF + ARABIC_HEH),
                         URDU_YEH + URDU_KAF + URDU_HEH)

    def test_fold_is_idempotent(self):
        once = normalize(ARABIC_KAF + ARABIC_YEH, EVAL)
        self.assertEqual(once, normalize(once, EVAL))
        self.assertTrue(is_canonical(once))

    def test_do_chashmi_heh_is_never_merged(self):
        # بھائی (aspirated bh) must keep ھ; merging with ہ destroys information.
        text = "\u0628" + DO_CHASHMI + "\u0627" + URDU_YEH
        self.assertEqual(normalize(text, EVAL), text)
        self.assertNotIn(URDU_HEH, normalize(text, EVAL))

    def test_barree_yeh_and_noon_ghunna_preserved(self):
        text = "\u06af" + BARREE_YEH + " " + "\u06c1" + NOON_GHUNNA
        self.assertEqual(normalize(text, EVAL), text)

    def test_raw_preset_keeps_arabic_variants(self):
        self.assertEqual(normalize(ARABIC_KAF, RAW), ARABIC_KAF)
        self.assertEqual(normalize(ARABIC_KAF, EVAL), URDU_KAF)

    def test_alef_hamza_variants_fold_to_alef(self):
        self.assertEqual(normalize("\u0623", EVAL), "\u0627")
        self.assertEqual(normalize("\u0625", EVAL), "\u0627")

    def test_alef_with_maddah_is_preserved(self):
        self.assertEqual(normalize("\u0622", EVAL), "\u0622")


class EncodingArtifactTests(unittest.TestCase):
    def test_bom_is_stripped(self):
        self.assertEqual(normalize(BOM + URDU_KAF, EVAL), URDU_KAF)

    def test_presentation_forms_unfold(self):
        # ARABIC LIGATURE LAM WITH ALEF ISOLATED FORM unfolds to two letters.
        ligature = "\ufefb"  # ﻻ
        self.assertEqual(normalize(ligature, EVAL), "\u0644\u0627")

    def test_kashida_stripped_by_eval_kept_by_raw(self):
        text = URDU_KAF + TATWEEL + URDU_KAF
        self.assertEqual(normalize(text, EVAL), URDU_KAF + URDU_KAF)
        self.assertEqual(normalize(text, RAW), text)

    def test_zero_width_non_joiner_removed_by_eval(self):
        text = "\u06a9\u06d2" + ZWNJ + "\u0644\u06cc\u06d2"
        self.assertNotIn(ZWNJ, normalize(text, EVAL))

    def test_bidi_controls_removed(self):
        text = "\u200f" + URDU_KAF + "\u200e"
        self.assertEqual(normalize(text, EVAL), URDU_KAF)

    def test_arabic_indic_digits_fold_to_ascii(self):
        self.assertEqual(normalize_digits("\u06f1\u06f2\u06f3", "ascii"), "123")
        self.assertEqual(normalize_digits("\u0661\u0662", "ascii"), "12")

    def test_digit_styles_round_trip(self):
        self.assertEqual(normalize_digits("2026", "urdu"), "\u06f2\u06f0\u06f2\u06f6")
        self.assertEqual(normalize_digits("\u06f2\u06f0", "ascii"), "20")
        self.assertEqual(normalize_digits("42", "preserve"), "42")


class DiacriticTests(unittest.TestCase):
    def test_eval_keeps_diacritics(self):
        text = "\u0645" + ZABAR + "\u062d"
        self.assertIn(ZABAR, normalize(text, EVAL))

    def test_lenient_strips_diacritics(self):
        text = "\u0645" + ZABAR + "\u062d\u200c" + URDU_KAF
        self.assertNotIn(ZABAR, normalize(text, LENIENT))

    def test_lenient_folds_digits(self):
        self.assertEqual(normalize("\u06f2\u06f0\u06f2\u06f6", LENIENT), "2026")


class WhitespaceTests(unittest.TestCase):
    def test_nbsp_becomes_space(self):
        self.assertEqual(normalize("a\u00a0b", RAW), "a b")

    def test_runs_collapse_and_lines_strip(self):
        self.assertEqual(normalize("  a   b  \n\n\n  c  ", RAW), "a b\n\nc")

    def test_empty_and_whitespace_only(self):
        self.assertEqual(normalize("", EVAL), "")
        self.assertEqual(normalize("   \u00a0 ", EVAL), "")

    def test_newlines_are_preserved(self):
        self.assertEqual(normalize("a\nb", EVAL), "a\nb")


class ApiContractTests(unittest.TestCase):
    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            normalize(None)  # type: ignore[arg-type]

    def test_config_variant_helper(self):
        cfg = EVAL.with_(digit_style="ascii")
        self.assertEqual(cfg.digit_style, "ascii")
        self.assertEqual(EVAL.digit_style, "preserve")  # original untouched

    def test_english_and_numbers_survive(self):
        text = "COVID-19 \u06a9\u06d2 \u0644\u06cc\u06d2 Rs. 14,500/-"
        out = normalize(text, EVAL)
        self.assertIn("COVID-19", out)
        self.assertIn("14,500", out)


class DiagnosticTests(unittest.TestCase):
    def test_flags_arabic_variants(self):
        codes = {d.code for d in diagnose(ARABIC_KAF + ARABIC_YEH)}
        self.assertIn("arabic_variant", codes)

    def test_flags_presentation_forms(self):
        codes = {d.code for d in diagnose("\ufefb")}
        self.assertIn("presentation_form", codes)

    def test_flags_bom_and_controls(self):
        codes = {d.code for d in diagnose(BOM + "\u200f" + URDU_KAF)}
        self.assertIn("bom", codes)
        self.assertIn("format_char", codes)

    def test_flags_empty_label(self):
        codes = {d.code for d in diagnose("   ")}
        self.assertIn("empty", codes)

    def test_flags_latin_only_label(self):
        codes = {d.code for d in diagnose("hello world")}
        self.assertIn("no_arabic_script", codes)

    def test_clean_urdu_label_has_no_arabic_variant_warning(self):
        clean = "\u06a9\u06d2 \u0644\u06cc\u06d2"  # کے لیے
        codes = {d.code for d in diagnose(clean)}
        self.assertNotIn("arabic_variant", codes)
        self.assertNotIn("presentation_form", codes)

    def test_diag_dict_has_codepoints(self):
        diag = next(d for d in diagnose(ARABIC_KAF) if d.code == "arabic_variant")
        rendered = diag.to_dict()["codepoints"]
        self.assertEqual(rendered, ["U+0643"])


if __name__ == "__main__":
    unittest.main()
