"""Tests for the conservative OCR formatting-cleanup layer."""

from __future__ import annotations

import pytest

from qalam_ocr.formatting import clean_formatting


def test_punctuation_and_space_cleanup():
    assert clean_formatting("سلام  ،دنیا") == "سلام، دنیا"
    assert clean_formatting("محمد ( علی )") == "محمد (علی)"
    assert clean_formatting("90ڈالر)فی ٹن رہے") == "90ڈالر) فی ٹن رہے"
    assert clean_formatting("الف   ب\tج") == "الف ب ج"


def test_preserves_letters_digits_and_newlines():
    text = "5پلیش ہیٹر 1 عدد\n\nدوسری سطر 12"
    assert clean_formatting(text) == text
    text2 = "پہلی سطر  \r\n\r\n دوسری،سطر"
    assert clean_formatting(text2) == "پہلی سطر\n\nدوسری، سطر"


def test_clean_formatting_is_idempotent():
    for text in ("سلام  ،دنیا", "پہلی ( سطر )\n\n دوسری،سطر", "5پلیش ہیٹر 1 عدد"):
        once = clean_formatting(text)
        assert clean_formatting(once) == once


def test_clean_formatting_rejects_non_string():
    with pytest.raises(TypeError):
        clean_formatting(None)
