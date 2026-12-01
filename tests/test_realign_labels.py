"""kaggle/realign_labels.py on synthetic strings: no checkpoint, no model, no network."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "realign_labels.py"

HYP = "یہ بات تو سب جانتے ہیں"        # 6 words: what the crop shows
UNRELATED = "کرکٹ میچ ٹیم کھلاڑی گراؤنڈ اسٹیڈیم"  # 6 words, shares no sentence with HYP


def _load_script():
    spec = importlib.util.spec_from_file_location("realign_labels", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


realign = _load_script()


def test_shift_right_by_two_words_drops_leading_words():
    label = "ایک دو " + HYP
    span = realign.word_shift_search(label, HYP)
    assert span is not None
    assert (span.start, span.end) == (2, 8)
    assert span.cer == 0.0


def test_shift_left_by_one_word_drops_trailing_word():
    label = HYP + " ختم"
    span = realign.word_shift_search(label, HYP)
    assert span is not None
    assert (span.start, span.end) == (0, 6)
    assert span.cer == 0.0


def test_identical_label_is_its_own_full_span():
    span = realign.word_shift_search(HYP, HYP)
    assert span is not None
    assert (span.start, span.end) == (0, 6)
    assert span.cer == 0.0


def test_unrelated_label_has_high_span_cer():
    span = realign.word_shift_search(UNRELATED, HYP)
    assert span is not None
    assert span.cer > realign.MAX_CER
    assert not realign.accept_shift(1.0, span.cer)


def test_no_span_inside_word_window_returns_none():
    # one label word against a 10-word hypothesis: no span reaches within 4 words of 10
    assert realign.word_shift_search("ایک", " ".join(["لفظ"] * 10)) is None


@pytest.mark.parametrize(
    ("baseline", "best", "expected"),
    [
        (0.5, 0.3, True),     # exactly 0.6 x baseline (0.3), under MAX_CER
        (0.5, 0.31, False),   # just over 0.6 x baseline
        (1.0, 0.35, True),    # exactly MAX_CER; the ratio rule alone would allow 0.6
        (1.0, 0.36, False),   # just over MAX_CER; ratio 0.36 < 0.6 is not enough
        (0.3, 0.2, False),    # 0.2 > 0.6 x 0.3 = 0.18
        (0.3, 0.0, True),
    ],
)
def test_accept_shift_thresholds(baseline, best, expected):
    assert realign.accept_shift(baseline, best) is expected


def test_decide_identical_is_unchanged_with_original_text():
    decision = realign.decide(HYP, HYP)
    assert decision.action == "unchanged"
    assert decision.text == HYP
    assert decision.shift == 0


def test_decide_shift_keeps_original_words_and_signed_shift():
    right = realign.decide("ایک دو " + HYP, HYP)
    assert right.action == "shifted"
    assert right.text == HYP
    assert right.shift == 2

    left = realign.decide(HYP + " ختم", HYP)
    assert left.action == "shifted"
    assert left.text == HYP
    assert left.shift == -1


def test_decide_drops_unrelated_label_as_unexplained():
    decision = realign.decide(UNRELATED, HYP)
    assert decision.action == "dropped"
    assert decision.text is None


def test_summarise_counts_histogram_and_means():
    decisions = [
        realign.Decision("unchanged", "a", 0.1, 0.1, 0),
        realign.Decision("shifted", "b", 0.5, 0.2, 2),
        realign.Decision("shifted", "c", 0.5, 0.2, 2),
        realign.Decision("shifted", "d", 0.5, 0.1, -1),
        realign.Decision("dropped", None, 0.9, None, None),
    ]
    report = realign.summarise(decisions, Path("pool.jsonl"), Path("model.pt"))
    assert report["rows"] == 5
    assert report["kept"] == 4
    assert report["kept_unchanged"] == 1
    assert report["shifted"] == {"count": 3, "histogram": {"-1": 1, "+2": 2}}
    assert report["dropped"] == {"count": 1, "reasons": {"unexplained": 1}}
    assert report["mean_cer_before"] == pytest.approx((0.1 + 0.5 + 0.5 + 0.5) / 4)
    assert report["mean_cer_after"] == pytest.approx((0.1 + 0.2 + 0.2 + 0.1) / 4)
