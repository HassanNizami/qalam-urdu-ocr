"""Tests for the character n-gram LM and leakage filter."""

from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path

from qalam_ocr.lm import SPACE, CharLM, leakage_filter

CORPUS = [
    "یہ ایک چھوٹا سا جملہ ہے",
    "پاکستان کا دارالحکومت اسلام آباد ہے",
    "ہم سب مل کر اردو زبان پڑھتے ہیں",
    "آج موسم بہت اچھا ہے اور ہم باہر جا رہے ہیں",
    "کتاب میز پر رکھی ہوئی ہے",
    "بچے اسکول میں تعلیم حاصل کر رہے ہیں",
] * 20

HELD_OUT = "ہم اسکول جا رہے ہیں"


def _garbage(length: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    return "".join(chr(rng.randrange(0x0621, 0x064B)) for _ in range(length))


def _trained() -> CharLM:
    lm = CharLM(order=6, backoff=0.4)
    lm.train(CORPUS)
    return lm


def test_score_prefers_urdu_over_garbage() -> None:
    lm = _trained()
    garbage = _garbage(len(HELD_OUT), seed=1)
    assert lm.score(HELD_OUT) > lm.score(garbage)


def test_logprob_unseen_6gram_falls_back_without_error() -> None:
    lm = _trained()
    value = lm.logprob("QQQQQ", "Q")
    assert math.isfinite(value)
    assert value == math.log10(1e-9)


def test_logprob_backs_off_to_seen_unigram() -> None:
    lm = _trained()
    # Context is unseen at every length, but the next char is a seen unigram.
    value = lm.logprob("QQQQQ", "ی")
    assert math.isfinite(value)
    assert value > math.log10(1e-9)
    assert value < 0.0


def test_score_is_finite_and_per_character() -> None:
    lm = _trained()
    assert math.isfinite(lm.score(""))
    assert math.isfinite(lm.score(HELD_OUT + SPACE + HELD_OUT))


def test_leakage_filter_drops_copied_line() -> None:
    ref = ["abcdefghijklmnopqrstuvwxyz0123456789 the reference sentence continues here"]
    line = "xx abcdefghijklmnopqrstuvwxyz0123456789 yy"
    assert leakage_filter([line], ref, window=20) == []


def test_leakage_filter_keeps_19_char_overlap() -> None:
    ref = ["abcdefghijklmnopqrstuvwxyz0123456789"]
    line = "abcdefghijklmnopqrs#*&%$@!~^"  # shares exactly 19 chars: a..s
    assert leakage_filter([line], ref, window=20) == [line]


def test_leakage_filter_preserves_order() -> None:
    ref = ["abcdefghijklmnopqrstuvwxyz0123456789"]
    lines = [
        "first line with nothing shared!!",
        "abcdefghijklmnopqrstuvwxyz0123456789",
        "second clean line, no overlap .",
        "xabcdefghijklmnopqrstuvwxyz0123456",
        "third clean line, no overlap ..",
    ]
    assert leakage_filter(lines, ref, window=20) == [
        lines[0], lines[2], lines[4]]


def test_save_load_round_trip_gives_identical_scores() -> None:
    lm = _trained()
    probes = [HELD_OUT, _garbage(12, seed=3), ""]
    expected = [lm.score(p) for p in probes]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lm.json"
        lm.save(path)
        loaded = CharLM.load(path)
    assert loaded.order == lm.order
    assert loaded.backoff == lm.backoff
    assert [loaded.score(p) for p in probes] == expected

