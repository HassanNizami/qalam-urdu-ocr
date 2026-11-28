"""Hand-made cases for kaggle/clean_labels.py: split-only lexicon repair."""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "clean_labels.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("clean_labels", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _lexicon(module):
    counts = Counter({"کیا": 500, "لیکن": 400, "اب": 300})
    return module.Lexicon.from_counts(counts, min_count=2, total=1000)


def test_clean_token_is_untouched():
    module = _load_script()
    lex = _lexicon(module)
    assert module.repair_token("کیا", lex, margin=10) is None
    assert module.repair_text("کیا\n", lex, margin=10)[0] == "کیا\n"


def test_merged_two_word_token_is_split():
    module = _load_script()
    lex = _lexicon(module)
    assert module.repair_token("کیالیکن", lex, margin=10) == ["کیا", "لیکن"]
    repaired, changes = module.repair_text("کانسرٹ کیالیکن اب\n", lex, margin=10)
    assert repaired == "کانسرٹ کیا لیکن اب\n"
    assert changes == [("کیالیکن", ["کیا", "لیکن"])]


def test_out_of_vocabulary_token_is_untouched():
    module = _load_script()
    lex = _lexicon(module)
    assert module.repair_token("زیبائش", lex, margin=10) is None
    assert module.repair_text("زیبائش\n", lex, margin=10)[0] == "زیبائش\n"


def test_joined_count_threshold():
    module = _load_script()
    # expected split = 1000 * 0.15 * 0.10 = 15: between margin*1 and margin*2
    counts = Counter({"کیا": 150, "لیکن": 100, "کیالیکن": 1, "کیاکیا": 40})
    lex = module.Lexicon.from_counts(counts, min_count=2, total=1000)
    # joined count 1 (< 5) is no evidence, so common parts split
    assert module.repair_token("کیالیکن", lex, margin=10) == ["کیا", "لیکن"]
    # joined count 40 is real evidence against the split
    assert module.repair_token("کیاکیا", lex, margin=10) is None


def test_three_part_token_is_split():
    module = _load_script()
    lex = _lexicon(module)
    assert module.repair_token("کیالیکناب", lex, margin=10) == ["کیا", "لیکن", "اب"]
