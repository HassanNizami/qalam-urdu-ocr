"""Contract tests for kaggle/protocol.py: no network, no model, no data."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "protocol.py"


def _load():
    spec = importlib.util.spec_from_file_location("qalam_protocol", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


protocol = _load()


def _pool(groups: int = 20, per_group: int = 10) -> list[str]:
    return [
        f"data/pd-lines3/book-{group:02d}/line-{line:03d}.png"
        for group in range(groups)
        for line in range(per_group)
    ]


def test_group_key_handles_all_three_path_shapes():
    item = "0123456789abcdef01234567"
    assert protocol.group_key(f"data/newspaper/{item}/{item}-L007.png") == item
    assert protocol.group_key(f"qaari-lines/train/{item}-L000.png") == item
    assert protocol.group_key("data/pd-lines3/history-of-urdu/line-042.png") == "history-of-urdu"
    assert protocol.group_key("data/misc/pages/page-1.png") == "pages"


def test_group_never_lands_in_both_sides():
    rows = _pool()
    train, dev = protocol.grouped_split(rows, dev_frac=0.25, seed=20261202)

    train_groups = {protocol.group_key(row) for row in train}
    dev_groups = {protocol.group_key(row) for row in dev}
    assert train_groups.isdisjoint(dev_groups)
    assert train_groups | dev_groups == {protocol.group_key(row) for row in rows}
    assert len(train) + len(dev) == len(rows)

    sides: dict[str, set[str]] = {}
    for row in train:
        sides.setdefault(protocol.group_key(row), set()).add("train")
    for row in dev:
        sides.setdefault(protocol.group_key(row), set()).add("dev")
    assert all(len(names) == 1 for names in sides.values())


def test_same_seed_same_split_and_different_seed_differs():
    rows = _pool()
    first = protocol.grouped_split(rows, dev_frac=0.25, seed=20261202)
    second = protocol.grouped_split(rows, dev_frac=0.25, seed=20261202)
    other = protocol.grouped_split(rows, dev_frac=0.25, seed=20261203)

    assert first == second
    assert first != other


def test_dev_fraction_is_within_two_points_of_requested():
    rows = _pool()
    _, dev = protocol.grouped_split(rows, dev_frac=0.10, seed=20261202)
    actual = 100.0 * len(dev) / len(rows)
    assert abs(actual - 10.0) <= 2.0


def test_micro_cer_pools_characters_instead_of_averaging_lines():
    refs = ["ab", "cd", "efgh"]
    hyps = ["xb", "cd", "efxx"]
    metrics = protocol.score(refs, hyps)

    assert metrics["n"] == 3
    assert metrics["micro_cer"] == pytest.approx(37.5)  # 3 edits / 8 reference characters
    assert metrics["mean_line_cer"] == pytest.approx((50.0 + 0.0 + 50.0) / 3)


def test_empty_hypothesis_against_text_scores_100():
    metrics = protocol.score(["abc"], [""])

    assert metrics["micro_cer"] == pytest.approx(100.0)
    assert metrics["median_line_cer"] == pytest.approx(100.0)
    assert metrics["mean_line_cer"] == pytest.approx(100.0)
    assert metrics["share_over_50"] == pytest.approx(100.0)


def test_empty_reference_counts_in_n_but_is_skipped_for_line_stats():
    metrics = protocol.score(["", "abcdefghij"], ["xyz", "abcdefghij"])

    assert metrics["n"] == 2
    assert metrics["median_line_cer"] == 0.0
    assert metrics["mean_line_cer"] == 0.0
    assert metrics["share_over_50"] == 0.0


def test_median_and_share_over_50_on_hand_built_lines():
    ref = "abcdefghij"
    hyps = [ref, "abcdexxxxx", "abcdxxxxxx", "xxxxxxxxxx"]
    metrics = protocol.score([ref] * 4, hyps)

    # Per-line CERs are 0, 50, 60 and 100 percent; median is 55 and two lines exceed 50.
    assert metrics["median_line_cer"] == pytest.approx(55.0)
    assert metrics["share_over_50"] == pytest.approx(50.0)


def test_length_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        protocol.score(["a"], [])


def test_format_block_is_fixed_order_two_decimals_and_ends_with_eval():
    block = protocol.format_block(protocol.score(["ab"], ["xb"]))
    lines = block.splitlines()

    assert [line.split("=", 1)[0] for line in lines] == [
        "n",
        "micro_cer",
        "micro_wer",
        "median_line_cer",
        "share_over_50",
        "mean_line_cer",
        "normalizer",
    ]
    assert lines[1] == "micro_cer=50.00"
    assert lines[-1] == "normalizer=eval"
