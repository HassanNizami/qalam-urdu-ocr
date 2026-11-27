"""Tests for CTC prefix beam search with the character LM."""

from __future__ import annotations

import difflib
import itertools
import math
import time

import numpy as np

from qalam_ocr.ctc_beam import prefix_beam_search
from qalam_ocr.lm import CharLM


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _collapse(path: tuple[int, ...], blank: int) -> tuple[int, ...]:
    out: list[int] = []
    prev = None
    for c in path:
        if c != prev and c != blank:
            out.append(c)
        prev = c
    return tuple(out)


def _greedy(logits: np.ndarray, blank: int) -> tuple[int, ...]:
    return _collapse(tuple(int(i) for i in logits.argmax(axis=1)), blank)


def _cer(hyp: tuple[int, ...], ref: tuple[int, ...]) -> float:
    if not ref:
        return float(len(hyp) > 0)
    matched = sum(
        b.size
        for b in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks()
    )
    return (len(ref) - matched) / len(ref)


def test_matches_brute_force_over_all_paths() -> None:
    rng = np.random.default_rng(0)
    logits = rng.uniform(-1.0, 1.0, size=(4, 3))
    blank = 0
    probs = _softmax(logits)

    brute: dict[tuple[int, ...], float] = {}
    for path in itertools.product(range(3), repeat=4):
        p = math.prod(probs[t, c] for t, c in enumerate(path))
        key = _collapse(path, blank)
        brute[key] = brute.get(key, 0.0) + p

    best_brute = max(brute, key=brute.__getitem__)
    beams = prefix_beam_search(logits, blank, beam=1000, return_beams=True)

    assert beams[0][0] == best_brute
    got = {prefix: math.exp(score) for prefix, score in beams}
    assert set(got) == set(brute)
    for prefix, p in brute.items():
        assert abs(got[prefix] - p) < 1e-9


def test_one_hot_logits_equal_greedy_collapse() -> None:
    blank = 0
    frames = [3, 3, 0, 1, 1, 0, 0, 2, 2, 2, 0, 3]
    logits = np.zeros((len(frames), 4))
    for t, c in enumerate(frames):
        logits[t, c] = 100.0

    prefix, _ = prefix_beam_search(logits, blank, beam=25)
    assert prefix == _greedy(logits, blank)
    assert prefix == (3, 1, 2, 3)


def test_beam_not_worse_than_greedy_on_synthetic_batch() -> None:
    rng = np.random.default_rng(1)
    blank = 0
    vocab = 20
    beam_cers: list[float] = []
    greedy_cers: list[float] = []
    for _ in range(20):
        length = int(rng.integers(5, 12))
        truth = tuple(int(c) for c in rng.integers(1, vocab, size=length))
        frames: list[int] = []
        for c in truth:
            frames.extend([0] * int(rng.integers(0, 3)))
            frames.extend([c] * int(rng.integers(1, 4)))
        frames.extend([0] * int(rng.integers(0, 3)))
        logits = rng.normal(0.0, 1.0, size=(len(frames), vocab))
        for t, c in enumerate(frames):
            logits[t, c] += 2.5
        beam_out, _ = prefix_beam_search(logits, blank, alpha=0.0, beta=0.0, beam=25)
        beam_cers.append(_cer(beam_out, truth))
        greedy_cers.append(_cer(_greedy(logits, blank), truth))

    beam_mean = sum(beam_cers) / len(beam_cers)
    greedy_mean = sum(greedy_cers) / len(greedy_cers)
    assert beam_mean <= greedy_mean + 0.05


def test_char_lm_steers_ambiguous_logits_to_known_string() -> None:
    target = "ابا"
    lm = CharLM(order=2, backoff=0.4)
    lm.train([target] * 50)

    chars = ["", "ا", "ب", "x"]
    blank = 0
    # Acoustically, "ب" and "x" are slightly more likely than "ا" in the
    # frames where the target needs "ا", so the unsteered best is not "ابا".
    logits = np.log(
        np.array(
            [
                [0.10, 0.30, 0.30, 0.30],
                [0.10, 0.30, 0.35, 0.25],
                [0.10, 0.30, 0.30, 0.30],
            ]
        )
    )
    plain, _ = prefix_beam_search(logits, blank, beam=25, chars=chars)
    # The LM sums per-character costs, so beta=2 gives each character a bonus
    # that offsets the LM cost of extra characters; the LM then decides between
    # the acoustically tied candidates.
    steered, _ = prefix_beam_search(
        logits, blank, lm=lm, alpha=1.0, beta=2.0, beam=25, chars=chars
    )
    assert plain != (1, 2, 1)
    assert "".join(chars[i] for i in steered) == target


def test_timing_50_frames_182_classes_beam_25() -> None:
    rng = np.random.default_rng(2)
    logits = rng.normal(0.0, 1.0, size=(50, 182))
    start = time.perf_counter()
    for _ in range(20):
        prefix_beam_search(logits, 0, beam=25)
    elapsed = time.perf_counter() - start
    assert elapsed < 40.0
