"""CTC prefix beam search with an optional character language model.

Acoustic scores stay in natural log and live only in the per-prefix
(pb, pnb) pair, so prefix merging is exact. LM scores are kept separately
per prefix: CharLM returns log10 values, which are converted to natural log
before use and never mixed with the acoustic base.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["prefix_beam_search"]

_LM_CONTEXT = 5
_MIN_TOKEN_LP = math.log(1e-3)
_MAX_CANDIDATES = 15
_FRAME_MARGIN = 20.0
_LN10 = math.log(10.0)
_NEG_INF = float("-inf")


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def _lse(a: float, b: float) -> float:
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def _entry(acc: dict[tuple[int, ...], list[float]], pre: tuple[int, ...]) -> list[float]:
    e = acc.get(pre)
    if e is None:
        e = acc[pre] = [_NEG_INF, _NEG_INF]
    return e


def prefix_beam_search(
    logits: Any,
    blank: int,
    lm: Any = None,
    alpha: float = 0.0,
    beta: float = 0.0,
    beam: int = 25,
    *,
    chars: Sequence[str] | None = None,
    return_beams: bool = False,
) -> Any:
    """Decode a (T, V) logit matrix with CTC prefix beam search.

    ``lm`` is any object with ``logprob(context, ch) -> log10 probability``
    (e.g. ``CharLM``). ``chars`` maps class id to its character for the LM; if
    omitted, class id ``c`` is treated as ``chr(c)``.

    Returns ``(prefix, score)`` where prefix is a tuple of class ids, or, when
    ``return_beams`` is True, the full ranked list of ``(prefix, score)``.
    """
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("logits must have shape (T, V)")
    num_frames, num_classes = x.shape
    if not 0 <= blank < num_classes:
        raise ValueError("blank must index a class in logits")
    if beam < 1:
        raise ValueError("beam must be >= 1")

    lp = _log_softmax(x)
    rows = lp.tolist()
    use_lm = lm is not None
    memo: dict[tuple[str, int], float] = {}

    def char_of(c: int) -> str:
        return chars[c] if chars is not None else chr(c)

    def lm_delta(prefix: tuple[int, ...], c: int) -> float:
        if not use_lm:
            return 0.0
        ctx = "".join(char_of(i) for i in prefix[-_LM_CONTEXT:])
        key = (ctx, c)
        val = memo.get(key)
        if val is None:
            val = _LN10 * float(lm.logprob(ctx, char_of(c)))
            memo[key] = val
        return val

    def total(prefix: tuple[int, ...], pb: float, pnb: float, lm_val: float) -> float:
        return _lse(pb, pnb) + alpha * lm_val + beta * len(prefix)

    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    lm_score: dict[tuple[int, ...], float] = {(): 0.0}

    for t in range(num_frames):
        row = rows[t]
        scores = {
            pre: total(pre, pb, pnb, lm_score[pre]) for pre, (pb, pnb) in beams.items()
        }
        frame_best = max(scores.values())

        order = np.argsort(-lp[t], kind="stable")
        cands: list[int] = []
        for c in order.tolist():
            if c == blank or row[c] <= _MIN_TOKEN_LP:
                continue
            cands.append(c)
            if len(cands) == _MAX_CANDIDATES:
                break

        acc: dict[tuple[int, ...], list[float]] = {}

        for pre, (pb, pnb) in beams.items():
            if scores[pre] < frame_best - _FRAME_MARGIN:
                continue
            ptot = _lse(pb, pnb)
            stay = _entry(acc, pre)
            stay[0] = _lse(stay[0], ptot + row[blank])
            last = pre[-1] if pre else None
            if last is not None:
                stay[1] = _lse(stay[1], pnb + row[last])
            for c in cands:
                src = pb if c == last else ptot
                if src == _NEG_INF:
                    continue
                nxt = pre + (c,)
                ext = _entry(acc, nxt)
                ext[1] = _lse(ext[1], src + row[c])
                if nxt not in lm_score:
                    lm_score[nxt] = lm_score[pre] + lm_delta(pre, c)

        beams = {pre: (e[0], e[1]) for pre, e in acc.items()}
        scores = {
            pre: total(pre, pb, pnb, lm_score[pre]) for pre, (pb, pnb) in beams.items()
        }
        kept = sorted(beams, key=lambda p: scores[p], reverse=True)[:beam]
        beams = {pre: beams[pre] for pre in kept}
        lm_score = {pre: lm_score[pre] for pre in kept}

    ranked = sorted(
        ((pre, total(pre, pb, pnb, lm_score[pre])) for pre, (pb, pnb) in beams.items()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if return_beams:
        return ranked
    return ranked[0]
