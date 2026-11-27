"""Character n-gram language model for scoring Urdu OCR hypotheses.

Why a character LM
------------------
The planned decoder is CTC beam search, and CTC output is characters. A word
LM cannot score a hypothesis whose spacing is wrong or whose letters are
substituted (the usual failure for Urdu, where one missing dot changes the
word and the space between joined words is often dropped or invented). A
character model penalizes those errors directly, one character at a time, and
it needs no lexicon, so out-of-vocabulary names and numbers are not punished
as hard as they would be by a word model.

Why stupid backoff
------------------
KenLM does not build in this environment, and Kneser-Ney smoothing needs
continuation counts that are costly to maintain in pure Python. Stupid backoff
(Brants et al., 2007) uses only raw counts: it takes the longest seen context,
and each backoff step multiplies the score by a fixed factor. It is not a
normalized probability distribution, but for ranking beam hypotheses against
each other that is sufficient.

Scope
-----
This module is scoring-only. It is used to rerank or prune decoder hypotheses.
It never generates text and never touches the recognizer weights. Text is
canonicalized with the ``EVAL`` preset before counting and scoring, so the LM
sees the same surface form as the metrics.

Padding uses single control characters (``BOS``/``EOS``) rather than the
multi-character strings ``"<s>"``/``"</s>"``, so every context is a plain
string and the count table stays a flat ``context -> {char: count}`` mapping.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path

from qalam_ocr.normalization import EVAL, normalize

__all__ = ["SPACE", "BOS", "EOS", "CharLM", "leakage_filter"]

SPACE = "\u0020"
BOS = "\x02"
EOS = "\x03"

_UNSEEN_LOG10 = math.log10(1e-9)


class CharLM:
    """Character n-gram model with stupid backoff; scores are log10 values."""

    def __init__(self, order: int = 6, backoff: float = 0.4) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        if not 0.0 < backoff <= 1.0:
            raise ValueError("backoff must be in (0, 1]")
        self.order = order
        self.backoff = backoff
        self._log_backoff = math.log10(backoff)
        self._counts: dict[str, dict[str, int]] = {}
        self._totals: dict[str, int] = {}

    def train(self, texts: Iterable[str]) -> None:
        """Accumulate n-gram counts (n = 1..order) from normalized texts."""
        order = self.order
        pad = BOS * (order - 1)
        counts = self._counts
        totals = self._totals
        for text in texts:
            padded = pad + normalize(text, EVAL) + EOS
            for i in range(order - 1, len(padded)):
                ch = padded[i]
                for k in range(order):
                    ctx = padded[i - k:i]
                    nxt = counts.get(ctx)
                    if nxt is None:
                        nxt = counts[ctx] = {}
                    nxt[ch] = nxt.get(ch, 0) + 1
                    totals[ctx] = totals.get(ctx, 0) + 1

    def logprob(self, context: str, ch: str) -> float:
        """log10 P(ch | context) by stupid backoff; unseen unigram -> log10(1e-9)."""
        ctx = context[-(self.order - 1):] if self.order > 1 else ""
        penalty = 0.0
        for k in range(len(ctx), -1, -1):
            c = ctx[len(ctx) - k:]
            nxt = self._counts.get(c)
            if nxt is not None:
                n = nxt.get(ch)
                if n:
                    return math.log10(n / self._totals[c]) + penalty
            penalty += self._log_backoff
        return _UNSEEN_LOG10

    def score(self, text: str) -> float:
        """Per-character average log10 probability of the text plus end token."""
        norm = normalize(text, EVAL)
        seq = norm + EOS
        ctx_len = self.order - 1
        padded = BOS * ctx_len + seq
        total = 0.0
        for i, ch in enumerate(seq):
            total += self.logprob(padded[i:i + ctx_len], ch)
        return total / (len(norm) + 1)

    def save(self, path: str | Path) -> None:
        payload = {"order": self.order, "backoff": self.backoff, "counts": self._counts}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path: str | Path) -> CharLM:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        lm = cls(order=int(payload["order"]), backoff=float(payload["backoff"]))
        lm._counts = {ctx: {ch: int(n) for ch, n in nxt.items()}
                      for ctx, nxt in payload["counts"].items()}
        lm._totals = {ctx: sum(nxt.values()) for ctx, nxt in lm._counts.items()}
        return lm


def leakage_filter(lines: Iterable[str], references: Iterable[str],
                   window: int = 20) -> list[str]:
    """Drop lines sharing any contiguous ``window``-char substring with a reference.

    Both sides are normalized with ``EVAL`` first. Reference windows are stored
    in a set, so the check is linear in the total number of characters.
    Returns the kept lines, in their original order and form.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    seen: set[str] = set()
    for ref in references:
        norm = normalize(ref, EVAL)
        for i in range(len(norm) - window + 1):
            seen.add(norm[i:i + window])
    kept: list[str] = []
    for line in lines:
        norm = normalize(line, EVAL)
        if any(norm[i:i + window] in seen for i in range(len(norm) - window + 1)):
            continue
        kept.append(line)
    return kept
