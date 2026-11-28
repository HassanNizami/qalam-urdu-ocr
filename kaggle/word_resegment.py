"""Word-lexicon re-segmentation of decoded OCR text (CPU, no training).

The decoder fixes the characters; this script re-decides only the word spaces.
Each hypothesis line is stripped to a character string and a Viterbi DP chooses
word boundaries. A word is either in the lexicon (train labels, count >= min) or
an out-of-lexicon fallback that must equal one of the model's own tokens.

Score (maximised, nats):
    lm_weight * sum_words log P(w | prev)  -  lambda_space * deviations
  * P(w | prev): unigram log p(w) plus a bigram term (stupid backoff: seen bigram
    -> log c(prev,w)/c(prev); unseen -> log 0.4 + log p(w)). OOV p(w) = 1/N.
  * deviations: positions where the chosen boundary disagrees with a model space.

lm_weight 0 reproduces the input exactly (zero-deviation path, ties broken toward
fewer deviations), so it is the built-in sanity check.

The summary is macro CER/WER over pages (per-page mean), normalised with
JIWER_COMPAT and scored against data/eval/unb-829/references.jsonl, matching the
baseline protocol (6.76 CER / 23.79 WER on journal-829-ft.jsonl).

Usage:
  kaggle/word_resegment.py --journal J [--out O] [--lambda-space 0.5] [--lm-weight 1.0]
  Omit --out to score only (used by the sweep; nothing is written).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TRAIN_LABEL_DIRS = (
    ROOT / "data/train-lines/qaari-lines/labels",
    ROOT / "data/train-lines/utrset-real/labels",
)
REFERENCES = ROOT / "data/eval/unb-829/references.jsonl"
BACKOFF = 0.4
BOS = "<s>"


@dataclass
class Lexicon:
    unigram: dict[str, int]
    bigram: dict[tuple[str, str], int]
    context_total: dict[str, int]
    total_tokens: int
    max_len: int = field(default=0)

    def __post_init__(self) -> None:
        if not self.max_len and self.unigram:
            self.max_len = max(len(w) for w in self.unigram)


def build_lexicon(label_dirs: tuple[Path, ...] | list[Path], min_count: int) -> Lexicon:
    """Count words and bigrams over label files; keep words with count >= min_count."""
    from qalam_ocr.normalization import JIWER_COMPAT, normalize

    unigram: Counter[str] = Counter()
    pairs: Counter[tuple[str, str]] = Counter()
    context: Counter[str] = Counter()
    total = 0
    for directory in label_dirs:
        for path in sorted(Path(directory).glob("*.txt")):
            tokens = normalize(path.read_text(encoding="utf-8"), JIWER_COMPAT).split()
            if not tokens:
                continue
            unigram.update(tokens)
            total += len(tokens)
            seq = [BOS, *tokens]
            pairs.update(zip(seq, tokens, strict=False))
            context.update(seq[:-1])
    kept = {w: c for w, c in unigram.items() if c >= min_count}
    bigram = {(a, b): c for (a, b), c in pairs.items()
              if b in kept and (a == BOS or a in kept)}
    context_total = {a: context[a] for a in {a for a, _ in bigram}}
    return Lexicon(unigram=kept, bigram=bigram, context_total=context_total,
                   total_tokens=total)


def _word_logp(lex: Lexicon, word: str) -> float:
    count = lex.unigram.get(word)
    return math.log(count / lex.total_tokens) if count else math.log(1 / lex.total_tokens)


def _bigram_logp(lex: Lexicon, prev: str, word: str) -> float:
    count = lex.bigram.get((prev, word))
    if count:
        return math.log(count / lex.context_total[prev])
    return math.log(BACKOFF) + _word_logp(lex, word)


_TOKEN = re.compile(r"\S+")


def resegment_line(line: str, lex: Lexicon, lm_weight: float, lambda_space: float) -> str:
    """Re-decide the word spaces of one line; characters are never changed.

    A boundary the DP keeps reuses the model's exact whitespace run (JIWER_COMPAT
    keeps runs of spaces), a new boundary gets one space, a removed one vanishes.
    """
    matches = list(_TOKEN.finditer(line))
    if not matches:
        return ""
    tokens = [m.group() for m in matches]
    text = "".join(tokens)
    n = len(text)
    gap = [0] * (n + 1)  # gap[p] = 1 when the model put a space before char p
    ws_at: dict[int, str] = {}  # model whitespace run before char p
    model_spans: set[tuple[int, int]] = set()
    pos = 0
    for k, tok in enumerate(tokens):
        if k:
            gap[pos] = 1
            ws_at[pos] = line[matches[k - 1].end():matches[k].start()]
        model_spans.add((pos, pos + len(tok)))
        pos += len(tok)

    # ends[j] = starts i of admissible spans (i, j): lexicon words, plus OOV
    # spans that are exactly one of the model's own tokens.
    ends: list[list[int]] = [[] for _ in range(n + 1)]
    for i in range(n):
        for j in range(i + 1, min(n, i + lex.max_len) + 1):
            if text[i:j] in lex.unigram:
                ends[j].append(i)
    for i, j in model_spans:
        if text[i:j] not in lex.unigram:
            ends[j].append(i)

    # best[(i, j)] = (score, deviations, previous start h) for last word text[i:j]
    best: dict[tuple[int, int], tuple[float, int, int | None]] = {}
    for j in range(1, n + 1):
        for i in ends[j]:
            word = text[i:j]
            dev_here = sum(gap[i + 1:j]) + (1 if i > 0 and gap[i] == 0 else 0)
            if i == 0:
                score = lm_weight * _bigram_logp(lex, BOS, word) - lambda_space * dev_here
                cand: tuple[float, int, int | None] = (score, dev_here, None)
            else:
                cand = (-math.inf, 0, None)
                for h in ends[i]:
                    prev_score, prev_dev, _ = best[(h, i)]
                    score = (prev_score
                             + lm_weight * _bigram_logp(lex, text[h:i], word)
                             - lambda_space * dev_here)
                    if (score, -(prev_dev + dev_here)) > (cand[0], -cand[1]):
                        cand = (score, prev_dev + dev_here, h)
            best[(i, j)] = cand

    final = max(ends[n], key=lambda h: (best[(h, n)][0], -best[(h, n)][1]))
    spans: list[tuple[int, int]] = []
    key: tuple[int, int] | None = (final, n)
    while key is not None:
        spans.append(key)
        prev_start = best[key][2]
        key = None if prev_start is None else (prev_start, key[0])
    spans.reverse()
    pieces: list[str] = []
    for idx, (i, j) in enumerate(spans):
        if idx:
            pieces.append(ws_at.get(i, " "))
        pieces.append(text[i:j])
    return "".join(pieces)


def resegment_text(text: str, lex: Lexicon, lm_weight: float, lambda_space: float) -> str:
    return "\n".join(resegment_line(line, lex, lm_weight, lambda_space)
                     for line in text.split("\n"))


_STATE: dict[str, object] = {}


def _resegment_job(item: tuple[str, str]) -> tuple[str, str]:
    uid, text = item
    lex = cast(Lexicon, _STATE["lex"])
    lm_weight = cast(float, _STATE["lm"])
    lambda_space = cast(float, _STATE["lam"])
    return uid, resegment_text(text, lex, lm_weight, lambda_space)


def _page_metrics(item: tuple[str, str]) -> tuple[int, int, int, int]:
    """(char edits, ref chars, word edits, ref words) for one page."""
    from qalam_ocr.metrics import edit_distance
    from qalam_ocr.normalization import JIWER_COMPAT, normalize

    ref_raw, hyp_raw = item
    ref = normalize(ref_raw, JIWER_COMPAT)
    hyp = normalize(hyp_raw, JIWER_COMPAT)
    ref_words, hyp_words = ref.split(), hyp.split()
    return (edit_distance(list(ref), list(hyp)), len(ref),
            edit_distance(ref_words, hyp_words), len(ref_words))


def score_texts(texts: dict[str, str], refs: dict[str, str],
                workers: int = 1) -> dict[str, float]:
    """Macro (per-page mean) and micro CER/WER, JIWER_COMPAT normalisation.

    Per-page CER is char edits / max(1, ref chars); per-page WER follows
    metrics.word_error_rate (empty reference: 0 if hyp empty, else 1). Pages are
    scored independently, so the work is spread over *workers* processes.
    """
    missing = [uid for uid in refs if uid not in texts]
    if missing:
        raise ValueError(f"journal misses {len(missing)} reference uids, e.g. {missing[:3]}")
    items = [(refs[uid], texts[uid]) for uid in refs]
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            rows = pool.map(_page_metrics, items, chunksize=8)
    else:
        rows = [_page_metrics(item) for item in items]
    cers = [ce / max(1, rc) for ce, rc, _, _ in rows]
    wers = [(we / rw) if rw else (0.0 if we == 0 else 1.0) for _, _, we, rw in rows]
    char_err = sum(ce for ce, _, _, _ in rows)
    char_ref = sum(rc for _, rc, _, _ in rows)
    word_err = sum(we for _, _, we, _ in rows)
    word_ref = sum(rw for _, _, _, rw in rows)
    return {
        "macro_cer_pct": round(100 * fmean(cers), 4),
        "macro_wer_pct": round(100 * fmean(wers), 4),
        "micro_cer_pct": round(100 * char_err / max(1, char_ref), 4),
        "micro_wer_pct": round(100 * word_err / max(1, word_ref), 4),
    }


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None,
                        help="write the resegmented journal here (omit to score only)")
    parser.add_argument("--references", type=Path, default=REFERENCES)
    parser.add_argument("--lambda-space", type=float, default=0.0,
                        help="nats per deviation from model spaces, in [0, 1]")
    parser.add_argument("--lm-weight", type=float, default=1.0,
                        help="weight on the lexicon/bigram LM term, >= 0")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if not 0.0 <= args.lambda_space <= 1.0:
        parser.error("--lambda-space must be in [0.0, 1.0]")
    if args.lm_weight < 0:
        parser.error("--lm-weight must be >= 0")
    if args.min_count < 1:
        parser.error("--min-count must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lex = build_lexicon(TRAIN_LABEL_DIRS, args.min_count)
    refs = {r["uid"]: r["reference"] for r in load_jsonl(args.references)}
    journal = load_jsonl(args.journal)
    model_texts = {r["uid"]: r["text"] for r in journal}
    _STATE.update(lex=lex, lm=args.lm_weight, lam=args.lambda_space)
    items = [(r["uid"], r["text"]) for r in journal]
    if args.workers > 1:
        with multiprocessing.get_context("fork").Pool(args.workers) as pool:
            new_texts = dict(pool.map(_resegment_job, items, chunksize=8))
    else:
        new_texts = dict(map(_resegment_job, items))

    summary = {
        "journal": str(args.journal),
        "lambda_space": args.lambda_space,
        "lm_weight": args.lm_weight,
        "min_count": args.min_count,
        "lexicon_types": len(lex.unigram),
        "bigram_types": len(lex.bigram),
        "input": score_texts(model_texts, refs, args.workers),
        "output": score_texts(new_texts, refs, args.workers),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for record in journal:
                handle.write(json.dumps({"uid": record["uid"], "text": new_texts[record["uid"]]},
                                        ensure_ascii=False) + "\n")
        summary["out"] = str(args.out)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
