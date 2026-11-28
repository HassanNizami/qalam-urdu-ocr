"""Repair merged words in mined training labels (split-only, lexicon DP).

The mined labels (qaari-lines) sometimes fuse two words into one token
(``کیالیکن`` for ``کیا لیکن``). This script inserts a space only where the
token splits into parts that are all lexicon words and the split is clearly
more likely than the fused form. It never merges tokens and never changes a
character: removing all whitespace from the output gives the input back.

Lexicon: word counts from the clean human labels (UTRSet real, min-count 2).
The joined token's own count comes from the same counts, unthresholded.

Acceptance for a token with best split parts p_1..p_k (k >= 2):
    expected = prod(c(p_i)) / N^(k-1)        # split count under independence
    split iff  expected >= margin * (c(token) + 1)

The DP maximises prod(c(p_i)) over all segmentations with k >= 2 parts, so the
split it evaluates is the most probable one. A part must contain a letter, so
punctuation is never split off.

Outputs (originals are read-only):
  data/train-lines/qaari-lines-clean/labels/<name>.txt   repaired labels
  data/train-lines/qaari-lines-clean/report.json        counts and examples

Usage:
  kaggle/clean_labels.py [--margin 10] [--min-count 2]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINED_DIR = ROOT / "data/train-lines/qaari-lines/labels"
LEXICON_DIR = ROOT / "data/train-lines/utrset-real/labels"
OUT_DIR = ROOT / "data/train-lines/qaari-lines-clean"

BOM = "\ufeff"
TOKEN = re.compile(r"\S+")
MAX_EXAMPLES = 60


@dataclass(frozen=True)
class Lexicon:
    counts: Counter[str]  # all token counts, unthresholded
    total: int  # N, the total token count
    min_count: int
    max_len: int  # longest word that can be a part

    def part_log_prob(self, word: str) -> float | None:
        """log(c(word) / N) for a usable part, or None if it cannot be a part."""
        count = self.counts.get(word, 0)
        if count < self.min_count or not any(ch.isalpha() for ch in word):
            return None
        return math.log(count / self.total)

    @classmethod
    def from_counts(cls, counts: Counter[str], min_count: int, total: int | None = None) -> Lexicon:
        max_len = max((len(w) for w, c in counts.items() if c >= min_count), default=0)
        return cls(counts=counts, total=sum(counts.values()) if total is None else total,
                   min_count=min_count, max_len=max_len)


def tokens_of(text: str) -> list[str]:
    body = text[1:] if text.startswith(BOM) else text
    return TOKEN.findall(body)


def build_lexicon(label_dir: Path, min_count: int) -> Lexicon:
    counts: Counter[str] = Counter()
    for path in sorted(label_dir.glob("*.txt")):
        counts.update(tokens_of(path.read_text(encoding="utf-8")))
    return Lexicon.from_counts(counts, min_count)


def best_split(token: str, lex: Lexicon) -> list[str] | None:
    """Most probable segmentation of *token* into >= 2 lexicon words, or None.

    any_*: best segmentation of token[:j] into >= 1 parts (empty prefix = 0).
    two_*: best segmentation of token[:j] into >= 2 parts.
    """
    n = len(token)
    neg = -math.inf
    any_score = [neg] * (n + 1)
    any_back = [0] * (n + 1)
    two_score = [neg] * (n + 1)
    two_back = [0] * (n + 1)
    any_score[0] = 0.0
    for j in range(1, n + 1):
        for i in range(max(0, j - lex.max_len), j):
            part = lex.part_log_prob(token[i:j])
            if part is None:
                continue
            if i == 0:
                if part > any_score[j]:
                    any_score[j], any_back[j] = part, 0
                continue
            if any_score[i] == neg:
                continue
            cand = any_score[i] + part
            if cand > any_score[j]:
                any_score[j], any_back[j] = cand, i
            if cand > two_score[j]:
                two_score[j], two_back[j] = cand, i
    if two_score[n] == neg:
        return None
    parts = [token[two_back[n]:n]]
    j = two_back[n]
    while j > 0:
        i = any_back[j]
        parts.append(token[i:j])
        j = i
    parts.reverse()
    return parts


def split_is_clean(token: str, parts: list[str], lex: Lexicon, margin: float) -> bool:
    """True if the split's expected count beats the joined count by *margin*.

    expected = prod(c(p_i)) / N^(k-1) = N * prod(c(p_i) / N).
    """
    log_probs = [lex.part_log_prob(p) for p in parts]
    if None in log_probs:
        return False
    log_expected = math.log(lex.total) + sum(lp for lp in log_probs if lp is not None)
    joined = lex.counts.get(token, 0)
    joined_eff = 0 if joined < 5 else joined
    return log_expected - math.log(joined_eff + 1) >= math.log(margin)


def repair_token(token: str, lex: Lexicon, margin: float) -> list[str] | None:
    """Parts of *token* if it should be split, else None."""
    parts = best_split(token, lex)
    if parts is None or not split_is_clean(token, parts, lex, margin):
        return None
    return parts


def repair_text(text: str, lex: Lexicon, margin: float) -> tuple[str, list[tuple[str, list[str]]]]:
    """Repaired label text and the (token, parts) pairs that were split."""
    bom = BOM if text.startswith(BOM) else ""
    body = text[len(bom):]
    pieces: list[str] = []
    changes: list[tuple[str, list[str]]] = []
    pos = 0
    for match in TOKEN.finditer(body):
        pieces.append(body[pos:match.start()])
        token = match.group()
        parts = repair_token(token, lex, margin)
        if parts is None:
            pieces.append(token)
        else:
            pieces.append(" ".join(parts))
            changes.append((token, parts))
        pos = match.end()
    pieces.append(body[pos:])
    repaired = bom + "".join(pieces)
    if re.sub(r"\s", "", repaired) != re.sub(r"\s", "", text):
        raise AssertionError("repair changed a non-space character")
    return repaired, changes


def run(labels_dir: Path, lex: Lexicon, margin: float, out_dir: Path) -> dict:
    if out_dir.resolve() == labels_dir.resolve() or labels_dir.resolve() in out_dir.resolve().parents:
        raise ValueError("output must not be the input label directory")
    started = time.monotonic()
    out_labels = out_dir / "labels"
    out_labels.mkdir(parents=True, exist_ok=True)
    lines_total = lines_changed = tokens_total = tokens_split = inserted = 0
    part_dist: Counter[int] = Counter()
    examples: list[dict] = []
    paths = sorted(labels_dir.glob("*.txt"))
    for path in paths:
        text = path.read_text(encoding="utf-8")
        repaired, changes = repair_text(text, lex, margin)
        (out_labels / path.name).write_text(repaired, encoding="utf-8")
        lines_total += 1
        tokens_total += len(tokens_of(text))
        if changes:
            lines_changed += 1
        for token, parts in changes:
            tokens_split += 1
            inserted += len(parts) - 1
            part_dist[len(parts)] += 1
            if len(examples) < MAX_EXAMPLES:
                examples.append({"label": path.name, "token": token, "parts": parts})
    report = {
        "labels_dir": str(labels_dir),
        "out_dir": str(out_dir),
        "margin": margin,
        "min_count": lex.min_count,
        "lexicon_types": sum(1 for c in lex.counts.values() if c >= lex.min_count),
        "lexicon_tokens": lex.total,
        "lines_total": lines_total,
        "lines_changed": lines_changed,
        "tokens_total": tokens_total,
        "tokens_split": tokens_split,
        "spaces_inserted": inserted,
        "part_distribution": {str(k): v for k, v in sorted(part_dist.items())},
        "seconds": round(time.monotonic() - started, 2),
        "examples": examples,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--margin", type=float, default=10.0,
                        help="split only if expected split count >= margin * (joined count + 1)")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--labels", type=Path, default=MINED_DIR)
    parser.add_argument("--lexicon", type=Path, default=LEXICON_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.margin <= 0:
        parser.error("--margin must be > 0")
    if args.min_count < 1:
        parser.error("--min-count must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lex = build_lexicon(args.lexicon, args.min_count)
    report = run(args.labels, lex, args.margin, args.out)
    summary = {k: v for k, v in report.items() if k != "examples"}
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
