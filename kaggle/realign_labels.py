#!/usr/bin/env python3
"""Re-align mined newspaper labels to the words their line crops actually show.

Input:  --pool, JSONL rows {"image": <path>, "text": <label>}. Image paths resolve against the
        pool file's directory (as in kaggle/owned_eval.py and kaggle/newspaper_pool.py).
        --checkpoint, an owned checkpoint, decoded greedily (no beam, no LM).
Output: --out, the kept rows as {"image", "text"} in input order. A kept label is either the
        original text (unchanged) or a contiguous span of its whitespace words (shifted).
        --report, JSON counts and mean CER before and after over the kept rows.

Per row, after decoding the crop to hyp and normalising label and hyp with normalize(EVAL):
  1. word_shift_search: every span label[i:j] with i <= MAX_LEAD and
     |(j - i) - words(hyp)| <= MAX_WORD_DELTA is scored by CER(span, hyp). The lowest CER wins;
     on a tie the longer span wins.
  2. baseline = CER(whole label, hyp).
     * the winning span is the whole label: kept unchanged if its CER <= MAX_CER, else dropped;
     * otherwise shifted if span CER <= SHIFT_RATIO * baseline AND span CER <= MAX_CER, else
       dropped as 'unexplained'.

A shift is reported as lead - trail, where lead is the number of words cut from the label's
front and trail the number cut from its end: positive means the label started too early,
negative means it ran too far. Labels are never re-cut from the image; only words already in
the label are kept or removed.

Exit status: 0 on success (dropped rows do not fail the run); 2 on bad arguments, a missing
pool, checkpoint or image, or a malformed pool row; 1 when the checkpoint fails to load.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import torch
from PIL import Image

from qalam_ocr.engine.hrnet_ctc import decode_greedy
from qalam_ocr.engine.owned_recogniser import load_owned_checkpoint, preprocess_line
from qalam_ocr.metrics import edit_distance
from qalam_ocr.normalization import EVAL, normalize

IMG_W = 800               # padded line width, the same default as qalam-predict (multiple of 32)
MAX_LEAD = 3              # a span may drop at most this many words from the label's front
MAX_WORD_DELTA = 4        # |span words - hyp words| must stay within this
MAX_CER = 0.35            # absolute ceiling for any kept label
SHIFT_RATIO = 0.6         # a shifted span must be at most 0.6 x the whole-label CER


@dataclass(frozen=True)
class Token:
    raw: str    # the word as written in the label, used for output
    norm: str   # the word after normalize(EVAL); never empty


@dataclass(frozen=True)
class Span:
    start: int  # index of the first kept label token
    end: int    # one past the last kept label token
    cer: float  # CER(span, hyp) on normalised text


@dataclass(frozen=True)
class Decision:
    action: str            # "unchanged", "shifted" or "dropped"
    text: str | None       # the label to write, None when dropped
    baseline: float        # CER(whole label, hyp)
    best: float | None     # CER of the chosen span (None when no span was found)
    shift: int | None      # lead - trail, shifted rows only


def _fail(message: str) -> NoReturn:
    print(f"realign_labels: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def tokens(text: str) -> list[Token]:
    """Whitespace words of text, keeping only words that survive normalisation (a lone tatweel
    is dropped), so word indices match between the label and the output."""
    out: list[Token] = []
    for raw in text.split():
        norm = normalize(raw, EVAL)
        if norm:
            out.append(Token(raw, norm))
    return out


def joined(toks: Sequence[Token]) -> str:
    return " ".join(tok.norm for tok in toks)


def char_error_rate(reference: str, hypothesis: str) -> float:
    """Character error rate over already-normalised strings; an empty reference is 0 only when
    the hypothesis is also empty."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(list(reference), list(hypothesis)) / len(reference)


def word_shift_search(label: str, hyp: str) -> Span | None:
    """The label span that best matches hyp, or None when no span is inside the word window.

    Candidates are label words [start:end) with start <= MAX_LEAD and
    |(end - start) - words(hyp)| <= MAX_WORD_DELTA. Scored by CER(span, hyp), lowest first;
    ties go to the longer span, then the earlier start.
    """
    label_toks = tokens(label)
    hyp_text = joined(tokens(hyp))
    hyp_words = len(hyp_text.split())
    n = len(label_toks)
    best: Span | None = None
    best_key: tuple[float, int] | None = None
    for start in range(min(MAX_LEAD, n - 1) + 1 if n else 0):
        for end in range(start + 1, n + 1):
            if abs((end - start) - hyp_words) > MAX_WORD_DELTA:
                continue
            cer = char_error_rate(joined(label_toks[start:end]), hyp_text)
            key = (cer, -(end - start))
            if best_key is None or key < best_key:
                best_key = key
                best = Span(start, end, cer)
    return best


def accept_shift(baseline: float, best: float) -> bool:
    """A shifted span is kept only when it is at most SHIFT_RATIO x the whole-label CER and at
    most MAX_CER."""
    return best <= SHIFT_RATIO * baseline and best <= MAX_CER


def decide(label: str, hyp: str) -> Decision:
    """Keep, shift or drop one row. Pure: no model, no I/O."""
    label_toks = tokens(label)
    baseline = char_error_rate(joined(label_toks), joined(tokens(hyp)))
    span = word_shift_search(label, hyp)
    if span is None:
        return Decision("dropped", None, baseline, None, None)
    if (span.start, span.end) == (0, len(label_toks)):
        if span.cer <= MAX_CER:
            return Decision("unchanged", label, baseline, span.cer, 0)
        return Decision("dropped", None, baseline, span.cer, None)
    if not accept_shift(baseline, span.cer):
        return Decision("dropped", None, baseline, span.cer, None)
    lead = span.start
    trail = len(label_toks) - span.end
    text = " ".join(tok.raw for tok in label_toks[span.start:span.end])
    return Decision("shifted", text, baseline, span.cer, lead - trail)


def read_pool(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if limit is not None and len(rows) >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("image"), str) or not isinstance(row.get("text"), str):
                _fail(f"{path}:{lineno} needs string 'image' and 'text' fields")
            rows.append(row)
    if not rows:
        _fail(f"{path} holds no rows")
    return rows


def decode_rows(rows: Sequence[dict[str, Any]], root: Path, model: torch.nn.Module,
                charset: list[str], device: torch.device, batch: int) -> list[str]:
    """Greedy-decode every row's image, batch lines per forward pass."""
    hyps: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            tensors = []
            for row in rows[start:start + batch]:
                path = root / row["image"]
                if not path.is_file():
                    _fail(f"image {path} does not exist")
                with Image.open(path) as image:
                    tensors.append(preprocess_line(image, IMG_W))
            hyps.extend(decode_greedy(model(torch.stack(tensors).to(device)), charset))
    return hyps


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarise(decisions: Sequence[Decision], pool: Path, checkpoint: Path) -> dict[str, Any]:
    kept = [d for d in decisions if d.action != "dropped"]
    shifted = [d for d in decisions if d.action == "shifted"]
    histogram = Counter(d.shift for d in shifted)
    dropped = len(decisions) - len(kept)
    return {
        "pool": str(pool),
        "checkpoint": str(checkpoint),
        "rows": len(decisions),
        "kept": len(kept),
        "kept_unchanged": sum(d.action == "unchanged" for d in decisions),
        "shifted": {
            "count": len(shifted),
            "histogram": {f"{shift:+d}": count for shift, count in sorted(histogram.items())},
        },
        "dropped": {"count": dropped, "reasons": {"unexplained": dropped}},
        "mean_cer_before": _mean([d.baseline for d in kept]),
        "mean_cer_after": _mean([d.best for d in kept if d.best is not None]),
        "thresholds": {"max_cer": MAX_CER, "shift_ratio": SHIFT_RATIO,
                       "max_lead": MAX_LEAD, "max_word_delta": MAX_WORD_DELTA},
    }


def format_summary(report: dict[str, Any]) -> str:
    shifted = report["shifted"]
    return "\n".join([
        f"rows={report['rows']} kept={report['kept']} kept_unchanged={report['kept_unchanged']} "
        f"shifted={shifted['count']} dropped={report['dropped']['count']}",
        f"shift histogram (lead - trail, words): {shifted['histogram']}",
        f"mean CER over kept rows: before={report['mean_cer_before'] * 100:.2f}% "
        f"after={report['mean_cer_after'] * 100:.2f}%",
    ])


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="realign_labels", description=__doc__.split("\n", 1)[0])
    parser.add_argument("--pool", type=Path, required=True,
                        help="JSONL {image, text}; image paths resolve against its directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="owned checkpoint (.pt)")
    parser.add_argument("--out", type=Path, required=True, help="kept rows as JSONL")
    parser.add_argument("--report", type=Path, required=True, help="summary as JSON")
    parser.add_argument("--limit", type=int, default=None, help="only the first N pool rows")
    parser.add_argument("--batch", type=int, default=8, help="lines per forward pass")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.pool.is_file():
        _fail(f"--pool {args.pool} does not exist")
    if not args.checkpoint.is_file():
        _fail(f"--checkpoint {args.checkpoint} does not exist")
    if args.batch < 1:
        _fail("--batch must be >= 1")
    if args.limit is not None and args.limit < 1:
        _fail("--limit must be >= 1")

    rows = read_pool(args.pool, args.limit)
    device = resolve_device(args.device)
    try:
        model, charset = load_owned_checkpoint(args.checkpoint, device)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        print(f"realign_labels: error: cannot load {args.checkpoint}: {exc!r}", file=sys.stderr)
        return 1

    hyps = decode_rows(rows, args.pool.parent, model, charset, device, args.batch)
    decisions = [decide(row["text"], hyp) for row, hyp in zip(rows, hyps, strict=True)]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row, decision in zip(rows, decisions, strict=True):
            if decision.text is not None:
                handle.write(json.dumps({"image": row["image"], "text": decision.text},
                                        ensure_ascii=False) + "\n")
    report = summarise(decisions, args.pool, args.checkpoint)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
