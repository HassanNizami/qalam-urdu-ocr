"""Evaluation metrics for Urdu OCR.

Everything here is stdlib-only so the same code runs on a GPU worker, a laptop
or inside the MCP server.

Conventions that keep numbers comparable
---------------------------------------
1. **Per-example, then averaged.** CER/WER are computed per image and averaged
   over images, which is how the Urdu benchmarks we compare against report them.
   Corpus-pooled edit distance would silently weight long paragraphs more.
2. **Normalization happens inside the metric.** The reference and the hypothesis
   are passed through the same :class:`~qalam_ocr.normalization.NormalizationConfig`
   before alignment, so a model is never charged for a keyboard/encoding
   difference. Report ``raw`` and ``eval`` side by side.
3. **Uncertainty is reported.** Single-number claims on a few hundred images are
   noise; :func:`paired_bootstrap` gives an image-level resampled interval for
   the *difference* between two systems on identical data.
4. **Failure modes are measured.** OCR loops and hallucinations are the most
   damaging 2B-VLM failure, so repetition rate, length ratio and
   hallucination flags are first-class outputs.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from .normalization import EVAL, LENIENT, RAW, NormalizationConfig, normalize

__all__ = [
    "edit_distance",
    "character_error_rate",
    "word_error_rate",
    "sorted_word_error_rate",
    "line_aligned_cer",
    "chr_f",
    "length_ratio",
    "repetition_rate",
    "ExampleScore",
    "CorpusReport",
    "evaluate",
    "paired_bootstrap",
    "compare_systems",
]


# --------------------------------------------------------------------------
# Edit distance
# --------------------------------------------------------------------------

def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Levenshtein distance over arbitrary sequences (characters or tokens).

    Two-row dynamic program; O(min(n, m)) memory. Fine for OCR line/page lengths
    where a full page is a few thousand characters.
    """
    ref, hyp = list(reference), list(hypothesis)
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    # Keep the inner loop over the shorter sequence.
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref

    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        current = [i]
        for j, hc in enumerate(hyp, start=1):
            current.append(min(
                previous[j] + 1,          # deletion
                current[j - 1] + 1,       # insertion
                previous[j - 1] + (rc != hc),  # substitution
            ))
        previous = current
    return previous[-1]


def _rate(reference: str, hypothesis: str) -> float:
    """Edit distance divided by reference length, with an empty-reference rule."""
    ref = list(reference)
    hyp = list(hypothesis)
    dist = edit_distance(ref, hyp)
    if not ref:
        # An empty reference is only correct when the hypothesis is also empty.
        return 0.0 if not hyp else 1.0
    return dist / len(ref)


def character_error_rate(
    reference: str,
    hypothesis: str,
    config: NormalizationConfig = EVAL,
) -> float:
    """Character error rate after normalizing both sides with *config*."""
    return _rate(normalize(reference, config), normalize(hypothesis, config))


def word_error_rate(
    reference: str,
    hypothesis: str,
    config: NormalizationConfig = EVAL,
) -> float:
    """Whitespace-token error rate after normalizing both sides with *config*."""
    ref = normalize(reference, config).split()
    hyp = normalize(hypothesis, config).split()
    dist = edit_distance(ref, hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return dist / len(ref)


def sorted_word_error_rate(
    reference: str,
    hypothesis: str,
    config: NormalizationConfig = EVAL,
) -> float:
    """Word error rate after sorting both token streams.

    This is the recognition-only companion to :func:`character_error_rate`: a
    system that reads every word correctly but emits the columns in the wrong
    order scores ~0 here and high page CER. The gap between the two is the
    reading-order penalty, which is separate from glyph recognition.
    """
    ref = sorted(normalize(reference, config).split())
    hyp = sorted(normalize(hypothesis, config).split())
    return _rate(" ".join(ref), " ".join(hyp))


_SENTENCE_BREAK = re.compile(r"(?<=[\u06d4\u061f!?])\s+")


def _segments(text: str) -> list[str]:
    """Split normalized text into line-like segments for alignment.

    Per-line models emit newlines, so those are preferred. Page-level references
    often arrive as one paragraph; there, Urdu sentence delimiters (``۔``) are
    the best available stand-in for line boundaries. This is approximate and is
    documented as such in the report.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return lines
    body = lines[0] if lines else ""
    if not body:
        return []
    parts = [part.strip() for part in _SENTENCE_BREAK.split(body) if part.strip()]
    return parts or [body]


def line_aligned_cer(
    reference: str,
    hypothesis: str,
    config: NormalizationConfig = EVAL,
    max_pairs: int = 4000,
) -> float:
    """CER after matching predicted lines to reference segments order-insensitively.

    Lines are paired by cheapest edit distance (greedy assignment), so a system
    that reads every line correctly but emits the columns in the wrong order
    scores ~0, while a dropped or invented line is still charged in full. Use it
    next to page CER: a large page-CER / line-CER gap means the recognizer is
    fine but the reading order is wrong.
    """
    ref_n = normalize(reference, config)
    hyp_n = normalize(hypothesis, config)
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    refs = _segments(ref_n)
    hyps = _segments(hyp_n)
    if len(refs) <= 1 and len(hyps) <= 1:
        return _rate(ref_n, hyp_n)
    if len(refs) * len(hyps) > max_pairs:
        return sorted_word_error_rate(reference, hypothesis, config)

    candidates = sorted(
        (edit_distance(ref, hyp), i, j)
        for i, ref in enumerate(refs)
        for j, hyp in enumerate(hyps)
    )
    matched_refs: set[int] = set()
    matched_hyps: set[int] = set()
    total = 0
    for distance, i, j in candidates:
        if i in matched_refs or j in matched_hyps:
            continue
        matched_refs.add(i)
        matched_hyps.add(j)
        total += distance
    total += sum(len(ref) for i, ref in enumerate(refs) if i not in matched_refs)
    total += sum(len(hyp) for j, hyp in enumerate(hyps) if j not in matched_hyps)
    return total / max(1, sum(len(ref) for ref in refs))


# --------------------------------------------------------------------------
# chrF (character n-gram F-score), no dependency on sacrebleu
# --------------------------------------------------------------------------

def chr_f(reference: str, hypothesis: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score, macro-averaged over orders ``1..max_n``.

    Complements CER because it rewards correctly recovered short n-grams even
    when long spans are wrong; it moves less violently than CER on a single
    swapped letter inside a long word.
    """
    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(reference[i:i + n] for i in range(max(0, len(reference) - n + 1)))
        hyp_ngrams = Counter(hypothesis[i:i + n] for i in range(max(0, len(hypothesis) - n + 1)))
        if not ref_ngrams or not hyp_ngrams:
            continue
        overlap = sum((ref_ngrams & hyp_ngrams).values())
        precisions.append(overlap / max(1, sum(hyp_ngrams.values())))
        recalls.append(overlap / sum(ref_ngrams.values()))
    if not precisions:
        return 0.0
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    if precision + recall == 0:
        return 0.0
    beta2 = beta ** 2
    return (1 + beta2) * precision * recall / (beta2 * precision + recall)


# --------------------------------------------------------------------------
# Failure-mode measurements
# --------------------------------------------------------------------------

def length_ratio(reference: str, hypothesis: str, config: NormalizationConfig = EVAL) -> float:
    """len(hypothesis) / len(reference). ~1.0 is healthy; >1.3 suggests a loop."""
    ref = normalize(reference, config)
    hyp = normalize(hypothesis, config)
    if not ref:
        return float("inf") if hyp else 1.0
    return len(hyp) / len(ref)


def repetition_rate(hypothesis: str, n: int = 8, min_repeats: int = 2) -> float:
    """Fraction of the hypothesis occupied by repeated n-gram runs.

    Autoregressive VLMs fall into emission loops on dense Nastaliq ligatures;
    this measures how much of the output is that loop rather than text.
    """
    text = hypothesis
    if len(text) < n:
        return 0.0
    counts = Counter(text[i:i + n] for i in range(len(text) - n + 1))
    repeated = {gram for gram, count in counts.items() if count > min_repeats}
    if not repeated:
        return 0.0
    covered = set()
    for gram in repeated:
        start = 0
        while True:
            idx = text.find(gram, start)
            if idx < 0:
                break
            covered.update(range(idx, idx + n))
            start = idx + 1
    return len(covered) / len(text)


def _is_hallucination(reference_norm: str, hypothesis_norm: str, cer: float) -> bool:
    """Heuristic flag for output that is confidently wrong rather than incomplete.

    Two signals: (a) the model emitted much more text than the reference with high
    error (classic loop or invented continuation), or (b) the output is
    substantially *shorter* than the reference while also being wrong (dropped
    lines), which is a different failure but equally damaging for transcription.
    """
    if not hypothesis_norm.strip():
        return False
    ref_len = max(1, len(reference_norm))
    ratio = len(hypothesis_norm) / ref_len
    return cer > 0.5 and (ratio > 1.5 or ratio < 0.5)


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ExampleScore:
    index: int
    cer: float
    wer: float
    chrf: float
    length_ratio: float
    repetition: float
    hallucination: bool
    cer_sorted: float = 0.0
    cer_line: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass
class CorpusReport:
    """Aggregate scores for one normalization preset on one evaluation split."""

    split: str
    preset: str
    n: int
    cer: float
    wer: float
    chrf: float
    length_ratio: float
    repetition_rate: float
    hallucination_rate: float
    cer_ci: tuple[float, float]
    examples: list[ExampleScore] = field(default_factory=list)
    cer_sorted: float = 0.0
    cer_line: float = 0.0

    @property
    def order_gap(self) -> float:
        """Page CER minus order-insensitive CER: the reading-order penalty."""
        return max(0.0, self.cer - self.cer_sorted)

    @property
    def cer_percent(self) -> float:
        return 100.0 * self.cer

    @property
    def wer_percent(self) -> float:
        return 100.0 * self.wer

    def to_dict(self, include_examples: bool = False) -> dict[str, object]:
        data: dict[str, object] = {
            "split": self.split,
            "preset": self.preset,
            "n": self.n,
            "cer": self.cer,
            "cer_percent": self.cer_percent,
            "cer_ci": list(self.cer_ci),
            "wer": self.wer,
            "wer_percent": self.wer_percent,
            "cer_sorted": self.cer_sorted,
            "cer_sorted_percent": 100.0 * self.cer_sorted,
            "cer_line": self.cer_line,
            "cer_line_percent": 100.0 * self.cer_line,
            "order_gap": self.order_gap,
            "chrf": self.chrf,
            "length_ratio": self.length_ratio,
            "repetition_rate": self.repetition_rate,
            "hallucination_rate": self.hallucination_rate,
        }
        if include_examples:
            data["examples"] = [e.to_dict() for e in self.examples]
        return data

    def summary(self) -> str:
        lo, hi = self.cer_ci
        return (
            f"{self.split} [{self.preset}] n={self.n} "
            f"CER={self.cer_percent:.2f}% (95% CI {lo * 100:.2f}-{hi * 100:.2f}) "
            f"WER={self.wer_percent:.2f}% chrF={self.chrf:.3f} "
            f"CER_sorted={100 * self.cer_sorted:.2f}% "
            f"order_gap={100 * self.order_gap:.2f}% "
            f"len_ratio={self.length_ratio:.3f} "
            f"repeat={self.repetition_rate:.2%} halluc={self.hallucination_rate:.2%}"
        )


def _mean_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0,
             alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of *values*."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(alpha / 2 * (n_boot - 1))]
    hi = means[int((1 - alpha / 2) * (n_boot - 1))]
    return (lo, hi)


def evaluate(
    references: Sequence[str],
    hypotheses: Sequence[str],
    split: str = "unspecified",
    config: NormalizationConfig = EVAL,
    n_boot: int = 2000,
    seed: int = 0,
    keep_examples: bool = False,
) -> CorpusReport:
    """Score one split under one normalization preset."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"references ({len(references)}) and hypotheses ({len(hypotheses)}) "
            "must have the same length")
    if not references:
        raise ValueError("cannot score an empty split")

    examples: list[ExampleScore] = []
    for i, (ref, hyp) in enumerate(zip(references, hypotheses, strict=True)):
        ref_n, hyp_n = normalize(ref, config), normalize(hyp, config)
        cer = _rate(ref_n, hyp_n)
        examples.append(ExampleScore(
            index=i,
            cer=cer,
            wer=word_error_rate(ref, hyp, config),
            chrf=chr_f(ref_n, hyp_n),
            length_ratio=length_ratio(ref, hyp, config),
            repetition=repetition_rate(hyp_n),
            hallucination=_is_hallucination(ref_n, hyp_n, cer),
            cer_sorted=sorted_word_error_rate(ref, hyp, config),
            cer_line=line_aligned_cer(ref, hyp, config),
        ))

    cers = [e.cer for e in examples]
    return CorpusReport(
        split=split,
        preset=config.name,
        n=len(examples),
        cer=_mean(cers),
        wer=_mean([e.wer for e in examples]),
        chrf=_mean([e.chrf for e in examples]),
        length_ratio=_mean([min(e.length_ratio, 3.0) for e in examples]),
        repetition_rate=_mean([e.repetition for e in examples]),
        hallucination_rate=_mean([1.0 if e.hallucination else 0.0 for e in examples]),
        cer_ci=_mean_ci(cers, n_boot=n_boot, seed=seed),
        cer_sorted=_mean([e.cer_sorted for e in examples]),
        cer_line=_mean([e.cer_line for e in examples]),
        examples=examples if keep_examples else [],
    )


def evaluate_all_presets(
    references: Sequence[str],
    hypotheses: Sequence[str],
    split: str = "unspecified",
    presets: Sequence[NormalizationConfig] = (RAW, EVAL, LENIENT),
    **kwargs,
) -> dict[str, CorpusReport]:
    """Score the same predictions under every preset — always report at least raw+eval."""
    return {
        cfg.name: evaluate(references, hypotheses, split=split, config=cfg, **kwargs)
        for cfg in presets
    }


# --------------------------------------------------------------------------
# Comparing two systems
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PairedComparison:
    """Paired bootstrap comparison of two systems on identical images."""

    n: int
    mean_a: float
    mean_b: float
    diff: float
    ci: tuple[float, float]
    p_two_sided: float
    significant: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "diff": self.diff,
            "ci": list(self.ci),
            "p_two_sided": self.p_two_sided,
            "significant": self.significant,
        }

    def summary(self) -> str:
        lo, hi = self.ci
        verdict = "significant" if self.significant else "not significant"
        return (
            f"n={self.n} A={self.mean_a:.4f} B={self.mean_b:.4f} "
            f"diff={self.diff:+.4f} (95% CI {lo:+.4f}..{hi:+.4f}) "
            f"{verdict} (p~{self.p_two_sided:.4f})"
        )


def paired_bootstrap(
    errors_a: Sequence[float],
    errors_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> PairedComparison:
    """Compare two error-rate lists with image-level paired resampling.

    Both lists must be per-image error rates on the *same* images in the same
    order. The interval is on ``mean_b - mean_a``; a negative difference means
    system B has lower error. Significance is read from the interval excluding
    zero, which is the same test reported by the Urdu handwriting benchmark we
    use as a reference.
    """
    if len(errors_a) != len(errors_b):
        raise ValueError("paired comparison needs equal-length error lists")
    if not errors_a:
        raise ValueError("cannot compare empty error lists")

    n = len(errors_a)
    diffs = [b - a for a, b in zip(errors_a, errors_b, strict=True)]
    mean_a, mean_b = _mean(errors_a), _mean(errors_b)
    diff = mean_b - mean_a

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(diffs[i] for i in idx) / n)
    boots.sort()
    lo = boots[int(alpha / 2 * (n_boot - 1))]
    hi = boots[int((1 - alpha / 2) * (n_boot - 1))]

    # Share of bootstrap resamples on the "wrong" side of zero.
    points_wrong = sum(1 for d in boots if d <= 0) if diff > 0 else sum(1 for d in boots if d >= 0)
    p = min(1.0, 2 * max(points_wrong / max(1, n_boot), 1.0 / max(1, n_boot)))
    return PairedComparison(
        n=n, mean_a=mean_a, mean_b=mean_b, diff=diff,
        ci=(lo, hi), p_two_sided=p, significant=(lo > 0 or hi < 0),
    )


def compare_systems(
    references: Sequence[str],
    hypotheses_a: Sequence[str],
    hypotheses_b: Sequence[str],
    config: NormalizationConfig = EVAL,
    **kwargs,
) -> PairedComparison:
    """Convenience wrapper: score two prediction sets on the same references and compare."""
    errs_a = [character_error_rate(r, h, config)
              for r, h in zip(references, hypotheses_a, strict=True)]
    errs_b = [character_error_rate(r, h, config)
              for r, h in zip(references, hypotheses_b, strict=True)]
    return paired_bootstrap(errs_a, errs_b, **kwargs)


# --------------------------------------------------------------------------
# Formatting helpers for benchmark tables
# --------------------------------------------------------------------------

def format_table(reports: Sequence[CorpusReport]) -> str:
    """Markdown leaderboard rows, ready to paste into a README or model card."""
    header = ("| split | preset | n | CER % | 95% CI | CER sorted % | order gap % "
              "| WER % | chrF | repeat % | halluc % |")
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    rows = [header, sep]
    for r in reports:
        lo, hi = r.cer_ci
        rows.append(
            f"| {r.split} | {r.preset} | {r.n} | {r.cer_percent:.2f} | "
            f"{lo * 100:.2f}–{hi * 100:.2f} | {100 * r.cer_sorted:.2f} | "
            f"{100 * r.order_gap:.2f} | {r.wer_percent:.2f} | {r.chrf:.3f} | "
            f"{r.repetition_rate * 100:.2f} | {r.hallucination_rate * 100:.2f} |"
        )
    return "\n".join(rows)
