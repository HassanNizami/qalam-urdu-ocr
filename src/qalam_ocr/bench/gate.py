"""Step-250 abort gate: a catastrophe screen, not a progress certificate.

Two advisers disagreed about this gate. The resolution (Carbon's, after Fable's
statistical objection) is that a 20-page dev split at ~11% of training cannot
certify progress - the standard error is about as large as the entire expected
final gain. What it *can* do is catch catastrophes, and it must catch the ones a
CER-only rule structurally misses:

* a dead adapter that changes nothing is invisible to any "is it worse?" test,
  because every page delta is exactly zero;
* a localized repetition collapse can leave the mean CER almost unchanged;
* output can drift in length while CER looks fine.

So the rule is disjunctive: any catastrophe signal aborts, and the CER clause is
deliberately coarse, outlier-trimmed, and tie-aware. Thresholds are constants, not
arguments, so a run cannot be talked out of its own gate.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..metrics import edit_distance
from ..normalization import COLLAPSED, normalize

__all__ = [
    "GateVerdict",
    "page_deltas",
    "changed_line_fraction",
    "length_drift",
    "new_pathological_lines",
    "loss_divergence",
    "nonfinite_state",
    "decide_gate",
]

# -- thresholds (pre-registered) -------------------------------------------
DEAD_FRACTION = 0.03          # fewer changed lines than this means nothing trained
LOSS_DIVERGENCE = 1.15        # window mean vs early window mean
LENGTH_BAND = 0.08            # paired length ratio away from reference
NEW_PATHOLOGY = 4             # newly empty / looping lines
TRIM_MEAN_ABORT = 0.65        # CER points, best+worst page dropped
PAGE_BLOWUP = 4.0             # CER points on a single page
BLOWUP_PAGES = 3
MILD_MEAN = 0.25              # CER points ...
MILD_LOSS_MARGIN = 6          # ... with at least this many more losses than wins


@dataclass
class GateVerdict:
    abort: bool
    reasons: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"abort": self.abort, "reasons": self.reasons, **self.detail}


def _cer(reference: str, hypothesis: str) -> float:
    ref = list(normalize(reference, COLLAPSED))
    hyp = list(normalize(hypothesis, COLLAPSED))
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def page_deltas(references: Sequence[str], baseline: Sequence[str],
                tuned: Sequence[str]) -> list[float]:
    """Per-page CER difference in percentage points; positive means worse."""
    return [
        100.0 * (_cer(ref, tuned_i) - _cer(ref, base_i))
        for ref, base_i, tuned_i in zip(references, baseline, tuned, strict=True)
    ]


def changed_line_fraction(baseline: Sequence[str], tuned: Sequence[str]) -> float:
    """Fraction of lines whose text differs at all between the two systems."""
    total = changed = 0
    for base_page, tuned_page in zip(baseline, tuned, strict=True):
        base_lines = [line for line in normalize(base_page, COLLAPSED).splitlines() if line.strip()]
        tuned_lines = [line for line in normalize(tuned_page, COLLAPSED).splitlines() if line.strip()]
        for base_line, tuned_line in zip(base_lines, tuned_lines, strict=True):
            total += 1
            if base_line != tuned_line:
                changed += 1
        total += abs(len(base_lines) - len(tuned_lines))
        changed += abs(len(base_lines) - len(tuned_lines))
    return changed / max(1, total)


def length_drift(references: Sequence[str], baseline: Sequence[str],
                 tuned: Sequence[str]) -> dict[str, Any]:
    """Paired output length relative to the baseline and to the reference."""
    tuned_len = sum(len(normalize(text, COLLAPSED)) for text in tuned)
    base_len = sum(len(normalize(text, COLLAPSED)) for text in baseline)
    ref_len = sum(len(normalize(text, COLLAPSED)) for text in references)
    ratio = tuned_len / max(1, base_len)
    return {
        "ratio_vs_baseline": round(ratio, 4),
        "adapter_vs_reference": abs(tuned_len - ref_len),
        "baseline_vs_reference": abs(base_len - ref_len),
        "drifted": abs(ratio - 1.0) > LENGTH_BAND,
        "further_from_reference": abs(tuned_len - ref_len) > abs(base_len - ref_len),
    }


def _pathological(texts: Sequence[str], references: Sequence[str]) -> set[int]:
    """Indices of outputs that are empty or looping far past the reference."""
    flagged: set[int] = set()
    for index, (text, reference) in enumerate(zip(texts, references, strict=True)):
        stripped = normalize(text, COLLAPSED).strip()
        ref_len = max(1, len(normalize(reference, COLLAPSED)))
        if len(stripped) < 2:
            flagged.add(index)
            continue
        if len(stripped) > 2.5 * ref_len:
            flagged.add(index)
            continue
        if _word_loop(stripped):
            flagged.add(index)
    return flagged


def _word_loop(text: str, max_period: int = 3, repeats: int = 3) -> bool:
    """True when a short word sequence repeats consecutively ``repeats`` times.

    Autoregressive collapse is a *word* loop ("الف ب ج الف ب ج الف ب ج"), so a
    fixed character gram straddles the spaces and misses it. Check periods of one
    to three words instead, anywhere in the output.
    """
    words = text.split()
    need = max_period * repeats
    if len(words) < need:
        return False
    for period in range(1, max_period + 1):
        span = period * repeats
        for start in range(len(words) - span + 1):
            block = words[start:start + period]
            if block * repeats == words[start:start + span]:
                return True
    return False


def new_pathological_lines(references: Sequence[str], baseline: Sequence[str],
                           tuned: Sequence[str]) -> int:
    """Lines that are newly pathological under the adapter (baseline-clean)."""
    base_bad = _pathological(baseline, references)
    tuned_bad = _pathological(tuned, references)
    return len(tuned_bad - base_bad)


def loss_divergence(records: Sequence[dict[str, Any]],
                    early: tuple[int, int] = (69, 118),
                    late: tuple[int, int] = (201, 250)) -> dict[str, Any]:
    """Compare the post-warmup loss window with the late window.

    Uses ``loss_window`` (the mean over the last log interval), because the
    cumulative ``loss`` field cannot show a rising trend inside a low average.
    """
    def window(bounds: tuple[int, int]) -> list[float]:
        low, high = bounds
        values = [
            float(record["loss_window"]) for record in records
            if "loss_window" in record and low <= int(record.get("step", 0)) <= high
        ]
        if not values:
            values = [
                float(record["loss"]) for record in records
                if "loss" in record and low <= int(record.get("step", 0)) <= high
            ]
        return values

    early_values = window(early)
    late_values = window(late)
    if not early_values or not late_values:
        return {"available": False, "diverged": False}
    early_mean = statistics.fmean(early_values)
    late_mean = statistics.fmean(late_values)
    ratio = late_mean / max(1e-9, early_mean)
    return {
        "available": True,
        "early_mean": round(early_mean, 5),
        "late_mean": round(late_mean, 5),
        "ratio": round(ratio, 4),
        "diverged": ratio > LOSS_DIVERGENCE,
    }


def nonfinite_state(losses: Sequence[float], grad_norms: Sequence[float],
                    weight_max_abs: float | None = None) -> list[str]:
    """Cheap numerical audit of the training log and the adapter weights."""
    problems: list[str] = []
    if any(not math.isfinite(value) for value in losses):
        problems.append("non-finite loss in train log")
    if any(not math.isfinite(value) for value in grad_norms):
        problems.append("non-finite grad norm in train log")
    if weight_max_abs is not None and not math.isfinite(weight_max_abs):
        problems.append("non-finite LoRA weights")
    return problems


def decide_gate(
    references: Sequence[str],
    baseline: Sequence[str],
    tuned: Sequence[str],
    *,
    loss_records: Sequence[dict[str, Any]] | None = None,
    grad_norms: Sequence[float] | None = None,
    weight_max_abs: float | None = None,
) -> GateVerdict:
    """Apply every clause; abort if any one of them fires."""
    verdict = GateVerdict(abort=False)
    deltas = page_deltas(references, baseline, tuned)
    trimmed = sorted(deltas)
    # Drop the single best and single worst page: one freak crop must not decide.
    core = trimmed[1:-1] if len(trimmed) > 2 else trimmed
    trimmed_mean = statistics.fmean(core) if core else 0.0
    losses = sum(1 for delta in deltas if delta > 0.05)
    wins = sum(1 for delta in deltas if delta < -0.05)
    blowups = sum(1 for delta in deltas if delta > PAGE_BLOWUP)
    changed = changed_line_fraction(baseline, tuned)
    drift = length_drift(references, baseline, tuned)
    newly_bad = new_pathological_lines(references, baseline, tuned)
    divergence = loss_divergence(loss_records or [])

    verdict.detail.update({
        "pages": len(deltas),
        "trimmed_mean_cer_points": round(trimmed_mean, 4),
        "page_losses": losses,
        "page_wins": wins,
        "pages_over_4pts": blowups,
        "changed_line_fraction": round(changed, 4),
        "length": drift,
        "newly_pathological_lines": newly_bad,
        "loss_divergence": divergence,
    })

    # Clause 1: numerical / dead adapter.
    for problem in nonfinite_state(
            [record.get("loss", 0.0) for record in (loss_records or [])],
            list(grad_norms or []), weight_max_abs):
        verdict.reasons.append(problem)
    if divergence.get("diverged"):
        verdict.reasons.append(
            f"post-warmup loss rose to {divergence['ratio']}x its early value")
    if changed < DEAD_FRACTION:
        verdict.reasons.append(
            f"only {changed:.1%} of lines changed: the adapter looks dead or unloaded")

    # Clause 2: generation pathology.
    if drift["drifted"] and drift["further_from_reference"]:
        verdict.reasons.append(
            f"output length moved to {drift['ratio_vs_baseline']}x the baseline and "
            "further from the reference than zero-shot was")
    if newly_bad >= NEW_PATHOLOGY:
        verdict.reasons.append(f"{newly_bad} lines newly empty or looping")

    # Clause 3: coarse paired-CER regression.
    if trimmed_mean > TRIM_MEAN_ABORT:
        verdict.reasons.append(
            f"trimmed mean CER +{trimmed_mean:.2f} points (> {TRIM_MEAN_ABORT})")
    if blowups >= BLOWUP_PAGES:
        verdict.reasons.append(
            f"{blowups} pages worse by more than {PAGE_BLOWUP} points")
    if trimmed_mean > MILD_MEAN and (losses - wins) >= MILD_LOSS_MARGIN:
        verdict.reasons.append(
            f"CER +{trimmed_mean:.2f} points with {losses} losses vs {wins} wins")

    verdict.abort = bool(verdict.reasons)
    return verdict
