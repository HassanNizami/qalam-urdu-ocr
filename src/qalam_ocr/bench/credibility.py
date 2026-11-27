"""Credibility battery for an adapter win (Fable's six checks).

A CER drop on one dev split can come from real recognition gains or from
artefacts: dropped words, run-on generation, a formatting convention that only
one preset rewards, or drift toward the auxiliary training set's orthography.
These checks are cheap once paired predictions exist, and each one has a failure
mode that a single CER number hides.

Every check is reported as data plus a verdict, and :func:`credibility_verdict`
fails the whole win if any check fails - the point is that a win has to survive
all of them, not the average of them.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from ..metrics import edit_distance
from ..normalization import COLLAPSED, normalize

__all__ = [
    "CredibilityReport",
    "check_win_rate",
    "check_drop_best_pages",
    "check_error_types",
    "check_line_edges",
    "check_length_ratio",
    "check_character_classes",
    "credibility_verdict",
    "build_credibility_report",
]


def _norm(text: str, preset=COLLAPSED) -> str:
    return normalize(text, preset)


def _cer(reference: str, hypothesis: str) -> float:
    ref = list(_norm(reference))
    if not ref:
        return 0.0 if not _norm(hypothesis) else 1.0
    return edit_distance(ref, list(_norm(hypothesis))) / len(ref)


@dataclass
class CredibilityReport:
    """Outcome of every check, plus the failure list that decides the verdict."""

    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: dict[str, Any]) -> None:
        self.checks[name] = {"pass": bool(passed), **detail}
        if not passed:
            self.failures.append(name)

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        return {"pass": self.passed, "failures": self.failures,
                "checks": self.checks}

    def to_markdown(self) -> str:
        lines = ["| check | result | detail |", "| --- | --- | --- |"]
        for name, payload in self.checks.items():
            mark = "PASS" if payload["pass"] else "FAIL"
            detail = ", ".join(
                f"{key}={value}" for key, value in payload.items()
                if key != "pass")
            lines.append(f"| {name} | {mark} | {detail} |")
        return "\n".join(lines)


def check_win_rate(references: list[str], baseline: list[str],
                   adapter: list[str], min_wins: int = 40) -> dict[str, Any]:
    """The adapter must win on most pages, not on a few big ones."""
    deltas = [
        _cer(ref, base) - _cer(ref, tuned)
        for ref, base, tuned in zip(references, baseline, adapter, strict=True)
    ]
    wins = sum(1 for delta in deltas if delta > 0.0)
    return {
        "pass": wins >= min_wins,
        "wins": wins,
        "pages": len(deltas),
        "required": min_wins,
    }


def check_drop_best_pages(references: list[str], baseline: list[str],
                          adapter: list[str], drop: int = 3) -> dict[str, Any]:
    """Remove the adapter's best pages: the gain must survive."""
    deltas = [
        _cer(ref, base) - _cer(ref, tuned)
        for ref, base, tuned in zip(references, baseline, adapter, strict=True)
    ]
    ordered = sorted(deltas, reverse=True)
    kept = ordered[drop:]
    mean_all = sum(deltas) / max(1, len(deltas))
    mean_kept = sum(kept) / max(1, len(kept))
    return {
        "pass": mean_kept > 0.0,
        "mean_gain_all": round(mean_all, 5),
        "mean_gain_without_best": round(mean_kept, 5),
        "dropped": drop,
    }


def _counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) for the hypothesis vs reference."""
    ref_tokens = _norm(reference).split()
    hyp_tokens = _norm(hypothesis).split()
    subs = dels = ins = 0
    previous = list(range(len(hyp_tokens) + 1))
    # Token-level edit script length, then attribute by re-walking the matrix.
    matrix = [previous]
    for i, ref_token in enumerate(ref_tokens, start=1):
        current = [i]
        for j, hyp_token in enumerate(hyp_tokens, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_token != hyp_token),
            ))
        matrix.append(current)
        previous = current
    i, j = len(ref_tokens), len(hyp_tokens)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and matrix[i][j] == matrix[i - 1][j - 1] + (
                ref_tokens[i - 1] != hyp_tokens[j - 1]):
            if ref_tokens[i - 1] != hyp_tokens[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and matrix[i][j] == matrix[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def check_error_types(references: list[str], baseline: list[str],
                      adapter: list[str]) -> dict[str, Any]:
    """A gain from substitutions is recognition; a gain from deletions is dropping."""
    def totals(hypotheses: list[str]) -> tuple[int, int, int]:
        subs = dels = ins = 0
        for ref, hyp in zip(references, hypotheses, strict=True):
            s, d, i = _counts(ref, hyp)
            subs += s
            dels += d
            ins += i
        return subs, dels, ins

    base_subs, base_dels, _ = totals(baseline)
    tuned_subs, tuned_dels, _ = totals(adapter)
    # Deletions rising materially while errors fall overall means the adapter
    # learned to omit text, which CER rewards and readers do not.
    rose = tuned_dels > base_dels * 1.05
    return {
        "pass": not rose,
        "subs_base": base_subs,
        "subs_adapter": tuned_subs,
        "deletions_base": base_dels,
        "deletions_adapter": tuned_dels,
        "subs_fell": tuned_subs < base_subs,
    }


def check_line_edges(references: list[str], baseline: list[str],
                     adapter: list[str]) -> dict[str, Any]:
    """First/last word errors per line: the direct test for boundary drift.

    Width-proportional labels disagree with the recogniser exactly at line edges,
    so an adapter trained on them should show *worse* edge accuracy even if its
    overall CER improves.
    """
    def edge_errors(hypotheses: list[str]) -> tuple[int, int]:
        wrong = total = 0
        for ref, hyp in zip(references, hypotheses, strict=True):
            ref_lines = [line for line in _norm(ref).split("\n") if line.strip()]
            hyp_lines = [line for line in _norm(hyp).split("\n") if line.strip()]
            for ref_line, hyp_line in zip(ref_lines, hyp_lines, strict=True):
                ref_words = ref_line.split()
                hyp_words = hyp_line.split()
                if not ref_words:
                    continue
                for index in {0, -1}:
                    if abs(index) > len(ref_words):
                        continue
                    total += 1
                    hyp_word = hyp_words[index] if len(hyp_words) >= abs(index) else None
                    if hyp_word != ref_words[index]:
                        wrong += 1
        return wrong, total

    base_wrong, base_total = edge_errors(baseline)
    tuned_wrong, tuned_total = edge_errors(adapter)
    base_rate = base_wrong / max(1, base_total)
    tuned_rate = tuned_wrong / max(1, tuned_total)
    return {
        "pass": tuned_rate <= base_rate,
        "edge_error_base": round(base_rate, 4),
        "edge_error_adapter": round(tuned_rate, 4),
        "edges_scored": tuned_total,
    }


def check_length_ratio(references: list[str], baseline: list[str],
                       adapter: list[str]) -> dict[str, Any]:
    """Median output/reference length near 1.0, with no fatter tails."""
    def ratios(hypotheses: list[str]) -> list[float]:
        out = []
        for ref, hyp in zip(references, hypotheses, strict=True):
            ref_len = len(_norm(ref))
            hyp_len = len(_norm(hyp))
            if ref_len:
                out.append(hyp_len / ref_len)
        return out

    base = ratios(baseline)
    tuned = ratios(adapter)
    median = statistics.median(tuned) if tuned else 0.0
    spread = statistics.pstdev(tuned) if len(tuned) > 1 else 0.0
    base_spread = statistics.pstdev(base) if len(base) > 1 else 0.0
    return {
        "pass": 0.97 <= median <= 1.03 and spread <= base_spread * 1.10,
        "median_ratio": round(median, 4),
        "spread_adapter": round(spread, 4),
        "spread_base": round(base_spread, 4),
    }


# Character classes whose conventions differ between Qaari and UTRSet: digits,
# punctuation, and the yeh/kaf/heh families. Drift here means the adapter
# absorbed the auxiliary set's orthography rather than the target's.
_CLASS_PROBES = {
    "digits": "0123456789٠١٢٣٤٥٦٧٨٩",
    "punctuation": "۔،؛؟!.,:()[]\"'",
    "yeh_family": "یيىے",
    "kaf_family": "کك",
    "heh_family": "ہهھ",
}


def check_character_classes(references: list[str], baseline: list[str],
                            adapter: list[str]) -> dict[str, Any]:
    """Per-class error rate must not shift toward the auxiliary set's conventions."""
    summary: dict[str, Any] = {}
    passed = True
    for name, alphabet in _CLASS_PROBES.items():
        chars = set(alphabet)

        def class_errors(hypotheses: list[str]) -> tuple[int, int]:
            wrong = total = 0
            for ref, hyp in zip(references, hypotheses, strict=True):
                ref_text = _norm(ref)
                hyp_text = _norm(hyp)
                for char in ref_text:
                    if char not in chars:
                        continue
                    total += 1
                    # Positional comparison is meaningless across insertions, so
                    # compare class counts: a systematic convention swap changes
                    # which characters appear.
                for char in chars:
                    if char not in ref_text:
                        continue
                    if hyp_text.count(char) == 0:
                        wrong += ref_text.count(char)
            return wrong, total

        base_wrong, total = class_errors(baseline)
        tuned_wrong, _ = class_errors(adapter)
        base_rate = base_wrong / max(1, total)
        tuned_rate = tuned_wrong / max(1, total)
        worse = tuned_rate > base_rate * 1.25 and total > 0
        passed = passed and not worse
        summary[name] = {
            "base": round(base_rate, 4),
            "adapter": round(tuned_rate, 4),
            "chars": total,
        }
    return {"pass": passed, "classes": summary}


def build_credibility_report(
    references: list[str],
    baseline: list[str],
    adapter: list[str],
    presets: dict[str, tuple[list[str], list[str]]] | None = None,
) -> CredibilityReport:
    """Run every check, including the all-presets sign test."""
    report = CredibilityReport()
    payload = check_win_rate(references, baseline, adapter)
    report.add("win_rate", payload.pop("pass"), payload)
    payload = check_drop_best_pages(references, baseline, adapter)
    report.add("drop_best_pages", payload.pop("pass"), payload)
    payload = check_error_types(references, baseline, adapter)
    report.add("error_types", payload.pop("pass"), payload)
    payload = check_line_edges(references, baseline, adapter)
    report.add("line_edges", payload.pop("pass"), payload)
    payload = check_length_ratio(references, baseline, adapter)
    report.add("length_ratio", payload.pop("pass"), payload)
    payload = check_character_classes(references, baseline, adapter)
    report.add("character_classes", payload.pop("pass"), payload)
    if presets is not None:
        signs = {}
        same_sign = True
        for name, (base, tuned) in presets.items():
            base_cer = sum(_cer(r, h) for r, h in zip(references, base, strict=True))
            tuned_cer = sum(_cer(r, h) for r, h in zip(references, tuned, strict=True))
            signs[name] = round(tuned_cer - base_cer, 5)
            if tuned_cer > base_cer:
                same_sign = False
        report.add("preset_signs", same_sign, {"deltas": signs})
    return report


def credibility_verdict(report: CredibilityReport) -> tuple[bool, str]:
    """A win counts only if every check passes."""
    if report.passed:
        return True, "all credibility checks passed"
    return False, "failed checks: " + ", ".join(report.failures)
