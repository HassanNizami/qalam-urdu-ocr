"""Turning prediction files into a leaderboard, with the caveats made explicit.

Two things this module deliberately refuses to do:

* report a single "accuracy" number - CER, WER, chrF, output-length ratio and the
  repetition/hallucination rates are kept separate, because an Urdu OCR model can
  look good on CER while looping on dense ligatures;
* call a difference real without a paired test - every comparison is a paired
  bootstrap over per-image errors on identical inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..metrics import CorpusReport, PairedComparison, compare_systems, evaluate
from ..normalization import COLLAPSED, EVAL, LENIENT, RAW, NormalizationConfig
from .runner import load_run_meta, read_predictions, summarize_speed

REPORT_PRESETS: tuple[NormalizationConfig, ...] = (RAW, EVAL, LENIENT, COLLAPSED)

__all__ = ["ScoredRun", "score_run", "collect_runs", "build_report", "markdown_table"]


@dataclass
class ScoredRun:
    model_key: str
    set_name: str
    report: CorpusReport
    references: list[str]
    hypotheses: list[str]
    meta: dict[str, Any]
    speed: dict[str, float]
    reports: dict[str, CorpusReport] | None = None

    @property
    def label(self) -> str:
        return f"{self.model_key}@{self.set_name}"

    def all_reports(self) -> dict[str, CorpusReport]:
        if self.reports:
            return self.reports
        return {self.report.preset: self.report}

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_key,
            "eval_set": self.set_name,
            "preset": self.report.preset,
            "scores": self.report.to_dict(),
            "scores_by_preset": {
                name: rep.to_dict() for name, rep in sorted(self.all_reports().items())
            },
            "speed": self.speed,
            "run": {k: v for k, v in self.meta.items() if k != "model"},
            "model_card": self.meta.get("model", {}),
        }


def score_run(predictions: str | Path, model_key: str | None = None,
              set_name: str | None = None, n_boot: int = 2000) -> ScoredRun:
    path = Path(predictions)
    rows = read_predictions(path)
    if not rows:
        raise ValueError(f"no predictions in {path}")
    missing = [row["uid"] for row in rows if row.get("prediction") is None]
    if missing:
        raise ValueError(f"{len(missing)} prediction(s) missing a transcription in {path}")
    stem = path.name.split("__")
    resolved_model = model_key or stem[0]
    resolved_set = set_name or (stem[1].split(".")[0] if len(stem) > 1 else path.parent.name)
    references = [row["reference"] for row in rows]
    hypotheses = [row["prediction"] for row in rows]
    reports = {
        preset.name: evaluate(
            references, hypotheses, split=resolved_set, config=preset, n_boot=n_boot)
        for preset in REPORT_PRESETS
    }
    report = reports[EVAL.name]
    return ScoredRun(
        model_key=resolved_model, set_name=resolved_set, report=report,
        references=references, hypotheses=hypotheses,
        meta=load_run_meta(path), speed=summarize_speed(rows), reports=reports)


def collect_runs(out_dir: str | Path, n_boot: int = 2000) -> list[ScoredRun]:
    root = Path(out_dir).expanduser()
    runs: list[ScoredRun] = []
    for path in sorted(root.glob("*.predictions.jsonl")):
        try:
            runs.append(score_run(path, n_boot=n_boot))
        except (ValueError, KeyError):
            continue
    return runs


def _comparisons(runs: list[ScoredRun], against: str | None) -> list[dict[str, Any]]:
    by_set: dict[str, list[ScoredRun]] = {}
    for run in runs:
        by_set.setdefault(run.set_name, []).append(run)

    out: list[dict[str, Any]] = []
    for set_name, group in sorted(by_set.items()):
        if len(group) < 2:
            continue
        ranked = sorted(group, key=lambda r: r.report.cer)
        best = ranked[0]
        baseline = next((r for r in group if r.model_key == against), ranked[1]) if against else ranked[1]
        if best.model_key == baseline.model_key and len(ranked) > 1:
            best = ranked[1]
            baseline = ranked[0]
        if best.references != baseline.references:
            continue
        # "a" is the better system, so a positive diff means the worse one errs more.
        comparison: PairedComparison = compare_systems(
            best.references, best.hypotheses, baseline.hypotheses, config=EVAL)
        out.append({
            "eval_set": set_name,
            "better": best.model_key,
            "worse": baseline.model_key,
            "cer_better": comparison.mean_a,
            "cer_worse": comparison.mean_b,
            "delta_cer": comparison.diff,
            "ci": list(comparison.ci),
            "p_value": comparison.p_two_sided,
            "significant": comparison.significant,
            "n": comparison.n,
        })
    return out


def markdown_table(runs: list[ScoredRun]) -> str:
    header = ("| model | eval set | n | CER % | 95% CI | CER sorted % | order gap % "
              "| WER % | chrF | len ratio | repeat % | halluc % | s/img |")
    sep = ("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
           "| --- |")
    rows = [header, sep]
    for run in sorted(runs, key=lambda r: (r.set_name, r.report.cer)):
        rep = run.report
        lo, hi = rep.cer_ci
        latency = run.speed.get("latency_mean_s")
        latency_cell = f"{latency:.2f}" if latency is not None else "-"
        rows.append(
            f"| {run.model_key} | {run.set_name} | {rep.n} | {rep.cer_percent:.2f} | "
            f"{lo * 100:.2f}-{hi * 100:.2f} | {100 * rep.cer_sorted:.2f} | "
            f"{100 * rep.order_gap:.2f} | {rep.wer_percent:.2f} | {rep.chrf:.3f} | "
            f"{rep.length_ratio:.3f} | {rep.repetition_rate * 100:.2f} | "
            f"{rep.hallucination_rate * 100:.2f} | {latency_cell} |")
    return "\n".join(rows)


def presets_table(runs: list[ScoredRun]) -> str:
    """RAW / EVAL / LENIENT / COLLAPSED CER side-by-side (anti-benchmaxx)."""
    header = "| model | eval set | n | raw CER % | eval CER % | lenient CER % | collapsed CER % |"
    sep = "| --- | --- | --- | --- | --- | --- | --- |"
    rows = [header, sep]
    for run in sorted(runs, key=lambda r: (r.set_name, r.report.cer)):
        all_reports = run.all_reports()
        def cell(name: str) -> str:
            rep = all_reports.get(name)
            return f"{rep.cer_percent:.2f}" if rep else "-"
        rows.append(
            f"| {run.model_key} | {run.set_name} | {run.report.n} | "
            f"{cell(RAW.name)} | {cell(EVAL.name)} | {cell(LENIENT.name)} | "
            f"{cell(COLLAPSED.name)} |")
    return "\n".join(rows)


def build_report(runs: list[ScoredRun], against: str | None = None) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preset": EVAL.name,
        "presets": [preset.name for preset in REPORT_PRESETS],
        "blind_holdout_note": (
            "Report n per set; n=100 prefixes alone cannot support a SOTA claim. "
            "Score the full set (or a held-out split beyond the fixed prefix) "
            "before claiming generality."),
        "runs": [run.to_dict() for run in runs],
        "comparisons": _comparisons(runs, against),
        "table_markdown": markdown_table(runs),
        "presets_table_markdown": presets_table(runs),
    }


def write_report(runs: list[ScoredRun], out_dir: str | Path,
                 against: str | None = None) -> tuple[Path, Path]:
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    payload = build_report(runs, against=against)
    json_path = root / "benchmark.json"
    md_path = root / "benchmark.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Qalam Urdu OCR baseline benchmark", "",
             payload["table_markdown"], "",
             "Presets side by side (raw / eval / lenient / collapsed):", "",
             payload["presets_table_markdown"], "", ""]
    if payload["comparisons"]:
        lines += ["## Paired comparisons (image-level bootstrap on CER, n=10000)", "",
                  "| eval set | better | vs | CER better | CER vs | delta | p | 95% CI |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for cmp in payload["comparisons"]:
            lines.append(
                f"| {cmp['eval_set']} | {cmp['better']} | {cmp['worse']} | "
                f"{cmp['cer_better']:.4f} | {cmp['cer_worse']:.4f} | "
                f"{cmp['delta_cer']:+.4f} | {cmp['p_value']:.4f} | "
                f"{cmp['ci'][0]:+.4f} to {cmp['ci'][1]:+.4f} |")
        lines.append("")
        lines.append("A positive delta means the reference system errs more; a difference is "
                     "only called real when the bootstrap interval excludes zero.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path
