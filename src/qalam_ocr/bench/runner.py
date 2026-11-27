"""Crash-safe benchmark runs.

The runner writes one JSONL line per sample as soon as it is produced, so a Kaggle
session that dies at 90% (or a free-tier GPU that gets pre-empted) loses at most one
batch. ``--resume`` skips uids that are already in the file, which is what makes a
long benchmark restartable without re-spending GPU hours.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import MODELS, ModelSpec, Predictor, build_predictor
from .sets import EvalSet

__all__ = ["run_eval", "predictions_path", "read_predictions", "load_run_meta"]


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def predictions_path(out_dir: str | Path, model_key: str, set_name: str) -> Path:
    return Path(out_dir).expanduser() / f"{model_key}__{set_name}.predictions.jsonl"


def _meta_path(predictions: Path) -> Path:
    return predictions.with_suffix(".meta.json")


@dataclass
class RunOutcome:
    model_key: str
    set_name: str
    predictions: Path
    n_done: int
    n_total: int
    seconds: float
    params: int | None = None
    device: str = ""
    dtype: str = ""
    peak_vram_mb: float | None = None
    error: str | None = None
    skipped: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_key,
            "eval_set": self.set_name,
            "predictions": str(self.predictions),
            "samples": self.n_done,
            "expected": self.n_total,
            "resumed_skipped": self.skipped,
            "seconds": round(self.seconds, 2),
            "seconds_per_sample": (
                round(self.seconds / self.n_done, 3) if self.n_done else None),
            "parameters": self.params,
            "device": self.device,
            "dtype": self.dtype,
            "peak_vram_mb": (round(self.peak_vram_mb, 1)
                             if self.peak_vram_mb is not None else None),
            "error": self.error,
            **self.meta,
        }


def read_predictions(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_run_meta(predictions: Path) -> dict[str, Any]:
    meta = _meta_path(Path(predictions))
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _peak_vram_mb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def run_eval(
    model_key: str,
    eval_set: EvalSet,
    out_dir: str | Path,
    limit: int | None = None,
    skip: int = 0,
    resume: bool = True,
    device: str | None = None,
    dtype: str | None = None,
    predictor: Predictor | None = None,
    progress: bool = True,
) -> RunOutcome:
    """Score one model on one evaluation set, appending predictions as it goes."""
    spec: ModelSpec = MODELS[model_key]
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    target = predictions_path(out, model_key, eval_set.name)

    # `skip` exists so a pre-registered dev split can be scored as disjoint
    # slices: gate pages, tuning pages, and a holdout that shares no page with
    # either. Without it the last slice is unreachable and the "untouched
    # holdout" would silently be the same pages used for selection.
    ordered = list(eval_set.samples)[skip:]
    samples = ordered[:limit] if limit else ordered
    done_uids = set()
    if resume:
        done_uids = {row["uid"] for row in read_predictions(target) if row.get("prediction") is not None}
    skipped = len(done_uids)
    pending = [sample for sample in samples if sample.uid not in done_uids]

    started = time.perf_counter()
    outcome = RunOutcome(
        model_key=model_key, set_name=eval_set.name, predictions=target,
        n_done=skipped, n_total=len(samples), seconds=0.0, skipped=skipped,
        meta={"eval_digest": eval_set.digest, "model_id": spec.model_id,
              "adapter_id": spec.adapter_id, "prompt": spec.prompt,
              "git_sha": _git_sha(), "host": platform.node(),
              "python": platform.python_version(), "started": _iso_now()},
    )
    if not pending:
        outcome.seconds = 0.0
        outcome.meta["finished"] = _iso_now()
        _write_meta(target, outcome, spec)
        return outcome

    active = predictor or build_predictor(model_key, device=device, dtype=dtype)
    outcome.device = getattr(active, "device", "cpu")
    outcome.dtype = getattr(active, "dtype_name", "auto")
    writer_mode = "w" if not done_uids else "a"

    # QALAM_BENCH_BATCH lets a run trade memory for throughput without editing the
    # registry (batch >1 is what makes a T4 session finish in hours, not days).
    batch_size = max(1, int(os.environ.get("QALAM_BENCH_BATCH", spec.batch_size)))
    try:
        with target.open(writer_mode, encoding="utf-8") as handle:
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                images = [sample.image() for sample in batch]
                tick = time.perf_counter()
                predictions = active.predict(images)
                elapsed = time.perf_counter() - tick
                if len(predictions) != len(batch):
                    raise RuntimeError(
                        f"predictor returned {len(predictions)} texts for {len(batch)} images")
                per_sample = elapsed / len(batch)
                for sample, prediction in zip(batch, predictions, strict=True):
                    handle.write(json.dumps({
                        "uid": sample.uid,
                        "source": sample.source,
                        "reference": sample.reference,
                        "prediction": prediction,
                        "latency_s": round(per_sample, 4),
                    }, ensure_ascii=False) + "\n")
                    outcome.n_done += 1
                handle.flush()
                if progress:
                    print(f"  {model_key} {eval_set.name}: "
                          f"{outcome.n_done}/{outcome.n_total}", flush=True)
    except Exception as exc:  # keep the predictions already written
        outcome.error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            active.close()
        except Exception:  # noqa: BLE001 - closing must never mask the real error
            pass
        outcome.seconds = time.perf_counter() - started
        outcome.peak_vram_mb = _peak_vram_mb()
        outcome.params = getattr(active, "params", None)
        outcome.meta["finished"] = _iso_now()
        _write_meta(target, outcome, spec)
    return outcome


def _write_meta(target: Path, outcome: RunOutcome, spec: ModelSpec) -> None:
    payload = outcome.to_dict()
    payload["model"] = spec.to_dict()
    _meta_path(target).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _git_sha() -> str | None:
    try:
        import subprocess
        result = subprocess.run(  # noqa: S603, S607 - local repo introspection
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True, text=True, timeout=10, check=False)
        return result.stdout.strip() or None
    except Exception:  # noqa: BLE001 - provenance is optional
        return None


def summarize_speed(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    latencies = [row["latency_s"] for row in rows if row.get("latency_s")]
    if not latencies:
        return {}
    ordered = sorted(latencies)
    return {
        "latency_mean_s": sum(ordered) / len(ordered),
        "latency_p50_s": ordered[len(ordered) // 2],
        "latency_max_s": ordered[-1],
    }
