# %% [markdown]
# # Qalam Urdu OCR — Phase 3 baseline benchmark
#
# Runs the locked evaluation sets against every registered candidate and writes a
# leaderboard with paired bootstrap confidence intervals. Designed for a Kaggle
# **script** kernel with a T4 (or T4×2) GPU.
#
# Datasets (attach both):
# * `hassannizami2012/qalam-urdu-ocr-source` — this repo (installed here)
# * `hassannizami2012/qalam-urdu-ocr-eval`   — `unb-300/` and `qaari-400/`
#
# Outputs: `/kaggle/working/runs/benchmark.md` and `.json`.

# %%
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
INPUT = Path("/kaggle/input")


def _find_wheel() -> Path | None:
    """The newest package wheel inside a read-only dataset.

    A dataset version can keep old wheels alongside the new one; installing the
    first `rglob` match silently runs stale code (observed as a missing
    `_encode_example` kwarg in the training kernel).
    """
    if not INPUT.exists():
        return None
    wheels = list(INPUT.rglob("qalam_urdu_ocr-*.whl")) or list(INPUT.rglob("*.whl"))
    return max(wheels, key=lambda p: (p.name, p.stat().st_mtime)) if wheels else None


def _find_eval_root() -> Path | None:
    """The dataset root holding unb-300/ or qaari-400/ references.

    Kaggle may mount at /kaggle/input/<slug> or /kaggle/input/datasets/...;
    searching for the references file is robust to both layouts.
    """
    if not INPUT.exists():
        return None
    for ref in INPUT.rglob("references.jsonl"):
        if ref.parent.name in {"unb-300", "qaari-400"}:
            return ref.parent.parent
    return None


def _install() -> None:
    wheel = _find_wheel()
    if wheel is not None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(wheel)],
                       check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q",
             "transformers>=4.49", "accelerate>=0.26",
             "qwen-vl-utils>=0.0.8", "peft>=0.13"],
            check=True)
        # Kaggle ships torchao 0.10, which newer transformers/peft reject for PEFT
        # loads (`only versions above 0.16.0 are supported`). Best-effort upgrade.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "torchao>=0.16"],
            check=False)
        # Qwen3.5's fast path needs BOTH fla and causal_conv1d. fla-core is the
        # pure-Python/Triton package that provides the `fla` import; installing
        # causal-conv1d without build isolation matches Kaggle's torch. Both are
        # best-effort because a wheel/compile miss must not abort a run.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "fla-core==0.6.0",
             "einops"],
            check=False)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
             "causal-conv1d"],
            check=False)
        return
    src = next((p for p in INPUT.glob("*") if (p / "pyproject.toml").exists()), None)
    if src is not None:
        local = WORK / "qalam-src"
        if not local.exists():
            shutil.copytree(src, local)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q",
             f"{local}[bench,transformers]"],
            check=True)
        return
    if (WORK / "pyproject.toml").exists():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-e", ".[bench,transformers]"],
            check=True)
        return
    raise SystemExit("no package source: attach qalam-urdu-ocr-source")


print("inputs:", sorted(p.name for p in INPUT.glob("*")) if INPUT.exists() else "none")
_install()

# %%
# ---- locate the eval sets ------------------------------------------------
DATA = _find_eval_root()
if DATA is None:
    raise SystemExit(
        "no eval data: attach hassannizami2012/qalam-urdu-ocr-eval "
        "(or a dataset with unb-300/ and qaari-400/)."
    )

EVAL_SETS = [p for p in (DATA / "unb-300", DATA / "qaari-400")
             if (p / "references.jsonl").exists()]
if not EVAL_SETS:
    raise SystemExit(f"no references.jsonl under {DATA}")
print("eval sets:", [p.name for p in EVAL_SETS])

# %%
# T4 is sm_75: fp16 is the safe dtype (no bf16). Set explicitly so results are
# reproducible instead of depending on an auto-detect.
os.environ.setdefault("QALAM_BENCH_DTYPE", "fp16")

# `tesseract` is optional: a stock Kaggle image has no tesseract-ocr-urd data.
_models = os.environ.get(
    "QALAM_BENCH_MODELS", "qwen35-2b,qwen35-2b-lines").strip()
MODELS = [m.strip() for m in _models.split(",") if m.strip()]
ADAPTER = os.environ.get("QALAM_FT_ADAPTER", "").strip()
if ADAPTER:
    MODELS.append("qalam-ft")

# 100 images/set is the smallest prefix whose paired bootstrap can separate a
# real architecture change from noise (n=20 could not). Set all for full sets.
_limit = os.environ.get("QALAM_BENCH_LIMIT", "100").strip()
LIMIT = None if _limit in {"", "all", "0"} else _limit
print("limit per set:", LIMIT or "all")


def run(*args: str) -> None:
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "qalam_ocr.bench.cli", *args], check=True)


# %%
run("models")
run("sets", str(DATA))

# %%
RUNS = WORK / "runs"
for model in MODELS:
    for eval_set in EVAL_SETS:
        # run_eval resumes by default: a killed session loses at most one batch.
        try:
            cmd = ["run", "--model", model, "--set", str(eval_set), "--out", str(RUNS),
                   "--device", "cuda", "--dtype", "fp16"]
            if LIMIT is not None:
                cmd += ["--limit", LIMIT]
            run(*cmd)
        except subprocess.CalledProcessError as exc:
            # One unavailable model must not discard the other leaderboard rows.
            print(f"!! {model} on {eval_set.name} failed: {exc}", flush=True)

# %%
try:
    run("report", "--dir", str(RUNS), "--n-boot", "2000")
except subprocess.CalledProcessError as exc:
    # Keep partial predictions even when every model failed; the logs above say why.
    print(f"!! report failed: {exc}", flush=True)

# %%
report = RUNS / "benchmark.md"
if report.exists():
    print(report.read_text(encoding="utf-8"))
dest = WORK / "benchmark"
dest.mkdir(exist_ok=True)
for name in ("benchmark.md", "benchmark.json", "matrix.json"):
    src = RUNS / name
    if src.exists():
        (dest / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
print(f"\nartifacts -> {dest}")
