# %% [markdown]
# # Qalam Urdu OCR — Phase 3 baseline benchmark
#
# Runs the locked evaluation sets against every registered candidate and writes a
# leaderboard with paired bootstrap confidence intervals. Designed for a Kaggle
# **script** kernel with a T4 (or T4×2) GPU.
#
# Attach the `qalam-data` dataset (the folder containing `eval/` and `train/`).
# Outputs land in `/kaggle/working/runs` and `/kaggle/working/benchmark`.
#
# This file is written as jupytext percent cells so it is readable as a notebook
# and runnable as a plain script.

# %%
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
DATA_IN = Path("/kaggle/input/qalam-data")
DATA = WORK / "data"

# %%
# Make the attached dataset look like the repo-local `data/` directory.
if DATA_IN.exists() and not DATA.exists():
    DATA.symlink_to(DATA_IN, target_is_directory=True)
    print(f"linked {DATA} -> {DATA_IN}")

EVAL_SETS = [DATA / "eval/unb-300", DATA / "eval/qaari-test"]
TRAIN_SETS = [DATA / "train/qaari-train", DATA / "train/synth20k"]
missing = [str(p) for p in EVAL_SETS if not (p / "references.jsonl").exists()]
if missing:
    raise SystemExit(f"missing eval sets: {missing}. Attach qalam-data or run qalam-data ingest.")

# %%
# T4 is sm_75: fp16 is the safe dtype (no bf16). Set explicitly so results are
# reproducible instead of depending on an auto-detect.
os.environ.setdefault("QALAM_BENCH_DTYPE", "fp16")

# `tesseract` is optional: it needs the `tesseract-ocr-urd` traineddata, which a
# stock Kaggle image does not ship. Add it after `apt-get install tesseract-ocr
# tesseract-ocr-urd`, otherwise the run would abort on a missing binary.
MODELS = ["qwen35-2b", "qwen3vl-2b", "qwen25vl-3b", "qaari"]
# `qalam-ft` is added automatically when an adapter directory is provided.
ADAPTER = os.environ.get("QALAM_FT_ADAPTER", "").strip()
if ADAPTER:
    MODELS.append("qalam-ft")


def run(*args: str) -> None:
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "qalam_ocr.bench.cli", *args], check=True)


# %%
run("models")
run("sets", str(DATA / "eval"))

# %%
RUNS = WORK / "runs"
for model in MODELS:
    for eval_set in EVAL_SETS:
        # run_eval resumes by default: a killed session loses at most one batch.
        try:
            run("run", "--model", model, "--set", str(eval_set), "--out", str(RUNS),
                "--device", "cuda", "--dtype", "fp16")
        except subprocess.CalledProcessError as exc:
            # One unavailable model must not discard the other leaderboard rows.
            print(f"!! {model} on {eval_set.name} failed: {exc}", flush=True)

# %%
run("report", "--dir", str(RUNS), "--n-boot", "2000")

# %%
report = (RUNS / "benchmark.md").read_text(encoding="utf-8")
print(report)
# On Kaggle, copy the artifacts somewhere visible in the output browser.
dest = WORK / "benchmark"
dest.mkdir(exist_ok=True)
for name in ("benchmark.md", "benchmark.json", "matrix.json"):
    src = RUNS / name
    if src.exists():
        (dest / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
print(f"\nartifacts -> {dest}")
