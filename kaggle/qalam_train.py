# %% [markdown]
# # Qalam Urdu OCR — Phase 4 LoRA SFT on Kaggle T4×2
#
# Fine-tunes Qwen3.5-2B (or Qwen3-VL-2B as a fallback) **on line crops**, then
# scores the adapter the way it is served: page-level and segmenter + per-line.
#
# Prerequisites:
# * Attach the source dataset (wheel) and the training dataset (`train/` with
#   `synth20k/` and `qaari-train/`); attach the eval dataset for scoring.
# * GPU: T4×2 (or a single T4). T4 is sm_75, so this config uses fp16.
# * Internet enabled once for `pip install` and the base-model download.
#
# This file is jupytext percent-cell format: readable as a notebook, runnable as a
# script. Every step is resumable; a killed Kaggle session can be restarted.

# %%
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
OUT = WORK / "qalam-lora"
RUNS = WORK / "runs"


# A training dataset may arrive as a zip (Kaggle preserves directory uploads
# inconsistently). Extract any train zip into the writable working directory.
EXTRACT = WORK / "data"
if INPUT.exists():
    for archive in INPUT.rglob("*.zip"):
        if "train" in archive.name.lower():
            target = EXTRACT / archive.stem
            if not target.exists():
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(archive) as handle:
                    handle.extractall(target)
                print(f"extracted {archive.name} -> {target}")

SEARCH_ROOTS = [root for root in (INPUT, EXTRACT) if root.exists()]


def find_all(pattern: str) -> list[Path]:
    found: list[Path] = []
    for root in SEARCH_ROOTS:
        found.extend(root.rglob(pattern))
    return sorted(found)


# %%
# ---- install (wheel first; source tree fallback) ------------------------
wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
if wheel is not None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(wheel)],
                   check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "transformers>=4.49", "accelerate>=0.26", "qwen-vl-utils>=0.0.8",
         "peft>=0.13", "datasets>=2.20", "trl>=0.12"],
        check=True)
    # Best-effort optimized kernels for Qwen3.5's linear-attention layers.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps",
         "causal-conv1d", "flash-linear-attention"],
        check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops"],
                   check=False)
else:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", ".[train,bench,data]"],
        check=True)

# %%
# ---- locate the training root and the eval sets -------------------------
train_root = os.environ.get("QALAM_TRAIN_ROOT", "").strip()
if not train_root:
    labels = find_all("synth20k/labels")
    if not labels:
        raise SystemExit(
            "no synth20k/labels under /kaggle/input; attach the Qalam training "
            "dataset or set QALAM_TRAIN_ROOT")
    train_root = str(labels[0].parent.parent)
TRAIN_ROOT = Path(train_root)
print("train root:", TRAIN_ROOT)

wanted = [name.strip() for name in
          os.environ.get("QALAM_EVAL_SETS", "unb-300,qaari-400,qaari-test").split(",")
          if name.strip()]
eval_sets = []
for references in find_all("references.jsonl"):
    name = references.parent.name
    if name in wanted:
        eval_sets.append(references.parent)
eval_sets = sorted(set(eval_sets), key=lambda path: path.name)
if not eval_sets:
    print("!! no eval sets found; training will run but scoring will be skipped")
else:
    print("eval sets:", [path.name for path in eval_sets])

# %%
# ---- config -------------------------------------------------------------
# bf16 is intentionally false: T4 has no bf16. The trainer falls back to fp16.
config = {
    "model_id": os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B"),
    "output_dir": str(OUT),
    "epochs": 2,
    "lr": 1e-4,
    "batch_size": 1,
    "grad_accum": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "max_seq_len": 2048,
    "bf16": False,
    "gradient_checkpointing": True,
    "seed": 42,
    "limit": None,
    "max_chars": 2000,
    # Line crops are scarce and synthetic-heavy; repeat the real ones and add
    # detector-shaped margins so training matches inference.
    "real_repeat": 3,
    "augment": True,
}
config_path = WORK / "qalam_train_config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
print(config_path.read_text())


# %%
def run(module: str, *args: str) -> None:
    print("\n$", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True)


# %%
# ---- validate the data before spending GPU time -------------------------
run("qalam_ocr.train.cli", "check", "--data-root", str(TRAIN_ROOT))

# %%
# ---- LoRA SFT -----------------------------------------------------------
run("qalam_ocr.train.cli", "sft", "--config", str(config_path),
    "--data-root", str(TRAIN_ROOT))

# %%
# ---- score the adapter the way it is served -----------------------------
os.environ["QALAM_FT_BASE"] = config["model_id"]
os.environ["QALAM_FT_ADAPTER"] = str(OUT)
os.environ["QALAM_BENCH_DTYPE"] = "fp16"
limit = os.environ.get("QALAM_BENCH_LIMIT", "100").strip()
limit_args = [] if limit in {"", "all", "0"} else ["--limit", limit]

models = ["qalam-ft-lines", "qalam-ft"]
if eval_sets:
    for eval_set in eval_sets:
        for model in models:
            run(
                "qalam_ocr.bench.cli", "run",
                "--model", model,
                "--set", str(eval_set),
                "--out", str(RUNS),
                "--device", "cuda", "--dtype", "fp16", *limit_args,
            )
    run("qalam_ocr.bench.cli", "report", "--dir", str(RUNS), "--n-boot", "2000")

# %%
# ---- export -------------------------------------------------------------
# The adapter directory contains adapter_config.json + adapter_model.safetensors.
# Copy it to the Kaggle output so it can be published as a model/dataset.
dest = WORK / "qalam-lora-export"
dest.mkdir(exist_ok=True)
for name in ("adapter_config.json", "adapter_model.safetensors"):
    src = OUT / name
    if src.exists():
        (dest / name).write_bytes(src.read_bytes())
print(f"adapter exported to {dest}")
report = RUNS / "benchmark.md"
if report.exists():
    print(report.read_text(encoding="utf-8"))
