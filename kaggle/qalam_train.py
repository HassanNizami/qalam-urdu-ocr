# %% [markdown]
# # Qalam Urdu OCR — Phase 4 LoRA SFT on Kaggle T4×2
#
# Fine-tunes Qwen3.5-2B (or Qwen3-VL-2B as a fallback) on the Qalam Urdu data,
# then scores the adapter on the locked evaluation sets with `qalam-bench`.
#
# Prerequisites:
# * Attach the `qalam-data` Kaggle dataset (contains `train/` and `eval/`).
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
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
DATA_IN = Path("/kaggle/input/qalam-data")
DATA = WORK / "data"
OUT = WORK / "qalam-lora"

# %%
# ---- install (comment out if already installed) -------------------------
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", ".[train,bench,data]"],
    check=True,
)

# %%
if DATA_IN.exists() and not DATA.exists():
    DATA.symlink_to(DATA_IN, target_is_directory=True)
    print(f"linked {DATA} -> {DATA_IN}")

# `train/` contains qalam-data/train/synth20k and qalam-data/train/qaari-train.
# Passing the parent root trains on both (3.2k pairs); pass a single dataset dir
# instead if you want only synthetic or only real lines.
TRAIN_ROOT = DATA / "train"
if not (TRAIN_ROOT / "synth20k/labels").exists():
    raise SystemExit(
        f"missing training data at {TRAIN_ROOT}. Attach qalam-data or run "
        "`qalam-data generate` / `qalam-data ingest` first."
    )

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
# ---- score the adapter on the locked eval sets --------------------------
# The benchmark registry reads these two env vars for the `qalam-ft` candidate.
os.environ["QALAM_FT_BASE"] = config["model_id"]
os.environ["QALAM_FT_ADAPTER"] = str(OUT)
os.environ["QALAM_BENCH_DTYPE"] = "fp16"

RUNS = WORK / "runs"
for eval_set in ("eval/unb-300", "eval/qaari-test"):
    run(
        "qalam_ocr.bench.cli", "run",
        "--model", "qalam-ft",
        "--set", str(DATA / eval_set),
        "--out", str(RUNS),
        "--device", "cuda", "--dtype", "fp16",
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
print("Benchmark report:")
print((RUNS / "benchmark.md").read_text(encoding="utf-8"))
