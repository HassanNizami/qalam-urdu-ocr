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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
# Kaggle ships torchao 0.10; peft/transformers refuse it unless it is >0.16.
# Upgrading drags torch off Kaggle's CUDA build, so remove it: PEFT only needs
# torchao for quantised adapters, which this run does not use.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False)
wheels = find_all("qalam_urdu_ocr-*.whl") or find_all("*.whl")
wheel = max(wheels, key=lambda path: (path.name, path.stat().st_mtime)) if wheels else None
if wheel is not None:
    print("installing wheel:", wheel, wheel.stat().st_size, "bytes")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
         "--no-deps", str(wheel)], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "transformers>=4.49", "accelerate>=0.26", "qwen-vl-utils>=0.0.8",
         "peft>=0.13", "datasets>=2.20", "trl>=0.12"],
        check=True)
    # Best-effort Qwen3.5 fast path. It needs both `fla` (fla-core) and
    # causal_conv1d; without either, transformers falls back to a slow PyTorch
    # recurrence. A compile/wheel miss must not abort training.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "fla-core==0.6.0",
         "einops"],
        check=False)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
         "causal-conv1d"],
        check=False)
else:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", ".[train,bench,data]"],
        check=True)

# A dataset can keep an older wheel next to the new one; fail loudly instead of
# training with code that predates the current CLI.
import inspect  # noqa: E402
import qalam_ocr.train.sft as _sft  # noqa: E402
if "transform" not in inspect.signature(_sft._encode_example).parameters:
    raise SystemExit(f"stale qalam_ocr wheel installed at {_sft.__file__}")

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
    "max_seq_len": 1024,
    "bf16": False,
    "gradient_checkpointing": True,
    "seed": 42,
    "limit": None,
    "max_chars": 500,
    # Line crops are scarce and synthetic-heavy; repeat the real ones and add
    # detector-shaped margins so training matches inference.
    "real_repeat": 1,
    "augment": True,
    "freeze_vision": True,
}
config_path = WORK / "qalam_train_config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
print(config_path.read_text())

# Prove one real optimizer step before spending an hour. This catches fp16,
# gradient-checkpointing and Qwen3.5 shape bugs while the GPU is still warm.
smoke = {**config, "output_dir": str(WORK / "qalam-smoke"), "limit": 16,
         "max_steps": 2, "epochs": 1}
smoke_path = WORK / "qalam_train_smoke.json"
smoke_path.write_text(json.dumps(smoke, indent=2), encoding="utf-8")


# %%
def run(module: str, *args: str) -> None:
    print("\n$", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True)


# %%
# ---- validate the data before spending GPU time -------------------------
run("qalam_ocr.train.cli", "check", "--data-root", str(TRAIN_ROOT))

# %%
# ---- LoRA SFT: 2-step smoke, then the real run --------------------------
run("qalam_ocr.train.cli", "sft", "--config", str(smoke_path),
    "--data-root", str(TRAIN_ROOT))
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
