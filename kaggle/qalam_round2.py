# %% [markdown]
# # Qalam Urdu OCR — round 2: hypothesis-aligned re-mining + continued SFT
#
# Round 1 splits a page label across detector lines by *width alone*. That is
# wrong wherever a line is short, a column narrow, or a page tilted, and the
# cost lands directly on CER. Round 2 fixes the labels instead of the model:
#
#   1. read every training page line-by-line with the round-1 adapter,
#   2. align those hypotheses against the page label (monotonic LIS match),
#   3. re-mine the crops with the hypothesis-guided split,
#   4. continue the round-1 adapter on the cleaner labels.
#
# Stage 1 output is also the diagnostic: if the adapter cannot read the training
# pages at all, alignment coverage collapses and mining falls back to width
# splitting, which the log reports.
#
# Attach: source wheel dataset, train-lines dataset, eval-dev dataset.
# GPU: T4x2. Set QALAM_R1_ADAPTER to the round-1 adapter directory.

# %%
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

INPUT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
HYPS = WORK / "hypotheses"
DATA2 = WORK / "data-round2"
OUT2 = WORK / "qalam-lora-round2"
RUNS = WORK / "runs-round2"


def progress(stage: str) -> None:
    stamp = time.strftime("%H:%M:%SZ", time.gmtime())
    print(f"== PROGRESS [{stamp}] {stage}", flush=True)
    try:
        with (WORK / "progress-round2.log").open("a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {stage}\n")
    except OSError:
        pass


def run(module: str, *args: str) -> None:
    print("\n$", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def find_all(pattern: str) -> list[Path]:
    roots = [root for root in (INPUT,) if root.exists()]
    found: list[Path] = []
    for root in roots:
        found.extend(root.rglob(pattern))
    return sorted(found)


progress("start")

# %%
# ---- dependencies (same stack as round 1) -------------------------------
wheels = find_all("qalam_urdu_ocr-*.whl") or find_all("*.whl")
if not wheels:
    raise SystemExit("no qalam_urdu_ocr wheel under /kaggle/input")
wheel = max(wheels, key=lambda path: (path.name, path.stat().st_mtime))
print("installing wheel:", wheel, wheel.stat().st_size, "bytes")
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "--force-reinstall", "--no-deps", str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                "transformers==5.23.0", "accelerate==1.15.0", "peft==0.21.3",
                "qwen-vl-utils>=0.0.8", "einops"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "flash-linear-attention==0.4.1"], check=False)
try:
    import fla  # noqa: F401
    print("fla import OK")
except ImportError:
    print("!! fla missing: gated-delta-rule falls back to slow reference kernels")

import torch  # noqa: E402
import qalam_ocr  # noqa: E402

print("qalam_ocr", qalam_ocr.__version__, "torch", torch.__version__)
progress("deps ready")

# %%
# ---- locate inputs ------------------------------------------------------
adapter = os.environ.get("QALAM_R1_ADAPTER", "").strip()
if not adapter:
    # A previous kernel's output lands under /kaggle/input as a dataset; accept
    # either an attached export or a directory in the working tree.
    for candidate in find_all("qalam-lora-export"):
        adapter = str(candidate)
        break
adapter_path = Path(adapter) if adapter else None
if adapter_path is None or not (adapter_path / "adapter_config.json").exists():
    raise SystemExit(
        "round 2 needs the round-1 adapter; set QALAM_R1_ADAPTER to a directory "
        "containing adapter_config.json + adapter_model.safetensors")
print("round-1 adapter:", adapter_path)

train_roots = [path.parent.parent for path in find_all("qaari-lines/labels")]
if not train_roots:
    raise SystemExit("no qaari-lines/labels dataset attached")
TRAIN_ROOT = train_roots[0]
print("train root:", TRAIN_ROOT)

eval_sets = [path.parent for path in find_all("references.jsonl")
             if path.parent.name == "qaari-dev"]
print("eval sets:", [path.name for path in eval_sets])

# %%
# ---- stage 1: per-line hypotheses from the round-1 adapter -------------
# `page_line_crops` uses the exact segmentation `mine_page` will reuse, so the
# hypotheses line up index-for-index with the crops that get mined. Segmented
# independently, they would drift and the alignment would silently degrade.
from qalam_ocr.bench.models import build_predictor  # noqa: E402
from qalam_ocr.data.mine import MineConfig, page_line_crops  # noqa: E402

os.environ["QALAM_FT_BASE"] = os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B")
os.environ["QALAM_FT_ADAPTER"] = str(adapter_path)
os.environ["QALAM_BENCH_DTYPE"] = "fp16"

predictor = build_predictor("qalam-ft", device="cuda", dtype="fp16")
mine_config = MineConfig()
HYPS.mkdir(parents=True, exist_ok=True)

pages: list[Path] = []
for split in ("train", "val"):
    pages.extend(sorted((TRAIN_ROOT / "qaari-lines" / split).glob("*.png")))
    pages.extend(sorted((TRAIN_ROOT / "qaari-lines" / split).glob("*.jpg")))
page_cap = int(os.environ.get("QALAM_HYP_PAGES", "0") or 0)
if page_cap:
    pages = pages[:page_cap]
print(f"generating hypotheses for {len(pages)} pages")
progress(f"stage1 start: {len(pages)} pages")

started = time.time()
written = 0
empty = 0
for index, page_path in enumerate(pages, 1):
    target = HYPS / f"{page_path.stem}.json"
    if target.exists():
        written += 1
        continue
    crops = page_line_crops(page_path, mine_config)
    if not crops:
        empty += 1
        continue
    texts = predictor.predict(crops)
    target.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    written += 1
    if index % 25 == 0:
        rate = index / max(1e-6, time.time() - started)
        print(f"  {index}/{len(pages)} pages, {rate:.2f} pages/s, "
              f"{written} written, {empty} unsegmentable", flush=True)
progress(f"stage1 done: {written} written, {empty} unsegmentable")
if written == 0:
    raise SystemExit("stage 1 produced no hypotheses; aborting before mining")

# %%
# ---- stage 2: hypothesis-guided re-mining ------------------------------
# The round-1 UTRSet/synthetic sets stay untouched; only the Qaari lines are
# re-derived, because only they carry page-level labels with split ambiguity.
import shutil  # noqa: E402

if DATA2.exists():
    shutil.rmtree(DATA2)
DATA2.mkdir(parents=True)
for name in ("utrset-real", "synth-lines", "synth20k"):
    source = TRAIN_ROOT / name
    if source.exists():
        (DATA2 / name).symlink_to(source, target_is_directory=True)
        print("linked", name, "->", source)

progress("stage2 mining start")
run("qalam_ocr.data.cli", "mine-lines",
    str(TRAIN_ROOT / "qaari-lines") if (TRAIN_ROOT / "qaari-lines").exists()
    else str(TRAIN_ROOT),
    "--out", str(DATA2), "--dataset", "qaari-lines",
    "--splits", "train", "val",
    "--use-hypothesis-align", "--hypotheses-dir", str(HYPS),
    "--min-coverage", os.environ.get("QALAM_MIN_COVERAGE", "0.55"))
progress("stage2 mining done")

report_path = DATA2 / "qaari-lines" / "mine-report.json"
if report_path.exists():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print("mine report:", json.dumps(report, indent=2)[:2000])
    # A near-total fallback means the adapter read the pages badly; the clean
    # labels this round is supposed to produce do not exist.
    aligned_pages = report.get("pages_hypothesis_aligned")
    if aligned_pages is not None and pages:
        share = aligned_pages / len(pages)
        print(f"hypothesis-aligned pages: {aligned_pages}/{len(pages)} "
              f"({share:.0%}); merged-line pages: "
              f"{report.get('pages_merged_failed_lines')}")
        if share < 0.5:
            print("!! fewer than half the pages used hypothesis alignment: "
                  "round-2 labels are close to round-1 width splits")

# %%
# ---- stage 3: continue the round-1 adapter on the cleaner labels -------
# Same rank as round 1: PEFT cannot widen an existing adapter, and a fresh r64
# adapter would throw away everything round 1 learned.
config = {
    "model_id": os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B"),
    "output_dir": str(OUT2),
    "resume_from": str(adapter_path),
    "epochs": 6,
    "max_steps": int(os.environ.get("QALAM_MAX_STEPS", "1200")),
    "lr": float(os.environ.get("QALAM_LR", "1e-4")),
    "batch_size": 4,
    "grad_accum": 4,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_r_llm": 16,
    "lora_r_vision": 16,
    "self_train_round": 2,
    "lora_dropout": 0.0,
    "max_seq_len": 768,
    "bf16": False,
    "gradient_checkpointing": True,
    "seed": 43,
    "limit": None,
    "max_chars": 300,
    "real_repeat": 1,
    "augment": True,
    "freeze_vision": False,
    "loop": "custom",
    "save_steps": int(os.environ.get("QALAM_SAVE_STEPS", "200")),
    "log_steps": 10,
    "num_workers": 2,
    "scaler_init_scale": float(os.environ.get("QALAM_SCALER", "1.0")),
}
config_path = WORK / "qalam_round2_config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
print(config_path.read_text())

progress("stage3 full SFT start")
run("qalam_ocr.train.cli", "sft", "--config", str(config_path),
    "--data-root", str(DATA2))
progress("stage3 full SFT done")

# %%
# ---- export before scoring (a timed-out session must not eat the adapter)
dest = WORK / "qalam-lora-round2-export"
dest.mkdir(exist_ok=True)
for name in ("adapter_config.json", "adapter_model.safetensors",
             "adapter_model.bin", "trainer_state.json", "train_config.json"):
    source = OUT2 / name
    if source.exists():
        (dest / name).write_bytes(source.read_bytes())
print("exported:", sorted(path.name for path in dest.iterdir()))
if not (dest / "adapter_model.safetensors").exists():
    raise SystemExit(f"no adapter weights in {dest}")

# %%
# ---- score round 1 vs round 2 on the dev split -------------------------
# Same pages, same segmenter, same presets: the paired bootstrap in the report
# is what decides whether round 2 is actually better.
limit = os.environ.get("QALAM_BENCH_LIMIT", "100").strip()
limit_args = [] if limit in {"", "all", "0"} else ["--limit", limit]

for label, adapter_dir in (("r1", adapter_path), ("r2", dest)):
    os.environ["QALAM_FT_ADAPTER"] = str(adapter_dir)
    for eval_set in eval_sets:
        run("qalam_ocr.bench.cli", "run", "--model", "qalam-ft-lines",
            "--set", str(eval_set), "--out", str(RUNS), "--device", "cuda",
            "--dtype", "fp16", *limit_args)
        # The bench writes `<model>__<set>.predictions.jsonl` and the report
        # keys a run off that stem, so tag the rounds apart immediately -- both
        # rounds reuse the same model key and would overwrite each other.
        produced = Path(RUNS) / f"qalam-ft-lines__{eval_set.name}.predictions.jsonl"
        if produced.exists():
            produced.replace(
                Path(RUNS) / f"qalam-ft-lines-{label}__{eval_set.name}.predictions.jsonl")
if eval_sets:
    run("qalam_ocr.bench.cli", "report", "--dir", str(RUNS), "--n-boot", "2000")
    report = RUNS / "benchmark.md"
    if report.exists():
        print(report.read_text(encoding="utf-8"))
progress("round2 complete")
