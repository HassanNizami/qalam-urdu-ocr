# %% [markdown]
# # Qalam — session 1: zero-shot hypothesis re-mining
#
# Fable's plan (decision "d"): session 1 re-mines only; **all** training happens
# in session 2. Rationale it gave: training an adapter first on width-split
# labels teaches it the very boundary drift the re-mine exists to remove, so the
# hypothesiser must be the zero-shot model, not a half-trained adapter.
#
# What this produces, as kernel output we can publish as a dataset:
#   * `hypotheses/<page>.json` — per-line zero-shot reads, reading order,
#     generated on the *same* crops `mine_page` will reuse.
#   * `round2-clean/qaari-lines/` — re-mined crops + labels, filtered by
#     Fable's line test (CER <= 0.40 vs hypothesis, length ratio 0.7-1.4,
#     page dropped if under 70% of lines survive).
#   * `baseline/` — the zero-shot Qaari-dev score with the fixed scorer. The
#     step-250 gate in session 2 needs this number.
#
# Budget: `QALAM_REMINE_BUDGET_MIN` (default 170) minutes for hypothesis
# generation, then mining, then the baseline score. Nothing is trained here.

# %%
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

INPUT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
HYPS = WORK / "hypotheses"
DATA2 = WORK / "round2-clean"
BASELINE = WORK / "baseline"
EXPORT = WORK / "round2-export"


def progress(stage: str) -> None:
    stamp = time.strftime("%H:%M:%SZ", time.gmtime())
    print(f"== PROGRESS [{stamp}] {stage}", flush=True)
    try:
        with (WORK / "progress-session1.log").open("a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {stage}\n")
    except OSError:
        pass


def heartbeat() -> None:
    while True:
        time.sleep(30)
        print(f"== heartbeat {time.strftime('%H:%M:%SZ', time.gmtime())}", flush=True)


threading.Thread(target=heartbeat, daemon=True).start()
progress("start")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


def run(module: str, *args: str) -> None:
    print("\n$", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True)


# %%
# ---- dependencies (identical stack to the training kernel) -------------
wheels = find_all("qalam_urdu_ocr-*.whl") or find_all("*.whl")
if not wheels:
    raise SystemExit("no qalam_urdu_ocr wheel under /kaggle/input")
wheel = max(wheels, key=lambda path: (path.name, path.stat().st_mtime))
print("installing wheel:", wheel, flush=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
                "--no-deps", str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                "transformers==5.23.0", "accelerate==1.15.0", "peft==0.21.3",
                "qwen-vl-utils>=0.0.8", "einops"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "flash-linear-attention==0.4.1"], check=False)

# causal_conv1d removes the "reference PyTorch implementation (much slower)"
# fallback that dominates inference time here. Prebuilt wheels exist up to torch
# 2.10; the cu13/torch2.10 wheel loads under 2.11, and we verify by import.
import urllib.request  # noqa: E402,F401

for _url in (
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
    "causal_conv1d-1.7.0%2Bcu13torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
    "causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
    "causal_conv1d-1.7.0%2Bcu13torch2.9cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
):
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", _url],
                      check=False).returncode != 0:
        continue
    if subprocess.run([sys.executable, "-c", "import causal_conv1d"],
                      check=False).returncode == 0:
        print("causal_conv1d: prebuilt wheel OK", flush=True)
        break
else:
    print("causal_conv1d: unavailable, reference kernels (slower)", flush=True)

import torch  # noqa: E402

import qalam_ocr  # noqa: E402

from qalam_ocr.bench.models import MODELS, TransformerVLPredictor  # noqa: E402
from qalam_ocr.data.mine import (  # noqa: E402
    MineConfig,
    char_cer,
    page_line_crops,
)

# One truncated JPEG in this corpus aborted an entire 43-minute pass with
# "image file is truncated (0 bytes not processed)". A partially readable scan is
# still worth reading: let PIL decode what it can instead of failing the run.
from PIL import ImageFile  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True

# An HF token removes the ~45 min unauthenticated 4.5 GB download and raises
# rate limits. Kaggle Secrets are invisible to API-pushed kernels, so the token
# lives in the private `qalam-secrets` dataset and is read from there - never
# hard-coded in this script.
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    for _token_file in find_all("hf_token.txt"):
        try:
            HF_TOKEN = _token_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if HF_TOKEN:
            print("HF token: loaded from", _token_file, flush=True)
            break
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    print("HF token: present (len %d)" % len(HF_TOKEN), flush=True)
else:
    print("HF token: absent (slow unauthenticated download)", flush=True)
print("qalam_ocr", qalam_ocr.__version__, "torch", torch.__version__)
progress("deps ready")

# %%
# ---- locate the PAGE dataset (not the already-mined lines) --------------
# A page dataset has `labels/<stem>.txt` whose stems carry no `-L###` line
# suffix, plus tall page images. Mining the *line* dataset by mistake would cut
# 1137x64 crops into "pages", so verify aspect ratio instead of trusting names.
from PIL import Image  # noqa: E402


def _looks_like_pages(root: Path) -> bool:
    labels_dir = root / "labels"
    if not labels_dir.is_dir():
        return False
    stems = [p.stem for p in list(labels_dir.glob("*.txt"))[:200]]
    if not stems:
        return False
    line_suffixed = sum(1 for stem in stems if len(stem) > 5 and stem[-5:-4] == "-")
    if line_suffixed > 0.5 * len(stems):
        return False
    for split in ("train", "val"):
        images = sorted((root / split).glob("*.png"))[:3]
        for image_path in images:
            try:
                with Image.open(image_path) as handle:
                    if handle.height >= 400:  # pages are tall; line crops are not
                        return True
            except OSError:
                continue
    return False


roots: list[Path] = []
for labels_dir in find_all("labels"):
    candidate = labels_dir.parent
    if candidate not in roots:
        roots.append(candidate)
print("candidate roots:", [str(r) for r in roots], flush=True)
PAGE_ROOT = None
for root in roots:
    if _looks_like_pages(root):
        PAGE_ROOT = root
        break
if PAGE_ROOT is None:
    raise SystemExit(
        "no page-level dataset found (need labels/ + train/ with tall page "
        f"images); candidates: {[str(r) for r in roots]}")
TRAIN_ROOT = PAGE_ROOT
print("page root:", TRAIN_ROOT, flush=True)

eval_sets = [path.parent for path in find_all("references.jsonl")
             if path.parent.name == os.environ.get("QALAM_EVAL_SET", "qaari-dev")]
print("eval sets:", [path.name for path in eval_sets], flush=True)

# %%
# ---- stage 1: per-line zero-shot hypotheses ----------------------------
# `page_line_crops` is the same segmentation `mine_page` reuses, so hypotheses
# line up index-for-index with the crops that get mined. Generated on separately
# detected lines they would drift and silently degrade to width splitting.
from dataclasses import replace  # noqa: E402

mine_config = MineConfig(
    use_hypothesis_align=True,
    max_line_cer=float(os.environ.get("QALAM_MAX_LINE_CER", "0.40")),
    min_len_ratio=float(os.environ.get("QALAM_MIN_LEN_RATIO", "0.7")),
    max_len_ratio=float(os.environ.get("QALAM_MAX_LEN_RATIO", "1.4")),
    min_page_keep=float(os.environ.get("QALAM_MIN_PAGE_KEEP", "0.70")),
)
# Measured 0.166 pages/s with cross-page batching, so 1,639 pages needs ~165 min.
budget_min = float(os.environ.get("QALAM_REMINE_BUDGET_MIN", "170"))

# The stock zero-shot spec is batch_size=1, which runs one `generate` per line
# crop: ~15 s per page, i.e. ~7 h for 1,639 pages. Batch the crops instead.
infer_batch = int(os.environ.get("QALAM_HYP_BATCH", "16"))
base_spec = MODELS[os.environ.get("QALAM_HYP_MODEL", "qwen35-2b")]
spec = replace(base_spec, batch_size=infer_batch, max_new_tokens=192,
               repetition_penalty=1.02, strip_loops=True)
predictor = TransformerVLPredictor(
    spec,
    device="cuda" if torch.cuda.is_available() else "cpu",
    dtype="fp16" if torch.cuda.is_available() else "float32",
)

pages: list[Path] = []
for split in ("train", "val"):
    split_dir = TRAIN_ROOT / split
    if split_dir.is_dir():
        pages.extend(sorted(split_dir.glob("*.png")))
        pages.extend(sorted(split_dir.glob("*.jpg")))
random.Random(0).shuffle(pages)  # random order: a time cap samples the corpus evenly
cap_pages = int(os.environ.get("QALAM_HYP_PAGES", "0") or 0)
if cap_pages:
    pages = pages[:cap_pages]
print(f"candidate pages: {len(pages)}", flush=True)

HYPS.mkdir(parents=True, exist_ok=True)

# Resume: a previous attempt died during baseline scoring after writing its
# hypotheses, so re-generating them would waste ~2.3 GPU-hours. Any hypothesis
# JSON attached as a dataset is copied in first and skipped by the loop below.
import shutil as _shutil  # noqa: E402

# A dataset built with dir_mode='zip' lands its FILES at the dataset root, so
# look for both a directory named `hypotheses` and any `qalam-hypotheses*` mount.
_resume_dirs = [path for path in find_all("hypotheses") if path.is_dir()]
_resume_dirs += [path for path in INPUT.rglob("qalam-hypotheses*") if path.is_dir()]
print("resume candidates:", [str(path) for path in _resume_dirs], flush=True)
for _preset in _resume_dirs:
    copied = 0
    for _file in _preset.glob("*.json"):
        _target = HYPS / _file.name
        if not _target.exists():
            try:
                _shutil.copy2(_file, _target)
                copied += 1
            except OSError:
                continue
    print(f"resume scan {_preset}: {copied} new hypotheses", flush=True)
progress(f"resume: {len(list(HYPS.glob('*.json')))} hypotheses present")

deadline = time.time() + budget_min * 60
written = empty = bad_image = 0
# Whole-page CER of the recogniser itself, computed while the page label is open:
# this is the diagnostic that separates "the page labels are bad" from "my line
# mapping is bad", and it costs nothing here.
page_cer: dict[str, float] = {}
started = time.time()

# Batch across pages, not within one: gathering ~64 crops from several pages
# keeps the GPU fed and is what makes 1,639 pages finish inside the budget.
JOB = []
FLUSH_AT = infer_batch * 4


def flush_jobs(final: bool = False) -> None:
    """Read every queued page's crops in one batched pass.

    A single unreadable image or a failed generate must not abort the whole run:
    one truncated page already cost a 43-minute pass. On a batch failure fall back
    to per-page prediction and skip only the pages that genuinely fail.
    """
    global written, bad_image
    if not JOB:
        return
    flat: list = []
    lengths: list[int] = []
    for _page, crops in JOB:
        flat.extend(crops)
        lengths.append(len(crops))
    try:
        texts = predictor.predict(flat)
    except Exception as exc:  # noqa: BLE001
        print(f"!! batch predict failed ({type(exc).__name__}: {exc}); "
              "retrying page by page", flush=True)
        texts = []
        for _page, crops in JOB:
            try:
                texts.extend(predictor.predict(crops))
            except Exception as inner:  # noqa: BLE001
                print(f"   page skipped ({type(inner).__name__})", flush=True)
                texts.extend([""] * len(crops))
    cursor = 0
    for (page_path, _crops), count in zip(JOB, lengths, strict=True):
        page_texts = texts[cursor:cursor + count]
        cursor += count
        if not any(t.strip() for t in page_texts):
            bad_image += 1
            continue
        target = HYPS / f"{page_path.stem}.json"
        target.write_text(json.dumps(page_texts, ensure_ascii=False), encoding="utf-8")
        # Whole-page CER of the recogniser itself: the diagnostic that separates
        # bad page labels (high CER) from a broken line mapping (low CER, few
        # lines kept). Cheap here because the label is a local read.
        label_path = TRAIN_ROOT / "labels" / f"{page_path.stem}.txt"
        if label_path.exists():
            try:
                label_text = label_path.read_text(encoding="utf-8-sig")
                page_cer[page_path.stem] = round(
                    char_cer(label_text, " ".join(page_texts)), 4)
            except OSError:
                pass
        written += 1
    JOB.clear()


for index, page_path in enumerate(pages, 1):
    if time.time() > deadline:
        progress(f"hypothesis budget hit after {index - 1} pages")
        break
    target = HYPS / f"{page_path.stem}.json"
    if target.exists():
        written += 1
        continue
    try:
        crops = page_line_crops(page_path, mine_config)
    except Exception as exc:  # noqa: BLE001
        # Truncated/oversized/unsupported scan: skip this page, keep the run.
        print(f"   unreadable page {page_path.name} ({type(exc).__name__})", flush=True)
        bad_image += 1
        continue
    if not crops:
        empty += 1
        continue
    JOB.append((page_path, crops))
    if sum(len(c) for _p, c in JOB) >= FLUSH_AT:
        flush_jobs()
    if index % 25 == 0:
        rate = written / max(1e-6, time.time() - started)
        remaining = (deadline - time.time()) / 60
        print(f"  {index} pages | {rate:.3f} pages/s | {written} written | "
              f"{empty} unsegmentable | {remaining:.0f} min left", flush=True)
flush_jobs(final=True)
progress(f"hypotheses written: {written}, unsegmentable: {empty}")
(WORK / "page-cer.json").write_text(json.dumps(page_cer), encoding="utf-8")
print(f"page-cer entries: {len(page_cer)}", flush=True)
if written == 0:
    raise SystemExit("no hypotheses produced; aborting before mining")

# %%
# ---- stage 2: filtered re-mining --------------------------------------
progress("mining start")
run("qalam_ocr.data.cli", "mine-lines", str(TRAIN_ROOT),
    "--out", str(DATA2), "--dataset", "qaari-lines",
    "--splits", "train", "val",
    "--use-hypothesis-align", "--hypotheses-dir", str(HYPS),
    "--min-coverage", os.environ.get("QALAM_MIN_COVERAGE", "0.55"))
progress("mining done")

report_path = DATA2 / "qaari-lines" / "mine-report.json"
if report_path.exists():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print("mine report:", json.dumps(report, indent=2), flush=True)
    aligned = report.get("pages_hypothesis_aligned") or 0
    print(f"hypothesis-aligned pages: {aligned} | mean line keep share: "
          f"{report.get('mean_line_keep_share')} | pages with filtered lines: "
          f"{report.get('pages_filtered_lines')}", flush=True)
    if written and aligned / written < 0.5:
        print("!! fewer than half the pages aligned by hypothesis: the "
              "zero-shot reads disagree with the page labels; session 2 would "
              "train on little better than width splits", flush=True)

# %%
# ---- stage 3: zero-shot dev baseline (the gate number) -----------------
# Fable: the step-250 gate is meaningless without this, and it must use the same
# scorer as the adapter. COLLAPSED is the honest preset here because per-line
# decoding emits newlines while Qaari references carry none.
progress("baseline scoring start")
BASELINE.mkdir(parents=True, exist_ok=True)
limit = os.environ.get("QALAM_BENCH_LIMIT", "all").strip()
limit_args = [] if limit in {"", "all", "0"} else ["--limit", limit]
if eval_sets:
    for eval_set in eval_sets:
        run("qalam_ocr.bench.cli", "run",
            "--model", os.environ.get("QALAM_BASELINE_MODEL", "qwen35-2b-lines-fast"),
            "--set", str(eval_set), "--out", str(BASELINE),
            "--device", "cuda", "--dtype", "fp16", *limit_args)
    run("qalam_ocr.bench.cli", "report", "--dir", str(BASELINE), "--n-boot", "2000")
    report_md = BASELINE / "benchmark.md"
    if report_md.exists():
        print(report_md.read_text(encoding="utf-8"), flush=True)
progress("baseline scoring done")

# %%
# ---- export for publishing --------------------------------------------
EXPORT.mkdir(exist_ok=True)
import shutil  # noqa: E402

for name in ("qaari-lines", "mine-manifest.jsonl", "mine-report.json"):
    source = DATA2 / name
    if source.exists():
        target = EXPORT / name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
if HYPS.exists():
    shutil.copytree(HYPS, EXPORT / "hypotheses", dirs_exist_ok=True)
    print("exported hypotheses:", len(list((EXPORT / "hypotheses").glob("*.json"))), flush=True)
if (WORK / "page-cer.json").exists():
    shutil.copy2(WORK / "page-cer.json", EXPORT / "page-cer.json")
for name in ("benchmark.md", "benchmark.json"):
    source = BASELINE / name
    if source.exists():
        shutil.copy2(source, EXPORT / name)
print("exported:", sorted(p.name for p in EXPORT.iterdir()), flush=True)
lines_written = sum(1 for _ in EXPORT.glob("qaari-lines/*/labels/*.txt"))
print(f"exported label files: {lines_written}", flush=True)
progress(f"session 1 complete: {lines_written} lines, {written} pages hypothesised")
