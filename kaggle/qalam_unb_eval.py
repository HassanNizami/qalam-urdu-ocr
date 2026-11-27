# %% [markdown]
# # Reference-protocol evaluation on the 829 UNB blocks
#
# `ULRs/Urdu-Newspaper-Benchmark`, `train` split: 829 high-resolution column /
# paragraph blocks, 825 of which contain newlines (median 10 lines). This is the
# benchmark behind the published TrOCR number, and it is the one we must score on
# our own model to say anything honest about being "behind" or ahead.
#
# Protocol reproduced exactly: `text.replace("\n", " ").strip()`, no variant
# folding, no diacritic handling, **macro**-averaged CER over blocks. Our own
# presets are reported alongside so the difference is visible rather than argued.

# %%
import json
import os
import sys
import time
import traceback
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
LOG = WORK / "unb-eval.log"


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


say("== start " + time.strftime("%H:%M:%SZ", time.gmtime()))

# The source wheel is attached as a dataset, not installed; without this the
# qalam_ocr import fails at the very end after all the GPU work is done.
import subprocess as _sp  # noqa: E402
import sys as _sys  # noqa: E402

wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
say(f"wheel: {wheel}")
if wheel:
    _sp.run([_sys.executable, "-m", "pip", "install", "-q", "--no-deps",
             str(wheel)], check=True)
_sp.run([_sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
         "protobuf", "accelerate"], check=True)

import torch  # noqa: E402

MODEL = os.environ.get("QALAM_MODEL", "qwen35-2b-lines")
LIMIT = int(os.environ.get("QALAM_EVAL_LIMIT", "0")) or None
SPEC = os.environ.get("QALAM_SPEC", "line")   # line | page

refs_file = next(iter(find_all("references.jsonl")), None)
candidates = [p for p in find_all("references.jsonl")
              if "unb" in str(p).lower()] or ([refs_file] if refs_file else [])
if not candidates:
    say("FATAL: no references.jsonl found")
    raise SystemExit(1)
root = candidates[0].parent
rows = [json.loads(l) for l in candidates[0].read_text(encoding="utf-8").splitlines()
        if l.strip()]
if LIMIT:
    rows = rows[:LIMIT]
say(f"eval root {root} rows {len(rows)} model {MODEL} spec {SPEC}")
say(f"device {torch.cuda.get_device_name(0)} "
    f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")

# %%
from qalam_ocr.bench.models import build_predictor  # noqa: E402
from qalam_ocr.metrics import edit_distance  # noqa: E402
from qalam_ocr.normalization import (COLLAPSED, EVAL, JIWER_COMPAT,  # noqa: E402
                                     normalize)

predictor = build_predictor(MODEL)
say(f"predictor ready: {type(predictor).__name__}")

# %%
started = time.time()
preds = []
for index, row in enumerate(rows, 1):
    image_path = root / row["image"]
    try:
        if not image_path.exists():
            preds.append("")
            continue
        with __import__("PIL.Image", fromlist=["Image"]).open(image_path) as im:
            image = im.convert("RGB")
        # predict() takes a *sequence* of page images and returns one string per
        # image; passing a bare PIL image raised "'Image' object is not iterable"
        # and silently produced 829 empty predictions.
        out = predictor.predict([image])
        preds.append((out[0] if out else "") or "")
    except Exception:
        say(f"  block {index} failed:\n{traceback.format_exc()[-600:]}")
        preds.append("")
    if index % 25 == 0:
        rate = (time.time() - started) / index
        say(f"  {index}/{len(rows)}  {rate:.2f}s/block  eta {rate*(len(rows)-index)/60:.0f}min")

out = WORK / "unb-predictions.jsonl"
with out.open("w", encoding="utf-8") as handle:
    for row, pred in zip(rows, preds, strict=True):
        handle.write(json.dumps({"uid": row.get("uid"), "prediction": pred,
                                 "reference": row["reference"]},
                                ensure_ascii=False) + "\n")
say(f"wrote {out}")


# %%
def char_errors(ref: str, hyp: str) -> int:
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        cur = [i]
        for j, y in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_errors(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        cur = [i]
        for j, y in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


say("== RESULTS (macro over blocks; reference protocol is JIWER)")
for label, preset in (("JIWER", JIWER_COMPAT), ("EVAL", EVAL),
                      ("COLLAPSED", COLLAPSED)):
    cers, wers, lens, dead = [], [], [], 0
    for row, pred in zip(rows, preds, strict=True):
        ref = normalize(row["reference"], preset)
        hyp = normalize(pred, preset)
        if not hyp.strip():
            dead += 1
        cers.append(char_errors(ref, hyp) / max(1, len(ref)))
        rw, hw = ref.split(), hyp.split()
        wers.append(word_errors(rw, hw) / max(1, len(rw)))
        lens.append(len(hyp) / max(1, len(ref)))
    n = len(cers)
    say(f"  {label:9s} CER {100*sum(cers)/n:6.2f}%  WER {100*sum(wers)/n:6.2f}%  "
        f"len_ratio {sum(lens)/n:.3f}  empty {dead}/{n}")
say("reference point: published TrOCR result on these 829 blocks = 15.9 CER")
say("UNB RUN COMPLETE")
