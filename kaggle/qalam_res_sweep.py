# %% [markdown]
# # Where do the 10.3 points go? Resolution sweep on the UNB blocks
#
# Measured: our line-segmented zero-shot scores **26.21 % CER / 59.10 % WER** on
# the 829 reference blocks under the reference protocol, against the published
# TrOCR figure of 15.9 % CER. We trail by 10.3 points.
#
# The known bottleneck is arithmetic, not opinion: Qwen3.5-2B's vision encoder uses
# patch_size=16 with spatial_merge_size=2, so one image token covers 32x32 px. A
# 96 px line is therefore **3 tokens tall**, which is very little for Nastaliq
# descenders and nuqta placement.
#
# This sweeps the vertical budget (upscaling line crops to 96 / 144 / 192 / 288 px,
# each doubling the token count) and also runs the blocks *without* segmentation,
# which is closer to how the published number was produced. Training-free: if a
# different height wins, it is an immediate accuracy gain for the shipped model.

# %%
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
LOG = WORK / "sweep.log"


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


say("== start " + time.strftime("%H:%M:%SZ", time.gmtime()))
wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
say(f"wheel: {wheel}")
if wheel:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf", "accelerate"], check=True)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from qalam_ocr.bench.models import (MODELS, LineSegmentedPredictor,  # noqa: E402
                                   TransformerVLPredictor)
from qalam_ocr.metrics import edit_distance  # noqa: E402
from qalam_ocr.normalization import JIWER_COMPAT, normalize  # noqa: E402

LIMIT = int(os.environ.get("QALAM_BLOCKS", "60"))
refs_file = next(p for p in find_all("references.jsonl") if "unb" in str(p).lower())
root = refs_file.parent
rows = [json.loads(l) for l in refs_file.read_text(encoding="utf-8").splitlines()
        if l.strip()][:LIMIT]
say(f"blocks: {len(rows)} from {root}")
say(f"device {torch.cuda.get_device_name(0)}")

images = []
for row in rows:
    with Image.open(root / row["image"]) as handle:
        images.append(handle.convert("RGB"))


def word_errors(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        cur = [i]
        for j, y in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(preds) -> tuple[float, float, float, float]:
    cers, wers, lens = [], [], []
    for row, pred in zip(rows, preds, strict=True):
        ref = normalize(row["reference"], JIWER_COMPAT)
        hyp = normalize(pred, JIWER_COMPAT)
        cers.append(edit_distance(list(ref), list(hyp)) / max(1, len(ref)))
        rw, hw = ref.split(), hyp.split()
        wers.append(word_errors(rw, hw) / max(1, len(rw)))
        lens.append(len(hyp) / max(1, len(ref)))
    n = len(cers)
    return (100 * sum(cers) / n, 100 * sum(wers) / n, sum(lens) / n,
            (time.time() - t0) / n)


# %%
base_spec = MODELS["qwen35-2b-lines"]
results = {}
for label, overrides in (
        ("lines 96", {"line_min_height": 96}),
        ("lines 144", {"line_min_height": 144}),
        ("lines 192", {"line_min_height": 192}),
        ("lines 288", {"line_min_height": 288}),
        ("block no-seg", {"segment_lines": False, "max_new_tokens": 512,
                          "line_min_height": 384})):
    spec = dataclasses.replace(base_spec, **overrides)
    inner = TransformerVLPredictor(spec, device="cuda", dtype="fp16")
    predictor = (LineSegmentedPredictor(inner, spec) if spec.segment_lines
                 else inner)
    say(f"== {label} (segment={spec.segment_lines} "
        f"min_height={spec.line_min_height} max_new={spec.max_new_tokens})")
    t0 = time.time()
    preds = []
    for index, image in enumerate(images, 1):
        try:
            out = predictor.predict([image])
            preds.append((out[0] if out else "") or "")
        except Exception as exc:  # noqa: BLE001
            say(f"   block {index} failed: {type(exc).__name__}: {str(exc)[:120]}")
            preds.append("")
        if index % 20 == 0:
            say(f"   {index}/{len(images)} {(time.time()-t0)/index:.2f}s/block")
    cer, wer, ratio, secs = score(preds)
    results[label] = {"cer": round(cer, 2), "wer": round(wer, 2),
                      "len_ratio": round(ratio, 3), "s_per_block": round(secs, 2)}
    say(f"   RESULT {label:14s} CER {cer:5.2f}%  WER {wer:5.2f}%  "
        f"len {ratio:.3f}  {secs:.2f}s/block")
    (WORK / f"preds-{label.replace(' ', '_')}.jsonl").write_text(
        "\n".join(json.dumps({"uid": r["uid"], "prediction": p},
                             ensure_ascii=False)
                  for r, p in zip(rows, preds, strict=True)), encoding="utf-8")
    del predictor, inner
    torch.cuda.empty_cache()

# %%
say("== SUMMARY (reference protocol, macro over blocks)")
say(f"{'config':16s} {'CER':>7} {'WER':>7} {'len':>6} {'s/block':>8}")
for label, r in results.items():
    say(f"{label:16s} {r['cer']:6.2f}% {r['wer']:6.2f}% {r['len_ratio']:6.3f} "
        f"{r['s_per_block']:8.2f}")
say("baseline reference: 15.9% CER published (TrOCR)")
(WORK / "sweep-results.json").write_text(json.dumps(results, indent=2))
say("SWEEP COMPLETE")
