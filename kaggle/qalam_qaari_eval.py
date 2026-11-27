# %% [markdown]
# # Qaari-0.1 head-to-head on real scanned pages
#
# Its published 0.029 CER / 0.048 WER is a **synthetic-render** number: the card
# documents supported fonts (Alvi Nastaleeq, Gandhara Suls, Jameel Noori
# Nastaleeq, Noto Nastaliq) and supported *point sizes* (14-40pt), i.e. text
# drawn by a renderer, pre-cut, with no scan noise and no detector in the loop.
#
# This runs the same model, with its own verbatim prompt and `max_tokens=2000`,
# on `qaari-dev` - 60 real newspaper scans - so the comparison is measured
# rather than assumed. Scored with the reference protocol (newline -> space,
# strip, no variant folding, macro-average) plus our own presets.

# %%
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
LOG = WORK / "qaari-headtohead.log"
OUT = WORK / "qaari-preds.jsonl"


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


say("== start " + time.strftime("%H:%M:%SZ", time.gmtime()))
# Kaggle ships torchao 0.10; peft's dispatcher raises "Found an incompatible
# version of torchao ... only versions above 0.16.0 are supported" instead of
# falling through. Nothing here needs torchao, so remove it before importing peft.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False, capture_output=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "accelerate",
                "qwen-vl-utils", "bitsandbytes"], check=True)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

dev = None
for refs in find_all("references.jsonl"):
    if refs.parent.name == "qaari-dev":
        dev = refs.parent
        break
if dev is None:
    say("FATAL: qaari-dev not found")
    raise SystemExit(1)
rows = [json.loads(l) for l in (dev / "references.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]
limit = int(os.environ.get("QALAM_EVAL_LIMIT", "60"))
rows = rows[:limit]
say(f"eval set {dev} rows {len(rows)}")
say(f"device {torch.cuda.get_device_name(0)}")

# %%
from peft import PeftModel  # noqa: E402
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration  # noqa: E402

REPO = "oddadmix/Qaari-0.1-Urdu-OCR-VL-2B-Instruct"
Q4BASE = "unsloth/Qwen2-VL-2B-Instruct-unsloth-bnb-4bit"
FP16BASE = "Qwen/Qwen2-VL-2B-Instruct"
started = time.time()
# The adapter targets a bnb-4bit base: loading it directly made PEFT dispatch to
# bnb and fail with "'Parameter' object has no attribute 'compress_statistics'",
# because the base had been materialised as plain fp16 weights. Load the base
# explicitly, quantised, and attach the adapter to that.
model = None
try:
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        Q4BASE, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, REPO)
    say("loaded 4-bit base + adapter (as published)")
except Exception as exc:  # noqa: BLE001
    say(f"4-bit path failed: {type(exc).__name__}: {str(exc)[:160]}")
    say("falling back to fp16 base + adapter")
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        FP16BASE, device_map={"": 0}, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, REPO)
    say("loaded fp16 base + adapter")
model = model.eval()
processor = AutoProcessor.from_pretrained(REPO, min_pixels=256 * 28 * 28,
                                          max_pixels=1280 * 28 * 28)
say(f"loaded {REPO} in {time.time()-started:.0f}s "
    f"vram {torch.cuda.memory_allocated()/2**30:.1f}GiB")

# Verbatim from the card: same prompt, same 2000-token budget.
PROMPT = ("Below is the image of one page of a document, as well as some raw "
          "textual content that was previously extracted for it. Just return "
          "the plain text representation of this document as if you were "
          "reading it naturally. Do not hallucinate.")

preds = []
model.eval()
for index, row in enumerate(rows, 1):
    image_path = dev / row["image"]
    if not image_path.exists():
        preds.append("")
        continue
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        generated = model.generate(**inputs, max_new_tokens=2000, do_sample=False)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
    preds.append(processor.batch_decode(trimmed, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)[0].strip())
    if index % 10 == 0:
        say(f"  {index}/{len(rows)} elapsed {(time.time()-started)/60:.0f}min")

with OUT.open("w", encoding="utf-8") as handle:
    for row, pred in zip(rows, preds, strict=True):
        handle.write(json.dumps({"uid": row.get("uid"), "prediction": pred,
                                 "reference": row["reference"]},
                                ensure_ascii=False) + "\n")
say(f"wrote {OUT}")

# %%
from qalam_ocr.metrics import edit_distance  # noqa: E402
from qalam_ocr.normalization import (COLLAPSED, EVAL, JIWER_COMPAT,  # noqa: E402
                                     normalize)


def word_cer(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


say("== QAARI-0.1 ON REAL SCANNED PAGES")
for label, preset in (("JIWER", JIWER_COMPAT), ("EVAL", EVAL),
                      ("COLLAPSED", COLLAPSED)):
    cers, wers, lens = [], [], []
    for row, pred in zip(rows, preds, strict=True):
        ref = normalize(row["reference"], preset)
        hyp = normalize(pred, preset)
        cers.append(edit_distance(list(ref), list(hyp)) / max(1, len(ref)))
        rw, hw = ref.split(), hyp.split()
        wers.append(word_cer(rw, hw) / max(1, len(rw)))
        lens.append(len(hyp) / max(1, len(ref)))
    n = len(cers)
    say(f"  {label:9s} macro CER {100*sum(cers)/n:6.2f}%  "
        f"macro WER {100*sum(wers)/n:6.2f}%  "
        f"len_ratio {sum(lens)/n:.3f}")
empty = sum(1 for p in preds if not p.strip())
say(f"  empty predictions: {empty}/{len(preds)}")
say("REFERENCE (our zero-shot, line-segmented, same pages):")
say("  JIWER 17.79% CER | EVAL 18.84% CER / 35.24% WER | COLLAPSED 17.65% CER")
say("QAARI-0.1 RUN COMPLETE")
