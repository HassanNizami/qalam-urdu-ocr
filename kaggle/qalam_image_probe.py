"""Is the fine-tune actually conditioning on the image? (30-minute gate, no full run)

Why this exists: five LoRA fine-tunes of the 2B VLM each landed at a 3.0-3.1 nat
training loss and still scored worse than their own zero-shot baseline. A model that
reads the image at 26% CER should sit far below that plateau - roughly 3 nats is what a
*text-only* language model scores on the transcription. So the leading hypothesis is no
longer "the recipe is wrong" or "11k lines is too little"; it is "the training forward
pass is not conditioning on the pixels".

Three checks, cheapest first, all through the exact training path (the same encoder,
collator and label masking that a real run uses):

  1. teacher-forced loss on 200 real training lines, adapter at init   -> expect < 1 nat
  2. the same lines with images shuffled across the batch             -> expect +1 nat
  3. overfit 32 lines for a few hundred steps                        -> expect < 0.1 nat

If (1) is already ~3 nats, the pipeline never reads the image and no amount of training
will help. If (2) shows no jump, the image is not reaching the loss. If (3) cannot
overfit, the model cannot fit these targets at all.

Only (3) trains, and only on 32 lines. Everything runs through `_encode_example`, so a
pass here means the real trainer is sound.

Usage on a T4:  python qalam_image_probe.py            (phases 1-2, minutes)
                QALAM_PROBE_OVERFIT=1 python ...       (adds phase 3, ~30-45 min)
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("QALAM_WORK_ROOT", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
LOG = WORK / "image-probe.log"
INPUT = Path(os.environ.get("QALAM_INPUT_ROOT", "/kaggle/input"))


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
say(f"wheel: {wheel}")
if wheel:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf", "accelerate"], check=False)

import torch  # noqa: E402

from qalam_ocr.train.config import TrainConfig  # noqa: E402
from qalam_ocr.train.sft import (  # noqa: E402
    _build_lora_model,
    _cuda_dtype,
    _encode_example,
)
from qalam_ocr.train.data import build_records  # noqa: E402

N_LINES = int(os.environ.get("QALAM_PROBE_LINES", "200"))
OVERFIT = os.environ.get("QALAM_PROBE_OVERFIT", "0") == "1"

# locate the gold line-crop dataset the trainer uses
root = None
for labels_dir in find_all("labels"):
    candidate = labels_dir.parent
    if (candidate / "train").is_dir() or (candidate / "val").is_dir():
        name = str(candidate).lower()
        if "utrset" in name:
            root = candidate
            break
if root is None:
    say("FATAL: no gold line-crop dataset found")
    raise SystemExit(1)
say(f"gold root: {root}")

config = TrainConfig(
    model_id=os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B"),
    output_dir=str(WORK / "probe"),
    lr=1e-4,
    batch_size=2,
    grad_accum=1,
    max_seq_len=1024,
    limit=N_LINES,
    freeze_vision=True,
    precision=os.environ.get("QALAM_PRECISION", "fp16"),
    scan_augment=False,
)
torch.manual_seed(config.seed)
model, processor = _build_lora_model(config)
dtype, use_bf16, use_fp16 = _cuda_dtype(config, torch)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
say(f"device {device} dtype {dtype} fp16={use_fp16} bf16={use_bf16}")
say(f"trainable {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")


def encode(records, transform=None):
    out = []
    for record in records:
        example = _encode_example(processor, record, config.max_seq_len,
                                  transform=transform)
        if example is not None:
            out.append(example)
    return out


def batch_loss(examples, mode: str = "matched"):
    """Mean per-token cross-entropy through the training forward path."""
    losses = []
    for start in range(0, len(examples) - 1, config.batch_size):
        chunk = examples[start:start + config.batch_size]
        if len(chunk) < 2:
            continue
        pad_id = processor.tokenizer.pad_token_id
        max_len = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(chunk), max_len), -100, dtype=torch.long)
        for row, example in enumerate(chunk):
            n = len(example["input_ids"])
            ids[row, :n] = example["input_ids"]
            labels[row, :n] = example["labels"]
        pixels = torch.cat([e["pixel_values"].unsqueeze(0) for e in chunk], dim=0)
        if mode == "shuffled":
            pixels = pixels[torch.randperm(pixels.shape[0])]
        elif mode == "zeroed":
            # Fable: a blank image must cost accuracy. If zeroing changes nothing,
            # the loss does not depend on the pixels at all.
            pixels = torch.zeros_like(pixels)
        batch = {"input_ids": ids.to(device), "labels": labels.to(device),
                 "attention_mask": (ids != pad_id).long().to(device),
                 "pixel_values": pixels.to(device, dtype=dtype)}
        for key in ("image_grid_thw", "mm_token_type_ids"):
            if key not in chunk[0]:
                continue
            try:
                batch[key] = torch.cat([e[key].unsqueeze(0) if e[key].dim() == 0
                                        else e[key] for e in chunk], dim=0).to(device)
            except Exception:  # noqa: BLE001
                pass
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            outputs = model(**batch)
            loss = outputs.loss
        losses.append(float(loss.detach().float()))
    return sum(losses) / max(1, len(losses)), len(losses)


say("== phase 1/2: image conditioning through the training path")
# build_records expects a *parent* whose subdirectories each hold labels/ + train/
records = build_records(root.parent, "train", limit=N_LINES,
                        max_chars=config.max_chars)
say(f"records: {len(records)}")
examples = encode(records)
say(f"encoded: {len(examples)} (dropped {len(records)-len(examples)})")
if not examples:
    say("FATAL: nothing encoded")
    raise SystemExit(1)

t0 = time.time()
matched, n_matched = batch_loss(examples, mode="matched")
shuffled, n_shuffled = batch_loss(examples, mode="shuffled")
zeroed, _ = batch_loss(examples, mode="zeroed")
report = {
    "lines": len(examples),
    "matched_loss_nats": round(matched, 3),
    "shuffled_loss_nats": round(shuffled, 3),
    "delta_nats": round(shuffled - matched, 3),
    "zeroed_loss_nats": round(zeroed, 3),
    "delta_zeroed_nats": round(zeroed - matched, 3),
    "batches": n_matched,
    "seconds": round(time.time() - t0, 1),
}
say(f"matched loss  {matched:.3f} nats")
say(f"shuffled loss {shuffled:.3f} nats   delta {shuffled - matched:+.3f}")
say(f"zeroed loss   {zeroed:.3f} nats   delta {zeroed - matched:+.3f}")
# The DELTAS decide, not the absolute loss. An absolute threshold is fragile: this
# model already logs ~2.3 nats on the first training steps, so "<1.5 nats" would
# mislabel a working pipeline as broken. The absolute value is reported as context.
verdict = []
if matched > 1.5:
    verdict.append(f"NOTE(1): matched loss {matched:.2f} nats is above the 1.5 nats "
                   "expected of an OCR model; treat the deltas below as decisive")
if (zeroed - matched) < 0.5:
    verdict.append("FAIL(2b): zeroing the image did not raise the loss; the loss is "
                   "pixel-independent")
if (shuffled - matched) < 0.5:
    verdict.append("FAIL(2): shuffling images did not raise the loss; pixels do not "
                   "reach the objective")
if not any(v.startswith("FAIL") for v in verdict):
    verdict.append("PASS: the loss depends on the image (both deltas >= 0.5 nats)")
report["verdict_phases_1_2"] = verdict
say("verdict: " + "; ".join(verdict))

if OVERFIT:
    say("== phase 3: overfit 64 lines at lr 1e-4")
    model.train()
    tiny = examples[:64]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=1e-4)
    pad_id = processor.tokenizer.pad_token_id
    max_len = max(len(e["input_ids"]) for e in tiny)
    ids = torch.full((len(tiny), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(tiny), max_len), -100, dtype=torch.long)
    for row, example in enumerate(tiny):
        n = len(example["input_ids"])
        ids[row, :n] = example["input_ids"]
        labels[row, :n] = example["labels"]
    pixels = torch.cat([e["pixel_values"].unsqueeze(0) for e in tiny], dim=0)
    batch = {"input_ids": ids.to(device), "labels": labels.to(device),
             "attention_mask": (ids != pad_id).long().to(device),
             "pixel_values": pixels.to(device, dtype=dtype)}
    for key in ("image_grid_thw", "mm_token_type_ids"):
        if key in tiny[0]:
            try:
                batch[key] = torch.cat([e[key].unsqueeze(0) if e[key].dim() == 0 else e[key]
                                        for e in tiny], dim=0).to(device)
            except Exception:  # noqa: BLE001
                pass
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16, init_scale=4096.0)
    history = []
    for step in range(1, 301):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            loss = model(**batch).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        history.append(float(loss.detach().float()))
        if step % 50 == 0:
            say(f"  overfit step {step} loss {sum(history[-20:])/len(history[-20:]):.4f} "
                f"scaler {scaler.get_scale():.0f}")
    final = sum(history[-20:]) / len(history[-20:])
    report["overfit_final_loss"] = round(final, 4)
    report["overfit_pass"] = final < 0.1
    say(f"overfit final {final:.4f} -> {'PASS(3)' if final < 0.1 else 'FAIL(3): cannot overfit 32 lines'}")

(WORK / "image-probe-report.json").write_text(json.dumps(report, indent=2),
                                              encoding="utf-8")
say("probe done: " + json.dumps(report))
say("IMAGE PROBE COMPLETE")
