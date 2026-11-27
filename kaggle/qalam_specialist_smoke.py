# %% [markdown]
# # Specialist smoke test (TrOCR encoder + XLM-R decoder)
#
# Purpose: decide in ~20 minutes whether the specialist recipe is buildable at
# all, before committing a week of quota. Three questions only:
#   1. does the assembled `VisionEncoderDecoderModel` load and forward,
#   2. does the loss actually fall over a few dozen steps on real printed lines,
#   3. does a decoded line resemble its label (i.e. is the tokenizer/decoder
#      wiring right, not just the shapes).
#
# Nothing is trained to convergence and nothing is published. If (1) or (3) fails
# the recipe is wrong and no amount of epochs will fix it.
#
# Every claim being tested here came from advice, not from measurement: the patch
# arithmetic (384x384 = 24x24 = 576 patches, 192x768 = 12x48 = 576), the tuple
# `image_size` support, and SentencePiece-vs-byte-BPE tokenizer choice.

# %%
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from PIL import Image

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
OUT = WORK / "specialist-smoke.txt"


def say(message: str) -> None:
    print(message, flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


say(f"torch {torch.__version__} cuda {torch.version.cuda} "
    f"available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    say(f"device: {torch.cuda.get_device_name(0)} "
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")

# %%
# ---- dependencies -------------------------------------------------------
import subprocess

wheels = find_all("qalam_urdu_ocr-*.whl")
if wheels:
    wheel = max(wheels, key=lambda p: (p.name, p.stat().st_mtime))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
                    "--no-deps", str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf"], check=True)
token_file = next(iter(find_all("hf_token.txt")), None)
if token_file:
    os.environ["HF_TOKEN"] = token_file.read_text(encoding="utf-8").strip()
    say("HF token: loaded")
else:
    say("HF token: absent")

from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    VisionEncoderDecoderModel,
)

# %%
# ---- load the two halves -----------------------------------------------
t0 = time.time()
base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")
say(f"trocr-base-stage1 loaded in {time.time()-t0:.0f}s "
    f"(encoder {type(base.encoder).__name__}, "
    f"image_size={base.encoder.config.image_size}, "
    f"patch={base.encoder.config.patch_size})")

tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
say(f"tokenizer backend: {tok.__class__.__name__}, vocab={tok.vocab_size}, "
    f"has sentencepiece={hasattr(tok, 'sp_model')}")

decoder = AutoModelForCausalLM.from_pretrained(
    "xlm-roberta-base", is_decoder=True, add_cross_attention=True)
say(f"decoder: cross_attention={decoder.config.add_cross_attention}")

# %%
# ---- resize the Vision Transformer grid 24x24 -> 12x48 -----------------
# 384/16 = 24 -> 576 patches. 192x768 -> 12x48 = 576 patches. The COUNT is equal,
# so this is a 2-D reshape of the position embeddings, not a resampling.
target_h, target_w = 192, 768
patch = base.encoder.config.patch_size
patch = patch if isinstance(patch, (tuple, list)) else (patch, patch)
old_h = old_w = base.encoder.config.image_size
old_h = old_h if isinstance(old_h, int) else old_h[0]

import torch.nn.functional as F  # noqa: E402

pos = base.encoder.embeddings.position_embeddings  # (1, 1 + 576, hidden)
cls_tok, grid = pos[:, :1], pos[:, 1:]
hidden = grid.shape[-1]
grid = grid.reshape(1, old_h // patch[0], old_w // patch[1], hidden).permute(0, 3, 1, 2)
new_h, new_w = target_h // patch[0], target_w // patch[1]
grid = F.interpolate(grid.float(), size=(new_h, new_w), mode="bicubic",
                     align_corners=False)
pos_new = torch.cat([cls_tok, grid.permute(0, 2, 3, 1).reshape(1, new_h * new_w, hidden)],
                    dim=1).to(pos.dtype)
base.encoder.embeddings.position_embeddings = torch.nn.Parameter(pos_new)
base.encoder.config.image_size = [target_h, target_w]
base.encoder.embeddings.patch_embeddings.image_size = (target_h, target_w)
# The gate that actually fires is ViTEmbeddings.image_size (a separate attribute
# from patch_embeddings.image_size and from config.image_size):
#   if height != self.image_size[0] or width != self.image_size[1]: raise ValueError
# Setting only the config and the patch embeddings still raised
# "Input image size (192*768) doesn't match model (384*384)".
base.encoder.embeddings.image_size = (target_h, target_w)
bpe = base.encoder.embeddings.patch_embeddings
bpe.num_patches = new_h * new_w
say(f"grid: {old_h}x{old_w} -> {target_h}x{target_w}; "
    f"patches {old_h//patch[0]}x{old_w//patch[1]} -> {bpe.num_patches}")

model = VisionEncoderDecoderModel(encoder=base.encoder, decoder=decoder)
model.config.decoder_start_token_id = max(0, tok.convert_tokens_to_ids("<s>"))
model.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
model.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
model.config.vocab_size = tok.vocab_size
say(f"special tokens: start={model.config.decoder_start_token_id} "
    f"pad={model.config.pad_token_id} eos={model.config.eos_token_id}")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# %%
# ---- real printed lines from UTRSet-Real -------------------------------
def load_lines(limit: int = 48):
    """Find any line-crop dataset under /kaggle/input.

    The attached `train-lines` dataset turned out to contain only `qaari-lines`
    (no UTRSet), so hard-coding `utrset-real` found nothing and aborted the run
    twice. Scan for every `<dataset>/<split>/` directory that has a sibling
    `labels/`, preferring the cleanest source available.
    """
    roots = []
    for labels_dir in find_all("labels"):
        candidate = labels_dir.parent
        if (candidate / "labels").is_dir():
            roots.append(candidate.parent)
    seen, ordered = set(), []
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        ordered.append(root)

    pairs = []
    for root in ordered:
        for dataset in sorted(p.name for p in root.iterdir() if p.is_dir()):
            for split in ("train", "val"):
                split_dir = root / dataset / split
                if not split_dir.is_dir():
                    continue
                images = sorted(split_dir.glob("*.jpg")) + sorted(split_dir.glob("*.png"))
                for image_path in images:
                    label = root / dataset / "labels" / f"{image_path.stem}.txt"
                    if label.exists():
                        pairs.append((image_path,
                                      label.read_text(encoding="utf-8-sig").strip()))
                    if len(pairs) >= limit:
                        say(f"line source: {dataset}/{split} under {root}")
                        return pairs
    if pairs:
        say(f"line source: {len(pairs)} lines from {ordered}")
    return pairs


pairs = load_lines(48)
say(f"training lines available: {len(pairs)}")
if not pairs:
    say("no UTRSet lines found; cannot run the smoke test")
    raise SystemExit(1)

IMG_H, IMG_W = target_h, target_w


def prepare(image_path: Path) -> torch.Tensor:
    """Resize to height IMG_H, pad to IMG_W without horizontal crushing."""
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
    w, h = image.size
    new_w = max(1, min(IMG_W, round(w * IMG_H / h)))
    image = image.resize((new_w, IMG_H), Image.BICUBIC)
    canvas = Image.new("RGB", (IMG_W, IMG_H), (255, 255, 255))
    canvas.paste(image, (IMG_W - new_w, 0))  # right-aligned: RTL text starts right
    tensor = torch.from_numpy(
        __import__("numpy").array(canvas)).permute(2, 0, 1).float() / 255.0
    return (tensor - 0.5) / 0.5


max_target = 96
enc, labels = [], []
for image_path, text in pairs:
    ids = tok(text, truncation=True, max_length=max_target,
              padding=False)["input_ids"]
    if len(ids) < 2:
        continue
    enc.append(prepare(image_path))
    labels.append(ids)
say(f"usable examples: {len(enc)}  max target len {max(len(l) for l in labels)}")

from torch.nn.utils.rnn import pad_sequence  # noqa: E402

pixel_values = torch.stack(enc).to(device)
target_ids = pad_sequence([torch.tensor(l) for l in labels], batch_first=True,
                          padding_value=model.config.pad_token_id).to(device)
target_ids[target_ids == model.config.pad_token_id] = -100

# %%
# ---- forward, then a few steps -----------------------------------------
try:
    with torch.no_grad():
        out = model(pixel_values=pixel_values[:4],
                    labels=target_ids[:4])
    say(f"forward OK: loss={float(out.loss):.4f} logits={tuple(out.logits.shape)}")
except Exception:
    say("FORWARD FAILED:\n" + traceback.format_exc()[-1500:])
    raise SystemExit(1)

model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
batch = min(8, len(enc))
steps, losses = 25, []
started = time.time()
for step in range(steps):
    chunk = slice(0, batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        out = model(pixel_values=pixel_values[chunk], labels=target_ids[chunk])
        loss = out.loss
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    losses.append(float(loss.detach().float()))
    if step % 5 == 0 or step == steps - 1:
        say(f"  step {step:2d} loss {losses[-1]:.4f} "
            f"elapsed {time.time()-started:.0f}s "
            f"vram {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
            if torch.cuda.is_available() else f"  step {step:2d} loss {losses[-1]:.4f}")

say(f"loss: {losses[0]:.4f} -> {losses[-1]:.4f} "
    f"({'FALLING' if losses[-1] < losses[0] else 'NOT FALLING'})")

# %%
# ---- decode one line and compare to its label --------------------------
model.eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                     enabled=torch.cuda.is_available()):
    generated = model.generate(pixel_values[:1], max_length=max_target,
                               num_beams=1, early_stopping=True)
decoded = tok.decode(generated[0], skip_special_tokens=True)
truth = tok.decode([i for i in labels[0] if i >= 0], skip_special_tokens=True)
say(f"decode sample:\n  pred : {decoded[:160]}\n  truth: {truth[:160]}")
say(f"pred non-empty: {bool(decoded.strip())}")

if torch.cuda.is_available():
    say(f"peak VRAM at batch {batch}: "
        f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
say("SMOKE TEST COMPLETE")
