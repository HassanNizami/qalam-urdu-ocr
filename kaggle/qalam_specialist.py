# %% [markdown]
# # Specialist line recogniser (TrOCR encoder + XLM-R decoder)
#
# The user's decision: research objective, **1:1 Qaari-mined : UTRSet-Real**,
# specialist trained first (~2.3 GPU-h), checkpoint saved, then the VLM.
#
# The smoke test already proved the mechanics (forward OK, loss 30.2 -> 6.9 in 25
# steps, 9.8 GiB at batch 8). Two things it exposed and this run fixes:
#   * the ViT forward gates on `embeddings.image_size`, NOT `config.image_size`,
#     so a non-384x384 grid raises unless that attribute is set as well;
#   * the line source must be discovered, not assumed (the attached line dataset
#     contained only qaari-lines).
#
# Strict separation: the Qaari side comes from the pre-cleaned dataset that
# already excludes every eval page (40 of the 60 dev pages were inside the raw
# training corpus). UTRSet train/val stay as shipped.

# %%
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
from PIL import Image

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
OUT = WORK / "specialist"
OUT.mkdir(parents=True, exist_ok=True)
LOG = WORK / "specialist-train.log"


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


def progress(stage: str) -> None:
    say(f"== {time.strftime('%H:%M:%SZ', time.gmtime())} {stage}")


progress("start")
if torch.cuda.is_available():
    say(f"device {torch.cuda.get_device_name(0)} "
        f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")

# %%
# ---- deps + token ------------------------------------------------------
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf"], check=True)
token_file = next(iter(find_all("hf_token.txt")), None)
if token_file:
    os.environ["HF_TOKEN"] = token_file.read_text(encoding="utf-8").strip()
    say("HF token: loaded")
os.environ.setdefault("QALAM_HF_REPO", "has-niz/qalam-urdu-ocr-specialist")

from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    VisionEncoderDecoderModel,
)

# %%
# ---- hyperparameters ---------------------------------------------------
CFG = {
    "image_h": 192,
    "image_w": 768,
    "batch_size": 8,
    "grad_accum": 2,          # effective 16, per the recipe
    "lr": 5e-5,
    "warmup_ratio": 0.10,
    "weight_decay": 0.01,
    "epochs": 25,
    "max_target_len": 96,
    "label_smoothing": 0.0,   # Carbon: over a 250k vocab, 0.1 spreads target
                          # mass onto 249,999 unused tokens and starves the
                          # true subwords; it was the flat-6.38 plateau,
    "qaari_repeat": 1,
    "time_budget_min": float(os.environ.get("QALAM_TIME_BUDGET_MIN", "150")),
    "save_every": 500,
}
say("config: " + json.dumps(CFG))

# %%
# ---- data: Qaari-mined + UTRSet, 1:1 ----------------------------------
def collect_pairs():
    """Discover both line sources without assuming the mount layout.

    The UTRSet dataset was published zipped, so its `labels/` sits at the dataset
    root rather than under `utrset-real/`; the Qaari round2 dataset keeps
    `labels/` beside `train/` and `val/`. Both shapes are handled here, and the
    source is tagged by path so a missing side cannot pass silently.
    """
    sources = {"qaari": [], "utrset": []}
    for labels_dir in find_all("labels"):
        root = labels_dir.parent
        search_roots = [root] + [p for p in root.iterdir()
                                 if p.is_dir() and p.name != "labels"]
        for sroot in search_roots:
            for split in ("train", "val"):
                split_dir = sroot / split
                if not split_dir.is_dir():
                    continue
                images = (sorted(split_dir.glob("*.jpg"))
                          + sorted(split_dir.glob("*.png")))
                if not images:
                    continue
                bucket = "qaari" if "round2" in str(sroot).lower() else "utrset"
                for image_path in images:
                    label = labels_dir / f"{image_path.stem}.txt"
                    if not label.exists():
                        label = sroot / "labels" / f"{image_path.stem}.txt"
                    if label.exists():
                        sources[bucket].append(
                            (image_path,
                             label.read_text(encoding="utf-8-sig").strip()))
                say(f"  found {bucket}: {len(images)} images under {sroot}")
    return sources["qaari"], sources["utrset"]


def collect_synthetic():
    """Rendered lines from the corrected synth dataset, resolved mount-relatively."""
    from qalam_ocr.bench.manifests import resolve_manifest_image

    out = []
    for manifest in find_all("images.jsonl"):
        if "scale-" not in str(manifest):
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            image = resolve_manifest_image(manifest, str(row.get("image", "")))
            text = str(row.get("reference", ""))
            # keep renders inside the label budget and near newspaper line length
            if image is not None and 20 <= len(text) <= CFG["max_target_len"] - 4:
                out.append((str(image), text, True))
    return out


qaari_pairs, utr_pairs = collect_pairs()
say(f"qaari lines {len(qaari_pairs)} | utrset lines {len(utr_pairs)}")
if not qaari_pairs or not utr_pairs:
    say("FATAL: a source is empty; refusing to train on a non-1:1 mix")
    raise SystemExit(1)

# Exact 1:1. Integer repetition overshot (17,053 vs 11,131 x2 = 43:57), and
# "roughly balanced" is not what was asked for, so cycle the smaller source up to
# the larger count instead of rounding.
def cycle_to(items, count):
    if not items:
        return []
    return [items[i % len(items)] for i in range(count)]


# The full 1:1 set is 34k lines = 2,132 steps/epoch at effective batch 16, which
# at the measured ~2 s/step is ~30 h - the time cap would stop the cosine after
# ~2 epochs. Cap each side to PER_SOURCE so the schedule can actually complete;
# the ratio is what was asked for, not the volume. 5,500/side = 11k lines,
# which matches the reference recipe\'s 11.1k so "5 epochs" is comparable to its 25.
PER_SOURCE = int(os.environ.get("QALAM_PER_SOURCE", "5500"))
MIX = os.environ.get("QALAM_SPECIALIST_MIX", "mined").strip().lower()
if MIX == "synth80":
    # Fable: renderer output with scan augmentation is the only source with both
    # target-like pixels and exact labels; mined labels sit at ~22% error.
    synth = collect_synthetic()
    say(f"mix synth80: {len(synth)} rendered lines available")
    if not synth:
        raise SystemExit("QALAM_SPECIALIST_MIX=synth80 but no synth manifest was found")
    gold = [(p, t, False) for p, t in utr_pairs]
    n_total = 2 * PER_SOURCE
    n_synth = int(n_total * 0.8)
    import random as _r

    rng = _r.Random(42)
    pairs = ([synth[rng.randrange(len(synth))] for _ in range(n_synth)]
             + [gold[rng.randrange(len(gold))] for _ in range(n_total - n_synth)])
    rng.shuffle(pairs)
    say(f"mix synth80: {len(pairs)} pairs (80% rendered, augmented on the fly)")
else:
    target_count = min(PER_SOURCE, max(len(qaari_pairs), len(utr_pairs)))
    pairs = [(p, t, False) for p, t in
             (cycle_to(qaari_pairs, target_count) + cycle_to(utr_pairs, target_count))]
say(f"mix: qaari {len(qaari_pairs)} & utrset {len(utr_pairs)} cycled to "
    f"{target_count} each -> {len(pairs)} lines, exactly 1:1")
import random  # noqa: E402

random.Random(42).shuffle(pairs)

# %%
# ---- model -------------------------------------------------------------
base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")
tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
decoder = AutoModelForCausalLM.from_pretrained(
    "xlm-roberta-base", is_decoder=True, add_cross_attention=True)

import torch.nn.functional as F  # noqa: E402

target_h, target_w = CFG["image_h"], CFG["image_w"]
patch = base.encoder.config.patch_size
patch = patch if isinstance(patch, (tuple, list)) else (patch, patch)
old = base.encoder.config.image_size
old_h = old if isinstance(old, int) else old[0]
old_w = old if isinstance(old, int) else old[1]

pos = base.encoder.embeddings.position_embeddings
cls_tok, grid = pos[:, :1], pos[:, 1:]
hidden = grid.shape[-1]
grid = grid.reshape(1, old_h // patch[0], old_w // patch[1], hidden).permute(0, 3, 1, 2)
new_h, new_w = target_h // patch[0], target_w // patch[1]
grid = F.interpolate(grid.float(), size=(new_h, new_w), mode="bicubic",
                     align_corners=False)
pos_new = torch.cat(
    [cls_tok, grid.permute(0, 2, 3, 1).reshape(1, new_h * new_w, hidden)],
    dim=1).to(pos.dtype)
base.encoder.embeddings.position_embeddings = torch.nn.Parameter(pos_new)
# All three of these must be set; the forward gate reads embeddings.image_size.
base.encoder.config.image_size = [target_h, target_w]
base.encoder.embeddings.patch_embeddings.image_size = (target_h, target_w)
base.encoder.embeddings.image_size = (target_h, target_w)
base.encoder.embeddings.patch_embeddings.num_patches = new_h * new_w
say(f"grid {old_h}x{old_w} -> {target_h}x{target_w}; patches {new_h}x{new_w}")

model = VisionEncoderDecoderModel(encoder=base.encoder, decoder=decoder)
model.config.decoder_start_token_id = tok.convert_tokens_to_ids("<s>")
model.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
model.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
model.config.vocab_size = tok.vocab_size
model.config.encoder.image_size = [target_h, target_w]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
say(f"params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")

# %%
# ---- batching ----------------------------------------------------------
def prepare(image_path: Path) -> torch.Tensor:
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
    w, h = image.size
    new_w = max(1, min(target_w, round(w * target_h / h)))
    image = image.resize((new_w, target_h), Image.BICUBIC)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas.paste(image, (target_w - new_w, 0))   # right-aligned: RTL
    tensor = torch.from_numpy(
        __import__("numpy").array(canvas)).permute(2, 0, 1).float() / 255.0
    return (tensor - 0.5) / 0.5


def batch_of(items):
    from qalam_ocr.train.scan_augment import scan_augment

    pixels, labels = [], []
    for item in items:
        image_path, text = item[0], item[1]
        is_synthetic = bool(item[2]) if len(item) > 2 else False
        # add_special_tokens=False matters: XLM-R otherwise prepends <s> and
        # appends </s>, so the shifted decoder input became [<s>, <s>, ...] and the
        # model learned to emit <s> as its first prediction (measured p=0.92 in the
        # probe, with 0/32 teacher-forced token matches and 1-3 character output).
        # Emit text only, then append EOS ourselves.
        ids = tok(text, truncation=True, max_length=CFG["max_target_len"] - 1,
                  padding=False, add_special_tokens=False)["input_ids"]
        ids = ids + [tok.convert_tokens_to_ids("</s>")]
        if len(ids) < 2:
            continue
        pixels.append(prepare(image_path))
        labels.append(ids)
    if not pixels:
        return None
    from torch.nn.utils.rnn import pad_sequence
    pix = torch.stack(pixels).to(device)
    labs = pad_sequence([torch.tensor(l) for l in labels], batch_first=True,
                        padding_value=model.config.pad_token_id).to(device)
    labs[labs == model.config.pad_token_id] = -100
    return pix, labs


class LabelSmoothingLoss(torch.nn.Module):
    def __init__(self, eps: float, ignore: int):
        super().__init__()
        self.eps, self.ignore = eps, ignore

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=-1)
        nll = -logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        smooth = -logp.mean(dim=-1)
        loss = (1 - self.eps) * nll + self.eps * smooth
        mask = target != self.ignore
        return (loss * mask).sum() / mask.sum().clamp(min=1)


criterion = LabelSmoothingLoss(CFG["label_smoothing"], -100)

# %%
# ---- train -------------------------------------------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                              weight_decay=CFG["weight_decay"])
steps_per_epoch = math.ceil(len(pairs) / (CFG["batch_size"] * CFG["grad_accum"]))
# Step time is ~2 s on a T4 at batch 8; size the schedule so the cosine finishes
# inside the budget instead of being truncated by the safety cap.
measured_step_s = float(os.environ.get("QALAM_STEP_S", "2.0"))
budget_steps = int(CFG["time_budget_min"] * 60 / measured_step_s * 0.9)
epochs = max(1, min(CFG["epochs"], budget_steps // max(1, steps_per_epoch)))
total_steps = steps_per_epoch * epochs
say(f"sizing: {steps_per_epoch} steps/epoch, budget ~{budget_steps} steps "
    f"-> {epochs} epochs = {total_steps} steps")
warmup = max(1, int(total_steps * CFG["warmup_ratio"]))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: s / warmup if s < warmup else 0.5 * (1 + math.cos(
        math.pi * (s - warmup) / max(1, total_steps - warmup))))
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
say(f"schedule: {steps_per_epoch} steps/epoch x {CFG['epochs']} = {total_steps} "
    f"steps, warmup {warmup}")

deadline = time.time() + CFG["time_budget_min"] * 60
step, micro = 0, 0
losses = []
model.train()
started = time.time()
try:
    for epoch in range(epochs):
        for start in range(0, len(pairs), CFG["batch_size"]):
            if time.time() > deadline:
                say(f"time budget reached at step {step}; saving")
                raise StopIteration
            chunk = pairs[start:start + CFG["batch_size"]]
            prepared = batch_of(chunk)
            if prepared is None:
                continue
            pix, labs = prepared
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=torch.cuda.is_available()):
                # VisionEncoderDecoderModel needs decoder inputs; calling it
                # with only pixel_values raises "You must specify exactly one of
                # input_ids or inputs_embeds". Shift the labels ourselves rather
                # than passing labels= (which would also compute its own loss on
                # the 250k-vocab head twice).
                pad_id = model.config.pad_token_id
                decoder_in = torch.cat(
                    [torch.full((labs.size(0), 1), model.config.decoder_start_token_id,
                                dtype=labs.dtype, device=labs.device),
                     labs[:, :-1]], dim=1)
                decoder_in = decoder_in.masked_fill(decoder_in == -100, pad_id)
                logits = model(pixel_values=pix, decoder_input_ids=decoder_in).logits
                # Fused CE: the hand-rolled loss upcast (8, 96, 250002) to fp32
                # every step, which dominated both time and memory.
                loss = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), labs, ignore_index=-100,
                    label_smoothing=CFG["label_smoothing"]) / CFG["grad_accum"]
            scaler.scale(loss).backward()
            micro += 1
            if micro % CFG["grad_accum"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                losses.append(float(loss.detach().float()) * CFG["grad_accum"])
                if step % 20 == 0:
                    recent = sum(losses[-20:]) / len(losses[-20:])
                    say(f"  step {step:5d}/{total_steps} loss {recent:.4f} "
                        f"lr {scheduler.get_last_lr()[0]:.2e} "
                        f"{(time.time()-started)/60:.0f}min "
                        f"vram {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
                        if torch.cuda.is_available()
                        else f"  step {step} loss {recent:.4f}")
                if step % CFG["save_every"] == 0:
                    model.save_pretrained(str(OUT / f"step-{step:05d}"))
                    model.save_pretrained(str(OUT))
                    say(f"  saved step {step}")
except StopIteration:
    pass
except Exception:
    say("TRAINING FAILED:\n" + traceback.format_exc()[-2000:])
    raise

model.save_pretrained(str(OUT))
tok.save_pretrained(str(OUT))
say(f"final step {step}; loss {losses[0]:.3f} -> "
    f"{sum(losses[-20:])/max(1,len(losses[-20:])):.3f}")
progress("training done")

# %%
# ---- mirror the checkpoint off-box ------------------------------------
try:
    from huggingface_hub import HfApi
    repo = os.environ["QALAM_HF_REPO"]
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=repo, private=True, exist_ok=True, repo_type="model")
    api.upload_folder(folder_path=str(OUT), path_in_repo=f"step-{step:05d}",
                      repo_id=repo)
    say(f"mirrored to {repo}")
except Exception as exc:  # noqa: BLE001
    say(f"mirror failed (non-fatal): {type(exc).__name__}: {exc}")

# %%
# ---- evaluate on qaari-dev, reference protocol ------------------------
# The published UNB number is macro-averaged jiwer CER with newlines folded and
# nothing else touched, so that is what this reports alongside our own presets.
from qalam_ocr.metrics import edit_distance  # noqa: E402
from qalam_ocr.normalization import COLLAPSED, EVAL, JIWER_COMPAT, normalize  # noqa: E402

dev = None
for refs in find_all("references.jsonl"):
    if refs.parent.name == "qaari-dev":
        dev = refs.parent
        break
say(f"eval set: {dev}")
if dev is not None:
    rows = [json.loads(l) for l in (dev / "references.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    limit = int(os.environ.get("QALAM_EVAL_LIMIT", "60"))
    rows = rows[:limit]
    model.eval()
    preds = []
    for index, row in enumerate(rows, 1):
        image_path = dev / row["image"] if "image" in row else None
        if image_path is None or not image_path.exists():
            preds.append("")
            continue
        pix = prepare(image_path).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=torch.cuda.is_available()):
            generated = model.generate(pix, max_length=CFG["max_target_len"],
                                       num_beams=4, early_stopping=True)
        preds.append(tok.decode(generated[0], skip_special_tokens=True))
        if index % 10 == 0:
            say(f"  scored {index}/{len(rows)}")
    for label, preset in (("JIWER", JIWER_COMPAT), ("EVAL", EVAL),
                          ("COLLAPSED", COLLAPSED)):
        cers = []
        for row, pred in zip(rows, preds, strict=True):
            ref = normalize(row["reference"], preset)
            hyp = normalize(pred, preset)
            cers.append(edit_distance(list(ref), list(hyp)) / max(1, len(ref)))
        say(f"qaari-dev {label:9s} macro CER = {100*sum(cers)/max(1,len(cers)):.2f}%")
progress("eval done")
say("SPECIALIST RUN COMPLETE")
