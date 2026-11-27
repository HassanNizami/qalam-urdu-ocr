# %% [markdown]
# # Why does the specialist emit 1-3 characters?
#
# Training finished its full cosine (loss 24.85 -> 6.38, LR annealed to 5e-9) and
# the checkpoint loads cleanly, yet generation returns single characters such as
# "ہہ" and "ا" (len_ratio 0.003). Two candidate causes with opposite fixes:
#
#   1. the model genuinely learned a degenerate "emit EOS early" policy, or
#   2. the decode path is wrong (start token / generation config / preprocessing)
#      while the weights are fine.
#
# This measures the teacher-forced loss on real training crops - where the answer
# is known to be reachable - and prints the decoder's top-5 first tokens. A low
# teacher-forced loss plus high EOS probability means (2); a high teacher-forced
# loss means (1) and the training run itself is at fault.

# %%
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
LOG = WORK / "probe.log"


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


tfile = next(iter(find_all("hf_token.txt")), None)
if tfile:
    os.environ["HF_TOKEN"] = tfile.read_text(encoding="utf-8").strip()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf"], check=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer, VisionEncoderDecoderModel  # noqa: E402

H, W = 192, 768
CKPT = os.environ.get("QALAM_CKPT", "has-niz/qalam-urdu-ocr-specialist")
SUB = os.environ.get("QALAM_SUBFOLDER", "step-03437")
model = VisionEncoderDecoderModel.from_pretrained(
    CKPT, subfolder=SUB, token=os.environ.get("HF_TOKEN"))
tok = AutoTokenizer.from_pretrained(CKPT, subfolder=SUB,
                                    token=os.environ.get("HF_TOKEN"))
device = torch.device("cuda")
model.to(device).eval()
say(f"loaded {CKPT}/{SUB}: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")
say(f"decoder_start={model.config.decoder_start_token_id} "
    f"pad={model.config.pad_token_id} eos={model.config.eos_token_id}")
for name, ids in (("<s>", model.config.decoder_start_token_id),
                  ("<pad>", model.config.pad_token_id),
                  ("</s>", model.config.eos_token_id)):
    say(f"  {name} id={ids} -> {tok.convert_ids_to_tokens(ids)!r}")


def prepare(image) -> torch.Tensor:
    w, h = image.size
    new_w = max(1, min(W, round(w * H / h)))
    image = image.resize((new_w, H), Image.BICUBIC)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(image, (W - new_w, 0))
    return (torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float()
            / 255.0 - 0.5) / 0.5


# %%
# ---- real training crops, teacher-forced ------------------------------
pairs = []
for labels_dir in find_all("labels"):
    root = labels_dir.parent
    split = root / "train"
    if not split.is_dir():
        continue
    for image_path in sorted(split.glob("*.png"))[:64]:
        label = labels_dir / f"{image_path.stem}.txt"
        if label.exists():
            text = label.read_text(encoding="utf-8-sig").strip()
            if text:
                pairs.append((image_path, text))
    if pairs:
        break
say(f"teacher-forced probe on {len(pairs)} real training crops")
if not pairs:
    say("no crops found - cannot probe")
    raise SystemExit(1)

losses, exact = [], []
for image_path, text in pairs[:32]:
    ids = tok(text, truncation=True, max_length=95,
              add_special_tokens=False)["input_ids"]
    ids = ids + [tok.convert_tokens_to_ids("</s>")]
    if len(ids) < 2:
        continue
    with Image.open(image_path) as handle:
        pix = prepare(handle.convert("RGB")).unsqueeze(0).to(device)
    labs = torch.tensor([ids]).to(device)
    dec_in = torch.cat([torch.full((1, 1), model.config.decoder_start_token_id,
                                   dtype=labs.dtype, device=device),
                        labs[:, :-1]], dim=1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = model(pixel_values=pix, decoder_input_ids=dec_in).logits
        loss = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), labs, ignore_index=-100)
        pred_ids = logits.argmax(-1)
    losses.append(float(loss))
    exact.append(int((pred_ids[0] == labs[0]).all()))
say(f"teacher-forced CE on real crops: {sum(losses)/len(losses):.3f} "
    f"(training ended at 6.38)")
say(f"exact token match: {sum(exact)}/{len(exact)}")

# %%
# ---- what does the decoder do at the first step? ----------------------
with Image.open(pairs[0][0]) as handle:
    pix = prepare(handle.convert("RGB")).unsqueeze(0).to(device)
first = torch.full((1, 1), model.config.decoder_start_token_id,
                   dtype=torch.long, device=device)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    logits = model(pixel_values=pix, decoder_input_ids=first).logits[0, 0].float()
probs = logits.softmax(-1)
top = probs.topk(8)
say("first-token distribution:")
for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True):
    say(f"  p={p:.4f} id={i} {tok.convert_ids_to_tokens(i)!r}")
say(f"P(EOS)={float(probs[model.config.eos_token_id]):.4f} "
    f"P(pad)={float(probs[model.config.pad_token_id]):.4f}")

# %%
for label, kwargs in (("greedy", dict(num_beams=1)),
                      ("beam4", dict(num_beams=4, early_stopping=True)),
                      ("beam4+minlen20", dict(num_beams=4, early_stopping=True,
                                              no_repeat_ngram_size=3))):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        if "no_repeat_ngram_size" in kwargs:
            out = model.generate(pix, max_length=96, min_length=20, **{
                k: v for k, v in kwargs.items() if k != "no_repeat_ngram_size"})
        else:
            out = model.generate(pix, max_length=96, **kwargs)
    say(f"  {label:15s} -> {tok.decode(out[0], skip_special_tokens=True)[:100]!r}")
say("REF truth: " + pairs[0][1][:100])
say("PROBE COMPLETE")
