# %% [markdown]
# # Specialist dev evaluation
#
# The training run reached its full cosine (final loss 24.85 -> 6.38) and mirrored
# to `has-niz/qalam-urdu-ocr-specialist`, but its closing eval block died on
# `ModuleNotFoundError: No module named 'qalam_ocr'` - the source wheel is attached
# as a *dataset*, so it has to be pip-installed. Same bug killed the Qaari
# head-to-head after it had already written its predictions. Fixed here.
#
# Scores the specialist on the 60 held-out Qaari dev pages under the reference
# protocol (JIWER: newline -> space, strip, macro-average) plus our own presets, so
# it is directly comparable to zero-shot's 17.79 / 18.84 / 17.65.

# %%
import glob
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
LOG = WORK / "specialist-eval.log"


def say(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


say("== start " + time.strftime("%H:%M:%SZ", time.gmtime()))

# The missing step in both earlier kernels.
wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
say(f"wheel: {wheel}")
if wheel:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    str(wheel)], check=True)
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qalam-ocr"],
                   check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf"], check=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    VisionEncoderDecoderModel,
)

from qalam_ocr.metrics import edit_distance  # noqa: E402
from qalam_ocr.normalization import COLLAPSED, EVAL, JIWER_COMPAT, normalize  # noqa: E402

H, W = 192, 768

# %%
# ---- rebuild the architecture exactly as trained ----------------------
def build(checkpoint: str):
    base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    decoder = AutoModelForCausalLM.from_pretrained(
        "xlm-roberta-base", is_decoder=True, add_cross_attention=True)

    patch = base.encoder.config.patch_size
    patch = patch if isinstance(patch, (tuple, list)) else (patch, patch)
    old = base.encoder.config.image_size
    old_h = old if isinstance(old, int) else old[0]
    old_w = old if isinstance(old, int) else old[1]
    pos = base.encoder.embeddings.position_embeddings
    cls_tok, grid = pos[:, :1], pos[:, 1:]
    hidden = grid.shape[-1]
    grid = grid.reshape(1, old_h // patch[0], old_w // patch[1],
                        hidden).permute(0, 3, 1, 2)
    new_h, new_w = H // patch[0], W // patch[1]
    grid = torch.nn.functional.interpolate(grid.float(), size=(new_h, new_w),
                                           mode="bicubic", align_corners=False)
    pos_new = torch.cat([cls_tok, grid.permute(0, 2, 3, 1).reshape(
        1, new_h * new_w, hidden)], dim=1).to(pos.dtype)
    base.encoder.embeddings.position_embeddings = torch.nn.Parameter(pos_new)
    base.encoder.config.image_size = [H, W]
    base.encoder.embeddings.patch_embeddings.image_size = (H, W)
    base.encoder.embeddings.image_size = (H, W)   # the gate that actually fires
    base.encoder.embeddings.patch_embeddings.num_patches = new_h * new_w

    model = VisionEncoderDecoderModel(encoder=base.encoder, decoder=decoder)
    model.config.decoder_start_token_id = tok.convert_tokens_to_ids("<s>")
    model.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
    model.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
    model.config.vocab_size = tok.vocab_size
    return model, tok


def prepare(image) -> torch.Tensor:
    w, h = image.size
    new_w = max(1, min(W, round(w * H / h)))
    image = image.resize((new_w, H), Image.BICUBIC)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(image, (W - new_w, 0))
    tensor = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255.0
    return (tensor - 0.5) / 0.5


# The adapter repo is private, so without the token HF answers "not a valid model
# identifier" (it hides private repos as 404-shaped errors).
_token_file = next(iter(find_all("hf_token.txt")), None)
if _token_file:
    os.environ["HF_TOKEN"] = _token_file.read_text(encoding="utf-8").strip()
    say("HF token: loaded")
else:
    say("HF token: MISSING (private repo will 404)")

CKPT = os.environ.get("QALAM_CKPT", "has-niz/qalam-urdu-ocr-specialist")
SUBFOLDER = os.environ.get("QALAM_SUBFOLDER", "step-03437")
say(f"checkpoint {CKPT} subfolder {SUBFOLDER}")

# The previous version of this script rebuilt the base architecture and then
# evaluated it without ever loading the trained weights - `build(checkpoint)`
# ignored its argument - which produced a 101% CER of pure repetition. The saved
# config already carries encoder.image_size [192,768], so the checkpoint loads
# directly and no surgery is needed.
try:
    model = VisionEncoderDecoderModel.from_pretrained(
        CKPT, subfolder=SUBFOLDER, token=os.environ.get("HF_TOKEN"))
    tok = AutoTokenizer.from_pretrained(
        CKPT, subfolder=SUBFOLDER, token=os.environ.get("HF_TOKEN"))
    say("loaded directly from checkpoint (config carries the resized grid)")
except Exception as exc:  # noqa: BLE001
    say(f"direct load failed: {type(exc).__name__}: {str(exc)[:200]}")
    model, tok = build(CKPT)
    from safetensors.torch import load_file
    from huggingface_hub import hf_hub_download
    weights = load_file(hf_hub_download(CKPT, f"{SUBFOLDER}/model.safetensors",
                                        token=os.environ.get("HF_TOKEN")))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    say(f"manual load: missing {len(missing)} unexpected {len(unexpected)}")

say(f"params {sum(p.numel() for p in model.parameters())/1e6:.0f}M")
say("encoder grid: image_size=%s pos=%d" % (
    model.config.encoder.image_size,
    model.encoder.embeddings.position_embeddings.shape[1]))
device = torch.device("cuda")
model.to(device).eval()

# %%
# ---- eval on held-out qaari-dev pages ---------------------------------
dev = None
for refs in find_all("references.jsonl"):
    if refs.parent.name == "qaari-dev":
        dev = refs.parent
        break
rows = [json.loads(l) for l in (dev / "references.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]
say(f"dev pages {len(rows)}")

started = time.time()
preds = []
for index, row in enumerate(rows, 1):
    with Image.open(dev / row["image"]) as handle:
        image = handle.convert("RGB")
    pix = prepare(image).unsqueeze(0).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        generated = model.generate(pix, max_length=96, num_beams=4,
                                   early_stopping=True)
    preds.append(tok.decode(generated[0], skip_special_tokens=True))
    if index % 10 == 0:
        say(f"  {index}/{len(rows)} {(time.time()-started)/index:.2f}s/page")

with (WORK / "specialist-dev-preds.jsonl").open("w", encoding="utf-8") as handle:
    for row, pred in zip(rows, preds, strict=True):
        handle.write(json.dumps({"uid": row.get("uid"), "prediction": pred,
                                 "reference": row["reference"]},
                                ensure_ascii=False) + "\n")

# %%
say("== SPECIALIST vs ZERO-SHOT (60 held-out pages, macro)")
say(f"{'preset':10s} {'specialist':>12s} {'zero-shot':>11s} {'delta':>8s}")
zero = {"JIWER": 17.79, "EVAL": 18.84, "COLLAPSED": 17.65}
for label, preset in (("JIWER", JIWER_COMPAT), ("EVAL", EVAL),
                      ("COLLAPSED", COLLAPSED)):
    cers, lens = [], []
    for row, pred in zip(rows, preds, strict=True):
        ref = normalize(row["reference"], preset)
        hyp = normalize(pred, preset)
        cers.append(edit_distance(list(ref), list(hyp)) / max(1, len(ref)))
        lens.append(len(hyp) / max(1, len(ref)))
    n = len(cers)
    macro = 100 * sum(cers) / n
    say(f"{label:10s} {macro:11.2f}% {zero[label]:10.2f}% "
        f"{macro-zero[label]:+7.2f} len_ratio {sum(lens)/n:.3f}")
empty = sum(1 for p in preds if not p.strip())
say(f"empty predictions: {empty}/{len(preds)}")
for row, pred in list(zip(rows, preds))[:3]:
    say("  REF: " + row["reference"][:90].replace("\n", " "))
    say("  HYP: " + pred[:90])
say("SPECIALIST EVAL COMPLETE")
