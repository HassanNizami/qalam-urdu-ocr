# %% [markdown]
# # Train/serve parity check (CPU only)
#
# The fine-tune regressed on every page because training built images differently
# from serving: the training processor was constructed with a 16,384-131,072 pixel
# budget and an extra 1024x256 pre-cap, so a line crop arrived as ~94 visual
# tokens, while serving used min_pixels=200,704 and produced ~196. Three runs
# regressed 7-13 CER points and neither freezing vision nor changing the data mix
# did anything, because neither touched the resolution.
#
# This asserts parity before any GPU is spent:
#   1. the same crop produces the same pixel array hash through both processors,
#   2. the same image_grid_thw,
#   3. the same number of image tokens in input_ids,
#   4. the same token prefix up to the first supervised token,
#   5. train labels start after the same template prefix that serving prefills.
#
# No GPU, no model weights: processor and tokenizer only.

# %%
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
LOG = WORK / "parity.log"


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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers",
                "accelerate", "sentencepiece", "protobuf"], check=True)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

from qalam_ocr.engine.backend import (SERVE_MAX_PIXELS,  # noqa: E402
                                      SERVE_MIN_PIXELS)
from qalam_ocr.train.sft import (MAX_IMAGE_PIXELS, _encode_example,  # noqa: E402
                                 _limit_image_size, serving_processor_kwargs)

MODEL_ID = os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B")
say(f"model: {MODEL_ID}")
say(f"serving budget: {SERVE_MIN_PIXELS}-{SERVE_MAX_PIXELS}; "
    f"training cap: {MAX_IMAGE_PIXELS}")

# %%
# ---- one real crop, through both paths --------------------------------
crop_path = None
candidates = find_all("*.png") + find_all("*.jpg")
for candidate in candidates:
    if "/train/" in str(candidate) or "/val/" in str(candidate):
        crop_path = candidate
        break
if crop_path is None:
    say("FATAL: no training crop found on the mount")
    raise SystemExit(1)
say(f"crop: {crop_path}")

with Image.open(crop_path) as handle:
    raw = handle.convert("RGB")
say(f"raw crop: {raw.width}x{raw.height} = {raw.width*raw.height} px")

# training path: what _encode_example actually feeds the processor
train_image = _limit_image_size(raw)
say(f"after training cap: {train_image.width}x{train_image.height} "
    f"= {train_image.width*train_image.height} px")


def fingerprint(processor, image) -> tuple[str, int, list[int], list[int]]:
    text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"},
                                      {"type": "text", "text": "Transcribe all text."}]},
         {"role": "assistant", "content": "یہ ایک مثال ہے"}],
        tokenize=False, enable_thinking=False)
    inputs = processor(text=[text], images=[image], return_tensors="np")
    ids = inputs["input_ids"][0].tolist()
    grid = inputs["image_grid_thw"][0].tolist() if "image_grid_thw" in inputs else None
    pix = inputs["pixel_values"]
    digest = hashlib.sha256(np.ascontiguousarray(pix).tobytes()).hexdigest()[:16]
    return digest, grid, pix.shape, ids


train_proc = AutoProcessor.from_pretrained(MODEL_ID,
                                           **serving_processor_kwargs(MODEL_ID))
serve_proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=SERVE_MIN_PIXELS,
                                           max_pixels=SERVE_MAX_PIXELS)

t_digest, t_grid, t_shape, t_ids = fingerprint(train_proc, train_image)
s_digest, s_grid, s_shape, s_ids = fingerprint(serve_proc, raw)

image_token_id = getattr(train_proc, "image_token_id", None)
t_img = t_ids.count(image_token_id) if image_token_id is not None else -1
s_img = s_ids.count(image_token_id) if image_token_id is not None else -1

say("")
say(f"{'check':34s} {'train':>22s} {'serve':>22s}  ok")
say(f"{'pixel_values sha256 (16)':34s} {t_digest:>22s} {s_digest:>22s}  "
    f"{t_digest == s_digest}")
say(f"{'pixel_values shape':34s} {str(t_shape):>22s} {str(s_shape):>22s}  "
    f"{t_shape == s_shape}")
say(f"{'image_grid_thw':34s} {str(t_grid):>22s} {str(s_grid):>22s}  "
    f"{t_grid == s_grid}")
say(f"{'image tokens in input_ids':34s} {t_img:>22d} {s_img:>22d}  "
    f"{t_img == s_img}")

# %%
# ---- what the training encode path supervises -------------------------
record = {
    "images": [str(crop_path)],
    "messages": [
        {"role": "user", "content": "Transcribe all text."},
        {"role": "assistant", "content": "یہ ایک مثال ہے"},
    ],
}
example = _encode_example(train_proc, record, max_seq_len=4096)
if example is None:
    say("FATAL: _encode_example returned None (sequence too long)")
    raise SystemExit(1)
labels = example["labels"].tolist()
ids = example["input_ids"].tolist()
first_supervised = next((i for i, value in enumerate(labels) if value != -100), len(labels))
say(f"input_ids {len(ids)} tokens; first supervised index {first_supervised}")
say("prefix supervised by training : "
    + repr(train_proc.tokenizer.decode(ids[:first_supervised])[-60:]))
say("prompt serving prefills        : "
    + repr(serve_proc.tokenizer.decode(s_ids)[-60:]))

# The training prefix must be a prefix of what serving sends; extra template
# tokens in the supervised region are tolerable only if they are template text.
train_prefix = ids[:first_supervised]
serve_prefix = s_ids
prefix_ok = serve_prefix[:len(train_prefix)] == train_prefix
say(f"training prefix is a prefix of the serving prompt: {prefix_ok}")

# %%
report = {
    "model": MODEL_ID,
    "serving_budget": [SERVE_MIN_PIXELS, SERVE_MAX_PIXELS],
    "training_cap_pixels": MAX_IMAGE_PIXELS,
    "crop": str(crop_path),
    "raw_size": [raw.width, raw.height],
    "train_size": [train_image.width, train_image.height],
    "pixel_values_identical": t_digest == s_digest,
    "grid_identical": t_grid == s_grid,
    "image_tokens": {"train": t_img, "serve": s_img, "equal": t_img == s_img},
    "supervised_prefix_is_serving_prefix": prefix_ok,
    "first_supervised_index": first_supervised,
}
(WORK / "parity-report.json").write_text(json.dumps(report, indent=2))

verdict = (report["pixel_values_identical"] and report["grid_identical"]
           and report["image_tokens"]["equal"] and prefix_ok)
say("")
say(f"PARITY VERDICT: {'PASS' if verdict else 'FAIL'}")
say("PARITY CHECK COMPLETE")
