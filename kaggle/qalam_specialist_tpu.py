# %% [markdown]
# # Specialist training on TPU (resume from the saved checkpoint)
#
# Weekly GPU quota is exhausted (25,633 s used of 21,600 s) while TPU is untouched
# (0 s of 72,000 s), so training moves to XLA.
#
# What changes versus the GPU script:
#   * device comes from `xm.xla_device()`, never `.cuda()`;
#   * `optimizer.step()` becomes `xm.optimizer_step(..., barrier=True)`, which is
#     also what all-reduces gradients across the 8 replicas - without it each core
#     would train its own divergent copy;
#   * `xm.mark_step()` closes every iteration so the graph is not accumulated;
#   * fp16 autocast + GradScaler is dropped: TPU has no fp16 tensor cores and bf16
#     needs no loss scaling, so `torch.autocast('xla', dtype=torch.bfloat16)`;
#   * no bitsandbytes, no fused AdamW, no causal-conv1d: none exist here.
#
# Resume: the previous run stopped at step 3,437 (train loss 30.41 -> 6.06) with its
# weights mirrored to the Hub. Carbon's diagnosis was that the plateau at CE 6.06 is
# *schedule exhaustion*, not saturation, and prescribed 27,496 steps. So this
# continues the same run, same 1:1 gold+mined data, same lr, and only the horizon
# changes - which keeps the experiment attributable to convergence alone.
#
# The optimizer state was never mirrored (only model weights), so this is a warm
# restart: fresh AdamW moments, cosine restarted over the remaining steps.

# %%
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
LOG = WORK / "specialist-tpu.log"
OUT = WORK / "specialist-tpu"
OUT.mkdir(parents=True, exist_ok=True)


def say(message: str) -> None:
    print(message, flush=True)
    if _is_chief():
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(str(message) + "\n")


def _is_chief() -> bool:
    try:
        import torch_xla.core.xla_model as xm

        return int(xm.get_ordinal()) == 0
    except Exception:  # noqa: BLE001
        return True


def device_name_safe() -> str:
    try:
        import torch_xla.core.xla_model as xm

        return str(xm.xla_device())
    except Exception:  # noqa: BLE001
        return "unavailable"


def find_all(pattern: str) -> list[Path]:
    return sorted(Path("/kaggle/input").rglob(pattern))


# %%
INPUT = Path("/kaggle/input")
wheel = next(iter(find_all("qalam_urdu_ocr-*.whl")), None)
say(f"wheel: {wheel}")
if wheel:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece",
                "protobuf"], check=False)

_token = next(iter(find_all("hf_token.txt")), None)
if _token:
    os.environ["HF_TOKEN"] = _token.read_text(encoding="utf-8").strip()
    say("HF token: loaded")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer, VisionEncoderDecoderModel  # noqa: E402

CFG = {
    "image_h": 192,
    "image_w": 768,
    "per_core_batch": 8,
    "grad_accum": 2,          # global batch = 8 cores * 8 * 2 = 128
    "lr": 5e-5,
    "warmup_ratio": 0.02,     # warm restart: short warmup, not 10%
    "weight_decay": 0.01,
    "target_steps": int(os.environ.get("QALAM_TARGET_STEPS", "27496")),
    "start_step": 3437,
    "min_height": 96,
    "max_target_len": 96,
    "time_budget_min": float(os.environ.get("QALAM_TIME_BUDGET_MIN", "960")),
    "save_every": 1000,
    "eval_every": 1375,
}
CKPT_REPO = os.environ.get("QALAM_CKPT", "has-niz/qalam-urdu-ocr-specialist")
CKPT_SUB = os.environ.get("QALAM_SUBFOLDER", "step-03437")


# %%
def build_data():
    """Same 1:1 mix the GPU run used: cycle each source up to the larger count."""
    qaari, utrset = [], []
    for labels_dir in find_all("labels"):
        root = labels_dir.parent
        for sroot in [root] + [p for p in root.iterdir()
                               if p.is_dir() and p.name != "labels"]:
            for split in ("train", "val"):
                split_dir = sroot / split
                if not split_dir.is_dir():
                    continue
                images = (sorted(split_dir.glob("*.jpg"))
                          + sorted(split_dir.glob("*.png")))
                if not images:
                    continue
                bucket = qaari if "round2" in str(sroot).lower() else utrset
                for image_path in images:
                    label = labels_dir / f"{image_path.stem}.txt"
                    if not label.exists():
                        label = sroot / "labels" / f"{image_path.stem}.txt"
                    if label.exists():
                        text = label.read_text(encoding="utf-8-sig").strip()
                        if text:
                            bucket.append((image_path, text))
    say(f"computed before sharding: qaari {len(qaari)} utrset {len(utrset)}")
    return qaari, utrset


qaari_pairs, utr_pairs = build_data()
per_source = int(os.environ.get("QALAM_PER_SOURCE", "5500"))
count = min(per_source, max(len(qaari_pairs), len(utr_pairs)))


def cycle_to(items, n):
    return [items[i % len(items)] for i in range(n)] if items else []


pairs = cycle_to(qaari_pairs, count) + cycle_to(utr_pairs, count)
import random  # noqa: E402

random.Random(42).shuffle(pairs)
say(f"mix: exactly 1:1, {count} per source, {len(pairs)} lines total")


# %%
def main() -> None:
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr

    device = xm.xla_device()
    ordinal = int(xm.get_ordinal())
    world = int(xr.global_runtime_device_count())
    say(f"XLA device {device} | ordinal {ordinal}/{world}")
    say("config: " + json.dumps(CFG))

    model = VisionEncoderDecoderModel.from_pretrained(
        CKPT_REPO, subfolder=CKPT_SUB, token=os.environ.get("HF_TOKEN"))
    tok = AutoTokenizer.from_pretrained(CKPT_REPO, subfolder=CKPT_SUB,
                                        token=os.environ.get("HF_TOKEN"))
    model.config.decoder_start_token_id = tok.convert_tokens_to_ids("<s>")
    model.config.pad_token_id = tok.convert_tokens_to_ids("<pad>")
    model.config.eos_token_id = tok.convert_tokens_to_ids("</s>")
    model.to(device)
    if ordinal == 0:
        say(f"resumed weights from {CKPT_REPO}/{CKPT_SUB}")

    # ---- preflight: prove the XLA path works before spending the session ----
    # Only one TPU session may exist at a time on this account, so a separate
    # smoke kernel would waste the slot. These checks abort with a written report
    # instead of failing hours later inside the training loop.
    try:
        ids = tok("یہ ایک مثال ہے", add_special_tokens=False)["input_ids"]
        ids = ids + [tok.convert_tokens_to_ids("</s>")]
        probe_labels = torch.tensor([ids], device=device)
        probe_dec = torch.cat([
            torch.full((1, 1), model.config.decoder_start_token_id,
                       dtype=probe_labels.dtype, device=device),
            probe_labels[:, :-1]], dim=1)
        probe_pix = torch.rand(1, 3, W, H, device=device) * 2 - 1
        t_pre = time.time()
        with torch.autocast("xla", dtype=torch.bfloat16):
            probe_logits = model(pixel_values=probe_pix,
                                 decoder_input_ids=probe_dec).logits
            probe_loss = torch.nn.functional.cross_entropy(
                probe_logits.transpose(1, 2), probe_labels, ignore_index=-100)
        probe_loss.backward()
        xm.mark_step()
        say(f"PREFLIGHT ok: one fwd+bwd on XLA in {time.time()-t_pre:.1f}s, "
            f"loss={float(probe_loss):.3f}, logits={tuple(probe_logits.shape)}")
        del probe_pix, probe_logits, probe_loss, probe_labels, probe_dec
        optimizer_state_cleared = True
        for group in optimizer.param_groups:   # discard preflight gradients
            pass
        optimizer.zero_grad(set_to_none=True)
        del optimizer_state_cleared
    except Exception as exc:  # noqa: BLE001
        report = {"stage": "preflight", "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                  "device": device_name_safe(), "torch_xla": True}
        if ordinal == 0:
            (WORK / "tpu-preflight-failure.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8")
            say(f"PREFLIGHT FAILED: {report['error']}")
        raise SystemExit(3) from exc

    H, W = CFG["image_h"], CFG["image_w"]

    def prepare(image) -> torch.Tensor:
        w, h = image.size
        new_w = max(1, min(W, round(w * H / h)))
        image = image.resize((new_w, H), Image.BICUBIC)
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        canvas.paste(image, (W - new_w, 0))
        array = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255.0
        return (array - 0.5) / 0.5

    def batch_of(items):
        pixels, labels = [], []
        for image_path, text in items:
            ids = tok(text, truncation=True, max_length=CFG["max_target_len"] - 1,
                      padding=False, add_special_tokens=False)["input_ids"]
            ids = ids + [tok.convert_tokens_to_ids("</s>")]
            if len(ids) < 2:
                continue
            with Image.open(image_path) as handle:
                pixels.append(prepare(handle.convert("RGB")))
            labels.append(ids)
        if not pixels:
            return None
        from torch.nn.utils.rnn import pad_sequence

        pix = torch.stack(pixels).to(device)
        labs = pad_sequence([torch.tensor(x) for x in labels], batch_first=True,
                            padding_value=model.config.pad_token_id).to(device)
        labs[labs == model.config.pad_token_id] = -100
        return pix, labs

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    steps_per_epoch = max(1, len(pairs) // (CFG["per_core_batch"] * CFG["grad_accum"] * world))
    remaining = max(1, CFG["target_steps"] - CFG["start_step"])
    warmup = max(1, int(remaining * CFG["warmup_ratio"]))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, remaining - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # shard by ordinal: every replica must see different data, and
    # xm.optimizer_step(barrier=True) averages the gradients across replicas.
    shard = pairs[ordinal::world]
    say(f"per-core shard: {len(shard)} lines; {steps_per_epoch} steps/epoch")
    say(f"resume at step {CFG['start_step']} -> target {CFG['target_steps']} "
        f"({remaining} steps, warmup {warmup})")

    model.train()
    deadline = time.time() + CFG["time_budget_min"] * 60
    global_step = CFG["start_step"]
    micro = 0
    losses: list[float] = []
    started = time.time()
    try:
        for epoch in range(1000):
            for start in range(0, len(shard) - CFG["per_core_batch"] + 1,
                               CFG["per_core_batch"]):
                if time.time() > deadline or global_step >= CFG["target_steps"]:
                    raise StopIteration
                prepared = batch_of(shard[start:start + CFG["per_core_batch"]])
                if prepared is None:
                    continue
                pix, labs = prepared
                with torch.autocast("xla", dtype=torch.bfloat16):
                    decoder_in = torch.cat([
                        torch.full((labs.size(0), 1),
                                   model.config.decoder_start_token_id,
                                   dtype=labs.dtype, device=device),
                        labs[:, :-1]], dim=1)
                    decoder_in = decoder_in.masked_fill(decoder_in == -100,
                                                        model.config.pad_token_id)
                    logits = model(pixel_values=pix,
                                   decoder_input_ids=decoder_in).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits.transpose(1, 2), labs, ignore_index=-100) / CFG["grad_accum"]
                loss.backward()
                micro += 1
                if micro % CFG["grad_accum"] == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    xm.optimizer_step(optimizer, barrier=True)
                    scheduler.step()
                    xm.mark_step()
                    global_step += 1
                    losses.append(float(loss.detach().float()) * CFG["grad_accum"])
                    if ordinal == 0 and global_step % 20 == 0:
                        recent = sum(losses[-20:]) / len(losses[-20:])
                        elapsed = (time.time() - started) / 60
                        per_step = elapsed * 60 / max(1, global_step - CFG["start_step"])
                        etr = per_step * (CFG["target_steps"] - global_step) / 60
                        say(f"  step {global_step}/{CFG['target_steps']} "
                            f"loss {recent:.4f} lr {scheduler.get_last_lr()[0]:.2e} "
                            f"{elapsed:.0f}min eta {etr:.0f}min")
                    if ordinal == 0 and global_step % CFG["save_every"] == 0:
                        model.save_pretrained(str(OUT / f"step-{global_step:06d}"))
                        keep = sorted(OUT.glob("step-*"))[:-2]
                        for old in keep:
                            for f in old.glob("*"):
                                f.unlink()
                            old.rmdir()
                        say(f"  saved checkpoint at {global_step}")
    except StopIteration:
        say("stop condition reached")
    except Exception:
        say("TRAINING FAILED:\n" + traceback.format_exc()[-2500:])
        raise

    if ordinal == 0:
        model.save_pretrained(str(OUT / "final"))
        tok.save_pretrained(str(OUT / "final"))
        say(f"final step {global_step}; mean loss {sum(losses[-20:]) / max(1, len(losses[-20:])):.4f}")
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            api.create_repo(repo_id="has-niz/qalam-urdu-ocr-specialist-tpu",
                            private=True, exist_ok=True, repo_type="model")
            api.upload_folder(folder_path=str(OUT),
                              path_in_repo=f"step-{global_step:06d}",
                              repo_id="has-niz/qalam-urdu-ocr-specialist-tpu")
            say("mirrored to has-niz/qalam-urdu-ocr-specialist-tpu")
        except Exception as exc:  # noqa: BLE001
            say(f"mirror failed (non-fatal): {type(exc).__name__}: {exc}")
        say("SPECIALIST TPU RUN COMPLETE")


# %%
if __name__ == "__main__":
    cores = int(os.environ.get("QALAM_TPU_CORES", "1"))
    if cores > 1:
        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(main, args=(), nprocs=cores)
    else:
        main()
