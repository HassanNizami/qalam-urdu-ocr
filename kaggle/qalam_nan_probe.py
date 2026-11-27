# %% [markdown]
# # Qalam — NaN localisation probe
#
# Two isolation smokes (lr 2e-4/scaler 16384 and lr 2e-4/scaler 1.0) both died
# with `non-finite training loss before backward: nan`. Because the guard fires
# before any optimizer step, lr and GradScaler cannot be the cause: the *first
# forward pass* already produces NaN. The earlier passing smoke differed in
# exactly two ways - batch_size 1 instead of 4, and seq 512.
#
# This probe answers, in one short GPU run, where the NaN is born:
#   1. which forward path is taken (boolean `logits_to_keep` fast path vs the
#      fallback that lets the model compute its own loss),
#   2. whether logits themselves are finite,
#   3. the first submodule whose output contains NaN/Inf (forward hooks),
#   4. whether the same batch is finite in fp32 (precision overflow) or still
#      NaN (a genuine bug in shapes/labels),
#   5. the batch-size threshold where it breaks.
#
# Nothing is trained and nothing is written except a short report, so this costs
# a few minutes of GPU instead of another 8 h session.

# %%
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
OUT = WORK / "nan-report.txt"


def say(message: str) -> None:
    print(message, flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def find_all(pattern: str) -> list[Path]:
    return sorted(INPUT.rglob(pattern))


# %%
# ---- dependencies -------------------------------------------------------
wheels = find_all("qalam_urdu_ocr-*.whl") or find_all("*.whl")
if not wheels:
    raise SystemExit("no qalam_urdu_ocr wheel under /kaggle/input")
wheel = max(wheels, key=lambda path: (path.name, path.stat().st_mtime))
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
                "--no-deps", str(wheel)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                "transformers==5.23.0", "accelerate==1.15.0", "peft==0.21.3",
                "qwen-vl-utils>=0.0.8", "einops"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "flash-linear-attention==0.4.1"], check=False)
try:
    import fla  # noqa: F401
    say("fla: OK")
except ImportError:
    say("fla: MISSING (reference kernels)")
say(f"torch {torch.__version__} cuda {torch.version.cuda}")

# %%
# ---- build exactly the training model ----------------------------------
# Reusing the library's own builder means the probe tests the same LoRA layout,
# dtypes and gradient-checkpointing settings as the failing run.
from qalam_ocr.train.config import TrainConfig  # noqa: E402
from qalam_ocr.train.data import build_records  # noqa: E402
from qalam_ocr.train.sft import _build_lora_model, _encode_example  # noqa: E402

labels_dirs = find_all("qaari-lines/labels")
train_root = Path(os.environ.get(
    "QALAM_TRAIN_ROOT", str(labels_dirs[0].parent.parent) if labels_dirs else ""))
say(f"train root: {train_root}")

config = TrainConfig(
    model_id=os.environ.get("QALAM_BASE_MODEL", "Qwen/Qwen3.5-2B"),
    output_dir=str(WORK / "nan-probe"), epochs=1, max_steps=1, lr=2e-4,
    batch_size=1, grad_accum=1, lora_r=16, lora_alpha=32, lora_r_llm=16,
    lora_r_vision=16, self_train_round=1, lora_dropout=0.0, max_seq_len=512,
    bf16=False, gradient_checkpointing=True, seed=42, limit=8, max_chars=300,
    real_repeat=1, augment=False, freeze_vision=False, loop="custom",
    save_steps=1, log_steps=1, num_workers=0, scaler_init_scale=1.0,
)
model, processor = _build_lora_model(config)
model.train()
device = next(model.parameters()).device
say(f"device {device}")

# %%
# ---- encode a few real examples ----------------------------------------
records = build_records(train_root, "train", limit=8, max_chars=config.max_chars,
                        real_repeat=1)
encoded = [e for e in (_encode_example(processor, r, config.max_seq_len) for r in records)
           if e is not None]
say(f"encoded examples: {len(encoded)} of {len(records)}")
if not encoded:
    raise SystemExit("no encodable examples")


def make_batch(items):
    batch = {}
    for key in items[0]:
        values = [item[key] for item in items]
        batch[key] = torch.stack(values) if isinstance(values[0], torch.Tensor) else values
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


# %%
# ---- one instrumented forward ------------------------------------------
def first_nan_module(model, batch, use_autocast=True, want_fast_path=True):
    """Run one forward and report the earliest module whose output is non-finite."""
    offences: list[tuple[str, str]] = []
    handles = []

    def hook(name):
        def inner(module, inputs, output):
            tensors = []
            if isinstance(output, torch.Tensor):
                tensors = [output]
            elif isinstance(output, (list, tuple)):
                tensors = [o for o in output if isinstance(o, torch.Tensor)]
            for tensor in tensors:
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    offences.append((name, f"{type(module).__name__} {tuple(tensor.shape)}"))
                    return
        return inner

    for name, module in model.named_modules():
        handles.append(module.register_forward_hook(hook(name)))

    labels = batch.pop("labels")
    shift_mask = labels[:, 1:] != -100
    keep_mask = torch.nn.functional.pad(shift_mask, (0, 1), value=False)
    targets = labels[:, 1:][shift_mask]
    path = "fast"
    logits_info = "n/a"
    loss_value = None
    try:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
            try:
                outputs = model(**batch, use_cache=False,
                                logits_to_keep=keep_mask if want_fast_path else 0)
                logits = outputs.logits.reshape(-1, outputs.logits.shape[-1])
                loss = torch.nn.functional.cross_entropy(logits.float(), targets.reshape(-1))
                logits_info = (f"logits {tuple(outputs.logits.shape)} "
                               f"finite={bool(torch.isfinite(outputs.logits).all())} "
                               f"| targets {targets.numel()} rows {logits.shape[0]}")
            except Exception as exc:  # noqa: BLE001
                path = f"fallback ({type(exc).__name__}: {exc})"
                batch["labels"] = labels
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
    finally:
        for handle in handles:
            handle.remove()
    if loss is not None:
        loss_value = float(loss.detach().float().item())
    return path, logits_info, loss_value, offences[:4]


# %%
# ---- sweep batch size and precision ------------------------------------
say("\n== sweep (lr irrelevant: no optimizer step is taken) ==")
for size in (1, 2, 4):
    if len(encoded) < size:
        continue
    items = encoded[:size]
    batch = make_batch([{k: v for k, v in item.items() if k != "labels"} for item in items])
    batch["labels"] = torch.stack([item["labels"] for item in items]).to(device)
    for autocast_on in (True, False):
        try:
            path, info, loss, offences = first_nan_module(
                model, {k: (v.clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in batch.items()},
                use_autocast=autocast_on)
            finite = loss is not None and math.isfinite(loss)
            say(f"batch {size} autocast={'fp16' if autocast_on else 'off/fp32'} "
                f"path={path} loss={loss} finite={finite}")
            say(f"    {info}")
            for name, what in offences:
                say(f"    FIRST NaN at :: {name}  ({what})")
        except Exception as exc:  # noqa: BLE001
            say(f"batch {size} autocast={autocast_on} EXCEPTION {type(exc).__name__}: {exc}")

# %%
say("\nreport written to " + str(OUT))
print(OUT.read_text(encoding="utf-8"))
