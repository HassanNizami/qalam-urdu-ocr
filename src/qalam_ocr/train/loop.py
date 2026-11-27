"""Minimal PyTorch SFT loop for Qwen3.5 LoRA.

The HF ``Trainer`` was the source of most Phase-4 failures on Kaggle: version-
dependent ``TrainingArguments`` keys, collator shape assumptions and opaque OOMs.
This loop keeps only what SFT needs -- one forward, one backward, gradient
accumulation, cosine schedule, clipping, checkpointing -- and passes the
processor's entire batch to ``model(**batch)``. It is intentionally dependency
light and does not hide a bad batch shape behind a Trainer callback.
"""

from __future__ import annotations

import json
import math
import os
import time
from functools import partial
from pathlib import Path
from typing import Any

from .config import TrainConfig
from .data import build_records, line_context, validate_data_root
from .sft import (
    _build_lora_model,
    _collate,
    _cuda_dtype,
    _encode_example,
    _label,
)

__all__ = ["run_sft_custom"]


class _LazyRecords:
    """Encode one record per ``__getitem__`` so 25k images do not sit in RAM."""

    def __init__(self, records: list[dict[str, object]], processor: Any,
                 config: TrainConfig) -> None:
        self.records = records
        self.processor = processor
        self.config = config
        self.skipped_long = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any] | None:
        transform = None
        if self.config.scan_augment:
            # seed depends only on index+epoch-invariant seed, so replays match
            from qalam_ocr.train.scan_augment import scan_augment

            transform = partial(_scan_transform, seed=self.config.seed + index)
        elif self.config.augment:
            transform = partial(line_context, seed=self.config.seed + index)
        encoded = _encode_example(
            self.processor, self.records[index], self.config.max_seq_len,
            transform=transform)
        if encoded is None:
            self.skipped_long += 1
        return encoded


def _scan_transform(image, seed: int):
    """Adapter so scan_augment matches the (image) -> image transform contract."""
    from qalam_ocr.train.scan_augment import scan_augment

    augmented, _params = scan_augment(image, seed)
    return augmented


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - host dependent
        raise RuntimeError(
            "the custom loop needs torch; install `qalam-urdu-ocr[train]`"
        ) from exc
    return torch


def _move_batch(batch: dict[str, Any], device: Any, dtype: Any) -> dict[str, Any]:
    _require_torch()
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if not hasattr(value, "to"):
            moved[key] = value
        elif key == "pixel_values":
            moved[key] = value.to(device=device, dtype=dtype, non_blocking=True)
        elif value.dtype.is_floating_point:
            moved[key] = value.to(device=device, dtype=dtype, non_blocking=True)
        else:
            moved[key] = value.to(device=device, non_blocking=True)
    return moved


def _make_scaler(torch: Any, enabled: bool, init_scale: float = 4096.0):
    """fp16 scaler that adapts from a safe start instead of being locked.

    A scale of 16,384 overflowed and the run then pinned it at 1.0, which underflows
    small LoRA gradients silently. 4,096 with a 200-step growth interval lets the
    scale climb when the step is healthy and reports it either way.
    """
    kwargs = dict(enabled=enabled, init_scale=init_scale, growth_factor=2.0,
                  backoff_factor=0.5, growth_interval=200)
    try:
        return torch.amp.GradScaler("cuda", **kwargs)
    except (AttributeError, TypeError):  # torch < 2.3
        kwargs.pop("growth_interval", None)
        return torch.cuda.amp.GradScaler(**kwargs)


def _training_state(torch: Any, optimizer: Any, scheduler: Any, scaler: Any,
                    step: int, loss: float) -> dict[str, Any]:
    """Everything needed to continue training exactly where this left off.

    Adapter weights live in the PEFT files; this covers the state those files do
    not carry. ``_torch_save`` is a serialisation hook so callers never import
    torch just to save state.
    """
    state: dict[str, Any] = {
        "step": int(step),
        "loss": float(loss),
        "opt": optimizer.state_dict(),
        "sched": scheduler.state_dict(),
    }
    if scaler is not None and scaler.is_enabled():
        state["scaler"] = scaler.state_dict()
    state["_torch_save"] = torch.save
    return state


def _maybe_upload_hub(step: int, config: TrainConfig, snapshot: Path) -> None:
    """Mirror a checkpoint to a private Hub repo. Never raises.

    Carbon's point: a session killed at the cap or an ERROR wipes
    /kaggle/working, which is the whole run. The adapter is ~44 MB per checkpoint,
    so the weights go up versioned while the (larger) optimizer state overwrites a
    single `last/` path. Every failure here is a warning, never an exception - the
    upload must not be able to kill training.
    """
    repo = os.environ.get("QALAM_HF_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not repo or not token or not snapshot.exists():
        return
    every = int(os.environ.get("QALAM_HF_EVERY", "500") or 500)
    if every > 0 and step % every != 0:
        return
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("hub upload skipped: huggingface_hub not installed", flush=True)
        return
    try:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo, private=True, exist_ok=True, repo_type="model")
        api.upload_folder(
            folder_path=str(snapshot), path_in_repo=f"step-{step:06d}",
            repo_id=repo, ignore_patterns=["train_state.pt"])
        state_file = snapshot / "train_state.pt"
        if state_file.exists():
            api.upload_file(path_or_fileobj=str(state_file),
                            path_in_repo="last/train_state.pt", repo_id=repo)
        print(f"hub checkpoint uploaded: step {step} -> {repo}", flush=True)
    except Exception as exc:  # noqa: BLE001 - never fail training over a backup
        print(f"!! hub upload failed at step {step}: {type(exc).__name__}: {exc}",
              flush=True)


def _save_adapter(model: Any, processor: Any, config: TrainConfig,
                  step: int, loss: float, state: dict[str, Any] | None = None) -> None:
    output = Path(config.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output))
    processor.save_pretrained(str(output))
    (output / "train_config.json").write_text(
        json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    (output / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "loss": loss, "loop": "custom"},
                   indent=2) + "\n", encoding="utf-8")
    # Carbon: adapter-only saves lose AdamW moments, the GradScaler scale and the
    # step counter, so a hard stop forces a fresh optimizer (which re-peaks the
    # LR and discards momentum). train_state.pt restores all of it.
    if state is not None:
        torch_save = state.pop("_torch_save", None)
        if torch_save is not None:
            torch_save(state, output / "train_state.pt")
    # Keep immutable per-step copies. The canonical adapter above is rewritten
    # in place, so a session killed mid-write leaves it truncated; a step-
    # suffixed directory is always a complete adapter.
    if step > 0 and config.save_steps > 0:
        import shutil
        snapshot = output / "checkpoints" / f"step-{step:06d}"
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors",
                     "adapter_model.bin", "trainer_state.json", "train_state.pt"):
            source = output / name
            if source.exists():
                shutil.copy2(source, snapshot / name)
        _maybe_upload_hub(step, config, snapshot)
        # Carbon's disk trap: keep only the newest two state files.
        states = sorted((output / "checkpoints").glob("step-*/train_state.pt"))
        for stale in states[:-2]:
            try:
                stale.unlink()
            except OSError:
                pass


def run_sft_custom(config: TrainConfig, data_root: str | Path) -> dict[str, Any]:
    """Train a LoRA adapter with a plain PyTorch loop and save it to ``output_dir``."""
    torch = _require_torch()
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    root = validate_data_root(data_root)
    train_records = build_records(
        root, "train", limit=config.limit, max_chars=config.max_chars,
        real_repeat=config.real_repeat)
    if not train_records:
        raise ValueError(f"no usable training records under {root}")
    val_records = build_records(
        root, "val", limit=config.limit, max_chars=config.max_chars)

    ratio = float(getattr(config, "synthetic_ratio", 0.0) or 0.0)
    if ratio > 0 and train_records:
        gold = [r for r in train_records if r.get("source") != "synthetic"]
        synth = [r for r in train_records if r.get("source") == "synthetic"]
        if gold and synth:
            want = int(len(gold) * ratio / (1.0 - ratio))
            if want < len(synth):
                import random as _random

                synth = _random.Random(config.seed).sample(synth, want)
            train_records = gold + synth
            print(f"mixed data: {len(gold)} gold + {len(synth)} synthetic "
                  f"({100*len(synth)/len(train_records):.0f}% synthetic)", flush=True)
        elif not gold or not synth:
            print(f"!! synthetic_ratio={ratio} but gold={len(gold)} "
                  f"synthetic={len(synth)}; using the data as found", flush=True)

    torch.manual_seed(config.seed)
    model, processor = _build_lora_model(config)
    dtype, use_bf16, use_fp16 = _cuda_dtype(config, torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if pad_token_id is None:
        pad_token_id = 0

    dataset = _LazyRecords(train_records, processor, config)
    val_dataset = _LazyRecords(val_records, processor, config)

    def collator(features: list[dict[str, Any] | None]) -> dict[str, Any] | None:
        usable = [feature for feature in features if feature is not None]
        if not usable:
            return None
        return _collate(usable, int(pad_token_id), torch)

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
        drop_last=False,
    )

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_kwargs: dict[str, Any] = {
        "lr": config.lr, "betas": (0.9, 0.95), "eps": 1e-6,
        "weight_decay": 0.01,
    }
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    def _make_optimizer(params_or_groups):
        try:
            return torch.optim.AdamW(params_or_groups, **optimizer_kwargs)
        except (TypeError, RuntimeError, IndexError):
            optimizer_kwargs.pop("fused", None)
            return torch.optim.AdamW(params_or_groups, **optimizer_kwargs)

    plr = float(getattr(config, "projector_lr", 0.0) or 0.0)
    proj = ([p for n, p in model.named_parameters()
             if p.requires_grad and "projector" in n.lower()] if plr > 0 else [])
    if proj:
        # The vision projector sits closest to the pixels, so it moves more slowly
        # than the language adapters (5e-5 adapters, 2e-5 projector).
        others = [p for n, p in model.named_parameters()
                  if p.requires_grad and "projector" not in n.lower()]
        optimizer_kwargs.pop("lr", None)
        optimizer = _make_optimizer([{"params": others, "lr": float(config.lr)},
                                     {"params": proj, "lr": plr}])
        print(f"optimizer groups: projector {len(proj)} @ {plr}, "
              f"other {len(others)} @ {config.lr}", flush=True)
    else:
        optimizer = _make_optimizer(trainable)

    micro_per_epoch = math.ceil(len(dataset) / max(1, config.batch_size))
    total_micro = max(1, int(micro_per_epoch * config.epochs))
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / max(1, config.grad_accum)))
    # On a resumed stage the cosine horizon must stay the ORIGINAL total, else the
    # schedule would re-warm to peak LR and decay to zero a second time.
    horizon = int(config.total_steps) if int(config.total_steps) > 0 else (
        int(config.max_steps) if config.max_steps > 0 else
        max(1, int(math.ceil(steps_per_epoch * config.epochs))))
    total_steps = horizon
    configured_warmup = int(getattr(config, "warmup_steps", 0) or 0)
    warmup = configured_warmup if configured_warmup > 0 else max(1, int(total_steps * 0.03))
    if configured_warmup > 0:
        print(f"warmup: {warmup} steps (explicit)", flush=True)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    scaler = _make_scaler(
        torch, use_fp16 and device.type == "cuda",
        init_scale=float(config.scaler_init_scale))
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16

    # ---- full-state resume (Carbon) -----------------------------------
    resumed_step = 0
    if config.resume_state:
        state_path = Path(config.resume_state).expanduser()
        if not state_path.exists():
            raise FileNotFoundError(f"resume_state not found: {state_path}")
        state = torch.load(str(state_path), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["opt"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        resumed_step = int(state.get("step", 0))
        # Walk the schedule to the resumed position without replaying updates:
        # last_epoch drives both the warmup and cosine terms.
        try:
            scheduler.last_epoch = resumed_step - 1
        except AttributeError:
            pass
        if "sched" in state:
            try:
                scheduler.load_state_dict(state["sched"])
                scheduler.last_epoch = resumed_step - 1
            except (KeyError, ValueError):
                pass
        print(f"resumed training state from {state_path}: step {resumed_step}, "
              f"scaler {scaler.state_dict().get('scale') if scaler.is_enabled() else 'off'}",
              flush=True)

    log_path = Path(config.output_dir).expanduser() / "train-log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    global_step = resumed_step
    skipped_micro = 0
    skipped_scaler_steps = 0
    # Skip the samples this stage already consumed: batch_size x grad_accum per
    # completed step. The loader is seeded, so the order is reproducible.
    skip_target = resumed_step * int(config.batch_size) * int(config.grad_accum)
    micro_seen = 0
    accumulated = 0
    loss_sum = 0.0
    loss_count = 0
    window_losses: list[float] = []
    running_loss = 0.0
    running_count = 0
    stop = False
    epochs = max(1, int(math.ceil(config.epochs)))

    try:
        for epoch in range(epochs):
            for batch in loader:
                if batch is None:
                    continue
                if skipped_micro < skip_target:
                    skipped_micro += max(1, len(batch.get("input_ids", [1])))
                    continue
                batch = _move_batch(batch, device, dtype)
                labels = batch.pop("labels", None)
                if labels is None:
                    raise RuntimeError("batch has no labels")
                shift_mask = labels[:, 1:] != -100
                keep_mask = F.pad(shift_mask, (0, 1), value=False)
                targets = labels[:, 1:][shift_mask]
                if targets.numel() == 0:
                    # Carbon: zero supervised targets yields 0/0 = NaN, and the
                    # GradScaler reports it as a gradient overflow. Never train
                    # through that silently.
                    print("!! batch with zero supervised tokens; skipping", flush=True)
                    continue
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=(use_fp16 or use_bf16) and device.type == "cuda",
                ):
                    # The tied lm_head has a 248k vocabulary. Projecting every
                    # prompt/pad/vision token costs ~3 GiB at batch 4, so slice
                    # to supervised positions before the head.
                    try:
                        outputs = model(
                            **batch, use_cache=False, logits_to_keep=keep_mask)
                        logits = outputs.logits.reshape(-1, outputs.logits.shape[-1])
                        loss = F.cross_entropy(logits.float(), targets.reshape(-1))
                    except (TypeError, RuntimeError, IndexError):
                        # Older transformers / non-Qwen models: let the model
                        # compute its own shifted loss.
                        batch["labels"] = labels
                        outputs = model(**batch, use_cache=False)
                        loss = outputs.loss
                if loss is None:
                    raise RuntimeError("model returned no loss; check labels and the batch keys")
                finite_loss = torch.isfinite(loss)
                if not bool(finite_loss):
                    raise RuntimeError(
                        "non-finite training loss before backward: "
                        f"{float(loss.detach().float().item()):.6g}")
                scaled = loss / max(1, config.grad_accum)
                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

                accumulated += 1
                micro_seen += 1
                value = float(loss.detach().float().item())
                running_loss += value
                running_count += 1

                if accumulated >= config.grad_accum:
                    window_losses.append(running_loss / max(1, running_count))
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable, float(getattr(config, "grad_clip", 1.0)))
                    # Fable's trap 8: fp16 NaNs can silently zero the adapter, so
                    # a finite loss is not enough - the gradient must be alive.
                    grad_norm_value = float(grad_norm.detach().float().item()) \
                        if hasattr(grad_norm, "detach") else float(grad_norm)
                    if not math.isfinite(grad_norm_value):
                        raise RuntimeError(
                            f"non-finite gradient norm at step {global_step + 1}: "
                            f"{grad_norm_value}")
                    if config.log_steps and grad_norm_value == 0.0 and global_step >= 1:
                        print("!! zero gradient norm: the adapter is not learning",
                              flush=True)
                    if scaler.is_enabled():
                        before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() < before:
                            skipped_scaler_steps += 1
                        # Carbon: a collapsing scale in the first 50 steps means the
                        # fp16 path is not viable - fail loudly instead of training
                        # through underflowed gradients for hours.
                        if global_step < 50 and scaler.get_scale() < 128:
                            raise RuntimeError(
                                f"fp16 GradScaler collapsed to {scaler.get_scale()} "
                                f"at step {global_step}; use QALAM_PRECISION=fp32")
                        if global_step < 50 and skipped_scaler_steps > 5:
                            raise RuntimeError(
                                f"fp16 skipped {skipped_scaler_steps} steps in the "
                                f"first 50; use QALAM_PRECISION=fp32")
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                    accumulated = 0
                    loss_sum += running_loss / max(1, running_count)
                    loss_count += 1
                    running_loss = 0.0
                    running_count = 0

                    if global_step % config.log_steps == 0:
                        if scaler.is_enabled():
                            print(f"  scaler {scaler.get_scale():.0f} "
                                  f"skips {skipped_scaler_steps}", flush=True)
                        # `loss` is the cumulative mean; `loss_window` is the mean
                        # over the last log_steps steps. Carbon's post-warmup
                        # divergence test needs the window - with only the
                        # cumulative mean, a rising loss inside an already-low
                        # average is invisible.
                        window = window_losses[-int(config.log_steps):]
                        record = {
                            "step": global_step,
                            "epoch": epoch,
                            "loss": round(loss_sum / max(1, loss_count), 5),
                            "loss_window": round(sum(window) / max(1, len(window)), 5),
                            "lr": round(scheduler.get_last_lr()[0], 8),
                            "grad_norm": round(grad_norm_value, 4),
                            "seconds": round(time.time() - started, 2),
                        }
                        print(json.dumps(record), flush=True)
                        log_handle.write(json.dumps(record) + "\n")
                        log_handle.flush()
                    if config.save_steps > 0 and global_step % config.save_steps == 0:
                        _save_adapter(
                            model, processor, config, global_step,
                            loss_sum / max(1, loss_count),
                            state=_training_state(torch, optimizer, scheduler,
                                                  scaler, global_step,
                                                  float(loss_sum / max(1, loss_count))))
                    if config.max_steps > 0 and global_step >= config.max_steps:
                        stop = True
                        break
                if micro_seen >= total_micro:
                    stop = True
                    break
            if stop:
                break
    finally:
        log_handle.close()

    if accumulated:
        # Flush a partial accumulation window so short runs still update weights.
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, float(getattr(config, "grad_clip", 1.0)))
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        global_step += 1

    final_loss = loss_sum / max(1, loss_count)
    _save_adapter(model, processor, config, global_step, final_loss,
                  state=_training_state(torch, optimizer, scheduler, scaler,
                                        global_step, final_loss))
    elapsed = time.time() - started
    return {
        "output_dir": str(Path(config.output_dir).expanduser()),
        "loop": "custom",
        "train_records": len(train_records),
        "val_records": len(val_records),
        "skipped_long": int(dataset.skipped_long),
        "global_step": global_step,
        "training_loss": round(final_loss, 6),
        "seconds": round(elapsed, 2),
        "steps_per_second": round(global_step / elapsed, 4) if elapsed else 0.0,
        "device": str(device),
        "dtype": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
        "mean_chars": round(
            sum(len(_label(record)) for record in train_records)
            / len(train_records), 2),
        "val_dataset_size": len(val_dataset),
        "peak_vram_gb": round(
            torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if device.type == "cuda" else 0.0,
    }
