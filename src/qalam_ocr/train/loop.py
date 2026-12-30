"""Minimal PyTorch SFT loop for Qwen3.5 LoRA.

The HF ``Trainer`` was the source of most Phase-4 failures on Kaggle: version-
dependent ``TrainingArguments`` keys, collator shape assumptions and opaque OOMs.
This loop keeps only what SFT needs -- one forward, one backward, gradient
accumulation, cosine schedule, clipping, checkpointing -- and passes the
processor's entire batch to ``model(**batch)``. It is intentionally dependency
light and does not hide a bad batch shape behind a Trainer callback.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Any

from .config import TrainConfig
from .data import build_inventory_records, line_context
from .sft import (
    _build_lora_model,
    _collate,
    _cuda_dtype,
    _encode_example,
    _grant_config,
    _grant_image_loader,
    _label,
    _require_grant,
)

__all__ = ["run_sft_custom"]


class _LazyRecords:
    """Encode one record per ``__getitem__`` so 25k images do not sit in RAM."""

    def __init__(self, records: list[dict[str, object]], processor: Any,
                 config: TrainConfig, image_loader=None) -> None:
        self.records = records
        self.processor = processor
        self.config = config
        self.image_loader = image_loader
        self.skipped_long = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any] | None:
        transform = None
        if self.config.scan_augment:
            # seed depends only on index+epoch-invariant seed, so replays match
            transform = partial(_scan_transform, seed=self.config.seed + index)
        elif self.config.augment:
            transform = partial(line_context, seed=self.config.seed + index)
        encoded = _encode_example(
            self.processor, self.records[index], self.config.max_seq_len,
            transform=transform, image_loader=self.image_loader)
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


def _validate_resume_adapter_weights(
    model: Any, weights: dict[str, Any]
) -> dict[str, Any]:
    """Validate exact current-config LoRA keys/shapes before state mutation."""
    expected = {
        name.replace('.default.', '.'): value
        for name, value in model.state_dict().items()
        if 'lora_' in name
    }
    if set(weights) != set(expected):
        raise ValueError('safe resume adapter keys do not match the model')
    for name, weight in weights.items():
        if tuple(weight.shape) != tuple(expected[name].shape):
            raise ValueError('safe resume adapter shapes do not match the model')
    return expected


def _save_adapter(
    model: Any,
    processor: Any,
    config: TrainConfig,
    step: int,
    loss: float,
    *,
    base_tree_sha256: str,
    parent_run_id: str,
) -> None:
    output = Path(config.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output))
    processor.save_pretrained(str(output))
    (output / "train_config.json").write_text(
        json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    (output / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "loss": loss, "loop": "custom"},
                   indent=2) + "\n", encoding="utf-8")
    import shutil

    weights = output / "weights.safetensors"
    shutil.copyfile(output / "adapter_model.safetensors", weights)
    metadata = {
        "schema_version": "qalam-safe-resume/1",
        "step": int(step),
        "parent_run_id": parent_run_id,
        "base_tree_sha256": base_tree_sha256,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    (output / "resume.json").write_bytes(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    # Keep immutable per-step copies. The canonical adapter above is rewritten
    # in place, so a session killed mid-write leaves it truncated; a step-
    # suffixed directory is always a complete adapter.
    if step > 0 and config.save_steps > 0:
        import shutil
        snapshot = output / "checkpoints" / f"step-{step:06d}"
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in ("weights.safetensors", "resume.json"):
            source = output / name
            if source.exists():
                shutil.copy2(source, snapshot / name)
        # Offline guarded runs never upload checkpoints.


def run_sft_custom(
    config: TrainConfig,
    data_root: str | Path,
    *,
    grant: object = None,
    _execution_started: object = None,
) -> dict[str, Any]:
    """Train only from a signed one-shot grant and frozen inventory."""
    grant = _require_grant(grant)
    from .sft import _EXECUTION, _begin_grant_execution

    grant = _begin_grant_execution(
        grant,
        stage='sft',
        loop='custom',
        config=config,
        data_root=data_root,
        started=_execution_started,
    )
    config = _grant_config(grant)
    torch = _require_torch()
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    train_records = build_inventory_records(
        grant.context, "train", limit=config.limit, max_chars=config.max_chars,
        real_repeat=config.real_repeat)
    if not train_records:
        raise ValueError("no usable bound training records")
    val_records = build_inventory_records(
        grant.context, "val", limit=config.limit, max_chars=config.max_chars)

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
    model, processor = _build_lora_model(config, grant, _execution_started=_EXECUTION)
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

    image_loader = _grant_image_loader(grant)
    dataset = _LazyRecords(train_records, processor, config, image_loader)
    val_dataset = _LazyRecords(val_records, processor, config, image_loader)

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

    # ---- signed safe checkpoint resume: weights + JSON only -----------------
    resumed_step = 0
    if grant.safe_resume is not None:
        from qalam_train_guard.safe_loader import _load_offline_resume

        def _safe_weights(path: str, metadata: dict[str, Any]):
            from safetensors.torch import load_file

            return load_file(path, device='cpu'), metadata

        weights, metadata = _load_offline_resume(
            grant.safe_resume.path,
            grant.safe_resume.tree_sha256,
            grant.environment,
            _safe_weights,
            expected_base_tree_sha256=grant.model.tree_sha256,
        )
        step = metadata.get('step')
        if type(step) is not int or step < 0:
            raise ValueError('safe resume step must be a nonnegative integer')
        _validate_resume_adapter_weights(model, weights)
        from peft.utils import set_peft_model_state_dict

        result = set_peft_model_state_dict(model, weights)
        if result.unexpected_keys:
            raise ValueError('safe resume adapter keys do not match the model')
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.dtype != torch.float32:
                parameter.data = parameter.data.float()
        resumed_step = step
        if resumed_step > 0:
            scheduler.step(resumed_step)
        # Safe resume deliberately starts a fresh optimizer/scaler: no optimizer
        # moments or RNG pickle state is restored or claimed.
        print(f"safe checkpoint resume: step {resumed_step}; fresh optimizer", flush=True)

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
                            model,
                            processor,
                            config,
                            global_step,
                            loss_sum / max(1, loss_count),
                            base_tree_sha256=grant.model.tree_sha256,
                            parent_run_id=grant.authorization.run_id,
                        )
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
    _save_adapter(
        model,
        processor,
        config,
        global_step,
        final_loss,
        base_tree_sha256=grant.model.tree_sha256,
        parent_run_id=grant.authorization.run_id,
    )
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
