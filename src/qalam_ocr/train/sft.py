"""Supervised fine-tuning (LoRA) for the Urdu OCR model.

The training stack (torch, transformers, peft, accelerate) is imported *inside*
the functions below. That keeps ``import qalam_ocr.train`` and the CLI's ``check``
mode usable on a machine with none of them installed, which matters because data
QA should never require a GPU stack.

Design notes
------------
* **Prompt tokens are masked.** Only the assistant transcription contributes to the
  loss. The assistant span is located by finding the last ``<|im_start|>assistant``
  marker in the tokenized conversation, which is independent of how many image
  placeholder tokens the processor inserted.
* **Long examples are dropped, not truncated.** A truncated transcription teaches
  the model to stop mid-line (the worst OCR failure), so an example that exceeds
  ``max_seq_len`` is skipped and counted in the returned summary.
* **LoRA on attention + MLP projections**, base weights frozen, so a run fits a
  single 24 GB card and the adapter is a few MB.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

from ..preprocess.upscale import ensure_min_line_height
from .config import TrainConfig
from .data import (
    build_inventory_records,
    build_records,
    dataset_stats,
    line_context,
    validate_data_root,
)

__all__ = [
    "run_sft",
    "run_dry",
    "load_model_and_processor",
    "require_train_deps",
    "PROMPT_MARKER",
    "LORA_TARGET_MODULES",
]

PROMPT_MARKER = "<|im_start|>assistant\n"

from qalam_ocr.engine.backend import (  # noqa: E402
    SERVE_MAX_PIXELS,
    SERVE_MIN_PIXELS,
)

# Training crops can be 2000+ px wide; the vision encoder then allocates more
# activation memory than a 16 GB T4 has. Inference crops are <= ~1000 px, so
# capping training images also matches serving resolution.
# The old caps (1024x256) shrank line crops to ~96k px while serving fed the same
# crops through min_pixels=200,704, so training saw roughly half the visual tokens
# that inference did. Every SFT run regressed at the gate and no vision-freeze or
# data-mix change helped. Training now uses the SERVING pixel budget verbatim.
# 512 visual tokens (one token per 32x32 px) keeps an image inside max_seq_len with
# room for the prompt and the transcription. Using the 1,003,520 px serving maximum
# here would ask for ~980 tokens, and a 768-token sequence cap would then truncate
# image tokens mid-line - a silent train/serve mismatch.
MAX_IMAGE_PIXELS = 512 * 1024
TRAIN_IMAGE_MIN_HEIGHT = 96
# Qwen3.5 is 3:1 linear-attention:full-attention. Targeting only q/k/v/o
# would leave the 18 Gated DeltaNet layers — most of the network — frozen.
LORA_TARGET_MODULES = (
    # text: full attention + SwiGLU MLPs
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    # text: Gated DeltaNet projections. The scalar recurrence gates
    # (in_proj_a/in_proj_b) are deliberately excluded: their output width is
    # 16 and an r=16 adapter is full-rank there, which destabilises the decay.
    "in_proj_qkv", "in_proj_z", "out_proj",
    # vision blocks + merger (trainable only when freeze_vision=False).
    # Vision ATTENTION projections only - qkv and the attention output proj.
    # Fable's round-2 plan drops the vision MLPs (linear_fc1/fc2): the ViT's
    # glyph features are already good, and adapting its MLP mostly memorises
    # font rendering while costing capacity and VRAM.
    "qkv", "proj",
)
TRAIN_EXTRA = "pip install 'qalam-urdu-ocr[train]'"


# --------------------------------------------------------------------------
# Dependency boundary
# --------------------------------------------------------------------------

class _Deps:
    """Lazily imported training stack (a tiny attribute bag, no torch at import)."""

    def __init__(self, torch, transformers, peft, AutoProcessor, TrainingArguments,
                 LoraConfig, get_peft_model, Trainer, PeftModel) -> None:
        self.torch = torch
        self.transformers = transformers
        self.peft = peft
        self.AutoProcessor = AutoProcessor
        self.TrainingArguments = TrainingArguments
        self.LoraConfig = LoraConfig
        self.get_peft_model = get_peft_model
        self.Trainer = Trainer
        self.PeftModel = PeftModel


def require_train_deps() -> _Deps:
    """Import torch/transformers/peft or raise one actionable error."""
    try:
        import peft
        import torch
        import transformers
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoProcessor, Trainer, TrainingArguments
    except ImportError as exc:  # pragma: no cover - depends on host
        raise RuntimeError(
            "SFT needs torch, transformers, peft and accelerate; install them with "
            f"`{TRAIN_EXTRA}` (or `pip install torch transformers peft accelerate`). "
            f"(import error: {exc})"
        ) from exc
    return _Deps(
        torch=torch,
        transformers=transformers,
        peft=peft,
        AutoProcessor=AutoProcessor,
        TrainingArguments=TrainingArguments,
        LoraConfig=LoraConfig,
        get_peft_model=get_peft_model,
        Trainer=Trainer,
        PeftModel=PeftModel,
    )


def _auto_model_class(transformers) -> type:
    """Pick the newest available image-text auto class (name changed twice)."""
    for candidate in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        factory = getattr(transformers, candidate, None)
        if factory is not None:
            return factory
    raise RuntimeError(
        "installed transformers has no image-text auto class; upgrade with "
        "`pip install -U 'transformers>=4.49'`"
    )


# --------------------------------------------------------------------------
# Model / processor
# --------------------------------------------------------------------------

_EXECUTION = object()


def _require_grant(grant: object):
    from qalam_train_guard.runtime import validate_grant

    return validate_grant(grant)


def _begin_grant_execution(
    grant: object,
    *,
    stage: str,
    loop: str,
    config: TrainConfig,
    data_root: str | Path,
    started: object,
) -> object:
    grant = _require_grant(grant)
    from qalam_train_guard.runtime import (
        claim_grant_execution,
        validate_frozen_grant_config,
    )

    if started is not _EXECUTION:
        claim_grant_execution(
            grant,
            stage=stage,
            loop=loop,
            config=config.to_dict(),
            data_root=str(data_root),
        )
    else:
        validate_frozen_grant_config(grant, config.to_dict())
    return grant


def _grant_config(grant: object) -> TrainConfig:
    grant = _require_grant(grant)
    from qalam_train_guard.effective_config import parse_effective_config

    artifact = parse_effective_config(grant.effective_config_bytes)
    return TrainConfig.from_dict(artifact['config'])


class _GrantImageLoader:
    """Picklable per-worker same-byte decoder; raw FD readers never cross spawn."""

    def __init__(self, index: object) -> None:
        self.index = index
        self.reader = None
        self.pid = None

    def __getstate__(self) -> dict[str, object]:
        return {'index': self.index}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.index = state['index']
        self.reader = None
        self.pid = None

    def __call__(self, record: dict[str, object]):
        import os

        from qalam_train_guard.image_reader import VerifiedImageReader

        if self.reader is None or self.pid != os.getpid():
            self.reader = VerifiedImageReader(self.index)
            self.pid = os.getpid()
        return self.reader.decode_verified(record['_inventory_record'])


def _grant_image_loader(grant: object) -> _GrantImageLoader:
    grant = _require_grant(grant)
    return _GrantImageLoader(grant.image_index)


def _cuda_dtype(config: TrainConfig, torch) -> tuple[Any, bool, bool]:
    """Pick the training dtype and report ``(dtype, use_bf16, use_fp16)``.

    T4 (sm_75) has no bf16, so fp16 is the safe GPU default; CPU stays fp32. The
    distinction matters: loading a 2B VLM in fp32 on a 16 GB T4 is what turns a
    fine-tune into an OOM instead of a slow epoch.
    """
    override = str(getattr(config, "precision", "auto")).lower()
    if override == "fp32":
        return torch.float32, False, False
    use_bf16 = bool(config.bf16) and torch.cuda.is_available() and \
        torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    if use_bf16:
        return torch.bfloat16, True, False
    if use_fp16:
        return torch.float16, False, True
    return torch.float32, False, False


def load_model_and_processor(
    config: TrainConfig,
    grant: object = None,
    _execution_started: object = None,
) -> tuple[Any, Any]:
    """Load only the grant's verified local tree, after one-shot consume."""
    grant = _require_grant(grant)
    artifact = _grant_config(grant)
    grant = _begin_grant_execution(
        grant,
        stage=grant.authorization.stage,
        loop=artifact.loop,
        config=config,
        data_root=grant.request_data_root,
        started=_execution_started,
    )
    if config.resume_from is not None:
        from qalam_train_guard.runtime import RuntimeGateError

        raise RuntimeGateError('runtime_legacy_resume_forbidden')
    from qalam_train_guard import safe_loader

    deps = require_train_deps()
    torch = deps.torch
    dtype, _use_bf16, _use_fp16 = _cuda_dtype(config, torch)
    processor_kwargs: dict[str, Any] = serving_processor_kwargs(config.model_id)

    def _processor(path: str, **safe: Any) -> Any:
        safe.pop('use_safetensors', None)
        try:
            return deps.AutoProcessor.from_pretrained(path, **safe, **processor_kwargs)
        except TypeError:
            return deps.AutoProcessor.from_pretrained(path, **safe)

    processor = safe_loader._load_offline_model(
        grant.context, grant.environment, grant.model.path, _processor
    )
    _size = getattr(getattr(processor, "image_processor", None), "size", None)
    print(f"processor pixel budget: {_size} "
          f"(serving expects {SERVE_MIN_PIXELS}-{SERVE_MAX_PIXELS})", flush=True)
    model_class = _auto_model_class(deps.transformers)
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }

    def _model(path: str, **safe: Any) -> Any:
        try:
            return model_class.from_pretrained(path, **safe, **kwargs)
        except TypeError:  # transformers < 4.56 only knows torch_dtype
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = dtype
            return model_class.from_pretrained(path, **safe, **kwargs)

    model = safe_loader._load_offline_model(
        grant.context, grant.environment, grant.model.path, _model
    )
    if config.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    return model, processor


def _lora_rank_maps(config: TrainConfig) -> tuple[dict[str, int], dict[str, int]]:
    """PEFT rank/alpha patterns for the r64-LLM + r16-vision split.

    Vision modules are matched by substring (``qkv``/``attn.proj``/
    ``linear_fc`` only appear under the vision tower/merger, never in
    ``q_proj``/``k_proj`` spellings), so the patterns stay safe across
    transformers versions without hard-coding full layer names.
    """
    llm_r = int(config.lora_r_llm) if config.lora_r_llm is not None else int(config.lora_r)
    vision_r = int(config.lora_r_vision) if config.lora_r_vision is not None else int(config.lora_r)
    ratio = max(1, int(config.lora_alpha) // max(1, int(config.lora_r)))
    vision_keys = ("qkv", "attn.proj")
    rank_pattern = {key: vision_r for key in vision_keys}
    alpha_pattern = {key: vision_r * ratio for key in vision_keys}
    if llm_r == vision_r:
        return {}, {}
    return rank_pattern, alpha_pattern


def _build_lora_model(config: TrainConfig, grant: object = None, _execution_started: object = None):
    grant = _require_grant(grant)
    if config.resume_from is not None:
        from qalam_train_guard.runtime import RuntimeGateError

        raise RuntimeGateError('runtime_legacy_resume_forbidden')
    deps = require_train_deps()
    model, processor = load_model_and_processor(config, grant, _execution_started)
    llm_r = int(config.lora_r_llm) if config.lora_r_llm is not None else int(config.lora_r)
    rank_pattern, alpha_pattern = _lora_rank_maps(config)
    kwargs: dict[str, Any] = {
        "r": llm_r,
        "lora_alpha": int(config.lora_alpha),
        "lora_dropout": config.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": (["q_proj", "k_proj", "v_proj", "o_proj", "proj"]
                           if str(getattr(config, "lora_scope", "all")) == "full_attn"
                           else list(LORA_TARGET_MODULES)),
    }
    if rank_pattern:
        kwargs["rank_pattern"] = rank_pattern
        kwargs["alpha_pattern"] = alpha_pattern
    lora_config = deps.LoraConfig(**kwargs)
    try:
        model = deps.get_peft_model(
            model, lora_config, autocast_adapter_dtype=True)
    except TypeError:  # older peft
        model = deps.get_peft_model(model, lora_config)
    if config.gradient_checkpointing:
        # Frozen base + checkpointing otherwise raises "element 0 of tensors
        # does not require grad" on the first backward.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False
    if config.freeze_vision:
        # The vision tower is already a strong feature extractor; adapting it on
        # 3k line crops mostly memorises synthetic fonts. Keep it frozen and let
        # LoRA adapt the language stack, which is where OCR decoding lives.
        frozen = 0
        for name, parameter in model.named_parameters():
            lowered = name.lower()
            if any(tag in lowered for tag in
                   ("visual", "vision", "image_encoder", "patch_embed")):
                if parameter.requires_grad:
                    parameter.requires_grad = False
                    frozen += 1
        if frozen:
            print(f"froze {frozen} vision parameter tensors")
    # Adam + fp16 autocast needs fp32 master weights; fp16 LoRA weights either
    # fail GradScaler's unscale or round epsilon to zero (NaN).
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for parameter in trainable:
        if parameter.dtype != deps.torch.float32:
            parameter.data = parameter.data.float()
    print(f"trainable tensors: {len(trainable)}; all fp32")
    # Audit rather than trust the pattern: a target-name regex can silently match
    # vision or merger modules, which is exactly the failure mode under test.
    vision_like = [name for name, parameter in model.named_parameters()
                   if parameter.requires_grad
                   and any(tag in name.lower() for tag in
                           ("visual", "vision", "image_encoder", "patch_embed"))]
    print(f"trainable vision-named tensors: {len(vision_like)}"
          + (f" (first: {vision_like[0]})" if vision_like else ""))
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model, processor


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------

def _marker_ids(tokenizer) -> list[int]:
    """Token ids of the assistant header, used to find where the label starts."""
    ids = tokenizer(PROMPT_MARKER, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(
            f"tokenizer for this model does not encode {PROMPT_MARKER!r}; cannot mask "
            "prompt tokens for supervised fine-tuning"
        )
    return list(ids)


def _last_subsequence(haystack: list[int], needle: list[int]) -> int | None:
    """End index (exclusive) of the last occurrence of *needle*, or ``None``."""
    size = len(needle)
    if size == 0 or size > len(haystack):
        return None
    for start in range(len(haystack) - size, -1, -1):
        if haystack[start:start + size] == needle:
            return start + size
    return None


def _template_messages(record: dict[str, object]) -> list[dict[str, object]]:
    """Rewrite a record's messages so the chat template emits an image token.

    ``build_records`` keeps the user turn as a plain prompt string (the same shape
    the inference backend receives). Vision processors reject an image that has no
    placeholder in the text, so the image part is added here, at tokenization time.
    """
    user, assistant = record["messages"]  # type: ignore[index]
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user["content"]},
            ],
        },
        {"role": "assistant", "content": assistant["content"]},
    ]


def serving_processor_kwargs(model_id: str) -> dict[str, Any]:
    """Processor kwargs that make training match serving pixel-for-pixel.

    Serving builds its processor with ``min_pixels=SERVE_MIN_PIXELS`` and
    ``max_pixels=SERVE_MAX_PIXELS``; training used to pass a much smaller budget
    (16,384/131,072), so the same crop produced ~94 visual tokens in training and
    ~196 at inference. Returns the serving budget for Qwen3.5, ``{}`` otherwise.
    """
    if "qwen3.5" in str(model_id).lower():
        return {"size": {"shortest_edge": SERVE_MIN_PIXELS,
                         "longest_edge": SERVE_MAX_PIXELS}}
    return {}


def _limit_image_size(image):
    """Cap a training crop at the SERVING pixel budget, never below it.

    The old height/width caps could shrink a crop under the processor's minimum,
    which then upscaled it - a different image than the one serving would build.
    """
    from PIL import Image

    area = image.width * image.height
    if area <= MAX_IMAGE_PIXELS:
        return image
    scale = (MAX_IMAGE_PIXELS / area) ** 0.5
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.LANCZOS)


def _encode_example(
    processor, record: dict[str, object], max_seq_len: int,
    transform=None,
    image_loader=None,
) -> dict[str, Any] | None:
    """Tokenize one chat record; ``None`` when it is too long to train on."""
    if image_loader is None:
        from PIL import Image

        image = Image.open(str(record["images"][0])).convert("RGB")
    else:
        image = image_loader(record).convert("RGB")
    if transform is not None:
        image = transform(image)
    # Mined Qaari lines are only ~15-20 px tall. A 96 px training height gives
    # the ViT enough rows for Nastaliq's descenders without the cost of a
    # 256 px page crop.
    image, _ = ensure_min_line_height(
        image, min_line_height=TRAIN_IMAGE_MIN_HEIGHT, max_factor=4.0)
    image = _limit_image_size(image)
    messages = _template_messages(record)
    try:
        text = processor.apply_chat_template(
            messages, tokenize=False, enable_thinking=False)
    except TypeError:
        text = processor.apply_chat_template(messages, tokenize=False)
    # References never contain double spaces (0 of 4000 sampled) while 6% of gold
    # labels do, so collapse runs of spaces before tokenising the target.
    inputs = processor(text=[" ".join(text.split())], images=[image],
                      return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    if input_ids.shape[0] > max_seq_len:
        return None

    labels = input_ids.clone()
    cut = _last_subsequence(input_ids.tolist(), _marker_ids(processor.tokenizer))
    if cut is None:
        raise ValueError(
            "could not locate the assistant header in the tokenized record; the "
            "processor's chat template does not match "
            f"{PROMPT_MARKER!r}. Set a compatible chat_template on the processor."
        )
    if cut >= input_ids.shape[0]:
        return None  # no label tokens left after the prompt
    labels[:cut] = -100

    example: dict[str, Any] = {"input_ids": input_ids, "labels": labels}
    for key, value in inputs.items():
        if key == "input_ids":
            continue
        if hasattr(value, "shape") and value.shape[0] == 1:
            example[key] = value[0]
    if "attention_mask" not in example:
        example["attention_mask"] = input_ids.new_ones(input_ids.shape)
    return example


def _collate(features: list[dict[str, Any]], pad_token_id: int, torch) -> dict[str, Any]:
    """Right-pad text tensors and concatenate vision tensors."""
    max_len = max(int(feature["input_ids"].shape[0]) for feature in features)
    batch: dict[str, Any] = {}
    for key in features[0]:
        values = [feature[key] for feature in features]
        if key in {"input_ids", "attention_mask", "labels", "mm_token_type_ids"}:
            # Qwen3.5's get_rope_index indexes mm_token_type_ids[batch, mask]; a
            # concatenated 1-D vector makes that a scalar (dimension 0) and
            # crashes the first forward. Pad it like the text tensors.
            if key == "labels":
                pad_value = -100
            elif key in {"mm_token_type_ids", "attention_mask"}:
                # BOTH of these are masks, so padding is 0. Padding
                # attention_mask with pad_token_id used to put e.g. 151643 in
                # the padded slots; transformers then builds the additive mask
                # as (1 - mask) * finfo(dtype).min, i.e. (1 - 151643) * -65504
                # = +9.9e9, which overflows fp16 to +inf and turns the first
                # softmax into NaN. That is why batch 1 (no padding) trained
                # fine and every batch > 1 died on the first forward with
                # "non-finite training loss before backward: nan".
                pad_value = 0
            else:
                pad_value = pad_token_id
            padded = torch.full(
                (len(values), max_len), pad_value, dtype=values[0].dtype)
            for row, value in enumerate(values):
                if value.dim() == 0:
                    value = value.unsqueeze(0)
                elif value.dim() > 1:
                    value = value.reshape(-1)
                padded[row, : value.shape[0]] = value
            batch[key] = padded
            continue
        if key in {"image_grid_thw", "video_grid_thw"}:
            # Qwen3.5 iterates this tensor and indexes grid_thw[0]; a flat [3B]
            # vector yields 0-dim scalars. Keep one row per image.
            batch[key] = torch.cat([value.reshape(-1, 3) for value in values], dim=0)
            continue
        try:
            batch[key] = torch.cat([value.unsqueeze(0) if value.dim() == 0 else value
                                    for value in values], dim=0)
        except RuntimeError:  # shapes differ (e.g. per-image patch counts)
            batch[key] = torch.stack(values)
    return batch


def _label(record: dict[str, object]) -> str:
    """Assistant transcription of a chat record (the supervised target)."""
    return str(record["messages"][1]["content"])  # type: ignore[index]


def _training_arguments(deps, config: TrainConfig, has_val: bool,
                        use_bf16: bool, use_fp16: bool):
    """Build TrainingArguments across transformers-version keyword changes.

    Kaggle images move faster than the field list: some builds reject
    ``warmup_ratio`` or ``data_seed`` outright. Filter to the installed
    signature instead of guessing, and fall back from ``warmup_ratio`` to a
    small fixed ``warmup_steps`` where that is the supported spelling.
    """
    import inspect

    signature = inspect.signature(deps.TrainingArguments.__init__)
    accepted = set(signature.parameters)
    if "save_strategy" not in accepted:
        raise ValueError("training backend does not support disabling checkpointing")
    common: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "num_train_epochs": float(config.epochs),
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.grad_accum,
        "learning_rate": float(config.lr),
        "lr_scheduler_type": "cosine",
        "max_steps": int(config.max_steps) if int(config.max_steps) > 0 else -1,
        "prediction_loss_only": True,
        "warmup_ratio": 0.05,
        "adam_epsilon": 1e-6,
        "max_grad_norm": 1.0,
        "logging_steps": 10,
        "save_strategy": "no",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": config.gradient_checkpointing,
        "remove_unused_columns": False,
        "report_to": [],
        "seed": config.seed,
        "data_seed": config.seed,
        "dataloader_num_workers": 0,
    }
    if "warmup_ratio" not in accepted and "warmup_steps" in accepted:
        common.pop("warmup_ratio", None)
        common["warmup_steps"] = 20
    # Always filter: a build may expose **kwargs yet still reject unknown keys
    # in its parent (the warmup_ratio failure observed on Kaggle).
    common = {key: value for key, value in common.items() if key in accepted}
    eval_key = "eval_strategy" if "eval_strategy" in accepted else "evaluation_strategy"
    return deps.TrainingArguments(
        **common, **{eval_key: "epoch" if has_val else "no"})


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

def run_sft(
    config: TrainConfig,
    data_root: str | Path,
    *,
    grant: object = None,
    _execution_started: object = None,
) -> dict[str, Any]:
    """Dispatch only after a signed one-shot runtime grant."""
    grant = _require_grant(grant)
    grant = _begin_grant_execution(
        grant,
        stage='sft',
        loop=config.loop,
        config=config,
        data_root=data_root,
        started=_execution_started,
    )
    config = _grant_config(grant)
    if config.loop == "custom":
        from .loop import run_sft_custom

        return run_sft_custom(config, data_root, grant=grant, _execution_started=_EXECUTION)
    return _run_trainer(config, data_root, grant=grant, _execution_started=_EXECUTION)


def _run_trainer(
    config: TrainConfig,
    data_root: str | Path,
    *,
    grant: object = None,
    _execution_started: object = None,
) -> dict[str, Any]:
    """Legacy Trainer path using only frozen config and inventory records."""
    grant = _require_grant(grant)
    if grant.safe_resume is not None:
        from qalam_train_guard.runtime import RuntimeGateError

        raise RuntimeGateError('runtime_resume_invalid')
    grant = _begin_grant_execution(
        grant,
        stage='sft',
        loop='trainer',
        config=config,
        data_root=data_root,
        started=_execution_started,
    )
    config = _grant_config(grant)
    if config.resume_from is not None:
        from qalam_train_guard.runtime import RuntimeGateError

        raise RuntimeGateError('runtime_legacy_resume_forbidden')
    deps = require_train_deps()
    torch = deps.torch
    train_records = build_inventory_records(
        grant.context, "train", limit=config.limit, max_chars=config.max_chars,
        real_repeat=config.real_repeat)
    if not train_records:
        raise ValueError("no usable bound training records")
    val_records = build_inventory_records(
        grant.context, "val", limit=config.limit, max_chars=config.max_chars)

    model, processor = _build_lora_model(config, grant, _execution_started=_EXECUTION)
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if pad_token_id is None:  # last resort: some chat templates pad with 0
        pad_token_id = 0

    image_loader = _grant_image_loader(grant)
    examples: list[dict[str, Any]] = []
    skipped_long = 0
    for index, record in enumerate(train_records):
        transform = None
        if config.scan_augment:
            from qalam_ocr.train.scan_augment import scan_augment as _scan

            transform = partial(
                lambda image, seed: _scan(image, seed)[0], seed=config.seed + index)
        elif config.augment:
            transform = partial(line_context, seed=config.seed + index)
        encoded = _encode_example(
            processor, record, config.max_seq_len, transform=transform,
            image_loader=image_loader)
        if encoded is None:
            skipped_long += 1
            continue
        examples.append(encoded)
    if not examples:
        raise ValueError(
            f"every training example exceeds max_seq_len={config.max_seq_len}; "
            "raise max_seq_len or lower max_chars"
        )

    val_examples: list[dict[str, Any]] = []
    for record in val_records:
        encoded = _encode_example(
            processor, record, config.max_seq_len, image_loader=image_loader)
        if encoded is not None:
            val_examples.append(encoded)

    class _RecordDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.items[index]

    def collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        return _collate(features, int(pad_token_id), torch)

    _dtype, use_bf16, use_fp16 = _cuda_dtype(config, torch)
    training_args = _training_arguments(
        deps, config, bool(val_examples), use_bf16, use_fp16)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": _RecordDataset(examples),
        "eval_dataset": _RecordDataset(val_examples) if val_examples else None,
        "data_collator": collator,
    }
    try:
        trainer = deps.Trainer(processing_class=processor, **trainer_kwargs)
    except TypeError:  # older transformers only knows `tokenizer=`
        trainer = deps.Trainer(tokenizer=processor, **trainer_kwargs)

    train_output = trainer.train()

    output_dir = Path(config.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    (output_dir / "train_config.json").write_text(
        json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "train_records": len(examples),
        "val_records": len(val_examples),
        "skipped_long": skipped_long,
        "global_step": int(getattr(train_output, "global_step", 0) or 0),
        "training_loss": float(getattr(train_output, "training_loss", 0.0) or 0.0),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "mean_chars": round(
            sum(len(_label(record)) for record in train_records) / len(train_records), 2),
    }


def run_dry(config: TrainConfig, data_root: str | Path) -> dict[str, Any]:
    """Validate records and report counts/shapes without loading a model."""
    from PIL import Image

    root = validate_data_root(data_root)
    stats = dataset_stats(root, max_chars=config.max_chars, limit=config.limit)
    train_records = build_records(
        root, "train", limit=config.limit, max_chars=config.max_chars)
    val_records = build_records(
        root, "val", limit=config.limit, max_chars=config.max_chars)

    shapes: list[str] = []
    for record in train_records[:3]:
        with Image.open(str(record["images"][0])) as image:
            shapes.append(f"{image.width}x{image.height} {image.mode}")

    prompt = train_records[0]["messages"][0]["content"]
    preview = _label(train_records[0])[:60].replace("\n", " ")
    train_chars = stats["splits"]["train"]["chars"]

    print(f"data root      : {root}")
    print(f"model id       : {config.model_id}")
    print(f"train records  : {len(train_records)}")
    print(f"val records    : {len(val_records)}")
    print(f"image shapes   : {', '.join(shapes) or 'none'}")
    print(f"prompt         : {prompt}")
    print(f"sample label   : {preview!r}")
    print(f"chars (train)  : {train_chars}")
    print(f"skipped        : {stats['skipped']}")
    print("dry run: no model was loaded")

    return {
        "train_records": len(train_records),
        "val_records": len(val_records),
        "shapes": shapes,
        "stats": stats,
    }
