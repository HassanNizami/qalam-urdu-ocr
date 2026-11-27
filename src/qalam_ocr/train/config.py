"""Training configuration shared by the SFT and GRPO entry points.

Deliberately a plain dataclass with JSON round-tripping and stdlib-only imports:
the config can be produced on a laptop, committed next to a checkpoint, and loaded
on a GPU worker without dragging torch into the process.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

__all__ = ["TrainConfig", "CONFIG_FIELDS"]

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"


def _field_names() -> tuple[str, ...]:
    return tuple(f.name for f in fields(TrainConfig))


@dataclass
class TrainConfig:
    """Hyper-parameters for one training run.

    ``limit`` and ``max_chars`` are data-side knobs (a smoke run and a label-length
    guard respectively); they live here so `run_dry` and the real run always see the
    same subset of the corpus.
    """

    model_id: str = DEFAULT_MODEL_ID
    output_dir: str = "checkpoints/qalam-sft"
    epochs: float = 2.0
    max_steps: int = -1
    lr: float = 2e-4
    batch_size: int = 1
    grad_accum: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Fable two-round self-training: higher rank for the 2B language stack,
    # lower rank for the vision tower/merger (implemented via PEFT
    # rank_pattern). Round 1: both 16. Round 2: LLM 64 + vision 16.
    # "all" adapts full attention, MLPs and the DeltaNet projections (previous
    # behaviour). "full_attn" adapts only the full-attention q/k/v/o projections and
    # the vision projector, leaving the hybrid linear-attention recurrence untouched:
    # adapting it compounds the missing causal_conv1d slowdown and fp16 instability,
    # and OCR needs exact glyph lookup, which the full-attention layers provide.
    lora_scope: str = "all"
    grad_clip: float = 1.0
    # The vision projector is closer to the pixels than the language adapters, so it
    # moves more slowly. 0 keeps a single learning rate for every parameter.
    projector_lr: float = 0.0
    # Share of each batch that should be rendered synthetic lines. 0 keeps whatever
    # the datasets contain; 0.5 is half synthetic, half gold. Without this the ratio
    # silently follows dataset size (81k renders vs 17k gold = 83% synthetic).
    synthetic_ratio: float = 0.0
    lora_r_llm: int | None = None
    lora_r_vision: int | None = None
    self_train_round: int = 1
    max_seq_len: int = 2048
    bf16: bool = True
    # "auto" picks bf16/fp16/fp32 from the hardware. "fp32" forces full-precision
    # training with autocast and the GradScaler disabled: on a T4 the fp16 scaler
    # overflowed at init scale 16,384 and locked itself to 1.0, which underflows
    # small LoRA gradients to zero.
    precision: str = "auto"
    gradient_checkpointing: bool = True
    seed: int = 42
    resume_from: str | None = None
    # Full-state resume (Carbon): path to a `train_state.pt` written next to an
    # adapter. Restores AdamW moments, GradScaler scale and the step counter, so
    # a two-stage run (train -> gate -> continue) is a faithful continuation
    # rather than a warm restart that re-peaks the learning rate.
    resume_state: str | None = None
    # Original cosine horizon. When resuming, rebuild the schedule over the
    # ORIGINAL total, not the remaining steps, or the run re-warms and then
    # decays to zero a second time.
    total_steps: int = 0
    limit: int | None = None
    max_chars: int | None = 1024
    real_repeat: int = 3
    augment: bool = True
    # Scan-domain augmentation (skew, ink bleed, blur, JPEG, paper shading) for
    # synthetic renders. Off by default so existing runs are untouched; enable it
    # when training on rendered lines, which otherwise overfit to clean glyphs.
    scan_augment: bool = False
    freeze_vision: bool = True
    loop: str = "custom"
    # Explicit warmup. The custom loop previously hard-coded 3% of the horizon,
    # which is 20 steps on a 690-step run - far less than the 100 Fable specified.
    # 0 keeps the old ratio behaviour.
    warmup_steps: int = 0
    save_steps: int = 500
    log_steps: int = 10
    num_workers: int = 0
    # Carbon stack: GradScaler(init_scale=16384) is the fp16 default.
    # Keep 1.0 available for the NaN-isolation smoke matrix.
    scaler_init_scale: float = 16384.0

    def __post_init__(self) -> None:
        for name in ("model_id", "output_dir"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("resume_from", "resume_state"):
            value = getattr(self, name)
            if value is not None and not str(value).strip():
                raise ValueError(f"{name} must be a non-empty string when set")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if int(self.max_steps) < -1:
            raise ValueError(f"max_steps must be >= -1, got {self.max_steps}")
        if int(self.total_steps) < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not 0.0 <= float(self.synthetic_ratio) < 1.0:
            raise ValueError(
                f"synthetic_ratio must be in [0, 1), got {self.synthetic_ratio}")
        if float(self.projector_lr) < 0:
            raise ValueError(
                f"projector_lr must be >= 0, got {self.projector_lr}")
        if self.lora_scope not in ("all", "full_attn"):
            raise ValueError(
                f"lora_scope must be all|full_attn, got {self.lora_scope!r}")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError(
                f"precision must be auto|fp32|fp16|bf16, got {self.precision!r}")
        if int(self.warmup_steps) < 0:
            raise ValueError(
                f"warmup_steps must be >= 0, got {self.warmup_steps}")
        for name in ("batch_size", "grad_accum", "lora_r", "lora_alpha"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        for name, fallback in (("lora_r_llm", self.lora_r), ("lora_r_vision", self.lora_r)):
            value = getattr(self, name)
            if value is not None and int(value) < 1:
                raise ValueError(f"{name} must be >= 1 or None, got {value}")
        if int(self.self_train_round) < 1:
            raise ValueError(
                f"self_train_round must be >= 1, got {self.self_train_round}")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {self.lora_dropout}")
        if self.max_seq_len < 16:
            raise ValueError(f"max_seq_len must be >= 16, got {self.max_seq_len}")
        if self.limit is not None and int(self.limit) < 1:
            raise ValueError(f"limit must be >= 1 or None, got {self.limit}")
        if self.max_chars is not None and int(self.max_chars) < 1:
            raise ValueError(f"max_chars must be >= 1 or None, got {self.max_chars}")
        if int(self.real_repeat) < 1:
            raise ValueError(f"real_repeat must be >= 1, got {self.real_repeat}")
        if self.loop not in {"custom", "trainer"}:
            raise ValueError(f"loop must be 'custom' or 'trainer', got {self.loop!r}")
        if int(self.save_steps) < 1:
            raise ValueError(f"save_steps must be >= 1, got {self.save_steps}")
        if int(self.log_steps) < 1:
            raise ValueError(f"log_steps must be >= 1, got {self.log_steps}")
        if int(self.num_workers) < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")
        if float(self.scaler_init_scale) <= 0:
            raise ValueError(
                f"scaler_init_scale must be > 0, got {self.scaler_init_scale}")

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict (paths are stored as strings)."""
        data = asdict(self)
        for key in ("output_dir", "resume_from"):
            value = data.get(key)
            if isinstance(value, Path):
                data[key] = str(value)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        """Build a config from a dict, rejecting unknown keys so typos are loud."""
        known = set(_field_names())
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown TrainConfig field(s): {', '.join(unknown)}; "
                f"known fields: {', '.join(sorted(known))}"
            )
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, path: str | Path) -> TrainConfig:
        """Load a config from a JSON file written by :meth:`to_dict`."""
        config_path = Path(path).expanduser()
        if not config_path.exists():
            raise FileNotFoundError(f"config file does not exist: {config_path}")
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"config file {config_path} is not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"config file {config_path} must contain a JSON object")
        return cls.from_dict(payload)

    @classmethod
    def from_args(cls, args: Any, base: TrainConfig | None = None) -> TrainConfig:
        """Overlay CLI flags (an argparse namespace or dict) onto *base*.

        Only fields known to the dataclass are considered, and ``None`` means "not
        supplied", so a parser can expose every flag without defaults and still let
        the JSON config win where the user stayed silent.
        """
        values = dict(vars(args)) if hasattr(args, "__dict__") else dict(args)
        config = base or cls()
        known = set(_field_names())
        updates = {
            key: value for key, value in values.items()
            if key in known and value is not None
        }
        if not updates:
            return config
        return cls.from_dict({**config.to_dict(), **updates})


CONFIG_FIELDS: tuple[str, ...] = _field_names()
