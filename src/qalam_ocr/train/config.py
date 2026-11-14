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
    max_seq_len: int = 2048
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
    resume_from: str | None = None
    limit: int | None = None
    max_chars: int | None = 1024
    real_repeat: int = 3
    augment: bool = True
    freeze_vision: bool = True

    def __post_init__(self) -> None:
        for name in ("model_id", "output_dir"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if int(self.max_steps) < -1:
            raise ValueError(f"max_steps must be >= -1, got {self.max_steps}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        for name in ("batch_size", "grad_accum", "lora_r", "lora_alpha"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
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
