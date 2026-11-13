"""Phase-4 training support: config, record building, SFT and GRPO entry points.

Nothing here imports torch/transformers/peft/trl at module import time: the heavy
dependencies live inside the functions that actually train, so the CLI's ``check``
mode (and the test suite) runs on a plain CPU machine with only the core extras.
"""

from __future__ import annotations

from .config import TrainConfig
from .data import build_records, dataset_stats, validate_data_root
from .grpo import cer_reward

__all__ = [
    "TrainConfig",
    "build_records",
    "dataset_stats",
    "validate_data_root",
    "cer_reward",
]
