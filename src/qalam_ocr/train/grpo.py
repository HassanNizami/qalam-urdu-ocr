"""Optional GRPO (reward-tuned) stage for the Urdu OCR model.

GRPO needs a *verifiable* reward, and OCR has the best one available: character
error rate against the reference. The reward is therefore ``-CER`` in ``[-1, 0]``
(0 = perfect transcription, -1 = empty or fully wrong output). CER itself is
computed with the evaluation preset inside :mod:`qalam_ocr.metrics`, so the reward
and the published benchmark measure exactly the same thing — no proxy metric that
can be gamed while CER stays flat.

TRL is an optional dependency and is imported only inside :func:`run_grpo`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..metrics import character_error_rate
from ..normalization import EVAL
from .config import TrainConfig
from .data import build_inventory_records
from .sft import (
    _begin_grant_execution,
    _grant_config,
    _grant_image_loader,
    _require_grant,
    require_train_deps,
)

__all__ = ["cer_reward", "run_grpo", "GRPO_EXTRA"]

GRPO_EXTRA = "pip install trl"


def cer_reward(reference: str, hypothesis: str) -> float:
    """Reward one hypothesis: ``-CER(reference, hypothesis)`` under EVAL.

    Negative CER rather than accuracy because CER is unbounded above: a hypothesis
    longer than the reference is penalized more than an empty one, which is what
    stops the repetition loop that plagues small VLMs.
    """
    return -character_error_rate(reference, hypothesis, config=EVAL)


def _completion_text(completion: Any) -> str:
    """Normalize TRL's completion formats (str or chat messages) to text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            content = last.get("content", "")
            if isinstance(content, list):
                return "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict))
            return str(content)
    return str(completion)


def _reward_fn(reference: Sequence[str], completions: Sequence[Any]) -> list[float]:
    """TRL-compatible reward: ``-CER`` per completion, averaged per group."""
    return [cer_reward(ref, _completion_text(hyp))
            for ref, hyp in zip(reference, completions, strict=False)]


def _grpo_training_kwargs(config: TrainConfig, deps: Any) -> dict[str, Any]:
    """Build GRPO options with automatic pickle checkpoints disabled."""
    return {
        "output_dir": str(config.output_dir),
        "learning_rate": float(config.lr),
        "num_train_epochs": float(config.epochs),
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.grad_accum,
        "gradient_checkpointing": config.gradient_checkpointing,
        "logging_steps": 10,
        "save_strategy": "no",
        "report_to": [],
        "seed": config.seed,
        "bf16": bool(config.bf16) and deps.torch.cuda.is_available(),
        "max_prompt_length": config.max_seq_len,
    }


def run_grpo(
    config: TrainConfig,
    data_root: str | Path,
    *,
    grant: object = None,
) -> dict[str, Any]:
    """Run GRPO only after a signed one-shot grant and bound records."""
    grant = _require_grant(grant)
    grant = _begin_grant_execution(
        grant,
        stage='grpo',
        loop=config.loop,
        config=config,
        data_root=data_root,
        started=False,
    )
    config = _grant_config(grant)
    try:
        import trl
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:  # pragma: no cover - depends on host
        raise RuntimeError(
            "GRPO needs TRL (and datasets, which comes with it); install with "
            f"`{GRPO_EXTRA}` or `pip install 'qalam-urdu-ocr[train]'`. "
            f"(import error: {exc})"
        ) from exc

    deps = require_train_deps()
    records = build_inventory_records(
        grant.context, "train", limit=config.limit, max_chars=config.max_chars)
    if not records:
        raise ValueError("no usable bound GRPO records")

    image_loader = _grant_image_loader(grant)
    prompts: list[list[dict[str, Any]]] = []
    references: list[str] = []
    images: list[Any] = []
    for record in records:
        messages = record["messages"]
        prompt = messages[0]["content"]
        prompts.append([{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }])
        references.append(str(messages[1]["content"]))
        images.append(image_loader(record))

    dataset = Dataset.from_dict({
        "prompt": prompts,
        "image": images,
        "reference": references,
    })

    model, processor = _load_for_grpo(config, grant)

    def reward(completions: list[Any], reference: list[str] | None = None,
               **_: Any) -> list[float]:
        if not reference:
            return [0.0 for _ in completions]
        return _reward_fn(reference, completions)

    grpo_kwargs = _grpo_training_kwargs(config, deps)
    try:
        grpo_args = GRPOConfig(**grpo_kwargs)
    except TypeError:  # older TRL spells some of these differently
        grpo_kwargs.pop("max_prompt_length", None)
        grpo_kwargs.pop("gradient_checkpointing", None)
        grpo_args = GRPOConfig(**grpo_kwargs)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        args=grpo_args,
        train_dataset=dataset,
        processing_class=processor,
    )
    trainer.train()

    output_dir = Path(config.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    return {
        "output_dir": str(output_dir),
        "records": len(records),
        "trl_version": getattr(trl, "__version__", "unknown"),
    }


def _load_for_grpo(config: TrainConfig, grant: object = None) -> tuple[Any, Any]:
    """GRPO starts only from the grant's verified local model tree."""
    grant = _require_grant(grant)
    from .sft import _EXECUTION, load_model_and_processor

    return load_model_and_processor(config, grant, _execution_started=_EXECUTION)
