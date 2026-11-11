"""Turn samples into Qwen-VL SFT shards (chat format) with a manifest.

The training format is fixed here rather than in the trainer, so the exact same
records can be smoke-tested on CPU: a shard that parses and validates today cannot
fail on Kaggle at hour nine.

Record shape (one JSON object per line)::

    {"messages": [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<instruction>"}]},
        {"role": "assistant", "content": "<transcription>"}],
     "meta": {"source": "synthetic", "layout": "page", "split": "train"}}

Images are written next to the shard as files (referenced by name in ``meta``)
because embedding base64 in JSONL makes files that are slow to stream and
impossible to inspect.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .schema import Sample
from .splits import DEFAULT_RATIOS, Manifest, ManifestEntry, SplitRatios, assign_split

__all__ = [
    "INSTRUCTION",
    "ShardWriter",
    "to_chat_record",
    "write_dataset",
    "write_eval_set",
    "training_allowed",
    "validate_record",
    "ShardSummary",
    "TRAINING_ROLES",
]

# Sources with these roles may enter training shards. Benchmarks and
# evaluation-only corpora are routed to write_eval_set instead, so a model can
# never be trained on the set it is scored on.
TRAINING_ROLES = ("train", "train_eval")


def training_allowed(sample: Sample, allow_noncommercial: bool = False) -> tuple[bool, str]:
    """Decide whether a sample may enter a *training* shard.

    Two independent reasons to refuse: the source is a benchmark/eval-only set, or
    its licence is non-commercial and the caller did not opt in. Both are recorded
    by name so a build log explains every dropped sample.
    """
    from .sources import SOURCES

    spec = SOURCES.get(sample.source)
    if spec is None:  # local or synthetic data has no registry entry
        return True, ""
    if spec.role not in TRAINING_ROLES:
        return False, f"role:{spec.role}"
    if not spec.commercial_ok and not allow_noncommercial:
        return False, f"license:{spec.license or 'unstated'}"
    return True, ""

INSTRUCTION = (
    "Transcribe all text in this image verbatim in Urdu, preserving line breaks. "
    "Output only the transcription."
)

INSTRUCTION_MARKDOWN = (
    "Convert this Urdu document image into Markdown. Preserve right-to-left reading "
    "order, headings and tables. Output only the Markdown."
)


def to_chat_record(sample: Sample, split: str, image_name: str,
                   instruction: str = INSTRUCTION) -> dict[str, object]:
    """Build one Qwen chat-format training record."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_name},
                    {"type": "text", "text": instruction},
                ],
            },
            {"role": "assistant", "content": sample.text_norm},
        ],
        "meta": {
            "split": split,
            "source": sample.source,
            "image": image_name,
            "chars": len(sample.text_norm),
            "uid": sample.uid,
            "layout": sample.meta.get("layout"),
        },
    }


def validate_record(record: dict[str, object]) -> list[str]:
    """Structural checks a shard must pass before it reaches a trainer."""
    problems: list[str] = []
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        return ["messages must be a 2-element list"]
    user, assistant = messages
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        problems.append("roles must be user then assistant")
    content = user.get("content")
    if not isinstance(content, list) or len(content) != 2:
        problems.append("user content must be [image, text]")
    else:
        if content[0].get("type") != "image":
            problems.append("first content part must be an image")
        if not content[1].get("text"):
            problems.append("instruction text is empty")
    label = assistant.get("content")
    if not isinstance(label, str) or not label.strip():
        problems.append("assistant content must be a non-empty string")
    meta = record.get("meta")
    if not isinstance(meta, dict) or not meta.get("image"):
        problems.append("meta.image is required")
    return problems


@dataclass
class ShardSummary:
    split: str
    records: int = 0
    shards: list[str] = field(default_factory=list)
    images: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split,
            "records": self.records,
            "shards": self.shards,
            "images": self.images,
        }


class ShardWriter:
    """Writes JSONL shards of a fixed size plus their image files."""

    def __init__(self, out_dir: str | Path, split: str, shard_size: int = 500,
                 instruction: str = INSTRUCTION) -> None:
        self.dir = Path(out_dir).expanduser() / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_size = max(1, shard_size)
        self.instruction = instruction
        self.summary = ShardSummary(split=split)
        self._handle = None
        self._count_in_shard = 0

    def _open_next(self) -> None:
        if self._handle is not None:
            self._handle.close()
        index = len(self.summary.shards)
        shard_path = self.dir / f"{self.split}-{index:05d}.jsonl"
        self._handle = shard_path.open("w", encoding="utf-8")
        self.summary.shards.append(str(shard_path))
        self._count_in_shard = 0

    def write(self, sample: Sample) -> None:
        if self._handle is None or self._count_in_shard >= self.shard_size:
            self._open_next()
        image_name = f"{self.split}/{sample.uid[:24]}.png"
        image_path = self.dir.parent / image_name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        sample.image.save(image_path, format="PNG", compress_level=6)

        record = to_chat_record(sample, self.split, image_name, self.instruction)
        problems = validate_record(record)
        if problems:
            raise ValueError(f"invalid training record for {sample.uid[:12]}: {problems}")
        assert self._handle is not None
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._count_in_shard += 1
        self.summary.records += 1
        self.summary.images += 1

    def close(self) -> ShardSummary:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        return self.summary

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def write_dataset(
    samples: Iterable[Sample],
    out_dir: str | Path,
    ratios: SplitRatios = DEFAULT_RATIOS,
    shard_size: int = 500,
    salt: str = "qalam-v1",
    instruction: str = INSTRUCTION,
    allow_noncommercial: bool = False,
) -> tuple[Manifest, dict[str, ShardSummary], dict[str, int]]:
    """Write split shards and a manifest in one pass.

    The manifest is built from the same samples and the same salt as the shard
    assignment, so the published digest matches the emitted files exactly.
    """
    writers = {split: ShardWriter(out_dir, split, shard_size, instruction)
               for split in ("train", "val", "test")}
    collected: list[Sample] = []
    skipped: dict[str, int] = {}
    try:
        for sample in samples:
            allowed, reason = training_allowed(sample, allow_noncommercial)
            if not allowed:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            split = assign_split(sample.split_group, ratios, salt)
            writers[split].write(sample)
            collected.append(sample)
    finally:
        summaries = {split: writer.close() for split, writer in writers.items()}

    manifest = Manifest.from_samples(collected, ratios=ratios, salt=salt)
    manifest.write(Path(out_dir) / "manifest.jsonl")
    return manifest, summaries, skipped


def write_eval_set(samples: Iterable[Sample], out_dir: str | Path,
                   instruction: str = INSTRUCTION) -> tuple[Manifest, Path]:
    """Write a benchmark/evaluation set: images + references, never chat shards.

    Kept structurally separate from training data so "did anyone train on the test
    set?" is answerable by looking at the directory, not by trusting a flag.
    """
    root = Path(out_dir).expanduser()
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    references_path = root / "references.jsonl"
    collected: list[Sample] = []
    with references_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            name = f"{sample.uid[:24]}.png"
            sample.image.save(image_dir / name, format="PNG", compress_level=6)
            handle.write(json.dumps({
                "uid": sample.uid,
                "source": sample.source,
                "split_group": sample.split_group,
                "image": f"images/{name}",
                "reference": sample.text_norm,
                "chars": len(sample.text_norm),
                "instruction": instruction,
            }, ensure_ascii=False) + "\n")
            collected.append(sample)

    # A benchmark is evaluated whole; every entry is marked "test" so nothing here
    # can be mistaken for training material.
    manifest = Manifest(entries=[ManifestEntry(**sample.to_manifest("test"))
                                 for sample in collected])
    manifest.write(root / "manifest.jsonl")
    return manifest, references_path
