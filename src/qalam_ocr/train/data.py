"""Discover image/label pairs on disk and turn them into Qwen chat records.

The on-disk layout produced by ``qalam-data`` is::

    <data_root>/
      <dataset>/                  e.g. synth20k, qaari-train
        labels/<uid>.txt          one normalized reference per image
        train/<uid>.png
        val/<uid>.png
        test/<uid>.png

A ``<data_root>`` may also *be* a single dataset directory. Labels are normalized
with the evaluation preset (:data:`qalam_ocr.normalization.EVAL`) at load time so
the model is trained on exactly the canonical text it will be scored against:
training on raw labels and evaluating on EVAL-normalized references would report a
fake error rate no model can ever remove.

Everything here is stdlib + PIL free: labels are plain text, and images are only
checked for existence, never decoded, so data discovery works in a bare venv.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..engine.backend import URDU_OCR_PROMPT
from ..normalization import EVAL, normalize

__all__ = [
    "SPLITS",
    "IMAGE_SUFFIXES",
    "LABEL_DIR",
    "DEFAULT_MAX_CHARS",
    "SKIP_REASONS",
    "Pair",
    "build_records",
    "dataset_stats",
    "discover_pairs",
    "line_context",
    "validate_data_root",
]

# Real page crops are scarce (204 vs 1786 synthetic in the first build), so a
# training run repeats them instead of letting the synthetic majority dominate.
REAL_DATASET_HINTS = ("qaari", "real", "unb")

SPLITS = ("train", "val", "test")
LABEL_DIR = "labels"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
# Matches TrainConfig.max_chars; kept here so a bare data scan can cite it.
DEFAULT_MAX_CHARS = 1024

# Every dropped pair is accounted for by one of these names, so a build log can
# explain a shrunken dataset instead of silently diverging from expectations.
SKIP_REASONS = ("missing_label", "empty_label", "collapsed_label", "too_long")


@dataclass(frozen=True)
class Pair:
    """One image file plus the label sidecar that belongs to it."""

    dataset: str
    split: str
    image: Path
    label: Path


# --------------------------------------------------------------------------
# Layout validation
# --------------------------------------------------------------------------

def _datasets(root: Path) -> list[Path]:
    """Dataset directories under *root* (or *root* itself for a single dataset)."""
    if (root / LABEL_DIR).is_dir():
        return [root]
    if not root.is_dir():
        return []
    return sorted(
        (child for child in root.iterdir() if child.is_dir() and (child / LABEL_DIR).is_dir()),
        key=lambda path: path.name,
    )


def _split_dir(dataset: Path, split: str) -> Path:
    return dataset / split


def validate_data_root(path: str | Path) -> Path:
    """Check that *path* looks like a shard root and return it as a ``Path``.

    Raises ``FileNotFoundError`` when the path is missing and ``ValueError`` when
    the directory exists but has no labels directory, no split directories, or no
    image/label pairs at all. The messages name the expected layout because a wrong
    ``--data-root`` is the most common Phase-4 mistake.
    """
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"data root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"data root is not a directory: {root}")

    datasets = _datasets(root)
    if not datasets:
        raise ValueError(
            f"no dataset directories with labels/ under {root}; expected "
            f"<root>/<dataset>/{LABEL_DIR}/*.txt"
        )

    split_dirs = [
        _split_dir(dataset, split)
        for dataset in datasets
        for split in SPLITS
        if _split_dir(dataset, split).is_dir()
    ]
    if not split_dirs:
        raise ValueError(
            f"no split directories under {root}; expected "
            f"<dataset>/{{{','.join(SPLITS)}}}/ next to <dataset>/{LABEL_DIR}/"
        )

    if not any(_has_image(split_dir) for split_dir in split_dirs):
        raise ValueError(
            f"no {'/'.join(IMAGE_SUFFIXES)} images under the split directories of "
            f"{root}; the dataset is empty"
        )
    return root


def _has_image(directory: Path) -> bool:
    return any(
        entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES
        for entry in directory.iterdir()
    )


# --------------------------------------------------------------------------
# Pair discovery
# --------------------------------------------------------------------------

def discover_pairs(data_root: str | Path, split: str) -> list[Pair]:
    """Return every image/label pair for *split*, in deterministic order.

    Ordering is ``(dataset, image file name)`` rather than filesystem order, so two
    machines, two Python versions or two filesystems produce the same record
    sequence and therefore the same ``limit`` subset.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {', '.join(SPLITS)}")
    root = validate_data_root(data_root)

    pairs: list[Pair] = []
    for dataset in _datasets(root):
        split_dir = _split_dir(dataset, split)
        if not split_dir.is_dir():
            continue
        for image in split_dir.iterdir():
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = dataset / LABEL_DIR / f"{image.stem}.txt"
            pairs.append(Pair(
                dataset=dataset.name,
                split=split,
                image=image.resolve(),
                label=label,
            ))
    pairs.sort(key=lambda pair: (pair.dataset, pair.image.name))
    return pairs


# --------------------------------------------------------------------------
# Label loading
# --------------------------------------------------------------------------

def _read_label(path: Path) -> str:
    """Read a label sidecar (BOM tolerant, UTF-8 strict)."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"label {path} is not valid UTF-8: {exc}") from exc


def _label_text(raw: str, max_chars: int | None) -> tuple[str, str | None]:
    """Normalize *raw* and report the skip reason, if any."""
    if not raw.strip():
        return "", "empty_label"
    text = normalize(raw, EVAL)
    if not text:
        # Non-empty input that EVAL erases entirely: format characters, kashida or
        # zero-width joiners only. Such a "reference" would teach nothing.
        return "", "collapsed_label"
    if max_chars is not None and len(text) > max_chars:
        return text, "too_long"
    return text, None


def iter_pairs(data_root: str | Path, split: str) -> Iterator[Pair]:
    """Yield pairs lazily (thin wrapper kept for symmetry with ``discover_pairs``)."""
    yield from discover_pairs(data_root, split)


# --------------------------------------------------------------------------
# Record building
# --------------------------------------------------------------------------

def build_records(
    data_root: str | Path,
    split: str = "train",
    limit: int | None = None,
    max_chars: int | None = None,
    real_repeat: int = 1,
) -> list[dict[str, object]]:
    """Build Qwen chat records for one split.

    Each record is::

        {"messages": [{"role": "user", "content": <URDU_OCR_PROMPT>},
                      {"role": "assistant", "content": <EVAL-normalized label>}],
         "images": [<absolute image path>]}

    Pairs are dropped (never silently mangled) when the label sidecar is missing,
    the label is blank, the label collapses to nothing under EVAL, or it exceeds
    *max_chars*. ``limit`` caps the number of *kept* records, applied after
    filtering, so ``limit=8`` always means "eight usable examples".
    """
    root = validate_data_root(data_root)
    records, _stats = _scan(
        root, split, limit=limit, max_chars=max_chars, real_repeat=real_repeat)
    records.extend(_manifest_records(root, max_chars=max_chars))
    return records


def _manifest_records(root: Path, max_chars: int | None = None) -> list[dict[str, object]]:
    """Records from ``images.jsonl`` manifests (rendered synthetic lines).

    Rendered datasets are published with a manifest rather than a labels/ sidecar,
    and the paths inside are absolute from the rendering host, so they are resolved
    through ``resolve_manifest_image`` before use.
    """
    import json as _json

    from qalam_ocr.bench.manifests import resolve_manifest_image

    out: list[dict[str, object]] = []
    # Rendered datasets may live outside the merged root: rglob does not follow
    # symlinked directories, so allow explicit roots via QALAM_SYNTH_ROOT
    # (os.pathsep-separated).
    import os as _os

    manifests = list(sorted(root.rglob("images.jsonl")))
    for extra in filter(None, _os.environ.get("QALAM_SYNTH_ROOT", "").split(_os.pathsep)):
        extra_path = Path(extra).expanduser()
        if extra_path.is_dir():
            manifests.extend(sorted(extra_path.rglob("images.jsonl")))
    seen = set()
    for manifest in manifests:
        if manifest in seen:
            continue
        seen.add(manifest)
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            text = str(row.get("reference", "")).strip()
            if not text or (max_chars is not None and len(text) > int(max_chars)):
                continue
            image = resolve_manifest_image(manifest, str(row.get("image", "")))
            if image is None:
                continue
            out.append({
                "messages": [{"role": "user", "content": URDU_OCR_PROMPT},
                             {"role": "assistant", "content": text}],
                "images": [str(image)],
                "source": "synthetic",
            })
    return out


def _is_real(dataset: str) -> bool:
    lowered = dataset.lower()
    return any(hint in lowered for hint in REAL_DATASET_HINTS)


def line_context(image, seed: int = 0, max_margin: float = 0.10):
    """Paste a line onto a white canvas with detector-like margins.

    The detector crops a line with uneven whitespace and sometimes a rule; a
    synthetic render is tight and centered. Training only on the latter teaches
    the model a layout it will not see at inference. Kept dependency-light and
    deterministic so the same example is reproducible from its seed.
    """
    from PIL import Image, ImageDraw  # local: discovery must work without PIL

    rng = random.Random(seed)
    source = image.convert("RGB")
    width, height = source.size
    left = int(width * rng.uniform(0.0, max_margin))
    right = int(width * rng.uniform(0.0, max_margin))
    top = int(height * rng.uniform(0.0, max_margin * 2.5))
    bottom = int(height * rng.uniform(0.0, max_margin * 2.5))
    canvas = Image.new("RGB", (width + left + right, height + top + bottom), "white")
    canvas.paste(source, (left, top))
    if rng.random() < 0.2:
        draw = ImageDraw.Draw(canvas)
        rule_y = rng.choice([0, canvas.height - 1])
        draw.line([(0, rule_y), (canvas.width, rule_y)], fill=(40, 40, 40), width=1)
    return canvas


def _scan(
    root: Path,
    split: str,
    limit: int | None,
    max_chars: int | None,
    real_repeat: int = 1,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Single pass over a split that yields records plus per-reason counters."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {', '.join(SPLITS)}")

    records: list[dict[str, object]] = []
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    per_dataset: dict[str, dict[str, int]] = {}
    lengths: list[int] = []
    total_pairs = 0

    for pair in discover_pairs(root, split):
        total_pairs += 1
        bucket = per_dataset.setdefault(pair.dataset, {"pairs": 0, "kept": 0})
        bucket["pairs"] += 1

        if not pair.label.is_file():
            skipped["missing_label"] += 1
            continue
        text, reason = _label_text(_read_label(pair.label), max_chars)
        if reason is not None:
            skipped[reason] += 1
            continue

        bucket["kept"] += 1
        lengths.append(len(text))
        records.append(_record(pair.image, text, pair.dataset))

    kept = len(records)
    limited = False
    if limit is not None and kept > limit:
        records = records[:limit]
        limited = True

    if split == "train" and real_repeat > 1:
        repeated: list[dict[str, object]] = []
        for record in records:
            repeated.append(record)
            if _is_real(str(record.get("dataset", ""))):
                repeated.extend(record for _ in range(real_repeat - 1))
        records = repeated

    stats: dict[str, object] = {
        "split": split,
        "pairs": total_pairs,
        "kept": kept,
        "records": len(records),
        "limited": limited,
        "real_repeat": real_repeat,
        "skipped": skipped,
        "datasets": per_dataset,
        "chars": _char_stats(lengths),
    }
    return records, stats


def _record(image: Path, text: str, dataset: str = "") -> dict[str, object]:
    return {
        "dataset": dataset,
        "messages": [
            {"role": "user", "content": URDU_OCR_PROMPT},
            {"role": "assistant", "content": text},
        ],
        "images": [str(image)],
    }


def _char_stats(lengths: list[int]) -> dict[str, float | int | None]:
    if not lengths:
        return {"min": None, "max": None, "mean": None, "total": 0}
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(sum(lengths) / len(lengths), 2),
        "total": sum(lengths),
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def dataset_stats(
    data_root: str | Path,
    max_chars: int | None = None,
    limit: int | None = None,
) -> dict[str, object]:
    """Summarize what a training run would see, without loading a model.

    Counts are per split so a broken ``val`` split (a common shard-writing bug) is
    visible before a multi-hour job starts, and every skipped label is attributed to
    one of :data:`SKIP_REASONS`.
    """
    root = validate_data_root(data_root)
    splits: dict[str, dict[str, object]] = {}
    skipped_totals = dict.fromkeys(SKIP_REASONS, 0)
    for split in SPLITS:
        _records, stats = _scan(root, split, limit=limit, max_chars=max_chars)
        splits[split] = stats
        for reason in SKIP_REASONS:
            skipped_totals[reason] += int(stats["skipped"][reason])  # type: ignore[index]

    return {
        "root": str(root),
        "splits": splits,
        "skipped": skipped_totals,
        "max_chars": max_chars,
        "limit": limit,
    }
