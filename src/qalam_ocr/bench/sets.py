"""Evaluation sets: where the images and their references come from.

A benchmark set is a directory written by ``qalam-data ingest --eval-set``:

```
<set>/references.jsonl   one JSON object per image: uid, image, reference, source
<set>/images/*.png       lossless copies, so scores cannot drift when an upstream
                         dataset is re-uploaded or its image host disappears
<set>/manifest.jsonl     + .sha256 sidecar: the digest that pins the evaluation
```

Storing images locally rather than streaming them at scoring time is a deliberate
cost: it makes a published number reproducible months later, which is the whole
point of a benchmark.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

__all__ = ["EvalSample", "load_eval_set", "list_eval_sets", "EvalSet"]


@dataclass(frozen=True)
class EvalSample:
    uid: str
    image_path: Path
    reference: str
    source: str = ""

    def image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")


@dataclass
class EvalSet:
    name: str
    root: Path
    samples: list[EvalSample]
    digest: str | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    @property
    def references(self) -> list[str]:
        return [sample.reference for sample in self.samples]

    @property
    def uids(self) -> list[str]:
        return [sample.uid for sample in self.samples]

    def to_dict(self) -> dict[str, object]:
        sources = sorted({sample.source for sample in self.samples if sample.source})
        return {
            "name": self.name,
            "root": str(self.root),
            "samples": len(self.samples),
            "digest": self.digest,
            "sources": sources,
            "mean_chars": (
                sum(len(s.reference) for s in self.samples) / len(self.samples)
                if self.samples else 0.0),
        }


def _read_digest(root: Path) -> str | None:
    sidecar = root / "manifest.jsonl.sha256"
    if not sidecar.exists():
        return None
    try:
        return str(json.loads(sidecar.read_text(encoding="utf-8")).get("root_digest"))
    except (json.JSONDecodeError, TypeError):
        return None


def load_eval_set(path: str | Path, name: str | None = None) -> EvalSet:
    root = Path(path).expanduser()
    references = root / "references.jsonl"
    if not references.exists():
        raise FileNotFoundError(
            f"{root} is not an evaluation set: references.jsonl missing "
            "(build one with `qalam-data ingest <source> --eval-set --out <dir>`)")
    samples: list[EvalSample] = []
    missing = 0
    with references.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            image_path = root / record["image"]
            if not image_path.exists():
                missing += 1
                continue
            samples.append(EvalSample(
                uid=record["uid"], image_path=image_path,
                reference=record["reference"], source=record.get("source", "")))
    if missing:
        raise FileNotFoundError(
            f"{missing} image file(s) referenced by {references} are missing; "
            "the set is incomplete and scoring it would silently change its meaning")
    if not samples:
        raise ValueError(f"evaluation set {root} contains no samples")
    return EvalSet(name=name or root.name, root=root, samples=samples,
                   digest=_read_digest(root))


def list_eval_sets(root: str | Path) -> list[EvalSet]:
    """Discover evaluation sets (directories holding references.jsonl) under *root*."""
    base = Path(root).expanduser()
    if not base.exists():
        return []
    found: list[EvalSet] = []
    for candidate in sorted(base.iterdir()):
        if candidate.is_dir() and (candidate / "references.jsonl").exists():
            found.append(load_eval_set(candidate))
    return found
