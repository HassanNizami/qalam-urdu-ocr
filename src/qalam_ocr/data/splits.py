"""Leakage-free split assignment and SHA-256 dataset manifests.

Two rules keep a benchmark honest:

1. **Split by source group, never by row.** Consecutive lines from one newspaper
   article or book page are near-duplicates; a random row split puts them on both
   sides and inflates scores. Assignment therefore hashes the *group* key, so a
   document lands entirely in train, val or test.
2. **Record what was evaluated.** A manifest pins every sample's label and image
   hash plus its split, and the manifest itself has a root digest. Publishing the
   digest with a model card makes "our test set" checkable by someone else.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .schema import Sample

__all__ = [
    "SplitRatios",
    "assign_split",
    "ManifestEntry",
    "Manifest",
    "ManifestError",
    "build_manifest",
    "DEFAULT_RATIOS",
]

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitRatios:
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split ratios must sum to 1.0, got {total}")
        if min(self.train, self.val, self.test) < 0:
            raise ValueError("split ratios must be non-negative")


DEFAULT_RATIOS = SplitRatios()


def _hash_unit(key: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}\x1f{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_split(group: str, ratios: SplitRatios = DEFAULT_RATIOS,
                 salt: str = "qalam-v1") -> str:
    """Deterministically assign a group to a split.

    Deterministic means a rebuilt dataset reproduces the same splits, and adding
    new data does not silently reshuffle old memberships (a new document only
    affects its own group).
    """
    position = _hash_unit(group, salt)
    if position < ratios.train:
        return "train"
    if position < ratios.train + ratios.val:
        return "val"
    return "test"


@dataclass(frozen=True)
class ManifestEntry:
    uid: str
    split: str
    source: str
    split_group: str
    text_sha256: str
    image_sha256: str
    chars: int
    meta: dict[str, object] = field(default_factory=dict)

    def canonical(self) -> str:
        return json.dumps(
            {
                "uid": self.uid,
                "split": self.split,
                "source": self.source,
                "split_group": self.split_group,
                "text_sha256": self.text_sha256,
                "image_sha256": self.image_sha256,
                "chars": self.chars,
            },
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )


class ManifestError(RuntimeError):
    """Raised when a manifest does not match the data it claims to describe."""


@dataclass
class Manifest:
    entries: list[ManifestEntry]

    # -- construction ------------------------------------------------------
    @classmethod
    def from_samples(cls, samples: Iterable[Sample],
                     ratios: SplitRatios = DEFAULT_RATIOS,
                     salt: str = "qalam-v1") -> Manifest:
        entries: list[ManifestEntry] = []
        seen_groups: dict[str, str] = {}
        conflicts: list[str] = []
        for sample in samples:
            split = assign_split(sample.split_group, ratios, salt)
            previous = seen_groups.setdefault(sample.split_group, split)
            if previous != split:
                # Only possible if the salt differs between builds; catching it
                # here prevents a document leaking across splits.
                conflicts.append(sample.split_group)
            data = sample.to_manifest(split)
            entries.append(ManifestEntry(**data))
        if conflicts:
            raise ManifestError(
                f"split group(s) assigned inconsistently: {sorted(set(conflicts))[:5]}")
        entries.sort(key=lambda e: (e.split, e.source, e.uid))
        return cls(entries=entries)

    # -- reporting ---------------------------------------------------------
    @property
    def root_digest(self) -> str:
        """Single digest over all entries; the number to publish with a model."""
        digest = hashlib.sha256()
        for entry in self.entries:
            digest.update(entry.canonical().encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def counts(self) -> dict[str, int]:
        return dict(sorted(Counter(e.split for e in self.entries).items()))

    def by_source(self) -> dict[str, dict[str, int]]:
        table: dict[str, Counter[str]] = {}
        for entry in self.entries:
            table.setdefault(entry.source, Counter())[entry.split] += 1
        return {source: dict(sorted(counter.items())) for source, counter in sorted(table.items())}

    def group_leakage(self) -> list[str]:
        """Groups appearing in more than one split (must be empty)."""
        mapping: dict[str, set[str]] = {}
        for entry in self.entries:
            mapping.setdefault(entry.split_group, set()).add(entry.split)
        return sorted(group for group, splits in mapping.items() if len(splits) > 1)

    def summary(self) -> str:
        counts = " ".join(f"{split}={n}" for split, n in self.counts().items())
        return (f"{len(self.entries)} samples ({counts}) "
                f"root={self.root_digest[:16]}… groups={len({e.split_group for e in self.entries})}")

    # -- persistence -------------------------------------------------------
    def to_jsonl(self) -> str:
        return "\n".join(
            json.dumps({**json.loads(entry.canonical()), "meta": entry.meta},
                       ensure_ascii=False, sort_keys=True)
            for entry in self.entries) + "\n"

    def write(self, path: str | Path) -> Path:
        """Write the manifest plus a sidecar with the root digest."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_jsonl(), encoding="utf-8")
        sidecar = target.with_suffix(target.suffix + ".sha256")
        sidecar.write_text(
            json.dumps({
                "root_digest": self.root_digest,
                "entries": len(self.entries),
                "counts": self.counts(),
                "by_source": self.by_source(),
                "leakage": self.group_leakage(),
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        return target

    @classmethod
    def read(cls, path: str | Path) -> Manifest:
        source = Path(path).expanduser()
        entries: list[ManifestEntry] = []
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            entries.append(ManifestEntry(
                uid=data["uid"], split=data["split"], source=data["source"],
                split_group=data["split_group"], text_sha256=data["text_sha256"],
                image_sha256=data["image_sha256"], chars=data["chars"],
                meta=data.get("meta", {}),
            ))
        return cls(entries=entries)

    def verify(self, path: str | Path | None = None) -> dict[str, object]:
        """Recompute the digest and check it against the sidecar, if present."""
        expected = None
        if path is not None:
            sidecar = Path(path).expanduser().with_suffix(Path(path).suffix + ".sha256")
            if sidecar.exists():
                expected = json.loads(sidecar.read_text(encoding="utf-8")).get("root_digest")
        actual = self.root_digest
        leakage = self.group_leakage()
        return {
            "root_digest": actual,
            "expected": expected,
            "digest_matches": expected is None or expected == actual,
            "leakage": leakage,
            "ok": (expected is None or expected == actual) and not leakage,
            "counts": self.counts(),
        }


def build_manifest(
    samples: Iterable[Sample],
    path: str | Path,
    ratios: SplitRatios = DEFAULT_RATIOS,
    salt: str = "qalam-v1",
) -> Manifest:
    """Build, validate and persist a manifest for *samples*."""
    manifest = Manifest.from_samples(samples, ratios=ratios, salt=salt)
    leakage = manifest.group_leakage()
    if leakage:
        raise ManifestError(f"split groups leaked across splits: {leakage[:5]}")
    manifest.write(path)
    return manifest
