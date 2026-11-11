"""Core data types shared by ingest, rendering and shard building."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

from PIL import Image

__all__ = ["Sample", "ImageQa", "QaReport", "sha256_bytes", "sha256_text", "image_bytes"]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def image_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@dataclass(frozen=True)
class ImageQa:
    """Image-level sanity numbers; used to reject blank or degenerate crops."""

    width: int
    height: int
    ink_ratio: float
    contrast: float

    @property
    def is_blank(self) -> bool:
        return self.ink_ratio < 0.005

    def to_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "ink_ratio": round(self.ink_ratio, 4),
            "contrast": round(self.contrast, 2),
        }


@dataclass(frozen=True)
class QaReport:
    """Outcome of the label QA gate.

    ``blocking`` means the sample must not enter training at all; ``repaired``
    means the label was encoding-damaged but recoverable (the Arabic-keyboard and
    presentation-form cases), and ``warnings`` are advisory.
    """

    blocking: bool
    reasons: tuple[str, ...] = ()
    repaired: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.blocking

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "blocking": self.blocking,
            "reasons": list(self.reasons),
            "repaired": list(self.repaired),
            "warnings": list(self.warnings),
        }


@dataclass
class Sample:
    """One image/label pair, ready for training or evaluation.

    ``split_group`` is the leakage guard: every sample derived from the same
    source document (newspaper page, book page) must share it, so a document can
    never appear in both train and test.
    """

    text: str                      # raw label as found in the source
    text_norm: str                 # label after Urdu canonicalization
    image: Image.Image
    source: str                    # registry key, e.g. "unb" or "synthetic"
    split_group: str               # leakage-free grouping key
    meta: dict[str, object] = field(default_factory=dict)
    qa: QaReport | None = None

    @property
    def uid(self) -> str:
        """Stable identifier: label + image content, independent of file paths."""
        return sha256_text(f"{self.split_group}\x1f{self.text_norm}")\
            + sha256_bytes(image_bytes(self.image))[:16]

    def text_sha256(self) -> str:
        return sha256_text(self.text_norm)

    def image_sha256(self) -> str:
        return sha256_bytes(image_bytes(self.image))

    def to_manifest(self, split: str) -> dict[str, object]:
        return {
            "uid": self.uid,
            "split": split,
            "source": self.source,
            "split_group": self.split_group,
            "text_sha256": self.text_sha256(),
            "image_sha256": self.image_sha256(),
            "chars": len(self.text_norm),
            "meta": {k: v for k, v in self.meta.items() if isinstance(v, (int, float, str, bool))},
        }

    def __repr__(self) -> str:  # keep dataset previews readable
        preview = self.text_norm[:40].replace("\n", " ")
        return (f"Sample(source={self.source!r}, group={self.split_group!r}, "
                f"{self.image.width}x{self.image.height}, text={preview!r})")
