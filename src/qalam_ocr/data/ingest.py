"""Reading real Urdu sources into :class:`~qalam_ocr.data.schema.Sample` objects.

Two ways in:

* :func:`iter_source` — parquet files over HTTPS (Hugging Face) or on local disk.
  Only the columns and row groups actually needed are fetched, because pyarrow
  reads a remote parquet footer and then pulls individual row groups; a 176 MB
  newspaper benchmark yields 100 samples for ~21 MB transferred instead of the
  whole file.
* :func:`iter_local_pairs` — a folder of images with sidecar ``.txt`` labels, for
  the sets that are not on the Hub (UTRSet-Real) and for privately scanned
  documents.

Both paths run the same QA gate, so a source cannot re-enter training with
different label hygiene than the rest of the pipeline.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .qa import QaStats, qa_image, qa_label
from .schema import Sample
from .sources import SourceSpec, get_source, resolve_files

__all__ = [
    "iter_parquet_rows",
    "iter_source",
    "iter_local_pairs",
    "IngestReport",
    "IMAGE_SUFFIXES",
]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def _to_image(value: Any) -> Image.Image:
    """Coerce a parquet image cell into a PIL image.

    Handles the common encodings: raw bytes, a ``{"bytes", "path"}`` struct (the
    ``datasets`` convention) and already-decoded PIL/paths.
    """
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(value))).convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    raise TypeError(f"unsupported image cell: {type(value).__name__}")


def iter_parquet_rows(
    urls: Sequence[str],
    columns: Sequence[str] | None = None,
    limit: int | None = None,
    max_row_groups: int | None = None,
    block_size: int = 8 << 20,  # larger blocks = far fewer ranged requests
) -> Iterator[dict[str, Any]]:
    """Yield rows from one or more parquet files, local or remote.

    Remote files are read with ranged HTTP requests: pyarrow fetches the footer and
    then only the row groups it needs, so ``limit`` really does limit transfer for
    datasets that store 100+ rows per row group.
    """
    import fsspec
    import pyarrow.parquet as pq

    fs = fsspec.filesystem("http", block_size=block_size) if any(
        str(url).startswith("http") for url in urls) else None
    yielded = 0

    for url in urls:
        if fs is not None and str(url).startswith("http"):
            handle = fs.open(url, "rb")
        else:
            handle = open(url, "rb")  # noqa: SIM115 - closed below
        try:
            parquet = pq.ParquetFile(handle)
            for group_index in range(parquet.num_row_groups):
                if max_row_groups is not None and group_index >= max_row_groups:
                    break
                table = parquet.read_row_group(group_index, columns=columns)
                for row in table.to_pylist():
                    yield row
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
        finally:
            handle.close()


@dataclass
class IngestReport:
    """Bookkeeping for one ingest run."""

    source: str
    samples: int = 0
    duplicates: int = 0
    qa: QaStats | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "samples": self.samples,
            "duplicates": self.duplicates,
            "qa": self.qa.to_dict() if self.qa else None,
        }


def iter_source(
    key: str,
    limit: int | None = None,
    max_row_groups: int | None = None,
    qa: bool = True,
    dedupe: bool = True,
    files: Sequence[str] | None = None,
    report: IngestReport | None = None,
) -> Iterator[Sample]:
    """Stream QA-checked samples from a registered source."""
    spec: SourceSpec = get_source(key)
    urls = list(files) if files else resolve_files(spec)
    stats = report.qa if report is not None else QaStats()
    seen: set[str] = set()

    columns = [spec.text_field, spec.image_field]
    for index, row in enumerate(iter_parquet_rows(
            urls, columns=columns, limit=limit, max_row_groups=max_row_groups)):
        label = row.get(spec.text_field)
        image_cell = row.get(spec.image_field)
        if label is None or image_cell is None:
            continue
        try:
            image = _to_image(image_cell)
        except Exception:
            stats.record_image(("unreadable",))
            continue

        group = str(row.get(spec.group_field)) if spec.group_field else f"{index}"
        sample = _build_sample(
            label=label, image=image, source=spec.key, group=group,
            meta={"row": index, "role": spec.role}, qa=qa, stats=stats)

        if sample is None:
            continue
        if dedupe and sample.text_sha256() in seen:
            if report is not None:
                report.duplicates += 1
            continue
        seen.add(sample.text_sha256())
        if report is not None:
            report.samples += 1
        yield sample


def _build_sample(label: Any, image: Image.Image, source: str, group: str,
                  meta: dict[str, Any], qa: bool, stats: QaStats) -> Sample | None:
    if qa:
        outcome = qa_label(str(label))
        stats.record_label(outcome.report)
        if outcome.report.blocking:
            return None
        ok_image, image_stats, reasons = qa_image(image)
        stats.record_image(reasons)
        if not ok_image:
            return None
        return Sample(
            text=str(label),
            text_norm=outcome.text,
            image=image,
            source=source,
            split_group=group,
            meta={**meta, **image_stats.to_dict(), "repaired": list(outcome.report.repaired)},
            qa=outcome.report,
        )
    from ..normalization import EVAL, normalize
    return Sample(
        text=str(label), text_norm=normalize(str(label), EVAL), image=image,
        source=source, split_group=group, meta=dict(meta), qa=None)


def iter_local_pairs(
    root: str | Path,
    recursive: bool = True,
    image_suffixes: Iterable[str] | None = None,
    qa: bool = True,
    report: IngestReport | None = None,
) -> Iterator[Sample]:
    """Yield samples from a folder of ``image + image.txt`` pairs.

    Used for sources that are not on the Hub (UTRSet-Real) and for a user's own
    scanned pages. The label sidecar is the image path with the suffix changed to
    ``.txt``, which is how nearly every Urdu OCR release lays its data out.
    """
    root_path = Path(root).expanduser()
    if not root_path.exists():
        raise FileNotFoundError(f"no such directory: {root_path}")
    suffixes = {s.lower() for s in (image_suffixes or IMAGE_SUFFIXES)}
    stats = report.qa if report is not None else QaStats()

    pattern = "**/*" if recursive else "*"
    for path in sorted(root_path.glob(pattern)):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        label_path = path.with_suffix(".txt")
        if not label_path.exists():
            continue
        label = label_path.read_text(encoding="utf-8-sig").strip()
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            stats.record_image(("unreadable",))
            continue

        group = str(path.parent.relative_to(root_path)).replace("\\", "/") or "."
        group = hashlib.sha256(group.encode()).hexdigest()[:12]
        sample = _build_sample(
            label=label, image=image, source="local", group=group,
            meta={"file": path.name, "dir": str(path.parent)}, qa=qa, stats=stats)
        if sample is None:
            continue
        if report is not None:
            report.samples += 1
        yield sample
