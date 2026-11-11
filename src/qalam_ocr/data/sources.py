"""Registry of real Urdu OCR sources, with roles and licence status.

Each entry records what a source is *for*: a benchmark that must stay untouched,
in-domain data that may be trained on, or a non-commercial corpus that is
evaluation-only so the published weights stay commercially usable.

Licence status is data, not an afterthought: ``commercial_ok=False`` entries are
excluded from training by the shard builder unless explicitly allowed, because a
model trained on a non-commercial corpus cannot honestly be released as
Apache-2.0.

Verified at the time of writing (paths and column names were checked against the
Hugging Face API for each repo, which is why they are spelled out here rather
than guessed at load time).
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass, field
from typing import Any
from urllib.request import urlopen

__all__ = ["SourceSpec", "SOURCES", "get_source", "resolve_files", "list_sources"]

_HF = "https://huggingface.co"


@dataclass(frozen=True)
class SourceSpec:
    key: str
    repo_id: str
    description: str
    text_field: str
    image_field: str
    role: str                     # benchmark | train | train_eval | eval_only
    license: str | None = None
    commercial_ok: bool = True
    language: str = "ur"
    script: str = "nastaliq"
    dir_patterns: tuple[tuple[str, str], ...] = ()   # (repo_dir, glob) pairs
    group_field: str | None = None
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def huggingface_url(self) -> str:
        return f"{_HF}/datasets/{self.repo_id}"

    def resolve_url(self, path: str) -> str:
        return f"{_HF}/datasets/{self.repo_id}/resolve/main/{path}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "repo_id": self.repo_id,
            "description": self.description,
            "role": self.role,
            "license": self.license,
            "commercial_ok": self.commercial_ok,
            "script": self.script,
            "url": self.huggingface_url,
            "notes": self.notes,
        }


SOURCES: dict[str, SourceSpec] = {
    s.key: s
    for s in [
        SourceSpec(
            key="unb",
            repo_id="ULRs/Urdu-Newspaper-Benchmark",
            description="829 manually annotated Urdu newspaper paragraphs, HR + 4x-upscaled LR pairs",
            text_field="transcription",
            image_field="high_resolution",
            role="benchmark",
            license=None,
            commercial_ok=False,
            script="nastaliq",
            dir_patterns=(("data", "train-*.parquet"),),
            notes=(
                "Publication benchmark (LREC 2026 'From Press to Pixels'). Licence is not "
                "stated on the dataset card, so treat as research evaluation only and keep "
                "it out of training unless you have clarification. Has a paired "
                "low_resolution column for degradation studies."
            ),
            tags=("newspaper", "paragraph", "annotation:manual", "paired_lowres"),
        ),
        SourceSpec(
            key="urdu_ocr_1m",
            repo_id="PuristanLabs1/urdu-ocr-1M",
            description="1.5M synthetic lines (499,845 Nastaliq + 1,000,160 Naskh), Chromium-rendered",
            text_field="text",
            image_field="image",
            role="train",
            license="mit",
            commercial_ok=True,
            script="nastaliq",
            dir_patterns=(("nastaliq", "train-*.parquet"), ("data", "train-*.parquet")),
            group_field="filename",
            notes=(
                "MIT licensed, so usable for commercial training. Nastaliq images are "
                "normalised to 64px height and use one font (Jameel Noori), so they are "
                "excellent volume but poor font coverage - pair with our own renderer."
            ),
            tags=("synthetic", "line", "font:1"),
        ),
        SourceSpec(
            key="urdu_pages",
            repo_id="Ali000007/Urdu-Ocr-Dataset",
            description="50,000 synthetic full book pages of Urdu poetry with exact transcriptions",
            text_field="text",
            image_field="image",
            role="train",
            license="cc-by-4.0",
            commercial_ok=True,
            script="nastaliq",
            dir_patterns=(("data", "train-*.parquet"),),
            notes=(
                "Page-level layout data (right-aligned couplets, margins, page numbers) with "
                "three paper backgrounds. Single font again, so use for layout, not for "
                "font robustness."
            ),
            tags=("synthetic", "page", "font:1"),
        ),
        SourceSpec(
            key="utrset_real",
            repo_id="abdur75648/UTRSet-Real",
            description="11,000+ manually annotated real printed Urdu lines (UTRNet paper)",
            text_field="text",
            image_field="image",
            role="train_eval",
            license="research",
            commercial_ok=False,
            script="nastaliq",
            dir_patterns=(),
            notes=(
                "Re-checked: abdur75648/UTRSet-Real and its HF mirrors (patrickjaneeee123, "
                "UTRSet-Synth) contain only README + .gitattributes, so there is nothing to "
                "download. The canonical copy ships with the UTRNet project. Use "
                "`qalam-data ingest local <dir>` with image + .txt pairs. Real printed-line "
                "substitutes that *are* fetchable today: qaari_news (real news "
                "transcriptions) and the UPTI 2.0 text corpus for our own rendering."
            ),
            tags=("real", "line", "annotation:manual"),
        ),
        SourceSpec(
            key="qaari_news",
            repo_id="oddadmix/qaari-0.1-ocr-urdu-news-dataset-small",
            description="28,742 rendered Urdu news paragraphs whose transcriptions are real "
                        "newsroom text (the Qaari-0.1 OCR model's own training split)",
            text_field="text",
            image_field="image",
            role="train",
            license="mit",
            commercial_ok=True,
            script="nastaliq",
            dir_patterns=(("data", "train-*.parquet"),),
            notes=(
                "MIT licensed. Images are synthetic renderings of genuine Urdu news prose "
                "(right-aligned paragraphs on a plain background), served as URLs on a "
                "third-party object store rather than embedded bytes - the ingest reader "
                "fetches them over http. Because this is the upstream model's training "
                "split, the paired *_eval entry below is the only honest way to check "
                "its published CER of 0.029."
            ),
            tags=("news", "paragraph", "synthetic_render", "real_transcriptions"),
        ),
        SourceSpec(
            key="qaari_news_eval",
            repo_id="oddadmix/qaari-0.1-ocr-urdu-news-dataset-small",
            description="3,593 held-out paragraphs from the Qaari-0.1 news set (benchmark)",
            text_field="text",
            image_field="image",
            role="benchmark",
            license="mit",
            commercial_ok=True,
            script="nastaliq",
            dir_patterns=(("data", "test-*.parquet"),),
            notes=(
                "The upstream test split. Kept separate from qaari_news by role so it can "
                "never be trained on: it is the only set on which Qaari-0.1's own numbers "
                "can be reproduced."
            ),
            tags=("news", "paragraph", "held_out", "in_domain"),
        ),
        SourceSpec(
            key="uocr_multi",
            repo_id="mahwizzzz/urocr",
            description="40,769 mixed print/scan/synthetic Urdu pairs (Proxima AI)",
            text_field="text",
            image_field="image",
            role="eval_only",
            license="cc-by-nc-sa-4.0",
            commercial_ok=False,
            script="mixed",
            dir_patterns=(("data", "*.parquet"),),
            notes=(
                "Non-commercial licence and gated access. Useful as an extra evaluation "
                "set; excluded from training by default to keep released weights "
                "commercially usable."
            ),
            tags=("mixed", "gated"),
        ),
    ]
}


def get_source(key: str) -> SourceSpec:
    if key not in SOURCES:
        raise KeyError(f"unknown source {key!r}; known: {', '.join(sorted(SOURCES))}")
    return SOURCES[key]


def list_sources() -> list[dict[str, Any]]:
    """Registry as JSON-friendly rows (used by the CLI)."""
    return [spec.to_dict() for spec in SOURCES.values()]


def _list_repo_dir(repo_id: str, directory: str, timeout: int = 60) -> list[str]:
    url = f"{_HF}/api/datasets/{repo_id}/tree/main/{directory}"
    with urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed host
        payload = json.loads(response.read())
    return [item["path"] for item in payload if item.get("type") == "file"]


def resolve_files(spec: SourceSpec, pattern: str | None = None) -> list[str]:
    """Resolve the dataset's parquet files to direct download URLs.

    Directory listings come from the Hugging Face API and are filtered by the
    registry globs, so a repo layout change surfaces as an explicit "no files
    matched" error instead of a silent empty dataset.
    """
    files: list[str] = []
    for directory, glob_pattern in spec.dir_patterns:
        # Globs are written relative to the directory, so compare against the full
        # repo-relative path ("data/train-00000-....parquet"), not the basename.
        full_pattern = f"{directory.rstrip('/')}/{glob_pattern}"
        for path in _list_repo_dir(spec.repo_id, directory):
            matches = fnmatch.fnmatch(path, full_pattern) or fnmatch.fnmatch(path, glob_pattern)
            if matches and path not in files:
                files.append(path)
    if pattern:
        files = [path for path in files if fnmatch.fnmatch(path, pattern)]
    if not files:
        raise FileNotFoundError(
            f"no parquet files matched for {spec.key!r} ({spec.repo_id}); "
            "the upstream repo layout may have changed")
    return [spec.resolve_url(path) for path in sorted(files)]


def resolve_nastaliq_files(spec: SourceSpec) -> list[str]:
    """Convenience for the 1M-line dataset: only the Nastaliq shards."""
    return resolve_files(spec, pattern="nastaliq/*")
