"""Data pipeline: real-source ingest, synthetic rendering, QA, splits, shards."""

from __future__ import annotations

from .augment import DegradeSpec, degrade, random_degrade_spec
from .build_shards import (
    INSTRUCTION,
    TRAINING_ROLES,
    ShardSummary,
    ShardWriter,
    to_chat_record,
    training_allowed,
    validate_record,
    write_dataset,
    write_eval_set,
)
from .corpora import BUILTIN_SENTENCES, MIXED_SCRIPT_TOKENS, corpus_stats, iter_texts
from .fonts import (
    FONTS,
    CoverageReport,
    FontInfo,
    FontUnavailable,
    available_fonts,
    check_coverage,
    install_fonts,
    load_font,
    missing_codepoints,
)
from .generate import SyntheticPlan, generate_synthetic
from .ingest import IngestReport, iter_local_pairs, iter_parquet_rows, iter_source
from .qa import LabelOutcome, QaStats, qa_image, qa_label
from .render import (
    RenderedItem,
    RenderError,
    RenderStyle,
    random_style,
    render_form,
    render_page,
    render_table,
    render_text,
    wrap_rtl,
)
from .schema import ImageQa, QaReport, Sample
from .sources import SOURCES, SourceSpec, get_source, list_sources, resolve_files
from .splits import Manifest, ManifestEntry, ManifestError, SplitRatios, assign_split

__all__ = [
    "DegradeSpec",
    "degrade",
    "random_degrade_spec",
    "INSTRUCTION",
    "ShardSummary",
    "ShardWriter",
    "to_chat_record",
    "training_allowed",
    "validate_record",
    "write_dataset",
    "write_eval_set",
    "TRAINING_ROLES",
    "BUILTIN_SENTENCES",
    "MIXED_SCRIPT_TOKENS",
    "corpus_stats",
    "iter_texts",
    "FONTS",
    "CoverageReport",
    "FontInfo",
    "FontUnavailable",
    "available_fonts",
    "check_coverage",
    "install_fonts",
    "load_font",
    "missing_codepoints",
    "SyntheticPlan",
    "generate_synthetic",
    "IngestReport",
    "iter_local_pairs",
    "iter_parquet_rows",
    "iter_source",
    "LabelOutcome",
    "QaStats",
    "qa_image",
    "qa_label",
    "RenderedItem",
    "RenderError",
    "RenderStyle",
    "random_style",
    "render_form",
    "render_page",
    "render_table",
    "render_text",
    "wrap_rtl",
    "ImageQa",
    "QaReport",
    "Sample",
    "SOURCES",
    "SourceSpec",
    "get_source",
    "list_sources",
    "resolve_files",
    "Manifest",
    "ManifestEntry",
    "ManifestError",
    "SplitRatios",
    "assign_split",
]
