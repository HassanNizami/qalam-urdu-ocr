"""Synthetic Urdu document generation.

Composes the pieces: a text pool, a font, a layout, a degradation recipe, then the
QA gate. Everything is seeded, so ``(plan, seed)`` reproduces a dataset exactly —
which is what lets a manifest stay valid across rebuilds.

Layouts are weighted because the failure modes are not equally common in the wild:
most text is wrapped lines and paragraphs, while tables and forms are rarer but
disproportionately hard for a 2B VLM (right-to-left cell order with left-to-right
digits inside them).
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .augment import degrade, random_degrade_spec
from .corpora import MIXED_SCRIPT_TOKENS, iter_texts
from .fonts import FONTS, available_fonts
from .provenance import corpus_digest
from .qa import QaStats, qa_image, qa_label
from .render import (
    RenderedItem,
    RenderError,
    RenderStyle,
    random_style,
    render_form,
    render_page,
    render_table,
    render_text,
)
from .schema import Sample, sha256_text

__all__ = ["SyntheticPlan", "generate_synthetic", "LAYOUT_WEIGHTS"]

_GENERATOR_SCHEMA_VERSION = "qalam-generate-synthetic/v1"

LAYOUT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("line", 0.34),
    ("paragraph", 0.26),
    ("page", 0.14),
    ("table", 0.13),
    ("form", 0.07),
    ("mixed", 0.06),
)

_FORM_FIELDS: tuple[tuple[str, str], ...] = (
    ("نام", "محمد اسلم"),
    ("ولدیت", "عبدالرحمان"),
    ("شناختی کارڈ نمبر", "35202-1234567-8"),
    ("تاریخ", "15 مارچ 2026ء"),
    ("رقم", "14,500 روپے"),
    ("دستخط", "بہ دستخط درخواست دہندہ"),
)
_FORM_TITLES = ("داخلہ فارم", "درخواست فارم", "ادائیگی رسید", "کھاتہ گوشوار")


@dataclass
class SyntheticPlan:
    """How much synthetic data, which fonts, and how degraded."""

    count: int = 200
    seed: int = 0
    fonts: Sequence[str] | None = None
    severity: float = 1.0
    degrade_probability: float = 0.85
    layouts: Sequence[tuple[str, float]] = LAYOUT_WEIGHTS
    size_range: tuple[int, int] = (18, 42)
    max_attempts: int = 3

    def resolved_fonts(self) -> list[str]:
        if self.fonts:
            missing = [key for key in self.fonts if key not in FONTS]
            if missing:
                raise KeyError(f"unknown fonts: {missing}")
            return list(self.fonts)
        installed = available_fonts()
        if not installed:
            from .fonts import font_dir
            raise FileNotFoundError(
                "no Urdu fonts installed; run `qalam-data fonts --install` "
                f"(cache: {font_dir()})")
        return installed


def _pick_layout(rng: random.Random, weights: Sequence[tuple[str, float]]) -> str:
    names = [name for name, _ in weights]
    probs = [weight for _, weight in weights]
    return rng.choices(names, weights=probs, k=1)[0]


def _sentences(rng: random.Random, pool: Sequence[str], count: int) -> list[str]:
    if not pool:
        raise ValueError("text pool is empty")
    return [rng.choice(pool) for _ in range(count)]


def _mixed_line(rng: random.Random, pool: Sequence[str]) -> str:
    """A sentence with a Latin/number fragment spliced in, as real documents have."""
    sentence = rng.choice(pool).rstrip("۔")
    token = rng.choice(MIXED_SCRIPT_TOKENS)
    if rng.random() < 0.5:
        return f"{token} {sentence}۔"
    words = sentence.split()
    insert_at = rng.randint(1, max(1, len(words) - 1))
    words.insert(insert_at, token)
    return " ".join(words) + "۔"


def _render_one(layout: str, rng: random.Random, style: RenderStyle,
                pool: Sequence[str]) -> RenderedItem:
    if layout == "line":
        return render_text(_mixed_line(rng, pool) if rng.random() < 0.25
                           else rng.choice(pool), style.with_(max_width=None))
    if layout == "paragraph":
        return render_text(" ".join(_sentences(rng, pool, rng.randint(2, 5))), style)
    if layout == "mixed":
        return render_text("\n".join(_sentences(rng, pool, rng.randint(2, 3))),
                           style.with_(align="right"))
    if layout == "page":
        columns = rng.randint(2, 3)
        return render_page(
            column_texts=[" ".join(_sentences(rng, pool, rng.randint(2, 4)))
                          for _ in range(columns)],
            style=style.with_(max_width=rng.choice([760, 860, 960])),
            headline=rng.choice(pool),
        )
    if layout == "table":
        rows = [["رقم", "تفصیل", "رقم (روپے)"]]
        for index in range(rng.randint(2, 5)):
            rows.append([
                str(index + 1),
                rng.choice(pool).split("۔")[0][:32],
                f"{rng.randint(100, 90000):,}",
            ])
        return render_table(rows, style.with_(font_size=max(16, style.font_size - 4)))
    if layout == "form":
        fields = rng.sample(_FORM_FIELDS, k=rng.randint(3, len(_FORM_FIELDS)))
        return render_form(fields, style, title=rng.choice(_FORM_TITLES))
    raise ValueError(f"unknown layout {layout!r}")


def generate_synthetic(
    plan: SyntheticPlan,
    pool: Sequence[str] | None = None,
    stats: QaStats | None = None,
) -> Iterator[Sample]:
    """Yield *plan.count* rendered, degraded, QA-checked synthetic samples.

    A sample whose render fails QA (blank after over-degradation, missing glyphs)
    is retried with the next RNG draw instead of being emitted broken; the attempt
    counter is bounded so a bad configuration fails loudly rather than spinning.
    """
    texts = list(pool) if pool is not None else list(iter_texts())
    fonts = plan.resolved_fonts()
    # Provenance binds the exact ordered pool the renderer may draw from. The
    # empty-result path must not require a nonempty corpus or validate one.
    corpus = corpus_digest(texts) if plan.count > 0 else None
    rng = random.Random(plan.seed)
    stats = stats or QaStats()
    produced = 0
    attempts = 0
    max_total_attempts = max(plan.count * plan.max_attempts, plan.count + 50)

    while produced < plan.count and attempts < max_total_attempts:
        attempts += 1
        layout = _pick_layout(rng, plan.layouts)
        style = random_style(rng, fonts=fonts, size_range=plan.size_range)
        sample_seed = rng.randrange(1 << 30)
        try:
            item = _render_one(layout, rng, style, texts)
        except RenderError:
            continue

        image = item.image
        degradation = None
        if rng.random() < plan.degrade_probability:
            degradation = random_degrade_spec(rng, severity=plan.severity)
            image = degrade(image, degradation, seed=sample_seed)

        outcome = qa_label(item.text)
        stats.record_label(outcome.report)
        if outcome.report.blocking:
            continue
        ok_image, image_stats, reasons = qa_image(image)
        stats.record_image(reasons)
        if not ok_image:
            continue

        meta = {
            **item.meta,
            **image_stats.to_dict(),
            "degradation": degradation.__dict__ if degradation else None,
            "seed": sample_seed,
            "synthetic": True,
            "generator_schema_version": _GENERATOR_SCHEMA_VERSION,
            "plan_seed": plan.seed,
            "corpus_schema_version": corpus.schema_version,
            "corpus_sha256": corpus.sha256,
            "corpus_document_count": corpus.document_count,
            "corpus_codepoint_count": corpus.codepoint_count,
            "corpus_utf8_byte_count": corpus.utf8_byte_count,
            "font_sha256": FONTS[style.font_key].sha256,
        }
        # Group by text, not by sample: the same sentence rendered in two fonts must
        # not straddle train/test, or the test set measures memorised strings.
        group = "synth-" + sha256_text(outcome.text)[:16]
        yield Sample(
            text=item.text,
            text_norm=outcome.text,
            image=image,
            source="synthetic",
            split_group=group,
            meta=meta,
            qa=outcome.report,
        )
        produced += 1

    if produced < plan.count:
        raise RenderError(
            "synthetic generation exhausted "
            f"requested={plan.count} produced={produced} attempts={attempts}"
        )
