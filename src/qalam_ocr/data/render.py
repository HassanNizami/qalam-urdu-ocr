"""Synthetic Urdu document rendering with correct RTL shaping.

Rendering strategy
------------------
Pillow is used with its **Raqm** layout engine, which is HarfBuzz (shaping) plus
FriBiDi (bidirectional ordering) — the same stack a browser uses for
``dir="rtl"`` text. That is what produces authentic Nastaliq cascading ligatures
and vertical stacking; drawing character by character does not, which is why many
synthetic Urdu datasets look plausible and train badly.

Two guards run before anything is emitted:

1. **Coverage** — every drawable character in the label must exist in the font's
   cmap. A missing glyph would render a ``.notdef`` box while the label still
   claims the letter, teaching the model to read boxes as text.
2. **Clipping** — Nastaliq descends far below the nominal line box, so the canvas
   is measured from real glyph bounds and grown if ink reaches an edge.

Layouts target the failure modes we actually need data for: plain lines, book
paragraphs, multi-column newspaper pages, tables and key/value forms.
"""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from .fonts import FONTS, FontUnavailable, check_coverage, load_font

__all__ = [
    "RenderStyle",
    "RenderedItem",
    "RenderError",
    "render_text",
    "render_page",
    "render_table",
    "render_form",
    "random_style",
    "wrap_rtl",
    "NASTALIQ_FONTS",
    "NASKH_FONTS",
]

NASTALIQ_FONTS = tuple(k for k, f in FONTS.items() if f.is_nastaliq)
NASKH_FONTS = tuple(k for k, f in FONTS.items() if not f.is_nastaliq)

Align = Literal["right", "center"]


class RenderError(RuntimeError):
    """Raised when a label cannot be rendered faithfully (e.g. missing glyphs)."""


@dataclass(frozen=True)
class RenderStyle:
    """Everything that determines the look of a rendered sample."""

    font_key: str
    font_size: int = 28
    line_spacing: float = 1.75     # Nastaliq needs generous leading
    padding: int = 14
    max_width: int | None = None
    align: Align = "right"
    paper: tuple[int, int, int] = (250, 248, 242)
    ink: tuple[int, int, int] = (24, 22, 20)
    margin: int = 0

    def with_(self, **changes: object) -> RenderStyle:
        from dataclasses import replace
        return replace(self, **changes)


@dataclass
class RenderedItem:
    """A rendered image plus the exact ground truth it depicts."""

    image: Image.Image
    text: str                       # ground truth, layout-aware (newlines preserved)
    meta: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "width": self.image.width,
            "height": self.image.height,
            **self.meta,
        }


# --------------------------------------------------------------------------
# Shaping helpers
# --------------------------------------------------------------------------

def _draw_text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
               font: ImageFont.FreeTypeFont, fill: tuple[int, int, int],
               anchor: str = "rs") -> None:
    """Draw one RTL line. ``direction="rtl"`` enables FriBiDi reordering."""
    draw.text(xy, text, font=font, fill=fill, anchor=anchor,
              direction="rtl", language="ur")


def _measure(font: ImageFont.FreeTypeFont, text: str) -> float:
    return font.getlength(text, direction="rtl", language="ur")


def wrap_rtl(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[str]:
    """Greedy word wrap for RTL text using real shaped widths.

    Widths are measured on the shaped line, not per character, because Nastaliq
    ligatures change the advance width of a whole word.
    """
    if max_width <= 0:
        return [text]
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if _measure(font, candidate) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def _assert_covered(style: RenderStyle, text: str) -> None:
    report = check_coverage(style.font_key, text)
    if not report.ok:
        raise RenderError(
            f"font {style.font_key!r} cannot render {report.missing_codepoints}; "
            "the label would train the model on missing-glyph boxes")


def _ink_bbox(image: Image.Image, paper: tuple[int, int, int]) -> tuple[int, int, int, int] | None:
    """Bounding box of non-paper pixels, or None when nothing was drawn."""
    diff = Image.new("L", image.size)
    # Difference from the paper color, thresholded, gives a cheap ink mask.
    gray = image.convert("L")
    background = int(0.299 * paper[0] + 0.587 * paper[1] + 0.114 * paper[2])
    mask = gray.point(lambda v: 255 if abs(v - background) > 24 else 0)
    diff.paste(mask)
    return diff.getbbox()


def _touches_edge(bbox: tuple[int, int, int, int], size: tuple[int, int],
                  slack: int = 1) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= slack or y0 <= slack or x1 >= size[0] - slack or y1 >= size[1] - slack


def _crop_to_ink(image: Image.Image, style: RenderStyle) -> Image.Image:
    bbox = _ink_bbox(image, style.paper)
    if bbox is None:
        raise RenderError("nothing was drawn (blank render)")
    x0, y0, x1, y1 = bbox
    pad = style.padding
    return image.crop((max(0, x0 - pad), max(0, y0 - pad),
                       min(image.width, x1 + pad), min(image.height, y1 + pad)))


# --------------------------------------------------------------------------
# Line / paragraph rendering
# --------------------------------------------------------------------------

def render_text(text: str, style: RenderStyle, max_attempts: int = 3) -> RenderedItem:
    """Render a line or paragraph and return it with its exact ground truth.

    The canvas grows if glyphs would be clipped, because Nastaliq's stacked
    descenders routinely overflow nominal line metrics.
    """
    text = unicodedata.normalize("NFC", text)
    if not text.strip():
        raise RenderError("cannot render empty text")
    _assert_covered(style, text)

    font = load_font(style.font_key, style.font_size)
    ascent, descent = font.getmetrics()
    line_height = int(round((ascent + descent) * style.line_spacing))

    lines = wrap_rtl(text, font, style.max_width) if style.max_width else text.split("\n")
    widest = max(_measure(font, line) for line in lines) if lines else 0.0
    gutter = 2 * style.padding + 2 * style.margin
    width = int(round(widest)) + gutter if style.max_width is None \
        else int(style.max_width) + gutter
    height = len(lines) * line_height + 2 * style.padding + 2 * style.margin

    image = Image.new("RGB", (max(16, width), max(16, height)), style.paper)
    draw = ImageDraw.Draw(image)
    right = image.width - style.padding - style.margin
    for index, line in enumerate(lines):
        baseline = style.padding + style.margin + ascent + index * line_height
        if style.align == "center":
            x = image.width / 2
            anchor = "ms"
        else:
            x = right
            anchor = "rs"
        _draw_text(draw, (x, baseline), line, font, style.ink, anchor=anchor)

    bbox = _ink_bbox(image, style.paper)
    if bbox and _touches_edge(bbox, image.size) and max_attempts > 1:
        grown = style.with_(
            padding=style.padding + 6,
            line_spacing=style.line_spacing * 1.06,
        )
        return render_text(text, grown, max_attempts=max_attempts - 1)

    cropped = _crop_to_ink(image, style)
    return RenderedItem(
        image=cropped,
        text="\n".join(lines),
        meta={
            "layout": "text",
            "font": style.font_key,
            "font_size": style.font_size,
            "lines": len(lines),
            "wrapped": style.max_width is not None,
            "align": style.align,
        },
    )


# --------------------------------------------------------------------------
# Page layout: headline + right-to-left columns
# --------------------------------------------------------------------------

def render_page(
    column_texts: Sequence[str],
    style: RenderStyle,
    headline: str | None = None,
    gutter_ratio: float = 0.035,
    rule: bool = True,
) -> RenderedItem:
    """Render a multi-column page. Ground truth follows right-to-left column order.

    ``column_texts`` is given in reading order (first element is the rightmost
    column), and the returned text preserves that order so the model learns the
    layout convention rather than a left-to-right assumption.
    """
    if not column_texts:
        raise RenderError("a page needs at least one column")
    for text in column_texts:
        _assert_covered(style, text)
    if headline:
        _assert_covered(style, headline)

    body_font = load_font(style.font_key, style.font_size)
    head_font = load_font(style.font_key, int(style.font_size * 1.45))
    ascent, descent = body_font.getmetrics()
    line_height = int(round((ascent + descent) * style.line_spacing))

    page_width = int(style.max_width or 900)
    columns = len(column_texts)
    # Column geometry must come from the *usable* width (page minus padding), or the
    # leftmost column's text runs off the canvas and gets cropped.
    usable = page_width - 2 * style.padding
    gutter = int(usable * gutter_ratio)
    col_width = int((usable - gutter * (columns - 1)) / columns)
    if col_width < 60:
        raise RenderError("columns are too narrow; increase page width or reduce column count")

    head_lines = wrap_rtl(headline, head_font, usable) if headline else []
    head_line_h = int(round((head_font.getmetrics()[0] + head_font.getmetrics()[1]) * 1.35))
    head_height = len(head_lines) * head_line_h
    top = style.padding + style.margin
    rule_height = 6 if (headline and rule) else 0

    column_lines = [wrap_rtl(text, body_font, col_width) for text in column_texts]
    tallest = max(len(lines) for lines in column_lines)
    body_height = tallest * line_height
    height = top * 2 + head_height + rule_height + body_height

    image = Image.new("RGB", (page_width + 2 * style.margin, height), style.paper)
    draw = ImageDraw.Draw(image)

    if head_lines:
        y = top
        for line in head_lines:
            _draw_text(draw, (image.width - top, y + head_font.getmetrics()[0]),
                       line, head_font, style.ink, anchor="rs")
            y += head_line_h
        if rule:
            draw.rectangle([top, y + 2, image.width - top, y + 5], fill=style.ink)

    body_top = top + head_height + rule_height
    for col_index, lines in enumerate(column_lines):
        # Rightmost column is drawn first (RTL reading order).
        x_right = image.width - style.margin - style.padding - col_index * (col_width + gutter)
        for row, line in enumerate(lines):
            baseline = body_top + ascent + row * line_height
            _draw_text(draw, (x_right, baseline), line, body_font, style.ink, anchor="rs")

    bbox = _ink_bbox(image, style.paper)
    if bbox and _touches_edge(bbox, image.size) and style.padding < 40:
        return render_page(column_texts, style.with_(padding=style.padding + 10),
                           headline=headline, gutter_ratio=gutter_ratio, rule=rule)

    cropped = _crop_to_ink(image, style)
    truth = (f"{headline}\n\n" if headline else "") + "\n\n".join(
        "\n".join(lines) for lines in column_lines)
    return RenderedItem(
        image=cropped,
        text=truth,
        meta={
            "layout": "page",
            "font": style.font_key,
            "font_size": style.font_size,
            "columns": columns,
            "headline": bool(headline),
            "lines": sum(len(lines) for lines in column_lines),
        },
    )


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def render_table(rows: Sequence[Sequence[str]], style: RenderStyle,
                 header: bool = True) -> RenderedItem:
    """Render a grid table; ground truth is a Markdown table.

    Urdu tables are a genuine failure mode for VLMs — right-to-left column order
    with left-to-right digits inside cells — so they get explicit training data.
    """
    if not rows or not rows[0]:
        raise RenderError("a table needs at least one row and one column")
    cell_texts = [unicodedata.normalize("NFC", str(cell)) for row in rows for cell in row]
    for cell in cell_texts:
        _assert_covered(style, cell)

    width_count = max(len(row) for row in rows)
    font = load_font(style.font_key, style.font_size)
    ascent, descent = font.getmetrics()
    cell_pad = max(6, style.font_size // 3)
    row_height = ascent + descent + 2 * cell_pad

    col_widths: list[int] = []
    for col in range(width_count):
        widest = max((_measure(font, str(rows[r][col])) for r in range(len(rows))
                      if col < len(rows[r])), default=0.0)
        col_widths.append(int(widest) + 2 * cell_pad)

    table_width = sum(col_widths)
    table_height = row_height * len(rows)
    image = Image.new(
        "RGB",
        (table_width + 2 * style.padding, table_height + 2 * style.padding),
        style.paper,
    )
    draw = ImageDraw.Draw(image)

    # Borders first, then text, so glyphs sit on top of the rules.
    for r in range(len(rows) + 1):
        y = style.padding + r * row_height
        draw.line([style.padding, y, style.padding + table_width, y], fill=style.ink, width=2)
    x = style.padding
    for width in [*col_widths]:
        draw.line([x, style.padding, x, style.padding + table_height], fill=style.ink, width=2)
        x += width
    draw.line([x, style.padding, x, style.padding + table_height], fill=style.ink, width=2)
    if header and len(rows) > 1:
        draw.rectangle(
            [style.padding, style.padding, style.padding + table_width,
             style.padding + row_height], outline=None, fill=None)
        draw.line([style.padding, style.padding + row_height,
                   style.padding + table_width, style.padding + row_height],
                  fill=style.ink, width=3)

    for r, row in enumerate(rows):
        x_right = style.padding + table_width
        for c in range(width_count):
            x_right -= col_widths[c]
            cell = str(row[c]) if c < len(row) else ""
            baseline = style.padding + r * row_height + cell_pad + ascent
            _draw_text(draw, (x_right + col_widths[c] - cell_pad, baseline),
                       cell, font, style.ink, anchor="rs")

    cropped = _crop_to_ink(image, style)
    truth = _markdown_table(rows, width_count)
    return RenderedItem(
        image=cropped,
        text=truth,
        meta={
            "layout": "table",
            "font": style.font_key,
            "font_size": style.font_size,
            "rows": len(rows),
            "cols": width_count,
        },
    )


def _markdown_table(rows: Sequence[Sequence[str]], width_count: int) -> str:
    def fmt(row: Sequence[str]) -> str:
        cells = [str(row[i]) if i < len(row) else "" for i in range(width_count)]
        return "| " + " | ".join(cells) + " |"
    lines = [fmt(rows[0]), "|" + " --- |" * width_count]
    lines.extend(fmt(row) for row in rows[1:])
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Forms (key/value)
# --------------------------------------------------------------------------

def render_form(fields: Sequence[tuple[str, str]], style: RenderStyle,
                title: str | None = None) -> RenderedItem:
    """Render a key/value form; ground truth is ``key: value`` per line."""
    if not fields:
        raise RenderError("a form needs at least one field")
    for key, value in fields:
        _assert_covered(style, key)
        _assert_covered(style, value)
    if title:
        _assert_covered(style, title)

    font = load_font(style.font_key, style.font_size)
    title_font = load_font(style.font_key, int(style.font_size * 1.3))
    ascent, descent = font.getmetrics()
    row_height = int(round((ascent + descent) * style.line_spacing))

    key_width = max(_measure(font, key) for key, _ in fields)
    value_width = max(_measure(font, value) for _, value in fields)
    width = int(key_width + value_width + 90)
    title_height = (title_font.getmetrics()[0] + title_font.getmetrics()[1]) if title else 0
    height = len(fields) * row_height + title_height + 3 * style.padding

    image = Image.new("RGB", (width + 2 * style.padding, height), style.paper)
    draw = ImageDraw.Draw(image)

    y = style.padding
    if title:
        _draw_text(draw, (width + style.padding, y + title_font.getmetrics()[0]),
                   title, title_font, style.ink, anchor="rs")
        y += title_height

    right = width + style.padding
    for key, value in fields:
        baseline = y + ascent
        _draw_text(draw, (right, baseline), f"{key}:", font, style.ink, anchor="rs")
        value_right = right - int(key_width) - 40
        _draw_text(draw, (value_right, baseline), value, font, style.ink, anchor="rs")
        # Dotted leader so the eye connects label and value, like a real form.
        line_y = baseline + descent // 2
        draw.line([style.padding, line_y, value_right - int(value_width) - 6, line_y],
                  fill=style.ink, width=1)
        y += row_height

    cropped = _crop_to_ink(image, style)
    truth = "\n".join(f"{key}: {value}" for key, value in fields)
    return RenderedItem(
        image=cropped,
        text=truth,
        meta={
            "layout": "form",
            "font": style.font_key,
            "font_size": style.font_size,
            "fields": len(fields),
        },
    )


# --------------------------------------------------------------------------
# Random styles for data generation
# --------------------------------------------------------------------------

def random_style(
    rng: random.Random,
    fonts: Sequence[str] | None = None,
    size_range: tuple[int, int] = (18, 42),
    width_range: tuple[int, int] = (420, 1100),
    single_line_probability: float = 0.35,
) -> RenderStyle:
    """Sample a plausible style: font, size, width, paper and ink tint.

    Varying paper and ink per sample matters: it stops the model from learning
    "cream background = Urdu" shortcuts.
    """
    unknown = [key for key in (fonts or ()) if key not in FONTS]
    if unknown:
        raise KeyError(f"unknown font key(s): {unknown}; known: {', '.join(sorted(FONTS))}")
    keys = list(fonts) if fonts else list(FONTS)
    if not keys:
        raise FontUnavailable("no fonts available for random styling")

    paper_tint = rng.choice([
        (250, 248, 242), (247, 244, 236), (252, 251, 247),
        (243, 239, 228), (255, 255, 255),
    ])
    ink = rng.choice([(24, 22, 20), (15, 15, 18), (40, 34, 30), (10, 20, 40)])
    low, high = width_range
    max_width = None if rng.random() < single_line_probability \
        else rng.randint(int(low), int(high))
    return RenderStyle(
        font_key=rng.choice(keys),
        font_size=rng.randint(*size_range),
        line_spacing=rng.uniform(1.6, 2.0),
        padding=rng.randint(10, 22),
        max_width=max_width,
        align="right" if rng.random() < 0.85 else "center",
        paper=paper_tint,
        ink=ink,
    )
