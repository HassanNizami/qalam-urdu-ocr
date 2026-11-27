"""Canonicalization of Urdu text for OCR training and evaluation.

An OCR score is only as meaningful as the text normalization behind it. Urdu is
especially prone to silent mismatch: the same word can be typed with Arabic
keyboard letters (``ي`` ``ك`` ``ه``) or Urdu ones (``ی`` ``ک`` ``ہ``), legacy PDF
extraction produces Arabic presentation forms, and ground-truth files often carry
a UTF-8 byte-order mark. Folding all of that away before scoring prevents a model
from being penalized for encoding artifacts rather than reading errors.

This module is deliberately dependency-free (stdlib only) so that it can run
inside a data-generation worker, an evaluation harness, or an MCP server without
pulling in PyTorch.

Presets
-------
``RAW``      Minimal cleanup only: BOM removal, NFC, presentation-form unfolding.
             Use when you want to show surface (unnormalized) error rates.
``EVAL``     The primary scoring preset: RAW plus Arabic-to-Urdu codepoint
             folding, kashida removal and whitespace repair. Diacritics are kept
             (so scores stay diacritic-sensitive) and digit style is preserved.
``LENIENT``  Secondary/ablation preset: EVAL plus diacritic stripping and digits
             folded to ASCII. Report it *alongside* EVAL, never instead of it.

Notes on choices that are easy to get wrong
-------------------------------------------
* ``ھ`` (U+06BE, do-chashmi heh) is *not* merged into ``ہ`` (U+06C1). It marks
  aspiration (``بھائی``, ``پھول``) and is a distinct phoneme; folding it lowers
  measured error by destroying information.
* ``ة``, ``ؤ``, ``ئ`` and ``ۃ`` are left alone by default and reported as
  diagnostics, because folding them is a linguistic decision, not an encoding fix.
* ``ے`` (barree yeh), ``ں`` (noon ghunna) and ``ۂ`` are valid Urdu and preserved.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

__all__ = [
    "DigitStyle",
    "NormalizationConfig",
    "RAW",
    "EVAL",
    "LENIENT",
    "COLLAPSED",
    "PRESETS",
    "JIWER_COMPAT",
    "normalize",
    "normalize_digits",
    "strip_diacritics",
    "fold_arabic_variants",
    "diagnose",
    "Diagnostic",
    "is_canonical",
]

DigitStyle = Literal["preserve", "ascii", "urdu"]

# --------------------------------------------------------------------------
# Codepoint tables
# --------------------------------------------------------------------------

BOM = "\ufeff"
TATWEEL = "\u0640"          # kashida / tatweel
ZWNJ = "\u200c"             # zero-width non-joiner
ZWJ = "\u200d"              # zero-width joiner
ZWNBSP = BOM

# Arabic harakat: fathatan .. sukun (U+064B..U+0652)
_HARAKAT = "".join(chr(cp) for cp in range(0x064B, 0x0653))
# Quranic annotation marks, maddah, hamza above/below, superscript alef
_QURANIC = "".join(chr(cp) for cp in range(0x0653, 0x0660)) + "\u0670"
DIACRITICS: frozenset[str] = frozenset(_HARAKAT + _QURANIC)

# Arabic-keyboard letters and their Urdu equivalents.
_ARABIC_TO_URDU: dict[str, str] = {
    "\u064a": "\u06cc",   # ARABIC YEH            -> URDU CHOTI YEH
    "\u0649": "\u06cc",   # ARABIC ALEF MAKSURA   -> URDU CHOTI YEH
    "\u06d0": "\u06cc",   # PASHTO E              -> URDU CHOTI YEH
    "\u0643": "\u06a9",   # ARABIC KAF            -> URDU KEHEH
    "\u0647": "\u06c1",   # ARABIC HEH            -> URDU HEH GOAL
    "\u06d5": "\u06c1",   # ARABIC LETTER AE      -> URDU HEH GOAL
    "\u0623": "\u0627",   # ALEF WITH HAMZA ABOVE -> ALEF
    "\u0625": "\u0627",   # ALEF WITH HAMZA BELOW -> ALEF
    "\u0671": "\u0627",   # ALEF WASLA            -> ALEF
    "\u06c1": "\u06c1",   # identity (documented: kept canonical)
}

# Reported by diagnose() but not folded automatically.
_REVIEW_CHARS: dict[str, str] = {
    "\u0629": "teh marbuta; decide per corpus whether it means ہ or is a spelling error",
    "\u06c3": "teh marbuta goal; rare in Urdu, usually a spelling error",
    "\u0624": "waw with hamza; valid Urdu (مؤرخ) but sometimes written او",
    "\u0626": "yeh with hamza; valid Urdu (جئے) — do not fold",
    "\u06be": "do-chashmi heh; aspirated, never merge with ہ",
    "\u0640": "tatweel/kashida; removed by EVAL",
    "\u200c": "zero-width non-joiner; removed by EVAL",
}

_URDU_DIGITS = "۰۱۲۳۴۵۶۷۸۹"       # U+06F0..U+06F9
_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"     # U+0660..U+0669
_ASCII_DIGITS = "0123456789"

_DIGIT_TO_ASCII = str.maketrans(
    {**{c: a for c, a in zip(_URDU_DIGITS, _ASCII_DIGITS, strict=True)},
     **{c: a for c, a in zip(_ARABIC_DIGITS, _ASCII_DIGITS, strict=True)}}
)
_DIGIT_TO_URDU = str.maketrans(
    {**{c: u for c, u in zip(_ASCII_DIGITS, _URDU_DIGITS, strict=True)},
     **{c: u for c, u in zip(_ARABIC_DIGITS, _URDU_DIGITS, strict=True)}}
)

# Formatting characters that carry no textual content. U+200C/U+200D are handled
# separately because they do carry meaning and are policy-controlled.
_FORMAT_CHARS = frozenset(
    [ZWNJ, ZWJ, BOM, "\u200b", "\u200e", "\u200f", "\u2060"]
    + [chr(cp) for cp in range(0x202A, 0x202F)]
    + [chr(cp) for cp in range(0x2066, 0x206A)]
)

_SPACES = frozenset(["\u00a0", "\u1680", "\u202f", "\u205f", "\u3000"]
                   + [chr(cp) for cp in range(0x2000, 0x200B)])


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class NormalizationConfig:
    """Knobs for :func:`normalize`. Immutable; derive variants with :meth:`with_`."""

    name: str = "custom"
    unfold_presentation_forms: bool = True
    fold_arabic_variants: bool = True
    strip_diacritics: bool = False
    strip_kashida: bool = True
    drop_zero_width: bool = True
    drop_format_chars: bool = True
    digit_style: DigitStyle = "preserve"
    collapse_whitespace: bool = True
    strip_lines: bool = True
    # SOTA-plan §1: turn every line break into a space so page scores stop
    # charging the model for newlines the reference never had.
    collapse_lines: bool = False

    def with_(self, **changes: object) -> NormalizationConfig:
        """Return a copy with fields overridden (used for ablation reporting)."""
        return replace(self, **changes)


RAW = NormalizationConfig(
    name="raw",
    unfold_presentation_forms=True,
    fold_arabic_variants=False,
    strip_diacritics=False,
    strip_kashida=False,
    drop_zero_width=False,
    digit_style="preserve",
    collapse_whitespace=True,
)

EVAL = NormalizationConfig(
    name="eval",
    unfold_presentation_forms=True,
    fold_arabic_variants=True,
    strip_diacritics=False,     # keep scores diacritic-sensitive
    strip_kashida=True,
    drop_zero_width=True,
    digit_style="preserve",
    collapse_whitespace=True,
)

LENIENT = NormalizationConfig(
    name="lenient",
    unfold_presentation_forms=True,
    fold_arabic_variants=True,
    strip_diacritics=True,
    strip_kashida=True,
    drop_zero_width=True,
    digit_style="ascii",
    collapse_whitespace=True,
)

# EVAL but with every newline folded to a space (Qaari references have no
# newlines; UNB has ~10 per page). Report alongsidER EVAL, never instead of it.
COLLAPSED = NormalizationConfig(
    name="collapsed",
    unfold_presentation_forms=True,
    fold_arabic_variants=True,
    strip_diacritics=False,
    strip_kashida=True,
    drop_zero_width=True,
    digit_style="preserve",
    collapse_whitespace=True,
    collapse_lines=True,
)

# The published UNB benchmark number (TrOCR ~15.9% CER, "From Press to Pixels",
# arXiv:2505.13943) is computed with `text.replace("\n", " ").strip()` and a
# MACRO average of per-file `jiwer.cer`. Nothing else: no variant folding, no
# diacritic stripping, no kashida or zero-width handling. This preset reproduces
# that normalisation exactly so our number is comparable to theirs; it is
# deliberately NOT our primary metric, which is EVAL.
JIWER_COMPAT = NormalizationConfig(
    name="jiwer",
    unfold_presentation_forms=False,
    fold_arabic_variants=False,
    strip_diacritics=False,
    strip_kashida=False,
    drop_zero_width=False,
    digit_style="preserve",
    collapse_whitespace=False,
    collapse_lines=True,
)

PRESETS: dict[str, NormalizationConfig] = {
    "raw": RAW,
    "eval": EVAL,
    "lenient": LENIENT,
    "collapsed": COLLAPSED,
    "jiwer": JIWER_COMPAT,
}


# --------------------------------------------------------------------------
# Core operations
# --------------------------------------------------------------------------

def strip_diacritics(text: str) -> str:
    """Remove Arabic harakat and Quranic marks."""
    return "".join(ch for ch in text if ch not in DIACRITICS)


def fold_arabic_variants(text: str) -> str:
    """Map Arabic-keyboard lookalikes to canonical Urdu letters."""
    return "".join(_ARABIC_TO_URDU.get(ch, ch) for ch in text)


def normalize_digits(text: str, style: DigitStyle = "ascii") -> str:
    """Convert digit codepoints between ASCII, Urdu (۰-۹) and Arabic-Indic (٠-٩).

    ``style="preserve"`` returns the text unchanged.
    """
    if style == "preserve":
        return text
    if style == "ascii":
        return text.translate(_DIGIT_TO_ASCII)
    if style == "urdu":
        return text.translate(_DIGIT_TO_URDU)
    raise ValueError(f"unknown digit style: {style!r}")


def _clean_whitespace(text: str, strip_lines: bool, collapse_lines: bool = False) -> str:
    for ch in _SPACES:
        if ch in text:
            text = text.replace(ch, " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if collapse_lines:
        text = text.replace("\n", " ")
        return re.sub(r"[ \t]{2,}", " ", text).strip()
    if strip_lines:
        text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize(text: str, config: NormalizationConfig = EVAL) -> str:
    """Canonicalize *text* according to *config*.

    The order matters: presentation forms are unfolded first (NFKC), because
    otherwise Arabic ``ﻱ`` would be reasoned about as a distinct letter. Folding
    Arabic variants happens after composition so that decomposed ``ا`` + maddah
    has already become ``آ``.
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize() expects str, got {type(text).__name__}")

    if text.startswith(BOM):
        text = text.lstrip(BOM)

    # Zero-width joiners are policy-controlled, so they are excluded from the
    # generic formatting-character set and handled by their own flag.
    drop = set(_FORMAT_CHARS) - {ZWNJ, ZWJ}
    if not config.drop_format_chars:
        drop = set()
    if config.drop_zero_width:
        drop |= {ZWNJ, ZWJ}
    if drop:
        text = "".join(ch for ch in text if ch not in drop)

    if config.unfold_presentation_forms:
        # NFKC unfolds Arabic Presentation Forms-A/B into canonical letters.
        text = unicodedata.normalize("NFKC", text)

    text = unicodedata.normalize("NFC", text)

    if config.fold_arabic_variants:
        text = fold_arabic_variants(text)

    if config.strip_diacritics:
        text = strip_diacritics(text)

    if config.strip_kashida:
        text = text.replace(TATWEEL, "")

    if config.digit_style != "preserve":
        text = normalize_digits(text, config.digit_style)

    if config.collapse_whitespace:
        text = _clean_whitespace(
            text, strip_lines=config.strip_lines,
            collapse_lines=config.collapse_lines)
    elif config.collapse_lines:
        # jiwер-compatible mode: fold newlines to spaces and strip, but leave
        # every other whitespace decision alone (the reference does exactly
        # text.replace("\n", " ").strip()).
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\n", " ").strip()

    # A final NFC pass restores composition for anything the folding exposed
    # (e.g. ``ا`` + hamza pairs produced by the unfold step).
    return unicodedata.normalize("NFC", text)


# --------------------------------------------------------------------------
# Diagnostics (used by the data pipeline to reject bad labels)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    count: int
    chars: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "count": self.count,
            "codepoints": [f"U+{ord(c):04X}" for c in self.chars],
        }


_ARABIC_LETTER_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")


def diagnose(text: str) -> list[Diagnostic]:
    """Report label-quality problems without changing the text.

    Intended for dataset QA: run it over every synthetic or scraped label and
    reject (or manually review) anything that trips these checks.
    """
    out: list[Diagnostic] = []

    def _count(pred) -> tuple[int, tuple[str, ...]]:
        seen: dict[str, int] = {}
        for ch in text:
            if pred(ch):
                seen[ch] = seen.get(ch, 0) + 1
        return sum(seen.values()), tuple(sorted(seen))

    # 1. Non-canonical Arabic variants.
    n, chars = _count(lambda c: c in _ARABIC_TO_URDU and _ARABIC_TO_URDU[c] != c)
    if n:
        out.append(Diagnostic(
            "arabic_variant", "Arabic-keyboard letter where Urdu expects another", n, chars))

    # 2. Presentation forms (common in PDF text layers).
    n, chars = _count(lambda c: 0xFB50 <= ord(c) <= 0xFDFF or 0xFE70 <= ord(c) <= 0xFEFF)
    if n:
        out.append(Diagnostic(
            "presentation_form", "Arabic presentation form; unfold before training", n, chars))

    # 3. Encoding artifacts.
    if text.startswith(BOM):
        out.append(Diagnostic("bom", "byte-order mark at start of text", 1, (BOM,)))
    n, chars = _count(lambda c: c in _FORMAT_CHARS)
    if n:
        out.append(Diagnostic(
            "format_char", "invisible formatting/control character", n, chars))

    # 4. Empty or whitespace-only labels.
    if not text.strip():
        out.append(Diagnostic("empty", "label is empty after stripping whitespace", 0, ()))

    # 5. Characters needing a human decision.
    for ch in sorted({c for c in text if c in _REVIEW_CHARS}):
        out.append(Diagnostic(
            "review_char", _REVIEW_CHARS[ch], text.count(ch), (ch,)))

    # 6. Latin inside Urdu is legitimate for code-switched documents, but a
    #    whole-label Latin string usually means the wrong source was scraped.
    if _ARABIC_LETTER_RE.search(text) is None and re.search(r"[A-Za-z]", text):
        out.append(Diagnostic(
            "no_arabic_script", "no Arabic-script letter found; label may not be Urdu", 0, ()))

    return out


def is_canonical(text: str, config: NormalizationConfig = EVAL) -> bool:
    """True when normalizing *text* with *config* would not change it."""
    return normalize(text, config) == text


def normalize_many(texts: Iterable[str], config: NormalizationConfig = EVAL) -> list[str]:
    """Vectorized convenience wrapper."""
    return [normalize(t, config) for t in texts]


def compare_normalizations(
    texts: Sequence[str],
    configs: Sequence[NormalizationConfig] = (RAW, EVAL, LENIENT),
) -> dict[str, list[str]]:
    """Normalize the same corpus under several presets (for ablation tables)."""
    return {cfg.name: [normalize(t, cfg) for t in texts] for cfg in configs}
