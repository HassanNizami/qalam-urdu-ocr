"""Urdu font registry, download and glyph-coverage checking.

Why this exists
---------------
A synthetic OCR label is only trustworthy if the font actually contains the
shaped forms of every character in the label. Missing glyphs render as ``.notdef``
boxes (tofu) *and* the label still claims the original text — the single most
corrupting bug in synthetic OCR data, because the model is then trained to read a
box as a real letter. So coverage is checked per font per label before rendering,
not assumed.

Licensing: only OFL fonts are listed so datasets built here stay redistributable.
Jameel Noori Nastaleeq (used by some published Urdu OCR datasets) is
proprietary and deliberately absent.

Shaping: rendering goes through Pillow's Raqm engine, which is HarfBuzz + FriBiDi
— the same shaping stack a browser uses. That is what makes real Nastaliq
ligatures and vertical stacking appear, unlike naive per-character drawing.
"""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from PIL import ImageFont

__all__ = [
    "FontInfo",
    "FONTS",
    "FontUnavailable",
    "font_dir",
    "lock_path",
    "install_fonts",
    "font_path",
    "load_font",
    "missing_codepoints",
    "check_coverage",
    "CoverageReport",
    "available_fonts",
]

_RAW = "https://github.com/google/fonts/raw/main/ofl"
_OFL = "OFL-1.1"


@dataclass(frozen=True)
class FontInfo:
    key: str
    family: str
    style: str            # nastaliq | naskh
    file_name: str
    url: str
    license: str = _OFL
    weight_range: str = "regular"

    @property
    def is_nastaliq(self) -> bool:
        return self.style == "nastaliq"


FONTS: dict[str, FontInfo] = {
    f.key: f
    for f in [
        FontInfo("noto_nastaliq", "Noto Nastaliq Urdu", "nastaliq",
                 "NotoNastaliqUrdu[wght].ttf",
                 f"{_RAW}/notonastaliqurdu/NotoNastaliqUrdu%5Bwght%5D.ttf"),
        FontInfo("gulzar", "Gulzar", "nastaliq",
                 "Gulzar-Regular.ttf", f"{_RAW}/gulzar/Gulzar-Regular.ttf"),
        FontInfo("amiri", "Amiri", "naskh",
                 "Amiri-Regular.ttf", f"{_RAW}/amiri/Amiri-Regular.ttf"),
        FontInfo("scheherazade", "Scheherazade New", "naskh",
                 "ScheherazadeNew-Regular.ttf",
                 f"{_RAW}/scheherazadenew/ScheherazadeNew-Regular.ttf"),
        FontInfo("lateef", "Lateef", "naskh",
                 "Lateef-Regular.ttf", f"{_RAW}/lateef/Lateef-Regular.ttf"),
        FontInfo("noto_naskh", "Noto Naskh Arabic", "naskh",
                 "NotoNaskhArabic[wght].ttf",
                 f"{_RAW}/notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf"),
    ]
}


class FontUnavailable(RuntimeError):
    """Raised when a font is not installed and cannot be fetched."""


def font_dir() -> Path:
    root = os.environ.get("QALAM_FONT_DIR")
    path = Path(root).expanduser() if root else Path.home() / ".cache" / "qalam" / "fonts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def lock_path() -> Path:
    return font_dir() / "fonts.lock.json"


def font_path(key: str) -> Path:
    if key not in FONTS:
        raise KeyError(f"unknown font {key!r}; known: {', '.join(sorted(FONTS))}")
    return font_dir() / FONTS[key].file_name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_lock() -> dict[str, str]:
    path = lock_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_lock(entries: dict[str, str]) -> None:
    lock_path().write_text(
        json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def install_fonts(
    keys: Sequence[str] | None = None,
    force: bool = False,
    timeout: int = 120,
) -> dict[str, str]:
    """Download fonts into the cache and record their SHA-256 hashes.

    Returns ``{key: sha256}``. Existing files are reused unless *force*, but a
    cached file whose hash no longer matches the lockfile is re-downloaded —
    a silent font swap would change every rendered label.
    """
    lock = _read_lock()
    wanted = list(keys) if keys else list(FONTS)
    result: dict[str, str] = {}

    for key in wanted:
        info = FONTS[key]
        target = font_dir() / info.file_name
        if target.exists() and not force:
            digest = _sha256(target)
            if lock.get(key, digest) != digest:
                target.unlink()  # cache tampered with; fetch a clean copy
            else:
                lock[key] = digest
                result[key] = digest
                continue
        with urlopen(info.url, timeout=timeout) as response:  # noqa: S310 - fixed allowlist
            payload = response.read()
        if len(payload) < 20_000:
            raise FontUnavailable(
                f"download for {key} looks truncated ({len(payload)} bytes) from {info.url}")
        target.write_bytes(payload)
        digest = _sha256(target)
        lock[key] = digest
        result[key] = digest

    _write_lock(lock)
    return result


def available_fonts(require: bool = False) -> list[str]:
    """Font keys present in the cache. ``require`` raises instead of returning empty."""
    found = [key for key in FONTS if font_path(key).exists()]
    if require and not found:
        raise FontUnavailable(
            "no Urdu fonts installed. Run `qalam-data fonts --install` "
            f"(cache: {font_dir()})")
    return found


def load_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    """Load a cached font through the Raqm layout engine (HarfBuzz shaping)."""
    path = font_path(key)
    if not path.exists():
        raise FontUnavailable(
            f"font {key!r} is not installed at {path}. Run `qalam-data fonts --install`.")
    return ImageFont.truetype(str(path), size=size, layout_engine=ImageFont.Layout.RAQM)


@dataclass(frozen=True)
class CoverageReport:
    """Which characters of a label the font can actually draw."""

    font_key: str
    total: int
    missing: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing

    @property
    def missing_codepoints(self) -> tuple[str, ...]:
        return tuple(f"U+{ord(ch):04X}" for ch in self.missing)

    def to_dict(self) -> dict[str, object]:
        return {
            "font": self.font_key,
            "characters_checked": self.total,
            "missing_count": len(self.missing),
            "missing_codepoints": list(self.missing_codepoints),
        }


_IGNORED = set(" \t\n\r\u00a0\u200b\u200c\u200d\u200e\u200f\ufeff")


def _is_drawable(ch: str) -> bool:
    """Whitespace and formatting characters are not expected to have glyphs."""
    return ch not in _IGNORED and unicodedata.category(ch) not in {"Cc", "Cf"}


def missing_codepoints(font_key: str, text: str) -> tuple[str, ...]:
    """Characters in *text* that the font has no glyph for (would render as tofu)."""
    from fontTools.ttLib import TTFont

    path = font_path(font_key)
    if not path.exists():
        raise FontUnavailable(f"font {font_key!r} is not installed at {path}")

    cmap: set[str] = set()
    font = TTFont(str(path), lazy=True)
    try:
        for table in font["cmap"].tables:
            if table.isUnicode():
                cmap.update(chr(cp) for cp in table.cmap)
    finally:
        font.close()

    missing = {ch for ch in unicodedata.normalize("NFC", text)
               if _is_drawable(ch) and ch not in cmap}
    return tuple(sorted(missing))


def check_coverage(font_key: str, text: str) -> CoverageReport:
    """Coverage report for one label and one font."""
    drawable = [ch for ch in unicodedata.normalize("NFC", text) if _is_drawable(ch)]
    return CoverageReport(
        font_key=font_key,
        total=len(set(drawable)),
        missing=missing_codepoints(font_key, text),
    )


def first_covering_font(text: str, keys: Iterable[str] | None = None) -> str | None:
    """Cheapest useful helper: the first installed font that can render *text*."""
    for key in (keys or FONTS):
        if not font_path(key).exists():
            continue
        if check_coverage(key, text).ok:
            return key
    return None
