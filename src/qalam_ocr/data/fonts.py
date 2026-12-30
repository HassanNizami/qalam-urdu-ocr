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
import io
import json
import os
import stat
import tempfile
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

_RAW = "https://raw.githubusercontent.com/google/fonts/4662aa00aa3cbe69de11428b65ead922c2ab9683/ofl"
_OFL = "OFL-1.1"


@dataclass(frozen=True)
class FontInfo:
    key: str
    family: str
    style: str            # nastaliq | naskh
    file_name: str
    url: str
    sha256: str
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
                 f"{_RAW}/notonastaliqurdu/NotoNastaliqUrdu%5Bwght%5D.ttf",
                 "98a4787f34eb6fde57fb9a1121a8f216301196ab0da98ea110cad581be8abbcd"),
        FontInfo("gulzar", "Gulzar", "nastaliq",
                 "Gulzar-Regular.ttf", f"{_RAW}/gulzar/Gulzar-Regular.ttf",
                 "246337973ac64e8b70fe611405dcf32a395a8885c4497dc45dbc4975d3ac0831"),
        FontInfo("amiri", "Amiri", "naskh",
                 "Amiri-Regular.ttf", f"{_RAW}/amiri/Amiri-Regular.ttf",
                 "ab391c4147d054c48976e98322ad0eefe1427aa0e0502a12a4c75d80a70cfcd7"),
        FontInfo("scheherazade", "Scheherazade New", "naskh",
                 "ScheherazadeNew-Regular.ttf",
                 f"{_RAW}/scheherazadenew/ScheherazadeNew-Regular.ttf",
                 "794bac8dc9e83d1d620bc471ea694f5f31d0965ce8006490a79dfc51a2d283b3"),
        FontInfo("lateef", "Lateef", "naskh",
                 "Lateef-Regular.ttf", f"{_RAW}/lateef/Lateef-Regular.ttf",
                 "fcbd9e0227a4d7238880defa5fd74c012d69351150709e559a8577446145c2fc"),
        FontInfo("noto_naskh", "Noto Naskh Arabic", "naskh",
                 "NotoNaskhArabic[wght].ttf",
                 f"{_RAW}/notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf",
                 "67b5a525a661b607971fbd3f96a81b89d3a768e74534fca84f18ac97e6fab72f"),
    ]
}


class FontUnavailable(RuntimeError):
    """Raised when a font is not installed and cannot be fetched."""


def font_dir() -> Path:
    """Return a real cache directory, never a final-component symlink.

    Ancestor symlink and directory-replacement containment is outside the
    supported no-follow profile; cache entries themselves are always opened
    with O_NOFOLLOW.
    """
    root = os.environ.get("QALAM_FONT_DIR")
    path = Path(root).expanduser() if root else Path.home() / ".cache" / "qalam" / "fonts"
    try:
        path.mkdir(parents=True, exist_ok=True)
        mode = path.lstat().st_mode
    except OSError:
        raise FontUnavailable(f"font cache directory {path} is unavailable") from None
    if not stat.S_ISDIR(mode):
        raise FontUnavailable(f"font cache path {path} is not a real directory")
    return path


def lock_path() -> Path:
    return font_dir() / "fonts.lock.json"


def font_path(key: str) -> Path:
    if key not in FONTS:
        raise KeyError(f"unknown font {key!r}; known: {', '.join(sorted(FONTS))}")
    return font_dir() / FONTS[key].file_name


def _nofollow() -> int:
    flags = getattr(os, "O_NOFOLLOW", 0)
    if not flags:
        raise FontUnavailable("font cache integrity requires platform O_NOFOLLOW support")
    return flags


def _read_regular_bytes(path: Path) -> bytes:
    """Read one regular file through a no-follow descriptor."""
    nofollow = _nofollow()
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | nofollow)
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise FontUnavailable(f"font cache entry {path} is not a regular file")
            return handle.read()
    except OSError:
        raise FontUnavailable(
            f"font cache entry {path} cannot be read without following links") from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


def _matches_expected(key: str, path: Path) -> bool:
    """True only for a no-follow regular read whose bytes match the pin."""
    try:
        payload = _read_regular_bytes(path)
    except (FontUnavailable, OSError):
        return False
    return hashlib.sha256(payload).hexdigest() == FONTS[key].sha256


def _verified_font_payload(key: str) -> bytes:
    path = font_path(key)
    message = (
        f"font {key!r} at {path} is missing or fails its pinned SHA-256 "
        "integrity check. Run `qalam-data fonts --install`.")
    try:
        payload = _read_regular_bytes(path)
    except FontUnavailable:
        raise FontUnavailable(message) from None
    if hashlib.sha256(payload).hexdigest() != FONTS[key].sha256:
        raise FontUnavailable(message)
    return payload


def _atomic_write(target: Path, payload: bytes) -> None:
    """Replace *target* atomically without ever writing through a symlink."""
    _nofollow()
    descriptor: int | None = None
    temporary: str | None = None
    replaced = False
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise FontUnavailable("temporary font cache entry is not a regular file")
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        replaced = True
    except (FontUnavailable, OSError):
        raise FontUnavailable(f"cannot safely replace font cache entry {target}") from None
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if temporary is not None and not replaced:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _read_lock() -> dict[str, str]:
    try:
        raw = _read_regular_bytes(lock_path()).decode("utf-8")
    except (FontUnavailable, OSError, UnicodeDecodeError):
        return {}
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return entries if isinstance(entries, dict) else {}


def _write_lock(entries: dict[str, str]) -> None:
    payload = (json.dumps(entries, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(lock_path(), payload)


def install_fonts(
    keys: Sequence[str] | None = None,
    force: bool = False,
    timeout: int = 120,
) -> dict[str, str]:
    """Download fonts into the cache and record their SHA-256 hashes.

    Returns ``{key: sha256}``. Existing files whose bytes match the pinned
    digest are reused unless *force*. The lockfile is an audit record only:
    cached bytes are always judged against the pin, never against the lock.
    """
    lock = _read_lock()
    wanted = list(keys) if keys else list(FONTS)
    result: dict[str, str] = {}

    for key in wanted:
        info = FONTS[key]
        target = font_dir() / info.file_name
        if not force and _matches_expected(key, target):
            lock[key] = info.sha256
            result[key] = info.sha256
            continue
        with urlopen(info.url, timeout=timeout) as response:  # noqa: S310 - fixed allowlist
            payload = response.read()
        if len(payload) < 20_000:
            raise FontUnavailable(
                f"download for {key} looks truncated ({len(payload)} bytes) from {info.url}")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != info.sha256:
            raise FontUnavailable(
                f"download for {key} does not match its pinned SHA-256 "
                f"(expected {info.sha256}, got {digest}) from {info.url}")
        _atomic_write(target, payload)
        lock[key] = info.sha256
        result[key] = info.sha256

    _write_lock(lock)
    return result


def available_fonts(require: bool = False) -> list[str]:
    """Font keys present in the cache. ``require`` raises instead of returning empty."""
    found = [key for key in FONTS if _matches_expected(key, font_path(key))]
    if require and not found:
        raise FontUnavailable(
            "no Urdu fonts installed. Run `qalam-data fonts --install` "
            f"(cache: {font_dir()})")
    return found


def load_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    """Load verified bytes through the Raqm layout engine (HarfBuzz shaping)."""
    payload = _verified_font_payload(key)
    return ImageFont.truetype(io.BytesIO(payload), size=size,
                              layout_engine=ImageFont.Layout.RAQM)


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
    payload = _verified_font_payload(font_key)
    from fontTools.ttLib import TTFont

    cmap: set[str] = set()
    font = TTFont(io.BytesIO(payload), lazy=True)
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
        if not _matches_expected(key, font_path(key)):
            continue
        if check_coverage(key, text).ok:
            return key
    return None
