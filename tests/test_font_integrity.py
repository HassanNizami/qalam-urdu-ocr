"""Synthetic integrity tests for the cached font registry.

Every test uses temporary cache directories and fake registry entries. No real
font, network, Pillow rendering, or fontTools parsing occurs. Run the focused
file with QALAM_FONT_DIR set to a fresh empty directory so collection cannot
touch the real font cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import types
from pathlib import Path

import fontTools.ttLib
import pytest

from qalam_ocr.data import fonts
from qalam_ocr.data.fonts import FontInfo, FontUnavailable

PINNED_COMMIT = "4662aa00aa3cbe69de11428b65ead922c2ab9683"
PAYLOAD = b"synthetic-font-payload\n" * 1024
WRONG_PAYLOAD = b"wrong-font-payload\n" * 1200

EXPECTED_PINS = {
    "noto_nastaliq": "98a4787f34eb6fde57fb9a1121a8f216301196ab0da98ea110cad581be8abbcd",
    "gulzar": "246337973ac64e8b70fe611405dcf32a395a8885c4497dc45dbc4975d3ac0831",
    "amiri": "ab391c4147d054c48976e98322ad0eefe1427aa0e0502a12a4c75d80a70cfcd7",
    "scheherazade": "794bac8dc9e83d1d620bc471ea694f5f31d0965ce8006490a79dfc51a2d283b3",
    "lateef": "fcbd9e0227a4d7238880defa5fd74c012d69351150709e559a8577446145c2fc",
    "noto_naskh": "67b5a525a661b607971fbd3f96a81b89d3a768e74534fca84f18ac97e6fab72f",
}

assert len(PAYLOAD) > 20_000, "fake payload must clear the production minimum"
assert len(WRONG_PAYLOAD) > 20_000, "wrong payload must clear the production minimum"


@pytest.fixture()
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "font-cache"
    root.mkdir()
    monkeypatch.setenv("QALAM_FONT_DIR", str(root))
    return root


def _fake_info(key: str) -> FontInfo:
    return FontInfo(
        key=key,
        family="Synthetic",
        style="naskh",
        file_name=f"{key}.ttf",
        url=f"https://example.invalid/{key}.ttf",
        sha256=hashlib.sha256(PAYLOAD).hexdigest(),
    )


def _use_registry(monkeypatch: pytest.MonkeyPatch, *infos: FontInfo) -> None:
    monkeypatch.setattr(fonts, "FONTS", {info.key: info for info in infos})


def _write_cached(key: str, payload: bytes) -> Path:
    path = fonts.font_path(key)
    path.write_bytes(payload)
    return path


def _lock_data(cache: Path) -> object:
    return json.loads((cache / "fonts.lock.json").read_text(encoding="utf-8"))


def _no_network(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("install_fonts attempted a network download")


def _no_cache_hash(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("rejected cache entry reached SHA-256")


def _fake_ttfont(calls: list[bytes]) -> type:
    class FakeTable:
        def isUnicode(self) -> bool:
            return True

        @property
        def cmap(self) -> dict[int, str]:
            return {ord(ch): "glyph" for ch in "\u0627\u0628"}

    class FakeTTFont:
        def __init__(self, stream: io.BytesIO, lazy: bool = True) -> None:
            assert lazy is True
            calls.append(stream.read())

        def __getitem__(self, table: str) -> object:
            assert table == "cmap"
            return types.SimpleNamespace(tables=[FakeTable()])

        def close(self) -> None:
            return None

    return FakeTTFont


def test_available_fonts_returns_only_exact_matches(cache: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    good = _fake_info("synthetic_good")
    bad = _fake_info("synthetic_bad")
    _use_registry(monkeypatch, good, bad)
    _write_cached(good.key, PAYLOAD)
    _write_cached(bad.key, b"not-the-pinned-bytes" * 1024)

    assert fonts.available_fonts() == [good.key]

    _write_cached(good.key, b"also-not-the-pinned-bytes" * 1024)
    assert fonts.available_fonts() == []
    with pytest.raises(FontUnavailable, match="no Urdu fonts installed"):
        fonts.available_fonts(require=True)


def test_load_font_rejects_mismatch_before_pillow(cache: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_load_bad")
    _use_registry(monkeypatch, info)
    _write_cached(info.key, b"corrupt-cache-bytes" * 1024)
    calls: list[tuple[object, ...]] = []

    def fake_truetype(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(fonts.ImageFont, "truetype", fake_truetype)
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.load_font(info.key, 24)
    assert calls == []


def test_load_font_verified_file_uses_raqm(cache: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_load_ok")
    _use_registry(monkeypatch, info)
    _write_cached(info.key, PAYLOAD)
    calls: list[tuple[bytes, int, object]] = []
    sentinel = object()

    def fake_truetype(stream: io.BytesIO, *, size: int, layout_engine: object) -> object:
        calls.append((stream.read(), size, layout_engine))
        return sentinel

    monkeypatch.setattr(fonts.ImageFont, "truetype", fake_truetype)
    assert fonts.load_font(info.key, 37) is sentinel
    assert calls == [(PAYLOAD, 37, fonts.ImageFont.Layout.RAQM)]


def test_missing_codepoints_rejects_mismatch_before_fonttools(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_coverage_bad")
    _use_registry(monkeypatch, info)
    _write_cached(info.key, b"corrupt-cache-bytes" * 1024)
    calls: list[tuple[object, ...]] = []

    def fake_ttfont(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(fontTools.ttLib, "TTFont", fake_ttfont)
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.missing_codepoints(info.key, "\u0627\u0628")
    assert calls == []


@pytest.mark.parametrize("lock_content", [
    None,
    "{not valid json",
    json.dumps([]),
    json.dumps({"synthetic_reuse": "0" * 64}),
])
def test_install_fonts_reuses_exact_cache_without_network(
        cache: Path, monkeypatch: pytest.MonkeyPatch, lock_content: str | None) -> None:
    info = _fake_info("synthetic_reuse")
    _use_registry(monkeypatch, info)
    _write_cached(info.key, PAYLOAD)
    if lock_content is not None:
        fonts.lock_path().write_text(lock_content, encoding="utf-8")
    monkeypatch.setattr(fonts, "urlopen", _no_network)

    assert fonts.install_fonts([info.key]) == {info.key: info.sha256}
    assert _lock_data(cache) == {info.key: info.sha256}


def test_corrupt_cache_is_replaced_after_verified_download(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_replace")
    _use_registry(monkeypatch, info)
    target = _write_cached(info.key, b"corrupt-cache-bytes" * 1024)
    downloads: list[tuple[str, int]] = []

    def fake_urlopen(url: str, timeout: int) -> io.BytesIO:
        downloads.append((url, timeout))
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(fonts, "urlopen", fake_urlopen)
    assert fonts.install_fonts([info.key]) == {info.key: info.sha256}
    assert downloads == [(info.url, 120)]
    assert target.read_bytes() == PAYLOAD
    assert _lock_data(cache) == {info.key: info.sha256}


def test_bad_download_leaves_target_and_lockfile_untouched(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_bad_download")
    _use_registry(monkeypatch, info)
    original = b"existing-cache-bytes" * 1024
    target = _write_cached(info.key, original)
    monkeypatch.setattr(fonts, "urlopen", lambda *_args, **_kwargs: io.BytesIO(WRONG_PAYLOAD))

    with pytest.raises(FontUnavailable, match="pinned SHA-256"):
        fonts.install_fonts([info.key])
    assert target.read_bytes() == original
    assert not (cache / "fonts.lock.json").exists()


def test_install_fonts_does_not_trust_matching_lock(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_lock_trust")
    _use_registry(monkeypatch, info)
    target = _write_cached(info.key, b"corrupt-cache-bytes" * 1024)
    fonts.lock_path().write_text(json.dumps({info.key: info.sha256}), encoding="utf-8")
    downloads: list[tuple[str, int]] = []

    def fake_urlopen(url: str, timeout: int) -> io.BytesIO:
        downloads.append((url, timeout))
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(fonts, "urlopen", fake_urlopen)
    assert fonts.install_fonts([info.key]) == {info.key: info.sha256}
    assert downloads == [(info.url, 120)]
    assert target.read_bytes() == PAYLOAD


def test_bad_download_creates_no_target(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_no_target")
    _use_registry(monkeypatch, info)
    target = fonts.font_path(info.key)
    assert not target.exists()
    monkeypatch.setattr(fonts, "urlopen", lambda *_args, **_kwargs: io.BytesIO(WRONG_PAYLOAD))

    with pytest.raises(FontUnavailable, match="pinned SHA-256"):
        fonts.install_fonts([info.key])
    assert not target.exists()
    assert not (cache / "fonts.lock.json").exists()


def test_forced_bad_download_preserves_valid_target(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_forced_bad")
    _use_registry(monkeypatch, info)
    target = _write_cached(info.key, PAYLOAD)
    lock = fonts.lock_path()
    lock.write_text(json.dumps({info.key: info.sha256}), encoding="utf-8")
    lock_before = lock.read_bytes()
    monkeypatch.setattr(fonts, "urlopen", lambda *_args, **_kwargs: io.BytesIO(WRONG_PAYLOAD))

    with pytest.raises(FontUnavailable, match="pinned SHA-256"):
        fonts.install_fonts([info.key], force=True)
    assert target.read_bytes() == PAYLOAD
    assert hashlib.sha256(target.read_bytes()).hexdigest() == info.sha256
    assert lock.read_bytes() == lock_before


def test_first_covering_font_skips_corrupt_entries(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = _fake_info("synthetic_corrupt")
    good = _fake_info("synthetic_covering")
    _use_registry(monkeypatch, bad, good)
    _write_cached(bad.key, b"corrupt-cache-bytes" * 1024)
    _write_cached(good.key, PAYLOAD)
    calls: list[bytes] = []
    monkeypatch.setattr(fontTools.ttLib, "TTFont", _fake_ttfont(calls))

    assert fonts.first_covering_font("\u0627\u0628", keys=[bad.key, good.key]) == good.key
    assert calls == [PAYLOAD]


@pytest.mark.parametrize("dangling", [False, True])
def test_symlink_entries_are_rejected_before_parsers(
        cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        dangling: bool) -> None:
    info = _fake_info("synthetic_symlink")
    _use_registry(monkeypatch, info)
    referent = tmp_path / "referent.ttf"
    referent.write_bytes(PAYLOAD)
    target = fonts.font_path(info.key)
    target.symlink_to(referent)
    if dangling:
        referent.unlink()
    monkeypatch.setattr(fonts.ImageFont, "truetype", _no_network)
    monkeypatch.setattr(fontTools.ttLib, "TTFont", _no_network)
    monkeypatch.setattr(fonts.hashlib, "sha256", _no_cache_hash)

    assert fonts.available_fonts() == []
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.load_font(info.key, 24)
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.missing_codepoints(info.key, "\u0627\u0628")


@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_non_regular_entries_are_rejected(
        cache: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    info = _fake_info("synthetic_non_regular")
    _use_registry(monkeypatch, info)
    target = fonts.font_path(info.key)
    if kind == "directory":
        target.mkdir()
    else:
        os.mkfifo(target)
    monkeypatch.setattr(fonts.ImageFont, "truetype", _no_network)
    monkeypatch.setattr(fontTools.ttLib, "TTFont", _no_network)
    monkeypatch.setattr(fonts.hashlib, "sha256", _no_cache_hash)

    assert fonts.available_fonts() == []
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.load_font(info.key, 24)
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.missing_codepoints(info.key, "\u0627\u0628")


def test_missing_nofollow_support_fails_closed(
        cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_no_nofollow")
    _use_registry(monkeypatch, info)
    target = _write_cached(info.key, PAYLOAD)
    monkeypatch.setattr(fonts, "urlopen", lambda *_args, **_kwargs: io.BytesIO(PAYLOAD))
    monkeypatch.setattr(fonts.os, "O_NOFOLLOW", 0, raising=False)
    monkeypatch.delattr(fonts.os, "O_NONBLOCK", raising=False)

    assert fonts.available_fonts() == []
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.load_font(info.key, 24)
    with pytest.raises(FontUnavailable, match="SHA-256"):
        fonts.missing_codepoints(info.key, "\u0627\u0628")
    with pytest.raises(FontUnavailable, match="O_NOFOLLOW"):
        fonts.install_fonts([info.key], force=True)
    assert target.read_bytes() == PAYLOAD


def test_cache_directory_symlink_is_rejected(
        cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    linked = tmp_path / "linked-cache"
    linked.symlink_to(cache, target_is_directory=True)
    monkeypatch.setenv("QALAM_FONT_DIR", str(linked))

    with pytest.raises(FontUnavailable, match="real directory"):
        fonts.font_dir()
    assert list(cache.iterdir()) == []


def test_forced_install_replaces_symlink_not_referent(
        cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_forced_symlink")
    _use_registry(monkeypatch, info)
    original = b"external-referent-bytes" * 1024
    referent = tmp_path / "external.ttf"
    referent.write_bytes(original)
    target = fonts.font_path(info.key)
    target.symlink_to(referent)
    monkeypatch.setattr(fonts, "urlopen", lambda *_args, **_kwargs: io.BytesIO(PAYLOAD))

    assert fonts.install_fonts([info.key], force=True) == {info.key: info.sha256}
    assert not target.is_symlink()
    assert target.read_bytes() == PAYLOAD
    assert referent.read_bytes() == original


def test_lock_symlink_is_replaced_without_reading_or_clobbering_referent(
        cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _fake_info("synthetic_lock_symlink")
    _use_registry(monkeypatch, info)
    _write_cached(info.key, PAYLOAD)
    original = b'{"external": "must-not-be-read"}\n'
    referent = tmp_path / "external-lock.json"
    referent.write_bytes(original)
    lock = fonts.lock_path()
    lock.symlink_to(referent)
    monkeypatch.setattr(fonts, "urlopen", _no_network)

    assert fonts.install_fonts([info.key]) == {info.key: info.sha256}
    assert not lock.is_symlink()
    assert _lock_data(cache) == {info.key: info.sha256}
    assert referent.read_bytes() == original


@pytest.mark.parametrize("stage", ["font", "lock"])
def test_replace_failure_preserves_valid_target_and_lock(
        cache: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    info = _fake_info("synthetic_replace_failure")
    _use_registry(monkeypatch, info)
    target = _write_cached(info.key, PAYLOAD)
    lock = fonts.lock_path()
    lock.write_text(json.dumps({info.key: info.sha256}), encoding="utf-8")
    lock_before = lock.read_bytes()
    if stage == "font":
        monkeypatch.setattr(fonts, "urlopen", lambda *_args, **_kwargs: io.BytesIO(PAYLOAD))
    else:
        monkeypatch.setattr(fonts, "urlopen", _no_network)

    def fail_replace(*_args: object, **_kwargs: object) -> None:
        raise OSError("synthetic replacement failure")

    monkeypatch.setattr(fonts.os, "replace", fail_replace)
    with pytest.raises(FontUnavailable, match="safely replace"):
        fonts.install_fonts([info.key], force=stage == "font")
    assert target.read_bytes() == PAYLOAD
    assert lock.read_bytes() == lock_before
    assert list(cache.glob(".*.tmp")) == []


def test_every_production_url_uses_the_pinned_commit() -> None:
    prefix = f"https://raw.githubusercontent.com/google/fonts/{PINNED_COMMIT}/ofl/"
    for info in fonts.FONTS.values():
        assert info.url.startswith(prefix)
        assert "/main/" not in info.url


def test_registry_pins_are_exact() -> None:
    assert {key: info.sha256 for key, info in fonts.FONTS.items()} == EXPECTED_PINS
