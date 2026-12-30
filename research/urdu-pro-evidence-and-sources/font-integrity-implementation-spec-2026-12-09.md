# Cached font integrity implementation spec — 2026-12-09

**Scope disclaimer:** this change covers cached font byte integrity and reproducible download URLs only. It grants no font approval, registry signature, clean-room status, rendering/training authorization, model-quality claim, or schedule permission. No real rendering, corpus generation, training, inference, or scoring is included.

Neon pre-change review was requested but the guard returned `DENY reason=daily cap for deepai/gemini-4-neon reached (8/8)`. Continue with the free Kimi+DeepSeek checkpoint and record the Neon deferral; do not substitute another paid model.

## Verified evidence and baseline

- `src/qalam_ocr/data/fonts.py` baseline SHA256: `73e56a3551e41cb0183702953f3d5c34ee44583a76d64de273d9356d1a1ca80f`.
- `research/urdu-pro-evidence-and-sources/google-fonts-license-evidence-2026-12-08.json` SHA256: `a130ada671bafb45ea95d48afd25c105e8abd93ac1705d5bf4766f4a4f54cf62`.
- Official pinned commit: `4662aa00aa3cbe69de11428b65ead922c2ab9683`.
- All six existing cached font files were independently rehashed and match the retained evidence.
- Current problems: `available_fonts()` checks only existence; `load_font()` and coverage checks do not verify bytes; a missing/corrupt lockfile returns `{}` and can allow arbitrary cached bytes; downloads use mutable `main`; downloaded bytes are written before content verification.

## Required registry pins

Add required `sha256: str` to `FontInfo` immediately after `url` and before defaulted fields. No other production caller constructs `FontInfo`.

Change `_RAW` to:

```python
_RAW = "https://raw.githubusercontent.com/google/fonts/4662aa00aa3cbe69de11428b65ead922c2ab9683/ofl"
```

Use these exact pins:

| Key | Expected SHA256 |
| --- | --- |
| `noto_nastaliq` | `98a4787f34eb6fde57fb9a1121a8f216301196ab0da98ea110cad581be8abbcd` |
| `gulzar` | `246337973ac64e8b70fe611405dcf32a395a8885c4497dc45dbc4975d3ac0831` |
| `amiri` | `ab391c4147d054c48976e98322ad0eefe1427aa0e0502a12a4c75d80a70cfcd7` |
| `scheherazade` | `794bac8dc9e83d1d620bc471ea694f5f31d0965ce8006490a79dfc51a2d283b3` |
| `lateef` | `fcbd9e0227a4d7238880defa5fd74c012d69351150709e559a8577446145c2fc` |
| `noto_naskh` | `67b5a525a661b607971fbd3f96a81b89d3a768e74534fca84f18ac97e6fab72f` |

Do not change font families, styles, file names, license fields, public function signatures, or coverage/normalization behavior.

## Required integrity behavior

Add small private helpers with these semantics:

- `_matches_expected(key, path) -> bool`: return true only for a regular file whose computed SHA256 equals `FONTS[key].sha256`. Return false for missing files and `OSError`; never trust the lockfile as the source of truth.
- `_verified_font_path(key) -> Path`: return `font_path(key)` only when `_matches_expected` is true, otherwise raise `FontUnavailable` with a concise install/integrity message. Do not include font contents.

Apply them as follows:

1. `available_fonts()` returns only exact hash matches. `require=True` raises only when no verified fonts remain.
2. `load_font()` resolves `_verified_font_path` before `ImageFont.truetype`; mismatches must not call Pillow.
3. `missing_codepoints()` resolves `_verified_font_path` before `TTFont`; mismatches must not call fontTools.
4. `first_covering_font()` skips hash mismatches rather than opening them.
5. `install_fonts()` reuses an existing exact match without network, even if the lockfile is absent/corrupt. The lockfile remains an audit record, not a trust anchor.
6. Downloads are read into memory, retain the existing minimum-size check, then compute SHA256 over the payload **before writing**. A payload mismatch raises `FontUnavailable` and leaves any existing target and lockfile untouched. A valid payload is written, its expected digest recorded, and returned. A forced bad download must not destroy a previously valid target.
7. Do not add network retries, alternate URLs, bypasses, hash overrides, environment overrides, or new public APIs.

## Files and ownership

- `src/qalam_ocr/data/fonts.py` — DeepSeek worker only.
- `tests/test_font_integrity.py` — NEW, same DeepSeek worker only.
- This spec — Kimi only.
- `.ai/CEO_STATE.md` — Kimi final status after tests/review.

No other file may change. Worker uses an isolated no-commit worktree from HEAD. Kimi reviews the exact diff and integrates.

## Required synthetic tests

Create `tests/test_font_integrity.py` using temporary directories and fake `FontInfo` entries patched into `FONTS`. Set `QALAM_FONT_DIR` to a temporary empty directory for the focused test process so collection cannot touch the real font cache. Fake payloads must exceed the existing 20,000-byte minimum. Use `io.BytesIO` for mocked `urlopen`; no network, real font, real rendering, or output dataset is allowed.

Cover at least:

1. `available_fonts` returns only exact matches; `require=True` raises when none match.
2. `load_font` rejects a mismatch before `ImageFont.truetype`; a verified fake file reaches a mocked `truetype` with RAQM.
3. `missing_codepoints` rejects a mismatch before `TTFont` is called.
4. Existing exact bytes are reused by `install_fonts` without calling `urlopen`, and the lock records the expected digest.
5. A corrupt cached file is replaced only after a correctly pinned mocked download.
6. A wrong mocked download raises, leaves existing target bytes untouched, and writes no new lockfile.
7. A forced wrong download leaves a previously valid target untouched.
8. `first_covering_font` skips corrupt entries without invoking `TTFont` for them (a following valid entry may be mocked as covering).
9. Every production URL contains the pinned commit and no `/main/` mutable reference.

Run the focused test file, ruff on the two implementation/test files, and py_compile. Do not run real-font renderer classes or full verify in the worker.

## Integration verification and rollback

Kimi reviews and integrates only the two implementation/test files, runs the same focused tests/ruff/py_compile, verifies all six real cached hashes still match, then runs full `./scripts/verify.sh` and records the final hashes. An independent DeepSeek read-only review is required because Neon is unavailable; preserve its verdict and the guard denial.

Rollback restores `src/qalam_ocr/data/fonts.py` and `.ai/CEO_STATE.md`, deletes only the new test and spec, and removes the temporary worker worktree if unintegrated. Do not modify cached real fonts, prior proposals, `data/`, `logs/`, CAP-004 evidence, unrelated dirty-worktree changes, or schedules. If full verification exposes a regression, stop rather than weakening the integrity checks or existing tests.
