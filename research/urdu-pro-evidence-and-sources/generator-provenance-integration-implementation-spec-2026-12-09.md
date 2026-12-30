# Generator corpus-provenance integration spec — 2026-12-09

**Scope disclaimer:** this is a bounded integrity-metadata integration only. It grants no source, licence, clean-room, registry, font, training, rendering, model-quality, certification, inference, or schedule approval. No real corpus, real font file, network, rendering, training, inference, scoring, locked-test read, or output dataset is included in the worker tests.

The Neon pre-change guard initially returned `DENY reason=daily cap for deepai/gemini-4-neon reached (10/10)`. After the owner refreshed the live state file, the guard allowed one plan call. Neon returned **ISSUES FOUND** (12 Theos recorded): restore strict exception-context assertions, add single-pass/multi-font/count-type coverage, and run corpus plus full verification after integration. These findings are mandatory. Reserve the second permitted Neon call for post-test review; do not substitute another paid reviewer.

## Objective and compatibility

Bind the exact ordered input text pool and the selected font's pinned bytes to each successfully generated synthetic `Sample`, using only scalar `Sample.meta` fields. Reuse the reviewed `corpus_digest()` primitive; do not duplicate its hashing logic. Preserve all existing text selection, RNG draws, retry arithmetic, QA, image bytes, labels, UIDs, split groups, manifest root-digest semantics, and public function signatures.

Do not put the full per-document digest list into every sample: that would duplicate corpus metadata O(N²). Do not change `Sample`, `ManifestEntry`, `Manifest`, `data/__init__.py`, normalization, scoring, or any registry/card/proposal/schedule file.

## Files and ownership

DeepSeek edits exactly these two files in an isolated no-commit worktree:

1. `src/qalam_ocr/data/generate.py` (baseline SHA256 `ac4e4afa7666e7c997c34ccdf62f5cca9755d9225b0696bf111eb1b641dc4885`).
2. `tests/test_generate.py` (baseline SHA256 `8bba7c80bed92395b12cbba30efea0709a2d83a7892d913bc3088d14d90802c9`).

Kimi writes this spec, reviews the exact diff, integrates only these two files, and runs final verification. The existing dirty generator/font/corpus/state changes are unrelated and must be preserved.

## Production contract

In `generate.py`, import `corpus_digest` from `.provenance` and define one private or module-level constant with the exact value `qalam-generate-synthetic/v1` for the generator metadata version. Keep `__all__` unchanged.

At the beginning of `generate_synthetic`, preserve the existing materialization and font-resolution order:

```python
texts = list(pool) if pool is not None else list(iter_texts())
fonts = plan.resolved_fonts()
```

For `plan.count > 0`, compute `corpus = corpus_digest(texts)` immediately after font resolution and before any RNG/render/QA work. For `plan.count <= 0`, preserve the existing empty-result behavior and do not require a nonempty corpus or perform digest validation; no samples can carry provenance in that case. Do not call `iter_texts()` more than once and do not normalize or otherwise alter `texts`.

For every successfully yielded sample, add these exact scalar keys to the existing `meta` dictionary, without removing or changing existing keys (`layout`, image QA fields, `degradation`, `seed`, `synthetic`, and renderer metadata):

| Key | Value |
| --- | --- |
| `generator_schema_version` | `qalam-generate-synthetic/v1` |
| `plan_seed` | `plan.seed` as an integer |
| `corpus_schema_version` | `corpus.schema_version` |
| `corpus_sha256` | `corpus.sha256` |
| `corpus_document_count` | `corpus.document_count` |
| `corpus_codepoint_count` | `corpus.codepoint_count` |
| `corpus_utf8_byte_count` | `corpus.utf8_byte_count` |
| `font_sha256` | `FONTS[style.font_key].sha256` |

`style.font_key` is the actual key passed to the layout renderer; use it rather than guessing from `item.meta` (which test doubles may omit). Do not read font files or rehash them in the generator. The existing font-integrity module remains the authority for byte verification; this field is a provenance reference, not a new approval or integrity check.

The existing `Sample.to_manifest()` scalar filter must therefore retain every new field automatically. Do not make nested `degradation` or full corpus documents manifest-visible. No raw source text may be added to metadata, exceptions, or manifests. Digest/count metadata is integrity evidence only, not confidentiality or rights clearance.

## Required synthetic tests

Add a separate no-font test class to `tests/test_generate.py`; do not run or depend on the existing real-font `GenerateTests` class. Reuse the existing `fake_item`, `POOL_TEXT`, `RenderStyle`, `mock`, and `FONTS` fixtures. Patch `SyntheticPlan.resolved_fonts`, `generate.random_style`, and `generate._render_one` exactly as the existing `AttemptExhaustionTests` helper does, so no font cache, font loader, network, or real renderer is touched.

Cover at least:

1. **Exact provenance fields:** with `pool=[POOL_TEXT, "ab"]`, `count=2`, fixed seed, `degrade_probability=0`, and a fake renderer, every sample has all eight keys above with exact values from `corpus_digest([POOL_TEXT, "ab"])`, the plan seed, the generator version, and `FONTS[font_key].sha256`. The known corpus reference digest is `aad7df814c741fe1b1e2064d8ad4366d1792424a2ac1d9a81043ca6cda885478`.
2. **Manifest survival and no source text:** `Sample.to_manifest("train")["meta"]` contains the same scalar fields and values; `Manifest.from_samples(samples).to_jsonl()` is JSON-serializable, retains the fields, and contains neither the second source document `"ab"` as a standalone value nor raw corpus documents. Existing `text_sha256`/image hashes and manifest root-digest behavior are not changed by this shard.
3. **Pool identity sensitivity:** two otherwise identical runs with different ordered pools produce different `corpus_sha256` values while preserving the requested sample count; no source text is emitted in the metadata.
4. **Determinism:** repeated same-plan/same-pool fake runs produce identical provenance metadata, labels, and image bytes; changing `plan.seed` changes `plan_seed` but not the corpus digest.
5. **Fail-closed invalid pool:** an unpaired-surrogate document raises the reviewed index-only `ValueError` before the fake renderer is called; assert `__cause__ is None` **and `__context__ is None`**, no source text in `str(exc)`/`repr(exc)`, and zero renderer calls. An empty pool with positive count fails through the digest's fixed empty-corpus `ValueError` before rendering.
6. **Zero-count compatibility:** `count=0` returns no samples and does not call the fake renderer, including with an empty pool; no provenance sample is fabricated. Negative counts retain the same empty behavior.
7. **Font binding:** the emitted `font_sha256` is exactly the selected fake style's registry hash, not a font filename, lockfile value, or placeholder.
8. **Single-pass pool:** a one-pass generator/iterator pool produces the same corpus metadata and samples as the equivalent list pool; the generator is materialized exactly once and is not exhausted before rendering.
9. **Multi-font binding:** fake `random_style` selects at least two registry font keys across successful samples; each sample's `font_sha256` matches its own selected style key, while all samples share identical corpus metadata.
10. **Scalar/count integrity:** all three corpus count fields and `plan_seed` are exact `int` instances (not bool), and neither sample metadata nor manifest JSON contains a `documents` per-document digest list.

Tests must use only synthetic in-memory strings/images and temporary test state if needed; no real corpus or asset paths. Do not weaken existing exhaustion tests or alter their expected attempt counts.

Worker runs only the new provenance class and the existing `AttemptExhaustionTests` (no real-font class), plus Ruff on the two edited files and `py_compile`. Kimi runs the complete focused generator/data/corpus tests, Ruff, compilation, and full `./scripts/verify.sh` after integration.

## Acceptance, state, and rollback

Acceptance requires exact fields and reference digest, manifest scalar retention, deterministic behavior, invalid-input fail-closed behavior, unchanged existing generator semantics, focused tests/Ruff/compilation, and full verification. Record final hashes, test counts, guard deferral, and the absence of training/scoring/rendering/asset approval in `.ai/CEO_STATE.md` within its 200-line guard. No ROADMAP change is needed for this two-file shard.

Rollback removes only this spec's two implementation/test edits and restores the prior generator/test bytes and state entry; preserve the reviewed corpus primitive, all prior generator/font changes, CAP-004 evidence, proposals, unrelated dirty-worktree changes, and schedules. If a check fails, stop and review rather than weakening strict validation, source-text redaction, retry arithmetic, or manifest compatibility.
