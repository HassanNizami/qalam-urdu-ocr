# Deterministic corpus digest implementation spec — 2026-12-09

**Scope disclaimer:** this is a pure integrity/provenance primitive only. It grants no source, licence, clean-room, registry, training, rendering, model-quality, certification, or schedule approval. No real corpus, normalization change, file/network ingestion, rendering, training, inference, or scoring is included.

Neon pre-change review returned ISSUES FOUND. Its top-level container, exception-context, version-alignment, strict-type, and additional test requirements are mandatory parts of this spec. The reserved Neon post-test call remains.

## Public surface

Create `src/qalam_ocr/data/provenance.py` with `__all__ = ["DocumentDigest", "CorpusDigest", "corpus_digest"]` only. Do not edit `data/__init__.py` or any other production module.

```python
class DocumentDigest(frozen dataclass):
    index: int
    sha256: str
    codepoints: int
    utf8_bytes: int

class CorpusDigest(frozen dataclass):
    sha256: str
    document_count: int
    codepoint_count: int
    utf8_byte_count: int
    documents: tuple[DocumentDigest, ...]
    schema_version: str = "qalam-corpus-digest/v1"

def corpus_digest(texts: Iterable[str]) -> CorpusDigest: ...
```

Each dataclass has `to_dict()` returning fresh JSON-serializable containers:

- Document keys exactly `index`, `sha256`, `codepoints`, `utf8_bytes`.
- Corpus keys exactly `schema_version`, `sha256`, `document_count`, `codepoint_count`, `utf8_byte_count`, `documents`.
- `documents` is a new list of new document dictionaries on every call. Mutating any returned dict/list must not affect the frozen result or later `to_dict()` calls.
- No source text or exception object is retained in the result.

## Exact hashing and validation contract

Use one aligned constant for schema and domain separation:

```python
CORPUS_SCHEMA_VERSION = "qalam-corpus-digest/v1"
DOMAIN = b"qalam-corpus-digest/v1\0"
```

At function entry reject `isinstance(texts, (str, bytes, bytearray, memoryview))` with a sanitized `TypeError` such as `texts must be an iterable of str documents, not str/bytes`. Never include the supplied value or repr. This prevents a single string or bytes-like object from becoming a character/byte sequence accidentally.

Consume the iterable once, in order, with zero-based indices. For each element:

1. Require `type(text) is str` exactly; subclasses are rejected with `TypeError` containing only the index. No value/type repr is allowed.
2. Encode with strict `text.encode("utf-8")`; apply no NFC/NFD, whitespace, newline, BOM, ZWNJ, or other normalization.
3. If encoding raises `UnicodeEncodeError`, catch it only to set a local sentinel, leave the `except` block, and raise `ValueError(f"document at index {index} is not valid UTF-8")` **outside** the block. The raised error's `__cause__` and `__context__` must both be `None`; never chain or retain the original exception, whose `.object` contains source text.
4. Record per-document `sha256(payload)`, `codepoints = len(text)`, and `utf8_bytes = len(payload)`.

For the overall digest:

```text
SHA256(
    DOMAIN
    || for each document in order: u64be(payload_length) || payload
    || u64be(document_count)
)
```

Use unsigned eight-byte big-endian lengths/counts. Order, duplicates, document boundaries, empty documents, newline form, BOM, ZWNJ, and normalization form all matter. Reject an empty iterable with a fixed `ValueError` containing no content. Allow a single empty-string document as a distinct integrity record; corpus filtering is a separate policy concern.

Unsalted deterministic hashes and lengths provide integrity, not confidentiality against dictionary confirmation of known/short strings. Do not claim otherwise.

### Reference vector

For documents `["\u0627", "ab"]`:

- Overall SHA256: `aad7df814c741fe1b1e2064d8ad4366d1792424a2ac1d9a81043ca6cda885478`
- Document 0 SHA256: `be0fa08bb8f12a376ccebf5e748b860328f74eca15696fb2653f984fbfe67ba5`
- Document 1 SHA256: `fb8e20fc2e4c3f248c60c39bd652f3c1347298bb977b8b4d5903b85055620603`
- `document_count = 2`, `codepoint_count = 3`, `utf8_byte_count = 4`.

## Required tests

Create `tests/test_corpus_digest.py` using only synthetic in-memory strings; no files, real corpus, network, rendering, training, or output artifacts.

Cover all of the following:

1. Reference vector, exact dataclass/dict fields, aggregate counts, and per-document hashes.
2. Repeated generator input is deterministic and the generator is exhausted in one pass.
3. Order changes the corpus digest.
4. `['ab', 'c']` differs from `['a', 'bc']`, proving document-boundary framing.
5. Duplicates change the digest/counts.
6. NFC and canonically equivalent NFD inputs differ.
7. ZWNJ presence, CRLF versus LF, and leading BOM each change the digest.
8. Empty iterable raises `ValueError`; one empty document is allowed with zero codepoints/bytes and the standard empty-payload SHA256.
9. Top-level `"abc"`, `""`, `b"abc"`, `bytearray(b"abc")`, and `memoryview(b"abc")` raise sanitized `TypeError` without value leakage.
10. Non-string and `str` subclass elements raise `TypeError` with the index only and no value/type repr; an overriding subclass `encode()` is never called.
11. Unpaired-surrogate failure has the exact index-only message and `__cause__ is None` and `__context__ is None`.
12. Every hash field matches lowercase `[0-9a-f]{64}`; top-level/document `to_dict` key sets are exact; JSON serialization works; no source string appears in the serialized result.
13. Returned dict/list mutation does not affect the frozen result or subsequent `to_dict()` calls.

Worker runs only this test file, ruff on the two new files, and py_compile. No real-font or full-suite run is assigned to the worker.

## Ownership, integration, and rollback

- DeepSeek implements only `src/qalam_ocr/data/provenance.py` and `tests/test_corpus_digest.py` in an isolated no-commit worktree from HEAD.
- Kimi writes this spec, reviews the exact diff, integrates, runs focused tests/ruff/py_compile, full `./scripts/verify.sh`, and obtains the reserved Neon post-test review.
- `.ai/CEO_STATE.md` is the only state file updated, within its 200-line guard.

Rollback deletes only the two new implementation/test files and this spec and restores `.ai/CEO_STATE.md`; remove the temporary worktree if unintegrated. Preserve all prior generator/font work, real assets, proposals, CAP-004 evidence, unrelated dirty-worktree changes, and schedules. If a check fails, stop and review rather than weakening strict validation, exception-redaction, or digest tests.
