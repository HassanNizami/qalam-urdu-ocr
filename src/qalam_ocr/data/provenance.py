"""Deterministic integrity digests for ordered text corpora.

This module records provenance metadata only. It does not normalize text or
provide confidentiality for short or known document contents.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["DocumentDigest", "CorpusDigest", "corpus_digest"]

CORPUS_SCHEMA_VERSION = "qalam-corpus-digest/v1"
DOMAIN = b"qalam-corpus-digest/v1\0"


@dataclass(frozen=True)
class DocumentDigest:
    """Integrity metadata for one document."""

    index: int
    sha256: str
    codepoints: int
    utf8_bytes: int

    def to_dict(self) -> dict[str, object]:
        """Return fresh JSON-serializable metadata for this document."""
        return {
            "index": self.index,
            "sha256": self.sha256,
            "codepoints": self.codepoints,
            "utf8_bytes": self.utf8_bytes,
        }


@dataclass(frozen=True)
class CorpusDigest:
    """Integrity metadata for an ordered corpus."""

    sha256: str
    document_count: int
    codepoint_count: int
    utf8_byte_count: int
    documents: tuple[DocumentDigest, ...]
    schema_version: str = CORPUS_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        """Return fresh JSON-serializable metadata for this corpus."""
        return {
            "schema_version": self.schema_version,
            "sha256": self.sha256,
            "document_count": self.document_count,
            "codepoint_count": self.codepoint_count,
            "utf8_byte_count": self.utf8_byte_count,
            "documents": [document.to_dict() for document in self.documents],
        }


def corpus_digest(texts: Iterable[str]) -> CorpusDigest:
    """Return a deterministic digest for an ordered iterable of documents."""
    if isinstance(texts, (str, bytes, bytearray, memoryview)):
        raise TypeError("texts must be an iterable of str documents, not str/bytes")

    hasher = hashlib.sha256(DOMAIN)
    documents: list[DocumentDigest] = []
    codepoint_count = 0
    utf8_byte_count = 0

    for index, text in enumerate(texts):
        if type(text) is not str:
            raise TypeError(f"document at index {index} must be str")

        encoding_failed = False
        try:
            payload = text.encode("utf-8")
        except UnicodeEncodeError:
            encoding_failed = True

        if encoding_failed:
            raise ValueError(
                f"document at index {index} is not valid UTF-8"
            ) from None

        document = DocumentDigest(
            index=index,
            sha256=hashlib.sha256(payload).hexdigest(),
            codepoints=len(text),
            utf8_bytes=len(payload),
        )
        documents.append(document)
        codepoint_count += document.codepoints
        utf8_byte_count += document.utf8_bytes
        hasher.update(struct.pack(">Q", len(payload)))
        hasher.update(payload)

    if not documents:
        raise ValueError("corpus must contain at least one document")

    hasher.update(struct.pack(">Q", len(documents)))
    return CorpusDigest(
        sha256=hasher.hexdigest(),
        document_count=len(documents),
        codepoint_count=codepoint_count,
        utf8_byte_count=utf8_byte_count,
        documents=tuple(documents),
    )
