"""Tests for the deterministic corpus digest."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import unicodedata
from dataclasses import FrozenInstanceError, fields

import pytest

from qalam_ocr.data.provenance import (
    CORPUS_SCHEMA_VERSION,
    CorpusDigest,
    DocumentDigest,
    corpus_digest,
)

HEX_SHA256 = re.compile(r"[0-9a-f]{64}")
DOCUMENT_KEYS = ["index", "sha256", "codepoints", "utf8_bytes"]
CORPUS_KEYS = [
    "schema_version",
    "sha256",
    "document_count",
    "codepoint_count",
    "utf8_byte_count",
    "documents",
]
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def test_reference_vector_and_exact_fields():
    result = corpus_digest(["ا", "ab"])

    assert result == CorpusDigest(
        sha256="aad7df814c741fe1b1e2064d8ad4366d1792424a2ac1d9a81043ca6cda885478",
        document_count=2,
        codepoint_count=3,
        utf8_byte_count=4,
        documents=(
            DocumentDigest(
                index=0,
                sha256="be0fa08bb8f12a376ccebf5e748b860328f74eca15696fb2653f984fbfe67ba5",
                codepoints=1,
                utf8_bytes=2,
            ),
            DocumentDigest(
                index=1,
                sha256="fb8e20fc2e4c3f248c60c39bd652f3c1347298bb977b8b4d5903b85055620603",
                codepoints=2,
                utf8_bytes=2,
            ),
        ),
    )
    assert result.schema_version == CORPUS_SCHEMA_VERSION == "qalam-corpus-digest/v1"
    assert [field.name for field in fields(DocumentDigest)] == DOCUMENT_KEYS
    assert [field.name for field in fields(CorpusDigest)] == [
        "sha256",
        "document_count",
        "codepoint_count",
        "utf8_byte_count",
        "documents",
        "schema_version",
    ]
    assert result.to_dict() == {
        "schema_version": "qalam-corpus-digest/v1",
        "sha256": "aad7df814c741fe1b1e2064d8ad4366d1792424a2ac1d9a81043ca6cda885478",
        "document_count": 2,
        "codepoint_count": 3,
        "utf8_byte_count": 4,
        "documents": [
            {
                "index": 0,
                "sha256": "be0fa08bb8f12a376ccebf5e748b860328f74eca15696fb2653f984fbfe67ba5",
                "codepoints": 1,
                "utf8_bytes": 2,
            },
            {
                "index": 1,
                "sha256": "fb8e20fc2e4c3f248c60c39bd652f3c1347298bb977b8b4d5903b85055620603",
                "codepoints": 2,
                "utf8_bytes": 2,
            },
        ],
    }


def test_generator_is_deterministic_and_exhausted_in_one_pass():
    seen: list[str] = []

    def source():
        for text in ("a", "bc"):
            seen.append(text)
            yield text

    generator = source()
    first = corpus_digest(generator)
    assert seen == ["a", "bc"]
    assert list(generator) == []

    second = corpus_digest(text for text in ("a", "bc"))
    assert first == second


def test_order_changes_corpus_digest():
    forward = corpus_digest(["a", "bc"])
    reverse = corpus_digest(["bc", "a"])

    assert forward.document_count == reverse.document_count == 2
    assert forward.codepoint_count == reverse.codepoint_count == 3
    assert forward.utf8_byte_count == reverse.utf8_byte_count == 3
    assert [document.sha256 for document in forward.documents] == [
        reverse.documents[1].sha256,
        reverse.documents[0].sha256,
    ]
    assert forward.sha256 != reverse.sha256


def test_document_boundaries_are_framed():
    first = corpus_digest(["ab", "c"])
    second = corpus_digest(["a", "bc"])

    assert first.codepoint_count == second.codepoint_count == 3
    assert first.utf8_byte_count == second.utf8_byte_count == 3
    assert first.sha256 != second.sha256


def test_duplicates_change_digest_and_counts():
    once = corpus_digest(["same"])
    twice = corpus_digest(["same", "same"])

    assert once.documents[0].sha256 == twice.documents[0].sha256
    assert twice.document_count == 2
    assert twice.codepoint_count == 8
    assert twice.utf8_byte_count == 8
    assert once.sha256 != twice.sha256


def test_nfc_and_nfd_are_not_normalized():
    nfc = "\u00e9"
    nfd = "e\u0301"
    assert unicodedata.normalize("NFC", nfd) == nfc

    nfc_result = corpus_digest([nfc])
    nfd_result = corpus_digest([nfd])
    assert nfc_result.codepoint_count == 1
    assert nfd_result.codepoint_count == 2
    assert nfc_result.utf8_byte_count == 2
    assert nfd_result.utf8_byte_count == 3
    assert nfc_result.documents[0].sha256 != nfd_result.documents[0].sha256
    assert nfc_result.sha256 != nfd_result.sha256


def test_zwnj_presence_changes_digest():
    with_zwnj = corpus_digest(["a\u200cb"])
    without_zwnj = corpus_digest(["ab"])

    assert with_zwnj.codepoint_count == 3
    assert without_zwnj.codepoint_count == 2
    assert with_zwnj.sha256 != without_zwnj.sha256


def test_crlf_and_lf_are_distinct():
    crlf = corpus_digest(["line1\r\nline2"])
    lf = corpus_digest(["line1\nline2"])

    assert crlf.codepoint_count == lf.codepoint_count + 1
    assert crlf.utf8_byte_count == lf.utf8_byte_count + 1
    assert crlf.sha256 != lf.sha256


def test_leading_bom_changes_digest():
    with_bom = corpus_digest(["\ufeffabc"])
    without_bom = corpus_digest(["abc"])

    assert with_bom.codepoint_count == without_bom.codepoint_count + 1
    assert with_bom.utf8_byte_count == without_bom.utf8_byte_count + 3
    assert with_bom.sha256 != without_bom.sha256


def test_empty_iterable_is_rejected():
    for empty in ([], iter(())):
        with pytest.raises(ValueError) as caught:
            corpus_digest(empty)
        assert str(caught.value) == "corpus must contain at least one document"


def test_single_empty_document_is_allowed():
    result = corpus_digest([""])

    assert result.document_count == 1
    assert result.codepoint_count == 0
    assert result.utf8_byte_count == 0
    assert result.documents == (
        DocumentDigest(index=0, sha256=EMPTY_SHA256, codepoints=0, utf8_bytes=0),
    )
    assert result.sha256 == hashlib.sha256(
        b"qalam-corpus-digest/v1\0" + struct.pack(">Q", 0) + struct.pack(">Q", 1)
    ).hexdigest()


@pytest.mark.parametrize("value", ["abc", "", b"abc", bytearray(b"abc"), memoryview(b"abc")])
def test_top_level_text_like_values_are_rejected(value):
    with pytest.raises(TypeError) as caught:
        corpus_digest(value)
    assert str(caught.value) == (
        "texts must be an iterable of str documents, not str/bytes"
    )
    assert "abc" not in str(caught.value)


@pytest.mark.parametrize(
    "value", [None, 123, b"abc", bytearray(b"abc"), memoryview(b"abc")]
)
def test_non_string_elements_are_rejected_with_index_only(value):
    with pytest.raises(TypeError) as caught:
        corpus_digest(["ok", value])
    assert str(caught.value) == "document at index 1 must be str"


def test_str_subclass_is_rejected_without_calling_encode():
    class OverridingStr(str):
        encode_calls = 0

        def encode(self, *args, **kwargs):
            type(self).encode_calls += 1
            return super().encode(*args, **kwargs)

    value = OverridingStr("subclass-source-secret")
    with pytest.raises(TypeError) as caught:
        corpus_digest(["ok", value])

    assert str(caught.value) == "document at index 1 must be str"
    assert "subclass-source-secret" not in str(caught.value)
    assert "OverridingStr" not in str(caught.value)
    assert OverridingStr.encode_calls == 0


def test_unpaired_surrogate_has_redacted_unchained_error():
    with pytest.raises(ValueError) as caught:
        corpus_digest(["ok", "\ud800"])

    error = caught.value
    assert str(error) == "document at index 1 is not valid UTF-8"
    assert error.__cause__ is None
    assert error.__context__ is None
    assert "\ud800" not in str(error)


def test_hashes_key_sets_json_and_no_source_retention():
    source = "SOURCE_TEXT_THAT_MUST_NOT_BE_RETAINED"
    result = corpus_digest([source, "", "\u0627"])
    payload = result.to_dict()

    assert list(payload) == CORPUS_KEYS
    assert set(payload) == set(CORPUS_KEYS)
    assert HEX_SHA256.fullmatch(result.sha256)
    for document, document_dict in zip(
        result.documents, payload["documents"], strict=True
    ):
        assert list(document_dict) == DOCUMENT_KEYS
        assert set(document_dict) == set(DOCUMENT_KEYS)
        assert HEX_SHA256.fullmatch(document.sha256)
        assert document.sha256 == document_dict["sha256"]
    assert payload["documents"][0]["sha256"] == hashlib.sha256(source.encode("utf-8")).hexdigest()

    serialized = json.dumps(payload, ensure_ascii=False)
    assert json.loads(serialized) == payload
    assert source not in serialized
    assert source not in repr(result)


def test_to_dict_returns_fresh_mutable_containers():
    result = corpus_digest(["alpha", "beta"])
    original = result.to_dict()

    mutated = result.to_dict()
    mutated["schema_version"] = "changed"
    mutated["sha256"] = "0" * 64
    mutated["document_count"] = 999
    mutated["codepoint_count"] = 999
    mutated["utf8_byte_count"] = 999
    mutated["documents"].clear()
    mutated["documents"].append({"index": 7})

    assert result.to_dict() == original
    assert result.to_dict() is not result.to_dict()
    assert result.to_dict()["documents"] is not result.to_dict()["documents"]

    fresh = result.to_dict()
    fresh["documents"][0]["sha256"] = "f" * 64
    assert result.to_dict() == original

    with pytest.raises(FrozenInstanceError):
        result.sha256 = "0" * 64
    with pytest.raises(FrozenInstanceError):
        result.documents[0].sha256 = "0" * 64
