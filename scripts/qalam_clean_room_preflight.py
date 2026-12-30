"""Deny-by-default clean-room registry and run-card preflight validator.

This module is standalone: standard library only, no Torch, training runner, data
decoder, network, or production package imports.  It validates a synthetic or real
registry and run card, recursively checks lineage, and verifies only files below an
explicitly supplied clean-room root.  Locked collections, locked path components,
symlinked roots, and symlinked policy-input paths are rejected before any asset or
policy file is opened, so a locked path is never read.

The nested registry schema is intentionally strict.  Unknown fields are denied at
every level, empty registries/cards deny, and only exact, allowlisted license
obligations can reach an allow decision.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

REGISTRY_SCHEMA_VERSION = "qalam-clean-room-registry/1"
PREFLIGHT_SCHEMA_VERSION = "qalam-clean-room-preflight/1"

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_CANDIDATE_RE = re.compile(r"^clean-room-candidate-[A-Za-z0-9][A-Za-z0-9._-]*$")

_BYPASS_ENV = frozenset({"QALAM_ALLOW_UNAPPROVED", "QALAM_BYPASS_PREFLIGHT", "QALAM_FORCE"})

_REGISTRY_KEYS = frozenset(
    {
        "schema_version",
        "registry_id",
        "generated_utc",
        "allowlist_version",
        "target_license",
        "assets",
        "denylist",
        "approved_dev_val_manifests",
        "locked_test_collections",
    }
)

_ASSET_KEYS = frozenset(
    {
        "asset_id",
        "asset_class",
        "intended_use",
        "canonical_source",
        "local",
        "license",
        "provenance",
        "negative_attestations",
        "owner_approval",
        "status",
        "added_utc",
        "last_reviewed_utc",
    }
)

_CANONICAL_KEYS = frozenset(
    {"source_id", "uri", "snapshot_sha256", "source_collection_id", "retrieved_utc"}
)
_LOCAL_KEYS = frozenset({"path", "sha256"})
_LICENSE_KEYS = frozenset(
    {
        "license_id",
        "evidence_refs",
        "rights",
        "prohibitions",
        "attribution_text",
        "usage_scope",
        "notice_ref",
        "pd_jurisdiction",
        "pd_basis",
    }
)
_RIGHT_KEYS = frozenset({"commercial_use", "redistribution", "training_use", "derivative_works"})
_PROHIBITION_KEYS = frozenset({"noncommercial", "no_derivatives", "share_alike"})

_PROVENANCE_KEYS = frozenset(
    {
        "parents",
        "ancestors",
        "source_collection_id",
        "collection_id",
        "split",
        "transcript_ref",
        "label_origin",
        "source_chain",
        "generator",
        "text_source_asset_ids",
        "font_asset_ids",
        "shaping_renderer_asset_id",
        "code_asset_ids",
        "init_type",
        "training_data_ancestry",
        "lm_source_ids",
        "augmentation_source_ids",
        "independent_provenance",
        "inherits_utrnet_vocabulary",
        "sample_ids",
        "image_sha256s",
        "cluster_ids",
        "source_doc_ids",
    }
)

_ATTESTATION_KEYS = frozenset(
    {
        "no_restricted_outputs",
        "no_restricted_logits",
        "no_restricted_pseudo_labels",
        "no_error_driven_curation",
        "no_locked_test_reads",
    }
)

_APPROVAL_KEYS = frozenset({"status", "approved_by", "approved_at", "expires_at", "scope"})

_RUN_CARD_KEYS = frozenset(
    {
        "card_id",
        "candidate_name",
        "registry_sha256",
        "allowlist_version",
        "asset_ids",
        "code_asset_ids",
        "init_asset_id",
        "retention_policy_sha256",
        "tail_policy_sha256",
        "training_card_id",
        "owner_signoff",
        "training_authorized",
    }
)

_MANIFEST_KEYS = frozenset(
    {
        "manifest_id",
        "asset_id",
        "split",
        "sha256",
        "approval",
        "sample_ids",
        "image_sha256s",
        "cluster_ids",
        "source_doc_ids",
    }
)

_ASSET_CLASSES = frozenset(
    {
        "real_labeled_image_transcript",
        "synthetic_text",
        "rendering_font",
        "pretrained_backbone_or_initialization",
        "lm_corpus_or_lexicon",
        "background_or_augmentation",
        "training_or_preprocessing_code",
        "tokenizer_charset",
        "shaping_renderer",
    }
)

_INTENDED_USES = frozenset(
    {
        "training_data",
        "rendering",
        "initialization",
        "language_modeling",
        "augmentation",
        "preprocessing",
        "training_code",
        "tokenization",
    }
)

_DATA_TEXT_LICENSES = frozenset(
    {"CC0-1.0", "CC-BY-4.0", "ODC-By-1.0", "CDLA-Permissive-2.0", "PD-DOCUMENTED"}
)
_FONT_LICENSES = frozenset({"OFL-1.1", "Apache-2.0"})
_CODE_LICENSES = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"})
_ALL_LICENSES = _DATA_TEXT_LICENSES | _FONT_LICENSES | _CODE_LICENSES

_LICENSE_FAMILY = {
    "real_labeled_image_transcript": _DATA_TEXT_LICENSES,
    "synthetic_text": _DATA_TEXT_LICENSES,
    "rendering_font": _FONT_LICENSES,
    "pretrained_backbone_or_initialization": _CODE_LICENSES,
    "lm_corpus_or_lexicon": _DATA_TEXT_LICENSES,
    "background_or_augmentation": _DATA_TEXT_LICENSES,
    "training_or_preprocessing_code": _CODE_LICENSES,
    "tokenizer_charset": _CODE_LICENSES,
    "shaping_renderer": _CODE_LICENSES,
}

_DATA_CLASSES = frozenset(
    {
        "real_labeled_image_transcript",
        "synthetic_text",
        "lm_corpus_or_lexicon",
        "background_or_augmentation",
    }
)
_TEXT_SOURCE_CLASSES = frozenset(
    {"real_labeled_image_transcript", "synthetic_text", "lm_corpus_or_lexicon"}
)
_LM_SOURCE_CLASSES = frozenset({"real_labeled_image_transcript", "synthetic_text"})
_INIT_ANCESTRY_CLASSES = frozenset({"real_labeled_image_transcript", "synthetic_text"})
# Allowed classes for a synthetic asset's source_chain.  Fonts, renderers, code,
# and backgrounds are legitimate source-chain entries, and an LM corpus is
# admitted here just as in text_source_asset_ids; a tracked initialization is
# the only class the source chain rejects.
_SYNTH_SOURCE_CLASSES = frozenset(
    {
        "real_labeled_image_transcript",
        "synthetic_text",
        "lm_corpus_or_lexicon",
        "rendering_font",
        "shaping_renderer",
        "training_or_preprocessing_code",
        "background_or_augmentation",
    }
)
_RUN_CARD_ASSET_CLASSES = frozenset(
    {
        "real_labeled_image_transcript",
        "synthetic_text",
        "rendering_font",
        "lm_corpus_or_lexicon",
        "background_or_augmentation",
        "tokenizer_charset",
        "shaping_renderer",
    }
)

_LOCKED_COLLECTIONS = frozenset({"unb", "ref400", "ref345", "nust", "pucit", "utrset"})
_LOCKED_PATH_COMPONENTS = frozenset(
    {
        "locked",
        "locked-test",
        "locked-tests",
        "locked_test",
        "locked_tests",
        "locked-collection",
        "locked-collections",
        "locked_collection",
        "locked_collections",
        "locked_test_collections",
        "locked-test-collections",
    }
)
_STATIC_DENYLIST = frozenset(
    {
        "utrnet",
        "utrset",
        "charlm6",
        "qalam-pro",
        "w48",
        "qalam-1",
        "qalam-2",
        "qalam-3",
        "wikisource-cc-by-sa",
        "urdu-ocr-1m",
        "alto-unlicensed",
        "mined-news",
        "archive-pd-unverified",
    }
)

_REF_LIST_KEYS = (
    "parents",
    "ancestors",
    "source_chain",
    "text_source_asset_ids",
    "font_asset_ids",
    "code_asset_ids",
    "training_data_ancestry",
    "lm_source_ids",
    "augmentation_source_ids",
)

_CLI_OPTIONS = frozenset(
    {
        "--registry",
        "--registry-sha256",
        "--run-card",
        "--run-card-sha256",
        "--root",
        "--output",
        "--as-of",
    }
)
_REQUIRED_CLI_OPTIONS = (
    "--registry",
    "--registry-sha256",
    "--run-card",
    "--run-card-sha256",
    "--root",
    "--output",
    "--as-of",
)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _placeholder_hash(value: str) -> bool:
    if len(set(value)) == 1:
        return True
    known = {
        "0123456789abcdef" * 4,
        "1234567890abcdef" * 4,
        "deadbeef" * 8,
        "abcdef0123456789" * 4,
    }
    return value in known


def _hash_problem(value: object) -> str | None:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        return "invalid"
    if _placeholder_hash(value):
        return "placeholder"
    return None


def _check_hash(value: object, label: str, reasons: set[str]) -> bool:
    problem = _hash_problem(value)
    if problem is not None:
        reasons.add(f"{label}_{problem}")
        return False
    return True


def _add_keys(value: object, expected: frozenset[str], where: str, reasons: set[str]) -> bool:
    if not isinstance(value, Mapping):
        reasons.add(f"{where}_not_object")
        return False
    actual = set(value)
    if actual - set(expected):
        reasons.add(f"{where}_unknown_field")
    if set(expected) - actual:
        reasons.add(f"{where}_missing_field")
    return True


def _string_list(
    value: object,
    label: str,
    reasons: set[str],
    *,
    require_nonempty: bool = True,
) -> list[str] | None:
    if not isinstance(value, list):
        reasons.add(f"{label}_invalid")
        return None
    if require_nonempty and not value:
        reasons.add(f"{label}_empty")
        return None
    out: list[str] = []
    ok = True
    for item in value:
        if not _text(item):
            reasons.add(f"{label}_invalid")
            ok = False
        else:
            out.append(item)
    return out if ok else None


def _parse_time(value: object, label: str, reasons: set[str]) -> datetime | None:
    if not _text(value):
        reasons.add(f"{label}_invalid")
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        reasons.add(f"{label}_invalid")
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        reasons.add(f"{label}_naive")
        return None
    return parsed


def _parse_optional_time(value: object, label: str, reasons: set[str]) -> datetime | None:
    if value is None:
        return None
    return _parse_time(value, label, reasons)


def _after(value: datetime, reference: datetime) -> bool:
    return value > reference


def _matches_any(value: str, tokens: frozenset[str]) -> bool:
    folded = value.casefold()
    return any(token.casefold() in folded for token in tokens if token)


def _sha256_file(path: Path, reasons: set[str]) -> str | None:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        reasons.add("local_unreadable")
        return None
    return digest.hexdigest()


def _has_symlink_component(root: Path, candidate: Path) -> bool:
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return False
    current = root
    for part in relative.parts:
        current = current / part
        try:
            if current.is_symlink():
                return True
        except OSError:
            return False
    return False


def _path_is_locked(resolved: Path, root: Path, locked_tokens: frozenset[str]) -> bool:
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        return False
    for part in relative.parts:
        if part.casefold() in _LOCKED_PATH_COMPONENTS:
            return True
        if _matches_any(part, locked_tokens):
            return True
    return False


def _path_component_matches_locked(path: Path, locked_tokens: frozenset[str]) -> bool:
    return any(
        part.casefold() in _LOCKED_PATH_COMPONENTS or _matches_any(part, locked_tokens)
        for part in path.parts
    )


def _path_has_symlink_component(path: Path) -> bool:
    for component in (path, *path.parents):
        try:
            if component.is_symlink():
                return True
        except (OSError, ValueError):
            return True
    return False


def _locked_tokens_for_root(registry: object) -> frozenset[str]:
    tokens: set[str] = set(_LOCKED_COLLECTIONS)
    if isinstance(registry, Mapping):
        declared = registry.get("locked_test_collections")
        if isinstance(declared, list):
            tokens.update(item for item in declared if _text(item))
    return frozenset(tokens)


def _resolve_clean_room_root(
    root: object,
    *,
    locked_tokens: frozenset[str],
    reasons: set[str],
) -> Path | None:
    if not isinstance(root, (str, os.PathLike)):
        reasons.add("root_invalid")
        return None
    try:
        supplied = Path(os.fspath(root)).absolute()
    except (OSError, TypeError, ValueError):
        reasons.add("root_invalid")
        return None
    supplied_symlink = _path_has_symlink_component(supplied)
    supplied_locked = _path_component_matches_locked(supplied, locked_tokens)
    try:
        resolved = supplied.resolve()
    except (OSError, RuntimeError, ValueError):
        reasons.add("root_invalid")
        return None
    resolved_symlink = _path_has_symlink_component(resolved)
    resolved_locked = _path_component_matches_locked(resolved, locked_tokens)
    if supplied_symlink or resolved_symlink:
        reasons.add("root_symlink")
    if supplied_locked or resolved_locked:
        reasons.add("root_locked")
    if not resolved.is_dir():
        reasons.add("root_not_directory")
        return None
    if supplied_symlink or resolved_symlink or supplied_locked or resolved_locked:
        return None
    return resolved


def _metadata_strings(raw: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    value = raw.get("asset_id")
    if _text(value):
        out.append(value)
    canonical = raw.get("canonical_source")
    if isinstance(canonical, Mapping):
        for key in ("source_id", "uri", "source_collection_id"):
            value = canonical.get(key)
            if _text(value):
                out.append(value)
    provenance = raw.get("provenance")
    if isinstance(provenance, Mapping):
        for key in (
            "source_collection_id",
            "collection_id",
            "generator",
            "transcript_ref",
        ):
            value = provenance.get(key)
            if _text(value):
                out.append(value)
        for key in _REF_LIST_KEYS:
            values = provenance.get(key)
            if isinstance(values, list):
                out.extend(item for item in values if _text(item))
        shaping = provenance.get("shaping_renderer_asset_id")
        if _text(shaping):
            out.append(shaping)
    return out


def _metadata_denial(
    values: Sequence[str],
    locked_tokens: frozenset[str],
    taint_tokens: frozenset[str],
    reasons: set[str],
) -> tuple[bool, bool]:
    locked = False
    tainted = False
    for value in values:
        if _matches_any(value, locked_tokens):
            locked = True
            reasons.add("locked_source_metadata")
        elif _matches_any(value, taint_tokens):
            tainted = True
            reasons.add("lineage_tainted")
    return locked, tainted


def _validate_license(
    license_value: object,
    asset_class: str | None,
    reasons: set[str],
) -> str | None:
    if not isinstance(license_value, Mapping):
        reasons.add("license_not_object")
        return None
    _add_keys(license_value, _LICENSE_KEYS, "license", reasons)
    license_id = license_value.get("license_id")
    if not _text(license_id):
        reasons.add("license_id_invalid")
        license_id = None
    else:
        family = _LICENSE_FAMILY.get(asset_class) if asset_class else None
        if family is not None and license_id not in family:
            reasons.add("license_not_allowlisted")

    rights = license_value.get("rights")
    if not isinstance(rights, Mapping):
        reasons.add("license_rights_invalid")
    else:
        _add_keys(rights, _RIGHT_KEYS, "license_rights", reasons)
        for key in sorted(_RIGHT_KEYS):
            if rights.get(key) is not True:
                reasons.add("license_right_missing")

    prohibitions = license_value.get("prohibitions")
    if not isinstance(prohibitions, Mapping):
        reasons.add("license_prohibitions_invalid")
    else:
        _add_keys(prohibitions, _PROHIBITION_KEYS, "license_prohibitions", reasons)
        for key in sorted(_PROHIBITION_KEYS):
            if prohibitions.get(key) is not False:
                reasons.add("license_prohibition_present")

    evidence = license_value.get("evidence_refs")
    if not isinstance(evidence, list) or not evidence:
        reasons.add("license_evidence_missing")
    else:
        for ref in evidence:
            if not _text(ref) or not ref.startswith("sha256:"):
                reasons.add("license_evidence_invalid")
                continue
            _check_hash(ref.removeprefix("sha256:"), "license_evidence", reasons)

    for key in (
        "attribution_text",
        "notice_ref",
        "pd_jurisdiction",
        "pd_basis",
    ):
        value = license_value.get(key)
        if value is not None and not _text(value):
            reasons.add("license_field_invalid")

    usage_scope = license_value.get("usage_scope")
    if usage_scope is not None and usage_scope not in {"render_only", "redistribute"}:
        reasons.add("license_field_invalid")

    if license_id in {"CC-BY-4.0", "ODC-By-1.0"}:
        if not _text(license_value.get("attribution_text")):
            reasons.add("license_attribution_required")
    if license_id == "OFL-1.1":
        if usage_scope not in {"render_only", "redistribute"}:
            reasons.add("license_usage_scope_required")
        if not _text(license_value.get("notice_ref")):
            reasons.add("license_notice_ref_required")
    if license_id == "PD-DOCUMENTED":
        if not _text(license_value.get("pd_jurisdiction")):
            reasons.add("license_pd_jurisdiction_required")
        if not _text(license_value.get("pd_basis")):
            reasons.add("license_pd_basis_required")
        if not isinstance(evidence, list) or not evidence:
            reasons.add("license_pd_evidence_required")
    return license_id


def _validate_canonical_source(
    value: object,
    reasons: set[str],
    as_of: datetime | None,
) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        reasons.add("canonical_source_not_object")
        return None
    _add_keys(value, _CANONICAL_KEYS, "canonical_source", reasons)
    for key in ("source_id", "uri", "source_collection_id"):
        if not _text(value.get(key)):
            reasons.add("canonical_source_field_invalid")
    _check_hash(value.get("snapshot_sha256"), "snapshot_sha256", reasons)
    retrieved = _parse_time(value.get("retrieved_utc"), "source_retrieved_utc", reasons)
    if retrieved is not None and as_of is not None and _after(retrieved, as_of):
        reasons.add("source_retrieved_in_future")
    return dict(value)


def _validate_local(
    value: object,
    root: Path | None,
    reasons: set[str],
    locked_tokens: frozenset[str],
    taint_tokens: frozenset[str],
) -> tuple[Path | None, str | None, str | None]:
    if not isinstance(value, Mapping):
        reasons.add("local_not_object")
        return None, None, None
    _add_keys(value, _LOCAL_KEYS, "local", reasons)
    rel = value.get("path")
    declared = value.get("sha256")
    hash_ok = _check_hash(declared, "local_sha256", reasons)
    declared_text = declared if isinstance(declared, str) else None
    if not _text(rel):
        reasons.add("local_path_invalid")
        return None, declared_text, None
    if "\x00" in rel or "\\" in rel:
        reasons.add("local_path_invalid")
        return None, declared_text, None
    if _matches_any(rel, locked_tokens):
        reasons.add("local_path_locked")
        return None, declared_text, None
    if _matches_any(rel, taint_tokens):
        reasons.add("local_path_tainted")
        return None, declared_text, None
    pure = PurePosixPath(rel)
    if pure.is_absolute() or ".." in pure.parts:
        reasons.add("local_path_traversal")
        return None, declared_text, None
    if root is None:
        return None, declared_text, None
    candidate = root / rel
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        reasons.add("local_path_invalid")
        return None, declared_text, None
    if not resolved.is_relative_to(root):
        reasons.add("local_path_escape")
        return None, declared_text, None
    if _path_is_locked(resolved, root, locked_tokens):
        reasons.add("local_path_locked")
        return None, declared_text, None
    if _has_symlink_component(root, candidate):
        reasons.add("local_path_symlink")
        return None, declared_text, None
    if not candidate.is_file():
        reasons.add("local_file_missing")
        return None, declared_text, None
    actual = _sha256_file(candidate, reasons) if hash_ok else None
    if actual is not None and actual != declared:
        reasons.add("local_hash_mismatch")
    return candidate, declared_text, actual


def _validate_provenance(value: object, reasons: set[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        reasons.add("provenance_not_object")
        return {}
    _add_keys(value, _PROVENANCE_KEYS, "provenance", reasons)
    _string_list(value.get("parents"), "provenance_parents", reasons, require_nonempty=False)
    _string_list(value.get("ancestors"), "provenance_ancestors", reasons, require_nonempty=False)
    if not _text(value.get("source_collection_id")):
        reasons.add("provenance_source_collection_invalid")
    for key in (
        "source_chain",
        "text_source_asset_ids",
        "font_asset_ids",
        "code_asset_ids",
        "training_data_ancestry",
        "lm_source_ids",
        "augmentation_source_ids",
        "sample_ids",
        "cluster_ids",
        "source_doc_ids",
    ):
        item = value.get(key)
        if item is not None:
            _string_list(item, f"provenance_{key}", reasons, require_nonempty=True)
    for key in ("collection_id", "transcript_ref", "generator"):
        item = value.get(key)
        if item is not None and not _text(item):
            reasons.add("provenance_field_invalid")
    shaping = value.get("shaping_renderer_asset_id")
    if shaping is not None and not _text(shaping):
        reasons.add("provenance_field_invalid")
    split = value.get("split")
    if split is not None and split not in {"train", "dev", "val"}:
        reasons.add("provenance_field_invalid")
    origin = value.get("label_origin")
    if origin is not None and origin not in {"human", "published"}:
        reasons.add("provenance_field_invalid")
    init_type = value.get("init_type")
    if init_type is not None and init_type not in {"random", "trained"}:
        reasons.add("provenance_field_invalid")
    for key in ("independent_provenance", "inherits_utrnet_vocabulary"):
        item = value.get(key)
        if item is not None and type(item) is not bool:
            reasons.add("provenance_field_invalid")
    images = value.get("image_sha256s")
    if images is not None:
        if not isinstance(images, list):
            reasons.add("provenance_image_sha256s_invalid")
        else:
            for item in images:
                _check_hash(item, "provenance_image_sha256", reasons)
    return dict(value)


def _validate_attestations(value: object, reasons: set[str]) -> None:
    if not isinstance(value, Mapping):
        reasons.add("attestations_not_object")
        return
    _add_keys(value, _ATTESTATION_KEYS, "attestations", reasons)
    for key in sorted(_ATTESTATION_KEYS):
        if key not in value:
            reasons.add("attestation_missing")
        elif value.get(key) is not True:
            reasons.add("attestation_false")


def _check_owner_approval(
    value: object,
    *,
    where: str,
    reasons: set[str],
    as_of: datetime | None,
    required_asset_ids: Sequence[str] | None = None,
    required_registry_sha256: str | None = None,
    required_card_id: str | None = None,
) -> None:
    if not isinstance(value, Mapping):
        reasons.add(f"{where}_not_object")
        return
    _add_keys(value, _APPROVAL_KEYS, where, reasons)
    status = value.get("status")
    if status != "approved":
        if status in {"pending", "revoked"}:
            reasons.add(f"{where}_{status}")
        else:
            reasons.add(f"{where}_status_invalid")
    if not _text(value.get("approved_by")):
        reasons.add(f"{where}_approved_by_invalid")
    approved_at = _parse_time(value.get("approved_at"), f"{where}_approved_at", reasons)
    expires_at = _parse_optional_time(value.get("expires_at"), f"{where}_expires_at", reasons)
    if approved_at is not None and as_of is not None and _after(approved_at, as_of):
        reasons.add(f"{where}_not_yet_valid")
    if expires_at is not None:
        if approved_at is not None and expires_at <= approved_at:
            reasons.add(f"{where}_expiry_before_approval")
        if as_of is not None and expires_at <= as_of:
            reasons.add(f"{where}_expired")

    scope = value.get("scope")
    if not isinstance(scope, Mapping):
        reasons.add(f"{where}_scope_invalid")
        return
    if required_registry_sha256 is not None or required_card_id is not None:
        allowed_scope = {"registry_sha256", "card_id", "asset_ids"}
        required_scope = {"registry_sha256", "card_id"}
    else:
        allowed_scope = {"asset_ids"}
        required_scope = {"asset_ids"}
    if set(scope) - allowed_scope:
        reasons.add(f"{where}_scope_unknown_field")
    if required_scope - set(scope):
        reasons.add(f"{where}_scope_missing_field")
    if required_asset_ids is not None:
        scoped_assets = _string_list(scope.get("asset_ids"), f"{where}_scope_asset_ids", reasons)
        if scoped_assets is not None:
            if not set(required_asset_ids).issubset(set(scoped_assets)):
                reasons.add(f"{where}_scope_mismatch")
    if required_registry_sha256 is not None:
        scoped_hash = scope.get("registry_sha256")
        _check_hash(scoped_hash, f"{where}_scope_registry_sha256", reasons)
        if scoped_hash != required_registry_sha256:
            reasons.add(f"{where}_scope_mismatch")
        if "asset_ids" in scope:
            _string_list(
                scope.get("asset_ids"),
                f"{where}_scope_asset_ids",
                reasons,
            )
    if required_card_id is not None:
        if scope.get("card_id") != required_card_id:
            reasons.add(f"{where}_scope_mismatch")


def _validate_asset(
    raw: object,
    *,
    reasons: set[str],
    root: Path | None,
    as_of: datetime | None,
    locked_tokens: frozenset[str],
    taint_tokens: frozenset[str],
    asset_digests: dict[str, str],
) -> tuple[str | None, dict[str, Any]]:
    if not isinstance(raw, Mapping):
        reasons.add("asset_not_object")
        return None, {}
    _add_keys(raw, _ASSET_KEYS, "asset", reasons)
    asset_id = raw.get("asset_id")
    if not _text(asset_id):
        reasons.add("asset_id_invalid")
        asset_id = None
    asset_class = raw.get("asset_class")
    if asset_class not in _ASSET_CLASSES:
        reasons.add("asset_class_invalid")
        asset_class = None
    if raw.get("intended_use") not in _INTENDED_USES:
        reasons.add("intended_use_invalid")

    locked, tainted = _metadata_denial(_metadata_strings(raw), locked_tokens, taint_tokens, reasons)
    _validate_canonical_source(raw.get("canonical_source"), reasons, as_of)
    _validate_license(raw.get("license"), asset_class, reasons)
    provenance = _validate_provenance(raw.get("provenance"), reasons)
    _validate_attestations(raw.get("negative_attestations"), reasons)
    _check_owner_approval(
        raw.get("owner_approval"),
        where="asset_approval",
        reasons=reasons,
        as_of=as_of,
        required_asset_ids=[asset_id] if asset_id else None,
    )

    status = raw.get("status")
    if status != "approved":
        if status in {"pending", "revoked"}:
            reasons.add(f"asset_status_{status}")
        else:
            reasons.add("asset_status_invalid")
    added = _parse_time(raw.get("added_utc"), "asset_added_utc", reasons)
    reviewed = _parse_time(raw.get("last_reviewed_utc"), "asset_last_reviewed_utc", reasons)
    if added is not None and reviewed is not None and reviewed < added:
        reasons.add("asset_review_before_added")
    if as_of is not None:
        if added is not None and _after(added, as_of):
            reasons.add("asset_added_in_future")
        if reviewed is not None and _after(reviewed, as_of):
            reasons.add("asset_reviewed_in_future")

    read_root = None if (locked or tainted) else root
    _path, declared, actual = _validate_local(
        raw.get("local"), read_root, reasons, locked_tokens, taint_tokens
    )
    if asset_id is not None and actual is not None:
        asset_digests[asset_id] = actual

    info = {
        "id": asset_id,
        "class": asset_class,
        "status": status,
        "provenance": provenance,
        "locked": locked,
        "tainted": tainted,
        "digest": actual or declared,
    }
    return asset_id, info


def _edges(info: Mapping[str, Any]) -> list[str]:
    provenance = info.get("provenance")
    if not isinstance(provenance, Mapping):
        return []
    refs: list[str] = []
    for key in _REF_LIST_KEYS:
        values = provenance.get(key)
        if isinstance(values, list):
            refs.extend(item for item in values if _text(item))
    shaping = provenance.get("shaping_renderer_asset_id")
    if _text(shaping):
        refs.append(shaping)
    return sorted(set(refs))


def _validate_graph(
    infos: Mapping[str, Mapping[str, Any]],
    reasons: set[str],
    taint_tokens: frozenset[str],
) -> None:
    edges: dict[str, list[str]] = {aid: _edges(info) for aid, info in infos.items()}
    for refs in edges.values():
        for ref in refs:
            if _matches_any(ref, taint_tokens):
                reasons.add("lineage_tainted")
            if ref not in infos:
                reasons.add("lineage_dangling")

    state: dict[str, int] = {}
    for start in sorted(infos):
        if state.get(start, 0) != 0:
            continue
        state[start] = 1
        stack: list[tuple[str, Any]] = [(start, iter(edges.get(start, [])))]
        while stack:
            node, iterator = stack[-1]
            try:
                nxt = next(iterator)
            except StopIteration:
                state[node] = 2
                stack.pop()
                continue
            if nxt not in infos:
                continue
            if state.get(nxt, 0) == 1:
                reasons.add("lineage_cycle")
            elif state.get(nxt, 0) == 0:
                state[nxt] = 1
                stack.append((nxt, iter(edges.get(nxt, []))))

    for start in sorted(infos):
        seen: set[str] = set()
        stack = [start]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            info = infos.get(current)
            if info is not None and (info.get("locked") or info.get("tainted")):
                reasons.add("lineage_tainted")
            stack.extend(ref for ref in edges.get(current, []) if ref in infos)


def _require_class_refs(
    refs: Sequence[str] | None,
    infos: Mapping[str, Mapping[str, Any]],
    allowed: frozenset[str],
    reasons: set[str],
) -> None:
    for ref in refs or []:
        target = infos.get(ref)
        if target is None:
            reasons.add("class_link_dangling")
        elif target.get("class") not in allowed:
            reasons.add("class_link_wrong_class")


def _required_class_list(
    provenance: Mapping[str, Any], key: str, reasons: set[str]
) -> list[str] | None:
    value = provenance.get(key)
    if not isinstance(value, list) or not value or not all(_text(item) for item in value):
        reasons.add("class_link_missing")
        return None
    return list(value)


def _class_refs(value: object) -> list[str]:
    """Text refs of a provenance list; malformed, empty, or missing lists yield none."""
    if not isinstance(value, list):
        return []
    return [item for item in value if _text(item)]


def _synth_text_source_refs(provenance: Mapping[str, Any]) -> list[str]:
    """Followable text provenance of one synthetic asset, in a stable order."""
    refs = _class_refs(provenance.get("text_source_asset_ids"))
    refs.extend(_class_refs(provenance.get("source_chain")))
    return refs


def _lm_sources_reach_lm(sources: Sequence[str], infos: Mapping[str, Mapping[str, Any]]) -> bool:
    """True when an LM corpus sources synthetic text that is built from an LM.

    ``sources`` are LM source refs that already passed the direct class checks, so
    only real transcripts and synthetic text occur.  Each synthetic target is
    expanded through its own ``text_source_asset_ids`` and ``source_chain`` until a
    real transcript or a dead end ends the branch.  Reaching an LM corpus that way
    means the corpus sources text distilled from an LM, so the branch is denied.
    Fonts, renderers, code, backgrounds, tokenizers, and initializations are never
    expanded, and a dangling or non-synthetic recursive ref is skipped without
    raising: the direct checks already report it.  The traversal is iterative and
    cycle-safe, so a lineage cycle cannot hang it.

    Only the LM's declared sources seed the traversal; it follows synthetic
    text and source-chain refs, denies reachable LM ancestry, and permits
    ``LM -> synthetic -> real``.
    """
    seen: set[str] = set()
    stack = [ref for ref in reversed(list(sources)) if ref in infos]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        info = infos[current]
        asset_class = info.get("class")
        if asset_class == "lm_corpus_or_lexicon":
            return True
        if asset_class != "synthetic_text":
            continue
        provenance = info.get("provenance")
        if not isinstance(provenance, Mapping):
            continue
        refs = [ref for ref in _synth_text_source_refs(provenance) if ref in infos]
        stack.extend(reversed(refs))
    return False


def _required_class_text(provenance: Mapping[str, Any], key: str, reasons: set[str]) -> str | None:
    value = provenance.get(key)
    if not _text(value):
        reasons.add("class_link_missing")
        return None
    return value


def _validate_class_links(infos: Mapping[str, Mapping[str, Any]], reasons: set[str]) -> None:
    for aid in sorted(infos):
        info = infos[aid]
        asset_class = info.get("class")
        provenance = info.get("provenance")
        if not isinstance(provenance, Mapping):
            continue
        if asset_class == "real_labeled_image_transcript":
            _required_class_text(provenance, "collection_id", reasons)
            _required_class_text(provenance, "transcript_ref", reasons)
            if provenance.get("split") not in {"train", "dev", "val"}:
                reasons.add("class_link_missing")
            if provenance.get("label_origin") not in {"human", "published"}:
                reasons.add("class_link_missing")
        elif asset_class == "synthetic_text":
            chain = _required_class_list(provenance, "source_chain", reasons)
            _required_class_text(provenance, "generator", reasons)
            text = _required_class_list(provenance, "text_source_asset_ids", reasons)
            fonts = _required_class_list(provenance, "font_asset_ids", reasons)
            _required_class_text(provenance, "shaping_renderer_asset_id", reasons)
            code = _required_class_list(provenance, "code_asset_ids", reasons)
            _require_class_refs(chain, infos, _SYNTH_SOURCE_CLASSES, reasons)
            _require_class_refs(text, infos, _TEXT_SOURCE_CLASSES, reasons)
            _require_class_refs(fonts, infos, frozenset({"rendering_font"}), reasons)
            _require_class_refs(code, infos, frozenset({"training_or_preprocessing_code"}), reasons)
            renderer = provenance.get("shaping_renderer_asset_id")
            if _text(renderer):
                _require_class_refs([renderer], infos, frozenset({"shaping_renderer"}), reasons)
        elif asset_class == "pretrained_backbone_or_initialization":
            init_type = provenance.get("init_type")
            if init_type not in {"random", "trained"}:
                reasons.add("class_link_missing")
            elif init_type == "trained":
                ancestry = _required_class_list(provenance, "training_data_ancestry", reasons)
                _require_class_refs(ancestry, infos, _INIT_ANCESTRY_CLASSES, reasons)
        elif asset_class == "lm_corpus_or_lexicon":
            sources = _required_class_list(provenance, "lm_source_ids", reasons)
            _require_class_refs(sources, infos, _LM_SOURCE_CLASSES, reasons)
            if sources and _lm_sources_reach_lm(sources, infos):
                reasons.add("class_link_lm_recursive")
        elif asset_class == "background_or_augmentation":
            sources = _required_class_list(provenance, "augmentation_source_ids", reasons)
            _require_class_refs(
                sources,
                infos,
                _TEXT_SOURCE_CLASSES | {"background_or_augmentation"},
                reasons,
            )
        elif asset_class == "tokenizer_charset":
            _required_class_list(provenance, "source_chain", reasons)
            if provenance.get("independent_provenance") is not True:
                reasons.add("class_link_independence")
            if provenance.get("inherits_utrnet_vocabulary") is not False:
                reasons.add("class_link_inherited_vocabulary")
        elif asset_class == "shaping_renderer":
            _required_class_list(provenance, "source_chain", reasons)
            if provenance.get("independent_provenance") is not True:
                reasons.add("class_link_independence")

    for aid in sorted(infos):
        info = infos[aid]
        if info.get("class") not in _TEXT_SOURCE_CLASSES:
            continue
        provenance = info.get("provenance")
        if not isinstance(provenance, Mapping):
            continue
        if provenance.get("independent_provenance") is not True:
            reasons.add("class_link_independence")
        if provenance.get("inherits_utrnet_vocabulary") is not False:
            reasons.add("class_link_inherited_vocabulary")


def _operational_refs(info: Mapping[str, Any]) -> set[str]:
    provenance = info.get("provenance")
    if not isinstance(provenance, Mapping):
        return set()
    refs: set[str] = set()
    asset_class = info.get("class")
    if asset_class == "synthetic_text":
        for key in (
            "source_chain",
            "text_source_asset_ids",
            "font_asset_ids",
            "code_asset_ids",
        ):
            values = provenance.get(key)
            if isinstance(values, list):
                refs.update(item for item in values if _text(item))
        renderer = provenance.get("shaping_renderer_asset_id")
        if _text(renderer):
            refs.add(renderer)
    elif asset_class == "lm_corpus_or_lexicon":
        values = provenance.get("lm_source_ids")
        if isinstance(values, list):
            refs.update(item for item in values if _text(item))
    elif asset_class == "background_or_augmentation":
        values = provenance.get("augmentation_source_ids")
        if isinstance(values, list):
            refs.update(item for item in values if _text(item))
    elif asset_class in {"tokenizer_charset", "shaping_renderer"}:
        values = provenance.get("source_chain")
        if isinstance(values, list):
            refs.update(item for item in values if _text(item))
    elif asset_class == "pretrained_backbone_or_initialization":
        values = provenance.get("training_data_ancestry")
        if isinstance(values, list):
            refs.update(item for item in values if _text(item))
    return refs


def _validate_registry(
    registry: Mapping[str, Any],
    *,
    reasons: set[str],
    root: Path | None,
    as_of: datetime | None,
    asset_digests: dict[str, str],
) -> dict[str, Any]:
    _add_keys(registry, _REGISTRY_KEYS, "registry", reasons)
    if registry.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        reasons.add("registry_schema_version")
    registry_id = registry.get("registry_id")
    if not _text(registry_id):
        reasons.add("registry_id_invalid")
    generated = _parse_time(registry.get("generated_utc"), "registry_generated_utc", reasons)
    allowlist_version = registry.get("allowlist_version")
    if not _text(allowlist_version):
        reasons.add("registry_allowlist_version_invalid")
    target_license = registry.get("target_license")
    if not _text(target_license) or target_license not in _ALL_LICENSES:
        reasons.add("target_license_not_allowlisted")

    denylist_raw = registry.get("denylist")
    deny_tokens: set[str] = set(_STATIC_DENYLIST)
    if not isinstance(denylist_raw, list):
        reasons.add("registry_denylist_invalid")
    else:
        for item in denylist_raw:
            if not _text(item):
                reasons.add("registry_denylist_invalid")
            else:
                deny_tokens.add(item)

    locked_raw = registry.get("locked_test_collections")
    locked_tokens: set[str] = set(_LOCKED_COLLECTIONS)
    if not isinstance(locked_raw, list):
        reasons.add("registry_locked_collections_invalid")
    else:
        for item in locked_raw:
            if not _text(item):
                reasons.add("registry_locked_collections_invalid")
            else:
                locked_tokens.add(item)
    locked = frozenset(locked_tokens)
    tainted = frozenset(deny_tokens)

    if _text(registry_id):
        if _matches_any(registry_id, locked):
            reasons.add("locked_source_metadata")
        elif _matches_any(registry_id, tainted):
            reasons.add("lineage_tainted")

    if generated is not None and as_of is not None and _after(generated, as_of):
        reasons.add("registry_generated_in_future")

    assets_raw = registry.get("assets")
    assets: list[object] = []
    if not isinstance(assets_raw, list):
        reasons.add("registry_assets_invalid")
    elif not assets_raw:
        reasons.add("registry_no_assets")
    else:
        assets = list(assets_raw)

    infos: dict[str, dict[str, Any]] = {}
    for raw in assets:
        aid, info = _validate_asset(
            raw,
            reasons=reasons,
            root=root,
            as_of=as_of,
            locked_tokens=locked,
            taint_tokens=tainted,
            asset_digests=asset_digests,
        )
        if aid is not None:
            if aid in infos:
                reasons.add("duplicate_asset_id")
            else:
                infos[aid] = info

    _validate_graph(infos, reasons, tainted)
    _validate_class_links(infos, reasons)
    return {
        "assets": infos,
        "allowlist_version": allowlist_version if isinstance(allowlist_version, str) else None,
        "locked_tokens": locked,
        "taint_tokens": tainted,
    }


def _validate_run_card(
    run_card: Mapping[str, Any],
    *,
    reasons: set[str],
    as_of: datetime | None,
    registry_sha256: str | None,
    registry_view: Mapping[str, Any],
) -> set[str]:
    _add_keys(run_card, _RUN_CARD_KEYS, "run_card", reasons)
    assets: Mapping[str, Mapping[str, Any]] = registry_view.get("assets", {})
    locked_tokens = registry_view.get("locked_tokens", frozenset())
    taint_tokens = registry_view.get("taint_tokens", frozenset())
    card_id = run_card.get("card_id")
    if not _text(card_id):
        reasons.add("run_card_id_invalid")
    candidate = run_card.get("candidate_name")
    if not _text(candidate) or _CANDIDATE_RE.fullmatch(candidate) is None:
        reasons.add("candidate_name_invalid")
    elif _matches_any(candidate, locked_tokens):
        reasons.add("locked_source_metadata")
    elif _matches_any(candidate, taint_tokens):
        reasons.add("lineage_tainted")
    if _text(card_id):
        if _matches_any(card_id, locked_tokens):
            reasons.add("locked_source_metadata")
        elif _matches_any(card_id, taint_tokens):
            reasons.add("lineage_tainted")
    card_registry_sha = run_card.get("registry_sha256")
    if _check_hash(card_registry_sha, "run_card_registry_sha256", reasons):
        if card_registry_sha != registry_sha256:
            reasons.add("run_card_registry_sha256_mismatch")
    allowlist_version = run_card.get("allowlist_version")
    if allowlist_version != registry_view.get("allowlist_version"):
        reasons.add("allowlist_version_mismatch")
    _check_hash(run_card.get("retention_policy_sha256"), "retention_policy_sha256", reasons)
    _check_hash(run_card.get("tail_policy_sha256"), "tail_policy_sha256", reasons)
    if not _text(run_card.get("training_card_id")):
        reasons.add("training_card_id_invalid")

    asset_ids = _string_list(
        run_card.get("asset_ids"), "run_card_asset_ids", reasons, require_nonempty=True
    )
    code_ids = _string_list(run_card.get("code_asset_ids"), "run_card_code_asset_ids", reasons)
    init_id = run_card.get("init_asset_id")
    if not _text(init_id):
        reasons.add("run_card_init_asset_invalid")

    refs: set[str] = set()
    for values in (asset_ids, code_ids):
        if values is None:
            continue
        if len(set(values)) != len(values):
            reasons.add("run_card_duplicate_asset_id")
        refs.update(values)
    if _text(init_id):
        refs.add(init_id)
    expected_count = len(asset_ids or []) + len(code_ids or []) + (1 if _text(init_id) else 0)
    if len(refs) != expected_count:
        reasons.add("run_card_duplicate_asset_id")

    for ref in sorted(refs):
        info = assets.get(ref)
        if info is None:
            reasons.add("run_card_asset_missing")
        elif info.get("status") != "approved":
            reasons.add("run_card_asset_not_approved")

    for ref in asset_ids or []:
        info = assets.get(ref)
        if info is not None and info.get("class") not in _RUN_CARD_ASSET_CLASSES:
            reasons.add("run_card_asset_class")
    for ref in code_ids or []:
        info = assets.get(ref)
        if info is not None and info.get("class") != "training_or_preprocessing_code":
            reasons.add("run_card_code_asset_wrong_class")
    if _text(init_id):
        info = assets.get(init_id)
        if info is not None and info.get("class") != "pretrained_backbone_or_initialization":
            reasons.add("run_card_init_wrong_class")

    if not any(assets.get(ref, {}).get("class") in _DATA_CLASSES for ref in (asset_ids or [])):
        reasons.add("run_card_missing_training_data")
    if not any(
        assets.get(ref, {}).get("class") == "tokenizer_charset" for ref in (asset_ids or [])
    ):
        reasons.add("run_card_missing_tokenizer_charset")
    if not any(assets.get(ref, {}).get("class") == "shaping_renderer" for ref in (asset_ids or [])):
        reasons.add("run_card_missing_shaping_renderer")

    for ref in refs:
        info = assets.get(ref)
        if info is None:
            continue
        for linked in _operational_refs(info):
            if linked not in refs:
                reasons.add("run_card_missing_linked_asset")

    _check_owner_approval(
        run_card.get("owner_signoff"),
        where="signoff",
        reasons=reasons,
        as_of=as_of,
        required_registry_sha256=registry_sha256,
        required_card_id=card_id if isinstance(card_id, str) else None,
    )
    authorized = run_card.get("training_authorized")
    if type(authorized) is not bool:
        reasons.add("run_card_training_authorized_invalid")
    elif not authorized:
        reasons.add("training_not_authorized")
    return refs


def _validate_manifests(
    registry: Mapping[str, Any],
    *,
    reasons: set[str],
    as_of: datetime | None,
    registry_view: Mapping[str, Any],
    training_refs: set[str],
) -> None:
    manifests = registry.get("approved_dev_val_manifests")
    if not isinstance(manifests, list):
        reasons.add("devval_manifests_invalid")
        return
    if not manifests:
        reasons.add("devval_manifest_missing")
        return
    assets: Mapping[str, Mapping[str, Any]] = registry_view.get("assets", {})
    seen: set[str] = set()
    for manifest in manifests:
        if not isinstance(manifest, Mapping):
            reasons.add("devval_manifest_not_object")
            continue
        _add_keys(manifest, _MANIFEST_KEYS, "devval_manifest", reasons)
        manifest_id = manifest.get("manifest_id")
        if not _text(manifest_id):
            reasons.add("devval_manifest_id_invalid")
        elif manifest_id in seen:
            reasons.add("devval_duplicate_manifest")
        else:
            seen.add(manifest_id)
        asset_id = manifest.get("asset_id")
        if not _text(asset_id):
            reasons.add("devval_asset_id_invalid")
            asset_id = None
        split = manifest.get("split")
        if split not in {"dev", "val"}:
            reasons.add("devval_split_invalid")
        _check_hash(manifest.get("sha256"), "devval_manifest_sha256", reasons)
        _check_owner_approval(
            manifest.get("approval"),
            where="manifest_approval",
            reasons=reasons,
            as_of=as_of,
            required_asset_ids=[asset_id] if asset_id else None,
        )
        samples = _string_list(manifest.get("sample_ids"), "devval_sample_ids", reasons)
        clusters = _string_list(manifest.get("cluster_ids"), "devval_cluster_ids", reasons)
        source_docs = _string_list(manifest.get("source_doc_ids"), "devval_source_doc_ids", reasons)
        image_hashes = manifest.get("image_sha256s")
        image_values: list[str] = []
        if image_hashes is not None:
            if not isinstance(image_hashes, list):
                reasons.add("devval_image_sha256s_invalid")
            else:
                for item in image_hashes:
                    if _check_hash(item, "devval_image_sha256", reasons):
                        image_values.append(item)
        if asset_id is not None:
            info = assets.get(asset_id)
            if info is None:
                reasons.add("devval_asset_missing")
            else:
                if info.get("class") != "real_labeled_image_transcript":
                    reasons.add("devval_asset_class")
                if info.get("status") != "approved":
                    reasons.add("devval_asset_not_approved")
                provenance = info.get("provenance")
                if isinstance(provenance, Mapping) and provenance.get("split") != split:
                    reasons.add("devval_split_mismatch")

        if asset_id is not None and asset_id in training_refs:
            reasons.add("devval_overlap_asset_id")
        train_infos = [assets[ref] for ref in training_refs if ref in assets and ref != asset_id]
        if samples is not None:
            for info in train_infos:
                provenance = info.get("provenance")
                values = provenance.get("sample_ids") if isinstance(provenance, Mapping) else None
                if isinstance(values, list) and set(samples).intersection(values):
                    reasons.add("devval_overlap_sample_id")
        if image_values:
            for info in train_infos:
                provenance = info.get("provenance")
                values = (
                    provenance.get("image_sha256s") if isinstance(provenance, Mapping) else None
                )
                if isinstance(values, list) and set(image_values).intersection(values):
                    reasons.add("devval_overlap_image_sha256")
        if clusters is not None:
            for info in train_infos:
                provenance = info.get("provenance")
                values = provenance.get("cluster_ids") if isinstance(provenance, Mapping) else None
                if isinstance(values, list) and set(clusters).intersection(values):
                    reasons.add("devval_overlap_cluster_id")
        if source_docs is not None:
            for info in train_infos:
                provenance = info.get("provenance")
                values = (
                    provenance.get("source_doc_ids") if isinstance(provenance, Mapping) else None
                )
                if isinstance(values, list) and set(source_docs).intersection(values):
                    reasons.add("devval_overlap_source_doc_id")


def _result(
    reasons: set[str],
    *,
    registry_sha256: object,
    run_card_sha256: object,
    asset_digests: Mapping[str, str],
    training_authorized: bool,
) -> dict[str, Any]:
    ordered = sorted(reasons)
    allowed = not ordered
    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "decision": "allow" if allowed else "deny",
        "training_allowed": bool(allowed and training_authorized),
        "reason_codes": ordered,
        "registry_sha256": registry_sha256 if isinstance(registry_sha256, str) else "",
        "run_card_sha256": run_card_sha256 if isinstance(run_card_sha256, str) else "",
        "asset_sha256": {key: asset_digests[key] for key in sorted(asset_digests)},
    }


def preflight(
    registry: Mapping[str, Any],
    run_card: Mapping[str, Any],
    *,
    registry_sha256: str,
    run_card_sha256: str,
    root: Path,
    as_of: datetime,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate a registry/run card and return a deny-by-default decision."""
    reasons: set[str] = set()
    asset_digests: dict[str, str] = {}
    training_authorized = False
    try:
        if environ is None:
            env: Mapping[str, str] = os.environ
        elif isinstance(environ, Mapping):
            env = environ
        else:
            reasons.add("environ_invalid")
            env = {}
        if any(str(key).upper() in _BYPASS_ENV for key in env):
            reasons.add("bypass_env_detected")

        _check_hash(registry_sha256, "registry_sha256", reasons)
        _check_hash(run_card_sha256, "run_card_sha256", reasons)

        as_of_dt: datetime | None = as_of if isinstance(as_of, datetime) else None
        if as_of_dt is None:
            reasons.add("as_of_invalid")
        elif as_of_dt.tzinfo is None or as_of_dt.utcoffset() is None:
            reasons.add("as_of_naive")
            as_of_dt = None

        root_path = _resolve_clean_room_root(
            root,
            locked_tokens=_locked_tokens_for_root(registry),
            reasons=reasons,
        )

        if not isinstance(registry, Mapping):
            reasons.add("registry_not_object")
            registry_view: dict[str, Any] = {
                "assets": {},
                "allowlist_version": None,
                "locked_tokens": frozenset(),
                "taint_tokens": frozenset(),
            }
        else:
            registry_view = _validate_registry(
                registry,
                reasons=reasons,
                root=root_path,
                as_of=as_of_dt,
                asset_digests=asset_digests,
            )

        training_refs: set[str] = set()
        if isinstance(run_card, Mapping):
            training_refs = _validate_run_card(
                run_card,
                reasons=reasons,
                as_of=as_of_dt,
                registry_sha256=registry_sha256,
                registry_view=registry_view,
            )
            if run_card.get("training_authorized") is True:
                training_authorized = True
        else:
            reasons.add("run_card_not_object")

        if isinstance(registry, Mapping):
            _validate_manifests(
                registry,
                reasons=reasons,
                as_of=as_of_dt,
                registry_view=registry_view,
                training_refs=training_refs,
            )
    except Exception:
        reasons.add("internal_validation_error")

    return _result(
        reasons,
        registry_sha256=registry_sha256,
        run_card_sha256=run_card_sha256,
        asset_digests=asset_digests,
        training_authorized=training_authorized,
    )


def _json_bytes(value: object) -> bytes:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    return (text + "\n").encode("utf-8")


def _write_new_json(path: Path, value: object) -> None:
    payload = _json_bytes(value)
    parent = path.parent
    if not parent.is_dir():
        raise OSError("output directory does not exist")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.link(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


class _DuplicateKeyError(ValueError):
    """Raised when a JSON document repeats a key at any nesting level."""

    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate JSON key: {key}")
        self.key = key


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateKeyError(key)
        value[key] = item
    return value


def _load_json_object(payload: bytes, label: str, reasons: set[str]) -> object | None:
    try:
        value = json.loads(payload.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except _DuplicateKeyError:
        reasons.add("cli_json_duplicate_key")
        return None
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        reasons.add("cli_json_invalid")
        return None
    if not isinstance(value, dict):
        reasons.add(f"cli_{label}_not_object")
        return None
    return value


def _parse_cli(argv: Sequence[str]) -> tuple[dict[str, str], set[str]]:
    parsed: dict[str, str] = {}
    reasons: set[str] = set()
    index = 0
    while index < len(argv):
        token = argv[index]
        if not token.startswith("--"):
            reasons.add("cli_unexpected_positional")
            index += 1
            continue
        if "=" in token:
            name, value = token.split("=", 1)
            index += 1
        else:
            name = token
            value = ""
            if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                value = argv[index + 1]
                index += 2
            else:
                index += 1
        if name not in _CLI_OPTIONS:
            reasons.add("cli_unknown_argument")
            continue
        if not value:
            reasons.add("cli_missing_argument_value")
            continue
        if name in parsed:
            reasons.add("cli_duplicate_argument")
            continue
        parsed[name] = value
    for name in _REQUIRED_CLI_OPTIONS:
        if name not in parsed:
            reasons.add("cli_missing_required_argument")
    return parsed, reasons


def _cli_deny(
    reasons: set[str],
    *,
    registry_sha256: str = "",
    run_card_sha256: str = "",
) -> dict[str, Any]:
    return _result(
        reasons,
        registry_sha256=registry_sha256,
        run_card_sha256=run_card_sha256,
        asset_digests={},
        training_authorized=False,
    )


def _emit_or_report(output: Path, result: Mapping[str, Any]) -> bool:
    try:
        _write_new_json(output, result)
    except OSError as exc:
        print(f"preflight: cannot create output {output}: {exc}", file=sys.stderr)
        return False
    return True


def _policy_input_path(
    value: object,
    *,
    label: str,
    reasons: set[str],
) -> Path | None:
    try:
        supplied = Path(os.fspath(value)).absolute()
    except (OSError, TypeError, ValueError):
        reasons.add(f"cli_{label}_invalid")
        return None
    try:
        resolved = supplied.resolve()
    except (OSError, RuntimeError, ValueError):
        reasons.add(f"cli_{label}_invalid")
        return None
    supplied_symlink = _path_has_symlink_component(supplied)
    resolved_symlink = _path_has_symlink_component(resolved)
    supplied_locked = _path_component_matches_locked(supplied, _LOCKED_COLLECTIONS)
    resolved_locked = _path_component_matches_locked(resolved, _LOCKED_COLLECTIONS)
    rejected = False
    if supplied_symlink or resolved_symlink:
        reasons.add(f"cli_{label}_symlink")
        rejected = True
    if supplied_locked or resolved_locked:
        reasons.add(f"cli_{label}_locked")
        rejected = True
    return None if rejected else resolved


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parsed, arg_reasons = _parse_cli(args)
    output_value = parsed.get("--output")
    output = Path(output_value) if output_value else None
    if output is not None and (output.exists() or output.is_symlink()):
        print(f"preflight: refusing to overwrite {output}", file=sys.stderr)
        return 3

    env_reasons: set[str] = set()
    if any(str(key).upper() in _BYPASS_ENV for key in os.environ):
        env_reasons.add("bypass_env_detected")
    if arg_reasons or env_reasons:
        result = _cli_deny(
            arg_reasons | env_reasons,
            registry_sha256=parsed.get("--registry-sha256", ""),
            run_card_sha256=parsed.get("--run-card-sha256", ""),
        )
        if output is not None:
            _emit_or_report(output, result)
        else:
            print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return 2 if arg_reasons else 3

    declared_registry = parsed["--registry-sha256"]
    declared_card = parsed["--run-card-sha256"]
    reason_codes: set[str] = set()
    if _hash_problem(declared_registry) is not None:
        reason_codes.add("cli_registry_sha256_invalid")
    if _hash_problem(declared_card) is not None:
        reason_codes.add("cli_run_card_sha256_invalid")

    registry_path = _policy_input_path(parsed["--registry"], label="registry", reasons=reason_codes)
    run_card_path = _policy_input_path(parsed["--run-card"], label="run_card", reasons=reason_codes)
    registry_bytes: bytes | None = None
    if registry_path is not None:
        try:
            registry_bytes = registry_path.read_bytes()
        except OSError:
            reason_codes.add("cli_registry_unreadable")
    run_card_bytes: bytes | None = None
    if run_card_path is not None:
        try:
            run_card_bytes = run_card_path.read_bytes()
        except OSError:
            reason_codes.add("cli_run_card_unreadable")

    actual_registry = (
        hashlib.sha256(registry_bytes).hexdigest() if registry_bytes is not None else ""
    )
    actual_card = hashlib.sha256(run_card_bytes).hexdigest() if run_card_bytes is not None else ""
    if registry_bytes is not None and actual_registry != declared_registry:
        reason_codes.add("cli_registry_hash_mismatch")
    if run_card_bytes is not None and actual_card != declared_card:
        reason_codes.add("cli_run_card_hash_mismatch")

    if reason_codes:
        result = _cli_deny(
            reason_codes,
            registry_sha256=actual_registry or declared_registry,
            run_card_sha256=actual_card or declared_card,
        )
        if output is not None:
            _emit_or_report(output, result)
        else:
            print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return 3

    registry = _load_json_object(registry_bytes, "registry", reason_codes)
    run_card = _load_json_object(run_card_bytes, "run_card", reason_codes)
    if reason_codes:
        result = _cli_deny(
            reason_codes,
            registry_sha256=actual_registry,
            run_card_sha256=actual_card,
        )
        if output is not None:
            _emit_or_report(output, result)
        else:
            print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return 3

    as_of = _parse_time(parsed["--as-of"], "as_of", reason_codes)
    if as_of is None:
        result = _cli_deny(
            reason_codes,
            registry_sha256=actual_registry,
            run_card_sha256=actual_card,
        )
        if output is not None:
            _emit_or_report(output, result)
        else:
            print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return 3

    result = preflight(
        registry,
        run_card,
        registry_sha256=actual_registry,
        run_card_sha256=actual_card,
        root=Path(parsed["--root"]),
        as_of=as_of,
        environ=os.environ,
    )
    if output is None:
        print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return 3
    if not _emit_or_report(output, result):
        return 3
    return 0 if result.get("decision") == "allow" else 3


if __name__ == "__main__":
    raise SystemExit(main())
