#!/usr/bin/env python3
"""POL-003 literal policy gate for Qalam evaluation manifests.

This module is a standalone, fail-closed validator for evaluation manifests.  It
does not normalize text, run inference, capture evidence, or write anything except
the explicitly requested JSON report.  The input already contains both raw and
EVAL text; edit counts come from the production
:func:`qalam_ocr.metrics.edit_distance` implementation, used read-only.

Policy facts encoded here:

* CER is a ratio of edit counts to EVAL reference Unicode codepoints.  It is
  never clamped at 1.0; a hypothesis longer than its reference may therefore
  exceed 100% CER.
* Gate decisions use exact :class:`fractions.Fraction` arithmetic.  Decimal
  strings and finite floats in the report are display conveniences only.
* A diagnostic_dev cohort can never be PASS or certification-eligible.  An
  unapproved, expired, future-dated, or wrong-use baseline is blocked.
* Absolute EVAL-empty and length-tail gates are candidate-quality gates and are
  never converted into candidate-baseline deltas.  Raw-empty is reported
  separately and is not the gate.
* Bootstrap intervals are paired whole-cluster PCG64 diagnostics.  They never
  override a failed point gate and never bootstrap the worst cluster.

Structural schema violations raise :class:`PolicySchemaError` (CLI exit 2).
Evidence that is structurally valid but explicitly INVALID under the policy --
historical evidence, empty references, broken alignment, cross-run metadata
mismatch -- is returned as an ``INVALID`` result (CLI exit 3), as are blocked
baselines.  The CLI refuses to overwrite an existing output file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from qalam_ocr.metrics import edit_distance

__all__ = [
    "PolicyArgumentError",
    "PolicySchemaError",
    "evaluate_document",
    "evaluate_domains",
    "main",
]

SCHEMA_VERSION = "qalam-policy-evaluation/1"
DOMAINS = ("print", "handwriting", "newspaper")
COHORT_ROLES = ("diagnostic_dev", "certification")
CLUSTER_KINDS = ("work_edition", "writer", "issue", "publication")
FRESH_EVIDENCE_ORIGIN = "fresh_aligned_predictions"
BASELINE_ALLOWED_USE = "black_box_scoring_only"

MICRO_MACRO_LIMIT = Fraction(1, 100)          # +1.0 pp regression budget
WORST_PAIRED_LIMIT = Fraction(2, 100)         # +2.0 pp paired worst view
EVAL_EMPTY_LIMIT = Fraction(1, 200)           # 0.5% absolute candidate rate
LENGTH_TAIL_LIMIT = Fraction(1, 100)          # 1.0% absolute candidate rate
CLUSTER_SHARE_LIMIT = Fraction(1, 5)          # 20% of reference codepoints
MIN_CERTIFICATION_CLUSTERS = 15

BOOTSTRAP_SEED = 20261207
BOOTSTRAP_Q025 = Fraction(1, 40)              # 0.025
BOOTSTRAP_Q975 = Fraction(39, 40)             # 0.975
CERTIFICATION_TARGET_PP = Fraction(-3, 1)     # q975 <= -3.0 pp, later locked test

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

_TOP_KEYS = frozenset({
    "schema_version",
    "domain",
    "cohort_role",
    "dataset_manifest_sha256",
    "eval_norm_version",
    "eval_norm_sha256",
    "run_protocol_id",
    "evidence_origin",
    "baseline",
    "candidate",
    "rows",
    "baseline_predictions",
    "candidate_predictions",
})
_BASELINE_KEYS = frozenset({
    "baseline_id",
    "model_sha256",
    "serving_config_sha256",
    "owner_approved",
    "approved_at",
    "expires_at",
    "allowed_use",
    "dataset_manifest_sha256",
    "eval_norm_sha256",
    "run_protocol_id",
})
_CANDIDATE_KEYS = frozenset({
    "candidate_id",
    "model_sha256",
    "serving_config_sha256",
    "dataset_manifest_sha256",
    "eval_norm_sha256",
    "run_protocol_id",
})
_ROW_KEYS = frozenset({
    "row_id",
    "cluster_id",
    "cluster_kind",
    "publication_id",
    "raw_ref",
    "eval_ref",
})
_PREDICTION_KEYS = frozenset({"row_id", "raw_hyp", "eval_hyp"})


class PolicySchemaError(ValueError):
    """The manifest is structurally invalid; the CLI treats this as exit 2."""


class PolicyArgumentError(ValueError):
    """A function/CLI argument is invalid; the CLI treats this as exit 2."""


class _UsageError(Exception):
    """Internal argparse error carrier so main() can return 2 instead of exiting."""


# ---------------------------------------------------------------------------
# Structural schema validation
# ---------------------------------------------------------------------------

def _require_exact_keys(value: Any, expected: frozenset[str], path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PolicySchemaError(f"{path}: expected an object")
    keys = list(value.keys())
    if any(not isinstance(key, str) for key in keys):
        raise PolicySchemaError(f"{path}: object keys must be strings")
    actual = set(keys)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise PolicySchemaError(f"{path}: missing keys {missing}")
    if extra:
        raise PolicySchemaError(f"{path}: unknown keys {extra}")
    return value


def _require_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise PolicySchemaError(f"{path}: expected an array")
    return value


def _require_str(
    value: Any,
    path: str,
    *,
    nonempty: bool = False,
    reject_whitespace_only: bool = False,
) -> str:
    if not isinstance(value, str):
        raise PolicySchemaError(f"{path}: expected a string")
    if nonempty and value == "":
        raise PolicySchemaError(f"{path}: must be nonempty")
    if reject_whitespace_only and value.strip() == "":
        raise PolicySchemaError(f"{path}: must not be whitespace-only")
    return value


def _is_placeholder_hash(value: str) -> bool:
    if len(set(value)) == 1:
        return True
    # Reject trivially repeated pseudo-hashes such as "ab" * 32.
    return any(value == value[:unit] * (64 // unit) for unit in (2, 4, 8, 16))


def _require_sha256(value: Any, path: str) -> str:
    text = _require_str(value, path, nonempty=True, reject_whitespace_only=True)
    if not _HASH_RE.fullmatch(text):
        raise PolicySchemaError(f"{path}: expected exactly 64 lowercase hex characters")
    if _is_placeholder_hash(text):
        raise PolicySchemaError(f"{path}: placeholder digests are not allowed")
    return text


def _require_bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise PolicySchemaError(f"{path}: expected a literal boolean")
    return value


def _require_enum(value: Any, allowed: Sequence[str], path: str) -> str:
    text = _require_str(value, path, nonempty=True, reject_whitespace_only=True)
    if text not in allowed:
        raise PolicySchemaError(f"{path}: expected one of {list(allowed)}")
    return text


def _parse_timestamp(value: Any, path: str, *, nullable: bool = False) -> datetime | None:
    if value is None:
        if nullable:
            return None
        raise PolicySchemaError(f"{path}: expected a timezone-aware ISO timestamp")
    text = _require_str(value, path, nonempty=True, reject_whitespace_only=True)
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise PolicySchemaError(f"{path}: invalid ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PolicySchemaError(f"{path}: timestamp must be timezone-aware")
    try:
        return parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise PolicySchemaError(f"{path}: timestamp cannot be represented in UTC") from exc


def _as_utc_datetime(value: Any, path: str) -> datetime:
    if not isinstance(value, datetime):
        raise PolicyArgumentError(f"{path}: expected a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise PolicyArgumentError(f"{path}: datetime must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise PolicyArgumentError(f"{path}: datetime cannot be represented in UTC") from exc


def _validate_bootstrap_replicates(value: Any) -> int:
    if type(value) is not int:
        raise PolicyArgumentError("bootstrap_replicates: expected an integer")
    if value < 1:
        raise PolicyArgumentError("bootstrap_replicates: must be at least 1")
    return value


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Parsed manifest
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Baseline:
    baseline_id: str
    model_sha256: str
    serving_config_sha256: str
    owner_approved: bool
    approved_at: datetime
    expires_at: datetime | None
    allowed_use: str
    dataset_manifest_sha256: str
    eval_norm_sha256: str
    run_protocol_id: str


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str
    model_sha256: str
    serving_config_sha256: str
    dataset_manifest_sha256: str
    eval_norm_sha256: str
    run_protocol_id: str


@dataclass(frozen=True)
class _Row:
    row_id: str
    cluster_id: str
    cluster_kind: str
    publication_id: str | None
    raw_ref: str
    eval_ref: str


@dataclass(frozen=True)
class _Prediction:
    row_id: str
    raw_hyp: str
    eval_hyp: str


@dataclass(frozen=True)
class _Document:
    schema_version: str
    domain: str
    cohort_role: str
    dataset_manifest_sha256: str
    eval_norm_version: str
    eval_norm_sha256: str
    run_protocol_id: str
    evidence_origin: str
    baseline: _Baseline
    candidate: _Candidate
    rows: tuple[_Row, ...]
    baseline_predictions: tuple[_Prediction, ...]
    candidate_predictions: tuple[_Prediction, ...]


def _parse_baseline(value: Any) -> _Baseline:
    obj = _require_exact_keys(value, _BASELINE_KEYS, "baseline")
    approved_at = _parse_timestamp(obj["approved_at"], "baseline.approved_at")
    expires_at = _parse_timestamp(
        obj["expires_at"], "baseline.expires_at", nullable=True
    )
    assert approved_at is not None  # non-nullable path above
    return _Baseline(
        baseline_id=_require_str(
            obj["baseline_id"], "baseline.baseline_id",
            nonempty=True, reject_whitespace_only=True,
        ),
        model_sha256=_require_sha256(obj["model_sha256"], "baseline.model_sha256"),
        serving_config_sha256=_require_sha256(
            obj["serving_config_sha256"], "baseline.serving_config_sha256"
        ),
        owner_approved=_require_bool(obj["owner_approved"], "baseline.owner_approved"),
        approved_at=approved_at,
        expires_at=expires_at,
        allowed_use=_require_str(
            obj["allowed_use"], "baseline.allowed_use",
            nonempty=True, reject_whitespace_only=True,
        ),
        dataset_manifest_sha256=_require_sha256(
            obj["dataset_manifest_sha256"], "baseline.dataset_manifest_sha256"
        ),
        eval_norm_sha256=_require_sha256(
            obj["eval_norm_sha256"], "baseline.eval_norm_sha256"
        ),
        run_protocol_id=_require_str(
            obj["run_protocol_id"], "baseline.run_protocol_id",
            nonempty=True, reject_whitespace_only=True,
        ),
    )


def _parse_candidate(value: Any) -> _Candidate:
    obj = _require_exact_keys(value, _CANDIDATE_KEYS, "candidate")
    return _Candidate(
        candidate_id=_require_str(
            obj["candidate_id"], "candidate.candidate_id",
            nonempty=True, reject_whitespace_only=True,
        ),
        model_sha256=_require_sha256(obj["model_sha256"], "candidate.model_sha256"),
        serving_config_sha256=_require_sha256(
            obj["serving_config_sha256"], "candidate.serving_config_sha256"
        ),
        dataset_manifest_sha256=_require_sha256(
            obj["dataset_manifest_sha256"], "candidate.dataset_manifest_sha256"
        ),
        eval_norm_sha256=_require_sha256(
            obj["eval_norm_sha256"], "candidate.eval_norm_sha256"
        ),
        run_protocol_id=_require_str(
            obj["run_protocol_id"], "candidate.run_protocol_id",
            nonempty=True, reject_whitespace_only=True,
        ),
    )


def _parse_row(value: Any, index: int, domain: str) -> _Row:
    path = f"rows[{index}]"
    obj = _require_exact_keys(value, _ROW_KEYS, path)
    publication = obj["publication_id"]
    if publication is not None:
        publication = _require_str(
            publication, f"{path}.publication_id",
            nonempty=True, reject_whitespace_only=True,
        )
    if domain == "newspaper" and publication is None:
        raise PolicySchemaError(
            f"{path}.publication_id: newspaper rows require a nonempty publication_id"
        )
    return _Row(
        row_id=_require_str(
            obj["row_id"], f"{path}.row_id", nonempty=True, reject_whitespace_only=True,
        ),
        cluster_id=_require_str(
            obj["cluster_id"], f"{path}.cluster_id",
            nonempty=True, reject_whitespace_only=True,
        ),
        cluster_kind=_require_enum(
            obj["cluster_kind"], CLUSTER_KINDS, f"{path}.cluster_kind"
        ),
        publication_id=publication,
        raw_ref=_require_str(obj["raw_ref"], f"{path}.raw_ref"),
        eval_ref=_require_str(obj["eval_ref"], f"{path}.eval_ref"),
    )


def _parse_prediction(value: Any, index: int, path_name: str) -> _Prediction:
    path = f"{path_name}[{index}]"
    obj = _require_exact_keys(value, _PREDICTION_KEYS, path)
    return _Prediction(
        row_id=_require_str(
            obj["row_id"], f"{path}.row_id", nonempty=True, reject_whitespace_only=True,
        ),
        raw_hyp=_require_str(obj["raw_hyp"], f"{path}.raw_hyp"),
        eval_hyp=_require_str(obj["eval_hyp"], f"{path}.eval_hyp"),
    )


def _parse_document(document: Mapping) -> _Document:
    root = _require_exact_keys(document, _TOP_KEYS, "document")
    schema_version = _require_str(
        root["schema_version"], "schema_version",
        nonempty=True, reject_whitespace_only=True,
    )
    if schema_version != SCHEMA_VERSION:
        raise PolicySchemaError(
            f"schema_version: expected {SCHEMA_VERSION!r}, got {schema_version!r}"
        )
    domain = _require_enum(root["domain"], DOMAINS, "domain")
    cohort_role = _require_enum(root["cohort_role"], COHORT_ROLES, "cohort_role")
    eval_norm_version = _require_str(
        root["eval_norm_version"], "eval_norm_version",
        nonempty=True, reject_whitespace_only=True,
    )
    evidence_origin = _require_str(
        root["evidence_origin"], "evidence_origin",
        nonempty=True, reject_whitespace_only=True,
    )
    rows_raw = _require_list(root["rows"], "rows")
    baseline_predictions_raw = _require_list(
        root["baseline_predictions"], "baseline_predictions"
    )
    candidate_predictions_raw = _require_list(
        root["candidate_predictions"], "candidate_predictions"
    )
    rows = tuple(_parse_row(item, index, domain) for index, item in enumerate(rows_raw))
    baseline_predictions = tuple(
        _parse_prediction(item, index, "baseline_predictions")
        for index, item in enumerate(baseline_predictions_raw)
    )
    candidate_predictions = tuple(
        _parse_prediction(item, index, "candidate_predictions")
        for index, item in enumerate(candidate_predictions_raw)
    )
    return _Document(
        schema_version=schema_version,
        domain=domain,
        cohort_role=cohort_role,
        dataset_manifest_sha256=_require_sha256(
            root["dataset_manifest_sha256"], "dataset_manifest_sha256"
        ),
        eval_norm_version=eval_norm_version,
        eval_norm_sha256=_require_sha256(root["eval_norm_sha256"], "eval_norm_sha256"),
        run_protocol_id=_require_str(
            root["run_protocol_id"], "run_protocol_id",
            nonempty=True, reject_whitespace_only=True,
        ),
        evidence_origin=evidence_origin,
        baseline=_parse_baseline(root["baseline"]),
        candidate=_parse_candidate(root["candidate"]),
        rows=rows,
        baseline_predictions=baseline_predictions,
        candidate_predictions=candidate_predictions,
    )


# ---------------------------------------------------------------------------
# Evidence validity and baseline approval
# ---------------------------------------------------------------------------

def _validate_evidence(document: _Document) -> list[str]:
    errors: list[str] = []

    if document.evidence_origin != FRESH_EVIDENCE_ORIGIN:
        if document.evidence_origin == "historical_journal":
            errors.append(
                "evidence_origin: historical_journal is INVALID; "
                "fresh_aligned_predictions is required"
            )
        else:
            errors.append(
                f"evidence_origin: {document.evidence_origin!r} is not "
                f"{FRESH_EVIDENCE_ORIGIN!r}"
            )

    for name, source in (("baseline", document.baseline), ("candidate", document.candidate)):
        for field in (
            "dataset_manifest_sha256",
            "eval_norm_sha256",
            "run_protocol_id",
        ):
            actual = getattr(source, field)
            expected = getattr(document, field)
            if actual != expected:
                errors.append(
                    f"{name}.{field}: cross-run value does not match the top level"
                )

    if not document.rows:
        errors.append("rows: at least one reference row is required")

    seen_row_ids: set[str] = set()
    cluster_meta: dict[str, tuple[str, str | None]] = {}
    for index, row in enumerate(document.rows):
        if row.row_id in seen_row_ids:
            errors.append(f"rows[{index}].row_id: duplicate row_id {row.row_id!r}")
        seen_row_ids.add(row.row_id)
        if row.raw_ref == "":
            errors.append(f"rows[{index}].raw_ref: empty references are INVALID")
        if row.eval_ref == "":
            errors.append(f"rows[{index}].eval_ref: empty references are INVALID")
        meta = (row.cluster_kind, row.publication_id)
        prior = cluster_meta.setdefault(row.cluster_id, meta)
        if prior != meta:
            errors.append(
                f"rows[{index}].cluster_id: inconsistent cluster assignment for "
                f"{row.cluster_id!r}"
            )

    reference_counts = {cluster_id: 0 for cluster_id in cluster_meta}
    for row in document.rows:
        reference_counts[row.cluster_id] += len(row.eval_ref)
    for cluster_id in sorted(reference_counts):
        if reference_counts[cluster_id] == 0:
            errors.append(
                f"cluster {cluster_id!r}: zero reference codepoints is INVALID"
            )

    expected_ids = [row.row_id for row in document.rows]
    _validate_prediction_ids(
        "baseline_predictions", document.baseline_predictions, expected_ids, errors
    )
    _validate_prediction_ids(
        "candidate_predictions", document.candidate_predictions, expected_ids, errors
    )
    return errors


def _validate_prediction_ids(
    name: str,
    predictions: tuple[_Prediction, ...],
    expected_ids: list[str],
    errors: list[str],
) -> None:
    ids = [prediction.row_id for prediction in predictions]
    counts = Counter(ids)
    duplicates = sorted(row_id for row_id, count in counts.items() if count > 1)
    if duplicates:
        errors.append(f"{name}: duplicate prediction row_ids {duplicates}")
    expected_set = set(expected_ids)
    actual_set = set(ids)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing:
        errors.append(f"{name}: missing prediction row_ids {missing}")
    if extra:
        errors.append(f"{name}: extra prediction row_ids {extra}")
    if len(ids) != len(expected_ids):
        errors.append(
            f"{name}: prediction count {len(ids)} does not match reference count "
            f"{len(expected_ids)}"
        )
    elif not missing and not extra and not duplicates and ids != expected_ids:
        errors.append(
            f"{name}: prediction row_ids are not in reference row order"
        )


@dataclass(frozen=True)
class _Approval:
    ok: bool
    reasons: tuple[str, ...]


def _check_approval(document: _Document, as_of: datetime) -> _Approval:
    baseline = document.baseline
    reasons: list[str] = []
    if baseline.owner_approved is not True:
        reasons.append("baseline.owner_approved: baseline is not owner-approved")
    if baseline.allowed_use != BASELINE_ALLOWED_USE:
        reasons.append(
            f"baseline.allowed_use: {baseline.allowed_use!r} is not "
            f"{BASELINE_ALLOWED_USE!r}"
        )
    if baseline.approved_at > as_of:
        reasons.append(
            f"baseline.approved_at: {_iso(baseline.approved_at)} is after "
            f"as_of {_iso(as_of)}"
        )
    if baseline.expires_at is not None and as_of >= baseline.expires_at:
        reasons.append(
            f"baseline.expires_at: baseline expired at {_iso(baseline.expires_at)}"
        )
    return _Approval(ok=not reasons, reasons=tuple(reasons))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class _ClusterStats:
    cluster_id: str
    cluster_kind: str
    publication_id: str | None
    rows: int = 0
    refs: int = 0
    raw_refs: int = 0
    base_edits: int = 0
    cand_edits: int = 0
    base_raw_edits: int = 0
    cand_raw_edits: int = 0
    base_empty: int = 0
    cand_empty: int = 0
    base_raw_empty: int = 0
    cand_raw_empty: int = 0
    base_under: int = 0
    cand_under: int = 0
    base_over: int = 0
    cand_over: int = 0

    @property
    def base_cer(self) -> Fraction:
        return Fraction(self.base_edits, self.refs)

    @property
    def cand_cer(self) -> Fraction:
        return Fraction(self.cand_edits, self.refs)

    @property
    def base_raw_cer(self) -> Fraction:
        return Fraction(self.base_raw_edits, self.raw_refs)

    @property
    def cand_raw_cer(self) -> Fraction:
        return Fraction(self.cand_raw_edits, self.raw_refs)


@dataclass
class _PublicationStats:
    publication_id: str
    rows: int = 0
    refs: int = 0
    base_edits: int = 0
    cand_edits: int = 0

    @property
    def base_cer(self) -> Fraction:
        return Fraction(self.base_edits, self.refs)

    @property
    def cand_cer(self) -> Fraction:
        return Fraction(self.cand_edits, self.refs)


def _compute_cluster_stats(document: _Document) -> list[_ClusterStats]:
    baseline_by_id = {p.row_id: p for p in document.baseline_predictions}
    candidate_by_id = {p.row_id: p for p in document.candidate_predictions}
    accumulators: dict[str, _ClusterStats] = {}
    for row in document.rows:
        baseline = baseline_by_id[row.row_id]
        candidate = candidate_by_id[row.row_id]
        stats = accumulators.get(row.cluster_id)
        if stats is None:
            stats = _ClusterStats(
                cluster_id=row.cluster_id,
                cluster_kind=row.cluster_kind,
                publication_id=row.publication_id,
            )
            accumulators[row.cluster_id] = stats
        ref = row.eval_ref
        stats.rows += 1
        stats.refs += len(ref)
        stats.raw_refs += len(row.raw_ref)
        stats.base_edits += edit_distance(ref, baseline.eval_hyp)
        stats.cand_edits += edit_distance(ref, candidate.eval_hyp)
        stats.base_raw_edits += edit_distance(row.raw_ref, baseline.raw_hyp)
        stats.cand_raw_edits += edit_distance(row.raw_ref, candidate.raw_hyp)
        if baseline.eval_hyp == "":
            stats.base_empty += 1
        if candidate.eval_hyp == "":
            stats.cand_empty += 1
        if baseline.raw_hyp == "":
            stats.base_raw_empty += 1
        if candidate.raw_hyp == "":
            stats.cand_raw_empty += 1
        if 2 * len(baseline.eval_hyp) < len(ref):
            stats.base_under += 1
        if 2 * len(candidate.eval_hyp) < len(ref):
            stats.cand_under += 1
        if 2 * len(baseline.eval_hyp) > 3 * len(ref):
            stats.base_over += 1
        if 2 * len(candidate.eval_hyp) > 3 * len(ref):
            stats.cand_over += 1
    return [accumulators[cluster_id] for cluster_id in sorted(accumulators)]


def _compute_publication_stats(clusters: Sequence[_ClusterStats]) -> list[_PublicationStats]:
    accumulators: dict[str, _PublicationStats] = {}
    for cluster in clusters:
        if cluster.publication_id is None:
            continue
        publication = accumulators.get(cluster.publication_id)
        if publication is None:
            publication = _PublicationStats(publication_id=cluster.publication_id)
            accumulators[cluster.publication_id] = publication
        publication.rows += cluster.rows
        publication.refs += cluster.refs
        publication.base_edits += cluster.base_edits
        publication.cand_edits += cluster.cand_edits
    return [accumulators[publication_id] for publication_id in sorted(accumulators)]


def _rational(value: Fraction, *, places: int = 12) -> dict[str, Any]:
    if not isinstance(value, Fraction):
        raise TypeError("rational payload requires a Fraction")
    if value.denominator == 0:
        raise ZeroDivisionError("rational payload has a zero denominator")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError("rational payload is not finite")
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "fraction": f"{value.numerator}/{value.denominator}",
        "decimal": f"{as_float:.{places}f}",
        "float": as_float,
    }


def _pp(value: Fraction) -> dict[str, Any]:
    return _rational(value * 100)


def _rate_payload(count: int, denominator: int) -> dict[str, Any]:
    rate = Fraction(count, denominator)
    return {
        "numerator": count,
        "denominator": denominator,
        "rate": _rational(rate),
        "percent": _pp(rate),
    }


def _pair_payload(baseline: Fraction, candidate: Fraction) -> dict[str, Any]:
    return {
        "baseline": _rational(baseline),
        "candidate": _rational(candidate),
        "delta_pp": _pp(candidate - baseline),
    }


def _regression_gate(delta: Fraction, limit: Fraction) -> dict[str, Any]:
    return {
        "pass": delta <= limit,
        "delta_pp": _pp(delta),
        "limit_pp": _pp(limit),
        "comparison": "candidate_minus_baseline <= limit",
    }


def _absolute_gate(count: int, denominator: int, limit_denominator: int) -> dict[str, Any]:
    return {
        "pass": limit_denominator * count <= denominator,
        "numerator": count,
        "denominator": denominator,
        "rate": _rational(Fraction(count, denominator)),
        "percent": _pp(Fraction(count, denominator)),
        "limit_rate": _rational(Fraction(1, limit_denominator)),
        "limit_percent": _pp(Fraction(1, limit_denominator)),
        "comparison": f"{limit_denominator} * count <= denominator",
    }


def _select_worst_cluster(clusters: Sequence[_ClusterStats]) -> _ClusterStats:
    worst = clusters[0]
    worst_delta = worst.cand_cer - worst.base_cer
    for cluster in clusters[1:]:
        delta = cluster.cand_cer - cluster.base_cer
        if delta > worst_delta:
            worst = cluster
            worst_delta = delta
    return worst


def _select_worst_publication(
    publications: Sequence[_PublicationStats],
) -> _PublicationStats | None:
    if not publications:
        return None
    worst = publications[0]
    worst_delta = worst.cand_cer - worst.base_cer
    for publication in publications[1:]:
        delta = publication.cand_cer - publication.base_cer
        if delta > worst_delta:
            worst = publication
            worst_delta = delta
    return worst


def _cluster_payload(cluster: _ClusterStats, total_refs: int) -> dict[str, Any]:
    delta = cluster.cand_cer - cluster.base_cer
    return {
        "cluster_id": cluster.cluster_id,
        "cluster_kind": cluster.cluster_kind,
        "publication_id": cluster.publication_id,
        "rows": cluster.rows,
        "reference_codepoints": cluster.refs,
        "raw_reference_codepoints": cluster.raw_refs,
        "reference_share": _rational(Fraction(cluster.refs, total_refs)),
        "baseline": {
            "edits": cluster.base_edits,
            "cer": _rational(cluster.base_cer),
            "raw_edits": cluster.base_raw_edits,
            "raw_cer": _rational(cluster.base_raw_cer),
            "eval_empty": _rate_payload(cluster.base_empty, cluster.rows),
            "raw_empty": _rate_payload(cluster.base_raw_empty, cluster.rows),
            "under_length": _rate_payload(cluster.base_under, cluster.rows),
            "over_length": _rate_payload(cluster.base_over, cluster.rows),
        },
        "candidate": {
            "edits": cluster.cand_edits,
            "cer": _rational(cluster.cand_cer),
            "raw_edits": cluster.cand_raw_edits,
            "raw_cer": _rational(cluster.cand_raw_cer),
            "eval_empty": _rate_payload(cluster.cand_empty, cluster.rows),
            "raw_empty": _rate_payload(cluster.cand_raw_empty, cluster.rows),
            "under_length": _rate_payload(cluster.cand_under, cluster.rows),
            "over_length": _rate_payload(cluster.cand_over, cluster.rows),
        },
        "delta_pp": _pp(delta),
        "paired_gate_pass": delta <= WORST_PAIRED_LIMIT,
    }


def _publication_payload(publication: _PublicationStats) -> dict[str, Any]:
    delta = publication.cand_cer - publication.base_cer
    return {
        "publication_id": publication.publication_id,
        "rows": publication.rows,
        "reference_codepoints": publication.refs,
        "baseline": {
            "edits": publication.base_edits,
            "cer": _rational(publication.base_cer),
        },
        "candidate": {
            "edits": publication.cand_edits,
            "cer": _rational(publication.cand_cer),
        },
        "delta_pp": _pp(delta),
        "paired_gate_pass": delta <= WORST_PAIRED_LIMIT,
    }


def _bootstrap_payload(
    clusters: Sequence[_ClusterStats],
    replicates: int,
) -> dict[str, Any]:
    cluster_count = len(clusters)
    base_payload: dict[str, Any] = {
        "method": "paired_cluster_percentile_pcg64",
        "seed": BOOTSTRAP_SEED,
        "replicates": replicates,
        "cluster_count": cluster_count,
        "diagnostic_only": True,
    }
    if cluster_count < 2:
        base_payload.update({
            "bootstrap_status": "undefined",
            "reason": "fewer_than_two_clusters",
            "order_indices": None,
            "macro_delta_pp": None,
            "micro_delta_pp": None,
            "target_improvement": None,
        })
        return base_payload

    refs = np.array([cluster.refs for cluster in clusters], dtype=np.int64)
    base_edits = np.array([cluster.base_edits for cluster in clusters], dtype=np.int64)
    cand_edits = np.array([cluster.cand_edits for cluster in clusters], dtype=np.int64)
    base_cer = np.array([float(cluster.base_cer) for cluster in clusters], dtype=np.float64)
    cand_cer = np.array([float(cluster.cand_cer) for cluster in clusters], dtype=np.float64)

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    drawn = rng.integers(0, cluster_count, size=(replicates, cluster_count), endpoint=False)
    counts = np.zeros((replicates, cluster_count), dtype=np.int64)
    np.add.at(counts, (np.arange(replicates)[:, None], drawn), 1)

    macro_pp = 100.0 * (counts @ cand_cer - counts @ base_cer) / cluster_count
    denominators = counts @ refs
    micro_pp = 100.0 * (
        (counts @ cand_edits) - (counts @ base_edits)
    ) / denominators
    if not (np.isfinite(macro_pp).all() and np.isfinite(micro_pp).all()):
        raise ValueError("bootstrap produced a non-finite diagnostic")

    macro_order = np.argsort(macro_pp, kind="stable")
    micro_order = np.argsort(micro_pp, kind="stable")
    q025_index = (BOOTSTRAP_Q025.numerator * (replicates - 1)) // BOOTSTRAP_Q025.denominator
    q975_index = (BOOTSTRAP_Q975.numerator * (replicates - 1)) // BOOTSTRAP_Q975.denominator

    def macro_exact(count_row: np.ndarray) -> Fraction:
        total = Fraction(0, 1)
        for index, cluster in enumerate(clusters):
            weight = int(count_row[index])
            total += weight * (cluster.cand_cer - cluster.base_cer)
        return Fraction(100, 1) * total / cluster_count

    def micro_exact(count_row: np.ndarray) -> Fraction:
        edit_delta = 0
        reference_total = 0
        for index, cluster in enumerate(clusters):
            weight = int(count_row[index])
            edit_delta += weight * (cluster.cand_edits - cluster.base_edits)
            reference_total += weight * cluster.refs
        return Fraction(100 * edit_delta, reference_total)

    macro_q025 = macro_exact(counts[macro_order[q025_index]])
    macro_q975 = macro_exact(counts[macro_order[q975_index]])
    micro_q025 = micro_exact(counts[micro_order[q025_index]])
    micro_q975 = micro_exact(counts[micro_order[q975_index]])

    base_payload.update({
        "bootstrap_status": "ok",
        "order_indices": {"q025": int(q025_index), "q975": int(q975_index)},
        "macro_delta_pp": {
            "q025": _rational(macro_q025),
            "q975": _rational(macro_q975),
        },
        "micro_delta_pp": {
            "q025": _rational(micro_q025),
            "q975": _rational(micro_q975),
        },
        "target_improvement": {
            "authorized": False,
            "note": (
                "The certification target applies only to a later authorized "
                "locked test; q975 <= -3.0 pp for both macro and micro, not "
                "retention."
            ),
            "threshold_pp": float(CERTIFICATION_TARGET_PP),
            "macro_q975_pp": _rational(macro_q975),
            "micro_q975_pp": _rational(micro_q975),
            "macro_meets": macro_q975 <= CERTIFICATION_TARGET_PP,
            "micro_meets": micro_q975 <= CERTIFICATION_TARGET_PP,
            "both_meet": (
                macro_q975 <= CERTIFICATION_TARGET_PP
                and micro_q975 <= CERTIFICATION_TARGET_PP
            ),
            "not_retention": True,
        },
    })
    return base_payload


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _base_result(document: _Document, as_of: datetime, approval: _Approval) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "domain": document.domain,
        "cohort_role": document.cohort_role,
        "as_of": _iso(as_of),
        "provenance": {
            "dataset_manifest_sha256": document.dataset_manifest_sha256,
            "eval_norm_version": document.eval_norm_version,
            "eval_norm_sha256": document.eval_norm_sha256,
            "run_protocol_id": document.run_protocol_id,
            "evidence_origin": document.evidence_origin,
        },
        "verdict": "",
        "gate_computation_valid": False,
        "gating_valid": False,
        "certification_eligible": False,
        "failure_reasons": [],
        "validation": {"valid": True, "errors": []},
        "baseline": {
            "baseline_id": document.baseline.baseline_id,
            "owner_approved": document.baseline.owner_approved,
            "allowed_use": document.baseline.allowed_use,
            "approved_at": _iso(document.baseline.approved_at),
            "expires_at": (
                _iso(document.baseline.expires_at)
                if document.baseline.expires_at is not None
                else None
            ),
            "approval_valid": approval.ok,
            "approval_reasons": list(approval.reasons),
        },
        "candidate": {"candidate_id": document.candidate.candidate_id},
        "counts": None,
        "metrics": None,
        "gates": None,
        "eligibility": None,
        "absolute_tails": None,
        "raw_diagnostics": None,
        "bootstrap": None,
        "certification_target": None,
        "per_cluster": [],
        "publications": [],
    }


def _populate_report(
    result: dict[str, Any],
    document: _Document,
    bootstrap_replicates: int,
) -> None:
    clusters = _compute_cluster_stats(document)
    publications = (
        _compute_publication_stats(clusters) if document.domain == "newspaper" else []
    )
    cluster_count = len(clusters)
    total_refs = sum(cluster.refs for cluster in clusters)
    total_raw_refs = sum(cluster.raw_refs for cluster in clusters)
    total_rows = sum(cluster.rows for cluster in clusters)

    base_edits = sum(cluster.base_edits for cluster in clusters)
    cand_edits = sum(cluster.cand_edits for cluster in clusters)
    base_raw_edits = sum(cluster.base_raw_edits for cluster in clusters)
    cand_raw_edits = sum(cluster.cand_raw_edits for cluster in clusters)
    base_micro = Fraction(base_edits, total_refs)
    cand_micro = Fraction(cand_edits, total_refs)
    base_macro = sum((cluster.base_cer for cluster in clusters), Fraction(0, 1)) / cluster_count
    cand_macro = sum((cluster.cand_cer for cluster in clusters), Fraction(0, 1)) / cluster_count
    base_raw_micro = Fraction(base_raw_edits, total_raw_refs)
    cand_raw_micro = Fraction(cand_raw_edits, total_raw_refs)

    worst_cluster = _select_worst_cluster(clusters)
    worst_cluster_delta = worst_cluster.cand_cer - worst_cluster.base_cer
    worst_publication = _select_worst_publication(publications)
    worst_publication_delta = (
        worst_publication.cand_cer - worst_publication.base_cer
        if worst_publication is not None
        else None
    )

    base_empty = sum(cluster.base_empty for cluster in clusters)
    cand_empty = sum(cluster.cand_empty for cluster in clusters)
    base_raw_empty = sum(cluster.base_raw_empty for cluster in clusters)
    cand_raw_empty = sum(cluster.cand_raw_empty for cluster in clusters)
    base_under = sum(cluster.base_under for cluster in clusters)
    cand_under = sum(cluster.cand_under for cluster in clusters)
    base_over = sum(cluster.base_over for cluster in clusters)
    cand_over = sum(cluster.cand_over for cluster in clusters)

    micro_delta = cand_micro - base_micro
    macro_delta = cand_macro - base_macro
    micro_gate = _regression_gate(micro_delta, MICRO_MACRO_LIMIT)
    macro_gate = _regression_gate(macro_delta, MICRO_MACRO_LIMIT)
    worst_cluster_gate = {
        "pass": worst_cluster_delta <= WORST_PAIRED_LIMIT,
        "cluster_id": worst_cluster.cluster_id,
        "delta_pp": _pp(worst_cluster_delta),
        "limit_pp": _pp(WORST_PAIRED_LIMIT),
        "comparison": "paired_candidate_minus_baseline_per_cluster <= limit",
    }
    worst_publication_gate: dict[str, Any] | None = None
    if worst_publication is not None and worst_publication_delta is not None:
        worst_publication_gate = {
            "pass": worst_publication_delta <= WORST_PAIRED_LIMIT,
            "publication_id": worst_publication.publication_id,
            "delta_pp": _pp(worst_publication_delta),
            "limit_pp": _pp(WORST_PAIRED_LIMIT),
            "comparison": "paired_candidate_minus_baseline_per_publication <= limit",
        }
    paired_gate = {
        "pass": (
            worst_cluster_gate["pass"]
            and (worst_publication_gate is None or worst_publication_gate["pass"])
        ),
        "cluster_pass": worst_cluster_gate["pass"],
        "publication_pass": (
            worst_publication_gate["pass"] if worst_publication_gate is not None else None
        ),
        "limit_pp": _pp(WORST_PAIRED_LIMIT),
    }
    empty_gate = _absolute_gate(cand_empty, total_rows, EVAL_EMPTY_LIMIT.denominator)
    under_gate = _absolute_gate(cand_under, total_rows, LENGTH_TAIL_LIMIT.denominator)
    over_gate = _absolute_gate(cand_over, total_rows, LENGTH_TAIL_LIMIT.denominator)

    gates = {
        "corpus_micro_regression_1pp": micro_gate,
        "equal_cluster_macro_regression_1pp": macro_gate,
        "worst_cluster_regression_2pp": worst_cluster_gate,
        "worst_publication_regression_2pp": worst_publication_gate,
        "worst_paired_regression_2pp": paired_gate,
        "eval_empty_0p5pct": empty_gate,
        "eval_under_length_1pct": under_gate,
        "eval_over_length_1pct": over_gate,
    }
    all_gates_pass = all(
        gate["pass"]
        for gate in (
            micro_gate,
            macro_gate,
            worst_cluster_gate,
            paired_gate,
            empty_gate,
            under_gate,
            over_gate,
        )
    )

    shares = [Fraction(cluster.refs, total_refs) for cluster in clusters]
    max_share = max(shares)
    max_share_index = shares.index(max_share)
    eligibility_reasons: list[str] = []
    if document.cohort_role != "certification":
        eligibility_reasons.append("cohort_role is diagnostic_dev; diagnostic only")
    if cluster_count < MIN_CERTIFICATION_CLUSTERS:
        eligibility_reasons.append(
            f"cluster count {cluster_count} < {MIN_CERTIFICATION_CLUSTERS}"
        )
    if max_share > CLUSTER_SHARE_LIMIT:
        eligibility_reasons.append(
            f"cluster {clusters[max_share_index].cluster_id!r} reference share "
            f"{float(max_share):.6f} > {float(CLUSTER_SHARE_LIMIT):.6f}"
        )
    certification_eligible = not eligibility_reasons
    result["certification_eligible"] = certification_eligible
    result["eligibility"] = {
        "cohort_role": document.cohort_role,
        "cohort_is_certification": document.cohort_role == "certification",
        "baseline_approved": True,
        "evidence_valid": True,
        "cluster_count": cluster_count,
        "minimum_clusters": MIN_CERTIFICATION_CLUSTERS,
        "cluster_count_ok": cluster_count >= MIN_CERTIFICATION_CLUSTERS,
        "max_cluster_reference_share": _rational(max_share),
        "max_share_cluster_id": clusters[max_share_index].cluster_id,
        "maximum_allowed_share": _rational(CLUSTER_SHARE_LIMIT),
        "share_cap_ok": max_share <= CLUSTER_SHARE_LIMIT,
        "eligible": certification_eligible,
        "reasons": eligibility_reasons,
    }

    failure_reasons: list[str] = []
    if not micro_gate["pass"]:
        failure_reasons.append(
            "corpus_micro_regression_1pp failed: "
            f"{micro_delta.numerator}/{micro_delta.denominator} ratio "
            f"({float(micro_delta * 100):.12f}pp) > 1pp"
        )
    if not macro_gate["pass"]:
        failure_reasons.append(
            "equal_cluster_macro_regression_1pp failed: "
            f"{macro_delta.numerator}/{macro_delta.denominator} ratio "
            f"({float(macro_delta * 100):.12f}pp) > 1pp"
        )
    if not worst_cluster_gate["pass"]:
        failure_reasons.append(
            f"worst_cluster_regression_2pp failed: cluster "
            f"{worst_cluster.cluster_id!r} delta "
            f"{float(worst_cluster_delta * 100):.12f}pp > 2pp"
        )
    if worst_publication_gate is not None and not worst_publication_gate["pass"]:
        assert worst_publication_delta is not None
        failure_reasons.append(
            f"worst_publication_regression_2pp failed: publication "
            f"{worst_publication.publication_id!r} delta "
            f"{float(worst_publication_delta * 100):.12f}pp > 2pp"
        )
    if not empty_gate["pass"]:
        failure_reasons.append(
            f"eval_empty_0p5pct failed: {cand_empty}/{total_rows} "
            f"({float(Fraction(cand_empty, total_rows) * 100):.12f}%) > 0.5%"
        )
    if not under_gate["pass"]:
        failure_reasons.append(
            f"eval_under_length_1pct failed: {cand_under}/{total_rows} "
            f"({float(Fraction(cand_under, total_rows) * 100):.12f}%) > 1%"
        )
    if not over_gate["pass"]:
        failure_reasons.append(
            f"eval_over_length_1pct failed: {cand_over}/{total_rows} "
            f"({float(Fraction(cand_over, total_rows) * 100):.12f}%) > 1%"
        )
    if document.cohort_role == "certification" and not certification_eligible:
        failure_reasons.extend(
            f"certification_ineligible: {reason}" for reason in eligibility_reasons
        )

    result["gate_computation_valid"] = True
    result["gating_valid"] = document.cohort_role == "certification"
    result["counts"] = {
        "rows": total_rows,
        "clusters": cluster_count,
        "reference_codepoints": total_refs,
        "raw_reference_codepoints": total_raw_refs,
    }
    result["metrics"] = {
        "reference_codepoints": total_refs,
        "cluster_count": cluster_count,
        "corpus_micro": _pair_payload(base_micro, cand_micro),
        "equal_cluster_macro": _pair_payload(base_macro, cand_macro),
        "worst_cluster": {
            "cluster_id": worst_cluster.cluster_id,
            "baseline": _rational(worst_cluster.base_cer),
            "candidate": _rational(worst_cluster.cand_cer),
            "delta_pp": _pp(worst_cluster_delta),
        },
        "worst_publication": (
            {
                "publication_id": worst_publication.publication_id,
                "baseline": _rational(worst_publication.base_cer),
                "candidate": _rational(worst_publication.cand_cer),
                "delta_pp": _pp(worst_publication_delta),
            }
            if worst_publication is not None and worst_publication_delta is not None
            else None
        ),
    }
    result["gates"] = gates
    result["gates"]["all_pass"] = all_gates_pass
    result["absolute_tails"] = {
        "rows": total_rows,
        "candidate": {
            "eval_empty": empty_gate,
            "raw_empty": _rate_payload(cand_raw_empty, total_rows),
            "under_length": under_gate,
            "over_length": over_gate,
        },
        "baseline": {
            "eval_empty": _rate_payload(base_empty, total_rows),
            "raw_empty": _rate_payload(base_raw_empty, total_rows),
            "under_length": _rate_payload(base_under, total_rows),
            "over_length": _rate_payload(base_over, total_rows),
        },
    }
    result["raw_diagnostics"] = {
        "note": "Raw-text CER is diagnostic only; policy gates use EVAL text.",
        "baseline_micro": _rational(base_raw_micro),
        "candidate_micro": _rational(cand_raw_micro),
        "delta_pp": _pp(cand_raw_micro - base_raw_micro),
        "baseline_raw_empty": _rate_payload(base_raw_empty, total_rows),
        "candidate_raw_empty": _rate_payload(cand_raw_empty, total_rows),
    }
    result["bootstrap"] = _bootstrap_payload(clusters, bootstrap_replicates)
    result["certification_target"] = (
        result["bootstrap"]["target_improvement"]
        if result["bootstrap"]["bootstrap_status"] == "ok"
        else None
    )
    result["per_cluster"] = [
        _cluster_payload(cluster, total_refs) for cluster in clusters
    ]
    result["publications"] = [
        _publication_payload(publication) for publication in publications
    ]

    if document.cohort_role == "diagnostic_dev":
        result["verdict"] = "DIAGNOSTIC_ONLY"
    elif certification_eligible and all_gates_pass:
        result["verdict"] = "PASS"
    else:
        result["verdict"] = "FAIL"
    result["failure_reasons"] = failure_reasons


def _evaluate_parsed(
    document: _Document,
    as_of: datetime,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    approval = _check_approval(document, as_of)
    result = _base_result(document, as_of, approval)
    errors = _validate_evidence(document)
    result["validation"] = {"valid": not errors, "errors": errors}
    if errors:
        result["verdict"] = "INVALID"
        result["failure_reasons"] = list(errors)
        return result
    result["gate_computation_valid"] = approval.ok
    if not approval.ok:
        result["verdict"] = "BLOCKED_UNAPPROVED_BASELINE"
        result["failure_reasons"] = list(approval.reasons)
        return result
    _populate_report(result, document, bootstrap_replicates)
    return result


def evaluate_document(
    document: Mapping,
    *,
    as_of: datetime,
    bootstrap_replicates: int = 10_000,
) -> dict:
    """Validate and evaluate one synthetic or real aligned-prediction manifest.

    Structural schema problems raise :class:`PolicySchemaError`; argument
    problems raise :class:`PolicyArgumentError`.  A structurally valid but
    explicitly INVALID or blocked document is returned as a report so callers
    can inspect the fail-closed verdict.
    """
    as_of_utc = _as_utc_datetime(as_of, "as_of")
    replicates = _validate_bootstrap_replicates(bootstrap_replicates)
    parsed = _parse_document(document)
    return _evaluate_parsed(parsed, as_of_utc, replicates)


def evaluate_domains(
    documents: Sequence[Mapping],
    *,
    as_of: datetime,
    bootstrap_replicates: int = 10_000,
) -> dict:
    """Evaluate independent print, handwriting, and newspaper domains.

    Domains are never pooled.  The unified verdict is PASS only when all three
    domains are present and each independently passes.  A missing domain yields
    ``BLOCKED_MISSING_DOMAIN_BASELINE`` and any INVALID or blocked domain fails
    the whole bundle closed.
    """
    as_of_utc = _as_utc_datetime(as_of, "as_of")
    replicates = _validate_bootstrap_replicates(bootstrap_replicates)
    by_domain: dict[str, dict[str, Any]] = {}
    for index, document in enumerate(documents):
        if not isinstance(document, Mapping):
            raise PolicySchemaError(f"documents[{index}]: expected an object")
        parsed = _parse_document(document)
        if parsed.domain in by_domain:
            raise PolicySchemaError(
                f"documents[{index}]: duplicate domain {parsed.domain!r}"
            )
        by_domain[parsed.domain] = _evaluate_parsed(parsed, as_of_utc, replicates)

    missing_domains = [domain for domain in DOMAINS if domain not in by_domain]
    domain_verdicts = {
        domain: by_domain[domain]["verdict"]
        for domain in DOMAINS
        if domain in by_domain
    }
    failure_reasons: list[str] = []
    for domain in missing_domains:
        failure_reasons.append(f"missing domain: {domain}")
    for domain in DOMAINS:
        if domain in by_domain and by_domain[domain]["verdict"] != "PASS":
            failure_reasons.append(
                f"domain {domain}: {by_domain[domain]['verdict']}"
            )

    gating_valid = not missing_domains and all(
        by_domain[domain]["gating_valid"] for domain in DOMAINS
    )
    certification_eligible = not missing_domains and all(
        by_domain[domain]["certification_eligible"] for domain in DOMAINS
    )

    if missing_domains:
        verdict = "BLOCKED_MISSING_DOMAIN_BASELINE"
    elif any(verdict_value == "INVALID" for verdict_value in domain_verdicts.values()):
        verdict = "INVALID"
    elif any(
        verdict_value == "BLOCKED_UNAPPROVED_BASELINE"
        for verdict_value in domain_verdicts.values()
    ):
        verdict = "BLOCKED_UNAPPROVED_BASELINE"
    elif all(verdict_value == "PASS" for verdict_value in domain_verdicts.values()):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "schema_version": SCHEMA_VERSION,
        "evaluation_kind": "unified",
        "as_of": _iso(as_of_utc),
        "domains_required": list(DOMAINS),
        "missing_domains": missing_domains,
        "verdict": verdict,
        "gating_valid": gating_valid,
        "certification_eligible": certification_eligible,
        "failure_reasons": failure_reasons,
        "domain_verdicts": domain_verdicts,
        "domains": {
            domain: by_domain.get(domain) for domain in DOMAINS
        },
        "bootstrap_replicates": replicates,
    }


# ---------------------------------------------------------------------------
# CLI and atomic output
# ---------------------------------------------------------------------------

class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _reject_json_constant(value: str) -> NoReturn:
    raise PolicySchemaError(f"non-finite JSON number is not allowed: {value}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PolicySchemaError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _load_manifest(path_text: str) -> Mapping[str, Any]:
    path = Path(path_text)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise PolicyArgumentError(f"cannot read manifest {path}: {exc}") from exc
    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise PolicyArgumentError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise PolicySchemaError(f"{path}: manifest must be a JSON object")
    return data


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    parent = path.parent if str(path.parent) else Path(".")
    if not parent.is_dir():
        raise PolicyArgumentError(f"output directory does not exist: {parent}")
    if path.exists():
        raise PolicyArgumentError(f"refusing to overwrite existing output: {path}")
    descriptor = -1
    temporary_name = ""
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(parent)
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
    except FileExistsError as exc:
        raise PolicyArgumentError(f"refusing to overwrite existing output: {path}") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _parse_cli_as_of(value: str) -> datetime:
    parsed = _parse_timestamp(value, "--as-of")
    assert parsed is not None  # non-nullable path above
    return _as_utc_datetime(parsed, "--as-of")


def _build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="qalam-policy-gate",
        description="POL-003 literal policy gate for Qalam evaluation manifests",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MANIFEST",
        help="manifest path; repeat once per domain for a unified evaluation",
    )
    parser.add_argument("--output", required=True, metavar="NEW_JSON")
    parser.add_argument("--as-of", required=True, metavar="UTC_ISO")
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=10_000,
        metavar="N",
        help="bootstrap replicate count; the pre-registered value is exactly 10000",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except _UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:  # --help
        code = exc.code
        return code if isinstance(code, int) else 0

    try:
        as_of = _parse_cli_as_of(args.as_of)
        replicates = _validate_bootstrap_replicates(args.bootstrap_replicates)
        if replicates != 10_000:
            raise PolicyArgumentError(
                "--bootstrap-replicates must be exactly 10000 in the CLI; "
                "other values are only for direct synthetic function tests"
            )
        documents = [_load_manifest(path) for path in args.input]
        if len(documents) == 1:
            result = evaluate_document(
                documents[0], as_of=as_of, bootstrap_replicates=replicates
            )
        else:
            result = evaluate_domains(
                documents, as_of=as_of, bootstrap_replicates=replicates
            )
        _write_json_atomic(Path(args.output), result)
    except (PolicySchemaError, PolicyArgumentError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 3 if result.get("verdict") in {
        "INVALID",
        "BLOCKED_UNAPPROVED_BASELINE",
        "BLOCKED_MISSING_DOMAIN_BASELINE",
    } else 0


if __name__ == "__main__":
    raise SystemExit(main())
