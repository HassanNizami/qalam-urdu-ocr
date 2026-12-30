"""Synthetic tests for the POL-003 literal policy gate.

Every fixture is generated under pytest temporary directories. These tests
never read data/, logs/, real manifests, locked tests, or the network, and
they never run inference or training.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import random
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "qalam_policy_gate.py"
SPEC = importlib.util.spec_from_file_location("qalam_policy_gate_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
gate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gate
SPEC.loader.exec_module(gate)

AS_OF = datetime(2026, 12, 7, tzinfo=timezone.utc)
AS_OF_ISO = "2026-12-07T00:00:00+00:00"
APPROVED_AT = "2026-01-01T00:00:00+00:00"
EXPIRES_AT = "2026-12-31T00:00:00+00:00"
PROTOCOL = "protocol-clean-room-2026-12"
DATASET_SHA = hashlib.sha256(b"dataset-manifest").hexdigest()
NORM_SHA = hashlib.sha256(b"eval-normalizer").hexdigest()


@dataclass(frozen=True)
class Sample:
    ref: str
    base: str
    cand: str
    raw_ref: str | None = None
    raw_base: str | None = None
    raw_cand: str | None = None


@dataclass(frozen=True)
class Cluster:
    cluster_id: str
    samples: tuple[Sample, ...]
    kind: str | None = None
    publication_id: str | None = None


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hyp(ref: str, edits: int, extra_tail: int = 0) -> str:
    if edits < 0 or edits > len(ref) or extra_tail < 0:
        raise ValueError("bad synthetic edit count")
    return "ب" * edits + ref[edits:] + "ک" * extra_tail


def _one_cluster(
    cluster_id: str,
    ref: str,
    base_edits: int,
    cand_edits: int,
    *,
    kind: str | None = None,
    publication: str | None = None,
) -> Cluster:
    sample = Sample(ref, _hyp(ref, base_edits), _hyp(ref, cand_edits))
    return Cluster(cluster_id, (sample,), kind=kind, publication_id=publication)


def _make_document(
    clusters: list[Cluster],
    *,
    domain: str = "print",
    cohort_role: str = "certification",
    owner_approved: bool = True,
    allowed_use: str = "black_box_scoring_only",
    approved_at: str = APPROVED_AT,
    expires_at: str | None = EXPIRES_AT,
    evidence_origin: str = "fresh_aligned_predictions",
) -> dict:
    default_kind = {
        "print": "work_edition",
        "handwriting": "writer",
        "newspaper": "issue",
    }[domain]
    rows = []
    baseline_predictions = []
    candidate_predictions = []
    for cluster in clusters:
        kind = cluster.kind if cluster.kind is not None else default_kind
        publication = cluster.publication_id
        if publication is None and domain == "newspaper":
            publication = cluster.cluster_id
        for sample in cluster.samples:
            row_id = f"r{len(rows):05d}"
            raw_ref = sample.ref if sample.raw_ref is None else sample.raw_ref
            raw_base = sample.base if sample.raw_base is None else sample.raw_base
            raw_cand = sample.cand if sample.raw_cand is None else sample.raw_cand
            rows.append({
                "row_id": row_id,
                "cluster_id": cluster.cluster_id,
                "cluster_kind": kind,
                "publication_id": publication,
                "raw_ref": raw_ref,
                "eval_ref": sample.ref,
            })
            baseline_predictions.append({
                "row_id": row_id,
                "raw_hyp": raw_base,
                "eval_hyp": sample.base,
            })
            candidate_predictions.append({
                "row_id": row_id,
                "raw_hyp": raw_cand,
                "eval_hyp": sample.cand,
            })
    return {
        "schema_version": "qalam-policy-evaluation/1",
        "domain": domain,
        "cohort_role": cohort_role,
        "dataset_manifest_sha256": DATASET_SHA,
        "eval_norm_version": "qalam-eval-2026-12",
        "eval_norm_sha256": NORM_SHA,
        "run_protocol_id": PROTOCOL,
        "evidence_origin": evidence_origin,
        "baseline": {
            "baseline_id": "baseline-clean-room-1",
            "model_sha256": _sha("baseline-model"),
            "serving_config_sha256": _sha("baseline-serving"),
            "owner_approved": owner_approved,
            "approved_at": approved_at,
            "expires_at": expires_at,
            "allowed_use": allowed_use,
            "dataset_manifest_sha256": DATASET_SHA,
            "eval_norm_sha256": NORM_SHA,
            "run_protocol_id": PROTOCOL,
        },
        "candidate": {
            "candidate_id": "clean-room-candidate-alpha",
            "model_sha256": _sha("candidate-model"),
            "serving_config_sha256": _sha("candidate-serving"),
            "dataset_manifest_sha256": DATASET_SHA,
            "eval_norm_sha256": NORM_SHA,
            "run_protocol_id": PROTOCOL,
        },
        "rows": rows,
        "baseline_predictions": baseline_predictions,
        "candidate_predictions": candidate_predictions,
    }


def _cert_doc(
    count: int,
    *,
    ref_len: int = 100,
    base_edits: Mapping[int, int] | None = None,
    cand_edits: Mapping[int, int] | None = None,
    **kwargs,
) -> dict:
    clusters = []
    for index in range(count):
        base = 0 if base_edits is None else base_edits.get(index, 0)
        cand = 0 if cand_edits is None else cand_edits.get(index, 0)
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * ref_len, base, cand))
    return _make_document(clusters, **kwargs)


def _evaluate(document: Mapping, *, as_of: datetime = AS_OF, b: int = 200) -> dict:
    return gate.evaluate_document(document, as_of=as_of, bootstrap_replicates=b)


def _frac(payload: Mapping) -> Fraction:
    return Fraction(int(payload["numerator"]), int(payload["denominator"]))


def _assert_finite(value) -> None:
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for item in value.values():
            _assert_finite(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite(item)


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _run_cli(
    tmp_path: Path,
    documents: list[dict],
    *,
    output_name: str = "out.json",
    as_of: str = AS_OF_ISO,
    replicates: str | None = "10000",
):
    arguments = []
    for index, document in enumerate(documents):
        path = _write_json(tmp_path / f"input{index}.json", document)
        arguments.extend(["--input", str(path)])
    output = tmp_path / output_name
    arguments.extend(["--output", str(output), "--as-of", as_of])
    if replicates is not None:
        arguments.extend(["--bootstrap-replicates", replicates])
    return gate.main(arguments), output


def test_uses_production_edit_distance_without_importing_normalizer() -> None:
    from qalam_ocr.metrics import edit_distance as production_edit_distance

    assert gate.edit_distance is production_edit_distance
    assert "normalize" not in vars(gate)


def test_evaluate_does_not_mutate_input() -> None:
    document = _cert_doc(15)
    before = copy.deepcopy(document)
    _evaluate(document, b=32)
    assert document == before


def test_certification_perfect_document_passes() -> None:
    result = _evaluate(_cert_doc(15), b=100)
    assert result["verdict"] == "PASS"
    assert result["gating_valid"] is True
    assert result["certification_eligible"] is True
    assert result["validation"]["valid"] is True
    assert result["validation"]["errors"] == []
    assert result["gates"]["all_pass"] is True
    assert result["counts"] == {
        "rows": 15,
        "clusters": 15,
        "reference_codepoints": 1500,
        "raw_reference_codepoints": 1500,
    }
    assert result["metrics"]["corpus_micro"]["delta_pp"]["numerator"] == 0
    assert result["metrics"]["equal_cluster_macro"]["delta_pp"]["numerator"] == 0
    assert result["bootstrap"]["bootstrap_status"] == "ok"
    assert len(result["per_cluster"]) == 15
    assert result["publications"] == []
    _assert_finite(result)
    json.dumps(result, allow_nan=False)


def test_unbalanced_clusters_distinguish_macro_from_micro() -> None:
    clusters = [
        _one_cluster("c00", "ا" * 100, 0, 10),
        _one_cluster("c01", "ا" * 10, 0, 0),
    ]
    result = _evaluate(_make_document(clusters), b=64)
    micro = result["metrics"]["corpus_micro"]["candidate"]
    macro = result["metrics"]["equal_cluster_macro"]["candidate"]
    assert _frac(micro) == Fraction(10, 110)
    assert _frac(macro) == Fraction(1, 20)
    assert micro["float"] != macro["float"]
    assert _frac(result["metrics"]["corpus_micro"]["delta_pp"]) == Fraction(100, 11)
    assert _frac(result["metrics"]["equal_cluster_macro"]["delta_pp"]) == Fraction(5, 1)


def test_exact_plus_one_pp_micro_and_macro_pass() -> None:
    document = _cert_doc(15, cand_edits={index: 1 for index in range(15)})
    result = _evaluate(document, b=128)
    assert _frac(result["metrics"]["corpus_micro"]["delta_pp"]) == Fraction(1, 1)
    assert _frac(result["metrics"]["equal_cluster_macro"]["delta_pp"]) == Fraction(1, 1)
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is True
    assert result["gates"]["equal_cluster_macro_regression_1pp"]["pass"] is True
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is True
    assert result["verdict"] == "PASS"


def test_micro_regression_above_one_pp_fails_while_macro_passes() -> None:
    clusters = [_one_cluster("c00", "ا" * 1000, 0, 150)]
    for index in range(1, 15):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 300, 0, 0))
    result = _evaluate(_make_document(clusters), b=128)
    assert _frac(result["metrics"]["corpus_micro"]["delta_pp"]) == Fraction(75, 26)
    assert _frac(result["metrics"]["equal_cluster_macro"]["delta_pp"]) == Fraction(1, 1)
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is False
    assert result["gates"]["equal_cluster_macro_regression_1pp"]["pass"] is True
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is False
    assert result["certification_eligible"] is True
    assert result["verdict"] == "FAIL"


def test_macro_regression_above_one_pp_fails_while_micro_passes() -> None:
    clusters = [_one_cluster("c00", "ا" * 10, 0, 2)]
    for index in range(1, 15):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 100, 0, 0))
    result = _evaluate(_make_document(clusters), b=128)
    assert _frac(result["metrics"]["equal_cluster_macro"]["delta_pp"]) == Fraction(4, 3)
    assert _frac(result["metrics"]["corpus_micro"]["delta_pp"]) == Fraction(20, 141)
    assert result["gates"]["equal_cluster_macro_regression_1pp"]["pass"] is False
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is True
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is False
    assert result["certification_eligible"] is True
    assert result["verdict"] == "FAIL"


def test_worst_cluster_exact_plus_two_pp_passes() -> None:
    result = _evaluate(_cert_doc(15, cand_edits={0: 2}), b=64)
    assert _frac(result["gates"]["worst_cluster_regression_2pp"]["delta_pp"]) == Fraction(2, 1)
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is True
    assert result["gates"]["all_pass"] is True
    assert result["verdict"] == "PASS"


def test_worst_cluster_above_two_pp_fails() -> None:
    result = _evaluate(_cert_doc(15, cand_edits={0: 3}), b=64)
    assert _frac(result["gates"]["worst_cluster_regression_2pp"]["delta_pp"]) == Fraction(3, 1)
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is False
    assert result["gates"]["worst_paired_regression_2pp"]["pass"] is False
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is True
    assert result["gates"]["equal_cluster_macro_regression_1pp"]["pass"] is True
    assert result["verdict"] == "FAIL"
    assert any("worst_cluster_regression_2pp" in reason for reason in result["failure_reasons"])


def test_max_minus_max_can_hide_paired_regression() -> None:
    clusters = [_one_cluster("c00", "ا" * 100, 50, 50)]
    clusters.append(_one_cluster("c01", "ا" * 100, 0, 3))
    for index in range(2, 15):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 100, 0, 0))
    result = _evaluate(_make_document(clusters), b=64)
    max_candidate = max(_frac(cluster["candidate"]["cer"]) for cluster in result["per_cluster"])
    max_baseline = max(_frac(cluster["baseline"]["cer"]) for cluster in result["per_cluster"])
    assert max_candidate - max_baseline == 0
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is False
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is True
    assert result["gates"]["equal_cluster_macro_regression_1pp"]["pass"] is True
    assert result["verdict"] == "FAIL"


def test_cluster_worst_rejects_clamped_cer() -> None:
    # Both deltas are 30pp; only unclamped 130% CER ranks c01 as the worst cluster.
    clusters = [_one_cluster("c00", "ا" * 10, 5, 8)]
    clusters.append(
        Cluster("c01", (Sample("ا" * 10, _hyp("ا" * 10, 7), _hyp("ا" * 10, 10, 3)),))
    )
    for index in range(2, 15):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 100, 100, 100))
    result = _evaluate(_make_document(clusters), b=32)
    worst = result["metrics"]["worst_cluster"]
    assert worst["cluster_id"] == "c01"
    assert _frac(worst["candidate"]) == Fraction(13, 10)
    assert _frac(worst["baseline"]) == Fraction(7, 10)
    assert _frac(worst["delta_pp"]) == Fraction(60, 1)
    assert any(
        cluster["candidate"]["cer"]["float"] > 1.0 for cluster in result["per_cluster"]
    )
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is False
    assert result["verdict"] == "FAIL"
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is True
    assert result["verdict"] == "FAIL"


def test_cer_above_100_percent_is_not_clamped() -> None:
    document = _make_document([
        Cluster("c00", (Sample("اب", "اب", "ککککک"),)),
    ])
    result = _evaluate(document, b=8)
    candidate = result["metrics"]["corpus_micro"]["candidate"]
    assert _frac(candidate) == Fraction(5, 2)
    assert candidate["float"] == 2.5
    assert _frac(result["metrics"]["equal_cluster_macro"]["candidate"]) == Fraction(5, 2)
    assert result["metrics"]["corpus_micro"]["candidate"]["float"] > 1.0
    assert result["bootstrap"]["bootstrap_status"] == "undefined"
    _assert_finite(result)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "row_count,empty_count,expected",
    [(200, 1, True), (399, 2, False), (3709, 21, False)],
)
def test_eval_empty_exact_boundaries(row_count, empty_count, expected) -> None:
    samples = tuple(
        Sample(
            "ا" * 4,
            "ا" * 4,
            "" if index < empty_count else "ا" * 4,
            raw_cand="ا" * 4,
        )
        for index in range(row_count)
    )
    result = _evaluate(_make_document([Cluster("c00", samples)]), b=16)
    payload = result["gates"]["eval_empty_0p5pct"]
    assert payload["numerator"] == empty_count
    assert payload["denominator"] == row_count
    assert payload["pass"] is expected
    assert _frac(payload["limit_rate"]) == Fraction(1, 200)
    assert result["absolute_tails"]["candidate"]["raw_empty"]["numerator"] == 0


@pytest.mark.parametrize(
    "gate_name,row_count,tail_count,expected",
    [
        ("eval_under_length_1pct", 100, 1, True),
        ("eval_under_length_1pct", 100, 2, False),
        ("eval_under_length_1pct", 200, 2, True),
        ("eval_under_length_1pct", 199, 2, False),
        ("eval_over_length_1pct", 100, 1, True),
        ("eval_over_length_1pct", 100, 2, False),
        ("eval_over_length_1pct", 200, 2, True),
        ("eval_over_length_1pct", 199, 2, False),
    ],
)
def test_length_tail_exact_boundaries(gate_name, row_count, tail_count, expected) -> None:
    if gate_name == "eval_under_length_1pct":
        bad_hyp = "ا"
        safe_hyp = "اا"
    else:
        bad_hyp = "ا" * 7
        safe_hyp = "ا" * 6
    samples = tuple(
        Sample("ا" * 4, "ا" * 4, bad_hyp if index < tail_count else safe_hyp)
        for index in range(row_count)
    )
    result = _evaluate(_make_document([Cluster("c00", samples)]), b=8)
    payload = result["gates"][gate_name]
    assert payload["numerator"] == tail_count
    assert payload["denominator"] == row_count
    assert payload["pass"] is expected
    assert _frac(payload["limit_rate"]) == Fraction(1, 100)


@pytest.mark.parametrize(
    "hypothesis,under_count,over_count",
    [
        ("ا" * 2, 0, 0),
        ("ا" * 6, 0, 0),
        ("ا" * 1, 1, 0),
        ("ا" * 7, 0, 1),
    ],
)
def test_half_and_one_and_a_half_ratios_are_not_tails(
    hypothesis, under_count, over_count
) -> None:
    document = _make_document([
        Cluster("c00", (Sample("ا" * 4, "ا" * 4, hypothesis),)),
    ])
    result = _evaluate(document, b=4)
    assert result["gates"]["eval_under_length_1pct"]["numerator"] == under_count
    assert result["gates"]["eval_over_length_1pct"]["numerator"] == over_count


def test_empty_eval_counts_in_empty_and_under_tails() -> None:
    document = _make_document([
        Cluster("c00", (Sample("ا" * 4, "ا" * 4, "", raw_cand="ا" * 4),)),
    ])
    result = _evaluate(document, b=4)
    assert result["gates"]["eval_empty_0p5pct"]["numerator"] == 1
    assert result["gates"]["eval_under_length_1pct"]["numerator"] == 1
    assert result["per_cluster"][0]["candidate"]["eval_empty"]["numerator"] == 1
    assert result["per_cluster"][0]["candidate"]["under_length"]["numerator"] == 1


def test_raw_empty_and_eval_empty_are_distinct() -> None:
    raw_nonempty_eval_empty = _make_document([
        Cluster("c00", (Sample("ا" * 2, "ا" * 2, "", raw_cand=" "),)),
    ])
    first = _evaluate(raw_nonempty_eval_empty, b=4)
    assert first["absolute_tails"]["candidate"]["raw_empty"]["numerator"] == 0
    assert first["absolute_tails"]["candidate"]["eval_empty"]["numerator"] == 1
    assert first["gates"]["eval_under_length_1pct"]["numerator"] == 1

    raw_empty_eval_nonempty = _make_document([
        Cluster("c00", (Sample("ا" * 2, "ا" * 2, "ا" * 2, raw_cand=""),)),
    ])
    second = _evaluate(raw_empty_eval_nonempty, b=4)
    assert second["absolute_tails"]["candidate"]["raw_empty"]["numerator"] == 1
    assert second["absolute_tails"]["candidate"]["eval_empty"]["numerator"] == 0
    assert second["gates"]["eval_under_length_1pct"]["numerator"] == 0


def test_urdu_reference_uses_codepoints_not_utf8_bytes() -> None:
    reference = "کتاب"
    assert len(reference) == 4
    assert len(reference.encode("utf-8")) == 8
    document = _make_document([
        Cluster("c00", (Sample(reference, reference, "کتب"),)),
    ])
    result = _evaluate(document, b=4)
    assert result["counts"]["reference_codepoints"] == 4
    assert result["per_cluster"][0]["reference_codepoints"] == 4
    assert result["per_cluster"][0]["candidate"]["edits"] == 1
    assert _frac(result["metrics"]["corpus_micro"]["candidate"]) == Fraction(1, 4)


def test_length_boundary_uses_codepoints_not_utf8_bytes() -> None:
    reference = "aک"
    hypothesis = "a"
    assert len(reference) == 2
    assert len(reference.encode("utf-8")) == 3
    assert len(hypothesis) / len(reference) == 0.5
    assert len(hypothesis.encode("utf-8")) / len(reference.encode("utf-8")) < 0.5
    document = _make_document([
        Cluster("c00", (Sample(reference, reference, hypothesis),)),
    ])
    result = _evaluate(document, b=4)
    assert result["gates"]["eval_under_length_1pct"]["numerator"] == 0


@pytest.mark.parametrize(
    "cluster_count,expected_eligible",
    [(1, False), (2, False), (14, False), (15, True), (20, True)],
)
def test_cluster_count_eligibility(cluster_count, expected_eligible) -> None:
    result = _evaluate(_cert_doc(cluster_count), b=32)
    assert result["certification_eligible"] is expected_eligible
    assert result["eligibility"]["cluster_count"] == cluster_count
    assert result["eligibility"]["minimum_clusters"] == 15
    if cluster_count < 2:
        assert result["bootstrap"]["bootstrap_status"] == "undefined"
        assert result["bootstrap"]["macro_delta_pp"] is None
        assert result["bootstrap"]["micro_delta_pp"] is None
    else:
        assert result["bootstrap"]["bootstrap_status"] == "ok"
    assert result["verdict"] == ("PASS" if expected_eligible else "FAIL")
    _assert_finite(result)
    json.dumps(result, allow_nan=False)


def test_cluster_share_above_twenty_percent_is_ineligible() -> None:
    clusters = [_one_cluster("c00", "ا" * 21, 0, 0)]
    for index in range(1, 14):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 6, 0, 0))
    clusters.append(_one_cluster("c14", "ا" * 1, 0, 0))
    result = _evaluate(_make_document(clusters), b=32)
    assert result["eligibility"]["cluster_count"] == 15
    assert _frac(result["eligibility"]["max_cluster_reference_share"]) == Fraction(21, 100)
    assert result["eligibility"]["share_cap_ok"] is False
    assert result["certification_eligible"] is False
    assert result["gates"]["all_pass"] is True
    assert result["verdict"] == "FAIL"
    assert any("reference share" in reason for reason in result["failure_reasons"])


def test_cluster_share_exactly_twenty_percent_is_eligible() -> None:
    clusters = [_one_cluster("c00", "ا" * 20, 0, 0)]
    for index in range(1, 14):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 6, 0, 0))
    clusters.append(_one_cluster("c14", "ا" * 2, 0, 0))
    result = _evaluate(_make_document(clusters), b=32)
    assert _frac(result["eligibility"]["max_cluster_reference_share"]) == Fraction(1, 5)
    assert result["eligibility"]["share_cap_ok"] is True
    assert result["certification_eligible"] is True
    assert result["verdict"] == "PASS"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"owner_approved": False},
        {"allowed_use": "diagnostic_only"},
        {"approved_at": "2026-12-08T00:00:00+00:00"},
        {"expires_at": "2026-12-07T00:00:00+00:00"},
    ],
)
def test_baseline_approval_blocking(kwargs) -> None:
    result = _evaluate(_cert_doc(15, **kwargs), b=32)
    assert result["verdict"] == "BLOCKED_UNAPPROVED_BASELINE"
    assert result["gating_valid"] is False
    assert result["gate_computation_valid"] is False
    assert result["certification_eligible"] is False
    assert result["metrics"] is None
    assert result["bootstrap"] is None
    assert result["baseline"]["approval_valid"] is False


def test_indefinite_baseline_approval_is_valid() -> None:
    result = _evaluate(_cert_doc(15, expires_at=None), b=32)
    assert result["verdict"] == "PASS"
    assert result["baseline"]["expires_at"] is None
    assert result["baseline"]["approval_valid"] is True


@pytest.mark.parametrize(
    "section,field",
    [
        ("baseline", "dataset_manifest_sha256"),
        ("baseline", "eval_norm_sha256"),
        ("baseline", "run_protocol_id"),
        ("candidate", "dataset_manifest_sha256"),
        ("candidate", "eval_norm_sha256"),
        ("candidate", "run_protocol_id"),
    ],
)
def test_cross_run_parity_mismatch_is_invalid(section, field) -> None:
    document = _cert_doc(15)
    document[section][field] = _sha("other") if field.endswith("sha256") else "other-protocol"
    result = _evaluate(document, b=16)
    assert result["verdict"] == "INVALID"
    assert result["validation"]["valid"] is False
    assert any(field in reason for reason in result["validation"]["errors"])
    assert result["metrics"] is None
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False


def test_diagnostic_dev_is_never_pass() -> None:
    result = _evaluate(_cert_doc(15, cohort_role="diagnostic_dev"), b=32)
    assert result["verdict"] == "DIAGNOSTIC_ONLY"
    assert result["verdict"] != "PASS"
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False
    assert result["gate_computation_valid"] is True
    assert result["gates"]["all_pass"] is True


def test_unapproved_diagnostic_is_blocked_not_diagnostic_only() -> None:
    result = _evaluate(
        _cert_doc(15, cohort_role="diagnostic_dev", owner_approved=False), b=32
    )
    assert result["verdict"] == "BLOCKED_UNAPPROVED_BASELINE"
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False


def _assert_invalid(document: dict) -> dict:
    result = _evaluate(document, b=16)
    assert result["verdict"] == "INVALID"
    assert result["validation"]["valid"] is False
    assert result["validation"]["errors"]
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False
    assert result["metrics"] is None
    assert result["bootstrap"] is None
    return result


def test_historical_journal_is_invalid() -> None:
    result = _assert_invalid(_cert_doc(15, evidence_origin="historical_journal"))
    assert any("historical_journal" in reason for reason in result["failure_reasons"])


def test_unknown_evidence_origin_is_invalid() -> None:
    _assert_invalid(_cert_doc(15, evidence_origin="synthetic_demo"))


def test_empty_raw_reference_is_invalid() -> None:
    document = _cert_doc(15)
    document["rows"][0]["raw_ref"] = ""
    _assert_invalid(document)


def test_empty_eval_reference_is_invalid() -> None:
    document = _cert_doc(15)
    document["rows"][0]["eval_ref"] = ""
    result = _assert_invalid(document)
    assert any("eval_ref" in reason for reason in result["failure_reasons"])


def test_zero_rows_is_invalid() -> None:
    document = _cert_doc(15)
    document["rows"] = []
    document["baseline_predictions"] = []
    document["candidate_predictions"] = []
    _assert_invalid(document)


def test_missing_final_prediction_is_invalid() -> None:
    document = _cert_doc(15)
    document["candidate_predictions"].pop()
    result = _assert_invalid(document)
    assert any("missing prediction row_ids" in reason for reason in result["failure_reasons"])


@pytest.mark.parametrize("mutation", ["missing", "extra", "duplicate", "order"])
def test_prediction_alignment_errors_are_invalid(mutation) -> None:
    document = _cert_doc(15)
    predictions = document["candidate_predictions"]
    if mutation == "missing":
        predictions.pop()
    elif mutation == "extra":
        extra = copy.deepcopy(predictions[0])
        extra["row_id"] = "r99999"
        predictions.append(extra)
    elif mutation == "duplicate":
        predictions[1]["row_id"] = predictions[0]["row_id"]
    else:
        predictions[0], predictions[1] = predictions[1], predictions[0]
    _assert_invalid(document)


def test_duplicate_reference_row_ids_fail_closed() -> None:
    document = _cert_doc(15)
    document["rows"][1]["row_id"] = document["rows"][0]["row_id"]
    result = _evaluate(document, b=16)
    assert result["verdict"] != "PASS"
    assert result["certification_eligible"] is False
    assert result["gating_valid"] is False


def test_duplicate_reference_row_id_is_invalid() -> None:
    document = _cert_doc(15)
    document["rows"][1]["row_id"] = document["rows"][0]["row_id"]
    _assert_invalid(document)


def test_inconsistent_cluster_assignment_is_invalid() -> None:
    document = _cert_doc(15)
    document["rows"][1]["cluster_id"] = document["rows"][0]["cluster_id"]
    document["rows"][1]["cluster_kind"] = "writer"
    _assert_invalid(document)


def _test_schema_rejects(mutator, document=None) -> None:
    target = _cert_doc(15) if document is None else document
    mutator(target)
    with pytest.raises(gate.PolicySchemaError):
        _evaluate(target, b=8)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda document: document.__setitem__("unexpected", True),
        lambda document: document["baseline"].__setitem__("unexpected", True),
        lambda document: document["candidate"].__setitem__("unexpected", True),
        lambda document: document["rows"][0].__setitem__("unexpected", True),
        lambda document: document["baseline_predictions"][0].__setitem__("unexpected", True),
        lambda document: document["candidate_predictions"][0].__setitem__("unexpected", True),
    ],
)
def test_unknown_keys_are_schema_errors(mutator) -> None:
    _test_schema_rejects(mutator)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda document: document.pop("baseline"),
        lambda document: document["baseline"].pop("owner_approved"),
        lambda document: document["candidate"].pop("run_protocol_id"),
        lambda document: document["rows"][0].pop("raw_ref"),
        lambda document: document["baseline_predictions"][0].pop("eval_hyp"),
    ],
)
def test_missing_keys_are_schema_errors(mutator) -> None:
    _test_schema_rejects(mutator)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda document: document.__setitem__("domain", "audio"),
        lambda document: document.__setitem__("cohort_role", "locked_test"),
        lambda document: document.__setitem__("schema_version", "qalam-policy-evaluation/2"),
        lambda document: document["rows"][0].__setitem__("cluster_kind", "line"),
        lambda document: document["baseline"].__setitem__("owner_approved", 1),
        lambda document: document.__setitem__("rows", {}),
        lambda document: document.__setitem__("baseline", []),
        lambda document: document.__setitem__("candidate_predictions", {}),
        lambda document: document["rows"][0].__setitem__("raw_ref", None),
        lambda document: document["baseline"].__setitem__("baseline_id", "   "),
    ],
)
def test_wrong_types_and_enums_are_schema_errors(mutator) -> None:
    _test_schema_rejects(mutator)


@pytest.mark.parametrize(
    "bad_hash",
    [
        "A" * 64,
        "a" * 63,
        "g" * 64,
        "0" * 64,
        "ab" * 32,
        "",
        None,
        123,
    ],
)
def test_malformed_and_placeholder_hashes_are_schema_errors(bad_hash) -> None:
    _test_schema_rejects(
        lambda document: document.__setitem__("dataset_manifest_sha256", bad_hash)
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("approved_at", "2026-01-01T00:00:00"),
        ("expires_at", "2026-12-31T00:00:00"),
        ("approved_at", "not-a-timestamp"),
    ],
)
def test_naive_or_malformed_baseline_timestamps_are_schema_errors(field, value) -> None:
    _test_schema_rejects(
        lambda document: document["baseline"].__setitem__(field, value)
    )


def test_naive_as_of_is_an_argument_error() -> None:
    with pytest.raises(gate.PolicyArgumentError):
        gate.evaluate_document(
            _cert_doc(1),
            as_of=datetime(2026, 12, 7),
            bootstrap_replicates=8,
        )


@pytest.mark.parametrize("bad_value", [0, -1, 1.5, True, None, "10"])
def test_bad_bootstrap_counts_are_argument_errors(bad_value) -> None:
    with pytest.raises(gate.PolicyArgumentError):
        gate.evaluate_document(
            _cert_doc(1),
            as_of=AS_OF,
            bootstrap_replicates=bad_value,
        )


def test_newspaper_rows_require_publication_id() -> None:
    document = _cert_doc(15, domain="newspaper")
    _test_schema_rejects(
        lambda inner: inner["rows"][0].__setitem__("publication_id", None),
        document,
    )


def test_whitespace_publication_id_is_a_schema_error() -> None:
    _test_schema_rejects(
        lambda document: document["rows"][0].__setitem__("publication_id", "   ")
    )


def test_bootstrap_matches_pcg64_specification_exactly() -> None:
    base_edits = {index: index % 4 for index in range(15)}
    cand_edits = {index: (index * 2 + 1) % 7 for index in range(15)}
    document = _cert_doc(15, base_edits=base_edits, cand_edits=cand_edits)
    replicates = 257
    first = _evaluate(document, b=replicates)
    second = _evaluate(copy.deepcopy(document), b=replicates)
    assert first["bootstrap"] == second["bootstrap"]

    clusters = first["per_cluster"]
    cluster_count = len(clusters)
    refs = np.array([cluster["reference_codepoints"] for cluster in clusters], dtype=np.int64)
    base_counts = np.array([cluster["baseline"]["edits"] for cluster in clusters], dtype=np.int64)
    cand_counts = np.array([cluster["candidate"]["edits"] for cluster in clusters], dtype=np.int64)
    base_cer = np.array(
        [float(_frac(cluster["baseline"]["cer"])) for cluster in clusters], dtype=np.float64
    )
    cand_cer = np.array(
        [float(_frac(cluster["candidate"]["cer"])) for cluster in clusters], dtype=np.float64
    )
    rng = np.random.Generator(np.random.PCG64(gate.BOOTSTRAP_SEED))
    drawn = rng.integers(
        0, cluster_count, size=(replicates, cluster_count), endpoint=False
    )
    counts = np.zeros((replicates, cluster_count), dtype=np.int64)
    np.add.at(counts, (np.arange(replicates)[:, None], drawn), 1)
    macro = 100.0 * (counts @ cand_cer - counts @ base_cer) / cluster_count
    micro = 100.0 * (
        (counts @ cand_counts) - (counts @ base_counts)
    ) / (counts @ refs)
    macro_order = np.argsort(macro, kind="stable")
    micro_order = np.argsort(micro, kind="stable")
    q025 = (replicates - 1) // 40
    q975 = 39 * (replicates - 1) // 40
    assert first["bootstrap"]["order_indices"] == {"q025": q025, "q975": q975}

    def macro_exact(row) -> Fraction:
        total = Fraction(0, 1)
        for index, cluster in enumerate(clusters):
            delta = _frac(cluster["candidate"]["cer"]) - _frac(cluster["baseline"]["cer"])
            total += int(row[index]) * delta
        return Fraction(100, 1) * total / cluster_count

    def micro_exact(row) -> Fraction:
        edit_delta = 0
        reference_total = 0
        for index, cluster in enumerate(clusters):
            edit_delta += int(row[index]) * (
                int(cluster["candidate"]["edits"]) - int(cluster["baseline"]["edits"])
            )
            reference_total += int(row[index]) * int(cluster["reference_codepoints"])
        return Fraction(100 * edit_delta, reference_total)

    macro_payload = first["bootstrap"]["macro_delta_pp"]
    micro_payload = first["bootstrap"]["micro_delta_pp"]
    assert _frac(macro_payload["q025"]) == macro_exact(counts[macro_order[q025]])
    assert _frac(macro_payload["q975"]) == macro_exact(counts[macro_order[q975]])
    assert _frac(micro_payload["q025"]) == micro_exact(counts[micro_order[q025]])
    assert _frac(micro_payload["q975"]) == micro_exact(counts[micro_order[q975]])
    assert macro_payload["q025"]["float"] == pytest.approx(float(macro[macro_order[q025]]))
    assert macro_payload["q975"]["float"] == pytest.approx(float(macro[macro_order[q975]]))
    assert micro_payload["q025"]["float"] == pytest.approx(float(micro[micro_order[q025]]))
    assert micro_payload["q975"]["float"] == pytest.approx(float(micro[micro_order[q975]]))
    assert first["bootstrap"]["seed"] == gate.BOOTSTRAP_SEED


def test_bootstrap_uses_pinned_pcg64_seed() -> None:
    assert gate.BOOTSTRAP_SEED == 20261207
    result = _evaluate(_cert_doc(15, cand_edits={index: index for index in range(15)}), b=64)
    drawn = np.random.Generator(np.random.PCG64(20261207)).integers(
        0, 15, size=(64, 15), endpoint=False
    )
    alternative = np.random.Generator(np.random.PCG64(20261208)).integers(
        0, 15, size=(64, 15), endpoint=False
    )
    assert not np.array_equal(drawn, alternative)
    expected = _bootstrap_orders(result["per_cluster"], drawn)
    assert _bootstrap_orders(result["per_cluster"], alternative) != expected
    assert result["bootstrap"]["order_indices"] == expected["indices"]


def _bootstrap_orders(clusters, drawn) -> dict:
    cluster_count = len(clusters)
    refs = np.array([c["reference_codepoints"] for c in clusters], dtype=np.int64)
    base_counts = np.array([c["baseline"]["edits"] for c in clusters], dtype=np.int64)
    cand_counts = np.array([c["candidate"]["edits"] for c in clusters], dtype=np.int64)
    base_cer = np.array([float(_frac(c["baseline"]["cer"])) for c in clusters])
    cand_cer = np.array([float(_frac(c["candidate"]["cer"])) for c in clusters])
    replicates = drawn.shape[0]
    counts = np.zeros((replicates, cluster_count), dtype=np.int64)
    np.add.at(counts, (np.arange(replicates)[:, None], drawn), 1)
    macro = 100.0 * (counts @ cand_cer - counts @ base_cer) / cluster_count
    micro = 100.0 * ((counts @ cand_counts) - (counts @ base_counts)) / (counts @ refs)
    return {
        "indices": {
            "q025": int((replicates - 1) // 40),
            "q975": int(39 * (replicates - 1) // 40),
        },
        "macro": [macro[i] for i in np.argsort(macro, kind="stable")],
        "micro": [micro[i] for i in np.argsort(micro, kind="stable")],
    }


def test_bootstrap_is_permutation_invariant() -> None:
    base_edits = {index: (index % 3) + 2 for index in range(15)}
    cand_edits = {index: (index * 3) % 5 + 1 for index in range(15)}
    document = _cert_doc(15, base_edits=base_edits, cand_edits=cand_edits)
    first = _evaluate(document, b=200)
    permuted = copy.deepcopy(document)
    triples = list(
        zip(
            permuted["rows"],
            permuted["baseline_predictions"],
            permuted["candidate_predictions"],
            strict=True,
        )
    )
    random.Random(17).shuffle(triples)
    permuted["rows"] = [triple[0] for triple in triples]
    permuted["baseline_predictions"] = [triple[1] for triple in triples]
    permuted["candidate_predictions"] = [triple[2] for triple in triples]
    second = _evaluate(permuted, b=200)
    assert first == second


def test_bootstrap_cannot_rescue_a_point_gate_failure() -> None:
    clusters = []
    for index in range(14):
        clusters.append(_one_cluster(f"c{index:02d}", "ا" * 100, 50, 0))
    clusters.append(_one_cluster("c14", "ا" * 100, 0, 3))
    result = _evaluate(_make_document(clusters), b=1000)
    assert result["bootstrap"]["macro_delta_pp"]["q975"]["float"] < 0
    assert result["bootstrap"]["micro_delta_pp"]["q975"]["float"] < 0
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is False
    assert result["gates"]["corpus_micro_regression_1pp"]["pass"] is True
    assert result["gates"]["equal_cluster_macro_regression_1pp"]["pass"] is True
    assert result["certification_eligible"] is True
    assert result["verdict"] == "FAIL"


def test_certification_target_is_q975_minus_three_pp_for_both_metrics() -> None:
    document = _cert_doc(
        15,
        base_edits={index: 50 for index in range(15)},
        cand_edits={index: 45 for index in range(15)},
    )
    result = _evaluate(document, b=500)
    target = result["certification_target"]
    assert target["authorized"] is False
    assert target["not_retention"] is True
    assert target["macro_meets"] is True
    assert target["micro_meets"] is True
    assert target["both_meet"] is True
    assert result["bootstrap"]["macro_delta_pp"]["q975"]["float"] <= -3.0
    assert result["bootstrap"]["micro_delta_pp"]["q975"]["float"] <= -3.0
    assert result["verdict"] == "PASS"


def test_all_report_verdicts_serialize_finitely() -> None:
    reports = [
        _evaluate(_cert_doc(15), b=8),
        _evaluate(_cert_doc(15, cand_edits={0: 3}), b=8),
        _evaluate(_cert_doc(15, cohort_role="diagnostic_dev"), b=8),
        _evaluate(_cert_doc(15, owner_approved=False), b=8),
        _evaluate(_cert_doc(15, evidence_origin="historical_journal"), b=8),
    ]
    for report in reports:
        _assert_finite(report)
        json.dumps(report, allow_nan=False)


def _three_domains() -> list[dict]:
    return [
        _cert_doc(15, domain="print"),
        _cert_doc(15, domain="handwriting"),
        _cert_doc(15, domain="newspaper"),
    ]


def test_unified_all_domains_pass() -> None:
    result = gate.evaluate_domains(_three_domains(), as_of=AS_OF, bootstrap_replicates=32)
    assert result["verdict"] == "PASS"
    assert result["gating_valid"] is True
    assert result["certification_eligible"] is True
    assert result["domain_verdicts"] == {
        "print": "PASS",
        "handwriting": "PASS",
        "newspaper": "PASS",
    }
    assert result["missing_domains"] == []
    assert result["domains"]["print"]["verdict"] == "PASS"
    assert "metrics" not in result


def test_one_failing_domain_blocks_unified_pass() -> None:
    documents = _three_domains()
    documents[0] = _cert_doc(15, domain="print", cand_edits={0: 3})
    result = gate.evaluate_domains(documents, as_of=AS_OF, bootstrap_replicates=16)
    assert result["domain_verdicts"]["print"] == "FAIL"
    assert result["verdict"] == "FAIL"
    assert result["verdict"] != "PASS"
    assert result["domains"]["print"]["gates"]["worst_cluster_regression_2pp"]["pass"] is False


def test_missing_newspaper_blocks_unified() -> None:
    result = gate.evaluate_domains(
        _three_domains()[:2], as_of=AS_OF, bootstrap_replicates=16
    )
    assert result["verdict"] == "BLOCKED_MISSING_DOMAIN_BASELINE"
    assert result["missing_domains"] == ["newspaper"]
    assert result["domains"]["newspaper"] is None
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False
    assert any("missing domain: newspaper" in reason for reason in result["failure_reasons"])


def test_empty_unified_input_blocks_all_domains() -> None:
    result = gate.evaluate_domains([], as_of=AS_OF, bootstrap_replicates=4)
    assert result["verdict"] == "BLOCKED_MISSING_DOMAIN_BASELINE"
    assert result["missing_domains"] == ["print", "handwriting", "newspaper"]
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False


def test_blocked_domain_blocks_unified() -> None:
    documents = _three_domains()
    documents[2] = _cert_doc(15, domain="newspaper", owner_approved=False)
    result = gate.evaluate_domains(documents, as_of=AS_OF, bootstrap_replicates=16)
    assert result["verdict"] == "BLOCKED_UNAPPROVED_BASELINE"
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False


def test_diagnostic_domain_blocks_unified_pass() -> None:
    documents = _three_domains()
    documents[1] = _cert_doc(15, domain="handwriting", cohort_role="diagnostic_dev")
    result = gate.evaluate_domains(documents, as_of=AS_OF, bootstrap_replicates=16)
    assert result["domain_verdicts"]["handwriting"] == "DIAGNOSTIC_ONLY"
    assert result["verdict"] == "FAIL"
    assert result["verdict"] != "PASS"
    assert result["gating_valid"] is False
    assert result["certification_eligible"] is False


def test_duplicate_domain_is_a_schema_error() -> None:
    documents = [_cert_doc(15, domain="print"), _cert_doc(15, domain="print")]
    with pytest.raises(gate.PolicySchemaError):
        gate.evaluate_domains(documents, as_of=AS_OF, bootstrap_replicates=8)


def test_evaluate_domains_argument_validation() -> None:
    with pytest.raises(gate.PolicyArgumentError):
        gate.evaluate_domains([], as_of=datetime(2026, 12, 7), bootstrap_replicates=8)
    with pytest.raises(gate.PolicyArgumentError):
        gate.evaluate_domains([], as_of=AS_OF, bootstrap_replicates=0)


def test_newspaper_publication_view_is_pooled_separately() -> None:
    clusters = []
    for index in range(15):
        publication = "pub-a" if index < 2 else "pub-b"
        candidate_edits = 2 if index == 0 else 0
        clusters.append(
            _one_cluster(
                f"c{index:02d}",
                "ا" * 100,
                0,
                candidate_edits,
                publication=publication,
            )
        )
    document = _make_document(clusters, domain="newspaper")
    result = _evaluate(document, b=32)
    assert len(result["publications"]) == 2
    publication = result["publications"][0]
    assert publication["publication_id"] == "pub-a"
    assert publication["reference_codepoints"] == 200
    assert publication["candidate"]["edits"] == 2
    assert _frac(publication["delta_pp"]) == Fraction(1, 1)
    assert result["metrics"]["worst_publication"]["publication_id"] == "pub-a"
    assert result["gates"]["worst_publication_regression_2pp"]["pass"] is True
    assert result["gates"]["worst_cluster_regression_2pp"]["pass"] is True
    assert result["verdict"] == "PASS"


def test_cli_pass_writes_sorted_finite_json(tmp_path) -> None:
    code, output = _run_cli(tmp_path, [_cert_doc(15)])
    assert code == 0
    text = output.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.startswith('{\n  "')
    payload = json.loads(text)
    assert list(payload) == sorted(payload)
    assert payload["verdict"] == "PASS"
    assert "NaN" not in text
    assert "Infinity" not in text
    assert not list(tmp_path.glob(f".{output.name}.*.tmp"))


def test_cli_fail_and_diagnostic_exit_zero(tmp_path) -> None:
    fail_code, fail_output = _run_cli(
        tmp_path, [_cert_doc(15, cand_edits={0: 3})], output_name="fail.json"
    )
    assert fail_code == 0
    assert json.loads(fail_output.read_text(encoding="utf-8"))["verdict"] == "FAIL"

    diagnostic_code, diagnostic_output = _run_cli(
        tmp_path,
        [_cert_doc(15, cohort_role="diagnostic_dev")],
        output_name="diagnostic.json",
    )
    assert diagnostic_code == 0
    assert json.loads(
        diagnostic_output.read_text(encoding="utf-8")
    )["verdict"] == "DIAGNOSTIC_ONLY"


def test_cli_invalid_and_blocked_exit_three(tmp_path) -> None:
    invalid_code, invalid_output = _run_cli(
        tmp_path,
        [_cert_doc(15, evidence_origin="historical_journal")],
        output_name="invalid.json",
    )
    assert invalid_code == 3
    assert json.loads(invalid_output.read_text(encoding="utf-8"))["verdict"] == "INVALID"

    blocked_code, blocked_output = _run_cli(
        tmp_path,
        [_cert_doc(15, owner_approved=False)],
        output_name="blocked.json",
    )
    assert blocked_code == 3
    assert json.loads(
        blocked_output.read_text(encoding="utf-8")
    )["verdict"] == "BLOCKED_UNAPPROVED_BASELINE"


def test_cli_refuses_to_overwrite_output(tmp_path) -> None:
    input_path = _write_json(tmp_path / "input.json", _cert_doc(15))
    output = tmp_path / "out.json"
    output.write_text("DO NOT TOUCH", encoding="utf-8")
    code = gate.main([
        "--input", str(input_path),
        "--output", str(output),
        "--as-of", AS_OF_ISO,
        "--bootstrap-replicates", "10000",
    ])
    assert code == 2
    assert output.read_text(encoding="utf-8") == "DO NOT TOUCH"


def test_cli_link_race_refuses_overwrite(tmp_path, monkeypatch) -> None:
    input_path = _write_json(tmp_path / "input.json", _cert_doc(15))
    output = tmp_path / "out.json"
    real_exists = Path.exists

    def racing_exists(self, *args, **kwargs):
        if self == output:
            return False
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", racing_exists)
    monkeypatch.setattr(
        gate.os, "link", lambda source, target: _late_link(source, target, output)
    )
    code = gate.main([
        "--input", str(input_path),
        "--output", str(output),
        "--as-of", AS_OF_ISO,
        "--bootstrap-replicates", "10000",
    ])
    assert code == 2
    assert output.read_text(encoding="utf-8") == "RACED"


def _late_link(source, target, output: Path) -> None:
    output.write_text("RACED", encoding="utf-8")
    raise FileExistsError(17, "File exists", str(target))


def test_cli_missing_output_parent_exits_two(tmp_path) -> None:
    input_path = _write_json(tmp_path / "input.json", _cert_doc(15))
    output = tmp_path / "missing" / "out.json"
    code = gate.main([
        "--input", str(input_path),
        "--output", str(output),
        "--as-of", AS_OF_ISO,
        "--bootstrap-replicates", "10000",
    ])
    assert code == 2
    assert not output.exists()


def test_cli_unknown_argument_exits_two(tmp_path) -> None:
    input_path = _write_json(tmp_path / "input.json", _cert_doc(15))
    output = tmp_path / "out.json"
    code = gate.main([
        "--input", str(input_path),
        "--output", str(output),
        "--as-of", AS_OF_ISO,
        "--bogus", "value",
    ])
    assert code == 2
    assert not output.exists()

    abbreviated = gate.main([
        "--inp", str(input_path),
        "--output", str(output),
        "--as-of", AS_OF_ISO,
    ])
    assert abbreviated == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        # the pre-registered production bootstrap is exactly B=10000, not a minimum
        {"replicates": "9999"},
        {"replicates": "10001"},
        {"replicates": "0"},
        {"as_of": "2026-12-07T00:00:00"},
    ],
)
def test_cli_bad_arguments_exit_two(tmp_path, kwargs) -> None:
    code, output = _run_cli(tmp_path, [_cert_doc(15)], **kwargs)
    assert code == 2
    assert not output.exists()


def test_cli_rejects_invalid_json_duplicate_keys_and_nan(tmp_path) -> None:
    output = tmp_path / "out.json"
    for index, text in enumerate([
        "{",
        '{"schema_version": "first", "schema_version": "second"}',
        '{"schema_version": NaN}',
    ]):
        input_path = tmp_path / f"bad{index}.json"
        input_path.write_text(text, encoding="utf-8")
        code = gate.main([
            "--input", str(input_path),
            "--output", str(output),
            "--as-of", AS_OF_ISO,
            "--bootstrap-replicates", "10000",
        ])
        assert code == 2
        assert not output.exists()


def test_cli_unified_repeated_inputs(tmp_path) -> None:
    code, output = _run_cli(tmp_path, _three_domains())
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["domain_verdicts"] == {
        "print": "PASS",
        "handwriting": "PASS",
        "newspaper": "PASS",
    }
    assert payload["missing_domains"] == []


def test_cli_missing_newspaper_exits_three(tmp_path) -> None:
    code, output = _run_cli(
        tmp_path, _three_domains()[:2], output_name="blocked.json"
    )
    assert code == 3
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["verdict"] == "BLOCKED_MISSING_DOMAIN_BASELINE"
    assert payload["missing_domains"] == ["newspaper"]


def test_cli_duplicate_domain_exits_two(tmp_path) -> None:
    documents = [_cert_doc(15, domain="print"), _cert_doc(15, domain="print")]
    code, output = _run_cli(tmp_path, documents)
    assert code == 2
    assert not output.exists()


def test_cli_as_of_offset_is_normalized_to_utc(tmp_path) -> None:
    code, output = _run_cli(
        tmp_path, [_cert_doc(15)], as_of="2026-12-07T05:00:00+05:00"
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["as_of"] == AS_OF_ISO


def test_cli_help_returns_zero() -> None:
    assert gate.main(["--help"]) == 0


def test_cli_preserves_unicode_in_json(tmp_path) -> None:
    document = _cert_doc(15)
    document["candidate"]["candidate_id"] = "امیدوار-الف"
    code, output = _run_cli(tmp_path, [document])
    assert code == 0
    text = output.read_text(encoding="utf-8")
    assert "امیدوار-الف" in text
    assert "\\u" not in text
