"""Synthetic tests for scripts/qalam_clean_room_preflight.py.

Every registry, run card, manifest and asset file used here is generated under a
pytest temporary directory.  No test reads data/, logs/, a real asset, a locked
test, the network, or a production runner.
"""

from __future__ import annotations

import builtins
import copy
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "qalam_clean_room_preflight.py"
SPEC = importlib.util.spec_from_file_location("qalam_clean_room_preflight", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
preflight_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight_module)

preflight = preflight_module.preflight
main = preflight_module.main

AS_OF = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
APPROVED_AT = "2026-12-01T00:00:00Z"
EXPIRES_AT = "2027-12-01T00:00:00Z"
GENERATED_AT = "2026-12-01T00:00:00Z"
ADDED_AT = "2026-11-01T00:00:00Z"
REVIEWED_AT = "2026-12-01T00:00:00Z"
ALLOWLIST_VERSION = "cleanroom-allowlist-2026-12-07"
_MISSING = object()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash(label: str) -> str:
    return _sha(("synthetic:" + label).encode("utf-8"))


def _dump(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _license(license_id: str, **overrides: object) -> dict:
    value = {
        "license_id": license_id,
        "evidence_refs": ["sha256:" + _hash("license-evidence:" + license_id)],
        "rights": {
            "commercial_use": True,
            "redistribution": True,
            "training_use": True,
            "derivative_works": True,
        },
        "prohibitions": {
            "noncommercial": False,
            "no_derivatives": False,
            "share_alike": False,
        },
        "attribution_text": None,
        "usage_scope": None,
        "notice_ref": None,
        "pd_jurisdiction": None,
        "pd_basis": None,
    }
    if license_id in {"CC-BY-4.0", "ODC-By-1.0"}:
        value["attribution_text"] = "Synthetic attribution notice"
    if license_id == "OFL-1.1":
        value["usage_scope"] = "render_only"
        value["notice_ref"] = "notices/OFL-1.1.txt"
    if license_id == "PD-DOCUMENTED":
        value["pd_jurisdiction"] = "US"
        value["pd_basis"] = "synthetic pre-1929 publication"
    value.update(overrides)
    return value


def _approval(asset_ids: tuple[str, ...]) -> dict:
    return {
        "status": "approved",
        "approved_by": "synthetic-owner",
        "approved_at": APPROVED_AT,
        "expires_at": EXPIRES_AT,
        "scope": {"asset_ids": list(asset_ids)},
    }


def _provenance(**overrides: object) -> dict:
    value = {
        "parents": [],
        "ancestors": [],
        "source_collection_id": "cleanroom-synthetic-collection",
        "collection_id": None,
        "split": None,
        "transcript_ref": None,
        "label_origin": None,
        "source_chain": None,
        "generator": None,
        "text_source_asset_ids": None,
        "font_asset_ids": None,
        "shaping_renderer_asset_id": None,
        "code_asset_ids": None,
        "init_type": None,
        "training_data_ancestry": None,
        "lm_source_ids": None,
        "augmentation_source_ids": None,
        "independent_provenance": None,
        "inherits_utrnet_vocabulary": None,
        "sample_ids": None,
        "image_sha256s": None,
        "cluster_ids": None,
        "source_doc_ids": None,
    }
    value.update(overrides)
    return value


def _attestations() -> dict:
    return {
        "no_restricted_outputs": True,
        "no_restricted_logits": True,
        "no_restricted_pseudo_labels": True,
        "no_error_driven_curation": True,
        "no_locked_test_reads": True,
    }


def _make_asset(
    root: Path,
    asset_id: str,
    asset_class: str,
    intended_use: str,
    *,
    license_id: str = "CC0-1.0",
    **provenance: object,
) -> dict:
    relative = f"assets/{asset_id}.bin"
    content = f"synthetic asset bytes: {asset_id}\n".encode()
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {
        "asset_id": asset_id,
        "asset_class": asset_class,
        "intended_use": intended_use,
        "canonical_source": {
            "source_id": f"source-{asset_id}",
            "uri": f"https://example.invalid/synthetic/{asset_id}",
            "snapshot_sha256": _hash("snapshot:" + asset_id),
            "source_collection_id": "cleanroom-synthetic-collection",
            "retrieved_utc": ADDED_AT,
        },
        "local": {"path": relative, "sha256": _sha(content)},
        "license": _license(license_id),
        "provenance": _provenance(**provenance),
        "negative_attestations": _attestations(),
        "owner_approval": _approval((asset_id,)),
        "status": "approved",
        "added_utc": ADDED_AT,
        "last_reviewed_utc": REVIEWED_AT,
    }


def _make_fixture(tmp_path: Path) -> dict:
    root = tmp_path / "cleanroom-root"
    root.mkdir()
    data = _make_asset(
        root,
        "asset-data",
        "real_labeled_image_transcript",
        "training_data",
        collection_id="collection-train-a",
        split="train",
        transcript_ref="transcripts/train-a.txt",
        label_origin="human",
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
        sample_ids=["train-sample-a"],
        image_sha256s=[_hash("train-image-a")],
        cluster_ids=["train-cluster-a"],
        source_doc_ids=["train-doc-a"],
    )
    dev = _make_asset(
        root,
        "asset-dev",
        "real_labeled_image_transcript",
        "training_data",
        collection_id="collection-dev-a",
        split="dev",
        transcript_ref="transcripts/dev-a.txt",
        label_origin="published",
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
        sample_ids=["dev-sample-a"],
        image_sha256s=[_hash("dev-image-a")],
        cluster_ids=["dev-cluster-a"],
        source_doc_ids=["dev-doc-a"],
    )
    font = _make_asset(
        root,
        "asset-font",
        "rendering_font",
        "rendering",
        license_id="OFL-1.1",
    )
    code = _make_asset(
        root,
        "asset-code",
        "training_or_preprocessing_code",
        "training_code",
        license_id="Apache-2.0",
    )
    init = _make_asset(
        root,
        "asset-init",
        "pretrained_backbone_or_initialization",
        "initialization",
        license_id="Apache-2.0",
        init_type="random",
    )
    tokenizer = _make_asset(
        root,
        "asset-tokenizer",
        "tokenizer_charset",
        "tokenization",
        license_id="Apache-2.0",
        source_chain=["asset-code"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    renderer = _make_asset(
        root,
        "asset-renderer",
        "shaping_renderer",
        "preprocessing",
        license_id="Apache-2.0",
        source_chain=["asset-code"],
        independent_provenance=True,
    )
    lm = _make_asset(
        root,
        "asset-lm",
        "lm_corpus_or_lexicon",
        "language_modeling",
        license_id="CDLA-Permissive-2.0",
        lm_source_ids=["asset-data"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    background = _make_asset(
        root,
        "asset-bg",
        "background_or_augmentation",
        "augmentation",
        augmentation_source_ids=["asset-data"],
    )
    synthetic = _make_asset(
        root,
        "asset-synth",
        "synthetic_text",
        "training_data",
        source_chain=["asset-lm", "asset-font", "asset-renderer", "asset-code"],
        generator="synthetic-generator-v1",
        text_source_asset_ids=["asset-lm"],
        font_asset_ids=["asset-font"],
        shaping_renderer_asset_id="asset-renderer",
        code_asset_ids=["asset-code"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    assets = [
        data,
        dev,
        font,
        code,
        init,
        tokenizer,
        renderer,
        lm,
        background,
        synthetic,
    ]
    manifest = {
        "manifest_id": "devval-synthetic-a",
        "asset_id": "asset-dev",
        "split": "dev",
        "sha256": _hash("manifest:devval-synthetic-a"),
        "approval": _approval(("asset-dev",)),
        "sample_ids": ["dev-sample-a"],
        "image_sha256s": [_hash("dev-image-a")],
        "cluster_ids": ["dev-cluster-a"],
        "source_doc_ids": ["dev-doc-a"],
    }
    registry = {
        "schema_version": "qalam-clean-room-registry/1",
        "registry_id": "registry-synthetic-a",
        "generated_utc": GENERATED_AT,
        "allowlist_version": ALLOWLIST_VERSION,
        "target_license": "Apache-2.0",
        "assets": assets,
        "denylist": [],
        "approved_dev_val_manifests": [manifest],
        "locked_test_collections": [],
    }
    run_card = {
        "card_id": "card-synthetic-a",
        "candidate_name": "clean-room-candidate-ocr-a",
        "registry_sha256": _hash("pending-registry-digest"),
        "allowlist_version": ALLOWLIST_VERSION,
        "asset_ids": [
            "asset-data",
            "asset-font",
            "asset-lm",
            "asset-bg",
            "asset-synth",
            "asset-tokenizer",
            "asset-renderer",
        ],
        "code_asset_ids": ["asset-code"],
        "init_asset_id": "asset-init",
        "retention_policy_sha256": _hash("retention-policy"),
        "tail_policy_sha256": _hash("tail-policy"),
        "training_card_id": "training-card-synthetic-a",
        "owner_signoff": {
            "status": "approved",
            "approved_by": "synthetic-owner",
            "approved_at": APPROVED_AT,
            "expires_at": EXPIRES_AT,
            "scope": {
                "registry_sha256": _hash("pending-registry-digest"),
                "card_id": "card-synthetic-a",
                "asset_ids": [
                    "asset-data",
                    "asset-font",
                    "asset-lm",
                    "asset-bg",
                    "asset-synth",
                    "asset-tokenizer",
                    "asset-renderer",
                    "asset-code",
                    "asset-init",
                ],
            },
        },
        "training_authorized": True,
    }
    return {
        "root": root,
        "registry": registry,
        "run_card": run_card,
        "as_of": AS_OF,
        "tmp_path": tmp_path,
    }


def _prepare(
    fixture: dict,
    registry: dict | None,
    run_card: dict | None,
    sync: bool,
) -> tuple[dict, dict, str, str]:
    registry_value = copy.deepcopy(fixture["registry"] if registry is None else registry)
    card_value = copy.deepcopy(fixture["run_card"] if run_card is None else run_card)
    registry_digest = _sha(_dump(registry_value))
    if sync and isinstance(card_value, dict):
        card_value["registry_sha256"] = registry_digest
        signoff = card_value.get("owner_signoff")
        if isinstance(signoff, dict):
            scope = signoff.get("scope")
            if isinstance(scope, dict):
                scope["registry_sha256"] = registry_digest
    return registry_value, card_value, registry_digest, _sha(_dump(card_value))


def _call(
    fixture: dict,
    registry: dict | None = None,
    run_card: dict | None = None,
    *,
    as_of: object = _MISSING,
    sync: bool = True,
    root: Path | None = None,
    registry_sha256: str | None = None,
    run_card_sha256: str | None = None,
    environ: dict | None = None,
) -> tuple[dict, str, str]:
    registry_value, card_value, registry_digest, card_digest = _prepare(
        fixture, registry, run_card, sync
    )
    result = preflight(
        registry_value,
        card_value,
        registry_sha256=registry_digest if registry_sha256 is None else registry_sha256,
        run_card_sha256=card_digest if run_card_sha256 is None else run_card_sha256,
        root=fixture["root"] if root is None else root,
        as_of=fixture["as_of"] if as_of is _MISSING else as_of,
        environ={} if environ is None else environ,
    )
    return result, registry_digest, card_digest


def _write_pair(
    fixture: dict,
    registry: dict | None = None,
    run_card: dict | None = None,
    *,
    sync: bool = True,
) -> tuple[Path, Path, str, str]:
    registry_value, card_value, registry_digest, card_digest = _prepare(
        fixture, registry, run_card, sync
    )
    registry_path = fixture["tmp_path"] / "registry.json"
    run_card_path = fixture["tmp_path"] / "run-card.json"
    registry_path.write_bytes(_dump(registry_value))
    run_card_path.write_bytes(_dump(card_value))
    return registry_path, run_card_path, registry_digest, card_digest


def _asset(registry: dict, asset_id: str) -> dict:
    for asset in registry["assets"]:
        if asset["asset_id"] == asset_id:
            return asset
    raise AssertionError(f"missing fixture asset {asset_id}")


def _manifest(registry: dict) -> dict:
    return registry["approved_dev_val_manifests"][0]


def _assert_allowed(result: dict) -> None:
    assert result["decision"] == "allow", result["reason_codes"]
    assert result["training_allowed"] is True
    assert result["reason_codes"] == []


def _assert_denied(result: dict, *codes: str) -> None:
    assert result["decision"] == "deny"
    assert result["training_allowed"] is False
    assert "internal_validation_error" not in result["reason_codes"]
    for code in codes:
        assert code in result["reason_codes"], (code, result["reason_codes"])


def test_valid_synthetic_fixture_is_allowed(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result, registry_digest, card_digest = _call(fixture)
    _assert_allowed(result)
    assert result["registry_sha256"] == registry_digest
    assert result["run_card_sha256"] == card_digest
    assert (
        result["asset_sha256"]["asset-data"]
        == _asset(fixture["registry"], "asset-data")["local"]["sha256"]
    )
    assert "asset-dev" in result["asset_sha256"]


@pytest.mark.parametrize(
    ("asset_id", "license_id"),
    [
        ("asset-lm", "CC0-1.0"),
        ("asset-lm", "CC-BY-4.0"),
        ("asset-lm", "ODC-By-1.0"),
        ("asset-lm", "CDLA-Permissive-2.0"),
        ("asset-lm", "PD-DOCUMENTED"),
        ("asset-font", "OFL-1.1"),
        ("asset-font", "Apache-2.0"),
        ("asset-code", "Apache-2.0"),
        ("asset-code", "MIT"),
        ("asset-code", "BSD-2-Clause"),
        ("asset-code", "BSD-3-Clause"),
    ],
)
def test_every_allowed_license_family(tmp_path: Path, asset_id: str, license_id: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, asset_id)["license"] = _license(license_id)
    result, _, _ = _call(fixture, registry=registry)
    _assert_allowed(result)


@pytest.mark.parametrize(
    ("asset_id", "license_id"),
    [
        ("asset-lm", "CC-BY-SA-4.0"),
        ("asset-lm", "CC-BY-NC-4.0"),
        ("asset-lm", "CC-BY-ND-4.0"),
        ("asset-lm", "ODbL-1.0"),
        ("asset-lm", "GPL-3.0"),
        ("asset-lm", "MPL-2.0"),
        ("asset-lm", "UNVERIFIED"),
        ("asset-lm", "PD"),
        ("asset-font", "GPL-3.0"),
        ("asset-font", "UNVERIFIED"),
        ("asset-code", "GPL-3.0"),
        ("asset-code", "MPL-2.0"),
        ("asset-code", "UNVERIFIED"),
    ],
)
def test_denied_license_matrix(tmp_path: Path, asset_id: str, license_id: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, asset_id)["license"] = _license(license_id)
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "license_not_allowlisted")


@pytest.mark.parametrize(
    ("license_id", "overrides", "code"),
    [
        ("CC-BY-4.0", {"attribution_text": None}, "license_attribution_required"),
        ("ODC-By-1.0", {"attribution_text": "   "}, "license_attribution_required"),
        ("OFL-1.1", {"usage_scope": None}, "license_usage_scope_required"),
        ("OFL-1.1", {"notice_ref": None}, "license_notice_ref_required"),
        ("OFL-1.1", {"notice_ref": ""}, "license_notice_ref_required"),
        ("PD-DOCUMENTED", {"pd_jurisdiction": None}, "license_pd_jurisdiction_required"),
        ("PD-DOCUMENTED", {"pd_basis": None}, "license_pd_basis_required"),
        (
            "PD-DOCUMENTED",
            {"evidence_refs": []},
            "license_pd_evidence_required",
        ),
    ],
)
def test_missing_license_obligations(
    tmp_path: Path, license_id: str, overrides: dict, code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    asset_id = "asset-font" if license_id == "OFL-1.1" else "asset-lm"
    _asset(registry, asset_id)["license"] = _license(license_id, **overrides)
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


@pytest.mark.parametrize(
    "right",
    ["commercial_use", "redistribution", "training_use", "derivative_works"],
)
def test_every_positive_right_is_required(tmp_path: Path, right: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    license_value = _asset(registry, "asset-lm")["license"]
    license_value["rights"][right] = False
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "license_right_missing")


@pytest.mark.parametrize("prohibition", ["noncommercial", "no_derivatives", "share_alike"])
def test_every_prohibition_must_be_false(tmp_path: Path, prohibition: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    license_value = _asset(registry, "asset-lm")["license"]
    license_value["prohibitions"][prohibition] = True
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "license_prohibition_present")


@pytest.mark.parametrize(
    ("evidence", "code"),
    [
        ([], "license_evidence_missing"),
        (["not-a-hashed-evidence-ref"], "license_evidence_invalid"),
        (["sha256:" + "0" * 64], "license_evidence_placeholder"),
        (["sha256:" + "A" * 64], "license_evidence_invalid"),
        (["sha256:" + "a" * 63], "license_evidence_invalid"),
    ],
)
def test_evidence_must_be_nonempty_and_hashed(tmp_path: Path, evidence: list, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-lm")["license"]["evidence_refs"] = evidence
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


@pytest.mark.parametrize("attestation", sorted(_attestations()))
def test_every_mandatory_attestation_false(tmp_path: Path, attestation: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["negative_attestations"][attestation] = False
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "attestation_false")


@pytest.mark.parametrize("attestation", sorted(_attestations()))
def test_every_mandatory_attestation_missing(tmp_path: Path, attestation: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    del _asset(registry, "asset-data")["negative_attestations"][attestation]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "attestation_missing")


@pytest.mark.parametrize(
    ("status", "code"),
    [("pending", "asset_approval_pending"), ("revoked", "asset_approval_revoked")],
)
def test_asset_owner_approval_status(tmp_path: Path, status: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["status"] = status
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


@pytest.mark.parametrize(
    ("status", "code"), [("pending", "asset_status_pending"), ("revoked", "asset_status_revoked")]
)
def test_asset_status_must_be_approved(tmp_path: Path, status: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["status"] = status
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_asset_owner_approval_expired(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["expires_at"] = "2026-12-07T11:59:59Z"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_approval_expired")


def test_asset_owner_approval_expires_exactly_at_as_of(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["expires_at"] = "2026-12-07T12:00:00Z"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_approval_expired")


def test_asset_owner_approval_not_yet_valid(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["approved_at"] = "2026-12-08T00:00:00Z"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_approval_not_yet_valid")


def test_asset_owner_approval_scope_mismatch(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["scope"]["asset_ids"] = ["asset-other"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_approval_scope_mismatch")


@pytest.mark.parametrize(
    ("status", "code"), [("pending", "signoff_pending"), ("revoked", "signoff_revoked")]
)
def test_run_card_signoff_status(tmp_path: Path, status: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["owner_signoff"]["status"] = status
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, code)


def test_run_card_signoff_expired(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["owner_signoff"]["expires_at"] = "2026-12-06T00:00:00Z"
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "signoff_expired")


def test_run_card_signoff_not_yet_valid(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["owner_signoff"]["approved_at"] = "2026-12-08T00:00:00Z"
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "signoff_not_yet_valid")


@pytest.mark.parametrize("field", ["registry_sha256", "card_id"])
def test_run_card_signoff_scope_mismatch(tmp_path: Path, field: str) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["owner_signoff"]["scope"][field] = (
        "0" * 64 if field == "registry_sha256" else "card-other"
    )
    result, _, _ = _call(fixture, run_card=run_card, sync=False)
    _assert_denied(result, "signoff_scope_mismatch")


def test_manifest_approval_pending(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _manifest(registry)["approval"]["status"] = "pending"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "manifest_approval_pending")


def test_manifest_approval_expired(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _manifest(registry)["approval"]["expires_at"] = "2026-12-01T00:00:00Z"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "manifest_approval_expired")


def test_naive_as_of_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result, _, _ = _call(fixture, as_of=datetime(2026, 12, 7, 12, 0, tzinfo=None))
    _assert_denied(result, "as_of_naive")


def test_non_datetime_as_of_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result, _, _ = _call(fixture, as_of="2026-12-07T12:00:00Z")
    _assert_denied(result, "as_of_invalid")


def test_naive_registry_generated_time(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["generated_utc"] = "2026-12-01T00:00:00"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "registry_generated_utc_naive")


def test_naive_asset_approval_time(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["approved_at"] = "2026-12-01T00:00:00"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_approval_approved_at_naive")


def test_naive_signoff_time(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["owner_signoff"]["approved_at"] = "2026-12-01T00:00:00"
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "signoff_approved_at_naive")


def test_naive_manifest_time(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _manifest(registry)["approval"]["approved_at"] = "2026-12-01T00:00:00"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "manifest_approval_approved_at_naive")


def test_naive_expiry_time(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["owner_approval"]["expires_at"] = "2027-12-01T00:00:00"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_approval_expires_at_naive")


def test_invalid_timestamp_string(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["generated_utc"] = "not-a-time"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "registry_generated_utc_invalid")


def test_asset_review_before_added(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["last_reviewed_utc"] = "2026-10-01T00:00:00Z"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "asset_review_before_added")


def test_future_registry_time(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["generated_utc"] = "2026-12-09T00:00:00Z"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "registry_generated_in_future")


@pytest.mark.parametrize(
    ("bad_hash", "code"),
    [
        ("0" * 64, "registry_sha256_placeholder"),
        ("A" * 64, "registry_sha256_invalid"),
        ("abc123", "registry_sha256_invalid"),
    ],
)
def test_registry_digest_argument_is_strict(tmp_path: Path, bad_hash: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    result, _, _ = _call(fixture, registry_sha256=bad_hash)
    _assert_denied(result, code)


def test_run_card_digest_argument_is_strict(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result, _, _ = _call(fixture, run_card_sha256="not-a-hash")
    _assert_denied(result, "run_card_sha256_invalid")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("local", "0" * 64, "local_sha256_placeholder"),
        ("local", "XYZ", "local_sha256_invalid"),
        ("snapshot", "0" * 64, "snapshot_sha256_placeholder"),
        ("snapshot", "abc", "snapshot_sha256_invalid"),
    ],
)
def test_asset_hashes_must_be_real(tmp_path: Path, field: str, value: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    asset = _asset(registry, "asset-data")
    if field == "local":
        asset["local"]["sha256"] = value
    else:
        asset["canonical_source"]["snapshot_sha256"] = value
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_tampered_local_hash_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    path = fixture["root"] / "assets" / "asset-data.bin"
    path.write_bytes(b"tampered after registry creation")
    result, _, _ = _call(fixture)
    _assert_denied(result, "local_hash_mismatch")


@pytest.mark.parametrize(
    ("field", "code"),
    [
        ("retention_policy_sha256", "retention_policy_sha256_invalid"),
        ("tail_policy_sha256", "tail_policy_sha256_placeholder"),
    ],
)
def test_policy_hashes_are_validated(tmp_path: Path, field: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card[field] = "0" * 64 if field == "tail_policy_sha256" else "bad"
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, code)


def test_run_card_registry_digest_mismatch(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["registry_sha256"] = _hash("some-other-registry")
    result, _, _ = _call(fixture, run_card=run_card, sync=False)
    _assert_denied(result, "run_card_registry_sha256_mismatch")


def test_manifest_digest_must_be_real(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _manifest(registry)["sha256"] = "0" * 64
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "devval_manifest_sha256_placeholder")


@pytest.mark.parametrize(
    ("where", "code"),
    [
        ("registry", "registry_unknown_field"),
        ("asset", "asset_unknown_field"),
        ("canonical", "canonical_source_unknown_field"),
        ("local", "local_unknown_field"),
        ("license", "license_unknown_field"),
        ("rights", "license_rights_unknown_field"),
        ("provenance", "provenance_unknown_field"),
        ("attestations", "attestations_unknown_field"),
        ("approval", "asset_approval_unknown_field"),
        ("approval_scope", "asset_approval_scope_unknown_field"),
        ("manifest", "devval_manifest_unknown_field"),
        ("run_card", "run_card_unknown_field"),
        ("signoff", "signoff_unknown_field"),
        ("signoff_scope", "signoff_scope_unknown_field"),
    ],
)
def test_unknown_fields_are_rejected(tmp_path: Path, where: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    run_card = copy.deepcopy(fixture["run_card"])
    asset = _asset(registry, "asset-data")
    if where == "registry":
        registry["surprise"] = True
    elif where == "asset":
        asset["surprise"] = True
    elif where == "canonical":
        asset["canonical_source"]["surprise"] = True
    elif where == "local":
        asset["local"]["surprise"] = True
    elif where == "license":
        asset["license"]["surprise"] = True
    elif where == "rights":
        asset["license"]["rights"]["surprise"] = True
    elif where == "provenance":
        asset["provenance"]["surprise"] = True
    elif where == "attestations":
        asset["negative_attestations"]["surprise"] = True
    elif where == "approval":
        asset["owner_approval"]["surprise"] = True
    elif where == "approval_scope":
        asset["owner_approval"]["scope"]["surprise"] = True
    elif where == "manifest":
        _manifest(registry)["surprise"] = True
    elif where == "run_card":
        run_card["surprise"] = True
    elif where == "signoff":
        run_card["owner_signoff"]["surprise"] = True
    else:
        run_card["owner_signoff"]["scope"]["surprise"] = True
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_denied(result, code)


def test_registry_missing_key_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    del registry["locked_test_collections"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "registry_missing_field")


def test_run_card_missing_key_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    del run_card["card_id"]
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "run_card_missing_field")


def _add_lineage_chain(fixture: dict, registry: dict, token: str, length: int = 4) -> str:
    previous: str | None = None
    top = ""
    for index in range(length):
        overrides: dict = (
            {"parents": [previous], "independent_provenance": True}
            if previous
            else {"independent_provenance": True}
        )
        asset = _make_asset(
            fixture["root"],
            f"asset-chain-{index}",
            "training_or_preprocessing_code",
            "training_code",
            license_id="Apache-2.0",
            **overrides,
        )
        if index == 0:
            asset["canonical_source"]["source_id"] = token
        registry["assets"].append(asset)
        previous = asset["asset_id"]
        top = asset["asset_id"]
    return top


@pytest.mark.parametrize("token", ["utrnet", "qalam-pro", "w48", "wikisource-cc-by-sa", "unb"])
def test_deep_transitive_taint(tmp_path: Path, token: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    run_card = copy.deepcopy(fixture["run_card"])
    top = _add_lineage_chain(fixture, registry, token, length=4)
    run_card["code_asset_ids"].append(top)
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    assert result["decision"] == "deny"
    assert result["training_allowed"] is False
    assert "internal_validation_error" not in result["reason_codes"]
    assert (
        "lineage_tainted" in result["reason_codes"]
        or "locked_source_metadata" in result["reason_codes"]
    )


def test_dangling_parent_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-code")["provenance"]["parents"] = ["ghost-parent"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_dangling")


def test_dangling_ancestor_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["provenance"]["ancestors"] = ["ghost-ancestor"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_dangling")


def test_two_node_cycle_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    first = _make_asset(
        fixture["root"],
        "asset-cycle-a",
        "training_or_preprocessing_code",
        "training_code",
        license_id="Apache-2.0",
        parents=["asset-cycle-b"],
    )
    second = _make_asset(
        fixture["root"],
        "asset-cycle-b",
        "training_or_preprocessing_code",
        "training_code",
        license_id="Apache-2.0",
        parents=["asset-cycle-a"],
    )
    registry["assets"].extend([first, second])
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_cycle")


def test_three_node_cycle_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    first = _make_asset(
        fixture["root"],
        "asset-cycle-x",
        "training_or_preprocessing_code",
        "training_code",
        license_id="Apache-2.0",
        parents=["asset-cycle-y"],
    )
    second = _make_asset(
        fixture["root"],
        "asset-cycle-y",
        "training_or_preprocessing_code",
        "training_code",
        license_id="Apache-2.0",
        parents=["asset-cycle-z"],
    )
    third = _make_asset(
        fixture["root"],
        "asset-cycle-z",
        "training_or_preprocessing_code",
        "training_code",
        license_id="Apache-2.0",
        parents=["asset-cycle-x"],
    )
    registry["assets"].extend([first, second, third])
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_cycle")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("source_id", "unb-original-scan", "locked_source_metadata"),
        ("source_collection_id", "UTRSet", "locked_source_metadata"),
        ("uri", "https://example.invalid/ref400/page.jpg", "locked_source_metadata"),
        ("registry_deny", "custom-restricted-source", "lineage_tainted"),
        (
            "registry_locked",
            "locked-collection-custom",
            "locked_source_metadata",
        ),
    ],
)
def test_locked_and_denied_sources_are_rejected(
    tmp_path: Path, field: str, value: str, code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    asset = _asset(registry, "asset-data")
    if field == "registry_deny":
        registry["denylist"].append(value)
        asset["canonical_source"]["source_id"] = value
    elif field == "registry_locked":
        registry["locked_test_collections"].append(value)
        asset["canonical_source"]["source_collection_id"] = value
    else:
        asset["canonical_source"][field] = value
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_locked_provenance_collection_is_rejected(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["provenance"]["source_collection_id"] = "nust"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "locked_source_metadata")


def test_locked_parent_in_ancestry_is_rejected(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["provenance"]["parents"] = ["unb-original"]
    result, _, _ = _call(fixture, registry=registry)
    assert result["decision"] == "deny"
    assert "lineage_tainted" in result["reason_codes"]
    assert "internal_validation_error" not in result["reason_codes"]


def test_local_traversal_is_rejected_without_opening(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["local"]["path"] = "../outside.bin"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "local_path_traversal")


def test_absolute_local_path_is_rejected(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["local"]["path"] = str(tmp_path / "outside.bin")
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "local_path_traversal")


def test_missing_local_file_is_rejected(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["local"]["path"] = "assets/not-there.bin"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "local_file_missing")


def test_backslash_local_path_is_rejected(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-data")["local"]["path"] = "assets\\asset-data.bin"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "local_path_invalid")


def test_root_outside_directory_is_rejected(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    root_file = tmp_path / "not-a-directory"
    root_file.write_bytes(b"x")
    result, _, _ = _call(fixture, root=root_file)
    _assert_denied(result, "root_not_directory")


def _spy_open(monkeypatch: pytest.MonkeyPatch, target: Path) -> list[str]:
    opened: list[str] = []
    real_open = builtins.open

    def spy(file: object, *args: object, **kwargs: object):
        try:
            path = Path(file).resolve()
        except (OSError, TypeError, ValueError):
            path = None
        if path is not None:
            opened.append(str(path))
        if path == target.resolve():
            raise AssertionError(f"locked target was opened: {target}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    return opened


def test_locked_directory_is_rejected_without_reading_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    secret_bytes = b"synthetic locked target must not be read"
    secret = fixture["root"] / "locked" / "secret.bin"
    secret.parent.mkdir()
    secret.write_bytes(secret_bytes)
    registry = copy.deepcopy(fixture["registry"])
    asset = _asset(registry, "asset-data")
    asset["local"]["path"] = "locked/secret.bin"
    asset["local"]["sha256"] = _sha(secret_bytes)
    opened = _spy_open(monkeypatch, secret)
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "local_path_locked")
    assert str(secret.resolve()) not in opened


def test_symlink_to_locked_is_rejected_without_reading_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    secret_bytes = b"synthetic symlink locked target must not be read"
    secret = fixture["root"] / "locked" / "secret.bin"
    secret.parent.mkdir()
    secret.write_bytes(secret_bytes)
    link = fixture["root"] / "assets" / "link-to-locked.bin"
    link.symlink_to(secret)
    registry = copy.deepcopy(fixture["registry"])
    asset = _asset(registry, "asset-data")
    asset["local"]["path"] = "assets/link-to-locked.bin"
    asset["local"]["sha256"] = _sha(secret_bytes)
    opened = _spy_open(monkeypatch, secret)
    result, _, _ = _call(fixture, registry=registry)
    assert result["decision"] == "deny"
    assert "internal_validation_error" not in result["reason_codes"]
    assert (
        "local_path_locked" in result["reason_codes"]
        or "local_path_symlink" in result["reason_codes"]
    )
    assert str(secret.resolve()) not in opened


def test_symlink_escape_is_rejected_without_reading_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    outside_bytes = b"synthetic outside target must not be read"
    outside = tmp_path / "outside-root.bin"
    outside.write_bytes(outside_bytes)
    link = fixture["root"] / "assets" / "escape.bin"
    link.symlink_to(outside)
    registry = copy.deepcopy(fixture["registry"])
    asset = _asset(registry, "asset-data")
    asset["local"]["path"] = "assets/escape.bin"
    asset["local"]["sha256"] = _sha(outside_bytes)
    opened = _spy_open(monkeypatch, outside)
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "local_path_escape")
    assert str(outside.resolve()) not in opened


def test_locked_root_is_rejected_without_reading_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    locked_root = tmp_path / "locked" / "cleanroom-root"
    target = locked_root / "assets" / "asset-data.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"synthetic locked root target must not be read")
    opened = _spy_open(monkeypatch, target)
    result, _, _ = _call(fixture, root=locked_root)
    _assert_denied(result, "root_locked")
    assert str(target.resolve()) not in opened


@pytest.mark.parametrize("linked_component", ["root", "parent"])
def test_symlinked_root_to_locked_is_rejected_without_reading_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    linked_component: str,
) -> None:
    fixture = _make_fixture(tmp_path)
    locked_root = tmp_path / "locked" / "cleanroom-root"
    target = locked_root / "assets" / "asset-data.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"synthetic linked root target must not be read")
    if linked_component == "root":
        supplied_root = tmp_path / "cleanroom-root-link"
        supplied_root.symlink_to(locked_root, target_is_directory=True)
    else:
        alias = tmp_path / "cleanroom-parent-link"
        alias.symlink_to(tmp_path / "locked", target_is_directory=True)
        supplied_root = alias / "cleanroom-root"
    opened = _spy_open(monkeypatch, target)
    result, _, _ = _call(fixture, root=supplied_root)
    _assert_denied(result, "root_symlink", "root_locked")
    assert str(target.resolve()) not in opened


@pytest.mark.parametrize(
    ("dimension", "code"),
    [
        ("asset_id", "devval_overlap_asset_id"),
        ("sample_id", "devval_overlap_sample_id"),
        ("image_sha256", "devval_overlap_image_sha256"),
        ("cluster_id", "devval_overlap_cluster_id"),
        ("source_doc_id", "devval_overlap_source_doc_id"),
    ],
)
def test_each_dev_val_overlap_dimension(tmp_path: Path, dimension: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    manifest = _manifest(registry)
    if dimension == "asset_id":
        _asset(registry, "asset-data")["provenance"]["split"] = "dev"
        manifest["asset_id"] = "asset-data"
        manifest["approval"]["scope"]["asset_ids"] = ["asset-data"]
    elif dimension == "sample_id":
        manifest["sample_ids"] = ["train-sample-a"]
    elif dimension == "image_sha256":
        manifest["image_sha256s"] = [_hash("train-image-a")]
    elif dimension == "cluster_id":
        manifest["cluster_ids"] = ["train-cluster-a"]
    else:
        manifest["source_doc_ids"] = ["train-doc-a"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_missing_dev_val_manifest_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["approved_dev_val_manifests"] = []
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "devval_manifest_missing")


def test_unapproved_dev_val_manifest_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _manifest(registry)["approval"]["status"] = "pending"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "manifest_approval_pending")


def test_dev_val_manifest_missing_asset(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _manifest(registry)["asset_id"] = "ghost-dev-asset"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "devval_asset_missing")


def test_dev_val_manifest_wrong_asset_class(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    manifest = _manifest(registry)
    manifest["asset_id"] = "asset-code"
    manifest["approval"]["scope"]["asset_ids"] = ["asset-code"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "devval_asset_class")


def test_dev_val_manifest_split_mismatch(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-dev")["provenance"]["split"] = "train"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "devval_split_mismatch")


def test_dev_val_manifest_asset_not_approved(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-dev")["status"] = "pending"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "devval_asset_not_approved")


@pytest.mark.parametrize(
    ("asset_id", "field", "value", "code"),
    [
        (
            "asset-data",
            "transcript_ref",
            None,
            "class_link_missing",
        ),
        ("asset-data", "split", None, "class_link_missing"),
        ("asset-data", "label_origin", "machine", "provenance_field_invalid"),
        ("asset-synth", "font_asset_ids", None, "class_link_missing"),
        ("asset-synth", "text_source_asset_ids", None, "class_link_missing"),
        ("asset-synth", "shaping_renderer_asset_id", None, "class_link_missing"),
        ("asset-synth", "code_asset_ids", None, "class_link_missing"),
        ("asset-synth", "generator", None, "class_link_missing"),
        ("asset-lm", "lm_source_ids", None, "class_link_missing"),
        ("asset-bg", "augmentation_source_ids", None, "class_link_missing"),
        ("asset-tokenizer", "source_chain", None, "class_link_missing"),
        ("asset-renderer", "source_chain", None, "class_link_missing"),
    ],
)
def test_class_specific_links_are_required(
    tmp_path: Path,
    asset_id: str,
    field: str,
    value: object,
    code: str,
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, asset_id)["provenance"][field] = value
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_synthetic_font_link_must_be_a_font(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-synth")["provenance"]["font_asset_ids"] = ["asset-code"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "class_link_wrong_class")


def test_synthetic_source_chain_must_not_include_initialization(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    synthetic = _asset(registry, "asset-synth")["provenance"]
    # The initialization is otherwise valid (random, no training ancestry); only
    # its class is forbidden as a synthetic source-chain entry.
    synthetic["source_chain"].append("asset-init")
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "class_link_wrong_class")
    assert result["reason_codes"] == ["class_link_wrong_class"], result["reason_codes"]


def test_tokenizer_must_not_inherit_utrnet_vocabulary(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-tokenizer")["provenance"]["inherits_utrnet_vocabulary"] = True
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "class_link_inherited_vocabulary")


@pytest.mark.parametrize("asset_id", ["asset-tokenizer", "asset-renderer"])
def test_charset_and_renderer_need_independent_provenance(tmp_path: Path, asset_id: str) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, asset_id)["provenance"]["independent_provenance"] = False
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "class_link_independence")


def test_trained_init_requires_complete_ancestry(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-init")["provenance"]["init_type"] = "trained"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "class_link_missing")


def test_trained_init_with_linked_ancestry_is_allowed(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-init")["provenance"]["init_type"] = "trained"
    _asset(registry, "asset-init")["provenance"]["training_data_ancestry"] = ["asset-data"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_allowed(result)


def _text_source_registry(
    fixture: dict,
    *,
    prompt_text_sources: list | None = None,
    synth_text_sources: list | None = None,
    lm_sources: list | None = None,
) -> dict:
    registry = copy.deepcopy(fixture["registry"])
    prompt = _make_asset(
        fixture["root"],
        "asset-prompt",
        "synthetic_text",
        "training_data",
        source_chain=["asset-lm", "asset-font", "asset-renderer", "asset-code"],
        generator="synthetic-prompt-generator-v1",
        text_source_asset_ids=(
            ["asset-lm"] if prompt_text_sources is None else list(prompt_text_sources)
        ),
        font_asset_ids=["asset-font"],
        shaping_renderer_asset_id="asset-renderer",
        code_asset_ids=["asset-code"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    registry["assets"].append(prompt)
    if synth_text_sources is not None:
        _asset(registry, "asset-synth")["provenance"]["text_source_asset_ids"] = list(
            synth_text_sources
        )
    if lm_sources is not None:
        _asset(registry, "asset-lm")["provenance"]["lm_source_ids"] = list(lm_sources)
    return registry


def _text_source_run_card(fixture: dict) -> dict:
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["asset_ids"].append("asset-prompt")
    return run_card


def _traversing_lm_registry(registry: dict, first_sources: list) -> None:
    _asset(registry, "asset-lm")["provenance"]["lm_source_ids"] = first_sources


def test_valid_synthetic_lm_and_init_sources_are_allowed(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _text_source_registry(fixture)
    run_card = _text_source_run_card(fixture)
    init = _asset(registry, "asset-init")["provenance"]
    init["init_type"] = "trained"
    init["training_data_ancestry"] = ["asset-data", "asset-synth"]
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_allowed(result)


def test_lm_from_synthetic_text_is_allowed(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _text_source_registry(
        fixture, prompt_text_sources=["asset-data"], lm_sources=["asset-prompt"]
    )
    synthetic = _asset(registry, "asset-synth")["provenance"]
    synthetic["text_source_asset_ids"] = ["asset-prompt"]
    synthetic["source_chain"] = ["asset-prompt", "asset-data"]
    prompt = _asset(registry, "asset-prompt")["provenance"]
    prompt["source_chain"] = ["asset-font", "asset-renderer", "asset-code"]
    prompt["text_source_asset_ids"] = ["asset-data"]
    run_card = _text_source_run_card(fixture)
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_allowed(result)
    # The mirror direction is allowed too: the LM trains on the synthetic,
    # and the synthetic's text comes from real data.
    mirror = copy.deepcopy(fixture["registry"])
    _asset(mirror, "asset-lm")["provenance"]["lm_source_ids"] = ["asset-synth"]
    synthetic = _asset(mirror, "asset-synth")["provenance"]
    synthetic["text_source_asset_ids"] = ["asset-data"]
    synthetic["source_chain"] = ["asset-data"]
    mirror_result, _, _ = _call(fixture, registry=mirror)
    _assert_allowed(mirror_result)


@pytest.mark.parametrize("first_sources", [["asset-lm"], ["asset-lm", "asset-data"]])
def test_lm_sourcing_another_lm_is_denied(tmp_path: Path, first_sources: list) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _text_source_registry(fixture, synth_text_sources=["asset-prompt"])
    _traversing_lm_registry(registry, first_sources)
    run_card = _text_source_run_card(fixture)
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_denied(result, "class_link_wrong_class", "lineage_cycle")
    # The parent LM is reachable through the synthetic text it sources.
    _assert_denied(result, "class_link_lm_recursive")


def _two_lm_registry(fixture: dict, *, lm2_route: str | None) -> dict:
    """Reviewer reproduction: lm1 sources a prompt that may source lm2 again.

    ``lm1 -> asset-prompt`` and ``asset-prompt -> lm2`` both pass the direct
    source-class checks, so only the closure sees the LM path.  ``lm2_route``
    selects the one prompt ref carrying that edge: ``"text"`` adds it to
    ``text_source_asset_ids``, ``"source_chain"`` adds it to ``source_chain``,
    and ``None`` keeps the prompt on real data.  ``lm2`` stays on real data and
    nothing points back at ``lm1``, so the lineage is acyclic.
    """
    assert lm2_route in {None, "text", "source_chain"}
    registry = _text_source_registry(fixture)
    lm2 = _make_asset(
        fixture["root"],
        "asset-lm-2",
        "lm_corpus_or_lexicon",
        "language_modeling",
        license_id="CDLA-Permissive-2.0",
        lm_source_ids=["asset-data"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    registry["assets"].append(lm2)
    _asset(registry, "asset-lm")["provenance"]["lm_source_ids"] = ["asset-prompt"]
    prompt = _asset(registry, "asset-prompt")["provenance"]
    # Exactly one prompt ref carries the lm2 edge; the closed control links none.
    prompt["text_source_asset_ids"] = ["asset-data"]
    prompt["source_chain"] = ["asset-data"]
    if lm2_route == "text":
        prompt["text_source_asset_ids"] = ["asset-data", "asset-lm-2"]
    elif lm2_route == "source_chain":
        prompt["source_chain"] = ["asset-data", "asset-lm-2"]
    # The sentinel synthetic is unrelated to the two-LM route; keep it on real data.
    _point_sentinel_synthetic_at_real_data(registry)
    return registry


def _point_sentinel_synthetic_at_real_data(registry: dict) -> None:
    """Keep the sentinel synthetic out of every LM branch of a test lineage."""
    synthetic = _asset(registry, "asset-synth")["provenance"]
    synthetic["text_source_asset_ids"] = ["asset-data"]
    synthetic["source_chain"] = ["asset-data"]


def _extended_run_card(fixture: dict, extra_assets: list) -> dict:
    """Approve extra assets in the run card and in the owner signoff scope."""
    run_card = _text_source_run_card(fixture)
    run_card["asset_ids"].extend(extra_assets)
    run_card["owner_signoff"]["scope"]["asset_ids"].extend(extra_assets)
    return run_card


@pytest.mark.parametrize("lm2_route", ["text", "source_chain"])
def test_acyclic_two_lm_path_through_synthetic_text_is_denied(
    tmp_path: Path, lm2_route: str
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _two_lm_registry(fixture, lm2_route=lm2_route)
    # Isolation guard: lm2 is reachable through exactly one prompt ref, never
    # through the unrelated sentinel synthetic.
    prompt = _asset(registry, "asset-prompt")["provenance"]
    sentinel = _asset(registry, "asset-synth")["provenance"]
    assert "asset-lm-2" not in sentinel["source_chain"]
    if lm2_route == "source_chain":
        assert "asset-lm-2" not in prompt["text_source_asset_ids"]
        assert "asset-lm-2" in prompt["source_chain"]
    else:
        assert "asset-lm-2" in prompt["text_source_asset_ids"]
        assert "asset-lm-2" not in prompt["source_chain"]
    run_card = _extended_run_card(fixture, ["asset-lm-2"])
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_denied(result, "class_link_lm_recursive")
    # Both LM-adjacent refs pass the direct class checks and the lineage is
    # acyclic, so nothing else may explain the denial.
    for code in ("class_link_wrong_class", "class_link_dangling", "lineage_cycle"):
        assert code not in result["reason_codes"], (code, result["reason_codes"])
    # Closing the same two-LM structure leaves a real-data-only allowed card.
    closed = _two_lm_registry(fixture, lm2_route=None)
    closed_result, _, _ = _call(fixture, registry=closed, run_card=run_card)
    _assert_allowed(closed_result)


def _deeper_synthetic_chain_registry(fixture: dict, final_text_sources: list) -> dict:
    """LM -> prompt -> synth2 -> prompt2 -> (final_text_sources)."""
    registry = _text_source_registry(
        fixture, prompt_text_sources=["asset-synth-2"], lm_sources=["asset-prompt"]
    )
    chain = ["asset-font", "asset-renderer", "asset-code"]
    synth2 = _make_asset(
        fixture["root"],
        "asset-synth-2",
        "synthetic_text",
        "training_data",
        source_chain=["asset-prompt-2", *chain],
        generator="synthetic-second-stage-generator-v1",
        text_source_asset_ids=["asset-prompt-2"],
        font_asset_ids=["asset-font"],
        shaping_renderer_asset_id="asset-renderer",
        code_asset_ids=["asset-code"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    prompt2 = _make_asset(
        fixture["root"],
        "asset-prompt-2",
        "synthetic_text",
        "training_data",
        source_chain=list(chain),
        generator="synthetic-third-stage-generator-v1",
        text_source_asset_ids=list(final_text_sources),
        font_asset_ids=["asset-font"],
        shaping_renderer_asset_id="asset-renderer",
        code_asset_ids=["asset-code"],
        independent_provenance=True,
        inherits_utrnet_vocabulary=False,
    )
    registry["assets"].extend([synth2, prompt2])
    # The LM trains on the prompt, and each synthetic holds its own text chain:
    # prompt -> synth2 -> prompt2 -> real data.
    sentinel = _asset(registry, "asset-synth")["provenance"]
    sentinel["text_source_asset_ids"] = ["asset-prompt"]
    sentinel["source_chain"] = ["asset-prompt", *chain]
    prompt = _asset(registry, "asset-prompt")["provenance"]
    prompt["text_source_asset_ids"] = ["asset-synth-2"]
    prompt["source_chain"] = ["asset-synth-2", *chain]
    return registry


def test_lm_through_deeper_synthetic_text_to_real_data_is_allowed(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _deeper_synthetic_chain_registry(fixture, ["asset-data"])
    run_card = _extended_run_card(fixture, ["asset-synth-2", "asset-prompt-2"])
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_allowed(result)
    # Every direct check passes on the real fixture, and the closure is quiet.
    infos = {
        asset["asset_id"]: {
            "class": asset["asset_class"],
            "provenance": asset["provenance"],
        }
        for asset in registry["assets"]
    }
    reaches = preflight_module._lm_sources_reach_lm
    assert reaches(["asset-prompt"], infos) is False
    assert reaches(["asset-data"], infos) is False
    # Inject the only missing edge: the deepest prompt is itself written by an
    # LM.  The path LM -> prompt -> synth2 -> prompt2 -> LM is one synthetic hop
    # deeper than the two-LM reproduction, and acyclic, so only depth finds it.
    infos["asset-prompt-2"]["provenance"]["text_source_asset_ids"] = ["asset-data", "asset-lm"]
    assert reaches(["asset-prompt"], infos) is True
    reasons: set = set()
    preflight_module._validate_class_links(infos, reasons)
    assert reasons == {"class_link_lm_recursive"}, reasons


def test_lm_to_synthetic_chain_through_real_data_is_allowed(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-lm")["provenance"]["lm_source_ids"] = ["asset-synth"]
    # A synthetic built on the LM it trains would be its own lineage cycle.
    synthetic = _asset(registry, "asset-synth")["provenance"]
    synthetic["text_source_asset_ids"] = ["asset-data"]
    synthetic["source_chain"] = ["asset-data"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_allowed(result)
    # The closure also tolerates a source-chain LM without crashing, but keeps
    # the synthetic -> LM door ref in charge of that link.
    chain_infos = {
        "asset-lm": {"class": "lm_corpus_or_lexicon", "provenance": {}},
        "asset-synth": {
            "class": "synthetic_text",
            "provenance": {"text_source_asset_ids": ["asset-data"], "source_chain": ["asset-lm"]},
        },
        "asset-data": {"class": "real_labeled_image_transcript", "provenance": {}},
    }
    reasons: set = set()
    preflight_module._validate_class_links(chain_infos, reasons)
    assert "class_link_lm_recursive" not in reasons


def test_closure_helper_skips_unfollowable_refs_and_never_expands_rendering() -> None:
    infos = {
        "asset-flow": {
            "class": "synthetic_text",
            "provenance": {
                "text_source_asset_ids": ["asset-flow", "ghost-text"],
                "source_chain": ["ghost-chain", "asset-font", "asset-init"],
            },
        },
        "asset-cycle": {
            "class": "synthetic_text",
            "provenance": {
                "text_source_asset_ids": ["asset-cycle"],
                "source_chain": ["asset-bg", "asset-code", "asset-renderer", "asset-lm"],
            },
        },
        "asset-mixed": {
            "class": "synthetic_text",
            "provenance": {
                "text_source_asset_ids": ["ghost-text", "asset-bg"],
                "source_chain": ["asset-init", "asset-renderer"],
            },
        },
        "asset-lm": {"class": "lm_corpus_or_lexicon", "provenance": {}},
        "asset-font": {"class": "rendering_font", "provenance": {}},
        "asset-renderer": {"class": "shaping_renderer", "provenance": {}},
        "asset-code": {"class": "training_or_preprocessing_code", "provenance": {}},
        "asset-bg": {"class": "background_or_augmentation", "provenance": {}},
        "asset-init": {"class": "pretrained_backbone_or_initialization", "provenance": {}},
    }
    reaches = preflight_module._lm_sources_reach_lm
    # Missing and wrong-class recursive refs are skipped, never raised.
    assert reaches(["asset-mixed", "ghost-recursive"], infos) is False
    assert reaches([], infos) is False
    # A self cycle terminates; ``source_chain`` children are not text and the
    # entry LM ref alone cannot be followed, so no LM is reached here.
    assert reaches(["asset-flow"], infos) is False
    infos["asset-cycle"]["provenance"]["source_chain"] = ["asset-cycle", "asset-init"]
    assert reaches(["asset-cycle"], infos) is False
    # Rendering, code, background, and initialization children are not text:
    # they are never followed, so their own LM refs stay out of the closure.
    for child in ("asset-bg", "asset-code", "asset-renderer", "asset-init", "asset-font"):
        infos[child]["provenance"]["text_source_asset_ids"] = ["asset-lm"]
    assert reaches(["asset-cycle"], infos) is False
    infos["asset-mixed"]["provenance"]["text_source_asset_ids"] = ["asset-bg", "asset-mixed"]
    assert reaches(["asset-mixed"], infos) is False
    # An LM linked straight from a text source ends the walk.
    infos["asset-mixed"]["provenance"]["text_source_asset_ids"] = ["asset-lm"]
    assert reaches(["asset-mixed"], infos) is True


@pytest.mark.parametrize(
    ("command", "expect_allowed"),
    [
        ("wrong_class_on_entry", False),
        ("dangling_on_entry", False),
        ("class_link_independence", False),
        ("class_link_inherited_vocabulary", False),
        (None, True),
    ],
)
def test_lm_source_class_semantics_direct_and_negative_controls(
    tmp_path: Path,
    command: str,
    expect_allowed: bool,
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _text_source_registry(
        fixture, prompt_text_sources=["asset-data"], lm_sources=["asset-prompt"]
    )
    synthetic = _asset(registry, "asset-synth")["provenance"]
    synthetic["text_source_asset_ids"] = ["asset-prompt"]
    synthetic["source_chain"] = ["asset-prompt", "asset-data"]
    prompt = _asset(registry, "asset-prompt")["provenance"]
    prompt["source_chain"] = ["asset-font", "asset-renderer", "asset-code"]
    prompt["text_source_asset_ids"] = ["asset-data"]
    run_card = _text_source_run_card(fixture)
    infos = {
        "asset-lm": {
            "class": "lm_corpus_or_lexicon",
            "provenance": {"independent_provenance": True},
        },
        "asset-other-lm": {"class": "lm_corpus_or_lexicon", "provenance": {}},
        "asset-prompt": {
            "class": "synthetic_text",
            "provenance": {
                "independent_provenance": True,
                "inherits_utrnet_vocabulary": False,
            },
        },
        "asset-data": {
            "class": "real_labeled_image_transcript",
            "provenance": {
                "independent_provenance": True,
                "inherits_utrnet_vocabulary": False,
            },
        },
        "asset-font": {"class": "rendering_font", "provenance": {}},
        "asset-bg": {"class": "background_or_augmentation", "provenance": {}},
        "asset-code": {
            "class": "training_or_preprocessing_code",
            "provenance": {},
        },
    }
    reasons: set = set()
    preflight_module._require_class_refs(
        ["asset-data", "asset-prompt"],
        infos,
        preflight_module._LM_SOURCE_CLASSES,
        reasons,
    )
    assert reasons == set()
    for wrong in ("asset-other-lm", "asset-font", "asset-bg", "asset-code"):
        wrong_reasons: set = set()
        preflight_module._require_class_refs(
            [wrong],
            infos,
            preflight_module._LM_SOURCE_CLASSES,
            wrong_reasons,
        )
        assert wrong_reasons == {"class_link_wrong_class"}, wrong
    dangling: set = set()
    preflight_module._require_class_refs(
        ["ghost-asset"],
        infos,
        preflight_module._LM_SOURCE_CLASSES,
        dangling,
    )
    assert dangling == {"class_link_dangling"}

    lm = _asset(registry, "asset-lm")
    # Direct class check uses explicit literals; the registry keeps no LM cycle.
    lm["provenance"]["lm_source_ids"] = ["asset-data"]
    if command == "wrong_class_on_entry":
        lm["provenance"]["lm_source_ids"] = ["asset-data", "asset-bg"]
    elif command == "dangling_on_entry":
        lm["provenance"]["lm_source_ids"] = ["ghost-source"]
    elif command == "class_link_independence":
        _asset(registry, "asset-prompt")["provenance"]["independent_provenance"] = False
    elif command == "class_link_inherited_vocabulary":
        _asset(registry, "asset-prompt")["provenance"]["inherits_utrnet_vocabulary"] = True
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    if expect_allowed:
        _assert_allowed(result)
        return
    expected = {
        "wrong_class_on_entry": "class_link_wrong_class",
        "dangling_on_entry": "class_link_dangling",
    }.get(command, command)
    _assert_denied(result, expected)
    if expected == "class_link_dangling":
        assert "class_link_wrong_class" not in result["reason_codes"]


@pytest.mark.parametrize(
    ("source_id", "code"),
    [
        ("asset-lm", "class_link_wrong_class"),
        ("asset-bg", "class_link_wrong_class"),
        ("asset-code", "class_link_wrong_class"),
        ("ghost-init-source", "class_link_dangling"),
    ],
)
def test_trained_init_ancestry_must_be_cleared_data(
    tmp_path: Path, source_id: str, code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    init = _asset(registry, "asset-init")["provenance"]
    init["init_type"] = "trained"
    init["training_data_ancestry"] = ["asset-data", source_id]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_random_init_unchanged_by_ancestry_rules(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    init = _asset(registry, "asset-init")["provenance"]
    assert init["init_type"] == "random"
    init["training_data_ancestry"] = ["asset-lm"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_allowed(result)


@pytest.mark.parametrize(
    ("asset_id", "mutations", "code"),
    [
        (
            "asset-data",
            [("independent_provenance", None)],
            "class_link_independence",
        ),
        ("asset-data", [("independent_provenance", False)], "class_link_independence"),
        (
            "asset-data",
            [("inherits_utrnet_vocabulary", None)],
            "class_link_inherited_vocabulary",
        ),
        (
            "asset-data",
            [("inherits_utrnet_vocabulary", True)],
            "class_link_inherited_vocabulary",
        ),
        (
            "asset-synth",
            [("independent_provenance", None)],
            "class_link_independence",
        ),
        (
            "asset-synth",
            [("inherits_utrnet_vocabulary", None)],
            "class_link_inherited_vocabulary",
        ),
        (
            "asset-synth",
            [("inherits_utrnet_vocabulary", True)],
            "class_link_inherited_vocabulary",
        ),
        ("asset-lm", [("independent_provenance", None)], "class_link_independence"),
        (
            "asset-lm",
            [("inherits_utrnet_vocabulary", None)],
            "class_link_inherited_vocabulary",
        ),
        (
            "asset-prompt",
            [("independent_provenance", None)],
            "class_link_independence",
        ),
        (
            "asset-prompt",
            [("inherits_utrnet_vocabulary", True)],
            "class_link_inherited_vocabulary",
        ),
    ],
)
def test_text_sources_need_explicit_provenance(
    tmp_path: Path,
    asset_id: str,
    mutations: list,
    code: str,
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = _text_source_registry(fixture)
    provenance = _asset(registry, asset_id)["provenance"]
    for field, value in mutations:
        provenance[field] = value
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, code)


def test_synthetic_text_without_explicit_provenance_is_denied(
    tmp_path: Path,
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    provenance = _asset(registry, "asset-synth")["provenance"]
    provenance["independent_provenance"] = None
    provenance["inherits_utrnet_vocabulary"] = None
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "class_link_independence", "class_link_inherited_vocabulary")


def test_font_and_code_sources_do_not_need_text_provenance(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    for asset_id in ("asset-font", "asset-code", "asset-bg", "asset-init"):
        provenance = _asset(registry, asset_id)["provenance"]
        assert (
            provenance["independent_provenance"] is None
            and provenance["inherits_utrnet_vocabulary"] is None
        )
    result, _, _ = _call(fixture, registry=registry)
    _assert_allowed(result)


@pytest.mark.parametrize(
    ("asset_id", "field", "refs"),
    [
        ("asset-synth", "text_source_asset_ids", ["ghost-text"]),
        ("asset-synth", "font_asset_ids", ["ghost-font"]),
        ("asset-synth", "code_asset_ids", ["ghost-code"]),
        ("asset-synth", "source_chain", ["ghost-chain"]),
        ("asset-lm", "lm_source_ids", ["ghost-lm"]),
        ("asset-bg", "augmentation_source_ids", ["ghost-bg"]),
    ],
)
def test_dangling_class_link_is_denied_directly_and_by_graph(
    tmp_path: Path, asset_id: str, field: str, refs: list
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, asset_id)["provenance"][field] = refs
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_dangling")
    _assert_denied(result, "class_link_dangling")
    assert "class_link_wrong_class" not in result["reason_codes"], result["reason_codes"]


def test_renderer_source_chain_dangling_is_denied_by_graph_only(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    _asset(registry, "asset-renderer")["provenance"]["source_chain"] = ["ghost-renderer"]
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_dangling")
    # Renderer source chains are graph-checked, not part of the synthetic direct
    # class-link scan, so the missing ref must not also raise class_link_dangling.
    assert "class_link_dangling" not in result["reason_codes"], result["reason_codes"]


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("missing_tokenizer", "run_card_missing_tokenizer_charset"),
        ("missing_renderer", "run_card_missing_shaping_renderer"),
        ("missing_data", "run_card_missing_training_data"),
        ("missing_linked", "run_card_missing_linked_asset"),
        ("no_code", "run_card_code_asset_ids_empty"),
        ("missing_init", "run_card_init_asset_invalid"),
        ("init_wrong_class", "run_card_init_wrong_class"),
        ("code_wrong_class", "run_card_code_asset_wrong_class"),
        ("asset_wrong_class", "run_card_asset_class"),
    ],
)
def test_run_card_roles_and_links(tmp_path: Path, mutation: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    if mutation == "missing_tokenizer":
        run_card["asset_ids"].remove("asset-tokenizer")
    elif mutation == "missing_renderer":
        run_card["asset_ids"].remove("asset-renderer")
    elif mutation == "missing_data":
        run_card["asset_ids"] = ["asset-font", "asset-tokenizer", "asset-renderer"]
    elif mutation == "missing_linked":
        run_card["asset_ids"].remove("asset-lm")
    elif mutation == "no_code":
        run_card["code_asset_ids"] = []
    elif mutation == "missing_init":
        run_card["init_asset_id"] = ""
    elif mutation == "init_wrong_class":
        run_card["init_asset_id"] = "asset-data"
    elif mutation == "code_wrong_class":
        run_card["code_asset_ids"] = ["asset-data"]
    else:
        run_card["asset_ids"].append("asset-code")
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, code)


@pytest.mark.parametrize(
    ("candidate", "code"),
    [
        ("qalam-pro-candidate", "candidate_name_invalid"),
        ("clean-room-candidate-", "candidate_name_invalid"),
        ("clean-room-candidate-a", None),
    ],
)
def test_candidate_naming(tmp_path: Path, candidate: str, code: str | None) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["candidate_name"] = candidate
    result, _, _ = _call(fixture, run_card=run_card)
    if code is None:
        _assert_allowed(result)
    else:
        _assert_denied(result, code)


def test_run_card_registry_value_mismatch(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["registry_sha256"] = "0" * 64
    result, _, _ = _call(fixture, run_card=run_card, sync=False)
    _assert_denied(result, "run_card_registry_sha256_placeholder")


def test_allowlist_version_mismatch(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["allowlist_version"] = "other-allowlist"
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "allowlist_version_mismatch")


def test_duplicate_run_card_asset(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["asset_ids"].append(run_card["asset_ids"][0])
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "run_card_duplicate_asset_id")


def test_missing_run_card_asset(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["asset_ids"].append("asset-ghost")
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "run_card_asset_missing")


def test_training_not_authorized(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["training_authorized"] = False
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "training_not_authorized")


def test_empty_registry_and_template_deny_training(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result, _, _ = _call(fixture, registry={}, run_card={})
    _assert_denied(result, "registry_missing_field", "run_card_missing_field")
    assert result["training_allowed"] is False


def test_empty_asset_list_denies_training(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    run_card = copy.deepcopy(fixture["run_card"])
    registry["assets"] = []
    run_card["asset_ids"] = []
    result, _, _ = _call(fixture, registry=registry, run_card=run_card)
    _assert_denied(result, "registry_no_assets", "run_card_asset_ids_empty")


def test_wrong_registry_schema_version(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["schema_version"] = "qalam-clean-room-registry/2"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "registry_schema_version")


def test_unlisted_target_license(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["target_license"] = "Apache-2.0-NC"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "target_license_not_allowlisted")


def _clear_bypass_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("QALAM_ALLOW_UNAPPROVED", "QALAM_BYPASS_PREFLIGHT", "QALAM_FORCE"):
        monkeypatch.delenv(key, raising=False)


def _cli_args(
    registry_path: Path,
    run_card_path: Path,
    registry_digest: str,
    card_digest: str,
    root: Path,
    output: Path,
    as_of: str = "2026-12-07T12:00:00Z",
) -> list[str]:
    return [
        "--registry",
        str(registry_path),
        "--registry-sha256",
        registry_digest,
        "--run-card",
        str(run_card_path),
        "--run-card-sha256",
        card_digest,
        "--root",
        str(root),
        "--output",
        str(output),
        "--as-of",
        as_of,
    ]


def _spy_read_bytes(monkeypatch: pytest.MonkeyPatch, target: Path) -> list[str]:
    reads: list[str] = []
    target_resolved = str(target.resolve())
    real_read_bytes = Path.read_bytes
    real_open = builtins.open

    def record(file: object) -> None:
        try:
            path = str(Path(file).resolve())
        except (OSError, RuntimeError, TypeError, ValueError):
            return
        reads.append(path)
        if path == target_resolved:
            raise AssertionError(f"locked policy input was read: {target}")

    def spy_read_bytes(self: Path) -> bytes:
        record(self)
        return real_read_bytes(self)

    def spy_open(file: object, *args: object, **kwargs: object):
        record(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    monkeypatch.setattr(builtins, "open", spy_open)
    return reads


def test_cli_valid_writes_result_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    output = tmp_path / "preflight.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_allowed(payload)
    assert payload["registry_sha256"] == registry_digest
    assert payload["run_card_sha256"] == card_digest
    assert payload["asset_sha256"]["asset-data"]
    before = output.read_bytes()
    assert main(args) == 3
    assert output.read_bytes() == before


@pytest.mark.parametrize("input_name", ["registry", "run_card"])
@pytest.mark.parametrize("linked", [False, True])
def test_cli_locked_policy_input_is_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_name: str,
    linked: bool,
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    locked_dir = tmp_path / "locked" / "collection"
    locked_dir.mkdir(parents=True)
    target = locked_dir / f"{input_name}.json"
    content = _dump({"synthetic_locked_policy_input": input_name})
    target.write_bytes(content)
    if linked:
        supplied = tmp_path / f"{input_name}-link.json"
        supplied.symlink_to(target)
        expected = f"cli_{input_name}_symlink"
    else:
        supplied = target
        expected = f"cli_{input_name}_locked"
    if input_name == "registry":
        registry_path = supplied
        registry_digest = _sha(content)
    else:
        card_path = supplied
        card_digest = _sha(content)
    output = tmp_path / f"preflight-locked-{input_name}-{linked}.json"
    reads = _spy_read_bytes(monkeypatch, target)
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) == 3
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, expected)
    assert str(target.resolve()) not in reads


@pytest.mark.parametrize("argument", ["--force", "--skip-preflight", "--allow-unapproved"])
def test_cli_unknown_and_bypass_arguments_are_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argument: str
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    output = tmp_path / "preflight-denied.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    args.extend([argument, "1"])
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "cli_unknown_argument")


@pytest.mark.parametrize(
    "variable", ["QALAM_ALLOW_UNAPPROVED", "QALAM_BYPASS_PREFLIGHT", "QALAM_FORCE"]
)
def test_cli_bypass_environment_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    _clear_bypass_env(monkeypatch)
    monkeypatch.setenv(variable, "1")
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    output = tmp_path / "preflight-env.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "bypass_env_detected")


def test_preflight_bypass_environment_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result, _, _ = _call(fixture, environ={"QALAM_FORCE": "1"})
    _assert_denied(result, "bypass_env_detected")


def test_cli_verifies_registry_hash_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    registry_path.write_bytes(b"{ this is not JSON")
    output = tmp_path / "preflight-hash.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "cli_registry_hash_mismatch")
    assert "cli_json_invalid" not in payload["reason_codes"]


def test_cli_verifies_run_card_hash_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    card_path.write_bytes(b"not json")
    output = tmp_path / "preflight-card-hash.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "cli_run_card_hash_mismatch")


def test_cli_matching_hash_but_invalid_json_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, _, card_digest = _write_pair(fixture)
    malformed = b"{ not valid json"
    registry_path.write_bytes(malformed)
    registry_digest = _sha(malformed)
    output = tmp_path / "preflight-json.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "cli_json_invalid")


def test_cli_naive_as_of_is_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    output = tmp_path / "preflight-naive.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
        as_of="2026-12-07T12:00:00",
    )
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "as_of_naive")


def test_cli_output_is_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    output = tmp_path / "existing-preflight.json"
    output.write_bytes(b"sentinel, do not overwrite")
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) == 3
    assert output.read_bytes() == b"sentinel, do not overwrite"


def test_cli_empty_templates_deny_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path = tmp_path / "empty-registry.json"
    card_path = tmp_path / "empty-card.json"
    registry_path.write_text("{}", encoding="utf-8")
    card_path.write_text("{}", encoding="utf-8")
    output = tmp_path / "empty-preflight.json"
    args = _cli_args(
        registry_path,
        card_path,
        _sha(registry_path.read_bytes()),
        _sha(card_path.read_bytes()),
        fixture["root"],
        output,
    )
    assert main(args) != 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "registry_missing_field", "run_card_missing_field")
    assert payload["training_allowed"] is False


def test_cli_missing_required_argument_is_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    assert main(["--registry", str(tmp_path / "registry.json")]) == 2


def test_locked_metadata_never_reads_its_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    asset = _asset(registry, "asset-data")
    asset["canonical_source"]["source_collection_id"] = "UNB"
    target = fixture["root"] / asset["local"]["path"]
    opened = _spy_open(monkeypatch, target)
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "locked_source_metadata")
    assert str(target.resolve()) not in opened
    assert "asset-data" not in result["asset_sha256"]


def test_signoff_scope_need_not_list_assets(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    del run_card["owner_signoff"]["scope"]["asset_ids"]
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_allowed(result)


def test_signoff_scope_asset_ids_type_is_strict(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card["owner_signoff"]["scope"]["asset_ids"] = "asset-data"
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, "signoff_scope_asset_ids_invalid")


def test_tainted_registry_id_is_denied(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    registry = copy.deepcopy(fixture["registry"])
    registry["registry_id"] = "registry-UTRNet-legacy"
    result, _, _ = _call(fixture, registry=registry)
    _assert_denied(result, "lineage_tainted")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("card_id", "card-w48-legacy", "lineage_tainted"),
        ("candidate_name", "clean-room-candidate-qalam-pro", "lineage_tainted"),
        ("card_id", "card-unb", "locked_source_metadata"),
    ],
)
def test_tainted_run_card_identifiers_are_denied(
    tmp_path: Path, field: str, value: str, code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    run_card = copy.deepcopy(fixture["run_card"])
    run_card[field] = value
    if field == "card_id":
        run_card["owner_signoff"]["scope"]["card_id"] = value
    result, _, _ = _call(fixture, run_card=run_card)
    _assert_denied(result, code)


def _run_cli_bytes(
    fixture: dict,
    registry_bytes: bytes,
    card_bytes: bytes,
    output: Path,
) -> tuple[int, dict]:
    registry_path = fixture["tmp_path"] / "cli-registry.json"
    card_path = fixture["tmp_path"] / "cli-run-card.json"
    registry_path.write_bytes(registry_bytes)
    card_path.write_bytes(card_bytes)
    args = _cli_args(
        registry_path,
        card_path,
        _sha(registry_bytes),
        _sha(card_bytes),
        fixture["root"],
        output,
    )
    exit_code = main(args)
    assert output.exists()
    return exit_code, json.loads(output.read_text(encoding="utf-8"))


ORD_OPEN_BRACKET = b"["
ORD_CLOSE_BRACKET = b"]"

NON_OBJECT_PAYLOADS = [
    (b"[]", "empty-array"),
    (b'"synthetic-string"', "string"),
    (b"null", "null"),
    (b"42", "number"),
    (b"true", "boolean"),
]


@pytest.mark.parametrize("input_name", ["registry", "run_card"])
@pytest.mark.parametrize(
    ("payload", "case"), NON_OBJECT_PAYLOADS, ids=[c[1] for c in NON_OBJECT_PAYLOADS]
)
def test_cli_non_object_input_is_a_normal_deny(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_name: str,
    payload: bytes,
    case: str,
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, _, _ = _write_pair(fixture)
    registry_bytes = registry_path.read_bytes()
    card_bytes = card_path.read_bytes()
    if input_name == "registry":
        registry_bytes = payload
    else:
        card_bytes = payload
    output = tmp_path / f"preflight-non-object-{input_name}-{case}.json"
    exit_code, result = _run_cli_bytes(fixture, registry_bytes, card_bytes, output)
    assert exit_code == 3
    _assert_denied(result, f"cli_{input_name}_not_object")


def test_cli_both_inputs_non_object_deny_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    output = tmp_path / "preflight-both-non-object.json"
    exit_code, result = _run_cli_bytes(fixture, b"[]", b"null", output)
    assert exit_code == 3
    _assert_denied(result, "cli_registry_not_object", "cli_run_card_not_object")


@pytest.mark.parametrize("input_name", ["registry", "run_card"])
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (ORD_OPEN_BRACKET * 1000 + ORD_CLOSE_BRACKET * 1000, "not_object"),
        (ORD_OPEN_BRACKET * 100000 + ORD_CLOSE_BRACKET * 100000, "json_invalid"),
        (ORD_OPEN_BRACKET * 100000, "json_invalid"),
    ],
    ids=["nested-array", "deep-array", "deep-truncated"],
)
def test_cli_deeply_nested_json_never_crashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_name: str,
    payload: bytes,
    expected: str,
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, _, _ = _write_pair(fixture)
    registry_bytes = registry_path.read_bytes()
    card_bytes = card_path.read_bytes()
    if input_name == "registry":
        registry_bytes = payload
    else:
        card_bytes = payload
    output = tmp_path / f"preflight-deep-{input_name}-{expected}.json"
    exit_code, result = _run_cli_bytes(fixture, registry_bytes, card_bytes, output)
    assert exit_code == 3
    if expected == "not_object":
        _assert_denied(result, f"cli_{input_name}_not_object")
    else:
        _assert_denied(result, "cli_json_invalid")


def _duplicate_key_payload(payload: bytes, key: str, anchor: str | None) -> bytes:
    """Repeat ``key`` immediately after its first occurrence below ``anchor``."""
    text = payload.decode("utf-8")
    start = 0 if anchor is None else text.index(anchor)
    marker = json.dumps(key) + ":"
    at = text.index(marker, start)
    value_at = at + len(marker)
    while text[value_at].isspace():
        value_at += 1
    _, length = json.JSONDecoder().raw_decode(text[value_at:])
    value = text[value_at : value_at + length]
    inserted = text[: value_at + length] + f", {marker} {value}" + text[value_at + length :]
    duplicated = inserted.encode("utf-8")
    probe: set = set()
    assert preflight_module._load_json_object(duplicated, "probe", probe) is None
    assert probe == {"cli_json_duplicate_key"}, (key, anchor)
    return duplicated


DUPLICATE_KEY_CASES = (
    ("registry", None, "schema_version", "top"),
    ("registry", '"assets": [', "asset_id", "asset"),
    ("registry", '"assets": [', "asset_ids", "approval-scope"),
    ("registry", '"assets": [', "sample_ids", "provenance"),
    ("registry", '"approved_dev_val_manifests": [', "status", "manifest-approval"),
    ("registry", '"assets": [', "source_chain", "synthetic-chain"),
    ("run_card", None, "card_id", "top"),
    ("run_card", '"owner_signoff": {', "asset_ids", "signoff-scope"),
    ("run_card", '"owner_signoff": {', "status", "signoff"),
)


@pytest.mark.parametrize(("input_name", "anchor", "key", "where"), DUPLICATE_KEY_CASES)
def test_cli_duplicate_keys_at_every_depth_are_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_name: str,
    anchor: str | None,
    key: str,
    where: str,
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, _, _ = _write_pair(fixture)
    registry_bytes = registry_path.read_bytes()
    card_bytes = card_path.read_bytes()
    try:
        if input_name == "registry":
            registry_bytes = _duplicate_key_payload(registry_bytes, key, anchor)
        else:
            card_bytes = _duplicate_key_payload(card_bytes, key, anchor)
    except ValueError:
        pytest.skip(f"{key} not present below {anchor} in {input_name}")
    output = tmp_path / f"preflight-duplicate-{input_name}-{where}.json"
    exit_code, result = _run_cli_bytes(fixture, registry_bytes, card_bytes, output)
    assert exit_code == 3
    _assert_denied(result, "cli_json_duplicate_key")
    assert "cli_json_invalid" not in result["reason_codes"]


def test_nested_duplicate_keys_are_rejected_by_loader() -> None:
    nested = b'{"a": 1, "outer": {"b": [{"c": 1, "c": 2}]}}'
    reasons: set = set()
    assert preflight_module._load_json_object(nested, "registry", reasons) is None
    assert reasons == {"cli_json_duplicate_key"}
    list_reasons: set = set()
    nested_list = b'{"a": [{"k": 1, "k": 2}]}'
    assert preflight_module._load_json_object(nested_list, "run_card", list_reasons) is None
    assert list_reasons == {"cli_json_duplicate_key"}
    clean_reasons: set = set()
    clean = b'{"a": [{"k": 1}, {"k": 2}]}'
    assert preflight_module._load_json_object(clean, "run_card", clean_reasons) == {
        "a": [{"k": 1}, {"k": 2}]
    }
    assert clean_reasons == set()


def _duplicate_top_level_key(payload: bytes, key: str) -> bytes:
    marker = json.dumps(key).encode() + b":"
    assert payload.count(marker) == 1, key
    value = json.loads(payload)[key]
    return payload.replace(
        marker,
        marker + b" " + json.dumps(value, sort_keys=True).encode() + b", " + marker,
        1,
    )


def test_duplicate_key_payload_still_fails_hash_check_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_bypass_env(monkeypatch)
    fixture = _make_fixture(tmp_path)
    registry_path, card_path, registry_digest, card_digest = _write_pair(fixture)
    original = registry_path.read_bytes()
    duplicated = _duplicate_top_level_key(original, "registry_id")
    assert _sha(duplicated) != registry_digest
    registry_path.write_bytes(duplicated)
    output = tmp_path / "preflight-duplicate-hash.json"
    args = _cli_args(
        registry_path,
        card_path,
        registry_digest,
        card_digest,
        fixture["root"],
        output,
    )
    assert main(args) == 3
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_denied(payload, "cli_registry_hash_mismatch")
    assert "cli_json_duplicate_key" not in payload["reason_codes"]
