"""Read-only runtime evidence followed by signed one-shot launch grant.

The public entry point always uses fixed production trust/ledger paths.  The
private verification/consumption parameters exist only for synthetic tests and
are never exposed through CLI, configuration, or environment variables.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import authorization as _authorization
from . import binding as _binding
from . import effective_config as _effective
from . import environment as _environment
from . import image_reader as _image_reader
from . import inventory as _inventory
from . import safe_loader as _safe_loader

__all__ = [
    'GateRequest',
    'RuntimeGateError',
    'RuntimeGrant',
    'authorize_training',
    'claim_grant_execution',
    'validate_grant',
    'validate_grant_config',
    'validate_frozen_grant_config',
]

_GRANT_ISSUER = object()
_USED_GRANTS: set[str] = set()
_USED_LOCK = threading.Lock()


class RuntimeGateError(ValueError):
    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(code: str) -> None:
    raise RuntimeGateError(code) from None


@dataclass(frozen=True, slots=True)
class GateRequest:
    config: dict[str, Any]
    stage: str
    data_root: str
    local_base: str
    authorization: str
    run_id: str
    initializer_asset_id: str
    asset_allowlist: str
    registry: str
    generation_card: str
    correction_card: str
    training_card: str
    preflight_result: str
    base_dir: str
    home_dir: str
    synth_root: str | None = None
    safe_resume: str | None = None


@dataclass(frozen=True, slots=True)
class RuntimeGrant:
    effective_config_bytes: bytes
    context: _inventory.BoundInventory
    image_index: _image_reader.VerifiedImageIndex
    environment: _environment.AppliedEnvironment
    model: _safe_loader.SafeModelTree
    authorization: _authorization.VerifiedAuthorization
    safe_resume: _safe_loader.SafeResume | None
    request_config_sha256: str
    request_data_root: str
    issuer: object


def validate_grant(grant: object) -> RuntimeGrant:
    if type(grant) is not RuntimeGrant or grant.issuer is not _GRANT_ISSUER:
        _fail('missing_runtime_grant')
    return grant


def _reject_legacy_resume(config: Mapping[str, Any]) -> None:
    # Caller-owned legacy resume paths are never execution capabilities. Safe
    # resume is represented only by the separately signed grant.safe_resume.
    if any(config.get(key) is not None for key in ('resume_from', 'resume_state')):
        _fail('runtime_legacy_resume_forbidden')


def validate_grant_config(grant: object, config: Mapping[str, Any]) -> None:
    """Validate the exact outer caller mapping used to request the grant."""
    checked = validate_grant(grant)
    _reject_legacy_resume(config)
    if _sha(_canonical(dict(config))) != checked.request_config_sha256:
        _fail('runtime_config_mismatch')


def validate_frozen_grant_config(grant: object, config: Mapping[str, Any]) -> None:
    """Validate nested calls against normalized signed effective config bytes."""
    checked = validate_grant(grant)
    _reject_legacy_resume(config)
    artifact = _effective.parse_effective_config(checked.effective_config_bytes)
    if _canonical(dict(config)) != _canonical(artifact['config']):
        _fail('runtime_config_mismatch')


def claim_grant_execution(
    grant: object,
    *,
    stage: str,
    loop: str,
    config: Mapping[str, Any],
    data_root: str,
) -> RuntimeGrant:
    checked = validate_grant(grant)
    validate_grant_config(checked, config)
    artifact = _effective.parse_effective_config(checked.effective_config_bytes)
    if checked.authorization.stage != stage or artifact['stage'] != stage:
        _fail('runtime_stage_mismatch')
    if artifact['config']['loop'] != loop:
        _fail('runtime_loop_mismatch')
    if data_root != checked.request_data_root:
        _fail('runtime_data_root_mismatch')
    digest = checked.authorization.envelope_sha256
    with _USED_LOCK:
        if digest in _USED_GRANTS:
            _fail('runtime_grant_reused')
        _USED_GRANTS.add(digest)
    return checked


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
        ).encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
        _fail('runtime_gate_not_serializable')
    raise AssertionError('unreachable')


def _read(path: str, code: str) -> bytes:
    reasons: set[str] = set()
    try:
        raw = _binding._read_hashed(Path(path), 'runtime', reasons, collect=True)
    except Exception:
        _fail(code)
    if reasons or raw is None:
        _fail(code)
    return raw['bytes']


def _json_payload(payload: bytes, code: str) -> dict[str, Any]:
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        _fail(code)
    reasons: set[str] = set()
    value = _binding._parse_json_text(text, 'runtime', reasons)
    if reasons or not isinstance(value, dict):
        _fail(code)
    return value


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _initializer_from_registry(
    registry: Mapping[str, Any],
    card: Mapping[str, Any],
    request: GateRequest,
    preflight: Mapping[str, Any],
) -> dict[str, Any]:
    assets = preflight.get('asset_sha256')
    if not isinstance(assets, dict) or request.initializer_asset_id not in assets:
        _fail('runtime_initializer_asset_invalid')
    if card.get('init_asset_id') != request.initializer_asset_id:
        _fail('runtime_initializer_asset_invalid')
    for raw in registry.get('assets', []):
        if not isinstance(raw, Mapping) or raw.get('asset_id') != request.initializer_asset_id:
            continue
        source = raw.get('canonical_source')
        local = raw.get('local')
        if not isinstance(source, Mapping) or not isinstance(local, Mapping):
            break
        revision = source.get('revision')
        if not isinstance(revision, str) or len(revision) != 40:
            break
        tree_sha256 = local.get('tree_sha256')
        raw_sha256 = assets[request.initializer_asset_id]
        if local.get('sha256') != raw_sha256 or not _binding._is_hash(tree_sha256):
            break
        return {
            'model_id': request.config['model_id'],
            'revision': revision,
            'sha256': raw_sha256,
            'tree_sha256': tree_sha256,
        }
    _fail('runtime_initializer_asset_invalid')
    raise AssertionError('unreachable')


def _asset_descriptors(registry: Mapping[str, Any], card: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    raw_assets = registry.get('assets')
    if type(raw_assets) is not list:
        _fail('runtime_registry_invalid')
    assets: dict[str, Mapping[str, Any]] = {}
    for raw in raw_assets:
        if not isinstance(raw, Mapping) or not _binding._is_text(raw.get('asset_id')):
            _fail('runtime_registry_invalid')
        if raw['asset_id'] in assets:
            _fail('runtime_registry_duplicate_asset')
        assets[raw['asset_id']] = raw
    direct: list[str] = []
    for key in ('asset_ids', 'code_asset_ids'):
        values = card.get(key)
        if type(values) is not list or any(not _binding._is_text(value) for value in values):
            _fail('runtime_training_card_invalid')
        direct.extend(values)
    initializer = card.get('init_asset_id')
    if initializer is not None:
        if not _binding._is_text(initializer):
            _fail('runtime_training_card_invalid')
        direct.append(initializer)
    if not direct or len(set(direct)) != len(direct) or not set(direct) <= set(assets):
        _fail('runtime_training_card_invalid')

    def descriptor(asset_id: str) -> dict[str, str]:
        raw = assets[asset_id]
        source = raw.get('canonical_source')
        local = raw.get('local')
        if not isinstance(source, Mapping) or not isinstance(local, Mapping):
            _fail('runtime_registry_invalid')
        revision = source.get('snapshot_sha256')
        digest = local.get('sha256')
        if not _binding._is_text(revision) or not _binding._is_hash(digest):
            _fail('runtime_registry_invalid')
        return {'asset_id': asset_id, 'revision': revision, 'sha256': digest}

    ancestors: set[str] = set()
    pending = list(direct)
    while pending:
        current = pending.pop()
        provenance = assets[current].get('provenance')
        if not isinstance(provenance, Mapping):
            _fail('runtime_registry_invalid')
        refs = provenance.get('ancestors', [])
        if type(refs) is not list or any(not _binding._is_text(ref) for ref in refs):
            _fail('runtime_registry_invalid')
        for ref in refs:
            if ref not in assets:
                _fail('runtime_registry_invalid')
            if ref not in ancestors:
                ancestors.add(ref)
                pending.append(ref)
    return (
        [descriptor(asset_id) for asset_id in sorted(direct)],
        [descriptor(asset_id) for asset_id in sorted(ancestors - set(direct))],
    )


def _facts(
    request: GateRequest,
    ledger_id: str,
    artifact: Mapping[str, Any],
    report: Mapping[str, Any],
    context: _inventory.BoundInventory,
    index: _image_reader.VerifiedImageIndex,
    plan: _environment.EnvironmentPlan,
    model: _safe_loader.SafeModelTree,
    registry: Mapping[str, Any],
    training_card: Mapping[str, Any],
    hashes: Mapping[str, str],
    resume: Mapping[str, Any],
) -> dict[str, Any]:
    approved_assets, approved_ancestors = _asset_descriptors(registry, training_card)
    return {
        'guard_schema_version': 'qalam-train-guard/1',
        'ledger_id': ledger_id,
        'run_id': request.run_id,
        'stage': request.stage,
        'integrity_report_schema_version': report['schema_version'],
        'integrity_report_sha256': _sha(_binding._canonical_bytes(report)),
        'binding_sha256': report['binding_sha256'],
        'effective_config_schema_version': artifact['schema_version'],
        'effective_config_sha256': _effective.effective_config_sha256(artifact),
        'runtime_spec_sha256': artifact['runtime_spec_sha256'],
        'train_config_sha256': artifact['effective_config_sha256'],
        'inventory_context_sha256': context.context_sha256,
        'environment_sha256': plan.environment_sha256,
        'image_index_sha256': index.index_sha256,
        'model_tree_sha256': model.tree_sha256,
        'asset_allowlist_sha256': hashes['asset_allowlist'],
        'registry_sha256': hashes['registry'],
        'preflight_result_sha256': hashes['preflight_result'],
        'generation_card_sha256': hashes['generation_card'],
        'correction_card_sha256': hashes['correction_card'],
        'training_card_sha256': hashes['training_card'],
        'approved_assets': approved_assets,
        'approved_ancestors': approved_ancestors,
        'local_base': {
            'model_id': model.model_id,
            'revision': model.revision,
            'tree_sha256': model.tree_sha256,
        },
        'resume': resume,
    }


def _authorize_training(
    request: GateRequest,
    *,
    environ: Mapping[str, str],
    trusted_ledger_id: str,
    verify: Any,
    consume: Any,
) -> RuntimeGrant:
    if (
        type(request) is not GateRequest
        or not _binding._is_hash(trusted_ledger_id)
        or not callable(verify)
        or not callable(consume)
    ):
        _fail('runtime_gate_request_invalid')
    envelope_bytes = _read(request.authorization, 'runtime_authorization_read_failed')
    payloads = {
        name: _read(path, 'runtime_artifact_read_failed')
        for name, path in (
            ('asset_allowlist', request.asset_allowlist),
            ('registry', request.registry),
            ('preflight_result', request.preflight_result),
            ('generation_card', request.generation_card),
            ('correction_card', request.correction_card),
            ('training_card', request.training_card),
        )
    }
    hashes = {name: _sha(payload) for name, payload in payloads.items()}
    preflight = _json_payload(payloads['preflight_result'], 'runtime_preflight_invalid')
    registry = _json_payload(payloads['registry'], 'runtime_registry_invalid')
    training_card = _json_payload(payloads['training_card'], 'runtime_training_card_invalid')
    if (
        preflight.get('registry_sha256') != hashes['registry']
        or preflight.get('run_card_sha256') != hashes['training_card']
    ):
        _fail('runtime_preflight_artifact_mismatch')
    initializer = _initializer_from_registry(registry, training_card, request, preflight)
    declared = request.synth_root
    if declared is None:
        declared = environ.get('QALAM_SYNTH_ROOT')
    roots = [] if declared is None else declared.split(os.pathsep)
    artifact = _effective.build_effective_config(
        request.config,
        stage=request.stage,
        data_root=request.data_root,
        synth_roots=roots,
        base_dir=request.base_dir,
        home_dir=request.home_dir,
    )
    if artifact['resume_mode'] != 'none':
        _fail('runtime_legacy_resume_forbidden')
    resume_declaration = training_card.get('resume')
    if not isinstance(resume_declaration, Mapping):
        _fail('runtime_resume_invalid')
    if request.safe_resume is None and resume_declaration.get('mode') != 'none':
        _fail('runtime_resume_missing')
    report = _binding.bind_training_inputs(
        _binding._canonical_bytes(artifact['config']),
        data_root=artifact['data_root'],
        synth_root=declared,
        environ=environ,
        preflight_result=preflight,
        initializer=initializer,
        initializer_asset_id=request.initializer_asset_id,
        stage=request.stage,
        local_base=request.local_base,
    )
    if report['decision'] != 'match':
        _fail('runtime_integrity_denied')
    context = _inventory.build_bound_inventory(
        _effective.canonical_effective_config_bytes(artifact), report
    )
    index = _image_reader.capture_image_index(context)
    plan = _environment.build_environment_plan(context, environ)
    applied = _environment.apply_environment_plan(plan, environ)
    model = _safe_loader.inspect_model_tree(
        context, applied, request.local_base, environ
    )
    safe_resume = None
    resume: dict[str, Any] = {
        'mode': 'none', 'artifact_tree_sha256': None, 'parent_run_id': None
    }
    if request.safe_resume is not None:
        if (
            request.stage != 'sft'
            or artifact['config']['loop'] != 'custom'
            or resume_declaration.get('mode') != 'safe_checkpoint'
        ):
            _fail('runtime_resume_invalid')
        safe_resume = _safe_loader.inspect_resume_tree(
            request.safe_resume,
            resume_declaration.get('artifact_tree_sha256'),
            applied,
            environ,
            expected_base_tree_sha256=model.tree_sha256,
        )
        metadata = json.loads(safe_resume.metadata_bytes.decode('utf-8'))
        if metadata['base_tree_sha256'] != model.tree_sha256:
            _fail('runtime_resume_base_mismatch')
        if metadata['parent_run_id'] != resume_declaration.get('parent_run_id'):
            _fail('runtime_resume_parent_mismatch')
        resume = {
            'mode': 'safe_checkpoint',
            'artifact_tree_sha256': safe_resume.tree_sha256,
            'parent_run_id': metadata['parent_run_id'],
        }
    facts = _facts(
        request,
        trusted_ledger_id,
        artifact,
        report,
        context,
        index,
        plan,
        model,
        registry,
        training_card,
        hashes,
        resume,
    )
    verified = verify(envelope_bytes, _canonical(facts))
    if verified.run_id != request.run_id or verified.ledger_id != trusted_ledger_id:
        _fail('runtime_run_id_mismatch')
    consume(verified)
    return RuntimeGrant(
        _effective.canonical_effective_config_bytes(artifact),
        context,
        index,
        applied,
        model,
        verified,
        safe_resume,
        _sha(_canonical(request.config)),
        request.data_root,
        _GRANT_ISSUER,
    )


def authorize_training(request: GateRequest) -> RuntimeGrant:
    """Verify exact evidence, owner signature, explicit run ID, then burn once."""
    try:
        return _authorize_training(
            request,
            environ=os.environ,
            trusted_ledger_id=_authorization.trusted_ledger_id(),
            verify=_authorization.verify_authorization,
            consume=_authorization.consume_authorization,
        )
    except RuntimeGateError:
        raise
    except ValueError as exc:
        code = getattr(exc, 'reason_code', 'runtime_gate_denied')
        _fail(code)
    except Exception:
        _fail('runtime_gate_denied')
    raise AssertionError('unreachable')
