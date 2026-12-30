"""Frozen Qalam root declarations and pre-backend offline environment.

The plan contains only two Qalam root variables and three Hugging Face offline
flags.  It never captures the complete process environment or grants training
permission.  Backend imports belong strictly after application of this plan.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass

from . import binding as _binding
from . import effective_config as _effective
from . import inventory as _inventory

__all__ = [
    'AppliedEnvironment',
    'EnvironmentError',
    'EnvironmentPlan',
    'apply_environment_plan',
    'assert_environment_unchanged',
    'build_environment_plan',
    'canonical_environment_bytes',
]

SCHEMA_VERSION = 'qalam-train-frozen-environment/1'
_NAMES = tuple(sorted({
    'QALAM_DATA_ROOT',
    'QALAM_SYNTH_ROOT',
    'HF_HUB_OFFLINE',
    'TRANSFORMERS_OFFLINE',
    'HF_DATASETS_OFFLINE',
}))
_OFFLINE = frozenset({'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'})


class EnvironmentError(ValueError):
    """Sanitized fail-closed environment error."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(reason_code: str) -> None:
    raise EnvironmentError(reason_code) from None


@dataclass(frozen=True, slots=True)
class EnvironmentPlan:
    context_sha256: str
    before: tuple[tuple[str, str | None], ...]
    after: tuple[tuple[str, str | None], ...]
    environment_sha256: str


@dataclass(frozen=True, slots=True)
class AppliedEnvironment:
    context_sha256: str
    before: tuple[tuple[str, str | None], ...]
    after: tuple[tuple[str, str | None], ...]
    environment_sha256: str


def _object(context_sha256: str, before: tuple, after: tuple) -> dict[str, object]:
    return {
        'schema_version': SCHEMA_VERSION,
        'context_sha256': context_sha256,
        'before': [list(pair) for pair in before],
        'after': [list(pair) for pair in after],
    }


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
        _fail('environment_not_serializable')
    raise AssertionError('unreachable')


def _digest(context_sha256: str, before: tuple, after: tuple) -> str:
    return hashlib.sha256(_canonical(_object(context_sha256, before, after))).hexdigest()


def _pairs(value: object, code: str) -> tuple[tuple[str, str | None], ...]:
    if type(value) is not tuple or len(value) != len(_NAMES):
        _fail(code)
    result: list[tuple[str, str | None]] = []
    for position, pair in enumerate(value):
        if type(pair) is not tuple or len(pair) != 2 or pair[0] != _NAMES[position]:
            _fail(code)
        item = pair[1]
        if item is not None and (type(item) is not str or not _binding._strict_text(item)):
            _fail(code)
        result.append((pair[0], item))
    return tuple(result)


def _validate(plan: object, *, applied: bool = False) -> EnvironmentPlan | AppliedEnvironment:
    expected_type = AppliedEnvironment if applied else EnvironmentPlan
    if type(plan) is not expected_type:
        _fail('environment_type_invalid')
    if not _binding._is_hash(plan.context_sha256):
        _fail('environment_context_invalid')
    before = _pairs(plan.before, 'environment_before_invalid')
    after = _pairs(plan.after, 'environment_after_invalid')
    if not _binding._is_hash(plan.environment_sha256):
        _fail('environment_digest_invalid')
    if plan.environment_sha256 != _digest(plan.context_sha256, before, after):
        _fail('environment_digest_mismatch')
    values = dict(after)
    for name in _OFFLINE:
        if values[name] != '1':
            _fail('environment_offline_invalid')
    data_root = values['QALAM_DATA_ROOT']
    if type(data_root) is not str or not data_root.startswith('/'):
        _fail('environment_data_root_invalid')
    return plan


def canonical_environment_bytes(plan: EnvironmentPlan) -> bytes:
    checked = _validate(plan)
    return _canonical({
        **_object(checked.context_sha256, checked.before, checked.after),
        'environment_sha256': checked.environment_sha256,
    })


def _captured(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    if environ is None:
        return os.environ
    if not isinstance(environ, Mapping):
        _fail('environment_mapping_invalid')
    return environ


def build_environment_plan(
    context: _inventory.BoundInventory,
    environ: Mapping[str, str] | None = None,
) -> EnvironmentPlan:
    """Capture only guarded values and bind canonical roots/offline mutations."""
    try:
        _inventory.canonical_context_bytes(context)
        artifact = _effective.parse_effective_config(context.effective_config_bytes)
        report = json.loads(context.binding_report_bytes.decode('utf-8'))
    except (ValueError, TypeError, UnicodeDecodeError, _inventory.InventoryError):
        _fail('environment_context_invalid')
    source = _captured(environ)
    try:
        before = tuple((name, source.get(name)) for name in _NAMES)
    except Exception:
        _fail('environment_mapping_invalid')
    for _name, value in before:
        if value is not None and (type(value) is not str or not _binding._strict_text(value)):
            _fail('environment_value_invalid')
    current = dict(before)
    data_root = artifact['data_root']
    if current['QALAM_DATA_ROOT'] not in (None, data_root):
        _fail('environment_data_root_mismatch')

    roots = list(artifact['synth_roots'])
    declared = report['synth_roots']['declared']
    if roots:
        if type(declared) is not str or current['QALAM_SYNTH_ROOT'] not in (None, declared):
            _fail('environment_synth_root_mismatch')
        synth_after = os.pathsep.join(roots)
    else:
        if declared is not None or current['QALAM_SYNTH_ROOT'] is not None:
            _fail('environment_synth_root_mismatch')
        synth_after = None
    for name in _OFFLINE:
        if current[name] not in (None, '1'):
            _fail('environment_offline_conflict')
    after_values = {
        'QALAM_DATA_ROOT': data_root,
        'QALAM_SYNTH_ROOT': synth_after,
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
    }
    after = tuple((name, after_values[name]) for name in _NAMES)
    draft = EnvironmentPlan(context.context_sha256, before, after, '')
    draft = EnvironmentPlan(
        draft.context_sha256,
        draft.before,
        draft.after,
        _digest(draft.context_sha256, draft.before, draft.after),
    )
    return _validate(draft)


def apply_environment_plan(
    plan: EnvironmentPlan,
    environ: MutableMapping[str, str] | None = None,
) -> AppliedEnvironment:
    """Verify captured pre-state, then apply offline/root values before backends."""
    checked = _validate(plan)
    target = os.environ if environ is None else environ
    if not isinstance(target, MutableMapping):
        _fail('environment_mapping_invalid')
    try:
        for name, expected in checked.before:
            if target.get(name) != expected:
                _fail('environment_changed_before_apply')
        for name, value in checked.after:
            if value is None:
                target.pop(name, None)
            else:
                target[name] = value
    except EnvironmentError:
        raise
    except Exception:
        _fail('environment_apply_failed')
    return _validate(
        AppliedEnvironment(
            checked.context_sha256,
            checked.before,
            checked.after,
            checked.environment_sha256,
        ),
        applied=True,
    )


def assert_environment_unchanged(
    applied: AppliedEnvironment,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Deny any guarded root/offline mutation since application."""
    checked = _validate(applied, applied=True)
    source = _captured(environ)
    try:
        for name, expected in checked.after:
            if source.get(name) != expected:
                _fail('environment_changed_after_apply')
    except EnvironmentError:
        raise
    except Exception:
        _fail('environment_mapping_invalid')
