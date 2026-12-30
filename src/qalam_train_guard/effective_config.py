"""Deterministic effective training-config artifacts (standard library only).

This module describes one complete post-overlay training configuration.  It is
not an authorization record and deliberately contains no permission or
``training_allowed`` field.  Path handling is lexical only: no filesystem,
symlink, current-directory, or environment lookup is performed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import binding as _binding

__all__ = [
    'SCHEMA_VERSION',
    'EffectiveConfigError',
    'build_effective_config',
    'canonical_effective_config_bytes',
    'effective_config_sha256',
    'overlay_train_config',
    'parse_effective_config',
]

SCHEMA_VERSION = 'qalam-effective-train-config/1'

_STAGES = frozenset({'sft', 'grpo'})
_RESUME_MODES = frozenset({'none', 'legacy_unsafe'})
_ARTIFACT_KEYS = frozenset(
    {
        'schema_version',
        'stage',
        'data_root',
        'synth_roots',
        'config',
        'resume_mode',
        'effective_config_sha256',
        'runtime_spec_sha256',
    }
)
_DIGEST_RE = re.compile(r'^[0-9a-f]{64}$')
_CONFIG_PATH_FIELDS = ('output_dir', 'resume_from', 'resume_state')


class EffectiveConfigError(ValueError):
    """A fail-closed effective-config error with a stable, sanitized code."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(reason_code: str) -> None:
    raise EffectiveConfigError(reason_code)


def _strict_text(value: str) -> bool:
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def _coerce_path(value: object, reason_code: str) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, os.PathLike):
        try:
            raw = os.fspath(value)
        except Exception:
            _fail(reason_code)
        if not isinstance(raw, str):
            _fail(reason_code)
        text = raw
    else:
        _fail(reason_code)
    if not text or chr(0) in text or not _strict_text(text):
        _fail(reason_code)
    # POSIX preserves exactly two leading slashes with implementation-defined
    # semantics, so accept neither them nor their aliases.  Runs of three or
    # more slashes are unambiguous and normpath() collapses them to one.
    if text.startswith('//') and not text.startswith('///'):
        _fail(reason_code)
    return text


def _explicit_dir(value: object, reason_code: str) -> str:
    text = _coerce_path(value, reason_code)
    if text.startswith('~') or not os.path.isabs(text):
        _fail(reason_code)
    normalized = os.path.normpath(text)
    if not os.path.isabs(normalized):
        _fail(reason_code)
    return normalized


def _runtime_path(value: object, base_dir: str, home_dir: str, reason_code: str) -> str:
    text = _coerce_path(value, reason_code)
    if text == '~':
        text = home_dir
    elif text.startswith('~/'):
        remainder = text[2:].lstrip('/')
        text = home_dir if not remainder else os.path.join(home_dir, remainder)
    elif text.startswith('~'):
        _fail(reason_code)
    if not os.path.isabs(text):
        text = os.path.join(base_dir, text)
    normalized = os.path.normpath(text)
    if not os.path.isabs(normalized):
        _fail(reason_code)
    return normalized


def _normalized_artifact_path(value: object, reason_code: str) -> str:
    text = _coerce_path(value, reason_code)
    if text.startswith('~') or not os.path.isabs(text):
        _fail(reason_code)
    if os.path.normpath(text) != text:
        _fail(reason_code)
    return text


def _within(first: str, second: str) -> bool:
    try:
        return os.path.commonpath((first, second)) == second
    except ValueError:
        return False


def _roots_overlap(first: str, second: str) -> bool:
    return _within(first, second) or _within(second, first)


def _config_reason(reasons: set[str]) -> str:
    if not reasons or 'config_fields_invalid' in reasons:
        return 'config_fields_invalid'
    if 'config_not_object' in reasons:
        return 'config_not_object'
    if 'config_type_invalid' in reasons:
        return 'config_type_invalid'
    return 'config_value_invalid'


def _validated_config(raw: object, reason_code: str) -> dict[str, Any]:
    normalized, reasons = _binding._validate_config(raw)
    if reasons:
        if reason_code == 'config':
            _fail(_config_reason(reasons))
        _fail(reason_code)
    if not _binding._tree_text_valid(normalized):
        _fail(reason_code)
    return normalized


def _normalize_config_paths(
    config: Mapping[str, Any], base_dir: str, home_dir: str
) -> dict[str, Any]:
    out = dict(config)
    for key in _CONFIG_PATH_FIELDS:
        value = out[key]
        if value is not None:
            out[key] = _runtime_path(value, base_dir, home_dir, 'config_path_invalid')
    return out


def _normalize_synth_roots(
    values: object, base_dir: str, home_dir: str
) -> list[str]:
    if (
        isinstance(values, (str, bytes, bytearray))
        or not isinstance(values, Sequence)
    ):
        _fail('synth_roots_invalid')
    roots: list[str] = []
    for value in values:
        roots.append(_runtime_path(value, base_dir, home_dir, 'synth_root_invalid'))
    if len(set(roots)) != len(roots):
        _fail('synth_roots_duplicate')
    for index, first in enumerate(roots):
        for second in roots[index + 1:]:
            if _roots_overlap(first, second):
                _fail('synth_roots_overlap')
    return sorted(roots)


def _validate_isolated_roots(data_root: str, synth_roots: Sequence[str]) -> None:
    for root in synth_roots:
        if _roots_overlap(data_root, root):
            _fail('synth_roots_overlap')
    for index, first in enumerate(synth_roots):
        for second in synth_roots[index + 1:]:
            if _roots_overlap(first, second):
                _fail('synth_roots_overlap')


def _resume_mode(config: Mapping[str, Any]) -> str:
    resume_from = config['resume_from']
    resume_state = config['resume_state']
    if resume_state is not None and resume_from is None:
        _fail('resume_state_without_resume_from')
    return 'none' if resume_from is None else 'legacy_unsafe'


def _canonical(value: object) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        )
        return text.encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
        _fail('artifact_not_serializable')
    raise AssertionError('unreachable')


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _runtime_spec(artifact: Mapping[str, Any]) -> dict[str, Any]:
    return {
        'schema_version': artifact['schema_version'],
        'stage': artifact['stage'],
        'data_root': artifact['data_root'],
        'synth_roots': artifact['synth_roots'],
        'config': artifact['config'],
        'resume_mode': artifact['resume_mode'],
    }


def _validate_artifact(artifact: object) -> dict[str, Any]:
    if not isinstance(artifact, Mapping):
        _fail('artifact_not_object')
    if set(artifact.keys()) != _ARTIFACT_KEYS:
        _fail('artifact_fields_invalid')
    if not _binding._tree_text_valid(artifact):
        _fail('artifact_text_invalid')
    if artifact['schema_version'] != SCHEMA_VERSION:
        _fail('artifact_schema_invalid')
    stage = artifact['stage']
    if type(stage) is not str or stage not in _STAGES:
        _fail('artifact_stage_invalid')
    data_root = _normalized_artifact_path(artifact['data_root'], 'artifact_data_root_invalid')

    raw_roots = artifact['synth_roots']
    if type(raw_roots) is not list:
        _fail('artifact_synth_roots_invalid')
    roots = [
        _normalized_artifact_path(value, 'artifact_synth_roots_invalid')
        for value in raw_roots
    ]
    if roots != sorted(roots):
        _fail('artifact_synth_roots_order_invalid')
    if len(set(roots)) != len(roots):
        _fail('artifact_synth_roots_duplicate')
    _validate_isolated_roots(data_root, roots)

    config = _validated_config(artifact['config'], 'artifact_config_invalid')
    for key in _CONFIG_PATH_FIELDS:
        value = config[key]
        if value is not None:
            _normalized_artifact_path(value, 'artifact_path_invalid')

    resume_mode = artifact['resume_mode']
    if type(resume_mode) is not str or resume_mode not in _RESUME_MODES:
        _fail('artifact_resume_mode_invalid')
    expected_resume_mode = _resume_mode(config)
    if resume_mode != expected_resume_mode:
        _fail('artifact_resume_mode_invalid')

    effective_digest = artifact['effective_config_sha256']
    runtime_digest = artifact['runtime_spec_sha256']
    for value in (effective_digest, runtime_digest):
        if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
            _fail('artifact_digest_invalid')
    if effective_digest != _digest(config):
        _fail('artifact_config_digest_invalid')
    runtime_spec = _runtime_spec(
        {
            'schema_version': SCHEMA_VERSION,
            'stage': stage,
            'data_root': data_root,
            'synth_roots': roots,
            'config': config,
            'resume_mode': resume_mode,
        }
    )
    if runtime_digest != _digest(runtime_spec):
        _fail('artifact_runtime_digest_invalid')

    return {
        'schema_version': SCHEMA_VERSION,
        'stage': stage,
        'data_root': data_root,
        'synth_roots': roots,
        'config': config,
        'resume_mode': resume_mode,
        'effective_config_sha256': effective_digest,
        'runtime_spec_sha256': runtime_digest,
    }


def overlay_train_config(base: dict, overlays: Mapping[str, object] | None) -> dict:
    """Return a new complete config after applying non-``None`` overlays.

    An overlay of ``None`` means "not supplied" and preserves the base value.
    Unknown overlay keys and malformed merged values fail closed.
    """
    if type(base) is not dict:
        _fail('config_not_object')
    if set(base.keys()) != _binding._CONFIG_FIELD_SET:
        _fail('config_fields_invalid')
    if overlays is None:
        updates: dict[str, object] = {}
    elif isinstance(overlays, Mapping):
        unknown = set(overlays.keys()) - _binding._CONFIG_FIELD_SET
        if unknown:
            _fail('overlay_unknown_field')
        updates = {
            key: value
            for key, value in overlays.items()
            if value is not None and key in _binding._CONFIG_FIELD_SET
        }
    else:
        _fail('overlays_not_mapping')
    merged = dict(base)
    merged.update(updates)
    return _validated_config(merged, 'config')


def build_effective_config(
    config: dict,
    *,
    stage: str,
    data_root: object,
    synth_roots: Sequence[object] = (),
    base_dir: object,
    home_dir: object,
) -> dict:
    """Validate, lexically normalize, and return a complete effective artifact."""
    if type(stage) is not str or stage not in _STAGES:
        _fail('stage_invalid')
    normalized_base = _explicit_dir(base_dir, 'base_dir_invalid')
    normalized_home = _explicit_dir(home_dir, 'home_dir_invalid')
    normalized_config = _validated_config(config, 'config')
    normalized_config = _normalize_config_paths(
        normalized_config, normalized_base, normalized_home
    )
    normalized_data = _runtime_path(
        data_root, normalized_base, normalized_home, 'data_root_invalid'
    )
    normalized_roots = _normalize_synth_roots(
        synth_roots, normalized_base, normalized_home
    )
    _validate_isolated_roots(normalized_data, normalized_roots)
    resume_mode = _resume_mode(normalized_config)

    artifact: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'stage': stage,
        'data_root': normalized_data,
        'synth_roots': normalized_roots,
        'config': normalized_config,
        'resume_mode': resume_mode,
        'effective_config_sha256': _digest(normalized_config),
    }
    artifact['runtime_spec_sha256'] = _digest(_runtime_spec(artifact))
    return _validate_artifact(artifact)


def canonical_effective_config_bytes(artifact: Mapping) -> bytes:
    """Validate *artifact* and return its canonical UTF-8 JSON bytes."""
    normalized = _validate_artifact(artifact)
    return _canonical(normalized)


def effective_config_sha256(artifact: Mapping) -> str:
    """Validate *artifact* and return SHA256 of its full canonical bytes."""
    normalized = _validate_artifact(artifact)
    return hashlib.sha256(_canonical(normalized)).hexdigest()


def _parse_payload(payload: object) -> object:
    if type(payload) is not bytes:
        _fail('artifact_bytes_invalid')
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        _fail('artifact_utf8_invalid')
    reasons: set[str] = set()
    document = _binding._parse_json_text(text, 'artifact', reasons)
    if document is None and reasons:
        if 'artifact_duplicate_key' in reasons:
            _fail('artifact_duplicate_key')
        if 'artifact_nonfinite' in reasons:
            _fail('artifact_nonfinite')
        if 'artifact_text_invalid' in reasons:
            _fail('artifact_text_invalid')
        _fail('artifact_json_invalid')
    if not _binding._tree_text_valid(document):
        _fail('artifact_text_invalid')
    return document


def parse_effective_config(payload: bytes) -> dict:
    """Strictly parse and validate one canonical full artifact.

    Duplicate keys, non-finite numbers, invalid UTF-8, non-canonical encoding,
    trailing content, and inconsistent embedded digests all fail closed.
    """
    document = _parse_payload(payload)
    artifact = _validate_artifact(document)
    if _canonical(artifact) != payload:
        _fail('artifact_noncanonical')
    return artifact
