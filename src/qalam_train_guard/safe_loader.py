"""Offline safetensors-only model/resume inspection for the Phase 8 gate.

Public functions inspect exact local trees without importing a backend.  The
underscore-private load functions are reserved for Phase 8 after authorization
and one-shot consume; tests inject fake loaders.  Path-based backend loading has
a residual post-inspection filesystem window and is not claimed atomic.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import binding as _binding
from . import environment as _environment
from . import inventory as _inventory

__all__ = [
    'SafeFile',
    'SafeLoadError',
    'SafeModelTree',
    'SafeResume',
    'inspect_model_tree',
    'inspect_resume_tree',
]

_REVISION = re.compile(r'^[0-9a-f]{40}$')
_RUN_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_FORBIDDEN = frozenset({
    '.bin', '.pt', '.pth', '.ckpt', '.pkl', '.pickle', '.py', '.pyc',
    '.so', '.dll', '.dylib',
})
_RESUME_KEYS = frozenset({
    'schema_version', 'step', 'parent_run_id', 'base_tree_sha256', 'weights_sha256'
})


class SafeLoadError(ValueError):
    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(reason_code: str) -> None:
    raise SafeLoadError(reason_code) from None


@dataclass(frozen=True, slots=True)
class SafeFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SafeModelTree:
    path: str
    model_id: str
    revision: str
    tree_sha256: str
    files: tuple[SafeFile, ...]
    config_sha256: str
    inspection_sha256: str


@dataclass(frozen=True, slots=True)
class SafeResume:
    path: str
    tree_sha256: str
    metadata_bytes: bytes
    weights_sha256: str
    inspection_sha256: str


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
        ).encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
        _fail('safe_load_not_serializable')
    raise AssertionError('unreachable')


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _files(evidence: dict[str, Any]) -> tuple[SafeFile, ...]:
    return tuple(
        SafeFile(entry['path'], entry['size'], entry['sha256'])
        for entry in evidence['entries']
    )


def _model_object(tree: SafeModelTree) -> dict[str, Any]:
    return {
        'path': tree.path,
        'model_id': tree.model_id,
        'revision': tree.revision,
        'tree_sha256': tree.tree_sha256,
        'files': [
            {'path': file.path, 'size': file.size, 'sha256': file.sha256}
            for file in tree.files
        ],
        'config_sha256': tree.config_sha256,
    }


def _resume_object(resume: SafeResume) -> dict[str, Any]:
    return {
        'path': resume.path,
        'tree_sha256': resume.tree_sha256,
        'metadata': json.loads(resume.metadata_bytes.decode('utf-8')),
        'weights_sha256': resume.weights_sha256,
    }


def _validate_tree(tree: SafeModelTree) -> SafeModelTree:
    if type(tree) is not SafeModelTree:
        _fail('model_tree_type_invalid')
    if not isinstance(tree.path, str) or not tree.path.startswith('/'):
        _fail('model_tree_path_invalid')
    if not isinstance(tree.model_id, str) or not tree.model_id.strip():
        _fail('model_id_invalid')
    if _REVISION.fullmatch(tree.revision) is None:
        _fail('model_revision_invalid')
    for value in (tree.tree_sha256, tree.config_sha256, tree.inspection_sha256):
        if not _binding._is_hash(value):
            _fail('model_tree_digest_invalid')
    if tree.inspection_sha256 != _digest(_model_object(tree)):
        _fail('model_tree_digest_mismatch')
    return tree


def _validate_resume(resume: SafeResume) -> SafeResume:
    if type(resume) is not SafeResume:
        _fail('resume_type_invalid')
    if not _binding._is_hash(resume.tree_sha256) or not _binding._is_hash(resume.weights_sha256):
        _fail('resume_digest_invalid')
    if not _binding._is_hash(resume.inspection_sha256):
        _fail('resume_digest_invalid')
    if resume.inspection_sha256 != _digest(_resume_object(resume)):
        _fail('resume_digest_mismatch')
    return resume


def _assert_applied(
    applied: _environment.AppliedEnvironment,
    environ: dict[str, str] | None,
) -> None:
    try:
        _environment.assert_environment_unchanged(applied, environ)
    except _environment.EnvironmentError:
        _fail('environment_changed')


def _fresh_tree(path: str, initializer: dict[str, Any]) -> dict[str, Any]:
    reasons: set[str] = set()
    try:
        evidence = _binding._verify_local_base(path, initializer, reasons)
    except Exception:
        _fail('local_tree_verification_failed')
    if reasons or evidence is None:
        _fail('local_tree_verification_failed')
    return evidence


def _read_entry(path: Path, expected: SafeFile, code: str) -> bytes:
    reasons: set[str] = set()
    try:
        raw = _binding._read_hashed(path, 'safe_loader', reasons, collect=True)
    except Exception:
        _fail(code)
    if reasons or raw is None:
        _fail(code)
    payload = raw['bytes']
    if len(payload) != expected.size or hashlib.sha256(payload).hexdigest() != expected.sha256:
        _fail(code)
    return payload


def _strict_json(payload: bytes, code: str) -> dict[str, Any]:
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        _fail(code)
    reasons: set[str] = set()
    value = _binding._parse_json_text(text, 'safe_loader', reasons)
    if reasons or not isinstance(value, dict):
        _fail(code)
    return value


def _forbidden_config(value: object) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                return True
            folded = key.casefold()
            if folded in {'auto_map', 'remote_code', 'custom_code', 'custom_pipeline'}:
                return True
            if folded == 'trust_remote_code' and child is not False:
                return True
            if _forbidden_config(child):
                return True
    elif isinstance(value, list):
        return any(_forbidden_config(child) for child in value)
    return False


def _check_entries(files: tuple[SafeFile, ...]) -> None:
    if not files:
        _fail('local_tree_empty')
    for entry in files:
        if Path(entry.path).suffix.lower() in _FORBIDDEN:
            _fail('forbidden_checkpoint_artifact')
        if not _binding._is_hash(entry.sha256) or type(entry.size) is not int or entry.size < 0:
            _fail('local_tree_entry_invalid')


def inspect_model_tree(
    context: _inventory.BoundInventory,
    applied: _environment.AppliedEnvironment,
    model_path: str,
    environ: dict[str, str] | None = None,
) -> SafeModelTree:
    """Verify an exact approved local model tree without importing a backend."""
    try:
        _inventory.canonical_context_bytes(context)
        report = json.loads(context.binding_report_bytes.decode('utf-8'))
        initializer = report['initializer']
        bound = report['local_base']
        config = report['config']
    except (ValueError, TypeError, KeyError, UnicodeDecodeError):
        _fail('model_binding_invalid')
    _assert_applied(applied, environ)
    if (
        not isinstance(initializer, dict)
        or not isinstance(bound, dict)
        or bound.get('kind') != 'directory'
        or bound.get('digest_basis') != 'qalam-local-base-tree/v1'
        or bound.get('verification') != 'initializer_digest_match'
        or not str(report.get('initializer_verification', '')).startswith(
            'declared_and_local_tree_verified'
        )
        or initializer.get('tree_sha256') != bound.get('sha256')
        or initializer.get('model_id') != config.get('model_id')
        or _REVISION.fullmatch(initializer.get('revision', '')) is None
    ):
        _fail('model_binding_invalid')
    fresh = _fresh_tree(model_path, initializer)
    if fresh != bound:
        _fail('model_tree_mismatch')
    files = _files(fresh)
    _check_entries(files)
    by_name = {entry.path: entry for entry in files}
    if 'config.json' not in by_name:
        _fail('model_config_missing')
    if not any(entry.path.endswith('.safetensors') for entry in files):
        _fail('model_weights_missing')
    payload = _read_entry(Path(model_path) / 'config.json', by_name['config.json'], 'model_config_invalid')
    document = _strict_json(payload, 'model_config_invalid')
    if _forbidden_config(document):
        _fail('model_remote_code_forbidden')
    if not _binding._is_text(document.get('model_type')):
        _fail('model_config_invalid')
    architectures = document.get('architectures')
    if (
        type(architectures) is not list
        or not architectures
        or any(not _binding._is_text(value) for value in architectures)
    ):
        _fail('model_config_invalid')
    tree = SafeModelTree(
        model_path,
        initializer['model_id'],
        initializer['revision'],
        fresh['sha256'],
        files,
        hashlib.sha256(payload).hexdigest(),
        '',
    )
    tree = SafeModelTree(
        tree.path,
        tree.model_id,
        tree.revision,
        tree.tree_sha256,
        tree.files,
        tree.config_sha256,
        _digest(_model_object(tree)),
    )
    return _validate_tree(tree)


def _load_offline_model(
    context: _inventory.BoundInventory,
    applied: _environment.AppliedEnvironment,
    model_path: str,
    loader: Any,
    environ: dict[str, str] | None = None,
) -> Any:
    """Phase 8-only backend call after authorization and one-shot consume."""
    if not callable(loader):
        _fail('model_loader_invalid')
    first = inspect_model_tree(context, applied, model_path, environ)
    _assert_applied(applied, environ)
    second = inspect_model_tree(context, applied, model_path, environ)
    if first.inspection_sha256 != second.inspection_sha256:
        _fail('model_tree_changed')
    try:
        return loader(
            model_path,
            revision=second.revision,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
    except Exception:
        _fail('model_loader_failed')
    raise AssertionError('unreachable')


def inspect_resume_tree(
    path: str,
    expected_tree_sha256: str,
    applied: _environment.AppliedEnvironment,
    environ: dict[str, str] | None = None,
    expected_base_tree_sha256: str | None = None,
) -> SafeResume:
    """Verify one safetensors weight file and canonical safe-resume metadata."""
    _assert_applied(applied, environ)
    if not _binding._is_hash(expected_tree_sha256):
        _fail('resume_declaration_invalid')
    initializer = {
        'model_id': 'safe-resume',
        'revision': '0' * 40,
        'sha256': '0' * 64,
        'tree_sha256': expected_tree_sha256,
    }
    fresh = _fresh_tree(path, initializer)
    files = _files(fresh)
    _check_entries(files)
    by_name = {entry.path: entry for entry in files}
    if set(by_name) != {'resume.json', 'weights.safetensors'}:
        _fail('resume_files_invalid')
    payload = _read_entry(Path(path) / 'resume.json', by_name['resume.json'], 'resume_metadata_invalid')
    metadata = _strict_json(payload, 'resume_metadata_invalid')
    if set(metadata) != _RESUME_KEYS or _canonical(metadata) != payload:
        _fail('resume_metadata_invalid')
    if metadata['schema_version'] != 'qalam-safe-resume/1':
        _fail('resume_metadata_invalid')
    if type(metadata['step']) is not int or metadata['step'] < 0:
        _fail('resume_metadata_invalid')
    if not isinstance(metadata['parent_run_id'], str) or _RUN_ID.fullmatch(metadata['parent_run_id']) is None:
        _fail('resume_metadata_invalid')
    if not _binding._is_hash(metadata['base_tree_sha256']):
        _fail('resume_metadata_invalid')
    if (
        expected_base_tree_sha256 is not None
        and metadata['base_tree_sha256'] != expected_base_tree_sha256
    ):
        _fail('resume_base_mismatch')
    if metadata['weights_sha256'] != by_name['weights.safetensors'].sha256:
        _fail('resume_weights_mismatch')
    resume = SafeResume(path, expected_tree_sha256, payload, metadata['weights_sha256'], '')
    resume = SafeResume(
        resume.path,
        resume.tree_sha256,
        resume.metadata_bytes,
        resume.weights_sha256,
        _digest(_resume_object(resume)),
    )
    return _validate_resume(resume)


def _load_offline_resume(
    path: str,
    expected_tree_sha256: str,
    applied: _environment.AppliedEnvironment,
    loader: Any,
    environ: dict[str, str] | None = None,
    expected_base_tree_sha256: str | None = None,
) -> Any:
    """Phase 8-only safe resume call after authorization and one-shot consume."""
    if not callable(loader):
        _fail('resume_loader_invalid')
    first = inspect_resume_tree(
        path,
        expected_tree_sha256,
        applied,
        environ,
        expected_base_tree_sha256,
    )
    _assert_applied(applied, environ)
    second = inspect_resume_tree(
        path,
        expected_tree_sha256,
        applied,
        environ,
        expected_base_tree_sha256,
    )
    if first.inspection_sha256 != second.inspection_sha256:
        _fail('resume_tree_changed')
    try:
        return loader(
            str(Path(path) / 'weights.safetensors'),
            json.loads(second.metadata_bytes.decode('utf-8')),
        )
    except Exception:
        _fail('resume_loader_failed')
    raise AssertionError('unreachable')
