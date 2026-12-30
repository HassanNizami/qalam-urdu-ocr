"""Inventory-addressed training records and a frozen, self-contained context.

Phase 3 binds the exact membership of one verified Phase 1 training-input match
report and the verified raw label/manifest text to the canonical Phase 2
effective-config artifact.  It produces frozen, by-value records and a canonical
wire context that embeds both source artifacts, every bound file, every raw
record text, and a digest over all of them.

This module is standard library only and never imports ``qalam_ocr`` or any
heavy dependency.  :func:`build_bound_inventory` is the only function that
touches the filesystem, and it reads only direct label sidecars and manifest
files, always through the binder's no-follow hashed read helper with
``collect=True``.  It never opens an image, never enumerates a directory, and
never consults the environment or the current directory.  It does not apply
EVAL normalization, collapse/length filtering, ``limit``, ``real_repeat``,
augmentation, or image decoding: those remain explicit downstream consumption
behavior and are neither duplicated nor bypassed here.

:func:`parse_bound_inventory`, :func:`canonical_context_bytes`, and
:func:`records_for_split` are pure: they perform no filesystem or environment
access, recompute every source, membership, record, and context digest instead
of trusting a stored one, and reconstruct the same frozen objects.

The context describes one observed snapshot; it is not continuous monitoring.
A label or manifest changed after the report is denied here against the bound
entry.  A changed image is detected only by a fresh binder report or by Phase 4
at decode: Phase 3 alone cannot observe an image mutation it never reads.
Consumers must securely reopen and verify the roots in Phase 4; this module
deliberately stores no file descriptor.

The context is integrity evidence, not authenticated owner authorization.  It
contains no ``training_allowed`` or permission field and makes no trust claim.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import binding as _binding
from . import effective_config as _effective

__all__ = [
    'SPLITS',
    'BoundFile',
    'BoundInventory',
    'InventoryError',
    'InventoryRecord',
    'build_bound_inventory',
    'canonical_context_bytes',
    'parse_bound_inventory',
    'records_for_split',
]

SCHEMA_VERSION = 'qalam-train-bound-inventory/1'
SPLITS = ('train', 'val')

_DIGEST_RE = re.compile(r'^[0-9a-f]{64}$')
_BASE64_RE = re.compile(r'^[A-Za-z0-9+/]*={0,2}$')
_IMAGE_SUFFIXES = _binding._IMAGE_SUFFIXES
_SPLIT_COMPONENTS = _binding._SPLIT_COMPONENTS

_INVENTORY_ROLES = frozenset(
    {'train_image', 'val_image', 'train_label', 'val_label', 'orphan_label', 'manifest_image'}
)
_IMAGE_ROLES = frozenset({'train_image', 'val_image', 'manifest_image'})
_SPLIT_IMAGE_ROLES = frozenset({'train_image', 'val_image'})
_LABEL_ROLES = frozenset({'train_label', 'val_label'})
_FILE_ROLES = _INVENTORY_ROLES | {'manifest'}

_BOUND_FILE_KEYS = frozenset({'path', 'size', 'sha256', 'roles'})
_RECORD_KEYS = frozenset(
    {
        'kind',
        'dataset',
        'split',
        'image',
        'text',
        'text_sha256',
        'label',
        'manifest',
        'row_index',
        'row_sha256',
        'reference_sha256',
        'record_sha256',
    }
)
_CONTEXT_KEYS = frozenset(
    {
        'schema_version',
        'effective_config_b64',
        'binding_report_b64',
        'effective_config_sha256',
        'binding_report_sha256',
        'runtime_spec_sha256',
        'inventory_sha256',
        'manifest_sha256',
        'files',
        'records',
        'context_sha256',
    }
)
_CONTEXT_DIGEST_KEYS = (
    'effective_config_sha256',
    'binding_report_sha256',
    'runtime_spec_sha256',
    'inventory_sha256',
    'manifest_sha256',
    'context_sha256',
)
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
_INVENTORY_ENTRY_KEYS = frozenset({'path', 'roles', 'size', 'sha256'})
_MANIFEST_ENTRY_KEYS = frozenset({'path', 'size', 'sha256', 'rows'})
_MANIFEST_ROW_KEYS = frozenset(
    {'index', 'row_sha256', 'reference_sha256', 'image_path', 'image_sha256'}
)
_SYNTH_KEYS = frozenset({'declared', 'roots'})
_WRAPPED_REPORT_KEYS = _binding._STABLE_REPORT_KEYS | {'local_base'}
_REPORT_DIGEST_KEYS = (
    'config_sha256',
    'effective_config_sha256',
    'inventory_sha256',
    'manifest_sha256',
    'resume_sha256',
    'binding_sha256',
)

_MAX_SOURCE_BYTES = 16 * 1024 * 1024
_MAX_WIRE_BYTES = 64 * 1024 * 1024
_MAX_FILE_PATH = 4096
_MAX_REPORT_DEPTH = 64


class InventoryError(ValueError):
    """A fail-closed inventory error carrying one stable, sanitized reason code."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(reason_code: str) -> None:
    raise InventoryError(reason_code)


# --------------------------------------------------------------------------
# Canonical JSON and Base64 helpers
# --------------------------------------------------------------------------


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
        _fail('context_not_serializable')
    raise AssertionError('unreachable')


def _digest_canonical(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _base64_encode(payload: bytes) -> str:
    return base64.b64encode(payload).decode('ascii')


def _base64_decode(value: object, reason_code: str) -> bytes:
    if type(value) is not str or not value or len(value) % 4 or _BASE64_RE.fullmatch(value) is None:
        _fail(reason_code)
    try:
        payload = base64.b64decode(value.encode('ascii'), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError):
        _fail(reason_code)
    if _base64_encode(payload) != value:
        _fail(reason_code)
    return payload


def _strict_parse(payload: bytes, prefix: str) -> object:
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        _fail(prefix + '_utf8_invalid')
    reasons: set[str] = set()
    document = _binding._parse_json_text(text, prefix, reasons)
    if document is None and reasons:
        if prefix + '_duplicate_key' in reasons:
            _fail(prefix + '_duplicate_key')
        if prefix + '_nonfinite' in reasons:
            _fail(prefix + '_nonfinite')
        if prefix + '_text_invalid' in reasons:
            _fail('context_text_invalid')
        _fail(prefix + '_json_invalid')
    return document


def _is_digest(value: object) -> bool:
    return type(value) is str and _DIGEST_RE.fullmatch(value) is not None


def _without(value: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {name: item for name, item in value.items() if name not in keys}


# --------------------------------------------------------------------------
# Frozen data types
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BoundFile:
    """One verified inventory file: absolute normalized path, size, hash, roles."""

    path: str
    size: int
    sha256: str
    roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InventoryRecord:
    """One verified raw record; ``text`` is the raw label reference, not EVAL text."""

    kind: str
    dataset: str
    split: str
    image: BoundFile
    text: str
    text_sha256: str
    label: BoundFile | None
    manifest: BoundFile | None
    row_index: int | None
    row_sha256: str | None
    reference_sha256: str | None
    record_sha256: str


@dataclass(frozen=True, slots=True)
class BoundInventory:
    """One frozen context: both source artifacts, files, records, and digests."""

    effective_config_bytes: bytes
    binding_report_bytes: bytes
    files: tuple[BoundFile, ...]
    records: tuple[InventoryRecord, ...]
    effective_artifact_sha256: str
    binding_report_sha256: str
    runtime_spec_sha256: str
    inventory_sha256: str
    manifest_sha256: str
    context_sha256: str


# --------------------------------------------------------------------------
# Canonical objects and digests
# --------------------------------------------------------------------------


def _file_object(value: BoundFile) -> dict[str, Any]:
    return {
        'path': value.path,
        'size': value.size,
        'sha256': value.sha256,
        'roles': list(value.roles),
    }


def _record_object(record: InventoryRecord) -> dict[str, Any]:
    return {
        'kind': record.kind,
        'dataset': record.dataset,
        'split': record.split,
        'image': _file_object(record.image),
        'text': record.text,
        'text_sha256': record.text_sha256,
        'label': None if record.label is None else _file_object(record.label),
        'manifest': None if record.manifest is None else _file_object(record.manifest),
        'row_index': record.row_index,
        'row_sha256': record.row_sha256,
        'reference_sha256': record.reference_sha256,
    }


def _record_digest(record: InventoryRecord) -> str:
    return _digest_canonical(_record_object(record))


def _context_object(context: BoundInventory) -> dict[str, Any]:
    return {
        'schema_version': SCHEMA_VERSION,
        'effective_config_b64': _base64_encode(context.effective_config_bytes),
        'binding_report_b64': _base64_encode(context.binding_report_bytes),
        'effective_config_sha256': context.effective_artifact_sha256,
        'binding_report_sha256': context.binding_report_sha256,
        'runtime_spec_sha256': context.runtime_spec_sha256,
        'inventory_sha256': context.inventory_sha256,
        'manifest_sha256': context.manifest_sha256,
        'files': [_file_object(value) for value in context.files],
        'records': [
            {**_record_object(record), 'record_sha256': record.record_sha256}
            for record in context.records
        ],
    }


def _wire_object(context: BoundInventory) -> dict[str, Any]:
    return {**_context_object(context), 'context_sha256': context.context_sha256}


def _context_digest(context: BoundInventory) -> str:
    return _digest_canonical(_context_object(context))


# --------------------------------------------------------------------------
# Leaf validation (shared by builder and parser)
# --------------------------------------------------------------------------


def _validate_absolute(value: object, reason_code: str) -> str:
    """Validate one absolute, normalized path with no unsafe components."""
    if type(value) is not str:
        _fail(reason_code)
    if not value or len(value) > _MAX_FILE_PATH or chr(0) in value:
        _fail(reason_code)
    if not _binding._strict_text(value):
        _fail(reason_code)
    try:
        if len(value.encode('utf-8')) > _MAX_FILE_PATH:
            _fail(reason_code)
    except UnicodeEncodeError:
        _fail(reason_code)
    if os.name != 'posix':
        _fail('platform_unsupported')
    if not value.startswith('/'):
        _fail(reason_code)
    if value.startswith('//') and not value.startswith('///'):
        _fail(reason_code)
    try:
        if os.path.normpath(value) != value:
            _fail(reason_code)
    except (OSError, ValueError):
        _fail(reason_code)
    if '/' + '..' + '/' in value or value.endswith('/..'):
        _fail(reason_code)
    return value


def _validate_path(value: object, reason_code: str) -> str:
    """Validate one bound file path; locked and test components deny."""
    text = _validate_absolute(value, reason_code)
    for part in text.split('/'):
        if _binding._part_denied(part):
            _fail(reason_code + '_locked')
        if part.casefold() == 'test':
            _fail(reason_code + '_test')
    return text


def _validate_roles(roles: object, code: str) -> tuple[str, ...]:
    if type(roles) is not tuple or not roles:
        _fail(code + '_roles_invalid')
    if len(roles) > len(_FILE_ROLES) or len(set(roles)) != len(roles):
        _fail(code + '_roles_invalid')
    for role in roles:
        if type(role) is not str or role not in _FILE_ROLES:
            _fail(code + '_roles_invalid')
        if not role.isascii() or role.casefold() != role:
            _fail(code + '_roles_invalid')
    if tuple(sorted(roles)) != roles:
        _fail(code + '_roles_invalid')
    return roles


def _make_file(path: object, size: object, sha256: object, roles: object, code: str) -> BoundFile:
    if type(size) is not int or size < 0:
        _fail(code + '_size_invalid')
    if not _is_digest(sha256):
        _fail(code + '_hash_invalid')
    return BoundFile(
        path=_validate_path(path, code + '_path_invalid'),
        size=size,
        sha256=sha256,
        roles=_validate_roles(roles, code),
    )


def _validate_file(value: object, code: str) -> BoundFile:
    if type(value) is not BoundFile:
        _fail(code + '_invalid')
    return _make_file(value.path, value.size, value.sha256, value.roles, code)


def _validate_record(record: object) -> InventoryRecord:
    if type(record) is not InventoryRecord:
        _fail('record_type_invalid')
    kind = record.kind
    if type(kind) is not str or kind not in ('direct', 'manifest'):
        _fail('record_kind_invalid')
    if type(record.split) is not str or record.split not in SPLITS:
        _fail('record_split_invalid')
    image = _validate_file(record.image, 'record_image')
    label = None if record.label is None else _validate_file(record.label, 'record_label')
    manifest = None if record.manifest is None else _validate_file(record.manifest, 'record_manifest')

    if kind == 'direct':
        if manifest is not None:
            _fail('record_manifest_forbidden')
        if record.row_index is not None or record.row_sha256 is not None:
            _fail('record_row_forbidden')
        if record.reference_sha256 is not None:
            _fail('record_reference_forbidden')
        if label is None:
            _fail('record_label_required')
        if type(record.dataset) is not str or not record.dataset:
            _fail('record_dataset_invalid')
        split = record.split
        direct_role = split + '_image'
        if direct_role not in image.roles or not set(image.roles) <= {
            direct_role,
            'manifest_image',
        }:
            _fail('record_image_role_invalid')
        if label.roles != (split + '_label',):
            _fail('record_label_role_invalid')
        if Path(label.path).parent.name != 'labels':
            _fail('record_label_path_invalid')
        if Path(label.path).name != Path(image.path).stem + '.txt':
            _fail('record_label_path_invalid')
    else:
        if record.dataset != '':
            _fail('record_dataset_forbidden')
        if label is not None:
            _fail('record_label_forbidden')
        if manifest is None:
            _fail('record_manifest_required')
        if manifest.roles != ('manifest',):
            _fail('record_manifest_role_invalid')
        if Path(manifest.path).name != 'images.jsonl':
            _fail('record_manifest_path_invalid')
        if type(record.row_index) is not int or record.row_index < 0:
            _fail('record_row_invalid')
        if not _is_digest(record.row_sha256) or not _is_digest(record.reference_sha256):
            _fail('record_row_invalid')
        if 'manifest_image' not in image.roles or not set(image.roles) <= {
            'manifest_image',
            record.split + '_image',
        }:
            _fail('record_image_role_invalid')

    if type(record.text) is not str or not _binding._strict_text(record.text):
        _fail('record_text_invalid')
    if record.text_sha256 != _digest_text(record.text):
        _fail('record_text_digest_mismatch')
    if not _is_digest(record.record_sha256):
        _fail('record_digest_invalid')
    if record.record_sha256 != _record_digest(record):
        _fail('record_digest_mismatch')
    return record


# --------------------------------------------------------------------------
# Phase 2 effective-config source
# --------------------------------------------------------------------------


def _parse_effective(payload: object) -> dict[str, Any]:
    if type(payload) is not bytes or not payload or len(payload) > _MAX_SOURCE_BYTES:
        _fail('effective_config_bytes_invalid')
    try:
        artifact = _effective.parse_effective_config(payload)
        canonical = _effective.canonical_effective_config_bytes(artifact)
    except _effective.EffectiveConfigError:
        _fail('effective_config_invalid')
    if canonical != payload:
        _fail('effective_config_noncanonical')
    if set(artifact.keys()) != _ARTIFACT_KEYS:
        _fail('effective_config_invalid')
    return artifact


# --------------------------------------------------------------------------
# Phase 1 binding-report source
# --------------------------------------------------------------------------


def _copy_json(value: object, _active: set[int] | None = None, _depth: int = 0) -> Any:
    """Deep-copy a JSON-shaped value, rejecting cycles and excessive depth."""
    if _depth > 64:
        _fail('report_invalid')
    if isinstance(value, Mapping):
        active = set() if _active is None else _active
        marker = id(value)
        if marker in active:
            _fail('report_invalid')
        active.add(marker)
        try:
            out: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    _fail('report_invalid')
                out[key] = _copy_json(item, active, _depth + 1)
            return out
        finally:
            active.remove(marker)
    if isinstance(value, (list, tuple)):
        active = set() if _active is None else _active
        marker = id(value)
        if marker in active:
            _fail('report_invalid')
        active.add(marker)
        try:
            return [_copy_json(item, active, _depth + 1) for item in value]
        finally:
            active.remove(marker)
    return value


def _validate_synth(report_synth: object) -> None:
    if not isinstance(report_synth, dict) or set(report_synth.keys()) != _SYNTH_KEYS:
        _fail('report_fields_invalid')
    roots = report_synth['roots']
    if type(roots) is not list:
        _fail('report_synth_roots_invalid')
    for root in roots:
        _validate_absolute(root, 'report_synth_roots_invalid')
    if roots != sorted(roots) or len(set(roots)) != len(roots):
        _fail('report_synth_roots_invalid')
    declared = report_synth['declared']
    if declared is None:
        if roots:
            _fail('report_synth_roots_invalid')
        return
    if type(declared) is not str:
        _fail('report_synth_roots_invalid')
    segments = declared.split(os.pathsep)
    normalized: list[str] = []
    for segment in segments:
        if (
            not segment
            or not _binding._strict_text(segment)
            or not segment.startswith('/')
            or (segment.startswith('//') and not segment.startswith('///'))
        ):
            _fail('report_synth_roots_invalid')
        normalized_segment = os.path.normpath(segment)
        _validate_absolute(normalized_segment, 'report_synth_roots_invalid')
        normalized.append(normalized_segment)
    if len(set(normalized)) != len(normalized) or sorted(normalized) != roots:
        _fail('report_synth_roots_invalid')


def _validate_report_config(report: Mapping[str, Any]) -> None:
    config = report['config']
    if (
        not isinstance(config, dict)
        or set(config.keys()) != _binding._CONFIG_FIELD_SET
        or not _binding._tree_text_valid(config)
    ):
        _fail('report_config_invalid')
    try:
        config_bytes = _binding._canonical_bytes(config)
        normalized, reasons = _binding._validate_config(json.loads(config_bytes))
    except (TypeError, ValueError, RecursionError):
        _fail('report_config_invalid')
    if reasons or _binding._canonical_bytes(normalized) != config_bytes:
        _fail('report_config_invalid')
    if hashlib.sha256(config_bytes).hexdigest() != report['config_sha256']:
        _fail('report_config_digest_mismatch')
    if _binding._sha256_canonical(config) != report['effective_config_sha256']:
        _fail('report_effective_digest_mismatch')


def _validate_report_entries(report: Mapping[str, Any]) -> None:
    inventory = report['inventory']
    manifests = report['manifests']
    if type(inventory) is not list or type(manifests) is not list:
        _fail('report_inventory_invalid')
    _validate_inventory_entries(inventory)
    _validate_manifest_entries(manifests)
    if set(entry['path'] for entry in inventory) & set(entry['path'] for entry in manifests):
        _fail('report_membership_overlap')
    if _binding._sha256_canonical(inventory) != report['inventory_sha256']:
        _fail('report_inventory_digest_mismatch')
    if _binding._sha256_canonical(manifests) != report['manifest_sha256']:
        _fail('report_manifest_digest_mismatch')
    stable = _without(report, 'binding_sha256', 'decision', 'reason_codes')
    if _binding._sha256_canonical(stable) != report['binding_sha256']:
        _fail('report_binding_digest_mismatch')


def _parse_report(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        _fail('report_not_object')
    document = _copy_json(value)
    if set(document.keys()) not in (_binding._STABLE_REPORT_KEYS, _WRAPPED_REPORT_KEYS):
        _fail('report_fields_invalid')
    if not _binding._tree_text_valid(document):
        _fail('report_invalid')
    try:
        _binding._canonical_bytes(document)
    except (TypeError, ValueError, RecursionError):
        _fail('report_invalid')
    if document['schema_version'] != _binding.SCHEMA_VERSION:
        _fail('report_schema_invalid')
    if document['stage'] not in ('sft', 'grpo'):
        _fail('report_stage_invalid')
    if document['decision'] != 'match':
        _fail('report_not_match')
    if document['reason_codes'] != []:
        _fail('report_reasons_present')
    _validate_absolute(document['data_root'], 'report_data_root_invalid')
    _validate_synth(document['synth_roots'])
    for key in _REPORT_DIGEST_KEYS:
        if not _is_digest(document[key]):
            _fail('report_digest_invalid')
    _validate_report_config(document)
    _validate_report_entries(document)
    if document.get('local_base') is not None and not isinstance(document['local_base'], dict):
        _fail('report_fields_invalid')
    return document


def _validate_inventory_entries(entries: Sequence[Any]) -> None:
    paths: list[str] = []
    label_roles: dict[str, set[str]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry.keys()) != _INVENTORY_ENTRY_KEYS:
            _fail('inventory_entry_invalid')
        path = _validate_path(entry['path'], 'inventory_entry_invalid')
        roles = entry['roles']
        if (
            type(roles) is not list
            or not roles
            or any(type(role) is not str or role not in _INVENTORY_ROLES for role in roles)
            or roles != sorted(set(roles))
        ):
            _fail('inventory_entry_invalid')
        if type(entry['size']) is not int or entry['size'] < 0 or not _is_digest(entry['sha256']):
            _fail('inventory_entry_invalid')
        image_roles = [role for role in roles if role in _IMAGE_ROLES]
        split_image_roles = [role for role in roles if role in _SPLIT_IMAGE_ROLES]
        plain_labels = [role for role in roles if role in _LABEL_ROLES]
        if len(split_image_roles) > 1:
            _fail('inventory_entry_split_ambiguous')
        if len(plain_labels) > 1:
            _fail('inventory_label_shared')
        if plain_labels and (image_roles or 'orphan_label' in roles):
            _fail('inventory_entry_role_conflict')
        for role in plain_labels:
            label_roles.setdefault(path, set()).add(role)
        paths.append(path)
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        _fail('inventory_order_invalid')


def _validate_manifest_entries(entries: Sequence[Any]) -> None:
    paths: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry.keys()) != _MANIFEST_ENTRY_KEYS:
            _fail('manifest_entry_invalid')
        path = _validate_path(entry['path'], 'manifest_entry_invalid')
        if Path(path).name != 'images.jsonl':
            _fail('manifest_entry_invalid')
        if type(entry['size']) is not int or entry['size'] < 0 or not _is_digest(entry['sha256']):
            _fail('manifest_entry_invalid')
        rows = entry['rows']
        if type(rows) is not list:
            _fail('manifest_entry_invalid')
        for position, row in enumerate(rows):
            if not isinstance(row, dict) or set(row.keys()) != _MANIFEST_ROW_KEYS:
                _fail('manifest_row_invalid')
            if type(row['index']) is not int or row['index'] != position:
                _fail('manifest_row_invalid')
            if not (
                _is_digest(row['row_sha256'])
                and _is_digest(row['reference_sha256'])
                and _is_digest(row['image_sha256'])
            ):
                _fail('manifest_row_invalid')
            _validate_path(row['image_path'], 'manifest_row_invalid')
        paths.append(path)
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        _fail('manifest_order_invalid')


def _same(first: object, second: object) -> bool:
    try:
        return _binding._canonical_bytes(first) == _binding._canonical_bytes(second)
    except (TypeError, ValueError, RecursionError):
        _fail('report_config_invalid')
    raise AssertionError('unreachable')


def _cross_bind(artifact: Mapping[str, Any], report: Mapping[str, Any]) -> None:
    """Require the report to describe exactly this effective artifact."""
    if report['stage'] != artifact['stage']:
        _fail('binding_report_stage_mismatch')
    if not _same(report['config'], artifact['config']):
        _fail('binding_report_config_mismatch')
    if report['config_sha256'] != artifact['effective_config_sha256']:
        _fail('binding_report_config_digest_mismatch')
    if report['config_sha256'] != _binding._sha256_canonical(artifact['config']):
        _fail('binding_report_config_bytes_mismatch')
    if report['effective_config_sha256'] != artifact['effective_config_sha256']:
        _fail('binding_report_effective_digest_mismatch')
    if report['data_root'] != artifact['data_root']:
        _fail('binding_report_data_root_mismatch')
    if report['synth_roots']['roots'] != artifact['synth_roots']:
        _fail('binding_report_synth_roots_mismatch')


# --------------------------------------------------------------------------
# Layout classification (no directory enumeration)
# --------------------------------------------------------------------------


def _split_components(parts: Sequence[str]) -> set[str]:
    return {part.casefold() for part in parts if part.casefold() in _SPLIT_COMPONENTS}


def _under(path: str, root: str) -> Path | None:
    try:
        return Path(path).relative_to(root)
    except ValueError:
        return None


def _classify_manifest(path: str, roots: Sequence[str]) -> str:
    """Return train, val, or splitless for a manifest path below one of *roots*."""
    for root in roots:
        relative_path = _under(path, root)
        if relative_path is None:
            continue
        components = _split_components(relative_path.parts)
        if 'test' in components:
            _fail('manifest_split_forbidden')
        if not components:
            return 'splitless'
        if components == {'train'}:
            return 'train'
        if components == {'val'}:
            return 'val'
        _fail('manifest_split_ambiguous')
    _fail('manifest_entry_outside_roots')
    raise AssertionError('unreachable')


def _classify_manifest_image(path: str, roots: Sequence[str]) -> str | None:
    """Return train/val from whole split components, or None when there are none."""
    for root in roots:
        relative_path = _under(path, root)
        if relative_path is None:
            continue
        components = _split_components(relative_path.parts)
        if not components:
            return None
        if len(components) == 1 and components <= {'train', 'val'}:
            return next(iter(components))
        _fail('manifest_image_split_ambiguous')
    _fail('inventory_entry_outside_roots')
    raise AssertionError('unreachable')


def _direct_layout(image_path: str, split: str, data_root: str) -> tuple[str, str]:
    """Return (dataset_dir, file_name) for one direct image, or deny."""
    in_root = Path(image_path).is_relative_to(data_root)
    relative = Path(image_path).relative_to(data_root).parts if in_root else ()
    if len(relative) == 2 and relative[0] == split:
        dataset_dir = data_root
    elif len(relative) == 3 and relative[1] == split:
        dataset_dir = os.path.join(data_root, relative[0])
    else:
        _fail('direct_image_layout_invalid')
    name = relative[-1]
    if Path(name).suffix.lower() not in _IMAGE_SUFFIXES:
        _fail('direct_image_layout_invalid')
    return dataset_dir, name


# --------------------------------------------------------------------------
# Manifest rows
# --------------------------------------------------------------------------


def _parse_rows(payload: bytes) -> list[dict[str, Any]]:
    """Parse nonblank JSONL rows exactly as the binder does; keep raw identity."""
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        _fail('manifest_utf8_invalid')
    rows: list[dict[str, Any]] = []
    for raw in text.split('\n'):
        line = raw[:-1] if raw.endswith('\r') else raw
        if not line.strip():
            continue
        if chr(0xFFFD) in line:
            _fail('manifest_utf8_invalid')
        reasons: set[str] = set()
        document = _binding._parse_json_text(line, 'manifest', reasons)
        if document is None:
            if 'manifest_duplicate_key' in reasons:
                _fail('manifest_row_duplicate_key')
            _fail('manifest_row_invalid')
        if not isinstance(document, dict):
            _fail('manifest_row_invalid')
        reference = document.get('reference')
        image = document.get('image')
        if not _binding._is_text(reference) or not _binding._is_text(image):
            _fail('manifest_row_invalid')
        try:
            row_bytes = line.encode('utf-8')
        except UnicodeEncodeError:
            _fail('manifest_row_invalid')
        rows.append(
            {
                'row_sha256': hashlib.sha256(row_bytes).hexdigest(),
                'reference_sha256': _digest_text(reference),
                'reference': reference,
                'image': image,
            }
        )
    return rows


def _verified_read(path: str, reason_code: str) -> bytes:
    """No-follow collected read; size/hash are checked against the bound entry."""
    reasons: set[str] = set()
    try:
        raw = _binding._read_hashed(Path(path), 'inventory', reasons, collect=True)
    except Exception:
        _fail(reason_code)
    if not isinstance(raw, dict):
        _fail(reason_code)
    payload = raw.get('bytes')
    if type(payload) is not bytes:
        _fail(reason_code)
    if raw.get('size') != len(payload):
        _fail(reason_code)
    if not _is_digest(raw.get('sha256')) or raw.get('sha256') != hashlib.sha256(payload).hexdigest():
        _fail(reason_code)
    return payload


def _read_label(path: str, entry: Mapping[str, Any]) -> str:
    payload = _verified_read(path, 'label_read_failed')
    if len(payload) != entry['size'] or hashlib.sha256(payload).hexdigest() != entry['sha256']:
        _fail('label_changed')
    try:
        return payload.decode('utf-8-sig')
    except UnicodeDecodeError:
        _fail('label_utf8_invalid')
    raise AssertionError('unreachable')


# --------------------------------------------------------------------------
# Expected record set (shared by builder verification and parser validation)
# --------------------------------------------------------------------------


def _direct_identity(
    dataset: str, split: str, image: BoundFile, label: BoundFile
) -> InventoryRecord:
    digest = label.sha256
    return InventoryRecord(
        kind='direct',
        dataset=dataset,
        split=split,
        image=image,
        text='',
        text_sha256=digest,
        label=label,
        manifest=None,
        row_index=None,
        row_sha256=None,
        reference_sha256=None,
        record_sha256='',
    )


def _manifest_identity(
    split: str, image: BoundFile, manifest: BoundFile, row: Mapping[str, Any]
) -> InventoryRecord:
    return InventoryRecord(
        kind='manifest',
        dataset='',
        split=split,
        image=image,
        text='',
        text_sha256='',
        label=None,
        manifest=manifest,
        row_index=row['index'],
        row_sha256=row['row_sha256'],
        reference_sha256=row['reference_sha256'],
        record_sha256='',
    )


def _identity_compare(record: InventoryRecord) -> dict[str, Any]:
    """Identity fields that raw text, digests, or binders can change."""
    return {
        'kind': record.kind,
        'dataset': record.dataset,
        'split': record.split,
        'image': _file_object(record.image),
        'label': None if record.label is None else _file_object(record.label),
        'manifest': None if record.manifest is None else _file_object(record.manifest),
        'row_index': record.row_index,
        'row_sha256': record.row_sha256,
        'reference_sha256': record.reference_sha256,
    }


def _ordered(records: Sequence[InventoryRecord]) -> list[InventoryRecord]:
    out: list[InventoryRecord] = []
    for split in SPLITS:
        direct = [r for r in records if r.kind == 'direct' and r.split == split]
        direct.sort(key=lambda r: (r.dataset, Path(r.image.path).name))
        manifest = [r for r in records if r.kind == 'manifest' and r.split == split]
        manifest.sort(key=lambda r: (r.manifest.path if r.manifest else '', r.row_index or 0))
        out.extend(direct)
        out.extend(manifest)
    return out


def _plan_records(
    artifact: Mapping[str, Any],
    report: Mapping[str, Any],
    files: Mapping[str, BoundFile],
) -> list[InventoryRecord]:
    """Every record the verified sources imply, in canonical bound order.

    Uses only report membership, bound file identities, and manifest row
    identities: no raw text is needed, so the parser can apply the identical
    rule set without touching the filesystem.
    """
    data_root = artifact['data_root']
    roots = [data_root, *artifact['synth_roots']]
    inventory = {entry['path']: entry for entry in report['inventory']}
    records: list[InventoryRecord] = []
    for path in sorted(inventory):
        roles = inventory[path]['roles']
        if not any(role in _SPLIT_IMAGE_ROLES for role in roles):
            continue
        for split in SPLITS:
            if split + '_image' not in roles:
                continue
            dataset_dir, name = _direct_layout(path, split, data_root)
            dataset = Path(dataset_dir).name
            if not dataset:
                _fail('direct_dataset_invalid')
            label_path = os.path.join(dataset_dir, 'labels', Path(name).stem + '.txt')
            label_entry = inventory.get(label_path)
            if label_entry is None or split + '_label' not in label_entry['roles']:
                _fail('direct_label_missing')
            records.append(
                _direct_identity(dataset, split, files[path], files[label_path])
            )
    for entry in report['manifests']:
        path = entry['path']
        split = _classify_manifest(path, roots)
        for row in entry['rows']:
            target = inventory.get(row['image_path'])
            if target is None or 'manifest_image' not in target['roles']:
                _fail('manifest_image_unbound')
            if target['sha256'] != row['image_sha256']:
                _fail('manifest_image_changed')
            image_split = _classify_manifest_image(row['image_path'], roots)
            if image_split is None:
                selected = SPLITS if split == 'splitless' else (split,)
            elif split != 'splitless' and image_split != split:
                _fail('manifest_image_split_mismatch')
            else:
                selected = (image_split,)
            for target_split in selected:
                records.append(
                    _manifest_identity(
                        target_split, files[row['image_path']], files[path], row
                    )
                )
    return _ordered(records)


def _files_from_report(report: Mapping[str, Any]) -> dict[str, BoundFile]:
    files: dict[str, BoundFile] = {}
    for entry in report['inventory']:
        files[entry['path']] = BoundFile(
            path=entry['path'],
            size=entry['size'],
            sha256=entry['sha256'],
            roles=tuple(entry['roles']),
        )
    for entry in report['manifests']:
        files[entry['path']] = BoundFile(
            path=entry['path'], size=entry['size'], sha256=entry['sha256'], roles=('manifest',)
        )
    return files


def _verify_roots_and_membership(artifact: Mapping[str, Any], report: Mapping[str, Any]) -> None:
    roots = [artifact['data_root'], *artifact['synth_roots']]
    inventory = {entry['path']: entry for entry in report['inventory']}
    for entry in report['inventory']:
        if not any(Path(entry['path']).is_relative_to(root) for root in roots):
            _fail('inventory_entry_outside_roots')
    for entry in report['manifests']:
        if not any(Path(entry['path']).is_relative_to(root) for root in roots):
            _fail('manifest_entry_outside_roots')
    if not any('train_image' in entry['roles'] for entry in inventory.values()):
        _fail('train_empty')
    expected_labels: set[str] = set()
    for path, entry in inventory.items():
        for split in SPLITS:
            if split + '_image' not in entry['roles']:
                continue
            dataset_dir, name = _direct_layout(path, split, artifact['data_root'])
            expected_labels.add(os.path.join(dataset_dir, 'labels', Path(name).stem + '.txt'))
    for path, entry in inventory.items():
        if any(role in _LABEL_ROLES for role in entry['roles']) and path not in expected_labels:
            _fail('inventory_label_unbound')
    referenced: set[str] = set()
    for entry in report['manifests']:
        for row in entry['rows']:
            referenced.add(row['image_path'])
    for path, entry in inventory.items():
        if 'manifest_image' in entry['roles'] and path not in referenced:
            _fail('manifest_image_unbound')


# --------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------


def _record(
    *,
    kind: str,
    dataset: str,
    split: str,
    image: BoundFile,
    text: str,
    label: BoundFile | None,
    manifest: BoundFile | None,
    row: Mapping[str, Any] | None,
) -> InventoryRecord:
    record = InventoryRecord(
        kind=kind,
        dataset=dataset,
        split=split,
        image=image,
        text=text,
        text_sha256=_digest_text(text),
        label=label,
        manifest=manifest,
        row_index=None if row is None else row['index'],
        row_sha256=None if row is None else row['row_sha256'],
        reference_sha256=None if row is None else row['reference_sha256'],
        record_sha256='',
    )
    return _checked(dataclasses.replace(record, record_sha256=_record_digest(record)))


def _checked(record: InventoryRecord) -> InventoryRecord:
    return _validate_record(record)


def build_bound_inventory(
    effective_config_bytes: bytes, binding_report: Mapping
) -> BoundInventory:
    """Bind verified report membership and raw label/manifest text into a context.

    Reads only direct label sidecars and manifest files, each through the
    binder's no-follow hashed read helper.  Never opens an image, enumerates a
    directory, or consults ``os.environ``.
    """
    artifact = _parse_effective(effective_config_bytes)
    report = _parse_report(binding_report)
    _cross_bind(artifact, report)
    _verify_roots_and_membership(artifact, report)
    report_bytes = _binding._canonical_bytes(report)
    files = _files_from_report(report)
    plan = _plan_records(artifact, report, files)
    inventory = {entry['path']: entry for entry in report['inventory']}
    manifests = {entry['path']: entry for entry in report['manifests']}

    texts: dict[str, str] = {}
    for record in plan:
        if record.kind == 'direct' and record.label is not None:
            if record.label.path not in texts:
                texts[record.label.path] = _read_label(
                    record.label.path, inventory[record.label.path]
                )
    for path in sorted(manifests):
        entry = manifests[path]
        payload = _verified_read(path, 'manifest_read_failed')
        if len(payload) != entry['size'] or hashlib.sha256(payload).hexdigest() != entry['sha256']:
            _fail('manifest_changed')
        rows = _parse_rows(payload)
        if len(rows) != len(entry['rows']):
            _fail('manifest_row_count_mismatch')
        for report_row, row in zip(entry['rows'], rows, strict=True):
            if row['row_sha256'] != report_row['row_sha256']:
                _fail('manifest_row_changed')
            if row['reference_sha256'] != report_row['reference_sha256']:
                _fail('manifest_reference_changed')
            texts['manifest:' + path + ':' + str(report_row['index'])] = row['reference']

    records: list[InventoryRecord] = []
    for identity in plan:
        if identity.kind == 'direct':
            assert identity.label is not None
            records.append(
                _record(
                    kind='direct',
                    dataset=identity.dataset,
                    split=identity.split,
                    image=identity.image,
                    text=texts[identity.label.path],
                    label=identity.label,
                    manifest=None,
                    row=None,
                )
            )
        else:
            assert identity.manifest is not None and identity.row_index is not None
            key = 'manifest:' + identity.manifest.path + ':' + str(identity.row_index)
            records.append(
                _record(
                    kind='manifest',
                    dataset='',
                    split=identity.split,
                    image=identity.image,
                    text=texts[key],
                    label=None,
                    manifest=identity.manifest,
                    row={
                        'index': identity.row_index,
                        'row_sha256': identity.row_sha256,
                        'reference_sha256': identity.reference_sha256,
                    },
                )
            )
    return _assemble(
        effective_config_bytes,
        report_bytes,
        tuple(files[path] for path in sorted(files)),
        tuple(records),
    )


def _assemble(
    effective_bytes: bytes,
    report_bytes: bytes,
    files: tuple[BoundFile, ...],
    records: tuple[InventoryRecord, ...],
) -> BoundInventory:
    artifact = _parse_effective(effective_bytes)
    report = _parse_report(_strict_parse(report_bytes, 'report'))
    draft = BoundInventory(
        effective_config_bytes=effective_bytes,
        binding_report_bytes=report_bytes,
        files=files,
        records=records,
        effective_artifact_sha256=hashlib.sha256(effective_bytes).hexdigest(),
        binding_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        runtime_spec_sha256=artifact['runtime_spec_sha256'],
        inventory_sha256=report['inventory_sha256'],
        manifest_sha256=report['manifest_sha256'],
        context_sha256='',
    )
    draft = dataclasses.replace(draft, context_sha256=_context_digest(draft))
    return _validate_context(draft)


# --------------------------------------------------------------------------
# Full context validation (pure)
# --------------------------------------------------------------------------


def _validate_context(context: object) -> BoundInventory:
    """Fully validate a context and return its frozen canonical copy."""
    if type(context) is not BoundInventory:
        _fail('context_type_invalid')
    effective_bytes = context.effective_config_bytes
    report_bytes = context.binding_report_bytes
    if type(effective_bytes) is not bytes or type(report_bytes) is not bytes:
        _fail('context_source_invalid')
    artifact = _parse_effective(effective_bytes)
    if context.effective_artifact_sha256 != hashlib.sha256(effective_bytes).hexdigest():
        _fail('context_effective_digest_mismatch')
    if context.effective_artifact_sha256 == artifact['effective_config_sha256']:
        _fail('context_effective_digest_mismatch')
    if context.runtime_spec_sha256 != artifact['runtime_spec_sha256']:
        _fail('context_runtime_digest_mismatch')
    report_document = _strict_parse(report_bytes, 'report')
    report = _parse_report(report_document)
    if _binding._canonical_bytes(report) != report_bytes:
        _fail('report_noncanonical')
    _cross_bind(artifact, report)
    if context.binding_report_sha256 != hashlib.sha256(report_bytes).hexdigest():
        _fail('context_binding_digest_mismatch')
    if context.inventory_sha256 != report['inventory_sha256']:
        _fail('context_inventory_digest_mismatch')
    if context.manifest_sha256 != report['manifest_sha256']:
        _fail('context_manifest_digest_mismatch')
    _verify_roots_and_membership(artifact, report)

    if type(context.files) is not tuple or not context.files:
        _fail('context_files_invalid')
    files: dict[str, BoundFile] = {}
    previous = ''
    for value in context.files:
        checked = _validate_file(value, 'file')
        if checked.path in files:
            _fail('file_duplicate')
        if previous and checked.path <= previous:
            _fail('file_order_invalid')
        previous = checked.path
        files[checked.path] = checked
    expected_files = _files_from_report(report)
    if set(files) != set(expected_files):
        _fail('context_membership_mismatch')
    for path, expected in expected_files.items():
        if files[path] != expected:
            _fail('context_membership_mismatch')

    plan = _plan_records(artifact, report, expected_files)
    if type(context.records) is not tuple or len(context.records) != len(plan):
        _fail('context_records_mismatch')
    records: list[InventoryRecord] = []
    for expected, actual in zip(plan, context.records, strict=True):
        checked = _validate_record(actual)
        if _identity_compare(checked) != _identity_compare(expected):
            _fail('context_records_mismatch')
        records.append(checked)

    if not _is_digest(context.context_sha256):
        _fail('context_digest_invalid')
    wire = BoundInventory(
        effective_config_bytes=effective_bytes,
        binding_report_bytes=report_bytes,
        files=tuple(files[path] for path in sorted(files)),
        records=tuple(records),
        effective_artifact_sha256=context.effective_artifact_sha256,
        binding_report_sha256=context.binding_report_sha256,
        runtime_spec_sha256=context.runtime_spec_sha256,
        inventory_sha256=context.inventory_sha256,
        manifest_sha256=context.manifest_sha256,
        context_sha256=context.context_sha256,
    )
    if context.context_sha256 != _context_digest(wire):
        _fail('context_digest_mismatch')
    return wire


def canonical_context_bytes(context: BoundInventory) -> bytes:
    """Fully validate *context* and return its canonical self-contained wire bytes."""
    return _canonical(_wire_object(_validate_context(context)))


def records_for_split(context: BoundInventory, split: str) -> tuple[InventoryRecord, ...]:
    """Fully validate *context* and return that split's records in canonical order."""
    wire = _validate_context(context)
    if type(split) is not str or split not in SPLITS:
        _fail('split_invalid')
    return tuple(record for record in wire.records if record.split == split)


# --------------------------------------------------------------------------
# Strict wire parser (no filesystem or environment access)
# --------------------------------------------------------------------------


def _parse_bound_file(value: object, code: str) -> BoundFile:
    if not isinstance(value, dict) or set(value.keys()) != _BOUND_FILE_KEYS:
        _fail(code + '_invalid')
    roles = value['roles']
    if type(roles) is not list or any(type(role) is not str for role in roles):
        _fail(code + '_roles_invalid')
    return _make_file(value['path'], value['size'], value['sha256'], tuple(roles), code)


def _parse_record(value: object) -> InventoryRecord:
    if not isinstance(value, dict) or set(value.keys()) != _RECORD_KEYS:
        _fail('context_records_invalid')
    image = _parse_bound_file(value['image'], 'record_image')
    label = None if value['label'] is None else _parse_bound_file(value['label'], 'record_label')
    manifest = (
        None if value['manifest'] is None else _parse_bound_file(value['manifest'], 'record_manifest')
    )
    return InventoryRecord(
        kind=value['kind'],
        dataset=value['dataset'],
        split=value['split'],
        image=image,
        text=value['text'],
        text_sha256=value['text_sha256'],
        label=label,
        manifest=manifest,
        row_index=value['row_index'],
        row_sha256=value['row_sha256'],
        reference_sha256=value['reference_sha256'],
        record_sha256=value['record_sha256'],
    )


def parse_bound_inventory(payload: bytes) -> BoundInventory:
    """Strictly parse canonical wire bytes into a fully validated frozen context.

    Performs no filesystem or environment access.  Duplicate keys, non-finite
    numbers, invalid UTF-8, non-canonical encoding, non-canonical or ambiguous
    Base64, any stored digest that disagrees with recomputation, and every
    cross-binding inconsistency fail closed with a sanitized reason code.
    """
    if type(payload) is not bytes or not payload or len(payload) > _MAX_WIRE_BYTES:
        _fail('context_bytes_invalid')
    document = _strict_parse(payload, 'context')
    if not isinstance(document, dict):
        _fail('context_not_object')
    if set(document.keys()) != _CONTEXT_KEYS:
        _fail('context_fields_invalid')
    if document['schema_version'] != SCHEMA_VERSION:
        _fail('context_schema_invalid')
    effective_bytes = _base64_decode(document['effective_config_b64'], 'context_source_invalid')
    report_bytes = _base64_decode(document['binding_report_b64'], 'context_source_invalid')
    for key in _CONTEXT_DIGEST_KEYS:
        if not _is_digest(document[key]):
            _fail('context_digest_invalid')
    raw_files = document['files']
    raw_records = document['records']
    if type(raw_files) is not list:
        _fail('context_files_invalid')
    if type(raw_records) is not list:
        _fail('context_records_invalid')
    context = BoundInventory(
        effective_config_bytes=effective_bytes,
        binding_report_bytes=report_bytes,
        files=tuple(_parse_bound_file(item, 'file') for item in raw_files),
        records=tuple(_parse_record(item) for item in raw_records),
        effective_artifact_sha256=document['effective_config_sha256'],
        binding_report_sha256=document['binding_report_sha256'],
        runtime_spec_sha256=document['runtime_spec_sha256'],
        inventory_sha256=document['inventory_sha256'],
        manifest_sha256=document['manifest_sha256'],
        context_sha256=document['context_sha256'],
    )
    wire = _validate_context(context)
    if _canonical(_wire_object(wire)) != payload:
        _fail('context_noncanonical')
    return wire
