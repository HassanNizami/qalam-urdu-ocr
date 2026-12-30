'''Training-input binding validator (standard library only, importable core).

This module validates an effective TrainConfig snapshot, a train/val data
inventory, synthetic manifests, a declared initializer, optional adapter resume
state, and optional clean-room preflight evidence.  It never authorizes
training: the top-level decision is only match or deny and the report never
contains a training_allowed key at any nesting level.

The module deliberately avoids qalam_ocr package initializers, torch, the
training runner, the data reader, and the network.  Every file read passes
lexical locked/outside checks, a no-follow regular-file open, and raw-byte
SHA256 hashing.  CLI output is no-clobber and mode 0600.

The opt-in `local_base` option additionally verifies one synthetic regular file
(raw-file SHA256) or one synthetic regular-file directory tree (a canonical
tree digest) against the declared initializer.  It is an integrity observation,
not a training authorization, and it never follows a symlink: every descendant
is opened relative to its parent directory descriptor after its raw name is
validated.

Scope note: this validator binds the unambiguous non-test train and val
inventory plus the non-test manifest union.  The training data reader
(train/data.py::_manifest_records) now filters manifests by the requested
split: train and val exclude test-split manifests, and shared unsplit
manifests are emitted for train and val only.  The validator covers that same
unambiguous non-test train/val manifest union and denies non-test multi-split
ambiguity (for example train/val/images.jsonl) with
data_tree_split_ambiguous before any manifest open.  This module is a pure
standard-library validator: it is not imported by any training entry point and
never authorizes training.  The historical direct-script CLI entry point is
preserved by the thin source-checkout compatibility shim in `scripts/`, which
imports this module and re-exports `bind_training_inputs` and `main`.
'''

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ['bind_training_inputs', 'main']

SCHEMA_VERSION = 'qalam-train-input-binding/1'
PREFLIGHT_SCHEMA_VERSION = 'qalam-clean-room-preflight/1'

_HASH_RE = re.compile('^[0-9a-f]{64}$')
_REVISION_RE = re.compile('^[0-9a-f]{40}$')
_ASSET_ID_RE = re.compile('^[A-Za-z0-9][A-Za-z0-9._-]*$')

_BYPASS_ENV = frozenset({'QALAM_ALLOW_UNAPPROVED', 'QALAM_BYPASS_PREFLIGHT', 'QALAM_FORCE'})

_CONFIG_FIELDS = (
    'model_id',
    'output_dir',
    'epochs',
    'max_steps',
    'lr',
    'batch_size',
    'grad_accum',
    'lora_r',
    'lora_alpha',
    'lora_dropout',
    'lora_scope',
    'grad_clip',
    'projector_lr',
    'synthetic_ratio',
    'lora_r_llm',
    'lora_r_vision',
    'self_train_round',
    'max_seq_len',
    'bf16',
    'precision',
    'gradient_checkpointing',
    'seed',
    'resume_from',
    'resume_state',
    'total_steps',
    'limit',
    'max_chars',
    'real_repeat',
    'augment',
    'scan_augment',
    'freeze_vision',
    'loop',
    'warmup_steps',
    'save_steps',
    'log_steps',
    'num_workers',
    'scaler_init_scale',
)
_CONFIG_FIELD_SET = frozenset(_CONFIG_FIELDS)

_IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')
_SPLITS = ('train', 'val')
_SPLIT_COMPONENTS = frozenset({'train', 'val', 'test'})

# Copied exactly from scripts/qalam_clean_room_preflight.py.  The focused test
# suite asserts set parity through importlib so the two validators cannot drift.
_LOCKED_COLLECTIONS = frozenset({'unb', 'ref400', 'ref345', 'nust', 'pucit', 'utrset'})
_LOCKED_PATH_COMPONENTS = frozenset(
    {
        'locked',
        'locked-test',
        'locked-tests',
        'locked_test',
        'locked_tests',
        'locked-collection',
        'locked-collections',
        'locked_collection',
        'locked_collections',
        'locked_test_collections',
        'locked-test-collections',
    }
)
_STATIC_DENYLIST = frozenset(
    {
        'utrnet',
        'utrset',
        'charlm6',
        'qalam-pro',
        'w48',
        'qalam-1',
        'qalam-2',
        'qalam-3',
        'wikisource-cc-by-sa',
        'urdu-ocr-1m',
        'alto-unlicensed',
        'mined-news',
        'archive-pd-unverified',
    }
)
_DENY_TOKENS = _LOCKED_COLLECTIONS | _STATIC_DENYLIST

_EXPECTED_DIGESTS = (
    'config_sha256',
    'effective_config_sha256',
    'inventory_sha256',
    'manifest_sha256',
    'resume_sha256',
)
_EXPECTED_ALLOWED = frozenset(_EXPECTED_DIGESTS) | frozenset(
    {'binding_sha256', 'decision', 'reason_codes'}
)
# The complete stable output contract from the spec.  A full prior report may
# contain only these keys; binding_sha256 never waives unknown-key rejection.
_STABLE_REPORT_KEYS = frozenset(
    {
        'schema_version',
        'decision',
        'reason_codes',
        'stage',
        'config_sha256',
        'effective_config_sha256',
        'config',
        'data_root',
        'synth_roots',
        'inventory_sha256',
        'inventory',
        'manifest_sha256',
        'manifests',
        'model_id',
        'initializer',
        'initializer_verification',
        'resume_sha256',
        'resume',
        'preflight',
        'binding_sha256',
    }
)
# Opt-in local-initializer evidence.  This key is emitted if and only if the
# caller supplies the local_base option, so a report without the option keeps
# the exact 20-key shape above.  Expected-report unknown-key rejection accepts
# the union so a prior 20-key report and a new opted-in report both round-trip.
_LOCAL_BASE_REPORT_KEYS = frozenset({'local_base'})
_EXPECTED_REPORT_KEYS = _STABLE_REPORT_KEYS | _LOCAL_BASE_REPORT_KEYS
_PREFLIGHT_KEYS = frozenset(
    {
        'schema_version',
        'decision',
        'training_allowed',
        'reason_codes',
        'registry_sha256',
        'run_card_sha256',
        'asset_sha256',
    }
)
_INITIALIZER_KEYS = frozenset({'model_id', 'revision', 'sha256'})
# tree_sha256 is a distinct declaration domain: it is only ever compared with
# the canonical local directory-tree digest, never with the raw-file sha256.
_INITIALIZER_OPTIONAL_KEYS = frozenset({'tree_sha256'})


class _DuplicateKeyError(ValueError):
    '''Raised when a JSON document repeats a key at any nesting level.'''

    def __init__(self) -> None:
        super().__init__('duplicate JSON key')


class _NonFiniteError(ValueError):
    '''Raised for NaN, Infinity, -Infinity, and non-finite parsed floats.'''

    def __init__(self) -> None:
        super().__init__('non-finite JSON number')


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_hash(value: object) -> bool:
    return isinstance(value, str) and _HASH_RE.fullmatch(value) is not None


def _strict_text(value: str) -> bool:
    '''True when value re-encodes as strict UTF-8 (no lone surrogates).'''
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def _tree_text_valid(value: object) -> bool:
    '''Reject any string key or value that is not strict-UTF8 encodable.'''
    stack: list[object] = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if not _strict_text(item):
                return False
        elif isinstance(item, Mapping):
            marker = id(item)
            if marker in seen:
                continue
            seen.add(marker)
            for key, child in item.items():
                stack.append(key)
                stack.append(child)
        elif isinstance(item, (list, tuple)):
            marker = id(item)
            if marker in seen:
                continue
            seen.add(marker)
            stack.extend(item)
    return True


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_bytes(value: object) -> bytes:
    text = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )
    return text.encode('utf-8')


def _sha256_canonical(value: object) -> str:
    return _sha256_bytes(_canonical_bytes(value))


def _json_bytes(value: object) -> bytes:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    return (text + chr(10)).encode('utf-8')


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError()
        result[key] = value
    return result


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _NonFiniteError()
    return value


def _parse_constant(text: str) -> float:
    raise _NonFiniteError()


def _parse_json_text(text: str, prefix: str, reasons: set[str]) -> object | None:
    try:
        document = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=_parse_float,
            parse_constant=_parse_constant,
        )
    except _DuplicateKeyError:
        reasons.add(prefix + '_duplicate_key')
        return None
    except _NonFiniteError:
        reasons.add(prefix + '_nonfinite')
        return None
    except (json.JSONDecodeError, RecursionError, ValueError):
        reasons.add(prefix + '_json_invalid')
        return None
    # JSON escapes can produce lone surrogates in keys or values.  Reject them
    # here, before any canonical JSON encoding, with a fixed reason that never
    # echoes the offending text.
    if not _tree_text_valid(document):
        reasons.add(prefix + '_text_invalid')
        return None
    return document


def _load_strict_json(payload: object, prefix: str, reasons: set[str]) -> object | None:
    if not isinstance(payload, bytes):
        reasons.add(prefix + '_bytes_invalid')
        return None
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        reasons.add(prefix + '_utf8_invalid')
        return None
    if chr(0xFFFD) in text:
        reasons.add(prefix + '_utf8_invalid')
        return None
    return _parse_json_text(text, prefix, reasons)


def _matches_any(value: str, tokens: frozenset[str]) -> bool:
    folded = value.casefold()
    return any(token.casefold() in folded for token in tokens if token)


def _part_denied(part: str) -> bool:
    return part.casefold() in _LOCKED_PATH_COMPONENTS or _matches_any(part, _DENY_TOKENS)


def _lexical_problem(text: str) -> str | None:
    '''Return unsafe, locked, or None for one lexical path string.'''
    if not text or chr(0) in text or chr(92) in text:
        return 'unsafe'
    try:
        parts = Path(text).parts
    except (OSError, ValueError):
        return 'unsafe'
    for part in parts:
        if part == '..':
            return 'unsafe'
        if _part_denied(part):
            return 'locked'
    return None


def _symlink_component(path: Path) -> str | None:
    '''Return symlink/unreadable when any existing component is unsafe.'''
    for candidate in (path, *path.parents):
        try:
            status = os.lstat(candidate)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return 'unreadable'
        if stat.S_ISLNK(status.st_mode):
            return 'symlink'
    return None


def _file_kind(path: Path) -> str:
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        return 'missing'
    except (OSError, ValueError):
        return 'unreadable'
    if stat.S_ISLNK(status.st_mode):
        return 'symlink'
    if stat.S_ISREG(status.st_mode):
        return 'regular'
    if stat.S_ISDIR(status.st_mode):
        return 'directory'
    return 'special'


def _has_test_component(text: str) -> bool:
    '''True when any raw or absolute component is exactly case-folded test.'''
    try:
        parts = Path(text).parts
    except (OSError, ValueError):
        return False
    return any(part.casefold() == 'test' for part in parts)


def _absolute_path(
    value: object,
    prefix: str,
    reasons: set[str],
    *,
    forbid_test: bool = False,
) -> Path | None:
    if isinstance(value, str):
        text = value
    elif isinstance(value, os.PathLike):
        try:
            text = os.fspath(value)
        except (OSError, TypeError, ValueError):
            reasons.add(prefix + '_invalid')
            return None
        if not isinstance(text, str):
            reasons.add(prefix + '_invalid')
            return None
    else:
        reasons.add(prefix + '_invalid')
        return None
    if not _strict_text(text):
        # A path that cannot be strict-UTF8 encoded can never appear in the
        # canonical report; deny before any lexical or filesystem probe.
        reasons.add(prefix + '_text_invalid')
        return None
    problem = _lexical_problem(text)
    if problem == 'unsafe':
        reasons.add(prefix + '_unsafe')
        return None
    if problem == 'locked':
        reasons.add(prefix + '_locked')
        return None
    try:
        path = Path(os.path.abspath(text))
    except (OSError, ValueError):
        reasons.add(prefix + '_invalid')
        return None
    normalized = _lexical_problem(str(path))
    if normalized == 'unsafe':
        reasons.add(prefix + '_unsafe')
        return None
    if normalized == 'locked':
        reasons.add(prefix + '_locked')
        return None
    if forbid_test and (
        _has_test_component(text) or _has_test_component(str(path))
    ):
        # Denied before the first lstat/open so a forbidden local root is never
        # even probed.  Only an exact case-folded component denies.
        reasons.add(prefix + '_test_forbidden')
        return None
    if not path.is_absolute():
        reasons.add(prefix + '_invalid')
        return None
    link = _symlink_component(path)
    if link == 'symlink':
        reasons.add(prefix + '_symlink')
        return None
    if link == 'unreadable':
        reasons.add(prefix + '_unreadable')
        return None
    return path


def _existing_directory(value: object, prefix: str, reasons: set[str]) -> Path | None:
    path = _absolute_path(value, prefix, reasons)
    if path is None:
        return None
    kind = _file_kind(path)
    if kind == 'missing':
        reasons.add(prefix + '_missing')
    elif kind == 'directory':
        return path
    elif kind == 'symlink':
        reasons.add(prefix + '_symlink')
    elif kind == 'unreadable':
        reasons.add(prefix + '_unreadable')
    else:
        reasons.add(prefix + '_not_directory')
    return None


def _list_dir(path: Path, prefix: str, reasons: set[str]) -> list[str]:
    try:
        names = sorted(os.listdir(path))
    except OSError:
        reasons.add(prefix + '_unreadable')
        return []
    safe: list[str] = []
    for name in names:
        if not _strict_text(name):
            # Undecodable filesystem names arrive as surrogate escapes.  They
            # can never be hashed into a strict-UTF8 report, so deny closed
            # before any stat/open rather than emitting the raw name.
            reasons.add(prefix + '_text_invalid')
            continue
        safe.append(name)
    return safe


def _listed_path_denial(path: Path, prefix: str, reasons: set[str]) -> bool:
    '''Reject a path derived from a directory listing before any stat or open.'''
    problem = _lexical_problem(str(path))
    if problem == 'unsafe':
        reasons.add(prefix + '_unsafe')
        return True
    if problem == 'locked':
        reasons.add(prefix + '_locked')
        return True
    return False


def _read_hashed(
    path: Path,
    prefix: str,
    reasons: set[str],
    *,
    collect: bool = False,
) -> dict[str, Any] | None:
    '''Open no-follow, verify a regular file, and hash raw bytes in chunks.'''
    nofollow = getattr(os, 'O_NOFOLLOW', 0)
    nonblock = getattr(os, 'O_NONBLOCK', 0)
    if not nofollow:
        reasons.add('no_follow_unsupported')
        return None
    flags = os.O_RDONLY | nofollow | nonblock
    try:
        descriptor = os.open(path, flags)
    except OSError:
        reasons.add(prefix + '_unreadable')
        return None
    try:
        try:
            before = os.fstat(descriptor)
        except OSError:
            reasons.add(prefix + '_unreadable')
            return None
        if not stat.S_ISREG(before.st_mode):
            reasons.add(prefix + '_not_regular')
            return None
        digest = hashlib.sha256()
        chunks: list[bytes] = []
        total = 0
        while True:
            try:
                chunk = os.read(descriptor, 1024 * 1024)
            except OSError:
                reasons.add(prefix + '_unreadable')
                return None
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
            if collect:
                chunks.append(chunk)
        try:
            after = os.fstat(descriptor)
        except OSError:
            reasons.add(prefix + '_unreadable')
            return None
        if (
            after.st_size != before.st_size
            or total != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            reasons.add(prefix + '_changed')
            return None
        return {
            'size': before.st_size,
            'sha256': digest.hexdigest(),
            'bytes': b''.join(chunks) if collect else None,
        }
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


class _Hasher:
    '''Per-call raw-byte hash cache so repeated paths are hashed once.'''

    def __init__(self) -> None:
        self._cache: dict[str, tuple[int, str]] = {}

    def digest(self, path: Path, prefix: str, reasons: set[str]) -> tuple[int, str] | None:
        key = str(path)
        if key in self._cache:
            return self._cache[key]
        result = _read_hashed(path, prefix, reasons)
        if result is None:
            return None
        value = (result['size'], result['sha256'])
        self._cache[key] = value
        return value


def _validate_config(raw: object) -> tuple[dict[str, Any], set[str]]:
    reasons: set[str] = set()
    if not isinstance(raw, Mapping) or type(raw) is not dict:
        reasons.add('config_not_object')
        return {}, reasons
    if set(raw) != _CONFIG_FIELD_SET:
        reasons.add('config_fields_invalid')
    out: dict[str, Any] = {}
    for key in _CONFIG_FIELDS:
        if key in raw:
            out[key] = raw[key]
    for key in ('model_id', 'output_dir'):
        if key in out:
            value = out[key]
            if type(value) is not str or not value.strip():
                reasons.add('config_type_invalid')
    for key in ('resume_from', 'resume_state'):
        if key in out:
            value = out[key]
            if value is None:
                continue
            if type(value) is not str or not value.strip():
                reasons.add('config_type_invalid')
    int_fields = {
        'max_steps': -1,
        'batch_size': 1,
        'grad_accum': 1,
        'lora_r': 1,
        'lora_alpha': 1,
        'self_train_round': 1,
        'max_seq_len': 16,
        'seed': None,
        'total_steps': 0,
        'real_repeat': 1,
        'warmup_steps': 0,
        'save_steps': 1,
        'log_steps': 1,
        'num_workers': 0,
    }
    for key, minimum in int_fields.items():
        if key not in out:
            continue
        value = out[key]
        if type(value) is not int:
            reasons.add('config_type_invalid')
            continue
        if minimum is not None and value < minimum:
            reasons.add('config_value_invalid')
    for key in ('lora_r_llm', 'lora_r_vision', 'limit', 'max_chars'):
        if key not in out:
            continue
        value = out[key]
        if value is None:
            continue
        if type(value) is not int:
            reasons.add('config_type_invalid')
            continue
        if value < 1:
            reasons.add('config_value_invalid')
    for key in ('bf16', 'gradient_checkpointing', 'augment', 'scan_augment', 'freeze_vision'):
        if key in out and type(out[key]) is not bool:
            reasons.add('config_type_invalid')
    float_fields = (
        ('epochs', 0.0, False, None),
        ('lr', 0.0, False, None),
        ('grad_clip', 0.0, False, None),
        ('projector_lr', 0.0, True, None),
        ('synthetic_ratio', 0.0, True, 1.0),
        ('lora_dropout', 0.0, True, 1.0),
        ('scaler_init_scale', 0.0, False, None),
    )
    for key, low, low_inclusive, high in float_fields:
        if key not in out:
            continue
        value = out[key]
        if type(value) is bool or type(value) not in (int, float):
            reasons.add('config_type_invalid')
            continue
        try:
            number = float(value)
        except (OverflowError, ValueError):
            reasons.add('config_value_invalid')
            continue
        if not math.isfinite(number):
            reasons.add('config_value_invalid')
            continue
        low_ok = number >= low if low_inclusive else number > low
        if not low_ok:
            reasons.add('config_value_invalid')
            continue
        if high is not None and not number < high:
            reasons.add('config_value_invalid')
    choices = (
        ('lora_scope', ('all', 'full_attn')),
        ('precision', ('auto', 'fp32', 'fp16', 'bf16')),
        ('loop', ('custom', 'trainer')),
    )
    for key, allowed in choices:
        if key not in out:
            continue
        value = out[key]
        if type(value) is not str:
            reasons.add('config_type_invalid')
        elif value not in allowed:
            reasons.add('config_value_invalid')
    return out, reasons


def _check_config_paths(config: Mapping[str, Any], reasons: set[str]) -> None:
    for key in ('output_dir', 'model_id', 'resume_from', 'resume_state'):
        value = config.get(key)
        if not isinstance(value, str):
            continue
        problem = _lexical_problem(value)
        if problem == 'unsafe':
            reasons.add('config_path_unsafe')
            continue
        if problem == 'locked':
            reasons.add('config_path_locked')
            continue
        # Hub IDs are identifiers and are never opened.  A local path-like
        # value (or an existing ancestor) that is a symlink is rejected here,
        # before any later filesystem inspection can follow it.
        try:
            path = Path(os.path.abspath(value))
        except (OSError, ValueError):
            reasons.add('config_path_unsafe')
            continue
        link = _symlink_component(path)
        if link == 'symlink':
            if key == 'resume_from':
                reasons.add('resume_from_symlink')
            elif key == 'resume_state':
                reasons.add('resume_state_symlink')
            else:
                reasons.add('config_path_symlink')
        elif link == 'unreadable':
            if key == 'resume_from':
                reasons.add('resume_from_unreadable')
            elif key == 'resume_state':
                reasons.add('resume_state_unreadable')
            else:
                reasons.add('config_path_unreadable')


def _validate_expected(expected: object, reasons: set[str]) -> dict[str, str] | None:
    if not isinstance(expected, Mapping) or type(expected) is not dict or not expected:
        reasons.add('expected_invalid')
        return None
    if not _tree_text_valid(expected):
        reasons.add('expected_invalid')
        return None
    if 'decision' in expected and expected['decision'] != 'match':
        reasons.add('expected_invalid')
        return None
    if 'reason_codes' in expected:
        codes = expected['reason_codes']
        if not isinstance(codes, list) or codes:
            reasons.add('expected_invalid')
            return None
    if set(expected) - _EXPECTED_REPORT_KEYS:
        reasons.add('expected_invalid')
        return None
    full_shape = bool(set(expected) - _EXPECTED_ALLOWED)
    if full_shape and 'binding_sha256' not in expected:
        reasons.add('expected_invalid')
        return None
    if not any(key in expected for key in _EXPECTED_DIGESTS + ('binding_sha256',)):
        reasons.add('expected_invalid')
        return None
    digests: dict[str, str] = {}
    for key in _EXPECTED_DIGESTS + ('binding_sha256',):
        if key not in expected:
            continue
        value = expected[key]
        if not _is_hash(value):
            reasons.add('expected_invalid')
            return None
        digests[key] = value
    return digests


def _validate_preflight(value: object, reasons: set[str]) -> dict[str, Any] | None:
    if not isinstance(value, Mapping) or type(value) is not dict:
        reasons.add('preflight_invalid')
        return None
    if not _tree_text_valid(value):
        reasons.add('preflight_text_invalid')
        return None
    if set(value) != _PREFLIGHT_KEYS:
        reasons.add('preflight_invalid')
        return None
    if value.get('schema_version') != PREFLIGHT_SCHEMA_VERSION:
        reasons.add('preflight_invalid')
        return None
    if value.get('decision') != 'allow':
        reasons.add('preflight_invalid')
        return None
    allowed = value.get('training_allowed')
    if type(allowed) is not bool or allowed is not True:
        reasons.add('preflight_invalid')
        return None
    codes = value.get('reason_codes')
    if not isinstance(codes, list) or codes:
        reasons.add('preflight_invalid')
        return None
    if not _is_hash(value.get('registry_sha256')):
        reasons.add('preflight_invalid')
        return None
    if not _is_hash(value.get('run_card_sha256')):
        reasons.add('preflight_invalid')
        return None
    assets = value.get('asset_sha256')
    if not isinstance(assets, Mapping) or type(assets) is not dict:
        reasons.add('preflight_invalid')
        return None
    for asset_id, digest in assets.items():
        if not _is_text(asset_id) or not _is_hash(digest):
            reasons.add('preflight_invalid')
            return None
        # The report must never carry a training_allowed key at any nesting
        # level.  An asset map is caller-supplied, so a reserved identifier is
        # rejected before the sanitized copy rather than copied through.
        if asset_id.casefold() == 'training_allowed':
            reasons.add('preflight_invalid')
            return None
    return {
        'schema_version': PREFLIGHT_SCHEMA_VERSION,
        'registry_sha256': value['registry_sha256'],
        'run_card_sha256': value['run_card_sha256'],
        'asset_sha256': {key: assets[key] for key in sorted(assets)},
    }


def _validate_initializer(
    value: object,
    config: Mapping[str, Any],
    preflight: Mapping[str, Any] | None,
    asset_id: object,
    reasons: set[str],
) -> tuple[dict[str, Any] | None, bool]:
    if not isinstance(value, Mapping) or type(value) is not dict:
        reasons.add('initializer_invalid')
        return None, False
    if not _tree_text_valid(value) or not _tree_text_valid(asset_id):
        reasons.add('initializer_text_invalid')
        return None, False
    missing = _INITIALIZER_KEYS - set(value)
    unknown = set(value) - _INITIALIZER_KEYS - _INITIALIZER_OPTIONAL_KEYS
    if missing or unknown:
        reasons.add('initializer_invalid')
        return None, False
    model = value.get('model_id')
    revision = value.get('revision')
    digest = value.get('sha256')
    valid = True
    if not _is_text(model) or model != config.get('model_id'):
        reasons.add('initializer_model_mismatch')
        valid = False
    if not isinstance(revision, str) or _REVISION_RE.fullmatch(revision) is None:
        reasons.add('initializer_revision_invalid')
        valid = False
    if not _is_hash(digest):
        reasons.add('initializer_digest_invalid')
        valid = False
    tree_supplied = 'tree_sha256' in value
    tree_digest = value.get('tree_sha256')
    if tree_supplied and not _is_hash(tree_digest):
        # A malformed tree declaration is a separate domain failure from the
        # raw-file digest and never falls back to the raw sha256.
        reasons.add('initializer_tree_digest_invalid')
        valid = False
    bound = False
    if asset_id is not None:
        if not isinstance(asset_id, str) or _ASSET_ID_RE.fullmatch(asset_id) is None:
            reasons.add('initializer_asset_invalid')
            valid = False
        elif preflight is None:
            reasons.add('initializer_asset_requires_preflight')
            valid = False
        else:
            assets = preflight['asset_sha256']
            if asset_id not in assets:
                reasons.add('initializer_asset_missing')
                valid = False
            elif isinstance(digest, str) and assets[asset_id] != digest:
                reasons.add('initializer_asset_mismatch')
                valid = False
            else:
                bound = True
    result = {
        'model_id': model if isinstance(model, str) else '',
        'revision': revision if isinstance(revision, str) else '',
        'sha256': digest if isinstance(digest, str) else '',
    }
    if tree_supplied:
        # Reported only when supplied, and only ever returned with a completely
        # valid initializer (an invalid tree digest nulls the whole initializer).
        result['tree_sha256'] = tree_digest if isinstance(tree_digest, str) else ''
    # The bound status is only meaningful when the entire initializer is valid.
    # A deny report with a null initializer must never claim the bound status.
    return (result if valid else None), (bound and valid)


# --- opt-in local initializer verification ---------------------------------
#
# local_base verifies a declared initializer against one synthetic regular file
# or one synthetic regular-file directory tree.  It is an integrity observation
# only: it never authorizes training, never deserializes weights, and never
# follows a symlink.  After the root is resolved lexically and checked for
# symlinked ancestors, every descendant is opened relative to its parent
# descriptor with no-follow flags, after its raw entry name is validated, so no
# descendant path string is ever opened.  It is not a TOCTOU solution for the
# whole tree; each directory is only compared across its own observation.

_LOCAL_BASE_KEYS = frozenset(
    {
        'kind',
        'digest_basis',
        'sha256',
        'file_count',
        'total_size_bytes',
        'entries',
        'verification',
    }
)
_LOCAL_BASE_ENTRY_KEYS = frozenset({'path', 'size', 'sha256'})
_LOCAL_BASE_VERIFICATION = 'initializer_digest_match'
_LOCAL_BASE_STATUSES = frozenset(
    {
        'declared_and_local_file_verified',
        'declared_and_local_file_verified_and_preflight_asset_bound',
        'declared_and_local_tree_verified',
        'declared_and_local_tree_verified_and_preflight_asset_bound',
    }
)
_LOCAL_BASE_TREE_DOMAIN = b'qalam-local-base-tree/v1' + bytes([0])
_LOCAL_BASE_TREE_BASIS = 'qalam-local-base-tree/v1'
_LOCAL_BASE_RAW_BASIS = 'raw-file-sha256'
_LOCAL_BASE_MAX_DEPTH = 64
_LOCAL_BASE_MAX_FILES = 4096
_LOCAL_BASE_MAX_DIRECTORIES = 4096
_LOCAL_BASE_MAX_PATH_BYTES = 4096
_LOCAL_BASE_CHUNK_SIZE = 1024 * 1024
_LOCAL_BASE_U64_LIMIT = 2 ** 64
# Exact, case-folded locked/deny entry names.  Only a complete component name
# denies, so substrings such as latest.safetensors stay allowed.
_LOCAL_DENY_NAMES = frozenset(
    token.casefold() for token in (_LOCKED_PATH_COMPONENTS | _DENY_TOKENS)
)


def _local_u64(value: object) -> bytes:
    '''Pack one unsigned 64-bit big-endian integer for the tree preimage.'''
    if type(value) is not int or value < 0 or value >= _LOCAL_BASE_U64_LIMIT:
        raise ValueError('local base integer out of range')
    return value.to_bytes(8, 'big')


def _local_sort_key(entry: Mapping[str, Any]) -> bytes:
    '''Order entries by the complete relative path UTF-8 bytes.'''
    return entry['path'].encode('utf-8')


def _local_tree_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    '''Return the canonical tree digest of already sorted *entries*.'''
    hasher = hashlib.sha256()
    hasher.update(_LOCAL_BASE_TREE_DOMAIN)
    hasher.update(_local_u64(len(entries)))
    for entry in entries:
        path_bytes = _local_sort_key(entry)
        hasher.update(_local_u64(len(path_bytes)))
        hasher.update(path_bytes)
        hasher.update(_local_u64(entry['size']))
        hasher.update(bytes.fromhex(entry['sha256']))
    return hasher.hexdigest()


def _local_name_reason(name: object) -> str:
    '''Return a fixed reason for an unsafe raw entry name, or '' when allowed.'''
    if not isinstance(name, str):
        return 'local_base_name_invalid'
    if not _strict_text(name):
        return 'local_base_text_invalid'
    if not name or name in {'.', '..'} or '/' in name or chr(92) in name or chr(0) in name:
        return 'local_base_name_invalid'
    folded = name.casefold()
    if folded in _LOCAL_DENY_NAMES:
        return 'local_base_locked'
    if folded == 'test':
        return 'local_base_test_forbidden'
    return ''


def _local_relative_reason(path: object) -> str:
    '''Validate one reported relative path: a POSIX join of safe components.'''
    if not isinstance(path, str) or not path:
        return 'local_base_name_invalid'
    if not _strict_text(path):
        return 'local_base_text_invalid'
    if chr(0) in path or chr(92) in path:
        return 'local_base_name_invalid'
    for part in path.split('/'):
        reason = _local_name_reason(part)
        if reason:
            return reason
    try:
        encoded = path.encode('utf-8')
    except UnicodeEncodeError:
        return 'local_base_text_invalid'
    if len(encoded) > _LOCAL_BASE_MAX_PATH_BYTES:
        return 'local_base_path_too_long'
    return ''


def _local_same_identity(first: os.stat_result, second: os.stat_result) -> bool:
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def _local_same_metadata(first: os.stat_result, second: os.stat_result) -> bool:
    return (
        _local_same_identity(first, second)
        and stat.S_IFMT(first.st_mode) == stat.S_IFMT(second.st_mode)
        and first.st_size == second.st_size
        and first.st_mtime_ns == second.st_mtime_ns
        and first.st_ctime_ns == second.st_ctime_ns
    )


def _local_flags(directory: bool) -> int | None:
    '''Return no-follow open flags, or None when the platform cannot promise it.'''
    nofollow = getattr(os, 'O_NOFOLLOW', 0)
    if not nofollow:
        return None
    flags = os.O_RDONLY | nofollow | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_CLOEXEC', 0)
    if directory:
        # Fail closed when the platform cannot promise a directory-only open.
        directory_flag = getattr(os, 'O_DIRECTORY', 0)
        if not directory_flag:
            return None
        flags |= directory_flag
    return flags


def _local_open_reason(error: OSError, *, child: bool) -> str:
    '''Map one open failure to a fixed reason without echoing its filename.'''
    if isinstance(error, FileNotFoundError):
        return 'local_base_changed' if child else 'local_base_missing'
    if isinstance(error, NotADirectoryError):
        return 'local_base_changed' if child else 'local_base_not_regular'
    if isinstance(error, IsADirectoryError):
        return 'local_base_not_regular'
    if getattr(error, 'errno', None) == errno.ELOOP:
        return 'local_base_symlink'
    return 'local_base_unreadable'


def _local_path_final_stat(path: Path) -> tuple[str, os.stat_result | None]:
    '''Repeat a no-follow stat of the validated root file; never an open.'''
    try:
        status = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return 'local_base_changed', None
    except OSError:
        return 'local_base_unreadable', None
    if stat.S_ISLNK(status.st_mode):
        return 'local_base_symlink', None
    if not stat.S_ISREG(status.st_mode):
        return 'local_base_not_regular', None
    return '', status


def _local_child_final_stat(parent: int, name: str) -> tuple[str, os.stat_result | None]:
    '''Repeat a name-relative no-follow stat of one child file.'''
    try:
        status = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return 'local_base_changed', None
    except OSError:
        return 'local_base_unreadable', None
    if stat.S_ISLNK(status.st_mode):
        return 'local_base_symlink', None
    if not stat.S_ISREG(status.st_mode):
        return 'local_base_not_regular', None
    return '', status


def _local_hash_regular(
    descriptor: int,
    expected: os.stat_result,
    final: Callable[[], tuple[str, os.stat_result | None]],
) -> tuple[str, int, str]:
    '''Hash one opened regular file; return (reason, size, hex) with '' on success.'''
    try:
        before = os.fstat(descriptor)
    except OSError:
        return 'local_base_unreadable', 0, ''
    if not stat.S_ISREG(before.st_mode):
        return 'local_base_not_regular', 0, ''
    if not _local_same_metadata(before, expected):
        # Compare the full pre-open metadata against the opened descriptor; the
        # opened fstat must never be its own expected value.
        return 'local_base_changed', 0, ''
    digest = hashlib.sha256()
    total = 0
    while True:
        try:
            chunk = os.read(descriptor, _LOCAL_BASE_CHUNK_SIZE)
        except OSError:
            return 'local_base_unreadable', 0, ''
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
    try:
        after = os.fstat(descriptor)
    except OSError:
        return 'local_base_unreadable', 0, ''
    if total != before.st_size or total != after.st_size:
        return 'local_base_changed', 0, ''
    if not _local_same_metadata(before, after):
        return 'local_base_changed', 0, ''
    if total < 0 or total >= _LOCAL_BASE_U64_LIMIT:
        return 'local_base_changed', 0, ''
    reason, observed = final()
    if reason:
        return reason, 0, ''
    if observed is None or not _local_same_metadata(before, observed):
        return 'local_base_changed', 0, ''
    return '', total, digest.hexdigest()


class _LocalBaseScan:
    '''Mutable collection state for one descriptor-relative tree walk.'''

    def __init__(self, reasons: set[str]) -> None:
        self.reasons = reasons
        self.entries: list[dict[str, Any]] = []
        self.paths: set[str] = set()
        self.active: set[tuple[int, int]] = set()
        self.total = 0
        self.files = 0
        self.directories = 0
        self.empty_directories = False


def _local_list_names(descriptor: int, reasons: set[str]) -> list[object] | None:
    '''List one opened directory; never ignore an OSError from scandir.'''
    names: list[object] = []
    try:
        with os.scandir(descriptor) as iterator:
            for entry in iterator:
                names.append(entry.name)
    except OSError:
        reasons.add('local_base_unreadable')
        return None
    names.sort(key=lambda value: value if isinstance(value, str) else '')
    return names


def _local_hash_child(
    parent: int,
    name: str,
    relative: str,
    expected: os.stat_result,
    state: _LocalBaseScan,
) -> None:
    if state.files >= _LOCAL_BASE_MAX_FILES:
        # Deny at the cap, before any further bytes are read.
        state.reasons.add('local_base_too_many_files')
        return
    flags = _local_flags(directory=False)
    if flags is None:
        state.reasons.add('no_follow_unsupported')
        return
    try:
        descriptor = os.open(name, flags, dir_fd=parent)
    except OSError as error:
        state.reasons.add(_local_open_reason(error, child=True))
        return
    try:
        reason, size, digest = _local_hash_regular(
            descriptor, expected, lambda: _local_child_final_stat(parent, name)
        )
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass
    if reason:
        state.reasons.add(reason)
        return
    # Hard-linked files stay distinct paths and are hashed separately.
    state.files += 1
    if state.total + size >= _LOCAL_BASE_U64_LIMIT:
        state.reasons.add('local_base_changed')
        return
    state.total += size
    state.entries.append({'path': relative, 'size': size, 'sha256': digest})


def _local_enter_directory(
    parent: int,
    name: str,
    parts: tuple[str, ...],
    expected: os.stat_result,
    state: _LocalBaseScan,
    depth: int,
) -> None:
    flags = _local_flags(directory=True)
    if flags is None:
        state.reasons.add('no_follow_unsupported')
        return
    try:
        descriptor = os.open(name, flags, dir_fd=parent)
    except OSError as error:
        state.reasons.add(_local_open_reason(error, child=True))
        return
    try:
        try:
            opened = os.fstat(descriptor)
        except OSError:
            state.reasons.add('local_base_unreadable')
            return
        if not stat.S_ISDIR(opened.st_mode) or not _local_same_metadata(opened, expected):
            # Full pre-open child-directory metadata must match the opened fd.
            state.reasons.add('local_base_changed')
            return
        identity = (opened.st_dev, opened.st_ino)
        if identity in state.active:
            state.reasons.add('local_base_cycle')
            return
        state.active.add(identity)
        try:
            _local_scan_directory(descriptor, parts, state, depth + 1, opened)
        finally:
            state.active.discard(identity)
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _local_scan_directory(
    descriptor: int,
    parts: tuple[str, ...],
    state: _LocalBaseScan,
    depth: int,
    opened: os.stat_result,
) -> None:
    state.directories += 1
    if state.directories > _LOCAL_BASE_MAX_DIRECTORIES:
        state.reasons.add('local_base_too_many_directories')
        return
    if depth > _LOCAL_BASE_MAX_DEPTH:
        state.reasons.add('local_base_too_deep')
        return
    names = _local_list_names(descriptor, state.reasons)
    if names is None:
        return
    if not names:
        # Recorded only; the denial is raised after the whole walk so every
        # directory is validated first.
        state.empty_directories = True
    for name in names:
        if state.reasons:
            return
        reason = _local_name_reason(name)
        if reason:
            state.reasons.add(reason)
            return
        assert isinstance(name, str)  # validated by _local_name_reason
        try:
            child = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            state.reasons.add('local_base_changed')
            return
        except OSError:
            state.reasons.add('local_base_unreadable')
            return
        if stat.S_ISLNK(child.st_mode):
            state.reasons.add('local_base_symlink')
            return
        child_parts = (*parts, name)
        relative = '/'.join(child_parts)
        try:
            encoded = relative.encode('utf-8')
        except UnicodeEncodeError:
            state.reasons.add('local_base_text_invalid')
            return
        if len(encoded) > _LOCAL_BASE_MAX_PATH_BYTES:
            state.reasons.add('local_base_path_too_long')
            return
        if relative in state.paths:
            state.reasons.add('local_base_duplicate_path')
            return
        state.paths.add(relative)
        if stat.S_ISDIR(child.st_mode):
            _local_enter_directory(descriptor, name, child_parts, child, state, depth)
        elif stat.S_ISREG(child.st_mode):
            _local_hash_child(descriptor, name, relative, child, state)
        else:
            state.reasons.add('local_base_not_regular')
            return
    if state.reasons:
        return
    try:
        after = os.fstat(descriptor)
    except OSError:
        state.reasons.add('local_base_unreadable')
        return
    if not _local_same_metadata(opened, after):
        state.reasons.add('local_base_changed')


def _local_base_status(kind: object, bound: bool) -> str:
    '''Return the local-verified status for one evidence kind.'''
    if kind == 'directory':
        base = 'declared_and_local_tree_verified'
    else:
        base = 'declared_and_local_file_verified'
    return base + ('_and_preflight_asset_bound' if bound else '')


def _local_file_evidence(
    result: tuple[str, int, str],
    initializer: Mapping[str, Any],
    reasons: set[str],
) -> dict[str, Any] | None:
    reason, size, digest = result
    if reason:
        reasons.add(reason)
        return None
    if size < 1:
        reasons.add('local_base_empty_file')
        return None
    if digest != initializer.get('sha256'):
        # File mode compares the raw-file digest only; a declared tree_sha256
        # is never consulted here.
        reasons.add('local_base_digest_mismatch')
        return None
    return {
        'kind': 'file',
        'digest_basis': _LOCAL_BASE_RAW_BASIS,
        'sha256': digest,
        'file_count': 1,
        'total_size_bytes': size,
        'entries': [],
        'verification': _LOCAL_BASE_VERIFICATION,
    }


def _local_tree_evidence(
    state: _LocalBaseScan,
    initializer: Mapping[str, Any],
    reasons: set[str],
) -> dict[str, Any] | None:
    if not state.entries:
        reasons.add('local_base_empty')
        return None
    if state.empty_directories:
        reasons.add('local_base_empty_directory')
        return None
    entries = sorted(state.entries, key=_local_sort_key)
    try:
        digest = _local_tree_digest(entries)
    except (TypeError, ValueError):
        reasons.add('local_base_changed')
        return None
    if digest != initializer.get('tree_sha256'):
        reasons.add('local_base_tree_digest_mismatch')
        return None
    return {
        'kind': 'directory',
        'digest_basis': _LOCAL_BASE_TREE_BASIS,
        'sha256': digest,
        'file_count': len(entries),
        'total_size_bytes': state.total,
        'entries': entries,
        'verification': _LOCAL_BASE_VERIFICATION,
    }


def _verify_local_base(
    value: object,
    initializer: Mapping[str, Any],
    reasons: set[str],
) -> dict[str, Any] | None:
    '''Verify one declared local initializer; return evidence or None on deny.'''
    path = _absolute_path(value, 'local_base', reasons, forbid_test=True)
    if path is None:
        return None
    try:
        pre_open = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        reasons.add('local_base_missing')
        return None
    except (OSError, ValueError):
        reasons.add('local_base_unreadable')
        return None
    if stat.S_ISLNK(pre_open.st_mode):
        reasons.add('local_base_symlink')
        return None
    if stat.S_ISREG(pre_open.st_mode):
        directory = False
    elif stat.S_ISDIR(pre_open.st_mode):
        directory = True
    else:
        reasons.add('local_base_not_regular')
        return None
    if directory and not _is_hash(initializer.get('tree_sha256')):
        # Directory verification never falls back to the raw sha256; deny
        # before any local traversal.
        reasons.add('local_base_tree_digest_required')
        return None
    flags = _local_flags(directory=directory)
    if flags is None:
        reasons.add('no_follow_unsupported')
        return None
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        reasons.add(_local_open_reason(error, child=False))
        return None
    state = _LocalBaseScan(reasons)
    result: tuple[str, int, str] = ('local_base_unreadable', 0, '')
    try:
        try:
            opened = os.fstat(descriptor)
        except OSError:
            reasons.add('local_base_unreadable')
            return None
        if directory:
            if not stat.S_ISDIR(opened.st_mode):
                reasons.add('local_base_changed')
                return None
            if not _local_same_metadata(opened, pre_open):
                # The fresh no-follow root stat captured before open is the
                # expected value; the opened fstat is never its own expectation.
                reasons.add('local_base_changed')
                return None
            state.active.add((opened.st_dev, opened.st_ino))
            _local_scan_directory(descriptor, (), state, 0, opened)
        else:
            if not stat.S_ISREG(opened.st_mode):
                reasons.add('local_base_not_regular')
                return None
            if not _local_same_metadata(opened, pre_open):
                reasons.add('local_base_changed')
                return None
            result = _local_hash_regular(
                descriptor, pre_open, lambda: _local_path_final_stat(path)
            )
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass
    if reasons:
        return None
    if directory:
        return _local_tree_evidence(state, initializer, reasons)
    return _local_file_evidence(result, initializer, reasons)


def _is_local_count(value: object) -> bool:
    return type(value) is int and 0 <= value < _LOCAL_BASE_U64_LIMIT


def _validate_expected_tree(
    evidence: Mapping[str, Any],
    entries: Sequence[object],
    initializer: Mapping[str, Any],
    reasons: set[str],
) -> None:
    '''Deny inconsistent expected directory evidence.'''
    if not entries or len(entries) > _LOCAL_BASE_MAX_FILES:
        # The same 4096 regular-file cap as actual verification applies to
        # expected evidence, before any record is digested.
        reasons.add('expected_invalid')
        return
    records: list[dict[str, Any]] = []
    previous: bytes | None = None
    for entry in entries:
        if type(entry) is not dict or set(entry) != _LOCAL_BASE_ENTRY_KEYS:
            reasons.add('expected_invalid')
            return
        if _local_relative_reason(entry.get('path')):
            reasons.add('expected_invalid')
            return
        if not _is_local_count(entry.get('size')) or not _is_hash(entry.get('sha256')):
            reasons.add('expected_invalid')
            return
        encoded = entry['path'].encode('utf-8')
        if previous is not None and encoded <= previous:
            reasons.add('expected_invalid')
            return
        previous = encoded
        records.append(
            {'path': entry['path'], 'size': entry['size'], 'sha256': entry['sha256']}
        )
    total = sum(record['size'] for record in records)
    if total >= _LOCAL_BASE_U64_LIMIT:
        reasons.add('expected_invalid')
        return
    if evidence['file_count'] != len(records) or evidence['total_size_bytes'] != total:
        reasons.add('expected_invalid')
        return
    try:
        digest = _local_tree_digest(records)
    except (TypeError, ValueError):
        reasons.add('expected_invalid')
        return
    if digest != evidence['sha256'] or initializer.get('tree_sha256') != evidence['sha256']:
        reasons.add('expected_invalid')


def _validate_expected_local(
    expected: object,
    initializer: Mapping[str, Any] | None,
    reasons: set[str],
) -> None:
    '''Deny an expected full report whose local_base evidence is inconsistent.'''
    if not isinstance(expected, Mapping):
        return
    status = expected.get('initializer_verification')
    if 'local_base' not in expected:
        # A local-verified status without local evidence cannot be a prior
        # report this module ever emitted.
        if isinstance(status, str) and status in _LOCAL_BASE_STATUSES:
            reasons.add('expected_invalid')
        return
    evidence = expected.get('local_base')
    if not isinstance(evidence, Mapping) or type(evidence) is not dict:
        # A supplied option never accepts null evidence in a prior report.
        reasons.add('expected_invalid')
        return
    if not isinstance(status, str) or status not in _LOCAL_BASE_STATUSES:
        reasons.add('expected_invalid')
        return
    if not _tree_text_valid(evidence) or set(evidence) != _LOCAL_BASE_KEYS:
        reasons.add('expected_invalid')
        return
    kind = evidence.get('kind')
    if kind == 'file':
        expected_basis = _LOCAL_BASE_RAW_BASIS
    elif kind == 'directory':
        expected_basis = _LOCAL_BASE_TREE_BASIS
    else:
        reasons.add('expected_invalid')
        return
    if evidence.get('digest_basis') != expected_basis:
        reasons.add('expected_invalid')
        return
    if evidence.get('verification') != _LOCAL_BASE_VERIFICATION:
        reasons.add('expected_invalid')
        return
    if not _is_hash(evidence.get('sha256')):
        reasons.add('expected_invalid')
        return
    if not _is_local_count(evidence.get('file_count')):
        reasons.add('expected_invalid')
        return
    if not _is_local_count(evidence.get('total_size_bytes')):
        reasons.add('expected_invalid')
        return
    entries = evidence.get('entries')
    if type(entries) is not list:
        reasons.add('expected_invalid')
        return
    # Preflight presence is not asset binding.  The unsuffixed status stays
    # valid whenever preflight evidence exists but no initializer asset was
    # bound, while the suffixed status requires non-null preflight evidence.
    base_status = 'declared_and_local_file_verified' if kind == 'file' else 'declared_and_local_tree_verified'
    if status == base_status:
        pass
    elif status == base_status + '_and_preflight_asset_bound':
        if expected.get('preflight') is None:
            reasons.add('expected_invalid')
            return
    else:
        reasons.add('expected_invalid')
        return
    declared = initializer if isinstance(initializer, Mapping) else {}
    if kind == 'file':
        if entries or evidence['file_count'] != 1 or evidence['total_size_bytes'] < 1:
            reasons.add('expected_invalid')
            return
        if declared.get('sha256') != evidence['sha256']:
            reasons.add('expected_invalid')
        return
    _validate_expected_tree(evidence, entries, declared, reasons)


def _empty_resume() -> dict[str, Any]:
    return {
        'resume_from': None,
        'adapter_config_sha256': None,
        'base_model_name_or_path': None,
        'rank': None,
        'weights': [],
        'resume_state': None,
    }


def _add_inventory(
    entries: dict[str, dict[str, Any]],
    path: Path,
    role: str,
    digest: tuple[int, str],
) -> None:
    key = str(path)
    entry = entries.get(key)
    if entry is None:
        entries[key] = {
            'path': key,
            'roles': {role},
            'size': digest[0],
            'sha256': digest[1],
        }
    else:
        entry['roles'].add(role)


def _dataset_dirs(root: Path, reasons: set[str]) -> list[Path]:
    datasets: list[Path] = []
    labels = root / 'labels'
    kind = _file_kind(labels)
    if kind == 'directory':
        return [root]
    if kind == 'symlink':
        reasons.add('data_symlink')
        return []
    if kind in ('regular', 'special'):
        reasons.add('data_layout_invalid')
        return []
    if kind == 'unreadable':
        reasons.add('data_unreadable')
        return []
    for name in _list_dir(root, 'data_root', reasons):
        if name.casefold() == 'test':
            # The training reader (_datasets in train/data.py) treats every
            # child with a labels/ directory as a dataset, including one named
            # ``test``.  At a container root that child would therefore be a
            # training dataset while this skip would silently omit it.  The
            # listing name alone is sufficient to deny: resolving
            # whether it is a dataset would require inspecting it, and the test
            # child must never be statted, listed, or read.
            reasons.add('data_test_dataset_ambiguous')
            continue
        child = root / name
        if _listed_path_denial(child, 'data', reasons):
            continue
        child_kind = _file_kind(child)
        if child_kind == 'symlink':
            reasons.add('data_symlink')
            continue
        if child_kind != 'directory':
            continue
        child_labels = child / 'labels'
        label_kind = _file_kind(child_labels)
        if label_kind == 'symlink':
            reasons.add('data_symlink')
            continue
        if label_kind == 'directory':
            datasets.append(child)
    return datasets


def _scan_split(
    dataset: Path,
    split: str,
    hasher: _Hasher,
    entries: dict[str, dict[str, Any]],
    reasons: set[str],
    used_labels: set[str],
) -> int:
    split_dir = dataset / split
    kind = _file_kind(split_dir)
    if kind == 'missing':
        return 0
    if kind == 'symlink':
        reasons.add('data_symlink')
        return 0
    if kind == 'unreadable':
        reasons.add('data_unreadable')
        return 0
    if kind != 'directory':
        reasons.add('split_invalid')
        return 0
    count = 0
    for name in _list_dir(split_dir, 'split', reasons):
        suffix = Path(name).suffix.lower()
        if suffix not in _IMAGE_SUFFIXES:
            continue
        image = split_dir / name
        if _listed_path_denial(image, 'data', reasons):
            continue
        image_kind = _file_kind(image)
        if image_kind == 'symlink':
            reasons.add('data_symlink')
            continue
        if image_kind == 'special':
            reasons.add('data_not_regular')
            continue
        if image_kind == 'unreadable':
            reasons.add('data_unreadable')
            continue
        if image_kind != 'regular':
            continue
        image_digest = hasher.digest(image, 'image', reasons)
        if image_digest is None:
            continue
        _add_inventory(entries, image, split + '_image', image_digest)
        count += 1
        label = dataset / 'labels' / (Path(name).stem + '.txt')
        if _listed_path_denial(label, 'data', reasons):
            continue
        label_kind = _file_kind(label)
        if label_kind == 'symlink':
            reasons.add('label_symlink')
            continue
        if label_kind == 'special':
            reasons.add('label_not_regular')
            continue
        if label_kind == 'unreadable':
            reasons.add('label_unreadable')
            continue
        if label_kind == 'missing':
            reasons.add('label_missing')
            continue
        label_digest = hasher.digest(label, 'label', reasons)
        if label_digest is None:
            continue
        _add_inventory(entries, label, split + '_label', label_digest)
        used_labels.add(str(label))
    return count


def _scan_orphan_labels(
    dataset: Path,
    hasher: _Hasher,
    entries: dict[str, dict[str, Any]],
    reasons: set[str],
    used_labels: set[str],
) -> None:
    labels_dir = dataset / 'labels'
    for name in _list_dir(labels_dir, 'labels', reasons):
        if not name.lower().endswith('.txt'):
            continue
        path = labels_dir / name
        if str(path) in used_labels:
            continue
        if _listed_path_denial(path, 'data', reasons):
            continue
        kind = _file_kind(path)
        if kind == 'symlink':
            reasons.add('label_symlink')
            continue
        if kind == 'special':
            reasons.add('label_not_regular')
            continue
        if kind == 'unreadable':
            reasons.add('label_unreadable')
            continue
        if kind != 'regular':
            continue
        digest = hasher.digest(path, 'label', reasons)
        if digest is not None:
            _add_inventory(entries, path, 'orphan_label', digest)


def _collect_inventory(
    data_root: Path,
    reasons: set[str],
    hasher: _Hasher,
) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    train_images = 0
    for dataset in _dataset_dirs(data_root, reasons):
        used_labels: set[str] = set()
        for split in _SPLITS:
            found = _scan_split(dataset, split, hasher, entries, reasons, used_labels)
            if split == 'train':
                train_images += found
        _scan_orphan_labels(dataset, hasher, entries, reasons, used_labels)
    if train_images < 1:
        reasons.add('train_empty')
    return entries


def _manifest_split_components(manifest: Path, root: Path) -> set[str]:
    '''Return distinct whole split components between *root* and a manifest.'''
    try:
        relative = manifest.relative_to(root)
    except ValueError:
        return set()
    return {
        part.casefold()
        for part in relative.parts
        if part.casefold() in _SPLIT_COMPONENTS
    }


def _find_manifests(root: Path, reasons: set[str]) -> list[Path]:
    found: list[Path] = []

    def walk(directory: Path, depth: int) -> None:
        if depth > 64:
            reasons.add('data_tree_too_deep')
            return
        for name in _list_dir(directory, 'data_root', reasons):
            if name.casefold() == 'test':
                continue
            path = directory / name
            if _listed_path_denial(path, 'data_tree', reasons):
                continue
            kind = _file_kind(path)
            if kind == 'symlink':
                reasons.add('data_tree_symlink')
                continue
            if kind == 'unreadable':
                reasons.add('data_unreadable')
                continue
            if name == 'images.jsonl':
                if len(_manifest_split_components(path, root)) >= 2:
                    reasons.add('data_tree_split_ambiguous')
                elif kind == 'regular':
                    found.append(path)
                elif kind in ('special', 'directory'):
                    reasons.add('manifest_not_regular')
                elif kind == 'unreadable':
                    reasons.add('manifest_unreadable')
            elif kind == 'directory':
                walk(path, depth + 1)

    walk(root, 0)
    return found


def _within_roots(path: Path, roots: Sequence[Path]) -> bool:
    return any(path == root or path.is_relative_to(root) for root in roots)


def _origin_test_subtree(path: Path, roots: Sequence[Path]) -> bool:
    '''Return True when *path* falls under a test subtree of its allowed root.

    Only components below the approved origin root that lexically contains
    *path* count, so an approved root such as ``tmp/test/synth`` stays usable
    even though an ancestor is named ``test``.  The classification is lexical
    and never stats, lists, or opens anything.
    '''
    try:
        absolute = Path(os.path.abspath(path))
    except (OSError, ValueError):
        return False
    for root in roots:
        try:
            relative = absolute.relative_to(root)
        except ValueError:
            continue
        return any(part.casefold() == 'test' for part in relative.parts)
    return False


def _probe_manifest_candidate(
    candidate: Path,
    *,
    direct: bool,
    allowed_roots: Sequence[Path],
    hasher: _Hasher,
    reasons: set[str],
) -> tuple[str, tuple[Path, tuple[int, str]] | None]:
    if _origin_test_subtree(candidate, allowed_roots):
        reasons.add('manifest_image_forbidden')
        return 'denied', None
    problem = _lexical_problem(str(candidate))
    if problem == 'unsafe':
        reasons.add('manifest_image_unsafe')
        return 'denied', None
    if problem == 'locked':
        reasons.add('manifest_image_locked')
        return 'denied', None
    try:
        absolute = Path(os.path.abspath(candidate))
    except (OSError, ValueError):
        reasons.add('manifest_image_unsafe')
        return 'denied', None
    if not _within_roots(absolute, allowed_roots):
        if direct:
            reasons.add('manifest_image_outside')
            return 'denied', None
        return 'outside', None
    link = _symlink_component(absolute)
    if link == 'symlink':
        reasons.add('manifest_image_symlink')
        return 'denied', None
    if link == 'unreadable':
        reasons.add('manifest_image_unreadable')
        return 'denied', None
    kind = _file_kind(absolute)
    if kind == 'missing':
        return 'missing', None
    if kind == 'symlink':
        reasons.add('manifest_image_symlink')
        return 'denied', None
    if kind == 'unreadable':
        reasons.add('manifest_image_unreadable')
        return 'denied', None
    if kind != 'regular':
        reasons.add('manifest_image_not_regular')
        return 'denied', None
    digest = hasher.digest(absolute, 'manifest_image', reasons)
    if digest is None:
        return 'denied', None
    return 'found', (absolute, digest)


def _resolve_manifest_image(
    manifest_dir: Path,
    recorded: str,
    allowed_roots: Sequence[Path],
    hasher: _Hasher,
    reasons: set[str],
) -> tuple[Path, tuple[int, str]] | None:
    if chr(0) in recorded or chr(92) in recorded:
        reasons.add('manifest_image_unsafe')
        return None
    parts = Path(recorded).parts
    if '..' in parts:
        reasons.add('manifest_image_unsafe')
        return None
    for part in parts:
        if _part_denied(part):
            reasons.add('manifest_image_locked')
            return None
    direct = Path(recorded)
    if not direct.is_absolute():
        direct = manifest_dir / direct
    status, found = _probe_manifest_candidate(
        direct,
        direct=True,
        allowed_roots=allowed_roots,
        hasher=hasher,
        reasons=reasons,
    )
    if status == 'denied':
        return None
    if status == 'found':
        return found
    for index, part in enumerate(parts):
        if part.startswith('scale-'):
            candidate = manifest_dir.joinpath(*parts[index + 1:])
            status, found = _probe_manifest_candidate(
                candidate,
                direct=False,
                allowed_roots=allowed_roots,
                hasher=hasher,
                reasons=reasons,
            )
            if status == 'denied':
                return None
            if status == 'found':
                return found
            break
    name = Path(recorded).name
    if not name:
        reasons.add('manifest_image_missing')
        return None
    status, found = _probe_manifest_candidate(
        manifest_dir / name,
        direct=False,
        allowed_roots=allowed_roots,
        hasher=hasher,
        reasons=reasons,
    )
    if status == 'denied':
        return None
    if status == 'found':
        return found
    matches: list[tuple[Path, tuple[int, str]]] = []
    for child_name in _list_dir(manifest_dir, 'manifest', reasons):
        if child_name.casefold() == 'test':
            continue
        child = manifest_dir / child_name
        if _listed_path_denial(child, 'manifest_image', reasons):
            return None
        child_kind = _file_kind(child)
        if child_kind == 'symlink':
            reasons.add('manifest_image_symlink')
            return None
        if child_kind != 'directory':
            continue
        status, found = _probe_manifest_candidate(
            child / name,
            direct=False,
            allowed_roots=allowed_roots,
            hasher=hasher,
            reasons=reasons,
        )
        if status == 'denied':
            return None
        if status == 'found' and found is not None:
            matches.append(found)
    if len(matches) > 1:
        reasons.add('manifest_image_ambiguous')
        return None
    if len(matches) == 1:
        return matches[0]
    reasons.add('manifest_image_missing')
    return None


def _process_manifest(
    manifest: Path,
    allowed_roots: Sequence[Path],
    hasher: _Hasher,
    entries: dict[str, dict[str, Any]],
    reasons: set[str],
) -> dict[str, Any] | None:
    raw = _read_hashed(manifest, 'manifest', reasons, collect=True)
    if raw is None:
        return None
    payload = raw['bytes']
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        reasons.add('manifest_utf8_invalid')
        return None
    if chr(0xFFFD) in text:
        reasons.add('manifest_utf8_invalid')
        return None
    rows: list[dict[str, Any]] = []
    for line in text.split(chr(10)):
        line_text = line[:-1] if line.endswith(chr(13)) else line
        if not line_text.strip():
            continue
        document = _parse_json_text(line_text, 'manifest', reasons)
        if document is None:
            return None
        if not isinstance(document, dict):
            reasons.add('manifest_row_invalid')
            return None
        reference = document.get('reference')
        image = document.get('image')
        if not _is_text(reference) or not _is_text(image):
            reasons.add('manifest_row_invalid')
            return None
        try:
            reference_bytes = reference.encode('utf-8')
            row_bytes = line_text.encode('utf-8')
        except UnicodeEncodeError:
            reasons.add('manifest_row_invalid')
            return None
        resolved = _resolve_manifest_image(
            manifest.parent,
            image,
            allowed_roots,
            hasher,
            reasons,
        )
        if resolved is None:
            return None
        image_path, image_digest = resolved
        _add_inventory(entries, image_path, 'manifest_image', image_digest)
        rows.append(
            {
                'index': len(rows),
                'row_sha256': _sha256_bytes(row_bytes),
                'reference_sha256': _sha256_bytes(reference_bytes),
                'image_path': str(image_path),
                'image_sha256': image_digest[1],
            }
        )
    return {
        'path': str(manifest),
        'size': raw['size'],
        'sha256': raw['sha256'],
        'rows': rows,
    }


def _collect_manifests(
    data_root: Path,
    synth_roots: Sequence[Path],
    reasons: set[str],
    hasher: _Hasher,
    entries: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    found = _find_manifests(data_root, reasons)
    for root in synth_roots:
        found.extend(_find_manifests(root, reasons))
    unique = sorted({str(path): path for path in found}.values(), key=str)
    allowed_roots = [data_root, *synth_roots]
    manifests: list[dict[str, Any]] = []
    for manifest in unique:
        entry = _process_manifest(manifest, allowed_roots, hasher, entries, reasons)
        if entry is not None:
            manifests.append(entry)
    return manifests


def _parse_synth_roots(raw: str, data_root: Path, reasons: set[str]) -> list[Path]:
    if raw == '':
        reasons.add('synth_root_empty_segment')
        return []
    roots: list[Path] = []
    seen_paths: set[str] = set()
    for segment in raw.split(os.pathsep):
        if segment == '':
            reasons.add('synth_root_empty_segment')
            continue
        if not _strict_text(segment):
            reasons.add('synth_root_invalid')
            continue
        if not Path(segment).is_absolute():
            reasons.add('synth_root_relative')
            continue
        problem = _lexical_problem(segment)
        if problem == 'unsafe':
            reasons.add('synth_root_invalid')
            continue
        if problem == 'locked':
            reasons.add('synth_root_locked')
            continue
        path = Path(os.path.abspath(segment))
        key = str(path)
        if key in seen_paths:
            reasons.add('synth_root_duplicate')
            continue
        seen_paths.add(key)
        link = _symlink_component(path)
        if link == 'symlink':
            reasons.add('synth_root_symlink')
            continue
        if link == 'unreadable':
            reasons.add('synth_root_unreadable')
            continue
        kind = _file_kind(path)
        if kind == 'missing':
            reasons.add('synth_root_missing')
            continue
        if kind == 'symlink':
            reasons.add('synth_root_symlink')
            continue
        if kind != 'directory':
            reasons.add('synth_root_not_directory')
            continue
        if path == data_root or path.is_relative_to(data_root) or data_root.is_relative_to(path):
            reasons.add('synth_root_overlap')
            continue
        roots.append(path)
    for index, first in enumerate(roots):
        for second in roots[index + 1:]:
            if first.is_relative_to(second) or second.is_relative_to(first):
                reasons.add('synth_root_overlap')
    roots.sort(key=str)
    return roots


def _synth_declaration(
    synth_root: object,
    environ: Mapping[str, str],
    reasons: set[str],
) -> tuple[str | None, str | None]:
    if 'QALAM_SYNTH_ROOT' in environ:
        raw = environ.get('QALAM_SYNTH_ROOT')
        if not isinstance(raw, str):
            reasons.add('synth_root_invalid')
            return None, None
        if not _strict_text(raw):
            reasons.add('synth_root_invalid')
            return None, None
        if synth_root is None:
            reasons.add('synth_root_undeclared')
            return raw, None
        if not isinstance(synth_root, str):
            reasons.add('synth_root_invalid')
            return raw, None
        if synth_root != raw:
            reasons.add('synth_root_mismatch')
            return raw, None
        if raw == '':
            # A key-present empty value is an undeclared root whether or not
            # the caller also declares the empty string explicitly.
            reasons.add('synth_root_undeclared')
            return raw, None
        return raw, raw
    if synth_root is not None:
        reasons.add('synth_root_undeclared')
        if isinstance(synth_root, str) and _strict_text(synth_root):
            return synth_root, None
        reasons.add('synth_root_invalid')
        return None, None
    return None, None


def _bind_resume(
    config: Mapping[str, Any],
    stage: str,
    reasons: set[str],
) -> dict[str, Any]:
    resume = _empty_resume()
    resume_from = config.get('resume_from')
    resume_state = config.get('resume_state')
    if not isinstance(resume_from, str) or not resume_from.strip():
        if isinstance(resume_state, str) and resume_state.strip():
            reasons.add('resume_state_without_adapter')
        return resume
    adapter = _existing_directory(resume_from, 'resume_from', reasons)
    if adapter is None:
        return resume
    resume['resume_from'] = str(adapter)
    adapter_config = adapter / 'adapter_config.json'
    adapter_kind = _file_kind(adapter_config)
    adapter_bytes: bytes | None = None
    if adapter_kind == 'symlink':
        reasons.add('resume_adapter_config_symlink')
    elif adapter_kind == 'special':
        reasons.add('resume_adapter_config_not_regular')
    elif adapter_kind == 'unreadable':
        reasons.add('resume_adapter_config_unreadable')
    elif adapter_kind == 'missing':
        reasons.add('resume_adapter_config_missing')
    else:
        config_raw = _read_hashed(
            adapter_config, 'resume_adapter_config', reasons, collect=True
        )
        if config_raw is not None:
            resume['adapter_config_sha256'] = config_raw['sha256']
            adapter_bytes = config_raw['bytes']
    weight_names = (
        'adapter_model.safetensors',
        'adapter_model.bin',
        'adapter_model.safetensors.index.json',
        'adapter_model.bin.index.json',
    )
    present: list[str] = []
    for name in weight_names:
        kind = _file_kind(adapter / name)
        if kind == 'symlink':
            reasons.add('resume_weights_symlink')
        elif kind == 'special':
            reasons.add('resume_weights_not_regular')
        elif kind == 'unreadable':
            reasons.add('resume_weights_unreadable')
        elif kind == 'regular':
            present.append(name)
    weights: list[dict[str, Any]] = []
    if len(present) > 1:
        reasons.add('resume_weights_conflict')
    elif not present:
        reasons.add('resume_weights_missing')
    else:
        name = present[0]
        if name.endswith('.index.json'):
            index_raw = _read_hashed(adapter / name, 'resume_index', reasons, collect=True)
            if index_raw is not None:
                weights.append(
                    {
                        'path': str(adapter / name),
                        'size': index_raw['size'],
                        'sha256': index_raw['sha256'],
                    }
                )
                document = _load_strict_json(index_raw['bytes'], 'resume_index', reasons)
                if document is not None and not isinstance(document, dict):
                    reasons.add('resume_index_invalid')
                    document = None
                if isinstance(document, dict):
                    weight_map = document.get('weight_map')
                    if not isinstance(weight_map, Mapping) or not weight_map:
                        reasons.add('resume_index_invalid')
                    else:
                        shards: set[str] = set()
                        for shard in weight_map.values():
                            if not _is_text(shard):
                                reasons.add('resume_index_invalid')
                                continue
                            shards.add(shard)
                        for shard in sorted(shards):
                            problem = _lexical_problem(shard)
                            if problem == 'unsafe':
                                reasons.add('resume_shard_invalid')
                                continue
                            if problem == 'locked':
                                reasons.add('resume_shard_locked')
                                continue
                            shard_path = Path(os.path.abspath(adapter / shard))
                            if not shard_path.is_relative_to(adapter):
                                reasons.add('resume_shard_outside')
                                continue
                            shard_link = _symlink_component(shard_path)
                            if shard_link == 'symlink':
                                reasons.add('resume_shard_symlink')
                                continue
                            if shard_link == 'unreadable':
                                reasons.add('resume_shard_unreadable')
                                continue
                            shard_kind = _file_kind(shard_path)
                            if shard_kind == 'missing':
                                reasons.add('resume_shard_missing')
                                continue
                            if shard_kind == 'symlink':
                                reasons.add('resume_shard_symlink')
                                continue
                            if shard_kind == 'unreadable':
                                reasons.add('resume_shard_unreadable')
                                continue
                            if shard_kind != 'regular':
                                reasons.add('resume_shard_not_regular')
                                continue
                            shard_raw = _read_hashed(shard_path, 'resume_shard', reasons)
                            if shard_raw is None:
                                continue
                            weights.append(
                                {
                                    'path': str(shard_path),
                                    'size': shard_raw['size'],
                                    'sha256': shard_raw['sha256'],
                                }
                            )
        else:
            weight_raw = _read_hashed(adapter / name, 'resume_weights', reasons)
            if weight_raw is not None:
                weights.append(
                    {
                        'path': str(adapter / name),
                        'size': weight_raw['size'],
                        'sha256': weight_raw['sha256'],
                    }
                )
    resume['weights'] = sorted(weights, key=lambda item: item['path'])
    document: object = None
    if adapter_bytes is not None:
        document = _load_strict_json(adapter_bytes, 'resume_adapter_config', reasons)
        if document is not None and not isinstance(document, dict):
            reasons.add('resume_adapter_config_invalid')
            document = None
    if isinstance(document, dict):
        base_model = document.get('base_model_name_or_path')
        if not isinstance(base_model, str) or base_model != config.get('model_id'):
            reasons.add('resume_base_model_mismatch')
        else:
            resume['base_model_name_or_path'] = base_model
        rank = document.get('r')
        llm_rank = config.get('lora_r_llm')
        if llm_rank is None:
            llm_rank = config.get('lora_r')
        if type(rank) is not int or rank != llm_rank:
            reasons.add('resume_rank_mismatch')
        else:
            resume['rank'] = rank
        vision_rank = config.get('lora_r_vision')
        if type(vision_rank) is int and vision_rank != llm_rank:
            pattern = document.get('rank_pattern')
            if not isinstance(pattern, Mapping) or not pattern:
                reasons.add('resume_rank_pattern_invalid')
            else:
                tokens = {'qkv': False, 'attn.proj': False}
                for key, value in pattern.items():
                    if not isinstance(key, str):
                        reasons.add('resume_rank_pattern_invalid')
                        continue
                    for token in tokens:
                        if token in key:
                            tokens[token] = True
                            if type(value) is not int or value != vision_rank:
                                reasons.add('resume_rank_mismatch')
                if not all(tokens.values()):
                    reasons.add('resume_rank_pattern_invalid')
    if isinstance(resume_state, str) and resume_state.strip():
        expected_state = adapter / 'train_state.pt'
        state_path = _absolute_path(resume_state, 'resume_state', reasons)
        if state_path is None:
            return resume
        try:
            canonical_expected = Path(os.path.abspath(expected_state))
        except (OSError, ValueError):
            reasons.add('resume_state_path_invalid')
            return resume
        if str(state_path) != str(canonical_expected):
            reasons.add('resume_state_path_invalid')
            return resume
        if stage == 'grpo':
            reasons.add('resume_state_stage_unsupported')
            return resume
        if config.get('loop') == 'trainer':
            reasons.add('resume_state_loop_unsupported')
            return resume
        state_kind = _file_kind(state_path)
        if state_kind == 'missing':
            reasons.add('resume_state_missing')
            return resume
        if state_kind == 'symlink':
            reasons.add('resume_state_symlink')
            return resume
        if state_kind == 'unreadable':
            reasons.add('resume_state_unreadable')
            return resume
        if state_kind != 'regular':
            reasons.add('resume_state_not_regular')
            return resume
        state_raw = _read_hashed(state_path, 'resume_state', reasons)
        if state_raw is None:
            return resume
        if state_raw['size'] < 1:
            reasons.add('resume_state_empty')
            return resume
        resume['resume_state'] = {
            'path': str(state_path),
            'size': state_raw['size'],
            'sha256': state_raw['sha256'],
        }
    return resume


def _inventory_list(entries: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'path': entry['path'],
            'roles': sorted(entry['roles']),
            'size': entry['size'],
            'sha256': entry['sha256'],
        }
        for entry in sorted(entries.values(), key=lambda item: item['path'])
    ]


def _safe_stage(value: object) -> str:
    '''Return exactly sft or grpo; every other requested stage falls back to sft.'''
    return value if isinstance(value, str) and value in ('sft', 'grpo') else 'sft'


def _finalize(
    reasons: set[str],
    *,
    stage: str = 'sft',
    config_bytes: object = None,
    config: Mapping[str, Any] | None = None,
    data_root: Path | None = None,
    synth_declared: str | None = None,
    synth_roots: Sequence[Path] = (),
    inventory: Sequence[Mapping[str, Any]] = (),
    manifests: Sequence[Mapping[str, Any]] = (),
    model_id: str = '',
    initializer: Mapping[str, Any] | None = None,
    verification: str = 'declared_only',
    resume: Mapping[str, Any] | None = None,
    preflight: Mapping[str, Any] | None = None,
    expected_digests: Mapping[str, str] | None = None,
    local_base: Mapping[str, Any] | None = None,
    local_base_declared: bool = False,
) -> dict[str, Any]:
    config_out = dict(config) if config is not None else {}
    resume_out = dict(resume) if resume is not None else _empty_resume()
    if isinstance(config_bytes, bytes):
        config_sha = _sha256_bytes(config_bytes)
    else:
        config_sha = ''
    report: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'decision': 'deny',
        'reason_codes': [],
        'stage': stage,
        'config_sha256': config_sha,
        'effective_config_sha256': _sha256_canonical(config_out),
        'config': config_out,
        'data_root': str(data_root) if data_root is not None else '',
        'synth_roots': {
            'declared': synth_declared,
            'roots': [str(root) for root in synth_roots],
        },
        'inventory_sha256': _sha256_canonical(list(inventory)),
        'inventory': list(inventory),
        'manifest_sha256': _sha256_canonical(list(manifests)),
        'manifests': list(manifests),
        'model_id': model_id,
        'initializer': dict(initializer) if initializer is not None else None,
        'initializer_verification': verification,
        'resume_sha256': _sha256_canonical(resume_out),
        'resume': resume_out,
        'preflight': dict(preflight) if preflight is not None else None,
        'binding_sha256': '',
    }
    if local_base_declared:
        # Emitted if and only if the caller supplied the option: a failed local
        # check is null, and an absent check omits the key entirely.  The field
        # participates in binding_sha256 whenever it is present.
        report['local_base'] = dict(local_base) if local_base is not None else None
    stable = {key: value for key, value in report.items() if key not in {'decision', 'reason_codes', 'binding_sha256'}}
    report['binding_sha256'] = _sha256_canonical(stable)
    for key, value in (expected_digests or {}).items():
        if report.get(key) != value:
            reasons.add('expected_mismatch')
    if reasons:
        report['decision'] = 'deny'
        report['reason_codes'] = sorted(reasons)
    else:
        report['decision'] = 'match'
        report['reason_codes'] = []
    return report


def _bind_training_inputs(
    config_bytes: bytes,
    *,
    data_root: str | Path,
    synth_root: str | None = None,
    environ: Mapping[str, str] | None = None,
    preflight_result: Mapping[str, Any] | None = None,
    initializer: Mapping[str, Any] | None = None,
    initializer_asset_id: str | None = None,
    expected: Mapping[str, Any] | None = None,
    stage: str = 'sft',
    local_base: str | Path | None = None,
) -> dict[str, Any]:
    '''Validate every training input and return a sanitized match/deny report.'''
    reasons: set[str] = set()
    hasher = _Hasher()
    stage_out = _safe_stage(stage)
    if stage_out != stage:
        reasons.add('stage_invalid')
    config: dict[str, Any] = {}
    raw_config = _load_strict_json(config_bytes, 'config', reasons)
    if raw_config is not None:
        config, config_reasons = _validate_config(raw_config)
        reasons |= config_reasons
        _check_config_paths(config, reasons)
    expected_digests: dict[str, str] | None = None
    if expected is not None:
        expected_digests = _validate_expected(expected, reasons)
    if environ is None:
        env: Mapping[str, str] = os.environ
    elif isinstance(environ, Mapping):
        env = environ
    else:
        reasons.add('environ_invalid')
        env = {}
    if any(str(key).upper() in _BYPASS_ENV for key in env):
        reasons.add('bypass_env_detected')
    preflight: dict[str, Any] | None = None
    if preflight_result is not None:
        preflight = _validate_preflight(preflight_result, reasons)
    initializer_out, bound = _validate_initializer(
        initializer, config, preflight, initializer_asset_id, reasons
    )
    verification = 'declared_only'
    if bound:
        verification = 'declared_and_preflight_asset_bound'
    local_declared = local_base is not None
    local_out: dict[str, Any] | None = None
    if expected is not None:
        # Structural and initializer cross-checks for prior local evidence are
        # lexical only and run before any local filesystem probe.
        _validate_expected_local(expected, initializer_out, reasons)
    if local_declared and not reasons:
        # Every existing config/expected/environment/preflight/initializer check
        # has passed, so this is the first local read and it happens before the
        # data-root inventory traversal.  A failure leaves the prior
        # declaration/preflight status and never claims local verification.
        local_out = _verify_local_base(local_base, initializer_out or {}, reasons)
        if not reasons and local_out is not None:
            verification = _local_base_status(local_out['kind'], bound)
    model_id = config.get('model_id')
    if not isinstance(model_id, str):
        model_id = ''
    data_path: Path | None = None
    synth_declared: str | None = None
    synth_paths: list[Path] = []
    inventory: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    resume = _empty_resume()
    if not reasons:
        data_path = _existing_directory(data_root, 'data_root', reasons)
        if data_path is not None:
            synth_declared, declared = _synth_declaration(synth_root, env, reasons)
            if declared is not None:
                synth_paths = _parse_synth_roots(declared, data_path, reasons)
            if not reasons:
                entries = _collect_inventory(data_path, reasons, hasher)
                manifests = _collect_manifests(
                    data_path, synth_paths, reasons, hasher, entries
                )
                inventory = _inventory_list(entries)
                resume = _bind_resume(config, stage_out, reasons)
    return _finalize(
        reasons,
        stage=stage_out,
        config_bytes=config_bytes,
        config=config,
        data_root=data_path,
        synth_declared=synth_declared,
        synth_roots=synth_paths,
        inventory=inventory,
        manifests=manifests,
        model_id=model_id,
        initializer=initializer_out,
        verification=verification,
        resume=resume,
        preflight=preflight,
        expected_digests=expected_digests,
        local_base=local_out,
        local_base_declared=local_declared,
    )


def bind_training_inputs(
    config_bytes: bytes,
    *,
    data_root: str | Path,
    synth_root: str | None = None,
    environ: Mapping[str, str] | None = None,
    preflight_result: Mapping[str, Any] | None = None,
    initializer: Mapping[str, Any] | None = None,
    initializer_asset_id: str | None = None,
    expected: Mapping[str, Any] | None = None,
    stage: str = 'sft',
    local_base: str | Path | None = None,
) -> dict[str, Any]:
    '''Validate every training input and return a sanitized match/deny report.'''
    try:
        return _bind_training_inputs(
            config_bytes,
            data_root=data_root,
            synth_root=synth_root,
            environ=environ,
            preflight_result=preflight_result,
            initializer=initializer,
            initializer_asset_id=initializer_asset_id,
            expected=expected,
            stage=stage,
            local_base=local_base,
        )
    except Exception:
        # Preserve the exact raw config digest even on a sanitized fallback
        # deny; never surface the exception text.  A supplied-but-failed local
        # check stays visible as a null field.
        return _finalize(
            {'internal_error'},
            stage=_safe_stage(stage),
            config_bytes=config_bytes,
            local_base_declared=local_base is not None,
        )


_CLI_OPTIONS = frozenset(
    {
        '--config',
        '--data-root',
        '--synth-root',
        '--initializer',
        '--initializer-asset-id',
        '--preflight-result',
        '--expected',
        '--stage',
        '--output',
        '--local-base',
    }
)
_REQUIRED_CLI_OPTIONS = ('--config', '--data-root', '--output')


def _cli_local_base_declared(argv: Sequence[str]) -> bool:
    '''True when raw argv names --local-base at all, even a malformed value.'''
    for token in argv:
        if token == '--local-base' or token.startswith('--local-base='):
            return True
    return False


def _parse_cli(argv: Sequence[str]) -> tuple[dict[str, str], set[str]]:
    parsed: dict[str, str] = {}
    reasons: set[str] = set()
    index = 0
    while index < len(argv):
        token = argv[index]
        if not token.startswith('--'):
            reasons.add('cli_unexpected_positional')
            index += 1
            continue
        if '=' in token:
            name, value = token.split('=', 1)
            index += 1
        else:
            name = token
            value = ''
            if index + 1 < len(argv) and not argv[index + 1].startswith('--'):
                value = argv[index + 1]
                index += 2
            else:
                index += 1
        if name not in _CLI_OPTIONS:
            reasons.add('cli_unknown_argument')
            continue
        if not value:
            reasons.add('cli_missing_argument_value')
            continue
        if name in parsed:
            reasons.add('cli_duplicate_argument')
            continue
        parsed[name] = value
    for name in _REQUIRED_CLI_OPTIONS:
        if name not in parsed:
            reasons.add('cli_missing_required_argument')
    return parsed, reasons


def _read_cli_bytes(value: object, prefix: str, reasons: set[str]) -> bytes | None:
    path = _absolute_path(value, prefix, reasons)
    if path is None:
        return None
    raw = _read_hashed(path, prefix, reasons, collect=True)
    if raw is None:
        return None
    return raw['bytes']


def _read_cli_json(value: object, prefix: str, reasons: set[str]) -> object | None:
    if value is None:
        return None
    payload = _read_cli_bytes(value, prefix, reasons)
    if payload is None:
        return None
    return _load_strict_json(payload, prefix, reasons)


def _write_report(value: str, report: Mapping[str, Any]) -> bool:
    reasons: set[str] = set()
    path = _absolute_path(value, 'output', reasons)
    if path is None:
        return False
    if _symlink_component(path) is not None:
        return False
    if _file_kind(path) != 'missing':
        return False
    parent = path.parent
    if _file_kind(parent) != 'directory':
        return False
    if _symlink_component(parent) is not None:
        return False
    payload = _json_bytes(report)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError:
        return False
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o600)
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            pass
        return False
    return True


def _emit(value: str, report: Mapping[str, Any]) -> bool:
    if _write_report(value, report):
        return True
    print('train-input-binding: cannot create output', file=sys.stderr)
    return False


def _main(argv: Sequence[str]) -> int:
    # Detected from raw argv so a malformed --local-base value still emits the
    # null field on every early deny path.
    local_declared = _cli_local_base_declared(argv)
    parsed, arg_reasons = _parse_cli(argv)
    output = parsed.get('--output')
    if arg_reasons:
        report = _finalize(
            arg_reasons,
            stage=_safe_stage(parsed.get('--stage')),
            local_base_declared=local_declared,
        )
        if output is not None and not _emit(output, report):
            return 4
        return 2
    if any(str(key).upper() in _BYPASS_ENV for key in os.environ):
        report = _finalize(
            {'bypass_env_detected'},
            stage=_safe_stage(parsed.get('--stage')),
            local_base_declared=local_declared,
        )
        if output is not None and not _emit(output, report):
            return 4
        return 3
    read_reasons: set[str] = set()
    config_bytes = _read_cli_bytes(parsed['--config'], 'cli_config', read_reasons)
    initializer = _read_cli_json(parsed.get('--initializer'), 'cli_initializer', read_reasons)
    preflight = _read_cli_json(parsed.get('--preflight-result'), 'cli_preflight', read_reasons)
    expected = _read_cli_json(parsed.get('--expected'), 'cli_expected', read_reasons)
    optional_documents = (
        ('--initializer', 'cli_initializer', initializer),
        ('--preflight-result', 'cli_preflight', preflight),
        ('--expected', 'cli_expected', expected),
    )
    for option, prefix, document in optional_documents:
        if parsed.get(option) is not None and document is None and not read_reasons:
            read_reasons.add(prefix + '_invalid')
    if read_reasons or config_bytes is None:
        report = _finalize(
            read_reasons,
            stage=_safe_stage(parsed.get('--stage')),
            local_base_declared=local_declared,
        )
        if output is not None and not _emit(output, report):
            return 4
        return 3
    result = bind_training_inputs(
        config_bytes,
        data_root=parsed['--data-root'],
        synth_root=parsed.get('--synth-root'),
        environ=None,
        preflight_result=preflight,
        initializer=initializer,
        initializer_asset_id=parsed.get('--initializer-asset-id'),
        expected=expected,
        stage=parsed.get('--stage', 'sft'),
        local_base=parsed.get('--local-base'),
    )
    if output is None:
        return 2
    if not _emit(output, result):
        return 4
    return 0 if result.get('decision') == 'match' else 3


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _main(args)
    except Exception:
        print('train-input-binding: sanitized internal failure', file=sys.stderr)
        return 5


if __name__ == '__main__':
    raise SystemExit(main())
