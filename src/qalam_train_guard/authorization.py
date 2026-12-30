"""Signed training authorization and initialized one-shot ledger.

No production key is embedded.  Public verification reads only the fixed
per-user trust document; public consumption requires an already initialized
matching ledger.  Private functions accept test-only trust, clocks, and paths.
Integrity evidence, authorization, and explicit launch remain separate.
"""

from __future__ import annotations

import base64
import binascii
import fcntl
import hashlib
import json
import os
import pwd
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import binding as _binding

__all__ = [
    'AuthorizationError',
    'AuthorizationExpectation',
    'VerifiedAuthorization',
    'consume_authorization',
    'expectation_from_mapping',
    'trusted_ledger_id',
    'verify_authorization',
]

_CONTEXT = b'qalam-training-authorization/v1\x00'
_SCHEMA = 'qalam-training-authorization/v1'
_TRUST_SCHEMA = 'qalam-training-authorization-trust/v1'
_LEDGER_SCHEMA = 'qalam-training-authorization-ledger/1'
_CLAIM_SCHEMA = 'qalam-training-authorization-claim/1'
_MAX_ENVELOPE = 262144
_MAX_SECURE_FILE = 1048576
_MAX_CLAIMS = 10000
_MAX_TTL = timedelta(seconds=900)
_MAX_SKEW = timedelta(seconds=60)
_MIN_NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
_DIGEST = re.compile(r'^[0-9a-f]{64}$')
_REVISION = re.compile(r'^[0-9a-f]{40}$')
_RUN_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_ASSET_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_TIMESTAMP = re.compile(r'^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$')
_BASE64 = re.compile(r'^[A-Za-z0-9+/]*={0,2}$')
_CLAIM_NAME = re.compile(r'^([0-9a-f]{64})[.]json$')
_TEMP_NAME = re.compile(r'^[.][0-9a-f]{16}[.]tmp$')
_ISSUER = object()

_PAYLOAD_KEYS = frozenset({
    'schema_version', 'guard_schema_version', 'key_id', 'ledger_id', 'run_id', 'nonce',
    'stage', 'issued_at', 'not_before', 'expires_at',
    'integrity_report_schema_version', 'integrity_report_sha256', 'binding_sha256',
    'effective_config_schema_version', 'effective_config_sha256', 'runtime_spec_sha256',
    'train_config_sha256', 'inventory_context_sha256', 'environment_sha256',
    'image_index_sha256', 'model_tree_sha256', 'asset_allowlist_sha256', 'registry_sha256',
    'preflight_result_sha256',
    'generation_card_sha256', 'correction_card_sha256', 'training_card_sha256',
    'approved_assets', 'approved_ancestors', 'local_base', 'resume',
})
_FACT_KEYS = _PAYLOAD_KEYS - {
    'schema_version', 'key_id', 'issued_at', 'not_before', 'expires_at', 'nonce'
}
_DIGEST_FIELDS = frozenset({
    'ledger_id', 'nonce', 'integrity_report_sha256', 'binding_sha256',
    'effective_config_sha256', 'runtime_spec_sha256', 'train_config_sha256',
    'inventory_context_sha256', 'environment_sha256', 'image_index_sha256', 'model_tree_sha256',
    'asset_allowlist_sha256', 'registry_sha256', 'preflight_result_sha256', 'generation_card_sha256',
    'correction_card_sha256', 'training_card_sha256',
})
_VERSIONS = {
    'guard_schema_version': 'qalam-train-guard/1',
    'integrity_report_schema_version': 'qalam-train-input-binding/1',
    'effective_config_schema_version': 'qalam-effective-train-config/1',
}
_CLAIM_KEYS = frozenset({
    'schema_version', 'ledger_id', 'run_id', 'nonce', 'envelope_sha256',
    'facts_sha256', 'key_id', 'stage', 'consumed_at',
})


class AuthorizationError(ValueError):
    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


def _fail(code: str) -> None:
    raise AuthorizationError(code) from None


@dataclass(frozen=True, slots=True)
class AuthorizationExpectation:
    facts_bytes: bytes


@dataclass(frozen=True, slots=True)
class VerifiedAuthorization:
    envelope_bytes: bytes
    payload_bytes: bytes
    facts_bytes: bytes
    envelope_sha256: str
    run_id: str
    nonce: str
    key_id: str
    stage: str
    ledger_id: str
    issuer: object


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
        ).encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError, RecursionError):
        _fail('authorization_not_serializable')
    raise AssertionError('unreachable')


def _limited(value: object) -> None:
    stack: list[tuple[object, int]] = [(value, 1)]
    active: set[int] = set()
    nodes = 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > 16384 or depth > 32:
            _fail('authorization_limits_exceeded')
        if isinstance(item, float):
            _fail('authorization_float_forbidden')
        if isinstance(item, Mapping):
            marker = id(item)
            if marker in active:
                _fail('authorization_cycle')
            active.add(marker)
            for key, child in item.items():
                if not isinstance(key, str):
                    _fail('authorization_key_invalid')
                stack.append((key, depth + 1))
                stack.append((child, depth + 1))
            active.remove(marker)
        elif isinstance(item, (list, tuple)):
            marker = id(item)
            if marker in active:
                _fail('authorization_cycle')
            active.add(marker)
            for child in item:
                stack.append((child, depth + 1))
            active.remove(marker)
        elif isinstance(item, str):
            if not _binding._strict_text(item):
                _fail('authorization_text_invalid')


def _parse(payload: object, code: str, *, maximum: int = _MAX_ENVELOPE) -> object:
    if type(payload) is not bytes or not payload or len(payload) > maximum:
        _fail(code)
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError:
        _fail(code)
    reasons: set[str] = set()
    document = _binding._parse_json_text(text, 'authorization', reasons)
    if document is None or reasons:
        _fail(code)
    _limited(document)
    return document


def _b64(value: object, size: int, code: str) -> bytes:
    if type(value) is not str or not value or len(value) % 4 or _BASE64.fullmatch(value) is None:
        _fail(code)
    try:
        raw = base64.b64decode(value.encode('ascii'), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError):
        _fail(code)
    if len(raw) != size or base64.b64encode(raw).decode('ascii') != value:
        _fail(code)
    return raw


def _timestamp(value: object, code: str = 'authorization_time_invalid') -> datetime:
    if type(value) is not str or _TIMESTAMP.fullmatch(value) is None:
        _fail(code)
    try:
        parsed = datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ')
    except ValueError:
        _fail(code)
    return parsed.replace(tzinfo=timezone.utc)


def _now(value: object) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        _fail('authorization_clock_invalid')
    current = value.astimezone(timezone.utc)
    if current < _MIN_NOW:
        _fail('authorization_clock_rollback')
    return current


def _text(value: object, code: str) -> str:
    if not _binding._is_text(value):
        _fail(code)
    return value


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _is_revision(value: object) -> bool:
    return isinstance(value, str) and _REVISION.fullmatch(value) is not None


def _is_run_id(value: object) -> bool:
    return isinstance(value, str) and _RUN_ID.fullmatch(value) is not None


def _asset_list(value: object, *, allow_empty: bool) -> None:
    if type(value) is not list or len(value) > 1024 or (not allow_empty and not value):
        _fail('authorization_assets_invalid')
    identities: list[str] = []
    for item in value:
        if not isinstance(item, dict) or set(item) not in (
            {'asset_id', 'revision', 'sha256'},
            {'asset_id', 'revision', 'tree_sha256'},
        ):
            _fail('authorization_assets_invalid')
        if not isinstance(item['asset_id'], str) or _ASSET_ID.fullmatch(item['asset_id']) is None:
            _fail('authorization_assets_invalid')
        if not _binding._is_text(item['revision']) or len(item['revision']) > 256:
            _fail('authorization_assets_invalid')
        digest = item.get('sha256', item.get('tree_sha256'))
        if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
            _fail('authorization_assets_invalid')
        identities.append(item['asset_id'])
    if identities != sorted(identities) or len(set(identities)) != len(identities):
        _fail('authorization_assets_invalid')


def _validate_facts(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _FACT_KEYS:
        _fail('authorization_facts_invalid')
    if value['guard_schema_version'] != _VERSIONS['guard_schema_version']:
        _fail('authorization_guard_invalid')
    if value['integrity_report_schema_version'] != _VERSIONS['integrity_report_schema_version']:
        _fail('authorization_integrity_schema_invalid')
    if value['effective_config_schema_version'] != _VERSIONS['effective_config_schema_version']:
        _fail('authorization_config_schema_invalid')
    if not isinstance(value['run_id'], str) or _RUN_ID.fullmatch(value['run_id']) is None:
        _fail('authorization_run_invalid')
    if value['stage'] not in ('sft', 'grpo'):
        _fail('authorization_stage_invalid')
    for key in _DIGEST_FIELDS - {'nonce'}:
        item = value[key]
        if not isinstance(item, str) or _DIGEST.fullmatch(item) is None:
            _fail('authorization_digest_invalid')
    _asset_list(value['approved_assets'], allow_empty=False)
    _asset_list(value['approved_ancestors'], allow_empty=True)
    base = value['local_base']
    if not isinstance(base, dict) or set(base) != {'model_id', 'revision', 'tree_sha256'}:
        _fail('authorization_base_invalid')
    _text(base['model_id'], 'authorization_base_invalid')
    if not _is_revision(base['revision']) or not _is_digest(base['tree_sha256']):
        _fail('authorization_base_invalid')
    resume = value['resume']
    if not isinstance(resume, dict) or set(resume) != {
        'mode', 'artifact_tree_sha256', 'parent_run_id'
    }:
        _fail('authorization_resume_invalid')
    if resume['mode'] == 'none':
        if resume['artifact_tree_sha256'] is not None or resume['parent_run_id'] is not None:
            _fail('authorization_resume_invalid')
    elif resume['mode'] == 'safe_checkpoint':
        if not _is_digest(resume['artifact_tree_sha256']):
            _fail('authorization_resume_invalid')
        if not isinstance(resume['parent_run_id'], str) or _RUN_ID.fullmatch(resume['parent_run_id']) is None:
            _fail('authorization_resume_invalid')
    else:
        _fail('authorization_resume_invalid')
    return value


def _facts(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {key: payload[key] for key in _FACT_KEYS}


def expectation_from_mapping(value: Mapping[str, Any]) -> AuthorizationExpectation:
    facts = _validate_facts(value)
    return AuthorizationExpectation(_canonical(facts))


def _expectation(payload: bytes) -> dict[str, Any]:
    value = _validate_facts(_parse(payload, 'authorization_expectation_invalid'))
    if _canonical(value) != payload:
        _fail('authorization_expectation_noncanonical')
    return value


def _trust(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        'schema_version', 'ledger_id', 'keys', 'revoked_key_ids'
    }:
        _fail('authorization_trust_invalid')
    if value['schema_version'] != _TRUST_SCHEMA or not _is_digest(value['ledger_id']):
        _fail('authorization_trust_invalid')
    keys = value['keys']
    if type(keys) is not list or not keys or len(keys) > 128:
        _fail('authorization_trust_invalid')
    identities: list[str] = []
    for item in keys:
        if not isinstance(item, dict) or set(item) != {
            'key_id', 'public_key', 'not_before', 'expires_at'
        }:
            _fail('authorization_trust_invalid')
        _text(item['key_id'], 'authorization_trust_invalid')
        _b64(item['public_key'], 32, 'authorization_trust_invalid')
        start = _timestamp(item['not_before'], 'authorization_trust_invalid')
        end = _timestamp(item['expires_at'], 'authorization_trust_invalid')
        if start >= end:
            _fail('authorization_trust_invalid')
        identities.append(item['key_id'])
    revoked = value['revoked_key_ids']
    if (
        type(revoked) is not list
        or any(not isinstance(item, str) for item in revoked)
        or revoked != sorted(revoked)
        or len(set(revoked)) != len(revoked)
        or identities != sorted(identities)
        or len(set(identities)) != len(identities)
    ):
        _fail('authorization_trust_invalid')
    return value


def _check_freshness(payload: Mapping[str, Any], current: datetime) -> None:
    issued = _timestamp(payload['issued_at'])
    not_before = _timestamp(payload['not_before'])
    expires = _timestamp(payload['expires_at'])
    if not issued <= not_before < expires:
        _fail('authorization_time_invalid')
    if expires - issued > _MAX_TTL or expires - not_before > _MAX_TTL:
        _fail('authorization_ttl_exceeded')
    if issued > current + _MAX_SKEW:
        _fail('authorization_future_issued')
    if not not_before <= current < expires:
        _fail('authorization_expired')


def _verify_with_trust(
    envelope_bytes: bytes,
    trust_document: Mapping[str, Any],
    expected_facts_bytes: bytes,
    now: datetime,
) -> VerifiedAuthorization:
    current = _now(now)
    trust = _trust(trust_document)
    expected = _expectation(expected_facts_bytes)
    document = _parse(envelope_bytes, 'authorization_envelope_invalid')
    if not isinstance(document, dict) or set(document) != {'payload', 'signature'}:
        _fail('authorization_envelope_invalid')
    payload = document['payload']
    signature = document['signature']
    if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS:
        _fail('authorization_payload_invalid')
    if payload['schema_version'] != _SCHEMA:
        _fail('authorization_schema_invalid')
    _text(payload['key_id'], 'authorization_key_invalid')
    if not _is_digest(payload['nonce']):
        _fail('authorization_nonce_invalid')
    _validate_facts(_facts(payload))
    if _canonical(_facts(payload)) != _canonical(expected):
        _fail('authorization_facts_mismatch')
    if payload['ledger_id'] != trust['ledger_id']:
        _fail('authorization_ledger_mismatch')
    _check_freshness(payload, current)
    if not isinstance(signature, dict) or set(signature) != {'alg', 'key_id', 'value'}:
        _fail('authorization_signature_invalid')
    if signature['alg'] != 'Ed25519' or signature['key_id'] != payload['key_id']:
        _fail('authorization_signature_invalid')
    signature_bytes = _b64(signature['value'], 64, 'authorization_signature_invalid')
    key_id = payload['key_id']
    if key_id in trust['revoked_key_ids']:
        _fail('authorization_key_revoked')
    candidates = [item for item in trust['keys'] if item['key_id'] == key_id]
    if len(candidates) != 1:
        _fail('authorization_unknown_signer')
    key = candidates[0]
    if not _timestamp(key['not_before']) <= current < _timestamp(key['expires_at']):
        _fail('authorization_key_expired')
    payload_bytes = _canonical(payload)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        public = Ed25519PublicKey.from_public_bytes(_b64(key['public_key'], 32, 'authorization_trust_invalid'))
        public.verify(signature_bytes, _CONTEXT + payload_bytes)
    except Exception:
        _fail('authorization_signature_mismatch')
    canonical_envelope = _canonical(document)
    if canonical_envelope != envelope_bytes:
        _fail('authorization_noncanonical')
    return VerifiedAuthorization(
        canonical_envelope,
        payload_bytes,
        _canonical(_facts(payload)),
        hashlib.sha256(envelope_bytes).hexdigest(),
        payload['run_id'],
        payload['nonce'],
        key_id,
        payload['stage'],
        payload['ledger_id'],
        _ISSUER,
    )


def _production_paths() -> tuple[Path, Path]:
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    return (
        home / '.config' / 'qalam-urdu-ocr' / 'training-authorization-trust.json',
        home / '.local' / 'state' / 'qalam-urdu-ocr' / 'training-authorization-ledger',
    )


def _check_parent(path: Path, *, production: bool) -> None:
    uid = os.getuid()
    parent = path.parent
    home = Path(pwd.getpwuid(uid).pw_dir)
    while True:
        try:
            metadata = os.lstat(parent)
        except OSError:
            _fail('authorization_secure_parent_invalid')
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            _fail('authorization_secure_parent_invalid')
        if parent == path.parent and metadata.st_uid != uid:
            _fail('authorization_secure_parent_invalid')
        if production and metadata.st_uid != uid:
            _fail('authorization_secure_parent_invalid')
        if production and metadata.st_mode & 0o022:
            _fail('authorization_secure_parent_invalid')
        if parent == path.parent and metadata.st_mode & 0o777 != 0o700:
            _fail('authorization_secure_parent_invalid')
        if not production or parent == home or parent.parent == parent:
            break
        parent = parent.parent


def _open_directory(path: Path) -> int:
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open('/', flags)
    try:
        if str(path) != '/':
            for part in str(path).strip('/').split('/'):
                following = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = following
        return descriptor
    except OSError:
        os.close(descriptor)
        raise


def _read_secure_json(path: Path, *, production: bool = False) -> object:
    _check_parent(path, production=production)
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    try:
        parent = _open_directory(path.parent)
        try:
            descriptor = os.open(path.name, flags, dir_fd=parent)
        finally:
            os.close(parent)
    except OSError:
        _fail('authorization_secure_read_failed')
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.getuid()
            or before.st_mode & 0o777 != 0o600
            or before.st_size > _MAX_SECURE_FILE
        ):
            _fail('authorization_secure_file_invalid')
        chunks: list[bytes] = []
        remaining = _MAX_SECURE_FILE + 1
        while remaining:
            chunk = os.read(descriptor, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b''.join(chunks)
        after = os.fstat(descriptor)
        if len(payload) > _MAX_SECURE_FILE or (before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_mtime_ns, after.st_ctime_ns
        ):
            _fail('authorization_secure_file_changed')
        return _parse(payload, 'authorization_secure_json_invalid', maximum=_MAX_SECURE_FILE)
    except AuthorizationError:
        raise
    except OSError:
        _fail('authorization_secure_read_failed')
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


def trusted_ledger_id() -> str:
    """Return the ledger identity from the fixed validated owner trust root."""
    trust_path, _ledger_path = _production_paths()
    trust = _trust(_read_secure_json(trust_path, production=True))
    return trust['ledger_id']


def verify_authorization(
    envelope_bytes: bytes,
    expected_facts_bytes: bytes,
) -> VerifiedAuthorization:
    """Verify with the fixed owner trust root; never writes the ledger."""
    trust_path, _ledger_path = _production_paths()
    trust = _read_secure_json(trust_path, production=True)
    return _verify_with_trust(
        envelope_bytes,
        trust,
        expected_facts_bytes,
        datetime.now(timezone.utc),
    )


def _write_new(path: Path, payload: bytes, mode: int, *, production: bool = False) -> None:
    _check_parent(path, production=production)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    try:
        parent = _open_directory(path.parent)
        try:
            descriptor = os.open(path.name, flags, mode, dir_fd=parent)
        finally:
            os.close(parent)
    except OSError:
        _fail('authorization_write_failed')
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), mode)
    except OSError:
        _fail('authorization_write_failed')


def _fsync_dir(path: Path) -> None:
    try:
        descriptor = _open_directory(path)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        _fail('authorization_fsync_failed')


def _initialize_ledger(path: Path, ledger_id: str) -> None:
    """Test-only ledger provisioning; production must be provisioned separately."""
    if not _is_digest(ledger_id):
        _fail('authorization_ledger_invalid')
    try:
        os.mkdir(path, 0o700)
        os.mkdir(path / 'claims', 0o700)
    except OSError:
        _fail('authorization_ledger_invalid')
    _write_new(
        path / 'ledger.json',
        _canonical({'schema_version': _LEDGER_SCHEMA, 'ledger_id': ledger_id}),
        0o600,
    )
    _write_new(path / 'lock', b'', 0o600)
    _fsync_dir(path)


def _ledger_metadata(path: Path, *, production: bool = False) -> dict[str, Any]:
    value = _read_secure_json(path / 'ledger.json', production=production)
    if not isinstance(value, dict) or set(value) != {'schema_version', 'ledger_id'}:
        _fail('authorization_ledger_invalid')
    if value['schema_version'] != _LEDGER_SCHEMA or not _is_digest(value['ledger_id']):
        _fail('authorization_ledger_invalid')
    return value


def _write_claim(path: Path, payload: bytes, *, production: bool) -> None:
    temporary = path.parent / ('.' + os.urandom(8).hex() + '.tmp')
    _write_new(temporary, payload, 0o600, production=production)
    try:
        parent = _open_directory(path.parent)
        try:
            os.link(
                temporary.name,
                path.name,
                src_dir_fd=parent,
                dst_dir_fd=parent,
                follow_symlinks=False,
            )
            os.unlink(temporary.name, dir_fd=parent)
        finally:
            os.close(parent)
    except FileExistsError:
        _fail('authorization_replay_envelope')
    except OSError:
        _fail('authorization_consume_failed')
    _fsync_dir(path.parent)


def _claim_object(verified: VerifiedAuthorization, consumed_at: str) -> dict[str, Any]:
    return {
        'schema_version': _CLAIM_SCHEMA,
        'ledger_id': verified.ledger_id,
        'run_id': verified.run_id,
        'nonce': verified.nonce,
        'envelope_sha256': verified.envelope_sha256,
        'facts_sha256': hashlib.sha256(verified.facts_bytes).hexdigest(),
        'key_id': verified.key_id,
        'stage': verified.stage,
        'consumed_at': consumed_at,
    }


def _read_claims(path: Path, *, production: bool = False) -> list[dict[str, Any]]:
    claims_path = path / 'claims'
    _check_parent(claims_path / 'placeholder', production=False)
    try:
        descriptor = _open_directory(claims_path)
    except OSError:
        _fail('authorization_ledger_invalid')
    claims: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    seen_nonces: set[str] = set()
    seen_envelopes: set[str] = set()
    try:
        names = sorted(os.listdir(descriptor))
        if len(names) > _MAX_CLAIMS:
            _fail('authorization_ledger_invalid')
        for name in names:
            if _TEMP_NAME.fullmatch(name) is not None:
                continue
            match = _CLAIM_NAME.fullmatch(name)
            if match is None:
                _fail('authorization_ledger_invalid')
            value = _read_secure_json(claims_path / name, production=production)
            if not isinstance(value, dict) or set(value) != _CLAIM_KEYS:
                _fail('authorization_ledger_invalid')
            if value['schema_version'] != _CLAIM_SCHEMA or value['envelope_sha256'] != match.group(1):
                _fail('authorization_ledger_invalid')
            if not _is_digest(value['nonce']) or not _is_digest(value['facts_sha256']):
                _fail('authorization_ledger_invalid')
            if not _is_digest(value['envelope_sha256']) or not _is_digest(value['ledger_id']):
                _fail('authorization_ledger_invalid')
            if not _is_run_id(value['run_id']) or value['stage'] not in ('sft', 'grpo'):
                _fail('authorization_ledger_invalid')
            _text(value['key_id'], 'authorization_ledger_invalid')
            if (
                value['run_id'] in seen_runs
                or value['nonce'] in seen_nonces
                or value['envelope_sha256'] in seen_envelopes
            ):
                _fail('authorization_ledger_duplicate')
            seen_runs.add(value['run_id'])
            seen_nonces.add(value['nonce'])
            seen_envelopes.add(value['envelope_sha256'])
            _timestamp(value['consumed_at'], 'authorization_ledger_invalid')
            claims.append(value)
    except OSError:
        _fail('authorization_ledger_invalid')
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass
    return claims


def _validate_verified(verified: object) -> VerifiedAuthorization:
    if type(verified) is not VerifiedAuthorization or verified.issuer is not _ISSUER:
        _fail('authorization_verified_invalid')
    if hashlib.sha256(verified.envelope_bytes).hexdigest() != verified.envelope_sha256:
        _fail('authorization_verified_invalid')
    document = _parse(verified.envelope_bytes, 'authorization_verified_invalid')
    if _canonical(document) != verified.envelope_bytes:
        _fail('authorization_verified_invalid')
    payload = document['payload']
    if _canonical(payload) != verified.payload_bytes:
        _fail('authorization_verified_invalid')
    _validate_facts(_facts(payload))
    if _canonical(_facts(payload)) != verified.facts_bytes:
        _fail('authorization_verified_invalid')
    if (
        verified.run_id != payload['run_id']
        or verified.nonce != payload['nonce']
        or verified.key_id != payload['key_id']
        or verified.stage != payload['stage']
        or verified.ledger_id != payload['ledger_id']
    ):
        _fail('authorization_verified_invalid')
    return verified


def _consume_authorization(
    verified: VerifiedAuthorization,
    ledger_path: Path,
    now: datetime,
    *,
    production: bool = False,
) -> None:
    checked = _validate_verified(verified)
    current = _now(now)
    lock_path = ledger_path / 'lock'
    flags = os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
    try:
        parent = _open_directory(ledger_path)
        try:
            descriptor = os.open(lock_path.name, flags, dir_fd=parent)
        finally:
            os.close(parent)
    except OSError:
        _fail('authorization_ledger_invalid')
    try:
        lock_stat = os.fstat(descriptor)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_uid != os.getuid() or lock_stat.st_mode & 0o777 != 0o600:
            _fail('authorization_ledger_invalid')
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        metadata = _ledger_metadata(ledger_path, production=production)
        if metadata['ledger_id'] != checked.ledger_id:
            _fail('authorization_ledger_mismatch')
        claims = _read_claims(ledger_path, production=production)
        for claim in claims:
            if claim['run_id'] == checked.run_id:
                _fail('authorization_replay_run_id')
            if claim['nonce'] == checked.nonce:
                _fail('authorization_replay_nonce')
            if claim['envelope_sha256'] == checked.envelope_sha256:
                _fail('authorization_replay_envelope')
            if claim['ledger_id'] != checked.ledger_id:
                _fail('authorization_ledger_invalid')
        if claims:
            high_water = max(_timestamp(claim['consumed_at']) for claim in claims)
            if current < high_water:
                _fail('authorization_clock_rollback')
        payload = _parse(checked.payload_bytes, 'authorization_verified_invalid')
        _check_freshness(payload, current)
        consumed = current.replace(microsecond=0).strftime('%Y-%m-%dT%H:%M:%SZ')
        claim = _claim_object(checked, consumed)
        claim_path = ledger_path / 'claims' / (checked.envelope_sha256 + '.json')
        _write_claim(claim_path, _canonical(claim), production=production)
    except AuthorizationError:
        raise
    except OSError:
        _fail('authorization_consume_failed')
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(descriptor)
        except OSError:
            pass


def consume_authorization(verified: VerifiedAuthorization) -> None:
    """Atomically burn one verified authorization on the fixed production ledger."""
    _trust_path, ledger_path = _production_paths()
    _consume_authorization(
        verified,
        ledger_path,
        datetime.now(timezone.utc),
        production=True,
    )
