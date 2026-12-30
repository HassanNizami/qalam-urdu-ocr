"""Test-only Ed25519 authorization and isolated one-shot ledger tests."""

from __future__ import annotations

import base64
import concurrent.futures
import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qalam_train_guard import authorization as auth

NOW = datetime(2026, 12, 10, 0, 5, tzinfo=timezone.utc)
LEDGER_ID = 'a' * 64


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def _facts(run_id: str = 'qrun_001') -> dict[str, object]:
    return {
        'guard_schema_version': 'qalam-train-guard/1',
        'ledger_id': LEDGER_ID,
        'run_id': run_id,
        'stage': 'sft',
        'integrity_report_schema_version': 'qalam-train-input-binding/1',
        'integrity_report_sha256': '1' * 64,
        'binding_sha256': '2' * 64,
        'effective_config_schema_version': 'qalam-effective-train-config/1',
        'effective_config_sha256': '3' * 64,
        'runtime_spec_sha256': '4' * 64,
        'train_config_sha256': '5' * 64,
        'inventory_context_sha256': '6' * 64,
        'environment_sha256': '7' * 64,
        'image_index_sha256': '8' * 64,
        'model_tree_sha256': '8' * 64,
        'asset_allowlist_sha256': '9' * 64,
        'registry_sha256': '0' * 64,
        'preflight_result_sha256': '0' * 64,
        'generation_card_sha256': 'b' * 64,
        'correction_card_sha256': 'c' * 64,
        'training_card_sha256': 'd' * 64,
        'approved_assets': [
            {'asset_id': 'clean-text', 'revision': 'a' * 40, 'sha256': 'e' * 64}
        ],
        'approved_ancestors': [],
        'local_base': {
            'model_id': 'clean/base',
            'revision': 'a' * 40,
            'tree_sha256': 'f' * 64,
        },
        'resume': {'mode': 'none', 'artifact_tree_sha256': None, 'parent_run_id': None},
    }


def _keys() -> tuple[object, dict[str, object]]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    private = Ed25519PrivateKey.generate()
    public = base64.b64encode(private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
    trust = {
        'schema_version': 'qalam-training-authorization-trust/v1',
        'ledger_id': LEDGER_ID,
        'keys': [{
            'key_id': 'owner-test',
            'public_key': public,
            'not_before': '2026-12-09T00:00:00Z',
            'expires_at': '2026-12-11T00:00:00Z',
        }],
        'revoked_key_ids': [],
    }
    return private, trust


def _signed(
    private: object,
    *,
    run_id: str = 'qrun_001',
    nonce: str = '2' * 64,
    facts_mutator: object = None,
) -> tuple[bytes, bytes]:
    facts = _facts(run_id)
    if facts_mutator is not None:
        facts_mutator(facts)
    payload = {
        'schema_version': 'qalam-training-authorization/v1',
        'key_id': 'owner-test',
        'nonce': nonce,
        'issued_at': '2026-12-10T00:00:00Z',
        'not_before': '2026-12-10T00:00:00Z',
        'expires_at': '2026-12-10T00:10:00Z',
        **facts,
    }
    payload_bytes = _canonical(payload)
    signature = private.sign(b'qalam-training-authorization/v1\x00' + payload_bytes)
    envelope = {
        'payload': payload,
        'signature': {
            'alg': 'Ed25519',
            'key_id': 'owner-test',
            'value': base64.b64encode(signature).decode(),
        },
    }
    return _canonical(envelope), _canonical(facts)


def _verified(private: object, trust: dict[str, object], **kwargs: object) -> auth.VerifiedAuthorization:
    envelope, facts = _signed(private, **kwargs)
    return auth._verify_with_trust(envelope, trust, facts, NOW)


def _assert_error(call: object, code: str) -> auth.AuthorizationError:
    with pytest.raises(auth.AuthorizationError) as caught:
        call()
    assert caught.value.reason_code == code
    assert caught.value.__cause__ is None
    return caught.value


def test_valid_sign_verify_and_initialized_consume(tmp_path: Path) -> None:
    private, trust = _keys()
    verified = _verified(private, trust)
    assert verified.run_id == 'qrun_001'
    assert verified.stage == 'sft'
    assert hashlib.sha256(verified.envelope_bytes).hexdigest() == verified.envelope_sha256
    assert auth.expectation_from_mapping(_facts()).facts_bytes == verified.facts_bytes
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    auth._consume_authorization(verified, ledger, NOW)
    claims = auth._read_claims(ledger)
    assert len(claims) == 1
    assert claims[0]['run_id'] == 'qrun_001'
    _assert_error(lambda: auth._consume_authorization(verified, ledger, NOW), 'authorization_replay_run_id')


def test_wrong_signature_facts_and_signer_deny() -> None:
    private, trust = _keys()
    envelope, facts = _signed(private)
    document = json.loads(envelope)
    document['signature']['value'] = base64.b64encode(b'\0' * 64).decode()
    _assert_error(
        lambda: auth._verify_with_trust(_canonical(document), trust, facts, NOW),
        'authorization_signature_mismatch',
    )
    other = json.loads(facts)
    other['model_tree_sha256'] = '0' * 64
    _assert_error(
        lambda: auth._verify_with_trust(envelope, trust, _canonical(other), NOW),
        'authorization_facts_mismatch',
    )
    unknown = dict(trust)
    unknown['keys'] = []
    _assert_error(lambda: auth._verify_with_trust(envelope, unknown, facts, NOW), 'authorization_trust_invalid')
    revoked = dict(trust)
    revoked['revoked_key_ids'] = ['owner-test']
    _assert_error(lambda: auth._verify_with_trust(envelope, revoked, facts, NOW), 'authorization_key_revoked')


def test_noncanonical_envelope_and_malformed_values_deny() -> None:
    private, trust = _keys()
    envelope, facts = _signed(private)
    pretty = json.dumps(json.loads(envelope), indent=2).encode()
    _assert_error(lambda: auth._verify_with_trust(pretty, trust, facts, NOW), 'authorization_noncanonical')
    document = json.loads(envelope)
    document['payload']['resume']['mode'] = 'dry_run'
    _assert_error(lambda: auth._verify_with_trust(_canonical(document), trust, facts, NOW), 'authorization_resume_invalid')
    document = json.loads(envelope)
    document['payload']['approved_assets'] = []
    _assert_error(lambda: auth._verify_with_trust(_canonical(document), trust, facts, NOW), 'authorization_assets_invalid')
    document['payload']['approved_assets'] = 1.5
    _assert_error(lambda: auth._verify_with_trust(_canonical(document), trust, facts, NOW), 'authorization_float_forbidden')


def test_freshness_ttl_and_key_validity() -> None:
    private, trust = _keys()
    envelope, facts = _signed(private)
    _assert_error(lambda: auth._verify_with_trust(envelope, trust, facts, NOW + timedelta(minutes=20)), 'authorization_expired')
    early = json.loads(envelope)
    early['payload']['not_before'] = '2026-12-10T00:06:00Z'
    _assert_error(lambda: auth._verify_with_trust(_canonical(early), trust, facts, NOW), 'authorization_expired')
    document = json.loads(envelope)
    document['payload']['expires_at'] = '2026-12-10T00:20:00Z'
    _assert_error(lambda: auth._verify_with_trust(_canonical(document), trust, facts, NOW), 'authorization_ttl_exceeded')
    expired_trust = json.loads(_canonical(trust))
    expired_trust['keys'][0]['expires_at'] = '2026-12-10T00:00:00Z'
    _assert_error(lambda: auth._verify_with_trust(envelope, expired_trust, facts, NOW), 'authorization_key_expired')


def test_independent_nonce_replay_and_clock_rollback(tmp_path: Path) -> None:
    private, trust = _keys()
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    first = _verified(private, trust)
    auth._consume_authorization(first, ledger, NOW)
    second = _verified(private, trust, run_id='qrun_002')
    _assert_error(lambda: auth._consume_authorization(second, ledger, NOW), 'authorization_replay_nonce')
    third = _verified(private, trust, run_id='qrun_003', nonce='3' * 64)
    _assert_error(
        lambda: auth._consume_authorization(third, ledger, NOW - timedelta(seconds=1)),
        'authorization_clock_rollback',
    )


def test_concurrent_consumers_have_exactly_one_success(tmp_path: Path) -> None:
    private, trust = _keys()
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    verified = _verified(private, trust)

    def consume() -> bool:
        try:
            auth._consume_authorization(verified, ledger, NOW)
            return True
        except auth.AuthorizationError:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: consume(), range(4)))
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 3


def test_missing_corrupt_and_reset_ledger_deny(tmp_path: Path) -> None:
    private, trust = _keys()
    verified = _verified(private, trust)
    _assert_error(
        lambda: auth._consume_authorization(verified, tmp_path / 'missing', NOW),
        'authorization_ledger_invalid',
    )
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    (ledger / 'claims' / 'unknown').write_text('bad')
    _assert_error(lambda: auth._consume_authorization(verified, ledger, NOW), 'authorization_ledger_invalid')
    reset = tmp_path / 'reset'
    auth._initialize_ledger(reset, 'b' * 64)
    _assert_error(lambda: auth._consume_authorization(verified, reset, NOW), 'authorization_ledger_mismatch')


def test_claim_fsync_failure_burns_and_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private, trust = _keys()
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    verified = _verified(private, trust)

    def fail(_: Path) -> None:
        raise auth.AuthorizationError('authorization_fsync_failed')

    monkeypatch.setattr(auth, '_fsync_dir', fail)
    _assert_error(lambda: auth._consume_authorization(verified, ledger, NOW), 'authorization_fsync_failed')
    _assert_error(lambda: auth._consume_authorization(verified, ledger, NOW), 'authorization_replay_run_id')


def test_secure_trust_file_permissions_and_symlink(tmp_path: Path) -> None:
    _private, trust = _keys()
    directory = tmp_path / 'trust'
    directory.mkdir(mode=0o700)
    path = directory / 'trust.json'
    path.write_bytes(_canonical(trust))
    path.chmod(0o600)
    assert auth._read_secure_json(path) == trust
    path.chmod(0o644)
    _assert_error(lambda: auth._read_secure_json(path), 'authorization_secure_file_invalid')
    path.chmod(0o600)
    path.unlink()
    path.symlink_to(tmp_path / 'elsewhere')
    _assert_error(lambda: auth._read_secure_json(path), 'authorization_secure_read_failed')


def test_release_epoch_floor_is_not_in_the_future() -> None:
    assert auth._MIN_NOW <= datetime.now(timezone.utc)


def test_fixed_production_paths_and_no_eager_crypto_import(tmp_path: Path) -> None:
    trust, ledger = auth._production_paths()
    assert str(trust).endswith('/.config/qalam-urdu-ocr/training-authorization-trust.json')
    assert str(ledger).endswith('/.local/state/qalam-urdu-ocr/training-authorization-ledger')
    code = (
        'import sys; sys.path.insert(0, sys.argv[1]); '
        'import qalam_train_guard.authorization as m; '
        'assert "cryptography" not in sys.modules; '
        'assert "torch" not in sys.modules; '
        'assert "transformers" not in sys.modules'
    )
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, '-S', '-c', code, str(root / 'src')],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_no_permission_field_or_secret_leak() -> None:
    private, trust = _keys()
    verified = _verified(private, trust)
    assert not hasattr(verified, 'training_allowed')
    assert 'training_allowed' not in verified.envelope_bytes.decode()
    error = _assert_error(
        lambda: auth._verify_with_trust(b'{bad json', trust, _canonical(_facts()), NOW),
        'authorization_envelope_invalid',
    )
    assert 'bad json' not in repr(error)


def test_payload_field_type_fuzz_never_leaks_type_error() -> None:
    private, trust = _keys()
    envelope, facts = _signed(private)
    original = json.loads(envelope)
    for key in original['payload']:
        document = json.loads(envelope)
        document['payload'][key] = None
        with pytest.raises(auth.AuthorizationError):
            auth._verify_with_trust(_canonical(document), trust, facts, NOW)
    for parent, field in (
        ('local_base', 'model_id'),
        ('local_base', 'revision'),
        ('local_base', 'tree_sha256'),
        ('approved_assets', 'revision'),
    ):
        document = json.loads(envelope)
        if parent == 'approved_assets':
            document['payload'][parent][0][field] = None
        else:
            document['payload'][parent][field] = None
        with pytest.raises(auth.AuthorizationError):
            auth._verify_with_trust(_canonical(document), trust, facts, NOW)


def test_existing_duplicate_claim_identity_is_ledger_corruption(tmp_path: Path) -> None:
    private, trust = _keys()
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    first = _verified(private, trust)
    auth._consume_authorization(first, ledger, NOW)
    second = _verified(private, trust, run_id='qrun_002', nonce='3' * 64)
    duplicate = auth._claim_object(second, '2026-12-10T00:06:00Z')
    duplicate['run_id'] = first.run_id
    auth._write_new(
        ledger / 'claims' / (second.envelope_sha256 + '.json'),
        _canonical(duplicate),
        0o600,
    )
    third = _verified(private, trust, run_id='qrun_003', nonce='4' * 64)
    _assert_error(
        lambda: auth._consume_authorization(third, ledger, NOW + timedelta(seconds=1)),
        'authorization_ledger_duplicate',
    )


def test_forged_verified_authorization_cannot_consume(tmp_path: Path) -> None:
    private, trust = _keys()
    verified = _verified(private, trust)
    forged = dataclasses.replace(verified, issuer=object())
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    _assert_error(
        lambda: auth._consume_authorization(forged, ledger, NOW),
        'authorization_verified_invalid',
    )


def test_failed_atomic_link_leaves_no_truncated_claim_or_wedge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    private, trust = _keys()
    verified = _verified(private, trust)
    ledger = tmp_path / 'ledger'
    auth._initialize_ledger(ledger, LEDGER_ID)
    monkeypatch.setattr(auth.os, 'link', lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('io')))
    _assert_error(
        lambda: auth._consume_authorization(verified, ledger, NOW),
        'authorization_consume_failed',
    )
    assert auth._read_claims(ledger) == []


def test_expected_facts_must_be_canonical() -> None:
    private, trust = _keys()
    envelope, facts = _signed(private)
    pretty = json.dumps(json.loads(facts), indent=2).encode()
    _assert_error(
        lambda: auth._verify_with_trust(envelope, trust, pretty, NOW),
        'authorization_expectation_noncanonical',
    )


def test_duplicate_keys_depth_and_signature_encoding_deny() -> None:
    private, trust = _keys()
    envelope, facts = _signed(private)
    duplicate = envelope[:-1] + b',"payload":null}'
    _assert_error(
        lambda: auth._verify_with_trust(duplicate, trust, facts, NOW),
        'authorization_envelope_invalid',
    )
    document = json.loads(envelope)
    document['signature']['value'] = 'not-base64!'
    _assert_error(
        lambda: auth._verify_with_trust(_canonical(document), trust, facts, NOW),
        'authorization_signature_invalid',
    )
    deep = json.loads(envelope)
    nested: list[object] = []
    for _ in range(40):
        nested = [nested]
    deep['extra'] = nested
    _assert_error(
        lambda: auth._verify_with_trust(_canonical(deep), trust, facts, NOW),
        'authorization_limits_exceeded',
    )
