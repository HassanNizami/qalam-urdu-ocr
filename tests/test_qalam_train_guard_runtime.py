"""End-to-end synthetic runtime evidence and signed one-shot gate tests."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import types
from pathlib import Path

import pytest

from qalam_train_guard import authorization as auth
from qalam_train_guard import runtime

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SAFE = _load('_runtime_safe_helpers', ROOT / 'tests' / 'test_qalam_train_guard_safe_loader.py')
_AUTH = _load('_runtime_auth_helpers', ROOT / 'tests' / 'test_qalam_train_guard_authorization.py')
_LOCAL = _load('_runtime_local_helpers', ROOT / 'tests' / 'test_qalam_train_input_binding.py')


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))


def _request(
    tmp_path: Path,
    files: dict[str, bytes] | None = None,
    stage: str = 'sft',
) -> tuple[runtime.GateRequest, dict[str, object], dict[str, object]]:
    data = _SAFE._model_fixture(tmp_path, files=files)
    fixture = data['fixture']
    root = tmp_path / 'pack'
    registry = {
        'assets': [
            {
                'asset_id': 'clean-text',
                'canonical_source': {'snapshot_sha256': '1' * 64},
                'local': {'sha256': 'e' * 64},
                'provenance': {'ancestors': ['clean-code']},
            },
            {
                'asset_id': 'initializer-asset',
                'canonical_source': {'snapshot_sha256': '2' * 64, 'revision': 'a' * 40},
                'local': {
                    'sha256': 'b' * 64,
                    'tree_sha256': data['initializer']['tree_sha256'],
                },
                'provenance': {'ancestors': []},
            },
            {
                'asset_id': 'clean-code',
                'canonical_source': {'snapshot_sha256': '3' * 64},
                'local': {'sha256': 'c' * 64},
                'provenance': {'ancestors': []},
            },
        ]
    }
    training_card = {
        'asset_ids': ['clean-text'],
        'code_asset_ids': [],
        'init_asset_id': 'initializer-asset',
        'resume': {'mode': 'none', 'artifact_tree_sha256': None, 'parent_run_id': None},
    }
    _write(root / 'registry.json', registry)
    _write(root / 'training.json', training_card)
    for name in ('allowlist', 'generation', 'correction'):
        _write(root / (name + '.json'), {'artifact': name})
    registry_sha = hashlib.sha256((root / 'registry.json').read_bytes()).hexdigest()
    training_sha = hashlib.sha256((root / 'training.json').read_bytes()).hexdigest()
    preflight = _LOCAL._preflight(
        registry_sha256=registry_sha,
        run_card_sha256=training_sha,
        asset_sha256={'initializer-asset': 'b' * 64},
    )
    _write(root / 'preflight.json', preflight)
    payload = {
        'ledger_id': _AUTH.LEDGER_ID,
        'run_id': 'qrun_001',
        'local_base': {
            'model_id': data['initializer']['model_id'],
            'revision': data['initializer']['revision'],
            'tree_sha256': data['initializer']['tree_sha256'],
        },
        'resume': {'mode': 'none', 'artifact_tree_sha256': None, 'parent_run_id': None},
    }
    _write(root / 'authorization.json', {'payload': payload, 'signature': {}})
    config = runtime._effective.parse_effective_config(fixture['artifact_bytes'])['config']
    request = runtime.GateRequest(
        config=config,
        stage=stage,
        data_root=str(fixture['root']),
        local_base=str(data['tree']),
        authorization=str(root / 'authorization.json'),
        run_id='qrun_001',
        initializer_asset_id='initializer-asset',
        asset_allowlist=str(root / 'allowlist.json'),
        registry=str(root / 'registry.json'),
        generation_card=str(root / 'generation.json'),
        correction_card=str(root / 'correction.json'),
        training_card=str(root / 'training.json'),
        preflight_result=str(root / 'preflight.json'),
        base_dir=str(tmp_path),
        home_dir=str(tmp_path),
    )
    return request, data, {'root': root, 'registry': registry, 'training_card': training_card}


def _verify(private: object, trust: dict[str, object], run_id: str):
    def verify(_envelope: bytes, facts_bytes: bytes) -> auth.VerifiedAuthorization:
        expected = json.loads(facts_bytes)

        def replace(facts: dict[str, object]) -> None:
            facts.clear()
            facts.update(expected)

        envelope, canonical = _AUTH._signed(private, run_id=run_id, facts_mutator=replace)
        return auth._verify_with_trust(envelope, trust, canonical, _AUTH.NOW)

    return verify


def _launch(
    tmp_path: Path,
    files: dict[str, bytes] | None = None,
    stage: str = 'sft',
    config_override: dict[str, object] | None = None,
):
    request, data, _pack = _request(tmp_path, files=files, stage=stage)
    if config_override is not None:
        config = dict(request.config)
        config.update(config_override)
        request = dataclasses.replace(request, config=config)
    private, trust = _AUTH._keys()
    ledger = tmp_path / 'launch-ledger'
    auth._initialize_ledger(ledger, _AUTH.LEDGER_ID)
    environ: dict[str, str] = {}
    grant = runtime._authorize_training(
        request,
        environ=environ,
        trusted_ledger_id=_AUTH.LEDGER_ID,
        verify=_verify(private, trust, request.run_id),
        consume=lambda verified: auth._consume_authorization(verified, ledger, _AUTH.NOW),
    )
    return grant, data, environ, ledger


def test_signed_runtime_gate_consumes_once_and_returns_frozen_grant(tmp_path: Path) -> None:
    request, data, _pack = _request(tmp_path)
    private, trust = _AUTH._keys()
    ledger = tmp_path / 'launch-ledger'
    auth._initialize_ledger(ledger, _AUTH.LEDGER_ID)
    environ: dict[str, str] = {}
    grant = runtime._authorize_training(
        request,
        environ=environ,
        trusted_ledger_id=_AUTH.LEDGER_ID,
        verify=_verify(private, trust, request.run_id),
        consume=lambda verified: auth._consume_authorization(verified, ledger, _AUTH.NOW),
    )
    assert grant.context.context_sha256
    assert grant.image_index.index_sha256
    assert grant.model.tree_sha256 == data['initializer']['tree_sha256']
    assert grant.safe_resume is None
    assert grant.authorization.run_id == request.run_id
    assert len(auth._read_claims(ledger)) == 1
    assert environ['HF_HUB_OFFLINE'] == '1'
    assert not hasattr(grant, 'training_allowed')


def test_wrong_run_and_invalid_signature_do_not_consume(tmp_path: Path) -> None:
    request, _data, _pack = _request(tmp_path)
    private, trust = _AUTH._keys()
    calls: list[object] = []

    def consume(verified: object) -> None:
        calls.append(verified)

    def wrong_identity(envelope: bytes, facts: bytes) -> auth.VerifiedAuthorization:
        verified = _verify(private, trust, request.run_id)(envelope, facts)
        return dataclasses.replace(verified, run_id='different-run')

    with pytest.raises(ValueError) as caught:
        runtime._authorize_training(
            request,
            environ={},
            trusted_ledger_id=_AUTH.LEDGER_ID,
            verify=wrong_identity,
            consume=consume,
        )
    assert getattr(caught.value, 'reason_code', '') == 'runtime_run_id_mismatch'
    assert not calls


def test_registry_or_preflight_substitution_denies_before_consume(tmp_path: Path) -> None:
    request, _data, pack = _request(tmp_path)
    private, trust = _AUTH._keys()
    calls: list[object] = []
    registry_path = Path(request.registry)
    registry = json.loads(registry_path.read_bytes())
    registry['assets'][0]['local']['sha256'] = '0' * 64
    registry_path.write_bytes(_canonical(registry))

    with pytest.raises(ValueError) as caught:
        runtime._authorize_training(
            request,
            environ={},
            trusted_ledger_id=_AUTH.LEDGER_ID,
            verify=_verify(private, trust, request.run_id),
            consume=calls.append,
        )
    assert getattr(caught.value, 'reason_code', '') == 'runtime_preflight_artifact_mismatch'
    assert not calls


def test_public_gate_has_no_test_override_and_missing_grant_inputs_deny(tmp_path: Path) -> None:
    request, _data, _pack = _request(tmp_path)
    bad = dataclasses.replace(request, preflight_result=str(tmp_path / 'missing'))
    with pytest.raises(ValueError) as caught:
        runtime.authorize_training(bad)
    assert getattr(caught.value, 'reason_code', '') == 'authorization_secure_parent_invalid'
    assert 'environ' not in runtime.authorize_training.__code__.co_varnames
    assert 'verify' not in runtime.authorize_training.__code__.co_varnames
    assert 'consume' not in runtime.authorize_training.__code__.co_varnames


def test_bound_records_match_legacy_reader_semantics(tmp_path: Path) -> None:
    grant, data, _environ, _ledger = _launch(tmp_path)
    from qalam_ocr.train.data import build_inventory_records, build_records

    for split in ('train', 'val'):
        bound = build_inventory_records(
            grant.context, split, limit=1, max_chars=1024, real_repeat=3
        )
        legacy = build_records(
            data['fixture']['root'], split, limit=1, max_chars=1024, real_repeat=3
        )
        projected = [
            {key: value for key, value in record.items() if key != '_inventory_record'}
            for record in bound
        ]
        assert bound
        assert projected == legacy


def test_grant_image_loader_decodes_only_verified_pixels(tmp_path: Path) -> None:
    request, data, _pack = _request(tmp_path)
    from PIL import Image

    Image.new('RGB', (6, 3), (11, 22, 33)).save(
        Path(data['fixture']['root']) / 'train' / 'alpha.png', format='PNG'
    )
    private, trust = _AUTH._keys()
    ledger = tmp_path / 'launch-ledger'
    auth._initialize_ledger(ledger, _AUTH.LEDGER_ID)
    environ: dict[str, str] = {}
    grant = runtime._authorize_training(
        request,
        environ=environ,
        trusted_ledger_id=_AUTH.LEDGER_ID,
        verify=_verify(private, trust, request.run_id),
        consume=lambda verified: auth._consume_authorization(verified, ledger, _AUTH.NOW),
    )
    from qalam_ocr.train.data import build_inventory_records
    from qalam_ocr.train.sft import _grant_image_loader

    record = next(
        record for record in build_inventory_records(grant.context, 'train')
        if record['images'][0].endswith('/alpha.png')
    )
    loader = _grant_image_loader(grant)
    decoded = loader(record)
    assert decoded.getpixel((0, 0)) == (11, 22, 33)
    restored = pickle.loads(pickle.dumps(loader))
    assert restored(record).getpixel((0, 0)) == (11, 22, 33)


def test_direct_training_calls_deny_before_backend_or_output(tmp_path: Path) -> None:
    code = '''
import sys
sys.path.insert(0, sys.argv[1])
import socket
socket.socket = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('network'))
from qalam_ocr.train.config import TrainConfig
from qalam_ocr.train.sft import run_sft, load_model_and_processor
from qalam_ocr.train.loop import run_sft_custom
from qalam_ocr.train.grpo import run_grpo
from qalam_train_guard.runtime import RuntimeGateError
calls = [
    lambda: run_sft(TrainConfig(), '/must-not-read'),
    lambda: run_sft_custom(TrainConfig(), '/must-not-read'),
    lambda: run_grpo(TrainConfig(), '/must-not-read'),
    lambda: load_model_and_processor(TrainConfig()),
]
for call in calls:
    try:
        call()
    except RuntimeGateError as exc:
        assert exc.reason_code == 'missing_runtime_grant'
    else:
        raise AssertionError('ungated call succeeded')
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
'''
    result = subprocess.run(
        [sys.executable, '-c', code, str(ROOT / 'src')],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={
            **os.environ,
            'PYTHONPATH': str(ROOT / 'src'),
            'PYTHONDONTWRITEBYTECODE': '1',
            'HOME': str(tmp_path / 'home'),
            'HF_HOME': str(tmp_path / 'hf'),
            'TMPDIR': str(tmp_path / 'tmp'),
        },
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / 'checkpoints').exists()
    assert not (tmp_path / 'home').exists()
    assert not (tmp_path / 'hf').exists()
    assert not (tmp_path / 'tmp').exists()


def test_safe_resume_grant_and_legacy_resume_denial(tmp_path: Path) -> None:
    request, data, _pack = _request(tmp_path)
    weights = b'safe-resume-weights'
    metadata = {
        'schema_version': 'qalam-safe-resume/1',
        'step': 3,
        'parent_run_id': 'qrun_parent',
        'base_tree_sha256': data['initializer']['tree_sha256'],
        'weights_sha256': hashlib.sha256(weights).hexdigest(),
    }
    files = {'resume.json': _canonical(metadata), 'weights.safetensors': weights}
    resume_path = _LOCAL._write_local_tree(tmp_path / 'safe-resume', files)
    resume_digest = _LOCAL._local_base_reference_digest(files)
    request = dataclasses.replace(request, safe_resume=str(resume_path))
    card_path = Path(request.training_card)
    card = json.loads(card_path.read_bytes())
    card['resume'] = {
        'mode': 'safe_checkpoint',
        'artifact_tree_sha256': resume_digest,
        'parent_run_id': 'qrun_parent',
    }
    card_path.write_bytes(_canonical(card))
    preflight_path = Path(request.preflight_result)
    preflight = json.loads(preflight_path.read_bytes())
    preflight['run_card_sha256'] = hashlib.sha256(card_path.read_bytes()).hexdigest()
    preflight_path.write_bytes(_canonical(preflight))
    private, trust = _AUTH._keys()
    ledger = tmp_path / 'launch-ledger'
    auth._initialize_ledger(ledger, _AUTH.LEDGER_ID)
    environ: dict[str, str] = {}
    grant = runtime._authorize_training(
        request,
        environ=environ,
        trusted_ledger_id=_AUTH.LEDGER_ID,
        verify=_verify(private, trust, request.run_id),
        consume=lambda verified: auth._consume_authorization(verified, ledger, _AUTH.NOW),
    )
    assert grant.safe_resume is not None
    assert json.loads(grant.safe_resume.metadata_bytes)['step'] == 3

    legacy_config = dict(request.config)
    legacy_config['resume_from'] = str(resume_path)
    legacy_request = dataclasses.replace(request, config=legacy_config, safe_resume=None)
    with pytest.raises(ValueError) as caught:
        runtime._authorize_training(
            legacy_request,
            environ={},
            trusted_ledger_id=_AUTH.LEDGER_ID,
            verify=_verify(private, trust, request.run_id),
            consume=lambda _: None,
        )
    assert getattr(caught.value, 'reason_code', '') == 'runtime_legacy_resume_forbidden'


def test_model_and_processor_use_verified_tree_and_safe_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant, _data, _environ, _ledger = _launch(tmp_path)
    import torch

    from qalam_ocr.train import sft

    calls: list[tuple[str, str, dict[str, object]]] = []

    class Processor:
        def __init__(self) -> None:
            self.image_processor = types.SimpleNamespace(size={})

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> Processor:
            calls.append(('processor', path, kwargs))
            return cls()

    class Model:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> Model:
            calls.append(('model', path, kwargs))
            return cls()

        def gradient_checkpointing_enable(self, **kwargs: object) -> None:
            self.checkpoint_kwargs = kwargs

    deps = types.SimpleNamespace(
        torch=torch,
        transformers=types.SimpleNamespace(AutoModelForImageTextToText=Model),
        AutoProcessor=Processor,
    )
    monkeypatch.setattr(sft, 'require_train_deps', lambda: deps)
    for name, value in grant.environment.after:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    model, processor = sft.load_model_and_processor(sft._grant_config(grant), grant)
    assert isinstance(model, Model) and isinstance(processor, Processor)
    assert [call[0] for call in calls] == ['processor', 'model']
    for _kind, path, kwargs in calls:
        assert path == grant.model.path
        assert kwargs['local_files_only'] is True
        assert kwargs['trust_remote_code'] is False
        assert kwargs['revision'] == 'a' * 40
    assert calls[0][2].get('use_safetensors') is None
    assert calls[1][2]['use_safetensors'] is True
    with pytest.raises(ValueError) as reused:
        sft.load_model_and_processor(
            sft._grant_config(grant), grant, _execution_started=True
        )
    assert getattr(reused.value, 'reason_code', '') == 'runtime_grant_reused'


def test_grpo_stage_grant_has_bound_train_records(tmp_path: Path) -> None:
    grant, _data, _environ, _ledger = _launch(tmp_path, stage='grpo')
    from qalam_ocr.train.data import build_inventory_records

    records = build_inventory_records(grant.context, 'train')
    assert records
    assert grant.authorization.stage == 'grpo'
    assert grant.context.effective_config_bytes


def test_stage_loop_and_config_targets_are_enforced(tmp_path: Path) -> None:
    grant, data, _environ, _ledger = _launch(tmp_path)
    from qalam_ocr.train import sft
    from qalam_ocr.train.grpo import run_grpo

    config = sft._grant_config(grant)
    with pytest.raises(ValueError) as stage:
        run_grpo(config, data['fixture']['root'], grant=grant)
    assert getattr(stage.value, 'reason_code', '') == 'runtime_stage_mismatch'
    with pytest.raises(ValueError) as loop:
        sft._run_trainer(config, data['fixture']['root'], grant=grant)
    assert getattr(loop.value, 'reason_code', '') == 'runtime_loop_mismatch'
    mismatched = dataclasses.replace(config, epochs=99.0)
    with pytest.raises(ValueError) as config_error:
        sft.load_model_and_processor(mismatched, grant)
    assert getattr(config_error.value, 'reason_code', '') == 'runtime_config_mismatch'


@pytest.mark.parametrize('stage', ['sft', 'grpo'])
def test_delegated_legacy_resume_denies_before_backend_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    grant, data, _environ, _ledger = _launch(tmp_path, stage=stage)
    from qalam_ocr.train import sft
    if stage == 'sft':
        from qalam_ocr.train.loop import run_sft_custom as run
    else:
        from qalam_ocr.train.grpo import run_grpo as run

    output = tmp_path / f'forbidden-{stage}-output'
    hostile = dataclasses.replace(
        sft._grant_config(grant),
        resume_from=str(tmp_path / 'foreign-adapter'),
        output_dir=str(output),
    )
    import builtins

    original_import = builtins.__import__

    def no_backend(name: str, *args: object, **kwargs: object) -> object:
        if name.split('.')[0] in {'torch', 'transformers', 'peft', 'trl', 'datasets'}:
            raise AssertionError(f'backend imported before resume denial: {name}')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_backend)
    with pytest.raises(ValueError) as caught:
        run(hostile, data['fixture']['root'], grant=grant)
    assert getattr(caught.value, 'reason_code', '') == 'runtime_legacy_resume_forbidden'
    assert grant.authorization.envelope_sha256 not in runtime._USED_GRANTS
    assert not output.exists()


@pytest.mark.parametrize('case', ['valid', 'missing', 'extra', 'shape'])
def test_safe_resume_validates_exact_adapter_keys_and_shapes(case: str) -> None:
    from qalam_ocr.train.loop import _validate_resume_adapter_weights

    tensor = types.SimpleNamespace(shape=(2, 3))
    model = types.SimpleNamespace(state_dict=lambda: {
        'layer.lora_A.default.weight': tensor,
        'layer.lora_B.default.weight': tensor,
        'layer.base.weight': tensor,
    })
    weights = {
        'layer.lora_A.weight': tensor,
        'layer.lora_B.weight': tensor,
    }
    if case == 'missing':
        weights.pop('layer.lora_B.weight')
    elif case == 'extra':
        weights['other.lora_A.weight'] = tensor
    elif case == 'shape':
        weights['layer.lora_B.weight'] = types.SimpleNamespace(shape=(3, 2))
    if case == 'valid':
        assert set(_validate_resume_adapter_weights(model, weights)) == set(weights)
    else:
        with pytest.raises(ValueError, match='safe resume adapter'):
            _validate_resume_adapter_weights(model, weights)


def test_relative_output_uses_raw_outer_and_frozen_nested_configs(tmp_path: Path) -> None:
    grant, data, _environ, _ledger = _launch(
        tmp_path, config_override={'output_dir': 'checkpoints/qalam-sft'}
    )
    from qalam_ocr.train import sft

    frozen = sft._grant_config(grant)
    raw = dataclasses.replace(frozen, output_dir='checkpoints/qalam-sft')
    assert Path(frozen.output_dir).is_absolute()
    sft._begin_grant_execution(
        grant,
        stage='sft',
        loop=raw.loop,
        config=raw,
        data_root=data['fixture']['root'],
        started=False,
    )
    sft._begin_grant_execution(
        grant,
        stage='sft',
        loop=frozen.loop,
        config=frozen,
        data_root=data['fixture']['root'],
        started=sft._EXECUTION,
    )
    tampered = dataclasses.replace(frozen, epochs=99.0)
    with pytest.raises(ValueError) as caught:
        sft._begin_grant_execution(
            grant,
            stage='sft',
            loop=tampered.loop,
            config=tampered,
            data_root=data['fixture']['root'],
            started=sft._EXECUTION,
        )
    assert getattr(caught.value, 'reason_code', '') == 'runtime_config_mismatch'


def test_direct_config_validators_accept_raw_and_frozen_and_deny_tampering(
    tmp_path: Path,
) -> None:
    grant, _data, _environ, _ledger = _launch(
        tmp_path, config_override={'output_dir': 'checkpoints/qalam-sft'}
    )
    from qalam_ocr.train import sft

    frozen = sft._grant_config(grant)
    raw = dataclasses.replace(frozen, output_dir='checkpoints/qalam-sft')
    runtime.validate_grant_config(grant, raw.to_dict())
    runtime.validate_frozen_grant_config(grant, frozen.to_dict())
    assert grant.authorization.envelope_sha256 not in runtime._USED_GRANTS

    for validate, config in (
        (runtime.validate_grant_config, raw),
        (runtime.validate_frozen_grant_config, frozen),
    ):
        with pytest.raises(ValueError) as tampered:
            validate(grant, dataclasses.replace(config, epochs=99.0).to_dict())
        assert getattr(tampered.value, 'reason_code', '') == 'runtime_config_mismatch'
        with pytest.raises(ValueError) as legacy:
            validate(grant, dataclasses.replace(config, resume_from='foreign').to_dict())
        assert getattr(legacy.value, 'reason_code', '') == 'runtime_legacy_resume_forbidden'
    assert grant.authorization.envelope_sha256 not in runtime._USED_GRANTS


def test_public_sft_relative_default_reaches_backend_not_config_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant, data, _environ, _ledger = _launch(
        tmp_path, config_override={'output_dir': 'checkpoints/qalam-sft'}
    )
    from qalam_ocr.train import loop, sft

    class BackendBoundary(Exception):
        pass

    def stop_at_backend() -> None:
        raise BackendBoundary

    monkeypatch.setattr(loop, '_require_torch', stop_at_backend)
    raw = dataclasses.replace(
        sft._grant_config(grant), output_dir='checkpoints/qalam-sft'
    )
    with pytest.raises(BackendBoundary):
        sft.run_sft(raw, data['fixture']['root'], grant=grant)


def test_public_grpo_relative_default_reaches_backend_not_config_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant, data, _environ, _ledger = _launch(
        tmp_path,
        stage='grpo',
        config_override={'output_dir': 'checkpoints/qalam-sft'},
    )
    from qalam_ocr.train import sft

    class BackendBoundary(Exception):
        pass

    import builtins

    original_import = builtins.__import__

    def stop_at_trl(name: str, *args: object, **kwargs: object) -> object:
        if name == 'trl':
            raise BackendBoundary
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', stop_at_trl)
    raw = dataclasses.replace(
        sft._grant_config(grant), output_dir='checkpoints/qalam-sft'
    )
    with pytest.raises(BackendBoundary):
        from qalam_ocr.train.grpo import run_grpo

        run_grpo(raw, data['fixture']['root'], grant=grant)


def test_dry_run_never_invokes_signed_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _SAFE._model_fixture(tmp_path)
    from qalam_ocr.train import cli

    called = False

    def dry(config: object, root: object) -> dict[str, object]:
        return {'dry': True}

    def forbidden(_: object) -> None:
        nonlocal called
        called = True
        raise AssertionError('dry run consumed authorization')

    monkeypatch.setattr('qalam_ocr.train.sft.run_dry', dry)
    monkeypatch.setattr('qalam_train_guard.runtime.authorize_training', forbidden)
    args = cli.build_parser().parse_args([
        'sft', '--data-root', str(fixture['fixture']['root']), '--dry-run'
    ])
    assert cli._cmd_train(args) == 0
    assert not called
