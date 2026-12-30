"""Synthetic tests for offline model/resume tree inspection and internal calls."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from qalam_train_guard import binding, environment, inventory, safe_loader

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PHASE3 = _load('_phase3_safe_helpers', ROOT / 'tests' / 'test_qalam_train_guard_inventory.py')
_LOCAL = _load('_local_safe_helpers', ROOT / 'tests' / 'test_qalam_train_input_binding.py')


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def _model_fixture(
    tmp_path: Path,
    *,
    config: dict[str, object] | None = None,
    files: dict[str, bytes] | None = None,
) -> dict[str, object]:
    fixture = _PHASE3._fixture(tmp_path)
    document = {
        'model_type': 'qwen3_test',
        'architectures': ['Qwen3TestForCausalLM'],
    }
    if config is not None:
        document.update(config)
    tree_files = {
        'config.json': _canonical(document),
        'weights.safetensors': b'synthetic-safe-weights',
    }
    if files is not None:
        tree_files = files
    tree = _LOCAL._write_local_tree(tmp_path / 'base', tree_files)
    initializer = _LOCAL._local_initializer(tree=tree_files)
    artifact_doc = environment._effective.parse_effective_config(fixture['artifact_bytes'])
    report = binding.bind_training_inputs(
        binding._canonical_bytes(artifact_doc['config']),
        data_root=str(fixture['root']),
        initializer=initializer,
        local_base=str(tree),
        stage='sft',
    )
    assert report['decision'] == 'match', report['reason_codes']
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    environ: dict[str, str] = {}
    plan = environment.build_environment_plan(context, environ)
    applied = environment.apply_environment_plan(plan, environ)
    return {
        'fixture': fixture,
        'tree': tree,
        'tree_files': tree_files,
        'initializer': initializer,
        'context': context,
        'environ': environ,
        'applied': applied,
    }


def _assert_error(call: object, code: str) -> safe_loader.SafeLoadError:
    with pytest.raises(safe_loader.SafeLoadError) as caught:
        call()
    assert caught.value.reason_code == code
    assert caught.value.__cause__ is None
    return caught.value


def test_valid_model_tree_and_exact_internal_loader_kwargs(tmp_path: Path) -> None:
    data = _model_fixture(tmp_path)
    tree = safe_loader.inspect_model_tree(
        data['context'], data['applied'], str(data['tree']), data['environ']
    )
    assert tree.tree_sha256 == data['initializer']['tree_sha256']
    assert tree.revision == 'a' * 40
    assert tree.files[0].path == 'config.json'
    calls: list[tuple[str, dict[str, object]]] = []

    def fake(path: str, **kwargs: object) -> dict[str, object]:
        calls.append((path, kwargs))
        return {'loaded': path, 'kwargs': kwargs}

    result = safe_loader._load_offline_model(
        data['context'], data['applied'], str(data['tree']), fake, data['environ']
    )
    assert result['loaded'] == str(data['tree'])
    assert calls == [(
        str(data['tree']),
        {
            'revision': 'a' * 40,
            'local_files_only': True,
            'trust_remote_code': False,
            'use_safetensors': True,
        },
    )]


def test_model_binding_requires_local_tree_not_raw_file(tmp_path: Path) -> None:
    fixture = _PHASE3._fixture(tmp_path, local_base=True)
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], fixture['report'])
    environ: dict[str, str] = {}
    applied = environment.apply_environment_plan(
        environment.build_environment_plan(context, environ), environ
    )
    _assert_error(
        lambda: safe_loader.inspect_model_tree(
            context, applied, str(fixture['local_base']), environ
        ),
        'model_binding_invalid',
    )


@pytest.mark.parametrize('suffix', ['.bin', '.pt', '.py', '.pkl', '.so'])
def test_forbidden_model_artifacts_deny(tmp_path: Path, suffix: str) -> None:
    files = {
        'config.json': _canonical({'model_type': 'x', 'architectures': ['X']}),
        'weights.safetensors': b'weights',
        'bad' + suffix: b'forbidden',
    }
    data = _model_fixture(tmp_path, files=files)
    _assert_error(
        lambda: safe_loader.inspect_model_tree(
            data['context'], data['applied'], str(data['tree']), data['environ']
        ),
        'forbidden_checkpoint_artifact',
    )


@pytest.mark.parametrize(
    'config',
    [
        {'auto_map': {'AutoModel': 'custom.Model'}},
        {'trust_remote_code': True},
        {'nested': {'remote_code': 'module.py'}},
    ],
)
def test_remote_code_config_denies(tmp_path: Path, config: dict[str, object]) -> None:
    data = _model_fixture(tmp_path, config=config)
    _assert_error(
        lambda: safe_loader.inspect_model_tree(
            data['context'], data['applied'], str(data['tree']), data['environ']
        ),
        'model_remote_code_forbidden',
    )


def test_missing_or_malformed_model_inputs_deny(tmp_path: Path) -> None:
    files = {'config.json': b'{broken', 'weights.safetensors': b'w'}
    data = _model_fixture(tmp_path, files=files)
    _assert_error(
        lambda: safe_loader.inspect_model_tree(
            data['context'], data['applied'], str(data['tree']), data['environ']
        ),
        'model_config_invalid',
    )

    files2 = {'config.json': _canonical({'model_type': 'x', 'architectures': ['X']})}
    data2 = _model_fixture(tmp_path / 'missing', files=files2)
    _assert_error(
        lambda: safe_loader.inspect_model_tree(
            data2['context'], data2['applied'], str(data2['tree']), data2['environ']
        ),
        'model_weights_missing',
    )


def test_tree_change_or_environment_mutation_means_zero_loader_calls(tmp_path: Path) -> None:
    data = _model_fixture(tmp_path)
    (data['tree'] / 'added.txt').write_text('changed', encoding='utf-8')
    called = False

    def fake(*_: object) -> None:
        nonlocal called
        called = True

    _assert_error(
        lambda: safe_loader._load_offline_model(
            data['context'], data['applied'], str(data['tree']), fake, data['environ']
        ),
        'local_tree_verification_failed',
    )
    assert not called

    data2 = _model_fixture(tmp_path / 'env')
    data2['environ']['HF_HUB_OFFLINE'] = '0'
    _assert_error(
        lambda: safe_loader._load_offline_model(
            data2['context'], data2['applied'], str(data2['tree']), fake, data2['environ']
        ),
        'environment_changed',
    )
    assert not called


def test_loader_exception_is_sanitized(tmp_path: Path) -> None:
    data = _model_fixture(tmp_path)

    def fake(*_: object, **__: object) -> None:
        raise RuntimeError('/private/loader-detail')

    error = _assert_error(
        lambda: safe_loader._load_offline_model(
            data['context'], data['applied'], str(data['tree']), fake, data['environ']
        ),
        'model_loader_failed',
    )
    assert '/private/' not in repr(error)


def _resume_fixture(tmp_path: Path, *, canonical: bool = True) -> tuple[dict[str, object], Path, str]:
    data = _model_fixture(tmp_path)
    weights = b'resume-safe-weights'
    metadata = {
        'schema_version': 'qalam-safe-resume/1',
        'step': 7,
        'parent_run_id': 'qrun_test_001',
        'base_tree_sha256': '1' * 64,
        'weights_sha256': hashlib.sha256(weights).hexdigest(),
    }
    if canonical:
        payload = _canonical(metadata)
    else:
        payload = json.dumps(metadata, indent=2).encode()
    files = {'resume.json': payload, 'weights.safetensors': weights}
    path = _LOCAL._write_local_tree(tmp_path / 'resume', files)
    expected = _LOCAL._local_base_reference_digest(files)
    return data, path, expected


def test_valid_safe_resume_and_internal_loader(tmp_path: Path) -> None:
    data, path, expected = _resume_fixture(tmp_path)
    resume = safe_loader.inspect_resume_tree(str(path), expected, data['applied'], data['environ'])
    assert resume.weights_sha256 == hashlib.sha256(b'resume-safe-weights').hexdigest()
    assert json.loads(resume.metadata_bytes)['step'] == 7
    calls: list[tuple[str, dict[str, object]]] = []

    def fake(weight_path: str, metadata: dict[str, object]) -> dict[str, object]:
        calls.append((weight_path, metadata))
        return metadata

    result = safe_loader._load_offline_resume(
        str(path), expected, data['applied'], fake, data['environ']
    )
    assert result['step'] == 7
    assert calls[0][0].endswith('/weights.safetensors')


def test_resume_requires_canonical_metadata(tmp_path: Path) -> None:
    data, path, expected = _resume_fixture(tmp_path, canonical=False)
    _assert_error(
        lambda: safe_loader.inspect_resume_tree(
            str(path), expected, data['applied'], data['environ']
        ),
        'resume_metadata_invalid',
    )


def test_resume_files_and_weight_hash_deny(tmp_path: Path) -> None:
    data, path, expected = _resume_fixture(tmp_path)
    (path / 'optimizer.pt').write_bytes(b'unsafe-state')
    _assert_error(
        lambda: safe_loader.inspect_resume_tree(
            str(path), expected, data['applied'], data['environ']
        ),
        'local_tree_verification_failed',
    )

    data2, path2, expected2 = _resume_fixture(tmp_path / 'hash')
    (path2 / 'weights.safetensors').write_bytes(b'changed')
    _assert_error(
        lambda: safe_loader.inspect_resume_tree(
            str(path2), expected2, data2['applied'], data2['environ']
        ),
        'local_tree_verification_failed',
    )


def test_resume_base_tree_mismatch_denies(tmp_path: Path) -> None:
    data, path, expected = _resume_fixture(tmp_path)
    _assert_error(
        lambda: safe_loader.inspect_resume_tree(
            str(path),
            expected,
            data['applied'],
            data['environ'],
            expected_base_tree_sha256='0' * 64,
        ),
        'resume_base_mismatch',
    )


def test_resume_schema_fields_deny(tmp_path: Path) -> None:
    data, path, expected = _resume_fixture(tmp_path)
    metadata = json.loads((path / 'resume.json').read_bytes())
    metadata['step'] = -1
    files = {
        'resume.json': _canonical(metadata),
        'weights.safetensors': (path / 'weights.safetensors').read_bytes(),
    }
    (path / 'resume.json').write_bytes(files['resume.json'])
    expected = _LOCAL._local_base_reference_digest(files)
    _assert_error(
        lambda: safe_loader.inspect_resume_tree(
            str(path), expected, data['applied'], data['environ']
        ),
        'resume_metadata_invalid',
    )


def test_safe_loader_has_no_backend_import_or_pickle_load(tmp_path: Path) -> None:
    source = (ROOT / 'src' / 'qalam_train_guard' / 'safe_loader.py').read_text()
    assert 'torch.load' not in source
    assert 'import torch' not in source
    assert 'import transformers' not in source
    assert 'from transformers' not in source
    code = (
        'import sys; sys.path.insert(0, sys.argv[1]); '
        'import qalam_train_guard.safe_loader as m; '
        'blocked={"PIL","qalam_ocr","numpy","torch","transformers","peft","trl",'
        '"cryptography","datasets"}; '
        'assert not any(name.split(".")[0] in blocked for name in sys.modules)'
    )
    result = subprocess.run(
        [sys.executable, '-S', '-c', code, str(ROOT / 'src')],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
