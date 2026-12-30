"""Tests for frozen root declarations and offline environment plans."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from qalam_train_guard import binding, environment, inventory

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    '_phase3_environment_helpers', ROOT / 'tests' / 'test_qalam_train_guard_inventory.py'
)
assert _SPEC is not None and _SPEC.loader is not None
_HELPERS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_HELPERS)


def _context(tmp_path: Path, synth: bool = False) -> inventory.BoundInventory:
    fixture = _HELPERS._fixture(tmp_path, synth=synth)
    return inventory.build_bound_inventory(fixture['artifact_bytes'], fixture['report'])


def _assert_error(call: object, code: str) -> environment.EnvironmentError:
    with pytest.raises(environment.EnvironmentError) as caught:
        call()
    assert caught.value.reason_code == code
    assert caught.value.__cause__ is None
    return caught.value


def test_absent_environment_builds_canonical_offline_plan(tmp_path: Path) -> None:
    context = _context(tmp_path)
    secret = {'QALAM_SECRET_TOKEN': 'do-not-capture'}
    plan = environment.build_environment_plan(context, secret)
    assert dict(plan.before)['QALAM_DATA_ROOT'] is None
    assert str(tmp_path / 'dataset') == dict(plan.after)['QALAM_DATA_ROOT']
    assert dict(plan.after)['QALAM_SYNTH_ROOT'] is None
    assert all(dict(plan.after)[name] == '1' for name in environment._OFFLINE)
    assert 'QALAM_SECRET_TOKEN' not in repr(plan)
    assert 'do-not-capture' not in repr(plan)
    assert pickle.loads(pickle.dumps(plan)) == plan
    assert environment.canonical_environment_bytes(plan).startswith(b'{')


def test_matching_raw_synth_declaration_and_sorted_canonical_after(tmp_path: Path) -> None:
    root = _HELPERS._make_dataset_root(tmp_path)
    first = tmp_path / 'a-synth'
    second = tmp_path / 'b-synth'
    for directory, name in ((first, 'a.png'), (second, 'b.png')):
        _HELPERS._write(directory / 'renders' / name, name.encode())
        _HELPERS._write_manifest(
            directory / 'renders' / 'images.jsonl',
            [{'reference': directory.name, 'image': name}],
        )
    artifact = _HELPERS._artifact(tmp_path, root, synth_roots=(first, second))
    artifact_doc = environment._effective.parse_effective_config(artifact)
    declared = os.pathsep.join((str(second), str(first)))
    report = binding.bind_training_inputs(
        binding._canonical_bytes(artifact_doc['config']),
        data_root=str(root),
        synth_root=declared,
        environ={'QALAM_SYNTH_ROOT': declared},
        initializer=_HELPERS._initializer(artifact_doc['config']),
        stage='sft',
    )
    assert report['decision'] == 'match'
    context = inventory.build_bound_inventory(artifact, report)
    plan = environment.build_environment_plan(
        context,
        {'QALAM_SYNTH_ROOT': declared, 'QALAM_DATA_ROOT': str(root)},
    )
    assert dict(plan.before)['QALAM_SYNTH_ROOT'] == declared
    assert dict(plan.after)['QALAM_SYNTH_ROOT'] == os.pathsep.join((str(first), str(second)))


def test_environment_mismatches_and_online_flags_deny(tmp_path: Path) -> None:
    context = _context(tmp_path)
    _assert_error(
        lambda: environment.build_environment_plan(context, {'QALAM_DATA_ROOT': '/other'}),
        'environment_data_root_mismatch',
    )
    _assert_error(
        lambda: environment.build_environment_plan(context, {'QALAM_SYNTH_ROOT': ''}),
        'environment_synth_root_mismatch',
    )
    for value in ('0', 'true', 'yes', '2'):
        _assert_error(
            lambda value=value: environment.build_environment_plan(
                context, {'HF_HUB_OFFLINE': value}
            ),
            'environment_offline_conflict',
        )


def test_synth_declaration_mismatch_and_absent_root_deny(tmp_path: Path) -> None:
    context = _context(tmp_path, synth=True)
    _assert_error(
        lambda: environment.build_environment_plan(context, {'QALAM_SYNTH_ROOT': '/other'}),
        'environment_synth_root_mismatch',
    )
    assert environment.build_environment_plan(context, {}).after


def test_apply_verifies_before_sets_exact_after_and_detects_mutation(tmp_path: Path) -> None:
    context = _context(tmp_path)
    target: dict[str, str] = {}
    plan = environment.build_environment_plan(context, target)
    applied = environment.apply_environment_plan(plan, target)
    assert isinstance(applied, environment.AppliedEnvironment)
    for name, value in plan.after:
        if value is None:
            assert name not in target
        else:
            assert target[name] == value
    environment.assert_environment_unchanged(applied, target)

    target['TRANSFORMERS_OFFLINE'] = '0'
    _assert_error(
        lambda: environment.assert_environment_unchanged(applied, target),
        'environment_changed_after_apply',
    )
    artifact = environment._effective.parse_effective_config(context.effective_config_bytes)
    assert artifact['data_root'] == str(tmp_path / 'dataset')


def test_apply_denies_pre_apply_conflict_without_writing(tmp_path: Path) -> None:
    context = _context(tmp_path)
    plan = environment.build_environment_plan(context, {})
    target = {'HF_HUB_OFFLINE': '0'}
    _assert_error(
        lambda: environment.apply_environment_plan(plan, target),
        'environment_changed_before_apply',
    )
    assert target == {'HF_HUB_OFFLINE': '0'}


def test_digest_tampering_and_invalid_shapes_deny(tmp_path: Path) -> None:
    plan = environment.build_environment_plan(_context(tmp_path), {})
    bad = dataclasses.replace(plan, environment_sha256='0' * 64)
    _assert_error(lambda: environment.canonical_environment_bytes(bad), 'environment_digest_mismatch')
    _assert_error(lambda: environment.canonical_environment_bytes(object()), 'environment_type_invalid')
    bad_pairs = dataclasses.replace(plan, before=tuple(reversed(plan.before)))
    _assert_error(lambda: environment.canonical_environment_bytes(bad_pairs), 'environment_before_invalid')


def test_build_does_not_touch_filesystem_or_import_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _context(tmp_path)
    monkeypatch.setattr(os, 'open', lambda *_: (_ for _ in ()).throw(AssertionError('filesystem')))
    before = set(sys.modules)
    environment.build_environment_plan(context, {})
    for name in ('torch', 'transformers', 'datasets', 'PIL'):
        assert name not in set(sys.modules) - before


def test_fresh_minus_s_import(tmp_path: Path) -> None:
    code = (
        'import sys; sys.path.insert(0, sys.argv[1]); '
        'import qalam_train_guard.environment as m; '
        'blocked={"PIL","qalam_ocr","numpy","torch","transformers","peft","trl",'
        '"cryptography","datasets"}; '
        'assert not any(name.split(".")[0] in blocked for name in sys.modules); '
        'assert m.SCHEMA_VERSION.endswith("/1")'
    )
    result = subprocess.run(
        [sys.executable, '-S', '-c', code, str(ROOT / 'src')],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_errors_hide_paths_and_environment_values(tmp_path: Path) -> None:
    context = _context(tmp_path)
    secret = '/private/root-that-must-not-leak'
    error = _assert_error(
        lambda: environment.build_environment_plan(context, {'QALAM_DATA_ROOT': secret}),
        'environment_data_root_mismatch',
    )
    assert secret not in repr(error)
    assert not hasattr(context, 'training_allowed')
