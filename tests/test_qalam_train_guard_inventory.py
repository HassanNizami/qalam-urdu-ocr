'''Focused synthetic tests for the Phase 3 bound inventory and frozen context.'''

from __future__ import annotations

import ast
import base64
import copy
import dataclasses
import hashlib
import importlib
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / 'src' / 'qalam_train_guard' / 'inventory.py'
PACKAGE_INIT = ROOT / 'src' / 'qalam_train_guard' / '__init__.py'

binding = importlib.import_module('qalam_train_guard.binding')
effective = importlib.import_module('qalam_train_guard.effective_config')
inventory = importlib.import_module('qalam_train_guard.inventory')


def _config(**overrides: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        'model_id': 'Qwen/Qwen3.5-2B',
        'output_dir': 'checkpoints/qalam-sft',
        'epochs': 2.0,
        'max_steps': -1,
        'lr': 0.0002,
        'batch_size': 1,
        'grad_accum': 8,
        'lora_r': 16,
        'lora_alpha': 32,
        'lora_dropout': 0.05,
        'lora_scope': 'all',
        'grad_clip': 1.0,
        'projector_lr': 0.0,
        'synthetic_ratio': 0.0,
        'lora_r_llm': None,
        'lora_r_vision': None,
        'self_train_round': 1,
        'max_seq_len': 2048,
        'bf16': True,
        'precision': 'auto',
        'gradient_checkpointing': True,
        'seed': 42,
        'resume_from': None,
        'resume_state': None,
        'total_steps': 0,
        'limit': None,
        'max_chars': 1024,
        'real_repeat': 3,
        'augment': True,
        'scan_augment': False,
        'freeze_vision': True,
        'loop': 'custom',
        'warmup_steps': 0,
        'save_steps': 500,
        'log_steps': 10,
        'num_workers': 0,
        'scaler_init_scale': 16384.0,
    }
    value.update(overrides)
    return value


def _write(path: Path, payload: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding='utf-8')
    else:
        path.write_bytes(payload)


def _manifest_bytes(rows: list[dict[str, Any]]) -> bytes:
    return (
        ''.join(json.dumps(row, ensure_ascii=False) + chr(10) for row in rows)
    ).encode('utf-8')


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    _write(path, _manifest_bytes(rows))


def _make_dataset_root(tmp_path: Path) -> Path:
    root = tmp_path / 'dataset'
    for split in ('train', 'val'):
        (root / split).mkdir(parents=True, exist_ok=True)
    (root / 'labels').mkdir(parents=True, exist_ok=True)
    _write(root / 'train' / 'alpha.png', b'alpha-image')
    _write(root / 'train' / 'beta.jpg', b'beta-image')
    _write(root / 'val' / 'gamma.png', b'gamma-image')
    _write(root / 'renders' / 't1.png', b'train-manifest-image')
    _write(root / 'renders' / 'v1.png', b'val-manifest-image')
    _write(root / 'labels' / 'alpha.txt', '\ufeff' + '  الفا  ')
    _write(root / 'labels' / 'beta.txt', 'بیٹا')
    _write(root / 'labels' / 'gamma.txt', 'گاما')
    _write(root / 'renders' / 'r1.png', b'render-one')
    _write(root / 'renders' / 'r2.png', b'render-two')
    _write_manifest(
        root / 'renders' / 'images.jsonl',
        [
            {'reference': 'raw reference one ۱', 'image': 'r1.png'},
            {'reference': 'دوسرا حوالہ', 'image': 'r2.png'},
        ],
    )
    _write_manifest(
        root / 'train' / 'images.jsonl',
        [{'reference': 'train only', 'image': str(root / 'renders' / 't1.png')}],
    )
    _write_manifest(
        root / 'val' / 'images.jsonl',
        [{'reference': 'val only', 'image': str(root / 'renders' / 'v1.png')}],
    )
    return root


def _make_container_root(tmp_path: Path) -> Path:
    root = tmp_path / 'container'
    for dataset, image in (('zeta', 'z.png'), ('alpha', 'a.png')):
        _write(root / dataset / 'train' / image, b'image-' + image.encode())
        _write(root / dataset / 'labels' / (Path(image).stem + '.txt'), 'label ' + dataset)
    _write(root / 'shared' / 's.png', b'shared-image')
    _write_manifest(
        root / 'shared' / 'images.jsonl',
        [{'reference': 'shared reference', 'image': 's.png'}],
    )
    return root


def _initializer(config: dict[str, Any], sha256: str = 'b' * 64) -> dict[str, Any]:
    return {'model_id': config['model_id'], 'revision': 'a' * 40, 'sha256': sha256}


def _artifact(
    tmp_path: Path,
    root: Path,
    *,
    synth_roots: tuple[Path, ...] = (),
    stage: str = 'sft',
    config: dict[str, Any] | None = None,
) -> bytes:
    artifact = effective.build_effective_config(
        _config() if config is None else config,
        stage=stage,
        data_root=str(root),
        synth_roots=tuple(str(path) for path in synth_roots),
        base_dir=str(tmp_path),
        home_dir=str(tmp_path),
    )
    return effective.canonical_effective_config_bytes(artifact)


def _report(
    artifact_bytes: bytes,
    tmp_path: Path,
    root: Path,
    *,
    synth_root: Path | None = None,
    local_base: Path | None = None,
) -> dict[str, Any]:
    artifact = effective.parse_effective_config(artifact_bytes)
    config_bytes = binding._canonical_bytes(artifact['config'])
    synth = None if synth_root is None else str(synth_root)
    environ = {} if synth is None else {'QALAM_SYNTH_ROOT': synth}
    sha = 'b' * 64
    local_arg = None
    if local_base is not None:
        sha = hashlib.sha256(local_base.read_bytes()).hexdigest()
        local_arg = str(local_base)
    report = binding.bind_training_inputs(
        config_bytes,
        data_root=str(root),
        synth_root=synth,
        environ=environ,
        initializer=_initializer(artifact['config'], sha),
        local_base=local_arg,
        stage=artifact['stage'],
    )
    assert report['decision'] == 'match', report['reason_codes']
    return report


def _fixture(
    tmp_path: Path,
    *,
    container: bool = False,
    synth: bool = False,
    local_base: bool = False,
    stage: str = 'sft',
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = _make_container_root(tmp_path) if container else _make_dataset_root(tmp_path)
    synth_root = None
    artifacts: tuple[Path, ...] = ()
    if synth:
        synth_root = tmp_path / 'synth'
        _write(synth_root / 'renders' / 's.png', b'synth-image')
        _write_manifest(
            synth_root / 'renders' / 'images.jsonl',
            [{'reference': 'synth reference', 'image': 's.png'}],
        )
        artifacts = (synth_root,)
    effective_bytes = _artifact(
        tmp_path, root, synth_roots=artifacts, stage=stage, config=config
    )
    base = None
    if local_base:
        base = tmp_path / 'initializer.bin'
        _write(base, b'synthetic-initializer-bytes')
    report = _report(
        effective_bytes,
        tmp_path,
        root,
        synth_root=synth_root,
        local_base=base,
    )
    return {
        'tmp_path': tmp_path,
        'root': root,
        'synth_root': synth_root,
        'artifact_bytes': effective_bytes,
        'report': report,
        'local_base': base,
    }


def _context(fixture: dict[str, Any]) -> Any:
    return inventory.build_bound_inventory(
        fixture['artifact_bytes'], fixture['report']
    )


def _entry(report: dict[str, Any], path: str) -> dict[str, Any]:
    return next(item for item in report['inventory'] if item['path'] == path)


def _manifest_entry(report: dict[str, Any], path: str) -> dict[str, Any]:
    return next(item for item in report['manifests'] if item['path'] == path)


def _resign(report: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(report)
    result['inventory_sha256'] = binding._sha256_canonical(result['inventory'])
    result['manifest_sha256'] = binding._sha256_canonical(result['manifests'])
    stable = {
        key: value
        for key, value in result.items()
        if key not in {'decision', 'reason_codes', 'binding_sha256'}
    }
    result['binding_sha256'] = binding._sha256_canonical(stable)
    return result


def _rehash_config(report: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(report)
    digest = binding._sha256_canonical(result['config'])
    result['config_sha256'] = digest
    result['effective_config_sha256'] = digest
    return _resign(result)


def _wire(context: Any) -> bytes:
    return inventory.canonical_context_bytes(context)


def _parse_wire(wire: bytes) -> Any:
    return inventory.parse_bound_inventory(wire)


def _assert_error(call: Any, code: str) -> Any:
    with pytest.raises(inventory.InventoryError) as caught:
        call()
    assert caught.value.reason_code == code, caught.value.reason_code
    assert str(caught.value) == code
    assert caught.value.__cause__ is None
    return caught.value


def _walk(value: object):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _walk(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk(item)


def _walk_values(value: object):
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_values(item)
    else:
        yield value


def _recompute_wire_digest(wire: dict[str, Any]) -> str:
    payload = {key: value for key, value in wire.items() if key != 'context_sha256'}
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')
        ).encode('utf-8')
    ).hexdigest()


# --------------------------------------------------------------------------
# 1. Valid fixtures, canonical context, split filtering, frozen by-value types
# --------------------------------------------------------------------------


def test_valid_root_dataset_direct_and_manifest_context(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    context = _context(fixture)
    assert set(fixture['report']) == binding._STABLE_REPORT_KEYS

    wire = _wire(context)
    document = json.loads(wire)
    assert set(document) == {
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
    assert base64.b64decode(document['effective_config_b64']) == fixture['artifact_bytes']
    assert base64.b64decode(document['binding_report_b64']) == context.binding_report_bytes
    assert document['context_sha256'] == _recompute_wire_digest(document)
    assert _parse_wire(wire) == context
    assert inventory.canonical_context_bytes(context) == wire

    train = inventory.records_for_split(context, 'train')
    val = inventory.records_for_split(context, 'val')
    assert [record.kind for record in train] == [
        'direct',
        'direct',
        'manifest',
        'manifest',
        'manifest',
    ]
    assert [record.text for record in train] == [
        '  الفا  ',
        'بیٹا',
        'raw reference one ۱',
        'دوسرا حوالہ',
        'train only',
    ]
    assert [record.text for record in val] == [
        'گاما',
        'raw reference one ۱',
        'دوسرا حوالہ',
        'val only',
    ]
    assert all(record.split == 'train' for record in train)
    assert all(record.split == 'val' for record in val)
    assert list(context.records) == [*train, *val]


def test_container_layout_and_deterministic_direct_order(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, container=True)
    context = _context(fixture)
    train = inventory.records_for_split(context, 'train')
    assert [(record.dataset, Path(record.image.path).name) for record in train] == [
        ('alpha', 'a.png'),
        ('zeta', 'z.png'),
        ('', 's.png'),
    ]
    assert train[-1].kind == 'manifest'
    assert train[-1].text == 'shared reference'
    assert [record.text for record in inventory.records_for_split(context, 'val')] == [
        'shared reference'
    ]


def test_shared_unsplit_manifest_serves_train_and_val(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    manifest_train = [
        record
        for record in inventory.records_for_split(context, 'train')
        if record.kind == 'manifest' and record.manifest.path.endswith('renders/images.jsonl')
    ]
    manifest_val = [
        record
        for record in inventory.records_for_split(context, 'val')
        if record.kind == 'manifest' and record.manifest.path.endswith('renders/images.jsonl')
    ]
    assert [(r.row_index, r.text) for r in manifest_train] == [
        (0, 'raw reference one ۱'),
        (1, 'دوسرا حوالہ'),
    ]
    assert [(r.row_index, r.text) for r in manifest_val] == [
        (0, 'raw reference one ۱'),
        (1, 'دوسرا حوالہ'),
    ]


def test_synth_root_manifest_is_bound_and_self_contained(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, synth=True)
    context = _context(fixture)
    assert fixture['report']['synth_roots']['roots'] == [str(fixture['synth_root'])]
    records = [r for r in context.records if r.kind == 'manifest']
    assert any(r.text == 'synth reference' for r in records)
    wire = _wire(context)
    assert any(
        record['text'] == 'synth reference' for record in json.loads(wire)['records']
    )
    assert _parse_wire(wire) == context


def test_local_base_optional_report_shape_is_accepted(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, local_base=True)
    assert set(fixture['report']) == binding._STABLE_REPORT_KEYS | {'local_base'}
    assert fixture['report']['local_base'] is not None
    context = _context(fixture)
    assert b'local_base' in context.binding_report_bytes
    assert _parse_wire(_wire(context)) == context


def test_no_authorization_permission_or_training_allowed_field(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    keys = {key.casefold() for key in _walk(json.loads(_wire(context)))}
    assert 'training_allowed' not in keys
    assert not any('permission' in key or 'authoriz' in key for key in keys)
    assert b'training_allowed' not in _wire(context)
    assert not hasattr(context, 'training_allowed')


def test_frozen_slot_dataclasses_and_pickle_by_value(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    for value, field, replacement in (
        (context, 'context_sha256', '0' * 64),
        (context.files[0], 'size', 0),
        (context.records[0], 'text', 'other'),
    ):
        assert dataclasses.is_dataclass(value)
        assert value.__dataclass_params__.frozen is True
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, field, replacement)
    assert isinstance(context.files, tuple)
    assert isinstance(context.records, tuple)
    assert isinstance(context.files[0].roles, tuple)
    assert all(
        not isinstance(getattr(context, field.name), (dict, list, set))
        for field in dataclasses.fields(context)
    )

    restored = pickle.loads(pickle.dumps(context))
    assert restored == context
    assert restored.context_sha256 == context.context_sha256
    assert _parse_wire(_wire(restored)) == context


def test_builder_does_not_consult_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _fixture(tmp_path)
    before = _wire(_context(fixture))
    monkeypatch.setenv('QALAM_SYNTH_ROOT', '/tmp/sentinel-synth-root')
    monkeypatch.setenv('QALAM_ALLOW_UNAPPROVED', '1')
    after = _wire(_context(fixture))
    assert before == after


def test_builder_reads_labels_and_manifests_only_with_no_follow_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path)
    opened: list[str] = []
    real_open = os.open

    def spy(path: object, flags: int, *args: object, **kwargs: object) -> int:
        opened.append(os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', spy)
    context = _context(fixture)
    assert opened
    for path in opened:
        assert path.endswith('.txt') or path.endswith('images.jsonl'), path
    # The builder never opens an image, and an ordinary path reopen is never used.
    monkeypatch.setattr(Path, 'read_text', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(Path, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    assert inventory.build_bound_inventory(fixture['artifact_bytes'], fixture['report']) == context


def test_pure_parse_and_helpers_do_no_filesystem_or_environment_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _context(_fixture(tmp_path))
    wire = _wire(context)
    monkeypatch.setenv('QALAM_SYNTH_ROOT', '/tmp/not-used')
    monkeypatch.setattr(os, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(os, 'listdir', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(os, 'lstat', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(Path, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(binding, '_read_hashed', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    parsed = _parse_wire(wire)
    assert parsed == context
    assert inventory.canonical_context_bytes(parsed) == wire
    assert inventory.records_for_split(parsed, 'train') == inventory.records_for_split(context, 'train')


# --------------------------------------------------------------------------
# 2. Exact cross-artifact mismatches and malformed report denials
# --------------------------------------------------------------------------


def test_stage_mismatch_between_report_and_effective_artifact(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    other = _fixture(tmp_path / 'other', stage='grpo')
    _assert_error(
        lambda: inventory.build_bound_inventory(
            other['artifact_bytes'], fixture['report']
        ),
        'binding_report_stage_mismatch',
    )


def test_config_mismatch_between_report_and_effective_artifact(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    other = _fixture(tmp_path / 'other', config=_config(seed=7))
    _assert_error(
        lambda: inventory.build_bound_inventory(
            other['artifact_bytes'], fixture['report']
        ),
        'binding_report_config_mismatch',
    )


@pytest.mark.parametrize(
    ('field', 'value', 'code'),
    (
        ('schema_version', 'qalam-train-input-binding/2', 'report_schema_invalid'),
        ('decision', 'deny', 'report_not_match'),
        ('reason_codes', ['anything'], 'report_reasons_present'),
        ('config_sha256', '0' * 64, 'report_config_digest_mismatch'),
        (
            'effective_config_sha256',
            '0' * 64,
            'report_effective_digest_mismatch',
        ),
        ('inventory_sha256', '0' * 64, 'report_inventory_digest_mismatch'),
        ('manifest_sha256', '0' * 64, 'report_manifest_digest_mismatch'),
        ('model_id', 'org/other', 'report_binding_digest_mismatch'),
    ),
)
def test_report_field_mismatches_deny_with_sanitized_codes(
    tmp_path: Path, field: str, value: object, code: str
) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    report[field] = value
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], report
        ),
        code,
    )


def test_report_raw_config_digest_mismatch(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    report['config']['seed'] = 7
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'report_config_digest_mismatch',
    )


def test_report_unknown_or_missing_top_level_key(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    added = copy.deepcopy(fixture['report'])
    added['unknown'] = 1
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], added),
        'report_fields_invalid',
    )
    missing = copy.deepcopy(fixture['report'])
    del missing['resume']
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], missing),
        'report_fields_invalid',
    )


def test_report_data_root_and_synth_root_mismatch_after_resigning(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    wrong_root = copy.deepcopy(fixture['report'])
    wrong_root['data_root'] = str(tmp_path / 'elsewhere')
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(wrong_root)
        ),
        'binding_report_data_root_mismatch',
    )

    synth_root = tmp_path / 'synth-x'
    artifact = _artifact(tmp_path, fixture['root'], synth_roots=(synth_root,))
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact, fixture['report']),
        'binding_report_synth_roots_mismatch',
    )


def test_report_stage_value_is_validated(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    report['stage'] = 'bogus'
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'report_stage_invalid',
    )


def test_report_config_shape_is_validated(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    del report['config']['seed']
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], _resign(report)),
        'report_config_invalid',
    )
    report = copy.deepcopy(fixture['report'])
    report['config']['seed'] = 'bad'
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], _rehash_config(report)),
        'report_config_invalid',
    )


# --------------------------------------------------------------------------
# 3. Membership, role, path, size, and digest denials
# --------------------------------------------------------------------------


def _paths(report: dict[str, Any]) -> dict[str, str]:
    return {
        'image': next(
            entry['path'] for entry in report['inventory'] if 'train_image' in entry['roles']
        ),
        'label': next(
            entry['path'] for entry in report['inventory'] if 'train_label' in entry['roles']
        ),
        'val_image': next(
            entry['path'] for entry in report['inventory'] if 'val_image' in entry['roles']
        ),
        'manifest': next(
            entry['path'] for entry in report['manifests'] if entry['path'].endswith('renders/images.jsonl')
        ),
    }


def test_added_deleted_renamed_and_rehashed_membership_entries_deny(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    paths = _paths(fixture['report'])
    artifact_bytes = fixture['artifact_bytes']

    added = copy.deepcopy(fixture['report'])
    added['inventory'].append(
        {
            'path': str(fixture['root'] / 'train' / 'extra.png'),
            'roles': ['train_image'],
            'size': 1,
            'sha256': 'a' * 64,
        }
    )
    added['inventory'].sort(key=lambda item: item['path'])
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact_bytes, _resign(added)),
        'direct_label_missing',
    )

    deleted = copy.deepcopy(fixture['report'])
    deleted['inventory'] = [
        entry for entry in deleted['inventory'] if entry['path'] != paths['label']
    ]
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact_bytes, _resign(deleted)),
        'direct_label_missing',
    )

    renamed = copy.deepcopy(fixture['report'])
    entry = _entry(renamed, paths['label'])
    entry['path'] = str(fixture['root'] / 'labels' / 'renamed.txt')
    renamed['inventory'].sort(key=lambda item: item['path'])
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact_bytes, _resign(renamed)),
        'inventory_label_unbound',
    )

    rehashed = copy.deepcopy(fixture['report'])
    _entry(rehashed, paths['label'])['sha256'] = 'c' * 64
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact_bytes, _resign(rehashed)),
        'label_changed',
    )


def test_duplicate_paths_roles_and_indices_deny(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    paths = _paths(fixture['report'])

    duplicate_path = copy.deepcopy(fixture['report'])
    duplicate_path['inventory'].append(copy.deepcopy(_entry(duplicate_path, paths['image'])))
    duplicate_path['inventory'].sort(key=lambda item: item['path'])
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(duplicate_path)
        ),
        'inventory_order_invalid',
    )

    duplicate_role = copy.deepcopy(fixture['report'])
    _entry(duplicate_role, paths['label'])['roles'] = ['train_label', 'train_label']
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(duplicate_role)
        ),
        'inventory_entry_invalid',
    )

    duplicate_index = copy.deepcopy(fixture['report'])
    _manifest_entry(duplicate_index, paths['manifest'])['rows'][1]['index'] = 0
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(duplicate_index)
        ),
        'manifest_row_invalid',
    )


def test_unknown_keys_roles_and_split_ambiguous_roles_deny(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    paths = _paths(fixture['report'])

    unknown_key = copy.deepcopy(fixture['report'])
    _entry(unknown_key, paths['image'])['extra'] = True
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(unknown_key)
        ),
        'inventory_entry_invalid',
    )

    unknown_role = copy.deepcopy(fixture['report'])
    _entry(unknown_role, paths['image'])['roles'] = ['train_image', 'bogus']
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(unknown_role)
        ),
        'inventory_entry_invalid',
    )

    both_splits = copy.deepcopy(fixture['report'])
    _entry(both_splits, paths['image'])['roles'] = ['train_image', 'val_image']
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(both_splits)
        ),
        'inventory_entry_split_ambiguous',
    )


def test_label_shared_by_train_and_val_roles_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    _entry(report, _paths(report)['label'])['roles'] = ['train_label', 'val_label']
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], _resign(report)),
        'inventory_label_shared',
    )


@pytest.mark.parametrize('component', ('locked', 'test', 'utrset'))
def test_locked_and_test_lexical_paths_deny(
    tmp_path: Path, component: str
) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    entry = _entry(report, _paths(report)['image'])
    entry['path'] = str(fixture['root'] / component / 'image.png')
    report['inventory'].sort(key=lambda item: item['path'])
    error = _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'inventory_entry_invalid_locked'
        if component != 'test'
        else 'inventory_entry_invalid_test',
    )
    assert str(fixture['root']) not in str(error)


@pytest.mark.parametrize(
    ('field', 'value', 'code'),
    (
        ('size', -1, 'inventory_entry_invalid'),
        ('size', '1', 'inventory_entry_invalid'),
        ('sha256', 'z' * 64, 'inventory_entry_invalid'),
        ('path', 'relative.png', 'inventory_entry_invalid'),
    ),
)
def test_invalid_entry_size_hash_and_path_deny(
    tmp_path: Path, field: str, value: object, code: str
) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    _entry(report, _paths(report)['image'])[field] = value
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], _resign(report)),
        code,
    )


def test_manifest_membership_denials(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    paths = _paths(fixture['report'])
    artifact_bytes = fixture['artifact_bytes']

    missing_image = copy.deepcopy(fixture['report'])
    target = _manifest_entry(missing_image, paths['manifest'])['rows'][0]['image_path']
    missing_image['inventory'] = [
        entry for entry in missing_image['inventory'] if entry['path'] != target
    ]
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact_bytes, _resign(missing_image)),
        'manifest_image_unbound',
    )

    missing_manifest = copy.deepcopy(fixture['report'])
    missing_manifest['manifests'] = [
        entry for entry in missing_manifest['manifests'] if entry['path'] != paths['manifest']
    ]
    _assert_error(
        lambda: inventory.build_bound_inventory(artifact_bytes, _resign(missing_manifest)),
        'manifest_image_unbound',
    )

    duplicate_manifest = copy.deepcopy(fixture['report'])
    duplicate_manifest['manifests'].append(copy.deepcopy(_manifest_entry(duplicate_manifest, paths['manifest'])))
    duplicate_manifest['manifests'].sort(key=lambda item: item['path'])
    _assert_error(
        lambda: inventory.build_bound_inventory(
            artifact_bytes, _resign(duplicate_manifest)
        ),
        'manifest_order_invalid',
    )


# --------------------------------------------------------------------------
# 4. Post-report label/manifest mutation, malformed payloads, raw text
# --------------------------------------------------------------------------


def test_changed_label_byte_or_size_after_report_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    paths = _paths(fixture['report'])
    label = Path(paths['label'])
    original = label.read_bytes()
    label.write_bytes(original[:-1] + b'x')
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], fixture['report']
        ),
        'label_changed',
    )
    label.write_bytes(original + b'x')
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], fixture['report']
        ),
        'label_changed',
    )


def test_changed_manifest_byte_or_size_after_report_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    manifest = Path(_paths(fixture['report'])['manifest'])
    payload = manifest.read_bytes()
    manifest.write_bytes(payload.replace(b'reference one', b'reference two'))
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], fixture['report']
        ),
        'manifest_changed',
    )
    manifest.write_bytes(payload + b'\n')
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], fixture['report']
        ),
        'manifest_changed',
    )


def test_missing_label_after_report_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path / 'label-missing')
    Path(_paths(fixture['report'])['label']).unlink()
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], fixture['report']
        ),
        'label_read_failed',
    )


def test_missing_manifest_after_report_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path / 'manifest-missing')
    Path(_paths(fixture['report'])['manifest']).unlink()
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], fixture['report']
        ),
        'manifest_read_failed',
    )


def test_malformed_label_utf8_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    payload = b'\xff\xfe\x00'
    label = Path(_paths(fixture['report'])['label'])
    label.write_bytes(payload)
    report = copy.deepcopy(fixture['report'])
    entry = _entry(report, str(label))
    entry['size'] = len(payload)
    entry['sha256'] = hashlib.sha256(payload).hexdigest()
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(report)
        ),
        'label_utf8_invalid',
    )


def _point_manifest(
    fixture: dict[str, Any], payload: bytes, *, path: str | None = None
) -> dict[str, Any]:
    report = copy.deepcopy(fixture['report'])
    target = path or _paths(report)['manifest']
    entry = _manifest_entry(report, target)
    entry['size'] = len(payload)
    entry['sha256'] = hashlib.sha256(payload).hexdigest()
    Path(target).write_bytes(payload)
    return _resign(report)


@pytest.mark.parametrize(
    ('payload', 'code'),
    (
        (b'\xff\xfe', 'manifest_utf8_invalid'),
        (b'{"reference":"x","image":"r1.png"}\n{broken\n', 'manifest_row_invalid'),
        (
            b'{"reference":"a","reference":"b","image":"r1.png"}\n',
            'manifest_row_duplicate_key',
        ),
        (b'{"reference":"a"}\n', 'manifest_row_invalid'),
        (b'{"reference":"a","image":"r1.png","x":NaN}\n', 'manifest_row_invalid'),
        (b'{"reference":"a\xef\xbf\xbd","image":"r1.png"}\n', 'manifest_utf8_invalid'),
    ),
)
def test_malformed_manifest_payload_denies(
    tmp_path: Path, payload: bytes, code: str
) -> None:
    fixture = _fixture(tmp_path)
    report = _point_manifest(fixture, payload)
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        code,
    )


def test_manifest_row_count_and_row_order_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    target = _paths(report)['manifest']
    rows = _manifest_entry(report, target)['rows']
    single = _manifest_bytes([{'reference': 'only one', 'image': 'r1.png'}])
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _point_manifest(fixture, single)
        ),
        'manifest_row_count_mismatch',
    )

    swapped = _manifest_bytes(
        [
            {'reference': 'دوسرا حوالہ', 'image': 'r2.png'},
            {'reference': 'raw reference one ۱', 'image': 'r1.png'},
        ]
    )
    assert rows
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _point_manifest(fixture, swapped)
        ),
        'manifest_row_changed',
    )


def test_manifest_reference_and_image_swaps_deny(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    paths = _paths(fixture['report'])
    target = paths['manifest']

    reference_report = copy.deepcopy(fixture['report'])
    entry = _manifest_entry(reference_report, target)
    changed = _manifest_bytes(
        [
            {'reference': 'changed reference', 'image': 'r1.png'},
            {'reference': 'دوسرا حوالہ', 'image': 'r2.png'},
        ]
    )
    Path(target).write_bytes(changed)
    entry['size'] = len(changed)
    entry['sha256'] = hashlib.sha256(changed).hexdigest()
    entry['rows'][0]['row_sha256'] = hashlib.sha256(
        changed.split(b'\n')[0]
    ).hexdigest()
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(reference_report)
        ),
        'manifest_reference_changed',
    )

    image_report = copy.deepcopy(fixture['report'])
    train_manifest = str(fixture['root'] / 'train' / 'images.jsonl')
    removed = _manifest_entry(image_report, train_manifest)['rows'][0]['image_path']
    image_report['inventory'] = [
        item for item in image_report['inventory'] if item['path'] != removed
    ]
    wrong_split_image = fixture['root'] / 'val' / 'wrong-split.png'
    _write(wrong_split_image, b'wrong-split')
    image_report['inventory'].append(
        {
            'path': str(wrong_split_image),
            'roles': ['manifest_image'],
            'size': len(b'wrong-split'),
            'sha256': hashlib.sha256(b'wrong-split').hexdigest(),
        }
    )
    image_report['inventory'].sort(key=lambda item: item['path'])
    image_entry = _manifest_entry(image_report, train_manifest)
    image_entry['rows'][0]['image_path'] = str(wrong_split_image)
    image_entry['rows'][0]['image_sha256'] = hashlib.sha256(b'wrong-split').hexdigest()
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(image_report)
        ),
        'manifest_image_split_mismatch',
    )

    stale_image_report = copy.deepcopy(fixture['report'])
    _manifest_entry(stale_image_report, target)['rows'][0]['image_sha256'] = '0' * 64
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(stale_image_report)
        ),
        'manifest_image_changed',
    )


def test_bom_label_is_stripped_but_raw_text_is_preserved(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    label = Path(_paths(fixture['report'])['label'])
    raw = '  اُردُو ۱۲۳  '
    label.write_bytes(b'\xef\xbb\xbf' + raw.encode('utf-8'))
    report = _report(
        fixture['artifact_bytes'],
        tmp_path,
        fixture['root'],
        synth_root=fixture['synth_root'],
    )
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    record = next(r for r in context.records if r.kind == 'direct' and r.split == 'train')
    assert record.text == raw
    assert record.text_sha256 == hashlib.sha256(raw.encode('utf-8')).hexdigest()
    assert record.text_sha256 != hashlib.sha256(b'\xef\xbb\xbf' + raw.encode('utf-8')).hexdigest()


def test_valid_replacement_character_in_label_text_is_preserved(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    label = Path(_paths(fixture['report'])['label'])
    raw = 'خراب \ufffd متن'
    label.write_text(raw, encoding='utf-8')
    report = _report(
        fixture['artifact_bytes'],
        tmp_path,
        fixture['root'],
        synth_root=fixture['synth_root'],
    )
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    assert any(record.text == raw for record in context.records)
    assert _parse_wire(_wire(context)) == context


def test_unobserved_image_mutation_is_documented_phase4_scope(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    context = _context(fixture)
    image = Path(_paths(fixture['report'])['image'])
    image.unlink()
    # Phase 3 reads no image bytes: this limitation is explicit and must be
    # closed by a fresh binder report or Phase 4 decode verification.
    assert _context(fixture) == context


# --------------------------------------------------------------------------
# 5. Split selection, ambiguity, deterministic order, fresh rebuilds
# --------------------------------------------------------------------------


def test_mixed_case_split_components_select_the_split(tmp_path: Path) -> None:
    root = _make_dataset_root(tmp_path)
    _write(root / 'renders' / 'case.png', b'case-image')
    _write_manifest(
        root / 'Train' / 'images.jsonl',
        [{'reference': 'case train', 'image': str(root / 'renders' / 'case.png')}],
    )
    artifact = _artifact(tmp_path, root)
    report = _report(artifact, tmp_path, root)
    context = inventory.build_bound_inventory(artifact, report)
    train = [r for r in inventory.records_for_split(context, 'train') if r.kind == 'manifest']
    val = [r for r in inventory.records_for_split(context, 'val') if r.kind == 'manifest']
    assert any(record.text == 'case train' for record in train)
    assert not any(record.text == 'case train' for record in val)


def test_ambiguous_train_val_manifest_path_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    target = fixture['root'] / 'train' / 'val' / 'images.jsonl'
    image = fixture['root'] / 'renders' / 'amb.png'
    _write(image, b'amb')
    payload = _manifest_bytes([{'reference': 'amb', 'image': str(image)}])
    _write(target, payload)

    report = copy.deepcopy(fixture['report'])
    report['inventory'].append(
        {
            'path': str(image),
            'roles': ['manifest_image'],
            'size': 3,
            'sha256': hashlib.sha256(b'amb').hexdigest(),
        }
    )
    report['inventory'].sort(key=lambda item: item['path'])
    report['manifests'].append(
        {
            'path': str(target),
            'size': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(),
            'rows': [
                {
                    'index': 0,
                    'row_sha256': hashlib.sha256(payload.split(b'\n')[0]).hexdigest(),
                    'reference_sha256': hashlib.sha256(b'amb').hexdigest(),
                    'image_path': str(image),
                    'image_sha256': hashlib.sha256(b'amb').hexdigest(),
                }
            ],
        }
    )
    report['manifests'].sort(key=lambda item: item['path'])
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(report)
        ),
        'manifest_split_ambiguous',
    )


def test_manifest_image_with_conflicting_split_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    train_manifest = str(fixture['root'] / 'train' / 'images.jsonl')
    removed = _manifest_entry(report, train_manifest)['rows'][0]['image_path']
    report['inventory'] = [
        item for item in report['inventory'] if item['path'] != removed
    ]
    wrong_split_image = fixture['root'] / 'val' / 'only-val.png'
    _write(wrong_split_image, b'only-val')
    report['inventory'].append(
        {
            'path': str(wrong_split_image),
            'roles': ['manifest_image'],
            'size': len(b'only-val'),
            'sha256': hashlib.sha256(b'only-val').hexdigest(),
        }
    )
    report['inventory'].sort(key=lambda item: item['path'])
    entry = _manifest_entry(report, train_manifest)
    entry['rows'][0]['image_path'] = str(wrong_split_image)
    entry['rows'][0]['image_sha256'] = hashlib.sha256(b'only-val').hexdigest()
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(report)
        ),
        'manifest_image_split_mismatch',
    )


def test_fresh_valid_config_text_and_membership_rebuilds_change_context(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    baseline = _context(fixture)

    config_artifact = _artifact(
        tmp_path, fixture['root'], config=_config(seed=7)
    )
    config_report = _report(
        config_artifact, tmp_path, fixture['root'], synth_root=fixture['synth_root']
    )
    config_context = inventory.build_bound_inventory(config_artifact, config_report)
    assert config_context.context_sha256 != baseline.context_sha256

    label = Path(_paths(fixture['report'])['label'])
    label.write_text('changed label text', encoding='utf-8')
    text_report = _report(
        fixture['artifact_bytes'],
        tmp_path,
        fixture['root'],
        synth_root=fixture['synth_root'],
    )
    text_context = inventory.build_bound_inventory(fixture['artifact_bytes'], text_report)
    assert text_context.context_sha256 != baseline.context_sha256
    assert any(record.text == 'changed label text' for record in text_context.records)

    _write(fixture['root'] / 'train' / 'delta.png', b'delta-image')
    _write(fixture['root'] / 'labels' / 'delta.txt', 'ڈیلٹا')
    membership_report = _report(
        fixture['artifact_bytes'],
        tmp_path,
        fixture['root'],
        synth_root=fixture['synth_root'],
    )
    membership_context = inventory.build_bound_inventory(
        fixture['artifact_bytes'], membership_report
    )
    assert membership_context.context_sha256 != text_context.context_sha256
    assert len(membership_context.files) == len(text_context.files) + 2


def test_records_for_split_rejects_unknown_split(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    for split in ('test', '', None):
        with pytest.raises(inventory.InventoryError) as caught:
            inventory.records_for_split(context, split)
        assert caught.value.reason_code == 'split_invalid'


# --------------------------------------------------------------------------
# 6. Context tampering, canonical parser, and full-validation helpers
# --------------------------------------------------------------------------


def _find_record(wire: dict[str, Any], kind: str) -> dict[str, Any]:
    return next(record for record in wire['records'] if record['kind'] == kind)


def test_stored_digest_and_membership_tampering_is_rejected(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    wire = json.loads(_wire(context))
    digest = wire['context_sha256']
    for key in (
        'effective_config_sha256',
        'binding_report_sha256',
        'runtime_spec_sha256',
        'inventory_sha256',
        'manifest_sha256',
        'context_sha256',
    ):
        tampered = copy.deepcopy(wire)
        tampered[key] = '0' * 64
        _assert_parse_denied(tampered)
    tampered = copy.deepcopy(wire)
    tampered['files'][0]['size'] += 1
    _assert_parse_denied(tampered)
    tampered = copy.deepcopy(wire)
    tampered['files'][0]['sha256'] = '0' * 64
    _assert_parse_denied(tampered)
    tampered = copy.deepcopy(wire)
    tampered['records'][0]['record_sha256'] = '0' * 64
    _assert_parse_denied(tampered)
    assert _recompute_wire_digest(wire) == digest


def test_every_source_file_and_record_field_is_bound_by_context_digest(
    tmp_path: Path,
) -> None:
    context = _context(_fixture(tmp_path))
    wire = json.loads(_wire(context))
    baseline = wire['context_sha256']

    def set_path(value: dict[str, Any], field: str) -> None:
        value[field] = value[field] + 'x'

    mutations: list[tuple[str, Any]] = [
        ('file.path', lambda w: set_path(w['files'][0], 'path')),
        ('file.size', lambda w: w['files'][0].__setitem__('size', 999)),
        ('file.sha256', lambda w: w['files'][0].__setitem__('sha256', '0' * 64)),
        ('file.roles', lambda w: w['files'][0].__setitem__('roles', ['manifest'])),
        ('config_source', lambda w: _mutate_b64(w, 'effective_config_b64')),
        ('report_source', lambda w: _mutate_b64(w, 'binding_report_b64')),
    ]
    for name, mutate in (
        ('kind', lambda r: r.__setitem__('kind', 'manifest')),
        ('dataset', lambda r: r.__setitem__('dataset', 'elsewhere')),
        ('split', lambda r: r.__setitem__('split', 'val')),
        ('image.path', lambda r: r['image'].__setitem__('path', r['image']['path'] + 'x')),
        ('image.size', lambda r: r['image'].__setitem__('size', 999)),
        ('image.sha256', lambda r: r['image'].__setitem__('sha256', '0' * 64)),
        ('image.roles', lambda r: r['image'].__setitem__('roles', ['manifest_image'])),
        ('text', lambda r: r.__setitem__('text', r['text'] + 'x')),
        ('text_sha256', lambda r: r.__setitem__('text_sha256', '0' * 64)),
        ('record_sha256', lambda r: r.__setitem__('record_sha256', '0' * 64)),
    ):
        mutations.append(
            (
                'direct.' + name,
                lambda w, mutate=mutate: mutate(_find_record(w, 'direct')),
            )
        )
    for name, mutate in (
        ('kind', lambda r: r.__setitem__('kind', 'direct')),
        ('dataset', lambda r: r.__setitem__('dataset', 'x')),
        ('split', lambda r: r.__setitem__('split', 'val')),
        ('image.path', lambda r: r['image'].__setitem__('path', r['image']['path'] + 'x')),
        ('image.size', lambda r: r['image'].__setitem__('size', 999)),
        ('image.sha256', lambda r: r['image'].__setitem__('sha256', '0' * 64)),
        ('image.roles', lambda r: r['image'].__setitem__('roles', ['train_image'])),
        ('text', lambda r: r.__setitem__('text', r['text'] + 'x')),
        ('text_sha256', lambda r: r.__setitem__('text_sha256', '0' * 64)),
        ('label', lambda r: r.__setitem__('label', copy.deepcopy(r['image']))),
        ('manifest.path', lambda r: r['manifest'].__setitem__('path', r['manifest']['path'] + 'x')),
        ('manifest.size', lambda r: r['manifest'].__setitem__('size', 999)),
        ('manifest.sha256', lambda r: r['manifest'].__setitem__('sha256', '0' * 64)),
        ('manifest.roles', lambda r: r['manifest'].__setitem__('roles', ['manifest_image'])),
        ('row_index', lambda r: r.__setitem__('row_index', r['row_index'] + 1)),
        ('row_sha256', lambda r: r.__setitem__('row_sha256', '0' * 64)),
        ('reference_sha256', lambda r: r.__setitem__('reference_sha256', '0' * 64)),
        ('record_sha256', lambda r: r.__setitem__('record_sha256', '0' * 64)),
    ):
        mutations.append(
            (
                'manifest.' + name,
                lambda w, mutate=mutate: mutate(_find_record(w, 'manifest')),
            )
        )

    for name, mutate in mutations:
        tampered = copy.deepcopy(wire)
        mutate(tampered)
        assert _recompute_wire_digest(tampered) != baseline, name
        with pytest.raises(inventory.InventoryError):
            inventory.parse_bound_inventory(binding._canonical_bytes(tampered))


def _mutate_b64(wire: dict[str, Any], key: str) -> None:
    payload = bytearray(base64.b64decode(wire[key]))
    payload[0] = 0 if payload[0] else 1
    wire[key] = base64.b64encode(bytes(payload)).decode('ascii')


def _assert_parse_denied(wire: dict[str, Any]) -> None:
    with pytest.raises(inventory.InventoryError):
        inventory.parse_bound_inventory(binding._canonical_bytes(wire))


def test_context_parser_rejects_noncanonical_duplicate_and_trailing_bytes(
    tmp_path: Path,
) -> None:
    wire = _wire(_context(_fixture(tmp_path)))
    _assert_error(lambda: inventory.parse_bound_inventory(wire + b'\n'), 'context_noncanonical')
    pretty = json.dumps(json.loads(wire), indent=2, ensure_ascii=False).encode('utf-8')
    _assert_error(lambda: inventory.parse_bound_inventory(pretty), 'context_noncanonical')
    duplicated = wire.replace(
        b'{', b'{"context_sha256":"' + b'0' * 64 + b'",', 1
    )
    _assert_error(
        lambda: inventory.parse_bound_inventory(duplicated), 'context_duplicate_key'
    )
    nonfinite = wire.replace(b'{', b'{"x":NaN,', 1)
    _assert_error(
        lambda: inventory.parse_bound_inventory(nonfinite), 'context_nonfinite'
    )
    _assert_error(
        lambda: inventory.parse_bound_inventory(b'{"x":1}y'), 'context_json_invalid'
    )
    _assert_error(
        lambda: inventory.parse_bound_inventory(b'{}'), 'context_fields_invalid'
    )
    _assert_error(
        lambda: inventory.parse_bound_inventory('not-bytes'),
        'context_bytes_invalid',
    )
    tampered = json.loads(wire)
    tampered['schema_version'] = 'other'
    _assert_error(
        lambda: inventory.parse_bound_inventory(binding._canonical_bytes(tampered)),
        'context_schema_invalid',
    )
    tampered = json.loads(wire)
    tampered['effective_config_b64'] = '***'
    _assert_error(
        lambda: inventory.parse_bound_inventory(binding._canonical_bytes(tampered)),
        'context_source_invalid',
    )
    tampered = json.loads(wire)
    tampered['extra'] = True
    _assert_error(
        lambda: inventory.parse_bound_inventory(binding._canonical_bytes(tampered)),
        'context_fields_invalid',
    )


def test_canonical_and_records_helpers_fully_validate(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    tampered_record = dataclasses.replace(context.records[0], text=context.records[0].text + 'x')
    tampered = dataclasses.replace(context, records=(tampered_record, *context.records[1:]))
    _assert_error(lambda: inventory.canonical_context_bytes(tampered), 'record_text_digest_mismatch')
    _assert_error(lambda: inventory.records_for_split(tampered, 'train'), 'record_text_digest_mismatch')
    tampered_files = dataclasses.replace(context, files=context.files[:-1])
    _assert_error(
        lambda: inventory.canonical_context_bytes(tampered_files),
        'context_membership_mismatch',
    )
    tampered_source = dataclasses.replace(context, effective_config_bytes=b'{}')
    _assert_error(
        lambda: inventory.canonical_context_bytes(tampered_source),
        'effective_config_invalid',
    )


def test_context_base64_is_canonical_standard_base64(tmp_path: Path) -> None:
    wire = json.loads(_wire(_context(_fixture(tmp_path))))
    for key in ('effective_config_b64', 'binding_report_b64'):
        payload = base64.b64decode(wire[key], validate=True)
        assert base64.b64encode(payload).decode('ascii') == wire[key]


# --------------------------------------------------------------------------
# 7. Fresh import boundary, no FD, pickle/spawn by value
# --------------------------------------------------------------------------


def test_module_imports_no_qalam_ocr_heavy_dependency_or_environment(tmp_path: Path) -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding='utf-8'))
    imported: set[str] = set()
    attributes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split('.')[0])
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == 'os':
                attributes.add(node.attr)
    forbidden = {
        'qalam_ocr',
        'numpy',
        'PIL',
        'torch',
        'transformers',
        'peft',
        'trl',
        'cryptography',
        'datasets',
    }
    assert imported.isdisjoint(forbidden)
    assert not ({'environ', 'getenv', 'putenv', 'getcwd'} & attributes)


def test_fresh_minus_s_import_blocks_heavy_modules() -> None:
    script = '''
import sys

BLOCKED = {
    "qalam_ocr", "numpy", "PIL", "torch", "transformers",
    "peft", "trl", "cryptography", "datasets",
}

class BlockHeavy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ImportError("blocked heavy import: " + fullname)
        return None

sys.meta_path.insert(0, BlockHeavy())
import qalam_train_guard

assert "qalam_train_guard.inventory" not in sys.modules
assert "qalam_train_guard.binding" not in sys.modules
assert not any(name in sys.modules for name in BLOCKED)

import qalam_train_guard.inventory as inventory

assert callable(inventory.build_bound_inventory)
assert callable(inventory.parse_bound_inventory)
assert inventory.BoundFile.__slots__ == ("path", "size", "sha256", "roles")
assert "qalam_train_guard.binding" in sys.modules
assert not any(name in sys.modules for name in BLOCKED)
print("fresh-s-ok")
'''
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    env['PYTHONNOUSERSITE'] = '1'
    completed = subprocess.run(
        [sys.executable, '-S', '-c', script],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == 'fresh-s-ok'


def _spawn_roundtrip(payload: bytes, queue: Any) -> None:
    try:
        context = pickle.loads(payload)
        restored = inventory.parse_bound_inventory(
            inventory.canonical_context_bytes(context)
        )
        queue.put(restored == context)
    except Exception as error:  # pragma: no cover - reported to the parent
        queue.put(('error', repr(error)))


def test_spawn_process_unpickles_and_revalidates_by_value(tmp_path: Path) -> None:
    context = _context(_fixture(tmp_path))
    payload = pickle.dumps(context)
    scheduler = multiprocessing.get_context('spawn')
    queue = scheduler.Queue()
    process = scheduler.Process(target=_spawn_roundtrip, args=(payload, queue))
    process.start()
    process.join(timeout=30)
    assert process.exitcode == 0
    assert queue.get(timeout=5) is True
    assert not any(
        isinstance(getattr(context, field.name), int) and field.name.startswith('fd')
        for field in dataclasses.fields(context)
    )
    for value in (context, context.files[0], context.records[0]):
        assert not hasattr(value, 'fileno')
        assert not hasattr(value, '__dict__')


# --------------------------------------------------------------------------
# 8. Sanitized InventoryError reason codes
# --------------------------------------------------------------------------


def test_inventory_error_is_value_error_with_stable_sanitized_code(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    secret = 'super-secret-path-value'
    report = copy.deepcopy(fixture['report'])
    _entry(report, _paths(report)['image'])['path'] = f'/tmp/{secret}/locked/image.png'
    error = _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'inventory_entry_invalid_locked',
    )
    assert isinstance(error, ValueError)
    assert secret not in repr(error)
    assert '/tmp/' not in str(error)
    assert error.__cause__ is None
    assert error.__suppress_context__ is False

    malformed = ('{"' + secret + '":').encode('utf-8')
    error = _assert_error(
        lambda: inventory.parse_bound_inventory(malformed), 'context_json_invalid'
    )
    assert secret not in repr(error)
    assert error.__cause__ is None


def test_all_public_failures_use_lowercase_reason_code_namespace(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    cases = [
        lambda: inventory.build_bound_inventory(b'{}', fixture['report']),
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], {}),
        lambda: inventory.parse_bound_inventory(b''),
        lambda: inventory.parse_bound_inventory(b'[]'),
        lambda: inventory.records_for_split(_context(fixture), 'test'),
    ]
    for call in cases:
        with pytest.raises(inventory.InventoryError) as caught:
            call()
        code = caught.value.reason_code
        assert code == code.lower()
        assert code.replace('_', '').isalnum()
        assert str(caught.value) == code


def test_non_json_report_values_and_membership_overlap_deny(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    report = copy.deepcopy(fixture['report'])
    report['initializer'] = object()
    error = _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'report_invalid',
    )
    assert 'object' not in repr(error)

    report = copy.deepcopy(fixture['report'])
    report['preflight'] = {'value': float('nan')}
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'report_invalid',
    )

    report = copy.deepcopy(fixture['report'])
    report['manifests'][0]['path'] = report['inventory'][0]['path']
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(report)
        ),
        'manifest_entry_invalid',
    )


def test_declared_synth_root_order_need_not_match_sorted_artifact(tmp_path: Path) -> None:
    root = _make_dataset_root(tmp_path)
    first = tmp_path / 'a-synth'
    second = tmp_path / 'b-synth'
    for directory, name in ((first, 'a.png'), (second, 'b.png')):
        _write(directory / 'renders' / name, name.encode())
        _write_manifest(
            directory / 'renders' / 'images.jsonl',
            [{'reference': directory.name, 'image': name}],
        )
    artifact = _artifact(tmp_path, root, synth_roots=(first, second))
    artifact_doc = effective.parse_effective_config(artifact)
    declared = os.pathsep.join((str(second), str(first)))
    report = binding.bind_training_inputs(
        binding._canonical_bytes(artifact_doc['config']),
        data_root=str(root),
        synth_root=declared,
        environ={'QALAM_SYNTH_ROOT': declared},
        initializer=_initializer(artifact_doc['config']),
        stage='sft',
    )
    assert report['decision'] == 'match', report['reason_codes']
    assert report['synth_roots']['declared'] == declared
    assert report['synth_roots']['roots'] == [str(first), str(second)]
    context = inventory.build_bound_inventory(artifact, report)
    assert _parse_wire(_wire(context)) == context


def test_same_split_direct_and_manifest_image_roles_roundtrip(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    root = fixture['root']
    manifest = root / 'renders' / 'images.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    rows.append({'reference': 'same split overlap', 'image': str(root / 'train' / 'alpha.png')})
    _write_manifest(manifest, rows)
    report = _report(fixture['artifact_bytes'], tmp_path, root)
    image = _entry(report, str(root / 'train' / 'alpha.png'))
    assert image['roles'] == ['manifest_image', 'train_image']

    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    overlapping = [
        record for record in context.records if record.image.path == str(root / 'train' / 'alpha.png')
    ]
    assert [(record.kind, record.split) for record in overlapping] == [
        ('direct', 'train'),
        ('manifest', 'train'),
    ]
    assert _parse_wire(_wire(context)) == context


def test_cross_split_direct_and_manifest_image_reuse_denies(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    root = fixture['root']
    _write_manifest(
        root / 'val' / 'images.jsonl',
        [{'reference': 'cross split', 'image': str(root / 'train' / 'alpha.png')}],
    )
    report = _report(fixture['artifact_bytes'], tmp_path, root)
    assert report['decision'] == 'match'
    _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], report),
        'manifest_image_split_mismatch',
    )


def test_triple_slash_declared_synth_root_is_normalized(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, synth=True)
    artifact_doc = effective.parse_effective_config(fixture['artifact_bytes'])
    declared = '///' + str(fixture['synth_root']).lstrip('/')
    report = binding.bind_training_inputs(
        binding._canonical_bytes(artifact_doc['config']),
        data_root=str(fixture['root']),
        synth_root=declared,
        environ={'QALAM_SYNTH_ROOT': declared},
        initializer=_initializer(artifact_doc['config']),
        stage='sft',
    )
    assert report['decision'] == 'match', report['reason_codes']
    assert report['synth_roots']['declared'] == declared
    assert report['synth_roots']['roots'] == [str(fixture['synth_root'])]
    context = inventory.build_bound_inventory(fixture['artifact_bytes'], report)
    assert _parse_wire(_wire(context)) == context


def test_null_declared_synth_root_requires_empty_roots(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, synth=True)
    report = copy.deepcopy(fixture['report'])
    report['synth_roots']['declared'] = None
    _assert_error(
        lambda: inventory.build_bound_inventory(
            fixture['artifact_bytes'], _resign(report)
        ),
        'report_synth_roots_invalid',
    )


def test_cyclic_and_deep_reports_fail_with_sanitized_inventory_error(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    cyclic = copy.deepcopy(fixture['report'])
    cyclic['self'] = cyclic
    error = _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], cyclic),
        'report_invalid',
    )
    assert error.__cause__ is None

    deep = copy.deepcopy(fixture['report'])
    nested: list[object] = []
    for _ in range(70):
        nested = [nested]
    deep['local_base'] = nested
    error = _assert_error(
        lambda: inventory.build_bound_inventory(fixture['artifact_bytes'], deep),
        'report_invalid',
    )
    assert error.__cause__ is None
