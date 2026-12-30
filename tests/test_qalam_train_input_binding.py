'''Focused synthetic tests for the standalone training-input binding validator.'''

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import types
import typing
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'qalam_train_input_binding.py'
SOURCE = ROOT / 'src' / 'qalam_train_guard' / 'binding.py'
PACKAGE_INIT = ROOT / 'src' / 'qalam_train_guard' / '__init__.py'
PREFLIGHT = ROOT / 'scripts' / 'qalam_clean_room_preflight.py'


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The canonical validator is the independent qalam_train_guard package core: the
# standalone script is a compatibility shim that delegates to it.  Targeting the
# core here keeps every private-helper and monkeypatch assertion pointed at the
# code that executes; the shim boundary tests at the end of this file prove the
# script surface delegates to this exact module without executing qalam_ocr.
binding = importlib.import_module('qalam_train_guard.binding')


def _config() -> dict[str, Any]:
    return {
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


def _config_bytes(config: dict[str, Any] | None = None) -> bytes:
    value = _config() if config is None else config
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode('utf-8')


def _initializer(**overrides: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        'model_id': _config()['model_id'],
        'revision': 'a' * 40,
        'sha256': 'b' * 64,
    }
    value.update(overrides)
    return value


def _preflight(**overrides: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        'schema_version': 'qalam-clean-room-preflight/1',
        'decision': 'allow',
        'training_allowed': True,
        'reason_codes': [],
        'registry_sha256': '1' * 64,
        'run_card_sha256': '2' * 64,
        'asset_sha256': {'initializer-asset': 'b' * 64},
    }
    value.update(overrides)
    return value


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + chr(10) for row in rows),
        encoding='utf-8',
    )


def _make_fixture(tmp_path: Path, base: Path | None = None) -> dict[str, Any]:
    parent = tmp_path if base is None else base
    root = parent / 'dataset'
    (root / 'labels').mkdir(parents=True, exist_ok=True)
    (root / 'train').mkdir(exist_ok=True)
    (root / 'val').mkdir(exist_ok=True)
    (root / 'train' / 'alpha.png').write_bytes(b'alpha-image-bytes')
    (root / 'train' / 'beta.jpg').write_bytes(b'beta-image-bytes')
    (root / 'val' / 'gamma.png').write_bytes(b'gamma-image-bytes')
    (root / 'labels' / 'alpha.txt').write_bytes('الفا'.encode())
    (root / 'labels' / 'beta.txt').write_bytes('بیٹا'.encode())
    (root / 'labels' / 'gamma.txt').write_bytes('گاما'.encode())
    renders = root / 'renders'
    renders.mkdir(exist_ok=True)
    (renders / 'render-1.png').write_bytes(b'render-one-bytes')
    _write_manifest(
        renders / 'images.jsonl',
        [{'reference': 'synthetic reference alpha', 'image': 'render-1.png'}],
    )
    fixture = {
        'root': root,
        'renders': renders,
        'manifest': renders / 'images.jsonl',
        'config': _config(),
    }
    fixture['args'] = {
        'config_bytes': _config_bytes(fixture['config']),
        'data_root': str(root),
        'synth_root': None,
        'environ': {},
        'preflight_result': None,
        'initializer': _initializer(),
        'initializer_asset_id': None,
        'expected': None,
        'stage': 'sft',
    }
    return fixture


def _call(fixture: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    args = dict(fixture['args'])
    args.update(overrides)
    return binding.bind_training_inputs(**args)


def _walk_report(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            assert key.casefold() != 'training_allowed', 'authorization key leaked into report'
            _walk_report(item)
    elif isinstance(value, list):
        for item in value:
            _walk_report(item)


def _assert_match(result: dict[str, Any]) -> None:
    assert result['decision'] == 'match', result['reason_codes']
    assert result['reason_codes'] == []
    _walk_report(result)


def _assert_denied(result: dict[str, Any], *codes: str) -> None:
    assert result['decision'] == 'deny'
    for code in codes:
        assert code in result['reason_codes'], result['reason_codes']
    assert all(code == code.lower() for code in result['reason_codes'])
    _walk_report(result)


def _spy_open(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    real = os.open

    def spy(path: object, flags: int, *args: object, **kwargs: object) -> int:
        opened.append(os.fspath(path))
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(binding.os, 'open', spy)
    return opened


def _spy_lstat(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = os.lstat

    def spy(path: object) -> os.stat_result:
        seen.append(os.fspath(path))
        return real(path)

    monkeypatch.setattr(binding.os, 'lstat', spy)
    return seen


def _spy_listdir(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = os.listdir

    def spy(path: object = '.') -> list[str]:
        seen.append(os.fspath(path))
        return real(path)

    monkeypatch.setattr(binding.os, 'listdir', spy)
    return seen


def _paths(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry['path']: entry for entry in result['inventory']}


def test_locked_token_sets_match_existing_preflight() -> None:
    preflight = _load_module('qalam_clean_room_preflight_parity', PREFLIGHT)
    assert binding._LOCKED_COLLECTIONS == preflight._LOCKED_COLLECTIONS
    assert binding._LOCKED_PATH_COMPONENTS == preflight._LOCKED_PATH_COMPONENTS
    assert binding._STATIC_DENYLIST == preflight._STATIC_DENYLIST
    assert binding._BYPASS_ENV == preflight._BYPASS_ENV


def test_valid_synthetic_inputs_match_with_stable_schema(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    first = _call(fixture)
    second = _call(fixture)
    _assert_match(first)
    assert first == second
    expected_fields = {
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
    assert set(first) == expected_fields
    assert binding._STABLE_REPORT_KEYS == expected_fields
    assert first['schema_version'] == 'qalam-train-input-binding/1'
    assert first['stage'] == 'sft'
    assert first['config_sha256'] == binding._sha256_bytes(fixture['args']['config_bytes'])
    assert first['effective_config_sha256'] == binding._sha256_canonical(fixture['config'])
    assert first['config'] == fixture['config']
    assert first['data_root'] == str(fixture['root'].resolve())
    assert first['synth_roots'] == {'declared': None, 'roots': []}
    assert first['initializer_verification'] == 'declared_only'
    assert first['preflight'] is None
    stable = {
        key: value
        for key, value in first.items()
        if key not in {'decision', 'reason_codes', 'binding_sha256'}
    }
    assert first['binding_sha256'] == binding._sha256_canonical(stable)
    assert first['inventory_sha256'] == binding._sha256_canonical(first['inventory'])
    assert first['manifest_sha256'] == binding._sha256_canonical(first['manifests'])
    assert first['resume_sha256'] == binding._sha256_canonical(first['resume'])
    paths = _paths(first)
    assert paths[str(fixture['root'] / 'train' / 'alpha.png')]['roles'] == ['train_image']
    assert paths[str(fixture['root'] / 'labels' / 'alpha.txt')]['roles'] == ['train_label']
    assert paths[str(fixture['root'] / 'val' / 'gamma.png')]['roles'] == ['val_image']
    assert paths[str(fixture['renders'] / 'render-1.png')]['roles'] == ['manifest_image']
    assert len(first['manifests']) == 1
    row = first['manifests'][0]['rows'][0]
    assert row['index'] == 0
    assert row['image_sha256'] == paths[str(fixture['renders'] / 'render-1.png')]['sha256']
    assert 'synthetic reference alpha' not in json.dumps(first, ensure_ascii=False)


def test_config_mirror_round_trips_with_train_config(tmp_path: Path) -> None:
    from qalam_ocr.train.config import TrainConfig

    fixture = _make_fixture(tmp_path)
    config = fixture['config']
    assert TrainConfig.from_dict(config).to_dict() == config
    result = _call(fixture)
    _assert_match(result)
    assert TrainConfig.from_dict(result['config']).to_dict() == result['config']
    assert result['config'] == config


_CONFIG_FIELD_CATEGORIES = {
    'model_id': 'str',
    'output_dir': 'str',
    'epochs': 'float',
    'max_steps': 'int',
    'lr': 'float',
    'batch_size': 'int',
    'grad_accum': 'int',
    'lora_r': 'int',
    'lora_alpha': 'int',
    'lora_dropout': 'float',
    'lora_scope': 'str',
    'grad_clip': 'float',
    'projector_lr': 'float',
    'synthetic_ratio': 'float',
    'lora_r_llm': 'int|None',
    'lora_r_vision': 'int|None',
    'self_train_round': 'int',
    'max_seq_len': 'int',
    'bf16': 'bool',
    'precision': 'str',
    'gradient_checkpointing': 'bool',
    'seed': 'int',
    'resume_from': 'str|None',
    'resume_state': 'str|None',
    'total_steps': 'int',
    'limit': 'int|None',
    'max_chars': 'int|None',
    'real_repeat': 'int',
    'augment': 'bool',
    'scan_augment': 'bool',
    'freeze_vision': 'bool',
    'loop': 'str',
    'warmup_steps': 'int',
    'save_steps': 'int',
    'log_steps': 'int',
    'num_workers': 'int',
    'scaler_init_scale': 'float',
}


def _resolved_category(annotation: object) -> str:
    if annotation is bool:
        return 'bool'
    if annotation is int:
        return 'int'
    if annotation is float:
        return 'float'
    if annotation is str:
        return 'str'
    for base in (int, str):
        if annotation == base | None:
            return base.__name__ + '|None'
    raise AssertionError(f'non-mirrored TrainConfig field type: {annotation!r}')


def test_train_config_live_fields_types_and_defaults_match_mirror() -> None:
    from qalam_ocr.train.config import TrainConfig

    live_fields = dataclasses.fields(TrainConfig)
    live_names = tuple(field.name for field in live_fields)
    expected_names = tuple(_CONFIG_FIELD_CATEGORIES)
    assert len(live_names) == len(binding._CONFIG_FIELDS) == len(expected_names)
    assert live_names == binding._CONFIG_FIELDS
    assert live_names == expected_names

    hints = typing.get_type_hints(TrainConfig)
    assert tuple(hints) == live_names
    resolved = {name: _resolved_category(hints[name]) for name in live_names}
    assert resolved == _CONFIG_FIELD_CATEGORIES

    live_defaults = {field.name: field.default for field in live_fields}
    assert live_defaults == _config()
    assert TrainConfig().to_dict() == _config()


def test_config_raw_and_effective_flips_change_binding(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    _assert_match(base)
    padded = _call(fixture, config_bytes=fixture['args']['config_bytes'] + b' ')
    _assert_match(padded)
    assert padded['config_sha256'] != base['config_sha256']
    assert padded['effective_config_sha256'] == base['effective_config_sha256']
    assert padded['binding_sha256'] != base['binding_sha256']
    changed_config = _config()
    changed_config['seed'] = 43
    changed = _call(fixture, config_bytes=_config_bytes(changed_config))
    _assert_match(changed)
    assert changed['config_sha256'] != base['config_sha256']
    assert changed['effective_config_sha256'] != base['effective_config_sha256']
    assert changed['binding_sha256'] != base['binding_sha256']


def test_import_is_standard_library_only(tmp_path: Path) -> None:
    code = (
        'import importlib.util, sys; '
        'spec = importlib.util.spec_from_file_location("b", sys.argv[1]); '
        'module = importlib.util.module_from_spec(spec); '
        'spec.loader.exec_module(module); '
        'blocked = {"torch", "qalam_ocr", "transformers", "PIL", "peft", "datasets", '
        '"trl", "cryptography"}; '
        'bad = [name for name in sys.modules if name.split(".")[0] in blocked]; '
        'print(",".join(bad))'
    )
    process = subprocess.run(
        [sys.executable, '-S', '-c', code, str(SOURCE)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == ''
    source = SOURCE.read_text(encoding='utf-8')
    assert 'import qalam_ocr' not in source
    assert 'from qalam_ocr' not in source
    assert 'torch.load' not in source


CONFIG_REJECTIONS = (
    ('unknown_field', {'unexpected': 1}, 'config_fields_invalid'),
    ('epochs_zero', {'epochs': 0.0}, 'config_value_invalid'),
    ('epochs_bool', {'epochs': True}, 'config_type_invalid'),
    ('lr_negative', {'lr': -0.1}, 'config_value_invalid'),
    ('grad_clip_zero', {'grad_clip': 0.0}, 'config_value_invalid'),
    ('projector_negative', {'projector_lr': -0.1}, 'config_value_invalid'),
    ('ratio_one', {'synthetic_ratio': 1.0}, 'config_value_invalid'),
    ('dropout_one', {'lora_dropout': 1.0}, 'config_value_invalid'),
    ('scaler_zero', {'scaler_init_scale': 0.0}, 'config_value_invalid'),
    ('max_steps_low', {'max_steps': -2}, 'config_value_invalid'),
    ('total_steps_low', {'total_steps': -1}, 'config_value_invalid'),
    ('batch_zero', {'batch_size': 0}, 'config_value_invalid'),
    ('batch_float', {'batch_size': 1.5}, 'config_type_invalid'),
    ('batch_bool', {'batch_size': True}, 'config_type_invalid'),
    ('grad_zero', {'grad_accum': 0}, 'config_value_invalid'),
    ('rank_zero', {'lora_r': 0}, 'config_value_invalid'),
    ('alpha_zero', {'lora_alpha': 0}, 'config_value_invalid'),
    ('llm_rank_bool', {'lora_r_llm': True}, 'config_type_invalid'),
    ('vision_rank_zero', {'lora_r_vision': 0}, 'config_value_invalid'),
    ('round_zero', {'self_train_round': 0}, 'config_value_invalid'),
    ('seq_short', {'max_seq_len': 15}, 'config_value_invalid'),
    ('bf16_int', {'bf16': 1}, 'config_type_invalid'),
    ('scan_augment_int', {'scan_augment': 0}, 'config_type_invalid'),
    ('seed_bool', {'seed': True}, 'config_type_invalid'),
    ('resume_empty', {'resume_from': ''}, 'config_type_invalid'),
    ('limit_zero', {'limit': 0}, 'config_value_invalid'),
    ('max_chars_zero', {'max_chars': 0}, 'config_value_invalid'),
    ('repeat_zero', {'real_repeat': 0}, 'config_value_invalid'),
    ('loop_other', {'loop': 'other'}, 'config_value_invalid'),
    ('scope_other', {'lora_scope': 'other'}, 'config_value_invalid'),
    ('precision_other', {'precision': 'fp8'}, 'config_value_invalid'),
    ('warmup_negative', {'warmup_steps': -1}, 'config_value_invalid'),
    ('save_zero', {'save_steps': 0}, 'config_value_invalid'),
    ('log_zero', {'log_steps': 0}, 'config_value_invalid'),
    ('workers_negative', {'num_workers': -1}, 'config_value_invalid'),
    ('model_blank', {'model_id': '   '}, 'config_type_invalid'),
    ('output_blank', {'output_dir': ''}, 'config_type_invalid'),
    ('output_traversal', {'output_dir': 'runs/../escape'}, 'config_path_unsafe'),
    ('model_forbidden', {'model_id': 'org/utrset'}, 'config_path_locked'),
)


@pytest.mark.parametrize(('case', 'overrides', 'code'), CONFIG_REJECTIONS, ids=[c[0] for c in CONFIG_REJECTIONS])
def test_invalid_config_values_deny_before_any_data_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    overrides: dict[str, Any],
    code: str,
) -> None:
    fixture = _make_fixture(tmp_path)
    config = _config()
    config.update(overrides)
    opened = _spy_open(monkeypatch)
    result = _call(fixture, config_bytes=_config_bytes(config))
    _assert_denied(result, code)
    root = str(fixture['root'])
    assert not [path for path in opened if path.startswith(root)]


def test_config_path_symlink_component_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    target = tmp_path / 'real-output'
    target.mkdir()
    link = tmp_path / 'output-link'
    link.symlink_to(target, target_is_directory=True)
    config = _config()
    config['output_dir'] = str(link / 'nested' / 'run')
    result = _call(fixture, config_bytes=_config_bytes(config))
    _assert_denied(result, 'config_path_symlink')
    assert result['decision'] == 'deny'


def test_missing_config_field_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config = _config()
    del config['seed']
    result = _call(fixture, config_bytes=_config_bytes(config))
    _assert_denied(result, 'config_fields_invalid')


def test_duplicate_config_key_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = _config_bytes().decode('utf-8')
    payload = payload.replace('"seed": 42', '"seed": 42, "seed": 43', 1)
    result = _call(fixture, config_bytes=payload.encode('utf-8'))
    _assert_denied(result, 'config_duplicate_key')


@pytest.mark.parametrize('constant', ['NaN', 'Infinity', '-Infinity', '1e999'], ids=['nan', 'inf', 'neg_inf', 'huge'])
def test_nonfinite_config_value_denies(tmp_path: Path, constant: str) -> None:
    fixture = _make_fixture(tmp_path)
    payload = _config_bytes().decode('utf-8')
    payload = payload.replace('"seed": 42', '"seed": ' + constant, 1)
    result = _call(fixture, config_bytes=payload.encode('utf-8'))
    _assert_denied(result, 'config_nonfinite')


def test_invalid_utf8_config_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, config_bytes=b'{' + bytes([0xFF]) + b'}')
    _assert_denied(result, 'config_utf8_invalid')


def test_non_bytes_config_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, config_bytes='not-bytes')
    _assert_denied(result, 'config_bytes_invalid')


def test_escaped_surrogate_config_denies_and_preserves_raw_hash(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    escaped = 'Qwen' + chr(92) + 'ud800'
    payload = _config_bytes().decode('utf-8').replace(
        '"model_id": "Qwen/Qwen3.5-2B"',
        '"model_id": "' + escaped + '"',
    )
    raw = payload.encode('utf-8')
    result = _call(fixture, config_bytes=raw)
    _assert_denied(result, 'config_text_invalid')
    assert result['config_sha256'] == binding._sha256_bytes(raw)
    assert result['config'] == {}
    assert result['stage'] == 'sft'
    serialized = json.dumps(result, ensure_ascii=True)
    assert 'ud800' not in serialized.lower()
    binding._canonical_bytes(result)


def test_escaped_surrogate_config_key_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    escaped = 'se' + chr(92) + 'ud800ed'
    payload = _config_bytes().decode('utf-8').replace('"seed"', '"' + escaped + '"', 1)
    raw = payload.encode('utf-8')
    result = _call(fixture, config_bytes=raw)
    _assert_denied(result, 'config_text_invalid')
    assert result['config_sha256'] == binding._sha256_bytes(raw)
    serialized = json.dumps(result, ensure_ascii=True)
    assert 'ud800' not in serialized.lower()
    binding._canonical_bytes(result)


def test_internal_fallback_preserves_config_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError('SENSITIVE-INTERNAL-TEXT')

    monkeypatch.setattr(binding, '_validate_initializer', _boom)
    result = _call(fixture)
    _assert_denied(result, 'internal_error')
    assert result['config_sha256'] == binding._sha256_bytes(fixture['args']['config_bytes'])
    assert result['stage'] == 'sft'
    assert result['initializer_verification'] == 'declared_only'
    assert 'SENSITIVE' not in json.dumps(result, ensure_ascii=True)
    binding._canonical_bytes(result)


def test_inventory_tracks_additions_removals_and_label_flips(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    _assert_match(base)
    root = fixture['root']
    (root / 'train' / 'delta.png').write_bytes(b'delta-image-bytes')
    (root / 'labels' / 'delta.txt').write_bytes(b'delta-label-bytes')
    added = _call(fixture)
    _assert_match(added)
    assert added['inventory_sha256'] != base['inventory_sha256']
    assert added['binding_sha256'] != base['binding_sha256']
    assert str(root / 'train' / 'delta.png') in _paths(added)
    (root / 'labels' / 'delta.txt').write_bytes(b'delta-label-flipped')
    flipped = _call(fixture)
    _assert_match(flipped)
    assert flipped['inventory_sha256'] != added['inventory_sha256']
    (root / 'train' / 'delta.png').unlink()
    removed = _call(fixture)
    _assert_match(removed)
    assert str(root / 'train' / 'delta.png') not in _paths(removed)
    assert str(root / 'labels' / 'delta.txt') in _paths(removed)
    alpha = root / 'train' / 'alpha.png'
    alpha.write_bytes(b'alpha-image-flipped')
    image_flipped = _call(fixture)
    _assert_match(image_flipped)
    assert (
        _paths(image_flipped)[str(alpha)]['sha256']
        != _paths(removed)[str(alpha)]['sha256']
    )


def test_orphan_label_is_inventoried(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    (fixture['root'] / 'labels' / 'orphan.txt').write_bytes(b'orphan-label-bytes')
    result = _call(fixture)
    _assert_match(result)
    entry = _paths(result)[str(fixture['root'] / 'labels' / 'orphan.txt')]
    assert entry['roles'] == ['orphan_label']
    assert result['inventory_sha256'] != base['inventory_sha256']


def test_empty_train_split_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    for path in (fixture['root'] / 'train').iterdir():
        path.unlink()
    result = _call(fixture)
    _assert_denied(result, 'train_empty')


def test_missing_label_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    (fixture['root'] / 'labels' / 'alpha.txt').unlink()
    result = _call(fixture)
    _assert_denied(result, 'label_missing')


def test_test_subtree_is_never_listed_statted_or_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    test_dir = fixture['root'] / 'test'
    (test_dir / 'train').mkdir(parents=True)
    (test_dir / 'labels').mkdir()
    (test_dir / 'train' / 'hidden.png').write_bytes(b'hidden-image')
    (test_dir / 'labels' / 'hidden.txt').write_bytes(b'hidden-label')
    opened = _spy_open(monkeypatch)
    statted = _spy_lstat(monkeypatch)
    listed = _spy_listdir(monkeypatch)
    result = _call(fixture)
    _assert_match(result)
    for path in [*opened, *statted, *listed]:
        assert not Path(path).is_relative_to(test_dir), path
    assert not [entry for entry in result['inventory'] if str(test_dir) in entry['path']]


def test_container_root_test_dataset_is_ambiguous_and_never_inspected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = tmp_path / 'container'
    fixture = _make_fixture(tmp_path, base=container)
    clean = _call(fixture, data_root=str(container))
    _assert_match(clean)
    test_dataset = container / 'test'
    (test_dataset / 'labels').mkdir(parents=True)
    (test_dataset / 'train').mkdir()
    (test_dataset / 'train' / 'hidden.png').write_bytes(b'hidden-image-bytes')
    (test_dataset / 'labels' / 'hidden.txt').write_bytes(b'hidden-label-bytes')
    opened = _spy_open(monkeypatch)
    statted = _spy_lstat(monkeypatch)
    listed = _spy_listdir(monkeypatch)
    result = _call(fixture, data_root=str(container))
    # data.py::_datasets would treat the labels/train child as a training
    # dataset, so omitting it from the inventory could otherwise yield a match.
    _assert_denied(result, 'data_test_dataset_ambiguous')
    assert result['decision'] == 'deny'
    for path in [*opened, *statted, *listed]:
        assert not Path(path).is_relative_to(test_dataset), path
    assert not [entry for entry in result['inventory'] if str(test_dataset) in entry['path']]
    assert not [entry for entry in result['manifests'] if str(test_dataset) in entry['path']]


def test_manifest_reference_flip_changes_hashes(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    _assert_match(base)
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference beta', 'image': 'render-1.png'}],
    )
    result = _call(fixture)
    _assert_match(result)
    assert result['manifest_sha256'] != base['manifest_sha256']
    assert result['binding_sha256'] != base['binding_sha256']
    assert result['inventory_sha256'] == base['inventory_sha256']


def test_manifest_image_flip_to_missing_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': 'absent.png'}],
    )
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_missing')


@pytest.mark.parametrize(
    ('payload', 'code'),
    [
        (b'{not-json' + chr(10).encode(), 'manifest_json_invalid'),
        (b'{"reference": "a", "reference": "b", "image": "render-1.png"}' + chr(10).encode(), 'manifest_duplicate_key'),
        (b'{"reference": NaN, "image": "render-1.png"}' + chr(10).encode(), 'manifest_nonfinite'),
        (b'{"image": "render-1.png"}' + chr(10).encode(), 'manifest_row_invalid'),
        (b'{"reference": "", "image": "render-1.png"}' + chr(10).encode(), 'manifest_row_invalid'),
        (b'[]' + chr(10).encode(), 'manifest_row_invalid'),
    ],
    ids=['malformed', 'duplicate', 'nonfinite', 'missing-field', 'empty-reference', 'non-object'],
)
def test_bad_manifest_rows_deny(tmp_path: Path, payload: bytes, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    fixture['manifest'].write_bytes(payload)
    result = _call(fixture)
    _assert_denied(result, code)


def test_manifest_direct_forbidden_target_never_probes_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    fallback = fixture['renders'] / 'fallback.png'
    fallback.write_bytes(b'fallback-bytes')
    recorded = str(tmp_path / 'locked' / 'fallback.png')
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': recorded}],
    )
    opened = _spy_open(monkeypatch)
    statted = _spy_lstat(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_locked')
    assert recorded not in opened
    assert str(fallback) not in opened
    assert recorded not in statted
    assert str(tmp_path / 'locked') not in statted
    # The manifest discovery walk lstats every direct child of renders once;
    # a fallback candidate probe would add further lstat calls for this path.
    assert statted.count(str(fallback)) == 1


def test_manifest_direct_outside_target_never_probes_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    external = outside / 'fallback.png'
    external.write_bytes(b'external-bytes')
    fallback = fixture['renders'] / 'fallback.png'
    fallback.write_bytes(b'fallback-bytes')
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': str(external)}],
    )
    opened = _spy_open(monkeypatch)
    statted = _spy_lstat(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_outside')
    assert str(external) not in opened
    assert str(fallback) not in opened
    assert str(external) not in statted
    assert str(outside) not in statted
    # Only the manifest discovery walk may lstat the local fallback; the
    # forbidden direct candidate must short-circuit before any fallback probe.
    assert statted.count(str(fallback)) == 1


def test_manifest_ambiguous_one_child_fallback_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    for name in ('one', 'two'):
        child = fixture['renders'] / name
        child.mkdir()
        (child / 'nested.png').write_bytes(('nested-' + name).encode())
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': 'nested.png'}],
    )
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_ambiguous')


def test_manifest_scale_tail_reroots_at_manifest_directory(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    nested = fixture['renders'] / '18pt' / 'page1'
    nested.mkdir(parents=True)
    (nested / 'scaled.png').write_bytes(b'scaled-image-bytes')
    _write_manifest(
        fixture['manifest'],
        [
            {
                'reference': 'synthetic reference alpha',
                'image': 'scale-noto/18pt/page1/scaled.png',
            }
        ],
    )
    result = _call(fixture)
    _assert_match(result)
    assert str(nested / 'scaled.png') in _paths(result)


def test_manifest_bare_filename_and_one_child_fallback(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    (fixture['renders'] / 'bare.png').write_bytes(b'bare-image-bytes')
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': 'missing/dir/bare.png'}],
    )
    bare = _call(fixture)
    _assert_match(bare)
    assert str(fixture['renders'] / 'bare.png') in _paths(bare)
    child = fixture['renders'] / 'child'
    child.mkdir()
    (child / 'down.png').write_bytes(b'down-image-bytes')
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': 'down.png'}],
    )
    down = _call(fixture)
    _assert_match(down)
    assert str(child / 'down.png') in _paths(down)


def test_manifest_source_text_never_reaches_report_or_reasons(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    marker = 'UNIQUE-REFERENCE-MARKER-9911'
    _write_manifest(
        fixture['manifest'],
        [{'reference': marker, 'image': 'absent.png'}],
    )
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_missing')
    serialized = json.dumps(result, ensure_ascii=False)
    assert marker not in serialized
    assert all('UNIQUE' not in code for code in result['reason_codes'])


def test_manifest_escaped_surrogate_denies_without_emitting_text(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    escaped = 'reference' + chr(92) + 'ud800'
    payload = (
        '{"reference": "' + escaped + '", "image": "render-1.png"}' + chr(10)
    ).encode('utf-8')
    fixture['manifest'].write_bytes(payload)
    result = _call(fixture)
    _assert_denied(result, 'manifest_text_invalid')
    serialized = json.dumps(result, ensure_ascii=True)
    assert 'ud800' not in serialized.lower()
    assert 'render-1.png' not in serialized
    binding._canonical_bytes(result)


def test_manifest_image_under_test_subtree_is_never_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    test_dir = fixture['root'] / 'test'
    test_dir.mkdir()
    (test_dir / 'hidden.png').write_bytes(b'hidden-image-bytes')
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': str(test_dir / 'hidden.png')}],
    )
    opened = _spy_open(monkeypatch)
    statted = _spy_lstat(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_forbidden')
    for path in [*opened, *statted]:
        assert not Path(path).is_relative_to(test_dir), path


def test_data_root_beneath_test_ancestor_matches_and_hashes(tmp_path: Path) -> None:
    approved = tmp_path / 'test' / 'approved'
    approved.mkdir(parents=True)
    fixture = _make_fixture(tmp_path, base=approved)
    result = _call(fixture)
    _assert_match(result)
    assert result['data_root'] == str(fixture['root'])
    assert str(fixture['manifest']) in [entry['path'] for entry in result['manifests']]
    image = fixture['renders'] / 'render-1.png'
    entries = _paths(result)
    assert entries[str(image)]['sha256'] == hashlib.sha256(b'render-one-bytes').hexdigest()


def test_declared_synth_root_beneath_test_ancestor_matches_and_hashes(
    tmp_path: Path,
) -> None:
    fixture = _make_fixture(tmp_path)
    parent = tmp_path / 'test' / 'exports'
    parent.mkdir(parents=True)
    synth = parent / 'synthetic'
    synth.mkdir()
    (synth / 'line.png').write_bytes(b'synthetic-line-bytes')
    _write_manifest(
        synth / 'images.jsonl',
        [{'reference': 'synthetic line reference', 'image': 'line.png'}],
    )
    result = _call(
        fixture,
        synth_root=str(synth),
        environ={'QALAM_SYNTH_ROOT': str(synth)},
    )
    _assert_match(result)
    assert result['synth_roots'] == {'declared': str(synth), 'roots': [str(synth)]}
    entries = _paths(result)
    assert entries[str(synth / 'line.png')]['sha256'] == hashlib.sha256(
        b'synthetic-line-bytes'
    ).hexdigest()


def test_nested_test_descendant_within_test_ancestor_root_denies_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approved = tmp_path / 'test' / 'approved'
    approved.mkdir(parents=True)
    fixture = _make_fixture(tmp_path, base=approved)
    hidden = fixture['renders'] / 'collections' / 'test' / 'hidden.png'
    hidden.parent.mkdir(parents=True)
    hidden.write_bytes(b'nested-hidden-bytes')
    _write_manifest(
        fixture['manifest'],
        [{'reference': 'synthetic reference alpha', 'image': str(hidden)}],
    )
    opened = _spy_open(monkeypatch)
    statted = _spy_lstat(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'manifest_image_forbidden')
    assert str(hidden) not in opened
    assert str(hidden) not in statted
    assert str(hidden.parent) not in statted


def test_non_test_multi_split_manifest_denies_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    ambiguous = fixture['root'] / 'train' / 'val' / 'images.jsonl'
    ambiguous.parent.mkdir(parents=True)
    ambiguous.write_bytes(b'{not-json' + chr(10).encode())
    opened = _spy_open(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'data_tree_split_ambiguous')
    assert 'manifest_json_invalid' not in result['reason_codes']
    assert str(ambiguous) not in opened
    assert [entry['path'] for entry in result['manifests']] == [str(fixture['manifest'])]


@pytest.mark.parametrize(
    'relative',
    [
        'train',
        'val',
        'train/neutral',
        'val/neutral',
        'trainers/valid-like',
        'latest/train-images',
        'shared',
    ],
    ids=[
        'train',
        'val',
        'train-plus-neutral',
        'val-plus-neutral',
        'split-lookalikes',
        'neutral-prefix',
        'shared',
    ],
)
def test_neutral_manifest_components_remain_unambiguous(
    tmp_path: Path, relative: str
) -> None:
    fixture = _make_fixture(tmp_path)
    directory = fixture['renders'].joinpath(*relative.split('/'))
    directory.mkdir(parents=True)
    (directory / 'neutral.png').write_bytes(b'neutral-image-bytes')
    manifest = directory / 'images.jsonl'
    _write_manifest(
        manifest,
        [{'reference': 'neutral reference', 'image': 'neutral.png'}],
    )
    result = _call(fixture)
    _assert_match(result)
    assert str(manifest) in [entry['path'] for entry in result['manifests']]


def test_cli_non_object_document_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    initializer_path.write_text('[]', encoding='utf-8')
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'initializer_invalid')


def _write_synth_root(tmp_path: Path) -> Path:
    synth = tmp_path / 'synthetic'
    synth.mkdir()
    (synth / 'line.png').write_bytes(b'synthetic-line-bytes')
    _write_manifest(
        synth / 'images.jsonl',
        [{'reference': 'synthetic line reference', 'image': 'line.png'}],
    )
    return synth


def test_declared_synth_root_matches_and_is_inventoried(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    result = _call(
        fixture,
        synth_root=str(synth),
        environ={'QALAM_SYNTH_ROOT': str(synth)},
    )
    _assert_match(result)
    assert result['synth_roots'] == {'declared': str(synth), 'roots': [str(synth)]}
    assert str(synth / 'line.png') in _paths(result)
    assert len(result['manifests']) == 2


def test_synth_root_key_without_declaration_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    result = _call(fixture, synth_root=None, environ={'QALAM_SYNTH_ROOT': str(synth)})
    _assert_denied(result, 'synth_root_undeclared')


def test_synth_root_key_present_empty_without_declaration_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, synth_root=None, environ={'QALAM_SYNTH_ROOT': ''})
    _assert_denied(result, 'synth_root_undeclared')


def test_synth_root_declared_empty_string_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, synth_root='', environ={'QALAM_SYNTH_ROOT': ''})
    _assert_denied(result, 'synth_root_undeclared')
    assert result['synth_roots'] == {'declared': '', 'roots': []}


def test_synth_root_declaration_without_key_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    result = _call(fixture, synth_root=str(synth), environ={})
    _assert_denied(result, 'synth_root_undeclared')


def test_synth_root_mismatch_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    first = _write_synth_root(tmp_path)
    second = tmp_path / 'synthetic-two'
    second.mkdir()
    result = _call(fixture, synth_root=str(first), environ={'QALAM_SYNTH_ROOT': str(second)})
    _assert_denied(result, 'synth_root_mismatch')


SYNTH_REJECTIONS = (
    ('relative', 'relative/root', 'synth_root_relative'),
    ('empty-segment', 'EMPTY', 'synth_root_empty_segment'),
    ('duplicate', 'DUPLICATE', 'synth_root_duplicate'),
    ('not-directory', 'FILE', 'synth_root_not_directory'),
    ('missing', 'MISSING', 'synth_root_missing'),
)


@pytest.mark.parametrize(('case', 'marker', 'code'), SYNTH_REJECTIONS, ids=[c[0] for c in SYNTH_REJECTIONS])
def test_invalid_synth_root_segments_deny(
    tmp_path: Path, case: str, marker: str, code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    if marker == 'EMPTY':
        raw = str(synth) + os.pathsep
    elif marker == 'DUPLICATE':
        raw = str(synth) + os.pathsep + str(synth)
    elif marker == 'FILE':
        file_path = tmp_path / 'plain-file'
        file_path.write_bytes(b'plain')
        raw = str(file_path)
    elif marker == 'MISSING':
        raw = str(tmp_path / 'absent-root')
    else:
        raw = marker
    result = _call(fixture, synth_root=raw, environ={'QALAM_SYNTH_ROOT': raw})
    _assert_denied(result, code)


def test_synth_root_symlink_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    link = tmp_path / 'synthetic-link'
    link.symlink_to(synth, target_is_directory=True)
    result = _call(fixture, synth_root=str(link), environ={'QALAM_SYNTH_ROOT': str(link)})
    _assert_denied(result, 'synth_root_symlink')


def test_synth_root_forbidden_token_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    raw = str(tmp_path / 'locked')
    result = _call(fixture, synth_root=raw, environ={'QALAM_SYNTH_ROOT': raw})
    _assert_denied(result, 'synth_root_locked')


def test_synth_root_overlapping_data_root_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    raw = str(fixture['root'])
    result = _call(fixture, synth_root=raw, environ={'QALAM_SYNTH_ROOT': raw})
    _assert_denied(result, 'synth_root_overlap')


def test_undeclared_synth_root_is_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    opened = _spy_open(monkeypatch)
    result = _call(fixture, synth_root=None, environ={})
    _assert_match(result)
    assert result['synth_roots'] == {'declared': None, 'roots': []}
    assert str(synth / 'images.jsonl') not in opened
    assert str(synth / 'line.png') not in opened
    assert all(not manifest['path'].startswith(str(synth)) for manifest in result['manifests'])


INITIALIZER_REJECTIONS = (
    ('absent', None, {}, 'initializer_invalid'),
    ('extra-key', _initializer(extra='value'), {}, 'initializer_invalid'),
    ('model-mismatch', _initializer(model_id='other/model'), {}, 'initializer_model_mismatch'),
    ('revision-short', _initializer(revision='a' * 39), {}, 'initializer_revision_invalid'),
    ('revision-upper', _initializer(revision='A' * 40), {}, 'initializer_revision_invalid'),
    ('digest-upper', _initializer(sha256='B' * 64), {}, 'initializer_digest_invalid'),
    ('digest-short', _initializer(sha256='b' * 63), {}, 'initializer_digest_invalid'),
)


@pytest.mark.parametrize(
    ('case', 'initializer', 'extra', 'code'),
    INITIALIZER_REJECTIONS,
    ids=[case[0] for case in INITIALIZER_REJECTIONS],
)
def test_initializer_declarations_are_strict(
    tmp_path: Path, case: str, initializer: Any, extra: dict[str, Any], code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, initializer=initializer, **extra)
    _assert_denied(result, code)


def test_initializer_asset_without_preflight_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, initializer_asset_id='initializer-asset', preflight_result=None)
    _assert_denied(result, 'initializer_asset_requires_preflight')
    assert result['initializer_verification'] == 'declared_only'


def test_initializer_asset_missing_from_preflight_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    preflight = _preflight(asset_sha256={'other-asset': 'b' * 64})
    result = _call(
        fixture,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_denied(result, 'initializer_asset_missing')


def test_initializer_asset_digest_mismatch_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    preflight = _preflight(asset_sha256={'initializer-asset': 'c' * 64})
    result = _call(
        fixture,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_denied(result, 'initializer_asset_mismatch')


def test_initializer_asset_invalid_identifier_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(
        fixture,
        initializer_asset_id='bad/id',
        preflight_result=_preflight(),
    )
    _assert_denied(result, 'initializer_asset_invalid')


def test_initializer_asset_binding_succeeds_with_preflight(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    preflight = _preflight()
    result = _call(
        fixture,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_match(result)
    assert result['initializer_verification'] == 'declared_and_preflight_asset_bound'
    assert result['preflight'] == {
        'schema_version': 'qalam-clean-room-preflight/1',
        'registry_sha256': preflight['registry_sha256'],
        'run_card_sha256': preflight['run_card_sha256'],
        'asset_sha256': preflight['asset_sha256'],
    }


@pytest.mark.parametrize(
    ('initializer', 'code'),
    [
        (_initializer(revision='A' * 40), 'initializer_revision_invalid'),
        (_initializer(model_id='other/model'), 'initializer_model_mismatch'),
    ],
    ids=['revision', 'model'],
)
def test_invalid_initializer_never_claims_asset_bound(
    tmp_path: Path, initializer: dict[str, Any], code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    preflight = _preflight(asset_sha256={'initializer-asset': initializer['sha256']})
    result = _call(
        fixture,
        initializer=initializer,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_denied(result, code)
    assert result['initializer'] is None
    assert result['initializer_verification'] == 'declared_only'


def test_direct_mapping_surrogates_deny_without_emitting_text(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    bad = 'Qwen' + chr(0xD800)
    result = _call(fixture, initializer=_initializer(model_id=bad))
    _assert_denied(result, 'initializer_text_invalid')
    assert result['initializer'] is None
    assert result['initializer_verification'] == 'declared_only'
    assert 'ud800' not in json.dumps(result, ensure_ascii=True).lower()
    binding._canonical_bytes(result)

    preflight = _preflight(asset_sha256={bad: 'b' * 64})
    rejected = _call(fixture, preflight_result=preflight)
    _assert_denied(rejected, 'preflight_text_invalid')
    assert rejected['preflight'] is None
    assert 'ud800' not in json.dumps(rejected, ensure_ascii=True).lower()
    binding._canonical_bytes(rejected)

    expected = _call(fixture, expected={'config_sha256': 'a' * 64, bad: 'b' * 64})
    _assert_denied(expected, 'expected_invalid')
    assert 'ud800' not in json.dumps(expected, ensure_ascii=True).lower()
    binding._canonical_bytes(expected)


PREFLIGHT_REJECTIONS = (
    ('decision-deny', {'decision': 'deny'}),
    ('not-allowed', {'training_allowed': False}),
    ('allowed-int', {'training_allowed': 1}),
    ('reasons', {'reason_codes': ['denied']}),
    ('schema', {'schema_version': 'other/1'}),
    ('registry-hash', {'registry_sha256': 'A' * 64}),
    ('card-hash', {'run_card_sha256': 'short'}),
    ('asset-hash', {'asset_sha256': {'initializer-asset': 'nope'}}),
    ('assets-list', {'asset_sha256': []}),
    ('reserved-asset', {'asset_sha256': {'training_allowed': 'b' * 64}}),
    ('reserved-asset-case', {'asset_sha256': {'Training_Allowed': 'b' * 64}}),
)


@pytest.mark.parametrize(
    ('case', 'overrides'),
    PREFLIGHT_REJECTIONS,
    ids=[case[0] for case in PREFLIGHT_REJECTIONS],
)
def test_preflight_evidence_is_strict(tmp_path: Path, case: str, overrides: dict[str, Any]) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, preflight_result=_preflight(**overrides))
    _assert_denied(result, 'preflight_invalid')
    assert result['preflight'] is None


def test_preflight_unknown_or_missing_key_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    extra = _preflight()
    extra['unexpected'] = True
    extra_result = _call(fixture, preflight_result=extra)
    _assert_denied(extra_result, 'preflight_invalid')
    missing = _preflight()
    del missing['asset_sha256']
    missing_result = _call(fixture, preflight_result=missing)
    _assert_denied(missing_result, 'preflight_invalid')


def test_expected_digest_mapping_matches_and_rejects(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    _assert_match(base)
    digests = {
        'config_sha256': base['config_sha256'],
        'effective_config_sha256': base['effective_config_sha256'],
        'inventory_sha256': base['inventory_sha256'],
        'manifest_sha256': base['manifest_sha256'],
        'resume_sha256': base['resume_sha256'],
    }
    matched = _call(fixture, expected=digests)
    _assert_match(matched)
    assert matched['binding_sha256'] == base['binding_sha256']
    binding_only = _call(fixture, expected={'binding_sha256': base['binding_sha256']})
    _assert_match(binding_only)
    full = _call(fixture, expected={'binding_sha256': base['binding_sha256'], 'decision': 'match'})
    _assert_match(full)
    full_report = dict(base)
    full_match = _call(fixture, expected=full_report)
    _assert_match(full_match)


@pytest.mark.parametrize(
    ('case', 'expected', 'code'),
    [
        ('empty', {}, 'expected_invalid'),
        ('decision', {'decision': 'deny'}, 'expected_invalid'),
        ('reasons', {'reason_codes': ['denied']}, 'expected_invalid'),
        ('unknown', {'config_sha256': 'a' * 64, 'bogus': 1}, 'expected_invalid'),
        ('short-digest', {'config_sha256': 'abc'}, 'expected_invalid'),
        ('mismatch', {'config_sha256': 'd' * 64}, 'expected_mismatch'),
        ('binding-mismatch', {'binding_sha256': 'e' * 64}, 'expected_mismatch'),
    ],
    ids=[case[0] for case in (
        ('empty',), ('decision',), ('reasons',), ('unknown',),
        ('short-digest',), ('mismatch',), ('binding-mismatch',),
    )],
)
def test_expected_invalid_or_mismatched_denies(
    tmp_path: Path, case: str, expected: dict[str, Any], code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, expected=expected)
    _assert_denied(result, code)


def test_expected_unknown_key_with_valid_binding_hash_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    _assert_match(base)
    forged = dict(base)
    forged['unexpected'] = 'deny-me'
    result = _call(fixture, expected=forged)
    _assert_denied(result, 'expected_invalid')


def test_expected_training_allowed_injection_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    base = _call(fixture)
    _assert_match(base)
    forged = dict(base)
    forged['training_allowed'] = True
    result = _call(fixture, expected=forged)
    _assert_denied(result, 'expected_invalid')
    assert 'training_allowed' not in json.dumps(result, ensure_ascii=False)


def _write_adapter(
    path: Path,
    *,
    rank: Any = 16,
    base_model: str = 'Qwen/Qwen3.5-2B',
    rank_pattern: Any = None,
    weights: str = 'direct',
    shards: dict[str, bytes] | None = None,
    index_map: dict[str, str] | None = None,
) -> Path:
    path.mkdir()
    adapter_config: dict[str, Any] = {
        'base_model_name_or_path': base_model,
        'r': rank,
    }
    if rank_pattern is not None:
        adapter_config['rank_pattern'] = rank_pattern
    (path / 'adapter_config.json').write_text(
        json.dumps(adapter_config, ensure_ascii=False), encoding='utf-8'
    )
    if weights == 'direct':
        (path / 'adapter_model.safetensors').write_bytes(b'adapter-safetensors-bytes')
    elif weights == 'bin':
        (path / 'adapter_model.bin').write_bytes(b'adapter-bin-bytes')
    elif weights == 'dual':
        (path / 'adapter_model.safetensors').write_bytes(b'adapter-safetensors-bytes')
        (path / 'adapter_model.bin').write_bytes(b'adapter-bin-bytes')
    elif weights == 'index':
        shard_bytes = shards or {
            'adapter_model-00001-of-00002.safetensors': b'shard-one',
            'adapter_model-00002-of-00002.safetensors': b'shard-two',
        }
        for name, payload in shard_bytes.items():
            (path / name).write_bytes(payload)
        mapping = index_map or {
            'layer.0.qkv': 'adapter_model-00001-of-00002.safetensors',
            'layer.1.qkv': 'adapter_model-00002-of-00002.safetensors',
        }
        (path / 'adapter_model.safetensors.index.json').write_text(
            json.dumps({'weight_map': mapping}, ensure_ascii=False), encoding='utf-8'
        )
    return path


def _resume_fixture(tmp_path: Path, adapter: Path, **config_overrides: Any) -> dict[str, Any]:
    fixture = _make_fixture(tmp_path)
    config = _config()
    config['resume_from'] = str(adapter)
    config.update(config_overrides)
    fixture['args']['config_bytes'] = _config_bytes(config)
    return fixture


def test_resume_complete_adapter_matches(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter')
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_match(result)
    assert result['resume']['resume_from'] == str(adapter)
    assert result['resume']['base_model_name_or_path'] == 'Qwen/Qwen3.5-2B'
    assert result['resume']['rank'] == 16
    assert len(result['resume']['weights']) == 1
    assert result['resume']['resume_state'] is None
    assert result['resume_sha256'] == binding._sha256_canonical(result['resume'])


def test_resume_weight_flip_changes_resume_hash(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter')
    fixture = _resume_fixture(tmp_path, adapter)
    first = _call(fixture)
    _assert_match(first)
    (adapter / 'adapter_model.safetensors').write_bytes(b'flipped-adapter-bytes')
    second = _call(fixture)
    _assert_match(second)
    assert second['resume_sha256'] != first['resume_sha256']
    assert second['binding_sha256'] != first['binding_sha256']


def test_resume_absolute_shard_outside_adapter_denies(tmp_path: Path) -> None:
    outside = tmp_path / 'outside-shard.safetensors'
    outside.write_bytes(b'outside-shard-bytes')
    adapter = _write_adapter(
        tmp_path / 'adapter',
        weights='index',
        index_map={'layer.0.qkv': str(outside)},
    )
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_shard_outside')


def test_resume_missing_adapter_config_denies(tmp_path: Path) -> None:
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    (adapter / 'adapter_model.safetensors').write_bytes(b'weights')
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_adapter_config_missing')


def test_resume_missing_weights_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', weights='none')
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_weights_missing')


def test_resume_dual_weight_formats_deny(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', weights='dual')
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_weights_conflict')


def test_resume_base_model_mismatch_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', base_model='other/model')
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_base_model_mismatch')


def test_resume_rank_mismatch_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', rank=32)
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_rank_mismatch')


def test_resume_bool_rank_is_rejected(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', rank=True)
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_rank_mismatch')


def test_resume_vision_rank_requires_compatible_rank_pattern(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', rank=16)
    fixture = _resume_fixture(tmp_path, adapter, lora_r_vision=8)
    missing = _call(fixture)
    _assert_denied(missing, 'resume_rank_pattern_invalid')
    pattern = {
        'model.layers.0.self_attn.qkv': 8,
        'model.layers.0.attn.proj': 8,
    }
    good_adapter = _write_adapter(tmp_path / 'adapter-good', rank=16, rank_pattern=pattern)
    good = _call(_resume_fixture(tmp_path, good_adapter, lora_r_vision=8))
    _assert_match(good)
    bool_pattern = {
        'model.layers.0.self_attn.qkv': True,
        'model.layers.0.attn.proj': 8,
    }
    bad_adapter = _write_adapter(tmp_path / 'adapter-bad', rank=16, rank_pattern=bool_pattern)
    bad = _call(_resume_fixture(tmp_path, bad_adapter, lora_r_vision=8))
    _assert_denied(bad, 'resume_rank_mismatch')


def test_resume_sharded_index_round_trips(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', weights='index')
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_match(result)
    assert len(result['resume']['weights']) == 3


def test_resume_shard_outside_adapter_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path / 'adapter',
        weights='index',
        index_map={'layer.0.qkv': '../escape.safetensors'},
    )
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_shard_invalid')


def test_resume_shard_missing_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path / 'adapter',
        weights='index',
        index_map={'layer.0.qkv': 'absent-shard.safetensors'},
    )
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_shard_missing')


def test_resume_adapter_directory_symlink_denies(tmp_path: Path) -> None:
    real = _write_adapter(tmp_path / 'adapter-real')
    link = tmp_path / 'adapter-link'
    link.symlink_to(real, target_is_directory=True)
    fixture = _resume_fixture(tmp_path, link)
    result = _call(fixture)
    _assert_denied(result, 'resume_from_symlink')


def test_resume_weight_symlink_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter', weights='none')
    target = tmp_path / 'weight-target.bin'
    target.write_bytes(b'weight-target-bytes')
    (adapter / 'adapter_model.safetensors').symlink_to(target)
    fixture = _resume_fixture(tmp_path, adapter)
    result = _call(fixture)
    _assert_denied(result, 'resume_weights_symlink')


def test_resume_state_binds_bytes_without_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = _write_adapter(tmp_path / 'adapter')
    state = adapter / 'train_state.pt'
    state.write_bytes(b'fake-train-state-bytes')

    class _FakeTorch:
        def load(self, *args: object, **kwargs: object) -> object:
            raise AssertionError('torch.load must never be called')

    monkeypatch.setitem(sys.modules, 'torch', _FakeTorch())
    fixture = _resume_fixture(tmp_path, adapter, resume_state=str(state))
    result = _call(fixture)
    _assert_match(result)
    assert result['resume']['resume_state'] == {
        'path': str(state),
        'size': len(b'fake-train-state-bytes'),
        'sha256': binding._sha256_bytes(b'fake-train-state-bytes'),
    }
    state.write_bytes(b'flipped-train-state-bytes')
    flipped = _call(fixture)
    _assert_match(flipped)
    assert flipped['resume_sha256'] != result['resume_sha256']
    expected = {'binding_sha256': result['binding_sha256']}
    mismatch = _call(fixture, expected=expected)
    _assert_denied(mismatch, 'expected_mismatch')


def test_resume_state_source_has_no_deserialization_hook() -> None:
    source = SOURCE.read_text(encoding='utf-8')
    for forbidden in (
        'import torch',
        'from torch',
        'torch.load',
        'import pickle',
        'pickle.load',
    ):
        assert forbidden not in source


def test_resume_state_missing_or_empty_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter')
    fixture = _resume_fixture(tmp_path, adapter, resume_state=str(adapter / 'train_state.pt'))
    missing = _call(fixture)
    _assert_denied(missing, 'resume_state_missing')
    (adapter / 'train_state.pt').write_bytes(b'')
    empty = _call(fixture)
    _assert_denied(empty, 'resume_state_empty')


def test_resume_state_different_path_denies(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter')
    outside = tmp_path / 'train_state.pt'
    outside.write_bytes(b'outside-state')
    fixture = _resume_fixture(tmp_path, adapter, resume_state=str(outside))
    result = _call(fixture)
    _assert_denied(result, 'resume_state_path_invalid')


def test_resume_state_stage_and_loop_compatibility(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path / 'adapter')
    (adapter / 'train_state.pt').write_bytes(b'state')
    fixture = _resume_fixture(tmp_path, adapter, resume_state=str(adapter / 'train_state.pt'))
    grpo = _call(fixture, stage='grpo')
    _assert_denied(grpo, 'resume_state_stage_unsupported')
    trainer_config = _config()
    trainer_config['resume_from'] = str(adapter)
    trainer_config['resume_state'] = str(adapter / 'train_state.pt')
    trainer_config['loop'] = 'trainer'
    trainer = _call(fixture, config_bytes=_config_bytes(trainer_config))
    _assert_denied(trainer, 'resume_state_loop_unsupported')


def test_resume_state_without_adapter_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config = _config()
    config['resume_state'] = str(tmp_path / 'state.pt')
    result = _call(fixture, config_bytes=_config_bytes(config))
    _assert_denied(result, 'resume_state_without_adapter')


def test_symlinked_data_root_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    link = tmp_path / 'dataset-link'
    link.symlink_to(fixture['root'], target_is_directory=True)
    result = _call(fixture, data_root=str(link))
    _assert_denied(result, 'data_root_symlink')


def test_symlinked_image_and_label_deny(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    target = tmp_path / 'target.bin'
    target.write_bytes(b'target-bytes')
    image = fixture['root'] / 'train' / 'alpha.png'
    image.unlink()
    image.symlink_to(target)
    image_result = _call(fixture)
    _assert_denied(image_result, 'data_symlink')
    image.unlink()
    image.write_bytes(b'alpha-image-bytes')
    label = fixture['root'] / 'labels' / 'alpha.txt'
    label.unlink()
    label.symlink_to(target)
    label_result = _call(fixture)
    _assert_denied(label_result, 'label_symlink')


def test_fifo_image_denies_without_blocking(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    image = fixture['root'] / 'train' / 'alpha.png'
    image.unlink()
    os.mkfifo(image)
    result = _call(fixture)
    _assert_denied(result, 'data_not_regular')


def test_read_hashed_checks_regular_after_opening_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b'descriptor-probe-bytes'
    target = tmp_path / 'descriptor-probe.bin'
    target.write_bytes(payload)
    real_open = os.open
    real_fstat = os.fstat
    real_lstat = os.lstat
    real_isreg = stat.S_ISREG
    events: list[tuple[str, object]] = []
    opened: list[int] = []
    lstat_paths: list[str] = []

    def spy_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        descriptor = real_open(path, flags, *args, **kwargs)
        opened.append(descriptor)
        events.append(('open', descriptor))
        return descriptor

    def spy_fstat(descriptor: int) -> os.stat_result:
        status = real_fstat(descriptor)
        events.append(('fstat', (descriptor, status.st_mode)))
        return status

    def spy_isreg(mode: int) -> bool:
        events.append(('isreg', mode))
        return real_isreg(mode)

    def spy_lstat(path: object) -> os.stat_result:
        lstat_paths.append(os.fspath(path))
        return real_lstat(path)

    monkeypatch.setattr(binding.os, 'open', spy_open)
    monkeypatch.setattr(binding.os, 'fstat', spy_fstat)
    monkeypatch.setattr(binding.os, 'lstat', spy_lstat)
    monkeypatch.setattr(binding.stat, 'S_ISREG', spy_isreg)

    reasons: set[str] = set()
    result = binding._read_hashed(target, 'probe', reasons)
    assert reasons == set()
    assert result is not None
    assert result['size'] == len(payload)
    assert result['sha256'] == hashlib.sha256(payload).hexdigest()
    assert result['bytes'] is None
    assert len(opened) == 1
    descriptor = opened[0]
    assert events[0] == ('open', descriptor)
    fstat_modes = [value for kind, value in events if kind == 'fstat']
    assert fstat_modes
    assert all(value[0] == descriptor for value in fstat_modes)
    first_mode = fstat_modes[0][1]
    assert events.index(('fstat', (descriptor, first_mode))) < events.index(('isreg', first_mode))
    assert str(target) not in lstat_paths


def test_read_hashed_rejects_non_regular_descriptor_after_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / 'descriptor-not-regular.bin'
    target.write_bytes(b'descriptor-not-regular-bytes')
    real_open = os.open
    opened: list[int] = []
    fstat_descriptors: list[int] = []
    read_descriptors: list[int] = []

    def spy_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        descriptor = real_open(path, flags, *args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def spy_fstat(descriptor: int) -> os.stat_result:
        fstat_descriptors.append(descriptor)
        return os.stat_result((stat.S_IFIFO, 0, 0, 1, 0, 0, 0, 0, 0, 0))

    def spy_read(descriptor: int, size: int) -> bytes:
        read_descriptors.append(descriptor)
        raise AssertionError('non-regular descriptor must never be read')

    monkeypatch.setattr(binding.os, 'open', spy_open)
    monkeypatch.setattr(binding.os, 'fstat', spy_fstat)
    monkeypatch.setattr(binding.os, 'read', spy_read)

    reasons: set[str] = set()
    result = binding._read_hashed(target, 'probe', reasons)
    assert result is None
    assert reasons == {'probe_not_regular'}
    assert opened
    assert fstat_descriptors == opened
    assert read_descriptors == []


def test_forbidden_component_inside_split_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    forbidden = fixture['root'] / 'train' / 'utrset.png'
    forbidden.write_bytes(b'forbidden-bytes')
    opened = _spy_open(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'data_locked')
    assert str(forbidden) not in opened


def test_cli_json_null_document_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    expected_path = tmp_path / 'expected.json'
    expected_path.write_text('null', encoding='utf-8')
    args = _cli_args(fixture, config_path, initializer_path, output)
    args.extend(['--expected', str(expected_path)])
    exit_code = binding.main(args)
    assert exit_code != 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'cli_expected_invalid')


def test_fifo_manifest_denies_without_blocking(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    fixture['manifest'].unlink()
    os.mkfifo(fixture['manifest'])
    result = _call(fixture)
    _assert_denied(result, 'manifest_not_regular')


def test_symlinked_data_root_ancestor_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    real = tmp_path / 'real-parent'
    real.mkdir()
    nested = real / 'dataset'
    nested.mkdir()
    (nested / 'labels').mkdir()
    (nested / 'train').mkdir()
    (nested / 'val').mkdir()
    (nested / 'train' / 'a.png').write_bytes(b'image')
    (nested / 'labels' / 'a.txt').write_bytes(b'label')
    link = tmp_path / 'parent-link'
    link.symlink_to(real, target_is_directory=True)
    result = _call(fixture, data_root=str(link / 'dataset'))
    _assert_denied(result, 'data_root_symlink')


@pytest.mark.skipif(
    not (os.name == 'posix' and sys.getfilesystemencodeerrors() == 'surrogateescape'),
    reason='requires POSIX surrogateescape filesystem names',
)
def test_filesystem_surrogate_name_and_path_deny_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    train = os.fsencode(fixture['root'] / 'train')
    raw_name = b'bad-' + bytes([0xFF]) + b'-image.png'
    descriptor = os.open(os.path.join(train, raw_name), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        os.write(descriptor, b'bad-name-image')
    finally:
        os.close(descriptor)
    opened = _spy_open(monkeypatch)
    result = _call(fixture)
    _assert_denied(result, 'split_text_invalid')
    assert not [path for path in opened if 'bad-' in path]
    binding._canonical_bytes(result)

    direct = _call(fixture, data_root=str(fixture['root']) + chr(0xD800))
    _assert_denied(direct, 'data_root_text_invalid')
    assert direct['data_root'] == ''
    binding._canonical_bytes(direct)


def _cli_paths(tmp_path: Path, fixture: dict[str, Any]) -> tuple[Path, Path, Path]:
    config_path = tmp_path / 'config.json'
    config_path.write_bytes(fixture['args']['config_bytes'])
    initializer_path = tmp_path / 'initializer.json'
    initializer_path.write_text(json.dumps(_initializer()), encoding='utf-8')
    output = tmp_path / 'binding-report.json'
    return config_path, initializer_path, output


def _cli_args(
    fixture: dict[str, Any],
    config_path: Path,
    initializer_path: Path,
    output: Path,
    **extra: str,
) -> list[str]:
    args = [
        '--config',
        str(config_path),
        '--data-root',
        str(fixture['root']),
        '--initializer',
        str(initializer_path),
        '--output',
        str(output),
    ]
    for name, value in extra.items():
        args.extend(['--' + name.replace('_', '-'), value])
    return args


def test_cli_valid_output_is_canonical_and_no_clobber(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    args = _cli_args(fixture, config_path, initializer_path, output)
    assert binding.main(args) == 0
    text = output.read_text(encoding='utf-8')
    report = json.loads(text)
    _assert_match(report)
    assert text == json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + chr(10)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    before = output.read_bytes()
    assert binding.main(args) != 0
    assert output.read_bytes() == before


def test_cli_locked_output_is_not_probed_before_safety_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, _unused = _cli_paths(tmp_path, fixture)
    locked_dir = tmp_path / 'locked'
    locked_dir.mkdir()
    output = locked_dir / 'binding-report.json'
    seen = _spy_lstat(monkeypatch)
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    assert str(output) not in seen
    assert not output.exists()


def test_cli_symlink_output_is_not_followed_or_clobbered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, _unused = _cli_paths(tmp_path, fixture)
    target = tmp_path / 'existing-report.json'
    target.write_bytes(b'keep-me')
    output = tmp_path / 'binding-report.json'
    output.symlink_to(target)
    opened = _spy_open(monkeypatch)
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    assert opened.count(str(target)) == 0
    assert target.read_bytes() == b'keep-me'
    assert output.is_symlink()


def test_cli_deny_writes_sanitized_report(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    config_path.write_bytes(b'{broken-json')
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'config_json_invalid')
    assert 'broken-json' not in output.read_text(encoding='utf-8')


def test_cli_missing_required_argument_is_usage_error(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    args = _cli_args(fixture, config_path, initializer_path, output)
    args = args[:-2]
    assert binding.main(args) == 2
    assert not output.exists()


def test_cli_usage_error_stage_is_always_safe(tmp_path: Path) -> None:
    output = tmp_path / 'binding-report.json'
    exit_code = binding.main(['--output', str(output), '--stage', 'bogus'])
    assert exit_code == 2
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report)
    assert report['stage'] == 'sft'
    binding._canonical_bytes(report)


def test_cli_invalid_requested_stage_denies_with_safe_fallback(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    args = _cli_args(fixture, config_path, initializer_path, output)
    args.extend(['--stage', 'bogus'])
    assert binding.main(args) != 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'stage_invalid')
    assert report['stage'] == 'sft'
    binding._canonical_bytes(report)


def test_direct_invalid_stage_denies_with_safe_fallback(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture, stage='bogus')
    _assert_denied(result, 'stage_invalid')
    assert result['stage'] == 'sft'
    binding._canonical_bytes(result)


def test_cli_forbidden_config_input_is_never_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    _config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    forbidden_dir = tmp_path / 'locked'
    forbidden_dir.mkdir()
    config_path = forbidden_dir / 'config.json'
    config_path.write_bytes(fixture['args']['config_bytes'])
    opened = _spy_open(monkeypatch)
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    assert str(config_path) not in opened
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'cli_config_locked')


def test_cli_synth_root_mismatch_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    synth = _write_synth_root(tmp_path)
    monkeypatch.setenv('QALAM_SYNTH_ROOT', str(synth))
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'synth_root_undeclared')


def test_cli_bypass_environment_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    monkeypatch.setenv('QALAM_FORCE', '1')
    exit_code = binding.main(_cli_args(fixture, config_path, initializer_path, output))
    assert exit_code != 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'bypass_env_detected')


# --- opt-in local initializer verification ---------------------------------

LOCAL_TREE_FILES = {'a.txt': b'A', 'a-b/x': b'XY', 'a/b.txt': b''}
# Independently computed framing literals for qalam-local-base-tree/v1: the
# domain, the u64be count, and per-entry u64be path length / path / u64be size /
# raw 32-byte file digest, hashed once with SHA256.
LOCAL_TREE_VECTOR_SHA256 = 'ac747ce18a50aef949957e4ea39e6b867b16ee0334487330dddec5bcd46ecd60'
LOCAL_ZERO_TREE_SHA256 = 'a527aff4dc550b3aa0ddcc8d1aaccd9cc97ace646e9fde17631fbb1ebc9139e1'


def _local_base_reference_preimage(files: dict[str, bytes]) -> bytes:
    '''Independent spec-formula preimage for one synthetic tree.'''
    parts: list[bytes] = [b'qalam-local-base-tree/v1' + bytes([0])]
    parts.append(len(files).to_bytes(8, 'big'))
    for path in sorted(files, key=lambda item: item.encode('utf-8')):
        encoded = path.encode('utf-8')
        parts.append(len(encoded).to_bytes(8, 'big'))
        parts.append(encoded)
        parts.append(len(files[path]).to_bytes(8, 'big'))
        parts.append(hashlib.sha256(files[path]).digest())
    return b''.join(parts)


def _local_base_reference_digest(files: dict[str, bytes]) -> str:
    return hashlib.sha256(_local_base_reference_preimage(files)).hexdigest()


def _local_canonical_sha256(value: object) -> str:
    '''Test-local canonical JSON digest, independent of the module helper.'''
    text = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
    )
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _write_local_tree(
    root: Path,
    files: dict[str, bytes],
    order: list[str] | None = None,
) -> Path:
    root.mkdir(parents=True)
    for path in (sorted(files) if order is None else order):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[path])
    return root


def _local_initializer(payload: bytes | None = None, tree: dict[str, bytes] | None = None) -> dict[str, Any]:
    value = _initializer()
    if payload is not None:
        value['sha256'] = hashlib.sha256(payload).hexdigest()
    if tree is not None:
        value['tree_sha256'] = _local_base_reference_digest(tree)
    return value


def _local_call(
    fixture: dict[str, Any],
    local_base: object,
    initializer: dict[str, Any],
    **overrides: Any,
) -> dict[str, Any]:
    return _call(fixture, local_base=local_base, initializer=initializer, **overrides)


def test_absent_local_base_report_keeps_the_exact_20_key_contract(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    result = _call(fixture)
    _assert_match(result)
    base_keys = {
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
    assert binding._STABLE_REPORT_KEYS == base_keys
    assert binding._LOCAL_BASE_REPORT_KEYS == {'local_base'}
    assert binding._EXPECTED_REPORT_KEYS == base_keys | {'local_base'}
    assert set(result) == base_keys
    assert len(result) == 20
    assert 'local_base' not in result
    assert 'training_allowed' not in json.dumps(result, ensure_ascii=True)
    assert result['initializer_verification'] == 'declared_only'
    stable = {
        key: value
        for key, value in result.items()
        if key not in {'decision', 'reason_codes', 'binding_sha256'}
    }
    assert result['binding_sha256'] == _local_canonical_sha256(stable)

    # Portable coverage: exact 20-key shape, unchanged status, and canonical
    # binding digest for a deny report and a preflight-bound report.
    deny_args = dict(fixture['args'])
    deny_args['config_bytes'] = b'{broken-json'
    deny = binding.bind_training_inputs(**deny_args)
    _assert_denied(deny, 'config_json_invalid')
    assert set(deny) == base_keys
    assert len(deny) == 20
    assert deny['initializer_verification'] == 'declared_only'
    deny_stable = {
        key: value
        for key, value in deny.items()
        if key not in {'decision', 'reason_codes', 'binding_sha256'}
    }
    assert deny['binding_sha256'] == _local_canonical_sha256(deny_stable)
    assert json.loads(binding._json_bytes(deny)) == deny

    bound_args = dict(fixture['args'])
    bound_args['initializer_asset_id'] = 'initializer-asset'
    bound_args['preflight_result'] = _preflight()
    bound = binding.bind_training_inputs(**bound_args)
    _assert_match(bound)
    assert set(bound) == base_keys
    assert bound['initializer_verification'] == 'declared_and_preflight_asset_bound'
    bound_stable = {
        key: value
        for key, value in bound.items()
        if key not in {'decision', 'reason_codes', 'binding_sha256'}
    }
    assert bound['binding_sha256'] == _local_canonical_sha256(bound_stable)
    assert json.loads(binding._json_bytes(bound)) == bound


def test_local_file_success_reports_raw_digest_and_no_host_path(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-synthetic-initializer-bytes'
    first_path = tmp_path / 'stage-one' / 'model.safetensors'
    first_path.parent.mkdir()
    first_path.write_bytes(payload)
    initializer = _local_initializer(payload)
    first = _local_call(fixture, str(first_path), initializer)
    _assert_match(first)
    assert first['initializer'] == initializer
    assert first['initializer_verification'] == 'declared_and_local_file_verified'
    assert first['local_base'] == {
        'kind': 'file',
        'digest_basis': 'raw-file-sha256',
        'sha256': hashlib.sha256(payload).hexdigest(),
        'file_count': 1,
        'total_size_bytes': len(payload),
        'entries': [],
        'verification': 'initializer_digest_match',
    }
    assert len(first) == 21
    serialized = json.dumps(first, ensure_ascii=False)
    assert 'model.safetensors' not in serialized
    assert 'stage-one' not in serialized
    assert str(first_path) not in serialized

    second_path = tmp_path / 'other-stage' / 'renamed.bin'
    second_path.parent.mkdir()
    second_path.write_bytes(payload)
    second = _local_call(fixture, second_path, initializer)
    _assert_match(second)
    assert second == first
    assert second['binding_sha256'] == first['binding_sha256']


def test_local_empty_file_denies_and_stops_data_traversal(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    empty = tmp_path / 'empty-weights.bin'
    empty.write_bytes(b'')
    result = _local_call(fixture, str(empty), _local_initializer(b''))
    _assert_denied(result, 'local_base_empty_file')
    assert result['local_base'] is None
    assert result['initializer_verification'] == 'declared_only'
    assert result['data_root'] == ''
    assert result['inventory'] == []
    assert result['manifests'] == []


def test_local_tree_success_matches_independent_reference_digest(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'tree', LOCAL_TREE_FILES)
    initializer = _local_initializer(tree=LOCAL_TREE_FILES)
    result = _local_call(fixture, str(tree), initializer)
    _assert_match(result)
    evidence = result['local_base']
    assert evidence['kind'] == 'directory'
    assert evidence['digest_basis'] == 'qalam-local-base-tree/v1'
    assert evidence['sha256'] == _local_base_reference_digest(LOCAL_TREE_FILES)
    assert evidence['sha256'] == LOCAL_TREE_VECTOR_SHA256
    assert evidence['sha256'] == initializer['tree_sha256']
    assert evidence['file_count'] == 3
    assert evidence['total_size_bytes'] == 3
    assert evidence['verification'] == 'initializer_digest_match'
    assert [entry['path'] for entry in evidence['entries']] == ['a-b/x', 'a.txt', 'a/b.txt']
    assert evidence['entries'][0] == {
        'path': 'a-b/x',
        'size': 2,
        'sha256': hashlib.sha256(b'XY').hexdigest(),
    }
    assert evidence['entries'][2] == {
        'path': 'a/b.txt',
        'size': 0,
        'sha256': hashlib.sha256(b'').hexdigest(),
    }
    assert result['initializer_verification'] == 'declared_and_local_tree_verified'
    assert str(tree) not in json.dumps(result, ensure_ascii=False)


def test_local_all_zero_byte_tree_is_byte_evidence_only(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    files = {'empty-a.bin': b'', 'nested/empty-b.bin': b''}
    tree = _write_local_tree(tmp_path / 'zero-tree', files)
    initializer = _local_initializer(tree=files)
    result = _local_call(fixture, str(tree), initializer)
    _assert_match(result)
    evidence = result['local_base']
    assert evidence['sha256'] == _local_base_reference_digest(files)
    assert evidence['sha256'] == LOCAL_ZERO_TREE_SHA256
    assert evidence['file_count'] == 2
    assert evidence['total_size_bytes'] == 0
    assert {entry['sha256'] for entry in evidence['entries']} == {
        hashlib.sha256(b'').hexdigest()
    }


def test_local_tree_digest_is_creation_order_and_root_name_independent(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    first_tree = _write_local_tree(
        tmp_path / 'stage-a', LOCAL_TREE_FILES, order=['a.txt', 'a-b/x', 'a/b.txt']
    )
    second_tree = _write_local_tree(
        tmp_path / 'renamed-stage-b', LOCAL_TREE_FILES, order=['a/b.txt', 'a-b/x', 'a.txt']
    )
    initializer = _local_initializer(tree=LOCAL_TREE_FILES)
    first = _local_call(fixture, str(first_tree), initializer)
    second = _local_call(fixture, str(second_tree), initializer)
    _assert_match(first)
    _assert_match(second)
    assert first['local_base'] == second['local_base']
    assert first['binding_sha256'] == second['binding_sha256']
    assert first == second


def test_local_tree_digest_orders_by_full_path_bytes(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'order-tree', LOCAL_TREE_FILES)
    initializer = _local_initializer(tree=LOCAL_TREE_FILES)
    result = _local_call(fixture, str(tree), initializer)
    _assert_match(result)
    entries = result['local_base']['entries']
    paths = [entry['path'] for entry in entries]
    assert paths == ['a-b/x', 'a.txt', 'a/b.txt']
    assert paths == sorted(paths, key=lambda value: value.encode('utf-8'))
    # A per-directory depth-first walk of the sorted root listing ('a', 'a-b',
    # 'a.txt') would reach a/b.txt first; full-path byte order does not.
    assert paths != ['a/b.txt', 'a-b/x', 'a.txt']
    recomputed = binding._local_tree_digest(entries)
    assert recomputed == _local_base_reference_digest(LOCAL_TREE_FILES)
    assert recomputed == LOCAL_TREE_VECTOR_SHA256


def test_local_tree_add_remove_and_flip_change_digest(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'mutable-tree', {'one.bin': b'one'})
    seen: set[str] = set()
    base_files = {'one.bin': b'one'}
    base = _local_call(fixture, str(tree), _local_initializer(tree=base_files))
    _assert_match(base)
    seen.add(base['local_base']['sha256'])
    assert base['local_base']['sha256'] == _local_base_reference_digest(base_files)

    (tree / 'two.bin').write_bytes(b'two')
    added_files = {'one.bin': b'one', 'two.bin': b'two'}
    added = _local_call(fixture, str(tree), _local_initializer(tree=added_files))
    _assert_match(added)
    seen.add(added['local_base']['sha256'])
    assert added['local_base']['sha256'] == _local_base_reference_digest(added_files)

    (tree / 'two.bin').write_bytes(b'twO')
    flipped_files = {'one.bin': b'one', 'two.bin': b'twO'}
    flipped = _local_call(fixture, str(tree), _local_initializer(tree=flipped_files))
    _assert_match(flipped)
    seen.add(flipped['local_base']['sha256'])
    assert flipped['local_base']['sha256'] == _local_base_reference_digest(flipped_files)

    (tree / 'one.bin').unlink()
    removed_files = {'two.bin': b'twO'}
    removed = _local_call(fixture, str(tree), _local_initializer(tree=removed_files))
    _assert_match(removed)
    seen.add(removed['local_base']['sha256'])
    assert removed['local_base']['sha256'] == _local_base_reference_digest(removed_files)
    assert len(seen) == 4

    stale = _local_call(fixture, str(tree), _local_initializer(tree=base_files))
    _assert_denied(stale, 'local_base_tree_digest_mismatch')
    assert stale['local_base'] is None
    assert stale['initializer_verification'] == 'declared_only'


def test_local_file_mode_ignores_tree_declaration_and_hashes_raw_bytes(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    member_files = {'only.bin': b'payload'}
    preimage = _local_base_reference_preimage(member_files)
    tree_digest = hashlib.sha256(preimage).hexdigest()
    assert tree_digest == _local_base_reference_digest(member_files)
    target = tmp_path / 'preimage.bin'
    target.write_bytes(preimage)

    unrelated = _initializer(sha256='b' * 64, tree_sha256=tree_digest)
    denied = _local_call(fixture, str(target), unrelated)
    _assert_denied(denied, 'local_base_digest_mismatch')
    assert denied['local_base'] is None

    declared = _initializer(
        sha256=hashlib.sha256(preimage).hexdigest(), tree_sha256=tree_digest
    )
    matched = _local_call(fixture, str(target), declared)
    _assert_match(matched)
    assert matched['local_base']['kind'] == 'file'
    assert matched['local_base']['digest_basis'] == 'raw-file-sha256'
    assert matched['local_base']['sha256'] == hashlib.sha256(preimage).hexdigest()

    as_tree = _write_local_tree(tmp_path / 'preimage-tree', {'preimage.bin': preimage})
    mismatched = _local_call(fixture, str(as_tree), unrelated)
    _assert_denied(mismatched, 'local_base_tree_digest_mismatch')


def test_local_directory_requires_tree_digest_not_raw_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    files = {'one.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'raw-only-tree', files)
    raw_digest = hashlib.sha256(b'one').hexdigest()
    assert raw_digest != _local_base_reference_digest(files)

    opened = _spy_open(monkeypatch)
    required = _local_call(fixture, str(tree), _initializer(sha256=raw_digest))
    _assert_denied(required, 'local_base_tree_digest_required')
    assert required['local_base'] is None
    assert opened == []

    reused = _local_call(
        fixture, str(tree), _initializer(sha256=raw_digest, tree_sha256=raw_digest)
    )
    _assert_denied(reused, 'local_base_tree_digest_mismatch')
    assert reused['local_base'] is None


LOCAL_TREE_DECLARATIONS = ('UPPER', 'SHORT', 'EMPTY', 'INT', 'NULL')


@pytest.mark.parametrize('case', LOCAL_TREE_DECLARATIONS)
def test_local_invalid_tree_declaration_denies_before_any_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    fixture = _make_fixture(tmp_path)
    values: dict[str, object] = {
        'UPPER': 'A' * 64,
        'SHORT': 'a' * 63,
        'EMPTY': '',
        'INT': 7,
        'NULL': None,
    }
    tree = _write_local_tree(tmp_path / 'declared-tree', {'one.bin': b'one'})
    opened = _spy_open(monkeypatch)
    result = _local_call(
        fixture, str(tree), _initializer(tree_sha256=values[case])
    )
    _assert_denied(result, 'initializer_tree_digest_invalid')
    assert result['initializer'] is None
    assert result['local_base'] is None
    assert opened == []


def test_local_initializer_tree_digest_is_optional_and_sanitized(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    plain = _call(fixture)
    _assert_match(plain)
    assert plain['initializer'] == _initializer()
    assert 'tree_sha256' not in plain['initializer']
    declared = dict(_initializer())
    declared['tree_sha256'] = 'c' * 64
    with_tree = _call(fixture, initializer=declared)
    _assert_match(with_tree)
    assert with_tree['initializer'] == declared


def test_local_root_failure_reasons(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    missing = _local_call(fixture, str(tmp_path / 'absent-base'), _initializer())
    _assert_denied(missing, 'local_base_missing')
    assert missing['local_base'] is None

    locked_dir = tmp_path / 'locked'
    locked_dir.mkdir()
    locked_child = locked_dir / 'weights.bin'
    locked_child.write_bytes(b'payload')
    locked = _local_call(fixture, str(locked_child), _initializer())
    _assert_denied(locked, 'local_base_locked')

    unsafe = _local_call(fixture, '/tmp/../escape.bin', _initializer())
    _assert_denied(unsafe, 'local_base_unsafe')

    invalid = _local_call(fixture, object(), _initializer())
    _assert_denied(invalid, 'local_base_invalid')

    surrogate = _local_call(fixture, str(tmp_path) + chr(0xD800), _initializer())
    _assert_denied(surrogate, 'local_base_text_invalid')
    assert surrogate['local_base'] is None
    binding._canonical_bytes(surrogate)


def test_local_empty_root_and_empty_subdirectory_deny(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    empty_root = tmp_path / 'empty-root'
    empty_root.mkdir()
    empty = _local_call(fixture, str(empty_root), _local_initializer(tree={}))
    _assert_denied(empty, 'local_base_empty')
    assert empty['local_base'] is None

    hollow = tmp_path / 'hollow-root'
    (hollow / 'deeper' / 'deepest').mkdir(parents=True)
    hollower = _local_call(fixture, str(hollow), _local_initializer(tree={}))
    _assert_denied(hollower, 'local_base_empty')

    mixed = _write_local_tree(tmp_path / 'mixed-root', {'one.bin': b'one'})
    (mixed / 'hollow').mkdir()
    denied = _local_call(fixture, str(mixed), _local_initializer(tree={'one.bin': b'one'}))
    _assert_denied(denied, 'local_base_empty_directory')
    assert denied['local_base'] is None


def test_local_symlink_root_file_and_directory_deny(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    real_tree = _write_local_tree(tmp_path / 'real-tree', {'one.bin': b'one'})
    initializer = _local_initializer(tree={'one.bin': b'one'})
    root_link = tmp_path / 'root-link'
    root_link.symlink_to(real_tree, target_is_directory=True)
    root = _local_call(fixture, str(root_link), initializer)
    _assert_denied(root, 'local_base_symlink')
    assert root['local_base'] is None

    file_target = tmp_path / 'plain-weights.bin'
    file_target.write_bytes(b'payload')
    file_link = tmp_path / 'weights-link.bin'
    file_link.symlink_to(file_target)
    file_result = _local_call(fixture, str(file_link), _local_initializer(b'payload'))
    _assert_denied(file_result, 'local_base_symlink')

    directory_link_tree = _write_local_tree(tmp_path / 'linked-tree', {'one.bin': b'one'})
    (directory_link_tree / 'alias').symlink_to(real_tree, target_is_directory=True)
    directory = _local_call(fixture, str(directory_link_tree), initializer)
    _assert_denied(directory, 'local_base_symlink')


def test_local_hugging_face_snapshot_links_deny(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = tmp_path / 'hf-cache'
    (tree / 'blobs').mkdir(parents=True)
    (tree / 'blobs' / ('a' * 64)).write_bytes(b'blob-bytes')
    snapshot = tree / 'snapshots' / ('b' * 40)
    snapshot.mkdir(parents=True)
    (snapshot / 'model.safetensors').symlink_to('../../blobs/' + ('a' * 64))
    initializer = _local_initializer(tree={'model.safetensors': b'blob-bytes'})
    result = _local_call(fixture, str(tree), initializer)
    _assert_denied(result, 'local_base_symlink')
    assert result['local_base'] is None


def test_local_fifo_denies_without_blocking_or_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    fifo = tmp_path / 'weights.fifo'
    os.mkfifo(fifo)

    def _no_read(descriptor: int, size: int) -> bytes:
        raise AssertionError('local base FIFO must never be read')

    monkeypatch.setattr(binding.os, 'read', _no_read)
    result = _local_call(fixture, str(fifo), _initializer())
    _assert_denied(result, 'local_base_not_regular')
    assert result['local_base'] is None


def test_local_fifo_member_denies(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'fifo-tree', {'one.bin': b'one'})
    os.mkfifo(tree / 'pipe.fifo')
    member = _local_call(
        fixture, str(tree), _local_initializer(tree={'one.bin': b'one'})
    )
    _assert_denied(member, 'local_base_not_regular')
    assert member['local_base'] is None


LOCAL_DENIED_NAMES = (
    ('utrset', 'local_base_locked'),
    ('locked', 'local_base_locked'),
    ('UTRNet', 'local_base_locked'),
    ('Qalam-1', 'local_base_locked'),
    ('test', 'local_base_test_forbidden'),
    ('Test', 'local_base_test_forbidden'),
)


@pytest.mark.parametrize(
    ('name', 'code'), LOCAL_DENIED_NAMES, ids=[case[0] for case in LOCAL_DENIED_NAMES]
)
def test_local_denied_component_names_deny(tmp_path: Path, name: str, code: str) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'deny-tree', {'one.bin': b'one'})
    (tree / name).mkdir()
    result = _local_call(fixture, str(tree), _local_initializer(tree={'one.bin': b'one'}))
    _assert_denied(result, code)
    assert result['local_base'] is None


def test_local_allowed_substring_and_similar_names_still_match(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    files = {
        'latest.safetensors': b'latest',
        'mytest.txt': b'mine',
        'utrnetwork.bin': b'net',
        'w486.bin': b'wide',
    }
    tree = _write_local_tree(tmp_path / 'similar-tree', files)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_match(result)
    assert [entry['path'] for entry in result['local_base']['entries']] == sorted(files)


def _local_probe_spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    lstat_seen = _spy_lstat(monkeypatch)
    open_seen = _spy_open(monkeypatch)
    stat_seen: list[str] = []
    real_stat = os.stat

    def spy_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        stat_seen.append(os.fspath(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(binding.os, 'stat', spy_stat)
    return {'lstat': lstat_seen, 'stat': stat_seen, 'open': open_seen}


def _assert_test_component_denied_without_probe(
    value: object,
    initializer: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes = _local_probe_spies(monkeypatch)
    reasons: set[str] = set()
    assert binding._verify_local_base(value, initializer, reasons) is None
    assert reasons == {'local_base_test_forbidden'}
    assert probes == {'lstat': [], 'stat': [], 'open': []}


def test_local_test_component_root_directory_denies_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    forbidden = tmp_path / 'Test'
    forbidden.mkdir()
    (forbidden / 'one.bin').write_bytes(b'one')
    initializer = _local_initializer(tree={'one.bin': b'one'})
    result = _local_call(fixture, str(forbidden), initializer)
    _assert_denied(result, 'local_base_test_forbidden')
    assert result['local_base'] is None
    assert result['initializer_verification'] == 'declared_only'
    _assert_test_component_denied_without_probe(str(forbidden), initializer, monkeypatch)


def test_local_test_component_root_ancestor_denies_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    ancestor = tmp_path / 'Test'
    ancestor.mkdir()
    payload = b'qalam-normalized-ancestor-bytes'
    (ancestor / 'weights.bin').write_bytes(payload)
    initializer = _local_initializer(payload)
    monkeypatch.chdir(ancestor)
    # The raw relative path has no test component; the normalized absolute
    # path does, and denial must still happen before the first probe.
    result = _local_call(fixture, 'weights.bin', initializer)
    _assert_denied(result, 'local_base_test_forbidden')
    assert result['local_base'] is None
    _assert_test_component_denied_without_probe('weights.bin', initializer, monkeypatch)


def test_local_test_component_root_file_basename_denies_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-test-basename-bytes'
    forbidden = tmp_path / 'tEsT'
    forbidden.write_bytes(payload)
    initializer = _local_initializer(payload)
    result = _local_call(fixture, str(forbidden), initializer)
    _assert_denied(result, 'local_base_test_forbidden')
    assert result['local_base'] is None
    _assert_test_component_denied_without_probe(str(forbidden), initializer, monkeypatch)


@pytest.mark.skipif(
    not (os.name == 'posix' and sys.getfilesystemencodeerrors() == 'surrogateescape'),
    reason='requires POSIX surrogateescape filesystem names',
)
def test_local_surrogate_entry_name_denies_before_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'surrogate-tree', {'one.bin': b'one'})
    invalid_name = 'bad-' + chr(0xDCFF) + '.bin'
    raw = os.fsencode(tree) + b'/' + os.fsencode(invalid_name)
    descriptor = os.open(raw, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        os.write(descriptor, b'bad-name')
    finally:
        os.close(descriptor)
    probes: list[str] = []
    real_stat = os.stat
    real_open = os.open

    def spy_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        probes.append(os.fspath(path))
        return real_stat(path, *args, **kwargs)

    def spy_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        probes.append(os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(binding.os, 'stat', spy_stat)
    monkeypatch.setattr(binding.os, 'open', spy_open)
    result = _local_call(fixture, str(tree), _local_initializer(tree={'one.bin': b'one'}))
    _assert_denied(result, 'local_base_text_invalid')
    assert result['local_base'] is None
    assert invalid_name not in probes
    assert all(chr(0xDCFF) not in probe for probe in probes)
    binding._canonical_bytes(result)


def test_local_depth_limit_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    monkeypatch.setattr(binding, '_LOCAL_BASE_MAX_DEPTH', 2)
    files = {'a/b/c/one.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'deep-tree', files)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_too_deep')
    assert result['local_base'] is None


def test_local_file_count_limit_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    monkeypatch.setattr(binding, '_LOCAL_BASE_MAX_FILES', 1)
    files = {'one.bin': b'one', 'two.bin': b'two'}
    tree = _write_local_tree(tmp_path / 'many-files-tree', files)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_too_many_files')


def test_local_directory_count_limit_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    monkeypatch.setattr(binding, '_LOCAL_BASE_MAX_DIRECTORIES', 2)
    files = {'a/one.bin': b'one', 'b/two.bin': b'two'}
    tree = _write_local_tree(tmp_path / 'many-dirs-tree', files)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_too_many_directories')


def test_local_path_length_limit_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    monkeypatch.setattr(binding, '_LOCAL_BASE_MAX_PATH_BYTES', 8)
    files = {'nested-long-name.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'long-path-tree', files)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_path_too_long')


class _DuplicateName:
    def __init__(self, name: str) -> None:
        self.name = name


class _DuplicateScandir:
    def __init__(self, iterator: Any) -> None:
        self._iterator = iterator

    def __enter__(self) -> Any:
        self._iterator.__enter__()
        return self

    def __exit__(self, *args: object) -> object:
        return self._iterator.__exit__(*args)

    def __iter__(self) -> Any:
        for entry in self._iterator:
            yield entry
            yield _DuplicateName(entry.name)


def test_local_duplicate_relative_path_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'duplicate-tree', {'one.bin': b'one'})
    real_scandir = os.scandir

    def spy_scandir(descriptor: int) -> Any:
        return _DuplicateScandir(real_scandir(descriptor))

    monkeypatch.setattr(binding.os, 'scandir', spy_scandir)
    result = _local_call(fixture, str(tree), _local_initializer(tree={'one.bin': b'one'}))
    _assert_denied(result, 'local_base_duplicate_path')
    assert result['local_base'] is None


def test_local_directory_cycle_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'cycle-tree', {'loop/inner.bin': b'inner'})
    real_stat = os.stat
    real_open = os.open
    root_status = real_stat(tree, follow_symlinks=False)
    nofollow = getattr(os, 'O_NOFOLLOW', 0)

    def spy_stat(path: object, *args: object, **kwargs: Any) -> os.stat_result:
        if kwargs.get('dir_fd') is not None and path == 'loop':
            return root_status
        return real_stat(path, *args, **kwargs)

    def spy_open(path: object, flags: int, *args: object, **kwargs: Any) -> int:
        if kwargs.get('dir_fd') is not None and path == 'loop':
            return real_open(tree, flags & ~nofollow)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(binding.os, 'stat', spy_stat)
    monkeypatch.setattr(binding.os, 'open', spy_open)
    result = _local_call(
        fixture, str(tree), _local_initializer(tree={'loop/inner.bin': b'inner'})
    )
    _assert_denied(result, 'local_base_cycle')
    assert result['local_base'] is None


def test_local_hard_linked_files_are_distinct_entries(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'hardlink-tree', {'weights.safetensors': b'shared-bytes'})
    os.link(tree / 'weights.safetensors', tree / 'copy.safetensors')
    files = {'weights.safetensors': b'shared-bytes', 'copy.safetensors': b'shared-bytes'}
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_match(result)
    entries = result['local_base']['entries']
    assert [entry['path'] for entry in entries] == ['copy.safetensors', 'weights.safetensors']
    assert result['local_base']['file_count'] == 2
    assert {entry['sha256'] for entry in entries} == {hashlib.sha256(b'shared-bytes').hexdigest()}
    assert result['local_base']['sha256'] == _local_base_reference_digest(files)


def test_local_streamed_count_mismatch_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-local-base-bytes'
    target = tmp_path / 'streamed.bin'
    target.write_bytes(payload)
    real_read = os.read

    def spy_read(descriptor: int, size: int) -> bytes:
        chunk = real_read(descriptor, size)
        return chunk + b'extra' if chunk else chunk

    monkeypatch.setattr(binding.os, 'read', spy_read)
    result = _local_call(fixture, str(target), _local_initializer(payload))
    _assert_denied(result, 'local_base_changed')
    assert result['local_base'] is None


def test_local_identity_mismatch_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-local-base-identity'
    target = tmp_path / 'identity.bin'
    target.write_bytes(payload)
    real_fstat = os.fstat

    def spy_fstat(descriptor: int) -> os.stat_result:
        status = real_fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            return status
        return os.stat_result(
            (
                status.st_mode,
                status.st_ino + 1,
                status.st_dev,
                status.st_nlink,
                status.st_uid,
                status.st_gid,
                status.st_size,
                status.st_atime,
                status.st_mtime,
                status.st_ctime,
            )
        )

    monkeypatch.setattr(binding.os, 'fstat', spy_fstat)
    result = _local_call(fixture, str(target), _local_initializer(payload))
    _assert_denied(result, 'local_base_changed')
    assert result['local_base'] is None


def test_local_metadata_change_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-local-base-metadata'
    target = tmp_path / 'metadata.bin'
    target.write_bytes(payload)
    real_fstat = os.fstat
    calls: list[str] = []

    def spy_fstat(descriptor: int) -> os.stat_result:
        status = real_fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            return status
        calls.append('regular')
        if len(calls) < 2:
            return status
        return os.stat_result(
            (
                status.st_mode,
                status.st_ino,
                status.st_dev,
                status.st_nlink,
                status.st_uid,
                status.st_gid,
                status.st_size + 1,
                status.st_atime,
                status.st_mtime,
                status.st_ctime,
            )
        )

    monkeypatch.setattr(binding.os, 'fstat', spy_fstat)
    result = _local_call(fixture, str(target), _local_initializer(payload))
    _assert_denied(result, 'local_base_changed')
    assert len(calls) >= 2


def _local_stat_shim(status: os.stat_result, **overrides: int) -> Any:
    '''Preserve real nanosecond fields while overriding one metadata field.'''
    fields: dict[str, int] = {
        'st_mode': status.st_mode,
        'st_ino': status.st_ino,
        'st_dev': status.st_dev,
        'st_nlink': status.st_nlink,
        'st_uid': status.st_uid,
        'st_gid': status.st_gid,
        'st_size': status.st_size,
        'st_mtime_ns': status.st_mtime_ns,
        'st_ctime_ns': status.st_ctime_ns,
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


def test_local_hash_regular_rejects_full_pre_open_metadata_mismatch(tmp_path: Path) -> None:
    payload = b'qalam-pre-open-helper-bytes'
    target = tmp_path / 'helper-pre-open.bin'
    target.write_bytes(payload)
    descriptor = os.open(target, os.O_RDONLY)
    try:
        real = os.fstat(descriptor)
        control = binding._local_hash_regular(descriptor, real, lambda: ('', real))
        assert control == ('', len(payload), hashlib.sha256(payload).hexdigest())
        for field in ('st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_dev', 'st_ino'):
            expected = _local_stat_shim(real, **{field: getattr(real, field) + 1})
            reason, size, digest = binding._local_hash_regular(
                descriptor, expected, lambda: ('', real)
            )
            assert (reason, size, digest) == ('local_base_changed', 0, '')
    finally:
        os.close(descriptor)


def test_local_root_pre_open_metadata_mismatch_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-root-pre-open-bytes'
    target = tmp_path / 'root-pre-open.bin'
    target.write_bytes(payload)
    real_stat = os.stat
    root_calls = 0

    def spy_stat(path: object, *args: object, **kwargs: object) -> Any:
        nonlocal root_calls
        status = real_stat(path, *args, **kwargs)
        if (
            os.fspath(path) == str(target)
            and kwargs.get('dir_fd') is None
            and kwargs.get('follow_symlinks') is False
            and root_calls == 0
        ):
            # Only the fresh pre-open root stat is altered.  The opened fstat,
            # restream fstat, and final no-follow stat all agree.
            root_calls += 1
            return _local_stat_shim(status, st_mtime_ns=status.st_mtime_ns + 1)
        return status

    monkeypatch.setattr(binding.os, 'stat', spy_stat)
    result = _local_call(fixture, str(target), _local_initializer(payload))
    _assert_denied(result, 'local_base_changed')
    assert result['local_base'] is None
    assert root_calls == 1


def test_local_child_file_pre_open_metadata_mismatch_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    files = {'one.bin': b'qalam-child-pre-open-bytes'}
    tree = _write_local_tree(tmp_path / 'child-pre-open-tree', files)
    real_stat = os.stat
    mutated = 0

    def spy_stat(path: object, *args: object, **kwargs: object) -> Any:
        nonlocal mutated
        status = real_stat(path, *args, **kwargs)
        if (
            kwargs.get('dir_fd') is not None
            and path == 'one.bin'
            and kwargs.get('follow_symlinks') is False
            and mutated == 0
        ):
            mutated += 1
            return _local_stat_shim(status, st_ctime_ns=status.st_ctime_ns + 1)
        return status

    monkeypatch.setattr(binding.os, 'stat', spy_stat)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_changed')
    assert result['local_base'] is None
    assert mutated == 1


def test_local_root_directory_after_metadata_mutation_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    files = {'one.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'root-after-tree', files)
    root_ino = os.stat(tree).st_ino
    real_fstat = os.fstat
    root_stats = 0

    def spy_fstat(descriptor: int) -> Any:
        nonlocal root_stats
        status = real_fstat(descriptor)
        if stat.S_ISDIR(status.st_mode) and status.st_ino == root_ino:
            root_stats += 1
            if root_stats == 2:
                # The first fstat is the opened root metadata; the second is
                # the after-children comparison for the same directory.
                return _local_stat_shim(status, st_ctime_ns=status.st_ctime_ns + 1)
        return status

    monkeypatch.setattr(binding.os, 'fstat', spy_fstat)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_changed')
    assert result['local_base'] is None
    assert root_stats == 2


def test_local_child_directory_after_metadata_mutation_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    files = {'sub/one.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'child-after-tree', files)
    child_ino = os.stat(tree / 'sub').st_ino
    real_fstat = os.fstat
    child_stats = 0

    def spy_fstat(descriptor: int) -> Any:
        nonlocal child_stats
        status = real_fstat(descriptor)
        if stat.S_ISDIR(status.st_mode) and status.st_ino == child_ino:
            child_stats += 1
            if child_stats == 2:
                return _local_stat_shim(status, st_mtime_ns=status.st_mtime_ns + 1)
        return status

    monkeypatch.setattr(binding.os, 'fstat', spy_fstat)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'local_base_changed')
    assert result['local_base'] is None
    assert child_stats == 2


def test_local_directory_requires_o_directory_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    files = {'one.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'no-o-directory-tree', files)
    monkeypatch.delattr(binding.os, 'O_DIRECTORY', raising=False)
    opened = _spy_open(monkeypatch)
    result = _local_call(fixture, str(tree), _local_initializer(tree=files))
    _assert_denied(result, 'no_follow_unsupported')
    assert result['local_base'] is None
    assert opened == []


def test_local_preflight_statuses_and_digest_domain(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-preflight-initializer'
    target = tmp_path / 'preflight-weights.bin'
    target.write_bytes(payload)
    raw = hashlib.sha256(payload).hexdigest()
    preflight = _preflight(asset_sha256={'initializer-asset': raw})

    plain_file = _local_call(fixture, str(target), _initializer(sha256=raw))
    _assert_match(plain_file)
    assert plain_file['initializer_verification'] == 'declared_and_local_file_verified'

    bound_file = _local_call(
        fixture,
        str(target),
        _initializer(sha256=raw),
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_match(bound_file)
    assert (
        bound_file['initializer_verification']
        == 'declared_and_local_file_verified_and_preflight_asset_bound'
    )

    files = {'one.bin': b'one'}
    tree = _write_local_tree(tmp_path / 'preflight-tree', files)
    tree_digest = _local_base_reference_digest(files)
    with_tree = _initializer(sha256=raw, tree_sha256=tree_digest)
    plain_tree = _local_call(fixture, str(tree), with_tree)
    _assert_match(plain_tree)
    assert plain_tree['initializer_verification'] == 'declared_and_local_tree_verified'

    bound_tree = _local_call(
        fixture,
        str(tree),
        with_tree,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_match(bound_tree)
    assert (
        bound_tree['initializer_verification']
        == 'declared_and_local_tree_verified_and_preflight_asset_bound'
    )
    assert bound_tree['local_base']['sha256'] == tree_digest

    tree_bound_to_asset = _local_call(
        fixture,
        str(tree),
        with_tree,
        initializer_asset_id='initializer-asset',
        preflight_result=_preflight(asset_sha256={'initializer-asset': tree_digest}),
    )
    _assert_denied(tree_bound_to_asset, 'initializer_asset_mismatch')
    assert tree_bound_to_asset['local_base'] is None
    assert 'training_allowed' not in json.dumps(bound_tree, ensure_ascii=True)


def test_expected_local_full_report_round_trips(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'round-trip-tree', LOCAL_TREE_FILES)
    initializer = _local_initializer(tree=LOCAL_TREE_FILES)
    first = _local_call(fixture, str(tree), initializer)
    _assert_match(first)
    assert 'local_base' in first
    again = _local_call(fixture, str(tree), initializer, expected=first)
    _assert_match(again)
    assert again['binding_sha256'] == first['binding_sha256']
    assert again['local_base'] == first['local_base']

    legacy = _call(fixture)
    _assert_match(legacy)
    assert 'local_base' not in legacy
    legacy_full = _call(fixture, expected=legacy)
    _assert_match(legacy_full)
    assert legacy_full['binding_sha256'] == legacy['binding_sha256']

    digest_only = {
        'config_sha256': legacy['config_sha256'],
        'effective_config_sha256': legacy['effective_config_sha256'],
        'inventory_sha256': legacy['inventory_sha256'],
        'manifest_sha256': legacy['manifest_sha256'],
        'resume_sha256': legacy['resume_sha256'],
    }
    digest_match = _local_call(fixture, str(tree), initializer, expected=digest_only)
    _assert_match(digest_match)


def test_expected_old_report_does_not_round_trip_an_opted_in_run(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-expected-old-bytes'
    target = tmp_path / 'old-expected.bin'
    target.write_bytes(payload)
    legacy = _call(fixture)
    _assert_match(legacy)
    result = _local_call(
        fixture, str(target), _local_initializer(payload), expected=legacy
    )
    _assert_denied(result, 'expected_mismatch')


def test_expected_local_evidence_denials(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'expected-tree', LOCAL_TREE_FILES)
    initializer = _local_initializer(tree=LOCAL_TREE_FILES)
    base = _local_call(fixture, str(tree), initializer)
    _assert_match(base)
    evidence = base['local_base']

    null_evidence = dict(base)
    null_evidence['local_base'] = None
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=null_evidence),
        'expected_invalid',
    )

    cross_status = dict(base)
    cross_status['initializer_verification'] = 'declared_and_local_file_verified'
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=cross_status),
        'expected_invalid',
    )

    status_without_evidence = dict(base)
    status_without_evidence['initializer_verification'] = 'declared_and_local_tree_verified'
    del status_without_evidence['local_base']
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=status_without_evidence),
        'expected_invalid',
    )

    evidence_without_status = dict(base)
    evidence_without_status['initializer_verification'] = 'declared_only'
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=evidence_without_status),
        'expected_invalid',
    )

    tampered_sha = dict(base)
    tampered_sha['local_base'] = {**evidence, 'sha256': 'c' * 64}
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=tampered_sha),
        'expected_invalid',
    )

    tampered_size = dict(base)
    entries = [dict(entry) for entry in evidence['entries']]
    entries[0]['size'] = entries[0]['size'] + 1
    tampered_size['local_base'] = {**evidence, 'entries': entries}
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=tampered_size),
        'expected_invalid',
    )

    tampered_path = dict(base)
    locked_entries = [{'path': 'utrset/x', 'size': 1, 'sha256': 'e' * 64}]
    tampered_path['local_base'] = {
        **evidence,
        'entries': locked_entries,
        'file_count': 1,
        'total_size_bytes': 1,
    }
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=tampered_path),
        'expected_invalid',
    )

    reordered = dict(base)
    reordered['local_base'] = {**evidence, 'entries': list(reversed(evidence['entries']))}
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=reordered),
        'expected_invalid',
    )

    unknown_key = dict(base)
    unknown_key['local_base'] = {**evidence, 'extra': 'value'}
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=unknown_key),
        'expected_invalid',
    )

    unknown_report_key = dict(base)
    unknown_report_key['unexpected'] = 'deny-me'
    _assert_denied(
        _local_call(fixture, str(tree), initializer, expected=unknown_report_key),
        'expected_invalid',
    )


def test_expected_local_file_evidence_must_match_raw_sha256(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-expected-file-bytes'
    target = tmp_path / 'expected-file.bin'
    target.write_bytes(payload)
    initializer = _local_initializer(payload)
    base = _local_call(fixture, str(target), initializer)
    _assert_match(base)
    round_trip = _local_call(fixture, str(target), initializer, expected=base)
    _assert_match(round_trip)

    forged = dict(base)
    forged['local_base'] = {**base['local_base'], 'kind': 'directory'}
    _assert_denied(
        _local_call(fixture, str(target), initializer, expected=forged),
        'expected_invalid',
    )

    entries = dict(base)
    entries['local_base'] = {**base['local_base'], 'entries': [{'path': 'x', 'size': 1, 'sha256': 'd' * 64}]}
    _assert_denied(
        _local_call(fixture, str(target), initializer, expected=entries),
        'expected_invalid',
    )


def test_expected_local_status_accepts_base_and_bound_forms(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-expected-status-bytes'
    raw = hashlib.sha256(payload).hexdigest()
    target = tmp_path / 'expected-status.bin'
    target.write_bytes(payload)
    initializer = _initializer(sha256=raw)

    plain = _local_call(fixture, str(target), initializer)
    _assert_match(plain)
    assert plain['local_base']['kind'] == 'file'
    assert plain['initializer_verification'] == 'declared_and_local_file_verified'
    plain_again = _local_call(fixture, str(target), initializer, expected=plain)
    _assert_match(plain_again)
    assert plain_again['binding_sha256'] == plain['binding_sha256']

    preflight = _preflight(asset_sha256={'initializer-asset': raw})
    unbound = _local_call(
        fixture, str(target), initializer, preflight_result=preflight
    )
    _assert_match(unbound)
    assert unbound['preflight'] is not None
    assert unbound['initializer_verification'] == 'declared_and_local_file_verified'
    # First-run then expected round-trip with preflight evidence present but no
    # initializer asset binding: presence is not binding.
    unbound_again = _local_call(
        fixture, str(target), initializer, preflight_result=preflight, expected=unbound
    )
    _assert_match(unbound_again)
    assert unbound_again['binding_sha256'] == unbound['binding_sha256']
    assert unbound_again['initializer_verification'] == 'declared_and_local_file_verified'

    bound = _local_call(
        fixture,
        str(target),
        initializer,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
    )
    _assert_match(bound)
    assert (
        bound['initializer_verification']
        == 'declared_and_local_file_verified_and_preflight_asset_bound'
    )
    bound_again = _local_call(
        fixture,
        str(target),
        initializer,
        initializer_asset_id='initializer-asset',
        preflight_result=preflight,
        expected=bound,
    )
    _assert_match(bound_again)
    assert bound_again['binding_sha256'] == bound['binding_sha256']

    suffix_without_preflight = dict(unbound)
    suffix_without_preflight['preflight'] = None
    suffix_without_preflight['initializer_verification'] = (
        'declared_and_local_file_verified_and_preflight_asset_bound'
    )
    _assert_denied(
        _local_call(fixture, str(target), initializer, expected=suffix_without_preflight),
        'expected_invalid',
    )

    wrong_kind = dict(plain)
    wrong_kind['initializer_verification'] = 'declared_and_local_tree_verified'
    _assert_denied(
        _local_call(fixture, str(target), initializer, expected=wrong_kind),
        'expected_invalid',
    )

    tree_status_on_file_evidence = dict(unbound)
    tree_status_on_file_evidence['initializer_verification'] = (
        'declared_and_local_tree_verified'
    )
    _assert_denied(
        _local_call(fixture, str(target), initializer, expected=tree_status_on_file_evidence),
        'expected_invalid',
    )


def test_expected_local_directory_entries_over_limit_deny(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    real_files = {'one.bin': b'x'}
    real_tree = _write_local_tree(tmp_path / 'expected-cap-tree', real_files)
    base = _local_call(fixture, str(real_tree), _local_initializer(tree=real_files))
    _assert_match(base)

    count = binding._LOCAL_BASE_MAX_FILES + 1
    member_sha = hashlib.sha256(b'x').hexdigest()
    entries = [
        {'path': 'f' + str(index).zfill(5) + '.bin', 'size': 1, 'sha256': member_sha}
        for index in range(count)
    ]
    entries.sort(key=lambda entry: entry['path'].encode('utf-8'))
    forged_digest = _local_base_reference_digest(
        {entry['path']: b'x' for entry in entries}
    )
    forged = dict(base)
    forged['initializer_verification'] = 'declared_and_local_tree_verified'
    forged['local_base'] = {
        'kind': 'directory',
        'digest_basis': 'qalam-local-base-tree/v1',
        'sha256': forged_digest,
        'file_count': count,
        'total_size_bytes': count,
        'entries': entries,
        'verification': 'initializer_digest_match',
    }
    initializer = _initializer(tree_sha256=forged_digest)
    result = _local_call(fixture, str(real_tree), initializer, expected=forged)
    _assert_denied(result, 'expected_invalid')
    assert result['local_base'] is None


def test_local_verified_evidence_survives_later_data_denial(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-surviving-local-bytes'
    target = tmp_path / 'surviving-local.bin'
    target.write_bytes(payload)
    result = _local_call(
        fixture,
        str(target),
        _local_initializer(payload),
        data_root=str(tmp_path / 'absent-data-root'),
    )
    _assert_denied(result, 'data_root_missing')
    assert result['local_base']['kind'] == 'file'
    assert result['initializer_verification'] == 'declared_and_local_file_verified'
    assert result['data_root'] == ''

    mismatch = _local_call(
        fixture,
        str(target),
        _local_initializer(payload),
        expected={'binding_sha256': 'f' * 64},
    )
    _assert_denied(mismatch, 'expected_mismatch')
    assert mismatch['local_base']['kind'] == 'file'
    assert mismatch['initializer_verification'] == 'declared_and_local_file_verified'


def _cli_local_paths(
    tmp_path: Path, fixture: dict[str, Any], initializer: dict[str, Any]
) -> tuple[Path, Path, Path]:
    config_path, initializer_path, output = _cli_paths(tmp_path, fixture)
    initializer_path.write_text(json.dumps(initializer), encoding='utf-8')
    return config_path, initializer_path, output


def test_cli_local_file_and_tree_runs_are_canonical_and_no_clobber(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-cli-file-bytes'
    target = tmp_path / 'cli-weights.bin'
    target.write_bytes(payload)
    config_path, initializer_path, output = _cli_local_paths(
        tmp_path, fixture, _local_initializer(payload)
    )
    args = _cli_args(fixture, config_path, initializer_path, output, local_base=str(target))
    assert binding.main(args) == 0
    text = output.read_text(encoding='utf-8')
    report = json.loads(text)
    _assert_match(report)
    assert report['local_base']['kind'] == 'file'
    assert text == json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + chr(10)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    before = output.read_bytes()
    assert binding.main(args) != 0
    assert output.read_bytes() == before

    tree = _write_local_tree(tmp_path / 'cli-tree', LOCAL_TREE_FILES)
    tree_dir = tmp_path / 'tree-run'
    tree_dir.mkdir()
    tree_config, tree_initializer, tree_output = _cli_local_paths(
        tree_dir, fixture, _local_initializer(tree=LOCAL_TREE_FILES)
    )
    tree_args = _cli_args(
        fixture, tree_config, tree_initializer, tree_output, local_base=str(tree)
    )
    assert binding.main(tree_args) == 0
    tree_report = json.loads(tree_output.read_text(encoding='utf-8'))
    _assert_match(tree_report)
    assert tree_report['initializer_verification'] == 'declared_and_local_tree_verified'
    assert tree_report['local_base']['sha256'] == LOCAL_TREE_VECTOR_SHA256
    assert stat.S_IMODE(tree_output.stat().st_mode) == 0o600


def test_cli_local_base_parse_failures_emit_null(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-cli-parse-bytes'
    target = tmp_path / 'parse-weights.bin'
    target.write_bytes(payload)
    config_path, initializer_path, output = _cli_local_paths(
        tmp_path, fixture, _local_initializer(payload)
    )
    missing_value = _cli_args(fixture, config_path, initializer_path, output)
    missing_value.append('--local-base')
    assert binding.main(missing_value) == 2
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'cli_missing_argument_value')
    assert report['local_base'] is None
    assert len(report) == 21

    duplicate_output = tmp_path / 'duplicate-report.json'
    duplicate = _cli_args(fixture, config_path, initializer_path, duplicate_output)
    duplicate.extend(['--local-base', str(target), '--local-base', str(target)])
    assert binding.main(duplicate) == 2
    duplicate_report = json.loads(duplicate_output.read_text(encoding='utf-8'))
    _assert_denied(duplicate_report, 'cli_duplicate_argument')
    assert duplicate_report['local_base'] is None

    empty_output = tmp_path / 'empty-report.json'
    empty = _cli_args(fixture, config_path, initializer_path, empty_output)
    empty.append('--local-base=')
    assert binding.main(empty) == 2
    empty_report = json.loads(empty_output.read_text(encoding='utf-8'))
    _assert_denied(empty_report, 'cli_missing_argument_value')
    assert empty_report['local_base'] is None


def test_cli_local_base_early_failures_emit_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-cli-early-bytes'
    target = tmp_path / 'early-weights.bin'
    target.write_bytes(payload)
    config_path, initializer_path, output = _cli_local_paths(
        tmp_path, fixture, _local_initializer(payload)
    )
    config_path.write_bytes(b'{broken-json')
    args = _cli_args(fixture, config_path, initializer_path, output, local_base=str(target))
    assert binding.main(args) == 3
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'config_json_invalid')
    assert report['local_base'] is None

    read_dir = tmp_path / 'read-run'
    read_dir.mkdir()
    read_config, read_initializer, read_output = _cli_local_paths(
        read_dir, fixture, _local_initializer(payload)
    )
    read_initializer.unlink()
    read_args = _cli_args(
        fixture, read_config, read_initializer, read_output, local_base=str(target)
    )
    assert binding.main(read_args) == 3
    read_report = json.loads(read_output.read_text(encoding='utf-8'))
    _assert_denied(read_report, 'cli_initializer_unreadable')
    assert read_report['local_base'] is None

    bypass_output = tmp_path / 'bypass-report.json'
    bypass_args = _cli_args(
        fixture, config_path, initializer_path, bypass_output, local_base=str(target)
    )
    monkeypatch.setenv('QALAM_FORCE', '1')
    assert binding.main(bypass_args) == 3
    bypass_report = json.loads(bypass_output.read_text(encoding='utf-8'))
    _assert_denied(bypass_report, 'bypass_env_detected')
    assert bypass_report['local_base'] is None


def test_cli_local_base_failure_emits_null_and_deny(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    target = tmp_path / 'mismatched-weights.bin'
    target.write_bytes(b'qalam-cli-mismatch-bytes')
    config_path, initializer_path, output = _cli_local_paths(
        tmp_path, fixture, _initializer()
    )
    args = _cli_args(fixture, config_path, initializer_path, output, local_base=str(target))
    assert binding.main(args) == 3
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_denied(report, 'local_base_digest_mismatch')
    assert report['local_base'] is None
    assert report['initializer_verification'] == 'declared_only'


def test_cli_local_base_is_raw_bytes_not_json_read(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    document = json.dumps({'kind': 'file', 'sha256': 'e' * 64}).encode('utf-8')
    target = tmp_path / 'declaration.json'
    target.write_bytes(document)
    config_path, initializer_path, output = _cli_local_paths(
        tmp_path, fixture, _local_initializer(document)
    )
    args = _cli_args(fixture, config_path, initializer_path, output, local_base=str(target))
    assert binding.main(args) == 0
    report = json.loads(output.read_text(encoding='utf-8'))
    _assert_match(report)
    assert report['local_base']['sha256'] == hashlib.sha256(document).hexdigest()


def test_local_fallback_is_sanitized_and_keeps_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    target = tmp_path / 'fallback-weights.bin'
    target.write_bytes(b'qalam-fallback-bytes')

    def _boom(*args: object, **kwargs: object) -> object:
        raise OSError(13, 'SENSITIVE-LOCAL-TEXT', str(target))

    monkeypatch.setattr(binding, '_verify_local_base', _boom)
    result = _local_call(fixture, str(target), _local_initializer(b'qalam-fallback-bytes'))
    _assert_denied(result, 'internal_error')
    assert result['config_sha256'] == binding._sha256_bytes(fixture['args']['config_bytes'])
    assert result['local_base'] is None
    assert len(result) == 21
    serialized = json.dumps(result, ensure_ascii=True)
    assert 'SENSITIVE' not in serialized
    assert str(target) not in serialized
    binding._canonical_bytes(result)


def test_local_scandir_failure_is_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture(tmp_path)
    tree = _write_local_tree(tmp_path / 'sanitized-tree', {'one.bin': b'one'})

    def spy_scandir(descriptor: int) -> Any:
        raise OSError(5, 'SENSITIVE-LOCAL-TEXT', str(tree))

    monkeypatch.setattr(binding.os, 'scandir', spy_scandir)
    result = _local_call(fixture, str(tree), _local_initializer(tree={'one.bin': b'one'}))
    _assert_denied(result, 'local_base_unreadable')
    assert result['local_base'] is None
    serialized = json.dumps(result, ensure_ascii=True)
    assert 'SENSITIVE' not in serialized
    assert str(tree) not in serialized
    binding._canonical_bytes(result)


def test_local_base_early_deny_still_emits_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-early-deny-bytes'
    target = tmp_path / 'early-deny.bin'
    target.write_bytes(payload)
    opened = _spy_open(monkeypatch)
    result = _local_call(
        fixture, str(target), _local_initializer(payload), config_bytes=b'{broken-json'
    )
    _assert_denied(result, 'config_json_invalid')
    assert result['local_base'] is None
    assert len(result) == 21
    assert result['initializer_verification'] == 'declared_only'
    assert opened == []
    assert str(target) not in json.dumps(result, ensure_ascii=True)


LOCAL_FAILURE_LEAK_CASES = (
    ('mismatch', 'file', 'local_base_digest_mismatch'),
    ('tree-required', 'tree', 'local_base_tree_digest_required'),
    ('tree-mismatch', 'declared-tree', 'local_base_tree_digest_mismatch'),
    ('empty-directory', 'hollow', 'local_base_empty_directory'),
    ('locked-name', 'locked-name', 'local_base_locked'),
    ('symlink-member', 'linked', 'local_base_symlink'),
)


@pytest.mark.parametrize(
    ('case', 'shape', 'code'),
    LOCAL_FAILURE_LEAK_CASES,
    ids=[item[0] for item in LOCAL_FAILURE_LEAK_CASES],
)
def test_local_failure_reports_never_leak_local_paths(
    tmp_path: Path, case: str, shape: str, code: str
) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-leak-check-bytes'
    files = {'secret-member.bin': payload}
    root = tmp_path / 'leak-root' / 'local-initializer'
    tree = _write_local_tree(root, files)
    target: Path = tree
    initializer = _initializer()
    if shape == 'file':
        target = tree / 'secret-member.bin'
    elif shape == 'tree':
        initializer = _initializer()
    elif shape == 'declared-tree':
        initializer = _initializer(tree_sha256='d' * 64)
    elif shape == 'hollow':
        (tree / 'hollow').mkdir()
        initializer = _local_initializer(tree=files)
    elif shape == 'locked-name':
        (tree / 'utrset').mkdir()
        initializer = _local_initializer(tree=files)
    elif shape == 'linked':
        (tree / 'linked').symlink_to(tmp_path, target_is_directory=True)
        initializer = _local_initializer(tree=files)
    result = _local_call(fixture, str(target), initializer)
    _assert_denied(result, code)
    assert result['local_base'] is None
    serialized = json.dumps(result, ensure_ascii=True)
    assert str(target) not in serialized
    assert str(root) not in serialized
    assert 'secret-member.bin' not in serialized
    assert 'leak-root' not in serialized
    binding._canonical_bytes(result)

def _ast_root_name(node: ast.AST) -> str:
    '''Resolve the leftmost name of an attribute/call chain.'''
    while isinstance(node, ast.Attribute):
        node = node.value
    while isinstance(node, ast.Call):
        node = node.func
        while isinstance(node, ast.Attribute):
            node = node.value
    if isinstance(node, ast.Name):
        return node.id
    return ''


def test_local_base_has_no_training_hook_or_deserialization() -> None:
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    forbidden_roots = {'qalam_ocr', 'torch'}
    forbidden_imports: list[str] = []
    dynamic_imports: list[str] = []
    deserialize_hooks: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] in forbidden_roots:
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            if module.split('.')[0] in forbidden_roots:
                forbidden_imports.append(module)
        elif isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ''
            )
            if name in {'__import__', 'import_module'} and node.args:
                target = node.args[0]
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    if target.value.split('.')[0] in forbidden_roots:
                        dynamic_imports.append(target.value)
            if name in {'load', 'loads', 'deserialize'}:
                root = _ast_root_name(func)
                if root in {'torch', 'pickle', 'joblib'} or 'torch' in root:
                    deserialize_hooks.append(root + '.' + name)
            if name == 'getattr' and node.args:
                root = _ast_root_name(node.args[0])
                if root in {'torch', 'pickle', 'joblib'} or 'torch' in root:
                    deserialize_hooks.append('getattr(' + root + ')')
                for argument in node.args[1:]:
                    if isinstance(argument, ast.Constant) and argument.value in {
                        'load',
                        'loads',
                        'deserialize',
                        'from_pretrained',
                    }:
                        deserialize_hooks.append('getattr(..., ' + str(argument.value) + ')')
    assert forbidden_imports == []
    assert dynamic_imports == []
    assert deserialize_hooks == []
    assert 'training_allowed' not in binding._LOCAL_BASE_KEYS
    assert 'training_allowed' not in binding._EXPECTED_REPORT_KEYS
    assert '--local-base' in binding._CLI_OPTIONS
    assert binding._INITIALIZER_OPTIONAL_KEYS == {'tree_sha256'}


def test_local_report_has_no_training_authorization_key(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-no-authorization-bytes'
    target = tmp_path / 'no-authorization.bin'
    target.write_bytes(payload)
    result = _local_call(fixture, str(target), _local_initializer(payload))
    _assert_match(result)
    _walk_report(result)
    serialized = json.dumps(result, ensure_ascii=True)
    assert 'training_allowed' not in serialized
    assert 'training_allowed' not in result['local_base']


# --- Phase 1 import boundary: package core and source-checkout shim ---------
#
# The validator moved from the standalone script into the independent
# qalam_train_guard package.  These tests pin the boundary: the script is a thin
# delegate to this checkout's core with the same callables and bytes, the package
# initializer stays lazy, and neither import path executes qalam_ocr or the
# training/crypto stack.

SHIM_NAME = 'qalam_train_input_binding_shim_under_test'
BLOCKED_IMPORT_ROOTS = (
    'qalam_ocr',
    'numpy',
    'PIL',
    'torch',
    'transformers',
    'peft',
    'trl',
    'cryptography',
    'datasets',
)
TRAINING_STACK_ROOTS = BLOCKED_IMPORT_ROOTS
LEGACY_PRIVATE_NAMES = (
    '_LOCKED_COLLECTIONS',
    '_LOCKED_PATH_COMPONENTS',
    '_STATIC_DENYLIST',
    '_BYPASS_ENV',
    '_CONFIG_FIELDS',
    '_STABLE_REPORT_KEYS',
    '_LOCAL_BASE_REPORT_KEYS',
    '_EXPECTED_REPORT_KEYS',
    '_PREFLIGHT_KEYS',
    '_INITIALIZER_KEYS',
    '_INITIALIZER_OPTIONAL_KEYS',
    '_CLI_OPTIONS',
    '_REQUIRED_CLI_OPTIONS',
    '_LOCAL_BASE_KEYS',
    '_LOCAL_BASE_MAX_FILES',
    '_LOCAL_BASE_MAX_DIRECTORIES',
    '_LOCAL_BASE_MAX_DEPTH',
    '_LOCAL_BASE_MAX_PATH_BYTES',
    '_sha256_bytes',
    '_sha256_canonical',
    '_canonical_bytes',
    '_json_bytes',
    '_local_tree_digest',
    '_read_hashed',
    '_validate_initializer',
    '_verify_local_base',
)
CORE_IMPORT_ROOTS = {
    '__future__',
    'collections',
    'errno',
    'hashlib',
    'json',
    'math',
    'os',
    'pathlib',
    're',
    'stat',
    'sys',
    'typing',
}


def _load_shim() -> Any:
    return _load_module(SHIM_NAME, SCRIPT)


def _clean_env(**overrides: str) -> dict[str, str]:
    '''Subprocess environment with any inherited PYTHONPATH removed.'''
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    env.update(overrides)
    return env


def _import_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or '').split('.')[0])
    return roots


def _probe(code: str, env: dict[str, str], cwd: Path, *argv: str) -> Any:
    # -S removes site-packages, so these probes prove the no-dependency import
    # boundary rather than inheriting whatever happens to be installed.
    process = subprocess.run(
        [sys.executable, '-S', '-c', code, *argv],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(cwd),
        env=env,
    )
    assert process.returncode == 0, process.stderr
    assert process.stderr == ''
    return json.loads(process.stdout)


SHIM_PROBE = (
    'import json, runpy, sys; '
    'module = runpy.run_path(sys.argv[1], run_name="shim_probe"); '
    'heavy = sorted({name.split(".")[0] for name in sys.modules '
    'if name.split(".")[0] in (' + repr(BLOCKED_IMPORT_ROOTS) + ')}); '
    'print(json.dumps({"core": module["_core"].__file__, '
    '"same": [module["bind_training_inputs"] is module["_core"].bind_training_inputs, '
    'module["main"] is module["_core"].main], '
    '"heavy": heavy, '
    '"no_site": sys.flags.no_site, '
    '"site_packages": [p for p in sys.path '
    'if "site-packages" in p or "dist-packages" in p], '
    '"script": [name for name in sys.modules if "qalam_train_input_binding" in name]}))'
)

CORE_PROBE = (
    'import importlib, json, sys; '
    'sys.path.insert(0, sys.argv[1]); '
    'import qalam_train_guard; '
    'roots = ' + repr(BLOCKED_IMPORT_ROOTS) + '; '
    'before_heavy = sorted({name.split(".")[0] for name in sys.modules '
    'if name.split(".")[0] in roots}); '
    'before_binding = "qalam_train_guard.binding" in sys.modules; '
    'module = importlib.import_module("qalam_train_guard.binding"); '
    'heavy = sorted({name.split(".")[0] for name in sys.modules '
    'if name.split(".")[0] in roots}); '
    'print(json.dumps({"core": module.__file__, "heavy": heavy, '
    '"initializer": {"binding": before_binding, "heavy": before_heavy}, '
    '"no_site": sys.flags.no_site, '
    '"site_packages": [p for p in sys.path '
    'if "site-packages" in p or "dist-packages" in p], '
    '"script": [name for name in sys.modules if "qalam_train_input_binding" in name], '
    '"public": [callable(module.bind_training_inputs), callable(module.main)], '
    '"all": list(module.__all__)}))'
)


def test_script_shim_exports_core_callables_and_delegates_private_reads() -> None:
    shim = _load_shim()
    assert Path(shim.__file__).resolve() == SCRIPT.resolve()
    assert shim.__all__ == ['bind_training_inputs', 'main']
    assert shim._core is binding
    assert shim.bind_training_inputs is binding.bind_training_inputs
    assert shim.main is binding.main
    # Shared module objects keep the legacy os/stat monkeypatch surface live.
    assert shim.os is binding.os
    assert shim.stat is binding.stat
    for name in LEGACY_PRIVATE_NAMES:
        assert getattr(shim, name) is getattr(binding, name), name
    missing = '_helper_that_never_existed'
    with pytest.raises(AttributeError, match='has no attribute'):
        getattr(shim, missing)


def test_script_shim_and_core_produce_identical_reports(tmp_path: Path) -> None:
    fixture = _make_fixture(tmp_path)
    payload = b'qalam-shim-parity-bytes'
    target = tmp_path / 'shim-weights.bin'
    target.write_bytes(payload)
    tree = _write_local_tree(tmp_path / 'shim-tree', LOCAL_TREE_FILES)
    shim = _load_shim()
    cases = (
        ('match', {}, 'match'),
        ('config-deny', {'config_bytes': b'{broken-json'}, 'deny'),
        (
            'preflight-bound',
            {'initializer_asset_id': 'initializer-asset', 'preflight_result': _preflight()},
            'match',
        ),
        ('local-file-deny', {'local_base': str(target)}, 'deny'),
        (
            'local-tree-match',
            {'local_base': str(tree), 'initializer': _local_initializer(tree=LOCAL_TREE_FILES)},
            'match',
        ),
        ('expected-mismatch', {'expected': {'binding_sha256': 'f' * 64}}, 'deny'),
    )
    for case, overrides, decision in cases:
        args = dict(fixture['args'])
        args.update(overrides)
        core_report = binding.bind_training_inputs(**args)
        shim_report = shim.bind_training_inputs(**args)
        assert shim_report['decision'] == decision, case
        assert shim_report == core_report, case
        assert binding._canonical_bytes(shim_report) == binding._canonical_bytes(core_report)
        assert binding._json_bytes(shim_report) == binding._json_bytes(core_report)
        _walk_report(shim_report)


def test_script_shim_imports_this_checkouts_core_without_pythonpath(tmp_path: Path) -> None:
    probe = _probe(SHIM_PROBE, _clean_env(), tmp_path, str(SCRIPT))
    assert Path(probe['core']).resolve() == SOURCE.resolve()
    assert probe['same'] == [True, True]
    assert probe['heavy'] == []
    assert probe['no_site'] == 1
    assert probe['site_packages'] == []
    assert probe['script'] == []


def test_fresh_core_import_pulls_no_training_or_crypto_stack(tmp_path: Path) -> None:
    probe = _probe(CORE_PROBE, _clean_env(), tmp_path, str(ROOT / 'src'))
    assert Path(probe['core']).resolve() == SOURCE.resolve()
    # Importing the package initializer must not eagerly load the validator or
    # any qalam_ocr/third-party module.
    assert probe['initializer'] == {'binding': False, 'heavy': []}
    assert probe['heavy'] == []
    assert probe['no_site'] == 1
    assert probe['site_packages'] == []
    assert probe['script'] == []
    assert probe['public'] == [True, True]
    assert probe['all'] == ['bind_training_inputs', 'main']


def test_library_never_imports_the_script() -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / 'src').rglob('*.py'))
        if 'qalam_train_input_binding' in path.read_text(encoding='utf-8')
    ]
    assert offenders == []
    # The core is pure standard library: no qalam_ocr package import, no heavy
    # stack, and no deserialization hook.  The package initializer is lazy and
    # imports nothing at all.
    assert _import_roots(SOURCE) <= CORE_IMPORT_ROOTS
    assert _import_roots(PACKAGE_INIT) == set()
    source = SOURCE.read_text(encoding='utf-8')
    for forbidden in ('import torch', 'from torch', 'torch.load', 'pickle', 'cryptography'):
        assert forbidden not in source


def test_script_shim_source_is_a_thin_delegate_with_no_training_imports() -> None:
    source = SCRIPT.read_text(encoding='utf-8')
    assert _import_roots(SCRIPT) <= {'__future__', 'importlib', 'sys', 'pathlib', 'typing'}
    for forbidden in (
        'torch',
        'transformers',
        'peft',
        'trl',
        'cryptography',
        'pickle',
        'spec_from_file_location',
        'training_allowed',
        'qalam_clean_room_preflight',
    ):
        assert forbidden not in source
    assert "importlib.import_module('qalam_train_guard.binding')" in source
    assert 'bind_training_inputs = _core.bind_training_inputs' in source
    assert 'main = _core.main' in source
    assert source.count('raise SystemExit(main())') == 1


CLI_SHIM_CASES = (
    ('match', 'match', 0),
    ('late-config-deny', 'broken-config', 3),
    ('early-usage-deny', 'usage', 2),
)


@pytest.mark.parametrize(
    ('case', 'mode', 'expected'),
    CLI_SHIM_CASES,
    ids=[item[0] for item in CLI_SHIM_CASES],
)
def test_script_shim_cli_matches_core_exit_codes_and_bytes(
    tmp_path: Path, case: str, mode: str, expected: int
) -> None:
    fixture = _make_fixture(tmp_path)
    config_path, initializer_path, _unused = _cli_paths(tmp_path, fixture)
    core_output = tmp_path / ('core-' + case + '.json')
    shim_output = tmp_path / ('shim-' + case + '.json')
    if mode == 'usage':
        core_args = ['--output', str(core_output), '--stage', 'bogus']
        shim_args = ['--output', str(shim_output), '--stage', 'bogus']
    else:
        if mode == 'broken-config':
            config_path.write_bytes(b'{broken-json')
        core_args = _cli_args(fixture, config_path, initializer_path, core_output)
        shim_args = _cli_args(fixture, config_path, initializer_path, shim_output)
    assert binding.main(core_args) == expected
    process = subprocess.run(
        [sys.executable, '-S', str(SCRIPT), *shim_args],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(tmp_path),
        env=_clean_env(),
    )
    assert process.returncode == expected, process.stderr
    assert process.stdout == ''
    assert process.stderr == ''
    shim_bytes = shim_output.read_bytes()
    assert shim_bytes == core_output.read_bytes()
    assert stat.S_IMODE(shim_output.stat().st_mode) == 0o600
    report = json.loads(shim_bytes.decode('utf-8'))
    assert shim_bytes == (
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + chr(10)
    ).encode('utf-8')
    assert report['decision'] == ('match' if expected == 0 else 'deny')
    assert 'training_allowed' not in shim_bytes.decode('utf-8')
