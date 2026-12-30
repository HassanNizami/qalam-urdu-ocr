'''Focused synthetic tests for the Phase 2 effective-config artifact.'''

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / 'src' / 'qalam_train_guard' / 'effective_config.py'
PACKAGE_INIT = ROOT / 'src' / 'qalam_train_guard' / '__init__.py'

binding = importlib.import_module('qalam_train_guard.binding')
effective = importlib.import_module('qalam_train_guard.effective_config')

BASE = '/work/qalam'
HOME = '/home/qalam-user'
DATA = '/work/qalam/data'
SYNTH_A = '/work/qalam/synth-a'
SYNTH_B = '/work/qalam/synth-b'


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


FIELD_CASES = (
    ('model_id', 'org/other-model'),
    ('output_dir', 'runs/other'),
    ('epochs', 3.0),
    ('max_steps', 12),
    ('lr', 0.0003),
    ('batch_size', 2),
    ('grad_accum', 4),
    ('lora_r', 8),
    ('lora_alpha', 64),
    ('lora_dropout', 0.1),
    ('lora_scope', 'full_attn'),
    ('grad_clip', 0.5),
    ('projector_lr', 0.01),
    ('synthetic_ratio', 0.25),
    ('lora_r_llm', 32),
    ('lora_r_vision', 8),
    ('self_train_round', 2),
    ('max_seq_len', 1024),
    ('bf16', False),
    ('precision', 'bf16'),
    ('gradient_checkpointing', False),
    ('seed', 7),
    ('resume_from', '/work/qalam/checkpoints/prior'),
    ('resume_state', '/work/qalam/checkpoints/prior/train_state.pt'),
    ('total_steps', 100),
    ('limit', 20),
    ('max_chars', 800),
    ('real_repeat', 2),
    ('augment', False),
    ('scan_augment', True),
    ('freeze_vision', False),
    ('loop', 'trainer'),
    ('warmup_steps', 50),
    ('save_steps', 100),
    ('log_steps', 5),
    ('num_workers', 2),
    ('scaler_init_scale', 1.0),
)
assert {key for key, _ in FIELD_CASES} == set(binding._CONFIG_FIELDS)


def _build(
    config: dict[str, Any] | None = None,
    *,
    stage: str = 'sft',
    data_root: object = DATA,
    synth_roots: object = (SYNTH_B, SYNTH_A),
    base_dir: object = BASE,
    home_dir: object = HOME,
) -> dict[str, Any]:
    return effective.build_effective_config(
        _config() if config is None else config,
        stage=stage,
        data_root=data_root,
        synth_roots=synth_roots,
        base_dir=base_dir,
        home_dir=home_dir,
    )


def _canonical(value: object) -> bytes:
    return binding._canonical_bytes(value)


def _raw_artifact(**overrides: Any) -> dict[str, Any]:
    artifact = json.loads(effective.canonical_effective_config_bytes(_build()))
    artifact.update(overrides)
    return artifact


def _parse_raw(value: object) -> dict[str, Any]:
    return effective.parse_effective_config(_canonical(value))


def _assert_code(call: Any, code: str) -> effective.EffectiveConfigError:
    with pytest.raises(effective.EffectiveConfigError) as caught:
        call()
    assert caught.value.reason_code == code
    assert str(caught.value) == code
    return caught.value


def _walk_keys(value: object) -> list[str]:
    keys: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(key)
            keys.extend(_walk_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.extend(_walk_keys(item))
    return keys


def _runtime_spec(artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        key: artifact[key]
        for key in (
            'schema_version',
            'stage',
            'data_root',
            'synth_roots',
            'config',
            'resume_mode',
        )
    }


def test_exact_artifact_keys_schema_and_both_stages() -> None:
    for stage in ('sft', 'grpo'):
        artifact = _build(stage=stage)
        assert set(artifact) == {
            'schema_version',
            'stage',
            'data_root',
            'synth_roots',
            'config',
            'resume_mode',
            'effective_config_sha256',
            'runtime_spec_sha256',
        }
        assert artifact['schema_version'] == 'qalam-effective-train-config/1'
        assert artifact['stage'] == stage
        assert artifact['data_root'] == DATA
        assert artifact['synth_roots'] == [SYNTH_A, SYNTH_B]
        assert artifact['resume_mode'] == 'none'
        assert effective.parse_effective_config(_canonical(artifact)) == artifact


def test_independent_digest_recomputation_and_round_trip() -> None:
    artifact = _build()
    assert artifact['config'] == _config(output_dir=f'{BASE}/checkpoints/qalam-sft')
    assert artifact['effective_config_sha256'] == binding._sha256_canonical(artifact['config'])
    assert artifact['runtime_spec_sha256'] == binding._sha256_canonical(_runtime_spec(artifact))

    full = effective.canonical_effective_config_bytes(artifact)
    assert full == binding._canonical_bytes(artifact)
    assert effective.effective_config_sha256(artifact) == hashlib.sha256(full).hexdigest()
    assert effective.effective_config_sha256(artifact) != artifact['effective_config_sha256']
    assert effective.effective_config_sha256(artifact) != artifact['runtime_spec_sha256']
    assert effective.parse_effective_config(full) == artifact


@pytest.mark.parametrize(
    'position', ('data_root', 'synth_roots', 'output_dir', 'model_id')
)
def test_replacement_character_round_trips_in_all_four_positions(position: str) -> None:
    replacement = chr(0xFFFD)
    config = _config()
    kwargs: dict[str, Any] = {}
    if position == 'data_root':
        kwargs['data_root'] = f'{BASE}/data{replacement}'
        expected = kwargs['data_root']
    elif position == 'synth_roots':
        kwargs['synth_roots'] = (f'{BASE}/synth{replacement}',)
        expected = list(kwargs['synth_roots'])
    elif position == 'output_dir':
        config = _config(output_dir=f'runs/output{replacement}')
        expected = f'{BASE}/runs/output{replacement}'
    else:
        config = _config(model_id=f'org/model{replacement}')
        expected = f'org/model{replacement}'

    artifact = _build(config, **kwargs)
    payload = effective.canonical_effective_config_bytes(artifact)
    assert payload.decode('utf-8').count(replacement) >= 1
    assert effective.parse_effective_config(payload) == artifact
    if position in ('data_root', 'synth_roots'):
        assert artifact[position] == expected
    else:
        assert artifact['config'][position] == expected


def test_no_authorization_or_training_permission_fields_at_any_depth() -> None:
    artifact = _build(
        _config(
            resume_from=f'{BASE}/checkpoints/prior',
            resume_state=f'{BASE}/checkpoints/prior/train_state.pt',
        )
    )
    assert 'training_allowed' not in _walk_keys(artifact)
    payload = effective.canonical_effective_config_bytes(artifact)
    assert b'training_allowed' not in payload
    assert b'safe_checkpoint' not in payload
    assert artifact['resume_mode'] == 'legacy_unsafe'


def test_full_artifact_digest_changes_for_distinct_valid_artifacts() -> None:
    first = _build()
    variants = (
        _build(stage='grpo'),
        _build(data_root=f'{BASE}/other-data'),
        _build(synth_roots=(SYNTH_A,)),
        _build(_config(epochs=4.0)),
        _build(_config(resume_from=f'{BASE}/previous')),
    )
    digests = {effective.effective_config_sha256(item) for item in (first, *variants)}
    assert len(digests) == len(variants) + 1
    runtime_digests = {
        item['runtime_spec_sha256'] for item in (first, *variants)
    }
    assert len(runtime_digests) == len(variants) + 1


@pytest.mark.parametrize(('field', 'value'), FIELD_CASES, ids=[case[0] for case in FIELD_CASES])
def test_overlay_covers_every_config_field_and_matches_train_config_parity(
    field: str, value: object
) -> None:
    from qalam_ocr.train.config import TrainConfig

    base = TrainConfig().to_dict()
    expected = TrainConfig.from_args({field: value}, base=TrainConfig()).to_dict()
    actual = effective.overlay_train_config(base, {field: value})
    assert actual == expected
    assert actual[field] == value
    assert actual is not base


@pytest.mark.parametrize(('field', 'value'), FIELD_CASES, ids=[case[0] for case in FIELD_CASES])
def test_every_config_field_mutation_changes_runtime_digest(field: str, value: object) -> None:
    base_config = _config(
        output_dir=f'{BASE}/runs/base',
        resume_from=f'{BASE}/checkpoints/parent',
        resume_state=f'{BASE}/checkpoints/parent/train_state.pt',
    )
    baseline = _build(base_config)
    mutated_config = effective.overlay_train_config(base_config, {field: value})
    changed = _build(mutated_config)
    assert changed['runtime_spec_sha256'] != baseline['runtime_spec_sha256']
    assert changed['effective_config_sha256'] != baseline['effective_config_sha256']
    assert effective.parse_effective_config(_canonical(changed)) == changed


def test_overlay_none_preserves_base_and_never_mutates_inputs() -> None:
    base = _config(limit=17, resume_from=f'{BASE}/parent', max_chars=None)
    overlays = {'limit': None, 'epochs': None, 'resume_from': None, 'batch_size': 3}
    base_before = copy.deepcopy(base)
    overlays_before = copy.deepcopy(overlays)
    result = effective.overlay_train_config(base, overlays)
    assert result['limit'] == 17
    assert result['resume_from'] == f'{BASE}/parent'
    assert result['max_chars'] is None
    assert result['batch_size'] == 3
    assert result is not base
    assert base == base_before
    assert overlays == overlays_before
    assert effective.overlay_train_config(base, None) == base
    assert effective.overlay_train_config(base, None) is not base


@pytest.mark.parametrize(
    ('base', 'overlays', 'code'),
    (
        ([], None, 'config_not_object'),
        ({**_config(), 'unknown': 1}, None, 'config_fields_invalid'),
        ({key: value for key, value in _config().items() if key != 'seed'}, None,
         'config_fields_invalid'),
        (_config(), 'not-a-mapping', 'overlays_not_mapping'),
        (_config(), {'unknown': 1}, 'overlay_unknown_field'),
        (_config(), {'epochs': '2.0'}, 'config_type_invalid'),
        (_config(), {'batch_size': 0}, 'config_value_invalid'),
        (_config(), {'limit': 1.0}, 'config_type_invalid'),
        (_config(), {'bf16': 1}, 'config_type_invalid'),
    ),
)
def test_overlay_rejects_malformed_shapes(
    base: object, overlays: object, code: str
) -> None:
    _assert_code(lambda: effective.overlay_train_config(base, overlays), code)


def test_relative_absolute_home_and_lexical_path_normalization() -> None:
    config = _config(
        output_dir='runs/./sft',
        resume_from='~/checkpoints/parent',
        resume_state='~/checkpoints/parent/train_state.pt',
    )
    artifact = _build(
        config,
        data_root='data/./train',
        synth_roots=('~/synth/./b', '/work/qalam/synth-a'),
        base_dir='/work/./qalam',
        home_dir='/home/./qalam-user',
    )
    assert artifact['data_root'] == f'{DATA}/train'
    assert artifact['synth_roots'] == [f'{HOME}/synth/b', SYNTH_A]
    assert artifact['config']['output_dir'] == f'{BASE}/runs/sft'
    assert artifact['config']['resume_from'] == f'{HOME}/checkpoints/parent'
    assert artifact['config']['resume_state'] == (
        f'{HOME}/checkpoints/parent/train_state.pt'
    )

    equivalent = _build(
        config,
        data_root='data/other/../train',
        synth_roots=('/work/qalam/synth-a/', '~/synth/b'),
        base_dir='/work/qalam/',
        home_dir='/home/qalam-user/',
    )
    assert _canonical(equivalent) == _canonical(artifact)


def test_relative_base_and_home_changes_affect_runtime_digest() -> None:
    relative = _build(data_root='data', synth_roots=('synth-a',))
    changed_base = _build(
        data_root='data', synth_roots=('synth-a',), base_dir='/other/qalam'
    )
    assert relative['runtime_spec_sha256'] != changed_base['runtime_spec_sha256']

    absolute = _build(
        _config(
            output_dir=f'{BASE}/runs/sft',
            resume_from=f'{HOME}/checkpoints/parent',
        ),
        data_root=DATA,
        synth_roots=(SYNTH_A,),
        base_dir='/irrelevant/one',
    )
    changed_absolute = _build(
        _config(
            output_dir=f'{BASE}/runs/sft',
            resume_from=f'{HOME}/checkpoints/parent',
        ),
        data_root=DATA,
        synth_roots=(SYNTH_A,),
        base_dir='/irrelevant/two',
        home_dir='/irrelevant/home',
    )
    assert absolute['runtime_spec_sha256'] == changed_absolute['runtime_spec_sha256']

    home = _build(_config(output_dir='~/runs/sft'), data_root=DATA, synth_roots=())
    other_home = _build(
        _config(output_dir='~/runs/sft'),
        data_root=DATA,
        synth_roots=(),
        home_dir='/home/other-user',
    )
    assert home['runtime_spec_sha256'] != other_home['runtime_spec_sha256']


def test_absolute_paths_ignore_base_and_bare_tilde_uses_home() -> None:
    artifact = _build(
        _config(output_dir='/absolute/run', resume_from='~', resume_state='/state'),
        data_root='/absolute/data',
        synth_roots=('/absolute/synth',),
        base_dir='/one',
        home_dir='/home/one',
    )
    assert artifact['config']['output_dir'] == '/absolute/run'
    assert artifact['config']['resume_from'] == '/home/one'
    assert artifact['config']['resume_state'] == '/state'


@pytest.mark.parametrize(
    ('kwargs', 'code'),
    (
        ({'base_dir': ''}, 'base_dir_invalid'),
        ({'base_dir': 'relative/path'}, 'base_dir_invalid'),
        ({'base_dir': '~/base'}, 'base_dir_invalid'),
        ({'base_dir': '~user/base'}, 'base_dir_invalid'),
        ({'base_dir': '/work/\x00bad'}, 'base_dir_invalid'),
        ({'base_dir': '/work/\ud800'}, 'base_dir_invalid'),
        ({'base_dir': 7}, 'base_dir_invalid'),
        ({'home_dir': ''}, 'home_dir_invalid'),
        ({'home_dir': 'relative/home'}, 'home_dir_invalid'),
        ({'home_dir': '~user/home'}, 'home_dir_invalid'),
        ({'home_dir': '/home/\ud800'}, 'home_dir_invalid'),
        ({'data_root': ''}, 'data_root_invalid'),
        ({'data_root': '~user/data'}, 'data_root_invalid'),
        ({'data_root': '/data/\x00bad'}, 'data_root_invalid'),
        ({'data_root': 7}, 'data_root_invalid'),
        ({'synth_roots': ('',)}, 'synth_root_invalid'),
        ({'synth_roots': (3,)}, 'synth_root_invalid'),
        ({'synth_roots': ('/synth/\x00bad',)}, 'synth_root_invalid'),
        ({'synth_roots': ('/synth/\ud800',)}, 'synth_root_invalid'),
        ({'synth_roots': 'not-a-list'}, 'synth_roots_invalid'),
        ({'synth_roots': b'/synth'}, 'synth_roots_invalid'),
        ({'synth_roots': {SYNTH_A}}, 'synth_roots_invalid'),
    ),
)
def test_invalid_path_inputs_reject_without_leaking_values(
    kwargs: dict[str, object], code: str
) -> None:
    secret = 'super-secret-value'
    if 'data_root' in kwargs and 'data_root' not in ('',):
        kwargs = dict(kwargs)
        kwargs['data_root'] = f'/secret/{secret}\x00'
    elif 'synth_roots' in kwargs and code == 'synth_root_invalid':
        kwargs = dict(kwargs)
        kwargs['synth_roots'] = (f'/secret/{secret}\x00',)
    error = _assert_code(lambda: _build(**kwargs), code)
    rendered = repr(error) + str(error)
    assert secret not in rendered
    assert '\x00' not in rendered
    assert error.__cause__ is None
    assert '\n' not in rendered


def test_invalid_config_output_and_resume_paths_reject() -> None:
    for key in ('output_dir', 'resume_from', 'resume_state'):
        config = _config()
        config[key] = '/secret/value\x00'
        if key == 'resume_state':
            config['resume_from'] = f'{BASE}/parent'
        _assert_code(lambda config=config: _build(config), 'config_path_invalid')


def test_resume_declarations_and_legacy_unsafe_semantics() -> None:
    none = _build()
    assert none['resume_mode'] == 'none'
    assert none['config']['resume_from'] is None
    assert none['config']['resume_state'] is None

    adapter = _build(_config(resume_from='checkpoints/parent'))
    assert adapter['resume_mode'] == 'legacy_unsafe'
    assert adapter['config']['resume_from'] == f'{BASE}/checkpoints/parent'
    assert adapter['config']['resume_state'] is None

    both = _build(
        _config(resume_from='checkpoints/parent', resume_state='checkpoints/state.pt')
    )
    assert both['resume_mode'] == 'legacy_unsafe'
    assert both['config']['resume_state'] == f'{BASE}/checkpoints/state.pt'

    _assert_code(
        lambda: _build(_config(resume_state='checkpoints/state.pt')),
        'resume_state_without_resume_from',
    )


def test_resume_mode_mutation_is_covered_by_runtime_digest() -> None:
    none = _build()
    legacy = _build(_config(resume_from=f'{BASE}/parent'))
    assert none['runtime_spec_sha256'] != legacy['runtime_spec_sha256']


def test_synthetic_roots_are_sorted_unique_and_order_independent() -> None:
    first = _build(synth_roots=(SYNTH_B, SYNTH_A))
    second = _build(synth_roots=(SYNTH_A, SYNTH_B))
    assert first['synth_roots'] == [SYNTH_A, SYNTH_B]
    assert _canonical(first) == _canonical(second)
    assert first['runtime_spec_sha256'] == second['runtime_spec_sha256']
    assert _build(synth_roots=())['synth_roots'] == []
    assert _build(synth_roots=[])['synth_roots'] == []


@pytest.mark.parametrize(
    ('roots', 'code'),
    (
        (('/work/qalam/synth-a', '/work/qalam/synth-a/'), 'synth_roots_duplicate'),
        (('/work/qalam/synth-a', '/work/qalam/./synth-a'), 'synth_roots_duplicate'),
        (('/work/qalam/synth', '/work/qalam/synth/nested'), 'synth_roots_overlap'),
        (('/work/qalam/synth/nested', '/work/qalam/synth'), 'synth_roots_overlap'),
        ((DATA,), 'synth_roots_overlap'),
        ((f'{DATA}/nested',), 'synth_roots_overlap'),
        (('/work/qalam',), 'synth_roots_overlap'),
        (('/',), 'synth_roots_overlap'),
    ),
)
def test_synthetic_root_duplicate_and_overlap_rejection(
    roots: tuple[str, ...], code: str
) -> None:
    _assert_code(lambda: _build(synth_roots=roots), code)


def test_artifact_paths_are_required_absolute_and_normalized() -> None:
    artifact = _build()
    cases = (
        ('data_root', 'relative/data'),
        ('data_root', '/work/qalam/./data'),
        ('data_root', '~/data'),
    )
    for key, value in cases:
        raw = copy.deepcopy(artifact)
        raw[key] = value
        _assert_code(lambda raw=raw: _parse_raw(raw), 'artifact_data_root_invalid')

    raw = copy.deepcopy(artifact)
    raw['config']['output_dir'] = 'relative/out'
    _assert_code(lambda: _parse_raw(raw), 'artifact_path_invalid')

    raw = copy.deepcopy(artifact)
    raw['synth_roots'] = [SYNTH_A, f'{SYNTH_B}/']
    _assert_code(lambda: _parse_raw(raw), 'artifact_synth_roots_invalid')


@pytest.mark.parametrize(
    ('kwargs', 'code'),
    (
        ({'base_dir': '//tmp/root'}, 'base_dir_invalid'),
        ({'home_dir': '//tmp/home'}, 'home_dir_invalid'),
        ({'data_root': '//tmp/data'}, 'data_root_invalid'),
        ({'synth_roots': ('//tmp/synth',)}, 'synth_root_invalid'),
        ({'config': _config(output_dir='//tmp/out')}, 'config_path_invalid'),
        ({'config': _config(resume_from='//tmp/previous')}, 'config_path_invalid'),
        (
            {
                'config': _config(
                    resume_from=f'{BASE}/previous',
                    resume_state='//tmp/previous/train_state.pt',
                )
            },
            'config_path_invalid',
        ),
    ),
    ids=(
        'base-dir',
        'home-dir',
        'data-root',
        'synth-root',
        'output-dir',
        'resume-from',
        'resume-state',
    ),
)
def test_exactly_two_leading_slashes_reject_in_every_input_path_position(
    kwargs: dict[str, object], code: str
) -> None:
    error = _assert_code(lambda: _build(**kwargs), code)
    assert '//tmp' not in repr(error)


@pytest.mark.parametrize(
    ('data_root', 'synth_roots', 'code'),
    (
        ('/tmp/root', ('/tmp/root', '//tmp/root'), 'synth_root_invalid'),
        ('/tmp/root', ('/tmp/root/child', '//tmp/root'), 'synth_root_invalid'),
        ('/tmp/root', ('/tmp/root/child', '//tmp/root/child'), 'synth_root_invalid'),
        ('/tmp/root', ('//tmp/root',), 'synth_root_invalid'),
        ('//tmp/root', ('/tmp/root/child',), 'data_root_invalid'),
        ('//tmp/root', ('/tmp/other',), 'data_root_invalid'),
    ),
    ids=(
        'duplicate-alias',
        'nested-alias',
        'pairwise-alias',
        'data-root-containment-alias',
        'double-slash-data-root',
        'double-slash-data-root-unrelated',
    ),
)
def test_double_leading_slash_alias_cannot_bypass_root_isolation(
    data_root: str, synth_roots: tuple[str, ...], code: str
) -> None:
    _assert_code(
        lambda: _build(data_root=data_root, synth_roots=synth_roots),
        code,
    )

    # The ordinary single-slash spellings still hit the documented isolation
    # checks, proving the alias cases above are rejected for the alias itself.
    _assert_code(
        lambda: _build(data_root='/tmp/root', synth_roots=('/tmp/root',)),
        'synth_roots_overlap',
    )
    _assert_code(
        lambda: _build(data_root='/tmp/root', synth_roots=('/tmp/root/child',)),
        'synth_roots_overlap',
    )
    _assert_code(
        lambda: _build(
            data_root='/tmp/root',
            synth_roots=('/tmp/root/a', '/tmp/root/a/b'),
        ),
        'synth_roots_overlap',
    )
    _assert_code(
        lambda: _build(
            data_root='/tmp/root',
            synth_roots=('/tmp/root/a', '/tmp/root/a/'),
        ),
        'synth_roots_duplicate',
    )


def test_three_or_more_leading_slashes_canonicalize_to_one() -> None:
    config = _config(
        output_dir='out',
        resume_from='~/previous',
        resume_state='~/previous/train_state.pt',
    )
    for base_dir, home_dir in (
        ('///tmp/root', '///tmp/home'),
        ('////tmp/root', '////tmp/home'),
        ('/////tmp/root', '/////tmp/home'),
    ):
        artifact = _build(
            config,
            data_root='data',
            synth_roots=('synth-a',),
            base_dir=base_dir,
            home_dir=home_dir,
        )
        assert artifact['data_root'] == '/tmp/root/data'
        assert artifact['synth_roots'] == ['/tmp/root/synth-a']
        assert artifact['config']['output_dir'] == '/tmp/root/out'
        assert artifact['config']['resume_from'] == '/tmp/home/previous'
        assert artifact['config']['resume_state'] == (
            '/tmp/home/previous/train_state.pt'
        )
        assert artifact['runtime_spec_sha256'] == _build(
            config,
            data_root='data',
            synth_roots=('synth-a',),
            base_dir='/tmp/root',
            home_dir='/tmp/home',
        )['runtime_spec_sha256']

    absolute = _build(
        data_root='///tmp/data',
        synth_roots=('///tmp/synth',),
        base_dir='/tmp/root',
        home_dir='/tmp/home',
    )
    assert absolute['data_root'] == '/tmp/data'
    assert absolute['synth_roots'] == ['/tmp/synth']
    assert _canonical(absolute) == _canonical(
        _build(
            data_root='/tmp/data',
            synth_roots=('/tmp/synth',),
            base_dir='/tmp/root',
            home_dir='/tmp/home',
        )
    )


@pytest.mark.parametrize(
    ('mutator', 'code'),
    (
        (lambda raw: raw.update({'data_root': '//tmp/data'}),
         'artifact_data_root_invalid'),
        (lambda raw: raw.update({'data_root': '///tmp/data'}),
         'artifact_data_root_invalid'),
        (lambda raw: raw['synth_roots'].__setitem__(0, '//tmp/synth'),
         'artifact_synth_roots_invalid'),
        (lambda raw: raw['synth_roots'].__setitem__(0, '///tmp/synth'),
         'artifact_synth_roots_invalid'),
        (lambda raw: raw['config'].update({'output_dir': '//tmp/out'}),
         'artifact_path_invalid'),
        (lambda raw: raw['config'].update({'output_dir': '///tmp/out'}),
         'artifact_path_invalid'),
        (lambda raw: raw['config'].update({'resume_from': '//tmp/previous'}),
         'artifact_path_invalid'),
        (
            lambda raw: raw['config'].update(
                {'resume_from': '/tmp/previous', 'resume_state': '//tmp/state.pt'}
            ),
            'artifact_path_invalid',
        ),
    ),
    ids=(
        'artifact-data-root-double',
        'artifact-data-root-triple',
        'artifact-synth-root-double',
        'artifact-synth-root-triple',
        'artifact-output-dir-double',
        'artifact-output-dir-triple',
        'artifact-resume-from-double',
        'artifact-resume-state-double',
    ),
)
def test_parsed_artifacts_cannot_retain_double_or_unnormalized_slash_forms(
    mutator: Any, code: str
) -> None:
    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    mutator(raw)
    _assert_code(lambda: _parse_raw(raw), code)

    valid = _build()
    parsed = effective.parse_effective_config(_canonical(valid))
    assert parsed['data_root'] == DATA
    assert parsed['synth_roots'] == [SYNTH_A, SYNTH_B]
    payload = effective.canonical_effective_config_bytes(parsed)
    assert effective.parse_effective_config(payload) == parsed
    for path in (
        parsed['data_root'],
        *parsed['synth_roots'],
        parsed['config']['output_dir'],
    ):
        assert not path.startswith('//')


def test_no_filesystem_current_directory_or_environment_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError('filesystem/environment probe attempted')

    for name in (
        'stat',
        'lstat',
        'access',
        'readlink',
        'open',
        'scandir',
        'listdir',
        'getcwd',
        'getenv',
        'getenvb',
    ):
        monkeypatch.setattr(effective.os, name, forbidden)
    for name in ('abspath', 'realpath', 'expanduser', 'expandvars'):
        monkeypatch.setattr(effective.os.path, name, forbidden)

    artifact = _build(
        _config(output_dir='runs/./out', resume_from='~/parent', resume_state='~/state'),
        data_root='data/./train',
        synth_roots=('~/synth/./b', '/work/qalam/synth-a'),
    )
    payload = effective.canonical_effective_config_bytes(artifact)
    assert effective.parse_effective_config(payload) == artifact
    assert effective.effective_config_sha256(artifact) == hashlib.sha256(payload).hexdigest()
    assert effective.overlay_train_config(_config(), {'epochs': 3.0})['epochs'] == 3.0


@pytest.mark.parametrize(
    ('mutator', 'code'),
    (
        (lambda raw: raw.update({'unknown': 1}), 'artifact_fields_invalid'),
        (lambda raw: raw.pop('stage'), 'artifact_fields_invalid'),
        (lambda raw: raw.update({'schema_version': 'other/1'}), 'artifact_schema_invalid'),
        (lambda raw: raw.update({'stage': 'dry-run'}), 'artifact_stage_invalid'),
        (lambda raw: raw.update({'stage': 'train'}), 'artifact_stage_invalid'),
        (lambda raw: raw.update({'resume_mode': 'safe_checkpoint'}),
         'artifact_resume_mode_invalid'),
        (lambda raw: raw.update({'resume_mode': 'legacy_unsafe'}),
         'artifact_resume_mode_invalid'),
        (lambda raw: raw.update({'effective_config_sha256': '0' * 64}),
         'artifact_config_digest_invalid'),
        (lambda raw: raw.update({'runtime_spec_sha256': '0' * 64}),
         'artifact_runtime_digest_invalid'),
        (lambda raw: raw.update({'effective_config_sha256': 7}), 'artifact_digest_invalid'),
        (lambda raw: raw['config'].pop('seed'), 'artifact_config_invalid'),
        (lambda raw: raw['config'].update({'unknown': 1}), 'artifact_config_invalid'),
        (lambda raw: raw['config'].update({'epochs': '2.0'}), 'artifact_config_invalid'),
        (lambda raw: raw['config'].update({'bf16': 1}), 'artifact_config_invalid'),
        (lambda raw: raw['config'].update({'max_steps': 1.0}), 'artifact_config_invalid'),
        (lambda raw: raw.update({'synth_roots': [SYNTH_B, SYNTH_A]}),
         'artifact_synth_roots_order_invalid'),
        (lambda raw: raw.update({'synth_roots': [SYNTH_A, SYNTH_A]}),
         'artifact_synth_roots_duplicate'),
        (lambda raw: raw.update({'synth_roots': ['/work/qalam']}), 'synth_roots_overlap'),
    ),
)
def test_artifact_validation_rejects_malformed_semantics(
    mutator: Any, code: str
) -> None:
    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    mutator(raw)
    error = _assert_code(lambda: _parse_raw(raw), code)
    assert error.__cause__ is None


def test_canonical_api_rejects_non_list_synth_roots() -> None:
    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    raw['synth_roots'] = (SYNTH_A,)
    _assert_code(
        lambda: effective.canonical_effective_config_bytes(raw),
        'artifact_synth_roots_invalid',
    )
    _assert_code(
        lambda: effective.effective_config_sha256(raw),
        'artifact_synth_roots_invalid',
    )


def test_artifact_stage_and_config_mutations_cannot_reuse_runtime_digest() -> None:
    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    original_runtime = raw['runtime_spec_sha256']
    raw['stage'] = 'grpo'
    assert raw['runtime_spec_sha256'] == original_runtime
    _assert_code(lambda: _parse_raw(raw), 'artifact_runtime_digest_invalid')

    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    raw['config']['seed'] = 43
    _assert_code(lambda: _parse_raw(raw), 'artifact_config_digest_invalid')

    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    raw['runtime_spec_sha256'] = '0' * 64
    _assert_code(lambda: _parse_raw(raw), 'artifact_runtime_digest_invalid')


def test_strict_parse_rejects_duplicate_keys_at_two_depths() -> None:
    payload = effective.canonical_effective_config_bytes(_build())
    root_duplicate = payload[:-1] + b',"schema_version":"qalam-effective-train-config/1"}'
    _assert_code(
        lambda: effective.parse_effective_config(root_duplicate),
        'artifact_duplicate_key',
    )

    artifact = _build()
    text = payload.decode('utf-8')
    config_prefix = '"config":{'
    start = text.index(config_prefix) + len(config_prefix)
    nested_duplicate = (
        text[:start] + '"augment":true,' + text[start:]
    ).encode('utf-8')
    assert nested_duplicate != payload
    _assert_code(
        lambda: effective.parse_effective_config(nested_duplicate),
        'artifact_duplicate_key',
    )
    assert artifact['config']['augment'] is True


@pytest.mark.parametrize(
    ('payload', 'code'),
    (
        (b'\xff', 'artifact_utf8_invalid'),
        (b'{}', 'artifact_fields_invalid'),
        (b'[]', 'artifact_not_object'),
        (b'null', 'artifact_not_object'),
        (b'"text"', 'artifact_not_object'),
        (b'{', 'artifact_json_invalid'),
        (b'{} trailing', 'artifact_json_invalid'),
        (bytearray(b'{}'), 'artifact_bytes_invalid'),
        ('{}', 'artifact_bytes_invalid'),
    ),
)
def test_strict_parse_rejects_invalid_payload_shapes(payload: object, code: str) -> None:
    _assert_code(lambda: effective.parse_effective_config(payload), code)


def test_malformed_utf8_still_denies_with_artifact_utf8_invalid() -> None:
    payload = effective.canonical_effective_config_bytes(_build())
    malformed = payload.replace(b'Qwen', b'\xffQwen', 1)
    assert malformed != payload
    _assert_code(
        lambda: effective.parse_effective_config(malformed),
        'artifact_utf8_invalid',
    )


def test_strict_parse_rejects_nonfinite_numbers_and_trailing_data() -> None:
    payload = effective.canonical_effective_config_bytes(_build())
    text = payload.decode('utf-8')
    epochs = '"epochs":2.0'
    assert epochs in text
    for token in ('NaN', 'Infinity', '-Infinity'):
        malformed = text.replace(epochs, f'"epochs":{token}', 1).encode('utf-8')
        _assert_code(
            lambda malformed=malformed: effective.parse_effective_config(malformed),
            'artifact_nonfinite',
        )
    _assert_code(
        lambda: effective.parse_effective_config(payload + b'{}'),
        'artifact_json_invalid',
    )
    _assert_code(
        lambda: effective.parse_effective_config(payload + b'\n'),
        'artifact_noncanonical',
    )
    _assert_code(
        lambda: effective.parse_effective_config(payload[:-1] + b' }'),
        'artifact_noncanonical',
    )


def test_strict_parse_requires_canonical_encoding() -> None:
    payload = effective.canonical_effective_config_bytes(_build())
    pretty = json.dumps(
        json.loads(payload),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode('utf-8')
    _assert_code(
        lambda: effective.parse_effective_config(pretty),
        'artifact_noncanonical',
    )
    escaped = payload.replace(b'/work/qalam/data', b'/work/qalam\\u002fdata')
    assert escaped != payload
    _assert_code(
        lambda: effective.parse_effective_config(escaped),
        'artifact_noncanonical',
    )


def test_exception_sanitization_for_artifacts_and_json() -> None:
    secret = '/private/secret-value'
    raw = json.loads(effective.canonical_effective_config_bytes(_build()))
    raw['data_root'] = secret + '\x00'
    error = _assert_code(lambda: _parse_raw(raw), 'artifact_data_root_invalid')
    assert secret not in repr(error)
    assert '/private/' not in repr(error)

    malformed = ('{"secret":"' + secret + '",').encode('utf-8')
    error = _assert_code(
        lambda: effective.parse_effective_config(malformed),
        'artifact_json_invalid',
    )
    assert secret not in repr(error)
    assert error.__cause__ is None

    error = _assert_code(
        lambda: effective.overlay_train_config(_config(), {secret: 1}),
        'overlay_unknown_field',
    )
    assert secret not in repr(error)


def test_public_module_imports_no_qalam_ocr_or_heavy_modules() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding='utf-8'))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split('.')[0])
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


def test_fresh_minus_s_package_and_module_imports_block_heavy_modules() -> None:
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

assert "qalam_train_guard.binding" not in sys.modules
assert "qalam_train_guard.effective_config" not in sys.modules
assert not any(name in sys.modules for name in BLOCKED)

import qalam_train_guard.effective_config as effective

assert callable(effective.build_effective_config)
assert callable(effective.parse_effective_config)
assert "qalam_train_guard.binding" in sys.modules
assert not any(name in sys.modules for name in BLOCKED)
assert effective.SCHEMA_VERSION == "qalam-effective-train-config/1"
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


def test_package_initializer_stays_import_free() -> None:
    tree = ast.parse(PACKAGE_INIT.read_text(encoding='utf-8'))
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree))
