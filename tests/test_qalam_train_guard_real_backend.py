"""Real-library offline smoke with a tiny fully synthetic local Qwen2-VL model."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import socket
from pathlib import Path

import pytest

from qalam_train_guard import safe_loader

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    '_real_backend_runtime_helpers', ROOT / 'tests' / 'test_qalam_train_guard_runtime.py'
)
assert _SPEC is not None and _SPEC.loader is not None
_HELPERS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_HELPERS)


def _tiny_files() -> dict[str, bytes]:
    from safetensors.torch import save
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration, Qwen2VLImageProcessor

    config = Qwen2VLConfig(
        text_config={
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_hidden_layers': 1,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'vocab_size': 256,
            'bos_token_id': 0,
            'eos_token_id': 1,
            'pad_token_id': 2,
        },
        vision_config={'depth': 1, 'embed_dim': 64, 'num_heads': 2},
    )
    config.architectures = ['Qwen2VLForConditionalGeneration']
    model = Qwen2VLForConditionalGeneration(config)
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return {
        'config.json': config.to_json_string().encode(),
        'preprocessor_config.json': Qwen2VLImageProcessor().to_json_string().encode(),
        'model.safetensors': save(weights, metadata={'format': 'pt'}),
    }


def test_real_offline_model_processor_and_peft_safe_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('transformers')
    pytest.importorskip('peft')
    grant, _data, _environ, _ledger = _HELPERS._launch(tmp_path, files=_tiny_files())
    for name, value in grant.environment.after:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    home = tmp_path / 'home'
    hf_home = tmp_path / 'hf'
    temp = tmp_path / 'tmp'
    for path in (home, hf_home, temp):
        path.mkdir()
        monkeypatch.setenv(
            {'home': 'HOME', 'hf': 'HF_HOME', 'tmp': 'TMPDIR'}[path.name],
            str(path),
        )
    monkeypatch.setattr(
        socket,
        'create_connection',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('network')),
    )

    from qalam_ocr.train import sft
    from qalam_ocr.train.loop import _save_adapter, _validate_resume_adapter_weights

    config = sft._grant_config(grant)
    model, processor = sft.load_model_and_processor(config, grant)
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor

    assert isinstance(model, Qwen2VLForConditionalGeneration)
    assert isinstance(processor, Qwen2VLProcessor)

    from peft import LoraConfig, get_peft_model
    from peft.utils import set_peft_model_state_dict

    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=1,
            lora_alpha=1,
            lora_dropout=0.0,
            bias='none',
            task_type='CAUSAL_LM',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        ),
    )
    output_config = dataclasses.replace(config, output_dir=str(tmp_path / 'out'))
    _save_adapter(
        peft_model,
        processor,
        output_config,
        1,
        0.0,
        base_tree_sha256=grant.model.tree_sha256,
        parent_run_id=grant.authorization.run_id,
    )
    snapshot = tmp_path / 'out' / 'checkpoints' / 'step-000001'
    assert not (tmp_path / 'out' / 'train_state.pt').exists()
    assert {path.name for path in snapshot.iterdir()} == {'weights.safetensors', 'resume.json'}
    metadata = json.loads((snapshot / 'resume.json').read_bytes())
    assert metadata['step'] == 1
    expected = _HELPERS._LOCAL._local_base_reference_digest({
        path.name: path.read_bytes() for path in snapshot.iterdir()
    })
    resume = safe_loader.inspect_resume_tree(
        str(snapshot),
        expected,
        grant.environment,
        expected_base_tree_sha256=grant.model.tree_sha256,
    )
    assert resume.weights_sha256 == metadata['weights_sha256']

    def load_adapter(path: str, document: dict[str, object]):
        from safetensors.torch import load_file

        weights = load_file(path)
        _validate_resume_adapter_weights(peft_model, weights)
        result = set_peft_model_state_dict(peft_model, weights)
        assert not result.unexpected_keys
        expected = {
            name.replace('.default.', '.')
            for name in peft_model.state_dict()
            if 'lora_' in name
        }
        assert set(weights) == expected
        return result, document

    result, document = safe_loader._load_offline_resume(
        str(snapshot),
        expected,
        grant.environment,
        load_adapter,
        expected_base_tree_sha256=grant.model.tree_sha256,
    )
    assert document['step'] == 1
    assert result is not None
    for path in (home, hf_home, temp):
        assert list(path.iterdir()) == []
