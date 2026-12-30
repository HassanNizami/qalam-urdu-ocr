# Runtime Phase 6 — safe offline model/resume inspection and internal loaders

Status: direct Kimi implementation. Phase 5 integrated with 637 combined tests +8 subtests/full verify. No real model loading, training, asset approval, or live hook is included.

## Scope

Add only `src/qalam_train_guard/safe_loader.py` and `tests/test_qalam_train_guard_safe_loader.py`. No prior-file edits. Synthetic trees/bytes and injected fake loaders only. `transformers` is absent in the venv and must not be installed. No torch.load, pickle, network, real data/models, commits, or data/logs access.

## Model inspection

Implement frozen `SafeModelTree`/`SafeFile` and `inspect_model_tree(context, applied, model_path, environ=None)`:

- Fully validate Phase 3 and `assert_environment_unchanged`.
- Require Phase 1 `local_base` directory evidence with `qalam-local-base-tree/v1`, matching initializer `tree_sha256`, immutable 40-hex revision/model ID, and local-tree verification status. Raw-file initializer declarations cannot load a model tree.
- Re-run binder `_verify_local_base` on the caller path immediately and require exact tree/file/digest equality with the bound evidence. A same-byte alternative materialization is acceptable; a different tree/path substitution denies.
- Require strict `config.json` read via no-follow collected bytes matched to its inventory entry, plus at least one `.safetensors` file. Require nonempty string `model_type` and nonempty string-list `architectures`.
- Reject `auto_map` anywhere in config, any `trust_remote_code` value other than literal false, custom-code references, and every `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle`, `.py`, `.pyc`, `.so`, `.dll`, or `.dylib` file. Reject symlinks, unexpected files/types, missing config/weights, digest changes, and malformed JSON.
- Return path/revision/tree/files/config and inspection digests, no FD or authorization claim. Path-based HF loading remains a residual TOCTOU window and must be documented.

## Internal model call

`_load_offline_model(context, applied, model_path, loader, environ=None)` is private and callable by Phase 8 only after integrity+authorization+one-shot consume. It asserts the unchanged environment, inspects, then re-inspects immediately before the fake/injected loader and requires identical inspection digest. Call exactly `loader(model_path, revision=<40hex>, local_files_only=True, trust_remote_code=False, use_safetensors=True)` with no caller overrides. Denial means zero loader calls. Never import torch/transformers in this module.

## Safe resume

Implement frozen `SafeResume` and `inspect_resume_tree(path, expected_tree_sha256, applied, environ=None)`:

- Re-verify a declared deterministic tree with the same no-follow/digest controls and forbidden file extensions.
- Require exactly one `weights.safetensors` and strict canonical `resume.json` with exactly `schema_version=qalam-safe-resume/1`, nonnegative integer `step`, valid `parent_run_id`, `base_tree_sha256`, and `weights_sha256` matching the actual weight entry. No optimizer/RNG pickle or state restoration claim.
- `_load_offline_resume(...)` is private Phase 8-only, rechecks environment/tree immediately before invoking an injected loader with verified metadata and the weight path. No `torch.load`/pickle fallback.

All public failures use sanitized `SafeLoadError(ValueError)` reason codes without paths, config/metadata content, underlying loader errors, or chained exceptions. Inspection works under `-S` without PIL/qalam_ocr/numpy/torch/transformers/peft/trl/cryptography/datasets.

## Tests

Cover valid model/resume inspection and digest recomputation, exact fake-loader kwargs/reinspect, missing local evidence/revision/tree, raw declaration, auto_map/remote code, forbidden extensions, missing/malformed config/weights, symlink/path/digest/config changes, environment mutation, zero loader calls on every denial, resume schema/parent/step/hash errors, canonical metadata, `-S` imports, sanitized errors, and source scan proving no torch.load/pickle/from_pretrained import. Run all prior suites, Ruff, py_compile, and full verify. Rollback removes only the two files.
