# Runtime Phase 5 — frozen roots and offline environment plan

Status: direct Kimi implementation. Phase 4 is integrated with 627 combined tests + 8 subtests/full verify; Neon attempts remain external 429/no charge. No live training hook or real assets.

## Scope

Add only `src/qalam_train_guard/environment.py` and `tests/test_qalam_train_guard_environment.py`. Do not change prior modules/training entry points/package init/pyproject. Synthetic mappings only; no FS/data/logs/model/network/locked tests/commits.

## Contract

Implement frozen slotted `EnvironmentPlan` containing only:

- Phase 3 `context_sha256`;
- guarded `before` and `after` tuples of `(name, value-or-None)` pairs for exactly `QALAM_DATA_ROOT`, `QALAM_SYNTH_ROOT`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE`;
- `environment_sha256` over the canonical object excluding that digest.

Never capture the complete environment, credentials, proxies, HOME, TMPDIR, or unrelated values. Canonical JSON/digest validation, exact ordering/unknown/duplicate rejection, frozen pickle-by-value, and no `training_allowed` are required.

`build_environment_plan(context, environ=None)` validates the full Phase 3 context and uses one captured mapping (os.environ only when omitted):

- data root is the Phase 2 normalized absolute path; `QALAM_DATA_ROOT` before must be absent or exactly that canonical value, and after is always that value;
- synthetic roots come only from Phase 2/Phase 3. The Phase 1 raw declaration must be consistent with the captured `QALAM_SYNTH_ROOT`: if roots exist, before may be absent or exactly the raw declaration, and after is canonical `os.pathsep.join(sorted roots)`; if no roots, the key must be absent and remains absent (key-present empty or any value denies);
- each HF offline flag before must be absent or exactly `1`; after is exactly `1`. Online/false/alternate truthy values deny;
- no cwd, filesystem, normalization, network, or backend import occurs while building.

`apply_environment_plan(plan, environ=None)` fully validates the plan, requires every guarded current value to equal `before`, then sets/removes exactly the `after` values in the supplied mapping (os.environ when omitted). It returns a frozen `AppliedEnvironment` with the same context/after/digest identity. It must be called before any HF/backend import or worker threads; process-global environment mutation is not claimed atomic across threads.

`assert_environment_unchanged(applied, environ=None)` requires every guarded current value to equal `after`; later mutation, deletion, root substitution, or offline downgrade denies. Runtime discovery thereafter uses the frozen artifacts, not fresh environment reads.

All public failures use sanitized `EnvironmentError(ValueError)` reason codes without paths, environment contents, or chained errors. The plan/application does not import PIL/qalam_ocr/numpy/torch/transformers/peft/trl/cryptography/datasets and works under Python `-S`.

## Tests

Cover valid absent/matching declarations, multiple sorted roots, raw declaration order, no-root absence, before/after/digest recomputation, pickle, no full-environment capture, online/alternate flag conflicts, root mismatch/undeclared empty, apply exact mutations and pre-change conflict, subsequent root/offline/flag mutation, no backend imports, fresh `-S`, spawn application where useful, and sanitized failures. Prove a changed environment after apply cannot alter the Phase 3 roots or pass the unchanged assertion.

Run the new suite plus all Phase 1–4/train tests, Ruff, py_compile, and full verify. Rollback removes only the two new files.
