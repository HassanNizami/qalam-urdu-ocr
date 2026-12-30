# Training manifest split-isolation spec — 2026-12-10

**Scope:** correct a concrete train/test leakage bug in `src/qalam_ocr/train/data.py` using synthetic fixtures only. No training, inference, scoring, locked-test read, real asset, network, schedule, registry/card, CAP-004, or EV-002 action is authorized. This is not a training allow hook and grants no rights/clean-room approval.

The standalone binding's Neon post-test review returned **ISSUES FOUND** (12 Theos recorded): F1 blocks any full-coverage/gating claim until this correction lands. A new pre-change guard was then denied by the two-call per-prompt cap; the denial is logged and the remaining work uses free DeepSeek/Kimi review without paid substitution.

## Defect

`build_records()` currently appends `_manifest_records(root)` after filesystem records. `_manifest_records` uses `root.rglob('images.jsonl')` plus `QALAM_SYNTH_ROOT`, so a `test/images.jsonl` contributes records to train/val. The standalone validator deliberately never probes `test/`, leaving runtime/binding parity incomplete. Train and val manifests also cross-contaminate one another, and test loads include shared/train/val manifests.

## Files and ownership

DeepSeek edits exactly:

1. `src/qalam_ocr/train/data.py` (baseline SHA256 `5a1bc6b708970609e675d81025117ae1c5bec9732e8303ecbf80663288fef8b4`).
2. `tests/test_train.py` (baseline SHA256 `7816477e6b19abda44f9df7dc5ab268758dca12ddd93219de7f2e8775e30b01b`).

Use a new isolated no-commit worktree. Do not edit the binding validator, its tests/spec, preflight, training config/CLI/sft/loop/grpo, schedules, or unrelated dirty changes. Kimi reviews and integrates.

## Required behavior

Change `build_records()` to pass its requested `split` into `_manifest_records`. A private signature such as `_manifest_records(root: Path, split: str, max_chars: int | None = None)` is acceptable; no public API changes.

### Deterministic discovery and split selection

Discover `images.jsonl` under the data root and every nonempty `QALAM_SYNTH_ROOT` entry without following symlink directories. Replace unpruned `rglob` with deterministic `os.walk(..., followlinks=False)` or equivalent that sorts directory/file names and skips symlinked manifest directories/files. Keep data-root manifests before extra-root manifests, sort each group by relative POSIX path, preserve extra-root declaration order, and deduplicate exact paths.

For each manifest, compute its path relative to the origin root (the data root or the specific extra root). Match **whole path components case-insensitively**, never substrings:

- No `train`/`val`/`test` component: shared legacy manifest; include for `train` and `val`, exclude for `test`.
- Exactly one distinct split component and it equals the requested split: include.
- Any different split component, or multiple split components (for example `train/test`): exclude.
- Neutral names such as `contest`, `latest`, `eval_notes`, and `untrained` are not split components.

Excluded manifests must never be opened or parsed. Directory enumeration is permitted, but no `read_text`, JSON parsing, image resolution, or image open may occur for them. A malformed/sentinel excluded test manifest must not affect train/val loads.

For `test` loads, include only test manifests; shared, train, and val manifests are excluded. For train/val loads, test manifests are always excluded. Preserve existing record shape, max_chars filtering, normalization, bad-row tolerance for included manifests, and unsplit shared-manifest behavior for train/val.

### Referenced-image containment and symlink safety

After the existing `resolve_manifest_image()` resolution, admit an image only when:

- Its absolute lexical path is inside the same origin root using `Path.is_relative_to`; outside direct paths are rejected even if they exist.
- No path component from the origin root to the image is a symlink. Reject symlinked images/directories rather than following them into another split.
- Its relative path's split components are consistent with the requested split: exactly the requested split, or no split component for shared train/val images. Different/multiple split components are rejected. `../test/...`, direct test paths, and symlink escapes therefore cannot enter train/val.

Skip rejected rows without emitting records. Do not decode images in these tests. Existing direct/scale-tail/bare/one-child resolution order remains, but containment is checked after resolution. External synth roots use their own origin root, so ancestor names such as `test` outside that root do not cause false positives. The validator applies the same origin-relative rule and must match a valid manifest under an approved root nested beneath an ancestor named `test`.

### Filesystem-pair symlink closure

The same split-isolation requirement applies to label/image pairs, not only manifests. `validate_data_root` must reject a data root when the root **or any existing ancestor** is a symlink, including a broken root symlink before the missing-path check. Dataset/split/`labels` directories, images, and label sidecars that are symlinks must not be discovered as filesystem pairs; use non-following checks and do not call `resolve()` on admitted images. A train/val image or label symlinked to test/outside is skipped rather than followed. Validation's split/image checks must apply the same rules, so a root whose only images are behind a symlinked split fails as empty instead of validating and then yielding zero pairs. Add synthetic root-ancestor/dataset/split/labels-dir/image/label symlink regressions, including a train image pointing to test and a symlink-only split. This closes the pre-existing non-manifest route without claiming safety against post-validation TOCTOU swaps, which remain a future runtime-gate concern.

### Validator parity

The binding validator intentionally hashes the full non-test train+val manifest union, not per-split subsets. After this correction:

`data.py train manifests ∪ data.py val manifests == validator manifests` for every unambiguous valid manifest set.

That union must include train/val/shared and exclude test. A path containing multiple non-test split components (for example `train/val/images.jsonl`) is excluded by data.py and **denied** by the validator with a fixed ambiguity reason rather than silently accepted. Add a synthetic parity check using importlib to load `scripts/qalam_train_input_binding.py` and compare its report manifest paths with the updated data.py train/val discovery union, plus separate ambiguous non-test tests on both sides. Do not require the validator to enumerate test or become a training gate. Its module/spec disclaimer can be updated by Kimi after parity is verified.

## Required synthetic tests

Extend `tests/test_train.py` using only `tmp_path`/existing tiny in-memory PNG helpers and synthetic JSONL. No real `data/`/`logs/`, locked tests, network, training, scoring, or assets.

Cover all Neon requirements:

1. **Never-open test manifests:** root `test/images.jsonl`, nested `sub/test/images.jsonl`, and ambiguous `train/test/images.jsonl` containing malformed JSON or sentinel references. Train and val loads succeed with zero test records and read/parse spies prove excluded manifests were never opened.
2. **Train/val isolation:** `train/images.jsonl` and `val/images.jsonl` under one root are included only in their respective split.
3. **Test exclusivity:** test loads include only test manifests and exclude train/val/shared manifests.
4. **Shared legacy:** root `images.jsonl` and `common/images.jsonl` remain included for train/val, excluded for test; union parity with the validator report holds exactly.
5. **Component boundaries:** `contest`, `latest`, `eval_notes`, and `untrained` remain shared; exact nested/mixed-case split components are classified consistently. Multiple split components are excluded from every split by data.py; non-test multi-split paths also produce a validator deny.
6. **Traversal/symlinks:** train/val cannot resolve `../test/img.png`, direct outside images, symlinked manifests/directories, or symlinked images pointing to test/outside. No rejected image is opened.
7. **Determinism:** multiple manifests produce stable record order independent of directory creation order; exact paths are deduplicated.
8. **External roots:** declared synthetic roots use the same split rules and origin-relative containment; unsplit shared external manifests retain train/val inclusion.
9. Existing preflight/train/binding regressions, Ruff and py_compile. Worker runs focused tests; Kimi runs full verification.

## Acceptance and rollback

Acceptance requires zero excluded-manifest reads, correct split isolation/shared behavior, safe referenced-image containment, deterministic ordering, validator union parity, all focused/regression tests, and full `./scripts/verify.sh`. Independent DeepSeek final review is required because the Neon prompt cap is exhausted; record the deferred Neon review in `.ai/CEO_STATE.md`. No training or score claim.

Rollback restores only the two files to their baseline hashes and removes this spec/state entry. Preserve the reviewed binding validator, all prior work, evidence, schedules, and unrelated dirty-worktree changes.
