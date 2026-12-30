# Training-input binding implementation spec — 2026-12-10

**Scope disclaimer:** this is a standalone integrity/provenance validator only. It does not authorize training, inference, rendering, scoring, certification, source/licence clearance, or schedule changes. No real corpus, model, font, network, training import, locked-test read, or `data/`/`logs/` access is included. The validator is deliberately **not** imported by any training entry point.

Neon pre-change review returned **ISSUES FOUND** (12 Theos recorded). Its requirements are mandatory: pure-stdlib/no-torch boundary; strict JSON and exact types on every input; pre-stat path safety plus no-follow regular-file reads and no-clobber output; deterministic expected matching; strict synthetic-root environment handling; resume/preflight hardening; train/val-only inventory; and explicit declaration-only initializer status. The second permitted Neon call is reserved for post-test review.

**F1 resolution from coordinated follow-up:** `training-manifest-split-isolation-implementation-spec-2026-12-10.md` is implemented by `src/qalam_ocr/train/data.py` SHA256 `fbbdd57619f31c440f75bd0cb445509a45d3c91613208f310ef6a28fd31ddf75` and `tests/test_train.py` SHA256 `c3513d6716176e9c3a34637fd31bbd552c5ebc676e5876cbf4ae35b279722781`. Train/val now exclude test manifests without opening them, test loads use only test manifests, shared unsplit manifests remain train/val-only, and the validator covers the exact unambiguous non-test train∪val manifest union while denying non-test multi-split ambiguity. Origin-relative test matching permits approved roots below an ancestor named `test` without permitting inner test subtrees. Filesystem-pair discovery rejects symlinked roots/ancestors, dataset/split/labels directories, images, and label sidecars; validation ignores those same entries. The combined 185 binding + 281 preflight + 66 train = 532 tests/8 subtests pass. This closes runtime manifest-selection parity and the reviewed non-manifest symlink route only; the validator remains standalone with no training hook or authorization, and local base-weight verification plus all owner/asset/training-card gates remain pending.

## Files and ownership

DeepSeek implements exactly these two new files in an isolated no-commit worktree:

1. `scripts/qalam_train_input_binding.py`
2. `tests/test_qalam_train_input_binding.py`

Do not edit training CLI/config/data/sft/loop/grpo, the existing preflight, registries/cards/proposals, CAP-004/EV-002 artifacts, schedules, or unrelated dirty-worktree files. Kimi reviews the exact diff and integrates only these two files. No ROADMAP change is needed for this two-file shard.

## Public API and outcome contract

The script must be standard-library-only at runtime: no `qalam_ocr` import, no `torch`, `sft`, `loop`, `grpo`, `data`, PIL, transformers, or network imports. `TrainConfig` parity is tested separately; the script mirrors its schema/validation rather than importing the package (whose `__init__` imports other training modules).

```python
def bind_training_inputs(
    config_bytes: bytes,
    *,
    data_root: str | Path,
    synth_root: str | None = None,
    environ: Mapping[str, str] | None = None,
    preflight_result: Mapping[str, Any] | None = None,
    initializer: Mapping[str, Any] | None = None,
    initializer_asset_id: str | None = None,
    expected: Mapping[str, Any] | None = None,
    stage: str = "sft",
) -> dict[str, Any]: ...

def main(argv: Sequence[str] | None = None) -> int: ...
```

The API returns a sanitized report rather than raising for invalid inputs. Output `stage` is always exactly `sft` or `grpo`, including CLI usage-error reports; invalid requested stages deny with a safe fallback stage. `environ=None` means `os.environ`. Check the existing bypass keys (`QALAM_ALLOW_UNAPPROVED`, `QALAM_BYPASS_PREFLIGHT`, `QALAM_FORCE`) by environment key, never emit environment values.

The top-level `decision` is only `match` or `deny`. `match` means current validation and any requested expected comparison succeeded; it is not permission to train. The output must never contain a `training_allowed` key at any nesting level. `reason_codes` is a sorted list from a closed vocabulary of fixed strings; never include raw input text, label/reference text, exception messages, or secret/environment values in reasons.

The stable output fields are:

- `schema_version`: `qalam-train-input-binding/1`.
- `decision`, `reason_codes`, `stage`.
- `config_sha256`: SHA256 of the exact supplied config bytes.
- `effective_config_sha256`: SHA256 of canonical JSON for the validated full config mapping.
- `config`: the validated full config mapping (no raw corpus text).
- `data_root`: absolute lexical root path.
- `synth_roots`: `{declared: string|null, roots: absolute-path strings}`.
- `inventory_sha256`, `inventory`: deterministic raw-file inventory.
- `manifest_sha256`, `manifests`: deterministic manifest/row metadata without source text.
- `model_id`, `initializer`, `initializer_verification`.
- `resume_sha256`, `resume`.
- `preflight`: `null` or only `{schema_version, registry_sha256, run_card_sha256, asset_sha256}` copied from validated preflight evidence. Do not copy its `decision` or `training_allowed`.
- `binding_sha256`: SHA256 of canonical JSON for the stable payload comprising every field above except `decision`, `reason_codes`, and `binding_sha256` itself. No timestamps, expected diffs, or comparison results enter this hash.

Inventory entries are `{path, roles, size, sha256}` with absolute paths, sorted unique roles, and exact integer size. `inventory_sha256` hashes that canonical list. Manifest entries contain `{path, size, sha256, rows}`; each row is `{index, row_sha256, reference_sha256, image_path, image_sha256}`. No `reference`, label, or document text is emitted. `manifest_sha256` hashes the canonical manifest list. `resume_sha256` hashes the canonical resume object.

`initializer_verification` is exactly `declared_only` or `declared_and_preflight_asset_bound`; declaration-only is not local base-weight verification. A deny report with a null/invalid initializer must never claim the bound status.

## Strict JSON and config mirror

Use one strict loader for config bytes, every manifest line, adapter config, and CLI JSON documents:

- Require bytes and strict UTF-8 decoding; no replacement characters. Reject parsed strings/keys that cannot be re-encoded as strict UTF-8 (including lone surrogates from JSON escapes) with a fixed reason before canonicalization. Apply equivalent checks to direct API mappings and filesystem-derived paths; preserve `config_sha256` even on any fallback deny.
- `object_pairs_hook` rejects duplicate keys at every nesting level.
- Reject `NaN`, `Infinity`, `-Infinity`, and non-finite parsed floats.
- Catch parse/shape failures into fixed reason codes; do not propagate parser text or exception chains.
- JSON output uses `ensure_ascii=False`, `sort_keys=True`, `indent=2`, `allow_nan=False`, and a trailing newline.

`config_bytes` must be a final effective `TrainConfig.to_dict()` JSON object, not a base config awaiting CLI overlay. Require the exact full key set below; missing and unknown keys deny (`config_fields_invalid`). Do not silently fill defaults.

```text
model_id output_dir epochs max_steps lr batch_size grad_accum lora_r
lora_alpha lora_dropout lora_scope grad_clip projector_lr synthetic_ratio
lora_r_llm lora_r_vision self_train_round max_seq_len bf16 precision
gradient_checkpointing seed resume_from resume_state total_steps limit max_chars
real_repeat augment scan_augment freeze_vision loop warmup_steps save_steps
log_steps num_workers scaler_init_scale
```

Mirror `TrainConfig.__post_init__` validation using stdlib only. In particular:

- Nonempty string `model_id`/`output_dir`; optional resume fields are null or nonempty strings.
- Exact `type(v) is int` for integer fields (`max_steps`, `batch_size`, `grad_accum`, ranks, `self_train_round`, `max_seq_len`, `seed`, `total_steps`, `limit`, `max_chars`, `real_repeat`, `warmup_steps`, `save_steps`, `log_steps`, `num_workers`), with null allowed only where TrainConfig allows it. Bool is never accepted as int.
- Exact `type(v) is bool` for `bf16`, `gradient_checkpointing`, `augment`, `scan_augment`, `freeze_vision`.
- Numeric float fields accept finite int/float but never bool: positive `epochs`, `lr`, `grad_clip`, `scaler_init_scale`; nonnegative `projector_lr`; `synthetic_ratio` in `[0,1)`; `lora_dropout` in `[0,1)`.
- `max_steps >= -1`, `total_steps >= 0`, positive batch/grad/rank/alpha/sequence/repeat/save/log values, `max_seq_len >= 16`, optional limit/max_chars positive, `warmup_steps >= 0`, `num_workers >= 0`.
- `lora_scope` is `all` or `full_attn`; `precision` is `auto`, `fp32`, `fp16`, or `bf16`; `loop` is `custom` or `trainer`.

Tests must prove parity for a valid fixture: `TrainConfig.from_dict(config).to_dict() == config`, and the mirrored projection/canonical bytes agree. Invalid mirrored values must deny before any data/model file read.

Check path-like config values (`output_dir`, `model_id`, `resume_from`, `resume_state`) lexically for `..` and locked/deny tokens. For existing local paths, apply the same symlink-component checks before any filesystem inspection. Hub IDs are treated as identifiers, not read; a mutable Hub ID still requires the explicit immutable initializer declaration below.

## Path safety and raw-byte reads

Centralize lexical path normalization and safety checks. Reject `..` components, case-insensitive locked/deny tokens in raw and normalized components, and paths outside their explicitly approved root using `Path.is_relative_to`, never string-prefix checks. Copy the existing preflight's locked path, locked collection, and static deny token sets exactly; tests assert set parity with `scripts/qalam_clean_room_preflight.py` via importlib.

Before any `stat`, `exists`, directory descent, or open on a candidate, check its lexical path and every existing ancestor with `lstat` for symlinks. A locked or outside direct manifest target denies immediately and must not trigger fallback probing. Never follow symlinked roots, files, or directories. Do not list/stat/read a `test/` directory at all.

Every file read (including CLI JSON inputs) must:

1. Pass the pre-open path checks.
2. Use `os.open` with `os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK` (fail closed if no no-follow support).
3. Verify `stat.S_ISREG(os.fstat(fd).st_mode)` before reading; FIFOs/devices/sockets deny without blocking.
4. Stream raw bytes in fixed chunks, compute SHA256 and size, and detect a size change during reading. No PIL/image decoding and no `torch.load`.

CLI output must use `os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW` with mode `0o600`, after safe parent/path checks, and must never overwrite an existing file. Any early output-existence check must use the same lexical/symlink checks before `lstat`; do not probe an unchecked output path. CLI errors are sanitized and return nonzero; a deny report may be written without exposing source text.

## Train/val inventory and manifests

Validate `data_root` as an existing safe directory. Support both a single dataset root containing `labels/` and a root containing dataset children with `labels/`. In the container form, a child dataset literally named `test` denies with `data_test_dataset_ambiguous` from the parent listing alone, without inspecting that child; data.py can treat such a child as a training dataset, so silently omitting it would under-bind. Discover only `train` and `val` splits, in deterministic dataset/image-name order. Require at least one train image; empty train denies. An empty val is allowed.

For every recognized image suffix used by `train/data.py` (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`), hash raw image bytes and the corresponding `labels/<stem>.txt` bytes. Missing labels deny (`label_missing`); do not silently accept a skipped training pair. Include orphan `.txt` labels in the inventory too, so additions/removals cannot hide. Include all such files even beyond `limit`: this is a conservative full train/val inventory, not a reimplementation of normalization/sampling. The exact config projection binds `limit`, `max_chars`, `real_repeat`, `synthetic_ratio`, `seed`, `augment`, and `scan_augment`.

Find `images.jsonl` under the data root and each declared synthetic root with a safe deterministic directory walk. Skip `test/` before any inspection of that subtree. Deny locked/symlink/special paths rather than reading them. Deny a manifest whose origin-relative path contains multiple non-test split components (for example `train/val/images.jsonl`) with `data_tree_split_ambiguous`; this matches split-aware data.py's exclusion while failing closed instead of silently binding an ambiguous source. Do not use `data.py` or its ambient manifest reader.

For every manifest:

- Hash its exact raw bytes before parsing.
- Parse every nonempty line with the strict loader; require an object with a nonempty string `reference` and nonempty string `image`; malformed rows, duplicate keys, nonfinite values, and missing fields deny. Do not silently skip bad rows.
- Resolve image candidates using the existing resolver's order: direct recorded path, first `scale-*` tail re-rooted at the manifest directory, bare filename beside the manifest, then one directory below. Relative recorded paths are interpreted relative to the manifest directory for this safe validator.
- Perform lexical containment/locked/symlink checks before every candidate `stat`/open. A direct locked or outside target denies immediately without fallback. A candidate outside the data root and all declared synthetic roots is never probed.
- Apply `test`-component exclusion only to the candidate path **relative to its approved origin root**, not to ancestors above that root. An approved data/synth root nested under an ancestor named `test` therefore remains valid; direct outside/test targets still deny before probing.
- For the one-child-down fallback, deny ambiguous multiple matches. Require a safe regular existing image and hash its raw bytes/size. Missing/unresolvable images deny.
- Emit only row/image/reference hashes and paths; never emit reference text. Manifest image files join the inventory with a distinct role; repeated paths are hashed once and roles merged deterministically.

## Synthetic-root environment contract

The existing data reader uses `os.pathsep`-separated `QALAM_SYNTH_ROOT`; the validator makes that ambient input explicit:

- `synth_root` is the declared raw string or null. It must exactly equal `environ['QALAM_SYNTH_ROOT']` when the key is present; if the key is absent, `synth_root` must be null. A key-present empty string with `synth_root=None` **or an explicitly declared empty `synth_root=''`** denies, as does any mismatch.
- Reject empty path segments, duplicate roots, relative roots, non-directory roots, locked/symlink roots, and roots that overlap one another. Each segment is checked before any manifest discovery.
- With no declared roots, `synth_roots.roots` is empty. Never read an undeclared ambient root.

## Initializer and resume binding

`initializer` is required and has exactly keys `model_id`, `revision`, `sha256` (unknown/missing keys deny). Require:

- `model_id` exactly equals effective config `model_id`.
- `revision` matches lowercase 40-hex immutable commit format.
- `sha256` matches lowercase 64-hex digest format.
- `initializer_asset_id`, when supplied, is a nonempty safe identifier and requires `preflight_result`; otherwise deny. If supplied, require that ID in preflight `asset_sha256` and exact equality to the declared initializer digest.

This binds a declaration, not local base weights; report `declared_only` unless the optional preflight asset comparison succeeds, then report `declared_and_preflight_asset_bound`.

For `resume_from` set in config:

- Require a safe existing adapter directory and exactly one weight format, not both `.safetensors` and `.bin`.
- Require `adapter_config.json` plus either a direct supported weight file or a complete safe sharded index. Hash all adapter config/weight/index/shard bytes.
- Parse adapter config with the strict loader; require `base_model_name_or_path == config.model_id` and exact-int `r == (lora_r_llm if not null else lora_r)`. If vision rank differs, require an exact-int compatible `rank_pattern` for `qkv`/`attn.proj`; do not accept bool ranks.
- Reject missing weights, conflicting formats, broken/out-of-dir shard references, symlinks, and unsafe paths. Record only paths, sizes, hashes, base ID, and rank.

For `resume_state` set in config:

- Require `resume_from` and exact safe regular nonempty `resume_from / 'train_state.pt'`; the configured path must identify that same file. Hash bytes only, never deserialize.
- Deny if `stage == 'grpo'` or `config.loop == 'trainer'`, because those paths ignore this state. Otherwise record its path/size/hash.

`resume` is `{resume_from, adapter_config_sha256, base_model_name_or_path, rank, weights, resume_state}` with nulls for absent fields. `weights` entries contain path/size/sha256. `resume_sha256` covers this object.

## Preflight evidence and expected reports

When `preflight_result` is supplied, require exact known result keys (`schema_version`, `decision`, `training_allowed`, `reason_codes`, `registry_sha256`, `run_card_sha256`, `asset_sha256`), schema `qalam-clean-room-preflight/1`, `decision == 'allow'`, `training_allowed` exactly `True` with `type(v) is bool`, empty list reasons, valid registry/run-card hashes, and an object of valid asset hashes. Reject an asset ID whose case-folded form is `training_allowed` so the reserved key can never reappear inside output metadata. Any denial, malformed value, or unknown key denies. Copy only the four permitted evidence fields into output.

`expected` is optional and validated before data reads:

- Empty mappings, unknown keys, `decision` other than `match`, or nonempty `reason_codes` deny. Full prior reports may contain only the stable output keys defined above; a `binding_sha256` never waives unknown-key rejection.
- Accept a full prior report only when it contains a valid `binding_sha256`; or accept a nonempty mapping containing only allowlisted digest keys `config_sha256`, `effective_config_sha256`, `inventory_sha256`, `manifest_sha256`, `resume_sha256`, `binding_sha256` (plus optional `decision: 'match'` and empty `reason_codes`).
- Compare every supplied digest field with the current report. An expected binding hash alone is sufficient; expected comparison never repairs current validation errors.
- Do not include expected values/diffs in `binding_sha256`.

## CLI

Provide options for `--config`, `--data-root`, `--synth-root`, `--initializer` (JSON document), `--initializer-asset-id`, `--preflight-result`, `--expected`, `--stage`, and required `--output`. Read all JSON/path inputs through the safe raw-byte helpers. Return 0 only for `match`, nonzero for `deny`/input/output failures, and never print tracebacks or source text. Output is canonical JSON, no-clobber, mode 0600.

## Required synthetic tests

Use `tmp_path` synthetic files only; no repository `data/`/`logs/`, real model/cache/font, network, training, or image decoding. Build tiny arbitrary PNG-labelled byte files (no PIL required), labels, manifests, fake adapter weights/config/state, full config bytes, and fake preflight/initializer mappings. Tests may import `TrainConfig` only for parity/regression checks, not the script.

Cover at least:

1. Valid match, exact output schema/no `training_allowed` anywhere, deterministic repeated binding hash, TrainConfig parity, and no torch/training/data imports in a clean subprocess.
2. Config raw-byte flip, effective field/model/revision/initializer flips, unknown/missing config fields, invalid types, duplicate keys, NaN/Infinity, and invalid UTF-8.
3. Label/image/orphan-label additions/removals/flips; empty train denial; `test/` subtree present with spies proving it is never listed/stat/read.
4. Manifest raw/reference/image flips, malformed/duplicate/nonfinite rows, missing images, direct locked/outside target with valid local fallback and zero target probes, ambiguous one-child fallback, and no source text in report/reasons.
5. Synth-root match/mismatch, key-present empty value, empty/duplicate/relative/non-dir segments, undeclared roots, and locked/symlink roots.
6. Initializer required/immutable revision/model/digest checks; optional asset ID without preflight, missing asset, and digest mismatch.
7. Adapter missing/complete/flipped weights, dual formats, broken/outside shards, base-model/rank/bool-rank mismatch, resume-state missing/outside/empty/byte flip, and GRPO/trainer-state denial. Assert no `torch.load` call.
8. Preflight denial/malformed hashes/bool-as-int/unknown keys and expected empty/deny/unknown/mismatch cases.
9. Symlink ancestors, FIFO/special files, and read-spy denial before open; output existing-file no-clobber and safe mode.
10. Existing `tests/test_qalam_clean_room_preflight.py` and `tests/test_train.py` regression suites, Ruff, and py_compile. Worker runs focused tests only; Kimi runs full verification after integration.

## Acceptance, state, and rollback

Acceptance requires every safety/type/inventory/initializer/resume/expected behavior above, focused tests and regressions, Ruff/compilation, and full `./scripts/verify.sh`. Record final hashes, tests, Neon verdict/cost, and the exact remaining base-weight verification/training-hook gates in `.ai/CEO_STATE.md` within 200 lines. No model training or score claim is permitted.

Rollback deletes only the two new files and this spec/state entry. Preserve all prior generator/font/corpus work, CAP-004/EV-002 evidence, proposals, schedules, and unrelated dirty-worktree changes. If a check fails, stop and review rather than weakening path safety, strict parsing, no-follow reads, or the no-authorization output contract.
